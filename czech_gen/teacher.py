"""Teacher path (#23): instances -> runner requests (#5) -> validated canonical records, with
bounded retries, resumable state and per-task teacher configuration.

**Jobs, parts, attempts.** A job is one instance and one teacher generator (name, version,
prompt). It has one part ("main") or several independent parts (e.g. one relevance grade per
candidate). Each part is sent as an attempt, a runner request with a stable id:

    <instance_id>                  attempt 1 of the main part
    <instance_id>#<part>           attempt 1 of another part
    <id>~a<k>                      attempt k

**Ledger.** `<run>/teacher/ledger.jsonl` (append-only, written under the run's lock) holds one
line per issued attempt (request id, request hash, the hash of the part's base request, the
reason) and one per collected answer (runner status, outcome, problems, the final answer text,
model, usage). The final answer is needed to build a feedback retry; reasoning is never kept.
The state of every job is a fold over the ledger, so every step can be repeated and resumes where
it stopped.

**Outcomes and retries** (at most `max_attempts` per part, default 3):

* `ok`: the answer parses (`parse_part`), and for a one-part job it also passes `combine`, the
  common record validation and the generator's checks;
* `rejected`: malformed or demonstrably wrong; the retry repeats the request with the previous
  answer and the list of problems (`feedback`). At temperature 0 a teacher often repeated the
  rejected answer byte for byte (pilot finding 6, #66), so a retry after a rejection is also
  sampled: temperature `retry_temperature` (default 0.5; at least the request's own) and seed
  = the attempt number. The first attempt is unchanged. Both are part of the retry request (and
  its hash), entered with the attempt in the ledger and listed in the record's
  `generation.retry_sampling`. Set `retry_temperature: 0` to retry greedily as before. The
  setting is pinned by the ledger, so a resumed run never changes its retries silently: every
  attempt records the `retry_temperature` it was issued under, a job keeps the value of its
  first attempt (an outstanding attempt is rebuilt byte for byte), and a run whose attempts
  predate the setting keeps retrying as it did (greedily, or with the temperature its retries
  were sampled at); a configured value that differs from the pinned one is reported on stderr;
* `truncated`: the output limit was hit; the retry doubles the output budget (at most
  `budget_cap` times the base budget);
* `failed` / `no_answer`: a transport failure after the runner's own retries, or an answer with
  only a reasoning trace; the retry resends the request;
* `skip`: the instance is not applicable (the generator raised Skip).

An answer counts only for the attempt it answers: its `request_sha256` must equal the issued
request's. A part's attempts count only while its base request is unchanged (a changed budget or
prompt makes them outdated, and the part starts again under new attempt numbers).

**Teacher identity.** A job is also keyed by the teacher it is meant for: the #5 endpoint
config fingerprint of its profile (model, revision, sampling, reasoning, response format, ...;
not the URL or the concurrency). A changed teacher or material setting is a new job: no earlier
answer or record of another teacher is reused. Every answer must come from the job's teacher (its
`model` and `config_fingerprint`), otherwise it is ignored (`wrong_teacher`); without a
configured profile the first answer of a job pins the teacher for its other parts and retries.

**Records.** A job ends with one record: accepted (all parts ok, combined and validated),
rejected (a part ran out of attempts, or the parts do not combine) or skipped. The record carries
the model, the request hashes, the number of attempts, the token usage and the cost; the rejected
candidate is kept for analysis. Raising `max_attempts` later resumes rejected jobs; their new
record replaces the old one.
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
from collections import Counter
from pathlib import Path

from czech_infer.store import request_sha256

from . import answers as ans_mod
from .interfaces import Reject, Skip, TeacherGenerator
from .schema import canonical_json as canonical, make_record, sha16
from .store import RunStore, _read, _repair, now_iso

# exceptions a parser, validator or renderer may raise on an answer of an unexpected shape
# ("upos": ["NOUN"], a string id, ...): the item is rejected (and retried), the run goes on
MALFORMED = (TypeError, ValueError, KeyError, IndexError, AttributeError)


def malformed(e: Exception) -> str:
    return f"malformed answer ({type(e).__name__}: {e})"[:300]


DEFAULTS = {"max_attempts": 3, "budget_cap": 4, "retry_temperature": 0.5}
RUNNER_FIELDS = ("model", "provider", "config_fingerprint", "settings", "response_model", "upstream_provider")
TERMINAL = ("ok", "exhausted", "skip")


class MixedTeachers(Exception):
    pass


def part_request_id(instance_id: str, part: str, attempt: int) -> str:
    base = instance_id if part == "main" else f"{instance_id}#{part}"
    return base if attempt == 1 else f"{base}~a{attempt}"


GEN_KEYS = ("generator", "generator_version", "prompt_sha256")


def job_key(instance_id: str, gen: TeacherGenerator, identity: dict | None = None) -> str:
    g = gen.generation()
    key = {k: g.get(k) for k in GEN_KEYS}
    if identity:
        key["config_fingerprint"] = identity["config_fingerprint"]
    return f"{instance_id}|{sha16(key)}"


def teacher_of(result: dict) -> dict:
    """The teacher that produced an answer: model and endpoint config fingerprint."""
    return {"model": result.get("model"), "config_fingerprint": result.get("config_fingerprint")}


# ----------------------------------------------------------------------------- ledger

class Ledger:
    """Attempts and answers of the teacher jobs of a run directory (see the module docstring)."""

    def __init__(self, store: RunStore):
        self.store = store
        self.path = store.root / "teacher" / "ledger.jsonl"
        self.attempts: dict[tuple[str, str], list[dict]] = {}    # (job, part) -> attempts by number
        self.by_request: dict[tuple[str, str], dict] = {}         # (job, request id) -> attempt
        self.jobs: set[str] = set()
        self.job_rt: dict[str, float] = {}                         # job -> retry_temperature it was issued under
        self.legacy_rt: dict[tuple[str, str], float] = {}         # (task, generator) -> rt of attempts before #66
        _repair(self.path)
        for ev in _read(self.path):
            self._index(ev)

    def _index(self, ev: dict) -> None:
        if ev["type"] == "attempt":
            a = dict(ev, result=None)
            self.attempts.setdefault((ev["job"], ev["part"]), []).append(a)
            self.by_request[(ev["job"], ev["request_id"])] = a
            self.jobs.add(ev["job"])
            if "retry_temperature" in ev:
                self.job_rt.setdefault(ev["job"], float(ev["retry_temperature"] or 0.0))
            else:                                   # issued before the setting existed (#66)
                rt = float((ev.get("sampling") or {}).get("temperature") or 0.0)
                key = (ev.get("task_id"), ev.get("generator"))
                self.legacy_rt[key] = max(self.legacy_rt.get(key, 0.0), rt)
                if ev.get("sampling") or ev["job"] not in self.job_rt:
                    self.job_rt[ev["job"]] = max(self.job_rt.get(ev["job"], 0.0), rt)
        elif ev["type"] == "result":
            a = self.by_request.get((ev.get("job"), ev["request_id"]))
            if a is not None and a["request_sha256"] == ev["request_sha256"]:
                a["result"] = ev

    def _append(self, ev: dict) -> None:
        self.store._require_session()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store._append(self.path, ev)
        self._index(ev)

    def add_attempt(self, **ev) -> None:
        self._append({"type": "attempt", "at": now_iso(), **ev})

    def add_result(self, **ev) -> None:
        self._append({"type": "result", "at": now_iso(), **ev})

    def of(self, job: str, part: str) -> list[dict]:
        return self.attempts.get((job, part), [])

    def has_job(self, job: str) -> bool:
        return job in self.jobs

    def retry_temperature(self, job: str, task_id: str, generator: str, configured: float) -> float:
        """The retry temperature of a job: the one its attempts were issued under; for a new job
        of a run whose attempts predate the setting, the one those used; else `configured`."""
        if job in self.job_rt:
            return self.job_rt[job]
        return self.legacy_rt.get((task_id, generator), configured)


# ----------------------------------------------------------------------------- attempts

def base_requests(gen: TeacherGenerator, inst: dict) -> dict[str, dict]:
    out = {}
    for part, req in gen.requests(inst).items():
        req = dict(req)
        req.setdefault("task_id", inst["task_id"])
        out[part] = req
    return out


def build_attempt(base: dict, history: list[dict], cap: int, retry_temperature: float = 0.0) -> dict:
    """The request of the attempt after `history` (earlier attempts with their results)."""
    if not history:
        return copy.deepcopy(base)
    prev = build_attempt(base, history[:-1], cap, retry_temperature)
    res = history[-1]["result"]
    out = res["outcome"]
    if out == "truncated":
        limit = base.get("max_output_tokens")
        if limit:
            prev["max_output_tokens"] = min(int(limit) * cap, int(prev.get("max_output_tokens") or limit) * 2)
        return prev
    if out == "rejected":
        req = copy.deepcopy(base)
        req["max_output_tokens"] = prev.get("max_output_tokens", base.get("max_output_tokens"))
        if req["max_output_tokens"] is None:
            req.pop("max_output_tokens")
        req["messages"] = base["messages"] + [{"role": "assistant", "content": res["output"]},
                                              {"role": "user", "content": res["feedback"]}]
        if retry_temperature and retry_temperature > 0:
            req["temperature"] = max(float(base.get("temperature") or 0.0), float(retry_temperature))
            req["seed"] = len(history) + 1               # the attempt number: every retry samples anew
        return req
    return prev                                     # failed / no_answer: resend


def job_state(gen: TeacherGenerator, inst: dict, ledger: Ledger, settings: dict,
              identity: dict | None = None) -> dict:
    """{part: {state, ...}} with state new | outstanding | retry (with the request to send and its
    attempt number), ok | exhausted | skip (with the last result); plus `attempts`, the number of
    attempts of the current base requests."""
    job = job_key(inst["instance_id"], gen, identity)
    cap = int(settings.get("budget_cap", DEFAULTS["budget_cap"]))
    configured = float(settings.get("retry_temperature", DEFAULTS["retry_temperature"]) or 0.0)
    rt = ledger.retry_temperature(job, inst["task_id"], gen.name, configured) if ledger is not None else configured
    max_attempts = int(settings.get("max_attempts", DEFAULTS["max_attempts"]))
    parts, total = {}, 0
    try:
        bases = base_requests(gen, inst)
    except Skip as e:                               # not applicable: no request is sent
        return {"job": job, "parts": {}, "attempts": 0, "skip": str(e), "retry_temperature": rt}
    for part, base in bases.items():
        base_sha = request_sha256(base)
        every = ledger.of(job, part)
        cur = [a for a in every if a["base_sha256"] == base_sha]
        total += len(cur)
        nxt = (every[-1]["attempt"] + 1) if every else 1
        st = {"base_sha256": base_sha, "attempts": cur}
        if not cur:
            st.update(state="new", attempt=nxt, request=build_attempt(base, [], cap, rt), reason="new")
        elif cur[-1]["result"] is None:
            last = cur[-1]
            st.update(state="outstanding", attempt=last["attempt"], request=build_attempt(base, cur[:-1], cap, rt),
                      reason=last["reason"])
        else:
            res = cur[-1]["result"]
            if res["outcome"] in ("ok", "skip"):
                st.update(state=res["outcome"], result=res)
            elif len(cur) < max_attempts:
                st.update(state="retry", attempt=nxt, request=build_attempt(base, cur, cap, rt),
                          reason=f"retry:{res['outcome']}")
            else:
                st.update(state="exhausted", result=res)
        req = st.get("request")
        if req is not None and (req.get("temperature"), req.get("seed")) != (base.get("temperature"), base.get("seed")):
            st["sampling"] = {"temperature": req.get("temperature"), "seed": req.get("seed")}
        parts[part] = st
    return {"job": job, "parts": parts, "attempts": total, "retry_temperature": rt,
            "retry_temperature_configured": configured}


def _terminal(state: dict) -> bool:
    if state.get("skip"):
        return True
    ps = state["parts"].values()
    return any(p["state"] in ("exhausted", "skip") for p in ps) or all(p["state"] == "ok" for p in ps)


# ----------------------------------------------------------------------------- the generator's view

class TeacherJobs:
    """Issue and collect the teacher jobs of one task (one generator) in a run directory."""

    def __init__(self, gen: TeacherGenerator, settings: dict, provenance: dict, check=None,
                 identity: dict | None = None):
        self.gen = gen
        self.settings = {**DEFAULTS, **(settings or {})}
        self.provenance = provenance
        self.check = check                      # check(record) -> problems (validate.check_record)
        self.identity = identity                # {profile, model, config_fingerprint} of the configured teacher
        g = gen.generation()
        self._gen_key = {k: g.get(k) for k in GEN_KEYS}

    def state(self, inst: dict, ledger: Ledger) -> dict:
        return job_state(self.gen, inst, ledger, self.settings, self.identity)

    # -------------------------------------------------------------- records
    def _records_of(self, store: RunStore, inst: dict) -> list[dict]:
        """Records of this generator for the instance, from the configured teacher (a record
        skipped before any request belongs to every teacher)."""
        out = []
        for r in store.records_of(inst["instance_id"]):
            g = r["generation"]
            if any(g.get(k) != v for k, v in self._gen_key.items()):
                continue
            if self.identity and g.get("attempts") and g.get("config_fingerprint") != self.identity["config_fingerprint"]:
                continue
            out.append(r)
        return out

    def _pinned(self, state: dict) -> dict | None:
        """The teacher a job's answers must come from: the configured one, else that of the
        job's first answer."""
        if self.identity:
            return {"model": self.identity["model"], "config_fingerprint": self.identity["config_fingerprint"]}
        firsts = [a["result"] for p in state["parts"].values() for a in p["attempts"] if a.get("result")]
        firsts.sort(key=lambda r: r.get("at") or "")
        return teacher_of(firsts[0]) if firsts else None

    def finished(self, store: RunStore, ledger: Ledger, inst: dict, state: dict | None = None) -> bool:
        """A job is finished when a record matches its current state: an accepted or skipped
        record, or a rejected one written after the same number of attempts (a legacy record
        without a ledger also counts)."""
        recs = self._records_of(store, inst)
        if not recs:
            return False
        if any(r["validation"]["status"] in ("accepted", "skipped") for r in recs):
            return True
        state = state or self.state(inst, ledger)
        if not ledger.has_job(state["job"]) and not state.get("skip"):
            return True
        return _terminal(state) and any(r["generation"].get("attempts") == state["attempts"] for r in recs)

    def _parse_all(self, inst: dict, results: dict[str, dict]) -> dict:
        values = {part: self.gen.parse_part(inst, part, res["output"]) for part, res in results.items()}
        self.gen.take_notes()
        return self.gen.combine(inst, values)

    def _generation(self, inst: dict, state: dict) -> dict:
        finals = {p: s["attempts"][-1] for p, s in state["parts"].items() if s["attempts"]}
        res = [a["result"] for a in finals.values() if a.get("result")]
        first = res[0] if res else {}
        every = [a["result"] for s in state["parts"].values() for a in s["attempts"] if a.get("result")]
        if len({canonical(teacher_of(r)) for r in every}) > 1:
            raise MixedTeachers("the answers of the job come from different teachers: "
                                + ", ".join(sorted({str(teacher_of(r)) for r in every})))
        shas = {p: a["request_sha256"] for p, a in finals.items()}
        usage: Counter = Counter()
        for s in state["parts"].values():
            for a in s["attempts"]:
                for k, v in ((a.get("result") or {}).get("usage") or {}).items():
                    if isinstance(v, (int, float)) and v is not None:
                        usage[k] += v
        notes = sorted({n for r in res for n in r.get("notes") or []})
        g = {**self.gen.generation_for(inst), **{k: first.get(k) for k in RUNNER_FIELDS},
             "request_sha256": shas.get("main") if list(shas) == ["main"] else sha16(shas),
             "attempts": state["attempts"], "teacher_profile": self.settings.get("profile"),
             "usage": {k: round(v, 6) for k, v in usage.items()} or None}
        if list(shas) != ["main"]:
            g["requests"] = shas
        sampled = [{"part": p, "attempt": a["attempt"], "temperature": a["sampling"]["temperature"],
                    "seed": a["sampling"]["seed"]}
                   for p, s in state["parts"].items() for a in s["attempts"] if a.get("sampling")]
        if sampled:
            g["retry_sampling"] = sampled
        if notes:
            g["notes"] = notes
        return g

    def finalize(self, store: RunStore, ledger: Ledger, inst: dict, state: dict) -> str | None:
        """Write the record of a terminal job that has no matching record yet."""
        if not _terminal(state) or self.finished(store, ledger, inst, state):
            return None
        parts = state["parts"]
        try:
            generation = self._generation(inst, state)
        except MixedTeachers as e:                 # cannot happen through collect (answers are pinned)
            raise RuntimeError(f"{state['job']}: {e}") from None
        target, problems, status = None, [], "accepted"
        if state.get("skip"):
            status, problems = "skipped", [state["skip"]]
        elif any(p["state"] == "skip" for p in parts.values()):
            status = "skipped"
            problems = [pr for p in parts.values() if p["state"] == "skip" for pr in p["result"].get("problems") or []]
        elif any(p["state"] == "exhausted" for p in parts.values()):
            status = "rejected"
            for name, p in parts.items():
                if p["state"] == "exhausted":
                    r = p["result"]
                    problems += [f"{name}: {r['outcome']} after {len(p['attempts'])} attempts"] + \
                        [f"{name}: {x}" for x in r.get("problems") or []]
            try:                                    # the last candidate, for analysis
                target = self._parse_all(inst, {n: p["attempts"][-1]["result"] for n, p in parts.items()})
            except (Reject, Skip, *MALFORMED):
                target = None
        else:
            try:
                target = self._parse_all(inst, {n: p["result"] for n, p in parts.items()})
            except Reject as e:
                status, problems = "rejected", [f"combine: {e}"]
            except Skip as e:
                status, problems = "skipped", [str(e)]
            except MALFORMED as e:
                status, problems = "rejected", [f"combine: {malformed(e)}"]
            if status == "accepted":
                rec = make_record(inst, target=target, generation=generation, status="accepted",
                                  provenance=self.provenance)
                try:
                    problems = (self.check(rec) if self.check else []) + self.gen.validate(rec, target)
                except MALFORMED as e:
                    problems = [malformed(e)]
                if problems:
                    status = "rejected"
            late = self.gen.take_notes()             # notes of combine and validate (several parts)
            if late:
                generation["notes"] = sorted(set(generation.get("notes") or []) | set(late))
        rec = make_record(inst, target=target if status != "skipped" else None, generation=generation,
                          status=status, problems=problems, provenance=self.provenance)
        store.add_record(rec, replace=store.has_record(rec["record_id"]))
        return status

    # -------------------------------------------------------------- issue
    def issue(self, store: RunStore, ledger: Ledger, insts: list[dict], batch: str) -> list[dict]:
        """The requests to send now: new parts, retries and outstanding attempts (re-sent with the
        same id and content). New attempts are entered in the ledger."""
        out, pinned = [], Counter()
        for inst in insts:
            state = self.state(inst, ledger)
            if self.finished(store, ledger, inst, state):
                continue
            if state.get("retry_temperature_configured", state["retry_temperature"]) != state["retry_temperature"]:
                pinned[state["retry_temperature"]] += 1
            if _terminal(state):                        # e.g. a session stopped before writing it
                self.finalize(store, ledger, inst, state)
                continue
            for part, p in state["parts"].items():
                if p["state"] not in ("new", "retry", "outstanding"):
                    continue
                req = dict(p["request"], id=part_request_id(inst["instance_id"], part, p["attempt"]))
                if p["state"] == "outstanding" and request_sha256(req) != p["attempts"][-1]["request_sha256"]:
                    raise RuntimeError(f"{req['id']}: the outstanding request cannot be rebuilt (the generator "
                                       f"{self.gen.name} changed without a version bump?)")
                if p["state"] != "outstanding":
                    ledger.add_attempt(job=state["job"], instance_id=inst["instance_id"], task_id=inst["task_id"],
                                       generator=self.gen.name, part=part, attempt=p["attempt"],
                                       request_id=req["id"], request_sha256=request_sha256(req),
                                       base_sha256=p["base_sha256"], reason=p["reason"], batch=batch,
                                       profile=self.settings.get("profile"),
                                       teacher=self.identity and teacher_of(self.identity),
                                       max_output_tokens=req.get("max_output_tokens"),
                                       retry_temperature=state["retry_temperature"],
                                       **({"sampling": p["sampling"]} if p.get("sampling") else {}))
                out.append(req)
        for rt, n in sorted(pinned.items()):
            print(f"{self.gen.name}: {n} open job(s) keep retry_temperature {rt} from the ledger "
                  f"(configured: {self.settings.get('retry_temperature')})", file=sys.stderr)
        return out

    # -------------------------------------------------------------- collect
    def _outcome(self, inst: dict, part: str, single: bool, ans: dict) -> tuple[str, list[str], str | None, list[str]]:
        """(outcome, problems, final answer text, notes) of one runner answer."""
        status = ans.get("status")
        if status == "failed":
            return "failed", [str(ans.get("error") or "failed")], None, []
        if status == "truncated" or ans.get("finish_reason") == "length":
            return "truncated", ["the output limit was reached"], ans.get("output"), []
        if status != "ok" or not isinstance(ans.get("output"), str):
            return "failed", [f"runner status {status!r}"], None, []
        out = ans["output"]
        try:
            text = ans_mod.final_answer(out)
        except Reject as e:
            return "no_answer", [str(e)], None, []
        self.gen.take_notes()
        try:
            value = self.gen.parse_part(inst, part, out)
            if single:
                target = self.gen.combine(inst, {part: value})
                rec = make_record(inst, target=target, generation=self.gen.generation() | {"model": ans.get("model")},
                                  status="accepted", provenance=self.provenance)
                problems = (self.check(rec) if self.check else []) + self.gen.validate(rec, target)
                if problems:
                    return "rejected", problems, text, self.gen.take_notes()
        except Reject as e:
            return "rejected", [str(e)], text, self.gen.take_notes()
        except Skip as e:
            return "skip", [str(e)], text, self.gen.take_notes()
        except MALFORMED as e:                  # an answer of an unexpected shape: this item only
            return "rejected", [malformed(e)], text, self.gen.take_notes()
        return "ok", [], text, self.gen.take_notes()

    def collect(self, store: RunStore, ledger: Ledger, insts: list[dict], answers: dict[str, dict]) -> Counter:
        stats: Counter = Counter()
        by_id = {i["instance_id"]: i for i in insts}
        touched: dict[str, None] = {}          # insertion order: records are written deterministically
        for inst in insts:
            state = self.state(inst, ledger)
            if self.finished(store, ledger, inst, state):
                continue
            single = list(state["parts"]) == ["main"]
            pin = self._pinned(state)
            for part, p in state["parts"].items():
                if p["state"] != "outstanding":
                    continue
                att = p["attempts"][-1]
                ans = answers.get(att["request_id"])
                if ans is None:
                    stats["no_answer_yet"] += 1
                    continue
                if ans.get("request_sha256") != att["request_sha256"]:
                    stats["stale"] += 1
                    continue
                if pin is not None and teacher_of(ans) != pin:
                    stats["wrong_teacher"] += 1        # same request, answered by another model / config
                    continue
                pin = pin or teacher_of(ans)
                outcome, problems, text, notes = self._outcome(inst, part, single, ans)
                ledger.add_result(job=state["job"], part=part, attempt=att["attempt"], request_id=att["request_id"],
                                  request_sha256=att["request_sha256"], status=ans.get("status"), outcome=outcome,
                                  problems=problems, notes=notes, output=text,
                                  feedback=self.gen.feedback(problems) if outcome == "rejected" else None,
                                  finish_reason=ans.get("finish_reason"), usage=ans.get("usage"),
                                  **{k: ans.get(k) for k in RUNNER_FIELDS})
                stats[f"answer:{outcome}"] += 1
                touched[inst["instance_id"]] = None
        for iid in touched:
            inst = by_id[iid]
            status = self.finalize(store, ledger, inst, self.state(inst, ledger))
            if status:
                stats[status] += 1
        return stats

    def progress(self, store: RunStore, ledger: Ledger, insts: list[dict]) -> Counter:
        c: Counter = Counter()
        for inst in insts:
            state = self.state(inst, ledger)
            if self.finished(store, ledger, inst, state):
                recs = self._records_of(store, inst)
                c[recs[-1]["validation"]["status"] if recs else "finished"] += 1
            else:
                c["open"] += 1
        return c


# ----------------------------------------------------------------------------- teacher profiles

def resolve_settings(cfg: dict, task_id: str, spec: dict) -> dict:
    """Teacher settings of a task: defaults < `teacher:` < `families.<family>` < the task's
    `teacher:` (a profile name, or a mapping with `profile` and overrides)."""
    def as_map(v):
        return {"profile": v} if isinstance(v, str) else dict(v or {})
    family = task_id.split(".", 1)[0]
    out = dict(DEFAULTS)
    for layer in (cfg.get("teacher"), (cfg.get("families") or {}).get(family), spec.get("teacher")):
        out.update(as_map(layer))
    allowed = {"profile", "max_attempts", "budget_cap", "max_output_tokens", "retry_temperature"}
    bad = set(out) - allowed
    if bad:
        raise ValueError(f"{task_id}: unknown teacher settings {sorted(bad)}")
    if out.get("profile") and out["profile"] not in (cfg.get("teachers") or {}):
        raise ValueError(f"{task_id}: unknown teacher profile {out['profile']!r}")
    return out


def load_profile(cfg: dict, name: str, overrides: dict | None = None):
    """The #5 endpoint config of a teacher profile:
    teachers: {<name>: {endpoint: configs/teachers/x.yaml, base_url: ..., concurrency: ...}}."""
    from czech_infer.config import load_config
    prof = dict((cfg.get("teachers") or {})[name])
    path = prof.pop("endpoint")
    over = {**prof, **(overrides or {})}
    return load_config(path, over)


def teacher_identity(cfg: dict, name: str) -> dict:
    """The teacher a profile stands for: model and #5 endpoint config fingerprint (everything that
    can change an output; not the URL or the concurrency)."""
    ep = load_profile(cfg, name)
    return {"profile": name, "model": ep.model, "config_fingerprint": ep.fingerprint()}


def run_requests(endpoint, requests: list[dict], out_dir: Path, label: str = "", transport=None) -> dict[str, dict]:
    """Send requests through the #5 runner (resumable output directory); the latest result of
    each request id. `transport`: an httpx transport replacing the network (tests)."""
    from czech_infer.runner import execute
    from czech_infer.store import RunStore as InferStore, read_results

    store = InferStore(out_dir)
    done = store.open(endpoint.settings(), endpoint.fingerprint(),
                      {"requests": label, "endpoint": endpoint.base_url, "label": endpoint.label,
                       "concurrency": endpoint.client["concurrency"], "selection": None})
    summary = None
    try:
        async def go():
            if transport is None:
                return await execute(endpoint, requests, store.write, done, progress_s=30.0, total=len(requests))
            import httpx
            async with httpx.AsyncClient(transport=transport) as http:
                return await execute(endpoint, requests, store.write, done, progress_s=0, total=len(requests),
                                     http_client=http)
        summary = asyncio.run(go())
    finally:
        store.close(summary or {"interrupted": True})
    print(f"{endpoint.label}: {json.dumps(summary)}", file=sys.stderr)
    ids = {r["id"] for r in requests}
    return {k: {**v, "settings": endpoint.settings()} for k, v in read_results(store.results_path).items() if k in ids}
