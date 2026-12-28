"""Pairwise comparison under explicit criteria (#36): eval.pairwise_compare.

Two responses to the same presented request: answers of two different student models
(scripts/student_candidates.py, the candidates of eval.response_errors with candidate student),
or a student answer and the correct answer. The user names the criteria; only those are judged,
each separately for A and for B, with the errors that break it localized in the response:

* content criteria, only for upstream tasks with one correct answer (student.EXACT, gold
  upstream records): the errors are the exact assessment of eval.response_errors
  (student.student_errors) - správnost: every content error; úplnost: every error that leaves out
  or gets wrong something the correct answer has (chybějící údaj, neopravená chyba, chybná hodnota,
  chybný identifikátor); přesnost: every error that puts in something it should not (nadbytečný
  údaj, nežádoucí změna, chybná hodnota, chybný identifikátor). Format errors are no content
  error. An equivalent rendering of the correct answer (another key order, spacing, the same
  selection in another order) has no content error: a differently worded valid answer;
* requirement criteria: the checkable requirement clauses of the request, quoted verbatim
  (compliance.requirements: format, the empty answer, number of items, length, kept line
  breaks), checked on both responses and on the correct answer, which must meet them all. A
  limit ("nejvýše 50 slov") is met by a shorter answer. A broken requirement is described in
  code ("3 věty", "2 položky místo 3"; the format errors of the exact assessment when there are
  any).

Free-text upstream tasks get requirement criteria only: their content has no exact answer, and
the teacher assessment of free text is not calibrated for a production comparison.

The target is recomputed from the instance by the generator: the recorded errors must undo each
response to the correct answer (or the response must be an equivalent rendering), the
requirement checks are re-run (the format check's result, which needs the upstream record's
checker context, is stored and checked against the format errors). In production the
candidates need train-split and checkpoint provenance (student.candidate_problem), so the route
stays closed until candidates are generated from a real student-train split.
"""

from __future__ import annotations

from czech_bench.text import words

from .. import perturb
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance
from . import compliance
from .responses import GOLD_METHODS, format_clause, present, upstream_index, upstream_info
from .student import (EXACT, StudentResponseSampler, UNORDERED_TASKS, UNORDERED_TYPES, WHITESPACE_TASKS,
                      candidate_index, candidate_problem, canonical, student_errors, student_info)
from ..heldout import training_problem

VERSION = "1"
MISSING, EXTRA, VALUE, ORDER, IDENT, FORMAT, UNFIXED, CHANGED = perturb.ERROR_TYPES
MET, UNMET = "splněno", "nesplněno"
CONTENT = {
    "správnost": {"types": {MISSING, EXTRA, VALUE, ORDER, IDENT, UNFIXED, CHANGED},
                  "text": ["Odpověď je věcně správná: nic v ní není chybně, nic nechybí a nic nepřebývá.",
                           "Obsah odpovědi je správný, bez chyb, vynechávek i zbytečných údajů."]},
    "úplnost": {"types": {MISSING, UNFIXED, VALUE, IDENT, ORDER},
                "text": ["Odpověď obsahuje všechno, co podle zadání obsahovat má, a ve správném znění.",
                         "Nic z toho, co zadání požaduje, v odpovědi nechybí ani není uvedeno chybně."]},
    "přesnost": {"types": {EXTRA, CHANGED, VALUE, IDENT, ORDER},
                 "text": ["Odpověď neobsahuje nic, co v ní být nemá: žádné chybné ani nadbytečné údaje či změny.",
                          "V odpovědi není nic navíc ani nic chybně změněného či uvedeného."]},
}
FIELDS = {"kritérium": {"type": "str", "required": True},
          "A": {"type": "enum", "enum": [MET, UNMET], "required": True},
          "B": {"type": "enum", "enum": [MET, UNMET], "required": True},
          "chyby_A": {"type": "list"}, "chyby_B": {"type": "list"}}
MAX_CRITERIA = 4


def _plural(n: int, one: str, few: str, many: str) -> str:
    return f"{n} {one if n == 1 else few if 2 <= n <= 4 else many}"


def error_text(e: dict) -> str:
    """An error record as a short localized description."""
    if e["uryvek"] is not None and e["spravne"] is not None:
        return f"„{e['uryvek']}“ → „{e['spravne']}“"
    if e["uryvek"] is not None:
        return f"„{e['uryvek']}“ navíc"
    return f"chybí „{e['spravne']}“"


def requirement_problem(check: dict, response: str, correct: str, rendering: str) -> str:
    """What breaks a (non-format) requirement, as a short phrase."""
    kind = check["kind"]
    if kind == "empty":
        return f"jiná odpověď než „{check['answers'][0]}“"
    if kind == "n_items":
        items = compliance.list_items(response) or []
        return _plural(len(items), "položka", "položky", "položek") + f" místo {check['n']}"
    if kind == "length":
        t = compliance.answer_text(rendering, response) or ""
        if check["limit"] in compliance.SENTENCE_LIMIT:
            from .. import units
            return _plural(len(units.sentence_spans(t)), "věta", "věty", "vět")
        return _plural(len(words(t)), "slovo", "slova", "slov")
    if kind == "line_breaks":
        return f"{response.count(chr(10))} zalomení řádků místo {correct.count(chr(10))}"
    raise ValueError(f"no description for {kind!r}")


def judge(crit: dict, side: dict, correct: str, rendering: str) -> tuple[bool, list[str]]:
    """(met, error descriptions) of one response (`side`: its derived entry) under a criterion."""
    if crit["kind"] == "content":
        errs = [e for e in side["errors"] if e["typ"] in CONTENT[crit["name"]]["types"]]
        return not errs, [error_text(e) for e in errs]
    check = crit["check"]
    if check["kind"] == "format":
        ok = bool(side["format_met"])
        fmt = [error_text(e) for e in side.get("errors") or [] if e["typ"] == FORMAT]
        return ok, [] if ok else (fmt or ["odpověď nemá požadovaný formát"])
    ok = compliance.met(check, side["text"], correct, rendering)
    if ok is None:
        raise Reject(f"requirement {crit['id']} cannot be checked on the response")
    return ok, [] if ok else [requirement_problem(check, side["text"], correct, rendering)]


def outcome(fail_a: set, fail_b: set) -> str:
    if fail_a == fail_b:
        return "tie_both_meet" if not fail_a else "tie_both_fail"
    if fail_a < fail_b:
        return "a_better"
    if fail_b < fail_a:
        return "b_better"
    return "mixed"


class StudentPairSampler(StudentResponseSampler):
    """Two responses to one presented request of an upstream record of the sampled document, and
    the criteria to compare them under.

    Spec: from_runs, candidates, models, decoding, max_errors, max_words (as student_response; the
    word limit counts the request and both responses, default 1200), with_correct (share of pairs
    whose B is the correct answer, default 0.15), prefer_different (share of instances that take a
    pair whose criteria results differ when the request has one, default 0.7), content (weights of
    the number of content criteria for exact tasks, default {0: 1, 1: 3, 2: 2}), ties (the share of
    pairs where both responses meet every criterion that is kept, default 0.3)."""
    name = "student_pair"
    version = VERSION
    salt = "pair"

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if not spec.get("from_runs"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_runs (runs of upstream records)")
        if not spec.get("candidates"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs candidates (student candidate files)")

    def _side(self, p, rec, ex, c_out: str, reqs, fmt_ctx, exact: bool, max_errors: int) -> dict | None:
        """The derived facts of one response: its errors (exact tasks; [] for an equivalent
        rendering) and its requirement check results, or None when it cannot be judged."""
        correct, rendering = ex["messages"][1]["content"], ex["meta"]["rendering"]
        side = {"text": c_out}
        if exact:
            ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
            errs, why = student_errors(correct, c_out, kind=EXACT[rec["task_id"]], rendering=rendering, ttype=ttype,
                                       source=ex["_shown"]["input"].get("text"),
                                       bare=perturb.bare_clause(format_clause(p, rec, ex)), max_errors=max_errors,
                                       task_id=rec["task_id"])
            if errs is None and why != "an equivalent rendering of the correct answer":
                return None
            side["errors"] = errs or []
            side["equivalent"] = errs is None
            side["compare"] = {"unordered": ttype in UNORDERED_TYPES or rec["task_id"] in UNORDERED_TASKS,
                               "strict_ws": rec["task_id"] in WHITESPACE_TASKS}
        res = compliance.check_all(reqs, c_out, correct, rendering, fmt_ctx)
        if res is None:
            return None
        side["requirements"] = res
        if "format" in res:
            side["format_met"] = res["format"]
            if res["format"] and any(e["typ"] == FORMAT for e in side.get("errors") or []):
                side.pop("format_met")          # the checks disagree: no format criterion for this response
        return side

    def make(self, ctx, task, spec, doc, stratum):
        p = self.presenter(ctx.cat)
        cands = candidate_index(list(spec["candidates"])).get(doc["id"])
        if not cands:
            return None
        mode = getattr(ctx, "mode", None)
        recs = {r["record_id"]: r for r in upstream_index(spec["from_runs"], spec.get("from_tasks"), p,
                                                          mode).get(doc["id"], [])}
        groups: dict[tuple, list[dict]] = {}
        for c in cands:
            rec = recs.get(c["record_id"])
            if rec is None or training_problem(rec) or candidate_problem(c, mode):
                continue
            if spec.get("models") and c["model"] not in spec["models"]:
                continue
            if spec.get("decoding") and c["decoding"]["mode"] != spec["decoding"]:
                continue
            groups.setdefault((c["record_id"], c["seed"], c["epoch"], c["request"]), []).append(c)
        rng = ctx.rng(task["id"], self.salt, doc["id"])
        keys = sorted(groups)
        rng.shuffle(keys)
        with_correct = rng.random() < float(spec.get("with_correct", 0.15))
        for key in keys[:4]:
            made = self._make_pair(ctx, task, spec, doc, stratum, p, recs[key[0]], groups[key], rng, with_correct)
            if made is not None:
                return made
        return None

    def _make_pair(self, ctx, task, spec, doc, stratum, p, rec, group, rng, with_correct):
        c0 = group[0]
        ex = present(p, rec, c0["seed"], c0["epoch"])
        if ex is None or ex["messages"][0]["content"] != c0["request"] or ex["messages"][1]["content"] != c0["correct"] \
                or ex["meta"]["rendering"] != c0["rendering"]:
            return None
        correct, rendering = c0["correct"], c0["rendering"]
        exact = rec["task_id"] in EXACT and rec["generation"].get("method") in GOLD_METHODS
        ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
        fmt_ctx = {"ttype": ttype, "ctx": p._context(rec, ex["_shown"])}
        reqs = compliance.requirements(p, rec, ex)
        base = compliance.check_all(reqs, correct, correct, rendering, fmt_ctx)
        if base is None or not all(base.values()):
            reqs = []                        # the correct answer must meet every requirement used
        max_errors = int(spec.get("max_errors", 5))
        sides = []
        seen_models = set()
        for c in sorted(group, key=lambda c: c["candidate_id"]):
            if c["model"] in seen_models or not c["output"].strip():
                continue
            s = self._side(p, rec, ex, c["output"], reqs, fmt_ctx, exact, max_errors)
            if s is not None:
                sides.append((c, s))
                seen_models.add(c["model"])
        pairs = []
        if with_correct:
            s = self._side(p, rec, ex, correct, reqs, fmt_ctx, exact, max_errors)
            if s is not None:
                pairs = [(x, (None, s)) for x in sides]
        if not pairs:
            pairs = [(x, y) for i, x in enumerate(sides) for y in sides[i + 1:]]
        pairs = [(x, y) for x, y in pairs if x[1]["text"].strip() != y[1]["text"].strip()]
        if not pairs:
            return None
        # the criteria: content criteria (exact tasks) and requirement clauses usable on both sides
        w = spec.get("content") or {0: 1, 1: 3, 2: 2}
        n_content = int(rng.choices(list(w), list(w.values()))[0]) if exact else 0
        names = rng.sample(sorted(CONTENT), min(n_content, len(CONTENT)))
        if "správnost" in names and len(names) > 1:
            names = ["správnost"]
        crit_all = [{"kind": "content", "name": n} for n in names]
        in_pairs = [s for x, y in pairs for _, s in (x, y)]
        usable = [r for r in reqs if r["key"] != "format" or all("format_met" in s for s in in_pairs)]
        n_req = rng.randint(0 if crit_all else 1, min(len(usable), MAX_CRITERIA - len(crit_all))) if usable else 0
        crit_all += [{"kind": "requirement", "key": r["key"], "check": r["check"], "text": r["text"]}
                     for r in sorted(rng.sample(usable, n_req), key=lambda r: reqs.index(r))]
        if not crit_all:
            return None
        rng.shuffle(crit_all)
        for i, cr in enumerate(crit_all, 1):
            cr["id"] = f"k{i}"

        def fails(side):
            return {cr["id"] for cr in crit_all if not judge(cr, side, correct, rendering)[0]}
        try:
            scored = [(x, y, fails(x[1]), fails(y[1])) for x, y in pairs]
        except Reject:
            return None
        diff = [t for t in scored if t[2] != t[3]]
        pick = diff if diff and rng.random() < float(spec.get("prefer_different", 0.7)) else scored
        x, y, _, _ = pick[rng.randrange(len(pick))]
        if rng.random() < 0.5:
            x, y = y, x
        (ca, sa), (cb, sb) = x, y
        request = c0["request"]
        if len(words(request)) + len(words(sa["text"])) + len(words(sb["text"])) > int(spec.get("max_words", 1200)):
            return None
        fa, fb = fails(sa), fails(sb)
        if not fa and not fb and rng.random() >= float(spec.get("ties", 0.3)):
            return None                      # both meet every criterion: kept only at a share (they teach little)
        params = ctx.parameters(task, spec, doc, source_task=rec["task_id"], n_criteria=len(crit_all),
                                outcome=outcome(fa, fb))
        common, req_entry = self.request_entry(p, rec, c0["seed"], c0["epoch"])

        def entry(field, c, s):
            e = {"field": field, **common, "upstream": upstream_info(rec), "correct": correct, "rendering": rendering,
                 **{k: v for k, v in s.items() if k != "text"}}
            if c is None:
                return {**e, "generator": "presenter", "generator_version": p.spec.version, "method": "deterministic",
                        "origin": "correct"}
            return {**e, "generator": "student", "generator_version": VERSION, "method": "student_model",
                    "origin": "student", "student": student_info(c)}
        criteria = {cr["id"]: CONTENT[cr["name"]]["text"][rng.randrange(2)] if cr["kind"] == "content" else cr["text"]
                    for cr in crit_all}
        crit_entries = [{"field": f"criteria.{k}", "generator": "pairwise_criteria", "generator_version": VERSION,
                         **common} for k in criteria]
        return make_instance(task_id=task["id"], parameters=params,
                             input={"request": request, "response_a": sa["text"], "response_b": sb["text"],
                                    "criteria": criteria},
                             sources=[dict(s) for s in rec["sources"]], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"], "exact": exact,
                                     "criteria": [{k: v for k, v in cr.items() if k != "text"} for cr in crit_all],
                                     "students": [None if c is None else c["model"] for c in (ca, cb)]},
                             derived=[req_entry, entry("response_a", ca, sa), entry("response_b", cb, sb), *crit_entries])


class PairwiseLabels(LocalGenerator):
    """eval.pairwise_compare: per criterion, splněno / nesplněno for A and B and the errors that
    break it, recomputed from the recorded errors and requirement checks."""
    name = "pairwise_labels"
    version = VERSION
    method = "deterministic"

    def _sides(self, inst):
        d = {x["field"]: x for x in inst["derived"]}
        return [{**d[f], "text": inst["input"][f]} for f in ("response_a", "response_b")]

    def target(self, inst):
        sa, sb = self._sides(inst)
        correct, rendering = sa["correct"], sa["rendering"]
        recs = []
        for cr in inst["strata"]["criteria"]:
            if cr["kind"] == "content" and not inst["strata"].get("exact"):
                raise Reject("a content criterion for a task without one correct answer")
            ma, ea = judge(cr, sa, correct, rendering)
            mb, eb = judge(cr, sb, correct, rendering)
            recs.append({"kritérium": cr["id"], "A": MET if ma else UNMET, "B": MET if mb else UNMET,
                         "chyby_A": ea, "chyby_B": eb})
        return {"fields": FIELDS, "records": recs, "as_list": True}

    def validate(self, rec, target):
        p = []
        sides = self._sides(rec)
        correct = sides[0]["correct"]
        for s in sides:
            if s["correct"] != correct:
                p.append("the responses are judged against different correct answers")
            if rec["strata"].get("exact"):
                if s.get("equivalent"):
                    opts = {"rendering": s["rendering"], **s["compare"]}
                    if s["errors"] or canonical(s["text"], **opts) != canonical(correct, **opts):
                        p.append(f"{s['field']}: not an equivalent rendering of the correct answer")
                else:
                    try:
                        if perturb.undo(s["text"], s["errors"]) != correct:
                            p.append(f"{s['field']}: undoing the recorded errors does not give the correct answer")
                    except ValueError as e:
                        p.append(f"{s['field']}: {e}")
            if s.get("origin") == "correct" and (s["text"] != correct or s.get("errors")):
                p.append(f"{s['field']}: the correct answer with errors")
            if s.get("origin") == "student" and candidate_problem(s.get("student") or {}, (rec.get("provenance") or {}).get("mode")):
                p.append(f"{s['field']}: a production record needs a candidate with train-split and checkpoint provenance")
        for cr in rec["strata"]["criteria"]:
            if cr["kind"] == "requirement":
                if cr["check"]["kind"] != "format" and \
                        not compliance.met(cr["check"], correct, correct, sides[0]["rendering"]):
                    p.append(f"{cr['id']}: the correct answer does not meet the requirement")
                if rec["input"]["criteria"][cr["id"]] not in rec["input"]["request"]:
                    p.append(f"{cr['id']}: the requirement is not verbatim in the request")
        for r in target.get("records") or []:
            for side in ("A", "B"):
                if (r[side] == MET) != (not r[f"chyby_{side}"]):
                    p.append(f"{r['kritérium']}: {side} is {r[side]} with errors {r[f'chyby_{side}']}")
        if [r["kritérium"] for r in target.get("records") or []] != list(rec["input"]["criteria"]):
            p.append("not every criterion once, in input order")
        return p


SAMPLERS = [StudentPairSampler()]
GENERATORS = [rechecked(PairwiseLabels)]
TASKS = {"eval.pairwise_compare": ("student_pair", "pairwise_labels")}
