"""Pilot analysis (#8): what a set of generation runs produced, what it cost, and samples to
inspect by hand.

    czech-gen report RUN_DIR ... [--comparison DIR ...] [--export EXPORT_DIR] --out REPORT_DIR
                     [--gpus [RUN:]PROFILE=N ...] [--per-cell K]

The RUN_DIRs make up the pilot dataset (primary). Comparison runs hold alternative teachers'
answers on primary instances: they are reported apart, paired by instance id, and never counted
in the dataset totals. The export (czech-gen export of the primary runs) gives the rendered
training examples. Run directories are read only: instances, records, the teacher ledger and the
#5 runner results, plus the source dataset. Writes:

    report.json     every table below, machine-readable
    report.md       the same as Markdown tables (aggregates only, no source text)
    inspect.md      the stratified inspection sample (source text: keep it with the data)
    inspect.jsonl   the same entries, for an external annotation tool (verdict and note fields)
    compare.md      paired primary / alternative teacher outputs (with --comparison)
    compare.jsonl   the same pairs

Tables:
* runs, with the instances of each run that have no record in it;
* dataset size: canonical records by kind (deterministic, annotation, teacher, projection of
  another record), teacher models, alternative targets, rendered examples and projections;
* records by task x method x route x status; accepted / rejected / skipped by the main source's
  text origin, period group and source for the combinations that lost records; accepted
  records by text origin, period group and source;
* rejection reasons (normalized: numbers and quoted strings replaced) per task;
* input and target sizes (words) per task: median and 10th / 90th percentile;
* parameters: the share of each sampled value per task, so a configured choice that never
  shows up stands out;
* teacher usage per run and task: jobs, attempts, outcomes per attempt, why attempts were
  retried, tokens, the diagnostic notes, and the runner's busy time, requests per hour and
  GPU-seconds per 1,000 requests (with --gpus: PROFILE=N for every run, RUN:PROFILE=N for one
  run, e.g. a run served on another number of GPUs). Per-run busy time of runs that shared a
  server overlaps and is not additive;
* exclusions, checked independently on data already generated (_exclusions);
* reuse: documents and identical main spans used by more than one record, within a task, across
  tasks and across routes of the same task;
* licences: records by the most restrictive redistribution class of their sources.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from czech_bench.cases import period_group

from .exclusions import Exclusions
from .store import read_instances, read_records

REDISTRIBUTION_ORDER = ("restricted", "unknown", "noncommercial", "allowed")


# ---------------------------------------------------------------- helpers

def _words(x) -> int:
    if isinstance(x, str):
        return len(x.split())
    if isinstance(x, dict):
        return sum(_words(v) for v in x.values())
    if isinstance(x, list):
        return sum(_words(v) for v in x)
    return 0


def _items(target) -> int | None:
    """The number of items of a list-valued target (spans, order, grades, tokens), else None."""
    if isinstance(target, dict):
        for v in target.values():
            if isinstance(v, list):
                return len(v)
    return None


def _norm_problem(p) -> str:
    s = str(p)
    s = re.sub(r"'[^']*'|\"[^\"]*\"|«[^»]*»", "‹…›", s)
    s = re.sub(r"\d+(\.\d+)?", "N", s)
    return s[:160]


def _pct(xs: list[float], q: float):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _dist(xs: list[float]) -> dict:
    return {"n": len(xs), "p10": _pct(xs, 0.1), "median": statistics.median(xs) if xs else None,
            "p90": _pct(xs, 0.9)}


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def _busy_seconds(intervals: list[tuple[float, float]]) -> float:
    """Length of the union of [start, end] intervals."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _main_source(rec: dict) -> dict:
    for s in rec.get("sources", []):
        if s.get("role") == "main":
            return s
    return (rec.get("sources") or [{}])[0]


def _route(rec: dict) -> str:
    return (rec.get("generation") or {}).get("route") or "default"


def _status(rec: dict) -> str:
    return (rec.get("validation") or {}).get("status", "unknown")


def _redistribution(rec: dict) -> str:
    vals = {s.get("redistribution") or "unknown" for s in rec.get("sources", [])}
    for r in REDISTRIBUTION_ORDER:
        if r in vals:
            return r
    return "unknown"


# ---------------------------------------------------------------- loading

def load_run(path: str | Path) -> dict:
    path = Path(path)
    meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
    records = list(read_records(path).values())
    instances = read_instances(path)
    ledger = []
    lp = path / "teacher" / "ledger.jsonl"
    if lp.exists():
        with open(lp, encoding="utf-8") as f:
            ledger = [json.loads(line) for line in f if line.strip()]
    runner = []
    for rp in sorted((path / "teacher" / "runs").glob("*/results.jsonl")) if (path / "teacher" / "runs").exists() else []:
        with open(rp, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    r.pop("raw", None)
                    r["_profile_dir"] = rp.parent.name
                    runner.append(r)
    cfg = meta.get("config") or {}
    parts = meta.get("fingerprint_parts") or {}
    rec_prov = next((r.get("provenance") for r in records if r.get("provenance")), {}) or {}
    rec_ex = rec_prov.get("exclusions") or {}
    meta["provenance"] = {
        "mode": parts.get("mode") or cfg.get("mode"),
        "dataset_build_sha256": parts.get("dataset_build_sha256") or rec_prov.get("dataset_build_sha256"),
        "benchmark_version": rec_ex.get("benchmark_version"),
        "dataset_version": parts.get("dataset_version") or cfg.get("dataset_version"),
        "splits": parts.get("splits") or cfg.get("splits"),
        "exclusions": {"origin": rec_ex.get("origin") or cfg.get("exclusions"),
                       "sha256": parts.get("exclusions_sha256") or rec_ex.get("sha256"),
                       "fixture": bool(cfg.get("exclusions_fixture")) or rec_ex.get("fixture", False)}}
    return {"path": str(path), "name": path.name, "meta": meta, "records": records,
            "instances": instances, "ledger": ledger, "runner": runner}


def _dataset_index(dataset_dir: Path, doc_ids: set[str]) -> dict[str, dict]:
    """Metadata (no text) of the referenced documents, from every split file of the dataset."""
    out = {}
    for f in sorted(dataset_dir.glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                i = line.find('"id": "')
                did = line[i + 7:line.find('"', i + 7)] if i >= 0 else None
                if did not in doc_ids:
                    continue
                d = json.loads(line)
                d.pop("text", None)
                out[d["id"]] = d
    return out


# ---------------------------------------------------------------- analysis

def analyse(runs: list[dict], gpus: dict[str, float] | None = None, dataset_dir: Path | None = None,
            comparison: list[dict] | None = None, export: dict | None = None) -> dict:
    """`runs` make up the pilot dataset; `comparison` runs (alternative teachers on instances of
    the primary runs) are reported apart and never counted in the dataset totals; `export` is the
    manifest of a training export of the primary runs (rendered examples, projections)."""
    gpus = gpus or {}
    comparison = comparison or []
    recs = [(run["name"], r) for run in runs for r in run["records"]]
    rep: dict = {"runs": [], "records": [], "by_source": {}, "acceptance_by": {}, "rejections": {}, "sizes": {},
                 "parameters": {}, "teacher": {}, "exclusions": {}, "reuse": {}, "licences": {}}

    for role, group in (("primary", runs), ("comparison", comparison)):
        for run in group:
            prov = run["meta"].get("provenance") or {}
            rep["runs"].append({"name": run["name"], "role": role, "path": run["path"],
                                "fingerprint": run["meta"].get("fingerprint"), "mode": prov.get("mode"),
                                "dataset_version": prov.get("dataset_version"),
                                "exclusions": (prov.get("exclusions") or {}).get("origin"),
                                "exclusions_sha256": (prov.get("exclusions") or {}).get("sha256"),
                                "instances": len(run["instances"]), "records": len(run["records"]),
                                "unfinished": _unfinished(run)})

    rep["records"] = _records_table(recs)
    rep["acceptance_by"] = _acceptance_by(recs)
    by_src = defaultdict(Counter)
    for _, r in recs:
        if _status(r) == "accepted":
            g = r.get("generation") or {}
            key = (r["task_id"], g.get("method"), _route(r))
            for attr in ("text_origin", "period_group", "period", "source", "genre"):
                by_src[attr][key + (_attr(r, attr),)] += 1
    for attr, c in by_src.items():
        table = defaultdict(dict)
        for (t, m, rt, val), n in c.items():
            table[f"{t} · {m} · {rt}"][str(val)] = n
        rep["by_source"][attr] = dict(sorted(table.items()))

    # -- rejection reasons
    rej = defaultdict(Counter)
    for _, r in recs:
        if _status(r) != "accepted":
            for p in (r.get("validation") or {}).get("problems") or ["(no problem recorded)"]:
                rej[r["task_id"]][_norm_problem(p)] += 1
    rep["rejections"] = {t: c.most_common(12) for t, c in sorted(rej.items())}

    # -- sizes (accepted)
    sz = defaultdict(lambda: {"input_words": [], "target_words": [], "target_items": []})
    for _, r in recs:
        if _status(r) != "accepted":
            continue
        k = f"{r['task_id']} · {_route(r)}"
        sz[k]["input_words"].append(_words(r.get("input")))
        sz[k]["target_words"].append(_words(r.get("target")))
        it = _items(r.get("target"))
        if it is not None:
            sz[k]["target_items"].append(it)
    rep["sizes"] = {k: {m: _dist(v) for m, v in d.items() if v} for k, d in sorted(sz.items())}

    # -- parameters (accepted)
    par = defaultdict(lambda: defaultdict(Counter))
    for _, r in recs:
        if _status(r) == "accepted":
            for name, val in (r.get("parameters") or {}).items():
                par[f"{r['task_id']} · {_route(r)}"][name][json.dumps(val, ensure_ascii=False, sort_keys=True)[:60]] += 1
    rep["parameters"] = {k: {n: dict(c.most_common(10)) for n, c in d.items()} for k, d in sorted(par.items())}

    # -- empty / no-change targets (legitimate, but should be visible)
    empty = Counter()
    for _, r in recs:
        if _status(r) == "accepted":
            t = r.get("target")
            if isinstance(t, dict) and ((("edits" in t) and not t["edits"]) or (("spans" in t) and not t["spans"])):
                empty[r["task_id"]] += 1
    rep["empty_or_unchanged"] = dict(sorted(empty.items()))

    rep["teacher"] = _teacher(runs + comparison, gpus)
    rep["exclusions"] = _exclusions(runs + comparison, dataset_dir)
    rep["reuse"] = _reuse(recs)
    lic = defaultdict(Counter)
    for _, r in recs:
        if _status(r) == "accepted":
            lic[r["task_id"]][_redistribution(r)] += 1
    rep["licences"] = {t: dict(c) for t, c in sorted(lic.items())}
    tot = Counter()
    for c in lic.values():
        tot.update(c)
    rep["licences_total"] = dict(tot)
    rep["totals"] = _totals(recs)
    if comparison:
        crecs = [(run["name"], r) for run in comparison for r in run["records"]]
        rep["comparison"] = {"records": _records_table(crecs), "totals": _totals(crecs),
                             "pairs": _pair_counts(runs, comparison)}
    rep["size"] = _dataset_size(runs, comparison, export)
    return rep


def _totals(recs: list[tuple[str, dict]]) -> dict:
    c = Counter(_status(r) for _, r in recs)
    return {"accepted": c["accepted"], "rejected": c["rejected"], "skipped": c["skipped"], "records": len(recs)}


def _records_table(recs: list[tuple[str, dict]]) -> list[dict]:
    rows = defaultdict(Counter)
    for _, r in recs:
        g = r.get("generation") or {}
        rows[(r["task_id"], g.get("method"), _route(r))][_status(r)] += 1
    return [{"task": t, "method": m, "route": rt, **dict(c),
             "acceptance": round(c["accepted"] / max(1, sum(c.values())), 4)}
            for (t, m, rt), c in sorted(rows.items())]


ACCEPTANCE_ATTRS = ("text_origin", "period_group", "source")


def _attr(rec: dict, attr: str):
    s = _main_source(rec)
    return period_group(s.get("period")) if attr == "period_group" else s.get(attr)


def _acceptance_by(recs: list[tuple[str, dict]]) -> dict:
    """attr -> accepted / rejected / skipped per task x method x route x value of the main source,
    for the task x method x route combinations that lost any record (the others accept all)."""
    key = lambda r: (r["task_id"], (r.get("generation") or {}).get("method"), _route(r))   # noqa: E731
    lossy = {key(r) for _, r in recs if _status(r) != "accepted"}
    out = {}
    for attr in ACCEPTANCE_ATTRS:
        c = defaultdict(Counter)
        for _, r in recs:
            if key(r) in lossy:
                c[key(r) + (str(_attr(r, attr)),)][_status(r)] += 1
        out[attr] = [{"task": t, "method": m, "route": rt, "value": v, "accepted": n["accepted"],
                      "rejected": n["rejected"], "skipped": n["skipped"],
                      "acceptance": round(n["accepted"] / max(1, sum(n.values())), 4)}
                     for (t, m, rt, v), n in sorted(c.items())]
    return out


def _unfinished(run: dict) -> dict:
    """Instances of this run without a record in this run (open teacher jobs, not yet generated)."""
    have = {r["instance_id"] for r in run["records"]}
    return dict(sorted(Counter(i["task_id"] for i in run["instances"] if i["instance_id"] not in have).items()))


def _pair_counts(runs: list[dict], comparison: list[dict]) -> dict:
    prim = {r["instance_id"]: r for run in runs for r in run["records"]}
    out = defaultdict(Counter)
    for run in comparison:
        for r in run["records"]:
            p = prim.get(r["instance_id"])
            out[r["task_id"]]["comparison_records"] += 1
            if p is not None:
                out[r["task_id"]]["paired"] += 1
                if _status(p) == _status(r) == "accepted":
                    out[r["task_id"]]["both_accepted"] += 1
    return {t: dict(c) for t, c in sorted(out.items())}


def _derived_tasks(runs: list[dict]) -> set[str]:
    out = set()
    for run in runs:
        for tid, spec in ((run["meta"].get("config") or {}).get("tasks") or {}).items():
            if isinstance(spec, dict) and spec.get("from_task"):
                out.add(tid)
    return out


def _dataset_size(runs: list[dict], comparison: list[dict], export: dict | None) -> dict:
    """The pilot's size, counted separately: distinct canonical records (by how their target was
    made), deterministic projections of other records, alternative teacher targets (comparison
    runs, not training data by default) and rendered training examples (the export)."""
    acc = [r for run in runs for r in run["records"] if _status(r) == "accepted"]
    derived = _derived_tasks(runs)
    kind, models = Counter(), Counter()
    for r in acc:
        g = r.get("generation") or {}
        if g.get("method") == "teacher":
            kind["teacher"] += 1
            models[g.get("model") or "?"] += 1
        elif r["task_id"] in derived:
            kind["projection of another record"] += 1
        else:
            kind[g.get("method") or "?"] += 1
    out = {"canonical_records": len(acc), "distinct_instances": len({r["instance_id"] for r in acc}),
           "by_kind": dict(kind.most_common()), "teacher_models": dict(models.most_common()),
           "alternative_teacher_targets": sum(1 for run in comparison for r in run["records"]
                                              if _status(r) == "accepted")}
    if export:
        shown = sum((export.get("counts") or {}).get("projection", {}).values())   # rendered examples
        pres = (export.get("config") or {}).get("presentations") or 1
        proj = export.get("projected_records")         # distinct records (older manifests lack it)
        if proj is None and pres == 1:
            proj = shown
        out["export"] = {"examples": export.get("examples"), "records": export.get("records"),
                         "projected_records": proj, "projection_examples": shown,
                         "canonical": (export.get("records") or 0) - proj if proj is not None else None,
                         "presentations_per_record": pres,
                         "not_exported": export.get("not_exported"), "skipped": export.get("skipped") or dict((export.get("counts") or {}).get("skipped") or {}),
                         "sha256": export.get("sha256")}
    return out


def gpus_for(gpus: dict[str, float], run: str, profile: str) -> float | None:
    """GPUs of a profile in a run: `RUN:PROFILE` (one run) wins over `PROFILE` (every run)."""
    return gpus.get(f"{run}:{profile}", gpus.get(profile))


def _teacher(runs: list[dict], gpus: dict[str, float]) -> dict:
    out = {}
    for run in runs:
        if not run["ledger"]:
            continue
        att = [e for e in run["ledger"] if e["type"] == "attempt"]
        res = [e for e in run["ledger"] if e["type"] == "result"]
        task_of_job = {e["job"]: e["task_id"] for e in att}
        profile_of_job = {e["job"]: e.get("profile") for e in att}
        per = defaultdict(lambda: {"jobs": set(), "attempts": 0, "outcomes": Counter(), "retry_reasons": Counter(),
                                   "notes": Counter(), "prompt_tokens": 0, "completion_tokens": 0,
                                   "finish": Counter(), "attempts_per_job": Counter()})
        for e in att:
            p = per[e["task_id"]]
            p["jobs"].add(e["job"])
            p["attempts"] += 1
        for e in res:
            t = task_of_job.get(e["job"], "?")
            p = per[t]
            p["outcomes"][e.get("outcome")] += 1
            p["finish"][e.get("finish_reason")] += 1
            u = e.get("usage") or {}
            p["prompt_tokens"] += u.get("prompt_tokens") or 0
            p["completion_tokens"] += u.get("completion_tokens") or 0
            if e.get("outcome") not in ("ok", None):
                for pr in e.get("problems") or [e.get("outcome")]:
                    p["retry_reasons"][_norm_problem(pr)] += 1
            for n in e.get("notes") or []:
                p["notes"][_norm_problem(n if isinstance(n, str) else json.dumps(n, ensure_ascii=False))] += 1
        maxatt = Counter()
        for e in att:
            maxatt[e["job"]] = max(maxatt[e["job"]], e["attempt"])
        for job, k in maxatt.items():
            per[task_of_job[job]]["attempts_per_job"][k] += 1
        tasks = {}
        for t, p in sorted(per.items()):
            tasks[t] = {"jobs": len(p["jobs"]), "attempts": p["attempts"],
                        "attempts_per_job": dict(sorted(p["attempts_per_job"].items())),
                        "outcomes": dict(p["outcomes"]), "finish_reasons": dict(p["finish"]),
                        "retry_reasons": p["retry_reasons"].most_common(10),
                        "notes": p["notes"].most_common(10),
                        "prompt_tokens": p["prompt_tokens"], "completion_tokens": p["completion_tokens"]}
        # runner throughput per profile directory
        prof = defaultdict(list)
        for r in run["runner"]:
            if r.get("started_at") and r.get("finished_at"):
                prof[r["_profile_dir"]].append(r)
        throughput = {}
        for pd, rs in prof.items():
            busy = _busy_seconds([(_ts(r["started_at"]), _ts(r["finished_at"])) for r in rs])
            name = pd.rsplit(".", 1)[0]
            g = gpus_for(gpus, run["name"], name)
            throughput[pd] = {"requests": len(rs), "ok": sum(r.get("status") == "ok" for r in rs),
                              "busy_hours": round(busy / 3600, 3),
                              "requests_per_hour": round(len(rs) / max(busy, 1) * 3600, 1),
                              "prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in rs),
                              "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in rs),
                              "gpus": g,
                              "gpu_s_per_1k": round(busy * g / len(rs) * 1000, 1) if g else None}
        out[run["name"]] = {"tasks": tasks, "throughput": throughput,
                            "profiles": dict(Counter(profile_of_job.values()))}
    return out


# Sentence-initial imperatives of the instruction (the text before the first blank line): formal
# second person plural ("Opravte", "Vraťte") and informal singular ("Vrať", "Oprav"). A prompt with
# both mixes registers. A heuristic for the pilot's prompt check, not a validator.
_FORMAL = re.compile(r"(?:^|[.!?:]\s+)[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]*te\b")
_INFORMAL = re.compile(r"(?:^|[.!?:]\s+)(?:Vrať|Uveď|Odpověz|Označ|Oprav|Napiš|Neměň|Ponech|Zachovej|Vypiš|Urči|Přepiš|"
                       r"Seřaď|Najdi|Vyber|Shrň|Přelož|Převeď|Doplň|Rozděl|Zjisti|Odhadni|Zvýrazni|Vytvoř|Navrhni|"
                       r"Ohodnoť|Posuď|Neuváděj|Nepřidávej|Piš|Použij|Zapiš|Rozhodni|Přiřaď|Nevracej|Nepiš|Dodrž|"
                       r"Zkontroluj|Vynech|Nic neopravuj)\b")


def export_stats(export_dir: Path) -> dict:
    """Presentation of the exported examples per task (#24 checks): instruction cores used out of
    the task's pool and their concentration, renderings, wrappers, format clause variants, id
    schemes, prompt length, and the share of prompts mixing formal and informal imperatives."""
    from .present import Presenter
    from .present.register import register as address
    per = defaultdict(lambda: {"examples": 0, "cores": Counter(), "origin": Counter(), "style": Counter(),
                               "rendering": Counter(), "wrapper": Counter(), "format": Counter(), "ids": Counter(),
                               "chars": [], "mixed_register": 0, "mixed_address": 0, "address": Counter(),
                               "instructions": set()})
    with open(export_dir / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            m = ex["meta"]
            d = per[m["task_id"]]
            d["examples"] += 1
            core = m.get("core") or {}
            d["cores"][core.get("id")] += 1
            d["origin"][core.get("origin")] += 1
            d["style"][core.get("style")] += 1
            d["rendering"][m.get("rendering")] += 1
            d["wrapper"][(m.get("layout") or {}).get("wrapper")] += 1
            fm = m.get("format") or {}
            d["format"]["omitted" if fm.get("omitted") else ("own" if fm.get("own") else f"clause {fm.get('clause')}")] += 1
            ids = m.get("ids") or {}
            d["ids"][f"{ids.get('scheme')}/{ids.get('decoration')}" if ids else "none"] += 1
            user = next((x["content"] for x in reversed(ex["messages"]) if x["role"] == "user"), "")
            d["chars"].append(len(user))
            # the instruction block: first, or last when the layout puts it after the input
            after = (m.get("layout") or {}).get("position") == "after"
            instr = user.rsplit("\n\n", 1)[-1] if after else user.split("\n\n", 1)[0]
            d["instructions"].add(instr)
            if _FORMAL.search(instr) and _INFORMAL.search(instr):
                d["mixed_register"] += 1
            reg = address(instr)
            d["address"][reg] += 1
            d["mixed_address"] += reg == "mixed"
    pres = Presenter()
    out = {}
    for t, d in sorted(per.items()):
        n = d["examples"]
        pool = len(pres.cores(t))
        top = d["cores"].most_common(5)
        out[t] = {"examples": n, "pool_cores": pool, "cores_used": len(d["cores"]),
                  "cores_unused": max(0, pool - len(d["cores"])),
                  "top_core_share": round(top[0][1] / n, 4) if top else None,
                  "top5_core_share": round(sum(c for _, c in top) / n, 4) if top else None,
                  "distinct_instructions": len(d["instructions"]),
                  "core_origin": dict(d["origin"]), "styles": dict(d["style"]), "renderings": dict(d["rendering"]),
                  "wrappers": dict(d["wrapper"]), "format": dict(d["format"]), "ids": dict(d["ids"]),
                  "prompt_chars": _dist(d["chars"]), "mixed_register": d["mixed_register"],
                  "mixed_register_share": round(d["mixed_register"] / n, 4),
                  "address": dict(d["address"]), "mixed_address": d["mixed_address"],
                  "mixed_address_share": round(d["mixed_address"] / n, 4)}
    tot = sum(x["examples"] for x in out.values())
    return {"tasks": out, "examples": tot,
            "mixed_register_share": round(sum(x["mixed_register"] for x in out.values()) / max(1, tot), 4),
            "mixed_address_share": round(sum(x["mixed_address"] for x in out.values()) / max(1, tot), 4)}


def _exclusions(runs: list[dict], dataset_dir: Path | None) -> dict:
    """The independent exclusion check of each run, on data already generated.

    Every source document of every instance and record is looked up in the dataset's split files
    and judged by the run's exclusion manifest and allowed splits. The check is complete only if
    the manifest and the dataset are there and consistent with the run's provenance: the manifest
    hash, the dataset build hash recorded by the run, by its records and by the benchmark manifest,
    and the current build.json must all agree, and every document must be known. `fatal` marks a
    run that violates the exclusions, or a production run whose check is not complete."""
    from .pool import DATASET_DIR as DEFAULT_DIR
    from .exclusions import file_sha256
    out = {}
    for run in runs:
        prov = run["meta"].get("provenance") or {}
        ex = prov.get("exclusions") or {}
        version = prov.get("dataset_version")
        build = prov.get("dataset_build_sha256")
        refs = defaultdict(set)              # doc_id -> roles
        for obj in run["instances"] + run["records"]:
            for s in obj.get("sources", []):
                refs[s["doc_id"]].add(s.get("role"))
        res = {"documents": len(refs), "manifest": ex.get("origin"), "fixture": ex.get("fixture"),
               "mode": prov.get("mode"), "allowed_splits": prov.get("splits"), "dataset_build_sha256": build,
               "problems": [], "violations": [], "unknown": [],
               "roles": dict(Counter(r or "?" for roles in refs.values() for r in roles))}
        problems = res["problems"]
        excl = None
        if ex.get("fixture"):
            problems.append("fixture exclusions (smoke run): not a benchmark manifest")
        elif not ex.get("origin"):
            problems.append("the run records no exclusion manifest")
        else:
            try:
                excl = Exclusions.load(ex["origin"])
            except Exception as e:           # noqa: BLE001  (missing or invalid manifest: reported)
                problems.append(f"the exclusion manifest cannot be loaded: {e}")
        if excl is not None:
            if excl.sha256 != ex.get("sha256"):
                problems.append(f"the exclusion manifest changed since the run ({str(ex.get('sha256'))[:12]} → "
                                f"{excl.sha256[:12]})")
            if not build:
                problems.append("the run records no dataset build")
            elif excl.dataset_build_sha256 != build:
                problems.append(f"the benchmark manifest records dataset build {str(excl.dataset_build_sha256)[:12]}, "
                                f"the run {build[:12]}")
        rec_builds = Counter((r.get("provenance") or {}).get("dataset_build_sha256") for r in run["records"])
        other = {b: n for b, n in rec_builds.items() if b != build}
        if other:
            problems.append(f"{sum(other.values())} records carry another dataset build than the run: "
                            + ", ".join(f"{str(b)[:12]} ({n})" for b, n in other.items()))
        root = (dataset_dir or DEFAULT_DIR) / version if version else None
        if root is None or not root.exists():
            problems.append(f"dataset not found: {root}")
            root = None
        elif not (root / "build.json").exists():
            problems.append(f"{root / 'build.json'} not found: the dataset build cannot be verified")
        elif build and file_sha256(root / "build.json") != build:
            problems.append(f"the dataset build changed since the run (now {file_sha256(root / 'build.json')[:12]})")
        res["checked"] = excl is not None and root is not None
        if res["checked"]:
            meta = _dataset_index(root, set(refs))
            res["violations"], res["unknown"] = check_documents(refs, meta, excl, prov.get("splits") or [])
            if res["unknown"]:
                problems.append(f"{len(res['unknown'])} referenced documents are not in the dataset")
        res["complete"] = res["checked"] and not problems
        res["fatal"] = bool(res["violations"]) or (res["mode"] == "production" and not res["complete"])
        out[run["name"]] = res
    return out



def check_documents(refs: dict[str, set], meta: dict[str, dict], excl: Exclusions,
                    allowed_splits) -> tuple[list[dict], list[str]]:
    """Documents (id -> roles) that the exclusions forbid or that lie outside the allowed splits,
    judged on the dataset's own metadata; and ids the dataset does not know."""
    allowed = set(allowed_splits)
    bad, unknown = [], []
    for did, roles in sorted(refs.items()):
        d = meta.get(did)
        if d is None:
            unknown.append(did)
            continue
        why = excl.reason(d)
        if why is None and d.get("split") not in allowed:
            why = f"split {d.get('split')} not among {sorted(allowed)}"
        if why:
            bad.append({"doc_id": did, "roles": sorted(r or "?" for r in roles), "reason": why})
    return bad, unknown


def _reuse(recs: list[tuple[str, dict]]) -> dict:
    acc = [(rn, r) for rn, r in recs if _status(r) == "accepted"]
    docs = defaultdict(set)
    spans = defaultdict(list)
    for rn, r in acc:
        s = _main_source(r)
        if not s:
            continue
        docs[s["doc_id"]].add(r["task_id"])
        spans[(s["doc_id"], s.get("start"), s.get("end"))].append((r["task_id"], _route(r), r["record_id"]))
    same_task_span = sum(1 for v in spans.values() if len(v) > 1 and len({t for t, _, _ in v}) < len(v))
    cross_route = sum(1 for v in spans.values() if len({rt for _, rt, _ in v}) > 1
                      and len({t for t, _, _ in v}) < len(v))
    per_doc = Counter(len(v) for v in docs.values())
    return {"accepted_records": len(acc), "distinct_main_documents": len(docs),
            "distinct_main_spans": len(spans),
            "documents_by_number_of_tasks": dict(sorted(per_doc.items())),
            "spans_repeated_within_a_task": same_task_span,
            "spans_repeated_across_routes_of_a_task": cross_route}


# ---------------------------------------------------------------- inspection sample

# (stratum, records per cell): what the sample must show for every task x route x teacher model
STRATA = (("accepted", 1), ("historical", 1), ("ocr", 1), ("transcription", 1), ("born_digital", 1),
          ("accepted after retry", 1), ("rejected", 2), ("skipped", 1))


def _retried(rec: dict, ledger: dict[str, list[dict]] | None = None) -> bool:
    """Whether a teacher record needed a retry: from the ledger, any attempt of a part after the
    first (attempts are numbered per part). Without a ledger, more attempts than parts (the
    record's total `attempts` counts every part, so a multi-part job is not a retry by itself)."""
    g = rec.get("generation") or {}
    if g.get("method") != "teacher":
        return False
    if ledger is not None:
        return any(a["attempt"] > 1 for a in ledger.get(rec["instance_id"], [])
                   if a.get("generator") == g.get("generator"))
    return (g.get("attempts") or 1) > max(1, len(g.get("requests") or {}))


def _strata(rec: dict, ledger: dict[str, list[dict]] | None = None) -> list[str]:
    st, s = _status(rec), _main_source(rec)
    if st != "accepted":
        return [st]
    out = ["accepted"]
    if period_group(s.get("period")) == "historical":
        out.append("historical")
    if s.get("text_origin") in ("ocr", "transcription", "born_digital"):
        out.append(s["text_origin"])
    if _retried(rec, ledger):
        out.append("accepted after retry")
    return out


def _ledger_by_instance(run: dict) -> dict[str, list[dict]]:
    """instance id -> its teacher attempts in order, each with its result (or None)."""
    att, out = {}, defaultdict(list)
    for e in run["ledger"]:
        key = (e["job"], e.get("part"), e["attempt"])
        if e["type"] == "attempt":
            att[key] = {**e, "result": None}
            out[e["instance_id"]].append(att[key])
        elif key in att:
            att[key]["result"] = e
    return out


def _attempts(ledger: dict[str, list[dict]], rec: dict) -> list[dict]:
    out = []
    for a in ledger.get(rec["instance_id"], []):
        if a.get("generator") != (rec.get("generation") or {}).get("generator"):
            continue
        r = a.get("result") or {}
        out.append({"part": a.get("part"), "attempt": a["attempt"], "reason": a.get("reason"),
                    "model": (a.get("teacher") or {}).get("model"), "outcome": r.get("outcome"),
                    "problems": r.get("problems"), "output": r.get("output") if r else None})
    return out


def _source_meta(rec: dict) -> dict:
    s = _main_source(rec)
    return {"doc_id": s.get("doc_id"), "source": s.get("source"), "period": s.get("period"),
            "period_group": period_group(s.get("period")), "text_origin": s.get("text_origin"),
            "genre": s.get("genre"), "redistribution": _redistribution(rec)}


def _rendered(export_dir: Path | None, ids: set[str]) -> dict[str, dict]:
    """record id -> the exported training example (student-facing messages and presentation meta)."""
    out = {}
    path = export_dir / "train.jsonl" if export_dir else None
    if not path or not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            i = line.rfind('"record_id": "')
            rid = line[i + 14:line.find('"', i + 14)] if i >= 0 else None
            if rid in ids:
                ex = json.loads(line)
                out[rid] = {"messages": ex["messages"], "presentation": {k: ex["meta"].get(k) for k in
                            ("rendering", "core", "format", "layout", "ids", "epoch")}}
    return out


def inspection_sample(runs: list[dict], per_cell: int = 1, seed: int = 8, export_dir: Path | None = None) -> list[dict]:
    """A manageable, seeded sample for manual inspection. For every task x route x teacher model,
    up to per_cell x k records of each stratum (STRATA): accepted; historical; real OCR,
    transcription and born-digital sources; accepted after a retry; rejected; skipped. A record is
    taken once. Each cell has its own seeded order, so adding runs of another teacher or route does
    not change the picks of existing cells. Accepted records come with the exported student-facing example when `export_dir`
    is given; teacher records with every attempt from the ledger (the raw answer of a rejected
    attempt, which a canonical record may lack when it could not be parsed)."""
    cells = defaultdict(list)
    run_of = {}
    ledgers = {run["name"]: _ledger_by_instance(run) for run in runs if run["ledger"]}
    for run in runs:
        for r in run["records"]:
            g = r.get("generation") or {}
            for st in _strata(r, ledgers.get(run["name"])):
                cells[(r["task_id"], _route(r), g.get("model") or g.get("method") or "?", st)].append(r)
            run_of[r["record_id"]] = run
    order = {st: i for i, (st, _) in enumerate(STRATA)}
    k_of = dict(STRATA)
    picked, out = set(), []
    for key in sorted(cells, key=lambda k: (k[0], k[1], k[2], order.get(k[3], 99))):
        rs = sorted(cells[key], key=lambda r: r["record_id"])
        random.Random(f"{seed}|{'|'.join(map(str, key))}").shuffle(rs)   # per cell: other cells do not shift it
        n = 0
        for r in rs:
            if n >= per_cell * k_of.get(key[3], 1):
                break
            if r["record_id"] in picked:
                continue
            picked.add(r["record_id"])
            n += 1
            out.append((key[3], r))
    rendered = _rendered(export_dir, {r["record_id"] for _, r in out})
    sample = []
    for i, (stratum, r) in enumerate(out, 1):
        g, v = r.get("generation") or {}, r.get("validation") or {}
        run = run_of[r["record_id"]]
        e = {"n": i, "stratum": stratum, "run": run["name"], "record_id": r["record_id"], "task_id": r["task_id"],
             "route": _route(r), "status": _status(r), "method": g.get("method"), "generator": g.get("generator"),
             "model": g.get("model"), "attempts": g.get("attempts"), "source": _source_meta(r),
             "parameters": r.get("parameters"), "problems": v.get("problems"), "input": r.get("input"),
             "target": r.get("target"), "candidate": v.get("candidate"), "rendered": rendered.get(r["record_id"]),
             "verdict": None, "note": None}
        if run["name"] in ledgers and g.get("method") == "teacher":
            e["teacher_attempts"] = _attempts(ledgers[run["name"]], r)
        sample.append(e)
    return sample


def comparison_sample(runs: list[dict], comparison: list[dict], per_task: int = 15, seed: int = 8) -> list[dict]:
    """Paired outputs of the primary and the alternative teacher on the same instances (by
    instance id), seeded, per_task pairs per task."""
    prim = {r["instance_id"]: r for run in runs for r in run["records"] if (r.get("generation") or {}).get("method") == "teacher"}
    by_task = defaultdict(list)
    for run in comparison:
        for r in run["records"]:
            if r["instance_id"] in prim:
                by_task[r["task_id"]].append((prim[r["instance_id"]], r))
    rng = random.Random(seed)
    out = []
    for task in sorted(by_task):
        pairs = sorted(by_task[task], key=lambda p: p[0]["instance_id"])
        rng.shuffle(pairs)
        for p, a in pairs[:per_task]:
            side = lambda r: {"model": (r.get("generation") or {}).get("model"), "status": _status(r),   # noqa: E731
                              "record_id": r["record_id"], "attempts": (r.get("generation") or {}).get("attempts"),
                              "output": r.get("target") if r.get("target") is not None
                              else (r.get("validation") or {}).get("candidate")}
            out.append({"n": len(out) + 1, "task_id": task, "instance_id": p["instance_id"],
                        "parameters": p.get("parameters"), "source": _source_meta(p), "input": p.get("input"),
                        "primary": side(p), "alternative": side(a), "verdict": None, "note": None})
    return out


def _clip(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + f" … [{len(s) - n} more characters]"


def _block(x) -> list[str]:
    text = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, indent=1)
    return ["```", text, "```", ""]


def inspection_md(sample: list[dict]) -> str:
    lines = ["# Pilot inspection sample (#8)", "",
             "One cell per task × route × teacher model × stratum (docs/pilot.md, Inspection). Accepted records show",
             "the student-facing example as exported; rejected teacher records their attempts from the ledger.",
             "Source text: internal, do not commit. Fill in the verdict here or in inspect.jsonl.", ""]
    for e in sample:
        s = e["source"]
        lines += [f"## {e['n']}. {e['task_id']} · {e['route']} · {e['status']} — {e['stratum']}", "",
                  f"- run `{e['run']}`, record `{e['record_id']}`",
                  f"- source `{s['doc_id']}`: {s['source']}, {s['period']} ({s['period_group']}), {s['genre']}, "
                  f"{s['text_origin']}, licence {s['redistribution']}",
                  f"- {e['method']}: {e['generator']}" + (f", teacher {e['model']}" if e.get("model") else "")
                  + (f", {e['attempts']} attempt(s)" if e.get("attempts") else ""),
                  f"- parameters `{json.dumps(e['parameters'], ensure_ascii=False)}`"]
        if e.get("problems"):
            lines.append(f"- problems: {_clip('; '.join(map(str, e['problems'])), 600)}")
        lines += ["- verdict: ☐ correct ☐ minor issue ☐ wrong ☐ false rejection — note:", ""]
        if e.get("rendered"):
            pr = e["rendered"]["presentation"]
            lines += [f"Presentation: rendering `{pr.get('rendering')}`, core `{(pr.get('core') or {}).get('id')}` "
                      f"({(pr.get('core') or {}).get('style')})", ""]
            for m in e["rendered"]["messages"]:
                lines += [f"**{m['role']}**", ""] + _block(m["content"])
        else:
            lines += ["**Input (canonical)**", ""] + _block(e["input"])
            if e.get("target") is not None:
                lines += ["**Target (canonical)**", ""] + _block(e["target"])
            elif e.get("candidate") is not None:
                lines += ["**Candidate (rejected)**", ""] + _block(e["candidate"])
        for a in e.get("teacher_attempts") or []:
            if e["status"] != "accepted" or a["outcome"] != "ok":
                lines += [f"*Attempt {a['attempt']} ({a['part']}, {a['outcome']}, {a['model']})*"
                          + (f": {_clip('; '.join(map(str, a['problems'] or [])), 400)}" if a.get("problems") else ""), ""]
                if a.get("output"):
                    lines += _block(a["output"])
    return "\n".join(lines)


def comparison_md(sample: list[dict]) -> str:
    lines = ["# Paired teacher comparison sample (#8)", "",
             "The primary teacher and the alternative teacher on the same instance. Source text: internal, do not commit.", ""]
    for e in sample:
        s, p, a = e["source"], e["primary"], e["alternative"]
        lines += [f"## {e['n']}. {e['task_id']} — `{e['instance_id']}`", "",
                  f"- source: {s['source']}, {s['period']}, {s['text_origin']}; parameters "
                  f"`{json.dumps(e['parameters'], ensure_ascii=False)}`",
                  "- verdict: ☐ primary better ☐ alternative better ☐ equal ☐ both wrong — note:", "",
                  "**Input**", ""] + _block(e["input"])
        for name, x in (("Primary", p), ("Alternative", a)):
            lines += [f"**{name}: {x['model']}** ({x['status']}, {x['attempts']} attempt(s))", ""] + _block(x["output"])
    return "\n".join(lines)


# ---------------------------------------------------------------- Markdown report

def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join("" if x is None else str(x) for x in row) + " |" for row in rows]
    return out + [""]


def _records_md(rows: list[dict]) -> list[str]:
    return _table(["task", "method", "route", "accepted", "rejected", "skipped", "acceptance"],
                  [[r["task"], r["method"], r["route"], r.get("accepted", 0), r.get("rejected", 0), r.get("skipped", 0),
                    f"{r['acceptance']:.1%}"] for r in rows])


def report_md(rep: dict) -> str:
    L = ["# Pilot generation report (#8)", "", "Generated by `czech-gen report`; aggregates only.", "", "## Runs", ""]
    L += _table(["run", "role", "mode", "dataset", "exclusions", "instances", "records", "unfinished"],
                [[r["name"], r["role"], r["mode"], r["dataset_version"], r["exclusions"], r["instances"], r["records"],
                  ", ".join(f"{k} {v}" for k, v in r["unfinished"].items()) or "–"] for r in rep["runs"]])
    t, z = rep["totals"], rep["size"]
    L += ["## Dataset size", "",
          f"* **Primary runs:** {t['records']} records: {t['accepted']} accepted, {t['rejected']} rejected, "
          f"{t['skipped']} skipped.",
          f"* **Canonical accepted records:** {z['canonical_records']} ({z['distinct_instances']} distinct instances): "
          + ", ".join(f"{k} {v}" for k, v in z["by_kind"].items()) + ".",
          "* **Teacher models:** " + (", ".join(f"{k} {v}" for k, v in z["teacher_models"].items()) or "–") + ".",
          f"* **Alternative teacher targets** (comparison runs, not in the totals): {z['alternative_teacher_targets']}."]
    if z.get("export"):
        x = z["export"]
        L += [f"* **Training export:** {x['examples']} rendered examples ({x['presentations_per_record']} presentation per "
              f"record) from {x['canonical']} canonical records and {x['projected_records']} exact projections "
              f"({x['projection_examples']} rendered projection examples); not exported: "
              f"{x['not_exported'] or 0}, skipped: {x['skipped'] or 0}."]
    L += ["", "## Records by task, method and route (primary runs)", ""] + _records_md(rep["records"])
    if rep.get("presentation"):
        ps = rep["presentation"]
        L += ["## Presentation of the exported examples (#24)", "",
              f"Prompts mixing formal and informal imperatives (sentence-initial heuristic): "
              f"{ps['mixed_register_share']:.1%} of {ps['examples']}; mixing formal and informal address "
              f"(czech_gen/present/register.py, every second-person word): {ps.get('mixed_address_share', 0):.1%}.",
              ""]
        L += _table(["task", "examples", "cores used / pool", "top core", "top 5 cores", "distinct instructions",
                     "renderings", "wrappers", "format clauses", "prompt chars (median)", "mixed register",
                     "mixed address"],
                    [[t, x["examples"], f"{x['cores_used']} / {x['pool_cores']}", f"{x['top_core_share']:.1%}",
                      f"{x['top5_core_share']:.1%}", x["distinct_instructions"], len(x["renderings"]), len(x["wrappers"]),
                      len(x["format"]), f"{x['prompt_chars']['median']:g}", f"{x['mixed_register_share']:.1%}",
                      f"{x.get('mixed_address_share', 0):.1%}"]
                     for t, x in ps["tasks"].items()])
    if rep.get("empty_or_unchanged"):
        L += ["Accepted records with an empty or no-change target: " +
              ", ".join(f"{k} {v}" for k, v in rep["empty_or_unchanged"].items()), ""]
    for attr in ACCEPTANCE_ATTRS:
        rows = rep["acceptance_by"].get(attr) or []
        if rows:
            L += [f"## Acceptance by {attr.replace('_', ' ')} (task × route with losses)", ""]
            L += _table(["task", "route", attr.replace("_", " "), "accepted", "rejected", "skipped", "acceptance"],
                        [[r["task"], r["route"], r["value"], r["accepted"], r["rejected"], r["skipped"],
                          f"{r['acceptance']:.1%}"] for r in rows])
    for attr in ("text_origin", "period_group", "source"):
        tab = rep["by_source"].get(attr) or {}
        cols = sorted({c for d in tab.values() for c in d})
        L += [f"## Accepted records by {attr.replace('_', ' ')}", ""]
        L += _table(["task · method · route"] + cols, [[k] + [d.get(c, "") for c in cols] for k, d in tab.items()])
    L += ["## Sizes of accepted records (words; p10 / median / p90)", ""]
    rows = []
    for k, d in rep["sizes"].items():
        f = lambda m: (f"{d[m]['p10']} / {d[m]['median']:g} / {d[m]['p90']}" if m in d else "")   # noqa: E731
        rows.append([k, d["input_words"]["n"], f("input_words"), f("target_words"), f("target_items")])
    L += _table(["task · route", "n", "input words", "target words", "target items"], rows)
    L += ["## Rejection reasons", ""]
    for task, reasons in rep["rejections"].items():
        L += [f"* **{task}**"] + [f"  * {n} × {p}" for p, n in reasons]
    L += [""]
    if rep.get("comparison"):
        c = rep["comparison"]
        L += ["## Comparison runs (alternative teachers)", "",
              f"{c['totals']['records']} records: {c['totals']['accepted']} accepted. Paired with the primary record "
              "of the same instance: " + "; ".join(f"{k}: {v}" for k, v in c["pairs"].items()) + ".", ""]
        L += _records_md(c["records"])
    if rep["teacher"]:
        L += ["## Teacher usage", ""]
        for run, d in rep["teacher"].items():
            L += [f"### {run}", ""]
            L += _table(["task", "jobs", "attempts", "attempts per job", "outcomes", "prompt tok", "completion tok"],
                        [[t, x["jobs"], x["attempts"], x["attempts_per_job"], x["outcomes"], x["prompt_tokens"],
                          x["completion_tokens"]] for t, x in d["tasks"].items()])
            L += _table(["profile", "requests", "ok", "busy h", "requests / h", "GPUs", "GPU-s / 1k"],
                        [[p, x["requests"], x["ok"], x["busy_hours"], x["requests_per_hour"], x["gpus"], x["gpu_s_per_1k"]]
                         for p, x in d["throughput"].items()])
            for t, x in d["tasks"].items():
                if x["retry_reasons"]:
                    L += [f"* **{t}** retried because: " + "; ".join(f"{n} × {p}" for p, n in x["retry_reasons"])]
            L += [""]
    L += ["## Exclusions (independent check)", ""]
    for run, x in rep["exclusions"].items():
        state = "FAILED" if x["fatal"] else ("complete" if x["complete"] else "incomplete")
        L += [f"* **{run}** ({x['mode']}): {state}. {x['documents']} source documents, roles {x.get('roles')}; "
              f"violations: {len(x['violations'])}; unknown documents: {len(x['unknown'])}"]
        L += [f"  * {p}" for p in x["problems"]]
        L += [f"  * violation: `{v['doc_id']}` ({', '.join(v['roles'])}): {v['reason']}" for v in x["violations"][:20]]
    L += ["", "## Reuse of sources (primary runs)", ""]
    u = rep["reuse"]
    L += [f"* {u['accepted_records']} accepted records rest on {u['distinct_main_documents']} distinct main documents "
          f"and {u['distinct_main_spans']} distinct main spans.",
          f"* Documents by the number of tasks using them: {u['documents_by_number_of_tasks']}.",
          f"* Main spans repeated within a task: {u['spans_repeated_within_a_task']}; across routes of a task: "
          f"{u['spans_repeated_across_routes_of_a_task']}.", "", "## Licences (most restrictive source)", ""]
    cols = list(REDISTRIBUTION_ORDER)
    L += _table(["task"] + cols, [[t] + [d.get(c, "") for c in cols] for t, d in rep["licences"].items()] +
                [["**total**"] + [rep["licences_total"].get(c, "") for c in cols]])
    return "\n".join(L)


def _jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_report(run_dirs: list[str], out: str | Path, gpus: dict[str, float] | None = None, per_cell: int = 1,
                 dataset_dir: Path | None = None, comparison_dirs: list[str] | None = None,
                 export_dir: str | Path | None = None, pairs_per_task: int = 15) -> dict:
    runs = [load_run(d) for d in run_dirs]
    comparison = [load_run(d) for d in comparison_dirs or []]
    export_dir = Path(export_dir) if export_dir else None
    export = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8")) if export_dir else None
    rep = analyse(runs, gpus, dataset_dir, comparison, export)
    if export_dir:
        rep["presentation"] = export_stats(export_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
    (out / "report.md").write_text(report_md(rep), encoding="utf-8")
    sample = inspection_sample(runs, per_cell, export_dir=export_dir)
    (out / "inspect.md").write_text(inspection_md(sample), encoding="utf-8")
    _jsonl(out / "inspect.jsonl", sample)
    if comparison:
        pairs = comparison_sample(runs, comparison, pairs_per_task)
        (out / "compare.md").write_text(comparison_md(pairs), encoding="utf-8")
        _jsonl(out / "compare.jsonl", pairs)
    return rep


# ---------------------------------------------------------------- silver morphology against gold

def morph_agreement(records: list[dict], pool, max_examples: int = 15) -> dict:
    """Teacher-route morphology records on UD sentences (pilot_morph_check.yaml) compared with the
    treebank annotation of the same tokens: token coverage, UPOS and lemma accuracy (lemma_convention
    ud: the treebank lemma; dictionary: its modern lemma), and the requested features of the
    selected word. Records whose instance is not a UD span are left out. Accuracies are
    conditional on acceptance (`acceptance`: accepted records of all, the rest by status in
    `records`). The selected word is matched by its span. For features "all" (#52): exact match
    of the whole feature set and micro precision / recall / F1 of (feature, value) pairs, so a
    spurious feature counts as an error (`features_all`); `feature_accuracy` is over the
    explicitly requested features only."""
    from .det.morph_eval import _prf, feature_scores
    from .det.morphology import UdAnnotation
    from .interfaces import Reject
    gold_gen = UdAnnotation(pool)
    per = defaultdict(lambda: {"records": Counter(), "tokens": 0, "matched": 0, "upos_ok": 0, "upos_n": 0,
                               "upos_ok_nopunct": 0, "upos_n_nopunct": 0, "lemma_ok": 0, "lemma_ok_ci": 0,
                               "lemma_n": 0, "feat_ok": 0, "feat_n": 0, "word_all_ok": 0, "words": 0,
                               "all_words": 0, "all_exact": 0, "all_tp": 0, "all_fp": 0, "all_fn": 0,
                               "upos_confusions": Counter(), "lemma_errors": [], "feat_errors": Counter()})
    for r in records:
        if (r.get("generation") or {}).get("route") != "teacher":
            continue
        p = per[r["task_id"]]
        st = _status(r)
        p["records"][st] += 1
        if st != "accepted":
            continue
        try:
            gold = gold_gen.target(r)
        except Reject as e:
            p["records"]["no_gold:" + str(e)[:40]] += 1
            continue
        g_by = {(t["start"], t["end"]): t for t in gold["tokens"]}
        p["tokens"] += len(gold["tokens"])
        for t in r["target"]["tokens"]:
            g = g_by.get((t["start"], t["end"]))
            if g is None:
                continue
            p["matched"] += 1
            p["upos_n"] += 1
            p["upos_ok"] += t["upos"] == g["upos"]
            if g["upos"] != "PUNCT":
                p["upos_n_nopunct"] += 1
                p["upos_ok_nopunct"] += t["upos"] == g["upos"]
            if t["upos"] != g["upos"]:
                p["upos_confusions"][f"{g['upos']}→{t['upos']}"] += 1
            if "lemma" in g and "lemma" in t:
                p["lemma_n"] += 1
                p["lemma_ok"] += t["lemma"] == g["lemma"]
                p["lemma_ok_ci"] += t["lemma"].lower() == g["lemma"].lower()
                if t["lemma"].lower() != g["lemma"].lower() and len(p["lemma_errors"]) < max_examples:
                    p["lemma_errors"].append(f"{t['form']}: {g['lemma']} → {t['lemma']}")
        t_by = {(t["start"], t["end"]): t for t in r["target"]["tokens"]}
        req = r["parameters"].get("features")
        for k in gold.get("selected") or []:
            g = gold["tokens"][k]
            t = t_by.get((g["start"], g["end"])) or {}       # the selected word, matched by its span
            if "feats" not in g:
                continue
            p["words"] += 1
            all_ok = True
            if req == ["all"]:
                # every feature the word has: spurious features count as well as missing ones
                sc = feature_scores(t.get("feats") or {}, g["feats"])
                p["all_words"] += 1
                p["all_exact"] += sc["exact"]
                for x in ("tp", "fp", "fn"):
                    p["all_" + x] += sc[x]
                all_ok = sc["exact"]
                for f in sorted(set(g["feats"]) | set(t.get("feats") or {})):
                    if g["feats"].get(f) != (t.get("feats") or {}).get(f):
                        p["feat_errors"][f"{f}: {g['feats'].get(f)}→{(t.get('feats') or {}).get(f)}"] += 1
                p["word_all_ok"] += all_ok
                continue
            for f, v in g["feats"].items():
                p["feat_n"] += 1
                got = (t.get("feats") or {}).get(f)
                if got == v:
                    p["feat_ok"] += 1
                else:
                    all_ok = False
                    p["feat_errors"][f"{f}: {v}→{got}"] += 1
            p["word_all_ok"] += all_ok

    def rate(a, b):
        return round(a / b, 4) if b else None
    out = {}
    for tid, p in sorted(per.items()):
        out[tid] = {"records": dict(p["records"]), "gold_tokens": p["tokens"],
                    "token_coverage": rate(p["matched"], p["tokens"]),
                    "upos_accuracy": rate(p["upos_ok"], p["upos_n"]),
                    "upos_accuracy_without_punct": rate(p["upos_ok_nopunct"], p["upos_n_nopunct"]),
                    "lemma_accuracy": rate(p["lemma_ok"], p["lemma_n"]),
                    "lemma_accuracy_ignoring_case": rate(p["lemma_ok_ci"], p["lemma_n"]),
                    "acceptance": rate(p["records"]["accepted"], sum(p["records"].values())),
                    "feature_accuracy": rate(p["feat_ok"], p["feat_n"]),
                    "features_all": {"words": p["all_words"], "exact_set": rate(p["all_exact"], p["all_words"]),
                                     **_prf(p["all_tp"], p["all_fp"], p["all_fn"])},
                    "words_with_all_features_right": rate(p["word_all_ok"], p["words"]),
                    "upos_confusions": p["upos_confusions"].most_common(12),
                    "feature_errors": p["feat_errors"].most_common(12),
                    "lemma_error_examples": p["lemma_errors"]}
    return out
