"""Pilot analysis (#8): what a set of generation runs produced, what it cost, and a stratified
sample to inspect by hand.

    czech-gen report RUN_DIR ... --out REPORT_DIR [--gpus PROFILE=N ...] [--per-cell K]

Reads run directories read-only (instances, records, the teacher ledger and the #5 runner
results) and the source dataset, and writes:

    report.json     every table below, machine-readable
    report.md       the same as Markdown tables (aggregates only, no source text)
    inspect.md      the stratified inspection sample (source text: keep it with the data)
    inspect.jsonl   the same records, for annotation

Tables:
* records by task x method x route x status, and by the main source's text origin, period
  group, period, source and genre;
* rejection reasons (normalized: numbers and quoted strings replaced) per task;
* input and target sizes (words) per task: median and 10th / 90th percentile;
* parameters: the share of each sampled value per task, so a configured choice that never
  shows up stands out;
* teacher usage per task: jobs, attempts, outcomes per attempt, why attempts were retried,
  tokens, the diagnostic notes, and the runner's busy time, requests per hour and GPU-seconds
  per 1,000 requests (with --gpus);
* exclusions, checked independently: every source document of every instance and record is
  looked up in the dataset's split files; it must be in an allowed split and pass the run's
  exclusion manifest;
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

def analyse(runs: list[dict], gpus: dict[str, float] | None = None, dataset_dir: Path | None = None) -> dict:
    gpus = gpus or {}
    recs = [(run["name"], r) for run in runs for r in run["records"]]
    rep: dict = {"runs": [], "records": {}, "by_source": {}, "rejections": {}, "sizes": {},
                 "parameters": {}, "teacher": {}, "exclusions": {}, "reuse": {}, "licences": {}}

    for run in runs:
        prov = run["meta"].get("provenance") or {}
        rep["runs"].append({"name": run["name"], "path": run["path"], "fingerprint": run["meta"].get("fingerprint"),
                            "mode": (run["meta"].get("config") or {}).get("mode"),
                            "dataset_version": prov.get("dataset_version"),
                            "exclusions": (prov.get("exclusions") or {}).get("origin"),
                            "exclusions_sha256": (prov.get("exclusions") or {}).get("sha256"),
                            "instances": len(run["instances"]), "records": len(run["records"])})

    # -- records by task x method x route x status; and by source attributes
    cnt = Counter()
    by_src = defaultdict(Counter)
    for _, r in recs:
        g = r.get("generation") or {}
        key = (r["task_id"], g.get("method"), _route(r))
        cnt[key + (_status(r),)] += 1
        if _status(r) == "accepted":
            s = _main_source(r)
            for attr, val in (("text_origin", s.get("text_origin")), ("period_group", period_group(s.get("period"))),
                              ("period", s.get("period")), ("source", s.get("source")), ("genre", s.get("genre"))):
                by_src[attr][key + (val,)] += 1
    rows = defaultdict(lambda: Counter())
    for (t, m, rt, st), n in cnt.items():
        rows[(t, m, rt)][st] += n
    rep["records"] = [{"task": t, "method": m, "route": rt, **dict(c),
                       "acceptance": round(c["accepted"] / max(1, sum(c.values())), 4)}
                      for (t, m, rt), c in sorted(rows.items())]
    for attr, c in by_src.items():
        table = defaultdict(dict)
        for (t, m, rt, val), n in c.items():
            table[f"{t} · {m} · {rt}"][str(val)] = n
        rep["by_source"][attr] = dict(sorted(table.items()))

    # instances without a record (open teacher jobs, skipped by the generator)
    have = {r["instance_id"] for _, r in recs}
    open_inst = Counter(i["task_id"] for run in runs for i in run["instances"] if i["instance_id"] not in have)
    rep["instances_without_record"] = dict(sorted(open_inst.items()))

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

    rep["teacher"] = _teacher(runs, gpus)
    rep["exclusions"] = _exclusions(runs, dataset_dir)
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
    rep["totals"] = {"accepted": sum(1 for _, r in recs if _status(r) == "accepted"),
                     "rejected": sum(1 for _, r in recs if _status(r) == "rejected"),
                     "skipped": sum(1 for _, r in recs if _status(r) == "skipped"),
                     "records": len(recs)}
    return rep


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
            g = gpus.get(name)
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


def _exclusions(runs: list[dict], dataset_dir: Path | None) -> dict:
    from .pool import DATASET_DIR as DEFAULT_DIR
    out = {}
    for run in runs:
        prov = run["meta"].get("provenance") or {}
        ex = prov.get("exclusions") or {}
        version = prov.get("dataset_version")
        root = (dataset_dir or DEFAULT_DIR) / version if version else None
        refs = defaultdict(set)              # doc_id -> roles
        for obj in run["instances"] + run["records"]:
            for s in obj.get("sources", []):
                refs[s["doc_id"]].add(s.get("role"))
        res = {"documents": len(refs), "manifest": ex.get("origin"), "fixture": ex.get("fixture"),
               "allowed_splits": prov.get("splits"), "violations": [], "unknown": []}
        if ex.get("fixture") or not ex.get("origin") or root is None or not root.exists():
            res["checked"] = False
            out[run["name"]] = res
            continue
        excl = Exclusions.load(ex["origin"])
        if excl.sha256 != ex.get("sha256"):
            res["violations"].append(f"the exclusion manifest changed since the run (sha {ex.get('sha256')})")
        meta = _dataset_index(root, set(refs))
        bad, unknown = check_documents(refs, meta, excl, prov.get("splits") or [])
        res["violations"] += bad
        res["unknown"] = unknown
        res["checked"] = True
        res["roles"] = dict(Counter(r or "?" for roles in refs.values() for r in roles))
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

def inspection_sample(runs: list[dict], per_cell: int = 3, seed: int = 8) -> list[dict]:
    """Up to per_cell records per (task, route, status, period group), accepted and rejected,
    seeded. Rejected records keep the teacher output and the problems."""
    cells = defaultdict(list)
    for run in runs:
        for r in run["records"]:
            s = _main_source(r)
            cells[(r["task_id"], _route(r), _status(r), period_group(s.get("period")) or "?")].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(cells):
        rs = sorted(cells[key], key=lambda r: r["record_id"])
        rng.shuffle(rs)
        out.extend(rs[:per_cell])
    return out


def _clip(s: str, n: int = 1500) -> str:
    return s if len(s) <= n else s[:n] + f" … [{len(s) - n} more characters]"


def inspection_md(sample: list[dict]) -> str:
    lines = ["# Pilot inspection sample (#8)", "",
             "Stratified by task, route, status and period group. Source text: internal, do not commit.", ""]
    for i, r in enumerate(sample, 1):
        s = _main_source(r)
        g = r.get("generation") or {}
        v = r.get("validation") or {}
        lines += [f"## {i}. {r['task_id']} · {_route(r)} · {_status(r)}", "",
                  f"- record `{r['record_id']}`",
                  f"- source `{s.get('doc_id')}` ({s.get('source')}, {s.get('period')}, {s.get('genre')}, "
                  f"{s.get('text_origin')})",
                  f"- generator {g.get('generator')} v{g.get('generator_version')} ({g.get('method')}"
                  f"{', ' + g['model'] if g.get('model') else ''})",
                  f"- parameters `{json.dumps(r.get('parameters'), ensure_ascii=False)}`"]
        if v.get("problems"):
            lines.append(f"- problems: {'; '.join(map(str, v['problems']))}")
        lines += ["- verdict: ☐ correct ☐ minor issue ☐ wrong ☐ false rejection — note:", "",
                  "**Input**", "", "```", _clip(json.dumps(r.get("input"), ensure_ascii=False, indent=1)), "```", "",
                  "**Target**" if r.get("target") is not None else "**Candidate (rejected)**", "", "```",
                  _clip(json.dumps(r.get("target") if r.get("target") is not None else v.get("candidate"),
                                   ensure_ascii=False, indent=1)), "```", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- Markdown report

def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join("" if x is None else str(x) for x in row) + " |" for row in rows]
    return out + [""]


def report_md(rep: dict) -> str:
    L = ["# Pilot generation report (#8)", "", "Generated by `czech-gen report`; aggregates only.", "", "## Runs", ""]
    L += _table(["run", "mode", "dataset", "exclusions", "instances", "records"],
                [[r["name"], r["mode"], r["dataset_version"], r["exclusions"], r["instances"], r["records"]]
                 for r in rep["runs"]])
    t = rep["totals"]
    L += [f"**Totals:** {t['records']} records: {t['accepted']} accepted, {t['rejected']} rejected, "
          f"{t['skipped']} skipped.", "", "## Records by task, method and route", ""]
    L += _table(["task", "method", "route", "accepted", "rejected", "skipped", "acceptance"],
                [[r["task"], r["method"], r["route"], r.get("accepted", 0), r.get("rejected", 0), r.get("skipped", 0),
                  f"{r['acceptance']:.1%}"] for r in rep["records"]])
    if rep.get("instances_without_record"):
        L += ["Instances without a record (open teacher jobs or not yet generated): " +
              ", ".join(f"{k} {v}" for k, v in rep["instances_without_record"].items()), ""]
    for attr in ("text_origin", "period_group", "source"):
        tab = rep["by_source"].get(attr) or {}
        cols = sorted({c for d in tab.values() for c in d})
        L += [f"## Accepted records by {attr.replace('_', ' ')}", ""]
        L += _table(["task · method · route"] + cols, [[k] + [d.get(c, "") for c in cols] for k, d in tab.items()])
    L += ["## Sizes of accepted records (words; p10 / median / p90)", ""]
    rows = []
    for k, d in rep["sizes"].items():
        f = lambda m: (f"{d[m]['p10']} / {d[m]['median']:g} / {d[m]['p90']}" if m in d else "")
        rows.append([k, d["input_words"]["n"], f("input_words"), f("target_words"), f("target_items")])
    L += _table(["task · route", "n", "input words", "target words", "target items"], rows)
    if rep.get("empty_or_unchanged"):
        L += ["Accepted records with an empty or no-change target: " +
              ", ".join(f"{k} {v}" for k, v in rep["empty_or_unchanged"].items()), ""]
    L += ["## Rejection reasons", ""]
    for task, reasons in rep["rejections"].items():
        L += [f"* **{task}**"] + [f"  * {n} × {p}" for p, n in reasons]
    L += [""]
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
        nv = len(x["violations"])
        L += [f"* **{run}**: {x['documents']} source documents, roles {x.get('roles')}; checked: {x.get('checked')}; "
              f"violations: {nv}; unknown documents: {len(x['unknown'])}"]
    L += ["", "## Reuse of sources", ""]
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


def write_report(run_dirs: list[str], out: str | Path, gpus: dict[str, float] | None = None, per_cell: int = 3,
                 dataset_dir: Path | None = None) -> dict:
    runs = [load_run(d) for d in run_dirs]
    rep = analyse(runs, gpus, dataset_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
    (out / "report.md").write_text(report_md(rep), encoding="utf-8")
    sample = inspection_sample(runs, per_cell)
    (out / "inspect.md").write_text(inspection_md(sample), encoding="utf-8")
    with open(out / "inspect.jsonl", "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rep


# ---------------------------------------------------------------- silver morphology against gold

def morph_agreement(records: list[dict], pool, max_examples: int = 15) -> dict:
    """Teacher-route morphology records on UD sentences (pilot_morph_check.yaml) compared with the
    treebank annotation of the same tokens: token coverage, UPOS and lemma accuracy (lemma_convention
    ud: the treebank lemma; dictionary: its modern lemma), and the requested features of the
    selected word. Records whose instance is not a UD span are left out."""
    from .det.morphology import UdAnnotation
    from .interfaces import Reject
    gold_gen = UdAnnotation(pool)
    per = defaultdict(lambda: {"records": Counter(), "tokens": 0, "matched": 0, "upos_ok": 0, "upos_n": 0,
                               "upos_ok_nopunct": 0, "upos_n_nopunct": 0, "lemma_ok": 0, "lemma_ok_ci": 0,
                               "lemma_n": 0, "feat_ok": 0, "feat_n": 0, "word_all_ok": 0, "words": 0,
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
        for k in gold.get("selected") or []:
            g, t = gold["tokens"][k], r["target"]["tokens"][k] if k < len(r["target"]["tokens"]) else {}
            if "feats" not in g:
                continue
            p["words"] += 1
            all_ok = True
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
                    "feature_accuracy": rate(p["feat_ok"], p["feat_n"]),
                    "words_with_all_features_right": rate(p["word_all_ok"], p["words"]),
                    "upos_confusions": p["upos_confusions"].most_common(12),
                    "feature_errors": p["feat_errors"].most_common(12),
                    "lemma_error_examples": p["lemma_errors"]}
    return out
