"""Teacher selection report (#6, docs/teachers.md).

Reads, per evaluated configuration `<cfg>` of a run directory (scripts/run_teachers.sh):

* `results/<cfg>.json`: `czech-bench score` output with the judge metrics merged
  (`judge-score --results`);
* `predictions/<cfg>.jsonl`: the exported runner records (status, finish reason, usage);
* `runs/<cfg>/run.json`: the runner sessions (wall time of the benchmark run);
* `servers/<server>.json`: the serving configuration (GPUs, tensor parallelism, vLLM version).

and writes one Markdown report. The rules of `report.compare` hold: incompatible metrics are
never averaged; tasks are ranked by their strict primary metric only when every configuration
was scored on identical cases; judge metrics are shown side by side and only for complete
judgements of the same judge configuration. The only summaries are mean ranks (over all
reference tasks, per task family, and per period group), each with the tasks it covers.

Throughput and cost are measured on the benchmark run itself: one replica per configuration at
the runner concurrency, all 1,095 requests (prompt lengths and output budgets of the benchmark).
GPU-seconds per 1,000 requests = wall time × GPUs / requests × 1,000.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .judge import JUDGES, TASK_JUDGE, parse_judgement, judge_scores
from .report import _f, _judge_tasks, _primary_value, comparable_tasks

FAMILIES = {"corr": "correction", "seg": "reordering", "morph": "morphology", "cls": "classification",
            "tr": "translation", "ext": "extraction", "ret": "retrieval", "sem": "claim verification",
            "sum": "summarization", "hist": "modernization"}
PERIODS = ("contemporary", "historical")
# judge metrics grouped by the property the issue asks about
JUDGE_PROPERTIES = {
    "sum.abstractive": {"factual fidelity": ["faithful", "hallucination_rate", "claim_precision"],
                        "completeness": ["no_omission", "omissions"],
                        "language quality": ["language_errors_per_100w"]},
    "hist.modernize": {"factual fidelity": ["meaning_preserved", "meaning_errors"],
                       "task (light modernization)": ["no_archaism_left", "archaisms_left_per_100w",
                                                      "unnecessary_changes"],
                       "language quality": ["language_errors_per_100w"]},
}
LOWER_BETTER = {"hallucination_rate", "omissions", "language_errors_per_100w", "meaning_errors",
                "archaisms_left_per_100w", "unnecessary_changes"}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_entry(run_dir: Path, cfg: str) -> dict:
    """Everything the report needs about one configuration."""
    res = json.loads((run_dir / "results" / f"{cfg}.json").read_text(encoding="utf-8"))
    preds = _read_jsonl(run_dir / "predictions" / f"{cfg}.jsonl")
    run = json.loads((run_dir / "runs" / cfg / "run.json").read_text(encoding="utf-8"))
    sp = run_dir / "servers" / f"{cfg}.json"                  # written per configuration run
    if not sp.exists():
        sp = run_dir / "servers" / f"{cfg.split('.')[0]}.json"
    server = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    return {"name": cfg, "results": res, "predictions": preds, "run": run, "server": server}


def run_stats(e: dict) -> dict:
    """Status counts, token usage and throughput of a configuration's benchmark run."""
    preds = e["predictions"]
    n = len(preds)
    st = Counter(p.get("status") for p in preds)
    us = [p.get("usage") or {} for p in preds]

    def mean(k):
        v = [u[k] for u in us if u.get(k) is not None]
        return sum(v) / len(v) if v else None

    gen = sum(u.get("completion_tokens") or 0 for u in us)
    sessions = e["run"].get("sessions", [])
    wall = sum(s.get("wall_s") or 0 for s in sessions)
    sent = sum(s.get("sent") or 0 for s in sessions)
    tp = int(e["server"].get("tp") or 1)
    empty = sum(1 for p in preds if p.get("status") in ("ok", "truncated") and not (p.get("output") or "").strip())
    settings = preds[0].get("settings", {}) if preds else {}
    return {
        "n": n, "ok": st.get("ok", 0), "truncated": st.get("truncated", 0), "failed": st.get("failed", 0),
        "empty_output": empty,
        "truncated_rate": st.get("truncated", 0) / n if n else None,
        "failed_rate": st.get("failed", 0) / n if n else None,
        "prompt_tokens_mean": mean("prompt_tokens"), "completion_tokens_mean": mean("completion_tokens"),
        "reasoning_tokens_mean": mean("reasoning_tokens"),
        "output_chars_mean": sum(len(p.get("output") or "") for p in preds) / n if n else None,
        "wall_s": wall, "sent": sent, "gpus": tp,
        "completed_per_s": (st.get("ok", 0) + st.get("truncated", 0)) / wall if wall and sent == n else None,
        "gen_tokens_per_s": gen / wall if wall and sent == n else None,
        "gpu_s_per_1k": wall * tp / n * 1000 if wall and sent == n else None,
        "model": settings.get("model"), "generation": settings.get("generation"),
        "reasoning": settings.get("reasoning"), "chat_template_kwargs": settings.get("chat_template_kwargs"),
        "vllm": e["server"].get("vllm_version"), "gpu": e["server"].get("gpu"),
    }


def _ranks(entries: list[dict], tasks: list[str], key) -> dict[str, list[float]]:
    """Per configuration, its rank on each task (1 = best; ties share the mean rank). `key(entry,
    tid)` gives the value or None (not ranked on that task)."""
    ranks: dict[str, list[float]] = {e["name"]: [] for e in entries}
    for tid in tasks:
        better = entries[0]["results"]["summary"]["tasks"][tid]["better"]
        scored = [(key(e, tid), e["name"]) for e in entries]
        scored = [(v, m) for v, m in scored if v is not None]
        if len(scored) < 2:
            continue
        order = sorted(scored, key=lambda x: -x[0] if better == "higher" else x[0])
        for v, m in order:
            tied = [j for j, (w, _) in enumerate(order) if w == v]
            ranks[m].append(sum(tied) / len(tied) + 1)
    return ranks


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _period_value(e: dict, tid: str, group: str):
    t = e["results"]["summary"]["tasks"][tid]
    g = ((t.get("by") or {}).get("period_group") or {}).get(group)
    return None if g is None else g.get(t["primary"])


def pareto(points: dict[str, tuple[float, float]]) -> set[str]:
    """Names not dominated in (rank ↓, cost ↓)."""
    out = set()
    for m, (r, c) in points.items():
        if not any((r2 <= r and c2 <= c) and (r2 < r or c2 < c) for m2, (r2, c2) in points.items() if m2 != m):
            out.add(m)
    return out


def teacher_report(entries: list[dict]) -> tuple[str, dict]:
    versions = {e["results"].get("benchmark_version") for e in entries}
    if len(versions) != 1:
        raise ValueError(f"results of different benchmark versions: {sorted(map(str, versions))}")
    names = [e["name"] for e in entries]
    stats = {e["name"]: run_stats(e) for e in entries}
    common, excluded = comparable_tasks([e["results"] for e in entries])
    ref_tasks = [t for t in common if entries[0]["results"]["summary"]["tasks"][t].get("primary") not in (None, "judge")]
    head = "| | " + " | ".join(names) + " |"
    sep = "|---|" + "---:|" * len(names)
    L = [f"# Teacher selection — benchmark {versions.pop()}", ""]
    summary: dict = {"configs": {}, "tasks": ref_tasks, "excluded": excluded}

    # ---- configurations, validity, tokens, throughput
    L += ["## Configurations, validity, tokens and throughput", "",
          "| config | model | requests | format valid % (all) | truncated % | failed | empty | prompt tok | "
          "completion tok | reasoning tok | output chars | completed/s | gen tok/s | GPUs | GPU-s / 1k req |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in entries:
        s, o = stats[e["name"]], e["results"]["summary"]["overall"]
        L.append(f"| {e['name']} | {s['model']} | {s['n']} | {_f(o['format_valid'], True)} | "
                 f"{_f(s['truncated_rate'], True)} | {s['failed']} | {s['empty_output']} | "
                 f"{_f(s['prompt_tokens_mean'])} | {_f(s['completion_tokens_mean'])} | "
                 f"{_f(s['reasoning_tokens_mean'])} | {_f(s['output_chars_mean'])} | {_f(s['completed_per_s'])} | "
                 f"{_f(s['gen_tokens_per_s'])} | {s['gpus']} | {_f(s['gpu_s_per_1k'])} |")
    L += ["", "Means per request over all 1,095 requests (main cases and format variants). Completion tokens "
          "include reasoning tokens where the server reports them separately; for servers that do not, the "
          "reasoning column is empty and the completion tokens still count every generated token.", ""]

    # ---- overall ranking
    ranks = _ranks(entries, ref_tasks, lambda e, t: _primary_value(e["results"]["summary"]["tasks"][t]))
    L += ["## Reference-based tasks (strict primary metric)", "",
          "| task | metric | " + " | ".join(names) + " |", "|---|---|" + "---:|" * len(names)]
    for tid in ref_tasks:
        ts = [e["results"]["summary"]["tasks"][tid] for e in entries]
        arrow = {"higher": "↑", "lower": "↓"}[ts[0]["better"]]
        L.append(f"| {tid} | {ts[0]['primary']}{arrow} | " + " | ".join(_f(_primary_value(t)) for t in ts) + " |")
    L.append(f"| **mean rank** ({len(ref_tasks)} tasks) | | " +
             " | ".join(_f(_mean(ranks[m])) for m in names) + " |")
    L += ["", "Rank 1 = best. 95 % bootstrap intervals are in the per-configuration reports; differences "
          "smaller than about half the interval width are not meaningful.", ""]
    if excluded:
        L += ["Not compared: " + "; ".join(f"{t} ({w})" for t, w in excluded.items()) + ".", ""]

    # ---- lenient (diagnostic): the parse of the intended answer when the format is not followed
    lranks = _ranks(entries, ref_tasks, lambda e, t: _primary_value(e["results"]["summary"]["tasks"][t], "lenient"))
    L += ["### Lenient scores (diagnostic)", "",
          "The lenient parser reads the intended answer of an output that breaks the requested format "
          "(e.g. `[A]: relevantní` for `A: relevantní`). It shows the task skill apart from format compliance; "
          "the strict score above is the benchmark result.", "",
          "| task | metric | " + " | ".join(names) + " |", "|---|---|" + "---:|" * len(names)]
    for tid in ref_tasks:
        ts = [e["results"]["summary"]["tasks"][tid] for e in entries]
        L.append(f"| {tid} | {ts[0]['primary']} | " + " | ".join(_f(_primary_value(t, "lenient")) for t in ts) + " |")
    L += [f"| **mean rank (lenient)** | | " + " | ".join(_f(_mean(lranks[m])) for m in names) + " |", ""]

    # ---- per family
    fams: dict[str, list[str]] = {}
    for t in ref_tasks:
        fams.setdefault(t.split(".")[0], []).append(t)
    L += ["## Mean rank per task family", "", "| family | tasks | " + " | ".join(names) + " |",
          "|---|---|" + "---:|" * len(names)]
    fam_ranks = {}
    for fam, ts in fams.items():
        r = _ranks(entries, ts, lambda e, t: _primary_value(e["results"]["summary"]["tasks"][t]))
        fam_ranks[fam] = {m: _mean(r[m]) for m in names}
        L.append(f"| {FAMILIES.get(fam, fam)} | {', '.join(t.split('.', 1)[1] for t in ts)} | " +
                 " | ".join(_f(fam_ranks[fam][m]) for m in names) + " |")
    L.append("")

    # ---- contemporary vs historical
    per_tasks = [t for t in ref_tasks
                 if all(_period_value(e, t, g) is not None for e in entries for g in PERIODS)]
    L += ["## Contemporary versus historical Czech", "",
          "Strict primary metric on the main cases of each period group (historical = before 1945, "
          "contemporary = from 1990; 1945–1989 is left out here). Mean ranks are computed within each group.", "",
          "| task | metric | group | " + " | ".join(names) + " |", "|---|---|---|" + "---:|" * len(names)]
    for tid in per_tasks:
        t0 = entries[0]["results"]["summary"]["tasks"][tid]
        for g in PERIODS:
            n = ((t0.get("by") or {}).get("period_group") or {}).get(g, {}).get("n")
            L.append(f"| {tid} | {t0['primary']} | {g} (n={n}) | " +
                     " | ".join(_f(_period_value(e, tid, g)) for e in entries) + " |")
    per_ranks = {}
    for g in PERIODS:
        r = _ranks(entries, per_tasks, lambda e, t, g=g: _period_value(e, t, g))
        per_ranks[g] = {m: _mean(r[m]) for m in names}
        L.append(f"| **mean rank** | | {g} | " + " | ".join(_f(per_ranks[g][m]) for m in names) + " |")
    L.append("")

    # ---- judge tasks
    jtasks = [t for t in common if entries[0]["results"]["summary"]["tasks"][t].get("primary") == "judge"]
    if jtasks:
        cfgs = {json.dumps(((e["results"].get("judge") or {}).get("judge_config") or {}).get("runs"), sort_keys=True)
                for e in entries}
        L += ["## Open-ended tasks (LLM judge)", ""]
        if len(cfgs) > 1 or any(((e["results"].get("judge") or {}).get("judge_config") or {}).get("mixed")
                                for e in entries):
            L += ["The configurations were judged with different or mixed judge settings; not compared.", ""]
        else:
            L += ["Error annotations of the validated judge (docs/teachers.md, \"Judge\"); invalid model outputs "
                  "count as failures in the binary metrics. Not ranked.", "",
                  "| task | property | metric | " + " | ".join(names) + " |", "|---|---|---|" + "---:|" * len(names)]
            for tid in jtasks:
                js = [_judge_tasks(e["results"]).get(tid) for e in entries]
                for prop, ms in JUDGE_PROPERTIES.get(tid, {}).items():
                    for m in ms:
                        vals = ["–" if not j else ("incomplete" if not j["complete"] else _f(j["metrics"].get(m)))
                                for j in js]
                        L.append(f"| {tid} | {prop} | {m}{'↓' if m in LOWER_BETTER else '↑'} | " + " | ".join(vals) + " |")
                ts = [e["results"]["summary"]["tasks"][tid] for e in entries]
                for k in sorted(ts[0].get("constraints", {})):
                    L.append(f"| {tid} | instruction adherence | {k} % | " +
                             " | ".join(_f(t["constraints"].get(k), True) for t in ts) + " |")
                L.append(f"| {tid} | instruction adherence | format valid % | " +
                         " | ".join(_f(t["format_valid"], True) for t in ts) + " |")
                for k in ("copied_input", "changed_chars", "words"):
                    if ts[0]["strict"].get(k) is not None:
                        L.append(f"| {tid} | doing too little | {k} | " +
                                 " | ".join(_f(t["strict"].get(k)) for t in ts) + " |")
            L.append("")

    # ---- instruction adherence: format validity per task and robustness to the rendering
    L += ["## Instruction adherence: format validity", "",
          "Format-valid share of the main cases per task, and of the paired format variants (other renderings "
          "of the same cases).", "", "| task | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for tid in common:
        ts = [e["results"]["summary"]["tasks"][tid] for e in entries]
        L.append(f"| {tid} | " + " | ".join(_f(t["format_valid"], True) for t in ts) + " |")
    var = []
    for e in entries:
        n = v = 0
        for t in e["results"]["summary"]["tasks"].values():
            for fr in (t.get("format_robustness") or {}).values():
                n += fr["n"]
                v += fr["format_valid"] * fr["n"]
        var.append(v / n if n else None)
    L += [f"| format variants (all) | " + " | ".join(_f(x, True) for x in var) + " |", ""]

    # ---- quality vs cost
    pts = {m: (_mean(ranks[m]), stats[m]["gpu_s_per_1k"]) for m in names
           if ranks[m] and stats[m]["gpu_s_per_1k"] is not None}
    front = pareto(pts)
    L += ["## Quality versus generation cost", "",
          "| config | mean rank | GPU-s / 1k req | completion tok / req | on the Pareto front |",
          "|---|---:|---:|---:|---|"]
    for m in sorted(names, key=lambda m: (_mean(ranks[m]) or 99)):
        L.append(f"| {m} | {_f(_mean(ranks[m]))} | {_f(stats[m]['gpu_s_per_1k'])} | "
                 f"{_f(stats[m]['completion_tokens_mean'])} | {'yes' if m in front else ''} |")
    L.append("")
    for m in names:
        summary["configs"][m] = {"stats": stats[m], "mean_rank": _mean(ranks[m]),
                                 "mean_rank_lenient": _mean(lranks[m]),
                                 "family_rank": {f: fam_ranks[f][m] for f in fam_ranks},
                                 "period_rank": {g: per_ranks[g][m] for g in per_ranks},
                                 "pareto": m in front}
    return "\n".join(L), summary


# ----------------------------------------------------------------------------- second judge

def judge_agreement(cases: dict[str, dict], predictions: dict[str, dict[str, dict]],
                    judge_a: dict[str, dict[str, dict]], judge_b: dict[str, dict[str, dict]]) -> dict:
    """Agreement of two judges on the same outputs, and per configuration the difference of their
    key binary metrics (B − A): a judge favouring one model family shows as a difference that
    differs between families. Arguments are keyed by configuration, then by judgement id
    (`<case_id>#<judge>`); only ids judged validly by both are compared."""
    binary = {"summary_faithfulness": ["faithful", "no_omission", "hallucination_rate", "omissions",
                                       "language_errors_per_100w"],
              "modernization": ["meaning_preserved", "no_archaism_left", "meaning_errors",
                                "archaisms_left_per_100w", "language_errors_per_100w"]}
    is_binary = {"faithful", "no_omission", "meaning_preserved", "no_archaism_left"}
    out: dict = {"per_config": {}, "agreement": {}}
    pairs: dict[str, list[tuple[float, float]]] = {}
    for cfg, ja in judge_a.items():
        jb = judge_b.get(cfg, {})
        acc: dict[str, list[tuple[float, float]]] = {}
        for jid in sorted(set(ja) & set(jb)):
            case_id, judge = jid.split("#")
            c = cases[case_id]
            out_text = (predictions[cfg].get(case_id) or {}).get("output") or ""
            sa = _scores(judge, ja[jid], c, out_text)
            sb = _scores(judge, jb[jid], c, out_text)
            if sa is None or sb is None:
                continue
            for m in binary[judge]:
                if m in sa and m in sb:
                    a, b = sa[m][0] / sa[m][1], sb[m][0] / sb[m][1]
                    acc.setdefault(f"{c['task_id']}:{m}", []).append((a, b))
                    pairs.setdefault(f"{c['task_id']}:{m}", []).append((a, b))
        out["per_config"][cfg] = {k: {"n": len(v), "a": _mean([x for x, _ in v]), "b": _mean([y for _, y in v]),
                                      "b_minus_a": _mean([y - x for x, y in v])} for k, v in acc.items()}
    for k, v in pairs.items():
        m = k.split(":")[1]
        if m in is_binary:
            agree = sum(1 for a, b in v if (a >= 0.5) == (b >= 0.5))
            out["agreement"][k] = {"n": len(v), "agreement": agree / len(v) if v else None}
        else:
            out["agreement"][k] = {"n": len(v), "pearson_cases": _corr(v)}
        # do the two judges order the configurations alike? (Spearman over configuration means)
        cm = [(pc[k]["a"], pc[k]["b"]) for pc in out["per_config"].values() if k in pc]
        out["agreement"][k]["spearman_configs"] = _corr([(r1, r2) for r1, r2 in zip(_rank([a for a, _ in cm]),
                                                                                _rank([b for _, b in cm]))])
    return out


def _rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _corr(pairs: list[tuple[float, float]]):
    n = len(pairs)
    if n < 3:
        return None
    ma, mb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    va = sum((a - ma) ** 2 for a, _ in pairs)
    vb = sum((b - mb) ** 2 for _, b in pairs)
    if not va or not vb:
        return None
    return sum((a - ma) * (b - mb) for a, b in pairs) / (va * vb) ** 0.5


def _scores(judge: str, rec: dict, case: dict, output: str):
    ann, probs = parse_judgement(judge, rec.get("output"), case["input"]["text"], output)
    return None if ann is None else judge_scores(judge, ann, output)


def judge_subset(cases: list[dict], per_task: int, seed: str = "second-judge") -> list[str]:
    """A fixed subset of judge-task main cases (stable hash order) for the second judge."""
    from czech_corpus.utils import stable_hash
    out = []
    for tid in sorted(TASK_JUDGE):
        if JUDGES[TASK_JUDGE[tid]]["tasks"] != [tid] or tid == "tr.translate":
            continue
        cs = sorted((c for c in cases if c["task_id"] == tid and c["variant"] == "main"),
                    key=lambda c: stable_hash(seed, c["case_id"]))
        out += [c["case_id"] for c in cs[:per_task]]
    return out


# ----------------------------------------------------------------------------- manual inspection

def _case_primary(case_result: dict, primary: str):
    from . import metrics as M
    from .score import derived
    return derived(M.aggregate([case_result["strict"]])).get(primary)


def inspection(run_dir: Path, configs: list[str], cases: list[dict], per_task: int = 3,
               max_chars: int = 600) -> str:
    """Markdown for reading: per reference task, the main cases on which the configurations
    disagree most (spread of the per-case strict primary metric), with the input, the reference and
    every output; per judge task, the first cases in a fixed order with every output and the
    judge's error counts. Long texts are cut at `max_chars`."""
    from .cases import reference_output
    by_id = {c["case_id"]: c for c in cases}
    per_case = {cfg: {r["id"]: r for r in _read_jsonl(run_dir / "results" / f"{cfg}.cases.jsonl")} for cfg in configs}
    preds = {cfg: {r["id"]: r for r in _read_jsonl(run_dir / "predictions" / f"{cfg}.jsonl")} for cfg in configs}
    summ = json.loads((run_dir / "results" / f"{configs[0]}.json").read_text(encoding="utf-8"))["summary"]["tasks"]

    def cut(s):
        s = s if s is not None else "(none)"
        return s if len(s) <= max_chars else s[:max_chars] + f" … [{len(s) - max_chars} more characters]"

    L = ["# Inspection sample — " + ", ".join(configs), ""]
    for tid in sorted(summ):
        primary = summ[tid].get("primary")
        ids = [c["case_id"] for c in cases if c["task_id"] == tid and c["variant"] == "main"]
        if primary and primary != "judge":
            def spread(cid):
                v = [_case_primary(per_case[cfg][cid], primary) for cfg in configs if cid in per_case[cfg]]
                v = [x for x in v if x is not None]
                return (max(v) - min(v)) if len(v) > 1 else 0
            ids = sorted(ids, key=lambda cid: (-spread(cid), cid))[:per_task]
            why = f"largest spread of {primary}"
        else:
            ids = ids[:per_task]
            why = "first cases"
        L += [f"## {tid} ({why})", ""]
        for cid in ids:
            c = by_id[cid]
            prompt = c["messages"][-1]["content"] if c.get("messages") else c["input"].get("text", "")
            tail = prompt if len(prompt) <= 2 * max_chars else f"[{len(prompt) - 2 * max_chars} characters] … " + prompt[-2 * max_chars:]
            L += [f"### {cid}", "", "**Prompt (end):**", "", "```", tail, "```", ""]
            ref = reference_output(c) if c["scoring"]["approach"] != "judge" else None
            if ref is not None:
                L += ["**Reference:**", "", "```", cut(ref), "```", ""]
            for cfg in configs:
                r, p = per_case[cfg].get(cid), preds[cfg].get(cid) or {}
                score = _case_primary(r, primary) if r and primary and primary != "judge" else None
                flag = "" if not r or r["format_valid"] else f" — INVALID: {'; '.join(r['format_errors'][:2])}"
                L += [f"**{cfg}** ({primary} {_f(score)}{flag}; {p.get('status')}):", "", "```",
                      cut(p.get("output")), "```", ""]
    return "\n".join(L)
