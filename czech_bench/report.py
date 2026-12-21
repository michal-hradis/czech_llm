"""Markdown reports of scored results; several result files give a model comparison.

Incompatible raw metrics (CER, accuracy, chrF ...) are never averaged. The comparison shows
each task's primary metric per model (strict, and separately lenient). Results are compared on
a task only if they were scored on identical cases (`case_sets` of `czech-bench score`), and
only results of the same benchmark version are compared at all. The only cross-task summary
is the mean rank over the reference-based tasks that every compared result covers with the
same cases; the tasks it covers are listed. Judge-based tasks are not ranked: their metrics are
shown side by side (no single judge metric rewards a good output) and only when the judge
configuration is the same and the judgements are complete.
"""

from __future__ import annotations

from .score import SECONDARY


def _f(v, pct=False) -> str:
    if v is None:
        return "–"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    if pct:
        return f"{100 * v:.1f}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def _primary_value(t: dict, which: str = "strict"):
    p = t.get("primary")
    if not p or p == "judge":
        return None
    return t[which].get(p)


def _judge_tasks(res: dict) -> dict:
    j = res.get("judge") or {}
    return j.get("tasks", {})


def single(res: dict) -> str:
    s = res["summary"]
    lines = [f"## {res['model']} — benchmark {res.get('benchmark_version')}", "",
             f"Cases: {s['overall']['n_cases']}, format-valid {_f(s['overall']['format_valid'], True)} %, "
             f"missing {s['overall']['missing']}.", "",
             "| task | n | primary | strict | 95% CI | lenient | format valid % | constraints | other metrics (strict) |",
             "|---|---:|---|---:|---|---:|---:|---|---|"]
    for tid in sorted(s["tasks"]):
        t = s["tasks"][tid]
        ci = t.get("primary_ci95")
        ci_s = f"{_f(ci[0])}–{_f(ci[1])}" if ci else "–"
        other = ", ".join(f"{k} {_f(t['strict'].get(k))}" for k in SECONDARY.get(tid, []) if t["strict"].get(k) is not None)
        cons = ", ".join(f"{k} {_f(v, True)}%" for k, v in t.get("constraints", {}).items())
        prim = t.get("primary") or "–"
        arrow = {"higher": "↑", "lower": "↓"}.get(t.get("better"), "") if prim != "judge" else ""
        lines.append(f"| {tid} | {t['n']} | {prim}{arrow} | {_f(_primary_value(t))} | {ci_s} | "
                     f"{_f(_primary_value(t, 'lenient'))} | {_f(t['format_valid'], True)} | {cons or '–'} | {other or '–'} |")
    lines += ["", "### By period and input", "", "| task | breakdown | group | n | primary (strict) | format valid % |",
              "|---|---|---|---:|---:|---:|"]
    for tid in sorted(s["tasks"]):
        t = s["tasks"][tid]
        for k, groups in (t.get("by") or {}).items():
            for g, v in groups.items():
                lines.append(f"| {tid} | {k} | {g} | {v['n']} | {_f(v.get(t.get('primary') or '-'))} | "
                             f"{_f(v['format_valid'], True)} |")
    fr_rows = []
    for tid in sorted(s["tasks"]):
        for rep, v in (s["tasks"][tid].get("format_robustness") or {}).items():
            fr_rows.append(f"| {tid} | {v['main_rendering']} → {rep} | {v['n']} | {_f(v['format_valid'], True)} | "
                           f"{_f(v['main_strict_same_cases'])} | {_f(v['strict'])} | {_f(v['lenient'])} |")
    if fr_rows:
        lines += ["", "### Format robustness (paired: the same cases in another rendering)", "",
                  "| task | rendering | n | format valid % | primary, main rendering | primary, this rendering (strict) | (lenient) |",
                  "|---|---|---:|---:|---:|---:|---:|", *fr_rows]
    errs = [(tid, e, n) for tid, t in sorted(s["tasks"].items()) for e, n in t.get("format_errors", [])]
    if errs:
        lines += ["", "### Most frequent format errors", "", "| task | error | cases |", "|---|---|---:|"]
        lines += [f"| {tid} | {e} | {n} |" for tid, e, n in errs]
    jt = _judge_tasks(res)
    if jt:
        cfg = res["judge"].get("judge_config") or {}
        lines += ["", "### Judge metrics", "",
                  f"Judge: {cfg.get('runs')} (prompts {cfg.get('prompts_sha256')}){' — MIXED judge runs' if cfg.get('mixed') else ''}.",
                  "", "| task | n | invalid outputs | judged | invalid / missing judgements | complete | metrics |",
                  "|---|---:|---:|---:|---|---|---|"]
        for tid, j in sorted(jt.items()):
            ms = ", ".join(f"{m}{'↑' if b == 'higher' else '↓'} {_f(j['metrics'].get(m))}" for m, b in j["key_metrics"])
            lines.append(f"| {tid} | {j['n']} | {j['candidate_invalid']} | {j['judged']} | "
                         f"{j['judge_invalid']} / {j['judge_missing']} | {'yes' if j['complete'] else '**NO — re-run**'} | {ms} |")
    c = s["overall"]["cost"]
    lines += ["", "### Inference cost", "",
              ", ".join(f"{k} {_f(v)}" for k, v in c.items()) or "–", ""]
    return "\n".join(lines)


def comparable_tasks(results: list[dict]) -> tuple[list[str], dict[str, str]]:
    """Tasks every result was scored on with identical cases, and the reason for the others."""
    tasks = sorted({t for r in results for t in r["summary"]["tasks"]})
    ok, excluded = [], {}
    for tid in tasks:
        have = [r for r in results if tid in r["summary"]["tasks"]]
        hashes = {(r.get("case_sets") or {}).get(tid) for r in have}
        if len(have) < len(results):
            excluded[tid] = f"scored for {len(have)} of {len(results)} results"
        elif None in hashes or len(hashes) > 1:
            excluded[tid] = "different (or unrecorded) case sets"
        else:
            ok.append(tid)
    return ok, excluded


def compare(results: list[dict]) -> str:
    versions = {r.get("benchmark_version") for r in results}
    if len(versions) > 1:
        raise ValueError(f"results of different benchmark versions cannot be compared: {sorted(map(str, versions))}")
    models = [r["model"] for r in results]
    common, excluded = comparable_tasks(results)
    ranked = [t for t in common if results[0]["summary"]["tasks"][t].get("primary") not in (None, "judge")]
    head = "| task | metric | " + " | ".join(models) + " |"
    sep = "|---|---|" + "---:|" * len(models)
    lines = [f"## Model comparison — benchmark {versions.pop()}", ""]
    ranks: dict[str, list[float]] = {m: [] for m in models}
    tables = {"strict": [head, sep], "lenient": [head, sep]}
    for tid in ranked:
        ref = results[0]["summary"]["tasks"][tid]
        metric, better = ref["primary"], ref["better"]
        arrow = {"higher": "↑", "lower": "↓"}.get(better, "")
        for which in ("strict", "lenient"):
            vals = [_primary_value(r["summary"]["tasks"][tid], which) for r in results]
            tables[which].append(f"| {tid} | {metric}{arrow} | " + " | ".join(_f(v) for v in vals) + " |")
            if which != "strict":
                continue
            scored = [(v, m) for v, m in zip(vals, models) if v is not None]
            order = sorted(scored, key=lambda x: -x[0] if better == "higher" else x[0])
            for v, m in order:
                tied = [j for j, (w, _) in enumerate(order) if w == v]
                ranks[m].append(sum(tied) / len(tied) + 1)
    tables["strict"].append(f"| **mean rank** ({len(ranked)} tasks) | | " + " | ".join(
        _f(sum(ranks[m]) / len(ranks[m])) if ranks[m] else "–" for m in models) + " |")
    lines += ["### Strict (primary)", "", *tables["strict"], "",
              f"Mean rank over the reference-based tasks scored on identical cases for every model: "
              f"{', '.join(ranked) or 'none'}. Rank 1 = best.", ""]
    if excluded:
        lines += ["Not compared: " + "; ".join(f"{t} ({why})" for t, why in excluded.items()) + ".", ""]
    lines += ["### Lenient (diagnostic; not ranked)", "", *tables["lenient"], ""]
    # judge tasks: side by side, only with the same judge and complete judgements
    jtasks = [t for t in common if results[0]["summary"]["tasks"][t].get("primary") == "judge"]
    if jtasks:
        cfgs = {repr((r.get("judge") or {}).get("judge_config", {}).get("runs")) +
                str((r.get("judge") or {}).get("judge_config", {}).get("prompts_sha256")) for r in results}
        lines += ["### Judge-based tasks (not ranked; several metrics side by side)", ""]
        mixed = [r["model"] for r in results if ((r.get("judge") or {}).get("judge_config") or {}).get("mixed")]
        if mixed:
            lines += [f"Mixed judge runs in {', '.join(mixed)}; judge metrics are not compared.", ""]
        elif len(cfgs) > 1:
            lines += ["The results were judged with different judge configurations; judge metrics are not compared.", ""]
        else:
            lines += [head, sep]
            for tid in jtasks:
                js = [_judge_tasks(r).get(tid) for r in results]
                spec = next((j for j in js if j), None)
                if spec is None:
                    lines.append(f"| {tid} | (not judged) | " + " | ".join("–" for _ in models) + " |")
                    continue
                for m, b in spec["key_metrics"]:
                    vals = ["–" if not j else ("incomplete" if not j["complete"] else _f(j["metrics"].get(m)))
                            for j in js]
                    lines.append(f"| {tid} | {m}{'↑' if b == 'higher' else '↓'} | " + " | ".join(vals) + " |")
                for which, keys in (("constraints", None), ("strict", SECONDARY.get(tid, []))):
                    ts = [r["summary"]["tasks"][tid] for r in results]
                    for k in (keys if keys is not None else sorted(ts[0].get("constraints", {}))):
                        vals = [_f(t["strict"].get(k)) if which == "strict" else _f(t["constraints"].get(k), True)
                                for t in ts]
                        lines.append(f"| {tid} | {k}{' %' if which == 'constraints' else ''} | " + " | ".join(vals) + " |")
            lines.append("")
    lines += ["| | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models),
              "| format valid % | " + " | ".join(_f(r["summary"]["overall"]["format_valid"], True) for r in results) + " |",
              "| completion tokens | " + " | ".join(_f(r["summary"]["overall"]["cost"].get("completion_tokens"))
                                                   for r in results) + " |", ""]
    return "\n".join(lines)


def report(results: list[dict]) -> str:
    if len(results) == 1:
        return single(results[0])
    return compare(results) + "\n" + "\n".join(single(r) for r in results)
