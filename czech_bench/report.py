"""Markdown reports of scored results; several result files give a model comparison.

Incompatible raw metrics (CER, accuracy, chrF ...) are never averaged. The comparison table
shows each task's primary metric per model, and the only cross-task summary is the mean rank of
a model over the tasks it was scored on (rank 1 = best primary metric of that task).
"""

from __future__ import annotations

from .judge import JUDGE_PRIMARY

FAMILY_ORDER = ["correction", "discourse", "morphology", "classification", "translation", "summarization"]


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
        from .score import SECONDARY
        other = ", ".join(f"{k} {_f(t['strict'].get(k))}" for k in SECONDARY.get(tid, []) if t["strict"].get(k) is not None)
        cons = ", ".join(f"{k} {_f(v, True)}%" for k, v in t.get("constraints", {}).items())
        prim = t.get("primary") or "–"
        arrow = {"higher": "↑", "lower": "↓"}.get(t.get("better"), "")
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
    if res.get("judge"):
        lines += ["", "### Judge metrics", "", "| task | judge | n | judged | invalid judgements | metrics |",
                  "|---|---|---:|---:|---:|---|"]
        for tid, j in sorted(res["judge"].items()):
            ms = ", ".join(f"{'**' + k + '**' if k == j['primary'] else k} {_f(v)}" for k, v in j["metrics"].items())
            lines.append(f"| {tid} | {j['judge']} | {j['n']} | {j['judged']} | {j['invalid_judgement']} | {ms} |")
    c = s["overall"]["cost"]
    lines += ["", "### Inference cost", "",
              ", ".join(f"{k} {_f(v)}" for k, v in c.items()) or "–", ""]
    return "\n".join(lines)


def compare(results: list[dict]) -> str:
    tasks = sorted({t for r in results for t in r["summary"]["tasks"]})
    models = [r["model"] for r in results]
    lines = ["## Model comparison (strict primary metric per task)", "",
             "| task | metric | " + " | ".join(models) + " |", "|---|---|" + "---:|" * len(models)]
    ranks: dict[str, list[float]] = {m: [] for m in models}
    for tid in tasks:
        ts = [r["summary"]["tasks"].get(tid) for r in results]
        ref = next(t for t in ts if t)
        vals = [_primary_value(t) if t else None for t in ts]
        if ref.get("primary") == "judge":
            jv = [r.get("judge", {}).get(tid, {}).get("metrics", {}).get(JUDGE_PRIMARY.get(
                {"sum.abstractive": "summary_faithfulness", "hist.modernize": "modernization"}.get(tid, ""), ""))
                for r in results]
            vals = jv
            metric = "judge"
            better = "higher"
        else:
            metric, better = ref["primary"], ref["better"]
        scored = [(v, m) for v, m in zip(vals, models) if v is not None]
        if len(scored) > 1:
            order = sorted(scored, key=lambda x: -x[0] if better == "higher" else x[0])
            for i, (v, m) in enumerate(order):
                tied = [j for j, (w, _) in enumerate(order) if w == v]
                ranks[m].append(sum(tied) / len(tied) + 1)
        arrow = {"higher": "↑", "lower": "↓"}.get(better, "")
        lines.append(f"| {tid} | {metric}{arrow} | " + " | ".join(_f(v) for v in vals) + " |")
    lines.append("| **mean rank** | | " + " | ".join(
        _f(sum(ranks[m]) / len(ranks[m])) if ranks[m] else "–" for m in models) + " |")
    lines += ["", "| | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models),
              "| format valid % | " + " | ".join(_f(r["summary"]["overall"]["format_valid"], True) for r in results) + " |",
              "| completion tokens | " + " | ".join(_f(r["summary"]["overall"]["cost"].get("completion_tokens"))
                                                   for r in results) + " |", ""]
    return "\n".join(lines)


def report(results: list[dict]) -> str:
    if len(results) == 1:
        return single(results[0])
    return compare(results) + "\n" + "\n".join(single(r) for r in results)
