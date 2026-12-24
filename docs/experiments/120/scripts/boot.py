"""Paired bootstrap over bench-0.2 cases for the #120 runs: per-task differences, judge metrics, mean rank.
Writes a JSON summary to argv[1]."""
import json, os, random, sys
from pathlib import Path
from czech_bench import metrics as M
from czech_bench.score import PRIMARY, derived, evaluate_case
from czech_bench.judge import TASK_JUDGE, KEY_METRICS, parse_judgement, judge_scores
from czech_bench.cli import load_cases
from czech_bench.selection import rank_bootstrap

R = Path(os.environ["CZECH_CORPUS_DATA"]) / "runs/students"
RUNS = {"baseline": "baseline-qwen3-0.6b", "A": "qwen3-0.6b-prod-v3-lr2e-5-b64-s0", "B": "qwen3-0.6b-prod-v3-lr5e-5-b64-s0",
        "C": "qwen3-0.6b-prod-v3-lr2e-5-b128-s0", "D": "qwen3-0.6b-prod-v3-lr5e-5-b128-s0"}
NB = 2000
rd = lambda p: [json.loads(l) for l in open(p)]
cases = load_cases("bench-0.2", None)
by_id = {c["case_id"]: c for c in cases}
res = {k: json.load(open(R / v / "results.json")) for k, v in RUNS.items()}
per = {k: {} for k in RUNS}
for k, v in RUNS.items():
    for r in rd(R / v / "cases.jsonl"):
        if r["variant"] == "main":
            per[k].setdefault(r["task_id"], {})[r["id"]] = r["strict"]
# judge: per-case scores exactly as judge_summary builds them
JM = {}
for k, v in RUNS.items():
    preds = {r["id"]: r for r in rd(R / v / "predictions.jsonl")}
    jud = {r["id"]: r for r in rd(R / v / "judgements.jsonl")}
    for c in cases:
        judge = TASK_JUDGE.get(c["task_id"])
        if not judge or c["variant"] != "main" or c["task_id"] not in ("sum.abstractive", "hist.modernize"):
            continue
        rec = preds.get(c["case_id"])
        if not evaluate_case(c, rec)["format_valid"]:
            s = {m: (0.0, 1) for m, _, fail in KEY_METRICS[judge] if fail}
        else:
            ann, _ = parse_judgement(judge, jud[f"{c['case_id']}#{judge}"]["output"], c["input"]["text"], rec["output"])
            s = judge_scores(judge, ann, rec["output"])
        JM.setdefault(k, {}).setdefault(c["task_id"], {})[c["case_id"]] = s
rng = random.Random(0)
out = {"n_boot": NB, "tasks": {}, "judge": {}}
names = list(RUNS)
PAIRS = [(x, 'baseline') for x in 'ABCD'] + [('B', 'A'), ('D', 'C'), ('A', 'C'), ('B', 'D'), ('D', 'A'), ('B', 'C')]


def boot(table, tid, metrics_better):
    ids = sorted(set.intersection(*(set(table[k][tid]) for k in names)))
    samples = [[ids[rng.randrange(len(ids))] for _ in ids] for _ in range(NB)]
    o = {}
    for metric, better in metrics_better:
        val = lambda k, cs: derived(M.aggregate([table[k][tid][c] for c in cs])).get(metric)
        point = {k: val(k, ids) for k in names}
        reps = [{k: val(k, cs) for k in names} for cs in samples]
        ci = {}
        for k in names:
            xs = sorted(r[k] for r in reps if r[k] is not None)
            ci[k] = [xs[int(.025 * len(xs))], xs[int(.975 * len(xs)) - 1]] if xs else None
        diff = {}
        for a, b in PAIRS:
                d = sorted(r[a] - r[b] for r in reps if r[a] is not None and r[b] is not None)
                if d:
                    sgn = 1 if better == "higher" else -1
                    diff[f"{a}-{b}"] = {"diff": point[a] - point[b] if None not in (point[a], point[b]) else None,
                                        "ci95": [d[int(.025 * len(d))], d[int(.975 * len(d)) - 1]],
                                        "p_a_better": sum(1 for x in d if sgn * x > 0) / len(d)}
        o[metric] = {"better": better, "n": len(ids), "point": point, "ci95": ci, "diff": diff}
    return o


for tid in res["A"]["summary"]["tasks"]:
    p, better = PRIMARY.get(tid, (None, None))
    if p and p != "judge":
        out["tasks"][tid] = boot(per, tid, [(p, better)])
for tid in ("sum.abstractive", "hist.modernize"):
    km = res["A"]["judge"]["tasks"][tid]["key_metrics"]
    out["judge"][tid] = boot(JM, tid, [(m, b) for m, b in km])
# mean rank over the automatic tasks, the fine-tuned runs only (selection.rank_bootstrap)
ref = list(out["tasks"])
entries = [{"name": k, "results": res[k], "cases": per[k]} for k in ("A", "B", "C", "D")]
out["rank"] = rank_bootstrap(entries, ref, n_boot=NB)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=list)
print("done")
