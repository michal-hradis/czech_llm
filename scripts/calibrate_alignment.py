"""Check accepted eval.claim_alignment records (#36) with an independent judge.

The records were kept because one blind alignment by the run's teacher agreed with the
construction; a teacher of the same family also wrote the claims and the sentences, so the
agreement cannot remove errors they share. This script sends a sample of accepted records (only
those whose every source may go to a hosted model, czech_gen.policy) to another model with the
same blind prompt (alignment.VERIFY_PROMPT), checks its answer with the same code and reports how
often it reproduces the target: whole records, per statement, and per relation.

    OPENROUTER_API_KEY=... uv run python scripts/calibrate_alignment.py --run $G/w2c36-align \\
        --endpoint configs/teachers/claude-haiku-5.5.none.yaml --n 40 --out $G/w2c36-align-judge

Writes OUT/judged.jsonl and OUT/summary.json; the judge's responses are kept in OUT/infer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from czech_gen import policy
from czech_gen.evaluation.alignment import AlignmentVerifier, teacher_records
from czech_gen.interfaces import Reject
from czech_gen.store import read_records
from czech_gen.teacher import run_requests
from czech_infer.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=36)
    ap.add_argument("--max-cost", type=float, default=0.5)
    ap.add_argument("--price", default="1,5", help="judge price per million input,output tokens for the estimate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    recs = [r for r in read_records(args.run).values() if r["task_id"] == "eval.claim_alignment"
            and r["validation"]["status"] == "accepted" and policy.hosted_problem(r) is None]
    recs.sort(key=lambda r: hashlib.sha1(f"{args.seed}{r['record_id']}".encode()).hexdigest())
    picked = recs[:args.n]
    gen = AlignmentVerifier(None)
    reqs = [{"id": r["record_id"].replace("/", "_"), "task": "calibration", **gen.request(r)} for r in picked]
    chars = sum(len(m["content"]) for q in reqs for m in q["messages"])
    p_in, p_out = (float(x) * 1e-6 for x in args.price.split(","))
    est = chars / 3.0 * p_in + len(reqs) * 300 * p_out
    print(f"{len(reqs)} requests, ~{chars / 3:.0f} prompt tokens, estimated ${est:.2f}", file=sys.stderr)
    if est > args.max_cost:
        raise SystemExit(f"estimate ${est:.2f} exceeds --max-cost {args.max_cost}")
    endpoint = load_config(args.endpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    results = run_requests(endpoint, reqs, args.out / "infer", label="w2c36-align-judge")

    rows, cost = [], 0.0
    same_rec = stmt_total = stmt_same = unclear = failed = 0
    by_rel, conf = Counter(), Counter()
    for r, q in zip(picked, reqs):
        res = results.get(q["id"]) or {}
        cost += float((res.get("usage") or {}).get("cost") or 0)
        row = {"record_id": r["record_id"], "target": r["target"]["records"], "judge": None, "problem": None}
        try:
            ans = gen.parse(r, res.get("output") or "")
        except (Reject, ValueError) as e:
            row["problem"] = str(e)
            failed += 1
            rows.append(row)
            continue
        if any(x["relation"] == "unclear" for x in ans):
            unclear += 1
        got = teacher_records([x if x["relation"] != "unclear" else {**x, "relation": "new", "claims": []}
                               for x in ans], len(r["input"]["claims"]))
        row["judge"] = ans
        same_rec += got == r["target"]["records"]
        want = {x["výrok"]: (x["vztah"], x["odpovídá"]) for x in r["target"]["records"]}
        have = {x["výrok"]: (x["vztah"], x["odpovídá"]) for x in got}
        unc = {x["id"] for x in ans if x["relation"] == "unclear"}
        for k, w in want.items():
            h = ("nejasné", []) if k in unc else have.get(k, ("chybí?", []))
            stmt_total += 1
            stmt_same += w == h
            by_rel[(w[0], w == h)] += 1
            conf[f"{w[0]} -> {h[0]}"] += 1
        rows.append(row)
    with open(args.out / "judged.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_ok = len(rows) - failed
    summary = {"n": len(rows), "judge_model": endpoint.model, "judge_cost_usd": round(cost, 4),
               "judge_answers_failing_checks": failed, "records_with_an_unclear_statement": unclear,
               "record_agreement": round(same_rec / n_ok, 3) if n_ok else None,
               "item_agreement": round(stmt_same / stmt_total, 3) if stmt_total else None,
               "agreement_by_relation": {rel: round(by_rel[(rel, True)] / (by_rel[(rel, True)] + by_rel[(rel, False)]), 3)
                                         for rel in sorted({k for k, _ in by_rel})},
               "confusion_target_to_judge": dict(sorted(conf.items()))}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
