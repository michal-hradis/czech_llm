"""Calibrate the teacher assessments of real student responses (#36) against a stronger judge.

Takes a stratified sample of accepted eval.response_errors records of the student_teacher route
(by verdict and upstream task), sends each to the judge with exactly the teacher's prompt
(czech_gen.evaluation.student.PROMPT: request, response, reference), checks the judge's answer
with the same code (student.assessment; an answer that fails the checks counts for the verdict
only) and reports the agreement:

* verdict: 3-way agreement and Cohen's kappa, binary (correct vs not) agreement;
* errors of responses both call flawed or unusable: a teacher error matches a judge error when
  their quotes overlap in the response (two omissions match each other); precision of the
  teacher's errors (matched / teacher's), recall (matched judge errors / judge's), type
  agreement of matched pairs.

    OPENROUTER_API_KEY=... uv run python scripts/calibrate_assessment.py --run $G/fb36-teacher \\
        --endpoint configs/teachers/judge_sonnet.yaml --model anthropic/claude-sonnet-5.6 --n 50 \\
        --out $G/fb36-calibration

--shares oversamples a verdict (e.g. the teacher's "correct" verdicts, which nothing else checks);
only records whose every source may be sent to a hosted model are sampled (czech_gen.policy).

Writes OUT/judged.jsonl (record id, teacher's and judge's assessments) and OUT/summary.json; the
judge's responses are kept in OUT/infer (resumable).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from czech_gen import policy
from czech_gen.evaluation import student
from czech_gen.interfaces import Reject
from czech_gen.store import read_records
from czech_gen.teacher import run_requests
from czech_infer.config import load_config


def sample(recs: list[dict], n: int, seed: int, shares: dict[str, float]) -> list[dict]:
    by = defaultdict(list)
    for r in recs:
        by[r["target"]["assessment"]["verdict"]].append(r)
    rng = random.Random(seed)
    out = []
    for v, share in shares.items():
        pool = sorted(by.get(v, []), key=lambda r: hashlib.sha1(f"{seed}{r['record_id']}".encode()).hexdigest())
        # round-robin over upstream tasks, so every task is represented
        tasks = defaultdict(list)
        for r in pool:
            tasks[r["parameters"]["source_task"]].append(r)
        k, order = round(n * share), sorted(tasks)
        rng.shuffle(order)
        picked = []
        while len(picked) < k and any(tasks.values()):
            for t in order:
                if tasks[t] and len(picked) < k:
                    picked.append(tasks[t].pop(0))
        out += picked
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def _overlap(a: dict, b: dict) -> bool:
    if a["quote"] is None or b["quote"] is None:
        return a["quote"] is None and b["quote"] is None
    return a["start"] < b["end"] and b["start"] < a["end"]


def match(teacher: list[dict], judge: list[dict]) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for t in teacher:
        for k, j in enumerate(judge):
            if k not in used and _overlap(t, j):
                pairs.append((t, j))
                used.add(k)
                break
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", default=None, help="override the endpoint's model")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=36)
    ap.add_argument("--max-cost", type=float, default=1.0, help="stop before sending if the estimate exceeds it")
    ap.add_argument("--shares", default="correct=0.3,flawed=0.5,unusable=0.2",
                    help="sample shares by teacher verdict, e.g. correct=0.6,flawed=0.3,unusable=0.1 to check the "
                         "no-error verdicts")
    ap.add_argument("--price", default="2,10", help="judge price per million input,output tokens for the estimate")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    recs = [r for r in read_records(args.run).values() if r["task_id"] == "eval.response_errors"
            and r["validation"]["status"] == "accepted" and r["generation"].get("route") == "student_teacher"
            and policy.hosted_problem(r) is None]          # only records a hosted judge may see
    shares = {k: float(v) for k, v in (x.split("=") for x in args.shares.split(","))}
    picked = sample(recs, args.n, args.seed, shares)
    gen = student.StudentAssessment(None)
    reqs = []
    for r in picked:
        q = gen.request(r)
        reqs.append({"id": r["record_id"].replace("/", "_"), "task": "calibration", **q})
    chars = sum(len(m["content"]) for q in reqs for m in q["messages"])
    p_in, p_out = (float(x) * 1e-6 for x in args.price.split(","))
    est = chars / 3.0 * p_in + len(reqs) * 700 * p_out
    print(f"{len(reqs)} requests, ~{chars / 3:.0f} prompt tokens, estimated ${est:.2f}", file=sys.stderr)
    if est > args.max_cost:
        raise SystemExit(f"estimate ${est:.2f} exceeds --max-cost {args.max_cost}")
    endpoint = load_config(args.endpoint, {"model": args.model} if args.model else None)
    args.out.mkdir(parents=True, exist_ok=True)
    results = run_requests(endpoint, reqs, args.out / "infer", label="fb36-calibration")

    rows, cost = [], 0.0
    for r, q in zip(picked, reqs):
        res = results.get(q["id"]) or {}
        cost += float((res.get("usage") or {}).get("cost") or 0)
        row = {"record_id": r["record_id"], "source_task": r["parameters"]["source_task"],
               "student": r["strata"]["student"], "teacher": r["target"]["assessment"], "judge": None,
               "judge_problem": None}
        try:
            row["judge"], _ = student.assessment(res.get("output") or "", r["input"]["response"])
        except (Reject, ValueError) as e:
            row["judge_problem"] = str(e)
            try:                                       # the verdict alone, when the details fail the checks
                d = json.loads((res.get("output") or "").strip().removeprefix("```json").removesuffix("```"))
                v = str(d.get("verdict", "")).lower()
                row["judge_verdict_only"] = v if v in student.VERDICTS else None
            except (ValueError, AttributeError):
                row["judge_verdict_only"] = None
        rows.append(row)
    with open(args.out / "judged.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    verdicts = [(x["teacher"]["verdict"], (x["judge"] or {}).get("verdict") or x.get("judge_verdict_only"))
                for x in rows]
    verdicts = [(a, b) for a, b in verdicts if b]
    binary = [(a == "correct", b == "correct") for a, b in verdicts]
    t_err = j_err = matched = same_type = 0
    for x in rows:
        if x["judge"] and x["teacher"]["verdict"] != "correct" and x["judge"]["verdict"] != "correct":
            pairs = match(x["teacher"]["errors"], x["judge"]["errors"])
            t_err += len(x["teacher"]["errors"])
            j_err += len(x["judge"]["errors"])
            matched += len(pairs)
            same_type += sum(a["type"] == b["type"] for a, b in pairs)
    confusion = Counter(f"{a}->{b}" for a, b in verdicts)
    summary = {"n": len(rows), "judge_model": endpoint.model, "judge_cost_usd": round(cost, 4),
               "judge_answers_failing_checks": sum(x["judge_problem"] is not None for x in rows),
               "verdict_agreement": round(sum(a == b for a, b in verdicts) / len(verdicts), 3) if verdicts else None,
               "verdict_kappa": round(kappa(verdicts), 3) if kappa(verdicts) is not None else None,
               "binary_agreement": round(sum(a == b for a, b in binary) / len(binary), 3) if binary else None,
               "confusion_teacher_to_judge": dict(sorted(confusion.items())),
               "errors": {"teacher": t_err, "judge": j_err, "matched": matched,
                          "teacher_precision": round(matched / t_err, 3) if t_err else None,
                          "teacher_recall": round(matched / j_err, 3) if j_err else None,
                          "type_agreement_of_matched": round(same_type / matched, 3) if matched else None},
               "by_task": {t: dict(Counter(f"{x['teacher']['verdict']}->{(x['judge'] or {}).get('verdict')}"
                                           for x in rows if x["source_task"] == t)) for t in sorted({x["source_task"] for x in rows})}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
