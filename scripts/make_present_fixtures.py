"""Write tests/fixtures/present/records.jsonl: actual accepted records of #22 and #23 runs for
the presentation tests (#24).

    uv run python scripts/make_present_fixtures.py RUN_DIR ... [--out FILE] [--per-task N]
        [--tasks T ...] [--merge]

--tasks takes only the listed tasks; --merge replaces the records of those tasks in the existing
fixture and keeps the others (to add the records of new tasks without rewriting the rest).

Only records whose every source may be redistributed (`redistribution: allowed`) are taken: per
task the N shortest by input length, preferring different parameter combinations (so that, e.g.,
all_words and selected morphology, label_set all and subset NER both occur). The run directories
stay on internal storage; the fixture is the only copy in the repository.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from czech_gen.store import read_records

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "tests" / "fixtures" / "present" / "records.jsonl"))
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    by_task = defaultdict(list)
    for d in args.runs:
        for rec in read_records(d).values():
            if rec["validation"]["status"] != "accepted" or rec.get("target") is None:
                continue
            if args.tasks and rec["task_id"] not in args.tasks:
                continue
            if not all(s.get("redistribution") == "allowed" for s in rec["sources"]):
                continue
            by_task[rec["task_id"]].append(rec)
    out = []
    for task_id in sorted(by_task):
        recs = sorted(by_task[task_id], key=lambda r: (len(json.dumps(r["input"], ensure_ascii=False)), r["record_id"]))
        chosen, params = [], set()
        for r in recs:                         # first: one per parameter combination
            key = json.dumps(r["parameters"], sort_keys=True)
            if key not in params and len(chosen) < args.per_task:
                chosen.append(r)
                params.add(key)
        for r in recs:
            if len(chosen) >= args.per_task:
                break
            if r not in chosen:
                chosen.append(r)
        out += sorted(chosen, key=lambda r: r["record_id"])
    if args.merge and Path(args.out).exists():
        with open(args.out, encoding="utf-8") as f:
            kept = [json.loads(line) for line in f]
        out = [r for r in kept if r["task_id"] not in by_task] + out
        out.sort(key=lambda r: (r["task_id"], r["record_id"]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")      # the order of input items is content
    print(f"{len(out)} records of {len(by_task)} tasks -> {args.out}")


if __name__ == "__main__":
    main()
