"""Cap the frequent classes of cls.text_traits records (#172): write a drop list for `drop_records`
of a training export.

    uv run python scripts/traits_balance.py RUN_DIR ... --out drop_traits.json [--max-share 0.4]

A natural sample is dominated by one or two classes per dimension. Per dimension, records are left
out (seeded hash order) until no class has more than --max-share of the kept ones (a record with
two classes counts as the rarer one).
A dimension that cannot meet the share, or only with a small remainder, is capped at `--max-ratio`
times its second most frequent class. Class names are mapped back to identifiers, so the name sets
are counted together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict

from czech_gen.store import read_records
from czech_gen.teacher_ext.traits import class_ids


def keep_counts(n: dict[str, int], share: float, ratio: float) -> dict[str, int]:
    """Largest kept counts with every count <= share of the kept total; <= ratio * second where that
    is impossible or would keep less than half as many."""
    for cap in range(max(n.values()), 0, -1):
        kept = {k: min(v, cap) for k, v in n.items()}
        if max(kept.values()) <= share * sum(kept.values()):
            break
    else:
        kept = {}
    second = sorted(n.values())[-2] if len(n) > 1 else max(n.values())
    fallback = {k: min(v, max(1, int(ratio * second))) for k, v in n.items()}
    return kept if 2 * sum(kept.values()) >= sum(fallback.values()) else fallback


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-share", type=float, default=0.4)
    ap.add_argument("--max-ratio", type=float, default=2.0)
    a = ap.parse_args()
    recs = defaultdict(list)
    for run in a.runs:
        for r in read_records(run).values():
            if r["task_id"] == "cls.text_traits" and r["validation"]["status"] == "accepted":
                p = r["parameters"]
                recs[p["dimension"]].append((r["record_id"], class_ids(p["dimension"], r["target"]["labels"],
                                                                       p["label_names"])))
    drop = {}
    for dim, rows in sorted(recs.items()):
        freq = Counter(c for _, ids in rows for c in ids)
        classes = defaultdict(list)
        for rid, ids in rows:                    # a record with two classes counts as the rarer one
            classes[min(ids, key=lambda c: (freq[c], c))].append(rid)
        n = {k: len(v) for k, v in classes.items()}
        keep = keep_counts(n, a.max_share, a.max_ratio)
        for k, ids in classes.items():
            for rid in sorted(ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())[keep[k]:]:
                drop[rid] = f"traits balance: {dim}={k}"
        print(f"{dim}: {sum(n.values())} -> {sum(keep.values())}; " +
              ", ".join(f"{k} {n[k]}>{keep[k]}" for k in sorted(n, key=n.get, reverse=True)))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(drop, f, indent=0)
    print(f"{len(drop)} records to leave out")


if __name__ == "__main__":
    main()
