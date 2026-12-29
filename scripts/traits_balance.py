"""Cap the frequent classes of cls.text_traits records (#172): write a drop list for `drop_records`
of a training export.

    uv run python scripts/traits_balance.py RUN_DIR ... --out drop_traits.json [--max-share 0.4]

A natural sample is dominated by one or two classes per dimension. Per dimension, records are left
out until no class occurs in more than --max-share of the kept ones. A record with two classes
counts for both. Records with a rare class (under 5 % of the dimension) are kept first, then those
without a frequent class; records of the frequent class follow in seeded hash order, so that it keeps
its natural mix of one and two classes.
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


def _capped(rows: list[tuple[str, list[str]]], cap: int) -> tuple[list[str], Counter]:
    """The records kept, in the given order, while every class of a record is below the cap."""
    kept, n = [], Counter()
    for rid, ids in rows:
        if all(n[c] < cap for c in ids):
            kept.append(rid)
            n.update(ids)
    return kept, n


def keep_records(rows: list[tuple[str, list[str]]], share: float, ratio: float) -> set[str]:
    """The records (id, classes) to keep: the highest cap with every class in at most `share` of the
    kept records; a cap of `ratio` times the second most frequent class where that is impossible or
    would keep less than half as many."""
    freq = Counter(c for _, ids in rows for c in ids)
    rare = 0.05 * len(rows)
    rows = sorted(rows, key=lambda r: (min(freq[c] for c in r[1]) >= rare, max(freq[c] for c in r[1]),
                                       hashlib.sha256(r[0].encode()).hexdigest()))
    top = sorted(freq.values(), reverse=True)
    kept = []
    for cap in range(top[0], 0, -1):
        got, n = _capped(rows, cap)
        if max(n.values()) <= share * len(got):
            kept = got
            break
    fallback, _ = _capped(rows, max(1, int(ratio * (top[1] if len(top) > 1 else top[0]))))
    return set(kept if 2 * len(kept) >= len(fallback) else fallback)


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
        keep = keep_records(rows, a.max_share, a.max_ratio)
        n = Counter(c for _, ids in rows for c in ids)
        left = Counter(c for rid, ids in rows if rid in keep for c in ids)
        for rid, ids in rows:
            if rid not in keep:
                drop[rid] = f"traits balance: {dim}={max(ids, key=lambda c: (n[c], c))}"
        two = sum(len(ids) > 1 for rid, ids in rows if rid in keep)
        print(f"{dim}: {len(rows)} -> {len(keep)} ({two} with two classes); " +
              ", ".join(f"{k} {n[k]}>{left[k]}" for k in sorted(n, key=n.get, reverse=True)))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(drop, f, indent=0)
    print(f"{len(drop)} records to leave out")


if __name__ == "__main__":
    main()
