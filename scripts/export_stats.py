"""Per-task statistics of a training export as a Markdown table (counts only, no text).

    python scripts/export_stats.py EXPORT_DIR --tokens tokens.json --dataset DATASET_DIR \
        [--previous OLD_EXPORT_DIR] --out stats.md

`--tokens` is the output of scripts/token_stats.py for the same export. `--previous` splits the
examples into those already in an earlier export and new ones. `--dataset` (the source dataset with
{split}.jsonl.gz) gives the size of the source documents in words.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def rows(export: Path):
    with open(export / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["meta"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tokens = json.loads(a.tokens.read_text(encoding="utf-8"))["tasks"]
    old = {m["record_id"] for m in rows(a.previous)} if a.previous else set()
    n, new = Counter(), Counter()
    cores, formats, docs = defaultdict(Counter), defaultdict(set), defaultdict(set)
    for m in rows(a.export):
        t = m["task_id"]
        n[t] += 1
        new[t] += m["record_id"] not in old
        cores[t][(m["core"]["origin"], m["core"]["id"])] += 1
        formats[t].add(m["rendering"])
        docs[t].update(s["doc_id"] for s in m["sources"])
    if {t: v["examples"] for t, v in tokens.items()} != dict(n):
        raise SystemExit("the token statistics are of another export")
    used = set().union(*docs.values())
    size, source = {}, {}
    with gzip.open(a.dataset / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in used:
                size[d["id"]], source[d["id"]] = len(d["text"].split()), d["source"]
    if used - size.keys():
        raise SystemExit(f"{len(used - size.keys())} source documents are not in the dataset's train split")
    total = sum(v["tokens"] for v in tokens.values())

    def line(name, ts, bold=""):
        e, p, r = (sum(tokens[t][k] for t in ts) for k in ("examples", "prompt_tokens", "response_tokens"))
        ids = set().union(*(docs[t] for t in ts))
        return e, sum(new[t] for t in ts), len(ids), sum(size[i] for i in ids) / len(ids), p / e, r / e, (p + r) / total

    out = ["| family | tasks | examples | new | source documents | avg document (words) | avg prompt | avg response | share of tokens |",
           "|---|" + "---:|" * 8]
    fam = defaultdict(list)
    for t in sorted(n):
        fam[t.split(".")[0]].append(t)
    for f, ts in [*sorted(fam.items(), key=lambda x: -sum(n[t] for t in x[1])), ("**all**", list(n))]:
        e, w, d, z, p, r, s = line(f, ts)
        out.append(f"| {f} | {len(ts)} | {e:,} | {w:,} | {d:,} | {z:,.0f} | {p:,.0f} | {r:,.0f} | {s:.1%} |")
    out += ["", "| task | examples | new | source documents | avg document (words) | instructions | most used | output formats | avg prompt "
            "| avg response | p95 total | share of tokens |", "|---|" + "---:|" * 11]
    for f in sorted(fam):
        for t in fam[f]:
            e, w, d, z, p, r, s = line(t, [t])
            top = cores[t].most_common(1)[0][1] / e
            out.append(f"| `{t}` | {e:,} | {w:,} | {d:,} | {z:,.0f} | {len(cores[t])} | {top:.0%} | {len(formats[t])} | {p:,.0f} "
                       f"| {r:,.0f} | {tokens[t]['total_length']['p95']:,.0f} | {s:.2%} |")
    by_source = Counter(source.values())
    words = Counter()
    for i in used:
        words[source[i]] += size[i]
    out += ["", "| source | documents | words | avg document (words) |", "|---|---:|---:|---:|"]
    out += [f"| {k} | {c:,} | {words[k]:,} | {words[k] / c:,.0f} |" for k, c in by_source.most_common()]
    out.append(f"| **all** | {len(used):,} | {sum(words.values()):,} | {sum(words.values()) / len(used):,.0f} |")
    out += structure_table(a.export)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")


def structure_table(export: Path) -> list[str]:
    """The prompt-structure mixture (#138, meta["structure"]): example kinds, instruction position,
    system messages and instruction language, as counts and shares (empty for an export without it)."""
    from czech_gen.present.structure import count_keys

    c, n = Counter(), 0
    for m in rows(export):
        if "structure" in m:
            n += 1
            c.update(count_keys(m))
    if not n:
        return []
    out = ["", "| prompt structure | examples | share |", "|---|---:|---:|"]
    for group in ("kind", "position", "system", "language"):
        out += [f"| {k} | {v:,} | {v / n:.1%} |" for k, v in sorted(c.items()) if k.split(":")[0] == group]
    pairs = [(k, v) for k, v in c.items() if k.startswith("pair:")]
    if pairs:
        out += ["", "| combined task pair | examples |", "|---|---:|"]
        out += [f"| {k[5:]} | {v:,} |" for k, v in sorted(pairs, key=lambda x: -x[1])]
    return out


if __name__ == "__main__":
    main()
