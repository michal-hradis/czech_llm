"""Dataset statistics: sizes and source/period/genre/origin/license distributions per split."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .schema import GENRES, PERIODS
from .utils import read_jsonl

SPLITS = ("train", "validation", "test")
DIMENSIONS = ("source", "period", "genre", "text_origin", "redistribution")


def _key(d: dict, dim: str) -> str:
    if dim == "redistribution":
        return d["license"]["redistribution"]
    return str(d.get(dim))


def compute(dataset_dir: Path) -> dict:
    cells = defaultdict(lambda: [0, 0, 0])  # (split, dim, value) -> docs, chars, words
    lengths = defaultdict(list)
    cross = defaultdict(lambda: [0, 0])     # (period, genre) -> docs, words (all splits)
    for split in SPLITS:
        f = dataset_dir / f"{split}.jsonl.gz"
        if not f.exists():
            continue
        for d in read_jsonl(f):
            for dim in ("total",) + DIMENSIONS:
                val = "all" if dim == "total" else _key(d, dim)
                for s in (split, "all"):
                    c = cells[(s, dim, val)]
                    c[0] += 1
                    c[1] += d["n_chars"]
                    c[2] += d["n_words"]
            lengths[d["source"]].append(d["n_words"])
            cross[(d["period"], d["genre"])][0] += 1
            cross[(d["period"], d["genre"])][1] += d["n_words"]
    out: dict = {"splits": {}, "length_words": {}, "period_x_genre": {}}
    for (split, dim, val), (n, ch, w) in sorted(cells.items()):
        out["splits"].setdefault(split, {}).setdefault(dim, {})[val] = {"docs": n, "chars": ch, "words": w}
    for src, ls in sorted(lengths.items()):
        a = np.array(ls)
        out["length_words"][src] = {p: int(np.percentile(a, q)) for p, q in
                                   (("p10", 10), ("median", 50), ("p90", 90), ("max", 100))}
    for (p, g), (n, w) in sorted(cross.items()):
        out["period_x_genre"].setdefault(p, {})[g] = {"docs": n, "words": w}
    return out


def _fmt(n: int) -> str:
    if n >= 10**6:
        return f"{n / 10**6:.1f}M"
    if n >= 10**3:
        return f"{n / 10**3:.1f}k"
    return str(n)


def to_markdown(st: dict) -> str:
    lines = ["# Dataset statistics", ""]
    tot = st["splits"].get("all", {}).get("total", {}).get("all", {"docs": 0, "chars": 0, "words": 0})
    lines += [f"Total: **{tot['docs']:,} documents**, {_fmt(tot['words'])} words, "
              f"{_fmt(tot['chars'])} characters.", ""]
    lines += ["## Splits", "", "| split | docs | words | chars |", "|---|---:|---:|---:|"]
    for s in SPLITS:
        c = st["splits"].get(s, {}).get("total", {}).get("all")
        if c:
            lines.append(f"| {s} | {c['docs']:,} | {_fmt(c['words'])} | {_fmt(c['chars'])} |")
    for dim in DIMENSIONS:
        vals = st["splits"].get("all", {}).get(dim, {})
        order = list(PERIODS) if dim == "period" else (list(GENRES) if dim == "genre" else sorted(vals))
        lines += ["", f"## By {dim}", "",
                  f"| {dim} | docs | words | % words | test docs | validation docs |",
                  "|---|---:|---:|---:|---:|---:|"]
        for v in order:
            if v not in vals:
                continue
            c = vals[v]
            t = st["splits"].get("test", {}).get(dim, {}).get(v, {}).get("docs", 0)
            va = st["splits"].get("validation", {}).get(dim, {}).get(v, {}).get("docs", 0)
            lines.append(f"| {v} | {c['docs']:,} | {_fmt(c['words'])} | "
                         f"{100 * c['words'] / max(1, tot['words']):.1f} | {t:,} | {va:,} |")
    genres = [g for g in GENRES if any(g in row for row in st["period_x_genre"].values())]
    lines += ["", "## Period × genre (documents / words)", "",
              "| period | " + " | ".join(genres) + " |", "|---|" + "---:|" * len(genres)]
    for p in PERIODS:
        row = st["period_x_genre"].get(p)
        if row:
            lines.append(f"| {p} | " + " | ".join(
                f"{row[g]['docs']:,} / {_fmt(row[g]['words'])}" if g in row else "" for g in genres) + " |")
    lines += ["", "## Document length in words, by source", "",
              "| source | p10 | median | p90 | max |", "|---|---:|---:|---:|---:|"]
    for src, q in st["length_words"].items():
        lines.append(f"| {src} | {q['p10']:,} | {q['median']:,} | {q['p90']:,} | {q['max']:,} |")
    return "\n".join(lines) + "\n"


def write_stats(dataset_dir: Path) -> dict:
    st = compute(Path(dataset_dir))
    (dataset_dir / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    (dataset_dir / "stats.md").write_text(to_markdown(st), encoding="utf-8")
    return st
