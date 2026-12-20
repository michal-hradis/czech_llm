"""WMT news test sets 2019-2020 – document-level parallel news (cs<->en, cs->de).

``text`` is always the Czech side, one segment per line; ``variants`` holds the
aligned translation with the same number of lines (line i <-> line i).
``meta.original_language`` says whether the Czech side is original or a
(professional) translation. These sets are public benchmarks, so frontier
LLMs may have seen them; prefer other sources for held-out evaluation.
"""

from __future__ import annotations

import html
import re
import tarfile
from collections.abc import Iterator

from ..schema import Document, License
from ..utils import RAW_DIR

NAME = "wmt"
LICENSE = License(
    id="WMT test sets (research use)",
    redistribution="unknown",
    url="https://www.statmt.org/wmt20/translation-task.html",
    notes="Released for research/evaluation; underlying news articles remain copyrighted.",
)
# (year, pair, czech file, other file, other language)
SETS = [
    (2019, "encs", "newstest2019-encs-ref.cs.sgm", "newstest2019-encs-src.en.sgm", "en"),
    (2019, "csde", "newstest2019-csde-src.cs.sgm", "newstest2019-csde-ref.de.sgm", "de"),
    (2020, "csen", "newstest2020-csen-src.cs.sgm", "newstest2020-csen-ref.en.sgm", "en"),
    (2020, "encs", "newstest2020-encs-ref.cs.sgm", "newstest2020-encs-src.en.sgm", "en"),
]
_DOC = re.compile(r"<doc([^>]*)>(.*?)</doc>", re.S)
_SEG = re.compile(r"<seg[^>]*>(.*?)</seg>", re.S)


def _attr(attrs: str, name: str) -> str | None:
    m = re.search(rf'{name}="([^"]*)"', attrs)
    return m.group(1) if m else None


def _parse(sgm: str) -> dict[str, tuple[dict, list[str]]]:
    out = {}
    for attrs, body in _DOC.findall(sgm):
        segs = [html.unescape(s).strip() for s in _SEG.findall(body)]
        out[_attr(attrs, "docid")] = ({"genre": _attr(attrs, "genre"),
                                       "origlang": _attr(attrs, "origlang")}, segs)
    return out


def _read(tar: tarfile.TarFile, name: str) -> str:
    member = next(m for m in tar.getmembers() if m.name.endswith("/" + name) or m.name == name)
    return tar.extractfile(member).read().decode("utf-8")


def iter_documents(cfg: dict) -> Iterator[Document]:
    """One document per (year, docid). Sets sharing the Czech side (WMT19 en-cs and cs-de use the
    same Czech documents) are merged: every aligned translation becomes a variant."""
    years = set(cfg.get("years", [2019, 2020]))
    merged: dict[tuple[int, str], dict] = {}
    for year, pair, cs_file, other_file, other_lang in SETS:
        if year not in years:
            continue
        with tarfile.open(RAW_DIR / "wmt" / f"wmt{year % 100}-test.tgz") as tar:
            cs_docs = _parse(_read(tar, cs_file))
            other_docs = _parse(_read(tar, other_file))
        for docid in sorted(cs_docs):
            attrs, cs_segs = cs_docs[docid]
            other = other_docs.get(docid, ({}, []))[1]
            if len(other) != len(cs_segs):
                continue
            m = merged.setdefault((year, docid), {"cs": cs_segs, "variants": {}, "pairs": [],
                                                  "files": [], "origlang": None})
            if m["cs"] != cs_segs:  # different Czech text under the same docid: keep separately
                m = merged.setdefault((year, f"{docid}#{pair}"), {"cs": cs_segs, "variants": {},
                                      "pairs": [], "files": [], "origlang": None})
            m["variants"][other_lang] = "\n".join(other)
            m["pairs"].append(pair)
            m["files"] += [cs_file, other_file]
            m["origlang"] = m["origlang"] or attrs.get("origlang") or \
                other_docs.get(docid, ({}, []))[0].get("origlang") or pair[:2]
    for (year, docid), m in sorted(merged.items()):
        orig = m["origlang"]
        yield Document(
            source=NAME,
            source_id=f"newstest{year}/{docid}",
            title=None,
            text="\n".join(m["cs"]),
            genre="news",
            text_origin="born_digital",
            year=year,
            group_id=f"{NAME}:{docid.split('#')[0]}",
            collection=f"newstest{year}",
            license=LICENSE,
            url="https://www.statmt.org/",
            variants=m["variants"],
            provenance={"dataset": f"WMT{year % 100} test.tgz", "files": sorted(set(m["files"])),
                        "pairs": m["pairs"], "sampling": "all documents"},
            meta={"original_language": orig, "czech_is_translation": orig != "cs",
                  "alignment": "line-aligned segments (all variants)"},
        )
