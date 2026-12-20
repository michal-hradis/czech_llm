"""semANT – OCR'd documents from Czech digital libraries (Kramerius: newspapers,
periodicals, books), 19th-20th century. Main source of historical Czech.

Expected input (``input_dir``), an export of the semANT Weaviate collections:

* ``documents*.jsonl[.gz]`` – one record per document with its uuid (``id``,
  ``uuid`` or ``_id``) and the Documents properties (``title``, ``documentType``,
  ``yearIssued``, ``dateIssued``, ``publisher``, ``placeOfPublication``,
  ``author``, ``language`` ...).
* ``chunks*.jsonl[.gz]`` – one record per text chunk with ``document`` (document
  uuid), ``order``, ``text``, ``from_page``/``to_page``, ``start_page_id``.

The field names are resolved leniently (see ``_doc_id``/``_chunk_doc``); adjust
them here if the export differs.

Sampling (three streaming passes, never loads the whole collection):
1. read document metadata; stratify by period x documentType and pick up to
   ``max_docs_per_period`` documents per period, spread evenly over types;
2. count chunks of the selected documents;
3. for every selected document take one contiguous excerpt of
   ``excerpt_chunks`` chunks starting at a seeded random position.
Text is kept exactly as OCR'd (line breaks, hyphenation, OCR errors).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from ..schema import Document, License, period_of
from ..utils import open_text, stable_unit

NAME = "semant"
LICENSE_PD = License(
    id="Public domain (digitized library holdings)",
    redistribution="unknown",
    url="https://www.digitalniknihovna.cz/",
    notes="Public-domain works made available via Czech digital libraries (Kramerius). The texts "
          "are in the public domain only if the author died >70 years ago (or anonymous works "
          ">70 years after publication); verify per document before redistribution. "
          "Internal research use within semANT.",
)
LICENSE_RESTRICTED = License(
    id="In copyright / library terms",
    redistribution="restricted",
    url="https://www.digitalniknihovna.cz/",
    notes="Document is likely still in copyright; usable internally under semANT library "
          "agreements, not for redistribution.",
)


def _files(input_dir: Path, stem: str) -> list[Path]:
    return sorted(p for p in input_dir.glob(f"{stem}*.jsonl*") if not p.name.endswith(".tmp"))


def _records(files: list[Path]) -> Iterator[dict]:
    for f in files:
        with open_text(f) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if isinstance(r.get("properties"), dict):  # raw Weaviate object
                        r = {**r["properties"], "id": r.get("uuid") or r.get("id"), **{
                            k: v for k, v in r.items() if k not in ("properties", "vector")}}
                    yield r


def _doc_id(r: dict) -> str | None:
    return r.get("id") or r.get("uuid") or r.get("_id") or r.get("_additional", {}).get("id")


def _chunk_doc(r: dict) -> str | None:
    d = r.get("document") or r.get("document_id") or r.get("documentId")
    if isinstance(d, list):
        d = d[0] if d else None
    if isinstance(d, dict):
        d = d.get("uuid") or d.get("id") or d.get("beacon", "").rsplit("/", 1)[-1]
    return d


def _year(r: dict) -> int | None:
    for k in ("yearIssued", "yearIssuedMetadata"):
        v = r.get(k)
        if isinstance(v, (int, float)) and 1400 < v < 2030:
            return int(v)
    for k in ("dateIssued", "dateIssuedMetadata"):
        m = re.match(r"(\d{4})", str(r.get(k) or ""))
        if m:
            return int(m.group(1))
    return None


def _genre(doc_type: str, title: str) -> str:
    t, ti = (doc_type or "").lower(), (title or "").lower()
    if "period" in t or "issue" in t or "article" in t:
        if re.search(r"noviny|listy|deník|denník|zprávy|hlasy|večerník|týdeník|národní politika|právo lidu", ti):
            return "news"
        return "periodical"
    if "monograph" in t or "book" in t or "kniha" in t:
        return "nonfiction"
    if "map" in t or "sheet" in t:
        return "other"
    return "other"


def iter_documents(cfg: dict) -> Iterator[Document]:
    if not cfg.get("input_dir"):
        raise ValueError("set semant.input_dir in configs/sources.yaml (or --set input_dir=...)")
    input_dir = Path(cfg["input_dir"])
    seed = cfg.get("seed", 0)
    per_period = int(cfg.get("max_docs_per_period", 6000))
    excerpt_chunks = int(cfg.get("excerpt_chunks", 8))
    min_chars = int(cfg.get("min_chars", 1000))
    copyright_cutoff = int(cfg.get("public_domain_before_year", 1900))

    # pass 1: metadata + stratified selection ------------------------------------
    meta: dict[str, dict] = {}
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in _records(_files(input_dir, "documents")):
        did = _doc_id(r)
        if not did:
            continue
        lang = str(r.get("language") or "").lower()
        if lang and not lang.startswith(("cs", "ces", "cze")):
            continue
        year = _year(r)
        keep = {k: r.get(k) for k in ("title", "documentType", "dateIssued", "publisher",
                                      "placeOfPublication", "author", "partNumber", "partName",
                                      "subtitle", "language")}
        keep["year"] = year
        meta[did] = keep
        strata[(period_of(year), str(r.get("documentType")))].append(did)
    selected: set[str] = set()
    by_period: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for (period, dtype), ids in strata.items():
        ids.sort(key=lambda i: stable_unit(seed, NAME, i))
        by_period[period].append((dtype, ids))
    for period, groups in by_period.items():
        # round-robin over document types so that rare types are represented
        quota, picked = per_period, 0
        pos = 0
        while picked < quota and any(pos < len(ids) for _, ids in groups):
            for _, ids in groups:
                if pos < len(ids) and picked < quota:
                    selected.add(ids[pos])
                    picked += 1
            pos += 1

    # pass 2: chunk counts ------------------------------------------------------------
    chunk_files = _files(input_dir, "chunks")
    orders: dict[str, list[int]] = defaultdict(list)
    for r in _records(chunk_files):
        did = _chunk_doc(r)
        if did in selected:
            orders[did].append(int(r.get("order") or 0))
    window: dict[str, tuple[int, int]] = {}
    for did, os_ in orders.items():
        os_.sort()
        start_idx = int(stable_unit(seed, NAME, "start", did) * max(1, len(os_) - excerpt_chunks + 1))
        sel = os_[start_idx:start_idx + excerpt_chunks]
        window[did] = (sel[0], sel[-1])

    # pass 3: collect excerpts ------------------------------------------------------------
    parts: dict[str, list[dict]] = defaultdict(list)
    for r in _records(chunk_files):
        did = _chunk_doc(r)
        w = window.get(did)
        if w and w[0] <= int(r.get("order") or 0) <= w[1]:
            parts[did].append({k: r.get(k) for k in ("order", "text", "from_page", "to_page",
                                                     "start_page_id", "end_paragraph")})
    for did in sorted(parts):
        chunks = sorted(parts[did], key=lambda c: c["order"])
        pieces = []
        for c in chunks:
            pieces.append((c["text"] or "").strip())
            pieces.append("\n\n" if c.get("end_paragraph") else "\n")
        text = "".join(pieces).strip()
        if len(text) < min_chars:
            continue
        m = meta[did]
        year = m["year"]
        lic = LICENSE_PD if (year is not None and year < copyright_cutoff) else LICENSE_RESTRICTED
        yield Document(
            source=NAME,
            source_id=f"{did}:{chunks[0]['order']}",
            title=m.get("title"),
            text=text,
            genre=_genre(m.get("documentType"), m.get("title")),
            text_origin="ocr",
            year=year,
            date=str(m["dateIssued"])[:10] if m.get("dateIssued") else None,
            url=None,  # library-specific; the Kramerius uuid is in provenance.kramerius_uuid
            group_id=f"{NAME}:{did}",
            collection=m.get("title"),
            license=lic,
            provenance={"dataset": f"semANT export ({input_dir.name})",
                        "sampling": f"<= {per_period} docs/period, round-robin over documentType; "
                                    f"one excerpt of {excerpt_chunks} chunks per document; seed {seed}",
                        "kramerius_uuid": f"uuid:{did}",
                        "chunk_orders": [chunks[0]["order"], chunks[-1]["order"]],
                        "pages": [chunks[0].get("from_page"), chunks[-1].get("to_page")],
                        "start_page_id": chunks[0].get("start_page_id")},
            meta={k: v for k, v in m.items() if k not in ("year",) and v},
        )
