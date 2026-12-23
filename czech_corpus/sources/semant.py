"""semANT – OCR'd documents from Czech digital libraries (Kramerius: periodicals, books,
a few maps and prints), 1500s–2020s, mostly 1800–1990. Main source of historical Czech.

Input: a document sample exported from the semANT collection (``sample.cz.2``, see the
``README.md`` next to it), all files under ``input_dir``:

* ``<sample>/<uuid>.jsonl`` – one file per document, one JSON object per OCR text chunk
  (``text``, ``order``, ``language`` (ISO 639-3, per chunk), ``from_page``/``to_page``,
  ``start_page_id``, ``end_paragraph``). Chunks end at line breaks.
* ``<sample>.metadata.jsonl`` – one row per document: the stratum the sampler put it in
  (``stratum_class`` book/periodical/other, ``stratum_period``, ``title_group``), the
  library record it was taken from (``library``, ``public_libraries``, ``record_type``,
  ``title``, dates, ``publisher``, ``place``, ``parent_id``) and ``metadata_json``.

The document selection is already done by the stratified sampler (public in at least one
Kramerius library, > 50 % of characters in Czech chunks, quotas per class x period,
round-robin over periodical titles); this adapter keeps every listed document and takes
**one contiguous excerpt** of ``excerpt_chunks`` chunks from each. The excerpt start is a
seeded random position among windows whose Czech share is at least
``min_window_czech_fraction``; if no window qualifies the most Czech window is used, and
the document is skipped when even that one is below ``min_document_czech_fraction``.
Text is kept exactly as OCR'd (line breaks, hyphenation, OCR errors).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ..schema import Document, License
from .. import utils
from ..utils import stable_unit

NAME = "semant"
KRAMERIUS_URL = "https://www.digitalniknihovna.cz/"
LICENSE_OLD = License(
    id="Public domain (Kramerius public, published before 1900)",
    redistribution="unknown",
    url=KRAMERIUS_URL,
    notes="Made public by at least one Czech digital library (Kramerius), which libraries do for "
          "works they consider free of copyright. Published before 1900, so almost certainly in the "
          "public domain, but author death dates are not checked. Internal research use within "
          "semANT; verify per document before redistribution.",
)
LICENSE_RESTRICTED = License(
    id="Kramerius public, possibly in copyright",
    redistribution="restricted",
    url=KRAMERIUS_URL,
    notes="Made public by at least one Czech digital library (Kramerius), but published in 1900 or "
          "later (or undated), so the work may still be in copyright or public only under a library "
          "agreement. Internal research use only, not for redistribution.",
)

_YEAR = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_NEWS_TITLE = re.compile(
    r"noviny|nowiny|listy|deník|denník|zprávy|zpráwy|hlas|večerník|týdeník|posel|politika|"
    r"právo lidu|novinky|kurýr|courier|zwěstowatel|zvěstovatel|telegraf|tribuna",
    re.IGNORECASE)


def resolve(path: str | Path) -> Path:
    """A relative ``input_dir`` is relative to the data area (``CZECH_CORPUS_DATA``), like the
    raw inputs of the other adapters."""
    p = Path(path)
    return p if p.is_absolute() else utils.DATA_ROOT / p


def year_of(m: dict) -> tuple[int | None, str | None]:
    """Year of the document and the field it came from.

    Same rule as the sampler's ``stratum_period``: first valid year (1400-2026) of
    ``start_date``, then ``date_issued``, then ``date``.
    """
    for k in ("start_date", "date_issued", "date"):
        for y in _YEAR.findall(str(m.get(k) or "")):
            if 1400 <= int(y) <= 2026:
                return int(y), k
    return None, None


def genre_of(m: dict) -> str:
    cls = m.get("stratum_class")
    if cls == "periodical":
        return "news" if _NEWS_TITLE.search(m.get("title") or m.get("title_group") or "") else "periodical"
    if cls == "book":
        # The catalogue records carry no genre; books default to nonfiction (meta.genre_source).
        return "nonfiction"
    return "other"


def select_window(chunks: list[dict], n: int, min_czech: float, seed, key) -> tuple[int, int, float]:
    """Pick ``n`` contiguous chunks; returns (start index, end index exclusive, Czech share).

    The Czech share counts the characters of chunks tagged ``ces`` among chunks that carry a
    language tag (very short chunks have none and are neutral).
    """
    n = max(1, min(n, len(chunks)))
    ces = [0]
    tagged = [0]
    for c in chunks:
        k = len(c.get("text") or "")
        ces.append(ces[-1] + (k if c.get("language") == "ces" else 0))
        tagged.append(tagged[-1] + (k if c.get("language") else 0))
    shares = []
    for s in range(len(chunks) - n + 1):
        t = tagged[s + n] - tagged[s]
        shares.append((ces[s + n] - ces[s]) / t if t else 0.0)
    good = [s for s, f in enumerate(shares) if f >= min_czech]
    if good:
        s = good[int(stable_unit(seed, NAME, "start", key) * len(good))]
    else:
        s = max(range(len(shares)), key=lambda i: (shares[i], -i))
    return s, s + n, shares[s]


def join_chunks(chunks: list[dict]) -> str:
    pieces = []
    for c in chunks:
        pieces.append((c.get("text") or "").strip())
        pieces.append("\n\n" if c.get("end_paragraph") else "\n")
    return "".join(pieces).strip()


def iter_documents(cfg: dict) -> Iterator[Document]:
    if not cfg.get("input_dir"):
        raise ValueError("set semant.input_dir in configs/sources.yaml (or --set input_dir=...)")
    input_dir = resolve(cfg["input_dir"])
    sample = cfg.get("sample", "sample.cz.2")
    seed = cfg.get("seed", 0)
    excerpt_chunks = int(cfg.get("excerpt_chunks", 12))
    min_window = float(cfg.get("min_window_czech_fraction", 0.9))
    min_doc = float(cfg.get("min_document_czech_fraction", 0.5))
    min_chars = int(cfg.get("min_chars", 1000))
    cutoff = int(cfg.get("public_domain_before_year", 1900))

    meta_path = input_dir / f"{sample}.metadata.jsonl"
    with open(meta_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows.sort(key=lambda r: r["document"])
    for m in rows:
        did = m["document"]
        with open(input_dir / sample / f"{did}.jsonl", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
        if not chunks:
            continue
        chunks.sort(key=lambda c: int(c.get("order") or 0))
        s, e, share = select_window(chunks, excerpt_chunks, min_window, seed, did)
        if share < min_doc:
            continue
        part = chunks[s:e]
        text = join_chunks(part)
        if len(text) < min_chars:
            continue
        year, year_field = year_of(m)
        lic = LICENSE_OLD if (year is not None and year < cutoff) else LICENSE_RESTRICTED
        # parts of one multi-volume book share a group (same split); other documents stand alone
        group = m.get("parent_id") if m.get("record_type") == "monographunit" and m.get("parent_id") else did
        mj = m.get("metadata_json") or {}
        authors = [a for a in ((mj.get("Author") or [[]])[0] or []) if a]
        yield Document(
            source=NAME,
            source_id=f"{did}:{part[0]['order']}",
            title=m.get("title") or None,
            text=text,
            genre=genre_of(m),
            text_origin="ocr",
            year=year,
            date=(str(m.get("start_date"))[:10] if year_field == "start_date" else None),
            url=None,  # library-specific; see provenance.kramerius_uuid and provenance.library
            group_id=f"{NAME}:{group}",
            collection=m.get("title_group") or None,
            license=lic,
            provenance={
                "dataset": f"semANT document sample {sample} ({input_dir.name})",
                "sampling": f"stratified document sample ({sample}.metadata.jsonl); one excerpt of "
                            f"{excerpt_chunks} chunks per document, random start among windows with "
                            f">= {min_window:.0%} Czech; seed {seed}",
                "kramerius_uuid": f"uuid:{did}",
                "library": m.get("library"),
                "public_libraries": (m.get("public_libraries") or "").split(";"),
                "parent_uuid": f"uuid:{m['parent_id']}" if m.get("parent_id") else None,
                "chunk_orders": [part[0]["order"], part[-1]["order"]],
                "chunks_in_document": len(chunks),
                "pages": [part[0].get("from_page"), part[-1].get("to_page")],
                "start_page_id": part[0].get("start_page_id"),
            },
            meta={k: v for k, v in {
                "record_type": m.get("record_type"),
                "stratum_class": m.get("stratum_class"),
                "stratum_period": m.get("stratum_period"),
                "subtitle": m.get("subtitle"),
                "part_number": m.get("part_number"),
                "publisher": m.get("publisher"),
                "place": m.get("place"),
                "author": authors,
                "language_meta": m.get("language_meta"),
                "document_chars": m.get("chars"),
                "document_czech_fraction": m.get("ces_char_fraction"),
                "excerpt_czech_fraction": round(share, 3),
                "year_semantics": f"publication year from catalogue {year_field}" if year_field else None,
                "genre_source": "periodical title" if m.get("stratum_class") == "periodical"
                                else "default for books (no genre in catalogue)"
                                if m.get("stratum_class") == "book" else "record type",
            }.items() if v not in (None, "", [])},
        )
