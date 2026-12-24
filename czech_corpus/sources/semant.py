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
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from ..schema import Document, License, period_of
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


STATS: dict = {}   # of the last plan_excerpts (the prepare manifest records it as adapter_stats)


def extra_windows(chunks: list[dict], n: int, first: int, min_czech: float) -> list[tuple[int, int, float]]:
    """Non-overlapping windows of ``n`` chunks besides the first excerpt ``[first, first + n)``:
    the grid aligned to it (first + k*n), complete windows only, Czech share >= ``min_czech``."""
    ces, tagged = [0], [0]
    for c in chunks:
        k = len(c.get("text") or "")
        ces.append(ces[-1] + (k if c.get("language") == "ces" else 0))
        tagged.append(tagged[-1] + (k if c.get("language") else 0))
    out = []
    for s in list(range(first - n, -1, -n)) + list(range(first + n, len(chunks) - n + 1, n)):
        t = tagged[s + n] - tagged[s]
        share = (ces[s + n] - ces[s]) / t if t else 0.0
        if share >= min_czech:
            out.append((s, s + n, share))
    return out


def _load(input_dir: Path, sample: str, did: str) -> list[dict]:
    with open(input_dir / sample / f"{did}.jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    chunks.sort(key=lambda c: int(c.get("order") or 0))
    return chunks


def plan_excerpts(cfg: dict, input_dir: Path, samples: list[str]) -> dict[tuple[str, str], list[tuple]]:
    """Which excerpts to take: ``{(sample, document): [(start, end, share, index), ...]}``.

    Excerpt 0 of every document is the v0.2 one (``select_window``, same seed and key), taken
    for the first sample unconditionally (v0.2 has it) and for the others within the caps. Then
    round r = 1, 2, ... adds the r-th further window (``extra_windows``, seeded order) of every
    document, documents in seeded order, while the caps allow: ``max_excerpts_per_document``,
    ``max_excerpts_per_title_group``, ``max_chars_per_cell`` (period x genre) and
    ``max_chars_total``. A cap left out (or null) does not limit."""
    seed = cfg.get("seed", 0)
    n = int(cfg.get("excerpt_chunks", 12))
    min_window = float(cfg.get("min_window_czech_fraction", 0.9))
    min_doc = float(cfg.get("min_document_czech_fraction", 0.5))
    min_chars = int(cfg.get("min_chars", 1000))
    big = float("inf")
    per_doc = int(cfg.get("max_excerpts_per_document") or 1)
    per_group = cfg.get("max_excerpts_per_title_group") or big
    per_cell = cfg.get("max_chars_per_cell") or big
    total_cap = cfg.get("max_chars_total") or big

    docs = []                       # (order key, sample, did, group, cell, [windows with chars])
    for si, sample in enumerate(samples):
        with open(input_dir / f"{sample}.metadata.jsonl", encoding="utf-8") as f:
            rows = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["document"])
        for m in rows:
            did = m["document"]
            chunks = _load(input_dir, sample, did)
            if not chunks:
                continue
            s, e, share = select_window(chunks, n, min_window, seed, did)
            if share < min_doc:
                continue
            first = (s, e, share)
            extra = extra_windows(chunks, n, s, min_window)
            extra.sort(key=lambda w: stable_unit(seed, NAME, "extra", did, w[0]))
            wins = []
            for w in [first, *extra][:per_doc]:
                chars = len(join_chunks(chunks[w[0]:w[1]]))
                if chars >= min_chars:
                    wins.append((*w, chars))
                elif w is first:
                    break           # as v0.2: a document whose first excerpt is too short is skipped
            if not wins or wins[0][:3] != first:
                continue
            year, _ = year_of(m)
            cell = (period_of(year), genre_of(m))
            group = m.get("title_group") or did
            docs.append((stable_unit(seed, NAME, "order", sample, did), si, sample, did, group, cell, wins))
    docs.sort(key=lambda d: (d[1], d[0]))
    taken: dict[tuple[str, str], list[tuple]] = {}
    groups: Counter = Counter()
    cells: Counter = Counter()
    forced_groups: Counter = Counter()
    forced_cells: Counter = Counter()
    total = 0
    rounds = max((len(d[6]) for d in docs), default=0)
    for r in range(rounds):
        for _, si, sample, did, group, cell, wins in docs:
            if r >= len(wins):
                continue
            s, e, share, chars = wins[r]
            forced = r == 0 and si == 0
            if not forced and (groups[group] >= per_group or cells[cell] + chars > per_cell
                               or total + chars > total_cap):
                continue
            if r > 0 and (sample, did) not in taken:
                continue
            taken.setdefault((sample, did), []).append((s, e, share, r))
            groups[group] += 1      # a title group is capped across all samples
            cells[cell] += chars
            total += chars
            if forced:
                forced_groups[group] += 1
                forced_cells[cell] += chars
    # the base version's excerpts are kept even where they alone exceed a cap: report them
    STATS.clear()
    STATS.update({
        "documents": len(taken),
        "excerpts": sum(len(v) for v in taken.values()),
        "chars": total,
        "largest_title_groups": dict(Counter({str(k): v for k, v in groups.items()}).most_common(5)),
        "title_groups_over_cap_by_base_excerpts": {str(k): v for k, v in sorted(forced_groups.items())
                                                   if v > per_group},
        "cells_over_cap_by_base_excerpts": {f"{p} {g}": v for (p, g), v in sorted(forced_cells.items())
                                            if v > per_cell},
        "cells_at_cap": sorted(f"{p} {g}" for (p, g), v in cells.items() if v + 20000 > per_cell),
    })
    return taken


def iter_documents(cfg: dict) -> Iterator[Document]:
    if not cfg.get("input_dir"):
        raise ValueError("set semant.input_dir in configs/sources.yaml (or --set input_dir=...)")
    input_dir = resolve(cfg["input_dir"])
    samples = list(cfg.get("samples") or [cfg.get("sample", "sample.cz.2")])
    seed = cfg.get("seed", 0)
    excerpt_chunks = int(cfg.get("excerpt_chunks", 12))
    min_window = float(cfg.get("min_window_czech_fraction", 0.9))
    cutoff = int(cfg.get("public_domain_before_year", 1900))
    multi = int(cfg.get("max_excerpts_per_document") or 1) > 1 or len(samples) > 1
    plan = plan_excerpts(cfg, input_dir, samples)
    for sample in samples:
        with open(input_dir / f"{sample}.metadata.jsonl", encoding="utf-8") as f:
            rows = sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["document"])
        for m in rows:
            did = m["document"]
            if (sample, did) not in plan:
                continue
            chunks = _load(input_dir, sample, did)
            for s, e, share, index in sorted(plan[(sample, did)]):
                yield _document(m, chunks, s, e, share, index, sample, input_dir, seed, excerpt_chunks,
                                min_window, cutoff, multi)


def _document(m, chunks, s, e, share, index, sample, input_dir, seed, excerpt_chunks, min_window, cutoff,
              multi) -> Document:
    did = m["document"]
    part = chunks[s:e]
    text = join_chunks(part)
    year, year_field = year_of(m)
    lic = LICENSE_OLD if (year is not None and year < cutoff) else LICENSE_RESTRICTED
    # parts of one multi-volume book share a group (same split); other documents stand alone, and
    # all excerpts of one document share its group
    group = m.get("parent_id") if m.get("record_type") == "monographunit" and m.get("parent_id") else did
    mj = m.get("metadata_json") or {}
    authors = [a for a in ((mj.get("Author") or [[]])[0] or []) if a]
    sampling = (f"stratified document sample ({sample}.metadata.jsonl); one excerpt of "
                f"{excerpt_chunks} chunks per document, random start among windows with "
                f">= {min_window:.0%} Czech; seed {seed}")
    if multi:
        sampling += ("; further non-overlapping excerpts of the same document within the caps of "
                     "configs/sources.v0.3.yaml")
    meta = {k: v for k, v in {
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
    }.items() if v not in (None, "", [])}
    if multi:
        meta["excerpt_index"] = index
        meta["sample"] = sample
    return Document(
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
            "sampling": sampling,
            "kramerius_uuid": f"uuid:{did}",
            "library": m.get("library"),
            "public_libraries": (m.get("public_libraries") or "").split(";"),
            "parent_uuid": f"uuid:{m['parent_id']}" if m.get("parent_id") else None,
            "chunk_orders": [part[0]["order"], part[-1]["order"]],
            "chunks_in_document": len(chunks),
            "pages": [part[0].get("from_page"), part[-1].get("to_page")],
            "start_page_id": part[0].get("start_page_id"),
        },
        meta=meta,
    )
