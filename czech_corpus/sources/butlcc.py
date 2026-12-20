"""BUT-LCC (BUT-FIT/BUT-LCC on Hugging Face) – large cleaned Czech corpus.

Records: ``{id, part, title, text, ugly, ugly_score}``. Parts: CulturaX, hplt,
TenTen-cs-2017, bubing-crawl-cz-* (BUT crawl), cs_media (news media),
idnes_comments (online news discussions), historical (OCR from the Czech
Digital Library, no dates), cswiki-20230101.

Gated: needs accepted access and ``HF_TOKEN`` (env) or a saved HF login.

Selective access only: shards (~15 GB gz each, records shuffled across parts)
are streamed from their beginning and reading stops as soon as every per-part
quota is filled (or ``max_records_scanned`` is reached). Nothing but the
sampled documents is stored; the full corpus is NOT downloaded (issue #2).
Taking the first qualifying records of a shuffled shard is a random sample and
is deterministic for a fixed shard order.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import requests

from ..schema import Document, License

NAME = "butlcc"
REPO = "BUT-FIT/BUT-LCC"

# part -> (genre, approximate year of the text, text origin, note)
PARTS = {
    "CulturaX": ("web", 2020, "born_digital", "mC4/OSCAR web crawls 2019-2022"),
    "hplt": ("web", 2022, "born_digital", "HPLT v1.2 web crawl"),
    "TenTen-cs-2017": ("web", 2017, "born_digital", "csTenTen17 web corpus"),
    "bubing-crawl-cz-20200901": ("web", 2020, "born_digital", "BUT crawl 2020-09"),
    "bubing-crawl-cz-20230224": ("web", 2023, "born_digital", "BUT crawl 2023-02"),
    "cs_media": ("news", 2022, "born_digital", "Czech news media"),
    "idnes_comments": ("spoken", 2020, "born_digital", "online discussions under iDNES.cz articles"),
    "historical": ("other", None, "ocr", "OCR from the Czech Digital Library (since 1850), undated"),
    "cswiki-20230101": ("encyclopedic", 2023, "born_digital", "Czech Wikipedia"),
}
_LICENSE_NOTES = {
    "CulturaX": "CulturaX terms (mC4: ODC-BY; OSCAR: CC0 packaging); texts copyrighted by their authors",
    "hplt": "HPLT v1.2 terms (CC0 packaging); texts copyrighted by their authors",
    "TenTen-cs-2017": "NLP Centre Web Corpus License Agreement",
    "historical": "Czech Digital Library documents (public domain status not verified)",
    "cswiki-20230101": "CC BY-SA 4.0",
}

_SENT_END = re.compile(r"[.!?…:\"“”)]\s*$")


def _token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        p = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
        if p.exists():
            tok = p.read_text().strip()
    if not tok:
        raise PermissionError("BUT-LCC is gated: request access on Hugging Face and set HF_TOKEN")
    return tok


def _stream(shard: str) -> Iterator[dict]:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{shard}.jsonl.gz"
    with requests.get(url, headers={"Authorization": f"Bearer {_token()}"}, stream=True,
                      timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = False
        with gzip.GzipFile(fileobj=r.raw) as gz:
            for line in io.TextIOWrapper(gz, encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)


def prose_fraction(text: str) -> float:
    """Fraction of characters in lines that look like running prose (>= 6 words, sentence end)."""
    total = good = 0
    for line in text.split("\n"):
        n = len(line)
        total += n
        if len(line.split()) >= 6 and _SENT_END.search(line):
            good += n
    return good / max(1, total)


def iter_documents(cfg: dict) -> Iterator[Document]:
    quotas: dict[str, int] = dict(cfg.get("quotas") or {})
    min_chars, max_chars = int(cfg.get("min_chars", 800)), int(cfg.get("max_chars", 50000))
    min_prose = float(cfg.get("min_prose_fraction", 0.75))
    max_scan = int(cfg.get("max_records_scanned", 1_500_000))
    filled: Counter = Counter()
    scanned = 0
    for shard in cfg.get("shards", ["train_0"]):
        for i, r in enumerate(_stream(shard)):
            scanned += 1
            if scanned > max_scan or all(filled[p] >= q for p, q in quotas.items()):
                return
            part = r.get("part")
            if filled[part] >= quotas.get(part, 0) or r.get("ugly"):
                continue
            text = r.get("text") or ""
            if not (min_chars <= len(text) <= max_chars):
                continue
            pf = prose_fraction(text)
            if part != "idnes_comments" and pf < min_prose:  # boilerplate, e-shops, menus
                continue
            genre, year, origin, note = PARTS.get(part, ("web", None, "born_digital", part))
            rid = str(r.get("id") or f"{shard}-{i}")
            title = r.get("title") or None
            filled[part] += 1
            yield Document(
                source=NAME,
                source_id=rid.strip("<>").removeprefix("urn:"),
                title=title,
                text=text,
                genre=genre,
                text_origin=origin,
                year=year,
                group_id=f"{NAME}:{part}:{title}" if part == "idnes_comments" and title
                else f"{NAME}:{rid}",
                collection=part,
                license=License(
                    id=f"BUT-LCC ({part})",
                    redistribution="allowed" if part == "cswiki-20230101" else "restricted",
                    url="https://huggingface.co/datasets/BUT-FIT/BUT-LCC",
                    notes=_LICENSE_NOTES.get(part, "third-party web text; copyrighted by authors"),
                ),
                provenance={"dataset": f"hf:{REPO}", "file": f"{shard}.jsonl.gz",
                            "record_index": i,
                            "sampling": "first qualifying records per part in shard order, "
                                        f"quotas {quotas}"},
                meta={"part_note": note,
                      "year_semantics": f"approximate ({note})" if year else None,
                      "ugly_score": r.get("ugly_score"),
                      "prose_fraction": round(pf, 3),
                      "subgenre": "online discussion" if part == "idnes_comments" else None},
            )
