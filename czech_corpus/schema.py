"""Common document-level representation shared by all sources.

Every source adapter emits ``Document`` records; everything downstream
(filtering, deduplication, splitting, statistics, task generation) relies only
on this schema. See docs/format.md for the field-by-field description.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"

# Coarse periods follow milestones in Czech orthography and language history:
# pre-1800 (older orthography), 1800-1849 (National Revival, pre-1849 reform),
# 1850-1899, 1900-1944 (1902 Pravidla, interwar), 1945-1989, 1990-2009, 2010+.
PERIODS = (
    "pre1800",
    "1800-1849",
    "1850-1899",
    "1900-1944",
    "1945-1989",
    "1990-2009",
    "2010+",
    "unknown",
)

GENRES = (
    "news",            # newspapers, news agencies, news web
    "periodical",      # magazines, journals for general audience, calendars
    "fiction",         # prose, poetry, drama
    "nonfiction",      # books: popular, educational, religious, memoirs...
    "scientific",      # scholarly articles, theses, technical texts
    "administrative",  # official, legal, parliamentary records, regulations
    "spoken",          # transcribed speech, dialogues, subtitles, discussions
    "encyclopedic",    # Wikipedia and similar reference works
    "web",             # general web text not otherwise classified
    "other",
)

TEXT_ORIGINS = (
    "ocr",              # automatic OCR, uncorrected
    "ocr_corrected",    # OCR with (partial) manual correction
    "transcription",    # manual transcription / edition (e.g. Wikisource)
    "born_digital",
)

REDISTRIBUTION = ("allowed", "noncommercial", "restricted", "unknown")


def period_of(year: int | None) -> str:
    if year is None:
        return "unknown"
    if year < 1800:
        return "pre1800"
    if year < 1850:
        return "1800-1849"
    if year < 1900:
        return "1850-1899"
    if year < 1945:
        return "1900-1944"
    if year < 1990:
        return "1945-1989"
    if year < 2010:
        return "1990-2009"
    return "2010+"


@dataclass
class License:
    id: str                       # SPDX-like id or short name, e.g. CC-BY-SA-4.0
    redistribution: str           # one of REDISTRIBUTION
    url: str | None = None
    notes: str | None = None


@dataclass
class Document:
    source: str                   # adapter name, e.g. "wikipedia"
    source_id: str                # stable id within the source
    text: str                     # original text: orthography and OCR errors kept
    genre: str
    text_origin: str
    license: License
    title: str | None = None
    year: int | None = None
    date: str | None = None       # ISO date or partial date, as known
    language: str = "cs"
    url: str | None = None
    group_id: str | None = None   # docs sharing it never cross split boundaries
    collection: str | None = None # sub-collection inside a source
    variants: dict[str, str] = field(default_factory=dict)  # normalized/corrected/translations
    provenance: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source}:{self.source_id}"

    @property
    def period(self) -> str:
        return period_of(self.year)

    def validate(self) -> None:
        assert self.genre in GENRES, self.genre
        assert self.text_origin in TEXT_ORIGINS, self.text_origin
        assert self.license.redistribution in REDISTRIBUTION, self.license
        assert self.text and self.text.strip(), f"empty text in {self.id}"
        assert "/" not in self.source and ":" not in self.source

    def to_json(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d = {"id": self.id, "schema_version": SCHEMA_VERSION, **d}
        d["period"] = self.period
        d["n_chars"] = len(self.text)
        d["n_words"] = count_words(self.text)
        d["text_sha1"] = hashlib.sha1(self.text.encode("utf-8")).hexdigest()
        return d


_WORD = re.compile(r"\w+", re.UNICODE)


def count_words(text: str) -> int:
    return sum(1 for _ in _WORD.finditer(text))
