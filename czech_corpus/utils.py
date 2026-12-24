"""Shared helpers: paths, JSONL I/O, deterministic hashing, polite HTTP, language heuristics."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("CZECH_CORPUS_DATA", REPO_ROOT / "data"))
RAW_DIR = DATA_ROOT / "raw"
SOURCES_DIR = DATA_ROOT / "sources"     # per-source normalized documents
DATASET_DIR = DATA_ROOT / "dataset"     # built, deduplicated, split releases

USER_AGENT = "czech-corpus-research/0.1 (academic research; polite crawler)"


# --------------------------------------------------------------------------- I/O
def open_text(path: Path, mode: str = "rt"):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open_text(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------- determinism
def stable_hash(*parts: Any) -> int:
    h = hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def stable_unit(*parts: Any) -> float:
    """Deterministic pseudo-random number in [0, 1) derived from ``parts``."""
    return stable_hash(*parts) / 2**64


# ----------------------------------------------------------------------- HTTP
class PoliteSession:
    """requests.Session with a disk cache and a minimum delay between requests."""

    def __init__(self, cache_dir: Path, delay: float = 1.0, encoding: str | None = None,
                 cache_only: bool = False, tolerate_errors: bool = False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.encoding = encoding
        self.cache_only = cache_only  # never touch the network; uncached pages count as missing
        # a long crawl skips a page that keeps failing (not cached, so a rerun retries it)
        # instead of aborting; the count is in ``failures``
        self.tolerate_errors = tolerate_errors
        self.failures = 0
        self.uncached = 0       # cache_only: pages not in the cache (failed or never fetched)
        self.fetched = 0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._last = 0.0

    def get_text(self, url: str) -> str | None:
        """Return the page text, or None on 404. Responses are cached on disk."""
        key = hashlib.sha1(url.encode()).hexdigest()
        cached = self.cache_dir / key[:2] / (key + ".gz")
        missing = cached.with_suffix(".404")
        if cached.exists():
            with gzip.open(cached, "rt", encoding="utf-8") as f:
                return f.read()
        if missing.exists():
            return None
        if self.cache_only:
            self.uncached += 1
            return None
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 404:
                missing.parent.mkdir(parents=True, exist_ok=True)
                missing.touch()
                return None
            if r.status_code >= 500 or r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            if r.status_code >= 400 and self.tolerate_errors:
                self.failures += 1
                return None
            r.raise_for_status()
            if self.encoding:
                r.encoding = self.encoding
            # newlines as a read from the cache gives them (gzip text mode), so a crawl and a
            # replay of its cache see the same text
            text = r.text.replace("\r\n", "\n").replace("\r", "\n")
            cached.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(cached, "wt", encoding="utf-8") as f:
                f.write(text)
            self.fetched += 1
            return text
        if self.tolerate_errors:
            self.failures += 1
            return None
        raise RuntimeError(f"failed to fetch {url}")


# ------------------------------------------------------- language heuristics
# Small sets of frequent function words that are (mostly) distinctive for the
# language. Enough to tell Czech from Slovak/German/English/Latin at paragraph level.
_STOP = {
    "cs": set("a je se na že to v ve s z do jsou jsem bylo byl by jako ale nebo také aby jest jeho jejich již však tak když který která které což pro při od ze jen ještě mezi podle tedy než bude býti byti".split()),
    "sk": set("je sa na že to v vo s zo do sú som bolo bol by ako ale alebo tiež aby jeho ich už však tak keď ktorý ktorá ktoré čo pre pri od len ešte medzi podľa teda než bude byť nie".split()),
    "de": set("der die das und ist nicht mit von zu den des dem ein eine auf für sich im es auch als an werden wird hat sind war aus bei nach wie".split()),
    "en": set("the and of to in is that for it with as was on be by this are from at or an which have not".split()),
    "la": set("et in est non ad cum quod qui quae sed ut per ex de enim sunt esse".split()),
}
_CS_ONLY = set("ř ě ů".split())
_SK_ONLY = set("ä ô ĺ ľ ŕ".split())
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def language_scores(text: str) -> dict[str, float]:
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    if not tokens:
        return {}
    scores = {lang: sum(t in stop for t in tokens) / len(tokens) for lang, stop in _STOP.items()}
    chars = text.lower()
    cs_c = sum(chars.count(c) for c in _CS_ONLY)
    sk_c = sum(chars.count(c) for c in _SK_ONLY)
    scores["cs"] += 3 * cs_c / len(tokens)
    scores["sk"] += 3 * sk_c / len(tokens)
    return scores


def guess_language(text: str, min_score: float = 0.05) -> str:
    s = language_scores(text)
    if not s:
        return "und"
    lang, best = max(s.items(), key=lambda kv: kv[1])
    return lang if best >= min_score else "und"


def czech_paragraphs(text: str, min_tokens: int = 8) -> tuple[str, float]:
    """Keep paragraphs that look Czech (short ones are kept if neighbours are Czech).

    Returns the filtered text and the fraction of characters kept.
    """
    sep = "\n\n" if "\n\n" in text else "\n"
    paras = [p for p in text.split(sep) if p.strip()]
    keep: list[bool | None] = []
    for p in paras:
        n = len(_TOKEN.findall(p))
        keep.append(None if n < min_tokens else guess_language(p) == "cs")
    # resolve short paragraphs from their nearest decided neighbour
    last = True
    for i, k in enumerate(keep):
        if k is None:
            keep[i] = last
        else:
            last = k
    kept = [p for p, k in zip(paras, keep) if k]
    out = sep.join(kept).strip()
    return out, (len(out) / max(1, len(text.strip())))
