"""Czech parliamentary stenographic records, 1848-today (psp.cz digital repository).

Covers the Bohemian Diet (1861-1913, OCR with original orthography, mixed with
German), Czechoslovak and Czech parliaments (1918-today). Records are official
works (úřední dílo, §3 Copyright Act 121/2000 Sb.) and not protected by
copyright. Historical pages are uncorrected OCR; modern ones born-digital.

Sampling: for every parliamentary body/term, ``sessions_per_term`` sessions
and up to ``pages_per_session`` stenographic pages per session (seeded). One
page (a section of a session, typically a few printed pages) is one document;
``group_id`` is the session so a session never straddles splits.
Non-Czech paragraphs (German, Slovak) are dropped and the kept fraction is
recorded in ``meta.czech_fraction``.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from urllib.parse import urljoin

from ..schema import Document, License
from ..utils import RAW_DIR, PoliteSession, czech_paragraphs, stable_unit

NAME = "psp"
BASE = "https://www.psp.cz"
LICENSE = License(
    id="Official work (§3 zák. 121/2000 Sb.)",
    redistribution="allowed",
    url="https://www.psp.cz/eknih/",
    notes="Official parliamentary records are excluded from copyright protection under Czech law.",
)
_MONTHS = {m: i + 1 for i, m in enumerate(
    "ledna února března dubna května června července srpna září října listopadu prosince".split())}


def _links(page: str, base: str) -> list[str]:
    return [urljoin(base, h.split("#")[0]) for h in re.findall(r'href="([^"]+)"', page)]


def _terms(s: PoliteSession) -> list[str]:
    page = s.get_text(f"{BASE}/eknih/index.htm") or ""
    terms = sorted(set(re.findall(r'href="/eknih/(\d{4}[^/"]*)/index.htm"', page)))
    return terms


def _stenprot_indexes(s: PoliteSession, term: str) -> list[str]:
    """Find stenographic-record index pages for a term (search two levels deep)."""
    found, frontier = set(), [f"{BASE}/eknih/{term}/index.htm"]
    for _ in range(3):
        nxt = []
        for url in frontier:
            page = s.get_text(url) or ""
            for link in _links(page, url):
                if f"/eknih/{term}/" not in link:
                    continue
                if link.endswith("stenprot/"):
                    link += "index.htm"
                if link.endswith("stenprot/index.htm"):
                    found.add(link)
                elif re.search(rf"/eknih/{term}/([a-z0-9]+/)?[a-z0-9]+/index\.htm$", link) \
                        and "stenprot" not in link and "tisky" not in link and "rejstrik" not in link \
                        and link not in frontier:
                    nxt.append(link)
        if found:
            break
        frontier = sorted(set(nxt))[:20]
    return sorted(found)


def _sessions(s: PoliteSession, index_url: str) -> list[str]:
    page = s.get_text(index_url) or ""
    dirs = sorted(set(re.findall(r'href="(?:[^"]*/)?(\d{3}schuz)/', page)))
    return [urljoin(index_url, d + "/") for d in dirs]


def _session_pages(s: PoliteSession, session_url: str, max_probe: int = 25) -> list[str]:
    page = s.get_text(session_url + "index.htm") or ""
    pages = set(re.findall(r"\b(s\d{6}\.htm)", page))
    if not pages:  # modern layout: day overviews NN-K.html list the pages
        for day in sorted(set(re.findall(r'(?<![\w-])(\d+-\d+\.html)', page))):
            pages |= set(re.findall(r"\b(s\d{6}\.htm)", s.get_text(session_url + day) or ""))
    if not pages:  # old layout without a session index: probe sequential pages
        num = re.search(r"(\d{3})schuz/$", session_url).group(1)
        for i in range(1, max_probe + 1):
            name = f"s{num}{i:03d}.htm"
            if s.get_text(session_url + name) is None:
                break
            pages.add(name)
    return [session_url + p for p in sorted(pages)]


def _extract(page: str) -> tuple[str, str | None]:
    m = re.search(r'<div id="main-content">(.*?)<div class="document-nav no-print">', page, re.S)
    body = m.group(1) if m else page
    date = re.search(r'<p class="date">(.*?)</p>', body, re.S)
    date_s = html.unescape(re.sub(r"<[^>]+>", "", date.group(1))).replace("\xa0", " ").strip() \
        if date else None
    body = re.sub(r'<div class="document-nav">.*?</div>', "", body, flags=re.S)
    body = re.sub(r"<br\s*/?>", "\n", body)
    body = re.sub(r"</p>|<p[^>]*>|</h\d>|<h\d[^>]*>", "\n\n", body)
    body = re.sub(r"<[^>]+>", "", body)
    text = html.unescape(body).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, date_s


def _iso_date(date_s: str | None, fallback_year: int) -> tuple[int, str | None]:
    if date_s:
        m = re.search(r"(\d{1,2})\.\s*(\w+)\s+(\d{4})", date_s)
        if m:
            year = int(m.group(3))
            month = _MONTHS.get(m.group(2).lower())
            if month:
                return year, f"{year:04d}-{month:02d}-{int(m.group(1)):02d}"
            return year, str(year)
    return fallback_year, None


# of the last run (the prepare manifest records it as adapter_stats): requests_failed counts
# pages skipped after repeated errors (tolerate_errors), pages_not_in_cache the pages a cache_only
# replay could not find (a failed page of the crawl, or one never fetched)
STATS: dict = {}


def iter_documents(cfg: dict) -> Iterator[Document]:
    seed = cfg.get("seed", 0)
    sessions_per_term = int(cfg.get("sessions_per_term", 6))
    pages_per_session = int(cfg.get("pages_per_session", 4))
    min_chars = int(cfg.get("min_chars", 800))
    min_czech = float(cfg.get("min_czech_fraction", 0.2))
    hist_sessions = int(cfg.get("sessions_per_term_before_1945", sessions_per_term))
    max_empty_pages = int(cfg.get("max_empty_pages", 3))
    max_empty_sessions = int(cfg.get("max_empty_sessions", 3))
    s = PoliteSession(RAW_DIR / "psp" / "http_cache", delay=float(cfg.get("delay", 1.0)),
                      encoding="cp1250", cache_only=bool(cfg.get("cache_only", False)),
                      tolerate_errors=bool(cfg.get("tolerate_errors", False)))
    terms = _terms(s)
    only = cfg.get("terms")
    if only:
        terms = [t for t in terms if t in only]
    # Slovak legislatures (SNR, NR SR, Slovak Diet 1939) record debates in Slovak
    skip = re.compile(cfg.get("skip_terms_regex", r"(snr|\d{4}nr|ssr|ssk)$"))
    terms = [t for t in terms if not skip.search(t)]
    STATS.clear()
    STATS.update(terms=len(terms), pages_fetched=0, requests_failed=0, pages_not_in_cache=0)
    for term in terms:
        term_year = int(term[:4])
        sessions = [sess for idx in _stenprot_indexes(s, term) for sess in _sessions(s, idx)]
        sessions.sort(key=lambda u: stable_unit(seed, NAME, u))
        quota = hist_sessions if term_year < 1945 else sessions_per_term
        used_sessions = empty_sessions = 0
        for tried, sess in enumerate(sessions):
            # stop when the quota is filled, the term looks scan-only (images without text),
            # or too many sessions yield nothing usable (e.g. mostly German)
            if used_sessions >= quota or empty_sessions >= max_empty_sessions or tried >= 3 * quota:
                break
            pages = _session_pages(s, sess)
            pages.sort(key=lambda u: stable_unit(seed, NAME, u))
            emitted = no_text = 0
            for url in pages:
                if emitted >= pages_per_session or (emitted == 0 and no_text >= max_empty_pages):
                    break
                raw = s.get_text(url)
                if not raw:
                    continue
                text, date_s = _extract(raw)
                if len(text) < 200:
                    no_text += 1
                    continue
                text, cz_frac = czech_paragraphs(text)
                if len(text) < min_chars or cz_frac < min_czech:
                    continue
                year, iso = _iso_date(date_s, term_year)
                emitted += 1
                rel = url.removeprefix(f"{BASE}/eknih/")
                yield Document(
                    source=NAME,
                    source_id=rel.removesuffix(".htm"),
                    title=f"Stenoprotokol {rel.split('/stenprot/')[0]} – {date_s or term}",
                    text=text,
                    genre="administrative",
                    text_origin="ocr" if year < 1993 else "born_digital",
                    year=year,
                    date=iso,
                    url=url,
                    group_id=f"{NAME}:{sess.removeprefix(BASE + '/eknih/')}",
                    collection=term,
                    license=LICENSE,
                    provenance={"dataset": "psp.cz digitální repozitář (eknih)",
                                "sampling": f"{sessions_per_term} sessions/term, "
                                            f"{pages_per_session} pages/session, seed {seed}"},
                    meta={"czech_fraction": round(cz_frac, 3),
                          "subgenre": "parliamentary debate (spoken, stenographic record)",
                          "text_origin_note": "pre-1993 records are scanned and OCR'd; "
                                              "assumed uncorrected"},
                )
            if emitted:
                used_sessions += 1
            elif no_text:
                empty_sessions += 1
        STATS.update(terms=len(terms), pages_fetched=s.fetched, requests_failed=s.failures,
                     pages_not_in_cache=s.uncached)
