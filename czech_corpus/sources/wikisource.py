"""Czech Wikisource – manually transcribed historical texts (mostly public domain).

Pages are transcriptions of printed editions (often scanned in Kramerius), so
they preserve historical orthography of the edition but not OCR errors. They
complement the OCR'd semANT material and can serve as corrected counterparts.
"""

from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator

import mwparserfromhell as mwp

from ..schema import Document, License
from ..utils import RAW_DIR, stable_unit

NAME = "wikisource"
DUMP = RAW_DIR / "wikisource" / "cswikisource-latest-pages-articles.xml.bz2"

# formatting templates whose first (or given) parameter is visible text
_KEEP_PARAM = {
    "prostrkaně": 1, "verzálky": 1, "kapitálky": 1, "uprostřed": 1, "vpravo": 1,
    "cizojazyčně": 2, "promluva": 1, "slovíčko": 1, "heslo": 1, "více": 1, "malé": 1,
    "velké": 1, "proložit": 1, "tučně": 1, "kurzíva": 1, "nadpis": 1,
}
_YEAR = re.compile(r"\b(1[4-9]\d\d|20[0-2]\d)\b")


def _clean_wikitext(wikitext: str) -> str:
    # footnotes, category/interwiki/file links and comments are not running text
    wikitext = re.sub(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>|<references\s*/?>|<!--.*?-->", "", wikitext,
                      flags=re.S | re.I)
    wikitext = re.sub(r"\[\[(?:Kategorie|Category|Soubor|File|Image|Obrázek):[^\]]*\]\]", "", wikitext,
                      flags=re.I)
    code = mwp.parse(wikitext)
    for tpl in code.filter_templates(recursive=False):
        name = str(tpl.name).strip().lower()
        idx = _KEEP_PARAM.get(name)
        try:
            if idx and tpl.has(str(idx)):
                code.replace(tpl, str(tpl.get(str(idx)).value))
            else:
                code.remove(tpl)
        except ValueError:
            pass
    text = code.strip_code(normalize=True, collapse=True, keep_template_params=False)
    text = re.sub(r"</?poem>|</?center>|</?div[^>]*>|<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]{1,80}>", "", text)
    text = re.sub(r"__[A-Z]+__", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _textinfo(wikitext: str) -> dict[str, str]:
    code = mwp.parse(wikitext)
    for tpl in code.filter_templates(recursive=False):
        if str(tpl.name).strip().lower().startswith("textinfo"):
            return {
                str(p.name).strip(): mwp.parse(str(p.value)).strip_code().strip()
                for p in tpl.params
            }
    return {}


_ENCYCLOPEDIAS = ("Ottův slovník naučný",)
_FICTION_KW = ("poezie", "povídky", "pohádky", "romány", "román", "drama", "básně", "báseň", "pověsti",
               "novely", "novela", "bajky", "verše", "písně", "divadelní hry", "fejetony", "humoresky")


def _genre(wikitext: str, info: dict[str, str], title: str, work_text: str = "") -> str:
    if title.startswith(_ENCYCLOPEDIAS):
        return "encyclopedic"
    cats = " ".join(re.findall(r"\[\[Kategorie:([^\]|]+)", wikitext + work_text)).lower()
    if "ottově slovníku" in cats or "encyklopedie" in cats or "slovník" in title.lower():
        return "encyclopedic"
    if "textinfojura" in wikitext.lower()[:200] or "zákon" in cats or "{{forma|zakon" in wikitext.lower():
        return "administrative"
    if "novinové články" in cats or "články v tisku" in cats or "ruch" in cats.split():
        return "news"
    if any(k in cats for k in _FICTION_KW) or any(k in title.lower().split("/")[0] for k in _FICTION_KW):
        return "fiction"
    if "<poem>" in wikitext or "{{verš" in wikitext.lower():
        return "fiction"
    return "nonfiction"


def _year(info: dict[str, str]) -> tuple[int | None, str | None]:
    for key in ("VYDÁNO", "ZDROJ"):
        m = _YEAR.search(info.get(key, ""))
        if m:
            return int(m.group(1)), key
    return None, None


def _license(code: str) -> License:
    c = code.upper()
    if c.startswith("PD"):
        return License(id=f"Public domain ({code})", redistribution="allowed",
                       url="https://cs.wikisource.org/wiki/Wikizdroje:Autorské_právo",
                       notes="Text in public domain; Wikisource markup/edition notes under CC BY-SA 4.0.")
    if "CC" in c or "GFDL" in c:
        return License(id=code, redistribution="allowed", url="https://cs.wikisource.org")
    return License(id=code or "unspecified", redistribution="unknown",
                   url="https://cs.wikisource.org/wiki/Wikizdroje:Autorské_právo")


def _iter_pages() -> Iterator[tuple[str, int, str]]:
    with bz2.open(DUMP, "rb") as f:
        title = ns = None
        for event, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = el.text
            elif tag == "ns":
                ns = int(el.text)
            elif tag == "text":
                text = el.text or ""
                if ns == 0 and title and not text.lstrip().lower().startswith("#redirect") \
                        and not text.lstrip().lower().startswith("#přesměruj"):
                    yield title, ns, text
            elif tag == "page":
                el.clear()


def iter_documents(cfg: dict) -> Iterator[Document]:
    min_chars = int(cfg.get("min_chars", 600))
    max_pages_per_work = int(cfg.get("max_pages_per_work", 20))
    encyclopedia_rate = float(cfg.get("encyclopedia_sample_rate", 0.15))
    seed = cfg.get("seed", 0)
    per_work: dict[str, list] = defaultdict(list)
    for title, _, wikitext in _iter_pages():
        if "{{rozcestník" in wikitext.lower() or "{{Rozcestník" in wikitext:
            continue
        work = title.split("/", 1)[0]
        if work in _ENCYCLOPEDIAS and "/" in title:
            # every entry is its own unit; sample the 27k entries instead of capping the work
            if stable_unit(seed, NAME, title) >= encyclopedia_rate:
                continue
            work = title
        per_work[work].append((title, wikitext))

    for work in sorted(per_work):
        pages = sorted(per_work[work], key=lambda p: stable_unit(seed, NAME, p[0]))
        main = [w for t, w in pages if t == work]
        work_text = main[0] if main else ""
        work_info = _textinfo(work_text) if work_text else {}
        emitted = 0
        for title, wikitext in pages:
            if emitted >= max_pages_per_work:
                break
            info = _textinfo(wikitext) or work_info
            if not work_info and info:
                work_info = info
            text = _clean_wikitext(wikitext)
            if len(text) < min_chars:
                continue
            year, year_field = _year(info)
            tr_lic = (info.get("LICENCE-PŘEKLAD") or "").upper()
            modern_translation = title.startswith("Encyklopedie Britannica 1911") or \
                tr_lic.startswith(("CC", "GFDL"))
            if modern_translation:  # translated by Wikisource volunteers: contemporary Czech
                year, year_field = 2015, "approximate (modern volunteer translation)"
            kramerius = re.findall(r"uuid:[0-9a-f-]{36}", wikitext)
            emitted += 1
            yield Document(
                source=NAME,
                source_id=title,
                title=title,
                text=text,
                genre=_genre(wikitext, info, title, work_text),
                text_origin="transcription",
                year=year,
                url="https://cs.wikisource.org/wiki/" + title.replace(" ", "_"),
                group_id=f"{NAME}:{work}",
                collection=work.split("/", 1)[0],
                license=_license(info.get("LICENCE", "")),
                provenance={
                    "dataset": "cswikisource-latest-pages-articles.xml.bz2",
                    "sampling": f"all works, <= {max_pages_per_work} pages per work, >= {min_chars} chars",
                    "edition_source": info.get("ZDROJ"),
                },
                meta={
                    "author": info.get("AUTOR"),
                    "translator": info.get("PŘELOŽIL"),
                    "year_semantics": (year_field if modern_translation else f"edition year from {year_field}")
                    if year else None,
                    "modern_translation": modern_translation,
                    "kramerius_uuids": sorted(set(kramerius))[:5],
                },
            )
