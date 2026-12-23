"""ext.metadata from catalogue metadata located in the text (#34).

The reference values are the document's own catalogue record: Wikisource works (title, author,
edition year) and semANT/Kramerius items (title, single author, publisher, place, year). A value is
used only when it is visible in the input, the first 20-300 words of the document: it is located
case-insensitively, the words separated by any whitespace or a line-break hyphen. The requested
`fields` are a drawn subset (at least `min_fields`, default 2) of the located ones, so no field is
ever null: a value the catalogue lacks may still be printed on the page, and a null could be
wrong.

Values: `nazev`, `autor` and `vydavatel` are the source's exact form (OCR errors and capitals
included, edge punctuation stripped); `misto` is the catalogue's nominative (located verbatim);
`datum` is the catalogue year (YYYY) written as a year in the text. A year or a place counts only
on a short line (at most 12 words: a title page, masthead or colophon line), a title, author or
publisher must start with a capital letter where it is written, and every record has
a title, author or publisher among its fields: the dataset texts of semANT are excerpts, not
always the document's first page, and a year with a place alone is often running text. Not
generated: `rocnik`,
`cislo` (the Kramerius part numbers are ambiguous), `typ_dokumentu` (not located in the text),
psp.cz records (their text never shows the record title), the OCR-confusion-tolerant matching
and the teacher fill of fields without a reference.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from .common import DetSampler

FIELD_ORDER = ("nazev", "autor", "vydavatel", "datum", "misto")
STRONG = ("nazev", "autor", "vydavatel")       # every record has one: it identifies the document
FIELD_SPEC = {"nazev": {"type": "str", "verbatim": True}, "autor": {"type": "str", "verbatim": True},
              "vydavatel": {"type": "str", "verbatim": True}, "datum": {"type": "date"}, "misto": {"type": "str"}}
_EDGE = " \t\n.,;:"
_PLACE_OK = re.compile(r"^[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][^\W\d_]+(?:[ -][A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]?[^\W\d_]+)*$")


def locate(text: str, value: str) -> tuple[int, int] | None:
    """The first occurrence of `value` in `text`, case-insensitive, its words separated by any
    whitespace (or a hyphen and a line break), at word boundaries."""
    ws = re.findall(r"\w+|[^\w\s]", value)
    if not ws:
        return None
    pat = r"(?:\s*|-\s*\n\s*)".join(re.escape(w) for w in ws)
    m = re.search(rf"(?<!\w){pat}(?!\w)", text, re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def _author(meta: dict) -> list[str]:
    """Spellings of the single author ("Jaromír Čermák", "Čermák Jaromír", "Čermák, Jaromír")."""
    a = meta.get("author")
    if isinstance(a, list):
        if len(a) != 1:
            return []
        a = a[0]
    if not isinstance(a, str) or not a.strip() or a.strip() == "neuveden":
        return []
    a = re.sub(r",?\s*\d{4}-?(\d{4})?$", "", a.strip())       # life years of a catalogue heading
    if "," in a:
        last, first = (x.strip() for x in a.split(",", 1))
        return [f"{first} {last}", f"{last} {first}", f"{last}, {first}"] if first and last else []
    return [a]


def references(doc: dict) -> dict[str, list[str]]:
    """Candidate spellings of each field's catalogue value; `datum` and `misto` give the value
    itself."""
    m = doc.get("meta") or {}
    title = (doc.get("title") or "").strip()
    if doc["source"] == "wikisource":
        title = re.sub(r"\s*\([^)]*\)$", "", title)              # "Babička (Němcová)": disambiguation
    refs = {}
    if len(title) >= 4 and re.search(r"[^\W\d_]{3}", title):
        refs["nazev"] = [title]
    if _author(m):
        refs["autor"] = _author(m)
    if doc["source"] == "semant":
        pub = (m.get("publisher") or "").split(";")[0].strip(_EDGE)
        if len(pub) >= 4:
            refs["vydavatel"] = [pub]
        place = (m.get("place") or "").split(";")[0].strip(_EDGE)
        if _PLACE_OK.match(place) and place.split()[0] not in ("V", "W", "Ve", "We"):
            refs["misto"] = [place]
    if doc.get("year"):
        refs["datum"] = [str(doc["year"])]
    return refs


def _short_line(text: str, sp: tuple[int, int], max_words: int = 12) -> bool:
    a = text.rfind("\n", 0, sp[0]) + 1
    b = text.find("\n", sp[1])
    return len(words(text[a:b if b >= 0 else len(text)])) <= max_words


def located(text: str, doc: dict) -> dict[str, tuple[str, tuple[int, int]]]:
    """field -> (value, span of its source form) for the catalogue values visible in `text`. A
    year or a place counts only on a short line (a title page, masthead or colophon line, not a
    year mentioned in running text); a title, author or publisher starts with a capital letter in
    the text; no value spans a blank line."""
    out = {}
    for f, cands in references(doc).items():
        for c in cands:
            sp = locate(text, c)
            if sp is None or "\n\n" in text[sp[0]:sp[1]]:
                continue
            if f in ("datum", "misto") and not _short_line(text, sp):
                continue
            if f in STRONG and not text[sp[0]].isupper():
                continue                         # a name written in lower case: running text
            if f == "datum":
                value = c
            elif f == "misto":
                value = c
            else:
                a, b = sp
                while b > a and text[b - 1] in _EDGE:
                    b -= 1
                value, sp = text[a:b], (a, b)
            out[f] = (value, sp)
            break
    return out


class MetadataStart(DetSampler):
    """The first 20-300 words of a Wikisource or semANT document text with at least `min_fields`
    catalogue values visible in it, one of them a title, author or publisher."""
    name = "metadata_start"
    version = "1"
    SUPPORTED = {"noise": ("transcription", "ocr")}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["source"] not in ("wikisource", "semant"):
            return None
        lo, hi = spec["length_words"]
        text = doc["text"]
        spans = [m.end() for m in re.finditer(r"\S+", text)]
        if len(spans) < lo:
            return None
        head = text[:spans[min(hi, len(spans)) - 1]]
        found = located(head, doc)
        need = spec.get("min_fields", 2)
        if len(found) < need:
            return None
        last = max(sp[1] for _, sp in found.values())
        n_last = len(words(text[:last]))
        rng = ctx.rng(task["id"], "cut", doc["id"])
        up = min(hi, len(spans))                 # never past the configured length
        n = rng.randint(min(max(lo, n_last + 5), up), up)
        cut = spans[n - 1]
        if cut < last:
            return None
        noise = "ocr" if doc.get("text_origin") in ("ocr", "ocr_corrected") else "transcription"
        p = self.params(ctx, task, spec, doc, noise=noise)
        if p is None:
            return None
        found = located(text[:cut], doc)
        keys = [f for f in FIELD_ORDER if f in found]
        strong = [f for f in keys if f in STRONG]
        if len(keys) < need or not strong:
            return None                          # a year and a place alone may be running text
        k = rng.randint(need, len(keys))
        first = rng.choice(strong)
        chosen = {first} | set(rng.sample([f for f in keys if f != first], k - 1))
        p["fields"] = [f for f in keys if f in chosen]
        return make_instance(task_id=task["id"], parameters=p, input={"text": text[:cut]},
                             sources=[source_ref(doc, (0, cut), "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata={**stratum, "n_fields": len(p["fields"])})


class CatalogueMetadata(LocalGenerator):
    name = "catalogue_metadata"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        doc = self.pool.get(instance["sources"][0]["doc_id"])
        found = located(instance["input"]["text"], doc)
        fields = instance["parameters"]["fields"]
        missing = [f for f in fields if f not in found]
        if missing:
            raise Reject(f"not visible in the text: {missing}")
        return {"fields": {f: dict(FIELD_SPEC[f]) for f in fields},
                "records": [{f: found[f][0] for f in fields}]}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        r = target["records"][0]
        p = [f"{f} {r[f]!r} is not in the text" for f in ("nazev", "autor", "vydavatel") if f in r and r[f] not in text]
        if "datum" in r and not re.fullmatch(r"\d{4}", r["datum"]):
            p.append("datum is not a year")
        if "misto" in r and locate(text, r["misto"]) is None:
            p.append("misto is not written in the text")
        return p


SAMPLERS = [MetadataStart()]
GENERATORS = [CatalogueMetadata]
TASKS = {"ext.metadata": ("metadata_start", "catalogue_metadata")}
