"""Records following a given schema with a teacher (#34): ext.schema_records.

Schemas are built per passage from an inventory of record kinds (advertisements, persons and
functions, deaths, prices, published works, matches, births, organizations, meetings), each with
cue-word stems and 4-5 field templates. A passage is used only when a kind is hinted (at least
`hint_min_hits` cue words; the most hinted kind in `top_share` of the records, else a random
hinted one); `n_fields` fields of the kind are drawn, always with its first, identifying field
(fields that the text does not fill stay in the schema: their values are null). The schema is given in the input in one
of three styles: a field list, a JSON object of field descriptions, a table header.

One teacher call fills the records. verbatim_policy `verbatim`: every value except an enum is
copied from the text (stored as the source's exact form). `normalized`: dates are ISO, numbers are
integers, places and personal names are in the nominative; for each such value the teacher gives the source
expression, which is anchored and checked against the value in code (dates by position of day,
month and year, numbers by their digits, places and names by their words). Records are ordered by the first
value found in the text. Not done: the catalogue's self-consistency second call with shuffled
fields and the judge pass.
"""

from __future__ import annotations

import json
import re

from ..anchor import find
from ..answers import parse_json
from ..interfaces import GenericSampler, Reject, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import fill
from .extract import _clean, _exact, _hits, _request, iso_problem

# kind -> (Czech description of one record, cue stems, [(field, kind, Czech description)]);
# a field kind is text, date, number, place or a tuple of enum values
KINDS = {
    "inzeráty": ("nabídka nebo poptávka z inzerátu", ("prodá", "prodám", "pronajm", "koupí", "nabízí", "hledá", "inzer", "levně"),
                 [("predmet", "text", "co se nabízí nebo hledá"), ("obec", "place", "obec nebo město"),
                  ("cena", "text", "cena"), ("kontakt", "text", "kontakt nebo adresa"),
                  ("typ", ("prodej", "pronájem", "koupě", "jiné"), "druh nabídky")]),
    "osoby a funkce": ("osoba a její funkce", ("předsed", "ředitel", "starost", "ministr", "jednatel", "tajemník",
                                               "pokladní", "náměst"),
                       [("jmeno", "name", "jméno osoby"), ("funkce", "text", "funkce nebo úřad"),
                        ("organizace", "text", "organizace nebo úřad, kde funkci zastává"),
                        ("obec", "place", "obec nebo město")]),
    "úmrtí": ("zpráva o úmrtí osoby", ("zemřel", "zesnul", "pohřb", "pohřeb", "úmrtí", "skonal", "zemřev"),
              [("jmeno", "name", "jméno zemřelého"), ("vek", "number", "věk v letech"),
               ("datum", "date", "datum úmrtí"), ("misto", "place", "místo úmrtí"),
               ("povolani", "text", "povolání nebo postavení")]),
    "ceny zboží": ("cena zboží", ("cena", "ceny", "metrák", "kg", "hl", "zl", "kč", "korun", "trh"),
                   [("zbozi", "text", "druh zboží"), ("cena", "text", "cena"),
                    ("jednotka", "text", "množství, ke kterému se cena vztahuje"),
                    ("misto", "place", "trh nebo místo")]),
    "díla": ("vydané dílo", ("vydal", "vydala", "nakladatel", "nákladem", "román", "sbírk", "spis", "knih"),
             [("autor", "name", "autor"), ("nazev", "text", "název díla"), ("rok", "number", "rok vydání"),
              ("nakladatel", "text", "nakladatel nebo vydavatel"), ("misto", "place", "místo vydání")]),
    "utkání": ("sportovní utkání", ("zápas", "utkání", "porazil", "remíz", "gól", "skóre", "turnaj", "kolo"),
               [("domaci", "text", "první tým nebo hráč"), ("hoste", "text", "druhý tým nebo hráč"),
                ("vysledek", "text", "skóre"), ("datum", "date", "datum utkání"), ("misto", "place", "místo utkání")]),
    "životní údaje": ("osoba se životními údaji", ("narodil", "narozen", "rodák", "nar"),
                      [("jmeno", "name", "jméno osoby"), ("datum_narozeni", "date", "datum narození"),
                       ("misto_narozeni", "place", "místo narození"), ("povolani", "text", "povolání")]),
    "organizace": ("firma, spolek nebo instituce", ("spolek", "spolku", "společnost", "firm", "závod", "založen",
                                                    "sídl", "družstv"),
                   [("nazev", "text", "název organizace"), ("sidlo", "place", "sídlo"),
                    ("rok_zalozeni", "number", "rok založení"), ("cinnost", "text", "čím se zabývá")]),
    "akce": ("schůze, zasedání nebo jiná akce", ("schůz", "zasedání", "valn", "přednášk", "koná", "konati",
                                                 "shromáždění", "slavnost"),
             [("akce", "text", "druh akce"), ("datum", "date", "datum konání"), ("misto", "place", "místo konání"),
              ("poradatel", "text", "kdo akci pořádá")]),
}
# what a text with a record of the kind usually contains besides the cue words (spec `strong_share`)
_YEAR4 = r"(?<!\d)1[5-9]\d\d(?!\d)|(?<!\d)20[0-2]\d(?!\d)"
EVIDENCE = {
    "ceny zboží": re.compile(r"\d\s*(?:,-+\s*)?(?:Kčs?|K|zl|kr|hal|h|korun\w*|zlat\w*|krejcar\w*|haléř\w*|eur\w*|dolar\w*|€|\$)(?!\w)"),
    "díla": re.compile(r"[„“\"»«]|" + _YEAR4),
    "utkání": re.compile(r"(?<![\d.:])\d{1,3}\s?:\s?\d{1,3}(?![\d:])"),
    "úmrtí": re.compile(_YEAR4 + r"|\d{1,2}\.\s*\w+"),
    "životní údaje": re.compile(_YEAR4),
}
_KIND_HINT = {"text": "text", "name": "text", "date": "datum", "number": "číslo", "place": "místo"}
_ISO_HINT = {"date": "datum ve tvaru RRRR-MM-DD", "number": "celé číslo", "place": "místo v 1. pádě",
             "name": "jméno v 1. pádě"}


def field_specs(fields: list, policy: str) -> dict:
    out = {}
    for name, kind, _ in fields:
        if isinstance(kind, tuple):
            out[name] = {"type": "enum", "enum": list(kind)}
        elif policy == "normalized" and kind == "date":
            out[name] = {"type": "date"}
        elif policy == "normalized" and kind == "number":
            out[name] = {"type": "int"}
        elif policy == "normalized" and kind in ("place", "name"):
            out[name] = {"type": "str"}
        else:
            out[name] = {"type": "str", "verbatim": True}
    return out


def render_schema(fields: list, style: str, policy: str) -> str:
    def hint(kind):
        if isinstance(kind, tuple):
            return " / ".join(kind)
        if policy == "normalized" and kind in _ISO_HINT:
            return _ISO_HINT[kind]
        return _KIND_HINT[kind]
    if style == "json_schema":
        return json.dumps({n: f"{d} ({hint(k)})" for n, k, d in fields}, ensure_ascii=False)
    if style == "table_header":
        return ("| " + " | ".join(n for n, _, _ in fields) + " |\n|" + " --- |" * len(fields) + "\n("
                + "; ".join(f"{n}: {d}, {hint(k)}" for n, k, d in fields) + ")")
    return ", ".join(f"{n} ({d}; {hint(k)})" for n, k, d in fields)


def schema_fields(inst: dict) -> list:
    """The schema's (field, kind, description) from the instance's strata (record_kind and the
    space-separated schema_fields): the record kind is a sampling stratum, not a parameter."""
    table = {n: (n, k, d) for n, k, d in KINDS[inst["strata"]["record_kind"]][2]}
    return [table[n] for n in inst["strata"]["schema_fields"].split()]


class SchemaPassage(GenericSampler):
    """generic_text with a hinted record kind and a schema of its fields (see the module
    docstring). With `strong_share` in the spec, that share of the instances takes only kinds whose
    typical content is in the text too (EVIDENCE: an amount of money for prices, a score for
    matches); cue words alone gave empty answers in half of the instances."""
    name = "schema_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        hits = {k: _hits(text, stems) for k, (_, stems, _) in KINDS.items()}
        hinted = [k for k, h in sorted(hits.items(), key=lambda x: -x[1]) if h >= spec.get("hint_min_hits", 2)]
        if ctx.u(task["id"], "strong", doc["id"]) < spec.get("strong_share", 0.0):
            hinted = [k for k in hinted if k not in EVIDENCE or EVIDENCE[k].search(text)]
        if not hinted:
            return None
        rng = ctx.rng(task["id"], "schema", doc["id"])
        kind = hinted[0] if rng.random() < spec.get("top_share", 0.7) else rng.choice(hinted)
        desc, _, fields = KINDS[kind]
        p = dict(inst["parameters"])
        n = max(2, min(int(p.get("n_fields", 4)), len(fields)))
        chosen = {fields[0][0]} | set(rng.sample([f[0] for f in fields[1:]], n - 1))   # the identifying field
        sel = [f for f in fields if f[0] in chosen]
        p["n_fields"] = n
        schema = f"Záznam: {desc}.\n" + render_schema(sel, p.get("schema_style", "field_list"),
                                                     p.get("verbatim_policy", "verbatim"))
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "schema": schema},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "record_kind": kind,
                                     "schema_fields": " ".join(f[0] for f in sel)},
                             derived=[{"field": "schema", "kind": "given", "rule": "record_kind_fields"}])


def _name_words(value: str, source: str) -> bool:
    """A normalized personal name: its words appear in the source expression in order, each starting with the same
    two letters, and include the last capitalized word (the surname); titles and function words of the source
    ("JUDr", "poslance") may be left out."""
    src, val = " ".join(source.split()).split(), value.split()
    caps = [i for i, w in enumerate(src) if w[:1].isupper()]
    i, hit = 0, set()
    for w in val:
        while i < len(src) and src[i][:2].lower() != w[:2].lower():
            i += 1
        if i == len(src):
            return False
        hit.add(i)
        i += 1
    return bool(val) and bool(caps) and caps[-1] in hit


def _same_words(value: str, source: str) -> bool:
    """A normalized name or place has the words of its source expression (a leading preposition left out),
    in order, each starting with the same two letters ("Horní Dvořiště" for "v Horním Dvořišti")."""
    src = re.sub(r"^(?:ve?|na|z|ze|do|u|s|se|k|ke|od|po|pro|při)\s+", "", " ".join(source.split()), flags=re.I).split()
    val = value.split()
    return len(src) == len(val) and all(a[:2].lower() == b[:2].lower() for a, b in zip(val, src))


PROMPT = """Extract records from the Czech text below following this schema.

SCHEMA:
{schema}

Rules:
- One record per {record}; records in the order of the text. Only real records of this kind:
  every record has a value of its first field ({first}). If the text contains no such record,
  return an empty list.
- Only a {record} that the text itself describes: besides the first field, the text must give at
  least one more value of the record (a person merely mentioned is no "osoba a její funkce").
- Every record has every field of the schema; a value the text does not give is null. A value
  must be exactly what its field describes (a place is not a publisher, a function is not an
  organization); when unsure, use null. Never guess or infer a value.
- A value is the specific name, number, date or phrase of this record, complete enough to be
  understood on its own ("druhá vláda Antonína Švehly", not "vládě"; a date is a calendar date or
  a year, not "týden před odchodem"). A vague, relative or generic value is null.
{policy}
- Enum fields take one of the listed values.

TEXT:
<<<
{text}
>>>

JSON: {{"records": [{example}]}}"""
VERBATIM = ("- Copy every value (also dates and numbers) exactly as written in the text: the same "
            "inflected form, spelling and abbreviations.")
NORMALIZED = ("- Copy text values exactly as written in the text. Write dates as YYYY-MM-DD (YYYY-MM or "
              "YYYY when the text gives less), numbers as integers, and places and names (fields marked "
              "\"v 1. pádě\") in the nominative, every word of them (\"Praha\" for \"v Praze\", \"Horní "
              "Dvořiště\" for \"v Horním Dvořišti\", \"Jiří Stříbrný\" for \"Jiřím Stříbrným\"). For each such "
              "value add under \"_zdroj\" the expression it comes from, copied exactly from the text.")


class SchemaTeacher(TeacherGenerator):
    name = "schema_teacher"
    version = "3"
    prompt_version = "schema-3"
    max_output_tokens = 2000
    SUPPORTED = {"schema_style": ("field_list", "json_schema", "table_header"),
                 "verbatim_policy": ("verbatim", "normalized")}
    checks = ("records have exactly the schema's fields (a missing field is null, with a note)",
              "text values verbatim in the text (stored as the source's exact form); enum values from the schema",
              "normalized dates, numbers and places: the source expression is verbatim in the text; the date "
              "matches its written day, month and year, the number its digits, the place its stem",
              "a record has its first (identifying) field and at least one more value; no record twice; records "
              "in text order",
              "normalized places have the words of the source expression, each with the same first two letters; "
              "normalized names its words in order, with the surname")
    limitations = ("no self-consistency second call and no judge: which records the text contains and whether a "
                   "value belongs to a record are the teacher's",
                   "record kinds and fields come from a small inventory in the code; passages are chosen by cue words")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != SchemaPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {SchemaPassage.name} sampler")

    def prompt_template(self):
        return PROMPT + VERBATIM + NORMALIZED

    def request(self, inst):
        p = inst["parameters"]
        fields = schema_fields(inst)
        norm = p.get("verbatim_policy", "verbatim") == "normalized"
        ex = {n: "..." for n, _, _ in fields}
        if norm and any(k in _ISO_HINT for _, k, _ in fields):
            ex["_zdroj"] = {n: "..." for n, k, _ in fields if k in _ISO_HINT}
        prompt = fill(PROMPT, schema=inst["input"]["schema"], record=KINDS[inst["strata"]["record_kind"]][0],
                      first=fields[0][0],
                      policy=NORMALIZED if norm else VERBATIM, text=inst["input"]["text"],
                      example=json.dumps(ex, ensure_ascii=False))
        return _request(prompt, self.max_output_tokens, self.temperature)

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        text, p = inst["input"]["text"], inst["parameters"]
        norm = p.get("verbatim_policy", "verbatim") == "normalized"
        fields = schema_fields(inst)
        if "records" not in d:    # a missing list is a broken reply, not a no-answer example
            raise Reject('"records" is missing (use [] when the text holds no such record)')
        recs = d["records"]
        if not isinstance(recs, list) or not all(isinstance(r, dict) for r in recs):
            raise Reject('"records" must be a list of objects')
        problems, out = [], []
        names = [n for n, _, _ in fields]
        for r in recs:
            extra = set(r) - set(names) - {"_zdroj"}
            if extra:
                problems.append(f"fields not in the schema: {sorted(extra)}")
                continue
            if set(names) - set(r):
                self.note("a field missing from a record is taken as null")
            src = r.get("_zdroj") or {}
            if not isinstance(src, dict):
                problems.append('"_zdroj" must be an object')
                continue
            row, pos = {}, []
            for name, kind, _ in fields:
                v = r.get(name)
                try:
                    row[name], at = self._value(text, name, kind, v, src.get(name), norm)
                except Reject as e:
                    problems.append(str(e))
                    continue
                if at is not None:
                    pos.append(at)
            if len(row) < len(fields):
                continue
            if row[fields[0][0]] is None:
                problems.append(f"every record needs its {fields[0][0]} (the first field); leave out records "
                                "without it")
                continue
            if all(row[n] is None for n in names[1:]):
                problems.append(f"a record with only its {fields[0][0]} is not a record the text describes; leave "
                                "it out")
                continue
            out.append((min(pos) if pos else len(text), row))
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        out.sort(key=lambda x: x[0])
        rows = [x[1] for x in out]
        if len({json.dumps(x, ensure_ascii=False, sort_keys=True) for x in rows}) != len(rows):
            raise Reject("a record is listed twice")
        return {"fields": field_specs(fields, p.get("verbatim_policy", "verbatim")), "records": rows}

    @staticmethod
    def _value(text, name, kind, v, source, norm):
        """(stored value, position in the text or None) of one field."""
        if v is None:
            return None, None
        if isinstance(kind, tuple):
            if v not in kind:
                raise Reject(f"{name}={v!r} is not one of {list(kind)}")
            return v, None
        if norm and kind in _ISO_HINT:
            s = _clean(source) if isinstance(source, str) else None
            if not s:
                raise Reject(f"{name}: give the expression it comes from under \"_zdroj\"")
            occ = find(text, s)
            if not occ:
                raise Reject(f"{name}: _zdroj {s!r} is not copied exactly from the text")
            if kind == "date":
                if not isinstance(v, str):
                    raise Reject(f"{name}={v!r}: a date is a string YYYY-MM-DD")
                prob = iso_problem(v, s)
                if prob:
                    raise Reject(f"{name}: {prob}")
            elif kind == "number":
                if isinstance(v, str) and re.fullmatch(r"\d+", v.strip()):
                    v = int(v.strip())
                if not isinstance(v, int) or isinstance(v, bool):
                    raise Reject(f"{name}={v!r} is not an integer")
                digits = re.sub(r"\D", "", s)
                if digits and int(digits) != v:
                    raise Reject(f"{name}={v} does not match {s!r}")
            elif kind == "place":
                if not isinstance(v, str) or not v.strip() or not v.strip()[0].isupper():
                    raise Reject(f"{name}={v!r} is not a place name in the nominative")
                v = v.strip()
                if v[:3].lower() != re.sub(r"^(?:ve?|na|z|ze|do|u)\s+", "", s, flags=re.I)[:3].lower():
                    raise Reject(f"{name}={v!r} is not the place written as {s!r}")
                if not _same_words(v, s):
                    raise Reject(f"{name}={v!r} does not have the words of {s!r}: give every word in the nominative")
            else:
                if not isinstance(v, str) or not v.strip() or not v.strip()[0].isupper():
                    raise Reject(f"{name}={v!r} is not a name in the nominative")
                v = " ".join(v.split())
                if not _name_words(v, s):
                    raise Reject(f"{name}={v!r} is not the name written as {s!r}: give every word of it in the "
                                 "nominative")
            return v, occ[0][0]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        s = _clean(v)
        if s is None:
            return None, None
        occ = find(text, s)
        if not occ:
            raise Reject(f"{name}={s!r} is not written like this in the text (copy it exactly)")
        return _exact(text, s), occ[0][0]

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = []
        for r in target["records"]:
            for k, spec in target["fields"].items():
                if spec.get("verbatim") and r.get(k) is not None and r[k] not in text:
                    p.append(f"{k}={r[k]!r} not in the text")
        return p


SAMPLERS = [SchemaPassage()]
GENERATORS = [SchemaTeacher]
