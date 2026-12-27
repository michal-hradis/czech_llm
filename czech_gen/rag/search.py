"""Structured search requests (#35): from a user's query (or a short conversation) and a supplied
search API schema, the standalone request: search terms, filter predicates with normalized values,
sorting and a result limit, using only the schema's fields.

Reverse generation. The canonical request is constructed first: the filters, sorting and limit
of a **constraint spec** drawn per passage (seeded by the instance) from the document's reliable
metadata, so that the passage is a matching document:
- a year, a year range or a bound that contains the document's year;
- the document type of its genre;
- the language;
- or no filter at all, as a control.

The teacher (`search_bundle`, a query bundle with a search part) writes, for that spec and the
passage's topic, the topic's search terms and a natural Czech request (and a two-turn
conversation) expressing exactly those constraints. The derived ret.search_request instance pairs
the request with a sampled schema. Schemas vary in their key and field names, year or date
fields, operator and sort notation, enum values and distractor fields. The target maps the spec
to the schema deterministically: dates are normalized (a year range on a date field becomes
YYYY-01-01 .. YYYY-12-31), bounds keep their inclusive or exclusive meaning, and the terms are
the teacher's.

The teacher never sees the schema, and the student never sees the passage. A request's
constraints are the user's wishes, not facts about a document.
"""

from __future__ import annotations

import json
import re

from czech_bench.text import words

from ..answers import parse_json
from ..interfaces import Reject
from ..teacher_tasks import fill
from .common import FromRecord, FromRecordSampler, generated_input, given_input, one_line, unknown_words
from .queries import QueryBundleTeacher, refers_to_passage

# ============================================================================ constraint specs

DOC_TYPES = {"news": "noviny", "periodical": "časopis", "encyclopedic": "encyklopedie",
             "administrative": "úřední dokument", "fiction": "beletrie", "scientific": "odborný text",
             "nonfiction": "kniha"}
DOC_TYPE_EN = {"noviny": "newspaper articles", "časopis": "magazine or periodical articles",
               "encyklopedie": "encyclopedia articles", "úřední dokument": "official or parliamentary documents",
               "beletrie": "fiction", "odborný text": "scholarly texts", "kniha": "books"}
LIMITS = (5, 10, 20)
LAST_YEAR = 2026                                         # no bound in the future


def constraint_spec(doc: dict, u) -> dict:
    """The constraints of a search request for documents like `doc`, drawn with `u(part) ->
    [0, 1)`: {date: {op, years} | None, doc_type, language, sort, limit}. Every filter holds
    for the document (its year, genre and language), so the passage is a matching result."""
    spec = {"date": None, "doc_type": None, "language": None, "sort": None, "limit": None}
    if u("none") < 0.12:
        return spec                                      # a request without constraints (control)
    y = doc.get("year")
    if isinstance(y, int) and 1500 <= y <= 2030 and u("date") < 0.8:
        kind = ("range", "range", "gte", "gt", "lte", "lt", "eq")[int(u("dkind") * 7)]
        if kind == "range":
            lo = y - int(u("lo") * 15)
            hi = min(max(y, lo + 1) + int(u("hi") * 15), max(y, LAST_YEAR))
            spec["date"] = {"op": "range", "years": [lo, hi]}
        elif kind in ("gte", "gt"):
            b = y - int(u("b") * 20) - (1 if kind == "gt" else 0)
            spec["date"] = {"op": kind, "years": [b]}
        elif kind in ("lte", "lt"):
            b = min(y + int(u("b") * 20), max(y, LAST_YEAR)) + (1 if kind == "lt" else 0)
            spec["date"] = {"op": kind, "years": [b]}
        else:
            spec["date"] = {"op": "eq", "years": [y]}
    if doc.get("genre") in DOC_TYPES and u("type") < 0.6:
        spec["doc_type"] = DOC_TYPES[doc["genre"]]
    if doc.get("language") == "cs" and u("lang") < 0.25:
        spec["language"] = "cs"
    if spec["date"] and u("sort") < 0.35:
        spec["sort"] = "desc" if u("dir") < 0.5 else "asc"
    if u("limit") < 0.35:
        spec["limit"] = LIMITS[int(u("lim") * len(LIMITS))]
    return spec


def spec_text(spec: dict) -> str:
    """The constraints in English, for the teacher."""
    out = []
    d = spec["date"]
    if d:
        y = d["years"]
        out.append({"range": f"published from {y[0]} to {y[-1]}, both years included",
                    "gte": f"published in {y[0]} or later", "gt": f"published after {y[0]} ({y[0]} itself excluded)",
                    "lte": f"published in {y[0]} or earlier", "lt": f"published before {y[0]} ({y[0]} itself excluded)",
                    "eq": f"published in {y[0]}"}[d["op"]])
    if spec["doc_type"]:
        out.append(f"only {DOC_TYPE_EN[spec['doc_type']]}")
    if spec["language"]:
        out.append("only documents in Czech")
    if spec["sort"]:
        out.append("results sorted by date, " + ("newest first" if spec["sort"] == "desc" else "oldest first"))
    if spec["limit"]:
        out.append(f"at most {spec['limit']} results")
    return "\n".join(f"  - {x}" for x in out) or "  - none: the user asks only about the topic"


SEARCH_PART = """

Finally, a search part. A user wants to search a digital library for documents on the main topic of
the passage, with exactly these constraints:
{constraints}
Write:
- "request": the user's request in natural Czech (one or two sentences, a question or a request
  such as "Najdi…"), naming the topic explicitly (never "this person", "tato atletka") and stating
  every constraint above and no other constraint;
- "terms": the topic of the request as 2 to 6 Czech search keywords, using only words of the
  request (base forms allowed) and nothing the request does not say (no dates, document types,
  numbers of results or sort order);
- "history": the same request split into two user messages of a conversation: the first gives
  the topic, the second adds the constraints (or some of them) and refers back to the topic, so
  that it cannot be understood alone. Together they state exactly the topic and the constraints.
Years are written in digits. The user has not seen the passage."""
SEARCH_JSON = ', "search": {"terms": "...", "request": "...", "history": ["...", "..."]}'
LIMIT_WORDS = {5: ("pět", "pěti"), 10: ("deset", "deseti"), 20: ("dvacet", "dvaceti")}


SEARCH_REF = re.compile(r"\b(?:k\s+)?(?:tomuto|tímto|tomhle|tenhle|tohoto)\s+(?:textu?|úryvku?|článku|článek|"
                        r"dokumentu|pasáži|pasáže|pasáž)\b", re.I)


DEMONSTRATIVE = re.compile(r"\b(?:této|tohoto|tomto|tento|tato|tuto|těchto|tyto|tito|tomuto|touto|tímto)\s+\w+",
                           re.I)


# imperatives of search requests that are rare in the corpus (and so not in the pool lexicon)
SEARCH_WORDS = {w + e for w in ("seřaď", "setřiď", "vyfiltruj", "filtruj", "zuž", "omez", "vyber", "ukaž", "zobraz",
                                "vyhledej", "vypiš", "dohledej", "hledej", "najdi", "dej", "přidej", "vrať")
                for e in ("", "te")} | {"zužte", "najděte", "seřazené", "seřazeny", "vyfiltrované", "nejnovějších",
                                       "nejstarších", "vyfiltrovat", "seřadit", "zúžit"}


def _years(s: str) -> set[int]:
    return {int(y) for y in re.findall(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)", s)}


def stem_in(w: str, text: str) -> bool:
    """`w` (a search term word) has a word in `text` with the same stem: the first 3-5 letters,
    case ignored; words with digits or of 1-2 letters need not appear."""
    if len(w) <= 2 or not w.isalpha():
        return True
    k = min(5, max(3, len(w) - 2))
    stem = w[:k].casefold()
    return any(x.casefold().startswith(stem) for x in words(text))


# wording cues of each constraint, for diagnostics only (a request can express a bound in many ways)
BOUND_CUES = {
    "range": r"\bod\b.*\bdo\b|\bmezi\b|[-–]\s*\d{4}|\bletech\b|\bobdobí\b",
    "gte": r"\bod\b|nejdříve|počínaje|(?:a|nebo)\s+později|(?:a|nebo)\s+novější|včetně|\bpo\s+roce\b.*včetně",
    "gt": r"\bpo\b|později\s+než|novější\s+než|\bod\b.*(?:bez|vyjma|kromě|ne)",
    "lte": r"\bdo\b|nejpozději|(?:a|nebo)\s+dříve|(?:a|nebo)\s+starší|včetně",
    "lt": r"\bpřed\b|dříve\s+než|starší\s+než|\bdo\b.*(?:bez|vyjma|kromě|ne)",
    "eq": r"\bv\s+roce\b|\broku\b|\bz\s+roku\b|\broce\b",
}
SORT_CUES = {"desc": r"nejnověj|sestupn|od\s+nejnovějších|nejdřív\w*\s+nov", "asc": r"nejstarš|vzestupn|chronologick"}


def wording_notes(spec: dict, text: str) -> list[str]:
    """Diagnostics of a request's wording against its spec: a bound, sort direction or limit
    without its usual wording cue. Not a gate: they cannot tell a publication year from a
    historical date, or an exclusive bound phrased in other words."""
    out = []
    d = spec["date"]
    if d and not re.search(BOUND_CUES[d["op"]], text, re.I):
        out.append(f"no wording cue of the {d['op']} bound")
    if spec["sort"] and not re.search(SORT_CUES[spec["sort"]], text, re.I):
        out.append(f"no wording cue of the {spec['sort']} sort")
    return out


class SearchBundleTeacher(QueryBundleTeacher):
    """A query bundle with a search part: the constraint spec of the passage (drawn from its
    document's metadata, seeded by the instance) and the teacher's search terms, request and
    two-turn conversation for it (target `search`). The search part is independent of the query
    variants: a malformed search part is left out (`search: null`, a note) and the rest of the
    bundle is kept; a left-out query variant does not affect the search part."""
    name = "search_bundle"
    version = "6"
    prompt_version = "search-4"     # 4: the query part of bundle-4 (#66)
    max_output_tokens = 2800
    checks = QueryBundleTeacher.checks + (
        "search (else left out): terms, request and a two-message history, each non-empty and single-line",
        "every year of the constraints is in the request and in the history (digits)",
        "the result limit is in the request and in the history (digits or a Czech number word)",
        "terms are at most 8 words")
    diagnostics = QueryBundleTeacher.diagnostics + (
        "other years in the request (a topic date is valid: not a gate); a constraint year or the limit in the "
        "terms; a term word without a word of the same stem in the request; a demonstrative instead of the topic; "
        "words not in the pool lexicon; a possible reference to the passage",
        "a bound, sort direction without its usual wording cue (wording_notes)")
    limitations = QueryBundleTeacher.limitations + (
        "the target is the exact mapping of the sampled spec, not a parse of the teacher's wording: whether the "
        "request says a publication year rather than a historical date, or an exclusive bound, is by instruction "
        "(diagnostics only); the template route (search_request_from_bundle template_share) has known semantics",)

    def prompt_template(self):
        return super().prompt_template() + SEARCH_PART + SEARCH_JSON

    def spec(self, inst: dict) -> dict:
        from czech_corpus.utils import stable_unit
        src = next(s for s in inst["sources"] if s["role"] == "main")
        doc = self.pool.get(src["doc_id"])
        return constraint_spec(doc, lambda part: stable_unit("search_spec", inst["instance_id"], part))

    def request(self, inst):
        req = super().request(inst)
        prompt = req["messages"][1]["content"]
        head, _, js = prompt.rpartition("\n\nJSON: ")
        part = fill(SEARCH_PART, constraints=spec_text(self.spec(inst)))
        req["messages"][1]["content"] = head + part + "\n\nJSON: " + js[:-1] + SEARCH_JSON + "}"
        return req

    def parse(self, inst, output):
        target = super().parse(inst, output)
        d, _ = parse_json(output)
        try:
            search = self.search_part(inst, d.get("search"))
        except Reject as e:
            self.note(f"diagnostic: search part left out: {e}")
            search = None
        return {**target, "search": search}

    def search_part(self, inst, search) -> dict:
        spec = self.spec(inst)
        if not isinstance(search, dict):
            raise Reject('"search" must be an object with "terms", "request" and "history"')
        terms = one_line(search.get("terms"), "search.terms")
        req = one_line(search.get("request"), "search.request")
        hist = search.get("history")
        if not isinstance(hist, list) or len(hist) != 2:
            raise Reject('"search.history" must be a list of two messages')
        hist = [one_line(h, "search.history") for h in hist]
        problems, notes = [], []
        want = set((spec["date"] or {}).get("years") or [])
        lim = spec["limit"]
        for name, text in (("request", req), ("history", " ".join(hist))):
            got = _years(text)
            if want - got:
                problems.append(f"search.{name} does not state the years {sorted(want - got)} (in digits)")
            if got - want:
                notes.append(f"search.{name} has other years {sorted(got - want)} (a topic date?)")
            if lim and not (re.search(rf"(?<!\d){lim}(?!\d)", text) or
                            any(w in text.lower() for w in LIMIT_WORDS[lim])):
                problems.append(f"search.{name} does not state the limit of {lim} results")
            if refers_to_passage(text) or SEARCH_REF.search(text):
                notes.append(f"search.{name} may refer to the passage")
            notes += [f"search.{name}: {n}" for n in wording_notes(spec, text)]
            missing = [w for w in words(terms) if not stem_in(w, text)]
            if missing:
                notes.append(f"search.terms {missing} without a same-stem word in search.{name}")
        for name, text in (("request", req), ("history[0]", hist[0])):
            if DEMONSTRATIVE.search(text):
                notes.append(f"search.{name} has a demonstrative ({DEMONSTRATIVE.search(text).group(0)!r})")
        for name, text in (("request", req), ("history", " ".join(hist)), ("terms", terms)):
            unknown = [w for w in unknown_words(self.pool, text, sentence_initial=True)
                       if w.casefold() not in SEARCH_WORDS]
            if unknown:
                notes.append(f"search.{name}: {', '.join(unknown)} not in the pool lexicon")
        if _years(terms) & want or (lim and re.search(rf"(?<!\d){lim}(?!\d)", terms)):
            notes.append("search.terms repeat a constraint year or the limit")
        if len(words(terms)) > 8:
            problems.append("search.terms has more than 8 words")
        if hist[1].casefold() == req.casefold():
            notes.append("the second history message repeats the whole request")
        for n in notes:
            self.note(f"diagnostic: {n}")
        if problems:
            raise Reject("; ".join(problems))
        return {"spec": spec, "terms": terms, "request": req, "history": hist}


# ============================================================================ template requests

def _cs_results(n: int) -> str:
    return "výsledků" if n >= 5 else "výsledky"


TEMPLATE_BOUNDS = {
    "range": ("vydané v letech {a} až {b} (oba roky včetně)", "z let {a}–{b} včetně"),
    "gte": ("vydané v roce {a} nebo později", "vydané od roku {a} včetně"),
    "gt": ("vydané až po roce {a} (rok {a} už ne)", "novější než z roku {a}"),
    "lte": ("vydané v roce {a} nebo dříve", "vydané do roku {a} včetně"),
    "lt": ("vydané před rokem {a} (rok {a} už ne)", "starší než z roku {a}"),
    "eq": ("vydané v roce {a}", "z roku {a}"),
}
TEMPLATE_HEADS = ("Najdi dokumenty na téma {terms}", "Hledám dokumenty k tématu „{terms}“",
                  "Vyhledej texty o tématu {terms}")


def template_request(spec: dict, terms: str, u) -> tuple[str, list[str]]:
    """A request and a two-turn conversation for the spec from fixed Czech templates (the
    teacher's topic terms inserted verbatim), drawn with `u(part)`: their constraint semantics
    are known, including exclusive bounds, sorting, no constraints and the history form."""
    head = TEMPLATE_HEADS[int(u("head") * len(TEMPLATE_HEADS))].format(terms=terms)
    parts = []
    d = spec["date"]
    if d:
        y = d["years"]
        forms = TEMPLATE_BOUNDS[d["op"]]
        parts.append(forms[int(u("bound") * len(forms))].format(a=y[0], b=y[-1]))
    if spec["doc_type"]:
        parts.append(f"pouze typ dokumentu {spec['doc_type']}")
    if spec["language"]:
        parts.append("pouze v češtině")
    if spec["sort"]:
        parts.append("seřazené od nejnovějších" if spec["sort"] == "desc" else "seřazené od nejstarších")
    if spec["limit"]:
        parts.append(f"nejvýše {spec['limit']} {_cs_results(spec['limit'])}")
    cons = ", ".join(parts)
    req = head + (f", {cons}." if cons else ".")
    first = f"Zajímá mě téma {terms}."
    second = (f"Najdi k tomu dokumenty, {cons}." if cons else "Najdi mi k tomu dokumenty.")
    return req, [first, second]


# ============================================================================ schemas

SCHEMA_STYLES = {
    "cz": {"query": "dotaz", "filters": "filtry", "field": "pole", "op": "operator", "value": "hodnota",
           "sort": "razeni", "order": "smer", "limit": "limit", "orders": ("vzestupne", "sestupne"),
           "fields": {"year": "rok", "date": "datum_vydani", "doc_type": "typ_dokumentu", "language": "jazyk",
                      "pages": "pocet_stran", "shelfmark": "signatura"}},
    "en": {"query": "query", "filters": "filters", "field": "field", "op": "op", "value": "value",
           "sort": "sort", "order": "order", "limit": "limit", "orders": ("asc", "desc"),
           "fields": {"year": "year", "date": "published", "doc_type": "type", "language": "lang",
                      "pages": "pages", "shelfmark": "shelfmark"}},
    "short": {"query": "q", "filters": "where", "field": "f", "op": "op", "value": "v",
              "sort": "order_by", "order": "dir", "limit": "max", "orders": ("asc", "desc"),
              "fields": {"year": "rok", "date": "datum", "doc_type": "druh", "language": "jazyk",
                         "pages": "strany", "shelfmark": "signatura"}},
}
OPS = {"symbols": {"eq": "=", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="},
       "words": {"eq": "eq", "gt": "gt", "gte": "gte", "lt": "lt", "lte": "lte"}}
TYPE_VALUES = {"cz": None, "codes": {"noviny": "newspaper", "časopis": "magazine", "encyklopedie": "encyclopedia",
                                     "úřední dokument": "official", "beletrie": "fiction",
                                     "odborný text": "scholarly", "kniha": "book"}}
LANG_VALUES = {"code": {"cs": "cs", "others": ["de", "en", "sk", "la"]},
               "name": {"cs": "čeština", "others": ["němčina", "angličtina", "slovenština", "latina"]}}
FIELD_DESC = {"year": "rok vydání (celé číslo)", "date": "datum vydání (YYYY-MM-DD)",
              "doc_type": "typ dokumentu", "language": "jazyk dokumentu",
              "pages": "počet stran (celé číslo)", "shelfmark": "signatura v knihovně (text)"}


def draw_schema(u) -> dict:
    """A search API schema: key style, a year or a date field, operator notation, enum values
    and distractor fields (never used by the requests), drawn with `u(part)`."""
    style = ("cz", "en", "short")[int(u("style") * 3)]
    return {"style": style, "date_field": "year" if u("datef") < 0.55 else "date",
            "ops": "symbols" if u("ops") < 0.5 else "words",
            "types": "cz" if u("types") < 0.6 else "codes", "lang": "code" if u("langv") < 0.6 else "name",
            "distractors": [f for f in ("pages", "shelfmark") if u("dist_" + f) < 0.5]}


def schema_fields(sch: dict) -> list[str]:
    return [sch["date_field"], "doc_type", "language", *sch["distractors"]]


def type_value(sch: dict, v: str) -> str:
    codes = TYPE_VALUES[sch["types"]]
    return codes[v] if codes else v


def schema_text(sch: dict) -> str:
    """The schema as the student sees it (Czech description of a JSON request)."""
    S = SCHEMA_STYLES[sch["style"]]
    ops = OPS[sch["ops"]]
    ops_list = ", ".join(ops[o] for o in ("eq", "lt", "lte", "gt", "gte"))
    lines = ["Vyhledávací rozhraní digitální knihovny. Požadavek je objekt JSON s klíči:",
             f'- "{S["query"]}": klíčová slova tématu pro fulltextové vyhledávání',
             f'- "{S["filters"]}": seznam podmínek {{"{S["field"]}": …, "{S["op"]}": …, "{S["value"]}": …}}; '
             f'operátory: {ops_list}; prázdný seznam, pokud uživatel nic neomezuje',
             f'- "{S["sort"]}": {{"{S["field"]}": …, "{S["order"]}": "{S["orders"][0]}" nebo "{S["orders"][1]}"}} '
             f'nebo null (pořadí podle relevance)',
             f'- "{S["limit"]}": nejvyšší počet výsledků, nebo null',
             "Pole pro podmínky a řazení:"]
    for f in schema_fields(sch):
        name = S["fields"][f]
        if f == "doc_type":
            vals = [type_value(sch, v) for v in DOC_TYPES.values()]
            lines.append(f'- "{name}": {FIELD_DESC[f]}, jedna z hodnot: {", ".join(vals)}')
        elif f == "language":
            L = LANG_VALUES[sch["lang"]]
            lines.append(f'- "{name}": {FIELD_DESC[f]}, hodnoty: {", ".join([L["cs"]] + L["others"])}')
        else:
            lines.append(f'- "{name}": {FIELD_DESC[f]}')
    return "\n".join(lines)


def canonical_request(spec: dict, terms: str, sch: dict) -> dict:
    """The request of a constraint spec in a schema: one filter per bound (a range is two), in
    the schema's field order; dates normalized to the field's type."""
    S = SCHEMA_STYLES[sch["style"]]
    ops = OPS[sch["ops"]]
    datef = S["fields"][sch["date_field"]]
    filters = []

    def val(year: int, end: bool, op: str):
        if sch["date_field"] == "year":
            return year
        if op in ("gt", "lte"):              # after / up to a year: the year's last day
            return f"{year}-12-31"
        if op in ("lt", "gte"):              # before / from a year: its first day
            return f"{year}-01-01"
        return f"{year}-12-31" if end else f"{year}-01-01"

    d = spec["date"]
    if d:
        y = d["years"]
        if d["op"] == "range":
            filters += [{S["field"]: datef, S["op"]: ops["gte"], S["value"]: val(y[0], False, "gte")},
                        {S["field"]: datef, S["op"]: ops["lte"], S["value"]: val(y[1], True, "lte")}]
        elif d["op"] == "eq" and sch["date_field"] == "date":
            filters += [{S["field"]: datef, S["op"]: ops["gte"], S["value"]: f"{y[0]}-01-01"},
                        {S["field"]: datef, S["op"]: ops["lte"], S["value"]: f"{y[0]}-12-31"}]
        else:
            filters.append({S["field"]: datef, S["op"]: ops[d["op"]], S["value"]: val(y[0], False, d["op"])})
    if spec["doc_type"]:
        filters.append({S["field"]: S["fields"]["doc_type"], S["op"]: ops["eq"],
                        S["value"]: type_value(sch, spec["doc_type"])})
    if spec["language"]:
        filters.append({S["field"]: S["fields"]["language"], S["op"]: ops["eq"],
                        S["value"]: LANG_VALUES[sch["lang"]]["cs"]})
    sort = None
    if spec["sort"]:
        sort = {S["field"]: datef, S["order"]: S["orders"][1] if spec["sort"] == "desc" else S["orders"][0]}
    return {S["query"]: terms, S["filters"]: filters, S["sort"]: sort, S["limit"]: spec["limit"]}


def request_fields(sch: dict) -> dict:
    S = SCHEMA_STYLES[sch["style"]]
    return {S["query"]: {"type": "str", "required": True}, S["filters"]: {"type": "list"},
            S["sort"]: {}, S["limit"]: {"type": "int"}}


def schema_problems(req: dict, sch: dict) -> list[str]:
    """Mechanical checks of a request against its schema: keys, fields, operators, value types,
    enum values and normalized dates."""
    S = SCHEMA_STYLES[sch["style"]]
    p = []
    if set(req) != set(request_fields(sch)):
        p.append(f"keys {sorted(req)} are not the schema's")
        return p
    names = {S["fields"][f]: f for f in schema_fields(sch)}
    ops = set(OPS[sch["ops"]].values())
    for f in req[S["filters"]]:
        if set(f) != {S["field"], S["op"], S["value"]}:
            p.append(f"filter {f} has other keys")
            continue
        kind = names.get(f[S["field"]])
        if kind is None:
            p.append(f"filter field {f[S['field']]!r} is not in the schema")
            continue
        if f[S["op"]] not in ops:
            p.append(f"operator {f[S['op']]!r} is not the schema's")
        v = f[S["value"]]
        if kind == "year" and not isinstance(v, int):
            p.append(f"year value {v!r} is not an integer")
        if kind == "date" and not (isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v)):
            p.append(f"date value {v!r} is not YYYY-MM-DD")
        if kind == "doc_type" and v not in [type_value(sch, t) for t in DOC_TYPES.values()]:
            p.append(f"document type {v!r} is not a schema value")
        if kind == "language" and v not in [LANG_VALUES[sch["lang"]]["cs"]] + LANG_VALUES[sch["lang"]]["others"]:
            p.append(f"language {v!r} is not a schema value")
    srt = req[S["sort"]]
    if srt is not None and (not isinstance(srt, dict) or names.get(srt.get(S["field"])) not in ("year", "date")
                            or srt.get(S["order"]) not in S["orders"]):
        p.append(f"sort {srt!r} is not a date field with the schema's order")
    lim = req[S["limit"]]
    if lim is not None and not (isinstance(lim, int) and lim > 0):
        p.append(f"limit {lim!r} is not a positive integer")
    if not isinstance(req[S["query"]], str) or not req[S["query"]].strip():
        p.append("empty search terms")
    return p


# ============================================================================ ret.search_request

def request_input(s: dict, form: str, template_seed: int | None) -> dict:
    """The student's request: the teacher's (template_seed None) or a template request of the
    same spec and terms."""
    if template_seed is None:
        req, hist = s["request"], s["history"]
    else:
        from czech_corpus.utils import stable_unit
        req, hist = template_request(s["spec"], s["terms"],
                                     lambda part: stable_unit("search_template", str(template_seed), part))
    return {"context": hist[0], "query": hist[1]} if form == "history" else {"query": req}


class SearchRequestFromBundle(FromRecordSampler):
    """ret.search_request from a search bundle: the request (form=query) or the two-turn
    conversation (form=history: the first message is the context, the second the query), and a
    schema drawn per record (a `given` input). With `template_share` (default 0) the request is
    a fixed Czech template of the same spec and terms, whose constraint semantics are known."""
    name = "search_request_from_bundle"
    version = "1"

    def build(self, ctx, task, spec, rec, doc):
        s = (rec.get("target") or {}).get("search")
        if not s:
            return None
        tid, rid = task["id"], rec["record_id"]
        form = ctx.parameters(task, spec, doc)["form"]
        sch = draw_schema(lambda part: ctx.u(tid, "schema", rid, part))
        template = ctx.u(tid, "template", rid) < spec.get("template_share", 0.0)
        tseed = int(ctx.u(tid, "tseed", rid) * 2**31) if template else None
        inp = request_input(s, form, tseed)
        tr = {"transform": {"name": "template_request", "seed": tseed}} if template else {}
        if form == "history":
            derived = [generated_input(rec, "context", variant="search.history.0", **tr),
                       generated_input(rec, "query", variant="search.history.1", **tr)]
        else:
            derived = [generated_input(rec, "query", variant="search.request", **tr)]
        inp["schema"] = schema_text(sch)
        derived.append(given_input("schema", "search_request schema " + json.dumps(sch, sort_keys=True)))
        n = len(canonical_request(s["spec"], s["terms"], sch)[SCHEMA_STYLES[sch["style"]]["filters"]])
        return {"form": form, "n_filters": n}, inp, derived, {"schema": sch, "template_seed": tseed}


class SearchRequestFromBundleGen(FromRecord):
    """The request: the constraint spec of the bundle mapped to the record's schema, with the
    teacher's terms (silver); filters, sort and limit are exact."""
    name = "search_request_from_bundle"
    version = "1"
    tools = {"mapping": "czech_gen.rag.search.canonical_request"}

    def expected_input(self, inst, up):
        s, sch = up["target"]["search"], inst["strata"]["schema"]
        inp = request_input(s, inst["parameters"]["form"], inst["strata"].get("template_seed"))
        inp["schema"] = schema_text(sch)
        return inp

    def target(self, inst):
        up = self.upstream(inst)
        s, sch = up["target"]["search"], inst["strata"]["schema"]
        return {"fields": request_fields(sch), "records": [canonical_request(s["spec"], s["terms"], sch)],
                "value_spans": None}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        sch = rec["strata"]["schema"]
        if len(target.get("records") or []) != 1:
            return p + ["exactly one request"]
        p += schema_problems(target["records"][0], sch)
        S = SCHEMA_STYLES[sch["style"]]
        if len(target["records"][0][S["filters"]]) != rec["parameters"].get("n_filters"):
            p.append("n_filters does not match the request")
        return p


SAMPLERS = {s.name: s for s in (SearchRequestFromBundle(),)}
GENERATORS = {g.name: g for g in (SearchBundleTeacher, SearchRequestFromBundleGen)}
