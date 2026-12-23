"""Extended structured search requests (#35): ret.search_request with author, title and place
filters, OR and NOT conditions, several requests (comparing two periods), constraints the schema
cannot express, and schemas given as JSON Schema or an OpenAPI fragment.

The route reuses accepted search bundles (search.py): the teacher's topic terms and constraint
spec. An **extension** drawn per record (seeded by the record) adds constraints or changes the
schema, and the request the student sees is a fixed Czech template of the whole spec (the
known-semantics route of search.py), except for `unsupported` on a bundle whose spec already has a
document type or language constraint: there the teacher's own request is kept and the schema
simply lacks that field. Filter values are user wishes, not facts about the bundle's passage:
authors and places come from short fixed lists of real catalogue values (Wikisource authors,
Kramerius places of publication), the title word is a word of the topic terms.

The response of these schemas is always a JSON list of requests (shape `list`): one request, or
one per period when the user asks to compare periods. Every request has the schema's key for
constraints it cannot express: the kinds of the user's constraints that no schema field takes,
named from a fixed list the schema gives, else an empty list.
"""

from __future__ import annotations

import json

from .common import FromRecord, FromRecordSampler, generated_input, given_input
from .search import (DOC_TYPES, LANG_VALUES, OPS, SCHEMA_STYLES, TEMPLATE_BOUNDS, TEMPLATE_HEADS,
                     TYPE_VALUES, _cs_results)

# real catalogue values (nominative forms), user wishes in the requests; an author with the earliest
# year of their works in the v0.2 Wikisource catalogue (5th percentile): a request asks for an author
# only with a period that can contain one of their editions
AUTHORS = {"Karel Čapek": 1920, "Josef Kajetán Tyl": 1877, "Viktor Dyk": 1897, "Josef Václav Sládek": 1868,
           "Jaroslav Hašek": 1902, "Jaroslav Vrchlický": 1881, "Svatopluk Čech": 1883, "Otokar Březina": 1895,
           "Jiří Orten": 1947, "Alois Jirásek": 1897, "Božena Němcová": 1844, "Jan Neruda": 1869,
           "Vítězslav Hálek": 1857, "Jan Amos Komenský": 1659, "Antonín Sova": 1896, "Karel Václav Rais": 1883,
           "Ignát Herrmann": 1885, "František Halas": 1930, "Karel Havlíček Borovský": 1848, "Arne Novák": 1911,
           "František Gellner": 1901, "Jiří Wolker": 1930, "Karel Kramář": 1906, "Adolf Heyduk": 1860,
           "Julius Zeyer": 1878, "Karel Jaromír Erben": 1859, "Eliška Krásnohorská": 1878, "Josef Hora": 1931}
PLACES = ("Praha", "Brno", "Hradec Králové", "Olomouc", "Moravská Ostrava", "Jičín", "Opava", "Strážnice",
          "Ostrava", "Jindřichův Hradec", "Turnov", "Vídeň", "Přerov", "Liberec", "Jaroměř", "Náchod",
          "Chrudim", "Hořice", "Rokycany", "Kostelec nad Orlicí", "Klatovy", "Tábor", "Prostějov", "Plzeň",
          "Litomyšl", "Humpolec", "Písek")
LANG_NAMES = {"de": "němčina", "en": "angličtina", "sk": "slovenština", "la": "latina"}
# the kinds of constraints, as the schema names them in the unsupported list
KINDS = {"date": "rok vydání", "doc_type": "typ dokumentu", "language": "jazyk", "author": "autor",
         "title": "název", "place": "místo vydání"}
FIELD_ORDER = ("date", "doc_type", "language", "author", "title", "place")
EXT_FIELDS = {"cz": {"author": "autor", "title": "nazev", "place": "misto_vydani", "unsupported": "nepodporovano"},
              "en": {"author": "author", "title": "title", "place": "place", "unsupported": "unsupported"},
              "short": {"author": "autor", "title": "nazev", "place": "misto", "unsupported": "nelze"}}
EXT_OPS = {"symbols": {"in": "in", "neq": "!=", "contains": "~"},
           "words": {"in": "in", "neq": "neq", "contains": "contains"}}
FIELD_DESC = {"year": "rok vydání (celé číslo)", "date": "datum vydání (YYYY-MM-DD)", "doc_type": "typ dokumentu",
              "language": "jazyk dokumentu", "author": "autor (celé jméno)", "title": "název dokumentu (text)",
              "place": "místo vydání", "pages": "počet stran (celé číslo)", "shelfmark": "signatura v knihovně (text)"}
VARIANTS = ("metadata", "boolean", "multi", "unsupported")
SCHEMA_FORMATS = ("prose", "json_schema", "openapi")


# ============================================================================ the extended spec

def pick(u, part: str, seq):
    return seq[int(u(part) * len(seq))]


def extend_spec(spec: dict, terms: str, variant: str, u) -> dict | None:
    """The bundle's spec with the variant's extension (drawn with `u(part)`), or None if the
    variant does not apply. Added keys: author, title (a word of the terms), place, doc_type_op
    (eq / in / neq; with `doc_types` for in), language_op (eq / neq; `language` is then the
    excluded code), periods (multi: two year ranges, the date constraint replaced),
    unsupported (kinds of the spec's constraints the schema will not have)."""
    x = {**spec, "author": None, "title": None, "place": None, "doc_type_op": "eq" if spec["doc_type"] else None,
         "doc_types": None, "language_op": "eq" if spec["language"] else None, "periods": None, "unsupported": []}
    if variant == "metadata":
        for k in ("author", "title", "place"):
            if u("m_" + k) < 0.5:
                x[k] = (author(spec, u) if k == "author" else pick(u, "place", PLACES) if k == "place"
                        else title_word(terms, u))
        if not (x["author"] or x["title"] or x["place"]):
            x["place"] = pick(u, "place", PLACES)
    elif variant == "boolean":
        types = list(DOC_TYPES.values())
        kind = ("or", "not_type", "not_lang")[int(u("bool") * 3)]
        if kind == "or":
            a = x["doc_type"] or pick(u, "type_a", types)
            b = pick(u, "type_b", [t for t in types if t != a])
            x.update(doc_type=None, doc_type_op="in", doc_types=[a, b] if u("ord") < 0.5 else [b, a])
        elif kind == "not_type":
            x.update(doc_type=pick(u, "type_n", [t for t in types if t != spec["doc_type"]]), doc_type_op="neq")
        else:
            x.update(language=pick(u, "lang_n", list(LANG_NAMES)), language_op="neq")
    elif variant == "multi":
        lo = 1850 + int(u("p_lo") * 100)
        a, b = lo, lo + 5 + int(u("p_len") * 15)
        c = b + 1 + int(u("p_gap") * 20)
        d = c + (b - a) + int(u("p_len2") * 5)
        if d > 2026:
            return None
        x.update(date=None, periods=[[a, b], [c, d]], sort=None)
    elif variant == "unsupported":
        have = [k for k in ("doc_type", "language") if spec[k]]
        if not have:                      # add a metadata constraint the schema will lack
            k = pick(u, "u_kind", ("author", "place"))
            x[k] = author(spec, u) if k == "author" else pick(u, "u_val", PLACES)
            if not x[k]:
                k, x["place"] = "place", pick(u, "u_val", PLACES)
            have = [k]
        x["unsupported"] = [pick(u, "u_pick", have)]
    return x


def latest_year(spec: dict) -> int:
    d = spec.get("date")
    if not d:
        return 2026
    return {"range": d["years"][-1], "eq": d["years"][0], "lte": d["years"][0], "lt": d["years"][0] - 1}.get(d["op"], 2026)


def author(spec: dict, u) -> str | None:
    """An author with an edition possible in the spec's period (None if there is none)."""
    ok = [a for a, first in AUTHORS.items() if first <= latest_year(spec)]
    return pick(u, "author", ok) if ok else None


def title_word(terms: str, u) -> str | None:
    ws = [w for w in terms.split() if len(w) >= 4 and w.isalpha()]
    return pick(u, "title_w", ws) if ws else None


def uses_teacher_request(x: dict, variant: str) -> bool:
    """`unsupported` on a constraint of the bundle's own spec keeps the teacher's request."""
    return variant == "unsupported" and x["unsupported"][0] in ("doc_type", "language") and not (
        x["author"] or x["place"])


# ============================================================================ the request text

def ext_constraints(x: dict, u) -> list[str]:
    parts = []
    d = x["date"]
    if d:
        y = d["years"]
        parts.append(pick(u, "bound", TEMPLATE_BOUNDS[d["op"]]).format(a=y[0], b=y[-1]))
    if x["doc_type_op"] == "eq":
        parts.append(f"pouze typ dokumentu {x['doc_type']}")
    elif x["doc_type_op"] == "in":
        parts.append(pick(u, "or_w", ("typ dokumentu {a} nebo {b}", "jen typy dokumentu {a} a {b}"))
                     .format(a=x["doc_types"][0], b=x["doc_types"][1]))
    elif x["doc_type_op"] == "neq":
        parts.append(pick(u, "not_w", ("kromě typu dokumentu {a}", "jakéhokoli typu dokumentu kromě {a}"))
                     .format(a=x["doc_type"]))
    if x["language_op"] == "eq":
        parts.append("pouze v češtině")
    elif x["language_op"] == "neq":
        parts.append(f"v jakémkoli jazyce kromě jazyka {LANG_NAMES[x['language']]}")
    if x["author"]:
        parts.append(pick(u, "au_w", ("s autorem uvedeným jako „{a}“", "od autora zapsaného jako „{a}“"))
                     .format(a=x["author"]))
    if x["title"]:
        parts.append(pick(u, "ti_w", ("se slovem „{a}“ v názvu", "jejichž název obsahuje „{a}“")).format(a=x["title"]))
    if x["place"]:
        parts.append(pick(u, "pl_w", ("s místem vydání {a}", "s místem vydání uvedeným jako „{a}“")).format(a=x["place"]))
    if x["sort"]:
        parts.append("seřazené od nejnovějších" if x["sort"] == "desc" else "seřazené od nejstarších")
    if x["limit"]:
        parts.append(f"nejvýše {x['limit']} {_cs_results(x['limit'])}" + (" pro každé období" if x["periods"] else ""))
    return parts


def ext_request(x: dict, terms: str, u) -> tuple[str, list[str]]:
    """A request and a two-turn conversation of an extended spec, from fixed templates."""
    cons = ", ".join(ext_constraints(x, u))
    if x["periods"]:
        (a, b), (c, d) = x["periods"]
        head = pick(u, "multi_h", ("Chci porovnat dokumenty na téma {t} z let {a}–{b} a z let {c}–{d} (krajní roky "
                                   "včetně); vyhledej každé období zvlášť",
                                   "Najdi zvlášť dokumenty o tématu „{t}“ vydané v letech {a} až {b} a zvlášť vydané "
                                   "v letech {c} až {d} (oba roky vždy včetně)")).format(t=terms, a=a, b=b, c=c, d=d)
        req = head + (f", {cons}." if cons else ".")
        return req, [f"Zajímá mě téma {terms}.", f"Porovnej k tomu období {a}–{b} a {c}–{d} (krajní roky včetně), "
                     f"každé hledej zvlášť" + (f", {cons}." if cons else ".")]
    head = pick(u, "head", TEMPLATE_HEADS).format(terms=terms)
    req = head + (f", {cons}." if cons else ".")
    return req, [f"Zajímá mě téma {terms}.", f"Najdi k tomu dokumenty, {cons}." if cons
                 else "Najdi mi k tomu dokumenty."]


# ============================================================================ the schema

def draw_ext_schema(x: dict, u, fmt: str | None = None) -> dict:
    """A list-shaped schema: the base schema parameters, the extension fields the spec uses (and
    sometimes unused ones as distractors), minus the unsupported ones, and its format (`fmt` when
    the configuration fixes it, else drawn)."""
    used = {k for k, on in (("doc_type", x["doc_type_op"]), ("language", x["language_op"]),
                            ("author", x["author"]), ("title", x["title"]), ("place", x["place"])) if on}
    extra = [k for k in ("author", "title", "place") if k in used or u("d_" + k) < 0.35]
    fields = ["date"] + [k for k in ("doc_type", "language") if k in used or u("d_" + k) < 0.8] + extra
    fields = [k for k in FIELD_ORDER if k in fields and k not in x["unsupported"]]
    return {"style": pick(u, "style", ("cz", "en", "short")), "date_field": "year" if u("datef") < 0.55 else "date",
            "ops": "symbols" if u("ops") < 0.5 else "words", "types": "cz" if u("types") < 0.6 else "codes",
            "lang": "code" if u("langv") < 0.6 else "name", "fields": fields,
            "distractors": [f for f in ("pages", "shelfmark") if u("dist_" + f) < 0.4],
            "format": fmt or pick(u, "format", SCHEMA_FORMATS)}


def names(sch: dict) -> dict:
    S, E = SCHEMA_STYLES[sch["style"]], EXT_FIELDS[sch["style"]]
    return {**S, "fields": {**S["fields"], **{k: E[k] for k in ("author", "title", "place")}},
            "unsupported": E["unsupported"]}


def ops(sch: dict) -> dict:
    return {**OPS[sch["ops"]], **EXT_OPS[sch["ops"]]}


def type_value(sch: dict, v: str) -> str:
    codes = TYPE_VALUES[sch["types"]]
    return codes[v] if codes else v


def lang_value(sch: dict, code: str) -> str:
    L = LANG_VALUES[sch["lang"]]
    return L["cs"] if code == "cs" else L["others"][list(LANG_NAMES).index(code)]


def schema_fields(sch: dict) -> list[str]:
    return [sch["date_field"] if k == "date" else k for k in sch["fields"]] + sch["distractors"]


def field_values(sch: dict, f: str) -> list[str] | None:
    if f == "doc_type":
        return [type_value(sch, v) for v in DOC_TYPES.values()]
    if f == "language":
        return [lang_value(sch, c) for c in ("cs", *LANG_NAMES)]
    return None


def field_type(f: str) -> str:
    return {"year": "integer", "pages": "integer"}.get(f, "string")


def unsupported_text(sch: dict) -> str:
    return ", ".join(KINDS.values())


def schema_text(sch: dict) -> str:
    """The schema as the student sees it: a Czech description, a JSON Schema or an OpenAPI
    fragment of the same API."""
    return {"prose": _prose, "json_schema": _json_schema, "openapi": _openapi}[sch["format"]](sch)


def _ops_list(sch: dict) -> str:
    o = ops(sch)
    return ", ".join(f"{o[k]}" for k in ("eq", "neq", "lt", "lte", "gt", "gte", "in", "contains"))


def _ops_note(sch: dict) -> str:
    o = ops(sch)
    return (f'{o["in"]}: hodnota je seznam, stačí shoda s jednou z hodnot; {o["neq"]}: hodnota se nerovná; '
            f'{o["contains"]}: text obsahuje zadaný řetězec')


def _prose(sch: dict) -> str:
    N = names(sch)
    lines = ["Vyhledávací rozhraní digitální knihovny. Odpověď je pole JSON požadavků: jeden požadavek, nebo "
             "několik samostatných, pokud uživatel chce vyhledat více věcí zvlášť (např. porovnat období). "
             "Každý požadavek je objekt s klíči:",
             f'- "{N["query"]}": klíčová slova tématu pro fulltextové vyhledávání',
             f'- "{N["filters"]}": seznam podmínek {{"{N["field"]}": …, "{N["op"]}": …, "{N["value"]}": …}}; '
             f'operátory: {_ops_list(sch)} ({_ops_note(sch)}); prázdný seznam, pokud uživatel nic neomezuje',
             f'- "{N["sort"]}": {{"{N["field"]}": …, "{N["order"]}": "{N["orders"][0]}" nebo "{N["orders"][1]}"}} '
             f'nebo null (pořadí podle relevance)',
             f'- "{N["limit"]}": nejvyšší počet výsledků, nebo null',
             f'- "{N["unsupported"]}": omezení uživatele, která rozhraní nemá jak vyjádřit, pojmenovaná jedním z: '
             f'{unsupported_text(sch)}; jinak prázdný seznam',
             "Pole pro podmínky a řazení:"]
    for f in schema_fields(sch):
        vals = field_values(sch, f)
        lines.append(f'- "{N["fields"][f]}": {FIELD_DESC[f]}' + (f", hodnoty: {', '.join(vals)}" if vals else ""))
    return "\n".join(lines)


def _json_schema_obj(sch: dict) -> dict:
    N = names(sch)
    o = ops(sch)
    flds = schema_fields(sch)
    props = {}
    for f in flds:
        p = {"description": FIELD_DESC[f]}
        if field_values(sch, f):
            p["enum"] = field_values(sch, f)
        else:
            p["type"] = field_type(f)
        props[N["fields"][f]] = p
    filt = {"type": "object", "required": [N["field"], N["op"], N["value"]],
            "properties": {N["field"]: {"enum": [N["fields"][f] for f in flds]},
                           N["op"]: {"enum": [o[k] for k in ("eq", "neq", "lt", "lte", "gt", "gte", "in", "contains")]},
                           N["value"]: {"description": "hodnota podle pole; u operátoru " + o["in"] + " seznam hodnot"}}}
    req = {"type": "object", "required": [N["query"], N["filters"], N["sort"], N["limit"], N["unsupported"]],
           "properties": {
               N["query"]: {"type": "string", "description": "klíčová slova tématu"},
               N["filters"]: {"type": "array", "items": filt},
               N["sort"]: {"type": ["object", "null"], "properties": {
                   N["field"]: {"enum": [N["fields"][sch["date_field"]]]}, N["order"]: {"enum": list(N["orders"])}}},
               N["limit"]: {"type": ["integer", "null"]},
               N["unsupported"]: {"type": "array", "items": {"enum": list(KINDS.values())},
                                  "description": "omezení uživatele, která rozhraní nemá jak vyjádřit"}}}
    return {"type": "array", "description": "jeden požadavek, nebo více samostatných (např. pro porovnání období)",
            "items": req, "x-pole": props}


def _json_schema(sch: dict) -> str:
    return ("Vyhledávací rozhraní digitální knihovny. Odpověď musí odpovídat tomuto schématu JSON Schema "
            f"(\"x-pole\" popisuje pole pro podmínky a řazení; {_ops_note(sch)}):\n"
            + json.dumps(_json_schema_obj(sch), ensure_ascii=False, indent=1))


def _openapi(sch: dict) -> str:
    js = _json_schema_obj(sch)
    lines = ["Vyhledávací rozhraní digitální knihovny (výřez specifikace OpenAPI).",
             "paths:", "  /search:", "    post:", "      summary: hledání v katalogu a plných textech",
             "      requestBody:", "        content:", "          application/json:", "            schema:"]
    body = json.dumps({k: v for k, v in js.items() if k != "x-pole"}, ensure_ascii=False)
    lines.append("              " + body)
    lines.append(f"# Pole pro podmínky a řazení ({_ops_note(sch)}):")
    for name, p in js["x-pole"].items():
        lines.append(f"#   {name}: {p['description']}" + (f" ({', '.join(p['enum'])})" if p.get("enum") else ""))
    return "\n".join(lines)


# ============================================================================ the target

def date_filters(sch: dict, op: str, years: list[int]) -> list[dict]:
    N, o = names(sch), ops(sch)
    f = N["fields"][sch["date_field"]]
    yr = sch["date_field"] == "year"

    def one(op_, y, day):
        return {N["field"]: f, N["op"]: o[op_], N["value"]: y if yr else f"{y}-{day}"}
    if op == "range":
        return [one("gte", years[0], "01-01"), one("lte", years[1], "12-31")]
    if op == "eq" and not yr:
        return [one("gte", years[0], "01-01"), one("lte", years[0], "12-31")]
    day = "12-31" if op in ("gt", "lte") else "01-01"
    return [one(op, years[0], day)]


def ext_requests(x: dict, terms: str, sch: dict) -> list[dict]:
    """The requests of an extended spec in a list-shaped schema (one, or one per period)."""
    N, o = names(sch), ops(sch)
    have = set(sch["fields"])

    def request(date_part):
        flt = list(date_part)
        if "doc_type" in have and x["doc_type_op"]:
            if x["doc_type_op"] == "in":
                flt.append({N["field"]: N["fields"]["doc_type"], N["op"]: o["in"],
                            N["value"]: [type_value(sch, t) for t in x["doc_types"]]})
            else:
                flt.append({N["field"]: N["fields"]["doc_type"], N["op"]: o[x["doc_type_op"]],
                            N["value"]: type_value(sch, x["doc_type"])})
        if "language" in have and x["language_op"]:
            flt.append({N["field"]: N["fields"]["language"], N["op"]: o[x["language_op"]],
                        N["value"]: lang_value(sch, x["language"])})
        for k, op_ in (("author", "eq"), ("title", "contains"), ("place", "eq")):
            if k in have and x[k]:
                flt.append({N["field"]: N["fields"][k], N["op"]: o[op_], N["value"]: x[k]})
        sort = None
        if x["sort"]:
            sort = {N["field"]: N["fields"][sch["date_field"]],
                    N["order"]: N["orders"][1] if x["sort"] == "desc" else N["orders"][0]}
        return {N["query"]: terms, N["filters"]: flt, N["sort"]: sort, N["limit"]: x["limit"],
                N["unsupported"]: [KINDS[k] for k in FIELD_ORDER if k in x["unsupported"]]}
    if x["periods"]:
        return [request(date_filters(sch, "range", p)) for p in x["periods"]]
    return [request(date_filters(sch, x["date"]["op"], x["date"]["years"]) if x["date"] else [])]


def ext_fields(sch: dict) -> dict:
    N = names(sch)
    return {N["query"]: {"type": "str", "required": True}, N["filters"]: {"type": "list"}, N["sort"]: {},
            N["limit"]: {"type": "int"}, N["unsupported"]: {"type": "list"}}


def ext_problems(reqs: list[dict], sch: dict) -> list[str]:
    """Mechanical checks of the requests against the schema: keys, fields, operators, value
    types, enum values, normalized dates, the unsupported kinds."""
    N, o = names(sch), ops(sch)
    byname = {N["fields"][f]: f for f in schema_fields(sch)}
    p = []
    for req in reqs:
        if set(req) != set(ext_fields(sch)):
            p.append(f"keys {sorted(req)} are not the schema's")
            continue
        for f in req[N["filters"]]:
            kind = byname.get(f.get(N["field"]))
            if set(f) != {N["field"], N["op"], N["value"]} or kind is None:
                p.append(f"filter {f} is not a filter on a schema field")
                continue
            op_ = next((k for k, v in o.items() if v == f[N["op"]]), None)
            if op_ is None:
                p.append(f"operator {f[N['op']]!r} is not the schema's")
                continue
            vals = f[N["value"]] if op_ == "in" else [f[N["value"]]]
            if op_ == "in" and not (isinstance(f[N["value"]], list) and len(vals) >= 2):
                p.append("an in filter needs a list of at least two values")
            for v in vals:
                if kind == "year" and not isinstance(v, int):
                    p.append(f"year value {v!r} is not an integer")
                if kind == "date" and not (isinstance(v, str) and len(v) == 10 and v[4] == "-" and v[7] == "-"):
                    p.append(f"date value {v!r} is not YYYY-MM-DD")
                allowed = field_values(sch, kind)
                if allowed and v not in allowed:
                    p.append(f"{kind} value {v!r} is not a schema value")
        if not set(req[N["unsupported"]]) <= set(KINDS.values()):
            p.append(f"unsupported kinds {req[N['unsupported']]} are not the schema's")
        srt = req[N["sort"]]
        if srt is not None and byname.get((srt or {}).get(N["field"])) not in ("year", "date"):
            p.append(f"sort {srt!r} is not by the date field")
    return p


# ============================================================================ the sampler and the generator

def spec_choice(ctx, tid: str, spec: dict, name: str, rid: str, allowed: tuple) -> str | None:
    """The record's value of a spec parameter the sampler draws per record: a fixed value, or
    {choice: {value: weight}}; None when the spec does not set it. A value this sampler cannot
    produce is a configuration error, not something to replace silently."""
    v = (spec.get("parameters") or {}).get(name)
    if v is None:
        return None
    choice = v["choice"] if isinstance(v, dict) and "choice" in v else {v: 1}
    bad = [k for k in choice if k not in allowed]
    if bad:
        raise ValueError(f"{tid}: {name} {bad} is not supported by the search_request_ext sampler "
                         f"(allowed: {', '.join(allowed)})")
    vals, ws = zip(*choice.items())
    t, acc = ctx.u(tid, name, rid) * sum(ws), 0.0
    for val, w in zip(vals, ws):
        acc += w
        if t < acc:
            return val
    return vals[-1]


def draw_variant(ctx, tid: str, spec: dict, rid: str) -> str:
    """The extension: the spec's `variant` (a fixed value or weighted choice), else uniform."""
    return spec_choice(ctx, tid, spec, "variant", rid, VARIANTS) or VARIANTS[int(ctx.u(tid, "variant", rid) * len(VARIANTS))]


def ext_input(s: dict, x: dict, variant: str, form: str, seed: int, sch: dict) -> dict:
    from czech_corpus.utils import stable_unit
    if uses_teacher_request(x, variant):
        req, hist = s["request"], s["history"]
    else:
        req, hist = ext_request(x, s["terms"], lambda part: stable_unit("search_ext", str(seed), part))
    inp = {"context": hist[0], "query": hist[1]} if form == "history" else {"query": req}
    inp["schema"] = schema_text(sch)
    return inp


class SearchRequestExt(FromRecordSampler):
    """ret.search_request (shape list) from a search bundle with an extension drawn per record:
    `variant` metadata (author / title word / place), boolean (doc types OR, a doc type or a
    language NOT), multi (two periods, two requests) or unsupported (a constraint without a
    schema field). The request is a template of the whole spec (the teacher's own request for
    unsupported constraints of its spec); the schema is drawn per record with its format."""
    name = "search_request_ext"
    version = "1"

    def build(self, ctx, task, spec, rec, doc):
        s = (rec.get("target") or {}).get("search")
        if not s:
            return None
        tid, rid = task["id"], rec["record_id"]
        variant = draw_variant(ctx, tid, spec, rid)
        x = extend_spec(s["spec"], s["terms"], variant, lambda part: ctx.u(tid, "ext", rid, part))
        if x is None or (variant == "metadata" and not (x["author"] or x["title"] or x["place"])):
            return None
        fmt = spec_choice(ctx, tid, spec, "schema_format", rid, SCHEMA_FORMATS)
        sch = draw_ext_schema(x, lambda part: ctx.u(tid, "schema", rid, part), fmt)
        form = ctx.parameters(task, spec, doc)["form"]      # as configured, also for two periods
        seed = int(ctx.u(tid, "tseed", rid) * 2**31)
        inp = ext_input(s, x, variant, form, seed, sch)
        teacher = uses_teacher_request(x, variant)
        tr = {} if teacher else {"transform": {"name": "search_ext_request", "seed": seed}}
        if form == "history":
            derived = [generated_input(rec, "context", variant="search.history.0", **tr),
                       generated_input(rec, "query", variant="search.history.1", **tr)]
        else:
            derived = [generated_input(rec, "query", variant="search.request", **tr)]
        derived.append(given_input("schema", "search_request_ext schema " + json.dumps(sch, sort_keys=True)))
        reqs = ext_requests(x, s["terms"], sch)
        n = sum(len(r[names(sch)["filters"]]) for r in reqs)
        fixed = {"form": form, "n_filters": n, "shape": "list", "variant": variant,
                 "schema_format": sch["format"]}
        return fixed, {k: inp[k] for k in ("context", "query", "schema") if k in inp}, derived, {
            "schema": sch, "ext": x, "template_seed": None if teacher else seed}


class SearchRequestExtGen(FromRecord):
    """The requests of the extended spec in the record's schema: filters, sort, limit and the
    unsupported kinds exact, the terms the teacher's (silver)."""
    name = "search_request_ext"
    version = "1"
    tools = {"mapping": "czech_gen.rag.search_ext.ext_requests"}

    def expected_input(self, inst, up):
        st = inst["strata"]
        s = up["target"]["search"]
        p = inst["parameters"]
        inp = ext_input(s, st["ext"], p["variant"], p["form"], st["template_seed"] or 0, st["schema"])
        return {k: inp[k] for k in ("context", "query", "schema") if k in inp}

    def target(self, inst):
        up = self.upstream(inst)
        st = inst["strata"]
        return {"fields": ext_fields(st["schema"]), "records": ext_requests(st["ext"], up["target"]["search"]["terms"],
                                                                             st["schema"]), "value_spans": None,
                "as_list": True}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        sch, x = rec["strata"]["schema"], rec["strata"]["ext"]
        reqs = target.get("records") or []
        if len(reqs) != (2 if x["periods"] else 1):
            return p + ["one request, or one per period"]
        p += ext_problems(reqs, sch)
        if sum(len(r[names(sch)["filters"]]) for r in reqs) != rec["parameters"].get("n_filters"):
            p.append("n_filters does not match the requests")
        if x["unsupported"] and any(k in sch["fields"] for k in x["unsupported"]):
            p.append("an unsupported constraint has a schema field")
        return p


SAMPLERS = {s.name: s for s in (SearchRequestExt(),)}
GENERATORS = {g.name: g for g in (SearchRequestExtGen,)}
