"""Structured record operations over catalogue records (#28): gen.record_operations, route
`catalogue_metadata`.

The records are the real catalogue metadata of gen.format_convert (czech_gen/det/records.py):
Wikisource works, Kramerius items of semANT and PSP stenographic records. An instance shows 4-10
records of one catalogue (`data`, in one input format) and a Czech command (`command`) derived in
code from a small JSON plan (`plan`, never shown to the student). The target is the records the
plan yields; there is no natural-language parser.

Operations (one per instance, or an explicit combination):

* **filter**: an exact value of a text field, a present or missing value, or a comparison of a
  number (rok, schůze) or a sitting date with a threshold (less / greater / a closed range).
  Records without the compared value never match, and the command says so. This is also the
  metadata-constrained selection of #28 (works of one author, items printed in one place, sittings
  before a date).
* **sort**: by a number or a date, ascending or descending; ties keep the input order and records
  without the value go last (both stated). Text fields are not sorted: Czech alphabetical order
  (ch after h, č after c) is not code-point order and is not stated to the student.
* **project**: keep the listed fields in the listed order.
* **deduplicate** (after project; the shown records are distinct): drop records equal in every shown field, keeping the first occurrence.
* **group_count**: the number of records per value of a field, groups in order of first
  occurrence; records without the value form a group with a missing value.
* **join**: two tables A and B sharing the key field (the first field, unique in both), left
  (every A record, missing values when B has none) or inner (only records in both), in A's order.

Combinations: filter_sort, filter_project_sort, project_deduplicate, filter_group_count. `result`
= empty asks for a filter nothing satisfies (the answer is the empty marker / []).

Extensions (#75), on the catalogue records and on the synthetic route (record_synth.py):

* **filter_in / filter_text / filter_bool** (step `filter_cond`): membership in a list of values,
  a case-sensitive substring or whole word of a text field, and two conditions combined by AND, OR
  or AND NOT, or one negated condition. A condition on a missing value is false, so its negation
  is true; the command says so.
* **sort_multi** (synthetic route): two numeric or date keys, each with its direction; ties in both keep the input
  order, a missing value sorts after the present ones (at its level).
* **group_multi / group_aggregate** (step `group`): count per pair of values, or the sum / minimum /
  maximum of a numeric field per value (missing values ignored; a group without any value gets a
  missing value).
* **deduplicate** (exact rows, synthetic route) and **deduplicate_key**: records equal in the
  stated key field(s) once, keeping the first or the last occurrence, in input order; records
  without a key value are never duplicates.
* **join_multi** (synthetic route): tables A and B by one or two key fields that need not be
  unique: one output record per matching pair (A's order, then B's), left or inner; a missing
  key value never matches.

Combinations: filter_bool_project, deduplicate_key_sort.
"""

from __future__ import annotations

import json
import random
import re

from czech_bench.text import words

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from .common import DetSampler, words_ok
from .records import CATALOGUES, CatalogueSampler, catalogue_row, fields_spec, render_data, unambiguous

VERSION = "1"
OPERATIONS = ("filter", "sort", "project", "group_count", "join", "filter_sort",
              "filter_project_sort", "project_deduplicate", "filter_group_count",
              # #75
              "filter_in", "filter_text", "filter_bool", "sort_multi", "group_multi", "group_aggregate",
              "deduplicate", "deduplicate_key", "join_multi", "filter_bool_project", "deduplicate_key_sort")
STEPS = {"filter": ["filter"], "sort": ["sort"], "project": ["project"],
         "group_count": ["group_count"], "join": ["join"], "filter_sort": ["filter", "sort"],
         "filter_project_sort": ["filter", "sort", "project"], "project_deduplicate": ["project", "deduplicate"],
         "filter_group_count": ["filter", "group_count"],
         "filter_in": ["filter_cond"], "filter_text": ["filter_cond"], "filter_bool": ["filter_cond"],
         "sort_multi": ["sort_multi"], "group_multi": ["group"], "group_aggregate": ["group"],
         "deduplicate": ["deduplicate"], "deduplicate_key": ["deduplicate_key"], "join_multi": ["join_multi"],
         "filter_bool_project": ["filter_cond", "project"], "deduplicate_key_sort": ["deduplicate_key", "sort"]}
# the condition forms of the filter_cond step per operation
FORMS = {"filter_in": ("in",), "filter_text": ("contains", "word"), "filter_bool": ("and", "or", "and_not", "not"),
         "filter_bool_project": ("and", "or", "and_not", "not")}
FILTERING = tuple(op for op, steps in STEPS.items() if steps[0] in ("filter", "filter_cond"))
# operations of the synthetic route only: the catalogue records are distinct, a join key unique and
# no catalogue has two numeric fields with ties (one record per sitting: PSP sitting numbers differ)
SYNTHETIC_ONLY = ("deduplicate", "join_multi", "sort_multi")
FROM_FORMATS = ("bullets", "markdown_table", "json", "key_value_lines")
JOIN_FORMATS = ("markdown_table", "json")
COUNT = "počet"
# low-cardinality fields: grouping and deduplication need repeated values
GROUPABLE = {"wikisource": ["autor", "žánr", "překladatel", "rok"], "semant": ["druh", "místo vydání", "vydavatel", "rok"],
             "psp": ["den", "označení"], "knihovna": ["autor", "pobočka", "rok", "hodnocení"]}
# numeric fields and the aggregates that make sense for them (a sum of years does not)
AGGREGATES = {"rok": ("min", "max"), "schůze": ("min", "max"), "výtisky": ("sum", "min", "max"),
              "cena": ("sum", "min", "max"), "hodnocení": ("min", "max")}
AGG_KEY = {"sum": "součet", "min": "minimum", "max": "maximum"}
# the key field a catalogue record always has (the synthetic table may miss any value)
REQUIRED_KEY = {"wikisource": "název", "semant": "název", "psp": "označení"}
_QUOTES = "„“”\""


def _kinds(cat: str) -> dict:
    return {k: kind for k, _, _, kind in CATALOGUES[cat]}


def _labels(cat: str) -> dict:
    return {k: label for k, label, _, _ in CATALOGUES[cat]}


def _num(row: dict, field: str, kind: str):
    v = row.get(field)
    if v is None:
        return None
    return row["_iso"] if kind == "date" else int(v)


# ----------------------------------------------------------------------------- applying a plan

def _matches(row: dict, step: dict, kinds: dict) -> bool:
    f, cmp = step["field"], step["cmp"]
    v = row.get(f)
    if cmp == "present":
        return v is not None
    if cmp == "absent":
        return v is None
    if cmp == "eq":
        return v == step["value"]
    x = _num(row, f, kinds[f])
    if x is None:
        return False
    lo, hi = step.get("lo"), step.get("hi")
    if cmp == "between":
        return lo <= x <= hi
    return (lo is None or x > lo) and (hi is None or x < hi)


def _cond(row: dict, c: dict, kinds: dict) -> bool:
    """A condition tree: {"and": [..]}, {"or": [..]}, {"not": c} or an atom. An atom on a missing
    value is false (present / absent excepted), so its negation is true."""
    if "and" in c:
        return all(_cond(row, x, kinds) for x in c["and"])
    if "or" in c:
        return any(_cond(row, x, kinds) for x in c["or"])
    if "not" in c:
        return not _cond(row, c["not"], kinds)
    cmp, v = c["cmp"], row.get(c["field"])
    if cmp in ("in", "contains", "word"):
        if v is None:
            return False
        if cmp == "in":
            return v in c["values"]
        if cmp == "contains":
            return c["value"] in v
        return re.search(rf"(?<!\w){re.escape(c['value'])}(?!\w)", v) is not None
    return _matches(row, c, kinds)


def _aggregate(fn: str, vals: list):
    if not vals:
        return None
    return sum(vals) if fn == "sum" else min(vals) if fn == "min" else max(vals)


def apply_plan(plan: dict, cat: str, a_rows: list[dict], b_rows: list[dict] | None = None) -> tuple[list[str], list[dict]]:
    """(output keys, output records) of a plan; values verbatim (a count is an int)."""
    kinds = _kinds(cat)
    keys = list(plan["keys"])
    rows = [dict(r) for r in a_rows]
    for step in plan["steps"]:
        op = step["op"]
        if op == "filter":
            rows = [r for r in rows if _matches(r, step, kinds)]
        elif op == "sort":
            f = step["field"]
            have = [r for r in rows if r.get(f) is not None]
            have.sort(key=lambda r: _num(r, f, kinds[f]), reverse=step["desc"])   # stable both ways: ties keep order
            rows = have + [r for r in rows if r.get(f) is None]
        elif op == "project":
            keys = list(step["fields"])
        elif op == "deduplicate":
            seen, out = set(), []
            for r in rows:
                k = tuple(r.get(x) for x in keys)
                if k not in seen:
                    seen.add(k)
                    out.append(r)
            rows = out
        elif op == "group_count":
            f = step["field"]
            counts: dict = {}
            for r in rows:
                counts[r.get(f)] = counts.get(r.get(f), 0) + 1
            keys = [f, COUNT]
            rows = [{f: v, COUNT: n} for v, n in counts.items()]
        elif op == "filter_cond":
            rows = [r for r in rows if _cond(r, step["cond"], kinds)]
        elif op == "sort_multi":
            # lexicographic, stable: one stable pass per key from the last; a missing value after
            # the present ones at its level
            for s in reversed(step["by"]):
                f = s["field"]
                have = [r for r in rows if r.get(f) is not None]
                have.sort(key=lambda r, f=f: _num(r, f, kinds[f]), reverse=s["desc"])
                rows = have + [r for r in rows if r.get(f) is None]
        elif op == "group":
            fs, agg = list(step["fields"]), step.get("agg")
            groups: dict = {}
            for r in rows:
                groups.setdefault(tuple(r.get(f) for f in fs), []).append(r)
            out = []
            for k, rs in groups.items():
                o = dict(zip(fs, k))
                if agg:
                    g = agg["field"]
                    o[AGG_KEY[agg["fn"]]] = _aggregate(agg["fn"], [_num(r, g, kinds[g]) for r in rs if r.get(g) is not None])
                else:
                    o[COUNT] = len(rs)
                out.append(o)
            keys = fs + [AGG_KEY[agg["fn"]] if agg else COUNT]
            rows = out
        elif op == "deduplicate_key":
            fs = step["fields"]
            order = range(len(rows)) if step["keep"] == "first" else range(len(rows) - 1, -1, -1)
            seen, kept = set(), set()
            for i in order:
                k = tuple(rows[i].get(f) for f in fs)
                if None in k:
                    kept.add(i)                      # no key value: never a duplicate
                elif k not in seen:
                    seen.add(k)
                    kept.add(i)
            rows = [r for i, r in enumerate(rows) if i in kept]
        elif op == "join_multi":
            ks, fs = list(step["key"]), list(step["fields"])
            out = []
            for r in rows:
                kv = tuple(r.get(k) for k in ks)
                ms = [] if None in kv else [b for b in b_rows or [] if tuple(b.get(k) for k in ks) == kv]
                if not ms and step["how"] == "left":
                    out.append({**r, **{f: None for f in fs}})
                for m in ms:
                    out.append({**r, **{f: m.get(f) for f in fs}})
            keys = keys + fs
            rows = out
        elif op == "join":
            key = keys[0]
            b = {r[key]: r for r in b_rows or []}
            out = []
            for r in rows:
                m = b.get(r[key])
                if m is None and step["how"] == "inner":
                    continue
                out.append({**r, **{f: (m or {}).get(f) for f in step["fields"]}})
            keys = keys + list(step["fields"])
            rows = out
        else:
            raise ValueError(f"unknown step {op!r}")
    return keys, [{k: r.get(k) for k in keys} for r in rows]


def target_fields(cat: str, keys: list[str]) -> dict:
    """Output fields; a field is required by its source, not by its output position: only the
    catalogue's key field (never missing) and the count are required."""
    computed = (COUNT, *AGG_KEY.values())
    spec = fields_spec(cat, [k for k in keys if k not in computed], "none")
    key = REQUIRED_KEY.get(cat)
    out = {}
    for k in keys:
        if k == COUNT:
            out[k] = {"type": "int", "required": True}
        elif k in computed:
            out[k] = {"type": "int", "required": False}     # a group without any value: missing
        else:
            out[k] = {**spec[k], "required": k == key}
    return out


# ----------------------------------------------------------------------------- the Czech command

def _q(v) -> str:
    return f"„{v}“"


def _list(vals) -> str:
    q = [_q(x) for x in vals]
    return ", ".join(q[:-1]) + " nebo " + q[-1]


def _atom(c: dict, lab: dict) -> str:
    f, cmp = "údaj " + lab[c["field"]], c["cmp"]
    if cmp == "eq":
        return f"{f} je {_q(c['value'])}"
    if cmp == "in":
        return f"{f} je jedna z hodnot {_list(c['values'])}"
    if cmp == "contains":
        return f"{f} obsahuje řetězec znaků {_q(c['value'])}"
    if cmp == "word":
        return f"{f} obsahuje slovo {_q(c['value'])}"
    if cmp == "present":
        return f"{f} je uveden"
    if cmp == "absent":
        return f"{f} chybí"
    shown = c["shown"]
    if cmp == "lt":
        return f"{f} je menší než {shown[0]}" if c["kind"] == "int" else f"{f} je dřívější než {shown[0]}"
    if cmp == "gt":
        return f"{f} je větší než {shown[0]}" if c["kind"] == "int" else f"{f} je pozdější než {shown[0]}"
    return f"{f} je od {shown[0]} do {shown[1]} včetně"


def _atoms(c: dict) -> list[dict]:
    for k in ("and", "or"):
        if k in c:
            return [a for x in c[k] for a in _atoms(x)]
    return _atoms(c["not"]) if "not" in c else [c]


def _describe_cond(step: dict, lab: dict, v: int) -> str:
    c, form = step["cond"], step["form"]
    lead = ["Vyber jen záznamy, u nichž", "Ponech pouze záznamy, u nichž"][v]
    if form == "and":
        body = f"{_atom(c['and'][0], lab)} a zároveň {_atom(c['and'][1], lab)}"
    elif form == "or":
        body = f"{_atom(c['or'][0], lab)}, nebo {_atom(c['or'][1], lab)} (stačí splnit jednu z podmínek)"
    elif form == "and_not":
        body = f"{_atom(c['and'][0], lab)}, ale neplatí, že {_atom(c['and'][1]['not'], lab)}"
    elif form == "not":
        body = f"neplatí, že {_atom(c['not'], lab)}"
    else:
        body = _atom(c, lab)
    parts = [f"{lead} {body}."]
    atoms = _atoms(c)
    if any(a["cmp"] in ("contains", "word") for a in atoms):
        parts.append("Velikost písmen se rozlišuje.")
    if any(a["cmp"] == "word" for a in atoms):
        parts.append("Slovo musí stát samostatně, ne jako část jiného slova.")
    if any(a["cmp"] not in ("present", "absent") for a in atoms):
        neg = "; podmínku za „neplatí, že“ tedy splňuje" if form in ("and_not", "not") else ""
        parts.append(f"Záznam, kterému porovnávaný údaj chybí, podmínku s tímto údajem nesplňuje{neg}.")
    return " ".join(parts)


def _direction(s: dict) -> str:
    if s["kind"] == "date":
        return "od nejnovějšího po nejstarší" if s["desc"] else "od nejstaršího po nejnovější"
    return "sestupně (od největšího)" if s["desc"] else "vzestupně (od nejmenšího)"


def _fields(fs: list[str], lab: dict) -> str:
    return " a ".join(lab[f] for f in fs) if len(fs) <= 2 else ", ".join(lab[f] for f in fs)


def _describe_step(step: dict, cat: str, v: int) -> str:
    lab = _labels(cat)
    op = step["op"]
    if op == "filter_cond":
        return _describe_cond(step, lab, v)
    if op == "sort_multi":
        a, b = step["by"]
        return [f"Seřaď záznamy podle údaje {lab[a['field']]} {_direction(a)} a při shodě podle údaje {lab[b['field']]} "
                f"{_direction(b)}. Záznamy, které se shodují v obou údajích, nech v původním pořadí. Záznam bez hodnoty "
                f"některého z údajů zařaď za záznamy, které ji mají (mezi záznamy se stejnou hodnotou předchozího údaje).",
                f"Záznamy uspořádej nejprve podle údaje {lab[a['field']]} {_direction(a)}, při stejné hodnotě podle údaje "
                f"{lab[b['field']]} {_direction(b)}; při shodě obou zachovej původní pořadí. Chybějící hodnota se řadí "
                f"za všechny uvedené hodnoty téhož údaje (u záznamů se stejnou hodnotou předchozího údaje)."][v]
    if op == "group":
        fs, agg = step["fields"], step.get("agg")
        by = f"údaje {lab[fs[0]]}" if len(fs) == 1 else f"dvojice údajů {_fields(fs, lab)}"
        missing = (f"záznamy bez údaje {lab[fs[0]]} tvoří vlastní skupinu s chybějící hodnotou" if len(fs) == 1 else
                   "chybějící hodnota se počítá jako samostatná hodnota (záznamy se stejnými hodnotami včetně "
                   "chybějících tvoří jednu skupinu)")
        if agg is None:
            return [f"Seskup záznamy podle {by} a u každé skupiny uveď {_fields(fs, lab)} a {COUNT} záznamů. "
                    f"Skupiny řaď podle prvního výskytu; {missing}.",
                    f"Spočítej záznamy pro každou kombinaci hodnot údajů {_fields(fs, lab)}: uveď {_fields(fs, lab)} a "
                    f"{COUNT}, skupiny v pořadí prvního výskytu; {missing}."][v]
        g, fn = lab[agg["field"]], agg["fn"]
        what = {"sum": f"součet hodnot údaje {g}", "min": f"nejmenší hodnotu údaje {g}",
                "max": f"největší hodnotu údaje {g}"}[fn]
        return [f"Seskup záznamy podle {by} a u každé skupiny uveď {_fields(fs, lab)} a {what} jako údaj "
                f"{AGG_KEY[fn]} (číslo). Skupiny řaď podle prvního výskytu; {missing}. Chybějící hodnoty údaje {g} "
                f"nezapočítávej; když ve skupině žádná není, uveď u údaje {AGG_KEY[fn]} chybějící hodnotu.",
                f"Pro každou hodnotu {by} (v pořadí prvního výskytu) uveď {_fields(fs, lab)} a údaj {AGG_KEY[fn]}, "
                f"tedy {what}; {missing}. Záznamy bez údaje {g} do výpočtu nezahrnuj, a pokud ve skupině údaj {g} nemá "
                f"žádný záznam, je {AGG_KEY[fn]} chybějící hodnota."][v]
    if op == "deduplicate_key":
        fs, keep = step["fields"], step["keep"]
        by = f"údaje {lab[fs[0]]}" if len(fs) == 1 else f"dvojice údajů {_fields(fs, lab)}"
        occ = "první" if keep == "first" else "poslední"
        none = "tento údaj chybí" if len(fs) == 1 else "některý z těchto údajů chybí"
        return [f"Odstraň duplicity podle {by}: ze záznamů se stejnou hodnotou {by} ponech jen {occ} výskyt, i když "
                f"se v jiných údajích liší. Záznamy, kterým {none}, nejsou duplicitní a ponech je všechny. "
                f"Ponechané záznamy uveď v pořadí vstupu.",
                f"Pokud má více záznamů stejnou hodnotu {by}, ponech z nich pouze {occ} (ostatní údaje nerozhodují). "
                f"Záznam, kterému {none}, ponech vždy. Pořadí ponechaných záznamů je stejné jako ve vstupu."][v]
    if op == "join_multi":
        ks, fs = step["key"], step["fields"]
        by = f"údaje {lab[ks[0]]}" if len(ks) == 1 else f"shodné dvojice údajů {_fields(ks, lab)}"
        rest = (f"Záznam z A bez protějšku v B uveď jednou, s chybějícími hodnotami {_fields(fs, lab)}."
                if step["how"] == "left" else "Záznamy z A bez protějšku v B vynech.")
        return [f"Spoj tabulky A a B podle {by}: pro každý záznam z tabulky A uveď jeden záznam za každý záznam "
                f"tabulky B se stejnou hodnotou (v pořadí tabulky B), s údaji z A a navíc {_fields(fs, lab)} z B. {rest} "
                f"Záznam, kterému údaj klíče chybí, protějšek nemá. Zachovej pořadí tabulky A.",
                f"Propoj tabulku A s tabulkou B podle {by}. Ke každému záznamu z A připoj {_fields(fs, lab)} z každého "
                f"odpovídajícího záznamu B; má-li v B více protějšků, vznikne více záznamů (v pořadí tabulky B). {rest} "
                f"Chybí-li údaj klíče, záznamy si neodpovídají. Pořadí určuje tabulka A."][v]
    if op == "filter":
        f, cmp = lab[step["field"]], step["cmp"]
        if cmp == "eq":
            return [f"Vyber jen záznamy, u nichž je {f} {_q(step['value'])}.",
                    f"Ponech pouze záznamy s hodnotou {_q(step['value'])} v údaji {f}."][v]
        if cmp == "present":
            return [f"Vyber jen záznamy, které mají uvedený údaj {f}.", f"Ponech pouze záznamy, u nichž {f} není prázdný."][v]
        if cmp == "absent":
            return [f"Vyber jen záznamy, u nichž údaj {f} chybí.", f"Ponech pouze záznamy bez uvedeného údaje {f}."][v]
        shown = step["shown"]
        if cmp == "lt":
            cond = f"je {f} menší než {shown[0]}" if step["kind"] == "int" else f"je {f} dřívější než {shown[0]}"
        elif cmp == "gt":
            cond = f"je {f} větší než {shown[0]}" if step["kind"] == "int" else f"je {f} pozdější než {shown[0]}"
        else:
            cond = f"je {f} od {shown[0]} do {shown[1]} včetně"
        return [f"Vyber jen záznamy, u nichž {cond}; záznamy bez tohoto údaje nevyhovují.",
                f"Ponech pouze záznamy, u nichž {cond}. Záznam bez uvedeného údaje {f} vynech."][v]
    if op == "sort":
        f = lab[step["field"]]
        d = "sestupně (od největšího)" if step["desc"] else "vzestupně (od nejmenšího)"
        if step["kind"] == "date":
            d = "od nejnovějšího po nejstarší" if step["desc"] else "od nejstaršího po nejnovější"
        return [f"Seřaď záznamy podle údaje {f} {d}; při shodě zachovej původní pořadí a záznamy bez této hodnoty dej na konec.",
                f"Záznamy uspořádej podle údaje {f} {d}. Záznamy se stejnou hodnotou nech v původním pořadí, záznamy bez hodnoty zařaď na konec."][v]
    if op == "project":
        fs = ", ".join(lab[k] for k in step["fields"])
        if len(step["fields"]) == 1:
            return [f"U každého záznamu ponech jen údaj {fs}.", f"Z každého záznamu uveď pouze údaj {fs}, ostatní vynech."][v]
        return [f"U každého záznamu ponech jen údaje {fs}, v tomto pořadí.",
                f"Z každého záznamu uveď pouze údaje {fs} (v tomto pořadí), ostatní vynech."][v]
    if op == "deduplicate":
        return ["Odstraň duplicitní záznamy, tedy ty, které se shodují ve všech údajích; ponech vždy první výskyt.",
                "Pokud se některý záznam opakuje se stejnými hodnotami všech údajů, uveď ho jen jednou, na místě jeho prvního výskytu."][v]
    if op == "group_count":
        f = lab[step["field"]]
        return [f"Spočítej, kolik záznamů má jednotlivé hodnoty údaje {f}: pro každou hodnotu uveď záznam s údaji {f} a {COUNT}. "
                f"Hodnoty uveď v pořadí, v jakém se poprvé objevují; záznamy bez údaje {f} započítej jako jednu skupinu s chybějící hodnotou.",
                f"Seskup záznamy podle údaje {f} a u každé skupiny uveď {f} a {COUNT} záznamů. Skupiny řaď podle prvního výskytu; "
                f"záznamy, kterým {f} chybí, tvoří vlastní skupinu s chybějící hodnotou."][v]
    if op == "join":
        key = lab[step["key"]]
        fs = ", ".join(lab[k] for k in step["fields"])
        if step["how"] == "left":
            return [f"Spoj tabulky A a B podle údaje {key}: ke každému záznamu z tabulky A doplň údaje {fs} ze záznamu tabulky B se stejnou hodnotou {key}. "
                    f"Když takový záznam v B není, uveď u těchto údajů chybějící hodnotu. Zachovej pořadí tabulky A.",
                    f"Ke všem záznamům tabulky A připoj podle shodného údaje {key} údaje {fs} z tabulky B; záznamy z A, které v B nemají protějšek, "
                    f"ponech s chybějícími hodnotami. Pořadí je stejné jako v tabulce A."][v]
        return [f"Spoj tabulky A a B podle údaje {key} a uveď jen záznamy, které jsou v obou tabulkách: k údajům z A doplň {fs} z B. Zachovej pořadí tabulky A.",
                f"Vypiš jen záznamy s hodnotou {key}, která je v tabulce A i v tabulce B, s údaji z A a navíc {fs} z B, v pořadí tabulky A."][v]
    raise ValueError(f"unknown step {op!r}")


def describe(plan: dict, cat: str) -> str:
    v = plan.get("v", 0)
    parts = [_describe_step(s, cat, v) for s in plan["steps"]]
    if len(parts) == 1:
        return parts[0]
    lead = ["Nejprve", "Potom", "Nakonec"] if len(parts) == 3 else ["Nejprve", "Potom"]
    return " ".join(f"{w}: {p[0].lower()}{p[1:]}" for w, p in zip(lead, parts))


def dumps(plan: dict) -> str:
    return json.dumps(plan, ensure_ascii=False, sort_keys=True)


# ----------------------------------------------------------------------------- sampling a plan

def _filter_step(rng, cat, keys, rows, pool_values, empty: bool) -> dict | None:
    kinds = _kinds(cat)
    cands = []
    for f in keys:
        vals = [r.get(f) for r in rows]
        if kinds[f] in ("int", "date") and sum(v is not None for v in vals) >= 2:
            cands.append((f, "cmp"))
        if kinds[f] == "str" and f != keys[0]:
            if any(v is not None for v in vals):
                cands.append((f, "eq"))
            if any(v is None for v in vals) and any(v is not None for v in vals):
                cands.append((f, rng.choice(["present", "absent"])))
    rng.shuffle(cands)
    for f, how in cands:
        kind = kinds[f]
        if how in ("present", "absent"):
            step = {"op": "filter", "field": f, "cmp": how, "kind": kind}
        elif how == "eq":
            if empty:
                shown = {r.get(f) for r in rows}
                pool = pool_values(f)                # sorted distinct non-null values of the catalogue
                value = None
                for _ in range(20):
                    x = rng.choice(pool) if pool else None
                    if x is not None and x not in shown:
                        value = x
                        break
                if value is None:
                    continue
            else:
                vals = [r.get(f) for r in rows if r.get(f) is not None]
                repeated = sorted({x for x in vals if vals.count(x) > 1})
                value = rng.choice(repeated) if repeated and rng.random() < 0.7 else rng.choice(vals)
            if any(c in value for c in _QUOTES):
                continue
            step = {"op": "filter", "field": f, "cmp": "eq", "value": value, "kind": kind}
        else:
            have = sorted({(_num(r, f, kind), r[f]) for r in rows if r.get(f) is not None})
            if not empty and len(have) < 2:
                continue                             # a nonempty strict comparison needs two distinct values
            cmp = rng.choice(["lt", "gt", "between"] if len(have) >= 3 else ["lt", "gt"])
            if empty:
                if cmp == "between" or len(have) < 1:
                    cmp = "lt"
                (x, s) = have[0] if cmp == "lt" else have[-1]
                step = {"op": "filter", "field": f, "cmp": cmp, "kind": kind, "shown": [s]}
                step["hi" if cmp == "lt" else "lo"] = x
            elif cmp == "between":
                i = rng.randrange(0, len(have) - 1)
                j = rng.randrange(i + 1, len(have))
                if i == 0 and j == len(have) - 1:
                    j -= 1
                if j <= i:
                    continue
                step = {"op": "filter", "field": f, "cmp": "between", "kind": kind, "lo": have[i][0], "hi": have[j][0],
                        "shown": [have[i][1], have[j][1]]}
            else:
                (x, s) = have[rng.randrange(1, len(have))] if cmp == "lt" else have[rng.randrange(0, len(have) - 1)]
                step = {"op": "filter", "field": f, "cmp": cmp, "kind": kind, "shown": [s]}
                step["hi" if cmp == "lt" else "lo"] = x
        n = sum(_matches(r, step, kinds) for r in rows)
        if (n == 0) == empty and n < len(rows):
            return step
    return None


def _sample_atom(rng, cat: str, keys: list[str], rows: list[dict], pool_values, cmp: str,
                 absent: bool = False) -> dict | None:
    """One condition; `absent` draws the values or the text of an in / contains / word atom from
    the catalogue (vocabulary) values not shown, for an empty result."""
    kinds = _kinds(cat)
    if cmp == "num":
        nums = [f for f in keys if kinds[f] in ("int", "date") and sum(r.get(f) is not None for r in rows) >= 2]
        if not nums:
            return None
        f = rng.choice(nums)
        have = sorted({(_num(r, f, kinds[f]), r[f]) for r in rows if r.get(f) is not None})
        cmp = rng.choice(["lt", "gt", "between"] if len(have) >= 3 else ["lt", "gt"])
        if cmp == "between":
            i = rng.randrange(0, len(have) - 1)
            j = rng.randrange(i + 1, len(have))
            return {"field": f, "cmp": cmp, "kind": kinds[f], "lo": have[i][0], "hi": have[j][0],
                    "shown": [have[i][1], have[j][1]]}
        x, shown = have[rng.randrange(len(have))]
        return {"field": f, "cmp": cmp, "kind": kinds[f], "shown": [shown], ("hi" if cmp == "lt" else "lo"): x}
    strs = [f for f in keys if kinds[f] == "str" and any(r.get(f) is not None for r in rows)]
    if cmp in ("eq", "in", "present", "absent"):
        strs = [f for f in strs if f != keys[0]]
    if cmp in ("present", "absent"):
        strs = [f for f in strs if any(r.get(f) is None for r in rows)]
    if not strs:
        return None
    f = rng.choice(strs)
    vals = [r[f] for r in rows if r.get(f) is not None]
    if cmp in ("present", "absent"):
        return {"field": f, "cmp": cmp, "kind": "str"}
    if cmp == "eq":
        value = rng.choice(vals)
        return None if any(c in value for c in _QUOTES) else {"field": f, "cmp": "eq", "value": value, "kind": "str"}
    distinct = sorted(set(vals))
    unseen = [x for x in pool_values(f) if x not in distinct] if absent else []
    if absent and not unseen:
        return None
    if cmp == "in":
        if absent:
            values = rng.sample(unseen, min(len(unseen), rng.randint(2, 3)))
            if len(values) < 2 or any(c in x for x in values for c in _QUOTES):
                return None
            return {"field": f, "cmp": "in", "values": values, "kind": "str"}
        values = rng.sample(distinct, min(len(distinct), rng.randint(1, 3)))
        if rng.random() < 0.35:                      # a value that is not in the records
            pool = [x for x in pool_values(f) if x not in distinct]
            if pool:
                values.append(rng.choice(pool))
        if len(values) < 2 or any(c in x for x in values for c in _QUOTES):
            return None
        rng.shuffle(values)
        return {"field": f, "cmp": "in", "values": values, "kind": "str"}
    toks = [t for t in re.findall(r"\w{3,}", rng.choice(unseen if absent else vals)) if not t.isdigit()]
    if not toks:
        return None
    t = rng.choice(toks)
    if cmp == "contains" and len(t) > 3:
        n = rng.randint(3, min(6, len(t)))
        i = rng.randrange(0, len(t) - n + 1)
        t = t[i:i + n]
    return {"field": f, "cmp": cmp, "value": t, "kind": "str"}


def _cond_step(rng, form: str, cat: str, keys: list[str], rows: list[dict], pool_values, empty: bool) -> dict | None:
    kinds = _kinds(cat)
    atom_kinds = ["eq", "in", "contains", "word", "present", "absent", "num", "num"]
    negatable = ["eq", "in", "contains", "word", "num"]          # not "neplatí, že údaj X chybí"
    count = lambda c: sum(_cond(r, c, kinds) for r in rows)          # noqa: E731
    for _ in range(40):
        if form in ("in", "contains", "word"):
            cond = _sample_atom(rng, cat, keys, rows, pool_values, form, absent=empty and rng.random() < 0.8)
        else:
            a = _sample_atom(rng, cat, keys, rows, pool_values, rng.choice(negatable if form == "not" else atom_kinds))
            if a is None:
                continue
            if form == "not":
                cond = {"not": a}
            else:
                b = _sample_atom(rng, cat, keys, rows, pool_values,
                                 rng.choice(negatable if form == "and_not" else atom_kinds))
                if b is None or b["field"] == a["field"]:
                    continue
                cond = {"and": [a, b]} if form == "and" else {"or": [a, b]} if form == "or" else {"and": [a, {"not": b}]}
        if cond is None:
            continue
        n = count(cond)
        if empty != (n == 0) or n == len(rows):
            continue
        if not empty and form in ("and", "or", "and_not"):
            parts = cond.get("and") or cond.get("or")
            if any(count(x) == n for x in parts):
                continue                             # both conditions must matter
        return {"op": "filter_cond", "form": form, "cond": cond}
    return None


def sample_plan(rng, operation: str, cat: str, keys: list[str], rows: list[dict], pool_values,
                empty: bool) -> dict | None:
    """A plan for an operation other than join (the sampler builds a join's two tables)."""
    kinds = _kinds(cat)
    steps = []
    nums = [f for f in keys if kinds[f] in ("int", "date") and sum(r.get(f) is not None for r in rows) >= 2]
    for name in STEPS[operation]:
        if name == "filter":
            s = _filter_step(rng, cat, keys, rows, pool_values, empty)
        elif name == "filter_cond":
            s = _cond_step(rng, rng.choice(FORMS[operation]), cat, keys, rows, pool_values, empty)
        elif name == "sort_multi":
            ties = [f for f in nums if len({r[f] for r in rows if r.get(f) is not None})
                    < sum(r.get(f) is not None for r in rows)]
            if not ties or len(nums) < 2:
                return None
            a = rng.choice(ties)
            b = rng.choice([f for f in nums if f != a])
            s = {"op": "sort_multi", "by": [{"field": f, "desc": rng.random() < 0.5, "kind": kinds[f]} for f in (a, b)]}
        elif name == "group":
            groupable = [f for f in GROUPABLE[cat] if f in keys]
            if operation == "group_multi":
                if len(groupable) < 2:
                    return None
                s = {"op": "group", "fields": rng.sample(groupable, 2)}
            else:
                aggs = [f for f in keys if f in AGGREGATES and any(r.get(f) is not None for r in rows)]
                if not groupable or not aggs:
                    return None
                g = rng.choice(groupable)
                aggs = [f for f in aggs if f != g]
                if not aggs:
                    return None
                f = rng.choice(aggs)
                s = {"op": "group", "fields": [g], "agg": {"fn": rng.choice(AGGREGATES[f]), "field": f}}
        elif name == "deduplicate_key":
            cands = [f for f in GROUPABLE[cat] + (["kód", "název"] if cat == "knihovna" else []) if f in keys]
            if not cands:
                return None
            rng.shuffle(cands)
            s = {"op": "deduplicate_key", "fields": cands[:1 + int(rng.random() < 0.3)],
                 "keep": rng.choice(["first", "last"])}
        elif name == "sort":
            cands = [f for f in keys if kinds[f] in ("int", "date") and sum(r.get(f) is not None for r in rows) >= 2]
            if not cands:
                return None
            f = rng.choice(cands)
            s = {"op": "sort", "field": f, "desc": rng.random() < 0.5, "kind": kinds[f]}
        elif name == "project":
            if operation == "project_deduplicate":
                cands = [f for f in GROUPABLE[cat] if f in keys]
                rng.shuffle(cands)
                fields = cands[:1 + int(rng.random() < 0.4)]
            else:
                rest = [k for k in keys if k != keys[0]]
                rng.shuffle(rest)
                fields = [keys[0]] + rest[:max(1, len(rest) - 1 - rng.randrange(0, 2))]
                if rng.random() < 0.3:
                    rng.shuffle(fields)
            if not fields or fields == keys:
                return None
            s = {"op": "project", "fields": fields}
        elif name == "deduplicate":
            s = {"op": "deduplicate"}
        elif name == "group_count":
            cands = [f for f in GROUPABLE[cat] if f in keys]
            if not cands:
                return None
            s = {"op": "group_count", "field": rng.choice(cands)}
        else:
            raise ValueError(name)
        if s is None:
            return None
        steps.append(s)
    plan = {"keys": keys, "steps": steps, "v": rng.randrange(2)}
    out_keys, out = apply_plan(plan, cat, rows, None)
    if operation in ("project_deduplicate", "deduplicate", "deduplicate_key", "deduplicate_key_sort") and \
            len(out) == len(rows):
        return None                                   # nothing to deduplicate
    if "sort" in STEPS[operation] and not empty and len(out) < 2:
        return None                                   # nothing to sort
    if operation in ("group_count", "filter_group_count", "group_multi") and not empty and \
            all(r[COUNT] == 1 for r in out):
        return None                                   # every group a single record
    if operation == "group_aggregate":
        sizes = apply_plan({"keys": keys, "steps": [{"op": "group", "fields": steps[0]["fields"]}]}, cat, rows)[1]
        if all(r[COUNT] == 1 for r in sizes):
            return None                               # nothing to aggregate
    return plan


# ----------------------------------------------------------------------------- sampler and generator

class RecordOpsSampler(DetSampler):
    """4-10 catalogue records of one source (two tables for a join) and an operation plan."""
    name = "record_operations"
    version = VERSION
    SUPPORTED = {"operation": tuple(o for o in OPERATIONS if o not in SYNTHETIC_ONLY), "from_format": FROM_FORMATS, "to_format": ("markdown_table", "json"),
                 "result": ("nonempty", "empty")}

    def __init__(self):
        self._cat = CatalogueSampler()            # its per-source index of catalogue rows
        self._values: dict = {}

    def _pool_values(self, ctx, cat: str):
        """f -> the sorted distinct non-null values of field f over the catalogue (built once)."""
        def get(f: str) -> list:
            key = (id(ctx.pool), cat, f)
            if key not in self._values:
                self._values[key] = sorted({r.get(f) for _, r in self._cat._rows(ctx, cat)} - {None})
            return self._values[key]
        return get

    def make(self, ctx, task, spec, doc, stratum):
        cat = doc["source"]
        row = catalogue_row(doc) if cat in CATALOGUES else None
        if row is None:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        op, empty = params["operation"], params["result"] == "empty"
        if empty and op not in FILTERING:
            return None                              # only a filter can select nothing
        if op == "join" and params["from_format"] not in JOIN_FORMATS:
            return None
        rng = random.Random(int(ctx.u(task["id"], doc["id"], "plan") * 2 ** 52))
        index = self._cat._rows(ctx, cat)
        n = rng.randint(4, 10) if op != "join" else rng.randint(3, 7)
        picks = rng.sample(range(len(index)), min(len(index), n + 4))
        others = [index[i] for i in picks if index[i][0]["id"] != doc["id"] and index[i][0]["group_id"] != doc["group_id"]]
        fields = CATALOGUES[cat]
        optional = [f[0] for f in fields[1:]]
        if op == "join":
            if len(others) < n + 2:
                return None
            b_fields = rng.sample(optional, 1 + int(rng.random() < 0.4))
            a_opt = [k for k in optional if k not in b_fields]
            a_keys = [fields[0][0]] + [k for k in a_opt if rng.random() < 0.6] or [fields[0][0]]
            a_items = [(doc, row)] + others[:n - 1]
            # B: some of A's records (not all, in another order) and 1-2 records not in A
            shared = rng.sample(a_items, rng.randint(max(1, len(a_items) // 2), len(a_items) - 1))
            b_items = shared + others[n - 1:n - 1 + rng.randint(1, 2)]
            rng.shuffle(b_items)
            items = a_items + [x for x in b_items if x not in a_items]
            a_idx = list(range(len(a_items)))
            b_idx = [items.index(x) for x in b_items]
            rows = [r for _, r in a_items]
            b_rows = [r for _, r in b_items]
            if len({r[fields[0][0]] for r in rows}) < len(rows) or len({r[fields[0][0]] for r in b_rows}) < len(b_rows):
                return None                          # the key must be unique in both tables
            b_keys = [fields[0][0]] + b_fields
            if any(all(r.get(k) is None for r in b_rows) for k in b_fields):
                return None
            plan = {"keys": [k for k in a_keys if k == a_keys[0] or any(r.get(k) is not None for r in rows)],
                    "steps": [{"op": "join", "key": fields[0][0], "how": rng.choice(["left", "inner"]), "fields": b_fields}],
                    "v": rng.randrange(2), "a": a_idx, "b": b_idx, "b_keys": b_keys}
            if len(plan["keys"]) < 1:
                return None
            out_keys, out = apply_plan(plan, cat, rows, b_rows)
            if not out:
                return None
        else:
            if len(others) < n - 1:
                return None
            items = [(doc, row)] + others[:n - 1]      # sources: the sampled document first
            order = list(range(len(items)))
            rng.shuffle(order)                          # the shown order
            rows = [items[i][1] for i in order]
            keys = [fields[0][0]] + [k for k in optional if any(r.get(k) is not None for r in rows)]
            if len(keys) < 3:
                return None
            plan = sample_plan(rng, op, cat, keys, rows, self._pool_values(ctx, cat), empty)
            if plan is None:
                return None
            plan["a"] = order
            out_keys, out = apply_plan(plan, cat, rows)
            if (not out) != empty:
                return None
        data = render_input(params["from_format"], cat, plan, rows, b_rows if op == "join" else None)
        if not ok_values(params, cat, plan, rows, b_rows if op == "join" else None) or not words_ok([data], spec):
            return None
        sources = [source_ref(d, (0, len(d["text"])), "context", f"catalogue.{i}") for i, (d, _) in enumerate(items)]
        inp = {"data": data, "command": describe(plan, cat), "plan": dumps(plan)}
        derived = [{"field": "data", "kind": "generated", "generator": "record_operations", "generator_version": VERSION,
                    "method": "deterministic", "from": [s["field"] for s in sources], "params": {"catalogue": cat}},
                   {"field": "command", "kind": "given",
                    "rule": "the Czech command derived in code from the plan (czech_gen.det.record_ops.describe)"},
                   {"field": "plan", "kind": "given",
                    "rule": "the operation plan sampled in code (JSON); the command and the target follow from it"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


def render_input(fmt: str, cat: str, plan: dict, rows: list[dict], b_rows: list[dict] | None) -> str:
    if b_rows is None:
        return render_data(fmt, cat, plan["keys"], rows)
    return (f"Tabulka A:\n{render_data(fmt, cat, plan['keys'], rows)}\n\n"
            f"Tabulka B:\n{render_data(fmt, cat, plan['b_keys'], b_rows)}")


def ok_values(params: dict, cat: str, plan: dict, rows: list[dict], b_rows: list[dict] | None) -> bool:
    p = {"from_format": params["from_format"], "to_format": params["to_format"]}
    if params["from_format"] == "bullets" and any(r.get(plan["keys"][0]) is None for r in rows):
        return False                                  # a bullet is headed by the first field's value
    if not unambiguous(p, plan["keys"], rows):
        return False
    return b_rows is None or unambiguous(p, plan["b_keys"], b_rows)


class RecordOpsTarget(LocalGenerator):
    """The records the plan yields from the instance's catalogue records."""
    name = "record_operations"
    version = VERSION
    method = "deterministic"
    route = "catalogue_metadata"

    def _rows(self, instance):
        cat = next(x for x in instance["derived"] if x["field"] == "data")["params"]["catalogue"]
        plan = json.loads(instance["input"]["plan"])
        rows = []
        for s in instance["sources"]:
            r = catalogue_row(self.pool.get(s["doc_id"]))
            if r is None:
                raise Reject(f"document {s['doc_id']} has no catalogue record")
            rows.append(r)
        a = [rows[i] for i in plan["a"]]
        b = [rows[i] for i in plan["b"]] if "b" in plan else None
        return cat, plan, a, b

    def target(self, instance):
        cat, plan, a, b = self._rows(instance)
        keys, recs = apply_plan(plan, cat, a, b)
        return {"fields": target_fields(cat, keys), "records": recs, "value_spans": None}

    def validate(self, rec, target):
        p = []
        cat, plan, a, b = self._rows(rec)
        params = rec["parameters"]
        if render_input(params["from_format"], cat, plan, a, b) != rec["input"]["data"]:
            p.append("the input is not the records rendered in from_format")
        if describe(plan, cat) != rec["input"]["command"]:
            p.append("the command is not the one derived from the plan")
        if [s["op"] for s in plan["steps"]] != STEPS[params["operation"]]:
            p.append("the plan's steps are not the operation's")
        if any(s["op"] == "filter_cond" and s["form"] not in FORMS[params["operation"]] for s in plan["steps"]):
            p.append("the condition form is not one of the operation's")
        if params["result"] == "empty" and params["operation"] not in FILTERING:
            p.append("an empty result without a filter")
        if not ok_values(params, cat, plan, a, b):
            p.append("a value contains a separator of the input or output rendering")
        if (not target["records"]) != (params["result"] == "empty"):
            p.append("the result is empty but result is not empty (or the reverse)")
        if not words(rec["input"]["data"]):
            p.append("empty input")
        return p


SAMPLERS = [RecordOpsSampler()]
GENERATORS = [RecordOpsTarget]
TASKS = {"gen.record_operations": ("record_operations", "record_operations")}
