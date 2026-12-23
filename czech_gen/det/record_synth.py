"""Synthetic structured records for gen.record_operations (#75), route `synthetic_records`.

The catalogue records of the `catalogue_metadata` route are distinct, have few numeric fields and
a unique key, so exact duplicates, conflicting values under one key, ties in two numeric fields,
sums and joins on non-unique or two-field keys cannot be trained on them. This route draws a small
table of library holdings (the `knihovna` schema of records.CATALOGUES: kód, název, autor, rok,
pobočka, výtisky, cena, datum) and, for a join, a table of reader ratings (the key fields plus
hodnocení, čtenář), with fictitious titles, authors, branches and readers drawn in code. Missing
values, repeated values, exact duplicates and rows sharing a kód with other values are drawn on
purpose.

The rows are part of the hidden plan (input `plan`, never shown), so the target and validation
recompute everything from the plan; the sampled document is only the instance's anchor (split
component, exclusions, stratum): none of its text or metadata is used.
"""

from __future__ import annotations

import json
import random

from ..interfaces import Reject
from ..schema import make_instance, source_ref
from .common import DetSampler, words_ok
from .record_ops import (FILTERING, FROM_FORMATS, JOIN_FORMATS, OPERATIONS, VERSION, RecordOpsTarget, apply_plan,
                         describe, dumps, ok_values, render_input, sample_plan)
from .records import CATALOGUES, MONTHS

CAT = "knihovna"
TITLES = ("Zahrada za domem", "Cesta k moři", "Stíny nad městem", "Poslední vlak", "Dům u řeky", "Zimní pohádky",
          "Návrat domů", "Tichá voda", "Kniha o houbách", "Ptáci našich lesů", "Malý atlas hvězd", "Vaříme bez masa",
          "Dějiny jednoho mostu", "Město v mlze", "Letní tábor", "Kamarádi z ulice", "Pod starou lípou",
          "Nová kuchařka", "Hory a lidé", "Dopisy z ciziny", "Příběh starého mlýna", "Velká kniha her",
          "Jak roste les", "Noc na hradě", "Modré okno", "Čas jablek", "Písně od potoka", "Sto otázek o vodě",
          "Domácí dílna", "Cestování vlakem")
AUTHORS = ("Jana Horáková", "Petr Malý", "Eva Krásná", "Tomáš Vlček", "Marie Dvořáková", "Lukáš Bednář",
           "Alena Šimková", "Josef Kratochvíl", "Hana Pokorná", "Martin Sýkora", "Kateřina Holubová", "Pavel Říha")
BRANCHES = ("Hlavní", "Na Náměstí", "U Parku", "Nádražní", "Školní")
READERS = ("Karel N.", "Lucie P.", "Ondřej S.", "Tereza M.", "Jiří K.", "Veronika D.", "Adam B.", "Zuzana R.")
VOCAB = {"název": TITLES, "autor": AUTHORS, "pobočka": BRANCHES, "čtenář": READERS}
A_FIELDS = ("autor", "rok", "pobočka", "výtisky", "cena", "datum")
NUMERIC = ("rok", "výtisky", "cena", "datum")


def _date(rng) -> tuple[str, str]:
    y, m, d = rng.randint(2015, 2024), rng.randint(1, 12), rng.randint(1, 28)
    return f"{d}. {MONTHS[m - 1]} {y}", f"{y}-{m:02d}-{d:02d}"


def holding(rng, years: list[int], codes: set) -> dict:
    code = None
    while code is None or code in codes:
        code = f"K-{rng.randint(1000, 9999)}"
    codes.add(code)
    shown, iso = _date(rng)
    return {"kód": code, "název": rng.choice(TITLES), "autor": rng.choice(AUTHORS), "rok": str(rng.choice(years)),
            "pobočka": rng.choice(BRANCHES), "výtisky": str(rng.randint(1, 12)), "cena": str(rng.randrange(90, 900, 10)),
            "datum": shown, "_iso": iso}


def holdings(rng, n: int, null_rate: float = 0.1) -> list[dict]:
    """n holdings with missing values, repeated values (few years, branches and authors), and on
    purpose exact duplicates and a kód repeated with other values."""
    years = rng.sample(range(1965, 2024), rng.randint(3, 6))
    codes: set = set()
    rows = [holding(rng, years, codes) for _ in range(n)]
    for r in rows:
        for f in ("kód", "název", *A_FIELDS):
            if rng.random() < (null_rate / 2 if f in ("kód", "název") else null_rate):
                r[f] = None
                if f == "datum":
                    r.pop("_iso")
    for _ in range(rng.choice([0, 0, 1, 1, 2])):                 # exact duplicates
        r = dict(rng.choice(rows))
        rows.insert(rng.randint(rows.index(next(x for x in rows if x == r)) + 1, len(rows)), r)
    for _ in range(rng.choice([0, 1, 1, 2])):                    # one kód, other values
        coded = [x for x in rows if x["kód"] is not None]
        if not coded:                                            # every kód missing: nothing to repeat
            break
        src = rng.choice(coded)
        r = dict(src)
        for f in rng.sample(["pobočka", "výtisky", "cena", "rok"], 2):
            r[f] = holding(rng, years, set())[f]
        rows.insert(rng.randint(rows.index(src) + 1, len(rows)), r)
    return rows


def _pool_values(f: str) -> list:
    return sorted(VOCAB.get(f, ()))


def _join_tables(rng, n: int):
    """Tables A (holdings) and B (reader ratings) for join_multi: the key is kód or the pair
    název + autor; A or B repeats a key value, some A rows have no rating and one may miss the key."""
    mode = rng.choice(["kód", "pair"])
    ks = ["kód"] if mode == "kód" else ["název", "autor"]
    a = holdings(rng, n, null_rate=0.08)
    a = [r for i, r in enumerate(a) if r not in a[:i]]          # no exact duplicates in A
    fs = rng.sample(["hodnocení", "čtenář"], rng.randint(1, 2))
    others = [f for f in ("název", "autor", "rok", "pobočka", "výtisky", "cena") if f not in ks]
    a_keys = ks + [f for f in others if rng.random() < 0.45][:3]
    if len(a_keys) == len(ks):
        a_keys.append(rng.choice(others))
    if mode == "kód":
        a_keys = ["kód", *[k for k in a_keys if k != "kód"]]
    matchable = [r for r in a if None not in (r.get(k) for k in ks)]
    if len(matchable) < 2:
        return None
    b = []
    for r in rng.sample(matchable, rng.randint(1, len(matchable) - 1)):
        for _ in range(rng.choice([1, 1, 2, 3])):               # a holding rated more than once
            b.append({**{k: r[k] for k in ks}, "hodnocení": str(rng.randint(1, 5)), "čtenář": rng.choice(READERS)})
    for _ in range(rng.randint(1, 2)):                           # ratings of other holdings
        o = holding(rng, [2000], set())
        if mode == "pair" and rng.random() < 0.6:                # the same title by another author
            r = rng.choice(matchable)
            o["název"] = r["název"]
            o["autor"] = rng.choice([x for x in AUTHORS if x != r["autor"]])
        b.append({**{k: o[k] for k in ks}, "hodnocení": str(rng.randint(1, 5)), "čtenář": rng.choice(READERS)})
    rng.shuffle(b)
    b_keys = ks + [f for f in ("hodnocení", "čtenář") if f in fs]
    plan = {"keys": a_keys, "steps": [{"op": "join_multi", "key": ks, "how": rng.choice(["left", "inner"]), "fields": fs}],
            "v": rng.randrange(2), "rows": [{k: r.get(k) for k in a_keys} for r in a],
            "b_rows": [{k: r.get(k) for k in b_keys} for r in b], "b_keys": b_keys}
    akeys = [tuple(r.get(k) for k in ks) for r in plan["rows"]]
    bkeys = [tuple(r.get(k) for k in ks) for r in plan["b_rows"]]
    if len(set(akeys)) == len(akeys) and len(set(bkeys)) == len(bkeys):
        return None                                              # unique keys: the catalogue join covers it
    return plan


class SyntheticRecordOpsSampler(DetSampler):
    """A synthetic holdings table (two tables for join_multi) and an operation plan; the sampled
    document is only the anchor."""
    name = "record_operations_synthetic"
    version = VERSION
    SUPPORTED = {"operation": tuple(o for o in OPERATIONS if o != "join"), "from_format": FROM_FORMATS,
                 "to_format": ("markdown_table", "json"), "result": ("nonempty", "empty")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        op, empty = params["operation"], params["result"] == "empty"
        if (empty and op not in FILTERING) or op == "join":
            return None
        if op == "join_multi" and params["from_format"] not in JOIN_FORMATS:
            return None
        rng = random.Random(int(ctx.u(task["id"], doc["id"], "synthetic") * 2 ** 52))
        if op == "join_multi":
            plan = _join_tables(rng, rng.randint(3, 7))
            if plan is None:
                return None
            rows, b_rows = plan["rows"], plan["b_rows"]
        else:
            rows = holdings(rng, rng.randint(5, 14))
            keys = ["kód", "název"] + [f for f in A_FIELDS if rng.random() < 0.6]
            if sum(f in keys for f in NUMERIC) < 2:
                keys += [f for f in NUMERIC if f not in keys][:2]
            keys = ["kód", "název"] + [f for f in A_FIELDS if f in keys]
            rows = [{**{k: r.get(k) for k in keys}, **({"_iso": r["_iso"]} if "datum" in keys and "_iso" in r else {})}
                    for r in rows]
            plan = sample_plan(rng, op, CAT, keys, rows, _pool_values, empty)
            if plan is None:
                return None
            out = apply_plan(plan, CAT, rows)[1]
            if (not out) != empty:
                return None
            plan["rows"] = rows
            b_rows = None
        data = render_input(params["from_format"], CAT, plan, rows, b_rows)
        if not ok_values(params, CAT, plan, rows, b_rows) or not words_ok([data], spec):
            return None
        sources = [source_ref(doc, (0, len(doc["text"])), "context", "anchor")]
        inp = {"data": data, "command": describe(plan, CAT), "plan": dumps(plan)}
        derived = [{"field": "data", "kind": "generated", "generator": self.name, "generator_version": VERSION,
                    "method": "deterministic", "from": ["anchor"], "background": "synthetic",
                    "params": {"catalogue": CAT},
                    "rule": "synthetic holdings (and ratings) drawn in code (record_synth.py), stored in the plan; "
                            "the anchor document's text and metadata are not used"},
                   {"field": "command", "kind": "given",
                    "rule": "the Czech command derived in code from the plan (czech_gen.det.record_ops.describe)"},
                   {"field": "plan", "kind": "given",
                    "rule": "the operation plan and the synthetic rows drawn in code (JSON); the input, the command "
                            "and the target follow from it"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


class SyntheticRecordOpsTarget(RecordOpsTarget):
    """The records the plan yields from the plan's synthetic rows."""
    name = "record_operations_synthetic"
    route = "synthetic_records"

    def _rows(self, instance):
        plan = json.loads(instance["input"]["plan"])
        if "rows" not in plan:
            raise Reject("the plan has no synthetic rows")
        return CAT, plan, plan["rows"], plan.get("b_rows")

    def validate(self, rec, target):
        p = super().validate(rec, target)
        _, plan, a, b = self._rows(rec)
        known = {k for k, *_ in CATALOGUES[CAT]} | {"_iso"}
        if any(set(r) - known for r in a + (b or [])):
            p.append("a synthetic row has a field outside the knihovna schema")
        for r in a + (b or []):
            for f, vocab in VOCAB.items():
                if r.get(f) is not None and r[f] not in vocab:
                    p.append(f"a synthetic {f} value is not from its vocabulary")
                    break
        return p


SAMPLERS = [SyntheticRecordOpsSampler()]
GENERATORS = [SyntheticRecordOpsTarget]
TASKS: dict = {}            # gen.record_operations' default pair is the catalogue route's (record_ops.py)
