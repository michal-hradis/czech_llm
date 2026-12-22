"""Exact lexical search and delimited spans of ext.lexical_match (#28)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from czech_gen.det import lexical as L
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task
from test_gen_versions import prose_pool  # noqa: F401  (fixture)

TEXT = ("Obec leží u Labe. Obecní škola stojí v obci od roku 1890. Starosta (Jan Novák) řekl: „Obec roste.“\n\n"
        "Zámek u obce je starý. Zamek na vratech je nový [opraven 2001]. Labe tu teče pomalu a obec je klidná.")


def spans(plan, text=TEXT):
    return [text[a:b] for a, b in L.check_plan(text, plan)]


def test_matching_modes():
    assert spans({"op": "occurrences", "term": "Obec", "matching": "exact_word", "occurrence": "all"}) == ["Obec", "Obec"]
    assert spans({"op": "occurrences", "term": "Obec", "matching": "exact_string", "occurrence": "all"}) == \
        ["Obec", "Obec", "Obec"]                                   # also inside "Obecní"
    assert spans({"op": "occurrences", "term": "obec", "matching": "ignore_case", "occurrence": "all"}) == \
        ["Obec", "Obec", "obec"]                                   # not "obci", "obce" or "Obecní"
    assert spans({"op": "occurrences", "term": "zamek", "matching": "ignore_case_diacritics", "occurrence": "all"}) == \
        ["Zámek", "Zamek"]
    assert spans({"op": "occurrences", "term": "zamek", "matching": "ignore_case", "occurrence": "all"}) == ["Zamek"]


def test_occurrence_selection_and_offsets():
    plan = {"op": "occurrences", "term": "Obec", "matching": "exact_word", "occurrence": "last"}
    (a, b), = L.check_plan(TEXT, plan)
    assert TEXT[a:b] == "Obec" and a == TEXT.index("Obec roste")
    assert spans(dict(plan, occurrence="third")) == []             # there are only two


def test_units_boolean_and_proximity():
    ctx = {"op": "context", "term": "Labe", "matching": "exact_word", "unit": "sentence", "occurrence": "all"}
    assert spans(ctx) == ["Obec leží u Labe.", "Labe tu teče pomalu a obec je klidná."]
    assert spans(dict(ctx, occurrence="last")) == ["Labe tu teče pomalu a obec je klidná."]
    assert len(spans(dict(ctx, unit="paragraph"))) == 2
    b = {"op": "boolean", "terms": ["Labe", "obec"], "matching": "exact_word", "unit": "sentence"}
    assert spans(dict(b, condition="and")) == ["Labe tu teče pomalu a obec je klidná."]
    assert spans(dict(b, condition="and_not")) == ["Obec leží u Labe."]
    assert len(spans(dict(b, condition="or"))) == 2
    near = {"op": "proximity", "terms": ["Labe", "pomalu"], "matching": "exact_word"}
    assert spans(dict(near, distance=1)) == []                     # "tu teče": two words between
    assert spans(dict(near, distance=2)) == ["Labe tu teče pomalu a obec je klidná."]
    assert spans({"op": "proximity", "terms": ["Labe", "klidná"], "matching": "exact_word", "distance": 3}) == []


def test_proximity_counts_words_between():
    text = "Ano tu teče řeka. Jinde nic."
    plan = {"op": "proximity", "terms": ["Ano", "řeka"], "matching": "exact_word"}
    assert spans(dict(plan, distance=1), text) == []               # two words between
    assert spans(dict(plan, distance=2), text) == ["Ano tu teče řeka."]


def test_quote_source():
    plan = {"op": "quote_source", "term": "u obce je starý", "matching": "exact_string", "unit": "sentence"}
    assert spans(plan) == ["Zámek u obce je starý."]
    assert spans(dict(plan, unit="paragraph")) == [TEXT.split("\n\n")[1]]
    assert spans(dict(plan, term="u obce je nový")) == []


def test_delimited():
    assert spans({"op": "delimited", "delimiter": "parentheses", "include": False}) == ["Jan Novák"]
    assert spans({"op": "delimited", "delimiter": "brackets", "include": True}) == ["[opraven 2001]"]
    assert spans({"op": "delimited", "delimiter": "quotes", "include": False}) == ["Obec roste."]
    assert spans({"op": "delimited", "delimiter": "guillemets", "include": False}) == []
    for bad in ("a (b (c) d) e", "a (b e", "a b) e", "a ( ) e", "a (b\nc) e"):
        with pytest.raises(ValueError):
            L.delimited_spans(bad, "parentheses", False)


def test_ambiguous_plans_are_refused():
    text = "Jde o to. Jde o to. A dál nic."
    with pytest.raises(ValueError):          # two identical sentences: the answer lines would repeat
        L.check_plan(text, {"op": "context", "term": "Jde", "matching": "exact_word", "unit": "sentence",
                            "occurrence": "all"})


def test_overlapping_occurrences_are_refused():
    text = "Bylo to velmi velmi velmi dobré."
    assert L.has_overlap(text, "velmi velmi", "exact_word")
    assert not L.has_overlap(text, "velmi", "exact_word")
    assert L.has_overlap("Ano ANO ano.", "ano ano", "ignore_case")
    assert L.has_overlap("aaaa", "aa", "exact_string")
    for occ in ("all", "second", "last"):
        with pytest.raises(ValueError):
            L.check_plan(text, {"op": "occurrences", "term": "velmi velmi", "matching": "exact_word",
                                "occurrence": occ})
    with pytest.raises(ValueError):
        L.check_plan(text, {"op": "boolean", "terms": ["velmi velmi", "dobré"], "matching": "exact_word",
                            "unit": "sentence", "condition": "and"})


def test_every_plan_has_czech_wording():
    plans = [
        {"op": "occurrences", "term": "x", "matching": m, "occurrence": o, "v": v}
        for m in L.MATCHINGS for o in L.OCCURRENCES for v in (0, 1)] + [
        {"op": "context", "term": "x", "matching": "exact_word", "unit": u, "occurrence": o, "v": v}
        for u in ("sentence", "paragraph") for o in ("all", "first", "last") for v in (0, 1)] + [
        {"op": "quote_source", "term": "x y", "matching": "exact_string", "unit": u, "v": v}
        for u in ("sentence", "paragraph") for v in (0, 1)] + [
        {"op": "boolean", "terms": ["a", "b"], "matching": m, "unit": "sentence", "condition": c, "v": 0}
        for m in ("exact_word", "ignore_case", "ignore_case_diacritics") for c in L.CONDITIONS] + [
        {"op": "proximity", "terms": ["a", "b"], "matching": "exact_word", "distance": d, "v": v}
        for d in L.DISTANCES for v in (0, 1)] + [
        {"op": "delimited", "delimiter": d, "include": i, "v": 0} for d in L.DELIMITERS for i in (True, False)]
    texts = [L.describe(p) for p in plans]
    assert all(t and "{" not in t for t in texts)
    assert len(set(texts)) == len(texts)
    assert "nejvýše dvě jiná slova" in L.describe({"op": "proximity", "terms": ["a", "b"], "matching": "exact_word",
                                                   "distance": 2, "v": 0})
    quotes = L.describe({"op": "delimited", "delimiter": "quotes", "include": False, "v": 0})
    assert "přímou řeč" in quotes and "mluvčí" not in quotes


def test_lexical_records(prose_pool, tmp_path):  # noqa: F811
    tid = "ext.lexical_match"
    tasks = task(tid, 40, length_words=[40, 300], parameters={
        "operation": {"choice": {op: 1 for op in L.OPERATIONS}},
        "matching": {"choice": {"exact_word": 2, "exact_string": 1, "ignore_case": 1, "ignore_case_diacritics": 1}},
        "occurrence": {"choice": {"all": 2, "first": 1, "last": 1}},
        "unit": {"choice": {"sentence": 2, "paragraph": 1}}, "condition": {"choice": {"and": 1, "or": 1, "and_not": 1}},
        "include_delimiters": {"choice": {False: 1, True: 1}}, "result": {"choice": {"nonempty": 3, "empty": 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert len(acc) >= 12 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    ops = Counter(r["parameters"]["operation"] for r in acc)
    assert len(ops) >= 4, ops
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        plan = json.loads(r["input"]["plan"])
        assert plan["op"] == r["parameters"]["operation"]
        assert (r["parameters"]["result"] == "empty") == (r["target"]["spans"] == [])
        assert set(r["parameters"]) <= L.KEEP[plan["op"]] | {"operation", "result"}
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and r["input"]["command"] in ex["messages"][0]["content"]
        assert r["input"]["plan"] not in ex["messages"][0]["content"]
        if plan["op"] == "occurrences":
            assert ex["meta"]["rendering"] == "inline_tags"
        # the empty-answer clause is offered whatever the answer is, so it does not give it away
        if ex["meta"]["format"]["clause"] is not None and ex["meta"]["rendering"] in ("span_list", "json_records"):
            assert ex["meta"]["format"]["empty"] is not None, ex["meta"]
    # a stored command that is not the plan's is caught, and so is a wrong target
    r = next(r for r in acc if r["target"]["spans"])
    bad = dict(r, input=dict(r["input"], command=r["input"]["command"] + " Navíc."))
    assert run.generators[tid].validate(bad, r["target"])
    assert run.generators[tid].validate(r, dict(r["target"], spans=r["target"]["spans"][1:]))
