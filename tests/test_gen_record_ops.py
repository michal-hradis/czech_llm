"""Structured record operations over catalogue records (#28): gen.record_operations."""

from __future__ import annotations

import json

import pytest

from czech_gen.det import record_ops as R
from czech_gen.det import record_synth as S
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401
from test_gen_records import _psp, _semant, _ws

TID = "gen.record_operations"
ROWS = [{"název": "A", "autor": "X", "rok": "1900", "žánr": "beletrie"},
        {"název": "B", "autor": None, "rok": "1880", "žánr": "beletrie"},
        {"název": "C", "autor": "Y", "rok": None, "žánr": "naučná literatura"},
        {"název": "D", "autor": "X", "rok": "1900", "žánr": None},
        {"název": "E", "autor": "Y", "rok": "1850", "žánr": "beletrie"}]
KEYS = ["název", "autor", "rok", "žánr"]


def ops(*steps):
    return R.apply_plan({"keys": KEYS, "steps": list(steps)}, "wikisource", ROWS)


def names(out):
    return [r["název"] for r in out[1]]


def test_filters():
    assert names(ops({"op": "filter", "field": "autor", "cmp": "eq", "value": "X"})) == ["A", "D"]
    assert names(ops({"op": "filter", "field": "autor", "cmp": "absent"})) == ["B"]
    assert names(ops({"op": "filter", "field": "autor", "cmp": "present"})) == ["A", "C", "D", "E"]
    # records without the compared value never match
    assert names(ops({"op": "filter", "field": "rok", "cmp": "lt", "hi": 1900})) == ["B", "E"]
    assert names(ops({"op": "filter", "field": "rok", "cmp": "gt", "lo": 1850})) == ["A", "B", "D"]
    assert names(ops({"op": "filter", "field": "rok", "cmp": "between", "lo": 1850, "hi": 1880})) == ["B", "E"]


def test_sort_is_stable_with_missing_values_last():
    assert names(ops({"op": "sort", "field": "rok", "desc": False})) == ["E", "B", "A", "D", "C"]
    assert names(ops({"op": "sort", "field": "rok", "desc": True})) == ["A", "D", "B", "E", "C"]   # A before D (tie)


def test_project_deduplicate_group_join():
    keys, out = ops({"op": "project", "fields": ["žánr", "autor"]}, {"op": "deduplicate"})
    assert keys == ["žánr", "autor"]
    assert out == [{"žánr": "beletrie", "autor": "X"}, {"žánr": "beletrie", "autor": None},
                   {"žánr": "naučná literatura", "autor": "Y"}, {"žánr": None, "autor": "X"},
                   {"žánr": "beletrie", "autor": "Y"}]
    keys, out = ops({"op": "project", "fields": ["autor"]}, {"op": "deduplicate"})
    assert out == [{"autor": "X"}, {"autor": None}, {"autor": "Y"}]
    keys, out = ops({"op": "group_count", "field": "žánr"})
    assert keys == ["žánr", "počet"]
    assert out == [{"žánr": "beletrie", "počet": 3}, {"žánr": "naučná literatura", "počet": 1}, {"žánr": None, "počet": 1}]
    b = [{"název": "C", "překladatel": "T"}, {"název": "A", "překladatel": None}, {"název": "Z", "překladatel": "U"}]
    plan = {"keys": ["název", "autor"], "steps": [{"op": "join", "key": "název", "how": "left", "fields": ["překladatel"]}]}
    keys, out = R.apply_plan(plan, "wikisource", ROWS[:3], b)
    assert keys == ["název", "autor", "překladatel"]
    assert out == [{"název": "A", "autor": "X", "překladatel": None}, {"název": "B", "autor": None, "překladatel": None},
                   {"název": "C", "autor": "Y", "překladatel": "T"}]
    plan["steps"][0]["how"] = "inner"
    assert [r["název"] for r in R.apply_plan(plan, "wikisource", ROWS[:3], b)[1]] == ["A", "C"]


def test_command_wording():
    one = R.describe({"keys": KEYS, "steps": [{"op": "project", "fields": ["autor"]}]}, "wikisource")
    assert "údaj autor" in one and "pořadí" not in one
    two = R.describe({"keys": KEYS, "steps": [{"op": "filter", "field": "rok", "cmp": "gt", "lo": 1850, "kind": "int",
                                                "shown": ["1850"]}, {"op": "sort", "field": "rok", "desc": True,
                                                                     "kind": "int"}]}, "wikisource")
    assert two.startswith("Nejprve: vyber jen záznamy, u nichž je rok větší než 1850") and "Potom: seřaď" in two
    assert "nevyhovují" in two and "na konec" in two


@pytest.fixture
def cat_pool():
    docs = [_ws(i) for i in range(40)] + [_semant(i) for i in range(30)] + [_psp(i) for i in range(20)]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


@pytest.mark.parametrize("op", [o for o in R.OPERATIONS if o not in R.SYNTHETIC_ONLY])
def test_every_operation_is_valid_and_presented(cat_pool, tmp_path, op):
    tasks = task(TID, 6, route="catalogue_metadata", length_words=[10, 400],
                 parameters={"operation": op, "from_format": "json" if op == "join" else
                             {"choice": {f: 1 for f in R.FROM_FORMATS}},
                             "to_format": {"choice": {"json": 1, "markdown_table": 1}}, "result": "nonempty"})
    run, sample, gen, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, cat_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        assert r["target"]["records"]
        plan = json.loads(r["input"]["plan"])
        assert [s["op"] for s in plan["steps"]] == R.STEPS[op]
        assert r["sources"][0]["role"] == "context"
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None
        user, answer = ex["messages"][0]["content"], ex["messages"][-1]["content"]
        assert r["input"]["command"] in user and r["input"]["data"] in user and r["input"]["plan"] not in user
        if r["parameters"]["to_format"] == "json":
            assert json.loads(answer) == r["target"]["records"]
        if op == "join":
            assert "Tabulka A:" in r["input"]["data"] and "Tabulka B:" in r["input"]["data"]


def test_empty_results(cat_pool, tmp_path):
    tasks = task(TID, 6, route="catalogue_metadata", length_words=[10, 400],
                 parameters={"operation": {"choice": {"filter": 1, "filter_sort": 1}}, "from_format": "markdown_table",
                             "to_format": "markdown_table", "result": "empty"})
    run, sample, gen, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert r["target"]["records"] == []
        assert pres.example(r, seed=0, epoch=0)["messages"][-1]["content"] == "Žádné"


def test_validation_catches_a_changed_command_or_plan(cat_pool, tmp_path):
    tasks = task(TID, 3, route="catalogue_metadata", length_words=[10, 400],
                 parameters={"operation": "filter_sort", "from_format": "json", "to_format": "json", "result": "nonempty"})
    run, _, _, recs = run_tasks(cat_pool, tmp_path, tasks)
    r = accepted(recs, TID)[0]
    gen = run.generators[TID]
    assert gen.validate(r, r["target"]) == []
    bad = {**r, "input": {**r["input"], "command": r["input"]["command"].replace("Nejprve", "Hned", 1)}}
    assert "the command is not the one derived from the plan" in gen.validate(bad, r["target"])
    plan = json.loads(r["input"]["plan"])
    plan["steps"][1]["desc"] = not plan["steps"][1]["desc"]
    bad = {**r, "input": {**r["input"], "plan": R.dumps(plan)}}
    problems = gen.validate(bad, r["target"])
    assert "the command is not the one derived from the plan" in problems


def test_numeric_filter_with_identical_values_is_skipped_not_crashing():
    import random
    rows = [{"název": n, "autor": None, "rok": "1900", "žánr": None} for n in "ABCD"]
    for seed in range(200):
        s = R._filter_step(random.Random(seed), "wikisource", KEYS, rows, lambda f: [], empty=False)
        assert s is None or s["cmp"] not in ("lt", "gt", "between")


def test_nullable_fields_keep_their_source_nullability():
    f = R.target_fields("wikisource", ["autor", R.COUNT])
    assert f["autor"]["required"] is False and f[R.COUNT]["required"] is True
    f = R.target_fields("wikisource", ["žánr", "název"])
    assert f["žánr"]["required"] is False and f["název"]["required"] is True


@pytest.mark.parametrize("to_format", ["json", "markdown_table"])
def test_null_in_the_first_output_column_is_presented(cat_pool, tmp_path, to_format):
    tasks = task(TID, 3, route="catalogue_metadata", length_words=[10, 400],
                 parameters={"operation": "filter", "from_format": "json", "to_format": to_format, "result": "nonempty"})
    run, _, _, recs = run_tasks(cat_pool, tmp_path, tasks)
    r = accepted(recs, TID)[0]
    keys = ["autor", R.COUNT]
    r = {**r, "target": {"fields": R.target_fields("wikisource", keys), "value_spans": None,
                         "records": [{"autor": None, R.COUNT: 2}, {"autor": "X", R.COUNT: 1}]}}
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    ex = pres.example(r, seed=0, epoch=0)
    assert ex is not None
    if to_format == "json":
        assert json.loads(ex["messages"][-1]["content"])[0] == {"autor": None, R.COUNT: 2}


def test_empty_clause_does_not_reveal_the_result(cat_pool, tmp_path):
    spec = load_spec()
    pres = Presenter(CAT, spec, {"default_share": 0.4})
    seen = {}
    for result in ("empty", "nonempty"):
        tasks = task(TID, 6, route="catalogue_metadata", length_words=[10, 400],
                     parameters={"operation": "filter", "from_format": "markdown_table", "to_format": "json",
                                 "result": result})
        _, _, _, recs = run_tasks(cat_pool, tmp_path / result, tasks)
        acc = accepted(recs, TID)
        assert acc
        seen[result] = [pres.example(r, seed=s, epoch=0)["meta"] for r in acc for s in range(4)]
    clause = {res: {m.get("format", {}).get("empty") is not None for m in metas} for res, metas in seen.items()}
    assert clause["empty"] == clause["nonempty"] == {True}


# ----------------------------------------------------------------------------- #75 extensions

def cond(c):
    return names(ops({"op": "filter_cond", "form": "x", "cond": c}))


def test_membership_text_and_boolean_conditions_with_missing_values():
    assert cond({"field": "autor", "cmp": "in", "values": ["X", "Z"]}) == ["A", "D"]
    assert cond({"field": "žánr", "cmp": "contains", "value": "letr"}) == ["A", "B", "E"]
    assert cond({"field": "žánr", "cmp": "contains", "value": "Letr"}) == []           # case-sensitive
    assert cond({"field": "žánr", "cmp": "word", "value": "naučná"}) == ["C"]
    assert cond({"field": "žánr", "cmp": "word", "value": "nauč"}) == []               # not a part of a word
    a = {"field": "autor", "cmp": "eq", "value": "Y"}
    b = {"field": "rok", "cmp": "gt", "lo": 1860}
    assert cond({"and": [a, b]}) == []
    assert cond({"or": [a, b]}) == ["A", "B", "C", "D", "E"]
    # a condition on a missing value is false, so its negation is true (B has no author)
    assert cond({"not": a}) == ["A", "B", "D"]
    assert cond({"and": [{"field": "žánr", "cmp": "eq", "value": "beletrie"}, {"not": a}]}) == ["A", "B"]


def test_two_key_sort_is_lexicographic_stable_with_missing_values_after_present_ones():
    rows = [{"kód": "1", "rok": "2000", "výtisky": "3"}, {"kód": "2", "rok": None, "výtisky": "1"},
            {"kód": "3", "rok": "2000", "výtisky": None}, {"kód": "4", "rok": "1990", "výtisky": "5"},
            {"kód": "5", "rok": "2000", "výtisky": "3"}, {"kód": "6", "rok": None, "výtisky": None},
            {"kód": "7", "rok": "2000", "výtisky": "1"}]
    plan = {"keys": ["kód", "rok", "výtisky"], "steps": [{"op": "sort_multi", "by": [
        {"field": "rok", "desc": True, "kind": "int"}, {"field": "výtisky", "desc": False, "kind": "int"}]}]}
    out = R.apply_plan(plan, "knihovna", rows)[1]
    assert [r["kód"] for r in out] == ["7", "1", "5", "3", "4", "2", "6"]


def test_groups_by_two_fields_and_aggregates():
    keys, out = ops({"op": "group", "fields": ["autor", "rok"]})
    assert keys == ["autor", "rok", R.COUNT]
    assert out[0] == {"autor": "X", "rok": "1900", R.COUNT: 2}
    rows = [{"kód": "1", "pobočka": "P", "cena": "100"}, {"kód": "2", "pobočka": "Q", "cena": None},
            {"kód": "3", "pobočka": "P", "cena": "250"}, {"kód": "4", "pobočka": None, "cena": "10"}]
    plan = {"keys": ["kód", "pobočka", "cena"], "steps": [{"op": "group", "fields": ["pobočka"],
                                                           "agg": {"fn": "sum", "field": "cena"}}]}
    keys, out = R.apply_plan(plan, "knihovna", rows)
    assert keys == ["pobočka", "součet"]
    assert out == [{"pobočka": "P", "součet": 350}, {"pobočka": "Q", "součet": None}, {"pobočka": None, "součet": 10}]
    plan["steps"][0]["agg"]["fn"] = "max"
    assert R.apply_plan(plan, "knihovna", rows)[1][0] == {"pobočka": "P", "maximum": 250}
    f = R.target_fields("knihovna", keys)
    assert f["součet"] == {"type": "int", "required": False} and f["pobočka"]["required"] is False


def test_keyed_deduplication_keeps_first_or_last_and_records_without_a_key():
    rows = [{"kód": "K1", "cena": "1"}, {"kód": None, "cena": "2"}, {"kód": "K1", "cena": "3"},
            {"kód": None, "cena": "4"}, {"kód": "K2", "cena": "5"}, {"kód": "K1", "cena": "6"}]
    plan = {"keys": ["kód", "cena"], "steps": [{"op": "deduplicate_key", "fields": ["kód"], "keep": "first"}]}
    assert [r["cena"] for r in R.apply_plan(plan, "knihovna", rows)[1]] == ["1", "2", "4", "5"]
    plan["steps"][0]["keep"] = "last"
    assert [r["cena"] for r in R.apply_plan(plan, "knihovna", rows)[1]] == ["2", "4", "5", "6"]


def test_join_on_non_unique_and_two_field_keys():
    a = [{"kód": "K1", "název": "T", "autor": "X"}, {"kód": "K2", "název": "T", "autor": "Y"},
         {"kód": None, "název": "U", "autor": "X"}, {"kód": "K1", "název": "T", "autor": "X"}]
    b = [{"kód": "K1", "název": "T", "autor": "X", "hodnocení": "5"}, {"kód": "K3", "název": "T", "autor": "Z", "hodnocení": "1"},
         {"kód": "K1", "název": "T", "autor": "X", "hodnocení": "2"}]
    plan = {"keys": ["kód", "název"], "steps": [{"op": "join_multi", "key": ["kód"], "how": "left", "fields": ["hodnocení"]}]}
    keys, out = R.apply_plan(plan, "knihovna", a, b)
    assert keys == ["kód", "název", "hodnocení"]
    assert [(r["kód"], r["hodnocení"]) for r in out] == [("K1", "5"), ("K1", "2"), ("K2", None), (None, None),
                                                          ("K1", "5"), ("K1", "2")]
    plan["steps"][0]["how"] = "inner"
    assert len(R.apply_plan(plan, "knihovna", a, b)[1]) == 4
    plan = {"keys": ["název", "autor"], "steps": [{"op": "join_multi", "key": ["název", "autor"], "how": "inner",
                                                   "fields": ["hodnocení"]}]}
    out = R.apply_plan(plan, "knihovna", a, b)[1]
    assert [(r["autor"], r["hodnocení"]) for r in out] == [("X", "5"), ("X", "2"), ("X", "5"), ("X", "2")]


def test_new_command_wording_states_the_policies():
    c = {"op": "filter_cond", "form": "and_not", "cond": {"and": [
        {"field": "název", "cmp": "word", "value": "Máj", "kind": "str"},
        {"not": {"field": "autor", "cmp": "eq", "value": "X", "kind": "str"}}]}}
    text = R.describe({"keys": KEYS, "steps": [c]}, "wikisource")
    assert "ale neplatí, že údaj autor je „X“" in text and "Velikost písmen se rozlišuje." in text
    assert "samostatně" in text and "tedy splňuje" in text
    j = R.describe({"keys": ["kód"], "steps": [{"op": "join_multi", "key": ["název", "autor"], "how": "left",
                                                 "fields": ["hodnocení"]}]}, "knihovna")
    assert "dvojice údajů název a autor" in j and "chybějícími hodnotami hodnocení" in j


SYN_OPS = S.SyntheticRecordOpsSampler.SUPPORTED["operation"]


@pytest.mark.parametrize("op", SYN_OPS)
def test_synthetic_route_every_operation(cat_pool, tmp_path, op):
    tasks = {TID: {"n": 5, "sampler": "record_operations_synthetic", "generator": "record_operations_synthetic",
                   "route": "synthetic_records", "length_words": [10, 400],
                   "parameters": {"operation": op, "from_format": "json" if op == "join_multi" else
                                  {"choice": {f: 1 for f in R.FROM_FORMATS}},
                                  "to_format": {"choice": {"json": 1, "markdown_table": 1}}, "result": "nonempty"}}}
    run, sample, gen, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, cat_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        assert r["sources"][0]["field"] == "anchor"
        plan = json.loads(r["input"]["plan"])
        assert [s["op"] for s in plan["steps"]] == R.STEPS[op] and plan["rows"]
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None
        if r["parameters"]["to_format"] == "json":
            assert json.loads(ex["messages"][-1]["content"]) == r["target"]["records"]


def test_synthetic_validation_catches_edited_rows(cat_pool, tmp_path):
    tasks = {TID: {"n": 3, "sampler": "record_operations_synthetic", "generator": "record_operations_synthetic",
                   "route": "synthetic_records", "length_words": [10, 400],
                   "parameters": {"operation": "deduplicate_key", "from_format": "json", "to_format": "json",
                                  "result": "nonempty"}}}
    run, _, _, recs = run_tasks(cat_pool, tmp_path, tasks)
    r = accepted(recs, TID)[0]
    gen = run.generators[TID]
    plan = json.loads(r["input"]["plan"])
    plan["rows"][0]["název"] = "Neznámá kniha"
    problems = gen.validate({**r, "input": {**r["input"], "plan": R.dumps(plan)}}, r["target"])
    assert "the input is not the records rendered in from_format" in problems
    assert any("vocabulary" in p for p in problems)


def test_empty_results_of_new_filters(cat_pool, tmp_path):
    tasks = {TID: {"n": 6, "sampler": "record_operations_synthetic", "generator": "record_operations_synthetic",
                   "route": "synthetic_records", "length_words": [10, 400],
                   "parameters": {"operation": {"choice": {"filter_in": 1, "filter_bool": 1, "filter_text": 1}},
                                  "from_format": "json", "to_format": "json", "result": "empty"}}}
    _, sample, gen, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    assert all(r["target"]["records"] == [] for r in acc)


def test_synthetic_only_operations_are_refused_on_catalogue_records(cat_pool, tmp_path):
    tasks = task(TID, 2, route="catalogue_metadata", length_words=[10, 400], parameters={"operation": "join_multi"})
    with pytest.raises(Exception):
        run_tasks(cat_pool, tmp_path, tasks)


def test_holdings_survive_every_code_missing():
    import random
    for seed in range(30):
        rows = S.holdings(random.Random(seed), 6, null_rate=2.0)   # kód is always null
        assert rows and all(r["kód"] is None for r in rows)
