"""Structured record operations over catalogue records (#28): gen.record_operations."""

from __future__ import annotations

import json

import pytest

from czech_gen.det import record_ops as R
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


@pytest.mark.parametrize("op", R.OPERATIONS)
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
