"""Extended structured search requests (#35): author / title / place filters, OR and NOT,
two-period requests, unsupported constraints and JSON Schema / OpenAPI schemas over the search
bundles. Mock teachers only."""

import json

import pytest

from czech_gen.present import Presenter
from czech_gen.rag.search_ext import (AUTHORS, KINDS, PLACES, ext_problems, ext_request, ext_requests, extend_spec,
                                      names, schema_text)
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod
from czech_tasks.render import NotDetermined, render

from test_rag_search import no_lexicon, pool, search_answer  # noqa: F401  (fixtures)
from test_teacher_gen import Mock, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 8, "sampler": "generic_text", "generator": "search_bundle", "length_words": [50, 150],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.search_request": {"n": 8, "from_task": "ret.query_generate", "sampler": "search_request_ext",
                           "generator": "search_request_ext",
                           "parameters": {"form": {"choice": {"query": 1, "history": 1}}}},
}

BASE = {"date": {"op": "range", "years": [1918, 1938]}, "doc_type": "noviny", "language": "cs", "sort": None,
        "limit": None}


def unit(seed):
    import random
    r = random.Random(seed)
    cache = {}
    return lambda part: cache.setdefault(part, r.random())


def schema(fields, style="en", date_field="year", fmt="prose", ops_="words"):
    return {"style": style, "date_field": date_field, "ops": ops_, "types": "codes", "lang": "code",
            "fields": fields, "distractors": [], "format": fmt}


def test_ext_chain_records_are_valid_and_presentable(pool, tmp_path):
    run = Run(config(TASKS), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(lambda r, a: search_answer(r)))
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    reqs = [r for r in recs if r["task_id"] == "ret.search_request"]
    assert reqs and {r["validation"]["status"] for r in recs} == {"accepted"}
    gen = run.generators["ret.search_request"]
    gen.records = {r["record_id"]: r for r in recs}
    presenter = Presenter(CAT)
    for r in reqs:
        assert r["parameters"]["shape"] == "list" and r["target"]["as_list"]
        assert check_record(r, pool, CAT, gen, run.expected_provenance()) == []
        renders = applicable_renderings(r, CAT)
        assert renders.get("json") is None and renders.get("json_object") is not None
        assert check_rendered(r, render_target(r, "json", CAT), "json", CAT) == []
        for e in range(3):
            ex = presenter.example(r, epoch=e)
            assert ex is not None and json.loads(ex["messages"][1]["content"]) == r["target"]["records"]
            prompt = ex["messages"][0]["content"]
            assert r["input"]["schema"] in prompt and r["input"]["query"] in prompt


def test_metadata_filters_map_to_their_fields_in_order():
    x = {**extend_spec(BASE, "elektrifikace železnic", "basic", unit(0)), "author": "Karel Čapek",
         "title": "železnic", "place": "Brno"}
    sch = schema(["date", "doc_type", "language", "author", "title", "place"], date_field="date")
    [req] = ext_requests(x, "elektrifikace železnic", sch)
    assert req["filters"] == [
        {"field": "published", "op": "gte", "value": "1918-01-01"},
        {"field": "published", "op": "lte", "value": "1938-12-31"},
        {"field": "type", "op": "eq", "value": "newspaper"}, {"field": "lang", "op": "eq", "value": "cs"},
        {"field": "author", "op": "eq", "value": "Karel Čapek"},
        {"field": "title", "op": "contains", "value": "železnic"}, {"field": "place", "op": "eq", "value": "Brno"}]
    assert req["unsupported"] == [] and ext_problems([req], sch) == []


def test_boolean_or_not_keep_the_document_matching():
    for seed in range(60):
        x = extend_spec(BASE, "elektrifikace železnic", "boolean", unit(seed))
        if x["doc_type_op"] == "in":
            assert "noviny" in x["doc_types"] and len(set(x["doc_types"])) == 2
        elif x["doc_type_op"] == "neq":
            assert x["doc_type"] != "noviny"
        if x["language_op"] == "neq":
            assert x["language"] != "cs"
        sch = schema(["date", "doc_type", "language"], ops_="symbols")
        [req] = ext_requests(x, "t", sch)
        assert ext_problems([req], sch) == []
    sch = schema(["date", "doc_type", "language"], ops_="symbols")
    x = {**extend_spec(BASE, "t", "basic", unit(0)), "doc_type": None, "doc_type_op": "in",
         "doc_types": ["noviny", "časopis"], "language": "de", "language_op": "neq"}
    [req] = ext_requests(x, "t", sch)
    assert {"field": "type", "op": "in", "value": ["newspaper", "magazine"]} in req["filters"]
    assert {"field": "lang", "op": "!=", "value": "de"} in req["filters"]


def test_two_periods_are_two_requests_with_the_shared_constraints():
    for seed in range(40):
        x = extend_spec(BASE, "t", "multi", unit(seed))
        if x is None:
            continue
        (a, b), (c, d) = x["periods"]
        assert a < b < c < d <= 2026 and x["date"] is None and x["sort"] is None
        sch = schema(["date", "doc_type", "language"])
        reqs = ext_requests(x, "t", sch)
        assert len(reqs) == 2 and [r["filters"][:2] for r in reqs] == [
            [{"field": "year", "op": "gte", "value": p[0]}, {"field": "year", "op": "lte", "value": p[1]}]
            for p in x["periods"]]
        text, _ = ext_request(x, "t", unit(seed))
        assert all(str(y) in text for p in x["periods"] for y in p)


def test_unsupported_constraints_are_listed_not_mapped():
    x = {**extend_spec(BASE, "t", "basic", unit(0)), "unsupported": ["language"]}
    sch = schema(["date", "doc_type"])
    [req] = ext_requests(x, "t", sch)
    assert req["unsupported"] == [KINDS["language"]]
    assert all(f["field"] != "lang" for f in req["filters"])
    for seed in range(40):
        x = extend_spec({**BASE, "doc_type": None, "language": None}, "t", "unsupported", unit(seed))
        assert x["unsupported"] and (x["author"] in AUTHORS or x["place"] in PLACES)
    old = {**BASE, "date": {"op": "lte", "years": [1700]}}
    for seed in range(40):
        x = extend_spec(old, "t", "metadata", unit(seed))
        assert x["author"] in (None, "Jan Amos Komenský")


def test_schema_formats_describe_the_same_keys():
    for fmt in ("prose", "json_schema", "openapi"):
        sch = schema(["date", "doc_type", "author"], style="cz", fmt=fmt)
        text = schema_text(sch)
        N = names(sch)
        for k in (N["query"], N["filters"], N["sort"], N["limit"], N["unsupported"], N["fields"]["author"]):
            assert k in text, (fmt, k)
        assert "misto_vydani" not in text          # an unused field is not offered


def test_json_object_cannot_render_a_list_target():
    t = {"fields": {"q": {}}, "records": [{"q": "a"}], "value_spans": None, "as_list": True}
    with pytest.raises(NotDetermined):
        render("records", "json_object", t, None)
    assert json.loads(render("records", "json", t, None)) == [{"q": "a"}]


def _ext_draws(pool, tmp_path, params):
    tasks = {**TASKS, "ret.search_request": {**TASKS["ret.search_request"], "parameters": params}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(lambda r, a: search_answer(r)))
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    reqs = [r for r in recs if r["task_id"] == "ret.search_request"]
    assert reqs and {r["validation"]["status"] for r in reqs} == {"accepted"}
    return reqs


def test_fixed_scalar_variant_form_and_schema_format_are_respected(pool, tmp_path):
    reqs = _ext_draws(pool, tmp_path, {"form": "history", "variant": "multi", "schema_format": "openapi"})
    for r in reqs:
        assert r["parameters"]["variant"] == "multi" and r["parameters"]["form"] == "history"
        assert r["parameters"]["schema_format"] == "openapi" and r["strata"]["schema"]["format"] == "openapi"
        assert "context" in r["input"] and len(r["target"]["records"]) == 2


def test_weighted_choices_only_draw_configured_values(pool, tmp_path):
    reqs = _ext_draws(pool, tmp_path, {"form": {"choice": {"query": 1}},
                                       "variant": {"choice": {"boolean": 1, "unsupported": 1}},
                                       "schema_format": {"choice": {"json_schema": 1, "prose": 1}}})
    assert {r["parameters"]["form"] for r in reqs} == {"query"}
    assert {r["parameters"]["variant"] for r in reqs} <= {"boolean", "unsupported"}
    assert {r["parameters"]["schema_format"] for r in reqs} <= {"json_schema", "prose"}


@pytest.mark.parametrize("params,msg", [({"variant": "basic"}, "not supported by the search_request_ext sampler"),
                                        ({"schema_format": {"choice": {"yaml": 1}}}, "not allowed")])
def test_unsupported_configured_values_are_rejected(pool, tmp_path, params, msg):
    """basic is a catalogue value the template route produces, not this sampler; yaml is no
    catalogue value at all (caught by the configuration check)."""
    with pytest.raises(ValueError, match=msg):
        _ext_draws(pool, tmp_path, params)
