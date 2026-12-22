"""Structured search requests (#35): constraint specs from document metadata, the search bundle
checks, schemas and the deterministic mapping of a spec to a request. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.search import (SCHEMA_STYLES, SearchBundleTeacher, canonical_request, constraint_spec,
                                  draw_schema, schema_problems, schema_text)
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod
from czech_tasks.checks import check_output

import gen_corpus
from test_rag_query import bundle_answer
from test_teacher_gen import Mock, _text_of, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "search_bundle", "length_words": [50, 150],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.search_request": {"n": 6, "from_task": "ret.query_generate", "sampler": "search_request_from_bundle",
                           "generator": "search_request_from_bundle",
                           "parameters": {"form": {"choice": {"query": 1, "history": 1}}}},
}


@pytest.fixture(autouse=True)
def no_lexicon(monkeypatch):
    """The synthetic pool's lexicon is a few words: the spelling check is tested on its own."""
    monkeypatch.setattr("czech_gen.rag.search.unknown_words", lambda pool, text, sentence_initial=False: [])


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def search_answer(req, wrong_year=False):
    c = req["messages"][1]["content"]
    n = int(re.search(r"Write (\d+) different", c).group(1))
    d = json.loads(bundle_answer(_text_of(req), n))
    block = c.split("with exactly these constraints:")[1].split("Write:")[0]
    years = sorted(set(re.findall(r"\b(1[5-9]\d\d|20\d\d)\b", block)))
    if wrong_year:
        years = ["1555"]
    lim = re.search(r"at most (\d+) results", block)
    cons = (" z let " + " až ".join(years) if years else "") + (f", nejvýše {lim.group(1)} výsledků" if lim else "")
    d["search"] = {"terms": "zastupitelstvo schůze", "request": f"Najdi dokumenty o schůzi zastupitelstva{cons}.",
                   "history": ["Zajímají mě schůze obecního zastupitelstva.", f"Najdi mi k tomu dokumenty{cons}."]}
    return json.dumps(d, ensure_ascii=False)


def test_search_chain_records_are_valid_and_presentable(pool, tmp_path):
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
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == []
    for r in reqs:
        sch = r["strata"]["schema"]
        req = r["target"]["records"][0]
        assert schema_problems(req, sch) == []
        assert r["input"]["schema"] == schema_text(sch)
        assert {s["role"] for s in r["sources"]} == {"context"}
        assert (r["parameters"]["form"] == "history") == ("context" in r["input"])
        for e in range(3):
            ex = presenter.example(r, epoch=e)
            assert ex is not None
            out = ex["messages"][1]["content"]
            assert json.loads(out) == req
            for k in req:
                assert f'"{k}"' in ex["messages"][0]["content"]
        bad = dict(r, target={**r["target"], "records": [{**req, SCHEMA_STYLES[sch["style"]]["limit"]: 7}]})
        assert gen.validate(bad, bad["target"])            # recomputed from the bundle


def test_bundle_must_state_the_years_and_the_limit(pool, tmp_path):
    tasks = {"ret.query_generate": {**TASKS["ret.query_generate"], "n": 4}}
    run = Run(config(tasks, teacher={"profile": "mock", "max_attempts": 2}), pool, CAT)
    out = tmp_path / "run"
    calls = []

    def respond(req, attempt):
        calls.append(req)
        return search_answer(req, wrong_year=attempt == 1)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        recs = list(st.records().values())
    with_years = [r for r in recs if (r["target"]["search"]["spec"]["date"] if r["target"] else None)]
    assert all(r["generation"]["attempts"] == 2 for r in with_years)
    fb = [c["messages"][-1]["content"] for c in calls if "~a2" in c["id"]]
    assert any("not among the constraints" in f for f in fb)


def test_constraint_specs_hold_for_the_document():
    for i in range(200):
        doc = {"year": 1900 + i % 120, "genre": ("news", "periodical", "fiction", "web")[i % 4], "language": "cs"}
        spec = constraint_spec(doc, lambda part, i=i: (hash((i, part)) % 1000) / 1000)
        d = spec["date"]
        if d:
            y, ys = doc["year"], d["years"]
            assert {"range": ys[0] <= y <= ys[-1], "gte": y >= ys[0], "gt": y > ys[0], "lte": y <= ys[0],
                    "lt": y < ys[0], "eq": y == ys[0]}[d["op"]]
        if spec["sort"]:
            assert d


def test_mapping_normalizes_dates_and_bounds():
    spec = {"date": {"op": "range", "years": [1918, 1938]}, "doc_type": "noviny", "language": "cs",
            "sort": "desc", "limit": 10}
    year = {"style": "en", "date_field": "year", "ops": "words", "types": "codes", "lang": "code", "distractors": []}
    r = canonical_request(spec, "elektrifikace železnic", year)
    assert r == {"query": "elektrifikace železnic",
                 "filters": [{"field": "year", "op": "gte", "value": 1918}, {"field": "year", "op": "lte", "value": 1938},
                             {"field": "type", "op": "eq", "value": "newspaper"}, {"field": "lang", "op": "eq", "value": "cs"}],
                 "sort": {"field": "year", "order": "desc"}, "limit": 10}
    date = {"style": "cz", "date_field": "date", "ops": "symbols", "types": "cz", "lang": "name", "distractors": ["pages"]}
    r = canonical_request({**spec, "sort": None, "limit": None}, "x", date)
    assert r["filtry"][:2] == [{"pole": "datum_vydani", "operator": ">=", "hodnota": "1918-01-01"},
                               {"pole": "datum_vydani", "operator": "<=", "hodnota": "1938-12-31"}]
    assert r["filtry"][3]["hodnota"] == "čeština" and r["razeni"] is None and r["limit"] is None
    for op, y, value in (("gt", 1918, "1918-12-31"), ("lt", 1938, "1938-01-01"), ("lte", 1938, "1938-12-31"),
                            ("gte", 1918, "1918-01-01")):
        f = canonical_request({**spec, "date": {"op": op, "years": [y]}}, "x", date)["filtry"][0]
        assert f["hodnota"] == value
    eq = canonical_request({**spec, "date": {"op": "eq", "years": [1925]}}, "x", date)["filtry"][:2]
    assert [f["hodnota"] for f in eq] == ["1925-01-01", "1925-12-31"]
    empty = canonical_request({"date": None, "doc_type": None, "language": None, "sort": None, "limit": None}, "x", year)
    assert empty["filters"] == [] and schema_problems(empty, year) == []


def test_schema_problems_catch_invalid_requests():
    sch = draw_schema(lambda part: 0.1)
    S = SCHEMA_STYLES[sch["style"]]
    spec = {"date": {"op": "gte", "years": [1900]}, "doc_type": "noviny", "language": None, "sort": "asc", "limit": 5}
    ok = canonical_request(spec, "téma", sch)
    assert schema_problems(ok, sch) == []
    f0 = ok[S["filters"]][0]
    for bad, why in (({**ok, S["filters"]: [{**f0, S["field"]: "autor"}]}, "not in the schema"),
                     ({**ok, S["filters"]: [{**f0, S["op"]: "~"}]}, "operator"),
                     ({**ok, S["filters"]: [{**f0, S["value"]: "1900"}]}, "integer"),
                     ({**ok, S["limit"]: 0}, "limit"),
                     ({k: v for k, v in ok.items() if k != S["sort"]}, "keys")):
        assert any(why in p for p in schema_problems(bad, sch)), why
    fields = {k: v for k, v in [(S["query"], {"type": "str", "required": True}), (S["filters"], {"type": "list"}),
                                (S["sort"], {}), (S["limit"], {"type": "int"})]}
    assert check_output("records", "json_object", json.dumps(ok, ensure_ascii=False), fields=fields) == []


def test_search_bundle_rejects_a_reference_to_the_passage(pool):
    gen = SearchBundleTeacher(pool)
    doc = next(d for d in pool.docs() if d.get("year"))
    from czech_gen.schema import make_instance, source_ref
    text = doc["text"][:300]
    inst = make_instance(task_id="ret.query_generate", parameters={"n_queries": 1, "style": "question"},
                         input={"text": text}, sources=[source_ref(doc, (0, 300))], sampler={"name": "t", "version": "1"},
                         seed=0)
    req = {"id": "x", **gen.request(inst)}
    ans = json.loads(search_answer(req))
    ans["search"]["request"] = "Najdi další dokumenty k tomuto článku" + ans["search"]["request"][5:]
    with pytest.raises(Reject, match="refers to the passage"):
        gen.parse(inst, json.dumps(ans, ensure_ascii=False))


def test_search_request_wording_is_checked(pool, monkeypatch):
    gen = SearchBundleTeacher(pool)
    doc = next(d for d in pool.docs() if d.get("year"))
    from czech_gen.schema import make_instance, source_ref
    inst = make_instance(task_id="ret.query_generate", parameters={"n_queries": 1, "style": "question"},
                         input={"text": doc["text"][:300]}, sources=[source_ref(doc, (0, 300))],
                         sampler={"name": "t", "version": "1"}, seed=0)
    ans = json.loads(search_answer({"id": "x", **gen.request(inst)}))
    req = ans["search"]["request"]
    for change, why in (({"terms": "zastupitelstvo hasiči"}, "not in search.request"),
                        ({"request": req.replace("o schůzi zastupitelstva", "o této schůzi")}, "demonstrative")):
        bad = {**ans, "search": {**ans["search"], **change}}
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(bad, ensure_ascii=False))
    monkeypatch.setattr("czech_gen.rag.search.unknown_words",
                        lambda pool, text, sentence_initial=False: ["Zužeř"] if "Zužeř" in text else [])
    bad = {**ans, "search": {**ans["search"], "request": "Zužeř " + req}}
    with pytest.raises(Reject, match="Zužeř is not a Czech word form"):
        gen.parse(inst, json.dumps(bad, ensure_ascii=False))
