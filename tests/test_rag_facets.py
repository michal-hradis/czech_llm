"""Facets of an information need (#35): ret.query_decompose with mode need_facets over query
bundles. Mock teachers only."""

import json

import pytest

from czech_gen.present import Presenter
from czech_gen.rag.facets import FacetsTeacher
from czech_gen.interfaces import Reject
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

from test_rag_query import QueryTeacherMock, pool  # noqa: F401  (fixture)
from test_teacher_gen import Mock, _text_of, config  # noqa: F401

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "query_bundle", "length_words": [50, 150],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.query_decompose": {"n": 6, "from_task": "ret.query_generate", "sampler": "facets_from_bundle",
                            "generator": "facets_teacher", "parameters": {"mode": "need_facets"}},
}


@pytest.fixture(autouse=True)
def no_lexicon(monkeypatch):
    monkeypatch.setattr("czech_gen.rag.facets.unknown_words", lambda pool, text, sentence_initial=False: [])


def answer(facets):
    def send(req, attempt):
        c = req["messages"][1]["content"]
        if "List the facets" in c:
            return json.dumps({"facets": facets}, ensure_ascii=False)
        return QueryTeacherMock()(req, attempt)
    return send


def test_facet_records_are_valid_and_presentable(pool, tmp_path):
    run = Run(config(TASKS), pool, CAT)
    out = tmp_path / "run"
    facets = ["průběh schůze obecního zastupitelstva", "důvod svolání schůze zastupitelstva"]
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=Mock(answer(facets)))
        recs = list(st.records().values())
    fs = [r for r in recs if r["task_id"] == "ret.query_decompose"]
    assert fs and {r["validation"]["status"] for r in fs} == {"accepted"}
    presenter = Presenter(CAT)
    for r in fs:
        assert r["parameters"]["mode"] == "need_facets" and r["target"] == {"items": facets, "ordered": True}
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == []
        for e in range(4):
            ex = presenter.example(r, epoch=e)
            assert ex is not None
            prompt = ex["messages"][0]["content"]
            assert "Rozlož" not in prompt and "samostatné dotazy" not in prompt    # subquery cores


@pytest.mark.parametrize("facets", [
    ["Kdy byl založen pivovar v Plzni?"],                  # a question
    ["kdy založení pivovaru"],                              # a question word
    ["Pivovar v Plzni byl založen roku 1842."],             # a sentence
    ["pivovar"],                                            # one word
    ["rok založení pivovaru", "Rok založení pivovaru"],     # repeated
    [],                                                     # empty
    [f"fakt číslo {i}" for i in range(7)],                  # too many
])
def test_bad_facets_are_rejected(facets):
    t = FacetsTeacher.__new__(FacetsTeacher)
    t.notes, t.pool = [], None
    t.note = t.notes.append
    with pytest.raises(Reject):
        t.parse({"input": {"query": "Kdy byl založen pivovar v Plzni?"}, "strata": {}},
                json.dumps({"facets": facets}, ensure_ascii=False))


def test_good_facets_keep_order():
    t = FacetsTeacher.__new__(FacetsTeacher)
    t.notes, t.pool = [], None
    t.note = t.notes.append
    got = t.parse({"input": {"query": "q"}, "strata": {"input_variant": "query"}},
                  json.dumps({"facets": ["rok založení pivovaru v Plzni", "první sládek plzeňského pivovaru"]},
                             ensure_ascii=False))
    assert got == {"items": ["rok založení pivovaru v Plzni", "první sládek plzeňského pivovaru"], "ordered": True}
    assert any("facets for a simple query" in n for n in t.notes)
