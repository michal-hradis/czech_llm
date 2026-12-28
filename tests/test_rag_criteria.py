"""Criterion-specific relevance (#35, #136): ret.relevance_classify with criteria user_defined over
the candidates of a general graded record, and ret.rerank by the criterion. Mock teachers only."""

import json
import re

import pytest

import gen_corpus
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.criteria import criterion_clause
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

from test_rag_query import QueryTeacherMock
from test_teacher_gen import Mock, _text_of, config

CAT = catmod.load()

GENERAL = {
    "ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "query_bundle", "length_words": [40, 150],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.relevance_classify": {"n": 6, "from_task": "ret.query_generate", "sampler": "relevance_candidates",
                               "generator": "relevance_grades", "length_words": [15, 150], "n_candidates": [3, 4],
                               "parameters": {"label_set": "graded"}},
}
CRITERION = {
    "ret.relevance_classify": {"n": 6, "from_task": "ret.relevance_classify", "sampler": "criterion_from_relevance",
                               "generator": "criterion_grades", "parameters": {"label_set": "binary",
                                                                               "criteria": "user_defined"}},
    "ret.rerank": {"n": 6, "from_task": "ret.relevance_classify", "sampler": "rerank_from_relevance",
                   "generator": "rank_from_grades", "criteria": "user_defined",
                   "parameters": {"cutoff": "relevant_only"}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def _has_evidence(text, q):
    m = re.match(r"(?:které uvádějí, )?[Cc]o se stalo, když (.*?)\??$", q)
    return any(s.lower().startswith(m.group(1)) for s in re.split(r"(?<=\.)\s+", text.strip()))


class CriterionTeacher(QueryTeacherMock):
    """Bundles as test_rag_query's; a general grade is relevantní when the passage has the question's
    evidence sentence; a criterion grade likewise for the criterion (`flip`: the opposite)."""

    def __init__(self, flip=False):
        super().__init__()
        self.flip = flip

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Grade how relevant" in c:
            rel = _has_evidence(_text_of(req), re.search(r"QUERY: (.*)", c).group(1))
            return json.dumps({"label": "relevantní" if rel else "nerelevantní", "reason": "x"}, ensure_ascii=False)
        if "UNDER THIS CRITERION" in c:
            assert re.search(r"REQUEST: (.*)", c).group(1) in ("Dějiny obce",) or "Zajímá mě" in c
            crit = re.search(r"CRITERION \(Czech\): pasáže, (.*)", c).group(1)
            rel = _has_evidence(_text_of(req), crit) != self.flip
            return json.dumps({"label": "relevantní" if rel else "nerelevantní", "reason": "x"}, ensure_ascii=False)
        return super().__call__(req, attempt)


def _runs(pool, tmp_path, teacher):
    gen = Run(config(GENERAL), pool, CAT)
    up = tmp_path / "general"
    mock = Mock(teacher)
    with gen.open(up, "s") as st:
        for _ in range(2):
            gen.sample(st)
            gen.teacher_run(st, up / "teacher", send=mock)
    run = Run(config(CRITERION, upstream_runs=["general"]), pool, CAT)
    out = tmp_path / "criterion"
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.generate(st)
            run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    return run, recs


def test_criterion_clause():
    assert criterion_clause("Kdo navrhl budovu Národního muzea?") == "které uvádějí, kdo navrhl budovu Národního muzea"
    assert criterion_clause("Ve kterém roce vyšla Bible kralická?") == "které uvádějí, ve kterém roce vyšla Bible kralická"
    assert criterion_clause("Byl Jiří Strejc členem týmu překladatelů?") == \
        "které uvádějí, zda byl Jiří Strejc členem týmu překladatelů"
    assert criterion_clause("Jiří Strejc Bible kralická rok") is None             # keywords
    assert criterion_clause("Praha a Brno, které je větší?") is None              # unrecognized start
    assert criterion_clause("Kdo? A kdy?") is None


def test_criterion_chain(pool, tmp_path):
    run, recs = _runs(pool, tmp_path, CriterionTeacher())
    crit = [r for r in recs if r["task_id"] == "ret.relevance_classify"]
    assert crit and {r["validation"]["status"] for r in crit} == {"accepted"}, [r["validation"] for r in crit]
    presenter = Presenter(CAT)
    for r in crit:
        assert r["parameters"]["criteria"] == "user_defined" and r["parameters"]["label_set"] == "binary"
        assert r["input"]["criteria"].startswith("které uvádějí, co se stalo")
        assert r["input"]["query"] in ("Dějiny obce",) or r["input"]["query"].startswith("Zajímá mě")
        assert {d["field"] for d in r["derived"]} == {"query", "criteria"}
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        for e in range(4):
            ex = presenter.example(r, epoch=e)
            assert ex is not None
            assert r["input"]["criteria"] in ex["messages"][-2]["content"] or \
                r["input"]["criteria"] in json.dumps(ex["messages"], ensure_ascii=False)
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k
    rr = [r for r in recs if r["task_id"] == "ret.rerank"]
    assert rr and {r["validation"]["status"] for r in rr} == {"accepted"}, [r["validation"] for r in rr]
    for r in rr:
        assert r["parameters"]["criteria"] == "user_defined" and r["input"]["criteria"]
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        ex = presenter.example(r, epoch=0)
        assert ex is not None and r["input"]["criteria"] in json.dumps(ex["messages"], ensure_ascii=False)


def test_criterion_disagreement_is_skipped(pool, tmp_path):
    run, recs = _runs(pool, tmp_path, CriterionTeacher(flip=True))
    crit = [r for r in recs if r["task_id"] == "ret.relevance_classify"]
    assert crit and {r["validation"]["status"] for r in crit} == {"skipped"}
    assert all("disagrees with the question's grade" in " ".join(r["validation"]["problems"]) for r in crit)
