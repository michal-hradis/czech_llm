"""Tasks over retrieved passages (#35): grounded answers, multi-passage questions and the
evidence-sufficiency decision; their constructions, checks and presentation. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.evidence import (FEEDBACK_ANSWERABLE, FEEDBACK_MISSING, GroundedAnswerTeacher,
                                    split_by_evidence)
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_rag_query import QueryTeacherMock
from test_teacher_gen import Mock, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 8, "sampler": "generic_text", "generator": "query_bundle", "length_words": [40, 200],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.grounded_answer": {"n": 8, "from_task": "ret.query_generate", "sampler": "grounded_from_bundle",
                            "generator": "grounded_answer_teacher", "length_words": [20, 200],
                            "parameters": {"n_passages": {"choice": {2: 1, 3: 1}},
                                           "answer_type": {"choice": {"span": 1, "short_free": 1}}},
                            "unanswerable_share": 0.3},
    "sem.multi_passage_qa": {"n": 8, "from_task": "ret.query_generate", "sampler": "multi_passage_from_bundle",
                             "generator": "grounded_answer_teacher", "length_words": [40, 200],
                             "parameters": {"n_passages": 3, "reasoning": "aggregation"}, "insufficient_share": 0.4, "min_part_words": 3},
    "ret.evidence_sufficiency": {"n": 8, "from_task": "ret.grounded_answer", "sampler": "sufficiency_from_grounded",
                                 "generator": "sufficiency_from_grounded", "clarify_share": 0.5},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def _passages(prompt):
    body = prompt.split("PASSAGES:\n", 1)[1].rsplit("\n\nJSON:", 1)[0]
    return [(int(m.group(1)), m.group(2)) for m in re.finditer(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", body, re.S)]


class EvidenceMock(QueryTeacherMock):
    """Bundles as test_rag_query's; a grounded answer finds the evidence sentence of a bundle
    question ("Co se stalo, když <its first six words>?") in the passages; the combined question
    quotes the first sentence of every passage, and answers null after the missing-part
    feedback."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Answer the user's question using only" not in c:
            return super().__call__(req, attempt)
        q = c.split("QUESTION: ", 1)[1].split("\n", 1)[0]
        ps = _passages(c)
        if "Co všechno" in q:
            if FEEDBACK_MISSING in req["messages"][-1]["content"]:
                return json.dumps({"answer": None, "evidence": []})
            ev = [{"passage": i, "quote": re.split(r"(?<=\.)\s", t.strip())[0]} for i, t in ps]
            return json.dumps({"answer": "zasedání a jeho důvody", "evidence": ev}, ensure_ascii=False)
        m = re.match(r"Co se stalo, když (.*)\?", q)
        for i, t in ps:
            for s in re.split(r"(?<=\.)\s+", t.strip()):
                if m and s.lower().startswith(m.group(1)):
                    return json.dumps({"answer": s.split()[0], "evidence": [{"passage": i, "quote": s}]},
                                      ensure_ascii=False)
        return json.dumps({"answer": None, "evidence": []})


def run_chain(pool, tmp_path, teacher=None, tasks=TASKS):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher or EvidenceMock())
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    return run, recs, mock


def test_evidence_chain_records_are_valid_and_presentable(pool, tmp_path):
    run, recs, mock = run_chain(pool, tmp_path)
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == set(TASKS)
    for t, rs in by.items():
        assert {r["validation"]["status"] for r in rs} == {"accepted"}, (t, [r["validation"] for r in rs])
    for t in ("ret.evidence_sufficiency",):
        run.generators[t].records = {r["record_id"]: r for r in recs}
    presenter = Presenter(CAT)
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], (r["task_id"], k)
        if r["task_id"] != "ret.query_generate":
            for e in range(3):
                ex = presenter.example(r, epoch=e)
                assert ex is not None, (r["task_id"], r["parameters"])
    ga = by["ret.grounded_answer"]
    cons = {r["strata"]["construction"] for r in ga}
    assert cons == {"answerable", "removed_source"}
    for r in ga:
        own = r["strata"]["source_ids"]
        assert (r["strata"]["construction"] == "answerable") == bool(own)
        assert r["target"]["answerable"] == bool(own)          # the mock finds the sentence only in its passage
        if own:
            assert {e["source_id"] for e in r["target"]["evidence"]} == set(own)
    mp = by["sem.multi_passage_qa"]
    assert {r["strata"]["construction"] for r in mp} == {"complete", "missing_part"}
    for r in mp:
        assert r["parameters"]["reasoning"] == "aggregation"
        if r["strata"]["construction"] == "complete":
            assert set(r["strata"]["part_ids"]) <= {e["source_id"] for e in r["target"]["evidence"]}
            assert len(r["strata"]["part_ids"]) == r["strata"]["n_parts"] == 2
        else:
            assert r["target"]["answer"] is None and r["generation"]["attempts"] == 2
            assert len(r["strata"]["part_ids"]) == 1
    es = by["ret.evidence_sufficiency"]
    cases = {r["strata"]["case"] for r in es}
    assert cases == {"answer", "search", "clarify"}
    assert not [c for c in mock.calls if "ret.evidence_sufficiency/" in c["id"]]
    for r in es:
        d = r["target"]["records"][0]
        assert (d["dotaz"] is not None) == (r["strata"]["case"] == "search")
        assert (d["otazka"] is not None) == (r["strata"]["case"] == "clarify")
        if r["strata"]["case"] == "clarify":
            assert r["input"]["query"] == "Co se stalo?"
        gen = run.generators["ret.evidence_sufficiency"]
        bad = dict(r, target={**r["target"], "records": [{**d, "rozhodnuti": "odpovědět" if d["rozhodnuti"] != "odpovědět" else "hledat dál"}]})
        assert gen.validate(bad, bad["target"])


def test_split_by_evidence():
    text = "První věta je tady. Druhá věta je tam. Třetí věta končí text."
    parts = split_by_evidence(text, [[[0, 19]], [[39, 61]]], 2)
    assert [text[a:b] for a, b in parts] == ["První věta je tady. Druhá věta je tam.", "Třetí věta končí text."] or \
        [text[a:b] for a, b in parts] == ["První věta je tady.", "Druhá věta je tam. Třetí věta končí text."]
    assert split_by_evidence(text, [[[0, 30]], [[20, 61]]], 2) is None      # overlapping evidence
    assert split_by_evidence(text, [[[0, 19]], [[20, 38]]], 5) is None      # a part too short


def _inst(task, passages, cons, **params):
    from czech_gen.schema import make_instance
    field = "question" if task == "sem.multi_passage_qa" else "query"
    return make_instance(task_id=task, parameters=params, input={field: "Kdy zasedala rada?", "passages": passages},
                         sources=[], sampler={"name": "t", "version": "1"}, seed=0,
                         strata={"construction": cons, "source_ids": ["kA"], "part_ids": ["kA", "kB"]})


def test_grounded_answer_checks():
    gen = GroundedAnswerTeacher(None)
    ps = {"kA": "Obecní rada zasedala 12. května 1891\nv radnici.", "kB": "Rada schválila rozpočet."}
    inst = _inst("ret.grounded_answer", ps, "answerable", answer_type="span", n_passages=2)
    t = gen.parse(inst, json.dumps({"answer": "12. května 1891",
                                    "evidence": [{"passage": 1, "quote": "zasedala 12. května 1891 v radnici"}]}))
    assert t == {"answer": "12. května 1891", "answer_is_span": True, "answerable": True,
                 "evidence": [{"source_id": "kA", "text": "zasedala 12. května 1891\nv radnici"}]}
    for out, why in (({"answer": None, "evidence": []}, FEEDBACK_ANSWERABLE),
                     ({"answer": "v květnu", "evidence": [{"passage": 1, "quote": "zasedala 12. května 1891"}]},
                      "copied exactly"),
                     ({"answer": "1891", "evidence": [{"passage": 2, "quote": "zasedala 12. května 1891"}]}, "not in passage 2"),
                     ({"answer": "1891", "evidence": [{"passage": 7, "quote": "x"}]}, "not one of"),
                     ({"answer": None, "evidence": [{"passage": 1, "quote": "Obecní rada"}]}, "no evidence")):
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(out, ensure_ascii=False))
    free = _inst("ret.grounded_answer", ps, "removed_source", answer_type="short_free", n_passages=2)
    assert gen.parse(free, json.dumps({"answer": None, "evidence": []}))["answerable"] is False
    t = gen.parse(free, json.dumps({"answer": "v květnu 1891", "evidence": [{"passage": 1, "quote": "12. května 1891"}]}))
    assert t["answer_is_span"] is False
    multi = _inst("sem.multi_passage_qa", ps, "complete", n_passages=2, reasoning="aggregation")
    with pytest.raises(Reject, match="quote the evidence for each"):
        gen.parse(multi, json.dumps({"answer": "v květnu", "evidence": [{"passage": 1, "quote": "12. května 1891"}]}))
    assert gen.parse(multi, json.dumps({"answer": "12. května 1891 schválila rozpočet", "evidence": [
        {"passage": 1, "quote": "12. května 1891"}, {"passage": 2, "quote": "schválila rozpočet"}]}, ensure_ascii=False))
    missing = _inst("sem.multi_passage_qa", ps, "missing_part", n_passages=2, reasoning="aggregation")
    with pytest.raises(Reject, match="only part of"):
        gen.parse(missing, json.dumps({"answer": "1891", "evidence": [{"passage": 1, "quote": "1891"}]}))


def test_follow_up_query_keeps_only_the_question_words():
    from czech_gen.rag.evidence import follow_up_query
    q = "Který poslanec předložil petici sboru dobrovolných hasičů ve Dvoře Králové?"
    assert follow_up_query(q, "poslanec Dr. Moravec hasiči Dvůr Králové") == "poslanec hasiči Králové"
    assert follow_up_query(q, "Moravec petice") is None
