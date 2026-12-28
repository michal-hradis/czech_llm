"""Relevance-based selection (#35): comp.retrieve_summarize over graded relevance records and
ret.crosslingual_relevance from query bundles. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.selection import EMPTY, RetrieveSummarizeTeacher, n_sentences
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_rag_query import QueryTeacherMock
from test_teacher_gen import RET, Mock, RetrievalTeacher, _text_of, config

CAT = catmod.load()

SUMMARY = {
    "ret.query_generate": RET["ret.query_generate"],
    "ret.relevance_classify": {**RET["ret.relevance_classify"], "n": 6, "n_candidates": [4, 5]},   # 4+: room for a no_relevant instance
    "comp.retrieve_summarize": {"n": 6, "from_task": "ret.relevance_classify",
                                "sampler": "retrieve_summarize_from_relevance",
                                "generator": "retrieve_summarize_teacher", "empty_share": 0.3,
                                "parameters": {"max_sentences": {"choice": {2: 1, 3: 1}}}},
}
CROSS = {
    "ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "query_bundle", "length_words": [40, 200],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.crosslingual_relevance": {"n": 6, "from_task": "ret.query_generate", "sampler": "crosslingual_from_bundle",
                                   "generator": "crosslingual_grades", "route": "translated_query", "length_words": [20, 200],
                                   "parameters": {"n_candidates": {"choice": {2: 1, 3: 1}},
                                                  "label_set": {"choice": {"binary": 1, "graded": 1}}}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


class SummaryTeacher(RetrievalTeacher):
    """Relevance as RetrievalTeacher; a summary is the first passage's first sentence."""

    def __call__(self, req, attempt):
        c = req["messages"][-1]["content"]
        if "Write a short Czech summary" in c:
            first = re.search(r"^\[1\] (.*?)(?:\.\s|$)", c, re.M).group(1)
            return first + "."
        return super().__call__(req, attempt)


def _chain(pool, tmp_path, tasks, teacher, rounds=3):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        for _ in range(rounds):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    return run, recs, mock


@pytest.mark.parametrize("empty_share,constructions", [(0.0, {"all"}), (1.0, {"no_relevant"})])
def test_retrieve_summarize_chain(pool, tmp_path, empty_share, constructions):
    # each construction in its own run: with a mixed share, which records draw no_relevant depends on
    # the upstream record ids (generator versions), and the small fixture corpus has few candidates
    tasks = {**SUMMARY, "comp.retrieve_summarize": {**SUMMARY["comp.retrieve_summarize"], "empty_share": empty_share}}
    run, recs, mock = _chain(pool, tmp_path, tasks, SummaryTeacher())
    rs = [r for r in recs if r["task_id"] == "comp.retrieve_summarize"]
    assert rs and {r["validation"]["status"] for r in rs} == {"accepted"}, [r["validation"] for r in rs]
    assert {r["strata"]["construction"] for r in rs} == constructions
    presenter = Presenter(CAT)
    rel = {r["record_id"]: r for r in recs if r["task_id"] == "ret.relevance_classify"}
    for r in rs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        up = rel[r["strata"]["from_record"]]
        labels = {c: up["target"]["per_item"][c][0] for c in r["input"]["candidates"]}
        assert r["strata"]["selected"] == [c for c in r["input"]["candidates"] if labels[c] == "relevantní"]
        if r["strata"]["construction"] == "no_relevant":
            assert set(labels.values()) == {"nerelevantní"}
            assert r["target"]["text"] == EMPTY and r["generation"]["attempts"] == 0
        else:
            assert r["target"]["text"] != EMPTY and r["strata"]["selected"]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k
        for e in range(4):
            ex = presenter.example(r, epoch=e)
            assert ex is not None
            assert EMPTY in ex["messages"][0]["content"]          # stated for empty and non-empty alike
    sent = [c for c in mock.calls if "Write a short Czech summary" in c["messages"][-1]["content"]]
    assert len(sent) == sum(1 for r in rs if r["strata"]["selected"])
    for c in sent:                                             # only the selected passages are shown
        n = len(re.findall(r"^\[\d+\] ", c["messages"][-1]["content"], re.M))
        assert n == len(next(r for r in rs if r["input"]["query"] in c["messages"][-1]["content"])["strata"]["selected"])


def test_summary_checks():
    gen = RetrieveSummarizeTeacher(None)
    inst = {"input": {"query": "otevření nemocnice", "candidates": {"a": "Nemocnice v Kolíně otevřela 4. června.",
                                                                    "b": "Sportovní hala v Mělníku má 2000 míst."}},
            "parameters": {"max_sentences": 1}, "strata": {"selected": ["a"]}}
    with pytest.raises(Reject, match="Mělníku"):
        gen.parse(inst, "Nemocnice v Kolíně i hala v Mělníku byly otevřeny.")
    with pytest.raises(Reject, match="at most 1"):
        gen.parse(inst, "Nemocnice v Kolíně otevřela. Bylo to 4. června.")
    t = gen.parse(inst, "Nemocnice v Kolíně byla otevřena 4. června.")
    assert t == {"text": "Nemocnice v Kolíně byla otevřena 4. června.", "selected": ["a"]}
    assert n_sentences("Karel IV. založil univerzitu 7. dubna 1348. Pak odjel.") == 2
    assert gen.requests({**inst, "strata": {"selected": []}}) == {}
    assert gen.combine(inst, {}) == {"text": EMPTY, "selected": []}


class CrossTeacher(QueryTeacherMock):
    """Bundles as test_rag_query's; a grade is relevantní when the passage has the Czech
    question's evidence sentence."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Grade how relevant" in c:
            q = re.search(r"QUERY: (.*)", c).group(1)
            assert q.startswith("Co se stalo, když"), q             # graded on the Czech query
            m = re.match(r"Co se stalo, když (.*)\?", q)
            text = _text_of(req)
            rel = any(s.lower().startswith(m.group(1)) for s in re.split(r"(?<=\.)\s+", text.strip()))
            return json.dumps({"label": "relevantní" if rel else "nerelevantní", "reason": "x"}, ensure_ascii=False)
        return super().__call__(req, attempt)


def test_crosslingual_chain(pool, tmp_path):
    run, recs, mock = _chain(pool, tmp_path, CROSS, CrossTeacher(), rounds=2)
    cs = [r for r in recs if r["task_id"] == "ret.crosslingual_relevance"]
    assert cs and {r["validation"]["status"] for r in cs} == {"accepted"}, [r["validation"] for r in cs]
    presenter = Presenter(CAT)
    for r in cs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert r["parameters"]["query_language"] == "en"
        assert r["input"]["query"] == "What happened when the council met?"
        assert r["target"]["per_item"][r["strata"]["own"]] == ["relevantní"]
        assert set(r["strata"]["negative_kinds"]) == set(r["input"]["candidates"]) - {r["strata"]["own"]}
        for e in range(3):
            assert presenter.example(r, epoch=e) is not None
    with pytest.raises(SpecError, match="only query_language en"):
        Run(config({**CROSS, "ret.crosslingual_relevance": {**CROSS["ret.crosslingual_relevance"],
                                                            "parameters": {"query_language": "de"}}}), pool, CAT)
