"""Document-free query bundles (#35): topic_seed + topic_bundle (route document_free) and the
query-only projections over them."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.topics import TopicBundleTeacher, catalogue_stems, metadata, names_value
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_rag_query import QueryTeacherMock
from test_teacher_gen import Mock, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 12, "sampler": "topic_seed", "generator": "topic_bundle", "route": "document_free",
                           "length_words": [40, 200],
                           "parameters": {"n_queries": 2, "style": "question",
                                          "query_intent": {"choice": {"discovery": 1, "known_document": 1,
                                                                      "mixed": 2}}}},
    "ret.query_rewrite": {"n": 6, "from_task": "ret.query_generate", "sampler": "rewrite_from_bundle",
                          "generator": "rewrite_from_bundle",
                          "parameters": {"goal": {"choice": {"resolve_context": 1, "to_czech": 1, "clarity": 1}}}},
    "ret.query_clarify": {"n": 6, "from_task": "ret.query_generate", "sampler": "clarify_from_bundle",
                          "generator": "clarify_from_bundle", "clear_share": 0.4},
    "ret.query_classify": {"n": 4, "from_task": "ret.query_generate", "sampler": "classify_from_bundle",
                           "generator": "classify_teacher",
                           "parameters": {"dimension": "intent", "multi_label": False, "taxonomy": "default"}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def topic_answer(c: str) -> str:
    n = int(re.search(r"Write (\d+) different", c).group(1))
    title = re.search(r"- název hesla: (.*)", c)
    qs = []
    for i in range(n):
        q = f"Hledám heslo {title.group(1)} číslo {i}" if title else f"Jaké materiály jsou o obecních volbách {i}?"
        qs.append({"query": q, "keywords": f"materiály volby {i}", "verbose": f"Dobrý den, prosím vás, {q.lower()}",
                   "english": f"materials about elections {i}", "context": "Zajímají mě obecní volby.",
                   "followup": f"Co o nich vyšlo {i}?", "underspecified": f"Hledám ten text {i}",
                   "clarification": "Který text máte na mysli?"})
    return json.dumps({"queries": qs}, ensure_ascii=False)


class TopicMock(QueryTeacherMock):
    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "realistic search requests" in c:
            return topic_answer(c)
        return super().__call__(req, attempt)


def _chain(pool, tmp_path, tasks=TASKS):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(TopicMock())
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.generate(st)
            run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    return run, recs, mock


def test_topic_chain(pool, tmp_path):
    run, recs, mock = _chain(pool, tmp_path)
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == set(TASKS)
    for t, rs in by.items():
        assert {r["validation"]["status"] for r in rs} == {"accepted"}, (t, [r["validation"] for r in rs])
    qg = by["ret.query_generate"]
    intents = {r["parameters"]["query_intent"] for r in qg}
    assert intents == {"discovery", "known_document", "mixed"}
    for r in qg:
        assert "evidence" not in r["target"] and r["target"]["intents"] == [r["parameters"]["query_intent"]] * 2
        assert r["generation"]["route"] == "document_free"
        if r["parameters"]["query_intent"] != "discovery":   # only documents with catalogue metadata
            assert r["strata"]["metadata"]
    pool_recs = {r["record_id"]: r for r in recs}
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
    presenter = Presenter(CAT)
    for r in qg:                       # intermediate annotations: never presented as query_generate
        assert presenter.example(r, epoch=0) is None
    for t in ("ret.query_rewrite", "ret.query_clarify", "ret.query_classify"):
        for r in by[t]:
            ex = presenter.example(r, epoch=0)
            assert ex is not None
            up = pool_recs[r["strata"]["from_record"]]
            assert not any(s in ex["messages"][0]["content"] for s in [up["input"]["text"][:40]])


def test_topic_known_document_check():
    gen = TopicBundleTeacher()
    inst = {"parameters": {"n_queries": 2, "query_intent": "known_document", "style": "question"},
            "strata": {"metadata": {"název": "Babička", "autor": "Božena Němcová"}}, "input": {"text": "x"}}
    ok = {"query": "Babička celý text", "keywords": "Babička", "verbose": "Dobrý den, hledám Babičku celou.",
          "english": "Babička full text", "context": "Čtu Němcovou.", "followup": "Kde je její Babička?",
          "underspecified": "Hledám tu knihu", "clarification": "Kterou knihu?"}
    other = {**ok, "query": "Kde si přečtu román od Němcové?"}
    t = gen.parse(inst, json.dumps({"queries": [ok, other]}, ensure_ascii=False))
    assert t["items"] == ["Babička celý text", "Kde si přečtu román od Němcové?"] and "evidence" not in t
    with pytest.raises(Reject, match="does not name the document"):
        gen.parse(inst, json.dumps({"queries": [ok, {**ok, "query": "Hledám starou knihu o venkově"}]},
                                   ensure_ascii=False))
    with pytest.raises(Reject, match="refers to the passage"):
        gen.parse(inst, json.dumps({"queries": [ok, {**ok, "query": "Babička v tomto textu"}]}, ensure_ascii=False))
    assert catalogue_stems({"označení": "Stenoprotokol 4. schůze", "název": "Národní listy"}) == set()
    assert names_value("Babičku od Němcové", catalogue_stems({"název": "Babička", "autor": "Božena Němcová"}))


def test_topic_metadata_and_spec_checks(pool):
    wp = {"source": "wikipedia", "title": "Praha", "id": "wikipedia:x", "meta": {}}
    assert metadata(wp) == {"název hesla": "Praha", "zdroj": "Wikipedie"}
    assert metadata({**wp, "title": ""}) is None
    bad = {"ret.query_generate": {**TASKS["ret.query_generate"], "parameters": {"query_intent": "factual"}}}
    with pytest.raises(SpecError, match="query_intent"):
        Run(config(bad), pool, CAT)
    factual = {"ret.query_generate": {"n": 2, "sampler": "generic_text", "generator": "query_bundle",
                                      "length_words": [40, 200], "parameters": {"query_intent": "discovery"}}}
    with pytest.raises(SpecError, match="query_intent"):
        Run(config(factual), pool, CAT)


def test_topic_followup_must_keep_the_names():
    from czech_gen.rag.topics import names_lost
    assert names_lost("Kdo byl Emil Šop a v jakých dílech se vyskytuje?",
                      "Zajímám se o postavy z české literatury. Kdo to byl a kde se vyskytuje?") == ["Emil", "Šop"]
    assert names_lost("Historie města Bakel v Senegambii",
                      "Zajímá mě Senegambie. Hledám historii města Bakel.") == []
    gen = TopicBundleTeacher()
    q = {"query": "Kdo byl Emil Šop?", "keywords": "Emil Šop", "verbose": "Dobrý den, kdo byl Emil Šop, prosím?",
         "english": "Who was Emil Šop?", "context": "Čtu českou literaturu.", "followup": "Kdo to byl?",
         "underspecified": "Kdo byl ten muž?", "clarification": "Kterého muže myslíte?"}
    v = gen._variants(q["query"], q)
    assert "context" not in v and "followup" not in v and "underspecified" in v


def test_topic_forms_do_not_leak_the_catalogue():
    """#66: a form naming the title/author that the request does not, or a clarification naming them
    that the underspecified request does not, is left out (document-free targets must not know the
    document)."""
    gen = TopicBundleTeacher()
    stems = catalogue_stems({"název": "Babička", "autor": "Božena Němcová"})
    q = {"query": "Hledám román o venkovském životě v 19. století", "keywords": "román venkov",
         "verbose": "Dobrý den, hledám Babičku od Němcové.", "english": "novel about rural life",
         "context": "Čtu o venkově.", "followup": "Jaký román o něm?",
         "underspecified": "Hledám tu knihu", "clarification": "Myslíte Babičku od Boženy Němcové?"}
    v = gen._variants(q["query"], q, stems)
    assert "verbose" not in v and "keywords" in v
    assert "clarification" not in v and "underspecified" not in v
    named = {**q, "query": "Babička celý text", "clarification": "Kterou knihu myslíte?"}
    v = gen._variants(named["query"], named, stems)
    assert {"verbose", "clarification", "underspecified"} <= set(v)
