"""Corpus-informed query expansion (#35): passages retrieved for the query are reference sources
(never a student input); the teacher's expressions are kept only if attested in them."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Skip
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.expansion import ExpansionCorpusTeacher, interleave_by_period
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_rag_query import TASKS as QTASKS, QueryTeacherMock
from test_teacher_gen import Mock, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": QTASKS["ret.query_generate"],
    "ret.query_expansion": {"n": 6, "from_task": "ret.query_generate", "sampler": "expansion_corpus_from_bundle",
                            "generator": "expansion_corpus_teacher", "length_words": [20, 150], "n_passages": 3,
                            "parameters": {"expansion_type": {"choice": {"related_entities": 1, "mixed": 1}},
                                           "max_items": 5}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


class CorpusMock(QueryTeacherMock):
    """Bundles as test_rag_query's; for a corpus expansion: one word of passage 1 (attested, named
    as passage 2 when there are two), and one invented expression (not attested)."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Collect from these passages" not in c:
            return super().__call__(req, attempt)
        q = c.split("QUERY: ", 1)[1].split("\n", 1)[0].lower()
        body = c.split("PASSAGES:\n", 1)[1]
        p1 = re.search(r"\[1\] (.*?)(?=\n\n\[\d+\] |\n\nJSON:)", body, re.S).group(1)
        w = next(x for x in re.findall(r"\w{6,}", p1) if x.lower() not in q)
        term = q.split()[0]
        return json.dumps({"expressions": [{"expression": w, "passage": 1, "term": term, "relation": "související"},
                                           {"expression": "vymyšlenýslovotvar", "passage": 1, "term": term,
                                            "relation": "související"}]}, ensure_ascii=False)


def test_corpus_expansion_records(pool, tmp_path):
    run = Run(config(TASKS), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=Mock(CorpusMock()))
        recs = list(st.records().values())
    ex = [r for r in recs if r["task_id"] == "ret.query_expansion"]
    assert ex and {r["validation"]["status"] for r in recs} == {"accepted"}
    gen = run.generators["ret.query_expansion"]
    presenter = Presenter(CAT)
    for r in ex:
        assert check_record(r, pool, CAT, gen, run.expected_provenance()) == []
        assert set(r["input"]) == {"query"}                                   # the passages are not an input
        refs = [s for s in r["sources"] if s["role"] == "reference"]
        assert 2 <= len(refs) <= 4 and len({s["doc_id"] for s in refs}) == len(refs)
        own = next(s for s in r["sources"] if s["role"] != "reference")           # the bundle's own passage
        assert (refs[0]["doc_id"], refs[0]["start"], refs[0]["end"]) == (own["doc_id"], own["start"], own["end"])
        t = r["target"]
        assert len(t["items"]) == 1 and "vymyšlenýslovotvar" not in t["items"]   # unattested: left out
        sup = t["support"][0]
        assert sup["source_id"] in r["strata"]["passage_ids"] and sup["text"] == t["items"][0]
        assert any("not in the passages" in n for n in r["generation"].get("notes") or [])
        assert gen.validate(r, t) == []
        assert gen.validate(r, {**t, "items": ["vymyšlenýslovotvar"]})            # recomputed attestation
        assert gen.validate(r, {**t, "support": [{**sup, "start": sup["start"] + 1}]})
        assert presenter.example(r, epoch=0) is not None
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k


def test_interleave_by_period():
    def p(i, period):
        return {"doc": {"id": f"d{i}", "period": period}, "span": (0, 1)}
    hits = [p(1, "2000-"), p(2, "2000-"), p(1, "2000-"), p(3, "1850-1899"), p(4, "1900-1944")]
    got = [x["doc"]["id"] for x in interleave_by_period(hits, 4)]
    assert got[0] == "d3" and got[1] == "d1" and set(got) == {"d1", "d2", "d3", "d4"}


def test_corpus_teacher_keeps_only_attested_expressions(pool):
    gen = ExpansionCorpusTeacher(pool)
    doc = next(iter(pool.docs()))
    from czech_gen.schema import make_instance, source_ref
    word = next(w for w in re.findall(r"\w{6,}", doc["text"][:300]))
    inst = make_instance(task_id="ret.query_expansion", parameters={"expansion_type": "mixed", "max_items": 3},
                         input={"query": "nějaký dotaz"}, sources=[source_ref(doc, (0, 300), "reference",
                                                                              "expansion@reference.0")],
                         sampler={"name": "t", "version": "1"}, seed=0)
    out = gen.parse(inst, json.dumps({"expressions": [{"expression": word, "passage": 2, "term": "dotaz",
                                                       "relation": "související"},
                                                      {"expression": "dotaz", "passage": 1, "term": "dotaz",
                                                       "relation": "související"}]}, ensure_ascii=False))
    assert out["items"] == [word] and len(out["support"]) == 1
    notes = gen.take_notes()
    assert any("not 2" in n for n in notes) and any("already in the query" in n for n in notes)


def _teacher(text, keep_empty=False):
    gen = ExpansionCorpusTeacher(None)
    gen.passages = lambda inst: [("kA", text)]
    gen.historical = lambda inst: {"kA"}
    inst = {"parameters": {"expansion_type": "historical_vocabulary", "max_items": 6},
            "input": {"query": "knihkupectví Praha"}, "strata": {"keep_empty": keep_empty}}
    return gen, inst


def _ans(*xs, term="knihkupectví", relation="starší pravopis"):
    return json.dumps({"expressions": [{"expression": x, "passage": 1, "term": term, "relation": relation} for x in xs]},
                      ensure_ascii=False)


def test_attestation_is_exact():
    text = "Za Karla, IV. a za karla IV. Kněhkupectví Mikuláše a Knappa v Kar-\nlíně; Karel IV založil universitu."
    gen, inst = _teacher(text)
    # case, punctuation between words and word boundaries count; only whitespace and OCR line-break
    # hyphenation may differ; a historical spelling is attested as such
    out = gen.parse(inst, _ans("Karel IV", "Karla IV", "Kněhkupectví", "mikuláše", "Karlíně", "Karel I"))
    assert out["items"] == ["Karel IV", "Kněhkupectví", "Karlíně"]
    assert [x["text"] for x in out["support"]] == ["Karel IV", "Kněhkupectví", "Kar-\nlíně"]
    for x in out["support"]:
        assert text[x["start"]:x["end"]] == x["text"]
    notes = gen.take_notes()
    for left in ("Karla IV", "mikuláše", "Karel I"):     # 'Karla, IV' / 'karla IV' / a word prefix
        assert any(f"{left!r} is not in a historical passage verbatim" in n for n in notes), left
    assert gen.validate({**inst, "sources": []}, out) == []


def test_empty_answers():
    gen, inst = _teacher("Kněhkupectví Mikuláše.")
    with pytest.raises(Skip, match="none of the proposed"):             # emptied by the checks: a failure
        gen.parse(inst, _ans("knihkupectví", "vymyšlené"))
    with pytest.raises(Skip, match="not kept"):                          # an explicit empty answer, not marked
        gen.parse(inst, '{"expressions": []}')
    gen, inst = _teacher("Kněhkupectví Mikuláše.", keep_empty=True)
    assert gen.parse(inst, '{"expressions": []}')["items"] == []


def test_corpus_expansion_grounding():
    """Each kept expression names a query term and a relation the expansion type asks for; forms of
    the query word are not expansions; an older word must be attested in a historical passage."""
    text = "Do biografu chodili v neděli. Kinematograf promítal v hostinci. Kino bylo plné, kina zavřela."
    gen = ExpansionCorpusTeacher(None)
    gen.passages = lambda inst: [("kA", text)]
    gen.historical = lambda inst: {"kA"}

    def inst(etype):
        return {"parameters": {"expansion_type": etype, "max_items": 6}, "input": {"query": "kino v Praze"},
                "strata": {"keep_empty": False}, "sources": []}

    def item(e, term="kino", relation="starší výraz"):
        return {"expression": e, "passage": 1, "term": term, "relation": relation}
    out = gen.parse(inst("historical_vocabulary"), json.dumps({"expressions": [
        item("biografu"), item("Kinematograf"), item("kina"), item("hostinci", relation="související"),
        item("neděli", term="divadlo")]}, ensure_ascii=False))
    assert out["items"] == ["biografu", "Kinematograf"]
    assert [(x["term"], x["relation"]) for x in out["support"]] == [("kino", "starší výraz")] * 2
    notes = " ".join(gen.take_notes())
    assert "'kina' is a form of the query term" in notes and "not asked for by historical_vocabulary" in notes
    assert "its term 'divadlo' is not in the query" in notes
    rec = {**inst("historical_vocabulary")}
    assert gen.validate(rec, out) == []
    assert gen.validate(rec, {**out, "support": [{**out["support"][0], "relation": "související"}, out["support"][1]]})
    # an older expression from a contemporary passage only is not attested as historical
    gen.historical = lambda inst: set()
    with pytest.raises(Skip):
        gen.parse(inst("historical_vocabulary"), json.dumps({"expressions": [item("biografu")]}, ensure_ascii=False))
    assert "not in a historical passage" in " ".join(gen.take_notes())
    out = gen.parse(inst("related_entities"), json.dumps({"expressions": [item("hostinci", relation="související")]},
                                                         ensure_ascii=False))
    assert out["items"] == ["hostinci"]
