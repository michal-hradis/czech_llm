"""Tasks over retrieved passages (#35): grounded answers, multi-passage questions and the
evidence-sufficiency decision; their constructions, checks and presentation. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.evidence import GroundedAnswerTeacher, follow_up_query, split_by_evidence
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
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
                                 "generator": "sufficiency_from_grounded"},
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
    quotes the first sentence of every passage (also when a part is missing: the construction
    is not ground truth)."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Answer the user's question using only" not in c:
            return super().__call__(req, attempt)
        q = c.split("QUESTION: ", 1)[1].split("\n", 1)[0]
        ps = _passages(c)
        if "Co všechno" in q:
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
        assert r["generation"]["attempts"] == 1                # never retried towards the construction
        if r["strata"]["construction"] == "complete":
            assert set(r["strata"]["part_ids"]) <= {e["source_id"] for e in r["target"]["evidence"]}
            assert len(r["strata"]["part_ids"]) == r["strata"]["n_parts"] == 2
        else:
            # the teacher answered from what it was shown: silver, kept, with a diagnostic note
            assert r["target"]["answerable"] and len(r["strata"]["part_ids"]) == 1
            assert any("missing_part answered" in n for n in r["generation"].get("notes") or [])
    es = by["ret.evidence_sufficiency"]
    cases = {r["strata"]["case"] for r in es}
    assert cases == {"answer", "search"}
    assert not [c for c in mock.calls if "ret.evidence_sufficiency/" in c["id"]]
    for r in es:
        d = r["target"]["records"][0]
        assert (d["dotaz"] is not None) == (r["strata"]["case"] == "search") and d["otazka"] is None
        if d["dotaz"]:
            assert d["dotaz"] == follow_up_query(r["input"]["query"])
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
                 "evidence": [{"source_id": "kA", "text": "zasedala 12. května 1891\nv radnici"}],
                 "answer_source": {"source_id": "kA", "start": 21, "end": 36}}
    assert ps["kA"][21:36] == "12. května 1891"
    for out, why in (({"answer": "v květnu", "evidence": [{"passage": 1, "quote": "zasedala 12. května 1891"}]},
                      "copied exactly"),
                     ({"answer": "1891", "evidence": [{"passage": 2, "quote": "zasedala 12. května 1891"}]}, "not in passage 2"),
                     ({"answer": "1891", "evidence": [{"passage": 7, "quote": "x"}]}, "not one of"),
                     ({"answer": None, "evidence": [{"passage": 1, "quote": "Obecní rada"}]}, "no evidence")):
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(out, ensure_ascii=False))
    gen.take_notes()
    # the construction is a sampling control: the teacher's answerability is kept, with a note
    assert gen.parse(inst, json.dumps({"answer": None, "evidence": []}))["answerable"] is False
    assert any("answerable not answered" in n for n in gen.take_notes())
    free = _inst("ret.grounded_answer", ps, "removed_source", answer_type="short_free", n_passages=2)
    assert gen.parse(free, json.dumps({"answer": None, "evidence": []}))["answerable"] is False
    # source removed, but the answer is still present in another passage: answered, kept
    t = gen.parse(free, json.dumps({"answer": "v květnu 1891", "evidence": [{"passage": 1, "quote": "12. května 1891"}]}))
    assert t["answer_is_span"] is False and t["answerable"] is True
    assert any("removed_source answered" in n for n in gen.take_notes())
    multi = _inst("sem.multi_passage_qa", ps, "complete", n_passages=2, reasoning="aggregation")
    t = gen.parse(multi, json.dumps({"answer": "v květnu", "evidence": [{"passage": 1, "quote": "12. května 1891"}]}))
    assert t["answerable"] and any("not every part cited" in n for n in gen.take_notes())
    missing = _inst("sem.multi_passage_qa", ps, "missing_part", n_passages=2, reasoning="aggregation")
    assert gen.parse(missing, json.dumps({"answer": "1891", "evidence": [{"passage": 1, "quote": "1891"}]}))["answerable"]
    assert gen.parse(missing, json.dumps({"answer": None, "evidence": []}))["answerable"] is False


def test_grounded_answer_over_ocr_line_breaks():
    """#66: an answer across an OCR line break or line-break hyphen is the one-line reading, not
    the source text with its "-\\n"; the exact span stays recoverable; quotes match through
    "=" (Fraktur) hyphenation as well."""
    gen = GroundedAnswerTeacher(None)
    ps = {"kA": "Sbor zvolil předsedou Jana Pach=\nnera z Hořic a jednatelem tera-\npeuta Nováka.",
          "kB": "Jiný text."}
    inst = _inst("ret.grounded_answer", ps, "answerable", answer_type="span", n_passages=2)
    t = gen.parse(inst, json.dumps({"answer": "Jana Pachnera",
                                    "evidence": [{"passage": 1, "quote": "Sbor zvolil předsedou Jana Pachnera z Hořic"}]},
                                   ensure_ascii=False))
    assert t["answer"] == "Jana Pachnera" and t["answer_is_span"] is False
    src = t["answer_source"]
    assert ps[src["source_id"]][src["start"]:src["end"]] == "Jana Pach=\nnera"
    assert t["evidence"][0]["text"] == "Sbor zvolil předsedou Jana Pach=\nnera z Hořic"
    multi = _inst("sem.multi_passage_qa", ps, "complete", n_passages=2, reasoning="aggregation")
    t = gen.parse(multi, json.dumps({"answer": "terapeut Novák",
                                     "evidence": [{"passage": 1, "quote": "jednatelem terapeuta Nováka"}]},
                                    ensure_ascii=False))
    assert t["evidence"][0]["text"] == "jednatelem tera-\npeuta Nováka"
    with pytest.raises(Reject, match="not in passage 1"):         # a different word is never matched
        gen.parse(multi, json.dumps({"answer": "x", "evidence": [{"passage": 1, "quote": "jednatelem terapeutem"}]},
                                    ensure_ascii=False))


def test_follow_up_query_uses_only_the_question():
    q = "Který poslanec předložil petici sboru dobrovolných hasičů ve Dvoře Králové?"
    assert follow_up_query(q) == "poslanec předložil petici sboru dobrovolných hasičů Dvoře Králové"
    assert follow_up_query("Kdo je to?") == "Kdo je to?"
    assert follow_up_query("Kdy a kde?") == "Kdy a kde?"


def test_impossible_passage_counts_are_refused(pool):
    bad = {"ret.query_generate": TASKS["ret.query_generate"],
           "sem.multi_passage_qa": {**TASKS["sem.multi_passage_qa"], "parameters": {"n_passages": {"choice": {2: 1, 3: 1}},
                                                                                     "reasoning": "aggregation"}}}
    with pytest.raises(SpecError, match="below the minimum 3"):
        Run(config(bad), pool, CAT)
    bad = {"ret.query_generate": TASKS["ret.query_generate"], "ret.grounded_answer": TASKS["ret.grounded_answer"],
           "ret.evidence_sufficiency": {**TASKS["ret.evidence_sufficiency"], "clarify_share": 0.3}}
    with pytest.raises(SpecError, match="clarify"):
        Run(config(bad), pool, CAT)


class SufficiencyMock(EvidenceMock):
    """Grounded answers as EvidenceMock; a sufficiency decision: ask for the underspecified "Co se
    stalo?", answer when the question's sentence is in a passage, else search further."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "You are a search assistant" not in c:
            return super().__call__(req, attempt)
        q = c.split("QUERY: ", 1)[1].split("\n", 1)[0]
        if q == "Co se stalo?":
            return json.dumps({"rozhodnuti": "doptat se", "dotaz": None, "otazka": "Kterou událost máte na mysli?",
                               "duvod": "Není jasné, o jakou událost jde."}, ensure_ascii=False)
        m = re.match(r"Co se stalo, když (.*)\?", q)
        found = m and any(s.lower().startswith(m.group(1)) for _, t in _passages(c)
                          for s in re.split(r"(?<=\.)\s+", t.strip()))
        if found:
            return json.dumps({"rozhodnuti": "odpovědět", "dotaz": None, "otazka": None, "duvod": "Odpověď je v pasáži."},
                              ensure_ascii=False)
        return json.dumps({"rozhodnuti": "hledat dál", "dotaz": "zasedání rady obce", "otazka": None,
                           "duvod": "Pasáže odpověď neobsahují."}, ensure_ascii=False)


def test_sufficiency_teacher_route(pool, tmp_path):
    tasks = {k: TASKS[k] for k in ("ret.query_generate", "ret.grounded_answer")}
    # every decision must occur: enough removed-source passages whatever the seeded draws give
    tasks["ret.grounded_answer"] = {**TASKS["ret.grounded_answer"], "unanswerable_share": 0.6}
    tasks["ret.evidence_sufficiency"] = {"n": 8, "from_task": "ret.grounded_answer",
                                         "sampler": "sufficiency_teacher_input", "generator": "sufficiency_teacher",
                                         "underspecified_share": 0.5}
    run, recs, mock = run_chain(pool, tmp_path, SufficiencyMock(), tasks)
    with run.open(tmp_path / "run", "s") as st:        # the third level needs one more teacher round
        run.sample(st)
        run.teacher_run(st, tmp_path / "run" / "teacher", send=Mock(SufficiencyMock()))
        recs = list(st.records().values())
    es = [r for r in recs if r["task_id"] == "ret.evidence_sufficiency"]
    assert es and {r["validation"]["status"] for r in es} == {"accepted"}
    decisions = {r["target"]["records"][0]["rozhodnuti"] for r in es}
    assert decisions == {"odpovědět", "hledat dál", "doptat se"}, decisions
    presenter = Presenter(CAT)
    for r in es:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        d = r["target"]["records"][0]
        assert (d["dotaz"] is not None) == (d["rozhodnuti"] == "hledat dál")
        assert (d["otazka"] is not None) == (d["rozhodnuti"] == "doptat se")
        assert (r["strata"]["input_variant"] == "underspecified") == (r["input"]["query"] == "Co se stalo?")
        assert r["target"]["reason"]
        assert presenter.example(r, epoch=0) is not None
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k


def test_sufficiency_teacher_checks():
    from czech_gen.rag.evidence import SufficiencyTeacher
    gen = SufficiencyTeacher(None)
    inst = {"input": {"query": "Kdy se narodil?", "passages": {"kA": "Text."}},
            "strata": {"input_variant": "underspecified", "grounded_answerable": True}}
    for out, why in (({"rozhodnuti": "nevím"}, "must be one of"),
                     ({"rozhodnuti": "hledat dál", "dotaz": None}, "needs \"dotaz\""),
                     ({"rozhodnuti": "doptat se", "otazka": "Koho myslíte"}, "ending with"),
                     ({"rozhodnuti": "odpovědět", "otazka": "Koho myslíte?"}, "only for")):
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(out, ensure_ascii=False))
    gen.take_notes()
    t = gen.parse(inst, json.dumps({"rozhodnuti": "odpovědět", "dotaz": None, "otazka": None, "duvod": "Jasné."},
                                   ensure_ascii=False))
    assert t["records"][0]["rozhodnuti"] == "odpovědět"           # the passages may resolve it: kept
    assert any("may resolve" in n for n in gen.take_notes())


class ConversationMock(SufficiencyMock):
    """As SufficiencyMock; a follow-up in a conversation ("A co se stalo potom?") is searched
    further with a standalone query, and a combined question is answered in part."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "You are a search assistant" in c:
            q = c.split("QUERY: ", 1)[1].split("\n", 1)[0]
            if q == "A co se stalo potom?":
                assert "EARLIER MESSAGE: Zajímá mě" in c
                return json.dumps({"rozhodnuti": "hledat dál", "dotaz": "zasedání rady obce průběh", "otazka": None,
                                   "duvod": "Chybí, co se stalo potom."}, ensure_ascii=False)
            if q.startswith("Co všechno"):
                assert "EARLIER MESSAGE" not in c
                return json.dumps({"rozhodnuti": "hledat dál", "dotaz": "důvody zasedání rady", "otazka": None,
                                   "duvod": "Pasáže odpovídají jen na část."}, ensure_ascii=False)
            assert "EARLIER MESSAGE" not in c
        return super().__call__(req, attempt)


def test_sufficiency_conversation_and_partial(pool, tmp_path):
    tasks = {k: TASKS[k] for k in ("ret.query_generate", "ret.grounded_answer", "sem.multi_passage_qa")}
    tasks["ret.query_generate"] = {**TASKS["ret.query_generate"], "n": 12}     # enough for every input variant
    tasks["ret.grounded_answer"] = {**TASKS["ret.grounded_answer"], "n": 12}
    tasks["ret.evidence_sufficiency"] = {"n": 16, "from_task": ["ret.grounded_answer", "sem.multi_passage_qa"],
                                         "sampler": "sufficiency_teacher_input", "generator": "sufficiency_teacher",
                                         "underspecified_share": 0.2, "history_share": 0.5}
    run, recs, mock = run_chain(pool, tmp_path, ConversationMock(), tasks)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.teacher_run(st, tmp_path / "run" / "teacher", send=Mock(ConversationMock()))
        recs = list(st.records().values())
    es = [r for r in recs if r["task_id"] == "ret.evidence_sufficiency"]
    assert es and {r["validation"]["status"] for r in es} == {"accepted"}
    variants = {r["strata"]["input_variant"] for r in es}
    assert {"followup", "combined", "query"} <= variants, variants
    presenter = Presenter(CAT)
    for r in es:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        v = r["strata"]["input_variant"]
        assert ("context" in r["input"]) == (v == "followup")
        assert (r["strata"]["from_task"] == "sem.multi_passage_qa") == (v == "combined")
        for e in range(3):
            ex = presenter.example(r, epoch=e)
            assert ex is not None
            if v == "followup":
                assert r["input"]["context"] in ex["messages"][0]["content"]


def test_same_entity_helpers():
    from czech_gen.rag.evidence import entity_of, mentions, years_in
    assert entity_of("Kdy se narodil Karel Čapek?") == "Čapek"
    assert entity_of("Praha je hlavní město?") is None          # the question's first word is not a name
    assert mentions("Bratři Čapkové psali hry.", "Čapek") and mentions("O Karlu nevíme.", "Karel")
    assert mentions("Setkal se s Novákem.", "Novák") and not mentions("pravda a právo", "Praha")
    assert years_in("v letech 1890 až 2003, ne 12345") == {"1890", "2003"}


def test_same_entity_negatives_are_recorded(pool, tmp_path):
    tasks = {k: TASKS[k] for k in ("ret.query_generate", "ret.grounded_answer")}
    tasks["ret.grounded_answer"] = {**TASKS["ret.grounded_answer"], "same_entity_share": 1.0}
    run, recs, _ = run_chain(pool, tmp_path, EvidenceMock(), tasks)
    ga = [r for r in recs if r["task_id"] == "ret.grounded_answer"]
    assert ga
    kinds = {"same_entity_other_date", "same_entity", "bm25", "random"}
    for r in ga:
        nk = r["strata"]["negative_kinds"]
        own = set(r["strata"]["source_ids"])
        assert set(nk) == set(r["input"]["passages"]) - own
        assert set(nk.values()) <= kinds
        same = [c for c, k in nk.items() if k.startswith("same_entity")]
        assert len(same) <= 1
        if same:
            from czech_gen.rag.evidence import mentions
            assert mentions(r["input"]["passages"][same[0]], r["strata"]["entity"])


def test_from_task_list_must_name_earlier_tasks(pool):
    base = {k: TASKS[k] for k in ("ret.query_generate", "ret.grounded_answer")}
    es = {"n": 4, "sampler": "sufficiency_teacher_input", "generator": "sufficiency_teacher"}
    for ups in (["ret.grounded_answer", "ret.no_such_task"],          # unknown upstream id
                ["ret.grounded_answer", "ret.evidence_sufficiency"]):  # depends on itself
        with pytest.raises(ValueError, match="must be a task listed before it"):
            Run(config({**base, "ret.evidence_sufficiency": {**es, "from_task": ups}}), pool, CAT)
    Run(config({**base, "ret.evidence_sufficiency": {**es, "from_task": ["ret.grounded_answer"]}}), pool, CAT)
