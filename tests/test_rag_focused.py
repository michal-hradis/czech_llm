"""Query-focused output over a passage (#35): sum.focused and ret.query_title from query bundles,
their focus checks and presentation. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.focused import FocusedTeacher, TitleTeacher
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_rag_query import QueryTeacherMock
from test_teacher_gen import Mock, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 8, "sampler": "generic_text", "generator": "query_bundle", "length_words": [60, 200],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "sum.focused": {"n": 8, "from_task": "ret.query_generate", "sampler": "focus_from_bundle",
                    "generator": "focused_teacher", "foreign_share": 0.3,
                    "parameters": {"n_points": "up_to_5",
                                   "focus_kind": {"choice": {"query": 1, "aspect": 1}}, "multi_document": False}},
    "ret.query_title": {"n": 8, "from_task": "ret.query_generate", "sampler": "title_from_bundle",
                        "generator": "query_title_teacher", "parameters": {"mode": "generate_title", "max_words": 6}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def _sentence(text, key):
    for s in re.split(r"(?<=\.)\s+", text.strip()):
        if key and key in s.lower():
            return s
    return None


class FocusMock(QueryTeacherMock):
    """Bundles as test_rag_query's (query k: "Co se stalo, když <the first six words of sentence k>?",
    keywords: words 2-4 of it); points and titles from that sentence; nothing for other focuses."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "List what the Czech text says about the focus" in c:
            focus = c.split("): ", 1)[1].split("\n", 1)[0]
            text = c.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
            m = re.match(r"Co se stalo, když (.*)\?", focus)
            s = _sentence(text, m.group(1) if m else focus.lower())
            pts = [{"text": "V textu se uvádí, že " + s[0].lower() + s[1:], "support": s}] if s else []
            return json.dumps({"points": pts}, ensure_ascii=False)
        if "Write a short Czech" in c:
            q = c.split("QUERY: ", 1)[1].split("\n", 1)[0]
            m = re.match(r"Co se stalo, když (.*)\?", q)
            return json.dumps({"title": " ".join(m.group(1).split()[:3]).capitalize()}, ensure_ascii=False)
        return super().__call__(req, attempt)


def test_focused_chain_records_are_valid_and_presentable(pool, tmp_path):
    run = Run(config(TASKS), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=Mock(FocusMock()))
        recs = list(st.records().values())
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == set(TASKS)
    for t, rs in by.items():
        assert {r["validation"]["status"] for r in rs} == {"accepted"}, (t, [r["validation"] for r in rs])
    presenter = Presenter(CAT)
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], (r["task_id"], k)
        if r["task_id"] != "ret.query_generate":
            for e in range(3):
                assert presenter.example(r, epoch=e) is not None, (r["task_id"], r["parameters"])
    fo = by["sum.focused"]
    assert {r["strata"]["construction"] for r in fo} == {"own", "foreign"}
    assert {r["parameters"]["focus_kind"] for r in fo} == {"query", "aspect"}
    for r in fo:
        if r["strata"]["construction"] == "own":         # foreign: the teacher's call
            assert r["target"]["items"]
        assert ("focus@context" in {s["field"] for s in r["sources"]}) == (r["strata"]["construction"] == "foreign")


def _inst(task, text, params, strata, **inp):
    from czech_gen.schema import make_instance
    return make_instance(task_id=task, parameters=params, input={"text": text, **inp}, sources=[],
                         sampler={"name": "t", "version": "1"}, seed=0, strata=strata)


TEXT = "Obecní rada zasedala v pondělí. Schválila opravu silnice do Lhoty. Hasiči dostali podporu 2 000 Kč."
UP = {"r1": {"record_id": "r1", "target": {"evidence": [[[32, 66]]]}}}


def test_focused_checks():
    gen = FocusedTeacher(None)
    gen.records = UP
    inst = _inst("sum.focused", TEXT, {"n_points": "up_to_5", "focus_kind": "query"},
                 {"from_record": "r1", "query": 0, "construction": "own"}, focus="Co rada schválila?")
    ok = {"points": [{"text": "Rada schválila opravu silnice do Lhoty.", "support": "Schválila opravu silnice do Lhoty."}]}
    assert gen.parse(inst, json.dumps(ok, ensure_ascii=False)) == {"items": [ok["points"][0]["text"]], "ordered": False}
    for out, why in (({"points": []}, "does say something"),
                     ({"points": [{"text": "Hasiči dostali podporu.", "support": "Hasiči dostali podporu 2 000 Kč."}]}, "miss the part"),
                     ({"points": [{"text": "Rada něco schválila.", "support": "schválila stavbu mostu"}]}, "not in the text"),
                     ({"points": [ok["points"][0], {"text": "Rada zasedala.", "support": "Obecní rada zasedala v pondělí."}]},
                      "order of the text")):
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(out, ensure_ascii=False))
    exact = _inst("sum.focused", TEXT, {"n_points": 2, "focus_kind": "query"},
                  {"from_record": "r1", "query": 0, "construction": "own"}, focus="Co rada schválila?")
    with pytest.raises(Reject, match="exactly 2"):
        gen.parse(exact, json.dumps(ok, ensure_ascii=False))
    foreign = _inst("sum.focused", TEXT, {"n_points": "up_to_5", "focus_kind": "aspect"},
                    {"from_record": "r1", "query": 0, "construction": "foreign"}, focus="vinařství")
    assert gen.parse(foreign, '{"points": []}')["items"] == []


def test_title_checks():
    gen = TitleTeacher(None)
    gen.records = UP
    inst = _inst("ret.query_title", TEXT, {"mode": "generate_title", "max_words": 5},
                 {"from_record": "r1", "query": 0}, query="Co rada schválila?")
    assert gen.parse(inst, '{"title": "Oprava silnice do Lhoty"}') == {"text": "Oprava silnice do Lhoty"}
    for title, why in (("Podpora hasičům", "answers the query"), ("Rada schválila opravu silnice do Lhoty", "at most 5"),
                       ("Co rada schválila?", "not a question"), ("Oprava silnice v tomto textu", "refers to the text")):
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps({"title": title}, ensure_ascii=False))
