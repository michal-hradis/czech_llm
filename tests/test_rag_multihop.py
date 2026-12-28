"""Multi-passage questions over linked passage pairs (#35): bridge, comparison and temporal routes of
sem.multi_passage_qa (czech_gen/rag/multihop.py), and the MorfFlex inflected_forms route of
ret.query_expansion. Invented texts and mock teachers only."""

import hashlib
import json
import re

import pytest

import gen_corpus
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject, Skip
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag import multihop as MH
from czech_gen.rag.evidence import GroundedAnswerTeacher
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

from test_teacher_gen import Mock, config

CAT = catmod.load()

FILLER = gen_corpus.SENTENCES
LINKED = {
    "Národní muzeum": "Národní muzeum je nejstarší muzeum v Praze, založené roku 1818. Jeho hlavní budovu na "
                      "Václavském náměstí navrhl architekt Josef Schulz a stavba trvala od roku 1885 do roku 1891. "
                      "Budova patří k nejvýznamnějším stavbám české novorenesance a stojí na místě bývalé Koňské brány.",
    "Josef Schulz": "Josef Schulz je český architekt, který se narodil roku 1840 v Praze a zemřel roku 1917. "
                    "Studoval na pražské technice a podnikl studijní cesty do Itálie a Francie, odkud si přivezl "
                    "obdiv k renesanční architektuře, kterou pak uplatnil ve svých stavbách.",
    "Horní Lhota": "Horní Lhota je obec v okrese Ostrava, ve které žije asi 700 obyvatel. První písemná zmínka o "
                   "obci pochází z roku 1305, kdy patřila k panství hradu Hukvaldy, a dnes je známá svým barokním "
                   "kostelem a lipovou alejí.",
    "Dolní Lhota": "Dolní Lhota je obec v okrese Opava, ve které žije asi 900 obyvatel. První písemná zmínka o "
                   "obci pochází z roku 1377, kdy ji král daroval klášteru, a dnes je známá rybníkem a starým "
                   "mlýnem na potoce.",
}


def _doc(i, title, text):
    d = gen_corpus._doc(i, "train", source="wikipedia", period="2010+", year=2023, genre="encyclopedic",
                        text_origin="born_digital", title=title)
    d.update(text=text, n_chars=len(text), text_sha1=hashlib.sha1(text.encode()).hexdigest())
    return d


@pytest.fixture
def pool():
    docs = [_doc(200 + k, t, x) for k, (t, x) in enumerate(LINKED.items())]
    for k in range(12):                                   # filler articles for BM25 negatives
        text = " ".join(FILLER[(k * 5 + j) % len(FILLER)] for j in range(9))
        docs.append(_doc(300 + k, f"Článek {k}", text))
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


# ----------------------------------------------------------------------------- helpers

def test_titles_links_and_inflection():
    assert MH.title_key("Josef Schulz") and MH.title_key("Praha") is None          # single words are not linked
    assert MH.title_key("Paříž (Texas)") is None and MH.title_key("Paříž, Texas") is None
    idx = MH.title_index({"a": "Josef Hlávka", "b": "Karel Čapek", "c": "Česká republika", "d": "Marc Chagall"})
    t = "Budovu navrhl Josef Hlávka. Psal o tom s Karlem Čapkem v České republice, Josefa Hlávky si vážil."
    assert [(t[a:b], d) for a, b, d in MH.title_mentions(t, idx)] == [("Josef Hlávka", "a"), ("Karlem Čapkem", "b"),
                                                                    ("Josefa Hlávky", "a")]
    assert MH.inflects("Přešticích", "Přeštice") and MH.inflects("Hlávky", "Hlávka")
    assert not MH.inflects("Caesarovým", "Caesars") and not MH.inflects("Salerna", "Salento")
    assert MH.names("Kde se narodil Schulzův žák?", "Josef Schulz")
    assert MH.category_terms("Horní Lhota je obec v okrese Ostrava. Má 700 obyvatel.")[:1] == ["obec"]


def test_answers_agree():
    assert MH.answers_agree("v Přešticích", "Přeštice")
    assert MH.answers_agree("Dříve se narodil Hans Dominik.", "Hans Dominik")
    assert not MH.answers_agree("1831", "roku 1832")
    assert not MH.answers_agree("Horní Lhota", "Dolní Lhota (1377)")          # different numbers
    assert MH.answers_agree("Kalifornie", "Město leží ve státě Kalifornie.")
    assert MH.answers_agree("Hamlet, Severní Karolína, USA", "Narodil se v Hamletu v Severní Karolíně v USA.")
    assert MH.answers_agree("101 168 obyvatel", "Město mělo 101168 obyvatel.")
    assert MH.answers_agree("16. listopadu 1917", "Opereta měla premiéru 16. listopadu 1917.")


@pytest.mark.parametrize("a,b,kw", [
    # the same year, different entities or facts
    ("Josef Schulz (1840)", "Josef Zítek (1840)", {}),
    ("v roce 1840 v Praze", "v roce 1840 v Brně", {}),
    ("Litoměřice", "Louny", {}),
    ("Nové Město", "Staré Město", {}),                           # one shared word is not agreement
    ("Kalifornie", "Město leží ve státě Nevada, nedaleko hranic.", {}),
    # numbers, dates, era
    ("21 let", "22 let", {}),
    ("101 168 obyvatel", "101 186 obyvatel", {}),
    ("16. listopadu 1917", "16. prosince 1917", {}),
    ("69 př. n. l.", "v roce 69", {}),
    # yes / no and negation
    ("Ano", "Ne", {}),
    ("Ano, byl.", "Nebyl.", {"question": "Byl Josef Schulz architekt?"}),
    ("Horní Lhota je starší.", "Horní Lhota není starší.", {}),
    # the pick of the compared entities
    ("Horní Lhota", "Starší je Dolní Lhota.", {"entities": ["Horní Lhota", "Dolní Lhota"]}),
    ("Obě obce", "Horní Lhota", {"entities": ["Horní Lhota", "Dolní Lhota"]}),
    ("Horní Lhota", "Horní Lhota i Dolní Lhota", {"entities": ["Horní Lhota", "Dolní Lhota"]}),
])
def test_answers_disagree_adversarial(a, b, kw):
    assert MH.agreement(a, b, **kw) is not None
    assert MH.agreement(b, a, **kw) is not None


def test_answers_agree_comparison_and_context():
    ents = ["Horní Lhota", "Dolní Lhota"]
    assert MH.answers_agree("Horní Lhota", "Starší je Horní Lhota.", entities=ents)
    assert MH.answers_agree("Obě obce", "Obě obce jsou stejně staré.", entities=ents)
    q = "Kolik let po Horní Lhotě je poprvé zmíněna Dolní Lhota?"
    assert MH.answers_agree("72 let", "Dolní Lhota je poprvé zmíněna 72 let po Horní Lhotě.", question=q, entities=ents)
    # a name of the answer that is in neither the other answer nor the question: allowed only when
    # it is in the pair passages (context)
    a, b = "na západním pobřeží USA", "Město San Francisco leží na západním pobřeží USA."
    assert not MH.answers_agree(a, b)
    assert MH.answers_agree(a, b, context="San Francisco je město na západním pobřeží USA.")
    # "X i Y" is the pick "both"; years added from the passages are no other numbers
    assert MH.answers_agree("Obě obce", "Zaniklá je Horní Lhota i Dolní Lhota.", entities=ents)
    ctx = "Horní Lhota (1305) ... Dolní Lhota (1377)"
    assert MH.answers_agree("72 let", "Mezi rokem 1305 a 1377 uplynulo 72 let.", context=ctx)
    assert not MH.answers_agree("72 let", "Mezi rokem 1305 a 1377 uplynulo 72 let.")
    assert not MH.answers_agree("72 let", "Uplynulo 72 až 74 let.", context=ctx)
    assert not MH.answers_agree("72 let", "Uplynulo 1377 let.", context=ctx)


def test_window_and_lead():
    text = LINKED["Národní muzeum"]
    a = text.index("Josef Schulz")
    s = MH.window_around(text, a, a + 12, (10, 40))
    assert s and s[0] <= a and text[slice(*s)].endswith(".")
    assert MH.lead_span(LINKED["Josef Schulz"], (10, 40)) == (0, LINKED["Josef Schulz"].index(" Studoval"))


# ----------------------------------------------------------------------------- the teacher's gates

class _Pool:
    def __init__(self, docs):
        self.docs = docs

    def get(self, i):
        return self.docs[i]


def _pair_inst(reasoning, p1, p2, **strata):
    return {"task_id": "ret.query_generate", "input": {"text": p1}, "parameters": {},
            "sources": [{"role": "main", "doc_id": "a", "start": 0, "end": len(p1)},
                        {"role": "reference", "doc_id": "b", "start": 0, "end": len(p2)}],
            "strata": {"reasoning": reasoning, **strata}}


def test_multi_hop_teacher_gates():
    p1 = LINKED["Národní muzeum"]
    p2 = LINKED["Josef Schulz"]
    gen = MH.MultiHopTeacher(_Pool({"b": {"text": p2}}))
    inst = _pair_inst("bridge", p1, p2, bridge_entity="Josef Schulz", mention="Josef Schulz")
    good = {"question": "Kdy se narodil architekt, který navrhl hlavní budovu Národního muzea?", "answer": "roku 1840",
            "evidence": [{"passage": 1, "quote": "navrhl architekt Josef Schulz"},
                         {"passage": 2, "quote": "se narodil roku 1840 v Praze"}]}
    t = gen.parse(inst, json.dumps(good, ensure_ascii=False))
    assert t["items"] == [good["question"]] and t["answer"] == "roku 1840" and len(t["evidence"]) == 2
    bad = [({**good, "question": "Kdy se narodil Josef Schulz?"}, "names Josef Schulz"),
           ({**good, "answer": "1818"}, "already stated in passage 1"),
           ({**good, "evidence": good["evidence"][:1]}, "no quote from passage 2"),
           ({**good, "evidence": [good["evidence"][0], {"passage": 2, "quote": "narodil se 1840"}]}, "not in passage 2"),
           ({**good, "question": "Kdy se narodil tento architekt?"}, "name things explicitly"),
           ({**good, "question": "Kdy se narodil architekt z pasáže?"}, "refer to the passages"),
           ({**good, "evidence": [{"passage": 1, "quote": "založené roku 1818"}, good["evidence"][1]]},
            "mentions Josef Schulz")]
    for out, why in bad:
        with pytest.raises(Reject, match=why):
            gen.parse(inst, json.dumps(out, ensure_ascii=False))
    with pytest.raises(Skip):
        gen.parse(inst, '{"question": null}')
    # temporal: the year arithmetic of the answer
    q1, q2 = LINKED["Horní Lhota"], LINKED["Dolní Lhota"]
    gen = MH.MultiHopTeacher(_Pool({"b": {"text": q2}}))
    inst = _pair_inst("temporal", q1, q2, entities=["Horní Lhota", "Dolní Lhota"])
    ok = {"question": "Kolik let po Horní Lhotě je poprvé zmíněna Dolní Lhota?", "answer": "72 let",
          "evidence": [{"passage": 1, "quote": "pochází z roku 1305"}, {"passage": 2, "quote": "pochází z roku 1377"}]}
    assert gen.parse(inst, json.dumps(ok, ensure_ascii=False))["answer"] == "72 let"
    with pytest.raises(Reject, match="not the difference"):
        gen.parse(inst, json.dumps({**ok, "answer": "70 let"}, ensure_ascii=False))
    for off in ("71 let", "73 let"):                       # off by one: rejected, not a note
        with pytest.raises(Reject, match="not the difference"):
            gen.parse(inst, json.dumps({**ok, "answer": off}, ensure_ascii=False))
    with pytest.raises(Reject, match="must name Dolní Lhota"):
        gen.parse(inst, json.dumps({**ok, "question": "Kolik let po Horní Lhotě vznikla druhá obec?"},
                                   ensure_ascii=False))


def test_temporal_full_dates_and_order():
    p1 = "Karel Novák je český malíř, který se narodil 20. května 1900 v Praze."
    p2 = "Jan Dvořák je český sochař, který se narodil 10. března 1950 v Brně."
    gen = MH.MultiHopTeacher(_Pool({"b": {"text": p2}}))
    inst = _pair_inst("temporal", p1, p2, entities=["Karel Novák", "Jan Dvořák"])
    ok = {"question": "O kolik let později než Karel Novák se narodil Jan Dvořák?", "answer": "50 let",
          "evidence": [{"passage": 1, "quote": "narodil 20. května 1900"}, {"passage": 2, "quote": "narodil 10. března 1950"}]}
    for good in ("50 let", "49 let"):                      # the difference of the years, or the whole years (an age)
        assert gen.parse(inst, json.dumps({**ok, "answer": good}, ensure_ascii=False))["answer"] == good
    for bad in ("48 let", "51 let"):
        with pytest.raises(Reject, match="not the difference"):
            gen.parse(inst, json.dumps({**ok, "answer": bad}, ensure_ascii=False))
    # which is older: the answer must pick the earlier year (one year in each passage's quotes)
    order = {**ok, "question": "Kdo se narodil dříve, Karel Novák, nebo Jan Dvořák?"}
    assert gen.parse(inst, json.dumps({**order, "answer": "Karel Novák"}, ensure_ascii=False))
    with pytest.raises(Reject, match="must be Karel Novák"):
        gen.parse(inst, json.dumps({**order, "answer": "Jan Dvořák"}, ensure_ascii=False))
    comp = MH.MultiHopTeacher(_Pool({"b": {"text": LINKED["Dolní Lhota"]}}))
    cinst = _pair_inst("comparison", LINKED["Horní Lhota"], LINKED["Dolní Lhota"], entities=["Horní Lhota", "Dolní Lhota"])
    c = {"question": "Která obec je starší, Horní Lhota, nebo Dolní Lhota?", "answer": "Dolní Lhota",
         "evidence": [{"passage": 1, "quote": "pochází z roku 1305"}, {"passage": 2, "quote": "pochází z roku 1377"}]}
    with pytest.raises(Reject, match="must be Horní Lhota"):
        comp.parse(cinst, json.dumps(c, ensure_ascii=False))
    assert comp.parse(cinst, json.dumps({**c, "answer": "Horní Lhota"}, ensure_ascii=False))
    younger = {**c, "question": "Která obec je mladší, Horní Lhota, nebo Dolní Lhota?"}
    assert comp.parse(cinst, json.dumps(younger, ensure_ascii=False))
    # a comparison needs a number on each side (no "which of them is X" over a shared category)
    kind = {"question": "Která obec je známá kostelem, Horní Lhota, nebo Dolní Lhota?", "answer": "Horní Lhota",
            "evidence": [{"passage": 1, "quote": "dnes je známá svým barokním kostelem"},
                         {"passage": 2, "quote": "dnes je známá rybníkem"}]}
    with pytest.raises(Reject, match="as a number"):
        comp.parse(cinst, json.dumps(kind, ensure_ascii=False))


# ----------------------------------------------------------------------------- the chain

def _passage(prompt, k):
    return prompt.split(f"PASSAGE {k}:\n<<<\n", 1)[1].split("\n>>>", 1)[0]


class PairMock:
    """The pair teacher: a fixed question per pair kind; the grounded teacher: answers only when
    both pair passages are among the shown ones."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "BOTH passages" in c:
            p1, p2 = _passage(c, 1), _passage(c, 2)
            if "BRIDGE" in c:
                assert p1 == LINKED["Národní muzeum"][:len(p1)] or "Schulz" in p1
                return json.dumps({"question": "Kdy se narodil architekt, který navrhl hlavní budovu Národního muzea?",
                                   "answer": "roku 1840",
                                   "evidence": [{"passage": 1, "quote": "navrhl architekt Josef Schulz"},
                                                {"passage": 2, "quote": "se narodil roku 1840 v Praze"}]},
                                  ensure_ascii=False)
            if "Lhota" in p1 and "Lhota" in p2:
                first = "Horní Lhota" if "Horní" in p1 else "Dolní Lhota"
                second = "Dolní Lhota" if first == "Horní Lhota" else "Horní Lhota"
                return json.dumps({"question": f"Která obec je starší, {first}, nebo {second}?", "answer": "Horní Lhota",
                                   "evidence": [{"passage": 1, "quote": re.search(r"pochází z roku \d+", p1).group(0)},
                                                {"passage": 2, "quote": re.search(r"pochází z roku \d+", p2).group(0)}]},
                                  ensure_ascii=False)
            return json.dumps({"question": None})
        if "Answer the user's question using only" in c:
            body = c.split("PASSAGES:\n", 1)[1]
            ps = dict((int(m.group(1)), m.group(2)) for m in re.finditer(r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\n\nJSON:)", body, re.S))
            if "architekt" in c.split("QUESTION: ", 1)[1].split("\n", 1)[0]:
                a = next((i for i, t in ps.items() if "navrhl architekt Josef Schulz" in t), None)
                b = next((i for i, t in ps.items() if "narodil roku 1840" in t), None)
                if a and b:
                    return json.dumps({"answer": "Josef Schulz se narodil roku 1840.",
                                       "evidence": [{"passage": a, "quote": "navrhl architekt Josef Schulz"},
                                                    {"passage": b, "quote": "se narodil roku 1840 v Praze"}]},
                                      ensure_ascii=False)
                return json.dumps({"answer": None, "evidence": []})
            a = next((i for i, t in ps.items() if "z roku 1305" in t), None)
            b = next((i for i, t in ps.items() if "z roku 1377" in t), None)
            if a and b:
                return json.dumps({"answer": "Starší je Horní Lhota.",
                                   "evidence": [{"passage": a, "quote": "pochází z roku 1305"},
                                                {"passage": b, "quote": "pochází z roku 1377"}]}, ensure_ascii=False)
            return json.dumps({"answer": None, "evidence": []})
        raise AssertionError(c[:200])


TASKS = {
    "ret.query_generate": {"n": 4, "sampler": "multi_hop_pair", "generator": "multi_hop_teacher",
                           "select": {"source": ["wikipedia"]}, "length_words": [40, 300], "pair_words": [30, 80],
                           "reasonings": {"bridge": 1, "comparison": 1},
                           "parameters": {"n_queries": 1, "style": "question", "query_intent": "multi_hop"}},
    "sem.multi_passage_qa": {"n": 6, "from_task": "ret.query_generate", "sampler": "multi_hop_from_pair",
                             "generator": "grounded_answer_teacher", "length_words": [40, 200],
                             "parameters": {"n_passages": 3, "reasoning": {"choice": {"bridge": 1, "comparison": 1}}},
                             "insufficient_share": 0.3, "retrieval_docs": 100},
}


def _chain(pool, tmp_path, reasoning):
    tasks = {"ret.query_generate": {**TASKS["ret.query_generate"], "reasonings": {reasoning: 1}},
             "sem.multi_passage_qa": {**TASKS["sem.multi_passage_qa"],
                                      "parameters": {"n_passages": 3, "reasoning": reasoning}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / reasoning
    with run.open(out, "s") as st:
        for _ in range(2):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=Mock(PairMock()))
        recs = list(st.records().values())
    return run, recs


def test_multi_hop_chain(pool, tmp_path):
    run, recs = _chain(pool, tmp_path, "bridge")
    run2, recs2 = _chain(pool, tmp_path, "comparison")
    pairs = [r for r in recs + recs2 if r["task_id"] == "ret.query_generate" and r["validation"]["status"] == "accepted"]
    assert {r["strata"]["reasoning"] for r in pairs} == {"bridge", "comparison"}
    bridge = next(r for r in pairs if r["strata"]["reasoning"] == "bridge")
    assert bridge["strata"]["bridge_entity"] == "Josef Schulz" and bridge["parameters"]["query_intent"] == "multi_hop"
    comp = next(r for r in pairs if r["strata"]["reasoning"] == "comparison")
    assert sorted(comp["strata"]["entities"]) == ["Dolní Lhota", "Horní Lhota"]
    recs = recs + recs2
    mp = [r for r in recs if r["task_id"] == "sem.multi_passage_qa"]
    acc = [r for r in mp if r["validation"]["status"] == "accepted"]
    assert acc and {r["strata"]["construction"] for r in acc} == {"complete", "missing_pair"}, \
        [(r["strata"]["construction"], r["validation"]) for r in mp]
    presenter = Presenter(CAT)
    by_id = {r["record_id"]: r for r in recs}
    for r in acc:
        rn = run if r["parameters"]["reasoning"] == "bridge" else run2
        assert check_record(r, pool, CAT, rn.generators[r["task_id"]], rn.expected_provenance()) == []
        assert r["parameters"]["reasoning"] == by_id[r["strata"]["from_record"]]["target"]["reasoning"]
        pair_ids = r["strata"]["part_ids"]
        if r["strata"]["construction"] == "complete":
            assert len(pair_ids) == 2 and set(pair_ids) <= {e["source_id"] for e in r["target"]["evidence"]}
            # the single-passage ablation ran (two more parts) and is recorded
            assert set(r["generation"]["requests"]) == {"main", "without_1", "without_2"}
            assert "ablation: without_1: null; without_2: null" in r["generation"]["notes"]
        else:
            assert len(pair_ids) == 1 and r["target"]["answerable"] is False
            if r["parameters"]["reasoning"] == "bridge":            # the description of B is the removed passage
                assert not any("narodil roku 1840" in t for t in r["input"]["passages"].values())
        assert presenter.example(r, epoch=0) is not None
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k
    # pair records are intermediate: never presented as ret.query_generate
    assert presenter.example(bridge, epoch=0) is None


def test_grounded_agreement_skips():
    gen = GroundedAnswerTeacher(None)
    gen.records = {"p": {"target": {"answer": "roku 1840"}}}
    ps = {"kA": "Budovu navrhl architekt Josef Schulz.", "kB": "Josef Schulz se narodil roku 1840.", "kC": "Jiný text."}

    def inst(cons, parts):
        return {"task_id": "sem.multi_passage_qa", "input": {"question": "Kdy se narodil architekt budovy?", "passages": ps},
                "parameters": {"reasoning": "bridge", "n_passages": 3},
                "strata": {"construction": cons, "from_record": "p", "part_ids": parts}}
    both = {"answer": "roku 1840", "evidence": [{"passage": 1, "quote": "navrhl architekt Josef Schulz"},
                                                {"passage": 2, "quote": "se narodil roku 1840"}]}
    assert gen.parse(inst("complete", ["kA", "kB"]), json.dumps(both, ensure_ascii=False))["answerable"]
    with pytest.raises(Skip, match="not both"):
        gen.parse(inst("complete", ["kA", "kB"]), json.dumps({**both, "evidence": both["evidence"][1:]}, ensure_ascii=False))
    with pytest.raises(Skip, match="disagrees"):
        gen.parse(inst("complete", ["kA", "kB"]), json.dumps({**both, "answer": "roku 1841"}, ensure_ascii=False))
    with pytest.raises(Skip, match="missing_pair answered"):
        gen.parse(inst("missing_pair", ["kA"]), json.dumps(both, ensure_ascii=False))
    assert gen.parse(inst("missing_pair", ["kA"]), json.dumps({"answer": None, "evidence": []}))["answerable"] is False


def test_grounded_ablation():
    gen = GroundedAnswerTeacher(None)
    gen.records = {"p": {"target": {"answer": "roku 1840"}}}
    ps = {"kA": "Budovu navrhl architekt Josef Schulz.", "kB": "Josef Schulz se narodil roku 1840.", "kC": "Jiný text."}
    inst = {"task_id": "sem.multi_passage_qa", "input": {"question": "Kdy se narodil architekt budovy?", "passages": ps},
            "parameters": {"reasoning": "bridge", "n_passages": 3},
            "strata": {"construction": "complete", "from_record": "p", "part_ids": ["kA", "kB"]}}
    reqs = gen.requests(inst)
    assert set(reqs) == {"main", "without_1", "without_2"}
    assert "architekt Josef Schulz" not in reqs["without_1"]["messages"][1]["content"]
    assert "roku 1840" not in reqs["without_2"]["messages"][1]["content"]
    assert set(gen.requests({**inst, "strata": {**inst["strata"], "construction": "missing_pair",
                                                 "part_ids": ["kA"]}})) == {"main"}
    main = gen.parse_part(inst, "main", json.dumps({"answer": "roku 1840", "evidence": [
        {"passage": 1, "quote": "navrhl architekt Josef Schulz"}, {"passage": 2, "quote": "se narodil roku 1840"}]},
        ensure_ascii=False))
    null = gen.parse_part(inst, "without_1", '{"answer": null, "evidence": []}')
    # without passage kB the shown passages are kA, kC: passage 1 is kA
    same = gen.parse_part(inst, "without_2", json.dumps({"answer": "Narodil se roku 1840.", "evidence": [
        {"passage": 1, "quote": "navrhl architekt Josef Schulz"}]}, ensure_ascii=False))
    other = gen.parse_part(inst, "without_2", json.dumps({"answer": "roku 1850", "evidence": [
        {"passage": 1, "quote": "navrhl architekt Josef Schulz"}]}, ensure_ascii=False))
    gen.take_notes()
    with pytest.raises(Skip, match="one passage suffices"):
        gen.combine(inst, {"main": main, "without_1": null, "without_2": same})
    assert gen.combine(inst, {"main": main, "without_1": null, "without_2": other}) == main
    notes = gen.take_notes()
    assert notes and notes[0].startswith("ablation: without_1: null; without_2: a different answer")


# ----------------------------------------------------------------------------- iterative search

class IterativeMock(PairMock):
    """The pair teacher as PairMock; the next search step: answer when both facts are shown, else
    search for Josef Schulz (named in a shown passage) or, with nothing found, reformulate; once
    it repeats the question (a failure the route must skip)."""

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "You have already searched" not in c:
            return super().__call__(req, attempt)
        body = c.split("PASSAGES:\n", 1)[1]
        q = c.split("QUERY: ", 1)[1].split("\n", 1)[0]
        if ("navrhl architekt Josef Schulz" in body and "narodil roku 1840" in body) or \
                ("z roku 1305" in body and "z roku 1377" in body):
            return json.dumps({"rozhodnuti": "odpovědět", "dotaz": None, "otazka": None, "duvod": "Vše nalezeno."},
                              ensure_ascii=False)
        if "Josef Schulz" in body:
            dotaz = "Josef Schulz architekt narození"
        elif "z roku 1305" in body:
            dotaz = "Dolní Lhota první zmínka"
        elif "z roku 1377" in body:
            dotaz = "Horní Lhota první zmínka"
        else:
            dotaz = q
        return json.dumps({"rozhodnuti": "hledat dál", "dotaz": dotaz, "otazka": None, "duvod": "Chybí údaj."},
                          ensure_ascii=False)


def test_iterative_search(pool, tmp_path):
    tasks = {"ret.query_generate": {**TASKS["ret.query_generate"], "reasonings": {"bridge": 1, "comparison": 1}},
             "ret.evidence_sufficiency": {"n": 8, "from_task": "ret.query_generate", "route": "iterative",
                                          "sampler": "iterative_from_pair", "generator": "iterative_search_teacher",
                                          "length_words": [40, 150], "parameters": {"n_passages": 3},
                                          "steps": {"found_first": 1, "found_both": 1, "nothing": 1},
                                          "retrieval_docs": 100,
                                          "retrieval_check": {"k": 3, "background": 100, "words": [10, 80]}}}
    recs = []
    for seed in (0, 1, 2):
        run = Run(config(tasks, seed=seed), pool, CAT)
        out = tmp_path / f"it{seed}"
        with run.open(out, "s") as st:
            for _ in range(2):
                run.sample(st)
                run.teacher_run(st, out / "teacher", send=Mock(IterativeMock()))
            rs = [r for r in st.records().values() if r["task_id"] == "ret.evidence_sufficiency"]
        presenter = Presenter(CAT)
        for r in rs:
            if r["validation"]["status"] == "accepted":
                assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
                ex = presenter.example(r, epoch=0)
                assert ex is not None and r["input"]["searches"] in ex["messages"][0]["content"]
        recs += rs
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    steps = {r["strata"]["step"] for r in acc}
    assert {"found_first", "found_both"} <= steps, [(r["strata"]["step"], r["validation"]) for r in recs]
    for r in acc:
        d = r["target"]["records"][0]
        if r["strata"]["step"] == "found_both":
            assert d["rozhodnuti"] == "odpovědět" and r["input"]["searches"].count("\n") == 1
        else:
            assert d["rozhodnuti"] == "hledat dál" and MH.names(d["dotaz"], r["strata"]["missing_entity"])
            assert any(n.startswith("retrieval: follow-up query rank") for n in r["generation"]["notes"])
    # nothing found: the mock repeats the question, which the route skips
    nothing = [r for r in recs if r["strata"]["step"] == "nothing"]
    assert all(r["validation"]["status"] == "skipped" for r in nothing)
    assert any("repeats an issued query" in p for r in nothing for p in r["validation"].get("problems") or [])


# ----------------------------------------------------------------------------- ret.query_expansion inflected_forms

from test_gen_det import accepted, run_tasks                              # noqa: E402
from test_gen_inflect_derivation import _udoc, lx                         # noqa: E402,F401


def test_expansion_inflected_forms(lx, tmp_path):
    from czech_gen.rag.expansion import inflected_forms
    w = [["A", ["nový"]], ["N", ["zákon"]]]
    forms = inflected_forms(w, "noun_phrase")
    # every standard form ("-" and "1" variants: the genitive zákonu too), paradigm order, no base, no vocative
    assert forms[:3] == ["nového zákona", "nového zákonu", "novému zákonu"]
    assert "nový zákon" not in forms and "nový zákone" not in forms and forms[-1] == "novými zákony"
    assert len(forms) == len(set(forms))
    assert inflected_forms([["N", ["Praha_;G"]]], "proper_name") == ["Prahy", "Praze", "Prahu", "Prahou"]
    docs = [_udoc(500 + k, g) for k, g in enumerate([["i1"], ["i4"], ["i1", "i4"]] * 5)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tid = "ret.query_expansion"
    tasks = {tid: {"n": 8, "route": "morfflex", "sampler": "expansion_inflect_ud",
                   "generator": "expansion_inflect_morfflex", "length_words": [1, 3],
                   "parameters": {"expansion_type": "inflected_forms", "max_items": 15}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and not gen[tid].get("rejected"), (sample, gen)
    presenter = Presenter(CAT)
    g = run.generators[tid]
    assert {r["input"]["query"] for r in acc} <= {"nový zákon", "Praha"}
    for r in acc:
        assert check_record(r, pool, CAT, g, run.expected_provenance()) == []
        assert r["target"]["items"] == inflected_forms(r["strata"]["inflect"]["words"], r["strata"]["inflect"]["pos"])
        ex = presenter.example(r, epoch=0)
        assert ex is not None and "nejvýše" not in ex["messages"][0]["content"]      # max_items is not stated
        assert g.validate(r, {**r["target"], "items": r["target"]["items"][1:]})


def test_lead_retriever(pool):
    ret = MH.LeadRetriever(pool, 100, (10, 80))
    target = LINKED["Josef Schulz"]
    schulz = next(d["id"] for d in pool.docs() if d.get("title") == "Josef Schulz")
    assert ret.rank("Josef Schulz architekt", target, {schulz}, []) == 1          # its own lead excluded
    # a query without any of the target's terms ranks it last
    assert ret.rank("rybník mlýn potok", target, set(), []) > len(ret.leads)
    gen = MH.IterativeSearchTeacher(pool)
    src = [{"role": "context", "field": "query@context", "doc_id": d["id"], "start": 0, "end": len(d["text"])}
           for d in pool.docs() if d.get("title") in ("Národní muzeum", "Josef Schulz")]
    shown = src[0] if "muzeum" in pool.get(src[0]["doc_id"])["text"][:20] else src[1]
    inst = {"input": {"query": "Kdy se narodil architekt Národního muzea?",
                      "passages": {"k1": pool.get(shown["doc_id"])["text"]}},
            "sources": src + [{**shown, "role": "candidate", "field": "passages.k1"}],
            "strata": {"step": "found_first", "retrieval_check": {"k": 1, "background": 100, "words": [10, 80]}}}
    gen._retrieval(inst, "Josef Schulz architekt")
    assert gen.take_notes()[0].startswith("retrieval: follow-up query rank 1")
    with pytest.raises(Skip, match="ranks the missing passage"):
        gen._retrieval(inst, "rybník mlýn potok")
