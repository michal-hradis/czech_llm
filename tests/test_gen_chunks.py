"""Text chunking from natural document structure (#171): paragraph and section detection, chunk
sizes, seg.chunk_boundaries, natural Wikipedia sections of seg.topic_segment, prose-only paragraphs
of seg.split. Invented text only."""

from __future__ import annotations

import gen_corpus
import pytest

from czech_gen.det import chunks as C
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha, accepted, run_tasks, task

P = ["Obec {k} vznikla na místě starého dvora u brodu přes řeku. První osadníci přišli z hor a postavili chalupy.",
     "Brzy nato byl v obci {k} postaven velký mlýn. Mlynář platil vrchnosti každý rok nájem v obilí.",
     "Škola byla zřízena až po roce 1850. Učitel vyučoval v jediné místnosti všechny děti z obce {k}.",
     "Spolek dobrovolných hasičů byl založen roku 1885. Jeho členové koupili první ruční stříkačku ze sbírky {k}."]
MORE = [" Kronika obce o tom vypráví jen stručně a bez podrobností, které by čtenáře jistě zajímaly nejvíce ze všeho.",
        " Starý mlynář si prý každé ráno zpíval, když otevíral stavidla a pouštěl vodu na dřevěné kolo pod okny.",
        " V zimě si děti nosily do školy polena, aby bylo čím topit, a v létě chodily pomáhat rodičům na pole.",
        " Při velkém požáru zachránili kostel i faru, za což jim obec poděkovala slavnostním obědem na radnici."]
P = [a + b for a, b in zip(P, MORE)]

THIRD = ("Most přes řeku byl postaven z kamene po velké povodni. Stavba trvala tři roky a pracovali na ní "
         "zedníci z celého okolí, kterým obec platila z výnosu lesů.")


def article(k: int) -> str:
    p = [x.format(k=k) for x in P]
    return (f"Lhota {k} je obec v údolí řeky Bělé. Leží asi deset kilometrů od města.\n\nHistorie\n{p[0]}\n\n{p[1]}\n\n{THIRD}\n\n"
            f"Školství\n{p[2]}\n\nSpolky\n\nHasiči\n{p[3]}\n\nPartnerská města\nDrážďany\nVratislav\nLinec\n\n"
            f"Literatura\nNovák, Jan: Dějiny obce. Praha 1932.")


@pytest.fixture
def pool():
    docs = []
    for i in range(12):
        d = gen_corpus._doc(700 + i, "train", source="wikipedia", period="2010+", year=2023, genre="encyclopedic",
                            text_origin="born_digital")
        docs.append(_with_sha({**d, "text": article(i)}))
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_prose_is_told_from_headings_lists_and_joined_paragraphs():
    assert C.prose_line(P[0]) and C.prose_line("„Přijdu zítra,“ řekl a zavřel za sebou dveře domu.")
    for t in ("Historie", "1968 státní vyznamenání Za vynikající práci", "a pokračuje malým písmenem na dalším řádku textu.",
              "Praha | 1200 | 1300 | tabulka s více sloupci a tečkou."):
        assert not C.prose_line(t), t
    wrapped = "Obec vznikla na místě starého dvora u brodu přes řeku,\nkde se odedávna scházeli kupci z hor a z nížin.\nBylo to dávno."
    assert C.prose_block(wrapped)
    assert not C.prose_block("Historie\n" + P[0]) and not C.prose_block(P[0] + "\n" + P[1])


def test_wikipedia_sections():
    t = article(1)
    s = C.wikipedia_sections(t)
    heads = [t[x["head"][0]:x["head"][1]] for x in s if x]
    assert heads == ["Historie", "Školství", "Spolky"]           # a heading with its subheading: the first one
    assert [len(x["body"]) for x in s if x] == [3, 1, 1] and s[0] is None and s[-1] is None   # the list of towns


def test_choose_breaks():
    assert C.choose_breaks([50, 50, 50, 50], 100) == [2]
    assert C.choose_breaks([100, 100, 100], 100) == [1, 2]
    assert C.choose_breaks([300, 20, 30, 300], 300) in ([1, 3], [1], [2], [3], [1, 2]) and C.choose_breaks([80], 100) == []


@pytest.mark.parametrize("level,unit,size", [("section", "sentence", "free"), ("section", "paragraph", "free"),
                                             ("section", "line", "free"), ("paragraph", "sentence", "free"),
                                             ("paragraph", "line", "free"), ("section", "sentence", "100")])
def test_chunk_boundaries(pool, tmp_path, level, unit, size):
    tid = "seg.chunk_boundaries"
    spec = task(tid, 5, length_words=[60, 400], single_share=0.0,
                parameters={"level": level, "unit": unit, "chunk_words": size})
    run, _, gen, recs = run_tasks(pool, tmp_path, spec)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0
    pres = Presenter(CAT)
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
        items, sel = r["input"]["items"], r["target"]["selected"]
        starts = [items[x] for x in sel]
        first = ("Škola byla", "Spolek dobro") if level == "section" else ("Brzy nato", "Most přes", "Škola byla", "Spolek dobro")
        assert starts and all(s.startswith(first) for s in starts)
        if size == "free":
            assert len(sel) == len(r["strata"]["chunking"]["groups"]) - 1
        assert not any(h in v.split("\n") for v in items.values() for h in ("Historie", "Školství", "Hasiči"))
        e = pres.example(r, seed=0, epoch=0)
        assert e is not None
        n = [list(items).index(x) + 1 for x in sel]          # numbered from 1, in document order
        answer = e["messages"][-1]["content"]
        assert answer in (", ".join(map(str, n)), str([str(x) for x in n]).replace("'", '"')), answer


def test_a_single_section_has_no_boundary(pool, tmp_path):
    tid = "seg.chunk_boundaries"
    run, _, _, recs = run_tasks(pool, tmp_path, task(tid, 4, length_words=[60, 400], single_share=1.0,
                                                     parameters={"level": "section", "unit": "sentence", "chunk_words": "free"}))
    acc = accepted(recs, tid)
    assert acc and all(r["target"]["selected"] == [] for r in acc)


def test_natural_topic_sections(pool, tmp_path):
    tid = "seg.topic_segment"
    run, _, _, recs = run_tasks(pool, tmp_path, task(tid, 4, sampler="topic_sections", generator="topic_segments",
                                                     length_words=[100, 400], synthetic_share=0, single_share=0,
                                                     parameters={"titles": "original"}))
    acc = accepted(recs, tid)
    assert acc
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
        assert set(r["target"]["titles"]) <= {"Historie", "Školství", "Spolky"} and len(r["target"]["titles"]) >= 2


def test_paragraph_split_has_only_prose(pool, tmp_path):
    tid = "seg.split"
    run, _, _, recs = run_tasks(pool, tmp_path, task(tid, 6, length_words=[20, 300], n_segments=[2, 2],
                                                     parameters={"unit": "paragraph", "input_layout": "single_line"}))
    acc = accepted(recs, tid)
    assert acc and all(C.prose_line(s) for r in acc for s in r["target"]["segments"])
