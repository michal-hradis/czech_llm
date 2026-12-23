"""Document segmentation with known boundaries (#34): seg.topic_segment (removed Wikisource
headings, synthetic multi-document pages, teacher titles), seg.section_type (markup block types)
and seg.article_split (synthetic OCR pages). Invented text only; mock teacher."""

from __future__ import annotations

import json
import random
import re

import pytest

import gen_corpus
from czech_gen import transforms
from czech_gen.det import sections as S
from czech_gen.det import structure
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings
from czech_gen.run import Run
from czech_gen.teacher_ext.topics import title_problems
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha, accepted, run_tasks, task
from test_teacher_gen import Mock, config

SECTIONS = [
    ("I. Založení obce", ["Obec vznikla na místě starého dvora u brodu přes řeku. První osadníci přišli z hor "
                          "a postavili dřevěné chalupy podél cesty.",
                          "Brzy nato byl postaven mlýn. Mlynář platil vrchnosti nájem v obilí."]),
    ("Škola a knihovna", ["Škola byla zřízena až po roce 1850. Učitel vyučoval v jediné místnosti všechny děti "
                          "obce."]),
    ("Obsah", ["Tento oddíl obsahuje přehled kapitol. Slouží jen k orientaci."]),
    ("Hasičský spolek", ["Spolek dobrovolných hasičů byl založen roku 1885. Jeho členové koupili první "
                         "ruční stříkačku ze sbírky.",
                         "Při velkém požáru roku 1890 zachránili hasiči kostel. Obec jim poděkovala."]),
    ("Pověsti z okolí", ["O studánce pod lesem se vypráví, že v ní žila víla. Kdo se z ní napil o půlnoci, "
                         "uzdravil se."]),
]

BLOCKS = [("heading", "Zápis ze schůze"), ("paragraph", "Schůze se konala v sobotu večer v hostinci. Přítomno "
                                                        "bylo dvanáct členů výboru."),
          ("item_bullet", "zpráva jednatele,"), ("item_bullet", "zpráva pokladníka,"),
          ("item_bullet", "volné návrhy."), ("heading", "Usnesení"),
          ("paragraph", "Výbor schválil koupi nové stříkačky. Peníze se vyberou sbírkou.")]


def _extra(k: int, n: int = 4) -> str:
    return " ".join(gen_corpus.SENTENCES[(k * 3 + i) % len(gen_corpus.SENTENCES)] for i in range(n))


def _page(sections, k: int | None) -> tuple[str, list]:
    """A Wikisource-like page (headings on their own line, paragraphs one a line) and its line map."""
    lines, marked, pos = [], [], 0
    for h, pars in sections:
        h = h.replace("obce", f"obce {k}") if k else h
        pars = [p + " " + _extra(k + j) for j, p in enumerate(pars)] if k is not None else pars
        for t, kind in [(h, "heading")] + [(p, None) for p in pars]:
            if kind:
                marked.append([pos, pos + len(t), kind])
            lines.append(t)
            pos += len(t) + 1
    return "\n".join(lines), marked


def _blocks_page(k: int) -> tuple[str, list]:
    lines, marked, pos = [], [], 0
    for kind, t in BLOCKS:
        t = t.replace("v sobotu", ["v sobotu", "v neděli", "v pátek", "ve středu"][k % 4])
        if kind == "paragraph":
            t += " " + _extra(k)
        if kind != "paragraph":
            marked.append([pos, pos + len(t), kind])
        lines.append(t)
        pos += len(t) + 1
    return "\n".join(lines), marked


def _ocr_doc(i: int) -> dict:
    """A periodical OCR page of invented text, one sentence a printed line."""
    d = gen_corpus._doc(i, "train", source="semant", period="1900-1944", year=1910, genre="periodical",
                        text_origin="ocr")
    sents = gen_corpus.SENTENCES[i % 7:] + gen_corpus.SENTENCES[:i % 7]
    d["text"] = "\n".join(sents)
    return _with_sha(d)


def _docs() -> tuple[list[dict], dict]:
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    index = {}
    for i in range(8):
        d = gen_corpus._doc(500 + i, "train", source="wikisource", period="1900-1944", year=1925,
                            genre="nonfiction", text_origin="transcription")
        d["text"], index[d["id"]] = _page(SECTIONS, i)
        docs.append(_with_sha(d))
    for i in range(8):
        d = gen_corpus._doc(520 + i, "train", source="wikisource", period="1900-1944", year=1925,
                            genre="administrative", text_origin="transcription")
        d["text"], index[d["id"]] = _blocks_page(i)
        docs.append(_with_sha(d))
    docs += [_ocr_doc(540 + i) for i in range(10)]
    return docs, index


@pytest.fixture
def pool():
    docs, index = _docs()
    p = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    p._structure_memo = index
    return p


def _check(pool, run, recs, tid, gen=None):
    acc = accepted(recs, tid)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == [], r["record_id"]
        assert any(why is None for why in applicable_renderings(r, CAT).values())
        for epoch in range(3):
            assert pres.example(r, seed=0, epoch=epoch) is not None
    return acc


# ----------------------------------------------------------------------------- helpers

def test_topical_titles():
    assert S.topical_title("II. Škola a knihovna.", 8) == "Škola a knihovna"
    assert S.topical_title("§ 4 Povinnosti členů", 8) == "Povinnosti členů"
    for h in ("I.", "Článek 3", "Obsah", "Poznámky", "12.", "Kapitola IV"):
        assert S.topical_title(h, 8) is None, h
    assert S.topical_title("O tom, jak se v obci stavěl nový kamenný most přes řeku", 8) is None   # too long


def test_join_spans_and_prefix_transforms():
    raw = "První  odstavec\nzalomený.\nDruhý."
    out = transforms.apply("join_spans", raw, {"spans": [[0, 25], [26, 32]], "seps": [" "], "collapse": True})
    assert out == "První odstavec zalomený. Druhý."
    assert transforms.apply("prefix", "položka", {"prefix": "• "}) == "• položka"


def test_prose_blocks_join_wrapped_prose_but_not_verse():
    prose = ("Tento odstavec je zalomený do několika dlouhých řádků, jak bývá\n"
             "v přepisech starších tisků zvykem, a čte se jako souvislá próza.")
    verse = "Kde domov můj,\nkde domov můj,\nvoda hučí po lučinách."
    assert S.prose_blocks(prose, []) == [[0, len(prose), "paragraph"]]
    assert S.prose_blocks(verse, []) == [None]


def test_section_runs_skip_nontopical_sections():
    text, marked = _page(SECTIONS, None)
    runs = S.section_runs(text, marked, 8)
    assert [[t for _s, t in r] for r in runs] == [["Založení obce", "Škola a knihovna"],
                                                   ["Hasičský spolek", "Pověsti z okolí"]]


def test_check_segments():
    text = "Ab cd.\nEf gh.\nIj."
    assert S.check_segments(text, ["Ab cd.", "Ef gh.\nIj."]) == []
    assert S.check_segments(text, ["Ab cd.", "Ef gh."]) == ["the segments do not cover the input"]
    assert S.check_segments(text, ["Ab cd.", "Ij."]) == ["segment 2 is not the next part of the input"]


def test_title_gates():
    secs = ["Obec vznikla u brodu.", "Škola byla zřízena."]
    assert title_problems(["Založení obce", "Škola"], 2, secs) == []
    assert any("exactly 2" in p for p in title_problems(["Založení obce"], 2, secs))
    assert any("final period" in p for p in title_problems(["Založení obce.", "Škola"], 2, secs))
    assert any("capital" in p for p in title_problems(["ZALOŽENÍ OBCE", "Škola"], 2, secs))
    assert any("same" in p for p in title_problems(["Škola", "škola"], 2, secs))
    assert any("words" in p for p in title_problems(["O " + "velmi " * 8 + "dlouhém nadpisu", "Škola"], 2, secs))


# ----------------------------------------------------------------------------- records

TOPIC = {"length_words": [100, 600], "n_sections": [2, 3], "single_share": 0.0,
         "parameters": {"titles": {"choice": {"none": 1, "original": 1}},
                        "n_segments": {"choice": {"free": 1, "given": 1}},
                        "paragraph_breaks": {"choice": {"kept": 1, "removed": 1}}}}


def test_topic_segment_records(pool, tmp_path):
    tid = "seg.topic_segment"
    run, sample, gen, recs = run_tasks(pool, tmp_path, task(tid, 12, **TOPIC))
    acc = _check(pool, run, recs, tid)
    assert len(acc) >= 6 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    routes = {r["derived"][0]["kind"] for r in acc}
    assert "transform" in routes                                  # removed Wikisource headings
    for r in acc:
        t, p = r["target"], r["parameters"]
        assert len(t["segments"]) == p["n_sections"]
        assert "Obsah" not in r["input"]["text"] and "Tento oddíl" not in r["input"]["text"]
        if p["titles"] == "original":
            assert all(x in {"Škola a knihovna", "Hasičský spolek", "Pověsti z okolí"}
                       or x.startswith("Založení obce") for x in t["titles"])
        else:
            assert t["titles"] is None
        if p["paragraph_breaks"] == "removed":
            assert "\n" not in r["input"]["text"]
    r = acc[0]
    bad = dict(r["target"], segments=r["target"]["segments"][:-1])
    assert run.generators[tid].validate(r, bad)
    # n_segments=given states the number of sections, never anything else about the answer
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    given = [r for r in acc if r["parameters"]["n_segments"] == "given"]
    assert given
    for r in given:
        prompt = pres.example(r, seed=0, epoch=0)["messages"][0]["content"]
        assert str(r["parameters"]["n_sections"]) in prompt


def test_topic_segment_synthetic_route(pool, tmp_path):
    tid = "seg.topic_segment"
    spec = dict(TOPIC, mixture={"by": "source", "weights": {"wikipedia": 1}},
                parameters=dict(TOPIC["parameters"], titles={"choice": {"none": 1}}))
    run, sample, gen, recs = run_tasks(pool, tmp_path, task(tid, 6, **spec))
    acc = _check(pool, run, recs, tid)
    assert acc, sample[tid]
    for r in acc:
        assert r["derived"][0]["kind"] == "generated"
        docs = [s["doc_id"] for s in r["sources"]]
        assert len({pool.get(d)["component"] for d in docs}) == len(r["target"]["segments"])


def _titles_teacher(req, attempt):
    body = req["messages"][1]["content"].split("SECTIONS:\n", 1)[1]
    n = len(re.findall(r"^\[\d+\]$", body, re.M))
    return json.dumps({"headings": [f"Téma číslo {k}" for k in range(1, n + 1)]}, ensure_ascii=False)


def test_topic_titles_teacher(pool, tmp_path):
    tid = "seg.topic_segment"
    spec = dict(TOPIC, sampler="topic_sections", generator="topic_titles_teacher",
                parameters=dict(TOPIC["parameters"], titles={"choice": {"generated": 2, "none": 1}}))
    run = Run(config({tid: dict(spec, n=8)}), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(_titles_teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", send=mock)
        recs = {r["record_id"]: r for r in st.records().values()}
    acc = _check(pool, run, recs, tid)
    gen_recs = [r for r in acc if r["parameters"]["titles"] == "generated"]
    assert gen_recs and len(mock.calls) == len(gen_recs), rep
    for r in gen_recs:
        assert r["target"]["titles"] == [f"Téma číslo {k}" for k in range(1, len(r["target"]["segments"]) + 1)]
        bad = dict(r["target"], titles=r["target"]["titles"][:-1])
        assert run.generators[tid].validate(r, bad)
    assert all(r["target"]["titles"] is None for r in acc if r["parameters"]["titles"] == "none")


def test_section_type_records(pool, tmp_path):
    tid = "seg.section_type"
    spec = {"length_words": [60, 400], "omit_share": 0.5, "plain_share": 0.0,
            "parameters": {"label_set_kind": {"choice": {"default_pool_subset": 1, "user_defined": 1}}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, task(tid, 10, **spec))
    acc = _check(pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    omitted = 0
    for r in acc:
        recipe = next(d for d in r["derived"] if d["field"] == "label_set")["recipe"]
        names = set(r["target"]["label_set"])
        assert S.OTHER in names
        for iid, (lab,) in r["target"]["per_item"].items():
            kind = recipe["kinds"][iid]
            assert lab == (S.OTHER if kind in recipe["omitted"] else recipe["labels"][kind])
            text = r["input"]["blocks"][iid]
            assert (kind == "item") == text.startswith("• ")
        omitted += bool(recipe["omitted"])
    assert omitted
    r = acc[0]
    iid = next(iter(r["target"]["per_item"]))
    bad = dict(r["target"], per_item=dict(r["target"]["per_item"], **{iid: ["neexistující"]}))
    assert run.generators[tid].validate(r, bad)


def test_article_split_records(pool, tmp_path):
    tid = "seg.article_split"
    spec = {"length_words": [100, 600], "single_share": 0.0, "n_fragments": [2, 4],
            "parameters": {"include_ads": {"choice": {True: 1, False: 1}}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, task(tid, 10, **spec))
    acc = _check(pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    for r in acc:
        segs = r["target"]["segments"]
        assert "\n".join(segs) == r["input"]["text"]
        assert len({pool.get(s["doc_id"])["component"] for s in r["sources"]}) == len(segs) >= 2
    r = acc[0]
    merged = ["\n".join(r["target"]["segments"][:2])] + r["target"]["segments"][2:]
    assert run.generators[tid].validate(r, dict(r["target"], segments=merged))


def test_page_fragments_skip_separators():
    d = _ocr_doc(600)
    lines = d["text"].split("\n")
    d["text"] = "\n".join(lines[:6] + ["* * *"] + lines[6:])
    rng = random.Random(0)
    for _ in range(30):
        span = S._fragment(d, rng, 8, False, False)
        if span:
            assert "* * *" not in d["text"][span[0]:span[1]]


def test_topic_target_rejects_original_titles_on_synthetic_pages(pool, tmp_path):
    tid = "seg.topic_segment"
    spec = dict(TOPIC, mixture={"by": "source", "weights": {"wikipedia": 1}},
                parameters=dict(TOPIC["parameters"], titles={"choice": {"none": 1}}))
    run, _s, _g, recs = run_tasks(pool, tmp_path, task(tid, 3, **spec))
    r = accepted(recs, tid)[0]
    inst = dict(r, parameters=dict(r["parameters"], titles="original"))
    with pytest.raises(Reject):
        S.topic_target(pool, inst)


def test_structure_index_is_untouched(pool):
    assert structure.structure_index(pool) is pool._structure_memo
