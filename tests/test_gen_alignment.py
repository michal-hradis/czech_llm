"""Monolingual unit alignment and original-continuation selection (#28)."""

from __future__ import annotations

import random

import pytest

import gen_corpus
from czech_gen.det import alignment as A
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task

TEXT = "Rada se sešla v pondělí. Projednala opravu mostu, který poškodila povodeň. Starosta navrhl, aby práce začaly v létě."


def _src(field, a, b, doc="d1", role="main"):
    return {"field": field, "doc_id": doc, "start": a, "end": b, "role": role}


def test_clause_split_and_lines():
    s = (25, 74)
    assert TEXT[s[0]:s[1]] == "Projednala opravu mostu, který poškodila povodeň."
    (a1, b1), (a2, b2) = A.clause_split(TEXT, s)
    assert TEXT[a1:b1] == "Projednala opravu mostu," and TEXT[a2:b2] == "který poškodila povodeň."
    assert A.clause_split(TEXT, (0, 24)) is None            # no clause boundary
    lines = A.line_units(TEXT, (0, len(TEXT)), 30)
    assert all(len(TEXT[a:b]) <= 30 or " " not in TEXT[a:b] for a, b in lines)
    assert " ".join(TEXT[a:b] for a, b in lines) == TEXT


def test_resegment_changes_something():
    spans = [(0, 24), (25, 74), (75, len(TEXT))]
    for seed in range(20):
        out = A.resegment(TEXT, spans, random.Random(seed))
        assert out != spans
        assert "".join(TEXT[a:b] for a, b in out).replace(" ", "") == TEXT.replace(" ", "")


def test_alignment_pairs_from_spans():
    sources = [_src("left.1", 0, 24), _src("left.2", 25, 74), _src("left.3", 75, 116),
               _src("right.A", 75, 116), _src("right.B", 0, 49), _src("right.C", 50, 74),
               _src("right.D", 3, 20, doc="other", role="distractor")]
    assert A.alignment_pairs(sources) == [["1", "B"], ["2", "B"], ["2", "C"], ["3", "A"], [None, "D"]]
    left_out = [s for s in sources if s["field"] != "right.A"]
    assert ["3", None] in A.alignment_pairs(left_out)


def test_continuation_of():
    sources = [_src("text", 0, 49), _src("candidates.k1", 50, 74, role="candidate"),
               _src("candidates.k2", 75, 116, role="distractor"),
               _src("candidates.k3", 0, 20, doc="other", role="distractor")]
    assert A.continuation_of(sources) == ["k1"]
    assert A.continuation_of([s for s in sources if s["field"] != "candidates.k1"]) == []


@pytest.fixture
def prose_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _check(pool, run, recs, tid):
    acc = accepted(recs, tid)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
        assert any(why is None for why in applicable_renderings(r, CAT).values())
        assert pres.example(r, seed=0, epoch=0) is not None
    return acc


def test_unit_align_records(prose_pool, tmp_path):
    tid = "seg.unit_align"
    tasks = task(tid, 16, length_words=[20, 400],
                 parameters={"segmentation": {"choice": {"same": 1, "resegmented": 1, "lines": 1}},
                             "noise": {"choice": {"none": 1, "ocr": 1, "diacritics": 1}},
                             "reordered": {"choice": {True: 1, False: 1}},
                             "allow_unaligned": {"choice": {True: 2, False: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = _check(prose_pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    for r in acc:
        p = r["parameters"]
        assert not (p["segmentation"] == "same" and p["noise"] == "none" and not p["reordered"]
                    and not p["allow_unaligned"])
        pairs = r["target"]["pairs"]
        if not p["allow_unaligned"]:
            assert all(a is not None and b is not None for a, b in pairs)
    r = next(r for r in acc if len(r["target"]["pairs"]) > 1)
    bad = dict(r["target"], pairs=r["target"]["pairs"][1:])
    assert run.generators[tid].validate(r, bad)
    # a unit of another document that reads exactly like a unit of version 1 is rejected
    r = next(r for r in acc if any(s["role"] == "distractor" for s in r["sources"]))
    fid = next(s["field"].split(".", 1)[1] for s in r["sources"] if s["role"] == "distractor")
    clash = dict(r, input=dict(r["input"], right=dict(r["input"]["right"], **{fid: " " + r["input"]["left"]["1"]})))
    assert any("reads exactly like" in x for x in run.generators[tid].validate(clash, r["target"]))


def test_continuation_records(prose_pool, tmp_path):
    tid = "seg.continuation_select"
    tasks = task(tid, 16, length_words=[30, 500], none_share=0.3,
                 parameters={"distractors": {"choice": {"other_documents": 1, "same_document": 1, "mixed": 1}},
                             "may_be_none": {"choice": {True: 2, False: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = _check(prose_pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    for r in acc:
        assert len(r["input"]["candidates"]) == r["parameters"]["n_candidates"]
        assert len(r["target"]["selected"]) <= 1
        if not r["parameters"]["may_be_none"]:
            assert r["target"]["selected"]
        # the same capitalization rule for the original continuation and the distractors
        assert all(t[:1].isupper() for t in r["input"]["candidates"].values())
    r = next(r for r in acc if r["target"]["selected"])
    other = next(k for k in r["input"]["candidates"] if k not in r["target"]["selected"])
    assert run.generators[tid].validate(r, {"selected": [other]})
    # the presented instruction never presupposes that the continuation is among the candidates
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    nones = [r for r in acc if r["parameters"]["may_be_none"]]
    assert any(not r["target"]["selected"] for r in nones)
    for r in nones:
        for epoch in range(6):
            prompt = pres.example(r, seed=0, epoch=epoch)["messages"][0]["content"]
            assert "pokračuje jednou z" not in prompt
            assert "nemusí" in prompt or "není" in prompt, prompt
    # the stated clause is decided by the parameter, never by the actual answer
    with_sel = [r for r in nones if r["target"]["selected"]]
    assert with_sel and all("nemusí" in p or "není" in p for r in with_sel
                            for p in [pres.example(r, seed=0, epoch=0)["messages"][0]["content"]])


def test_shows_continuation():
    assert A.shows_continuation("Šli domů.", ["Pršelo.", "Šli  domů."])
    assert not A.shows_continuation("Šli domů.", ["Pršelo.", "Šli domů pozdě."])


def test_page_units_and_paragraph_resegment():
    text = "První věta zde. Druhá věta tady.\n\nTřetí věta je delší než ostatní. Čtvrtá věta končí."
    blocks = [(0, 32), (34, len(text))]
    pages = A.page_units(text, (0, len(text)), 5)
    assert [text[a:b] for a, b in pages][0] == "První věta zde. Druhá věta tady."
    assert pages[-1][1] == len(text) and len(pages) >= 2
    rng = random.Random(3)
    for _ in range(20):
        out = A.paragraph_resegment(text, blocks, rng)
        assert out != blocks and out[0][0] == 0 and out[-1][1] == len(text)


def test_paragraph_unit_align(prose_pool, tmp_path):
    tid = "seg.unit_align"
    tasks = task(tid, 12, length_words=[20, 400],
                 parameters={"segmentation": {"choice": {"resegmented": 1, "lines": 1}},
                             "noise": {"choice": {"none": 1, "ocr": 1}}, "reordered": False,
                             "allow_unaligned": {"choice": {True: 1, False: 1}}, "unit": "paragraph"})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = _check(prose_pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    for r in acc:
        assert r["parameters"]["unit"] == "paragraph"
        left = list(r["input"]["left"].values())
        assert 3 <= len(left) <= 5 and all(A.good_paragraph(t) for t in left)
        # every paragraph of version 1 has a counterpart unless units may be left out
        if not r["parameters"]["allow_unaligned"]:
            assert {a for a, _ in r["target"]["pairs"]} == set(r["input"]["left"])


def test_paragraph_and_similar_continuation(prose_pool, tmp_path):
    tid = "seg.continuation_select"
    tasks = task(tid, 12, length_words=[30, 500], none_share=0.2,
                 parameters={"distractors": {"choice": {"similar_documents": 2, "same_document": 1}},
                             "may_be_none": {"choice": {True: 1, False: 1}},
                             "unit": {"choice": {"paragraph": 1, "sentences": 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = _check(prose_pool, run, recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    units = {r["parameters"]["unit"] for r in acc}
    assert units == {"paragraph", "sentences"}, units
    for r in acc:
        if r["parameters"]["unit"] == "paragraph":
            assert all(A.good_paragraph(t) for t in r["input"]["candidates"].values())
        if r["parameters"]["distractors"] == "similar_documents":
            ctx_doc = next(s["doc_id"] for s in r["sources"] if s["field"] == "text")
            others = [s for s in r["sources"] if s["role"] == "distractor"]
            assert others and all(s["doc_id"] != ctx_doc for s in others)
            assert len({s["doc_id"] for s in others}) == len(others)      # one per document
    assert any(r["parameters"]["unit"] == "paragraph" and r["target"]["selected"] for r in acc)
