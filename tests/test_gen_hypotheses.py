"""OCR hypothesis selection and consolidation (#28): unique best by a margin, recoverable text."""

from __future__ import annotations

import random

import pytest

import gen_corpus
from czech_gen.det import hypotheses as H
from czech_gen.exclusions import Exclusions
from czech_gen.layout import column, ocr_variant
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha, accepted, run_tasks, task

TASKS = {**task("corr.ocr_select", 8, length_words=[60, 300]),
         **task("corr.ocr_consolidate", 8, length_words=[60, 300])}


@pytest.fixture
def hist_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    for i in range(16):
        d = gen_corpus._doc(300 + i, "train", source="wikisource", period="1850-1899", year=1870,
                            genre="nonfiction", text_origin="transcription")
        d["text"] = gen_corpus._text(i, n_pars=4, per_par=6)
        docs.append(_with_sha(d))
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_variants_apply_explicit_edits():
    text = "Obecní rada se usnesla, že nová škola bude otevřena v září letošního roku."
    base = "\n".join(column(text, 30))
    i = base.index("bude")
    assert ocr_variant(text, 30, [[i, i + 4, "bnde"]]) == base.replace("bude", "bnde")
    with pytest.raises(ValueError):
        ocr_variant(text, 30, [[i, i + 4, "x"], [i + 2, i + 6, "y"]])


def test_plans_keep_every_word_recoverable():
    text = " ".join(gen_corpus.SENTENCES[:8])
    base = "\n".join(column(text, 50))
    for seed in range(20):
        plans = H.plan_hypotheses(base, 2, random.Random(seed), set(), consolidate=True)
        if plans is None:
            continue
        hyps = [ocr_variant(text, 50, p) for p in plans]
        assert H.correct_everywhere(base, hyps) == []


def test_best_needs_a_margin():
    base = "x" * 400
    assert H.best_of([base, "y" + base[1:]], base) is None             # 1 edit apart: no unique best
    assert H.best_of(["y" * 10 + base[10:], base], base) == 1


def test_hypothesis_tasks_give_valid_records(hist_pool, tmp_path):
    run, sample, gen, recs = run_tasks(hist_pool, tmp_path, TASKS)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for tid in TASKS:
        acc = accepted(recs, tid)
        assert acc, (tid, sample[tid], gen.get(tid))
        assert gen[tid].get("rejected", 0) == 0
        for r in acc:
            assert check_record(r, hist_pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ks = list(r["input"]["items"])
            assert len(ks) == r["parameters"]["n_hypotheses"] >= 2
            ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
            assert CAT.task(tid)["representations"]["default"] in ok
            for k in ok:
                assert render_target(r, k, CAT).strip()
            for epoch in range(3):
                assert pres.example(r, seed=0, epoch=epoch) is not None
    # the best hypothesis is not always shown first
    firsts = {r["target"]["selected"][0] == list(r["input"]["items"])[0] for r in accepted(recs, "corr.ocr_select")}
    assert firsts == {True, False} or len(accepted(recs, "corr.ocr_select")) < 3
