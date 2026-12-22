"""Capitalization restoration (#57): case-only corruptions, their inverse and presentation."""

from __future__ import annotations

import random

import pytest

from czech_gen import transforms
from czech_gen.det import correction
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, config, det_pool, run_tasks, task  # noqa: F401

TID = "corr.capitalization_restore"
TEXT = ("V roce 1918 vzniklo Československo. Tomáš Garrigue Masaryk se stal jeho prezidentem.\n"
        "Sídlo firmy je v Brně, člen HK ČR, viz např. Praha.")
MODES = ["lowercase", "uppercase", "sentence_start", "names", "mixed", "none"]


def test_recase_keeps_length_and_folded_text():
    for mode in ("lower", "upper"):
        out = transforms.apply("recase", TEXT, {"mode": mode})
        assert len(out) == len(TEXT) and correction.case_fold(out) == correction.case_fold(TEXT)
    odd = "Straße, ſvatý, İzmir"           # letters whose other case is not one letter folding back
    assert transforms.apply("recase", odd, {"mode": "upper"}) == "STRAßE, ſVATÝ, İZMIR"
    assert transforms.apply("recase", odd, {"mode": "lower"}) == "straße, ſvatý, İzmir"
    with pytest.raises(ValueError):
        transforms.apply("recase", TEXT, {"mode": "title"})


def test_partial_modes_change_only_their_words():
    out = transforms.apply("replace_spans", TEXT, {"edits": correction.case_edits(TEXT, "sentence_start", random.Random(1))})
    assert out.startswith("v roce") and "\nsídlo" in out and "Československo. tomáš" in out
    assert "Masaryk" in out and "HK ČR" in out
    out = transforms.apply("replace_spans", TEXT, {"edits": correction.case_edits(TEXT, "names", random.Random(1))})
    assert out.startswith("V roce") and "vzniklo československo" in out and "garrigue masaryk" in out
    assert "Tomáš" in out and "hk čr" in out and "brně" in out
    for seed in range(20):
        e = correction.case_edits(TEXT, "mixed", random.Random(seed))
        out = transforms.apply("replace_spans", TEXT, {"edits": e})
        assert correction.case_fold(out) == correction.case_fold(TEXT) and len(out) == len(TEXT)
        assert all(t == "capitalization" for *_, t in e)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_gives_valid_records(det_pool, tmp_path, mode):
    tasks = task(TID, 4, length_words=[10, 120], parameters={"corruption": mode})
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    for r in acc:
        assert check_record(r, det_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        t, src = r["target"], r["input"]["text"]
        assert len(t["text"]) == len(src) and correction.case_fold(t["text"]) == correction.case_fold(src)
        assert (mode == "none") == (not t["edits"])
        if mode in ("lowercase", "uppercase"):
            assert src == (t["text"].lower() if mode == "lowercase" else t["text"].upper())
        ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
        assert "corrected_text" in ok
        for k in ok:
            assert render_target(r, k, CAT).strip()


def test_records_are_reproducible_and_presented(det_pool, tmp_path):
    tasks = task(TID, 12, length_words=[10, 120],
                 parameters={"corruption": {"choice": {m: 1 for m in MODES}}})
    *_, a = run_tasks(det_pool, tmp_path, tasks, name="a")
    *_, b = run_tasks(det_pool, tmp_path, tasks, name="b")
    assert {k: (r["input"], r["target"]) for k, r in a.items()} == {k: (r["input"], r["target"]) for k, r in b.items()}
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    acc = accepted(a, TID)
    assert len({r["parameters"]["corruption"] for r in acc}) >= 4
    shown = set()
    for r in acc:
        for epoch in range(6):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None, r["parameters"]
            shown.add((r["parameters"]["corruption"], ex["meta"]["rendering"]))
    assert not {rd for m, rd in shown if m == "uppercase"} & {"edit_list", "edit_json", "inline_corrections"}


def test_a_tampered_input_is_rejected(det_pool, tmp_path):
    run, _, _, recs = run_tasks(det_pool, tmp_path, task(TID, 2, length_words=[10, 120],
                                                       parameters={"corruption": "lowercase"}))
    r = accepted(recs, TID)[0]
    g = run.generators[TID]
    bad = {**r, "input": {"text": r["input"]["text"].replace(" ", "  ", 1)}}
    assert check_record(bad, det_pool, CAT, g, run.expected_provenance())


def test_unsupported_settings_are_refused(det_pool):
    Run(config(task(TID, 1, length_words=[10, 120], parameters={"corruption": "mixed"})), det_pool, CAT)
    with pytest.raises(SpecError):
        Run(config(task(TID, 1, length_words=[10, 120], parameters={"corruption": "title_case"})), det_pool, CAT)
