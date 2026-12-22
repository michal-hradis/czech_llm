"""Exact text-version comparison (#28): recorded changes, the minimal diff and change renderings."""

from __future__ import annotations

import pytest

import gen_corpus
from czech_gen.det import versions as V
from czech_gen.det.common import apply_edits
from czech_gen.layout import apply_version_ops, diff_changes, text_version_t, version_units
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.validate import check_record
from czech_tasks.checks import check_output
from test_gen_det import CAT, accepted, run_tasks, task

TEXT = "Obec  leží na levém\nbřehu Labe. Její katastr měří 412 hektarů a žije v ní asi 600 obyvatel."


def test_ops_edits_and_diff_agree():
    us = version_units(TEXT, "word")
    ops = [["replace", 3, 1, ["pravém"]], ["delete", 13, 1], ["move", 0, 1, 8], ["insert", 17, ["dnes"]]]
    new = apply_version_ops(us, ops)
    assert " ".join(new) == text_version_t(TEXT, "word", ops)
    assert diff_changes(us, new) == V.planned_changes(us, ops)
    edits = V.version_edits(us, ops)
    assert apply_edits(" ".join(us), edits) == " ".join(new)
    assert {e["type"] for e in edits} == {"replace", "delete", "move", "insert"}
    with pytest.raises(ValueError):                   # adjacent changes are refused
        apply_version_ops(us, [["delete", 2, 1], ["delete", 3, 1]])


def test_sentence_units_cover_the_text():
    us = version_units(TEXT, "sentence")
    assert us == ["Obec leží na levém břehu Labe.", "Její katastr měří 412 hektarů a žije v ní asi 600 obyvatel."]


def test_change_renderings_and_checks():
    us = version_units(TEXT, "word")
    ops = [["replace", 3, 1, ["pravém"]], ["delete", 15, 1], ["move", 0, 1, 8]]
    rec = {"task_id": "ext.text_diff", "parameters": {"unit": "word", "n_changes": 3},
           "input": {"text": " ".join(us), "revised": text_version_t(TEXT, "word", ops)},
           "target": {"text": text_version_t(TEXT, "word", ops), "edits": V.version_edits(us, ops)}}
    out = render_target(rec, "change_list", CAT)
    assert out.split("\n") == ["přesunuto: Obec", "nahrazeno: levém → pravém", "odstraněno: asi"]
    js = render_target(rec, "change_json", CAT)
    for r, o in (("change_list", out), ("change_json", js)):
        assert check_output("text_edit", r, o, source=rec["input"]["text"], sources=rec["input"]) == []
    assert check_output("text_edit", "change_list", "změněno: levém", source=rec["input"]["text"],
                        sources=rec["input"])
    assert check_output("text_edit", "change_list", "vloženo: nikde", source=rec["input"]["text"],
                        sources=rec["input"])


@pytest.fixture
def prose_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_text_diff_records(prose_pool, tmp_path):
    tid = "ext.text_diff"
    tasks = task(tid, 10, length_words=[40, 250],
                 parameters={"unit": {"choice": {"word": 1, "sentence": 1}}, "n_changes": {"choice": {0: 1, 2: 2}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        assert all(why is None for why in applicable_renderings(r, CAT).values())
        assert pres.example(r, seed=0, epoch=0) is not None
        if r["parameters"]["n_changes"] == 0:
            assert r["input"]["text"] == r["input"]["revised"] and r["target"]["edits"] == []
    # a target missing a change is rejected
    r = next(r for r in acc if r["target"]["edits"])
    assert run.generators[tid].validate(r, dict(r["target"], edits=r["target"]["edits"][1:]))
