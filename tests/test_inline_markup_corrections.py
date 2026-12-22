"""The inline_edit_markup rendering of the correction tasks (follow-up to #56): every accepted
fixture record of an enabled task renders as markup that reverts to the input and applies to the
target, and the presenter offers it where the task's presentation allows it."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from czech_gen.present import Presenter, load_spec
from czech_gen.render import render_target
from czech_tasks import catalogue as catmod
from czech_tasks import inline_edits as M
from czech_tasks.checks import check_output

CAT = catmod.load()
FIXTURES = Path(__file__).parent / "fixtures" / "present" / "records.jsonl"
ENABLED = ("corr.ocr_correct", "corr.spelling_correct", "corr.capitalization_restore", "corr.diacritics_restore",
           "corr.punctuation_restore", "corr.whitespace_hyphenation", "corr.artifact_cleanup",
           "corr.duplicate_remove", "hist.orthography_normalize")
# offered only for some parameter values (see tasks/presentation/tasks.yaml)
NOT_OFFERED = {"corr.capitalization_restore": ("corruption", {"uppercase"}),
               "corr.whitespace_hyphenation": ("operations", {"join_lines", "all"}),
               "corr.ocr_correct": ("keep_line_breaks", {False}),
               "corr.artifact_cleanup": ("return", {"removed_lines"})}


def _records():
    return [r for r in map(json.loads, FIXTURES.read_text().splitlines()) if r["task_id"] in ENABLED]


def test_enabled_tasks_support_markup():
    for tid in ENABLED:
        assert "inline_edit_markup" in CAT.task(tid)["representations"]["supported"], tid


@pytest.mark.parametrize("tid", ENABLED)
def test_fixture_records_round_trip(tid):
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    recs = [r for r in _records() if r["task_id"] == tid]
    assert recs, tid
    offered = 0
    for r in recs:
        out = render_target(r, "inline_edit_markup", CAT)
        assert M.revert(out) == r["input"]["text"]
        assert M.apply(out) == r["target"]["text"]
        assert check_output("text_edit", "inline_edit_markup", out, source=r["input"]["text"]) == []
        param, never = NOT_OFFERED.get(tid, (None, set()))
        if param and r["parameters"].get(param) in never:
            assert "inline_edit_markup" not in pres.offered(r)
            continue
        assert "inline_edit_markup" in pres.offered(r)
        ex = pres.example(r, seed=0, epoch=0, rendering="inline_edit_markup")
        assert ex is not None and ex["messages"][-1]["content"] == out
        assert "<replace new=" in ex["messages"][0]["content"]       # the format clause is stated
        offered += 1
    assert offered, tid


def test_correction_markup_marks_only_what_changes():
    tags = Counter()
    for r in _records():
        out = render_target(r, "inline_edit_markup", CAT)
        for t in M.parse(out):
            tags[t["op"]] += 1
            # shared punctuation and spaces stay outside the tag
            if t["op"] in ("replace", "uppercase", "lowercase"):
                assert t["content"][:1].isalnum() or t["content"][:1] != (t["new"] or "")[:1]
    assert {"replace", "insert", "delete", "uppercase", "lowercase"} <= set(tags), tags


def test_edit_tags_case_and_affixes():
    cases = {("praha", "Praha"): "<uppercase>p</uppercase>raha",
             ("Nám", "nám"): "<lowercase>N</lowercase>ám",
             ("MÍNIL", "mínil"): "<lowercase>MÍNIL</lowercase>",
             ("jan novák", "Jan Novák"): "<uppercase>j</uppercase>an <uppercase>n</uppercase>ovák",
             ("pritelem,“", "přítelem,“"): '<replace new="přítelem">pritelem</replace>,“',
             ("„Bud", "„Buď"): '„<replace new="Buď">Bud</replace>',
             ("(a)", "(b)"): '(<replace new="b">a</replace>)',
             ("zdestál", "zde stál"): "zde<insert> </insert>stál",
             ("pro-\nblém", "problém"): "pro<delete>-\n</delete>blém",
             ("a,b", "a, b"): "a,<insert> </insert>b"}
    for (a, b), want in cases.items():
        got = M.edit_tags(a, b)
        assert got == want and M.apply(got) == b and M.revert(got) == a
