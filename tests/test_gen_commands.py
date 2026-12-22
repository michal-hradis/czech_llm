"""Literal, positional and compound commands of rw.selective_edit (#55)."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from czech_gen.det import commands as C
from czech_gen.det import selective as S
from czech_gen.det.common import apply_edits
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task
from test_gen_versions import prose_pool  # noqa: F401  (fixture)

TEXT = ("Obec leží u Labe. Má 600 obyvatel a „starý“ kostel.\n\n"
        "V roce 1990 se obec rozrostla. Dnes je tu škola (základní).\n\n"
        "Poslední odstavec je krátký.")


def out(cmd, text=TEXT):
    return C.plan_edits(text, cmd)[0]


def test_positional_commands():
    assert out({"op": "remove_unit", "unit": "sentence", "index": 2}) == (
        "Obec leží u Labe.\n\nV roce 1990 se obec rozrostla. Dnes je tu škola (základní).\n\nPoslední odstavec je krátký.")
    assert out({"op": "swap_units", "unit": "paragraph", "index": 1, "index2": -1}).split("\n\n") == [
        "Poslední odstavec je krátký.", "V roce 1990 se obec rozrostla. Dnes je tu škola (základní).",
        "Obec leží u Labe. Má 600 obyvatel a „starý“ kostel."]
    assert out({"op": "move_unit", "unit": "paragraph", "index": -1, "to": "start"}).startswith(
        "Poslední odstavec je krátký.\n\nObec leží")
    assert out({"op": "move_unit", "unit": "sentence", "index": 1, "to": "end"}).endswith(
        "Poslední odstavec je krátký. Obec leží u Labe.")
    assert "rozrostla. V roce 1990 se obec rozrostla. Dnes" in out({"op": "duplicate_unit", "unit": "sentence", "index": 3})
    assert out({"op": "number_paragraphs", "style": "paren"}).split("\n\n")[2] == "3) Poslední odstavec je krátký."
    regrouped = out({"op": "regroup", "size": 3})
    assert regrouped.split("\n\n") == ["Obec leží u Labe. Má 600 obyvatel a „starý“ kostel. V roce 1990 se obec rozrostla.",
                                       "Dnes je tu škola (základní). Poslední odstavec je krátký."]
    with pytest.raises(ValueError):                         # moving the first sentence to the start
        C.command_edits(TEXT, {"op": "move_unit", "unit": "sentence", "index": 1, "to": "start"})


def test_a_position_past_the_end_changes_nothing_and_the_command_says_so():
    cmd = {"op": "remove_unit", "unit": "sentence", "index": 9, "guard": True}
    assert C.command_edits(TEXT, cmd) == []
    assert C.describe(cmd) == "Odstraň devátou větu. Pokud text tolik vět nemá, nech ho beze změny."


def test_literal_commands():
    assert "DNES JE TU ŠKOLA (ZÁKLADNÍ)." in out({"op": "case", "mode": "upper", "select": {"unit": "sentence", "index": -2}})
    assert out({"op": "case", "mode": "capitalize_words", "select": {"unit": "sentence", "index": 2}}).startswith(
        "Obec leží u Labe. Má 600 Obyvatel A „Starý“ Kostel.")
    assert out({"op": "wrap", "delims": "brackets", "select": {"unit": "sentence", "index": 1}}).startswith("[Obec leží u Labe.] Má")
    assert "se [obec] rozrostla" in out({"op": "wrap", "delims": "brackets",
                                         "select": {"pattern": "obec", "occurrence": "all", "matching": "exact_word"}})
    # a word left empty goes with its space; other words keep what remains
    assert out({"op": "remove_chars", "chars": "digits"}).startswith("Obec leží u Labe. Má obyvatel a")
    assert out({"op": "remove_chars", "chars": "punctuation"}).startswith("Obec leží u Labe Má 600 obyvatel a starý kostel\n\n")
    assert out({"op": "remove_chars", "chars": "parentheses"}).count("základní.") == 1


def test_removing_commas_drops_a_standalone_comma_with_its_space_and_says_so():
    text = "Jablka , hrušky, švestky a třešně."
    cmd = {"op": "remove_chars", "chars": "comma"}
    assert C.plan_edits(text, cmd)[0] == "Jablka hrušky švestky a třešně."
    for v in range(4):
        assert any(n in C.describe(dict(cmd, v=v)) for n in C.EMPTY_WORD_NOTE)


def test_an_occurrence_selection_is_not_contradicted_by_the_matching_note():
    for v in range(4):
        cmd = {"op": "case", "mode": "upper", "v": v,
               "select": {"pattern": "obec", "occurrence": "second", "matching": "exact_string"}}
        assert "každý" not in C.describe(cmd)
    assert '"starý"' in out({"op": "replace_chars", "chars": "quotes"})
    assert "####" in out({"op": "replace_chars", "chars": "digits"})


def test_matching_modes_and_occurrences():
    text = "Dom a domov. Domek je dom. Dom stojí."
    assert C.find(text, "Dom", "exact_word") == [(0, 3), (27, 30)]
    assert len(C.find(text, "Dom", "exact_string")) == 3                        # also "Domek"
    assert C.selected([1, 2, 3], "second") == [2] and C.selected([1], "third") == []
    edits = S.selective_edits(text, "dom", "remove", "all", matching="exact_string")
    assert apply_edits(text, edits) == "Dom a ov. Domek je. Dom stojí."
    assert apply_edits(text, S.selective_edits(text, "Dom", "replace", "second", "Byt")) == "Dom a domov. Domek je dom. Byt stojí."


def test_sentence_units_need_clear_boundaries():
    assert C.sentences("Byl to J. Novák. Pak odešel.") is None              # ". N" inside a sentence
    assert C.sentences("Řádek seznamu\nDalší řádek") is None                 # not prose
    assert len(C.sentences("První věta. Druhá věta! Třetí?")) == 3
    with pytest.raises(C.NotApplicable):
        C.unit_spans("Nadpis\n\nText odstavce je tady.", "paragraph")


def test_compound_independent_and_sequential():
    two = [{"op": "remove_unit", "unit": "sentence", "index": 2},
           {"op": "case", "mode": "upper", "select": {"unit": "sentence", "index": 3}}]
    ind = {"op": "compound", "sequencing": "independent", "commands": two}
    seq = {"op": "compound", "sequencing": "sequential", "commands": two}
    a, b = out(ind), out(seq)
    assert "V ROCE 1990 SE OBEC ROZROSTLA." in a and "Má 600" not in a           # positions in the original
    assert "DNES JE TU ŠKOLA (ZÁKLADNÍ)." in b and "V roce 1990" in b         # positions after step 1
    assert apply_edits(TEXT, C.plan_edits(TEXT, seq)[1]) == b
    assert "postupně" in C.describe_plan(seq) and "původním textu" in C.describe_plan(ind)
    with pytest.raises(ValueError):                                          # overlapping independent commands
        C.plan_edits(TEXT, {"op": "compound", "sequencing": "independent",
                            "commands": [two[0], {"op": "case", "mode": "upper", "select": {"unit": "sentence", "index": 2}}]})


def test_every_command_has_czech_wording():
    for cmd in [{"op": "case", "mode": m, "select": sel, "v": v} for m in C.CASE_MODES for v in range(4)
                for sel in ({"whole": True}, {"unit": "paragraph", "index": -2},
                            {"pattern": "x", "occurrence": "third", "matching": "exact_string"})]:
        s = C.describe(cmd)
        assert s.endswith(".") and "{" not in s and "None" not in s


COMMAND_OPS = {k: 1 for k in C.NEW_OPERATIONS}


def test_command_records(prose_pool, tmp_path):  # noqa: F811
    tid = "rw.selective_edit"
    tasks = task(tid, 40, length_words=[40, 300], parameters={
        "operation": {"choice": COMMAND_OPS}, "n_matches": {"choice": {0: 1, 1: 3, 2: 1}},
        "occurrence": {"choice": {"all": 1, "second": 1}}, "matching": {"choice": {"exact_word": 1, "exact_string": 1}},
        "n_commands": {"choice": {2: 1, 3: 1}}, "sequencing": {"choice": {"independent": 1, "sequential": 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert len(acc) >= 12 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    ops = Counter(r["parameters"]["operation"] for r in acc)
    assert len(ops) >= 6, ops
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        plan = json.loads(r["input"]["plan"])
        assert plan["op"] == r["parameters"]["operation"]
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and r["input"]["command"] in ex["messages"][0]["content"]
        assert r["input"]["plan"] not in ex["messages"][0]["content"]
        if r["parameters"].get("n_matches") == 0:
            assert r["target"]["text"] == r["input"]["text"]
        elif plan["op"] != "compound":
            assert r["target"]["text"] != r["input"]["text"]
        if plan["op"] != "compound" and "pattern" not in plan and "pattern" not in plan.get("select", {}):
            assert "occurrence" not in r["parameters"] and "matching" not in r["parameters"]
    # a stored command that is not the plan's is caught, and so is a wrong target
    r = next(r for r in acc if r["target"]["edits"])
    bad = dict(r, input=dict(r["input"], command=r["input"]["command"] + " Navíc."))
    assert run.generators[tid].validate(bad, r["target"])
    assert run.generators[tid].validate(r, dict(r["target"], text=r["input"]["text"]))


def test_pattern_records_with_new_matching_and_occurrences(prose_pool, tmp_path):  # noqa: F811
    tid = "rw.selective_edit"
    tasks = task(tid, 16, length_words=[40, 300], parameters={
        "operation": {"choice": {"replace": 1, "remove": 1}}, "matching": {"choice": {"exact_string": 1}},
        "occurrence": {"choice": {"second": 1, "all": 1}}, "n_matches": {"choice": {0: 1, 2: 2, 3: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        msg = pres.example(r, seed=0, epoch=0)["messages"][0]["content"]
        assert "uvnitř delších slov" in msg or "část jiného slova" in msg or "součástí delšího slova" in msg
        if r["parameters"]["occurrence"] == "second":
            assert "druh" in msg
