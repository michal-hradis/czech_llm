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


def test_a_move_destination_is_bounded():
    us = version_units(TEXT, "word")
    for p in (-1, len(us) + 1, 99):
        with pytest.raises(ValueError, match="destination"):
            apply_version_ops(us, [["move", 3, 1, p]])


def test_moves_pair_one_deletion_with_one_insertion():
    # one x deleted, two x inserted elsewhere: one move and one real insertion (the second
    # insertion used to be swallowed by the move)
    assert diff_changes("x a b c d e f".split(), "a b x c d e x f".split()) == [("move", "x"), ("insert", "x")]
    # two equal deletions and one insertion: one move, one deletion stays a deletion
    ch = diff_changes("x a b c x d e f".split(), "a b c d e f x".split())
    assert ch.count(("move", "x")) == 1 and ch.count(("delete", "x")) == 1


def test_moved_blocks_are_unique_and_material_is_recorded(prose_pool, tmp_path):
    tid = "ext.text_diff"
    tasks = task(tid, 12, length_words=[40, 250], lexicon_share=0.0,
                 parameters={"unit": "word", "n_changes": 3})
    *_, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc
    for r in acc:
        d = next(x for x in r["derived"] if x["field"] == "revised")
        assert d["params"]["recipe"]["filter"] == "none"
        us = version_units(r["input"]["text"], "word")
        doc = prose_pool.get(r["sources"][0]["doc_id"])["text"]
        for op, spans in zip(d["params"]["ops"], d["params"]["recipe"]["material_spans"]):
            if op[0] == "move":
                assert V._occurrences(us, us[op[1]:op[1] + op[2]]) == 1
            if op[0] == "insert":
                assert [doc[a:b] for a, b in spans] == op[2]
            if op[0] == "replace":
                (a, b), = spans
                assert doc[a:b].lower() in op[3][0].lower()
            s0, s1 = r["sources"][0]["start"], r["sources"][0]["end"]
            assert all(b <= s0 or a >= s1 for a, b in spans)


def test_change_json_fields_are_checked():
    src = {"text": "a b c", "revised": "a c d"}
    ok = '[{"typ": "odstraněno", "puvodni": "b", "nove": null}, {"typ": "vloženo", "puvodni": null, "nove": "d"}]'
    assert check_output("text_edit", "change_json", ok, source=src["text"], sources=src) == []
    for bad in ('[{"typ": "odstraněno", "puvodni": null, "nove": null}]',
                '[{"typ": "nahrazeno", "puvodni": "b", "nove": null}]',
                '[{"typ": "vloženo", "puvodni": null, "nove": "b"}]',        # b is not in the revised text
                '[{"typ": "odstraněno", "puvodni": "d", "nove": null}]'):     # d is not in the original
        assert check_output("text_edit", "change_json", bad, source=src["text"], sources=src), bad


# ----------------------------------------------------------------------------- selective edits

from czech_gen.det import selective as S  # noqa: E402

PASSAGE = "Obec leží u Labe. Obec má 600 obyvatel, obec je stará.\nV obci je škola. Obecní úřad sídlí na návsi."


def test_matches_are_exact_whole_words():
    assert S.find_matches(PASSAGE, "Obec") == [(0, 4), (18, 22)]          # not "obec", not "Obecní"
    assert S.loose_matches(PASSAGE, "Obec") == 4


@pytest.mark.parametrize("op,occ,expected", [
    ("replace", "all", "Ves leží u Labe. Ves má 600 obyvatel, obec je stará."),
    ("replace", "last", "Obec leží u Labe. Ves má 600 obyvatel, obec je stará."),
    ("remove", "first", "leží u Labe. Obec má 600 obyvatel, obec je stará."),
    ("redact", "all", "[…] leží u Labe. […] má 600 obyvatel, obec je stará."),
    ("remove_sentence", "last", "Obec leží u Labe."),
])
def test_selective_operations(op, occ, expected):
    text = PASSAGE.split("\n")[0]
    edits = S.selective_edits(text, "Obec", op, occ, "Ves" if op == "replace" else None)
    assert apply_edits(text, edits) == expected
    assert {e["type"] for e in edits} == {op}


def test_removal_before_punctuation_takes_the_preceding_space():
    text = "Byl v Praze, kde žil u Prahy."
    assert apply_edits(text, S.selective_edits(text, "Praze", "remove", "all")) == "Byl v, kde žil u Prahy."


def test_selective_records(prose_pool, tmp_path):
    tid = "rw.selective_edit"
    tasks = task(tid, 12, length_words=[40, 300], parameters={
        "operation": {"choice": {"replace": 1, "remove": 1, "redact": 1, "remove_sentence": 1}},
        "n_matches": {"choice": {0: 1, 1: 2, 2: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and f"„{r['input']['pattern']}“" in ex["messages"][0]["content"]
        if r["parameters"]["n_matches"] == 0:
            assert r["target"]["text"] == r["input"]["text"]
    r = next(r for r in acc if r["target"]["edits"])
    assert run.generators[tid].validate(r, dict(r["target"], text=r["input"]["text"]))


def test_adjacent_removals_are_merged():
    text = "Řekl slovo slovo. Pak slovo, a slovo."
    edits = S.selective_edits(text, "slovo", "remove", "all")
    assert apply_edits(text, edits) == "Řekl. Pak, a."
    assert all(x["end"] <= y["start"] for x, y in zip(edits, edits[1:]))
    # adjacent selected sentences: one removal, no doubled space
    text = "Úvod je tu. Obec leží. Obec má. Konec."
    assert apply_edits(text, S.selective_edits(text, "Obec", "remove_sentence", "all")) == "Úvod je tu. Konec."


def test_removing_every_sentence_of_a_paragraph_takes_the_paragraph():
    text = "Obec leží. Obec má.\n\nDruhý odstavec je tu. Ano."
    assert apply_edits(text, S.selective_edits(text, "Obec", "remove_sentence", "all")) == "Druhý odstavec je tu. Ano."
    text = "První odstavec je tu.\n\nObec leží. Obec má."
    assert apply_edits(text, S.selective_edits(text, "Obec", "remove_sentence", "all")) == "První odstavec je tu."
    with pytest.raises(ValueError):                    # a list or verse block is not prose
        S.selective_edits("Obec leží\nObec má", "Obec", "remove_sentence", "all")


def test_distractors_are_detected():
    assert S.has_distractor(PASSAGE, "Obec")                     # "obec", "Obecní"
    assert S.has_distractor("Praha je hlavní. V Praze.", "Praha")  # another form
    assert not S.has_distractor("Les a strom.", "Les")


def test_selective_records_with_distractors_state_the_rule(prose_pool, tmp_path):
    tid = "rw.selective_edit"
    tasks = task(tid, 16, length_words=[40, 300], distractor_share=1.0, parameters={
        "operation": {"choice": {"replace": 1, "remove_sentence": 1}},
        "occurrence": {"choice": {"first": 1, "all": 1}},
        "n_matches": {"choice": {0: 1, 1: 1, 2: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    assert any(S.loose_matches(r["input"]["text"], r["input"]["pattern"]) > r["parameters"]["n_matches"]
               for r in acc)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert r["parameters"]["matching"] == "exact_word"
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        msg = pres.example(r, seed=0, epoch=0)["messages"][0]["content"]
        assert "velká a malá písmena" in msg or "velkých a malých písmen" in msg
        if r["parameters"]["operation"] == "remove_sentence":
            assert "Uprav jen" not in msg and "Uprav každý" not in msg     # sentence-level wording
