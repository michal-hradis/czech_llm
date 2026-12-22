"""Inline edit markup (#56): the convention, the inline_edit_markup rendering of rw.selective_edit
and the rw.apply_inline_edits task."""

from __future__ import annotations

from collections import Counter

import pytest

from czech_gen.det import commands as C
from czech_gen.det import inline as I
from czech_gen.present import Presenter, load_spec
from czech_gen.render import render_target
from czech_gen.validate import check_record
from czech_tasks import inline_edits as M
from czech_tasks.checks import check_output
from czech_tasks.render import NotDetermined, render
from czech_gen.transforms import apply as tr
from test_gen_det import CAT, accepted, run_tasks, task
from test_gen_versions import prose_pool  # noqa: F401  (fixture)


def test_markup_round_trip():
    marked = ('Přijel do <delete>malého </delete>města. Navštívil <replace new="Brno">Prahu</replace>. '
              '<uppercase>pozor</uppercase>, vlak<insert> číslo 5</insert>. <lowercase>KONEC</lowercase>')
    assert M.apply(marked) == "Přijel do města. Navštívil Brno. POZOR, vlak číslo 5. konec"
    assert M.revert(marked) == "Přijel do malého města. Navštívil Prahu. pozor, vlak. KONEC"
    assert [t["op"] for t in M.parse(marked)] == ["delete", "replace", "uppercase", "insert", "lowercase"]


def test_escaping_literal_delimiters_and_empty_tags():
    t = M.tag("replace", "slovo", 'řekl "ano" & dost')
    assert t == '<replace new="řekl &quot;ano&quot; &amp; dost">slovo</replace>'
    assert M.apply("a " + t + " b") == 'a řekl "ano" & dost b'
    # a literal "<" or a foreign tag is ordinary text; empty tags change nothing
    text = "x < y a <b>tučně</b> <insert></insert>konec<delete></delete>"
    assert M.apply(text) == M.revert(text) == "x < y a <b>tučně</b> konec"
    for bad in ("<delete>a <insert>b</insert></delete>", "<delete>bez konce", "konec</insert>",
                '<replace new="x">a', "<Delete>a</Delete> <delete>"):
        with pytest.raises(M.MarkupError):
            M.apply(bad)
    with pytest.raises(M.MarkupError):
        M.tag("insert", "<delete>")


@pytest.mark.parametrize("new", ["a < b", "x > y", 'řekl "ano" & dost', "<delete>", "&amp; doslova",
                                 "&lt;", '<replace new="x">', "", "  mezery  "])
def test_replace_attribute_round_trip(new):
    t = M.tag("replace", "slovo", new)
    assert "<" not in t[len("<replace new=\""):t.index("\">")]
    [p] = M.parse("před " + t + " po")
    assert p["op"] == "replace" and p["new"] == new and p["content"] == "slovo"
    assert M.apply("před " + t + " po") == "před " + new + " po"
    assert M.revert("před " + t + " po") == "před slovo po"


def test_raw_angle_bracket_in_attribute_is_rejected():
    with pytest.raises(M.MarkupError):
        M.apply('<replace new="a < b">x</replace>')
    assert M.apply('<replace new="a &lt; b &gt; c">x</replace>') == "a < b > c"


def test_marking_canonical_edits():
    assert M.edit_tags("", "nové ") == "<insert>nové </insert>"
    assert M.edit_tags("staré ", "") == "<delete>staré </delete>"
    assert M.edit_tags("pozor", "POZOR") == "<uppercase>pozor</uppercase>"
    assert M.edit_tags("Obec", "[Obec]") == "<insert>[</insert>Obec<insert>]</insert>"
    assert M.edit_tags("„starý“", "starý") == "<delete>„</delete>starý<delete>“</delete>"
    assert M.edit_tags("Prahu", "Brno") == '<replace new="Brno">Prahu</replace>'
    with pytest.raises(M.MarkupError):
        M.mark_edits("text <insert>x</insert>", [])


TEXT = ("Obec leží u Labe. Má 600 obyvatel a „starý“ kostel.\n\n"
        "V roce 1990 se obec rozrostla. Dnes je tu škola (základní).")


@pytest.mark.parametrize("plan", [
    {"op": "compound", "sequencing": "independent", "commands": [
        {"op": "remove_unit", "unit": "sentence", "index": 2},
        {"op": "case", "mode": "upper", "select": {"unit": "sentence", "index": -1}},
        {"op": "replace", "pattern": "obec", "occurrence": "all", "matching": "exact_word", "replacement": "ves"}]},
    {"op": "wrap", "delims": "brackets", "select": {"unit": "sentence", "index": 3}},
    {"op": "remove_chars", "chars": "quotes"},
    {"op": "move_unit", "unit": "paragraph", "index": 2, "to": "start"},
    {"op": "compound", "sequencing": "sequential", "commands": [
        {"op": "remove_unit", "unit": "sentence", "index": 1},
        {"op": "duplicate_unit", "unit": "sentence", "index": 1}]},
])
def test_rendering_marks_the_edits_of_a_command(plan):
    text, edits = C.plan_edits(TEXT, plan)
    out = render("text_edit", "inline_edit_markup", {"text": text, "edits": edits}, TEXT)
    assert M.revert(out) == TEXT and M.apply(out) == text
    assert check_output("text_edit", "inline_edit_markup", out, source=TEXT) == []
    assert check_output("text_edit", "inline_edit_markup", out.replace("Labe", "Labem"), source=TEXT)


def test_a_source_with_tag_strings_is_not_marked():
    with pytest.raises(NotDetermined):
        render("text_edit", "inline_edit_markup", {"text": "a", "edits": []}, "a <delete>b</delete>")


def test_selective_records_render_inline_markup(prose_pool, tmp_path):  # noqa: F811
    tid = "rw.selective_edit"
    tasks = task(tid, 16, length_words=[40, 300], parameters={
        "operation": {"choice": {"replace": 1, "remove": 1, "case": 1, "wrap": 1, "compound": 1, "remove_chars": 1}},
        "n_matches": {"choice": {0: 1, 1: 3}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert acc
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    n = 0
    for r in acc:
        out = render_target(r, "inline_edit_markup", CAT)
        assert M.revert(out) == r["input"]["text"] and M.apply(out) == r["target"]["text"]
        ex = pres.example(r, seed=0, epoch=0, rendering="inline_edit_markup")
        if ex is not None:
            n += 1
            assert "<delete>" in ex["messages"][0]["content"] and ex["messages"][1]["content"] == out
    assert n


def test_apply_inline_edits_records(prose_pool, tmp_path):  # noqa: F811
    tid = "rw.apply_inline_edits"
    tasks = task(tid, 24, length_words=[30, 300], empty_share=0.5, adjacent_share=0.5, literal_share=0.5,
                 parameters={"n_edits": {"choice": {0: 1, 2: 2, 4: 2, 6: 1}}})
    run, sample, gen, recs = run_tasks(prose_pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert len(acc) >= 10 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    ops = Counter()
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators[tid], run.expected_provenance()) == []
        inp = r["input"]["text"]
        assert M.apply(inp) == r["target"]["text"]
        ops.update(e["type"] for e in r["target"]["edits"])
        assert len(M.parse(inp)) == r["parameters"]["n_edits"]
        if r["parameters"]["n_edits"] == 0:
            assert r["target"]["text"] == inp and r["target"]["edits"] == []
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and "<delete>" in ex["messages"][0]["content"]
    assert {"delete", "insert", "replace"} <= set(ops), ops
    assert any("<insert></insert>" in r["input"]["text"] or "<delete></delete>" in r["input"]["text"] for r in acc)
    assert any("&quot;" in r["input"]["text"] for r in acc)
    assert any(t1["end"] + 1 >= t2["start"] for r in acc
               for t1, t2 in zip(M.parse(r["input"]["text"]), M.parse(r["input"]["text"])[1:]))
    # a target that does not apply a tag is rejected
    r = next(r for r in acc if r["target"]["edits"])
    assert run.generators[tid].validate(r, dict(r["target"], text=r["input"]["text"]))


def test_tags_never_overlap_and_insertions_come_first():
    import random
    text = "Jedna dva tři čtyři pět šest sedm osm devět deset jedenáct dvanáct třináct čtrnáct."
    for seed in range(30):
        tags = I.plan_tags(text, text, 5, random.Random(seed), {"adjacent_share": 0.8, "empty_share": 0.5})
        if tags is None:
            continue
        for (a1, b1, *_), (a2, b2, *_) in zip(tags, tags[1:]):
            assert b1 <= a2 and not (a1 == b1 == a2 == b2)
        m = tr("replace_spans", text, {"edits": tags})
        assert M.revert(m) == text
        assert M.apply(m) == I.target_of(m, tags)["text"]
