"""Lossless format conversion of catalogue records (#28): gen.format_convert, catalogue_metadata route."""

from __future__ import annotations

import json

import pytest

import gen_corpus
from czech_gen.det import records
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.validate import check_record
from czech_tasks.render import NotDetermined, render
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401

TID = "gen.format_convert"
MONTHS = records.MONTHS
DAYS = ["Pondělí", "Úterý", "Středa", "Čtvrtek", "Pátek"]


def _ws(i):
    authors = ["Jan Neruda", "Karel Čapek", "neuveden", "Božena Němcová", None]
    return gen_corpus._doc(100 + i, "train", source="wikisource", genre=["fiction", "nonfiction", "encyclopedic"][i % 3],
                           title=f"Dílo číslo {i}/Kapitola {i}", year=None if i % 7 == 3 else 1850 + i,
                           group_id=f"wikisource:work-{i}",
                           meta={"author": authors[i % 5], "translator": "Josef Překladatel" if i % 4 == 0 else None})


def _semant(i):
    return gen_corpus._doc(200 + i, "train", source="semant", genre="periodical", text_origin="ocr",
                           title=f"Posel z Prahy. Ročník {i}" if i % 6 else "7", year=1880 + i,
                           group_id=f"semant:item-{i}",
                           meta={"record_type": ["periodicalitem", "monograph"][i % 2],
                                 "place": "W Praze :" if i % 3 else None, "publisher": "Nákladem spolku; J. Otto"})


def _psp(i):
    d, m, y = 1 + i, i % 12, 1890 + i
    return gen_corpus._doc(300 + i, "train", source="psp", genre="administrative", text_origin="ocr", year=y,
                           title=f"Stenoprotokol 1889skc/{i % 3 + 1} – {DAYS[i % 5]} {d}. {MONTHS[m]} {y}",
                           date=f"{y}-{m + 1:02d}-{d:02d}", source_id=f"1889skc/1/stenprot/{i + 1:03d}schuz/s{i + 1:03d}001",
                           group_id=f"psp:1889skc/1/stenprot/{i + 1:03d}schuz/")


@pytest.fixture
def cat_pool():
    docs = [_ws(i) for i in range(20)] + [_semant(i) for i in range(16)] + [_psp(i) for i in range(12)]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_catalogue_rows():
    w = records.catalogue_row(_ws(2))
    assert w == {"název": "Dílo číslo 2/Kapitola 2", "autor": None, "rok": "1852", "žánr": "encyklopedické heslo",
                 "překladatel": None}                     # "neuveden" is a missing author
    s = records.catalogue_row(_semant(1))
    assert s["místo vydání"] == "W Praze" and s["druh"] == "monografie"      # trailing catalogue punctuation
    assert records.catalogue_row(_semant(0)) is None                          # a bare part number
    p = records.catalogue_row(_psp(2))
    assert p == {"označení": "1889skc/3", "schůze": "3", "den": "středa", "datum": "3. března 1892",
                 "_iso": "1892-03-03"}
    bad = _psp(2)
    bad["date"] = "1892-03-04"                                               # title and date disagree
    assert records.catalogue_row(bad) is None


def test_input_renderings_are_lossless():
    rows = [records.catalogue_row(_ws(i)) for i in (1, 2, 4)]
    keys = ["název", "autor", "rok", "překladatel"]
    assert records.render_data("markdown_table", "wikisource", keys, rows).splitlines()[3] == \
        "| Dílo číslo 2/Kapitola 2 | – | 1852 | – |"
    assert json.loads(records.render_data("json", "wikisource", keys, rows))[1]["autor"] is None
    kv = records.render_data("key_value_lines", "wikisource", keys, rows)
    assert kv.split("\n\n")[1] == "název: Dílo číslo 2/Kapitola 2\nrok: 1852"
    b = records.render_data("bullets", "wikisource", keys, rows)
    assert b.startswith("- Dílo číslo 1/Kapitola 1\n  - autor: Karel Čapek\n  - rok: 1851\n- Dílo")
    t = records.render_data("text", "wikisource", keys, rows)
    assert t.startswith("„Dílo číslo 1/Kapitola 1“ – autor Karel Čapek, rok 1851. „Dílo číslo 2/Kapitola 2“ – rok 1852.")


def test_prose_rendering_needs_phrases():
    fields = records.fields_spec("psp", ["označení", "datum"], "none")
    out = render("records", "prose", {"fields": fields, "records": [{"označení": "x/1", "datum": None}]}, None)
    assert out == "Zasedání x/1."
    with pytest.raises(NotDetermined):
        render("records", "prose", {"fields": {"a": {"type": "str"}}, "records": [{"a": "x"}]}, None)


@pytest.mark.parametrize("norm", ["none", "numbers", "dates"])
def test_records_are_valid_and_recomputed(cat_pool, tmp_path, norm):
    to = "json" if norm == "numbers" else {"choice": {"json": 1, "markdown_table": 1}}
    tasks = task(TID, 6, route="catalogue_metadata", length_words=[10, 250],
                 parameters={"from_format": {"choice": {f: 1 for f in records.FROM_FORMATS}}, "to_format": to,
                             "type_normalization": norm})
    run, sample, gen, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    for r in acc:
        assert check_record(r, cat_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        p, t = r["parameters"], r["target"]
        assert (p["from_format"], p["to_format"]) not in records.SAME
        assert 2 <= len(t["records"]) <= 8 and len({s["source"] for s in r["sources"]}) == 1
        assert r["sources"][0]["role"] == "context"
        for k, f in t["fields"].items():
            assert any(x[k] is not None for x in t["records"])
            if f["type"] == "str":
                assert all(x[k] is None or x[k] in r["input"]["data"] for x in t["records"])
        types = {f["type"] for f in t["fields"].values()}
        assert {"none": {"str"}, "numbers": {"str", "int"}, "dates": {"str", "date"}}[norm] >= types
        if norm == "dates":
            assert r["sources"][0]["source"] == "psp" and "date" in types
        ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
        assert p["to_format"] in ok
        assert render_target(r, p["to_format"], CAT).strip()


def test_validation_catches_a_changed_input(cat_pool, tmp_path):
    tasks = task(TID, 3, route="catalogue_metadata", parameters={"from_format": "bullets", "to_format": "json",
                                                                 "type_normalization": "none"})
    run, _, _, recs = run_tasks(cat_pool, tmp_path, tasks)
    r = accepted(recs, TID)[0]
    gen = run.generators[TID]
    assert gen.validate(r, r["target"]) == []
    bad = {**r, "input": {"data": r["input"]["data"].replace("- ", "* ", 1)}}
    assert "the input is not the records rendered in from_format" in gen.validate(bad, r["target"])


def test_presented_in_the_requested_format(cat_pool, tmp_path):
    tasks = task(TID, 12, route="catalogue_metadata",
                 parameters={"from_format": {"choice": {f: 1 for f in records.FROM_FORMATS}},
                             "to_format": {"choice": {"json": 1, "markdown_table": 1}},
                             "type_normalization": {"choice": {"none": 2, "dates": 1}}})
    *_, recs = run_tasks(cat_pool, tmp_path, tasks)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    acc = accepted(recs, TID)
    assert len(acc) >= 6
    for r in acc:
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None
        assert ex["meta"]["rendering"] == r["parameters"]["to_format"]
        user, answer = ex["messages"][0]["content"], ex["messages"][-1]["content"]
        assert r["input"]["data"] in user
        if r["parameters"]["type_normalization"] == "dates":
            assert "RRRR-MM-DD" in user
        if r["parameters"]["to_format"] == "json":
            assert json.loads(answer) == r["target"]["records"]
        else:
            assert answer.startswith("| " + " | ".join(r["target"]["fields"]) + " |")


@pytest.mark.parametrize("value", ["–", "-", "—", "--"])
def test_dash_only_values_are_missing(value):
    doc = _ws(1)
    doc["meta"]["author"] = value                        # would read as the table's missing marker
    row = records.catalogue_row(doc)
    assert row["autor"] is None
    table = records.render_data("markdown_table", "wikisource", ["název", "autor"], [row, records.catalogue_row(_ws(2))])
    assert table.splitlines()[2].endswith("| – |")


def test_values_colliding_with_a_rendering_are_not_used():
    rows = [records.catalogue_row(_ws(i)) for i in (1, 2)]
    keys = ["název", "autor"]
    p = {"from_format": "markdown_table", "to_format": "json"}
    assert records.unambiguous(p, keys, rows)
    assert not records.unambiguous(p, keys, [{**rows[0], "autor": "–"}, rows[1]])   # the missing marker
    quoted = [{**rows[0], "název": "Píseň „o zvonu“"}, rows[1]]
    assert not records.unambiguous({"from_format": "text", "to_format": "json"}, keys, quoted)
    assert records.unambiguous({"from_format": "bullets", "to_format": "json"}, keys, quoted)  # no quotes there


def test_other_records_are_a_reproducible_sample(cat_pool, tmp_path):
    tasks = task(TID, 6, route="catalogue_metadata", parameters={"from_format": "bullets", "to_format": "json",
                                                                 "type_normalization": "none"})
    runs = [accepted(run_tasks(cat_pool, tmp_path / str(k), tasks)[3], TID) for k in range(2)]
    assert runs[0] and [r["input"] for r in runs[0]] == [r["input"] for r in runs[1]]
    assert [[s["doc_id"] for s in r["sources"]] for r in runs[0]] == [[s["doc_id"] for s in r["sources"]] for r in runs[1]]
    for r in runs[0]:
        groups = [cat_pool.get(s["doc_id"])["group_id"] for s in r["sources"]]
        assert len(groups) == len(set(groups))                   # distinct works, the sampled one first


@pytest.mark.parametrize("fmt", ["flat_cells", "aligned_columns"])
def test_flattened_tables_read_back(fmt):
    rows = [records.catalogue_row(_ws(i)) for i in (1, 2, 4)]
    keys = ["název", "autor", "rok", "překladatel"]
    data = records.render_data(fmt, "wikisource", keys, rows)
    grid = records.parse_flat(fmt, data, len(keys))
    assert grid[0] == ["název", "autor", "rok", "překladatel"]
    assert grid[2] == ["Dílo číslo 2/Kapitola 2", "–", "1852", "–"]
    assert len(grid) == 4
    if fmt == "flat_cells":
        assert data.split("\n")[:5] == ["název", "autor", "rok", "překladatel", "Dílo číslo 1/Kapitola 1"]
    else:
        lines = data.split("\n")
        assert lines[0].startswith("název" + " " * (len("Dílo číslo 1/Kapitola 1") - len("název") + 2) + "autor")
        assert all(line == line.rstrip() for line in lines)
    with pytest.raises(ValueError):
        records.parse_flat(fmt, data + ("\nnavíc" if fmt == "flat_cells" else "\njen  dva"), len(keys))


def test_flattened_table_is_stated_and_validated(cat_pool, tmp_path):
    tasks = task(TID, 8, route="catalogue_metadata",
                 parameters={"from_format": {"choice": {"flat_cells": 1, "aligned_columns": 1}},
                             "to_format": {"choice": {"json": 1, "markdown_table": 1}}, "type_normalization": "none"})
    run, _, _, recs = run_tasks(cat_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert {r["parameters"]["from_format"] for r in acc} == {"flat_cells", "aligned_columns"}
    gen = run.generators[TID]
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert gen.validate(r, r["target"]) == []
        user = pres.example(r, seed=0, epoch=0)["messages"][0]["content"]
        assert "„–“" in user                              # the flattening convention is stated
        if r["parameters"]["from_format"] == "flat_cells":   # and the columns, which fix the row length
            assert ", ".join(r["target"]["fields"]) in user
        broken = r["input"]["data"].replace("  ", " ") if r["parameters"]["from_format"] == "aligned_columns" \
            else r["input"]["data"].split("\n", 1)[1]    # a lost column boundary / a lost cell
        assert gen.validate({**r, "input": {"data": broken}}, r["target"])
