"""Records following a given schema (#34, czech_gen/teacher_ext/schema.py). Mock teachers only;
accepted records pass the common validation and are presented by the #24 presenter."""

import json
import re

import pytest

from czech_gen.interfaces import Reject
from czech_gen.teacher_ext.schema import SchemaTeacher, field_specs, render_schema, KINDS

from test_teacher_ext import _check_and_present, pool, run_tasks  # noqa: F401 (pytest fixture)

TASKS = {"ext.schema_records": {"n": 3, "sampler": "schema_passage", "generator": "schema_teacher",
                                "length_words": [30, 400], "hint_min_hits": 1,
                                "parameters": {"n_fields": 3, "schema_style": "field_list",
                                               "verbatim_policy": "verbatim"}}}


def teacher(req, attempt):
    return json.dumps({"records": []})


def test_schema_teacher_run(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, TASKS, teacher)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc, rep
    for r in acc:
        assert r["target"]["records"] == [] and len(r["target"]["fields"]) == 3
        assert r["input"]["schema"].startswith("Záznam: ")
    _check_and_present(run, pool, recs)


def _inst(kind, names, policy="verbatim", text=None):
    text = text or ("Dne 3. května 1890 zemřel v Praze Josef Novák, učitel, ve věku 54 let. "
                    "V Brně zemřela 5. května 1890 Marie Dvořáková.")
    return {"input": {"text": text, "schema": "x"}, "parameters": {"verbatim_policy": policy},
            "strata": {"record_kind": kind, "schema_fields": " ".join(names)}}


def test_schema_checks():
    st = SchemaTeacher(None)
    inst = _inst("úmrtí", ["jmeno", "datum", "misto", "povolani"])
    out = {"records": [{"jmeno": "Marie Dvořáková", "datum": "5. května 1890", "misto": "Brně", "povolani": None},
                       {"jmeno": "Josef Novák", "datum": "3. května 1890", "misto": "Praze", "povolani": "učitel"}]}
    t = st.parse(inst, json.dumps(out, ensure_ascii=False))
    assert [r["jmeno"] for r in t["records"]] == ["Josef Novák", "Marie Dvořáková"]      # text order
    assert t["fields"]["datum"] == {"type": "str", "verbatim": True}
    with pytest.raises(Reject, match="not written like this"):
        st.parse(inst, json.dumps({"records": [{**out["records"][0], "misto": "Brno"}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="first field"):
        st.parse(inst, json.dumps({"records": [{**out["records"][0], "jmeno": None}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="not in the schema"):
        st.parse(inst, json.dumps({"records": [{**out["records"][0], "vek": 54}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="twice"):
        st.parse(inst, json.dumps({"records": out["records"][:1] * 2}, ensure_ascii=False))

    norm = _inst("úmrtí", ["jmeno", "vek", "datum", "misto"], "normalized")
    good = {"jmeno": "Josef Novák", "vek": 54, "datum": "1890-05-03", "misto": "Praha",
            "_zdroj": {"jmeno": "Josef Novák", "vek": "54 let", "datum": "3. května 1890", "misto": "v Praze"}}
    t = st.parse(norm, json.dumps({"records": [good]}, ensure_ascii=False))
    assert t["records"] == [{"jmeno": "Josef Novák", "vek": 54, "datum": "1890-05-03", "misto": "Praha"}]
    assert t["fields"]["vek"] == {"type": "int"} and t["fields"]["datum"] == {"type": "date"}
    for bad, msg in (({"datum": "1890-03-05"}, "datum"), ({"vek": 45}, "does not match"),
                     ({"misto": "Brno"}, "not the place"), ({"_zdroj": {"vek": "54 let"}}, "_zdroj")):
        with pytest.raises(Reject, match=msg):
            st.parse(norm, json.dumps({"records": [{**good, **bad}]}, ensure_ascii=False))
    assert st.parse(inst, '{"records": []}')["records"] == []
    with pytest.raises(Reject, match="missing"):                 # a missing list is not an empty answer
        st.parse(inst, '{"zaznamy": []}')


def test_schema_rendering():
    fields = KINDS["inzeráty"][2][:3] + KINDS["inzeráty"][2][4:]
    assert render_schema(fields, "field_list", "verbatim").startswith("predmet (co se nabízí nebo hledá; text), obec")
    js = json.loads(render_schema(fields, "json_schema", "normalized"))
    assert js["obec"] == "obec nebo město (místo v 1. pádě)" and "prodej / pronájem" in js["typ"]
    assert render_schema(fields, "table_header", "verbatim").startswith("| predmet | obec | cena | typ |")
    assert field_specs(fields, "verbatim")["typ"] == {"type": "enum", "enum": ["prodej", "pronájem", "koupě", "jiné"]}
    assert re.search(r"\| --- \| --- \| --- \| --- \|", render_schema(fields, "table_header", "verbatim"))


def test_schema_3_values():
    st = SchemaTeacher(None)
    text = ("Schůze spolku se konala 3. května 1890 v Horním\nDvořišti; předsedal jí Jiří Stříbrný, za-\n"
            "věšena byla vlajka. Pozdravil i Karla Nováka.")
    inst = _inst("osoby a funkce", ["jmeno", "funkce", "obec"], text=text)
    t = st.parse(inst, json.dumps({"records": [{"jmeno": "Jiří Stříbrný", "funkce": None, "obec": "Horním Dvořišti"}]},
                                  ensure_ascii=False))
    assert t["records"] == [{"jmeno": "Jiří Stříbrný", "funkce": None, "obec": "Horním\nDvořišti"}]  # the source's form
    assert st.validate({"input": {"text": text}}, t) == []
    with pytest.raises(Reject, match="only its jmeno"):          # a person merely mentioned
        st.parse(inst, json.dumps({"records": [{"jmeno": "Karla Nováka", "funkce": None, "obec": None}]},
                                  ensure_ascii=False))
    norm = _inst("osoby a funkce", ["jmeno", "funkce", "obec"], "normalized", text=text)
    good = {"jmeno": "Karel Novák", "funkce": None, "obec": "Horní Dvořiště",
            "_zdroj": {"jmeno": "Karla Nováka", "obec": "v Horním Dvořišti"}}
    t = st.parse(norm, json.dumps({"records": [good]}, ensure_ascii=False))
    assert t["records"] == [{"jmeno": "Karel Novák", "funkce": None, "obec": "Horní Dvořiště"}]
    assert t["fields"]["jmeno"] == {"type": "str"} and "jméno v 1. pádě" in render_schema(
        KINDS["osoby a funkce"][2], "field_list", "normalized")
    assert "jméno osoby; text" in render_schema(KINDS["osoby a funkce"][2], "field_list", "verbatim")
    for bad, msg in (({"jmeno": "Karel"}, "name written"), ({"obec": "Horní"}, "words of"),
                     ({"_zdroj": {"obec": "v Horním Dvořišti"}}, "_zdroj")):
        with pytest.raises(Reject, match=msg):
            st.parse(norm, json.dumps({"records": [{**good, **bad}]}, ensure_ascii=False))
    from czech_gen.teacher_ext.schema import _name_words
    assert _name_words("Adolf Procházka", "JUDr Adolf Procházku") and _name_words("Vlach", "poslance Vlacha")
    assert not _name_words("Karel", "Karla Nováka") and not _name_words("Josef Novák", "Karla Nováka")
