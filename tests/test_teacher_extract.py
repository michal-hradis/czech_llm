"""Extraction teacher generators of #34 (czech_gen/teacher_ext/extract.py): user-defined entity
categories, relations and events. Mock teachers only; accepted records pass the common
validation and are presented by the #24 presenter."""

import json
import re

import pytest

from czech_gen.interfaces import Reject, Skip
from czech_gen.teacher_ext.extract import (CustomEntitiesTeacher, EventsTeacher, RelationsTeacher, candidate_entities,
                                           category_names, event_fields, iso_problem)

from test_teacher_ext import _check_and_present, pool, run_tasks  # noqa: F401 (pytest fixture)
from test_teacher_gen import _text_of, numbered_sentences

NAMES = ("Josef Novák", "Karel Dvořák")
TITLES = {"Josef Novák": "Učitel", "Karel Dvořák": "Mlynář"}

TASKS = {
    "ext.custom_entities": {"n": 4, "sampler": "custom_entities_passage", "generator": "custom_entities_teacher",
                            "length_words": [30, 300], "random_share": 0.0, "hint_min_hits": 1,
                            "parameters": {"n_categories": 1, "category_source": "role_constraint",
                                           "exclusion": "explicit", "allow_nested": False}},
    "ext.relations": {"n": 3, "sampler": "relations_passage", "generator": "relations_teacher",
                      "length_words": [30, 300], "relation_set_size": [2, 4], "random_share": 1.0,
                      "parameters": {"mode": "attributes_of_entity"}},
    "ext.events": {"n": 3, "sampler": "events_passage", "generator": "events_teacher", "length_words": [40, 350],
                   "plain_share": 1.0, "field_sets": {"udalost datum misto citace": 1},
                   "parameters": {"event_filter": "none", "n_documents": 1}},
}


def _block(req) -> str:
    return req["messages"][1]["content"].split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]


def teacher(req, attempt):
    c = req["messages"][1]["content"]
    if c.startswith("Find in the Czech text"):
        cat = re.search(r'"category": "([^"|]+)', c).group(1)
        pos, neg = [], []
        for k, sent in enumerate(numbered_sentences(_block(req)), 1):
            for name in NAMES:
                if name in sent:
                    (pos if name == "Josef Novák" else neg).append({"text": name, "category": cat, "sentence": k})
        return json.dumps({"mentions": pos, "excluded": neg}, ensure_ascii=False)
    if c.startswith("Extract from the Czech text"):
        text = _text_of(req)
        rel = re.search(r'"vztah": "([^"|]+)', c).group(1)
        entity = re.search(r"subject is „([^“]+)“", c)
        out = []
        for name, title in TITLES.items():
            if f"{title} {name}" in text and (entity is None or entity.group(1) == name):
                out.append({"subjekt": name, "vztah": rel, "objekt": title})
        return json.dumps({"relations": out}, ensure_ascii=False)
    text = _text_of(req)
    first = text.split(".")[0] + "."
    return json.dumps({"events": [{"udalost": "první zpráva textu", "citace": first, "datum_text": None, "datum": None,
                                   "misto": None, "ucastnici": [], "vysledek": None}]}, ensure_ascii=False)


def test_extraction_teachers(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, TASKS, teacher)
    acc = {t: v.get("accepted", 0) for t, v in rep["progress"].items()}
    assert acc.get("ext.custom_entities", 0) >= 1 and acc.get("ext.relations", 0) >= 1 \
        and acc.get("ext.events", 0) >= 1, rep
    for r in recs:
        t = r.get("target")
        if not t or r["validation"]["status"] != "accepted":
            continue
        if r["task_id"] == "ext.custom_entities":
            assert t["label_set"] == category_names(r["input"]["categories"])
            assert all(r["input"]["text"][s["start"]:s["end"]] == s["text"] == "Josef Novák" for s in t["spans"])
            assert t["hard_negatives"] and all(s["text"] == "Karel Dvořák" for s in t["hard_negatives"])
        if r["task_id"] == "ext.relations":
            assert r["input"]["entity"] in NAMES and all(x["subjekt"] == r["input"]["entity"] for x in t["records"])
            assert set(t["fields"]["vztah"]["enum"]) == set(r["parameters"]["relation_set"])
        if r["task_id"] == "ext.events":
            assert list(t["fields"]) == ["udalost", "datum", "misto", "citace"]
            assert all(x["citace"] in r["input"]["text"] for x in t["records"])
    _check_and_present(run, pool, recs)


def test_custom_entities_checks():
    text = "Výstavu uspořádal spolek, instalaci řídil Václav Mrázek. Výstavu navštívil purkmistr Karel Dlouhý."
    inst = {"input": {"text": text, "categories": "pořadatelé (kdo akci pořádal; ne návštěvníci)"},
            "parameters": {"category_source": "role_constraint", "allow_nested": False}}
    ce = CustomEntitiesTeacher(None)
    ok = {"mentions": [{"text": "Václav Mrázek", "category": "pořadatelé", "sentence": 1}],
          "excluded": [{"text": "Karel Dlouhý", "category": "pořadatelé", "sentence": 2}]}
    t = ce.parse(inst, json.dumps(ok, ensure_ascii=False))
    assert [s["text"] for s in t["spans"]] == ["Václav Mrázek"] and t["label_set"] == ["pořadatelé"]
    assert [s["text"] for s in t["hard_negatives"]] == ["Karel Dlouhý"]
    with pytest.raises(Skip, match="hard negative"):
        ce.parse(inst, json.dumps({**ok, "excluded": []}, ensure_ascii=False))
    with pytest.raises(Reject, match="both as a mention and as excluded"):
        ce.parse(inst, json.dumps({**ok, "excluded": ok["mentions"]}, ensure_ascii=False))
    with pytest.raises(Reject, match="category from"):
        ce.parse(inst, json.dumps({"mentions": [{"text": "Václav Mrázek", "category": "hosté", "sentence": 1}]},
                                  ensure_ascii=False))
    with pytest.raises(Reject):                                       # not in its sentence
        ce.parse(inst, json.dumps({**ok, "mentions": [{"text": "Václava Mrázka", "category": "pořadatelé",
                                                       "sentence": 1}]}, ensure_ascii=False))
    open_inst = {**inst, "parameters": {"category_source": "open_category", "allow_nested": False}}
    assert ce.parse(open_inst, '{"mentions": [], "excluded": []}')["spans"] == []      # empty answer
    with pytest.raises(Reject):                    # a missing list is not an empty answer
        ce.parse(open_inst, '{"excluded": []}')
    assert category_names("a (x; y); b (z)") == ["a", "b"]


def test_relations_checks():
    text = "Bedřich Smetana se narodil 2. března 1824 v Litomyšli.\nJeho otec Fran-\ntišek Smetana byl sládkem."
    inst = {"input": {"text": text}, "parameters": {"mode": "relations_between_entities",
                                                    "relation_set": ["narozen_v", "příbuzný"]}}
    rt = RelationsTeacher(None)
    t = rt.parse(inst, json.dumps({"relations": [
        {"subjekt": "Bedřich Smetana", "vztah": "příbuzný", "objekt": "František Smetana"},
        {"subjekt": "Bedřich Smetana", "vztah": "narozen_v", "objekt": "Litomyšli"}]}, ensure_ascii=False))
    assert [r["vztah"] for r in t["records"]] == ["narozen_v", "příbuzný"]            # text order
    assert t["records"][1]["objekt"] == "Fran-\ntišek Smetana"                          # the source's exact form
    with pytest.raises(Reject, match="not one of"):
        rt.parse(inst, '{"relations": [{"subjekt": "Bedřich Smetana", "vztah": "funkce", "objekt": "sládkem"}]}')
    with pytest.raises(Reject, match="not written like this"):
        rt.parse(inst, '{"relations": [{"subjekt": "Bedřich Smetana", "vztah": "narozen_v", "objekt": "Litomyšl"}]}')
    with pytest.raises(Reject, match="repeated"):
        rt.parse(inst, json.dumps({"relations": [{"subjekt": "Bedřich Smetana", "vztah": "narozen_v",
                                                  "objekt": "Litomyšli"}] * 2}, ensure_ascii=False))
    with pytest.raises(Reject, match="must be a named person"):
        rt.parse(inst, '{"relations": [{"subjekt": "otec", "vztah": "příbuzný", "objekt": "Bedřich Smetana"}]}')
    ent = {**inst, "input": {"text": text, "entity": "František Smetana"}}
    with pytest.raises(Reject, match="not a mention of"):
        rt.parse(ent, '{"relations": [{"subjekt": "Litomyšli", "vztah": "narozen_v", "objekt": "Bedřich Smetana"}]}')
    assert candidate_entities("Dnes přišel Josef Novák.\nPotom What Child Is This a Jan\nNovák.") == ["Josef Novák"]
    assert candidate_entities("Učitel Josef Novák navrhl knihovnu.") == ["Josef Novák"]


def test_events_checks():
    text = ("Dne 3. září 1891 zahájena byla v Táboře hospodářská výstava. O týden později navštívil výstavu "
            "místodržitel.")
    inst = {"input": {"text": text}, "parameters": {"fields": ["udalost", "datum", "misto", "citace"]}}
    et = EventsTeacher(None)
    ev = {"udalost": "zahájení výstavy", "citace": "Dne 3. září 1891 zahájena byla v Táboře hospodářská výstava",
          "datum_text": "3. září 1891", "datum": "1891-09-03", "misto": "Táboře", "ucastnici": [], "vysledek": None}
    later = {"udalost": "návštěva místodržitele", "citace": "O týden později navštívil výstavu místodržitel.",
             "datum_text": "O týden později", "datum": None, "misto": None, "ucastnici": ["místodržitel"],
             "vysledek": None}
    t = et.parse(inst, json.dumps({"events": [later, ev]}, ensure_ascii=False))
    assert [r["udalost"] for r in t["records"]] == ["zahájení výstavy", "návštěva místodržitele"]   # text order
    assert list(t["records"][0]) == ["udalost", "datum", "misto", "citace"]                         # requested fields
    for bad, msg in (({"datum": "1891-09"}, "does not keep the date"), ({"datum": "1890-09-03"}, "year 1890"),
                     ({"misto": "Praze"}, "misto 'Praze'"), ({"citace": "zahájena byla výstava"}, "not copied exactly"),
                     ({"datum": None}, "give datum"), ({"udalost": " ".join(["slovo"] * 13)}, "at most 12 words")):
        with pytest.raises(Reject, match=msg):
            et.parse(inst, json.dumps({"events": [{**ev, **bad}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="listed twice"):
        et.parse(inst, json.dumps({"events": [ev, ev]}, ensure_ascii=False))
    two = et.parse(inst, json.dumps({"events": [ev, {**ev, "udalost": "výstava v Táboře"}]}, ensure_ascii=False))
    assert len(two["records"]) == 2                                   # two events of one sentence
    assert et.parse(inst, '{"events": []}')["records"] == []
    assert iso_problem("1891", "roku 1891") is None and iso_problem("1891-05", "v květnu 1891") is None
    assert "does not keep" in iso_problem("1891-05-01", "v květnu 1891")
    assert event_fields({"fields": ["citace", "udalost"]}) == ["udalost", "citace"]
    with pytest.raises(Skip):
        event_fields({"fields": ["datum"]})


def test_events_prepositions_and_pronoun_participants():
    """#66 wave 2 (#142 pilot): a leading v/ve is removed from datum_text and misto (na/u/při too
    for places), a meaning-bearing preposition stays, a pronoun participant is a reject."""
    text = "V květnu 1920 navštívil prezident Masaryk v Táboře výstavu. Před rokem 1900 ho zvolili starostou."
    inst = {"input": {"text": text}, "parameters": {"fields": ["udalost", "datum", "misto", "ucastnici", "citace"]}}
    et = EventsTeacher(None)
    ev = {"udalost": "návštěva výstavy", "citace": "V květnu 1920 navštívil prezident Masaryk v Táboře výstavu.",
          "datum_text": "V květnu 1920", "datum": "1920-05", "misto": "v Táboře", "ucastnici": ["prezident Masaryk"],
          "vysledek": None}
    t = et.parse(inst, json.dumps({"events": [ev]}, ensure_ascii=False))
    assert t["records"][0]["misto"] == "Táboře" and t["date_expressions"] == ["květnu 1920"]
    before = {"udalost": "zvolení starostou", "citace": "Před rokem 1900 ho zvolili starostou.",
              "datum_text": "Před rokem 1900", "datum": "1900", "misto": None, "ucastnici": ["ho"], "vysledek": None}
    with pytest.raises(Reject, match="pronouns"):
        et.parse(inst, json.dumps({"events": [before]}, ensure_ascii=False))
    t = et.parse(inst, json.dumps({"events": [{**before, "ucastnici": []}]}, ensure_ascii=False))
    assert t["date_expressions"] == ["Před rokem 1900"]
    with pytest.raises(Reject, match="another script"):
        et.parse(inst, json.dumps({"events": [{**before, "ucastnici": [], "udalost": "vzятí na vědomí"}]},
                                  ensure_ascii=False))
