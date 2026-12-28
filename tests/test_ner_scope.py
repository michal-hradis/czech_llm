"""ext.ner scope variants of #136 (czech_gen/teacher_ext/ner_scope.py): persons with their roles,
organizations without political parties, and the contrast projections at export. Mock teachers
only; accepted records pass the common validation and are presented."""

import copy
import json

import pytest

from czech_gen import units
from czech_gen.interfaces import Reject, Skip
from czech_gen.present import Presenter
from czech_gen.present import export as exp
from czech_gen.teacher_ext.ner_scope import (NerScopeTeacher, STRONG_PARTY, party_hints, role_hints)

from test_teacher_ext import CAT, _check_and_present, pool, run_tasks  # noqa: F401 (pytest fixture)
from test_teacher_gen import _text_of, numbered_sentences

ROLES = {"Josef Novák": "Učitel", "Karel Dvořák": "Mlynář"}
TASK = {"ext.ner": {"n": 4, "sampler": "ner_scope_passage", "generator": "ner_scope_teacher",
                    "length_words": [30, 300], "hint_share": 1.0, "scopes": {"roles": 1.0}}}


def _inst(text: str, scope: str) -> dict:
    p = {"label_set": "subset", "allow_nested": False, "dedup": "types", "titles": "excluded",
         "roles": "excluded", "organizations": "all"}
    if scope == "roles":
        p.update(roles="included", titles="included")
    else:
        p["organizations"] = "no_parties"
    return {"parameters": p, "input": {"text": text, "label_set": "osoba" if scope == "roles" else "organizace"}}


def _sent(text: str, s: str) -> int:
    return next(i for i, (a, b) in enumerate(units.sentence_spans(text), 1) if s in text[a:b])


def roles_teacher(req, attempt):
    text = _text_of(req)
    out = []
    for k, sent in enumerate(numbered_sentences(text), 1):
        for name, role in ROLES.items():
            if name in sent:
                out.append({"text": name, "sentence": k, "role": role, "role_position": "before"})
    return json.dumps({"persons": out}, ensure_ascii=False)


def test_roles_run_validates_and_presents(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, TASK, roles_teacher)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc, [r["validation"] for r in recs][:2]
    for r in acc:
        assert r["parameters"]["roles"] == "included" and r["target"]["label_set"] == ["osoba"]
        for s in r["target"]["spans"]:
            assert r["input"]["text"][s["start"]:s["end"]] == s["text"]
            assert s["text"] in ("Učitel Josef Novák", "Mlynář Karel Dvořák")
        assert [n["text"] for n in r["target"]["components"]["names"]] == \
            [s["text"].split(" ", 1)[1] for s in r["target"]["spans"]]
    _check_and_present(run, pool, acc)
    # the contrast: the same text, the names only, each instruction stating its choice
    pres = Presenter(CAT)
    r = acc[0]
    c = exp.project_scope_contrast(r)
    assert c["parameters"]["roles"] == "excluded" and c["record_id"].endswith("~names")
    assert [s["text"] for s in c["target"]["spans"]] == [n["text"] for n in r["target"]["components"]["names"]]
    a, b = pres.example(r, epoch=1), pres.example(c, epoch=1)
    assert a["messages"][1]["content"] != b["messages"][1]["content"]
    assert pres.values(c)["_roled"] and pres.values(r)["_roled"]


def test_roles_before_after_and_titles():
    g = NerScopeTeacher(None)
    text = ("Projev přednesl starosta Ing. Jan Novák. Hostem byl Petr Malý, ředitel základní školy, "
            "a jeho bratr Pavel Malý.")
    inst = _inst(text, "roles")
    out = json.dumps({"persons": [
        {"text": "Jan Novák", "sentence": 1, "role": "starosta", "role_position": "before"},
        {"text": "Petr Malý", "sentence": 2, "role": "ředitel základní školy", "role_position": "after"},
        {"text": "Pavel Malý", "sentence": 2, "role": None, "role_position": None}]}, ensure_ascii=False)
    t = g.parse(inst, out)
    assert [s["text"] for s in t["spans"]] == ["starosta Ing. Jan Novák", "Petr Malý, ředitel základní školy",
                                               "Pavel Malý"]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in t["spans"])
    assert [s["text"] for s in t["components"]["names"]] == ["Jan Novák", "Petr Malý", "Pavel Malý"]
    assert t["components"]["roles"] == 2
    # a role not adjacent to the name, or one covering another person, is rejected
    bad = json.dumps({"persons": [{"text": "Pavel Malý", "sentence": 2, "role": "ředitel základní školy",
                                   "role_position": "before"}]}, ensure_ascii=False)
    with pytest.raises(Reject, match="directly before"):
        g.parse(inst, bad)
    cover = "Ředitel Petr Malý a Pavel Malý přišli."
    with pytest.raises(Reject, match="covers another person"):
        g.parse(_inst(cover, "roles"), json.dumps({"persons": [
            {"text": "Petr Malý", "sentence": 1, "role": None},
            {"text": "Pavel Malý", "sentence": 1, "role": "Ředitel Petr Malý a", "role_position": "before"}]}))
    with pytest.raises(Reject, match="common noun"):
        g.parse(_inst("Přišel Brňák Pavel Malý.", "roles"), json.dumps({"persons": [
            {"text": "Pavel Malý", "sentence": 1, "role": "Brňák", "role_position": "before"}]}))


def test_courtesy_words_and_plain_keep():
    g = NerScopeTeacher(None)
    text = "Pan poslanec Jan Novák mluvil. Pak přišel Petr Malý."
    with pytest.raises(Reject, match="courtesy"):
        g.parse(_inst(text, "roles"), json.dumps({"persons": [
            {"text": "Jan Novák", "sentence": 1, "role": "Pan poslanec", "role_position": "before"}]}))
    inst = dict(_inst(text, "roles"), strata={"keep_plain": False})
    with pytest.raises(Skip, match="plain_keep"):
        g.parse(inst, json.dumps({"persons": [{"text": "Petr Malý", "sentence": 2, "role": None}]}))
    t = g.parse(inst, json.dumps({"persons": [
        {"text": "Jan Novák", "sentence": 1, "role": "poslanec", "role_position": "before"}]}))
    assert [s["text"] for s in t["spans"]] == ["poslanec Jan Novák"]


def test_no_parties_and_lexicon_check():
    g = NerScopeTeacher(None)
    text = "Návrh podpořili poslanci ODS a Občanské demokratické strany, proti byla vláda i odbory ČMKOS."
    inst = _inst(text, "no_parties")
    ok = json.dumps({"organizations": [
        {"text": "ODS", "sentence": 1, "party": "yes"},
        {"text": "Občanské demokratické strany", "sentence": 1, "party": "yes"},
        {"text": "vláda", "sentence": 1, "party": "no"},
        {"text": "ČMKOS", "sentence": 1, "party": "no"}]}, ensure_ascii=False)
    t = g.parse(inst, ok)
    assert [s["text"] for s in t["spans"]] == ["vláda", "ČMKOS"]
    assert [s["text"] for s in t["components"]["parties"]] == ["ODS", "Občanské demokratické strany"]
    assert len(t["components"]["all"]) == 4
    wrong = ok.replace('"ODS", "sentence": 1, "party": "yes"', '"ODS", "sentence": 1, "party": "no"')
    with pytest.raises(Reject, match="political parties"):
        g.parse(inst, wrong)
    organ = ok.replace('"vláda", "sentence": 1, "party": "no"', '"vláda", "sentence": 1, "party": "organ"')
    with pytest.raises(Skip):
        g.parse(inst, organ)
    # the contrast: all organizations, the parties included
    rec = {"record_id": "r", "task_id": "ext.ner", "parameters": inst["parameters"], "input": inst["input"],
           "target": t, "generation": {}}
    c = exp.project_scope_contrast(copy.deepcopy(rec))
    assert c["parameters"]["organizations"] == "all" and len(c["target"]["spans"]) == 4
    rec["target"] = {**t, "components": {**t["components"], "parties": []}}
    assert exp.project_scope_contrast(rec) is None          # no party: no contrast


def test_hints():
    assert role_hints("Projev přednesl starosta obce Jan Novák.")
    assert role_hints("Učitel Josef Novák navrhl")
    assert not role_hints("Jan Novák přednesl projev.")
    assert party_hints("Hlasovali poslanci ODS.") and party_hints("členové sociální demokracie")
    assert party_hints("předseda Komunistické strany Československa") and not party_hints("na levé straně Vltavy")
    assert not party_hints("Obecní zastupitelstvo hlasovalo.")
    assert STRONG_PARTY.search("Strana zelených") and STRONG_PARTY.search("KSČ")
    assert not STRONG_PARTY.search("Stranický výbor") and not STRONG_PARTY.search("ODS Praha")


def _fixture(task_id):
    from pathlib import Path
    path = Path(__file__).parent / "fixtures" / "present" / "records.jsonl"
    return next(json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if f'"task_id": "{task_id}"' in x)


def test_relation_subset_projection():
    import random
    rec = _fixture("ext.relations")
    pres = Presenter(CAT)
    got = [exp.project_relation_subset(rec, random.Random(k)) for k in range(40)]
    got = [g for g in got if g]
    assert got
    for g in got:
        rels = g["parameters"]["relation_set"]
        assert 1 <= len(rels) <= 2 and set(rels) < set(rec["parameters"]["relation_set"])
        assert g["target"]["fields"]["vztah"]["enum"] == rels
        assert [x for x in rec["target"]["records"] if x["vztah"] in rels] == g["target"]["records"]
        assert [x.split(" ", 1)[0] for x in g["input"]["relation_set"].split("; ")] == rels
        ex = pres.example(g, epoch=0)
        assert ex is not None and all(r.split(" ")[0] in ex["messages"][0]["content"] for r in rels)
    assert sum(bool(g["target"]["records"]) for g in got) > len(got) / 2      # mostly with an answer


def test_event_fields_projection():
    import random
    rec = _fixture("ext.events")
    rec = copy.deepcopy(rec)
    pres = Presenter(CAT)
    have = list(rec["target"]["fields"])
    sets = ["udalost datum", "udalost misto", "udalost datum citace"]
    g = exp.project_event_fields(rec, random.Random(0), sets)
    if g is None:
        assert not any(set(s.split()) < set(have) for s in sets)
        return
    keep = g["parameters"]["fields"]
    assert set(keep) < set(have) and list(g["target"]["fields"]) == keep
    assert all(list(r) == keep for r in g["target"]["records"])
    assert pres.example(g, epoch=0) is not None
