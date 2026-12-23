"""rw.entity_replace, routes on real text (#58): UD gold proper nouns (czech_gen/det/rename_ud.py)
and a teacher locating the mentions (czech_gen/teacher_ext/rename.py)."""

from __future__ import annotations

import json

import pytest

from czech_gen.det import rename_ud as ru
from czech_gen.det.rename import full
from czech_gen.interfaces import Reject, Skip
from czech_gen.teacher_ext import rename as tr

GIV = {"NameType": "Giv", "Number": "Sing", "Gender": "Masc"}
SUR = {"NameType": "Sur", "Number": "Sing", "Gender": "Masc"}


def toks(text: str, spec: list[tuple]) -> list[dict]:
    """Anchored tokens: (form, lemma, upos, feats) in text order."""
    out, cur = [], 0
    for form, lemma, upos, feats in spec:
        k = text.index(form, cur)
        out.append({"form": form, "lemma": lemma, "upos": upos, "feats": feats, "start": k, "end": k + len(form)})
        cur = k + len(form)
    return out


def name(form, lemma, kind, case, gender="Masc"):
    return (form, lemma, "PROPN", {**(GIV if kind == "giv" else SUR), "Case": case, "Gender": gender})


TEXT = "Petr Pavlík přišel. S Petrem Pavlíkem mluvil Jan Hora. Pavlíkovi to vadilo."
TOKS = toks(TEXT, [name("Petr", "Petr", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"),
                   ("přišel", "přijít", "VERB", {}), (".", ".", "PUNCT", {}), ("S", "s", "ADP", {}),
                   name("Petrem", "Petr", "giv", "Ins"), name("Pavlíkem", "Pavlík", "sur", "Ins"),
                   ("mluvil", "mluvit", "VERB", {}), name("Jan", "Jan", "giv", "Nom"),
                   name("Hora", "Hora", "sur", "Nom"), (".", ".", "PUNCT", {}),
                   name("Pavlíkovi", "Pavlík", "sur", "Dat"), ("to", "to", "PRON", {}),
                   ("vadilo", "vadit", "VERB", {}), (".", ".", "PUNCT", {})])
KEY = ("Petr", "Pavlík", "male")


# ----------------------------------------------------------------------------- UD gold route

def test_ud_mentions_full_and_surname_with_cases():
    mentions, why = ru.mentions_for(TOKS, TEXT, KEY)
    assert why is None
    assert [(f, c, TEXT[s:e]) for f, c, s, e in mentions] == [
        ("full", "nom", "Petr Pavlík"), ("full", "ins", "Petrem Pavlíkem"), ("surname", "dat", "Pavlíkovi")]
    # the other person is a person of its own, not a mention
    assert ru.mentions_for(TOKS, TEXT, ("Jan", "Hora", "male"))[0][0][2:] == [TEXT.index("Jan Hora"),
                                                                             TEXT.index("Jan Hora") + 8]


@pytest.mark.parametrize("text,spec,reason", [
    # the given name alone could be another Petr
    ("Petr Pavlík přišel. Petr odešel.",
     [name("Petr", "Petr", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"), ("přišel", "přijít", "VERB", {}),
      (".", ".", "PUNCT", {}), name("Petr", "Petr", "giv", "Nom"), ("odešel", "odejít", "VERB", {}),
      (".", ".", "PUNCT", {})], "given name occurs alone"),
    # another person with the same surname
    ("Petr Pavlík a Jan Pavlík přišli.",
     [name("Petr", "Petr", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"), ("a", "a", "CCONJ", {}),
      name("Jan", "Jan", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"), ("přišli", "přijít", "VERB", {}),
      (".", ".", "PUNCT", {})], "same surname"),
    # a possessive adjective would keep the old name
    ("Petr Pavlík přišel. Pavlíkův dům stál.",
     [name("Petr", "Petr", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"), ("přišel", "přijít", "VERB", {}),
      (".", ".", "PUNCT", {}), ("Pavlíkův", "Pavlíkův", "ADJ", {}), ("dům", "dům", "NOUN", {}),
      ("stál", "stát", "VERB", {}), (".", ".", "PUNCT", {})], "derived from the surname"),
    # part of a longer name
    ("Petr Pavel Pavlík přišel. Petr Pavlík odešel.",
     [name("Petr", "Petr", "giv", "Nom"), name("Pavel", "Pavel", "giv", "Nom"), name("Pavlík", "Pavlík", "sur", "Nom"),
      ("přišel", "přijít", "VERB", {}), (".", ".", "PUNCT", {}), name("Petr", "Petr", "giv", "Nom"),
      name("Pavlík", "Pavlík", "sur", "Nom"), ("odešel", "odejít", "VERB", {}), (".", ".", "PUNCT", {})],
     "longer name"),
])
def test_ud_ambiguous_references_are_refused(text, spec, reason):
    mentions, why = ru.mentions_for(toks(text, spec), text, KEY)
    assert mentions == [] and reason in why


def test_preposition_vocalization_guard():
    assert ru.prep_ok("Mluvil s ", "Petrem", "Michalem")
    assert not ru.prep_ok("Mluvil s ", "Petrem", "Zuzanou")          # se Zuzanou
    assert not ru.prep_ok("Šel ke ", "Karlovi", "Petru")              # k Petru
    assert ru.prep_ok("Šel ke ", "Karlovi", "Kateřině")
    assert ru.prep_ok("Řekl ", "Petr", "Zuzana")                      # no preposition


def test_ud_target_and_validation(monkeypatch):
    mentions, _ = ru.mentions_for(TOKS, TEXT, KEY)
    new = {"first": "Michal", "last": "Dvořák", "female": False}
    recipe = {"rule": "ud_person_mentions-1", "route": "ud_gold", "no_match": False, "person": list(KEY),
              "new": new, "mentions": mentions}
    rec = {"input": {"text": TEXT, "old": "Petr Pavlík", "new": full(new, "nom"), "new_acc": full(new, "acc")},
           "parameters": {"n_mentions": 3, "gender": "male", "mention_style": "full_and_surname"},
           "derived": [{"field": "old", "kind": "given", "rule": "x", "params": {"recipe": recipe}}],
           "sources": [{"role": "main", "doc_id": "d", "start": 0, "end": len(TEXT)}]}

    class Pool:
        def get(self, _):
            return {"id": "d", "text": TEXT}

    monkeypatch.setattr(ru, "_tokens_in", lambda doc, span: TOKS)
    gen = ru.UdRenameTarget(Pool())
    target = gen.target(rec)
    assert target["text"] == "Michal Dvořák přišel. S Michalem Dvořákem mluvil Jan Hora. Dvořákovi to vadilo."
    assert gen.validate(rec, target) == []
    bad = json.loads(json.dumps(rec))
    bad["derived"][0]["params"]["recipe"]["mentions"] = mentions[:2]          # a missed mention
    bad["parameters"]["n_mentions"] = 2
    t2 = gen.target(bad)
    assert any("not those of the UD annotation" in p for p in gen.validate(bad, t2))
    zuz = json.loads(json.dumps(rec))                                          # s Petrem -> se Zuzanou
    zuz["derived"][0]["params"]["recipe"]["new"] = {"first": "Zuzana", "last": "Dvořáková", "female": True}
    assert any("preposition" in p for p in gen.validate(zuz, gen.target(zuz)))


# ----------------------------------------------------------------------------- teacher route

def test_candidates_need_a_table_first_name_in_the_nominative():
    text = ("Ministr Jan Novák řekl, že Petra Nováka nezná. Včera přijela Jana Horká a "
            "Karel Hynek Mácha. Podle Karla Nováka mluvil Petr Svoboda.")
    assert tr.candidates(text) == [("Jan", "Novák", False), ("Jana", "Horká", True), ("Petr", "Svoboda", False)]


def test_surname_stems():
    assert [tr._stem(x) for x in ("Marek", "Pavlíček", "Svoboda", "Novák", "Nováková")] == \
        ["Mar", "Pavlíč", "Svobod", "Nová", "Novákov"]


T_TEXT = "Petr Smrž přišel včas. S Petrem Smržem se pak setkal starosta a Smržovi poděkoval."
T_INST = {"task_id": "rw.entity_replace", "parameters": {"gender": "male"},
          "input": {"text": T_TEXT, "old": "Petr Smrž", "new": "Karel Fiala", "new_acc": "Karla Fialu"},
          "derived": [{"field": "old", "kind": "given", "rule": "x",
                       "params": {"first": "Petr", "surname": "Smrž",
                                  "new": {"first": "Karel", "last": "Fiala", "female": False}}}]}


def answer(*ms) -> str:
    return json.dumps({"mentions": [{"text": t, "occurrence": o, "kind": k, "case": c} for t, o, k, c in ms]})


def test_teacher_mentions_are_inflected_by_code():
    gen = tr.RenameTeacher()
    tgt = gen.parse(T_INST, answer(("Petr Smrž", 1, "full", "nom"), ("Petrem Smržem", 1, "full", "ins"),
                                   ("Smržovi", 1, "surname", "dat")))
    assert tgt["text"] == "Karel Fiala přišel včas. S Karlem Fialou se pak setkal starosta a Fialovi poděkoval."
    rec = {**T_INST, "target": tgt}
    assert gen.validate(rec, tgt) == []
    assert gen.generation()["label_quality"] == "silver" and gen.generation()["route"] == "teacher"


def test_teacher_answers_are_checked():
    gen = tr.RenameTeacher()
    with pytest.raises(Reject, match="stem but is not a listed mention"):        # a missed mention
        gen.parse(T_INST, answer(("Petr Smrž", 1, "full", "nom"), ("Petrem Smržem", 1, "full", "ins")))
    with pytest.raises(Reject, match=r"not a dative \(3. pád\) full-name form"):             # the first name's case
        gen.parse(T_INST, answer(("Petr Smrž", 1, "full", "nom"), ("Petrem Smržem", 1, "full", "dat"),
                                 ("Smržovi", 1, "surname", "dat")))
    with pytest.raises(Reject, match="does not occur"):
        gen.parse(T_INST, answer(("Petr Smrž", 2, "full", "nom")))
    with pytest.raises(Skip):                                                    # a possessive cannot be renamed
        gen.parse(T_INST, answer(("Smržův", 1, "other", "nom")))


def test_person_order_tolerates_unknown_gender():
    people = [("Jan", "Novák", None), ("Jan", "Novák", "male"), ("Eva", "Nová", "female")]
    assert sorted(people, key=ru.person_key)[0] == ("Eva", "Nová", "female")
    assert sorted(people, key=ru.person_key)[1:] == [("Jan", "Novák", None), ("Jan", "Novák", "male")]
