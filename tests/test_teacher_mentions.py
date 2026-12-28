"""Mentions of an entity and quotations (#34, czech_gen/teacher_ext/mentions.py). Mock teachers
only; accepted records pass the common validation and are presented by the #24 presenter."""

import json
import re

import pytest

from czech_gen.interfaces import Reject
from czech_gen.teacher_ext.mentions import CorefTeacher, QuotationTeacher, entity_counts, quoted_spans

from test_teacher_ext import _check_and_present, pool, run_tasks  # noqa: F401 (pytest fixture)
from test_teacher_gen import numbered_sentences

TASKS = {
    "ext.coreference": {"n": 3, "sampler": "coref_passage", "generator": "coref_teacher", "length_words": [40, 300],
                        "min_mentions": 1, "absent_share": 0.0,
                        "parameters": {"mode": "given_entity", "include_pronouns": True,
                                       "include_descriptions": True}},
    "ext.quotations": {"n": 3, "sampler": "quotation_passage", "generator": "quotation_teacher",
                       "length_words": [30, 300], "plain_share": 1.0,
                       "parameters": {"quote_type": "both", "with_speaker": True}},
}


def _block(req) -> str:
    return req["messages"][1]["content"].split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]


def teacher(req, attempt):
    c = req["messages"][1]["content"]
    if c.startswith("List every mention"):
        entity = re.search(r"entity „([^“]+)“", c).group(1)
        ms = [{"text": entity, "sentence": k} for k, s in enumerate(numbered_sentences(_block(req)), 1)
              if entity in s]
        return json.dumps({"mentions": ms}, ensure_ascii=False)
    qs = re.findall(r"^\[(Q\d+)\] ", c, re.M)
    return json.dumps({"direct": [{"id": q, "speech": True, "mluvci": None} for q in qs], "indirect": []})


def test_mention_teachers(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, TASKS, teacher)
    acc = {t: v.get("accepted", 0) for t, v in rep["progress"].items()}
    assert acc.get("ext.coreference", 0) >= 1 and acc.get("ext.quotations", 0) >= 1, rep
    for r in recs:
        t = r.get("target")
        if not t or r["validation"]["status"] != "accepted":
            continue
        if r["task_id"] == "ext.coreference":
            assert t["label_set"] == ["zmínka"] and t["spans"]
            assert all(s["text"] == r["input"]["entity"] for s in t["spans"])
        else:
            assert list(t["fields"]) == ["citace", "mluvci", "typ"]
    _check_and_present(run, pool, recs)


def test_coref_checks():
    text = "Karel Čapek se narodil v Malých Svatoňovicích. Spisovatel později žil v Praze, kde Čapek napsal " \
           "většinu svých her. Jeho bratr Josef byl malíř. Josef Čapek ilustroval knihy svého bratra."
    sent = {"mode": "given_entity", "include_pronouns": True, "include_descriptions": True}
    inst = {"input": {"text": text, "entity": "Karel Čapek"}, "parameters": sent}
    ct = CorefTeacher(None)
    ms = [{"text": "Karel Čapek", "sentence": 1}, {"text": "Spisovatel", "sentence": 2},
          {"text": "Čapek", "sentence": 2}, {"text": "Jeho", "sentence": 3}]
    t = ct.parse(inst, json.dumps({"mentions": ms}, ensure_ascii=False))
    assert [s["text"] for s in t["spans"]] == ["Karel Čapek", "Spisovatel", "Čapek", "Jeho"]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in t["spans"])
    with pytest.raises(Reject, match="reflexive"):
        ct.parse(inst, json.dumps({"mentions": ms + [{"text": "svých", "sentence": 2}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="verb"):
        ct.parse(inst, json.dumps({"mentions": ms + [{"text": "byl", "sentence": 3}]}, ensure_ascii=False))
    nopro = {**inst, "parameters": {**sent, "include_pronouns": False}}
    with pytest.raises(Reject, match="pronoun"):
        ct.parse(nopro, json.dumps({"mentions": ms}, ensure_ascii=False))
    nodesc = {**inst, "parameters": {**sent, "include_descriptions": False}}
    with pytest.raises(Reject, match="description"):
        ct.parse(nodesc, json.dumps({"mentions": ms}, ensure_ascii=False))
    with pytest.raises(Reject):                                           # not in its sentence
        ct.parse(inst, '{"mentions": [{"text": "Karla Čapka", "sentence": 1}]}')
    assert ct.parse(inst, '{"mentions": []}')["spans"] == []              # an absent entity
    with pytest.raises(Reject, match="missing"):                          # a missing list is not empty
        ct.parse(inst, '{"clusters": []}')
    cl = {"input": {"text": text}, "parameters": {**sent, "mode": "clusters"}}
    t = ct.parse(cl, json.dumps({"clusters": [
        [{"text": "Josef", "sentence": 3}, {"text": "Josef Čapek", "sentence": 4}],
        [{"text": "Karel Čapek", "sentence": 1}, {"text": "Čapek", "sentence": 2}]]}, ensure_ascii=False))
    assert [(s["text"], s["label"]) for s in t["spans"]] == [("Karel Čapek", "E1"), ("Čapek", "E1"),
                                                            ("Josef", "E2"), ("Josef Čapek", "E2")]
    assert t["label_set"] == ["E1", "E2"]
    with pytest.raises(Reject, match="at least two"):
        ct.parse(cl, '{"clusters": [[{"text": "Jeho", "sentence": 3}]]}')
    nested = ct.parse(cl, json.dumps({"clusters": [                       # "Čapek" inside "Josef Čapek" goes
        [{"text": "Karel Čapek", "sentence": 1}, {"text": "Čapek", "sentence": 2}],
        [{"text": "Josef Čapek", "sentence": 4}, {"text": "Čapek", "sentence": 4}]]}, ensure_ascii=False))
    assert nested["label_set"] == ["E1"] and len(nested["spans"]) == 2
    assert ct.parse(cl, '{"clusters": []}')["spans"] == []
    with pytest.raises(Reject, match="missing"):
        ct.parse(cl, '{"mentions": []}')
    assert entity_counts("Včera přijel Karel Čapek. Pak Čapek odjel a Čapkovi zavolal Jan Novák.") == [
        ("Karel Čapek", 3), ("Jan Novák", 1)]


def test_quotation_checks():
    text = ("Ministr financí uvedl: „Rozpočet letos nebude schodkový.“ Opozice naopak tvrdí, že vláda podceňuje "
            "výdaje na zdravotnictví. Včera vyšla kniha „Krakatit“.")
    assert [text[a:b] for a, b in quoted_spans(text)] == ["Rozpočet letos nebude schodkový.", "Krakatit"]
    q = 'Řekl: " Pojď sem. " A šel.'
    assert [q[a:b] for a, b in quoted_spans(q)] == ["Pojď sem."]              # whitespace trimmed
    inst = {"input": {"text": text}, "parameters": {"quote_type": "both", "with_speaker": True}}
    qt = QuotationTeacher(None)
    ok = {"direct": [{"id": "Q1", "speech": True, "mluvci": "Ministr financí"}, {"id": "Q2", "speech": False}],
          "indirect": [{"citace": "vláda podceňuje výdaje na zdravotnictví", "sentence": 2, "mluvci": "Opozice"}]}
    t = qt.parse(inst, json.dumps(ok, ensure_ascii=False))
    assert t["records"] == [
        {"citace": "Rozpočet letos nebude schodkový.", "mluvci": "Ministr financí", "typ": "přímá"},
        {"citace": "vláda podceňuje výdaje na zdravotnictví", "mluvci": "Opozice", "typ": "nepřímá"}]
    with pytest.raises(Reject, match="missing"):
        qt.parse(inst, json.dumps({**ok, "direct": ok["direct"][:1]}, ensure_ascii=False))
    with pytest.raises(Reject, match="že"):
        qt.parse(inst, json.dumps({**ok, "indirect": [{"citace": "že vláda podceňuje výdaje", "sentence": 2}]},
                                  ensure_ascii=False))
    with pytest.raises(Reject, match="copied exactly"):
        qt.parse(inst, json.dumps({**ok, "indirect": [{"citace": "vláda podcenila výdaje", "sentence": 2}]},
                                  ensure_ascii=False))
    far = {**ok, "indirect": [{"citace": "vláda podceňuje výdaje na zdravotnictví", "sentence": 2,
                               "mluvci": "Krakatit"}]}
    assert qt.parse(inst, json.dumps(far, ensure_ascii=False))["records"][1]["mluvci"] is None
    ind = {**inst, "parameters": {"quote_type": "indirect", "with_speaker": False}}
    with pytest.raises(Reject, match="inside a quoted span"):
        qt.parse(ind, '{"indirect": [{"citace": "Rozpočet letos nebude schodkový.", "sentence": 1}]}')
    with pytest.raises(Reject, match="missing 'indirect'"):        # a missing list is not an empty one
        qt.parse(inst, json.dumps({"direct": ok["direct"]}, ensure_ascii=False))
    with pytest.raises(Reject, match="missing 'direct'"):
        qt.parse(inst, json.dumps({"indirect": ok["indirect"]}, ensure_ascii=False))
    t = qt.parse(ind, json.dumps(ok, ensure_ascii=False))          # direct entries ignored
    assert t["records"] == [{"citace": "vláda podceňuje výdaje na zdravotnictví", "typ": "nepřímá"}]
    assert list(t["fields"]) == ["citace", "typ"]
    over = {**ok, "indirect": ok["indirect"] + [{"citace": "podceňuje výdaje", "sentence": 2, "mluvci": "Opozice"}]}
    with pytest.raises(Reject, match="overlapping"):                # one quotation in two parts (#66)
        qt.parse(inst, json.dumps(over, ensure_ascii=False))
