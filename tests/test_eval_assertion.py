"""Assertion status (#36): sem.assertion_status statements made by cue rules from single-cue
sentences and labelled by a blind teacher (czech_gen/evaluation/assertion.py). Mock teachers only."""

from __future__ import annotations

import json
import re

import pytest

from czech_gen.evaluation.assertion import STATUS, classify, statement
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record

from test_teacher_gen import CAT, Mock, config, pool  # noqa: F401

SPEC = {"sem.assertion_status": {"n": 8, "sampler": "assertion_statements", "generator": "assertion_status_teacher",
                                 "length_words": [15, 150], "plain_share": 0.2,
                                 "parameters": {"n_statements": {"choice": {1: 1, 2: 1, 3: 1}}}}}

CASES = [
    ("Ministr Karel Dyba uvedl, že těžba uranu bude omezena na 300 tun ročně.", "attributed",
     "Těžba uranu bude omezena na 300 tun ročně.", "uvedl, že"),
    ("Nová silnice bude hotová do konce roku, řekl starosta obce.", "attributed",
     "Nová silnice bude hotová do konce roku.", "řekl starosta obce"),
    ("Výnos z písní prý poskytl nakladateli potřebný kapitál.", "attributed",
     "Výnos z písní poskytl nakladateli potřebný kapitál.", "prý"),
    ("Požár možná vznikl od lampy ve stodole.", "possible", "Požár vznikl od lampy ve stodole.", "možná"),
    ("Zřejmě vznikl požár od lampy ve stodole.", "possible", "Vznikl požár od lampy ve stodole.", "Zřejmě"),
    ("Je pravděpodobné, že obec opraví most přes potok.", "possible", "Obec opraví most přes potok.",
     "Je pravděpodobné, že"),
    ("Pokud dotace přijde včas, obec opraví most přes potok.", "conditional", "Obec opraví most přes potok.",
     "Pokud dotace přijde včas"),
    ("Výpis bude uložen na poště v místě bydliště, pokud si ho adresát nevyzvedne.", "conditional",
     "Výpis bude uložen na poště v místě bydliště.", "pokud si ho adresát nevyzvedne"),
    ("Rozpočet stavby obce Lhota nebyl schválen.", "denied", "Rozpočet stavby obce Lhota byl schválen.", "nebyl"),
    ("Obec opraví most přes potok v příštím roce.", "asserted", "Obec opraví most přes potok v příštím roce.", ""),
]
UNUSED = [
    "Rozpočet stavby zatím nebyl schválen ani projednán.",          # two negative cues
    "Podle starosty bude silnice možná hotová do konce roku.",     # attribution and a hedge, no rule
    "Pokud se výpis ztratí, bude uložen na poště.",                # the statement's subject is in the condition
    "Kdyby dotace nepřišla, musela by si obec vzít úvěr.",         # conditional mood
    "Řekl: „Most bude hotový.“",                                   # a quotation
    "Bude most hotový do konce roku?",                             # a question
    "Rozpočet stavby zatím nebyl schválen obcí.",                  # "zatím byl" is no plain affirmative
    "Tradiční medicína není stará sto let, ale tisíce let.",       # a contrasted negation
    "Ústav povolil jed, který byl možná nebezpečný.",              # the hedge is in a relative clause
    "To evidentně nebyl ten vůz, ve kterém jezdí prezident.",      # continues the discourse
    "Starosta nemůže podepsat smlouvu o prodeji pozemků.",         # a negated modal
    "A tady v Kolíně jsme instalovali nové zařízení, říká ředitel.",  # first person, a conjunction first
    "Kamarádka tvrdí, že se v tiskárně ztratila kniha.",           # the clause starts with a clitic
    "Pozorovatelé se voleb zúčastnili, upozornili na prohřešky.",  # a verb of saying with an object, no speaker
    "Letos to má být dvacet pět milionů tun uhlí.",                # "má být" reports
    "Někteří uvádějí, že by se bez důchodců obešli úplně.",        # the clause starts with a clitic
    "Služby v oblasti energetiky nabízí firma ve všech krajích, vyjmenovává dále.",  # a reporting tag
]


@pytest.mark.parametrize("sentence,status,stmt,cue", CASES)
def test_cue_rules(sentence, status, stmt, cue):
    c = classify(sentence)
    assert c is not None and c["status"] == status and c["cue"] == cue, c
    assert statement(sentence, c) == stmt


@pytest.mark.parametrize("sentence", UNUSED)
def test_sentences_without_one_usable_cue_are_not_used(sentence):
    assert classify(sentence) is None


def _sentence_of(text, stmt):
    from czech_gen import units
    for a, b in units.sentence_spans(text):
        c = classify(text[a:b])
        if c and statement(text[a:b], c) == stmt:
            return c
    raise AssertionError(stmt)


class Teacher:
    """Labels each statement by the rule of its sentence; `opinion_for` answers názor for
    statements containing that word (a disagreement)."""

    def __init__(self, opinion_for=None):
        self.opinion_for = opinion_for

    def __call__(self, req, attempt):
        c = req["messages"][-1]["content"]
        text = re.search(r"<<<\n(.*?)\n>>>", c, re.S).group(1)
        sts = dict(re.findall(r"(?m)^(\d+)\. (.*)$", c.split("STATEMENTS:\n", 1)[1].split("\n\nJSON:", 1)[0]))
        out = {}
        for k, s in sts.items():
            st = _sentence_of(text, s)["status"]
            if self.opinion_for and self.opinion_for in s:
                st = "opinion"
            out[k] = st
        return json.dumps({"labels": out})


def _run(pool, tmp_path, teacher, spec=SPEC):  # noqa: F811
    run = Run(config(spec), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
        recs = list(st.records().values())
    return run, recs


def test_assertion_chain(pool, tmp_path):  # noqa: F811
    run, recs = _run(pool, tmp_path, Teacher())
    rs = [r for r in recs if r["task_id"] == "sem.assertion_status"]
    assert rs and {r["validation"]["status"] for r in rs} == {"accepted"}, [r["validation"] for r in rs]
    statuses = {v["status"] for r in rs for v in r["strata"]["construction"].values()}
    assert "attributed" in statuses and "asserted" in statuses, statuses
    p = Presenter(CAT)
    for r in rs:
        assert check_record(r, pool, CAT, run.generators["sem.assertion_status"], run.expected_provenance()) == []
        assert sorted(r["target"]["per_item"]) == sorted(r["input"]["statements"])
        assert r["parameters"]["n_statements"] == len(r["input"]["statements"])
        for k, v in r["target"]["per_item"].items():
            assert v == [STATUS[r["strata"]["construction"][k]["status"]]]
        assert ("explanation" in r["target"]) == (len(r["input"]["statements"]) == 1)
        assert p.example(r, seed=0, epoch=0) is not None
    gen = run.generators["sem.assertion_status"]
    assert gen.pool is not None
    bad = json.loads(json.dumps(rs[0]))
    k = next(iter(bad["strata"]["construction"]))
    bad["strata"]["construction"][k]["status"] = "possible"
    bad["target"]["construction"][k] = "possible"
    bad["target"]["verifier"][k] = "possible"
    assert any("cue rule" in x for x in gen.validate(bad, bad["target"]))


def test_disagreement_is_skipped_unless_the_verifier_labels(pool, tmp_path):  # noqa: F811
    run, recs = _run(pool, tmp_path, Teacher(opinion_for="a"))
    rs = [r for r in recs if r["task_id"] == "sem.assertion_status"]
    skipped = [r for r in rs if r["validation"]["status"] == "skipped"]
    assert skipped and all("differ from the cue rules" in " ".join(r["validation"].get("problems") or [])
                           or "differ" in json.dumps(r["validation"], ensure_ascii=False) for r in skipped)
    spec = {"sem.assertion_status": {**SPEC["sem.assertion_status"], "label_from": "verifier"}}
    run, recs = _run(pool, tmp_path / "v", Teacher(opinion_for="a"), spec)
    rs = [r for r in recs if r["task_id"] == "sem.assertion_status"]
    assert {r["validation"]["status"] for r in rs} == {"accepted"}
    assert any("názor" in [x[0] for x in r["target"]["per_item"].values()] for r in rs)
    for r in rs:
        assert check_record(r, pool, CAT, run.generators["sem.assertion_status"], run.expected_provenance()) == []


def test_label_from_is_checked(pool, tmp_path):  # noqa: F811
    spec = {"sem.assertion_status": {**SPEC["sem.assertion_status"], "label_from": "judge"}}
    with pytest.raises(SpecError):
        Run(config(spec), pool, CAT)


@pytest.mark.parametrize("label_from", ["agreement", "verifier"])
def test_validation_rebuilds_per_item_from_the_selected_annotation(pool, tmp_path, label_from):  # noqa: F811
    spec = {"sem.assertion_status": {**SPEC["sem.assertion_status"], "label_from": label_from}}
    run, recs = _run(pool, tmp_path, Teacher(opinion_for="Výtěžek" if label_from == "verifier" else None), spec)
    gen = run.generators["sem.assertion_status"]
    rs = [r for r in recs if r["task_id"] == "sem.assertion_status" and r["validation"]["status"] == "accepted"]
    assert rs
    for r in rs:
        assert gen.validate(r, r["target"]) == []
        for k, v in r["target"]["per_item"].items():      # a wrong but otherwise valid label
            wrong = json.loads(json.dumps(r["target"]))
            wrong["per_item"][k] = ["text to popírá" if v != ["text to popírá"] else "text to tvrdí"]
            assert any("per_item is not the labels" in x for x in gen.validate(r, wrong)), (k, wrong)
        wrong = json.loads(json.dumps(r["target"]))
        wrong["per_item"].pop(next(iter(wrong["per_item"])))
        assert gen.validate(r, wrong)
        wrong = json.loads(json.dumps(r["target"]))
        wrong["verifier"][next(iter(wrong["verifier"]))] = "unknown"
        assert gen.validate(r, wrong)
    # the reported case: construction and verifier asserted, per_item denied
    if any("asserted" in r["target"]["verifier"].values() for r in rs):
        r = next(r for r in rs if "asserted" in r["target"]["verifier"].values())
        k = next(k for k, v in r["target"]["verifier"].items() if v == "asserted")
        wrong = json.loads(json.dumps(r["target"]))
        wrong["per_item"][k] = ["text to popírá"]
        assert gen.validate(r, wrong)
