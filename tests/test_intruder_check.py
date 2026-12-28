"""seg.intruder route judge_checked (#136, czech_gen/teacher_ext/intruder_check.py): the
deterministic intruder kept only when the teacher confirms it. Mock answers only."""

import json

import pytest

from czech_gen.interfaces import Reject, Skip
from czech_gen.teacher_ext.intruder_check import IntruderChecked

ITEMS = {"a1": "Nová škola byla vysvěcena v září.", "b2": "Slavnosti se zúčastnil okresní hejtman.",
         "c3": "Ve škole v Kostelci se vyučovalo ve třech třídách.", "d4": "Po mši promluvil řídící učitel."}


def _inst():
    return {"instance_id": "seg.intruder/x", "task_id": "seg.intruder",
            "parameters": {"unit": "sentence", "difficulty": "hard", "may_be_none": False},
            "input": {"items": dict(ITEMS)},
            "sources": [{"role": "main", "field": "items.a1"}, {"role": "distractor", "field": "items.c3"}]}


def test_requests_and_agreement():
    g, inst = IntruderChecked(None), _inst()
    reqs = g.requests(inst)
    assert set(reqs) == {"identify", "belongs"}
    assert "[3] Ve škole v Kostelci" in reqs["identify"]["messages"][1]["content"]
    assert ">>> Ve škole v Kostelci se vyučovalo ve třech třídách. <<<" in reqs["belongs"]["messages"][1]["content"]
    assert "Kostelci se vyučovalo ve třech třídách. <<<" not in reqs["identify"]["messages"][1]["content"]
    vals = {"identify": g.parse_part(inst, "identify", json.dumps({"number": 3})),
            "belongs": g.parse_part(inst, "belongs", json.dumps({"belongs": "no"}))}
    assert g.combine(inst, vals) == {"selected": ["c3"]}


def test_disagreement_skips_and_malformed_rejects():
    g, inst = IntruderChecked(None), _inst()
    for vals in ({"identify": 2, "belongs": "no"}, {"identify": 0, "belongs": "no"},
                 {"identify": 3, "belongs": "yes"}, {"identify": 3, "belongs": "unsure"}):
        with pytest.raises(Skip):
            g.combine(inst, vals)
    with pytest.raises(Reject):
        g.parse_part(inst, "identify", json.dumps({"number": 9}))
    with pytest.raises(Reject):
        g.parse_part(inst, "belongs", json.dumps({"belongs": "maybe"}))
