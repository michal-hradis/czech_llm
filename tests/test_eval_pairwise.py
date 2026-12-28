"""Pairwise comparison under explicit criteria (#36, czech_gen/evaluation/pairwise.py): the
per-criterion judgement, and the route end to end on student candidates of the synthetic corpus."""

from __future__ import annotations

import json

from czech_gen import perturb
from czech_gen.evaluation import pairwise, responses, student
from czech_gen.evaluation.pairwise import MET, UNMET, error_text, judge, outcome, requirement_problem
from czech_gen.present import Presenter
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.validate import check_record

from test_eval_student import UPSTREAM, _candidates, _flawed
from test_teacher_gen import CAT, config, pool  # noqa: F401

V, M, E, X, F = perturb.VALUE, perturb.MISSING, perturb.EXTRA, perturb.CHANGED, perturb.FORMAT


def _e(typ, u, s):
    return {"typ": typ, "uryvek": u, "spravne": s, "start": 0, "end": 0}


def test_content_criteria_take_their_error_types():
    side = {"errors": [_e(V, "Capek", "Čapek"), _e(E, "navíc", None), _e(M, None, "rok"), _e(F, "Zde:", None)]}
    got = {n: judge({"kind": "content", "name": n}, side, "", "plain") for n in pairwise.CONTENT}
    assert got["správnost"] == (False, ["„Capek“ → „Čapek“", "„navíc“ navíc", "chybí „rok“"])   # no format error
    assert got["úplnost"] == (False, ["„Capek“ → „Čapek“", "chybí „rok“"])
    assert got["přesnost"] == (False, ["„Capek“ → „Čapek“", "„navíc“ navíc"])
    assert judge({"kind": "content", "name": "úplnost"}, {"errors": [_e(E, "x", None)]}, "", "plain") == (True, [])


def test_requirement_criteria_and_limits():
    one = {"kind": "length", "limit": "one_sentence"}
    assert judge({"kind": "requirement", "check": one, "id": "k1"}, {"text": "Jedna věta. Druhá věta."}, "x", "plain") \
        == (False, ["2 věty"])
    words50 = {"kind": "length", "limit": "max_50_words"}
    assert judge({"kind": "requirement", "check": words50, "id": "k1"}, {"text": "Krátce."}, "x", "plain") == (True, [])
    assert requirement_problem({"kind": "n_items", "n": 3}, "- a\n- b", "", "bullets") == "2 položky místo 3"
    fmt = {"kind": "requirement", "check": {"kind": "format"}, "id": "k2"}
    assert judge(fmt, {"format_met": False, "errors": [_e(F, "Zde je:", None)]}, "", "json") == (False, ["„Zde je:“ navíc"])
    assert judge(fmt, {"format_met": False, "errors": []}, "", "json")[1] == ["odpověď nemá požadovaný formát"]
    assert error_text(_e(V, "a", "b")) == "„a“ → „b“"


def test_outcomes():
    assert outcome(set(), set()) == "tie_both_meet"
    assert outcome({"k1"}, {"k1"}) == "tie_both_fail"
    assert outcome(set(), {"k1"}) == "a_better" and outcome({"k1", "k2"}, {"k2"}) == "b_better"
    assert outcome({"k1"}, {"k2"}) == "mixed"


def _three(p, m):
    """D correct, A a diacritics error, B the correct answer with doubled spaces (an equivalent rendering)."""
    if m == "B":
        return p["correct"].replace(" ", "  ", 1)
    return _flawed(p, m)


def test_pairwise_route_end_to_end(pool, tmp_path):  # noqa: F811
    responses._UPSTREAM.clear()
    student._CANDIDATES.clear()
    run = Run(config(UPSTREAM), pool, CAT)
    with run.open(tmp_path / "up", "s") as st:
        run.sample(st)
        run.generate(st)
    cands = _candidates(tmp_path / "up", tmp_path / "cands", lambda p, m: _three(p, "B") if m == "D" else _flawed(p, m))
    tasks = {"eval.pairwise_compare": {"n": 8, "sampler": "student_pair", "generator": "pairwise_labels",
                                       "from_runs": [str(tmp_path / "up")], "candidates": [str(cands)],
                                       "max_per_component": 5, "with_correct": 0.3}}
    run = Run(config(tasks), pool, CAT)
    with run.open(tmp_path / "pair", "s") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "pair").values())
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs), [r["validation"] for r in recs]
    p = Presenter()
    seen, equivalent = set(), False
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        ex = p.example(r, seed=0, epoch=0)
        assert ex is not None
        out = json.loads(ex["messages"][1]["content"])
        assert [x["kritérium"] for x in out] == list(r["input"]["criteria"])
        d = {x["field"]: x for x in r["derived"]}
        for side, f in (("A", "response_a"), ("B", "response_b")):
            for x, cr in zip(out, r["strata"]["criteria"]):
                if cr["kind"] == "content" and cr["name"] != "přesnost":     # a missed correction is no extra
                    assert (x[side] == MET) == (not d[f]["errors"])
                assert x[side] in (MET, UNMET)
        seen.add(r["parameters"]["outcome"])
        equivalent |= any(d[f].get("equivalent") for f in ("response_a", "response_b"))
    assert seen & {"a_better", "b_better"}
    assert equivalent                     # the doubled space: a valid alternative with no content error
