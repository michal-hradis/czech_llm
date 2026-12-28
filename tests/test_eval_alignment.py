"""Claim alignment (#36, czech_gen/evaluation/alignment.py): the construction's relations, the
blind verifier's checks and agreement rule, and the chain from verbalized claim subsets (mock
teachers only)."""

from __future__ import annotations

import json
import random

import pytest

from czech_gen.evaluation import alignment, second
from czech_gen.evaluation.alignment import (CAST, CHYBI, NAVIC, ROZPOR, SHODA, AlignmentVerifier, construct, relations,
                                            shown)
from czech_gen.interfaces import Reject, Skip
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record

from test_eval_verbalized import chain  # noqa: F401
from test_teacher_gen import CAT, Mock, config, pool  # noqa: F401

FACTS = [{"origin": "kept", "claim": 0}, {"origin": "unstated", "claim": None}, {"origin": "kept", "claim": 2},
         {"origin": "contradiction", "claim": 3}, {"origin": "kept", "claim": 1}]


def _rel(recs):
    return [(r["výrok"], r["vztah"], r["odpovídá"]) for r in recs]


def test_relations_of_the_construction():
    # every sentence alone; claim 5 left out
    a = [[0], [1], [2], [3], [5]]
    assert _rel(relations(FACTS, a, [[0], [1], [2], [3], [4]])) == [
        ("B1", SHODA, ["A1"]), ("B2", NAVIC, []), ("B3", SHODA, ["A3"]), ("B4", ROZPOR, ["A4"]),
        ("B5", SHODA, ["A2"]), ("A5", CHYBI, [])]
    # two kept sentences joined: the same as both claims together; kept + unstated: partial
    assert _rel(relations(FACTS, a, [[0, 1], [2], [3], [4]]))[0] == ("B1", CAST, ["A1"])
    assert _rel(relations(FACTS, [[0], [1], [2], [3]], [[1], [2], [3], [4, 0]]))[3] == ("B4", SHODA, ["A1", "A2"])
    # two claims joined in one reference statement, only the first one's sentence kept: partial
    got = _rel(relations(FACTS, [[0, 1], [2], [3]], [[0], [1], [2], [3]]))
    assert got[0] == ("B1", CAST, ["A1"]) and ("A1", CHYBI, []) not in got
    with pytest.raises(Reject):                     # a contradiction joined with another sentence
        relations(FACTS, a, [[2, 3], [4]])


def _plan_and_sents():
    texts = {0: "Most byl otevřen roku 1902.", 1: "Stavba trvala dva roky.", 2: "Most navrhl Josef Fanta.",
             3: "Most je dlouhý 200 metrů.", 4: "Most stojí v Praze."}
    facts = [{"origin": "kept", "claim": 0, "text": texts[0], "start": 0},
             {"origin": "unstated", "unstated": 0, "text": "Most byl roku 1950 opraven."},
             {"origin": "kept", "claim": 2, "text": texts[2], "start": 40},
             {"origin": "contradiction", "claim": 3, "text": "Most je dlouhý 300 metrů.", "original": texts[3],
              "start": 60, "change": "quantity"},
             {"origin": "kept", "claim": 1, "text": texts[1], "start": 20}]
    sents = [(f"Věta {i}: {f['text']}", f) for i, f in enumerate(facts)]
    plan = {"facts": facts, "left_out": [{"text": texts[4], "claim": 4, "start": 80}]}
    return plan, sents


def test_construct_is_consistent_and_varied():
    plan, sents = _plan_and_sents()
    seen = set()
    for k in range(60):
        cons = construct(plan, sents, random.Random(k), {"merges": {0: 1, 1: 1, 2: 1}, "missing": {0: 1, 1: 1}})
        assert cons is not None
        recs = relations(cons["facts"], cons["a"], cons["b"])
        claims, stmts = shown(cons)
        assert list(claims) == [f"A{i}" for i in range(1, len(claims) + 1)]
        assert [r["výrok"] for r in recs[:len(stmts)]] == list(stmts)
        # the text keeps its order: the joined statements are consecutive sentences
        flat = [s for ss in cons["b"] for s in ss]
        assert flat == sorted(flat) and flat == list(range(len(flat)))
        seen |= {r["vztah"] for r in recs}
    assert seen == {SHODA, CAST, ROZPOR, NAVIC, CHYBI}


def _inst(cons):
    claims, stmts = shown(cons)
    return {"input": {"claims": claims, "statements": stmts}, "strata": {"construction": cons},
            "parameters": {}}


def _answer(recs, n_stmts):
    rel = {v: k for k, v in alignment.TEACHER_REL.items()}
    return json.dumps({"statements": [{"id": r["výrok"], "relation": rel[r["vztah"]], "claims": r["odpovídá"]}
                                      for r in recs[:n_stmts]]})


def test_verifier_keeps_only_agreement():
    plan, sents = _plan_and_sents()
    cons = construct(plan, sents, random.Random(3), {"merges": {0: 1}, "missing": {1: 1}})
    inst = _inst(cons)
    recs = relations(cons["facts"], cons["a"], cons["b"])
    g = AlignmentVerifier()
    n = len(inst["input"]["statements"])
    t = g.combine(inst, {"main": g.parse(inst, _answer(recs, n))})
    assert t["records"] == recs
    inst["parameters"] = {"n_missing": 1, "n_conflicts": 1, "n_new": 1}
    assert g.validate(inst, t) == []
    # a disagreeing or unclear alignment is skipped, never retried
    bad = json.loads(_answer(recs, n))
    bad["statements"][0]["relation"] = "partial" if bad["statements"][0]["relation"] != "partial" else "same"
    with pytest.raises(Skip):
        g.combine(inst, {"main": g.parse(inst, json.dumps(bad))})
    bad["statements"][0]["relation"] = "unclear"
    with pytest.raises(Skip):
        g.combine(inst, {"main": g.parse(inst, json.dumps(bad))})
    # malformed answers are rejected (the teacher can fix them)
    good = json.loads(_answer(recs, n))
    for broken in ({"statements": good["statements"][1:]},
                   {"statements": [{**good["statements"][0], "claims": ["A99"]}] + good["statements"][1:]},
                   {"statements": [{"id": "B1", "relation": "new", "claims": ["A1"]}] + good["statements"][1:]},
                   {"statements": [{"id": "B1", "relation": "same", "claims": []}] + good["statements"][1:]}):
        with pytest.raises(Reject):
            g.parse(inst, json.dumps(broken))
    # a shown text that is not the construction's does not recompute
    inst["input"]["claims"] = {**inst["input"]["claims"], "A1": "Něco jiného."}
    assert g.validate(inst, t)


def test_chain_from_verbalizations(pool, chain, tmp_path):  # noqa: F811
    second._UPSTREAM.clear()
    spec = {"eval.claim_alignment": {"n": 20, "sampler": "alignment_from_verbalized", "generator": "alignment_verifier",
                                     "from_runs": [str(tmp_path / "verb")], "max_per_component": 1000,
                                     "merges": {0: 1, 1: 1, 2: 1}}}
    run = Run(config(spec), pool, CAT)
    truth = {}
    g = AlignmentVerifier()

    def teacher(req, attempt):
        return truth[req["messages"][1]["content"]]
    out = tmp_path / "align"
    with run.open(out, "s") as st:
        run.sample(st)
        insts = st.instances()
        assert insts
        for i in insts:
            c = i["strata"]["construction"]
            recs = relations(c["facts"], c["a"], c["b"])
            truth[g.request(i)["messages"][1]["content"]] = _answer(recs, len(i["input"]["statements"]))
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
        run.generate(st)
        recs = list(st.records().values())
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs), [r["validation"] for r in recs]
    p = Presenter(CAT)
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert r["generation"]["label_quality"] == "silver"
        ex = p.example(r, seed=0, epoch=0)
        assert ex is not None
        out_recs = json.loads(ex["messages"][1]["content"])
        assert [x["výrok"] for x in out_recs][:len(r["input"]["statements"])] == list(r["input"]["statements"])
