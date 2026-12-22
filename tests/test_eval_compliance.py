"""Instruction compliance (#36): requirement clauses of presented requests, deterministic
violations (each breaking exactly one requirement), eval.instruction_compliance end to end."""

import json
import random

from czech_gen.evaluation import compliance, responses
from czech_gen.evaluation.compliance import _combine, _too_long, requirements, violations
from czech_gen.evaluation.responses import present
from czech_gen.present import Presenter
from czech_gen.validate import check_record
from czech_tasks.checks import check_output

from test_eval_responses import CAT, UPSTREAM, _fixture_records, _run, pool  # noqa: F401


def test_requirements_and_violations_of_every_presented_task():
    p = Presenter()
    kinds = set()
    for rec in _fixture_records():
        for epoch in range(4):
            ex = present(p, rec, 0, epoch)
            if ex is None:
                continue
            reqs = requirements(p, rec, ex)
            assert all(r["text"] in ex["_instruction"] for r in reqs)
            assert not any(r["key"].split(":", 1)[-1] in compliance.INFORMATIVE for r in reqs)
            correct = ex["messages"][1]["content"]
            ttype = CAT.task(rec["task_id"])["canonical_target"]["type"]
            for v in violations(p, rec, ex, reqs, random.Random(epoch)):
                kinds.add(v["key"].split(":")[0] + "/" + v["kind"].split(":")[0])
                assert v["output"] != correct
                if v["kind"].startswith("rendering:") or v["kind"] == "unclosed":   # the format check fails
                    assert check_output(ttype, ex["meta"]["rendering"], v["output"], **p._context(rec, ex["_shown"]))
    assert {"format/rendering", "format/preamble", "format/unclosed"} <= kinds


def test_length_violation_and_combination():
    src = "Krátký nadpis\nObec opravila most přes řeku Labe. Oprava stála dva miliony korun a trvala půl roku."
    out = _too_long("Obec opravila most.", src, "one_sentence")
    assert out.startswith("Obec opravila most. ") and "Krátký nadpis" not in out
    assert _too_long("Obec opravila most.", src, "max_50_words") is None       # the source is too short
    whole = {"key": "stated:length", "kind": "too_long", "output": out}
    edge = {"key": "format", "kind": "epilogue", "text": "Doufám, že to pomůže.", "output": "x"}
    assert _combine("Obec opravila most.", [whole, edge]) == out + "\n\nDoufám, že to pomůže."
    assert _combine("a", []) == "a"
    assert _combine("a", [whole, dict(whole)]) is None


def test_instruction_compliance_end_to_end(pool, tmp_path):  # noqa: F811
    responses._UPSTREAM.clear()
    _run(pool, tmp_path / "up", UPSTREAM, "production")
    tasks = {"eval.instruction_compliance": {"n": 8, "sampler": "compliance_response", "generator": "compliance_labels",
                                             "from_runs": [str(tmp_path / "up")], "max_per_component": 3,
                                             "parameters": {"n_violations": {"choice": {0: 1, 1: 2}}}}}
    run, recs = _run(pool, tmp_path / "eval", tasks, "production")
    acc = [r for r in recs.values() if r["validation"]["status"] == "accepted"]
    assert len(acc) == len(recs) >= 6, [r["validation"]["problems"] for r in recs.values()]
    p = Presenter()
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        d = next(x for x in r["derived"] if x["field"] == "response")
        broken = [q for q, ls in r["target"]["per_item"].items() if ls == ["nesplněno"]]
        assert len(broken) == r["parameters"]["n_violations"] == len(d["violations"])
        assert (r["input"]["response"] == d["correct"]) == (not broken)
        for epoch in range(3):                  # the presenter checks the rendered answer itself
            ex = p.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][1]["content"].count("nesplněno") == len(broken)
    bad = json.loads(json.dumps(acc[0]))
    bad["input"]["requirements"] = {k: v + " navíc" for k, v in bad["input"]["requirements"].items()}
    assert run.generators["eval.instruction_compliance"].validate(bad, bad["target"])
