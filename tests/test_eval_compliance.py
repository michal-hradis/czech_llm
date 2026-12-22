"""Instruction compliance (#36): requirement clauses of presented requests, deterministic
violations (each breaking exactly one requirement), eval.instruction_compliance end to end."""

import copy
import json
import random

from czech_gen.evaluation import compliance, responses
from czech_gen.evaluation.compliance import _combine, _too_long, comply, requirements, violations
from czech_gen.evaluation.responses import present
from czech_gen.present import Presenter
from czech_gen.present.compose import load_spec
from czech_gen.validate import check_record

from test_eval_responses import CAT, UPSTREAM, _fixture_records, _run, pool  # noqa: F401


def test_requirements_and_checked_violations_of_every_presented_task():
    p = Presenter()
    kinds, n_ok = set(), 0
    for rec in _fixture_records():
        for epoch in range(4):
            ex = present(p, rec, 0, epoch)
            if ex is None:
                continue
            reqs = requirements(p, rec, ex)
            assert all(r["text"] in ex["_instruction"] for r in reqs)
            assert len({r["key"] for r in reqs}) == len(reqs)
            correct = ex["messages"][1]["content"]
            for n in (1, 2):
                made = comply(p, rec, ex, n, random.Random(epoch))
                if made is None:
                    continue
                reqs2, response, chosen, checks = made
                n_ok += 1
                # exactly the intended requirements fail on the final response, the rest hold
                assert {k for k, ok in checks.items() if not ok} == {v["key"] for v in chosen}
                assert response != correct and len(chosen) == n
                kinds.update(r["param"] + "/" + v["kind"].split(":")[0] for v in chosen for r in reqs2
                             if r["key"] == v["key"])
    assert n_ok and {"format/rendering", "format/preamble", "format/unclosed"} <= kinds


def _summary_example(rendering):
    p = Presenter()
    rec = next(r for r in _fixture_records() if r["task_id"] == "sum.abstractive")
    for epoch in range(200):
        ex = p.example(rec, seed=0, epoch=epoch, rendering=rendering, private=True)
        if ex and any(r["param"] == "length" for r in requirements(p, rec, ex)):
            return p, rec, ex
    raise AssertionError("no example states the length")


def test_a_too_long_summary_stays_valid_json_and_breaks_only_the_length():
    p, rec, ex = _summary_example("json_wrapper")
    reqs = requirements(p, rec, ex)
    [v] = [v for v in violations(p, rec, ex, reqs, random.Random(0)) if v["kind"] == "too_long"]
    d = json.loads(v["output"])                                # re-rendered: still the JSON wrapper
    assert d["text"].startswith(ex["_shown"]["target"]["text"].strip()) and len(d["text"]) > len(ex["_shown"]["target"]["text"])
    made = comply(p, rec, ex, 1, random.Random(0))
    assert made is not None
    reqs, response, chosen, checks = made
    fmt = next((r["key"] for r in reqs if r["param"] == "format"), None)
    if chosen[0]["kind"] == "too_long":
        assert fmt is None or checks[fmt]                       # the format is still met
    # the check itself: broken JSON makes the length untellable, plain text is measured as it is
    check = {"kind": "length", "limit": "one_sentence"}
    assert compliance.met(check, '{"text": "Jedna věta.', "", "json_wrapper") is None
    assert compliance.met(check, "Jedna věta. Druhá věta.", "", "json_wrapper") is False


def test_two_clauses_on_one_parameter_are_two_requirements():
    spec = copy.deepcopy(load_spec())
    t = spec.tasks["sum.abstractive"]
    t["stated"] = [s for s in t["stated"] if s["param"] != "length"] + [
        {"param": "length", "when": {"length": ["max_50_words"]}, "text": ["Shrnutí má mít nejvýše 50 slov."]},
        {"param": "length", "when": {"length": ["max_50_words"]}, "text": ["Nepřekroč padesát slov."]}]
    p = Presenter(spec=spec)
    rec = json.loads(json.dumps(next(r for r in _fixture_records() if r["task_id"] == "sum.abstractive")))
    rec["parameters"]["length"] = "max_50_words"
    for epoch in range(50):
        ex = p.example(rec, seed=0, epoch=epoch, private=True)
        reqs = [r for r in requirements(p, rec, ex or {}) if r["param"] == "length"] if ex else []
        if len(reqs) == 2:
            break
    assert len(reqs) == 2 and reqs[0]["key"] != reqs[1]["key"]


def test_unaffected_requirements_are_never_mislabelled_and_bad_upstream_answers_are_skipped():
    p, rec, ex = _summary_example("plain")
    reqs = requirements(p, rec, ex)
    n_made = 0
    for seed in range(10):
        made = comply(p, rec, ex, 1, random.Random(seed))
        if made:
            n_made += 1
            _, response, chosen, checks = made
            for r in reqs:
                again = compliance.met(r["check"], response, ex["messages"][1]["content"], "plain",
                                       {"ttype": "text", "ctx": p._context(rec, ex["_shown"])})
                assert again == checks[r["key"]] and again == (r["key"] != chosen[0]["key"])
    assert n_made
    # an upstream summary that is itself too long is not used
    bad = json.loads(json.dumps(rec))
    bad["target"]["text"] = " ".join(["Toto je věta."] * 5)          # 2-3 sentences asked
    ex2 = p.example(bad, seed=0, epoch=ex["meta"]["epoch"], rendering="plain", private=True)
    assert comply(p, bad, ex2, 0, random.Random(0)) is None


def test_length_violation_and_combination():
    src = "Krátký nadpis\nObec opravila most přes řeku Labe. Oprava stála dva miliony korun a trvala půl roku."
    out = _too_long("Obec opravila most.", src, "one_sentence")
    assert out.startswith("Obec opravila most. ") and "Krátký nadpis" not in out
    assert _too_long("Obec opravila most.", src, "max_50_words") is None       # the source is too short
    whole = {"key": "stated.3", "kind": "too_long", "output": out}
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
