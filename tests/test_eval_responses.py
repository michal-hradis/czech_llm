"""Flawed responses with known errors (#36): the perturbation primitives (czech_gen/perturb.py),
error localization, eval.response_errors and eval.refine end to end, and their presentation."""

import json
import random
import re
from pathlib import Path

import pytest

from czech_gen import perturb
from czech_gen.evaluation import responses
from czech_gen.evaluation.responses import check_errors, flawed_answer, present
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod
from czech_tasks.checks import check_output

import gen_corpus

CAT = catmod.load()
FIXTURES = Path(__file__).parent / "fixtures" / "present" / "records.jsonl"


# ----------------------------------------------------------------------------- primitives

def test_localize_order_missing_and_format_errors():
    correct = "B, A, C, D, E"
    swap = "A, B, C, D, E"
    drop = "B, A, C, D"
    both = "A, B, C, D"
    errs = perturb.localize(correct, both, [(perturb.ORDER, swap), (perturb.MISSING, drop, True)])
    assert [(e["typ"], e["uryvek"], e["spravne"]) for e in errs] == \
        [(perturb.ORDER, "A, B", "B, A"), (perturb.MISSING, None, "E")]
    assert perturb.undo(both, errs) == correct
    # a format error on top: the commentary is quoted, nothing to put instead
    flawed, errs2 = perturb.with_format_error(both, errs, {"kind": "preamble", "text": "Zde je odpověď:"})
    assert errs2[0] == {**errs2[0], "typ": perturb.FORMAT, "uryvek": "Zde je odpověď:", "spravne": None}
    assert perturb.undo(flawed, errs2) == correct
    flawed, errs3 = perturb.with_format_error('["B", "A"]', [], {"kind": "unclosed"})
    assert flawed == '["B", "A"' and errs3[0]["spravne"] == "]" and perturb.undo(flawed, errs3) == '["B", "A"]'


def test_overlapping_or_invisible_errors_are_refused():
    with pytest.raises(perturb.Unlocalizable):
        perturb.localize("A, B", "B, A", [(perturb.ORDER, "B, A"), (perturb.IDENT, "C, B")])
    with pytest.raises(perturb.Unlocalizable):
        perturb.localize("A, B", "A, B", [(perturb.ORDER, "A, B")])


def test_ambiguous_text_is_widened_to_its_line_or_object():
    correct = "kočky\tkočka\npsi\tpes"
    flawed = "kočky\tkočky\npsi\tpes"
    [e] = perturb.localize(correct, flawed, [(perturb.VALUE, flawed)])
    assert (e["uryvek"], e["spravne"]) == ("kočky\tkočky", "kočky\tkočka")
    correct = '[{"slovo": "firmy", "lemma": "firma"}, {"slovo": "dům", "lemma": "dům"}]'
    flawed = '[{"slovo": "firmy", "lemma": "firmy"}, {"slovo": "dům", "lemma": "dům"}]'
    [e] = perturb.localize(correct, flawed, [(perturb.VALUE, flawed)])
    assert e["uryvek"] == '{"slovo": "firmy", "lemma": "firmy"}'


def test_text_helpers():
    rng = random.Random(0)
    src = "V roce 1902 přišlo 40 lidí."
    for v in ("1902", "40", "7"):
        new = perturb.change_number(v, rng, avoid=src)
        assert new and new != v and new not in re.findall(r"\d+", src)     # as a whole digit group
    for w in ("kočka", "město", "Praha"):
        assert perturb.mutate_word(w, rng) not in ("", w)


def test_ranking_swaps_only_different_grades():
    t = {"ranked": ["a", "b", "c"], "grades": {"a": 2, "b": 0, "c": 0}, "cutoff": None}
    for seed in range(20):
        for op in perturb.content_ops("ranking", t, perturb.Ctx(), random.Random(seed)):
            assert t["grades"][op["a"]] != t["grades"][op["b"]]
    assert perturb.content_ops("ranking", {**t, "grades": {"a": 1, "b": 1, "c": 1}}, perturb.Ctx(),
                               random.Random(0)) == []


# ----------------------------------------------------------------------------- flawed answers

def _fixture_records():
    return [json.loads(line) for line in FIXTURES.read_text(encoding="utf-8").splitlines()]


def test_flawed_answers_of_every_presented_task():
    p = Presenter()
    made: dict[str, int] = {}
    for rec in _fixture_records():
        ex = present(p, rec, 0, 0)
        if ex is None:
            continue
        correct = ex["messages"][1]["content"]
        for n in (0, 1, 2):
            got = flawed_answer(p, rec, ex, n, random.Random(n))
            if got is None:
                continue
            flawed, errs, ops = got
            assert len(errs) == len(ops) == n
            assert perturb.undo(flawed, errs) == correct
            assert (flawed == correct) == (n == 0)
            for e in errs:
                assert e["typ"] in perturb.ERROR_TYPES
                assert e["uryvek"] is None or e["uryvek"] in flawed
                assert e["uryvek"] is not None or e["spravne"] is not None
            made[rec["task_id"]] = made.get(rec["task_id"], 0) + (n > 0)
    presented = {r["task_id"] for r in _fixture_records() if p.supported(r)}
    assert set(made) == presented                      # every task gets flawed responses
    assert all(made[t] > 0 for t in presented)


# ----------------------------------------------------------------------------- end to end

@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


UPSTREAM = {"seg.reorder": {"n": 6, "sampler": "reorder_units", "generator": "document_order_v2",
                            "parameters": {"unit": "sentence", "n_items": {"choice": {3: 1, 4: 1}}}},
            "corr.diacritics_restore": {"n": 6, "sampler": "strip_diacritics", "generator": "restore_diacritics",
                                        "length_words": [20, 120], "parameters": {"removal": "full"}}}


def _run(pool, out: Path, tasks: dict, mode: str):
    cfg = {"name": "t36", "mode": mode, "dataset_version": "vtest", "splits": ["train"], "seed": 3, "tasks": tasks}
    run = Run(cfg, pool, CAT)
    with run.open(out, "test") as st:
        run.sample(st)
        run.generate(st)
    return run, read_records(out)


def _eval_tasks(up: Path) -> dict:
    return {"eval.response_errors": {"n": 8, "sampler": "flawed_response", "generator": "response_errors",
                                     "from_runs": [str(up)], "max_per_component": 3,
                                     "parameters": {"n_errors": {"choice": {0: 1, 1: 2, 2: 1}}}},
            "eval.refine": {"n": 6, "sampler": "flawed_response", "generator": "refined_response",
                            "from_runs": [str(up)], "max_per_component": 3,
                            "parameters": {"n_errors": {"choice": {0: 1, 1: 2}},
                                           "feedback": {"choice": {"given": 1, "none": 1}}}}}


def test_response_errors_and_refine_end_to_end(pool, tmp_path):
    responses._UPSTREAM.clear()
    _, up = _run(pool, tmp_path / "up", UPSTREAM, "production")
    assert sum(r["validation"]["status"] == "accepted" for r in up.values()) >= 8
    run, recs = _run(pool, tmp_path / "eval", _eval_tasks(tmp_path / "up"), "production")
    acc = [r for r in recs.values() if r["validation"]["status"] == "accepted"]
    assert len(acc) == len(recs) >= 8, [r["validation"]["problems"] for r in recs.values()]
    p = Presenter()
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        d = next(x for x in r["derived"] if x["field"] == "response")
        assert d["upstream"]["record_id"] in up and d["upstream"]["mode"] == "production"
        if r["task_id"] == "eval.response_errors":
            assert len(r["target"]["records"]) == r["parameters"]["n_errors"]
        else:
            assert r["target"]["text"] == d["correct"]
            assert ("feedback" in r["input"]) == (r["parameters"]["feedback"] == "given")
        for epoch in range(3):                  # presented validly in every offered rendering
            ex = p.example(r, seed=0, epoch=epoch)
            assert ex is not None
            ttype = CAT.task(r["task_id"])["canonical_target"]["type"]
            assert check_output(ttype, ex["meta"]["rendering"], ex["messages"][1]["content"],
                                sources={k: v for k, v in r["input"].items()}) == []
    # a tampered response no longer matches its recorded errors
    r = next(r for r in acc if r["parameters"]["n_errors"])
    bad = json.loads(json.dumps(r))
    bad["input"]["response"] = bad["input"]["response"] + " "
    assert check_errors(bad)


def test_a_production_run_refuses_smoke_upstream_records(pool, tmp_path):
    responses._UPSTREAM.clear()
    _run(pool, tmp_path / "up", UPSTREAM, "smoke")
    _, recs = _run(pool, tmp_path / "eval", _eval_tasks(tmp_path / "up"), "production")
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs.values())
    assert all(any("smoke upstream" in p for p in r["validation"]["problems"]) for r in recs.values())
    # a smoke run may use them (its records are smoke records)
    _, recs = _run(pool, tmp_path / "eval-smoke", _eval_tasks(tmp_path / "up"), "smoke")
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs.values())
