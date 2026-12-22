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


def test_flawed_answers_follow_the_task_policy():
    p = Presenter()
    made: dict[str, int] = {}
    content: dict[str, int] = {}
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
            n_content = sum(op["typ"] != perturb.FORMAT for op in ops)
            content[rec["task_id"]] = content.get(rec["task_id"], 0) + n_content
            silver = rec["generation"].get("method") not in responses.GOLD_METHODS
            allowed, _ = responses.task_policy(rec["task_id"], silver)
            assert all(op["kind"] in allowed for op in ops if op["typ"] != perturb.FORMAT)
    # tasks with a policy get content errors; the others at most format errors
    for t in ("corr.diacritics_restore", "corr.ocr_flag", "seg.split", "seg.reorder", "seg.intruder",
              "cls.period_estimate", "ret.rerank", "ret.query_generate", "tr.translate"):
        assert content[t] > 0, t
    assert all(content[t] == 0 for t in made if t not in responses.POLICY)


def test_at_most_lists_and_non_unique_orders_are_not_perturbed_by_omission_or_swap():
    lst = {"items": ["a", "b", "c"], "ordered": False}
    order = {"order": ["x", "y", "z"]}
    for seed in range(30):
        kinds = {op["kind"] for op in perturb.content_ops("text_list", lst, perturb.Ctx(), random.Random(seed))}
        assert "drop" not in kinds and "duplicate" in kinds         # "at most N": a missing item is no error
        kinds = {op["kind"] for op in perturb.content_ops("ordering", order, perturb.Ctx(), random.Random(seed))}
        assert "swap" not in kinds                                  # another order may be as good
    ex = perturb.Ctx(exhaustive=True, unique_order=True)
    assert any(op["kind"] == "drop" for s in range(30)
               for op in perturb.content_ops("text_list", lst, ex, random.Random(s)))
    assert any(op["kind"] == "swap" for s in range(30)
               for op in perturb.content_ops("ordering", order, ex, random.Random(s)))
    # the task policy: query lists (at most N) never lose an item, seg.reorder never swaps
    assert "drop" not in responses.task_policy("ret.query_generate", True)[0]
    assert "swap" not in responses.task_policy("seg.reorder", False)[0]
    # silver targets get only the perturbations that are wrong whatever the teacher missed
    assert responses.task_policy("morph.lemmatize", True)[0] == set()
    assert responses.task_policy("ext.ner", True)[0] == {"relabel", "truncate"}


def test_labels_policy_ordinal_gap_and_single_label():
    t = {"labels": ["1930–1939"], "label_set": ["1910–1919", "1920–1929", "1930–1939", "1940–1949", "1950–1959"]}
    for seed in range(20):
        [op] = perturb.content_ops("labels", t, perturb.Ctx(ordinal_gap=2), random.Random(seed))
        assert op["label"] in ("1910–1919", "1950–1959")
    multi = {"labels": ["a", "b"], "label_set": ["a", "b", "c"]}
    assert perturb.content_ops("labels", multi, perturb.Ctx(), random.Random(0)) == []
    # an unreadable target gives no ops instead of failing the batch
    assert perturb.content_ops("spans", {"spans": [{"start": 0}]}, perturb.Ctx(source="x"), random.Random(0)) == []


def test_commentary_only_when_the_format_clause_asks_for_the_answer_alone():
    assert perturb.bare_clause("Odpověz pouze polem JSON řetězců.")
    assert perturb.bare_clause("Napiš celý text po opravě, bez komentářů.")
    assert not perturb.bare_clause("Každou položku uveď na samostatném řádku uvozeném pomlčkou.")
    assert not perturb.bare_clause("Vyber pouze osoby a vypiš je pod sebe.")
    assert not perturb.bare_clause(None)
    kinds = {op["kind"] for op in perturb.format_ops("bullets", "- a\n- b", random.Random(0), False)}
    assert kinds == set()
    kinds = {op["kind"] for op in perturb.format_ops("json_array", '["a"]', random.Random(0), False)}
    assert kinds == {"unclosed"}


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


def test_a_production_run_does_not_use_smoke_upstream_records(pool, tmp_path):
    responses._UPSTREAM.clear()
    _run(pool, tmp_path / "up", UPSTREAM, "smoke")
    _, recs = _run(pool, tmp_path / "eval", _eval_tasks(tmp_path / "up"), "production")
    assert not recs                             # filtered before sampling, not generated and rejected
    # a smoke run may use them (its records are smoke records)
    run, recs = _run(pool, tmp_path / "eval-smoke", _eval_tasks(tmp_path / "up"), "smoke")
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs.values())
    # the validator still refuses a production record made from a smoke upstream record
    r = json.loads(json.dumps(next(iter(recs.values()))))
    r["provenance"]["mode"] = "production"
    gen = run.generators[r["task_id"]]
    assert any("smoke upstream" in p for p in gen.validate(r, r["target"]))
