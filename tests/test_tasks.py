import pytest

from czech_tasks import catalogue
from czech_tasks.catalogue import anchor, apply_edits, check_example


@pytest.fixture(scope="module")
def cat():
    return catalogue.load()


def test_catalogue_is_valid(cat):
    assert catalogue.validate(cat) == []


def test_generated_docs_up_to_date(cat):
    from czech_tasks.docs import DOC_PATH, render
    assert DOC_PATH.read_text(encoding="utf-8") == render(cat), "run: uv run czech-tasks docs"


def test_anchor_offsets_and_occurrence():
    src = "Karel a Karel IV."
    assert anchor(src, "Karel") == (0, 5)
    assert anchor(src, "Karel", 1) == (8, 13)
    s, e = anchor(src, "Karel IV.")
    assert src[s:e] == "Karel IV."
    assert anchor(src, "Václav") is None


def test_apply_edits_in_order():
    src = "bnde a bnde"
    edits = [{"original": "bnde", "replacement": "bude"},
             {"original": "bnde", "replacement": "bude", "occurrence": 1}]
    assert apply_edits(src, edits) == "bude a bude"
    with pytest.raises(ValueError):
        apply_edits(src, [{"original": "a", "replacement": "i"}, {"original": "bnde", "replacement": "x"}])


def test_example_checks_catch_inconsistencies(cat):
    task = {"id": "ext.test", "canonical_target": {"type": "spans"},
            "representations": {"default": "span_list", "supported": ["span_list"]}}
    good = {"input": {"text": "Jan Neruda žil v Praze."}, "representation": "span_list",
            "target": {"spans": [{"text": "Jan Neruda", "label": "osoba"}], "label_set": ["osoba"]},
            "output": "osoba: Jan Neruda"}
    assert check_example(task, good, cat) == []
    bad = dict(good, target={"spans": [{"text": "J. Neruda", "label": "místo"}], "label_set": ["osoba"]})
    errs = check_example(task, bad, cat)
    assert any("not in input" in e for e in errs) and any("label_set" in e for e in errs)


def test_every_benchmark_task_has_heldout_seed(cat):
    for t in cat.tasks:
        if t["benchmark"].get("initial"):
            assert sum(bool(i.get("heldout")) for i in t["instructions"]) == 1, t["id"]


def test_distinct_correction_tasks(cat):
    # OCR correction, spelling, grammar, orthography normalization and modernization are separate
    # tasks with their own targets (issue #3 acceptance criterion).
    ids = {t["id"] for t in cat.tasks}
    assert {"corr.ocr_correct", "corr.spelling_correct", "corr.grammar_correct",
            "hist.orthography_normalize", "hist.modernize"} <= ids
    assert cat.task("hist.modernize")["canonical_target"]["type"] == "text"
    assert cat.task("hist.orthography_normalize")["canonical_target"]["type"] == "text_edit"


def test_edge_cases_covered(cat):
    # each task must demonstrate or at least define its empty / no-change outcome
    for t in cat.tasks:
        assert t["edge_cases"]["description"].strip(), t["id"]


def test_benchmark_only_sources_are_excluded_from_training(cat):
    excl = cat.resources["dataset"]["training_exclusions"]
    assert "wmt" in excl["sources"]
    for r in excl["resources"]:
        assert "train" not in cat.resources["resources"][r]["use"]
    assert {"distractor", "demonstration"} <= set(excl["applies_to"])


def test_every_task_recommends_an_evaluation_approach(cat):
    for t in cat.tasks:
        assert set(t["validation"]["evaluation"]["approach"]) <= {"reference", "silver", "judge"}, t["id"]


def test_claim_verification_has_three_verdicts(cat):
    t = cat.task("sem.claim_verify")
    assert t["canonical_target"]["type"] == "verdict"
    assert len(t["canonical_target"]["label_set"]) == 3
