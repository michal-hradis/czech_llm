"""Continuation runs (#8): `continues` adds data to earlier run directories (e.g. with another
teacher) without using a document twice for a task."""

import pytest

from czech_gen.run import Run
from czech_gen.schema import primary_source
from czech_gen.store import StoreError, read_instances
from test_gen_det import CAT, config, det_pool, task  # noqa: F401  (fixture)

TID = "corr.diacritics_restore"


def sample(pool, root, tasks, **cfg):
    run = Run({**config(tasks), **cfg}, pool, CAT)
    with run.open(root, "test") as st:
        rep = run.sample(st)
    return rep, read_instances(root)


def docs(insts):
    return {primary_source(i)["doc_id"] for i in insts}


def test_continuation_equals_a_larger_n_without_overlap(det_pool, tmp_path):  # noqa: F811
    _, first = sample(det_pool, tmp_path / "a", task(TID, 3))
    _, full = sample(det_pool, tmp_path / "full", task(TID, 6))
    rep, cont = sample(det_pool, tmp_path / "b", task(TID, 3), continues=["a"])
    assert len(first) == 3 and len(full) == 6 and len(cont) == 3
    ids = lambda xs: {i["instance_id"] for i in xs}                      # noqa: E731
    assert ids(first) | ids(cont) == ids(full) and not ids(first) & ids(cont)
    assert rep[TID]["used_in_continued_runs"] == 3


def test_another_sampling_order_never_reuses_a_document(det_pool, tmp_path):  # noqa: F811
    """With another seed (or a changed mixture) the continuation is no longer a prefix extension,
    but it still skips every document the continued run used for the task."""
    _, first = sample(det_pool, tmp_path / "a", task(TID, 4))
    _, cont = sample(det_pool, tmp_path / "b", task(TID, 4), continues=["a"], seed=5)
    assert cont and not docs(first) & docs(cont)


def test_continued_run_must_exist_and_is_in_the_fingerprint(det_pool, tmp_path):  # noqa: F811
    with pytest.raises(StoreError, match="not a run directory"):
        sample(det_pool, tmp_path / "b", task(TID, 2), continues=["missing"])
    plain = Run(config(task(TID, 2)), det_pool, CAT).fingerprint_parts()
    cont = Run({**config(task(TID, 2)), "continues": ["a"]}, det_pool, CAT).fingerprint_parts()
    assert "continues" not in plain and cont["continues"] == ["a"]
