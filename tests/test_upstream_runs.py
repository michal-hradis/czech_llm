"""`upstream_runs`: derived tasks of a new run read the accepted records of earlier runs (#108),
e.g. alignments and cross-lingual summaries of an earlier run's translations, without new
translation calls. Invented text, mock teacher (the translation tests' fixtures)."""

from __future__ import annotations

import json

import pytest

from czech_gen.run import Run
from czech_gen.store import StoreError, read_records
from czech_gen.validate import check_record
from test_gen_det import CAT
from test_gen_translation import PIVOT, pool, teacher  # noqa: F401
from test_teacher_gen import Mock, config

UPSTREAM = {"tr.translate": PIVOT["tr.translate"]}
DERIVED = {k: v for k, v in PIVOT.items() if k != "tr.translate"}


def _upstream(pool, tmp_path):  # noqa: F811
    run = Run(config(UPSTREAM), pool, CAT)
    out = tmp_path / "up"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
    return out


def test_derived_tasks_read_upstream_runs(pool, tmp_path):  # noqa: F811
    up = _upstream(pool, tmp_path)
    ups = {r["record_id"]: r for r in read_records(up).values() if r["validation"]["status"] == "accepted"}
    assert ups
    cfg = config(DERIVED) | {"upstream_runs": ["up"]}          # a sibling directory
    run = Run(cfg, pool, CAT)
    assert run.fingerprint_parts()["upstream_runs"] == ["up"]
    out = tmp_path / "down"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.generate(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    assert {r["task_id"] for r in recs} == set(DERIVED)       # no translation record in the new run
    assert not any("Translate" in req["messages"][-1]["content"] for req in mock.calls)
    for r in recs:
        assert r["strata"]["from_record"] in ups
        gen = run.generators[r["task_id"]]
        gen.records = {**ups, **{x["record_id"]: x for x in recs}}
        if r["validation"]["status"] == "accepted":
            assert check_record(r, pool, CAT, gen, run.expected_provenance()) == [], r["record_id"]
    assert any(r["validation"]["status"] == "accepted" for r in recs if r["task_id"] == "tr.align")


def test_upstream_task_must_exist_somewhere(pool, tmp_path):  # noqa: F811
    with pytest.raises(ValueError, match="upstream_runs"):
        Run(config(DERIVED), pool, CAT)


def test_upstream_run_must_match(pool, tmp_path):  # noqa: F811
    up = _upstream(pool, tmp_path)
    meta = json.loads((up / "run.json").read_text())
    meta["fingerprint_parts"]["mode"] = "production"
    (up / "run.json").write_text(json.dumps(meta))
    run = Run(config(DERIVED) | {"upstream_runs": [str(up)]}, pool, CAT)
    with pytest.raises(StoreError, match="another mode"):
        with run.open(tmp_path / "down", "s") as st:
            run.sample(st)
    with pytest.raises(StoreError, match="not a run directory"):
        Run(config(DERIVED) | {"upstream_runs": ["missing"]}, pool, CAT).external_records(tmp_path / "down")


def test_upstream_run_without_records_is_an_error(pool, tmp_path):  # noqa: F811
    """A run directory whose records were never generated (or were removed) is a missing
    dependency, not an exhausted pool."""
    up = _upstream(pool, tmp_path)
    (up / "records.jsonl").unlink()
    run = Run(config(DERIVED) | {"upstream_runs": ["up"]}, pool, CAT)
    with pytest.raises(StoreError, match="has no records.jsonl"):
        with run.open(tmp_path / "down", "s") as st:
            run.sample(st)
