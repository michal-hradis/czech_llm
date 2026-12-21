"""Pilot analysis (#8): czech-gen report over run directories."""

from __future__ import annotations

import json

import pytest
from test_teacher_gen import NER, Mock, _text_of, config, ner_answer

from czech_gen import pilot
from czech_gen.cli import main as cli_main
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.run import Run
from czech_tasks import catalogue as catmod

import gen_corpus

CAT = catmod.load()


@pytest.fixture
def data(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    pool = SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")
    return pool, tmp_path / "data" / "dataset"


def _ner_run(pool, out):
    """Three NER jobs; the first answer to each is malformed once, so every job takes two attempts."""
    run = Run(config(NER), pool, CAT)
    mock = Mock(lambda r, a: "not json" if a == 1 else ner_answer(_text_of(r)))
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
    return mock


def test_report_counts_teacher_usage_and_checks_exclusions(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    mock = _ner_run(pool, out)
    rep = pilot.write_report([str(out)], tmp_path / "rep", gpus={"mock": 2}, dataset_dir=dataset_dir)
    assert rep["totals"] == {"accepted": 3, "rejected": 0, "skipped": 0, "records": 3}
    assert rep["records"] == [{"task": "ext.ner", "method": "teacher", "route": "default", "accepted": 3,
                               "acceptance": 1.0}]
    t = rep["teacher"]["run"]["tasks"]["ext.ner"]
    assert t["jobs"] == 3 and t["attempts"] == len(mock.calls) == 6
    assert t["attempts_per_job"] == {2: 3} and t["outcomes"] == {"rejected": 3, "ok": 3}
    assert t["prompt_tokens"] == 600 and t["retry_reasons"]
    ex = rep["exclusions"]["run"]
    assert ex["checked"] and ex["violations"] == [] and ex["unknown"] == [] and ex["documents"] == 3
    assert rep["reuse"]["distinct_main_spans"] == 3
    md = (tmp_path / "rep" / "report.md").read_text()
    assert "| ext.ner | teacher | default | 3 | 0 | 0 | 100.0% |" in md
    sample = [json.loads(line) for line in open(tmp_path / "rep" / "inspect.jsonl")]
    assert sample and {r["task_id"] for r in sample} == {"ext.ner"}
    assert "verdict:" in (tmp_path / "rep" / "inspect.md").read_text()


def test_report_flags_a_record_from_an_excluded_document(data, tmp_path, capsys):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out)
    # a record tampered after the run: its main source is now a test-split document
    test_doc = next(d for d in gen_corpus.documents() if d["split"] == "test")
    lines = (out / "records.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    rec["sources"][0]["doc_id"] = test_doc["id"]
    lines[0] = json.dumps(rec, ensure_ascii=False)
    (out / "records.jsonl").write_text("\n".join(lines) + "\n")
    rep = pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir)
    bad = rep["exclusions"]["run"]["violations"]
    assert [v["doc_id"] for v in bad] == [test_doc["id"]] and bad[0]["reason"] == "split:test"


def test_check_documents_judges_on_dataset_metadata():
    excl = Exclusions.fixture("vtest", splits=["test"], sources=["wmt"], components=["comp:x"])
    meta = {"a": {"id": "a", "split": "train", "component": "doc:a", "source": "wiki"},
            "b": {"id": "b", "split": "test", "component": "doc:b", "source": "wiki"},
            "c": {"id": "c", "split": "train", "component": "comp:x", "source": "wiki"},
            "d": {"id": "d", "split": "validation", "component": "doc:d", "source": "wiki"},
            "e": {"id": "e", "split": "train", "component": "doc:e", "source": "wmt"}}
    refs = {k: {"main"} for k in "abcde"} | {"z": {"candidate"}}
    bad, unknown = pilot.check_documents(refs, meta, excl, ["train"])
    assert {v["doc_id"]: v["reason"] for v in bad} == {
        "b": "split:test", "c": "component", "d": "split validation not among ['train']", "e": "source:wmt"}
    assert unknown == ["z"]


def test_inspection_sample_is_stratified_and_seeded(data, tmp_path):
    pool, _ = data
    out = tmp_path / "run"
    _ner_run(pool, out)
    runs = [pilot.load_run(out)]
    a = pilot.inspection_sample(runs, per_cell=1)
    b = pilot.inspection_sample(runs, per_cell=1)
    assert [r["record_id"] for r in a] == [r["record_id"] for r in b]
    cells = {(r["task_id"], pilot._route(r), pilot._status(r), pilot.period_group(pilot._main_source(r).get("period")))
             for r in a}
    assert len(cells) == len(a)


def test_report_cli(data, tmp_path, monkeypatch, capsys):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out)
    monkeypatch.setattr("czech_gen.pool.DATASET_DIR", dataset_dir)
    cli_main(["report", str(out), "--out", str(tmp_path / "rep"), "--gpus", "mock=1"])
    res = json.loads(capsys.readouterr().out)
    assert res["totals"]["accepted"] == 3 and res["exclusion_violations"] == {"run": 0}
