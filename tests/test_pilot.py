"""Pilot analysis (#8): czech-gen report over run directories."""

from __future__ import annotations

import json
import shutil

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


def _ner_run(pool, out, mode="smoke", respond=None):
    """Three NER jobs; the first answer to each is malformed once, so every job takes two attempts."""
    run = Run(config(NER, mode=mode), pool, CAT)
    mock = Mock(respond or (lambda r, a: "not json" if a == 1 else ner_answer(_text_of(r))))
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
    assert ex["checked"] and ex["complete"] and not ex["fatal"] and ex["problems"] == []
    assert ex["violations"] == [] and ex["unknown"] == [] and ex["documents"] == 3
    assert rep["reuse"]["distinct_main_spans"] == 3
    assert rep["size"]["canonical_records"] == 3 and rep["size"]["by_kind"] == {"teacher": 3}
    assert rep["size"]["teacher_models"] == {"mock-teacher": 3}
    assert rep["runs"][0]["role"] == "primary" and rep["runs"][0]["unfinished"] == {}
    md = (tmp_path / "rep" / "report.md").read_text()
    assert "| ext.ner | teacher | default | 3 | 0 | 0 | 100.0% |" in md

    sample = [json.loads(line) for line in open(tmp_path / "rep" / "inspect.jsonl")]
    assert sample and {r["task_id"] for r in sample} == {"ext.ner"}
    assert "verdict:" in (tmp_path / "rep" / "inspect.md").read_text()


def test_report_gpus_per_run_override():
    """--gpus RUN:PROFILE=N overrides PROFILE=N for one run; other runs keep the profile's count."""
    def res(start, end, pd="mock.abc"):
        return {"_profile_dir": pd, "status": "ok", "started_at": f"2026-01-01T00:{start:02d}:00+00:00",
                "finished_at": f"2026-01-01T00:{end:02d}:00+00:00"}
    ledger = [{"type": "attempt", "job": "j", "task_id": "t", "attempt": 1}]
    runs = [{"name": "a", "ledger": ledger, "runner": [res(0, 10)] * 2},
            {"name": "c", "ledger": ledger, "runner": [res(20, 26)]}]
    gpus = {"mock": 4, "c:mock": 1}
    assert pilot.gpus_for(gpus, "a", "mock") == 4 and pilot.gpus_for(gpus, "c", "mock") == 1
    assert pilot.gpus_for(gpus, "a", "other") is None
    per = pilot._teacher(runs, gpus)
    a, c = per["a"]["throughput"]["mock.abc"], per["c"]["throughput"]["mock.abc"]
    assert (a["gpus"], c["gpus"]) == (4, 1)
    assert a["gpu_s_per_1k"] == 10 * 60 * 4 / 2 * 1000 and c["gpu_s_per_1k"] == 6 * 60 * 1 / 1 * 1000


# ---------------------------------------------------------------- exclusion check: complete or failed

def _tamper(path, fn):
    lines = path.read_text().splitlines()
    path.write_text("\n".join(json.dumps(fn(json.loads(x)), ensure_ascii=False) for x in lines) + "\n")


def _excl(rep):
    return rep["exclusions"]["run"]


def test_production_run_check_is_complete(data, tmp_path):
    pool, dataset_dir = data
    _ner_run(pool, tmp_path / "run", mode="production")
    ex = _excl(pilot.write_report([str(tmp_path / "run")], tmp_path / "rep", dataset_dir=dataset_dir))
    assert ex["mode"] == "production" and ex["complete"] and not ex["fatal"]


def test_missing_dataset_fails_a_production_run_only(data, tmp_path):
    pool, _ = data
    _ner_run(pool, tmp_path / "prod", mode="production")
    _ner_run(pool, tmp_path / "smoke")
    empty = tmp_path / "no-dataset"
    empty.mkdir()
    rep = pilot.write_report([str(tmp_path / "prod"), str(tmp_path / "smoke")], tmp_path / "rep", dataset_dir=empty)
    prod, smoke = rep["exclusions"]["prod"], rep["exclusions"]["smoke"]
    assert not prod["checked"] and prod["fatal"] and any("dataset not found" in p for p in prod["problems"])
    assert not smoke["checked"] and not smoke["fatal"]


def test_unknown_document_fails_a_production_run(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out, mode="production")

    def ghost(rec):
        rec["sources"][0]["doc_id"] = "wikipedia:no-such-document"
        return rec
    _tamper(out / "records.jsonl", ghost)
    ex = _excl(pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir))
    assert ex["unknown"] == ["wikipedia:no-such-document"] and ex["fatal"] and not ex["complete"]
    assert ex["violations"] == []


def test_changed_dataset_build_fails_the_check(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out, mode="production")
    (dataset_dir / "vtest" / "build.json").write_text(json.dumps({"version": "vtest", "rebuilt": True}))
    ex = _excl(pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir))
    assert ex["fatal"] and any("dataset build changed" in p for p in ex["problems"])


def test_benchmark_manifest_of_another_build_fails_the_check(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out, mode="production")
    manifest = tmp_path / "data" / "benchmark" / "manifest.json"
    manifest.write_text(json.dumps(gen_corpus.manifest_dict("0" * 64)))
    ex = _excl(pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir))
    assert ex["fatal"] and any("benchmark manifest records dataset build" in p for p in ex["problems"])


def test_records_of_another_build_fail_the_check(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out, mode="production")

    def rebuilt(rec):
        rec["provenance"]["dataset_build_sha256"] = "f" * 64
        return rec
    _tamper(out / "records.jsonl", rebuilt)
    ex = _excl(pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir))
    assert ex["fatal"] and any("records carry another dataset build" in p for p in ex["problems"])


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
    a = pilot.inspection_sample(runs)
    b = pilot.inspection_sample(runs)
    assert [e["record_id"] for e in a] == [e["record_id"] for e in b]
    assert len({e["record_id"] for e in a}) == len(a)            # a record is taken once
    # every job needed a retry: each entry shows the malformed first answer from the ledger
    assert a and all(e["attempts"] == 2 and e["teacher_attempts"][0]["output"] == "not json"
                     and e["teacher_attempts"][0]["outcome"] == "rejected" for e in a)
    assert {"accepted after retry"} <= set(pilot._strata(runs[0]["records"][0]))


def test_unparsable_rejection_shows_the_raw_answer(data, tmp_path):
    pool, _ = data
    out = tmp_path / "run"
    _ner_run(pool, out, respond=lambda r, a: "not json")
    sample = pilot.inspection_sample([pilot.load_run(out)])
    rej = [e for e in sample if e["status"] == "rejected"]
    assert len(rej) == 2 and all(e["candidate"] is None for e in rej)
    assert all([a["output"] for a in e["teacher_attempts"]] == ["not json"] * 3 for e in rej)
    assert "*Attempt 3 (main, rejected, mock-teacher)*" in pilot.inspection_md(sample)


def test_accepted_records_show_the_exported_example(data, tmp_path):
    from czech_gen.present import export
    pool, _ = data
    out = tmp_path / "run"
    _ner_run(pool, out)
    export.export([out], tmp_path / "export", allow_smoke=True)
    sample = pilot.inspection_sample([pilot.load_run(out)], export_dir=tmp_path / "export")
    acc = [e for e in sample if e["status"] == "accepted"]
    assert acc and all(e["rendered"] and e["rendered"]["messages"][-1]["role"] == "assistant" for e in acc)
    md = pilot.inspection_md(sample)
    assert "**user**" in md and "**assistant**" in md
    ps = pilot.export_stats(tmp_path / "export")
    t = ps["tasks"]["ext.ner"]
    assert ps["examples"] == t["examples"] >= 3 and 1 <= t["cores_used"] <= t["pool_cores"]
    assert 0 <= t["mixed_register_share"] <= 1 and t["prompt_chars"]["median"] > 0


def test_mixed_register_heuristic():
    assert pilot._FORMAL.search("Opravte chyby v textu.") and not pilot._INFORMAL.search("Opravte chyby v textu.")
    instr = "Opravte chyby v textu. Konce řádků zachovej. Vrať celý text."
    assert pilot._FORMAL.search(instr) and pilot._INFORMAL.search(instr)
    assert not pilot._FORMAL.search("Oprav chyby. Vrať celý text.")


def test_comparison_runs_are_reported_apart_and_paired(data, tmp_path):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out)
    alt = tmp_path / "alt"
    shutil.copytree(out, alt)

    def other_teacher(rec):
        rec["generation"]["model"] = "alt-teacher"
        return rec
    _tamper(alt / "records.jsonl", other_teacher)
    # one primary instance without a record: unfinished in the primary run only
    inst = json.loads((out / "instances.jsonl").read_text().splitlines()[0])
    _tamper(out / "records.jsonl", lambda r: r)
    lines = [x for x in (out / "records.jsonl").read_text().splitlines() if json.loads(x)["instance_id"] != inst["instance_id"]]
    (out / "records.jsonl").write_text("\n".join(lines) + "\n")
    rep = pilot.write_report([str(out)], tmp_path / "rep", dataset_dir=dataset_dir, comparison_dirs=[str(alt)])
    assert rep["totals"]["accepted"] == 2 and rep["comparison"]["totals"]["accepted"] == 3
    assert rep["size"]["alternative_teacher_targets"] == 3
    assert rep["comparison"]["pairs"] == {"ext.ner": {"comparison_records": 3, "paired": 2, "both_accepted": 2}}
    unfinished = {r["name"]: r["unfinished"] for r in rep["runs"]}
    assert unfinished == {"run": {"ext.ner": 1}, "alt": {}}
    pairs = [json.loads(x) for x in open(tmp_path / "rep" / "compare.jsonl")]
    assert len(pairs) == 2 and {p["alternative"]["model"] for p in pairs} == {"alt-teacher"}
    assert "primary better" in (tmp_path / "rep" / "compare.md").read_text()


def test_report_cli_fails_on_an_incomplete_production_check(data, tmp_path, monkeypatch, capsys):
    pool, dataset_dir = data
    out = tmp_path / "run"
    _ner_run(pool, out, mode="production")
    monkeypatch.setattr("czech_gen.pool.DATASET_DIR", dataset_dir)
    cli_main(["report", str(out), "--out", str(tmp_path / "rep"), "--gpus", "mock=1"])
    res = json.loads(capsys.readouterr().out)
    assert res["totals"]["accepted"] == 3 and res["exclusions"]["run"]["complete"]
    monkeypatch.setattr("czech_gen.pool.DATASET_DIR", tmp_path / "nowhere")
    with pytest.raises(SystemExit) as e:
        cli_main(["report", str(out), "--out", str(tmp_path / "rep2")])
    assert e.value.code == 1


def test_retry_is_read_from_the_ledger_per_part():
    gen = {"method": "teacher", "generator": "g", "attempts": 3, "requests": {"a": "x", "b": "y", "c": "z"}}
    rec = {"instance_id": "i", "status": "accepted", "generation": gen, "sources": []}
    first_try = {"i": [{"generator": "g", "part": p, "attempt": 1} for p in "abc"]}
    assert not pilot._retried(rec, first_try)                    # three parts, each answered at once
    assert pilot._retried(rec, {"i": first_try["i"][:2] + [{"generator": "g", "part": "b", "attempt": 2}]})
    assert not pilot._retried(rec, {"i": [{"generator": "other", "part": "a", "attempt": 2}]})
    assert not pilot._retried(rec) and pilot._retried({**rec, "generation": {**gen, "attempts": 4}})
    assert not pilot._retried({**rec, "generation": {"method": "deterministic", "attempts": 2}})


def test_inspection_keeps_full_content(data, tmp_path):
    pool, _ = data
    out = tmp_path / "run"
    long = "x" * 5000
    _ner_run(pool, out, respond=lambda r, a: long)
    sample = pilot.inspection_sample([pilot.load_run(out)])
    assert all(a["output"] == long for e in sample for a in e["teacher_attempts"])
    md = pilot.inspection_md(sample)
    assert long in md and "more characters" not in md


def test_export_size_separates_projected_records_from_rendered_examples():
    runs = [{"records": [], "name": "r", "meta": {}}]
    export = {"examples": 30, "records": 15, "projected_records": 5, "config": {"presentations": 2},
              "counts": {"projection": {"t": 10}}}
    x = pilot._dataset_size(runs, [], export)["export"]
    assert (x["projected_records"], x["projection_examples"], x["canonical"]) == (5, 10, 10)
    old = {k: v for k, v in export.items() if k != "projected_records"}
    x = pilot._dataset_size(runs, [], old)["export"]
    assert x["projected_records"] is None and x["canonical"] is None    # unknown, not records - examples
    x = pilot._dataset_size(runs, [], {**old, "config": {"presentations": 1}})["export"]
    assert (x["projected_records"], x["canonical"]) == (10, 5)


def test_export_size_reports_skipped_records_from_the_manifest_counts():
    runs = [{"records": [], "name": "r", "meta": {}}]
    export = {"examples": 8, "records": 10, "projected_records": 0,
              "counts": {"projection": {}, "skipped": {"ret.query_generate": 2}}}
    assert pilot._dataset_size(runs, [], export)["export"]["skipped"] == {"ret.query_generate": 2}
