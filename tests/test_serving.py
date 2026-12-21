"""Serving provenance of the teacher runs (#6): revisions and serving records on resume."""

import json

import pytest

from czech_bench import serving


def _cfg(tmp_path, name, model="m/x", rev="abc"):
    p = tmp_path / f"{name}.yaml"
    p.write_text(f"name: {name}\nmodel: {model}\nmodel_revision: {rev}\n", encoding="utf-8")
    return p


def test_revision_is_shared_by_the_configs_of_one_server(tmp_path):
    assert serving.revision("m/x", [_cfg(tmp_path, "a"), _cfg(tmp_path, "b")]) == "abc"
    with pytest.raises(SystemExit):
        serving.revision("m/x", [_cfg(tmp_path, "a"), _cfg(tmp_path, "c", rev="def")])
    with pytest.raises(SystemExit):
        serving.revision("m/x", [_cfg(tmp_path, "d", model="m/y")])


def _setup(tmp_path, results):
    req = tmp_path / "requests.jsonl"
    req.write_text("".join(json.dumps({"id": i}) + "\n" for i in ("r1", "r2")), encoding="utf-8")
    (tmp_path / "servers").mkdir()
    run = tmp_path / "runs" / "cfg"
    run.mkdir(parents=True)
    if results is not None:
        (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    return req


def _record(tmp_path, **kw):
    rec = {"model": "m/x", "revision": "abc", "vllm_version": "0.35.0", "tp": 1, "gpu": "G", "max_len": 8,
           "extra": "", "gpu_util": 0.92, "max_seqs": 256, "gpus": "6"} | kw
    p = tmp_path / "new.json"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return p


def test_finished_run_keeps_its_serving_record(tmp_path):
    req = _setup(tmp_path, [{"id": "r1", "status": "ok"}, {"id": "r2", "status": "truncated"}])
    target = tmp_path / "servers" / "cfg.json"
    target.write_text(json.dumps({"tp": 1}), encoding="utf-8")
    assert serving.record(_record(tmp_path, tp=2), "cfg", tmp_path, req) == 10
    assert json.loads(target.read_text())["tp"] == 1                  # not rewritten


def test_partial_run_resumes_only_with_a_compatible_server(tmp_path):
    req = _setup(tmp_path, [{"id": "r1", "status": "ok"}, {"id": "r2", "status": "failed"}])
    target = tmp_path / "servers" / "cfg.json"
    target.write_text(_record(tmp_path).read_text(), encoding="utf-8")
    assert serving.record(_record(tmp_path, gpus="7"), "cfg", tmp_path, req) == 0      # other GPU index: fine
    assert serving.record(_record(tmp_path, tp=2), "cfg", tmp_path, req) == 1          # other TP: refused
    assert json.loads(target.read_text())["gpus"] == "6"


def test_new_run_writes_the_record(tmp_path):
    req = _setup(tmp_path, None)
    assert serving.record(_record(tmp_path, tp=2), "cfg", tmp_path, req) == 0
    assert json.loads((tmp_path / "servers" / "cfg.json").read_text())["tp"] == 2
