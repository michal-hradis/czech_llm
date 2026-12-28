"""Source policy for hosted inference (czech_gen.policy): restricted text never reaches a hosted
model; a run with a hosted teacher profile must keep only `allowed` documents."""

from __future__ import annotations

import pytest

from czech_gen.policy import PolicyError, check_hosted, hosted_problem, is_hosted

LOCAL = {"provider": "vllm", "base_url": "http://127.0.0.1:8016/v1"}
INTERNAL = {"provider": "vllm", "base_url": "http://sophie4:8016/v1"}
HOSTED = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}
VLLM_ELSEWHERE = {"provider": "vllm", "base_url": "https://api.example.com/v1"}


def test_hosted_endpoints():
    assert not is_hosted(LOCAL) and not is_hosted(INTERNAL)
    assert is_hosted(HOSTED) and is_hosted(VLLM_ELSEWHERE)


def test_hosted_profile_needs_allowed_only():
    check_hosted(None, {"local": LOCAL})
    check_hosted(["allowed"], {"h": HOSTED})
    for red in (None, [], ["allowed", "restricted"], ["noncommercial"]):
        with pytest.raises(PolicyError):
            check_hosted(red, {"local": LOCAL, "h": HOSTED})


def test_hosted_problem_checks_every_source():
    ok = {"sources": [{"doc_id": "a", "redistribution": "allowed"}, {"doc_id": "b", "redistribution": "allowed"}]}
    assert hosted_problem(ok) is None
    bad = {"sources": [*ok["sources"], {"doc_id": "c", "role": "candidate", "redistribution": "restricted"}]}
    assert "c" in hosted_problem(bad)
    assert hosted_problem({"sources": [{"doc_id": "d"}]})        # unknown class is not allowed
    assert hosted_problem({"sources": []}) == "no sources"


def test_run_with_hosted_teacher_is_refused_without_restriction(tmp_path):
    import yaml
    from test_teacher_gen import CAT, NER, config, pool as _pool  # noqa: F401
    import gen_corpus
    from czech_gen.pool import Exclusions, SourcePool
    from czech_gen.run import Run

    excl = gen_corpus.write_dataset(tmp_path / "data")
    make = lambda: SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")  # noqa: E731
    ep = yaml.safe_load(open("tests/fixtures/gen/mock_teacher.yaml"))
    hosted = tmp_path / "hosted.yaml"
    hosted.write_text(yaml.safe_dump({**ep, "provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}))
    cfg = config(NER, teachers={"mock": {"endpoint": str(hosted)}})
    with pytest.raises(PolicyError):
        Run(cfg, make(), CAT)
    run = Run({**cfg, "redistribution": ["allowed"]}, make(), CAT)
    assert all(d["license"]["redistribution"] == "allowed" for d in run.pool.docs())


def test_registered_extra_exclusions_apply_to_runs_and_exports(tmp_path):
    """#142: benchmark case documents registered in benchmark/extra_exclusions.yaml are never
    generation material (run pool) nor training data (export), across dataset versions."""
    import hashlib
    import json

    from czech_gen.exclusions import REPO_ROOT, ExclusionError, Exclusions, extra_exclusion_problem, load_extra

    reg = load_extra(str(REPO_ROOT / "benchmark/extra_exclusions.yaml"))
    assert reg["manifests"] and reg["documents"]
    doc = sorted(reg["documents"])[0]
    assert extra_exclusion_problem({"sources": [{"doc_id": "x", "component": "c"}, {"doc_id": doc}]})
    assert extra_exclusion_problem({"sources": [{"doc_id": "x", "component": "c"}]}) is None
    unit = sorted(reg["components"])[0]
    assert extra_exclusion_problem({"sources": [{"doc_id": "y", "component": "base:" + unit}]})
    ex = Exclusions.fixture("vtest").with_extra()
    assert ex.reason({"id": doc, "split": "train", "component": "z"}) == "extra_benchmark"
    assert ex.reason({"id": "q", "split": "train", "component": "base:" + unit}) == "extra_benchmark"
    assert ex.reason({"id": "q", "split": "train", "component": "z"}) is None
    # a registered manifest that changed fails closed
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"documents": ["a"]}))
    r = tmp_path / "r.yaml"
    r.write_text(f"manifests:\n  - path: {m}\n    sha256: {hashlib.sha256(b'other').hexdigest()}\n")
    with pytest.raises(ExclusionError, match="changed"):
        load_extra(str(r))


def test_case_set_runs_read_only_their_own_registered_case_set():
    """#66 wave 2: an evaluation run with `case_set` (a registered extra manifest) re-uses those
    cases; every other exclusion still applies, and only purpose heldout_evaluation may do so."""
    from czech_gen.exclusions import REPO_ROOT, ExclusionError, Exclusions, load_extra
    from czech_gen.run import load_exclusions

    path = "benchmark/teacher-routes-0.1/exclusions.json"
    reg = str(REPO_ROOT / "benchmark/extra_exclusions.yaml")
    doc = sorted(load_extra(reg)["documents"])[0]
    assert Exclusions.fixture("vtest").with_extra(case_set=path).reason({"id": doc, "split": "validation",
                                                                         "component": "z"}) is None
    assert load_extra(reg, skip=(path,))["manifests"][0]["case_set"] is True
    with pytest.raises(ExclusionError, match="not a registered"):
        load_extra(reg, skip=("benchmark/other/exclusions.json",))
    cfg = {"mode": "smoke", "dataset_version": "vtest", "exclusions_fixture": {}, "case_set": path}
    with pytest.raises(ExclusionError, match="heldout_evaluation"):
        load_exclusions(cfg)
    ex = load_exclusions({**cfg, "purpose": "heldout_evaluation"})
    assert ex.reason({"id": doc, "split": "validation", "component": "z"}) is None
    with pytest.raises(ExclusionError, match="heldout_evaluation"):
        load_exclusions({**cfg, "purpose": "heldout_evaluation", "mode": "production"})
