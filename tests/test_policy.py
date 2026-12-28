"""Source policy for hosted inference (czech_gen.policy). Since 2026-12-28 every redistribution
class may go to hosted models; the mechanism (a narrower HOSTED_CLASSES refuses hosted runs and
records outside it) is tested with the former `allowed`-only policy."""

from __future__ import annotations

import pytest

from czech_gen.policy import PolicyError, check_hosted, hosted_problem, is_hosted

LOCAL = {"provider": "vllm", "base_url": "http://127.0.0.1:8016/v1"}
INTERNAL = {"provider": "vllm", "base_url": "http://sophie4:8016/v1"}
HOSTED = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}
VLLM_ELSEWHERE = {"provider": "vllm", "base_url": "https://api.example.com/v1"}


@pytest.fixture
def narrow(monkeypatch):
    import czech_gen.policy
    monkeypatch.setattr(czech_gen.policy, "HOSTED_CLASSES", ("allowed",))


def test_current_policy_sends_every_class():
    from czech_gen.pool import REDISTRIBUTION
    for red in (None, [], ["restricted"], list(REDISTRIBUTION)):
        check_hosted(red, {"h": HOSTED})
    rec = {"sources": [{"doc_id": c, "redistribution": c} for c in REDISTRIBUTION] + [{"doc_id": "x"}]}
    assert hosted_problem(rec) is None
    assert hosted_problem({"sources": []}) == "no sources"     # provenance is still required


def test_hosted_endpoints():
    assert not is_hosted(LOCAL) and not is_hosted(INTERNAL)
    assert is_hosted(HOSTED) and is_hosted(VLLM_ELSEWHERE)


def test_hosted_profile_needs_allowed_only(narrow):
    check_hosted(None, {"local": LOCAL})
    check_hosted(["allowed"], {"h": HOSTED})
    for red in (None, [], ["allowed", "restricted"], ["noncommercial"]):
        with pytest.raises(PolicyError):
            check_hosted(red, {"local": LOCAL, "h": HOSTED})


def test_hosted_problem_checks_every_source(narrow):
    ok = {"sources": [{"doc_id": "a", "redistribution": "allowed"}, {"doc_id": "b", "redistribution": "allowed"}]}
    assert hosted_problem(ok) is None
    bad = {"sources": [*ok["sources"], {"doc_id": "c", "role": "candidate", "redistribution": "restricted"}]}
    assert "c" in hosted_problem(bad)
    assert hosted_problem({"sources": [{"doc_id": "d"}]})        # unknown class is not allowed
    assert hosted_problem({"sources": []}) == "no sources"


def test_run_with_hosted_teacher_is_refused_without_restriction(tmp_path, narrow):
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
