"""A second, different verifier for sem.claim_verify and sem.nli (#36): re-verification of the
accepted records of an earlier run, kept only when both verifiers agree. Mock teachers only."""

import json
import re

from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record

from czech_infer.config import load_config as load_endpoint
from test_eval_claims import CLAIMS, ClaimsMock, _run
from test_teacher_gen import CAT, MOCK_EP, Mock, config, pool  # noqa: F401

FIRST = {k: CLAIMS[k] for k in ("ext.atomic_claims", "sem.claim_verify", "sem.nli")}


def _second(first_dir):
    return {"sem.claim_verify": {"n": 10, "sampler": "reverify", "generator": "claim_reverifier",
                                 "from_runs": [str(first_dir)], "length_words": [20, 200], "max_per_component": 1000},
            "sem.nli": {"n": 10, "sampler": "reverify", "generator": "nli_reverifier",
                        "from_runs": [str(first_dir)], "length_words": [10, 120], "max_per_component": 1000}}


class SecondMock:
    """Answers like the first verifier (the truth of ClaimsMock), except that it calls every
    unstated claim supported (a disagreement for each not-enough-info item)."""

    def __init__(self, truth):
        self.truth = truth

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if c.startswith("Decide whether the claim"):
            claim = re.search(r"CLAIM: (.*)", c).group(1)
            v, quote = self.truth[claim]
            if v == "not_enough_info":
                body = c.split("PASSAGES:\n", 1)[1]
                first = re.split(r"(?m)^\[\w+\]\n", body)[1].split()[:3]
                return json.dumps({"verdict": "supported", "evidence": [{"passage": 1, "quote": " ".join(first)}]},
                                  ensure_ascii=False)
            blocks = re.split(r"(?m)^\[(\w+)\]\n", c.split("PASSAGES:\n", 1)[1])
            num = next(blocks[i] for i in range(1, len(blocks), 2) if quote in " ".join(blocks[i + 1].split()))
            return json.dumps({"verdict": v, "evidence": [{"passage": int(num), "quote": quote}]}, ensure_ascii=False)
        hyp = re.search(r"HYPOTHESIS: (.*)", c).group(1)
        v = self.truth[hyp][0]
        return json.dumps({"label": {"supported": "entailment", "refuted": "contradiction",
                                     "not_enough_info": "entailment"}[v]})


def _second_endpoint(tmp_path) -> str:
    """The mock endpoint with another model: the second verifier."""
    p = tmp_path / "mock_second.yaml"
    p.write_text(open(MOCK_EP).read().replace("model: mock-teacher", "model: mock-second"))
    return str(p)


def test_second_verifier(pool, tmp_path):  # noqa: F811
    first = ClaimsMock()
    _, first_recs, _ = _run(pool, tmp_path, first, FIRST)
    up = {r["record_id"]: r for r in first_recs if r["task_id"] in ("sem.claim_verify", "sem.nli")
          and r["validation"]["status"] == "accepted"}
    assert up
    ep = _second_endpoint(tmp_path)
    run = Run(config(_second(tmp_path / "run"), teachers={"second": {"endpoint": ep}},
                     teacher={"profile": "second", "max_attempts": 3}), pool, CAT)
    out = tmp_path / "second"
    mock = Mock(SecondMock(first.truth), model="mock-second", fingerprint=load_endpoint(ep).fingerprint())
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    assert recs
    p = Presenter(CAT)
    n_skipped = 0
    for r in recs:
        u = up[r["strata"]["from_record"]]
        assert r["input"] == u["input"] and r["parameters"] == u["parameters"]
        # the second verifier never sees the first verdict or the construction
        call = next(c for c in mock.calls if c["id"].startswith(r["instance_id"]))
        assert "construction" not in call["messages"][1]["content"]
        if r["validation"]["status"] == "skipped":
            n_skipped += 1
            assert u["target"]["verifier"] == "not_enough_info" or u["target"]["verifier"] == "neutral"
            continue
        assert r["validation"]["status"] == "accepted", r["validation"]
        t = r["target"]
        assert t["verifier"] == t["second_verifier"] == u["target"]["verifier"]
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert p.example(r, seed=0, epoch=0) is not None
    assert n_skipped                                       # the disagreements are dropped


def test_same_model_is_a_problem(pool, tmp_path):  # noqa: F811
    first = ClaimsMock()
    _run(pool, tmp_path, first, FIRST)
    run = Run(config(_second(tmp_path / "run")), pool, CAT)
    out = tmp_path / "second"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(SecondMock(first.truth)))     # the same mock model
        recs = [r for r in st.records().values() if r["validation"]["status"] != "skipped"]
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs)
    assert any("first verifier's model" in p for r in recs for p in r["validation"]["problems"])
