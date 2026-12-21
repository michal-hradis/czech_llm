"""Teacher selection report (#6): ranks, throughput and cost, judge comparability, second judge."""

import json

import pytest

from czech_bench import cli, selection
from czech_bench.score import evaluate_case, summarize

from test_bench import SPEC, _summary_answer, built, docs  # noqa: F401  (fixtures)


def _result(cases, kind, name):
    preds = {c["case_id"]: {"output": cli.baseline_output(c, kind)} for c in cases}
    results = [evaluate_case(c, preds[c["case_id"]]) for c in cases]
    return {"model": name, "benchmark_version": cases[0]["benchmark_version"], "case_sets": cli.case_sets(cases),
            "summary": summarize(cases, results, preds)}, preds


def _entry(cases, kind, name, wall_s, tp=1, statuses=None):
    res, preds = _result(cases, kind, name)
    statuses = statuses or {}
    precs = [{"id": cid, "output": p["output"], "status": statuses.get(cid, "ok"),
              "usage": {"prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 20},
              "settings": {"model": name, "generation": {"temperature": 0}}} for cid, p in preds.items()]
    run = {"sessions": [{"sent": len(precs), "wall_s": wall_s}]}
    return {"name": name, "results": res, "predictions": precs, "run": run, "server": {"tp": tp}}


def test_report_ranks_costs_and_pareto(built):
    a = _entry(built, "oracle", "good.slow", wall_s=100, tp=2)
    b = _entry(built, "copy", "bad.fast", wall_s=10, statuses={built[0]["case_id"]: "truncated"})
    text, summary = selection.teacher_report([a, b])
    ca, cb = summary["configs"]["good.slow"], summary["configs"]["bad.fast"]
    assert ca["mean_rank"] < cb["mean_rank"]                       # the oracle wins every task it is not tied on
    n = len(built)
    assert ca["stats"]["gpu_s_per_1k"] == pytest.approx(100 * 2 / n * 1000)   # wall × GPUs / requests
    assert cb["stats"]["truncated"] == 1 and cb["stats"]["truncated_rate"] == pytest.approx(1 / n)
    assert ca["pareto"] and cb["pareto"]                           # better but costlier: both on the front
    assert "## Mean rank per task family" in text and "## Contemporary versus historical Czech" in text
    for fam_rank in ca["family_rank"].values():
        assert fam_rank is None or fam_rank <= 1.5


def test_report_refuses_mixed_versions(built):
    a = _entry(built, "oracle", "a", wall_s=1)
    b = _entry(built, "copy", "b", wall_s=1)
    b["results"]["benchmark_version"] = "bench-x"
    with pytest.raises(ValueError):
        selection.teacher_report([a, b])


def test_incomplete_run_has_no_throughput(built):
    e = _entry(built, "oracle", "a", wall_s=50)
    e["run"]["sessions"][0]["sent"] = 3                            # resumed: wall time covers a part only
    s = selection.run_stats(e)
    assert s["gpu_s_per_1k"] is None and s["completed_per_s"] is None


def test_judge_metrics_not_compared_across_judge_configs(built):
    a = _entry(built, "oracle", "a", wall_s=1)
    b = _entry(built, "copy", "b", wall_s=1)
    for e, model in ((a, "judge-1"), (b, "judge-2")):
        e["results"]["judge"] = {"judge_config": {"runs": [{"model": model}]}, "tasks": {}}
    text, _ = selection.teacher_report([a, b])
    assert "different or mixed judge settings; not compared" in text


def test_pareto():
    front = selection.pareto({"a": (1.0, 10.0), "b": (2.0, 5.0), "c": (2.5, 6.0), "d": (1.0, 10.0)})
    assert front == {"a", "b", "d"}                                # c is dominated by b; equal points stay


def test_judge_subset_is_fixed(built):
    ids = selection.judge_subset(built, 2)
    assert ids == selection.judge_subset(list(reversed(built)), 2)
    assert {i.split("/")[0] for i in ids} <= {"sum.abstractive", "hist.modernize"}
    assert all(sum(i.startswith(t) for i in ids) <= 2 for t in ("sum.", "hist."))


def test_judge_agreement_and_bias(built):
    cs = [c for c in built if c["task_id"] == "sum.abstractive" and c["variant"] == "main"][:2]
    out = "Ve městě byl trh. Hrála hudba. Všichni odjeli na Měsíc."
    cases = {c["case_id"]: c for c in cs}
    preds = {"m": {c["case_id"]: {"output": out} for c in cs}}
    good = {f"{c['case_id']}#summary_faithfulness": {"output": _summary_answer(c["input"]["text"])} for c in cs}
    # judge B: same annotation, but every claim supported (more lenient)
    lenient = {}
    for k, v in good.items():
        d = json.loads(v["output"])
        for cl in d["claims"]:
            cl["label"], cl["evidence"] = "supported", d["claims"][0]["evidence"]
        lenient[k] = {"output": json.dumps(d, ensure_ascii=False)}
    res = selection.judge_agreement(cases, preds, {"m": good}, {"m": lenient})
    pc = res["per_config"]["m"]["sum.abstractive:faithful"]
    assert pc["n"] == 2 and pc["a"] == 0.0 and pc["b"] == 1.0 and pc["b_minus_a"] == 1.0
    assert res["agreement"]["sum.abstractive:faithful"]["agreement"] == 0.0
    same = selection.judge_agreement(cases, preds, {"m": good}, {"m": good})
    assert same["agreement"]["sum.abstractive:faithful"]["agreement"] == 1.0


def test_inspection_shows_disagreements(built, tmp_path):
    for sub in ("results", "predictions"):
        (tmp_path / sub).mkdir()
    for kind, name in (("oracle", "a"), ("copy", "b")):
        res, preds = _result(built, kind, name)
        per = [evaluate_case(c, preds[c["case_id"]]) for c in built]
        (tmp_path / "results" / f"{name}.json").write_text(json.dumps(res, default=list))
        cli.write_jsonl(tmp_path / "results" / f"{name}.cases.jsonl", per)
        cli.write_jsonl(tmp_path / "predictions" / f"{name}.jsonl",
                        [{"id": k, "output": v["output"], "status": "ok"} for k, v in preds.items()])
    text = selection.inspection(tmp_path, ["a", "b"], built, per_task=1)
    assert "## seg.reorder (largest spread of pairwise)" in text and "**Reference:**" in text
    assert "**a** (pairwise 1.000" in text and "**b** (pairwise" in text
