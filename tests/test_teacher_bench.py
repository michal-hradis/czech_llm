"""The extended teacher benchmark of #142 (scripts/teacher_routes_bench.py, teacher-routes-0.2):
plan -> case building -> frozen cases -> paired teacher runs -> strict judging -> report, with stub
teachers and judges (no network). Invented text: the translation tests' documents, in the
validation split, half of them with a restricted licence (the local_only stratum)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

from czech_gen import heldout
from czech_gen.exclusions import ExclusionError, Exclusions, load_extra
from czech_gen.policy import PolicyError
from czech_gen.run import Run, load_exclusions
from czech_gen.store import read_records
from czech_gen.teacher import teacher_identity
from test_gen_translation import _docs, teacher
from test_teacher_gen import MOCK_EP, Mock

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("trb", REPO / "scripts" / "teacher_routes_bench.py")
trb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trb)

HOSTED_EP = str(REPO / "configs" / "teachers" / "gemma-4-31b.openrouter.yaml")
ROUTES = [
    {"task": "tr.translate", "quota": 8, "local_share": 0.5,
     "spec": {"sampler": "sentence_lines", "generator": "translate", "length_words": [50, 300], "n_sentences": [3, 12],
              "max_per_component": 1, "parameters": {"direction": {"choice": {"cs-en": 1, "cs-de": 1}}}}},
    {"task": "tr.crosslingual_summary", "quota": 6, "local_share": 0.5,
     "spec": {"from_task": "tr.translate", "sampler": "pivot_summary", "generator": "crosslingual_summary_teacher",
              "length_words": [50, 800], "parameters": {"length": {"choice": {"one_sentence": 1, "2-3_sentences": 1}}}}},
]


def _dataset(root: Path) -> Path:
    ds = root / "dataset" / "vtest"
    ds.mkdir(parents=True)
    docs = []
    for i, d in enumerate(_docs()):
        d = {**d, "split": "validation"}
        if i % 2:
            d["license"] = {"id": "synthetic-restricted", "redistribution": "restricted"}
        docs.append(d)
    for split in ("train", "validation", "test"):
        with gzip.open(ds / f"{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for d in docs:
                if d["split"] == split:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (ds / "build.json").write_text(json.dumps({"version": "vtest"}))
    return root / "dataset"


def _selection(tmp_path: Path, hosted: bool = True) -> Path:
    sel = {"benchmark_version": "teacher-routes-test", "prefix": "tbt", "dataset_version": "vtest",
           "exclusions_fixture": {"splits": ["test"], "sources": ["wmt"]}, "seed": 7, "max_attempts": 2,
           "default_quota": 6, "local_share": 0.5, "strata": ["open", "local_only"], "baseline": "base",
           "teachers": {"base": {"endpoint": MOCK_EP}, "alt": {"endpoint": MOCK_EP, "base_url": "http://127.0.0.1:9/v1"}},
           "routes": ROUTES}
    if hosted:
        sel["teachers"]["ref"] = {"endpoint": HOSTED_EP, "evaluation_only": True}
    p = tmp_path / "sel.yaml"
    p.write_text(yaml.safe_dump(sel, sort_keys=False, allow_unicode=True))
    return p


@pytest.fixture
def narrow_policy(monkeypatch):
    """The pre-2026-12-28 policy (only `allowed` documents to hosted models): the bench tests check
    that the strata, access labels and refusals follow czech_gen.policy when it is narrower."""
    import czech_gen.policy
    monkeypatch.setattr(czech_gen.policy, "HOSTED_CLASSES", ("allowed",))


@pytest.fixture
def bench(tmp_path, narrow_policy):
    data = _dataset(tmp_path / "data")
    sel = _selection(tmp_path)
    plan = trb.cmd_plan(Namespace(selection=str(sel), out=str(tmp_path / "cfg")), dataset_dir=data)
    return tmp_path, data, plan


def _send(cfg_path: str, variant: str = ""):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    ident = teacher_identity(cfg, cfg["teacher"]["profile"])

    def respond(req, attempt):
        out = teacher(req, attempt)
        return out.replace("council approved", f"council {variant}approved") if variant else out
    return Mock(respond, model=ident["model"], fingerprint=ident["config_fingerprint"])


def _build(tmp_path, data, plan, teachers=("base", "alt", "ref")):
    root = tmp_path / "gen"
    for depth in sorted({u["depth"] for u in plan["units"]}):        # case building, depth by depth
        for u in [u for u in plan["units"] if u["depth"] == depth]:
            cfg = u["configs"]["base"]
            trb.run_benchmark(cfg, root / u["case_run"], send=_send(cfg), dataset_dir=data,
                              server={"gpus": 1, "host": "test"})
    for u in plan["units"]:
        for t in teachers:
            if t == "base" or t not in u["configs"]:
                continue
            cfg = u["configs"][t]
            trb.run_benchmark(cfg, root / f"{u['unit']}.{t}", cases=root / u["case_run"],
                              send=_send(cfg, variant="" if t == "alt" else "unanimously "), dataset_dir=data)
    return root


def test_plan_units_strata_and_policy(bench):
    tmp_path, data, plan = bench
    units = {u["unit"]: u for u in plan["units"]}
    assert set(units) == {"tbt-open-d0", "tbt-open-d1", "tbt-localonly-d0", "tbt-localonly-d1"}
    # hosted (closed reference) configs only for the open stratum
    assert "ref" in units["tbt-open-d0"]["configs"] and "ref" not in units["tbt-localonly-d0"]["configs"]
    assert plan["teachers"]["ref"]["hosted"] and plan["teachers"]["ref"]["evaluation_only"]
    assert units["tbt-open-d1"]["upstream_runs"] == ["tbt-open-d0.base"]
    for u in plan["units"]:
        cfgs = {t: yaml.safe_load(Path(p).read_text()) for t, p in u["configs"].items()}
        for c in cfgs.values():
            assert c["purpose"] == "heldout_evaluation" and c["splits"] == ["validation"]
            assert c["evaluates_benchmarks"] == ["teacher-routes-test"]
            assert c["redistribution"] == trb.STRATA[u["stratum"]]
        # only name and teacher differ: identical fingerprints, so identical instances
        fps = {Run.from_config(p, dataset_dir=data).fingerprint_parts().__repr__() for p in u["configs"].values()}
        assert len(fps) == 1
    # a hosted teacher on the local_only stratum is refused by czech_gen.policy
    loc = yaml.safe_load(Path(units["tbt-localonly-d0"]["configs"]["base"]).read_text())
    loc["teachers"]["ref"] = {"endpoint": HOSTED_EP}
    loc["teacher"]["profile"] = "ref"
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(loc))
    with pytest.raises(PolicyError):
        Run.from_config(bad, dataset_dir=data)


def test_hosted_teachers_get_every_stratum_under_the_current_policy(tmp_path):
    """Every redistribution class may go to hosted models (czech_gen.policy, 2026-12-28)."""
    data = _dataset(tmp_path / "data")
    plan = trb.cmd_plan(Namespace(selection=str(_selection(tmp_path)), out=str(tmp_path / "cfg")), dataset_dir=data)
    units = {u["unit"]: u for u in plan["units"]}
    assert "ref" in units["tbt-open-d0"]["configs"] and "ref" in units["tbt-localonly-d0"]["configs"]
    Run.from_config(units["tbt-localonly-d0"]["configs"]["ref"], dataset_dir=data)   # not refused


def test_end_to_end(bench):
    tmp_path, data, plan = bench
    root = _build(tmp_path, data, plan)
    plan_path = tmp_path / "cfg" / "plan.json"
    # completeness and pairing: every run complete, same prompts as the baseline
    rows = trb.plan_runs(plan, root)
    assert {r["status"] for r in rows} == {"complete"}, rows
    assert all(not any(v.values()) for v in trb.pairing_problems(plan, root).values())
    # run records: teacher time, usage, GPU count
    b = json.loads((root / "tbt-open-d0.base" / "bench_run.json").read_text())
    assert b["usage"]["answers"] > 0 and b["server"]["gpus"] == 1 and b["gpu_hours"] is not None
    # every record is evaluation-only: never training data
    for r in read_records(root / "tbt-open-d0.ref").values():
        assert heldout.training_problem(r) is not None
    # freeze: cases with access, request hashes, exclusions; register in a test registry
    bdir = tmp_path / "bench"
    reg = tmp_path / "extra.yaml"
    trb.cmd_freeze(Namespace(plan=str(plan_path), root=str(root), out=str(bdir), register=False, registry=None,
                             allow_unfinished=False))
    cases = [json.loads(x) for x in (bdir / "cases.jsonl").read_text().splitlines()]
    assert cases and {c["access"] for c in cases} == {"open", "local_only"}
    assert all(c["access"] == ("open" if c["stratum"] == "open" else "local_only") for c in cases)
    assert all(c["base_sha256"] for c in cases)
    assert {c["task_id"] for c in cases} == {"tr.translate", "tr.crosslingual_summary"}
    ex = json.loads((bdir / "exclusions.json").read_text())
    assert set(ex["documents"]) == {s["doc_id"] for c in cases for s in c["sources"]}
    # register (outside the repository's registry): appended once, never changed
    reg.write_text("manifests:\n")
    trb.register_exclusions(bdir / "exclusions.json", reg)
    trb.register_exclusions(bdir / "exclusions.json", reg)
    assert len(yaml.safe_load(reg.read_text())["manifests"]) == 1
    # mechanical evaluation and a missing run
    mech = tmp_path / "mech.json"
    trb.cmd_evaluate2(Namespace(plan=str(plan_path), root=str(root), out=str(mech)))
    m = json.loads(mech.read_text())
    assert not m["missing"] and len(m["runs"]) == 10
    # judge requests: a hosted judge gets only open cases; a local one may get all
    jreq = tmp_path / "judge" / "req.jsonl"
    trb.cmd_judge2_requests(Namespace(plan=str(plan_path), root=str(root), out=str(jreq), endpoint=HOSTED_EP,
                                      base_url=None, show="canonical", access="all", fraction=1.0, teachers=None,
                                      tasks=None, seed=1, max_output_tokens=2000))
    meta = json.loads(jreq.with_suffix(".meta.json").read_text())
    assert meta["hosted_endpoint"] and meta["local_only_cases"] == 0 and meta["skipped"]
    reqs = [json.loads(x) for x in jreq.read_text().splitlines()]
    assert reqs and all("representation:" in r["messages"][1]["content"] for r in reqs)
    jloc = tmp_path / "judge" / "loc.jsonl"
    trb.cmd_judge2_requests(Namespace(plan=str(plan_path), root=str(root), out=str(jloc), endpoint=MOCK_EP,
                                      base_url=None, show="canonical", access="local_only", fraction=1.0, teachers=None,
                                      tasks=None, seed=1, max_output_tokens=2000))
    assert json.loads(jloc.with_suffix(".meta.json").read_text())["local_only_cases"] > 0
    # first answers accepted as they are are not judged again (their final judgement stands)
    jfirst = tmp_path / "judge" / "first.jsonl"
    trb.cmd_judge2_requests(Namespace(plan=str(plan_path), root=str(root), out=str(jfirst), endpoint=MOCK_EP,
                                      base_url=None, show="first", access="all", fraction=1.0, teachers=None,
                                      tasks=None, seed=1, max_output_tokens=2000))
    retried = {i for r in m["runs"].values() for t in r["tasks"].values() for i in set(t["all_ids"]) - set(t["first_ok_ids"])}
    assert {json.loads(x)["id"] for x in jfirst.read_text().splitlines()} == retried
    # a hosted judge refuses the local judge's request file
    with pytest.raises(SystemExit, match="local judge"):
        trb.cmd_judge_run(Namespace(requests=str(jloc), ids=None, skip_done=[], config=HOSTED_EP, concurrency=None,
                                    out=str(tmp_path / "x")))
    # stub judge: valid, invalid (string boolean, out-of-range score) and absent judgements
    keys = json.loads(jreq.with_suffix(".key.json").read_text())
    jdir = tmp_path / "judge" / "run"
    jdir.mkdir()
    with open(jdir / "results.jsonl", "w") as f:
        for k, (cid, labels) in enumerate(sorted(keys.items())):
            if k == 0:
                continue                                         # absent
            val = {}
            for l, t in labels.items():
                j = {"grounding": 5, "completeness": 4, "conventions": 5, "czech": None, "adherence": 5,
                     "overall": 5 if t == "base" else 4, "usable": t != "ref", "errors": []}
                if k == 1 and l == "A":
                    j["usable"] = "true"                         # invalid: not a boolean
                if k == 1 and l == "B":
                    j["overall"] = 7                             # invalid: out of range
                val[l] = j
            f.write(json.dumps({"id": cid, "status": "ok", "output": json.dumps(val)}) + "\n")
    ok, bad = trb.load_judgements2([jdir], jreq.with_suffix(".key.json"))
    reasons = sorted(p for v in bad.values() for p in v.values())
    assert len(reasons) == 2 and "boolean" in reasons[1] and "integer" in reasons[0]
    assert sorted(keys)[0] not in ok                             # absent: not a rejection
    # second judge on a stable subset, agreement statistics
    sub = tmp_path / "judge" / "second.jsonl"
    trb.cmd_judge2_requests(Namespace(plan=str(plan_path), root=str(root), out=str(sub), endpoint=HOSTED_EP,
                                      base_url=None, show="canonical", access="open", fraction=0.5, teachers=None,
                                      tasks=None, seed=1, max_output_tokens=2000))
    n_sub = len(sub.read_text().splitlines())
    assert 0 < n_sub < len(reqs)
    report = tmp_path / "report.md"
    trb.cmd_report2(Namespace(plan=str(plan_path), mechanical=str(mech),
                              judge=[f"{jdir}:{jreq.with_suffix('.key.json')}"], first=None,
                              second=f"{jdir}:{jreq.with_suffix('.key.json')}", gold=None, out=str(report)))
    text = report.read_text()
    assert "Paired differences" in text and "tr.translate / translate" in text and "usable_kappa" in text
    assert "GPU-h" in text and "invalid or failed" in text


def test_cases_are_frozen(bench):
    """A teacher run copies the case run's instances; another fingerprint or instances that differ
    from the frozen manifest are refused."""
    tmp_path, data, plan = bench
    root = _build(tmp_path, data, plan, teachers=("base",))
    u = next(u for u in plan["units"] if u["unit"] == "tbt-open-d0")
    other = next(x for x in plan["units"] if x["unit"] == "tbt-localonly-d0")
    with pytest.raises(SystemExit, match="another fingerprint"):
        trb.run_benchmark(u["configs"]["alt"], root / "wrong", cases=root / other["case_run"], send=_send(u["configs"]["alt"]),
                          dataset_dir=data)
    man = tmp_path / "cases.jsonl"
    man.write_text(json.dumps({"unit": "tbt-open-d0", "instance_id": "x", "input_sha256": "0"}) + "\n")
    with pytest.raises(SystemExit, match="frozen case manifest"):
        trb.run_benchmark(u["configs"]["alt"], root / "alt2", cases=root / u["case_run"], send=_send(u["configs"]["alt"]),
                          dataset_dir=data, cases_manifest=man)


def test_strict_judgement_validation():
    good = {"grounding": 5, "completeness": 4, "conventions": 3, "czech": None, "adherence": 5, "overall": 4,
            "usable": True, "errors": []}
    assert trb.judgement_problem(good) is None
    assert trb.judgement_problem({**good, "usable": 1}) and trb.judgement_problem({**good, "usable": "yes"})
    assert trb.judgement_problem({**good, "overall": 0}) and trb.judgement_problem({**good, "overall": True})
    assert trb.judgement_problem({**good, "overall": 3.5})
    assert trb.judgement_problem({k: v for k, v in good.items() if k != "errors"})
    assert trb.judgement_problem({**good, "errors": ["a", "b", "c", "d"]})
    assert trb.judgement_problem(None) == "missing"
    ok, bad = trb.parse_judgement_strict(json.dumps({"A": good, "B": {**good, "czech": 9}}), ["A", "B", "C"])
    assert set(ok) == {"A"} and set(bad) == {"B", "C"}
    ok, bad = trb.parse_judgement_strict("I think A is better.", ["A"])
    assert not ok and "A" in bad
    assert trb.kappa([(True, True), (False, False), (True, False), (False, False)]) == pytest.approx(0.5)


def test_evaluates_benchmarks_exemption(tmp_path):
    """A registered extra manifest excludes its documents from every run, except a held-out
    evaluation run of that same benchmark (evaluates_benchmarks)."""
    man = tmp_path / "ex.json"
    man.write_text(json.dumps({"benchmark_version": "tb-x", "documents": ["wikipedia:a"], "components": ["doc:wikipedia:a"]}))
    reg = tmp_path / "reg.yaml"
    sha = hashlib.sha256(man.read_bytes()).hexdigest()
    reg.write_text(f"manifests:\n  - path: {man}\n    sha256: {sha}\n")
    ex = Exclusions.fixture("vtest").with_extra(reg)
    doc = {"id": "wikipedia:a", "split": "validation", "component": "doc:wikipedia:a"}
    assert ex.reason(doc) == "extra_benchmark"
    assert Exclusions.fixture("vtest").with_extra(reg, exempt=("tb-x",)).reason(doc) is None
    assert load_extra(str(reg), ("tb-x",))["manifests"][0]["exempt"]
    cfg = {"mode": "smoke", "dataset_version": "vtest", "exclusions_fixture": {"splits": ["test"]},
           "evaluates_benchmarks": ["teacher-routes-0.1"]}
    with pytest.raises(ExclusionError, match="heldout_evaluation"):
        load_exclusions(cfg)
    ex = load_exclusions({**cfg, "purpose": "heldout_evaluation"})
    assert ex.extra.get("exempt_benchmarks") == ["teacher-routes-0.1"]


def test_inventory_and_selection_resolve():
    rows = trb.inventory_rows()
    kinds = {r["kind"] for r in rows}
    assert {"teacher", "deterministic"} <= kinds
    assert all(r["no_teacher_reason"] for r in rows if not r["needs_teacher"])
    sel = trb.load_selection(REPO / trb.SELECTION_DEFAULT)
    routes = trb.resolve_routes(sel)
    by = {(r["task"], r["generator"]): r for r in routes}
    assert by[("ret.relevance_classify", "relevance_grades")]["depth"] == 1
    assert by[("ret.evidence_sufficiency", "sufficiency_teacher")]["depth"] == 2
    assert by[("ret.query_generate", "search_bundle")]["group"] == "b"
    assert by[("ret.query_generate", "query_bundle")]["group"] == "a"
    crit = by[("ret.relevance_classify", "criterion_grades")]   # derives from its own task id
    assert (crit["depth"], crit["group"]) == (2, "b")
    mpqa = [r for r in routes if r["task"] == "sem.multi_passage_qa" and r["upstream_generator"]][0]
    assert mpqa["upstream_groups"] == {"ret.query_generate": by[("ret.query_generate", "multi_hop_teacher")]["group"]}
    assert mpqa["depth"] == 1
    short = by[("rw.shorten", "shorter_followup_teacher")]    # derived second generator of rw.shorten
    assert (short["depth"], short["group"]) == (by[("sum.abstractive", "summary")]["depth"] + 1, "b")
    for r in routes:
        assert "profile" not in (r["spec"].get("teacher") or {})
    assert sum(1 for r in routes if r["role"] == "selected") >= 35


def test_self_derived_route_needs_the_upstream_generator():
    """A route reading the records of its own task id must follow that task's group-a route."""
    sel = {"default_quota": 10, "routes": [
        {"task": "ret.relevance_classify", "spec": {"from_task": "ret.relevance_classify", "generator": "criterion_grades"}}]}
    with pytest.raises(SystemExit, match="derives from its own task"):
        trb.resolve_routes(sel, index=[])
    sel["routes"].insert(0, {"task": "ret.relevance_classify", "spec": {"generator": "relevance_grades"}})
    routes = trb.resolve_routes(sel, index=[])
    by = {r["generator"]: r for r in routes}
    assert (by["relevance_grades"]["depth"], by["relevance_grades"]["group"]) == (0, "a")
    assert (by["criterion_grades"]["depth"], by["criterion_grades"]["group"]) == (1, "b")


def test_frozen_strata_hash_model_output():
    st = trb.frozen_strata({"need_query": "Kdy vyšla monografie?", "period": "1850-1899", "n": 3, "x": [1]})
    assert st["need_query"].startswith("sha256:") and "monografie" not in st["need_query"]
    assert st["period"] == "1850-1899" and st["n"] == 3 and "x" not in st
