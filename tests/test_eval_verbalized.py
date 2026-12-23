"""Claim-level tasks from verbalized claim subsets (#36): gen.data_to_text (route claims) and the
projections eval.claim_coverage, eval.citation_check, sem.shared_unique. Mock teachers only."""

import json
import re

import pytest

from czech_gen.evaluation.verbalized import FactsVerbalizer, text_target
from czech_gen.interfaces import Reject
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record

from test_eval_claims import CLAIMS, ClaimsMock, _run
from test_teacher_gen import CAT, Mock, config, pool  # noqa: F401

SEL = {"genre": ["news", "periodical", "encyclopedic"]}


def _specs(first_dir):
    return {
        "gen.data_to_text": {"n": 30, "route": "claims", "sampler": "claims_to_facts", "generator": "facts_verbalizer",
                             "from_runs": [str(first_dir)], "max_per_component": 1000,
                             "parameters": {"length": "short_paragraph", "input_format": "fact_list",
                                            "style": {"choice": {"neutral": 1, "news": 1, "encyclopedic": 1}}},
                             "contradictions": {0: 1, 1: 1}},
        "eval.claim_coverage": {"n": 30, "from_task": "gen.data_to_text", "sampler": "coverage_from_verbalized",
                                "generator": "coverage_projection", "max_per_component": 1000},
        "eval.citation_check": {"n": 30, "from_task": "gen.data_to_text", "sampler": "citations_from_verbalized",
                                "generator": "citation_projection", "max_per_component": 1000},
        "sem.shared_unique": {"n": 30, "from_task": "gen.data_to_text", "sampler": "shared_from_verbalized",
                              "generator": "shared_projection", "max_per_component": 1000,
                              "parameters": {"mode": {"choice": {"shared": 1, "unique_to_b": 1}}}},
    }


def verbalize(req, attempt):
    """One sentence per fact: "Uvádí se, že <fact>" (the numbers kept), in reverse order."""
    c = req["messages"][1]["content"]
    facts = re.findall(r"(?m)^\[(\d+)\] (.*)$", c.split("FACTS:\n", 1)[1].split("\n\nJSON:", 1)[0])
    return json.dumps({"sentences": [{"fact": int(k), "text": f"Uvádí se, že {t.rstrip('.')}."}
                                     for k, t in reversed(facts)]}, ensure_ascii=False)


@pytest.fixture
def chain(pool, tmp_path):  # noqa: F811
    first = ClaimsMock()
    _run(pool, tmp_path, first, {"ext.atomic_claims": CLAIMS["ext.atomic_claims"]})
    run = Run(config(_specs(tmp_path / "run")), pool, CAT)
    out = tmp_path / "verb"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(verbalize))
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    return run, recs


def test_chain(pool, chain):  # noqa: F811
    run, recs = chain
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == {"gen.data_to_text", "eval.claim_coverage", "eval.citation_check", "sem.shared_unique"}
    p = Presenter(CAT)
    for r in recs:
        assert r["validation"]["status"] == "accepted", (r["task_id"], r["validation"])
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        assert p.example(r, seed=0, epoch=0) is not None, r["task_id"]
    up = {r["record_id"]: r for r in by["gen.data_to_text"]}
    for r in by["gen.data_to_text"]:
        plan = r["strata"]["plan"]
        assert sorted(s["fact"] for s in r["target"]["sentences"]) == list(range(1, len(plan["facts"]) + 1))
        assert sum(f["origin"] == "contradiction" for f in plan["facts"]) <= 1
    for r in by["eval.claim_coverage"]:
        plan = up[r["strata"]["from_record"]]["strata"]["plan"]
        lab = {r["input"]["claims"][k]: v[0] for k, v in r["target"]["per_item"].items()}
        for f in plan["facts"]:
            if f["origin"] == "kept":
                assert lab[f["text"]] == "obsaženo"
            elif f["origin"] == "contradiction":
                assert lab[f["original"]] == "v rozporu"
        assert sum(v == "chybí" for v in lab.values()) == r["parameters"]["n_missing"]
    for r in by["eval.citation_check"]:
        assert set(r["input"]["passages"]) == {"A", "B"}
        main = next(s["field"].split(".")[1] for s in r["sources"] if s["role"] == "main")
        for k, s in r["input"]["sentences"].items():
            cite = s[-2]
            lab = r["target"]["per_item"][k][0]
            if lab == "doloženo":
                assert cite == main
            if lab == "jiný zdroj":
                assert cite != main
    for r in by["sem.shared_unique"]:
        plan = up[r["strata"]["from_record"]]["strata"]["plan"]
        want = "kept" if r["parameters"]["mode"] == "shared" else "unstated"
        assert sorted(r["target"]["items"]) == sorted(f["text"] for f in plan["facts"] if f["origin"] == want)


def _inst(facts):
    return {"strata": {"plan": {"facts": [{"text": t} for t in facts], "left_out": []}},
            "parameters": {"style": "neutral"}}


def test_verbalizer_checks():
    g = FactsVerbalizer()
    inst = _inst(["Most byl otevřen roku 1902.", "Stavba trvala dva roky."])
    ok = {"sentences": [{"fact": 2, "text": "Stavěl se dva roky."}, {"fact": 1, "text": "Otevřeli ho roku 1902."}]}
    out = g.parse(inst, json.dumps(ok, ensure_ascii=False))
    t = text_target(out)
    assert t["text"] == "Stavěl se dva roky. Otevřeli ho roku 1902."
    assert g.validate(inst, t) == []
    for bad in ({"sentences": [{"fact": 1, "text": "Otevřeli ho roku 1903."}, {"fact": 2, "text": "Dva roky."}]},
                {"sentences": [{"fact": 1, "text": "Otevřeli ho roku 1902."}]},
                {"sentences": [{"fact": 1, "text": "Roku 1902."}, {"fact": 1, "text": "Roku 1902 znovu."}]},
                {"sentences": [{"fact": 1, "text": "Otevřeli ho roku 1902."}, {"fact": 2, "text": "Trvala 2 roky."}]}):
        with pytest.raises(Reject):
            g.parse(inst, json.dumps(bad, ensure_ascii=False))


# ----------------------------------------------------------------------------- wrong-citation pool

class _CountingPool:
    def __init__(self, docs):
        self.docs, self.calls = docs, 0

    def eligible(self, select):
        self.calls += 1
        return self.docs


class _Ctx:
    def __init__(self, pool):
        self.pool = pool


_PASSAGE = " ".join(["Toto je věta o něčem jiném."] * 20)
_SPEC = {"select": {"genre": ["news"]}, "length_words": [10, 200]}


def test_wrong_citation_pool_is_built_once():
    import random
    from czech_gen.evaluation.verbalized import CitationsFromVerbalized
    s = CitationsFromVerbalized()
    pool = _CountingPool([{"component": "c1", "text": _PASSAGE}, {"component": "c2", "text": _PASSAGE}])
    ctx, task, rng = _Ctx(pool), {"id": "eval.citation_check"}, random.Random(0)
    for _ in range(10):
        d, _sp = s._other(ctx, task, _SPEC, {"component": "c1"}, rng)
        assert d["component"] == "c2"
    assert pool.calls == 1
    other = _CountingPool(pool.docs)                     # a new pool is indexed anew
    s._other(_Ctx(other), task, _SPEC, {"component": "c1"}, rng)
    assert other.calls == 1


def test_wrong_citation_without_candidates_is_none():
    import random
    from czech_gen.evaluation.verbalized import CitationsFromVerbalized
    task, rng = {"id": "eval.citation_check"}, random.Random(0)
    assert CitationsFromVerbalized()._other(_Ctx(_CountingPool([])), task, _SPEC, {"component": "c1"}, rng) is None
    same = _CountingPool([{"component": "c1", "text": _PASSAGE}])      # only the record's own component
    assert CitationsFromVerbalized()._other(_Ctx(same), task, _SPEC, {"component": "c1"}, rng) is None


# ----------------------------------------------------------------------------- presentation regression

def test_claims_route_presentation_regression():
    """The claims route of gen.data_to_text (input_format fact_list, length short_paragraph, every
    style) stays presentable: the facts shown one per line, the target text as the answer, the
    stated style matching the record. Guards the route when gen.data_to_text gains other routes."""
    from pathlib import Path
    from czech_tasks import catalogue as catmod
    fix = Path(__file__).parent / "fixtures" / "present" / "records.jsonl"
    recs = [r for r in map(json.loads, fix.read_text(encoding="utf-8").splitlines())
            if r["task_id"] == "gen.data_to_text" and r["generation"]["generator"] == "facts_verbalizer"]
    assert recs
    p = Presenter(catmod.load())
    for r in recs:
        assert r["parameters"]["input_format"] == "fact_list" and r["parameters"]["length"] == "short_paragraph"
        for epoch in range(8):
            ex = p.example(r, seed=0, epoch=epoch)
            assert ex is not None, (r["record_id"], epoch)
            user, answer = ex["messages"][0]["content"], ex["messages"][-1]["content"]
            assert answer in (r["target"]["text"], json.dumps({"text": r["target"]["text"]}, ensure_ascii=False))
            facts = r["input"]["data"] if isinstance(r["input"]["data"], list) else r["input"]["data"].splitlines()
            for f in facts:
                assert str(f).lstrip("- ").strip() in user
            other = {"news": "encykloped", "encyclopedic": "zpráv"}.get(r["parameters"]["style"])
            if other:
                assert other not in user.lower()
            # the catalogue route's clauses do not apply: one sentence per fact, nothing missing
            assert "dvou až čtyřech" not in user and "dvě až čtyři" not in user and "pomlčk" not in user
