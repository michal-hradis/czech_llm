"""Complementary evidence selection (#35): ret.evidence_select from verified multi-hop records
(czech_gen/rag/complementary.py). Invented texts and mock teachers only."""

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.complementary import key_values
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

from test_rag_multihop import FILLER, LINKED, TASKS, PairMock, _doc
from test_teacher_gen import Mock, config

CAT = catmod.load()

DUPLICATE = ("Kronika města připomíná řadu významných rodáků. Architekt Josef Schulz se narodil roku 1840 v Praze, "
             "jak uvádí i pamětní deska na domě v Michalské ulici. Jeho stavby dodnes patří k chloubám "
             "novorenesanční architektury v celé zemi.")
DECOY = ("Kronika města připomíná řadu významných rodáků. Malíř Josef Schulz vystavoval roku 1902 v Brně, "
         "jak uvádí katalog výstavy v místním muzeu. Jeho obrazy dnes visí v několika soukromých sbírkách "
         "a galeriích v celé zemi.")


@pytest.fixture
def pool():
    docs = [_doc(200 + k, t, x) for k, (t, x) in enumerate(LINKED.items())]
    for k in range(12):
        text = " ".join(FILLER[(k * 5 + j) % len(FILLER)] for j in range(9))
        docs.append(_doc(300 + k, f"Článek {k}", text))
    docs.append(_doc(400, "Kronika města", DUPLICATE))
    docs.append(_doc(401, "Výstavy v Brně", DECOY))
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _tasks(share):
    return {"ret.query_generate": {**TASKS["ret.query_generate"], "reasonings": {"bridge": 1}},
            "sem.multi_passage_qa": {**TASKS["sem.multi_passage_qa"], "insufficient_share": 0.0,
                                     "parameters": {"n_passages": 3, "reasoning": "bridge"}},
            "ret.evidence_select": {"n": 6, "from_task": "sem.multi_passage_qa",
                                    "sampler": "evidence_select_from_multihop", "generator": "evidence_select_teacher",
                                    "redundant_share": share, "pair_words": [20, 120]}}


def _run(pool, tmp_path, share):
    run = Run(config(_tasks(share)), pool, CAT)
    out = tmp_path / f"r{share}"
    with run.open(out, "s") as st:
        for _ in range(3):
            run.sample(st)
            run.generate(st)
            run.teacher_run(st, out / "teacher", send=Mock(PairMock()))
        recs = list(st.records().values())
    return run, [r for r in recs if r["task_id"] == "ret.evidence_select"]


@pytest.mark.parametrize("share,construction", [(1.0, "redundant"), (0.0, "complementary")])
def test_evidence_select_chain(pool, tmp_path, share, construction):
    run, recs = _run(pool, tmp_path, share)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc, [r["validation"] for r in recs]
    presenter = Presenter(CAT)
    for r in acc:
        assert r["strata"]["construction"] == construction
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        labels = {i: v[0] for i, v in r["target"]["per_item"].items()}
        texts = r["input"]["passages"]
        if construction == "redundant":
            dup = r["strata"]["duplicate"]
            assert "Architekt Josef Schulz se narodil" in texts[dup["id"]] and "1840" in texts[dup["id"]]
            assert labels[dup["id"]] == labels[dup["replaces"]] == "zastupitelná"
            assert sorted(labels.values()).count("nezbytná") == 1
            assert set(r["generation"]["requests"]) == {"swap", "without_other"}
        else:
            assert sorted(i for i, v in labels.items() if v == "nezbytná") == sorted(r["strata"]["part_ids"])
            assert not r["generation"].get("requests")
        assert r["input"]["answer"] == "roku 1840"
        for e in range(3):
            assert presenter.example(r, epoch=e) is not None
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], k


def test_key_values():
    pair = {"target": {"reasoning": "bridge", "answer": "roku 1840", "items": ["Kdy se narodil architekt X?"],
                       "evidence": [{"passage": 1, "text": "navrhl architekt Josef Schulz"},
                                    {"passage": 2, "text": "se narodil roku 1840 v Praze"}]}}
    assert key_values(pair, 1) == ["1840"] and key_values(pair, 0) == []
    pair["target"].update(answer="v Praze", evidence=[{"passage": 2, "text": "se narodil v Praze"}])
    assert key_values(pair, 1) == ["Praze"]
    temporal = {"target": {"reasoning": "temporal", "answer": "72 let", "items": ["Kolik let ...?"],
                           "evidence": [{"passage": 1, "text": "pochází z roku 1305"},
                                        {"passage": 2, "text": "pochází z roku 1377"}]}}
    assert key_values(temporal, 0) == ["1305"] and key_values(temporal, 1) == ["1377"]
