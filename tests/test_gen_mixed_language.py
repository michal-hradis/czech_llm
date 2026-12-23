"""Mixed-language identification by synthetic insertion (#14): ext.language_spans derived from
accepted tr.translate records (mock teacher)."""

from __future__ import annotations

import json

import pytest

from czech_gen.det import mixed_language as M
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from czech_infer.config import load_config as load_endpoint
from czech_infer.store import request_sha256

import gen_corpus
from test_gen_det import CAT, accepted
from test_teacher_gen import MOCK_EP

TRANSLATIONS = {
    "English": "The council of the town met on Monday and the mayor was there. It was a long meeting for all "
               "the people of the town. In the evening the members went home.",
    "German": "Der Rat der Stadt hat sich am Montag getroffen und der Bürgermeister war auch da. Es war eine "
              "lange Sitzung für die Leute aus der Stadt. Am Abend sind die Mitglieder nach Hause gegangen.",
    "Slovak": "Rada mesta sa stretla v pondelok a starosta bol tiež pri tom. Bolo to dlhé stretnutie pre ľudí "
              "z mesta, ktoré trvalo až do večera. Večer sa členovia vrátili domov.",
}


def translate_mock(profile, reqs):
    fp = load_endpoint(MOCK_EP).fingerprint()
    out = {}
    for r in reqs:
        c = r["messages"][1]["content"]
        lang = next(k for k in TRANSLATIONS if f"into {k}" in c)
        out[r["id"]] = {"id": r["id"], "status": "ok", "output": TRANSLATIONS[lang], "finish_reason": "stop",
                        "model": "mock-teacher", "config_fingerprint": fp, "request_sha256": request_sha256(r),
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    return out


@pytest.fixture
def prose_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def tasks(n_runs=None) -> dict:
    return {"tr.translate": {"n": 9, "sampler": "generic_text", "generator": "translate", "length_words": [30, 200],
                             "parameters": {"direction": {"choice": {"cs-en": 1, "cs-de": 1, "cs-sk": 1}}}},
            "ext.language_spans": {"n": 9, "from_task": "tr.translate", "sampler": "mixed_language_from_translations",
                                   "generator": "language_spans", "length_words": [25, 300],
                                   "parameters": {"n_runs": n_runs or {"choice": {0: 1, 1: 2, 2: 2}}}}}


def run_two_pass(pool, path, t):
    cfg = {"name": "mixed", "mode": "smoke", "dataset_version": "vtest", "seed": 0, "tasks": t,
           "teachers": {"mock": {"endpoint": MOCK_EP}}, "teacher": {"profile": "mock"}}
    run = Run(cfg, pool, CAT)
    with run.open(path, "s") as st:
        run.sample(st)
        run.teacher_run(st, path / "teacher", send=translate_mock)
        rep = run.sample(st)
        run.generate(st)
        recs = dict(st.records())
    return run, rep, recs


def test_reads_as():
    assert M.reads_as(TRANSLATIONS["English"], "en") and M.reads_as(TRANSLATIONS["German"], "de")
    assert M.reads_as(TRANSLATIONS["Slovak"], "sk")
    assert not M.reads_as("Rada města se sešla v pondělí a starosta byl také při tom.", "sk")


def test_inserted_spans_are_the_runs():
    inst = {"derived": [{"field": "text", "kind": "transform", "transform": "replace_spans",
                         "params": {"edits": [[0, 0, "Hello there. ", "angličtina"], [10, 10, " Guten Tag.", "němčina"]]}}]}
    base = "Ahoj tady."
    from czech_gen.transforms import apply
    text = apply("replace_spans", base, inst["derived"][0]["params"])
    spans = M.inserted_spans(inst)
    assert [text[s["start"]:s["end"]] for s in spans] == ["Hello there.", "Guten Tag."]


def test_from_task_is_required(prose_pool):
    t = tasks()
    t["ext.language_spans"].pop("from_task")
    with pytest.raises((SpecError, ValueError)):
        Run({"name": "x", "mode": "smoke", "dataset_version": "vtest", "seed": 0, "tasks": t,
             "teachers": {"mock": {"endpoint": MOCK_EP}}, "teacher": {"profile": "mock"}}, prose_pool, CAT)


def test_language_spans_records(prose_pool, tmp_path):
    run, rep, recs = run_two_pass(prose_pool, tmp_path / "r", tasks())
    acc = accepted(recs, "ext.language_spans")
    assert len(acc) >= 4, rep["ext.language_spans"]
    assert all(r["validation"]["status"] == "accepted" for r in recs.values() if r["task_id"] == "ext.language_spans")
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    langs, counts = set(), set()
    for r in acc:
        assert check_record(r, prose_pool, CAT, run.generators["ext.language_spans"], run.expected_provenance()) == []
        p, spans, text = r["parameters"], r["target"]["spans"], r["input"]["text"]
        langs.add(p["language"])
        counts.add(len(spans))
        assert len(spans) == p["n_runs"]
        for s in spans:
            assert s["label"] == M.LANGS[p["language"]]
            assert text[s["start"]:s["end"]] in TRANSLATIONS[{"en": "English", "de": "German", "sk": "Slovak"}[p["language"]]]
        main, ctx = r["sources"][0], r["sources"][1]
        assert main["role"] == "main" and ctx["role"] == "reference" and main["doc_id"] != ctx["doc_id"]
        assert r["generation"]["upstream"]["task_id"] == "tr.translate"
        assert any(why is None for why in applicable_renderings(r, CAT).values())
        ex = pres.example(r, seed=0, epoch=0)
        user = ex["messages"][0]["content"]
        assert "angličtina" in user and "němčina" in user and "slovenština" in user   # the label set, not the answer
    assert 0 in counts and len(langs) >= 2
    # a relabelled span is caught
    r = next(r for r in acc if r["target"]["spans"])
    bad = json.loads(json.dumps(r["target"]))
    bad["spans"][0]["label"] = "němčina" if bad["spans"][0]["label"] != "němčina" else "angličtina"
    assert run.generators["ext.language_spans"].validate(r, bad)
