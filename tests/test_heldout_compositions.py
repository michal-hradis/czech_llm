"""Held-out compositions (#107): comp.ocr_extract_normalize as an evaluation route, and the
fail-closed guards that keep every held-out composition out of training data (run, export,
presentation, czech_train). Synthetic corpus and mock teachers only."""

import json
import random

import pytest

import gen_corpus
from czech_bench import corrupt
from czech_gen import heldout
from czech_gen.exclusions import Exclusions
from czech_gen.heldout_tasks import ocr_records, project, project_all
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.present.export import accepted, epoch_examples, export
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_train.data import _read_rows

from test_teacher_gen import CAT, NER, Mock, _text_of, config, ner_answer

OCR = {
    "ext.ner": {**NER["ext.ner"], "n": 12},
    "comp.ocr_extract_normalize": {"n": 12, "from_task": "ext.ner", "sampler": "ocr_entities_from_ner",
                                   "generator": "ocr_entities_projection", "clean_name_share": 0.3,
                                   "noise_levels": {"light": 1, "medium": 3}},
}


def eval_config(tasks: dict, **over) -> dict:
    return config(tasks, purpose="heldout_evaluation", splits=["validation"], **over)


@pytest.fixture
def val_pool(tmp_path):
    """The synthetic corpus with its historical train documents moved to the validation split."""
    excl = gen_corpus.write_dataset(tmp_path / "data")
    docs = []
    for d in gen_corpus.documents():
        if d["split"] == "train" and d["source"] == "wikisource" and d["component"].startswith("doc:"):
            d = {**d, "split": "validation"}
        docs.append(d)
    return SourcePool(docs, Exclusions.load(excl), splits=("validation",))


def _run(pool, tmp_path, tasks=OCR, rounds=2):
    run = Run(eval_config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(lambda r, a: ner_answer(_text_of(r)))
    with run.open(out, "s") as st:
        for _ in range(rounds):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=mock)
            run.generate(st)
        recs = list(st.records().values())
    return run, out, recs


# ----------------------------------------------------------------------------- projection

def test_projection_widens_changed_words_and_skips_ambiguous_ones():
    clean = "Předsedal Jan Novák a pan Dvořák."
    a = clean.index("Jan Novák")
    b = a + len("Jan Novák")
    assert project(clean, clean.replace("Novák", "Nowák"), a, b) == (a, b)
    noisy = clean.replace("Jan", "JJan")                       # a doubled first letter stays in the span
    s, e = project(clean, noisy, a, b)
    assert noisy[s:e] == "JJan Novák"
    noisy = clean.replace("Novák a", "Novák, a")              # spurious punctuation after the name: left out
    s, e = project(clean, noisy, a, b)
    assert noisy[s:e] == "Jan Novák"
    d = clean.index("Dvořák")
    noisy = clean.replace("pan Dvořák", "panDvořák")          # merged with the previous word: ambiguous
    assert project(clean, noisy, d, d + len("Dvořák")) is None


def test_projection_of_real_noise_maps_back_to_the_clean_span():
    clean = "Dne 12. března sešel se v Hradci Králové sjezd učitelů, jemuž předsedal Jan Novotný (Praha)."
    spans = [{"start": clean.index(t), "end": clean.index(t) + len(t), "label": lab}
             for t, lab in (("12. března", "datum"), ("Hradci Králové", "místo"), ("Jan Novotný", "osoba"),
                            ("Praha", "místo"))]
    accepted_n = 0
    for seed in range(200):
        noisy = corrupt.ocr_noise(clean, 0.08, random.Random(seed))
        proj = project_all(clean, noisy, spans)
        if proj is None:
            continue
        accepted_n += 1
        t = ocr_records(clean, noisy, proj)
        assert [r["opraveno"] for r in t["records"]] == ["12. března", "Hradci Králové", "Jan Novotný", "Praha"]
        for r, s in zip(t["records"], t["spans"]):
            assert noisy[s["start"]:s["end"]] == r["text"] and r["text"] == r["text"].strip()
    assert accepted_n > 100


# ----------------------------------------------------------------------------- guards

def test_training_runs_refuse_heldout_compositions(val_pool, tmp_path):
    with pytest.raises(ValueError, match="held-out compositions"):
        Run(config(OCR, splits=["validation"]), val_pool, CAT)
    excl = gen_corpus.write_dataset(tmp_path / "d2")
    train_pool = SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "d2" / "dataset")
    with pytest.raises(ValueError, match="validation"):
        Run(config(OCR, purpose="heldout_evaluation"), train_pool, CAT)
    with pytest.raises(ValueError, match="purpose"):
        Run(config(NER, purpose="evaluation"), train_pool, CAT)
    # a training run without a held-out composition is unchanged: no purpose in its fingerprint
    assert "purpose" not in Run(config(NER), train_pool, CAT).fingerprint_parts()
    assert heldout.compositions(CAT) == {"comp.ocr_extract_normalize", "comp.translate_extracted"}


def test_ocr_extract_normalize_records(val_pool, tmp_path):
    run, out, recs = _run(val_pool, tmp_path)
    oc = [r for r in recs if r["task_id"] == "comp.ocr_extract_normalize"]
    assert oc and {r["validation"]["status"] for r in oc} == {"accepted"}, [r["validation"] for r in oc]
    kinds = {r["strata"]["construction"] for r in oc}
    assert "corrupted" in kinds and kinds <= {"corrupted", "clean_names", "no_entity"}
    ner = {r["record_id"]: r for r in recs if r["task_id"] == "ext.ner"}
    for r in oc:
        assert check_record(r, val_pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert r["provenance"]["purpose"] == "heldout_evaluation"
        assert r["generation"]["label_quality"] == "silver"
        up = ner[r["strata"]["from_record"]]
        assert r["generation"]["upstream"]["record_id"] == up["record_id"]
        clean = up["input"]["text"]
        assert r["input"]["text"] != clean
        # opraveno is the clean span of an ext.ner entity of the same type
        ents = {(clean[s["start"]:s["end"]], s["label"]) for s in up["target"]["spans"]}
        for x, s in zip(r["target"]["records"], r["target"]["spans"]):
            assert (x["opraveno"], x["typ"]) in ents
            assert r["input"]["text"][s["start"]:s["end"]] == x["text"]
        changed = [x for x in r["target"]["records"] if x["text"] != x["opraveno"]]
        assert bool(changed) == (r["strata"]["construction"] == "corrupted")


def test_heldout_records_never_reach_training(val_pool, tmp_path):
    """Export (even with allow_smoke), the rendering API, the presenter and czech_train refuse a
    held-out composition; the upstream records of a held-out evaluation run are refused too."""
    run, out, recs = _run(val_pool, tmp_path)
    oc = [r for r in recs if r["task_id"] == "comp.ocr_extract_normalize" and r["validation"]["status"] == "accepted"]
    assert oc
    res = export([out], tmp_path / "exp", allow_smoke=True)
    assert res["records"] == res["examples"] == 0
    assert res["not_exported"]["held-out composition comp.ocr_extract_normalize"] == len(oc)
    assert res["not_exported"]["heldout_evaluation run"] == sum(
        1 for r in recs if r["task_id"] == "ext.ner" and r["validation"]["status"] == "accepted")
    assert accepted([out]) == []
    presenter = Presenter()
    assert list(epoch_examples(presenter, oc)) == []
    assert not any(presenter.supported(r) for r in oc)
    # a held-out record copied into a training run's records (by hand) is still refused
    forged = {**oc[0], "provenance": {k: v for k, v in oc[0]["provenance"].items() if k != "purpose"}}
    assert heldout.training_problem(forged) == "held-out composition comp.ocr_extract_normalize"
    # czech_train refuses an export row of a held-out composition
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                                "meta": {"task_id": "comp.translate_extracted"}}) + "\n")
    with pytest.raises(ValueError, match="held-out composition"):
        list(_read_rows([rows], 0, 0.0, 0))


def test_presenter_refuses_heldout_runs_as_records_and_demonstrations(val_pool, tmp_path):
    """The public presentation API: a record of a held-out evaluation run (here an upstream ext.ner
    record) is neither presented nor used as a demonstration for a normal training record."""
    _, _, recs = _run(val_pool, tmp_path)
    held = [r for r in recs if r["task_id"] == "ext.ner" and r["validation"]["status"] == "accepted"]
    assert held and all(r["provenance"]["purpose"] == "heldout_evaluation" for r in held)
    presenter = Presenter(config={"demo_share": 1.0})
    assert not any(presenter.supported(r) for r in held)
    assert list(epoch_examples(presenter, held)) == []

    def training(r):                       # the same record as if a training run had made it
        return {**r, "provenance": {k: v for k, v in r["provenance"].items() if k != "purpose"}}

    primary = training(held[0])
    assert presenter.supported(primary)

    # the demonstration index (NER instructions here name the input, so the full example path
    # would add no demonstration either way): held-out upstream records never enter it, the same
    # records as training records do (control)
    assert {d["record_id"] for d in presenter._demo_bucket([primary] + held[1:], primary)} == {primary["record_id"]}
    as_training = [primary] + [training(r) for r in held[1:]]
    assert len(presenter._demo_bucket(as_training, primary)) == len(held)
    for seed in range(20):
        ex = presenter.example(primary, seed=seed, demos=[primary] + held[1:])
        assert ex is not None and ex["meta"].get("demonstration") in (None, primary["record_id"])
