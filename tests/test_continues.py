"""Continuation runs (#8): `continues` adds data to earlier run directories (e.g. with another
teacher) without using a document twice for a task."""

import pytest

from czech_gen.run import Run
from czech_gen.schema import primary_source
from czech_gen.store import StoreError, read_instances
from test_gen_det import CAT, config, det_pool, task  # noqa: F401  (fixture)

TID = "corr.diacritics_restore"


def sample(pool, root, tasks, **cfg):
    run = Run({**config(tasks), **cfg}, pool, CAT)
    with run.open(root, "test") as st:
        rep = run.sample(st)
    return rep, read_instances(root)


def docs(insts):
    return {primary_source(i)["doc_id"] for i in insts}


def test_continuation_equals_a_larger_n_without_overlap(det_pool, tmp_path):  # noqa: F811
    _, first = sample(det_pool, tmp_path / "a", task(TID, 3))
    _, full = sample(det_pool, tmp_path / "full", task(TID, 6))
    rep, cont = sample(det_pool, tmp_path / "b", task(TID, 3), continues=["a"])
    assert len(first) == 3 and len(full) == 6 and len(cont) == 3
    ids = lambda xs: {i["instance_id"] for i in xs}                      # noqa: E731
    assert ids(first) | ids(cont) == ids(full) and not ids(first) & ids(cont)
    assert rep[TID]["used_in_continued_runs"] == 3


def test_another_sampling_order_never_reuses_a_document(det_pool, tmp_path):  # noqa: F811
    """With another seed (or a changed mixture) the continuation is no longer a prefix extension,
    but it still skips every document the continued run used for the task."""
    _, first = sample(det_pool, tmp_path / "a", task(TID, 4))
    _, cont = sample(det_pool, tmp_path / "b", task(TID, 4), continues=["a"], seed=5)
    assert cont and not docs(first) & docs(cont)


def test_continued_run_must_exist_and_is_in_the_fingerprint(det_pool, tmp_path):  # noqa: F811
    with pytest.raises(StoreError, match="not a run directory"):
        sample(det_pool, tmp_path / "b", task(TID, 2), continues=["missing"])
    plain = Run(config(task(TID, 2)), det_pool, CAT).fingerprint_parts()
    cont = Run({**config(task(TID, 2)), "continues": ["a"]}, det_pool, CAT).fingerprint_parts()
    assert "continues" not in plain and cont["continues"] == ["a"]


# ----------------------------------------------------------------------------- several passages (#9)

def spans(insts):
    out = {}
    for i in insts:
        p = primary_source(i)
        out.setdefault(p["doc_id"], []).append((p["start"], p["end"]))
    return out


def disjoint(by_doc):
    return all(a1 <= b0 or b1 <= a0 for ss in by_doc.values()
               for k, (a0, a1) in enumerate(sorted(ss)) for (b0, b1) in sorted(ss)[k + 1:])


def test_several_passages_per_document_are_disjoint_and_extend_a_prefix(det_pool, tmp_path):  # noqa: F811
    _, one = sample(det_pool, tmp_path / "one", task(TID, 1000))
    rep, many = sample(det_pool, tmp_path / "many", task(TID, 1000, passages_per_document=4))
    assert len(many) > len(one)                       # the pool gives more than one passage per document
    by_doc = spans(many)
    assert max(len(v) for v in by_doc.values()) > 1 and disjoint(by_doc)
    assert len({i["instance_id"] for i in many}) == len(many)
    assert rep[TID]["overlapping_spans"] >= 0
    # pass 0 is the one-passage sample; a smaller n is a prefix of a larger one
    ids = lambda xs: {i["instance_id"] for i in xs}                      # noqa: E731
    assert ids(one) <= ids(many)
    _, few = sample(det_pool, tmp_path / "few", task(TID, len(many) - 2, passages_per_document=4))
    assert ids(few) <= ids(many) and len(few) == len(many) - 2


def test_continuation_with_several_passages_avoids_spans_not_documents(det_pool, tmp_path):  # noqa: F811
    _, first = sample(det_pool, tmp_path / "a", task(TID, 6))
    rep, cont = sample(det_pool, tmp_path / "b", task(TID, 1000, passages_per_document=4), continues=["a"])
    assert "used_in_continued_runs" not in rep[TID]
    assert docs(first) & docs(cont)                   # documents are reused ...
    both = spans(first)
    for d, ss in spans(cont).items():
        both.setdefault(d, []).extend(ss)
    assert disjoint(both)                             # ... but no span overlaps the continued run's
    assert not {i["instance_id"] for i in first} & {i["instance_id"] for i in cont}


def test_wikipedia_body_rule_keeps_a_prefix_and_is_in_the_fingerprint():
    from czech_gen.exclusions import Exclusions
    from czech_gen.pool import SourcePool
    body = "Úvodní odstavec článku o něčem.\n\nHistorie\nDalší text článku.\n\n"
    doc = {"id": "wp1", "source": "wikipedia", "split": "train", "component": "c1", "text_origin": "born_digital",
           "text": body + "Odkazy\n\nReference\n\nExterní odkazy \nKategorie", "text_sha1": "abc"}
    other = {**doc, "id": "ws1", "source": "wikisource", "component": "c2"}
    pool = SourcePool([doc, other], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    cfg = {**config(task(TID, 1)), "source_rules": ["wikipedia_body"]}
    fp = Run(cfg, pool, CAT).fingerprint_parts()
    assert fp["source_rules"] == ["wikipedia_body"]
    got = pool.get("wp1")
    assert got["text"] == body.rstrip() and doc["text"].startswith(got["text"])
    assert got["text_sha1"] == "abc" and doc["text"].endswith("Kategorie")       # a copy; sha of the full text
    assert pool.get("ws1")["text"] == other["text"]
    assert "source_rules" not in Run(config(task(TID, 1)), det_pool_free(), CAT).fingerprint_parts()
    with pytest.raises(ValueError, match="unknown source rules"):
        SourcePool([], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"])).apply_source_rules(["x"])


def det_pool_free():
    from czech_gen.exclusions import Exclusions
    from czech_gen.pool import SourcePool
    return SourcePool([], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_scaled_batches_extend_the_same_run(det_pool, tmp_path):  # noqa: F811
    from czech_gen.run import scale_n
    cfg = config(task(TID, 8))
    assert scale_n({"tasks": {"t": {"n": 0}}}, 0.1)["tasks"]["t"]["n"] == 0   # an excluded task stays excluded
    small = scale_n(cfg, 0.25)
    assert small["tasks"][TID]["n"] == 2 and cfg["tasks"][TID]["n"] == 8
    with pytest.raises(ValueError):
        scale_n(cfg, 1.5)
    for c in (small, cfg):                                # a batch, then the full config: one run
        run = Run(c, det_pool, CAT)
        with run.open(tmp_path / "r", "test") as st:
            run.sample(st)
    _, full = sample(det_pool, tmp_path / "full", task(TID, 8))
    assert {i["instance_id"] for i in read_instances(tmp_path / "r")} == {i["instance_id"] for i in full}


def test_from_runs_expands_environment_variables(monkeypatch, tmp_path):
    from czech_gen.evaluation.responses import run_path
    monkeypatch.setenv("CZECH_CORPUS_DATA", str(tmp_path))
    with pytest.raises(ValueError, match="no records"):           # a typo would give no upstream records
        run_path("$CZECH_CORPUS_DATA/generation/r")
    (tmp_path / "generation" / "r").mkdir(parents=True)
    (tmp_path / "generation" / "r" / "records.jsonl").write_text("")
    assert run_path("$CZECH_CORPUS_DATA/generation/r") == tmp_path / "generation" / "r"
    monkeypatch.delenv("CZECH_CORPUS_DATA")
    with pytest.raises(ValueError, match="unset"):
        run_path("$CZECH_CORPUS_DATA/generation/r")


def test_a_later_dataset_version_continues_runs_on_its_base(det_pool, tmp_path):  # noqa: F811
    """The base version's documents are in the later version unchanged, so its runs' spans are
    skipped; a run on any other build, or with other original exclusions, is still refused."""
    import copy
    import dataclasses
    _, first = sample(det_pool, tmp_path / "a", task(TID, 3))
    ex = det_pool.exclusions
    later = copy.copy(det_pool)
    later.dataset_version, later.dataset_build_sha256 = "vlater", "f" * 64
    later.exclusions = dataclasses.replace(ex, sha256="e" * 64, base_sha256=ex.sha256)
    with pytest.raises(StoreError, match="another dataset_version"):
        sample(later, tmp_path / "x", task(TID, 3), continues=["a"])
    later.base = {"version": det_pool.dataset_version, "build_sha256": det_pool.dataset_build_sha256}
    rep, cont = sample(later, tmp_path / "b", task(TID, 3), continues=["a"])
    assert len(cont) == 3 and rep[TID]["used_in_continued_runs"] == 3 and not docs(first) & docs(cont)
    later.base = {"version": det_pool.dataset_version, "build_sha256": "0" * 64}
    with pytest.raises(StoreError, match="another"):
        sample(later, tmp_path / "y", task(TID, 3), continues=["a"])
    later.base = {"version": det_pool.dataset_version, "build_sha256": det_pool.dataset_build_sha256}
    later.exclusions = dataclasses.replace(later.exclusions, base_sha256="1" * 64)
    with pytest.raises(StoreError, match="another"):
        sample(later, tmp_path / "z", task(TID, 3), continues=["a"])
