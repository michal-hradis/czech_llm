"""A dataset version built on a base version (#127): the base documents carried over unchanged in
their splits, new documents linked to a base component in its split, a document that would join
a train and a test component left out, benchmark exclusions carried over (and loaded by
czech_gen), and versioned prepared sources."""

import gzip
import hashlib
import json

import pytest

from czech_corpus import build as build_mod
from czech_gen import exclusions as ex_mod
from czech_gen.exclusions import ExclusionError, Exclusions

from test_core import _write_source, make_doc, random_text

CFG = {"build": {"test_fraction": 0.3, "validation_fraction": 0.3}}


def _rows(d):
    return {r["id"]: r for s in build_mod.SPLITS for r in (json.loads(x) for x in gzip.open(d / f"{s}.jsonl.gz", "rt"))}


@pytest.fixture
def area(tmp_path, monkeypatch):
    src, out = tmp_path / "sources", tmp_path / "dataset"
    (src / "v9").mkdir(parents=True)
    monkeypatch.setattr(build_mod, "SOURCES_DIR", src)
    monkeypatch.setattr(build_mod, "DATASET_DIR", out)
    monkeypatch.setattr(build_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ex_mod, "REPO_ROOT", tmp_path)
    return tmp_path


def _base(area, n=60):
    docs = [make_doc(i, random_text(i), group=f"g{i}") for i in range(n)]
    _write_source(area / "sources", "wikipedia", docs)
    return _rows(build_mod.build("v1", None, CFG))


def _bench(area, base_rows, version="v1"):
    """A benchmark over the base: its test documents, and the component of one of them."""
    test = sorted(i for i, r in base_rows.items() if r["split"] == "test")
    build_sha = hashlib.sha256((area / "dataset" / version / "build.json").read_bytes()).hexdigest()
    b = area / "benchmark" / "bench-x"
    b.mkdir(parents=True)
    ex = {"benchmark_version": "bench-x", "dataset_version": version, "rule": "r", "splits": ["test"],
          "sources": ["wmt"], "components": [base_rows[test[0]]["component"]], "documents": test[:3],
          "non_test_documents": []}
    (b / "exclusions.json").write_text(json.dumps(ex))
    (b / "manifest.json").write_text(json.dumps({
        "benchmark_version": "bench-x", "dataset_version": version, "dataset_build_sha256": build_sha,
        "cases": [{"documents": test[:3]}], "counts": {"documents": 3, "components": 1}}))
    return test


def test_base_documents_keep_their_splits_and_new_ones_inherit(area):
    base = _base(area)
    test = [i for i, r in base.items() if r["split"] == "test"]
    train = [i for i, r in base.items() if r["split"] == "train"]
    assert test and train
    t, tr = base[test[0]], base[train[0]]
    new = [
        make_doc("same-group", random_text(901), group=t["group_id"]),                 # joins a test group
        make_doc("near", tr["text"] + " Krátký dodatek na konci.", group="other", origin="ocr"),
        # in a second test document's group and a near copy of a train document: it would join a
        # test and a train component, so it is left out (and only it)
        make_doc("bridge", base[train[1]]["text"] + " Jiný konec.", group=base[test[1]]["group_id"],
                 origin="ocr"),
    ] + [make_doc(f"n{k}", random_text(1000 + k), group=f"new{k}") for k in range(60)]
    _write_source(area / "sources" / "v9", "wikipedia", new)
    rows = _rows(build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                              "build": {**CFG["build"], "base_version": "v1"}}))
    for i, r in base.items():
        assert rows[i]["split"] == r["split"] and rows[i]["text"] == r["text"]
        assert rows[i]["base"] == {"version": "v1", "split": r["split"], "component": r["component"]}
    assert rows["wikipedia:same-group"]["split"] == "test"
    assert rows["wikipedia:near"]["split"] == tr["split"]
    assert "wikipedia:bridge" not in rows          # would join a train and a test component
    assert rows["wikipedia:same-group"]["split"] == "test"
    assert {rows[f"wikipedia:n{k}"]["split"] for k in range(60)} == {"train", "validation", "test"}
    info = json.loads((area / "dataset" / "v2" / "build.json").read_text())["base"]
    assert info["new_documents_removed_for_split_conflicts"] == 1
    assert info["checks"]["base_documents_in_place"] == len(base)


def test_only_the_bridging_document_is_left_out(area):
    """A work with new pages: one page also overlaps a document of another split. Only that page
    is left out; the other new pages of the work keep the work's split."""
    base = _base(area)
    t = next(r for r in base.values() if r["split"] == "test")
    tr = next(r for r in base.values() if r["split"] == "train")
    new = [make_doc(f"p{k}", random_text(700 + k), group=t["group_id"]) for k in range(5)]
    new.append(make_doc("p9", tr["text"] + " Jiný konec stránky.", group=t["group_id"], origin="ocr"))
    _write_source(area / "sources" / "v9", "wikipedia", new)
    rows = _rows(build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                              "build": {**CFG["build"], "base_version": "v1"}}))
    assert "wikipedia:p9" not in rows
    assert all(rows[f"wikipedia:p{k}"]["split"] == "test" for k in range(5))


def test_conflict_between_base_documents_fails():
    nodes = {"a": ["group:g"], "b": ["group:g"]}
    with pytest.raises(build_mod.SplitConflict):
        build_mod.assign_with_base([], nodes, [], {"a": "train", "b": "test"}, set(), print)


def test_new_duplicate_of_a_base_document_is_dropped_not_the_base(area):
    base = _base(area)
    i = sorted(base)[0]
    _write_source(area / "sources" / "v9", "ud", [make_doc("dup", base[i]["text"], source="ud", group="u")])
    rows = _rows(build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                              "build": {**CFG["build"], "base_version": "v1"}}))
    assert i in rows and "ud:dup" not in rows        # ud has the higher priority, the base copy stays


def test_versioned_sources_do_not_replace_the_base_inputs(area):
    _write_source(area / "sources", "wikipedia", [make_doc(1, random_text(1))])
    _write_source(area / "sources", "ud", [make_doc(2, random_text(2), source="ud")])
    _write_source(area / "sources" / "v9", "wikipedia", [make_doc(3, random_text(3))])
    files = build_mod.source_files({"sources_dir": "v9"}, None)
    assert [str(f.relative_to(area / "sources")) for f in files] == ["ud.jsonl.gz", "v9/wikipedia.jsonl.gz"]
    assert [f.name for f in build_mod.source_files({}, None)] == ["ud.jsonl.gz", "wikipedia.jsonl.gz"]


def test_prepare_writes_to_the_versioned_directory(monkeypatch, tmp_path):
    from czech_corpus import cli
    monkeypatch.setattr(cli, "SOURCES_DIR", tmp_path)
    assert cli.sources_dir({"sources_dir": "v0.3"}) == tmp_path / "v0.3"
    assert cli.sources_dir({}) == tmp_path


def test_benchmark_exclusions_are_carried_over_and_loaded(area):
    base = _base(area)
    test = _bench(area, base)
    t = base[test[0]]
    new = [make_doc("joined", random_text(950), group=t["group_id"])] + \
          [make_doc(f"n{k}", random_text(1100 + k), group=f"new{k}") for k in range(30)]
    _write_source(area / "sources" / "v9", "wikipedia", new)
    out = build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                       "build": {**CFG["build"], "base_version": "v1", "benchmarks": ["bench-x"]}})
    rows = _rows(out)
    checks = json.loads((out / "build.json").read_text())["base"]["checks"]["benchmarks"]["bench-x"]
    assert checks["documents_by_split"] == {"test": 3} and checks["new_documents_joined"] >= 1
    path = out / "exclusions" / "bench-x.json"
    ex = Exclusions.load(path)
    assert ex.dataset_version == "v2"
    assert ex.dataset_build_sha256 == hashlib.sha256((out / "build.json").read_bytes()).hexdigest()
    assert ex.reason(rows["wikipedia:joined"]) is not None             # test split and listed component
    assert ex.reason(rows[test[0]]) is not None
    # a carried document of an excluded base component is excluded even with a new component key
    doc = dict(rows[test[0]], split="train", component="elsewhere")
    assert ex.reason(doc) == "document"
    doc["id"] = "other"
    assert ex.reason(doc) == "base_component"
    free = next(r for r in rows.values() if r["split"] == "train" and r["component"] not in ex.components)
    assert ex.reason(free) is None
    # the pool accepts the carried exclusions only for the build they were computed for
    from czech_gen.pool import SourcePool
    pool = SourcePool.from_dataset("v2", ex, dataset_dir=area / "dataset")
    assert len(pool) > 0
    # fail closed: the original manifest changed, or the carried one excludes less
    data = json.loads(path.read_text())
    (area / "benchmark" / "bench-x" / "exclusions.json").write_text(
        (area / "benchmark" / "bench-x" / "exclusions.json").read_text() + " ")
    with pytest.raises(ExclusionError, match="changed"):
        Exclusions.load(path)
    data["projected_from"]["sha256"] = hashlib.sha256(
        (area / "benchmark" / "bench-x" / "exclusions.json").read_bytes()).hexdigest()
    data["documents"] = data["documents"][1:]
    path.write_text(json.dumps(data))
    with pytest.raises(ExclusionError, match="excludes less"):
        Exclusions.load(path)


def test_check_base_fails_closed(area):
    docs = [{"id": "a", "split": "train", "component": "c1"}, {"id": "b", "split": "test", "component": "c1"}]
    with pytest.raises(build_mod.SplitConflict, match="span splits"):
        build_mod.check_base(docs, {"a": "train", "b": "test"}, {}, [], print)
    with pytest.raises(build_mod.SplitConflict, match="missing"):
        build_mod.check_base(docs[:1], {"a": "train", "b": "test"}, {}, [], print)
    with pytest.raises(build_mod.SplitConflict, match="changed split"):
        build_mod.check_base([dict(docs[0], split="validation")], {"a": "train"}, {}, [], print)
