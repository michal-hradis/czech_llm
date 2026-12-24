"""A dataset version built on a base version (#127): the base documents carried over unchanged in
their splits, new documents linked to a base component in its split, a document that would join
a train and a test component left out, benchmark exclusions carried over (and loaded by
czech_gen), versioned prepared sources, and several semANT excerpts per document."""

import gzip
import hashlib
import json

import pytest

from czech_corpus import build as build_mod
from czech_corpus.sources import semant
from czech_gen import exclusions as ex_mod
from czech_gen.exclusions import ExclusionError, Exclusions

from test_core import _semant_fixture, _write_source, make_doc, random_text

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


# ------------------------------------------------------- review of #128: components and exclusions


def test_new_document_linked_through_a_dropped_base_duplicate(area):
    """The base dropped D as a duplicate of K (another group). A new page of D's group belongs to
    K's component and split, although D itself is not in the base."""
    base_docs = [make_doc(i, random_text(i), group=f"g{i}") for i in range(60)]
    base_docs.append(make_doc("D", base_docs[0].text, group="gD"))           # exact copy of 0
    _write_source(area / "sources", "wikipedia", base_docs)
    base = _rows(build_mod.build("v1", None, CFG))
    assert "wikipedia:D" not in base
    k = base["wikipedia:0"]
    new = [make_doc(f"D{j}", random_text(800 + j), group="gD") for j in range(8)]
    _write_source(area / "sources" / "v9", "wikipedia", new)
    rows = _rows(build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                              "build": {**CFG["build"], "base_version": "v1"}}))
    for j in range(8):
        assert rows[f"wikipedia:D{j}"]["split"] == k["split"]
        assert rows[f"wikipedia:D{j}"]["component"] == rows["wikipedia:0"]["component"]
    info = json.loads((area / "dataset" / "v2" / "build.json").read_text())["base"]
    assert info["dropped_duplicates_linked"] == 1


def test_dropped_base_duplicate_missing_from_the_inputs_fails(area):
    base_docs = [make_doc(i, random_text(i), group=f"g{i}") for i in range(20)]
    base_docs.append(make_doc("D", base_docs[0].text, group="gD"))
    _write_source(area / "sources", "wikipedia", base_docs)
    build_mod.build("v1", None, CFG)
    _write_source(area / "sources", "wikipedia", base_docs[:-1])             # the input changed
    with pytest.raises(build_mod.SplitConflict, match="not in its inputs"):
        build_mod.build("v2", None, {**CFG, "build": {**CFG["build"], "base_version": "v1"}})


def _fake_base(area, docs, version="v1"):
    """A base version written directly: ``docs`` are (id, split, component, group, text)."""
    ds = area / "dataset" / version
    (ds / "splits").mkdir(parents=True)
    rows = []
    for i, split, comp, group, text in docs:
        r = make_doc(i, text, group=group).to_json()
        r.update(split=split, component=comp, dedup={"near_duplicates": [], "overlaps": []})
        rows.append(r)
    for split in build_mod.SPLITS:
        with gzip.open(ds / f"{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (ds / "splits" / "dropped_duplicates.tsv").write_text("")
    (ds / "build.json").write_text(json.dumps({"version": version, "source_manifests": {}}))
    return {r["id"]: r for r in rows}


def test_base_component_stays_whole_without_its_edge(area):
    """A and B formed one base component through an edge the new build no longer sees (here: none
    of their texts or groups link them). They stay one component, so a new page of B's group is
    in A's component, and a benchmark excluding A's component excludes it."""
    _fake_base(area, [("A", "test", "comp-AB", "gA", random_text(1)),
                      ("B", "test", "comp-AB", "gB", random_text(2))] +
               [(f"t{k}", "train", f"c{k}", f"gt{k}", random_text(100 + k)) for k in range(10)])
    _write_source(area / "sources" / "v9", "wikipedia", [make_doc("N", random_text(3), group="gB")])
    rows = _rows(build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                              "build": {**CFG["build"], "base_version": "v1"}}))
    a, b, n = rows["wikipedia:A"], rows["wikipedia:B"], rows["wikipedia:N"]
    assert a["component"] == b["component"] == n["component"] and n["split"] == "test"


def test_projected_exclusions_must_be_complete_for_the_build(area):
    from czech_gen.pool import SourcePool
    base = _base(area)
    test = _bench(area, base)
    t = base[test[0]]
    _write_source(area / "sources" / "v9", "wikipedia",
                  [make_doc("joined", random_text(950), group=t["group_id"])] +
                  [make_doc(f"n{k}", random_text(1100 + k), group=f"new{k}") for k in range(30)])
    out = build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                       "build": {**CFG["build"], "base_version": "v1", "benchmarks": ["bench-x"]}})
    path = out / "exclusions" / "bench-x.json"
    assert len(SourcePool.from_dataset("v2", Exclusions.load(path), dataset_dir=area / "dataset")) > 0
    data = json.loads(path.read_text())
    data["components"] = [c for c in data["components"] if c != _rows(out)["wikipedia:joined"]["component"]]
    path.write_text(json.dumps(data))
    with pytest.raises(ExclusionError, match="miss 1 components"):
        SourcePool.from_dataset("v2", Exclusions.load(path), dataset_dir=area / "dataset")


def test_non_test_benchmark_documents_and_their_components_stay_out_of_the_pool(area):
    """A benchmark document labelled train (WMT in bench-0.2) keeps its split, but it, and a new
    document joined to its component, are never in the generation pool."""
    from czech_gen.pool import SourcePool
    base = _base(area)
    test = _bench(area, base)
    tr = next(i for i, r in base.items() if r["split"] == "train")
    ex_path = area / "benchmark" / "bench-x" / "exclusions.json"
    ex = json.loads(ex_path.read_text())
    ex["non_test_documents"] = [tr]
    ex_path.write_text(json.dumps(ex))
    _write_source(area / "sources" / "v9", "wikipedia",
                  [make_doc("mate", random_text(960), group=base[tr]["group_id"])] +
                  [make_doc(f"n{k}", random_text(1200 + k), group=f"new{k}") for k in range(20)])
    out = build_mod.build("v2", None, {**CFG, "sources_dir": "v9",
                                       "build": {**CFG["build"], "base_version": "v1", "benchmarks": ["bench-x"]}})
    rows = _rows(out)
    assert rows[tr]["split"] == "train" and rows["wikipedia:mate"]["split"] == "train"
    pool = SourcePool.from_dataset("v2", Exclusions.load(out / "exclusions" / "bench-x.json"),
                                   dataset_dir=area / "dataset")
    assert tr not in pool and "wikipedia:mate" not in pool
    assert all(f"wikipedia:n{k}" in pool for k in range(20) if rows[f"wikipedia:n{k}"]["split"] == "train")


def test_v02_exclusions_are_refused_for_a_later_version(area):
    from czech_gen.pool import SourcePool
    base = _base(area)
    _bench(area, base)
    _write_source(area / "sources" / "v9", "wikipedia", [make_doc("x", random_text(5))])
    build_mod.build("v2", None, {**CFG, "sources_dir": "v9", "build": {**CFG["build"], "base_version": "v1"}})
    with pytest.raises(ExclusionError, match="not v2"):
        SourcePool.from_dataset("v2", Exclusions.load(area / "benchmark" / "bench-x" / "exclusions.json"),
                                dataset_dir=area / "dataset")


def test_frozen_versions_are_never_rebuilt(area):
    _base(area)
    with pytest.raises(SystemExit, match="frozen"):
        build_mod.build("v1", None, {**CFG, "build": {**CFG["build"], "base_version": "v1"}})
    with pytest.raises(SystemExit, match="frozen"):
        build_mod.build("v0.2", None, CFG)


# ------------------------------------------------------------------------------ semANT


def _chunks(n, lang="ces"):
    return [(f"Řádek {i} české stránky, který je dost dlouhý na to, aby se počítal. " * 3, lang) for i in range(n)]


def _two_samples(tmp_path):
    _semant_fixture(tmp_path, [
        ("a1", {"stratum_class": "periodical", "title": "Národní listy", "title_group": "nl",
                "record_type": "periodicalitem", "start_date": "1888-05-01"}, _chunks(70)),
        ("a2", {"stratum_class": "periodical", "title": "Národní listy", "title_group": "nl",
                "record_type": "periodicalitem", "start_date": "1889-05-01"}, _chunks(70)),
        ("b1", {"stratum_class": "book", "title": "Kniha", "title_group": "kniha", "start_date": "1900"},
         _chunks(30)),
    ])
    (tmp_path / "s").rename(tmp_path / "s2")
    (tmp_path / "s.metadata.jsonl").rename(tmp_path / "s2.metadata.jsonl")
    (tmp_path / "x").mkdir()
    _semant_fixture(tmp_path / "x", [("c1", {"stratum_class": "book", "title": "Jiná", "title_group": "jina",
                                             "start_date": "1920"}, _chunks(50))])
    (tmp_path / "x" / "s").rename(tmp_path / "s3")
    (tmp_path / "x" / "s.metadata.jsonl").rename(tmp_path / "s3.metadata.jsonl")


def test_semant_first_excerpt_is_the_single_excerpt_and_more_do_not_overlap(tmp_path):
    _two_samples(tmp_path)
    one = {d.source_id: d.to_json() for d in semant.iter_documents(
        {"input_dir": str(tmp_path), "sample": "s2", "excerpt_chunks": 12})}
    many = [d for d in semant.iter_documents({"input_dir": str(tmp_path), "samples": ["s2", "s3"],
                                              "excerpt_chunks": 12, "max_excerpts_per_document": 4})]
    by_doc = {}
    for d in many:
        by_doc.setdefault(d.provenance["kramerius_uuid"], []).append(d)
    assert set(by_doc) == {"uuid:a1", "uuid:a2", "uuid:b1", "uuid:c1"}
    for u, ds in by_doc.items():
        assert len({d.group_id for d in ds}) == 1
        spans = sorted(tuple(d.provenance["chunk_orders"]) for d in ds)
        assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))            # no overlap
        assert all(e - s == 11 for s, e in spans)
    assert len(by_doc["uuid:a1"]) == 4 and len(by_doc["uuid:b1"]) == 2       # 30 chunks: two windows
    first = [d for d in many if d.meta["excerpt_index"] == 0 and d.meta["sample"] == "s2"]
    assert {d.source_id: d.text for d in first} == {k: v["text"] for k, v in one.items()}


def test_semant_caps(tmp_path):
    _two_samples(tmp_path)
    cfg = {"input_dir": str(tmp_path), "samples": ["s2", "s3"], "excerpt_chunks": 12,
           "max_excerpts_per_document": 5, "max_excerpts_per_title_group": 3}
    docs = list(semant.iter_documents(cfg))
    nl = [d for d in docs if d.collection == "nl"]
    assert len(nl) == 3                                     # a1 and a2 share the title group
    # the first sample's first excerpts are kept even beyond the caps (the base version has them)
    tiny = list(semant.iter_documents({**cfg, "max_chars_total": 1}))
    assert {(d.meta["sample"], d.meta["excerpt_index"]) for d in tiny} == {("s2", 0)}
    assert len(tiny) == 3


def test_semant_title_group_cap_spans_both_samples(tmp_path):
    """A periodical title in both samples is capped once, across them; the first sample's
    first excerpts are kept even past the cap, and reported."""
    _two_samples(tmp_path)
    meta = tmp_path / "s3.metadata.jsonl"
    rows = [json.loads(x) for x in meta.read_text().splitlines()]
    rows[0]["title_group"] = "nl"                                   # c1 shares the title of a1, a2
    meta.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    cfg = {"input_dir": str(tmp_path), "samples": ["s2", "s3"], "excerpt_chunks": 12,
           "max_excerpts_per_document": 5, "max_excerpts_per_title_group": 3}
    nl = [d for d in semant.iter_documents(cfg) if d.collection == "nl"]
    assert len(nl) == 3
    # round 0: a1, a2 (s2, kept) and c1 (s3); the cap of 3 then stops further rounds
    assert sorted((d.meta["sample"], d.meta["excerpt_index"]) for d in nl) == [("s2", 0), ("s2", 0), ("s3", 0)]
    assert semant.STATS["largest_title_groups"]["nl"] == 3
    tight = list(semant.iter_documents({**cfg, "max_excerpts_per_title_group": 1}))
    assert {d.provenance["kramerius_uuid"] for d in tight if d.collection == "nl"} == {"uuid:a1", "uuid:a2"}
    assert semant.STATS["title_groups_over_cap_by_base_excerpts"] == {"nl": 2}


def test_versioned_sources_must_be_prepared(area):
    _write_source(area / "sources", "wikipedia", [make_doc(1, random_text(1))])
    _write_source(area / "sources", "ud", [make_doc(2, random_text(2), source="ud")])
    cfg = {"sources_dir": "v9", "build": {"versioned_sources": ["wikipedia"]}}
    with pytest.raises(SystemExit, match="wikipedia"):
        build_mod.source_files(cfg, None)
    _write_source(area / "sources" / "v9", "wikipedia", [make_doc(3, random_text(3))])
    files = build_mod.source_files(cfg, None)
    assert [str(f.relative_to(area / "sources")) for f in files] == ["ud.jsonl.gz", "v9/wikipedia.jsonl.gz"]


def test_polite_session_counts_pages_missing_from_the_cache(tmp_path):
    from czech_corpus.utils import PoliteSession
    s = PoliteSession(tmp_path, cache_only=True)
    assert s.get_text("https://example.invalid/a") is None and s.uncached == 1 and s.failures == 0


def test_polite_session_live_text_equals_the_cached_text(tmp_path, monkeypatch):
    """A page fetched live reads the same as its replay from the cache (no CR left), so a crawl
    and a cache-only rerun of it give the same documents."""
    from czech_corpus.utils import PoliteSession

    class R:
        status_code = 200
        encoding = None
        text = "první\r\nřádek\r\n\r\ndruhý\rodstavec"

        def raise_for_status(self):
            pass

    s = PoliteSession(tmp_path, delay=0)
    monkeypatch.setattr(s.session, "get", lambda url, timeout: R())
    live = s.get_text("https://example.invalid/p")
    replay = PoliteSession(tmp_path, cache_only=True).get_text("https://example.invalid/p")
    assert live == replay == "první\nřádek\n\ndruhý\nodstavec"
