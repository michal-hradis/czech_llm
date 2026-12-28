"""Source-disjoint splits of exports that mix dataset versions (#135).

v0.3 names a component carried over from v0.2 ``base:<component>``, and one v0.3 component can join
several v0.2 components. The per-key hash put the same document on both sides of the split
(799 of 1,526 validation documents of prod-export-v4 were also in training)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from czech_gen.present.export import split_unit
from czech_train import data as D


def ex(rid: str, *sources: tuple[str, str], task: str = "corr.test") -> dict:
    return {"messages": [{"role": "user", "content": rid}, {"role": "assistant", "content": "ok"}],
            "meta": {"task_id": task, "record_id": rid,
                     "sources": [{"doc_id": d, "component": c} for d, c in sources]}}


def mixed_export(n: int = 400) -> list[dict]:
    """Per document group i: a v0.2 record (component c<i>), a v0.3 record of the same document
    (component base:c<i>), and a v0.3 record of a second document whose v0.2 component e<i> v0.3
    joined into base:c<i>, plus a v0.2 record of that second document under e<i>."""
    rows = []
    for i in range(n):
        rows += [ex(f"v2/{i}", (f"d{i}", f"c{i}")),
                 ex(f"v3/{i}", (f"d{i}", f"base:c{i}")),
                 ex(f"v3b/{i}", (f"x{i}", f"base:c{i}")),
                 ex(f"v2b/{i}", (f"x{i}", f"e{i}"))]
    return rows


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def docs_by_side(rows: list[dict], sides: list) -> tuple[set, set]:
    train = {s["doc_id"] for r, x in zip(rows, sides) if x == D.TRAIN for s in r["meta"]["sources"]}
    val = {s["doc_id"] for r, x in zip(rows, sides) if x == D.VALIDATION for s in r["meta"]["sources"]}
    return train, val


def test_per_key_hash_leaks_on_mixed_versions():
    # The old rule, kept as assign_split for single rows: the regression this issue is about.
    rows = mixed_export()
    sides = [D.assign_split(r, 0.3, 0) for r in rows]
    train, val = docs_by_side(rows, sides)
    assert train & val


def test_split_rows_is_document_disjoint_across_versions(tmp_path):
    rows = mixed_export()
    kept, dropped = D.split_rows([write(tmp_path / "t.jsonl", rows)], [], 0.3, 0)
    sides = {r[4]: r[1] for r in kept}
    train, val = docs_by_side(rows, [sides.get(i) for i in range(len(rows))])
    assert train and val and not (train & val)
    assert not dropped  # single-source examples never straddle


def test_unit_key_strips_base_prefix():
    assert D.unit_key({"component": "base:abc", "doc_id": "d"}) == "abc"
    assert D.unit_key({"unit": "abc", "component": "base:zzz"}) == "abc"
    assert D.unit_key({"doc_id": "d"}) == "d"
    assert split_unit({"component": "base:abc"}) == "abc" == split_unit({"component": "abc"})


def test_units_join_keys_through_shared_documents():
    u = D.Units.of([(["a"], ["d1"]), (["b"], ["d1"]), (["c"], ["d2"]), (["b", "c"], ["d3", "d4"])])
    assert u.find("a") == u.find("b") != u.find("c")  # a multi-source example does not join its sources


def test_held_units_keep_every_key_held_by_the_old_rule():
    u = D.Units.of([([f"k{i}"], [f"d{i // 2}"]) for i in range(200)])
    held = D.held_units(u, 0.2, 0)
    for i in range(200):
        if D._unit_hash(f"k{i}", 0) < 0.2:
            assert u.find(f"k{i}") in held


def test_explicit_validation_drops_training_linked_through_a_document(tmp_path):
    train = [ex("t1", ("d1", "base:c1")), ex("t2", ("d2", "c2")), ex("t3", ("x", "e1")), ex("t4", ("x", "base:c1"))]
    val = [ex("v1", ("d1", "c1"))]
    kept, dropped = D.split_rows([write(tmp_path / "t.jsonl", train)], [write(tmp_path / "v.jsonl", val)], 0.0, 0)
    assert dropped == {"validation_overlap": 3}  # t1 (base: prefix), t4 (same unit), t3 (joined via x)
    assert [r[2] for r in kept if r[1] == D.TRAIN] == ["corr.test"]


def test_make_split_keeps_fixed_validation_and_audits(tmp_path):
    rows = mixed_export(300)
    export = write(tmp_path / "export.jsonl", rows)
    fixed = write(tmp_path / "fixed.jsonl", [r for r in rows if r["meta"]["record_id"] in {"v2/5", "v2/17"}])
    info = D.make_split([export], tmp_path / "split", 0.05, 0, [fixed])
    assert info["audit"]["disjoint"] and info["fixed_validation_missing"] == 0
    c = info["counts"]
    assert c["validation"] == 2 and c["fixed_rerendered"] == 2 and c["validation_new"] >= 6
    assert c["train"] + c["fixed_rerendered"] + c["validation_new"] + c.get("straddle", 0) == 1200
    val_new = [json.loads(x)["meta"]["record_id"] for x in (tmp_path / "split/validation_new.jsonl").open()]
    assert {"v3/5", "v3b/5", "v2b/5", "v3/17"} <= set(val_new)  # the fixed examples' whole units
    assert not {"v2/5", "v2/17"} & set(val_new)                 # not twice
    assert json.loads((tmp_path / "split/split.json").read_text())["sha256"]["train"]


def test_fixed_validation_is_copied_verbatim_and_held_when_the_export_changes(tmp_path):
    """A new export may render the fixed records differently, replace them by variants or drop
    them: validation.jsonl stays byte-identical and its units stay out of training."""
    rows = mixed_export(50)
    fixed_rows = [r for r in rows if r["meta"]["record_id"] in {"v2/5", "v2/7"}]
    fixed = tmp_path / "fixed.jsonl"
    fixed.write_text("".join(json.dumps(r) + "\n" for r in fixed_rows))  # ASCII escapes: a distinct rendering
    changed = []
    for r in rows:
        if r["meta"]["record_id"] == "v2/7":
            continue                                    # dropped from the new export
        r = json.loads(json.dumps(r))
        r["messages"][0]["content"] += " (nová formulace)"
        changed.append(r)
    info = D.make_split([write(tmp_path / "e.jsonl", changed)], tmp_path / "s", 0.0, 0, [fixed])
    assert (tmp_path / "s/validation.jsonl").read_bytes() == fixed.read_bytes()
    assert info["sha256"]["validation"] == D.file_digest(fixed)
    assert info["fixed_validation_missing"] == 1 and info["counts"]["validation"] == 2
    train = [json.loads(x) for x in (tmp_path / "s/train.jsonl").open()]
    assert not {"d5", "x5", "d7", "x7"} & {s["doc_id"] for r in train for s in r["meta"]["sources"]}


def test_fixed_validation_without_sources_or_with_duplicates(tmp_path):
    export = write(tmp_path / "e.jsonl", mixed_export(5))
    bare = write(tmp_path / "bare.jsonl", [{"messages": [], "meta": {"task_id": "corr.test", "record_id": "z"}}])
    with pytest.raises(ValueError, match="without meta.sources"):
        D.make_split([export], tmp_path / "s1", 0.0, 0, [bare])
    one = ex("v2/1", ("d1", "c1"))
    info = D.make_split([export], tmp_path / "s2", 0.0, 0, [write(tmp_path / "dup.jsonl", [one, one])])
    assert info["fixed_validation_duplicate_ids"] == 1 and info["counts"]["validation"] == 2


def test_audit_split_reports_shared_documents(tmp_path):
    a = write(tmp_path / "a.jsonl", [ex("1", ("d1", "c1"))])
    b = write(tmp_path / "b.jsonl", [ex("2", ("d1", "base:c9"))])
    res = D.audit_split({"train": a, "validation": b})
    assert not res["disjoint"]
    s = res["shared"]["train|validation"]
    assert s["documents"] == 1 and s["units"] == 1 and s["components"] == 0


def test_make_split_refuses_heldout_compositions(tmp_path):
    from czech_gen.heldout import compositions

    task = sorted(compositions())[0]
    export = write(tmp_path / "e.jsonl", [ex("1", ("d1", "c1"), task=task)])
    with pytest.raises(ValueError):
        D.make_split([export], tmp_path / "s", 0.1, 0)


def test_combined_request_with_a_heldout_part_is_refused_in_both_split_paths(tmp_path):
    from czech_gen.heldout import compositions

    bad = ex("1", ("d1", "c1"))
    bad["meta"]["structure"] = {"kind": "combined",
                                "parts": [{"task_id": "ext.ner"}, {"task_id": sorted(compositions())[0]}]}
    path = write(tmp_path / "e.jsonl", [bad])
    with pytest.raises(ValueError, match="held-out composition"):
        D.make_split([path], tmp_path / "s", 0.1, 0)
    with pytest.raises(ValueError, match="held-out composition"):
        D.split_rows([path], [], 0.1, 0)
    with pytest.raises(ValueError, match="held-out composition"):
        D.split_rows([write(tmp_path / "t.jsonl", [ex("2", ("d2", "c2"))])], [path], 0.0, 0)


def test_check_split_needs_the_training_file(tmp_path):
    a = write(tmp_path / "a.jsonl", [ex("1", ("d1", "c1"))])
    with pytest.raises(ValueError, match="no training file"):
        D.audit_split({"validation": a, "validation_new": a})
