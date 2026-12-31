"""Overlapping human targets of the writing routes (#137, czech_gen/target_spans.py) and the
copy statistics of scripts/export_stats.py."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from czech_gen import target_spans as ts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_stats  # noqa: E402


def rec(rid, task, doc, a, b, status="accepted"):
    return {"record_id": rid, "task_id": task, "validation": {"status": status},
            "sources": [{"doc_id": doc, "field": "text", "start": 0, "end": 5},
                        {"doc_id": doc, "field": ts.TARGET_FIELDS[task], "start": a, "end": b}]}


def test_target_span_and_overlap():
    assert ts.target_span(rec("a", "gen.continue", "d", 10, 50)) == ("d", 10, 50)
    assert ts.target_span({"task_id": "ext.ner", "sources": []}) is None
    assert ts.overlap((0, 100), (50, 150)) == 0.5
    assert ts.overlap((0, 100), (10, 20)) == 1.0          # contained
    assert ts.overlap((0, 10), (10, 20)) == 0.0


def test_dedupe_keeps_one_per_passage_by_priority_and_caps_documents():
    records = [rec("c1", "gen.continue", "d1", 0, 100), rec("b1", "gen.text_from_brief_teacher", "d1", 20, 120),
               rec("t1", "gen.text_from_brief", "d1", 500, 600), rec("c2", "gen.continue", "d1", 700, 800),
               rec("c3", "gen.continue", "d2", 0, 100), {"record_id": "n", "task_id": "ext.ner", "sources": []}]
    ne = Counter()
    kept, rep = ts.dedupe(records, {"max_overlap": 0.5, "max_per_document": 2,
                                    "priority": ["gen.text_from_brief_teacher", "gen.continue"]}, 0, ne)
    ids = {r["record_id"] for r in kept}
    assert "b1" in ids and "c1" not in ids           # the overlapping passage: the brief route wins
    assert "n" in ids and "c3" in ids                # other tasks and documents untouched
    assert len(ids & {"b1", "t1", "c2"}) == 2        # at most two targets of d1
    assert ne["target_overlap:gen.continue"] >= 1 and sum(ne.values()) == 2
    assert rep["gen.text_from_brief_teacher"] == {"before": 1, "after": 1}
    with pytest.raises(ValueError):
        ts.dedupe(records, {"tasks": ["ext.ner"]}, 0, Counter())


def test_avoid_targets_reads_runs(tmp_path, monkeypatch):
    run = tmp_path / "prior"
    run.mkdir()
    rows = [rec("c1", "gen.continue", "d1", 0, 100), rec("r", "gen.continue", "d2", 0, 100, status="rejected")]
    (run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PRIOR", str(run))
    spec = {"avoid_targets": {"runs": ["$PRIOR"], "max_overlap": 0.0}}
    ts.check_avoid_spec("t", spec)
    assert ts.avoided(spec, "d1", (50, 200)) and not ts.avoided(spec, "d1", (100, 200))
    assert not ts.avoided(spec, "d2", (0, 100))      # a rejected record is no target
    assert not ts.avoided({}, "d1", (0, 100))
    from czech_gen.sample import SpecError
    with pytest.raises(SpecError):
        ts.check_avoid_spec("t", {"avoid_targets": {"runs": [str(tmp_path / "none")]}})
    with pytest.raises(SpecError):
        ts.check_avoid_spec("t", {"avoid_targets": {"runs": ["relative/run"]}})


def test_copied_words():
    assert export_stats.copied_words("Oprav: Pes běží rychle po louce.", "Pes běží rychle po louce!") == (5, 5)
    assert export_stats.copied_words("Odpověz ano, nebo ne.", "ano") == (1, 1)       # a listed label
    assert export_stats.copied_words("Napiš text.", "Úplně nový text bez kopie.") == (0, 5)
    assert export_stats.copied_words("a b c d e", "x a b c d y") == (4, 6)
    assert export_stats.copied_words("a b", "") == (0, 0)


def test_sources_split_into_documents_and_dictionary_entries():
    docs, res = export_stats.split_sources([{"doc_id": "wiki:1"}, {"doc_id": "wiktionary:pes"}, {"doc_id": "wiki:1"}])
    assert docs == {"wiki:1"} and res == {"wiktionary:pes"}
    lines = export_stats.source_lines(docs, {"wiki:1": 120}, {"wiki:1": "wikipedia"}, {"lex.define": res, "sum.title": set()})
    assert "| wikipedia | 1 | 120 | 120 |" in lines and "| **all** | 1 | 120 | 120 |" in lines
    assert lines[-1].endswith("1 dictionary entries (`lex.define` 1).")


def test_resource_only_export_has_an_empty_document_table():
    docs, res = export_stats.split_sources([{"doc_id": "wiktionary:pes"}])
    lines = export_stats.source_lines(docs, {}, {}, {"lex.define": res})
    assert "| **all** | 0 | 0 | 0 |" in lines and "dictionary entries" in lines[-1]
