"""Overlapping human targets across the writing routes (#137, #141).

gen.continue, gen.text_from_brief, gen.text_from_brief_teacher and rw.expand_notes all take
their target verbatim from a source document. Different routes (and runs) can pick the same or an
overlapping passage of one document, so the student would learn one human passage several times
under different prompts. Record ids do not show this: the passage spans do.

* `target_span(rec)`: the (doc_id, start, end) of a record's human target, from its sources.
* `TargetIndex`: spans per document; `overlap` is the overlapping characters over the shorter
  span (1.0: one contains the other).
* Generation: `avoid_targets: {runs: [run dir, ...], max_overlap: x}` in the spec of a sampler
  that supports it (brief_source) skips passages that overlap a target of those runs by more
  than x, so no teacher call is spent on them.
* Export: `target_overlap` in the export config (`dedupe`) keeps, of records whose targets
  overlap by more than `max_overlap`, one (by task priority, then a stable random order), and
  caps the kept writing targets per document (`max_per_document`); every record left out is
  counted in the manifest (not_exported target_overlap:TASK).
"""

from __future__ import annotations

import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from czech_corpus.utils import stable_hash

# the source field that holds a task's human target
TARGET_FIELDS = {"gen.continue": "continuation", "gen.text_from_brief": "target",
                 "gen.text_from_brief_teacher": "brief@context", "gen.brief_for_text": "text",
                 "gen.text_from_instruction": "instruction@context", "gen.instruction_for_text": "text",
                 "rw.expand_notes": "notes@context"}
# tasks whose records are training examples with a human target (gen.brief_for_text is the
# intermediate annotation of gen.text_from_brief_teacher and has the same span)
EXPORTED = ("gen.continue", "gen.text_from_brief", "gen.text_from_brief_teacher", "gen.text_from_instruction",
            "rw.expand_notes")


def target_span(rec: dict) -> tuple[str, int, int] | None:
    field = TARGET_FIELDS.get(rec["task_id"])
    if field is None:
        return None
    s = next((s for s in rec.get("sources") or [] if s.get("field") == field), None)
    return (s["doc_id"], s["start"], s["end"]) if s else None


def overlap(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Overlapping characters of two spans over the shorter one's length."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    return inter / max(1, min(a[1] - a[0], b[1] - b[0]))


class TargetIndex:
    def __init__(self):
        self.spans: dict[str, list[tuple[int, int]]] = {}

    def add(self, doc_id: str, start: int, end: int) -> None:
        self.spans.setdefault(doc_id, []).append((start, end))

    def max_overlap(self, doc_id: str, start: int, end: int) -> float:
        return max((overlap((start, end), s) for s in self.spans.get(doc_id, ())), default=0.0)

    def count(self, doc_id: str) -> int:
        return len(self.spans.get(doc_id, ()))

    def __len__(self) -> int:
        return sum(len(v) for v in self.spans.values())


def run_dir(d: str) -> Path:
    p = Path(os.path.expandvars(str(d)))
    if "$" in str(p) or not p.is_absolute():
        raise ValueError(f"avoid_targets: {d!r} must be an absolute run directory (environment variables allowed)")
    if not (p / "records.jsonl").exists():
        raise ValueError(f"avoid_targets: {p} has no records.jsonl")
    return p


@lru_cache(maxsize=4)
def run_targets(dirs: tuple[str, ...]) -> TargetIndex:
    """The target spans of the accepted records of the runs (every task of TARGET_FIELDS)."""
    from .store import read_records
    idx = TargetIndex()
    for d in dirs:
        for rec in read_records(run_dir(d)).values():
            if rec["validation"]["status"] != "accepted":
                continue
            span = target_span(rec)
            if span:
                idx.add(*span)
    return idx


def avoided(spec: dict, doc_id: str, span: tuple[int, int]) -> bool:
    """The span overlaps a target of the spec's `avoid_targets` runs by more than max_overlap."""
    a = spec.get("avoid_targets")
    if not a:
        return False
    idx = run_targets(tuple(a["runs"]))
    return idx.max_overlap(doc_id, *span) > float(a.get("max_overlap", 0.0))


def check_avoid_spec(task_id: str, spec: dict) -> None:
    from .sample import SpecError
    a = spec.get("avoid_targets")
    if a is None:
        return
    if not isinstance(a, dict) or not a.get("runs") or not 0 <= float(a.get("max_overlap", 0.0)) < 1:
        raise SpecError(f"{task_id}: avoid_targets needs runs: [run dir, ...] and max_overlap in [0, 1)")
    for d in a["runs"]:
        try:
            run_dir(d)
        except ValueError as e:
            raise SpecError(f"{task_id}: {e}") from None


def dedupe(records: list[dict], cfg: dict, seed: int, not_exported: Counter) -> tuple[list[dict], dict]:
    """The export step `target_overlap: {max_overlap, max_per_document, priority: [task, ...],
    tasks: [...]}`: of the records of `tasks` (default EXPORTED) whose targets overlap by more
    than max_overlap, the first in the order (priority list, then a stable hash of seed and
    record id) is kept; at most max_per_document targets per document are kept. Returns the kept
    records (others untouched) and a report {task: {before, after}}."""
    tasks = tuple(cfg.get("tasks") or EXPORTED)
    unknown = [t for t in tasks if t not in TARGET_FIELDS]
    if unknown:
        raise ValueError(f"target_overlap: no target field known for {unknown}")
    max_ov = float(cfg.get("max_overlap", 0.5))
    cap = cfg.get("max_per_document")
    prio = {t: i for i, t in enumerate(cfg.get("priority") or [])}
    cand = [r for r in records if r["task_id"] in tasks and target_span(r)]
    cand.sort(key=lambda r: (prio.get(r["task_id"], len(prio)), stable_hash(seed, "target_overlap", r["record_id"])))
    idx, drop = TargetIndex(), set()
    report: dict[str, dict] = {}
    for r in cand:
        doc, a, b = target_span(r)
        rep = report.setdefault(r["task_id"], {"before": 0, "after": 0})
        rep["before"] += 1
        if idx.max_overlap(doc, a, b) > max_ov or (cap is not None and idx.count(doc) >= int(cap)):
            drop.add(r["record_id"])
            not_exported[f"target_overlap:{r['task_id']}"] += 1
            continue
        idx.add(doc, a, b)
        rep["after"] += 1
    return [r for r in records if r["record_id"] not in drop], dict(sorted(report.items()))
