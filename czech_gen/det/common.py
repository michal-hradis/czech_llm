"""Helpers shared by the #22 samplers and generators: clean-text selection, passages of whole
paragraphs, seeds, text_edit targets and their checks."""

from __future__ import annotations

import json
import re

from czech_bench import corrupt
from czech_bench.cases import CONTEMPORARY, HISTORICAL, _contemporary_clean, _historical_clean
from czech_bench.text import looks_clean, window, words

from .. import units
from ..interfaces import LocalGenerator, Reject, Sampler, Skip
from ..sample import SpecError

ALIGN_TOOL = "czech_bench.corrupt.word_edits (rapidfuzz token Levenshtein)"


def clean_kind(doc: dict) -> str | None:
    """'contemporary' or 'historical' for edited text whose original can serve as the reference
    (Wikipedia, BUT-LCC news/web, written UD; Wikisource transcriptions before 1945), else None.
    The same rule as the benchmark's reference tasks (#4)."""
    if _contemporary_clean(doc):
        return "contemporary"
    if _historical_clean(doc):
        return "historical"
    return None


def configured_values(spec: dict, name: str) -> list | None:
    """The values a spec allows for a parameter (a fixed value or the keys of a choice), or None
    if the spec does not configure it."""
    conf = spec.get("parameters") or {}
    if name not in conf:
        return None
    v = conf[name]
    return list(v["choice"]) if isinstance(v, dict) and "choice" in v else [v]


class DetSampler(Sampler):
    """A sampler that never overrides a configured semantic parameter.

    SUPPORTED: parameter -> the values this sampler can generate (in preference order). A spec
    that configures another value is refused when the run is set up (check_spec); an
    unconfigured parameter whose catalogue default is unsupported gets the first supported
    value, and the record says so. Values that follow from the document (period, input kind,
    measured noise level) are passed to params() as `inferred`: when the spec configures that
    parameter and the document's value is not among the configured ones, the document gives no
    instance (params() returns None) instead of a mislabelled one."""
    SUPPORTED: dict[str, tuple] = {}

    def check_spec(self, task: dict, spec: dict) -> None:
        for name, allowed in self.SUPPORTED.items():
            vals = configured_values(spec, name)
            if vals is not None and not set(map(_key, vals)) <= set(map(_key, allowed)):
                raise SpecError(f"{task['id']}: sampler {self.name} generates {name} only in "
                                f"{list(allowed)}, the spec asks for {vals}")

    def params(self, ctx, task: dict, spec: dict, doc: dict, **inferred) -> dict | None:
        p = ctx.parameters(task, spec, doc)
        names = {d["name"] for d in task.get("parameters") or []}
        for name, value in inferred.items():
            if name not in names:
                continue
            vals = configured_values(spec, name)
            if vals is not None and _key(value) not in set(map(_key, vals)):
                return None
            p[name] = value
        for name, allowed in self.SUPPORTED.items():
            if name in p and configured_values(spec, name) is None and \
                    _key(p[name]) not in set(map(_key, allowed)):
                p[name] = allowed[0]
        return p


def _key(v):
    return str(v).lower()          # YAML gives true / True / "true" and 1 / "1"


def words_ok(texts, spec: dict) -> bool:
    """The whole semantic input (all items, an intruder, the sentence to insert) is within the
    spec's length_words, which resolve_spec keeps inside the catalogue's limits."""
    lo, hi = spec["length_words"]
    return lo <= sum(len(words(t)) for t in texts) <= hi


def rechecked(cls):
    """A subclass of a deterministic generator whose validation also recomputes the target from
    the record's sources and recorded transforms (which check_instance has verified) and compares
    it with the stored one. A target that is internally consistent but not the known answer
    (another label, order or gap) is caught."""
    def validate(self, rec, target):
        problems = list(cls.validate(self, rec, target))
        try:
            again = self.target(rec)
        except (Reject, Skip) as e:
            return problems + [f"the target cannot be recomputed from the sources: {e}"]
        if json.loads(json.dumps(again)) != json.loads(json.dumps(target)):     # as stored
            problems.append("the target differs from the one recomputed from the sources")
        return problems

    return type(cls.__name__, (cls,), {"validate": validate, "__doc__": cls.__doc__,
                                       "__module__": cls.__module__})


def seed_of(ctx, *parts) -> int:
    return int(ctx.u(*parts) * 2**31)


def blocks_window(text: str, u: float, n_words: tuple[int, int], single_line: bool = True,
                  max_blocks: int | None = None) -> tuple[int, int] | None:
    """Consecutive whole paragraph blocks with lo-hi words, as a verbatim span; with
    single_line, every block must be one line (so the paragraph structure is the only layout)."""
    blocks = units.block_spans(text)
    w = window([text[a:b] for a, b in blocks], n_words, u, "\n\n")
    if not w:
        return None
    chosen = blocks[w[0]:w[1]]
    if max_blocks and len(chosen) > max_blocks:
        return None
    if single_line and any("\n" in text[a:b] for a, b in chosen):
        return None
    if any(re.search(r"[ \t]{2,}|\t", text[a:b]) for a, b in chosen):
        return None                                   # irregular spacing: not a clean reference
    return chosen[0][0], chosen[-1][1]


def main_text(pool, instance: dict, field: str = "text") -> str:
    """The verbatim source span of an input field."""
    s = next(s for s in instance["sources"] if s["field"] == field)
    return pool.get(s["doc_id"])["text"][s["start"]:s["end"]]


def apply_edits(src: str, edits: list[dict]) -> str:
    out, cur = [], 0
    for e in edits:
        if e["start"] < cur or e["end"] > len(src) or e["start"] > e["end"]:
            raise ValueError(f"edit {e['start']}-{e['end']} overlaps or lies outside the source")
        out.append(src[cur:e["start"]])
        out.append(e["replacement"])
        cur = e["end"]
    out.append(src[cur:])
    return "".join(out)


def check_text_edit(src: str, target: dict, inventory: set[str] | None = None) -> list[str]:
    """text_edit invariants: edits sorted and non-overlapping, `original` is the source span,
    applying them to the source gives the target text, types from the task's inventory."""
    p = []
    edits = target.get("edits") or []
    try:
        if apply_edits(src, edits) != target["text"]:
            p.append("applying the edits to the input does not give the target text")
    except ValueError as e:
        p.append(str(e))
    for e in edits:
        if "original" in e and src[e["start"]:e["end"]] != e["original"]:
            p.append(f"edit at {e['start']}: original {e['original']!r} is not the input span")
        if inventory is not None and e.get("type") is not None and e["type"] not in inventory:
            p.append(f"edit type {e['type']!r} not in the task's inventory")
    return p


def char_edits(src: str, tgt: str) -> list[dict]:
    """Edits from a character alignment, each widened to whole whitespace tokens (a change at a
    token boundary takes the neighbouring token along), so line breaks, joined and split words and
    hyphenation are expressed exactly: applying them to src gives tgt. Offsets into src."""
    from rapidfuzz.distance import Levenshtein
    ops = [op for op in Levenshtein.opcodes(src, tgt)]
    ranges = []
    for op in ops:
        if op.tag == "equal":
            continue
        a, b = op.src_start, op.src_end
        if a > 0 and (a == b or src[a - 1].isspace() or src[a].isspace()):
            while a > 0 and src[a - 1].isspace():
                a -= 1
        while a > 0 and not src[a - 1].isspace():
            a -= 1
        if b < len(src) and (b == op.src_start or src[b - 1].isspace() or src[b].isspace()):
            while b < len(src) and src[b].isspace():
                b += 1
        while b < len(src) and not src[b].isspace():
            b += 1
        ranges.append([a, b])
    merged: list[list[int]] = []
    for r in sorted(ranges):
        if merged and r[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], r[1])
        else:
            merged.append(r)

    def to_tgt(x: int, end: bool) -> int:
        """Target position of a range boundary; an insertion exactly at the boundary belongs to
        the range (the start takes the smallest candidate, the end the largest)."""
        cands = [op.dest_start + (x - op.src_start) for op in ops
                 if op.tag == "equal" and op.src_start <= x <= op.src_end]
        cands += [op.dest_start for op in ops if op.tag != "equal" and op.src_start == x]
        cands += [op.dest_end for op in ops if op.tag != "equal" and op.src_end == x]
        if not cands:
            raise ValueError(f"no target position for {x}")
        return max(cands) if end else min(cands)

    out = []
    for a, b in merged:
        c, d = to_tgt(a, False), to_tgt(b, True)
        out.append({"original": src[a:b], "replacement": tgt[c:d], "start": a, "end": b})
    return out


def changed_word_ratio(src: str, target: str) -> float:
    edits = corrupt.word_edits(src, target)
    n = max(1, len(src.split()))
    return sum(len(e["original"].split()) for e in edits) / n


def restore_edits(src: str, tgt: str) -> list[dict]:
    """Edits that turn src into tgt exactly: the word-level alignment, or, when it cannot express
    the difference (whitespace or a line break moved between unchanged words, which word-level
    edits drop), the character alignment widened to tokens (`char_edits`). #66: the pilot's
    rejected deterministic records ("applying the edits to the input does not give the target")."""
    edits = corrupt.word_edits(src, tgt)
    try:
        if apply_edits(src, edits) == tgt:
            return edits
    except ValueError:
        pass
    return char_edits(src, tgt)


class RestoreOriginal(LocalGenerator):
    """text_edit target of a corruption task: the target text is the original source span, the
    edits are the word-level alignment of the (corrupted) input to it (`restore_edits`: the
    character alignment where word-level edits cannot restore the target exactly)."""
    name = "restore_original"
    version = "2"           # 2: restore_edits (#66)
    method = "deterministic"
    tools = {"align": ALIGN_TOOL}

    def target(self, instance):
        original = main_text(self.pool, instance)
        inp = instance["input"]["text"]
        return {"text": original, "edits": restore_edits(inp, original)}

    def validate(self, rec, target):
        return check_text_edit(rec["input"]["text"], target)


__all__ = ["CONTEMPORARY", "HISTORICAL", "looks_clean", "clean_kind", "seed_of", "blocks_window", "main_text",
           "apply_edits", "check_text_edit", "changed_word_ratio", "RestoreOriginal", "Reject"]
