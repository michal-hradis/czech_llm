"""Selective text transformation with explicit targets (#28, #55): rw.selective_edit.

Pattern operations are below. Literal, positional and compound commands (#55) are plans sampled
here (sample_command, sample_compound) and applied and worded by commands.py.

The instruction names an exact string (a word, a phrase of 2-3 words or a two-word name of the
passage) and an operation: replace it with a given string, remove it, redact it with the marker
"[…]", or remove the sentences containing it; for all occurrences, the first or the last.
Everything else stays unchanged. The target is computed in code from the match positions.

Matching is exact and case-sensitive, on whole words (exact_word) or anywhere (exact_string), and
the instruction states this rule (parameter `matching`). The passage may hold distractors that a looser reading would also match:
the string in another letter case, inside a longer word, or another form of the same word (spec
distractor_share prefers patterns that have them). With n_matches = 0 the string either does not
occur at all (a word of the same document) or occurs only as such a distractor (a case variant of
a passage word), and the text stays unchanged.

Removals are merged when only spaces separate them; a removal takes the spaces that join it to
the rest of the line, and a removal that empties a paragraph takes the paragraph with its blank
line, so the output never has empty lines or doubled spaces.
"""

from __future__ import annotations

import json
import re

from czech_bench.text import looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import commands as C
from .common import DetSampler, apply_edits, clean_kind, rechecked

REDACTION = "[…]"
OPERATIONS = ("replace", "remove", "redact", "remove_sentence")
_WORD = re.compile(r"[^\W\d_]{3,}")
_TOKEN = re.compile(r"[^\W\d_]+")


def find_matches(text: str, pattern: str) -> list[tuple[int, int]]:
    """Case-sensitive whole-word occurrences of pattern."""
    return [(m.start(), m.end()) for m in re.finditer(r"(?<![^\W\d_])" + re.escape(pattern) + r"(?![^\W\d_])", text)]


def loose_matches(text: str, pattern: str) -> int:
    """Occurrences in any letter case and inside longer words."""
    return len(re.findall(re.escape(pattern.lower()), text.lower()))


def has_distractor(text: str, pattern: str) -> bool:
    """A looser reading would match more: another letter case or a longer word containing the
    pattern, or another form of its last word (the same first letters, a different ending)."""
    if loose_matches(text, pattern) > len(find_matches(text, pattern)):
        return True
    last = pattern.split()[-1]
    stem = last[:max(3, len(last) - 2)].lower()
    return any(t.lower().startswith(stem) and t != last for t in _TOKEN.findall(text)) and len(last) >= 4


def selected(matches: list, occurrence: str) -> list:
    """all, first, second, third or last (nothing when there is no such occurrence)."""
    return C.selected(matches, occurrence)


def _delete_span(text: str, a: int, b: int) -> tuple[int, int]:
    """[a, b) widened by the whitespace that joins it: the following spaces, or the preceding ones
    before punctuation, a line break or the end. A part of a word (exact_string) takes no space."""
    if (a > 0 and text[a - 1].isalnum()) or (b < len(text) and text[b].isalnum()):
        return a, b
    e = b
    while e < len(text) and text[e] == " ":
        e += 1
    if e > b and e < len(text) and text[e] not in ".,;:!?…)“\n":
        return a, e
    s = a
    while s > 0 and text[s - 1] == " ":
        s -= 1
    return s, b


def removal_spans(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The spans to delete for removing `spans`, by one deterministic whitespace policy: spans
    separated only by spaces are merged; a merged span that covers a whole paragraph is deleted
    with the blank line after it (before it, for the last paragraph); any other takes the spaces
    that join it (_delete_span); spans that then touch are merged again."""
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1] or merged and not text[merged[-1][1]:a].strip(" "):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    blocks = units.block_spans(text)
    out: list[list[int]] = []
    for a, b in merged:
        blk = next((x for x in blocks if x[0] <= a < x[1]), None)
        if blk and not text[blk[0]:a].strip() and not text[b:blk[1]].strip():
            e = blk[1]
            while e < len(text) and text[e] in " \t\n":
                e += 1
            if e < len(text):
                a, b = blk[0], e
            else:
                s0 = blk[0]
                while s0 > 0 and text[s0 - 1] in " \t\n":
                    s0 -= 1
                a, b = s0, blk[1]
        else:
            a, b = _delete_span(text, a, b)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def selective_edits(text: str, pattern: str, operation: str, occurrence: str,
                    replacement: str | None = None, matching: str = "exact_word") -> list[dict]:
    """text_edit edits of the operation on text (source offsets), typed by the operation.
    matching: exact_word (whole words) or exact_string (anywhere, also inside a word); both are
    case-sensitive. remove_sentence acts in prose paragraphs (one line ending like a sentence); a
    match elsewhere (a list or verse line, a heading) raises ValueError."""
    out = []
    ms = selected(C.find(text, pattern, matching), occurrence)
    if operation == "remove_sentence":
        sents = units.sentence_spans(text)
        chosen = []
        for a, _b in ms:
            s = next((x for x in sents if x[0] <= a < x[1]), None)
            if s is None:
                raise ValueError("a match outside every sentence")
            block = next(x for x in units.block_spans(text) if x[0] <= a < x[1])
            if "\n" in text[block[0]:block[1]] or text[block[1] - 1] not in ".!?…“\"":
                raise ValueError("remove_sentence only in prose paragraphs")
            if s not in chosen:
                chosen.append(s)
        for a, b in removal_spans(text, chosen):
            out.append({"start": a, "end": b, "original": text[a:b], "replacement": "", "type": operation})
    elif operation == "remove":
        for a, b in removal_spans(text, ms):
            out.append({"start": a, "end": b, "original": text[a:b], "replacement": "", "type": operation})
    else:
        rep = replacement if operation == "replace" else REDACTION
        for a, b in ms:
            out.append({"start": a, "end": b, "original": text[a:b], "replacement": rep, "type": operation})
    out.sort(key=lambda e: e["start"])
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"]:
            raise ValueError("overlapping edits")
    return out


PATTERN_KINDS = ("word", "phrase", "name")
_NAME = re.compile(r"(?<![^\W\d_])(?=([^\W\d_]{2,} [^\W\d_]{3,}))")
OCCURRENCES = ("all", "first", "last", "second", "third")
NEEDS = {"second": 2, "third": 3}             # occurrences an occurrence value needs
DEFAULT_COMPOUND = {"replace": 2, "remove": 1, "redact": 1, "remove_sentence": 1, "case": 2, "wrap": 1,
                    "remove_chars": 1, "replace_chars": 0.5, "remove_unit": 1, "swap_units": 1,
                    "move_unit": 1, "duplicate_unit": 0.5, "number_paragraphs": 0.5}


def _phrases(text: str, n: int) -> list[str]:
    """Sequences of n words of letters joined by single spaces."""
    return [m.group(1) for m in re.finditer(r"(?<![^\W\d_])(?=((?:[^\W\d_]+ ){%d}[^\W\d_]+)(?![^\W\d_]))" % (n - 1), text)]


def _names(text: str) -> list[str]:
    return [m.group(1) for m in _NAME.finditer(text) if all(w[0].isupper() and w[1:].islower() for w in m.group(1).split())]


def _candidates(text: str, kind: str) -> list[str]:
    if kind == "word":
        return [w for w in dict.fromkeys(_TOKEN.findall(text)) if len(w) >= 2]
    if kind == "name":
        return list(dict.fromkeys(_names(text)))
    return list(dict.fromkeys(_phrases(text, 2) + _phrases(text, 3)))


def _fragments(text: str) -> list[str]:
    """Strings of 3-4 letters that begin a longer word (exact_string patterns)."""
    return list(dict.fromkeys(w[:k] for w in _TOKEN.findall(text) if len(w) >= 6 for k in (3, 4)))


def _pick(rng, xs: list):
    return xs[int(rng.random() * len(xs))] if xs else None


def _weighted(rng, weights: dict, allowed=None):
    items = [(k, w) for k, w in weights.items() if w and (allowed is None or k in allowed)]
    if not items:
        return None
    x = rng.random() * sum(w for _, w in items)
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def choose_pattern(text: str, outside: str, kind: str, n: int, matching: str, rng, distract: bool) -> str | None:
    """A pattern with exactly n occurrences in text under the matching rule. Distractor draws
    prefer patterns a looser reading would match more often; n = 0: a string of the document
    absent from the passage, or (distractor draw) a case variant that occurs only so."""
    if matching == "exact_string":
        if n == 0:
            if distract:
                cands = [f.lower() if f[0].isupper() else f.capitalize() for f in _fragments(text)]
                cands = [f for f in cands if not C.find(text, f, matching)]
            else:
                cands = [f for f in _fragments(outside) if loose_matches(text, f) == 0]
        else:          # occurring inside a longer word, so whole-word matching would count fewer
            cands = [f for f in _fragments(text) if len(C.find(text, f, matching)) == n
                     and len(find_matches(text, f)) < n]
            if distract:
                cands = [f for f in cands if loose_matches(text, f) > n] or cands
        return _pick(rng, cands)
    if n == 0:
        if distract:          # only a looser reading would match: a case variant of a passage word
            cands = [v for w in dict.fromkeys(_TOKEN.findall(text)) if len(w) >= 4
                     for v in (w.lower() if w[0].isupper() else w.capitalize(),)
                     if not find_matches(text, v)]
        else:
            cands = [w for w in _candidates(outside, kind) if len(w) >= 4 and loose_matches(text, w) == 0]
    else:
        cands = [c for c in _candidates(text, kind) if len(find_matches(text, c)) == n]
        if distract:
            cands = [c for c in cands if has_distractor(text, c)] or cands
    return _pick(rng, cands)


def choose_replacement(doc_text: str, outside: str, kind: str, pattern: str, rng) -> str | None:
    """An arbitrary literal string of the same document and kind."""
    if kind == "name" and " " in pattern:
        reps = [m for m in dict.fromkeys(_names(doc_text)) if m != pattern]
    elif " " in pattern:
        reps = [m for m in dict.fromkeys(_phrases(outside, len(pattern.split()))) if m != pattern]
    else:
        reps = [w for w in dict.fromkeys(_TOKEN.findall(doc_text)) if len(w) >= 2 and w != pattern]
    return _pick(rng, reps)


# ----------------------------------------------------------------------------- commands (#55)

def available_units(text: str) -> dict[str, int]:
    """unit -> count, for the units positional commands can use in this text."""
    out = {}
    for u in ("sentence", "paragraph"):
        try:
            n = len(C.unit_spans(text, u))
        except C.NotApplicable:
            continue
        if n >= 2:
            out[u] = n
    return out


def _index(rng, n: int, noop: bool) -> int | None:
    """A position: 1..10 from the start, -1 (last) or -2 (last but one); with noop one past the
    end (at most 10)."""
    if noop:
        return None if n + 1 > 10 else n + 1 + int(rng.random() * (min(10, n + 3) - n))
    x = rng.random()
    if n >= 2 and x < 0.2:
        return -1
    if n >= 3 and x < 0.3:
        return -2
    return 1 + int(rng.random() * min(n, 10))


def sample_command(op: str, text: str, outside: str, doc_text: str, rng, spec: dict, n: int = 1,
                   occurrence: str | None = None, matching: str | None = None, sub: bool = False) -> dict | None:
    """One command of operation op on text, sampled in code. n = 0: a command with nothing to do
    (an absent pattern or character class, a position past the end). In a compound command
    (sub), the pattern's occurrences, occurrence and matching are drawn here."""
    noop = n == 0
    units_ = available_units(text)
    uw = {k: v for k, v in (spec.get("units") or {"sentence": 2, "paragraph": 1}).items() if k in units_}
    # a positional command may say what to do past the end; never inside a compound command
    guard = noop or (not sub and rng.random() < spec.get("guard_share", 0.25))
    if sub:
        occurrence = _weighted(rng, {"all": 2, "first": 1, "last": 1})
        matching = "exact_string" if rng.random() < spec.get("string_share", 0.2) else "exact_word"
        n = 1 + int(rng.random() * 3)
    occurrence, matching = occurrence or "all", matching or "exact_word"
    if 0 < n < NEEDS.get(occurrence, 1):
        return None

    def pattern_sel(for_op):
        kind = _weighted(rng, spec.get("pattern_kinds") or {"word": 2, "phrase": 1, "name": 1})
        distract = rng.random() < spec.get("distractor_share", 0.5)
        p = choose_pattern(text, outside, kind, n, matching, rng, distract)
        return (p, kind) if p else (None, kind)

    if op in C.PATTERN_OPS:
        p, kind = pattern_sel(op)
        if p is None:
            return None
        cmd = {"op": op, "pattern": p, "occurrence": occurrence, "matching": matching}
        if op == "replace":
            r = choose_replacement(doc_text, outside, kind, p, rng)
            if r is None:
                return None
            cmd["replacement"] = r
    elif op in ("case", "wrap"):
        allowed = {"pattern"} | ({"unit"} if uw else set()) | ({"whole"} if op == "case" and not noop else set())
        how = _weighted(rng, spec.get("selectors") or {"pattern": 2, "unit": 2, "whole": 0.5}, allowed)
        if how == "pattern":
            p, _ = pattern_sel(op)
            if p is None:
                return None
            sel = {"pattern": p, "occurrence": occurrence, "matching": matching}
        elif how == "unit":
            u = _weighted(rng, uw)
            idx = _index(rng, units_[u], noop)
            if idx is None:
                return None
            sel = {"unit": u, "index": idx}
        elif how == "whole":
            sel = {"whole": True}
        else:
            return None
        if op == "case":
            modes = spec.get("case_modes") or {"upper": 2, "lower": 1, "capitalize_words": 1}
            # capitalize_words speaks of words: not for a pattern (it may be a part of a word)
            mode = _weighted(rng, modes, {"upper", "lower"} if how == "pattern" else None)
            if mode is None:
                return None
            cmd = {"op": op, "mode": mode, "select": sel}
        else:
            cmd = {"op": op, "delims": _weighted(rng, spec.get("delims") or {k: 1 for k in C.DELIMS}), "select": sel}
        if how == "unit" and guard:
            cmd["guard"] = True
    elif op in ("remove_chars", "replace_chars"):
        classes = C.REMOVE_CHARS if op == "remove_chars" else tuple(C.REPLACE_CHARS)
        w = {k: v for k, v in (spec.get("chars") or {k: 1 for k in C.REMOVE_CHARS + tuple(C.REPLACE_CHARS)}).items()
             if k in classes}
        present = {k for k in classes
                   if any(C.char_class(k)(c) and (op == "remove_chars" or c != C.REPLACE_CHARS[k]) for c in text)}
        chars = _weighted(rng, w, (set(classes) - present) if noop else present)
        if chars is None:
            return None
        cmd = {"op": op, "chars": chars}
    elif op in C.UNIT_OPS:
        allowed = {u for u, k in units_.items() if op != "swap_units" or k >= 2}
        u = _weighted(rng, uw, allowed)
        if u is None:
            return None
        k = units_[u]
        cmd = {"op": op, "unit": u}
        if op == "swap_units":
            i = 1 + int(rng.random() * min(k - 1, 9))
            j = _index(rng, k, True) if noop else (-1 if rng.random() < 0.3 and k > i else
                                                    i + 1 + int(rng.random() * (min(k, 10) - i)))
            if j is None or (j < 0 and C.resolve(j, k) == i - 1):
                return None
            cmd.update(index=i, index2=j)
        else:
            idx = _index(rng, k, noop)
            if idx is None:
                return None
            cmd["index"] = idx
            if op == "move_unit":
                cmd["to"] = "start" if rng.random() < 0.5 else "end"
                pos = C.resolve(idx, k)
                if pos is not None and pos == (0 if cmd["to"] == "start" else k - 1):
                    cmd["to"] = "end" if cmd["to"] == "start" else "start"
        if guard:
            cmd["guard"] = True
    elif op == "number_paragraphs":
        if noop or "paragraph" not in units_:
            return None
        cmd = {"op": op, "style": "dot" if rng.random() < 0.6 else "paren"}
    elif op == "regroup":
        size = int(_weighted(rng, spec.get("regroup_sizes") or {2: 1, 3: 1}))
        if noop or units_.get("sentence", 0) < size + 2:
            return None
        cmd = {"op": op, "size": size}
    else:
        raise ValueError(f"unknown command {op!r}")
    cmd["v"] = int(rng.random() * 12)
    try:
        edits = C.command_edits(text, cmd)
    except ValueError:
        return None
    return cmd if bool(edits) != noop else None


def sample_compound(text: str, outside: str, doc_text: str, rng, spec: dict, n_cmd: int,
                    sequencing: str) -> dict | None:
    """2-3 commands of different operations, each changing the text: independent ones on the
    original text whose edits neither overlap nor touch, or sequential ones,
    each sampled on the result of the previous."""
    weights = spec.get("compound_ops") or DEFAULT_COMPOUND
    cmds, cur, used = [], text, set()
    for _ in range(4 * n_cmd + 4):
        if len(cmds) == n_cmd:
            break
        op = _weighted(rng, weights, set(weights) - used)
        if op is None:
            break
        c = sample_command(op, cur if sequencing == "sequential" else text, outside, doc_text, rng, spec, sub=True)
        if c is None:
            continue
        try:
            C.plan_edits(text, {"op": "compound", "sequencing": sequencing, "commands": cmds + [c]})
        except ValueError:
            continue
        if sequencing == "sequential":
            cur = apply_edits(cur, C.command_edits(cur, c))
        cmds.append(c)
        used.add(op)
    if len(cmds) < n_cmd:
        return None
    return {"op": "compound", "sequencing": sequencing, "commands": cmds, "v": int(rng.random() * 2)}


def _uses_pattern(plan: dict) -> bool:
    return plan["op"] in C.PATTERN_OPS or "pattern" in (plan.get("select") or {})


class SelectiveEdits(DetSampler):
    """rw.selective_edit: a clean passage and either a pattern operation (an exact string with
    n_matches occurrences under the matching rule, and an operation of OPERATIONS) or, for the
    operations of commands.NEW_OPERATIONS, a command plan sampled in code (#55).

    Pattern operations: the pattern kind is drawn by spec pattern_kinds (default word 2, phrase 1,
    name 1; exact_string patterns are 3-4 letters beginning a longer word); spec distractor_share
    (default 0.5) prefers patterns with distractors (another case, inside a longer word, another
    form). n_matches = 0: a string of the document absent from the passage, or (distractor draw)
    a case variant of a passage word. Replacements are arbitrary literal strings of the same
    document and kind. spec max_removed_share (default none) is a sampling preference for
    removals.

    Commands: spec units, selectors, case_modes, delims, chars, regroup_sizes, guard_share and
    compound_ops weight the choices (sample_command, sample_compound); n_matches = 0 asks for a
    command with nothing to do. For a command without a pattern n_matches is 1 (it changes the
    text) or 0, and occurrence / matching are not parameters of the record."""
    name = "selective_edits"
    version = "3"
    SUPPORTED = {"operation": OPERATIONS + C.NEW_OPERATIONS, "occurrence": OCCURRENCES,
                 "matching": ("exact_word", "exact_string"), "sequencing": ("independent", "sequential")}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        op = params["operation"]
        span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if not looks_clean(text) or not ctx.text_ok(text, spec):
            return None
        rng = ctx.rng(task["id"], "pattern", doc["id"])
        outside = doc["text"][:span[0]] + "\n\n" + doc["text"][span[1]:]
        if op in C.NEW_OPERATIONS:        # commands: up to three passages of the document (prose for units)
            for k in range(3):
                if k:
                    span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"], k), tuple(spec["length_words"]))
                    if span is None:
                        continue
                    text = doc["text"][span[0]:span[1]]
                    if not looks_clean(text) or not ctx.text_ok(text, spec):
                        continue
                    outside = doc["text"][:span[0]] + "\n\n" + doc["text"][span[1]:]
                inst = self._make_command(ctx, task, spec, doc, stratum, dict(params), text, span, outside, rng)
                if inst is not None:
                    return inst
            return None
        for k in ("n_commands", "sequencing"):
            params.pop(k, None)
        n, occ = int(params["n_matches"]), params["occurrence"]
        matching = params.setdefault("matching", "exact_word")
        if 0 < n < NEEDS.get(occ, 1):
            return None
        weights = spec.get("pattern_kinds") or {"word": 2, "phrase": 1, "name": 1}
        kind = _weighted(rng, weights)
        distract = rng.random() < spec.get("distractor_share", 0.5)
        pattern = choose_pattern(text, outside, kind, n, matching, rng, distract)
        if pattern is None:
            return None
        replacement = None
        if op == "replace":
            replacement = choose_replacement(doc["text"], outside, kind, pattern, rng)
            if replacement is None:
                return None
        try:
            edits = selective_edits(text, pattern, op, occ, replacement, matching)
        except ValueError:
            return None
        if not self._keeps_enough(text, apply_edits(text, edits), spec, op, edits):
            return None
        inp = {"text": text, "pattern": pattern}
        what = "a string of 3-4 letters beginning a longer word" if matching == "exact_string" else f"a {kind}"
        derived = [{"field": "pattern", "kind": "given",
                    "rule": f"{what} with n_matches exact occurrences ({matching}) in the passage (n_matches = 0: "
                            "a string of the document absent from the passage, or a case variant of a passage word)"}]
        if replacement is not None:
            inp["replacement"] = replacement
            derived.append({"field": "replacement", "kind": "given",
                            "rule": "an arbitrary literal string of the same document and kind"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)

    @staticmethod
    def _keeps_enough(text, out, spec, op, edits) -> bool:
        """Not an empty output; the corrected_text length check (0.5-2x the input); spec
        max_removed_share, a sampling preference for removals."""
        if not out.strip() or not 0.5 <= len(out) / max(1, len(text)) <= 2.0:
            return False
        cap = spec.get("max_removed_share")
        return not (cap and edits and op.startswith("remove") and len(out.split()) < (1 - cap) * len(text.split()))

    def _make_command(self, ctx, task, spec, doc, stratum, params, text, span, outside, rng):
        op = params["operation"]
        if op == "compound":
            for k in ("n_matches", "occurrence", "matching"):
                params.pop(k, None)
            params.setdefault("n_commands", 2)
            params.setdefault("sequencing", "independent")
            plan = sample_compound(text, outside, doc["text"], rng, spec, int(params["n_commands"]),
                                   params["sequencing"])
        else:
            for k in ("n_commands", "sequencing"):
                params.pop(k, None)
            n = int(params.get("n_matches", 1))
            plan = sample_command(op, text, outside, doc["text"], rng, spec, n=n,
                                  occurrence=params.get("occurrence"), matching=params.get("matching"))
            if plan is not None and not _uses_pattern(plan):
                params.pop("occurrence", None)
                params.pop("matching", None)
                params["n_matches"] = 0 if n == 0 else 1
        if plan is None:
            return None
        try:
            out, edits = C.plan_edits(text, plan)
        except ValueError:
            return None
        if not self._keeps_enough(text, out, spec, op, edits):
            return None
        inp = {"text": text, "command": C.describe_plan(plan), "plan": C.dumps(plan)}
        derived = [{"field": "command", "kind": "given",
                    "rule": "the Czech command derived in code from the plan (czech_gen.det.commands.describe_plan)"},
                   {"field": "plan", "kind": "given",
                    "rule": "the edit plan sampled in code (JSON); the command and the target follow from it"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


@rechecked
class SelectiveTarget(LocalGenerator):
    """text_edit: the passage with the operation applied to the selected occurrences, or with the
    command plan applied (#55)."""
    name = "selective_target"
    version = "3"
    method = "deterministic"
    tools = {"matching": "czech_gen.det.selective.find_matches (exact, case-sensitive, whole words) and "
                        "czech_gen.det.commands.find (exact_string)",
             "commands": "czech_gen.det.commands (plan -> edits and Czech command)"}

    def target(self, instance):
        inp, p = instance["input"], instance["parameters"]
        try:
            if "plan" in inp:
                text, edits = C.plan_edits(inp["text"], json.loads(inp["plan"]))
                return {"text": text, "edits": edits}
            edits = selective_edits(inp["text"], inp["pattern"], p["operation"], p["occurrence"],
                                    inp.get("replacement"), p.get("matching", "exact_word"))
        except ValueError as e:
            raise Reject(str(e)) from e
        return {"text": apply_edits(inp["text"], edits), "edits": edits}

    def validate(self, rec, target):
        p = []
        inp, par = rec["input"], rec["parameters"]
        if "plan" in inp:
            try:
                plan = json.loads(inp["plan"])
                if plan["op"] != par["operation"]:
                    p.append("the plan's operation differs from the parameter")
                if C.describe_plan(plan) != inp.get("command"):
                    p.append("the command is not the one the plan gives")
            except (ValueError, KeyError, TypeError) as e:
                return p + [f"the plan: {e}"]
            if plan["op"] == "compound":
                if len(plan["commands"]) != int(par.get("n_commands", 0)):
                    p.append("the number of commands differs from n_commands")
                if plan["sequencing"] != par.get("sequencing"):
                    p.append("the sequencing differs from the parameter")
            elif _uses_pattern(plan):
                sel = plan if plan["op"] in C.PATTERN_OPS else plan["select"]
                if len(C.find(inp["text"], sel["pattern"], sel["matching"])) != int(par["n_matches"]):
                    p.append("the pattern's occurrences differ from n_matches")
            elif (target.get("text") != inp["text"]) != (int(par["n_matches"]) == 1):
                p.append("n_matches (1: the command changes the text, 0: nothing to do) does not fit")
            return p
        if len(C.find(inp["text"], inp["pattern"], par.get("matching", "exact_word"))) != int(par["n_matches"]):
            p.append("the pattern's exact occurrences differ from n_matches")
        if par["operation"] == "replace" and not inp.get("replacement"):
            p.append("replace needs a replacement string")
        if par["operation"] != "replace" and "replacement" in inp:
            p.append("a replacement string for an operation that does not use it")
        return p


SAMPLERS = [SelectiveEdits()]
GENERATORS = [SelectiveTarget]
TASKS = {"rw.selective_edit": ("selective_edits", "selective_target")}
