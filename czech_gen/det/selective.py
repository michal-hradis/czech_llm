"""Selective text transformation with explicit targets (#28): rw.selective_edit.

The instruction names an exact string (a word, a phrase of 2-3 words or a two-word name of the
passage) and an operation: replace it with a given string, remove it, redact it with the marker
"[…]", or remove the sentences containing it; for all occurrences, the first or the last.
Everything else stays unchanged. The target is computed in code from the match positions.

Matching is exact, case-sensitive and on whole words, and the instruction states this rule
(parameter `matching`). The passage may hold distractors that a looser reading would also match:
the string in another letter case, inside a longer word, or another form of the same word (spec
distractor_share prefers patterns that have them). With n_matches = 0 the string either does not
occur at all (a word of the same document) or occurs only as such a distractor (a case variant of
a passage word), and the text stays unchanged.

Removals are merged when only spaces separate them; a removal takes the spaces that join it to
the rest of the line, and a removal that empties a paragraph takes the paragraph with its blank
line, so the output never has empty lines or doubled spaces.
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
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
    if not matches:
        return []
    return {"all": matches, "first": matches[:1], "last": matches[-1:]}[occurrence]


def _delete_span(text: str, a: int, b: int) -> tuple[int, int]:
    """[a, b) widened by the whitespace that joins it: the following spaces, or the preceding ones
    before punctuation, a line break or the end."""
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
                    replacement: str | None = None) -> list[dict]:
    """text_edit edits of the operation on text (source offsets), typed by the operation.
    remove_sentence acts in prose paragraphs (one line ending like a sentence); a match elsewhere
    (a list or verse line, a heading) raises ValueError."""
    out = []
    ms = selected(find_matches(text, pattern), occurrence)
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


class SelectiveEdits(DetSampler):
    """rw.selective_edit: a clean passage and an exact string with n_matches whole-word
    occurrences. The pattern kind is drawn by spec pattern_kinds (default word 2, phrase 1,
    name 1); spec distractor_share (default 0.5) prefers patterns with distractors (another case,
    inside a longer word, another form). n_matches = 0: a word of the document absent from the
    passage, or (distractor draw) a case variant of a passage word. Replacements are arbitrary
    literal strings of the same document and kind (a word, a phrase of the same length, another
    name). spec max_removed_share (default none) is a sampling preference for removals."""
    name = "selective_edits"
    version = "2"
    SUPPORTED = {"operation": OPERATIONS, "occurrence": ("all", "first", "last"), "matching": ("exact_word",)}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        n, op = int(params["n_matches"]), params["operation"]
        span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if not looks_clean(text) or not ctx.text_ok(text, spec):
            return None
        rng = ctx.rng(task["id"], "pattern", doc["id"])
        outside = doc["text"][:span[0]] + "\n\n" + doc["text"][span[1]:]
        weights = spec.get("pattern_kinds") or {"word": 2, "phrase": 1, "name": 1}
        kinds = [k for k in PATTERN_KINDS if weights.get(k)]
        x = rng.random() * sum(weights[k] for k in kinds)
        for kind in kinds:
            x -= weights[kind]
            if x < 0:
                break
        distract = rng.random() < spec.get("distractor_share", 0.5)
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
        if not cands:
            return None
        pattern = cands[int(rng.random() * len(cands))]
        replacement = None
        if op == "replace":
            if kind == "name" and " " in pattern:
                reps = [m for m in dict.fromkeys(_names(doc["text"])) if m != pattern]
            elif " " in pattern:
                reps = [m for m in dict.fromkeys(_phrases(outside, len(pattern.split()))) if m != pattern]
            else:
                reps = [w for w in dict.fromkeys(_TOKEN.findall(doc["text"])) if len(w) >= 2 and w != pattern]
            if not reps:
                return None
            replacement = reps[int(rng.random() * len(reps))]
        try:
            edits = selective_edits(text, pattern, op, params["occurrence"], replacement)
        except ValueError:
            return None
        out = apply_edits(text, edits)
        cap = spec.get("max_removed_share")
        if not out.strip() or (cap and edits and op.startswith("remove")
                               and len(out.split()) < (1 - cap) * len(text.split())):
            return None                    # sampling preference: not most of the passage
        params["matching"] = "exact_word"
        inp = {"text": text, "pattern": pattern}
        derived = [{"field": "pattern", "kind": "given",
                    "rule": f"a {kind} with n_matches exact whole-word occurrences in the passage (n_matches = 0: "
                            "a word of the document absent from the passage, or a case variant of a passage word)"}]
        if replacement is not None:
            inp["replacement"] = replacement
            derived.append({"field": "replacement", "kind": "given",
                            "rule": "an arbitrary literal string of the same document and kind"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


@rechecked
class SelectiveTarget(LocalGenerator):
    """text_edit: the passage with the operation applied to the selected occurrences."""
    name = "selective_target"
    version = "2"
    method = "deterministic"
    tools = {"matching": "czech_gen.det.selective.find_matches (exact, case-sensitive, whole words)"}

    def target(self, instance):
        inp, p = instance["input"], instance["parameters"]
        try:
            edits = selective_edits(inp["text"], inp["pattern"], p["operation"], p["occurrence"],
                                    inp.get("replacement"))
        except ValueError as e:
            raise Reject(str(e)) from e
        return {"text": apply_edits(inp["text"], edits), "edits": edits}

    def validate(self, rec, target):
        p = []
        inp, par = rec["input"], rec["parameters"]
        if len(find_matches(inp["text"], inp["pattern"])) != int(par["n_matches"]):
            p.append("the pattern's exact occurrences differ from n_matches")
        if par["operation"] == "replace" and not inp.get("replacement"):
            p.append("replace needs a replacement string")
        if par["operation"] != "replace" and "replacement" in inp:
            p.append("a replacement string for an operation that does not use it")
        return p


SAMPLERS = [SelectiveEdits()]
GENERATORS = [SelectiveTarget]
TASKS = {"rw.selective_edit": ("selective_edits", "selective_target")}
