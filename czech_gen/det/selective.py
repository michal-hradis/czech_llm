"""Selective text transformation with explicit targets (#28): rw.selective_edit.

The instruction names an exact string (a word form or a two-word phrase of the passage, matched
case-sensitively as whole words) and an operation: replace it with a given string, remove it,
redact it with the marker "[…]", or remove every sentence containing it; for all occurrences,
the first or the last. Everything else stays unchanged. The target is computed in code from the
match positions.

Unambiguous by construction: the passage has no occurrence of the string in another letter case
or inside a longer word (so "whole word, exact form" and a looser reading give the same matches).
With n_matches = 0 the string is a word of the same document that does not occur in the passage,
and the text stays unchanged (the no-op case).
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


def selective_edits(text: str, pattern: str, operation: str, occurrence: str,
                    replacement: str | None = None) -> list[dict]:
    """text_edit edits of the operation on text (source offsets), typed by the operation."""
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
            if "\n" in text[block[0]:block[1]] or sum(block[0] <= x[0] < block[1] for x in sents) < 2:
                raise ValueError("remove_sentence only in prose paragraphs of 2+ sentences")
            if s not in chosen:
                chosen.append(s)
        spans = [_delete_span(text, a, b) for a, b in chosen]
        for a, b in spans:
            out.append({"start": a, "end": b, "original": text[a:b], "replacement": "", "type": operation})
    else:
        for a, b in ms:
            if operation == "remove":
                a, b = _delete_span(text, a, b)
                rep = ""
            else:
                rep = replacement if operation == "replace" else REDACTION
            out.append({"start": a, "end": b, "original": text[a:b], "replacement": rep, "type": operation})
    out.sort(key=lambda e: e["start"])
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"]:
            raise ValueError("overlapping edits")
    return out


class SelectiveEdits(DetSampler):
    """rw.selective_edit: a clean passage and an exact string with n_matches whole-word
    occurrences (0 = a word of the document absent from the passage)."""
    name = "selective_edits"
    version = "1"
    SUPPORTED = {"operation": OPERATIONS, "occurrence": ("all", "first", "last")}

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
        toks = _WORD.findall(text)
        outside = _WORD.findall(doc["text"][:span[0]] + " " + doc["text"][span[1]:])
        if n == 0:
            cands = [w for w in dict.fromkeys(outside) if len(w) >= 4 and loose_matches(text, w) == 0]
        else:
            words = [w for w in dict.fromkeys(toks) if len(w) >= 4]
            # two-word patterns: names (both words capitalized), not arbitrary word pairs
            pairs = [m.group(1) for m in re.finditer(r"(?<![^\W\d_])(?=([^\W\d_]{2,} [^\W\d_]{3,}))", text)
                     if all(w[0].isupper() and w[1:].islower() for w in m.group(1).split())]
            cands = [c for c in list(dict.fromkeys(words + [m for m in pairs if m]))
                     if len(find_matches(text, c)) == n == loose_matches(text, c)]
        if not cands:
            return None
        names = [c for c in cands if " " in c]
        if names and rng.random() < 0.4:   # names are few among the candidates: prefer them sometimes
            cands = names
        pattern = cands[int(rng.random() * len(cands))]
        replacement = None
        if op == "replace":
            last = pattern.split()[-1]
            reps = [w for w in dict.fromkeys(outside + toks) if len(w) >= 4 and w.lower() not in pattern.lower()
                    and pattern.lower() not in w.lower() and w[0].isupper() == pattern[0].isupper()
                    and w[-2:] == last[-2:] and abs(len(w) - len(last)) <= 3]
            if " " in pattern:             # a name: another capitalized pair of the document
                reps = [m for m in dict.fromkeys(re.findall(r"[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+ "
                                                             r"[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]{2,}",
                                                             doc["text"]))
                        if m != pattern and not find_matches(text, m) and m.split()[-1][-1] == last[-1]]
            if not reps:
                return None
            replacement = reps[int(rng.random() * len(reps))]
        try:
            edits = selective_edits(text, pattern, op, params["occurrence"], replacement)
        except ValueError:
            return None
        out = apply_edits(text, edits)
        if op == "remove_sentence" and edits and len(out.split()) < 0.7 * len(text.split()):
            return None                    # most of the passage would go
        if out != out.strip() or "\n\n\n" in out or "  " in out and "  " not in text:
            return None                    # a removal would leave empty lines or double spaces
        inp = {"text": text, "pattern": pattern}
        derived = [{"field": "pattern", "kind": "given",
                    "rule": "a word form or two-word phrase with n_matches exact whole-word occurrences in the "
                            "passage (n_matches = 0: a word of the document absent from the passage)"}]
        if replacement is not None:
            inp["replacement"] = replacement
            derived.append({"field": "replacement", "kind": "given",
                            "rule": "a word form of the same document, not containing the pattern"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


@rechecked
class SelectiveTarget(LocalGenerator):
    """text_edit: the passage with the operation applied to the selected occurrences."""
    name = "selective_target"
    version = "1"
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
        n = len(find_matches(inp["text"], inp["pattern"]))
        if n != int(par["n_matches"]) or loose_matches(inp["text"], inp["pattern"]) != n:
            p.append("the pattern's occurrences differ from n_matches or are ambiguous")
        if par["operation"] == "replace" and not inp.get("replacement"):
            p.append("replace needs a replacement string")
        if par["operation"] != "replace" and "replacement" in inp:
            p.append("a replacement string for an operation that does not use it")
        return p


SAMPLERS = [SelectiveEdits()]
GENERATORS = [SelectiveTarget]
TASKS = {"rw.selective_edit": ("selective_edits", "selective_target")}
