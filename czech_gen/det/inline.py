"""Inline edit instructions (#56): rw.apply_inline_edits.

A clean passage gets n_edits tags of the convention of czech_tasks/inline_edits.py, placed in
code on words and phrases of 1-3 words (within a line):

    delete     the words with the space that joins them (selective._delete_span), so the result
               has no doubled space: "do <delete>malého </delete>města"
    insert     a word or a phrase of 2-3 words of the same document with a following space,
               before a word: "do <insert>malého </insert>města"
    replace    a word by another word of the document (spec literal_share: the new value in
               straight quotation marks, written &quot; in the attribute)
    uppercase  1-3 words with a lower-case letter
    lowercase  1-3 words with an upper-case letter
    empty      (spec empty_share) one empty <insert></insert> or <delete></delete>: no change

Tags do not overlap; spec adjacent_share places a tag right after the previous one. The marked
text is a recorded replace_spans transform of the source span (each tag string replaces its
span, labelled with its operation), so validation recomputes it. The target is the source span
with the edits applied, expressed as text_edit edits of the marked input (each tag -> its
result).
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean
from czech_tasks import inline_edits as M

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, check_text_edit, clean_kind, main_text
from .selective import _delete_span

_WORD = re.compile(r"[^\W\d_]+")
OPS = ("delete", "insert", "replace", "uppercase", "lowercase")


def _words(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _WORD.finditer(text)]


def _runs(text: str, words: list, k: int) -> list[tuple[int, int]]:
    """Spans of k consecutive words joined by single spaces."""
    out = []
    for i in range(len(words) - k + 1):
        a, b = words[i][0], words[i + k - 1][1]
        if all(text[words[j][1]:words[j + 1][0]] == " " for j in range(i, i + k - 1)):
            out.append((a, b))
    return out


def _pick(rng, xs):
    return xs[int(rng.random() * len(xs))] if xs else None


def _weighted(rng, weights: dict):
    items = [(k, w) for k, w in weights.items() if w]
    x = rng.random() * sum(w for _, w in items)
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def plan_tags(text: str, doc_text: str, n: int, rng, spec: dict) -> list[list] | None:
    """n non-overlapping tags [start, end, tag string, op] on text (sorted), or None."""
    words = _words(text)
    if len(words) < 2 * n + 2:
        return None
    vocab = [w for w in dict.fromkeys(_WORD.findall(doc_text)) if len(w) >= 3]
    weights = spec.get("operations") or {"delete": 2, "insert": 2, "replace": 2, "uppercase": 1, "lowercase": 1}
    taken: list[tuple[int, int]] = []
    tags: list[list] = []

    def free(a, b):
        return all(b <= x or a >= y for x, y in taken) and not any(x == y == a or (x == y and a < x < b)
                                                                   for x, y in taken)

    n_empty = 1 if n and rng.random() < spec.get("empty_share", 0.1) else 0
    for i in range(n):
        for _attempt in range(20):
            op = "empty" if i < n_empty else _weighted(rng, weights)
            k = 1 + int(rng.random() * 3) if op in ("delete", "uppercase", "lowercase") else 1
            cands = _runs(text, words, k)
            if op == "lowercase":
                cands = [c for c in cands if text[c[0]:c[1]] != text[c[0]:c[1]].lower()]
            if tags and rng.random() < spec.get("adjacent_share", 0.2):          # right after the previous tag
                end = max(t[1] for t in tags)
                cands = [c for c in cands if c[0] >= end and not text[end:c[0]].strip(" ") and c[0] - end <= 1]
            span = _pick(rng, cands)
            if span is None:
                continue
            a, b = span
            src = text[a:b]
            if op == "delete":
                a, b = _delete_span(text, a, b)
                if "\n" in text[a:b]:
                    continue
                t = M.tag("delete", text[a:b])
            elif op == "insert" or op == "empty":
                b = a                                  # before the word
                if op == "empty":
                    t = M.tag("insert", "") if rng.random() < 0.5 else M.tag("delete", "")
                else:
                    phrase = _pick(rng, vocab)
                    if phrase is None:
                        continue
                    t = M.tag("insert", phrase + " ")
            elif op == "replace":
                new = _pick(rng, [w for w in vocab if w != src])
                if new is None:
                    continue
                if rng.random() < spec.get("literal_share", 0.1):
                    new = f'"{new}"'
                t = M.tag("replace", src, new)
            elif op == "uppercase":
                if src == src.upper():
                    continue
                t = M.tag("uppercase", src)
            else:
                if src == src.lower():
                    continue
                t = M.tag("lowercase", src)
            if not free(a, b):
                continue
            taken.append((a, b))
            tags.append([a, b, t, "insert" if t.startswith("<insert>") else
                         "delete" if t.startswith("<delete>") else op])
            break
        else:
            return None
    # an insertion and an edit starting at the same place: the insertion first (stable sort)
    tags.sort(key=lambda t: (t[0], t[1] > t[0]))
    return tags


def target_of(marked: str, tags: list[list]) -> dict:
    """text_edit of the marked input: each tag replaced by its result."""
    edits, shift = [], 0
    for s, e, t, op in tags:
        a = s + shift
        parsed = M.parse(t)
        if len(parsed) != 1 or parsed[0]["start"] != 0 or parsed[0]["end"] != len(t):
            raise ValueError(f"not one tag: {t!r}")
        p = parsed[0]
        edits.append({"start": a, "end": a + len(t), "original": t,
                      "replacement": M.result(p["op"], p["content"], p["new"]), "type": op})
        shift += len(t) - (e - s)
    out, cur = [], 0
    for x in edits:
        out.append(marked[cur:x["start"]])
        out.append(x["replacement"])
        cur = x["end"]
    out.append(marked[cur:])
    return {"text": "".join(out), "edits": edits}


class InlineTags(DetSampler):
    """rw.apply_inline_edits: a clean passage without tag strings and n_edits tags placed in code
    (plan_tags). Spec options: operations (weights), empty_share, adjacent_share, literal_share."""
    name = "inline_tags"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or not ctx.text_ok(raw, spec) or M.has_markup(raw):
            return None
        n = int(params.get("n_edits", 3))
        params["n_edits"] = n
        derived = []
        text = raw
        if n:
            tags = plan_tags(raw, doc["text"], n, ctx.rng(task["id"], "tags", doc["id"]), spec)
            if tags is None:
                return None
            tp = {"edits": tags, "recipe": {"rule": f"{self.name}-{self.version}",
                                            "convention": "czech_tasks.inline_edits"}}
            text = apply_transform("replace_spans", raw, tp)
            if not 0.5 <= len(M.apply(text)) / len(text) <= 2.0:       # the corrected_text length check
                return None
            derived = [{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}]
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


class InlineApplied(LocalGenerator):
    """text_edit: the marked input with every tag replaced by its result."""
    name = "inline_applied"
    version = "1"
    method = "deterministic"
    tools = {"markup": "czech_tasks.inline_edits (tag convention, parse / apply / revert)"}

    def target(self, instance):
        d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
        try:
            return target_of(instance["input"]["text"], d["params"]["edits"] if d else [])
        except (ValueError, M.MarkupError) as e:
            raise Reject(str(e)) from e

    def validate(self, rec, target):
        inp = rec["input"]["text"]
        p = check_text_edit(inp, target, set(OPS))
        if len(target["edits"]) != int(rec["parameters"]["n_edits"]):
            p.append(f"{len(target['edits'])} tags, n_edits={rec['parameters']['n_edits']}")
        try:
            if M.apply(inp) != target["text"]:
                p.append("applying the markup to the input does not give the target")
            if M.revert(inp) != main_text(self.pool, rec):
                p.append("reverting the markup does not give the source span")
        except M.MarkupError as e:
            p.append(f"the input markup: {e}")
        return p


SAMPLERS = [InlineTags()]
GENERATORS = [InlineApplied]
TASKS = {"rw.apply_inline_edits": ("inline_tags", "inline_applied")}
