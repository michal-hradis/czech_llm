"""Monolingual unit alignment and original-continuation selection with known targets (#28, #14).

seg.unit_align: two versions of one known passage. Version 1 is its sentences (ids 1, 2, ...);
version 2 (ids A, B, ...) is the same text divided differently (sentences merged or split at a
clause boundary, or printed lines that ignore sentence ends), optionally with OCR noise or
stripped diacritics, partially reordered, with units left out or units of another document
added. Every unit of version 2 is a source span (with a recorded noise transform), so the
alignment follows from the spans alone: two units correspond when their spans in the same
document overlap. A unit of another document corresponds to nothing.

seg.continuation_select: a context of consecutive sentences and 2-5 candidate continuations of
the same number of sentences; one of them (or, with may_be_none, none) is the text that follows
the context in the source. The label is the origin of the candidate (which one continues the
source), not a claim that the others could not continue it. Distractors come from other
documents of the same period, genre and text origin, or from other places of the same document;
their length is close to that of the original continuation.

Paragraph level (#14, parameter `unit`): seg.unit_align aligns 3-5 paragraphs with the same
text merged or split at a sentence end (`resegmented`) or cut into page-like chunks of 40-90
words that ignore paragraph ends (`lines`); seg.continuation_select offers whole paragraphs after
a context of 1-2 paragraphs. Hard distractors (`distractors: similar_documents`) are runs of other
documents ranked by BM25 against the context: lexical similarity only picks harder distractors,
the label is still the provenance of the candidates.
"""

from __future__ import annotations

import re
import string

from czech_bench.silver import BM25, terms
from czech_bench.text import letter_ratio, looks_clean, words

from .. import units
from ..interfaces import LocalGenerator
from ..schema import item_id, make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, seed_of, words_ok
from .segmentation import _LIST_ITEM, TEXT_ORIGINS_WITH_SENTENCES, _distractor_index, _good_item, sentence_runs

LETTERS = string.ascii_uppercase
_CLAUSE_BREAK = re.compile(r"[,;:]\s+|\s+[–—-]\s+")
_WORD = re.compile(r"\S+")


def _norm(t: str) -> str:
    return " ".join(t.split())


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


PARA_WORDS = (12, 120)
MAX_GAP = 12           # whitespace between the context and its continuation (a blank line and indentation)


def good_paragraph(t: str, lo: int = PARA_WORDS[0], hi: int = PARA_WORDS[1]) -> bool:
    """A paragraph block usable as a unit: one line (no layout breaks inside), mostly letters, not a
    list item, with at least two sentences or 12 words."""
    return lo <= len(words(t)) <= hi and letter_ratio(t) >= 0.75 and not _LIST_ITEM.match(t) and "\n" not in t \
        and t[:1].isupper() and looks_clean(t)


def paragraph_runs(text: str, n: int) -> list[list[tuple[int, int]]]:
    """Runs of n consecutive paragraph blocks, each a good paragraph, all distinct."""
    blocks = units.block_spans(text)
    runs = []
    for k in range(len(blocks) - n + 1):
        run = blocks[k:k + n]
        ts = [text[a:b] for a, b in run]
        if all(good_paragraph(t) for t in ts) and len(set(ts)) == n:
            runs.append(run)
    return runs


def page_units(text: str, span: tuple[int, int], width: int) -> list[tuple[int, int]]:
    """The span cut into page-like chunks of about `width` words at sentence ends; a chunk may
    end inside a paragraph and continue over a paragraph break (n:m with the paragraphs)."""
    out, cur, n = [], None, 0
    for a, b in units.sentence_spans(text, span[0], span[1]):
        cur = (a, b) if cur is None else (cur[0], b)
        n += len(words(text[a:b]))
        if n >= width:
            out.append(cur)
            cur, n = None, 0
    if cur is not None:
        out.append(cur)
    return out


def paragraph_resegment(text: str, spans: list[tuple[int, int]], rng) -> list[tuple[int, int]] | None:
    """Paragraphs merged with the next one (2:1) or split at a sentence end (1:2); at least one
    unit is changed."""
    def split(sp):
        ss = units.sentence_spans(text, *sp)
        if len(ss) < 2:
            return None
        k = max(1, min(len(ss) - 1, round(len(ss) / 2)))
        return [(ss[0][0], ss[k - 1][1]), (ss[k][0], ss[-1][1])]
    out, i, changed = [], 0, False
    while i < len(spans):
        x = rng.random()
        if x < 0.3 and i + 1 < len(spans):
            out.append((spans[i][0], spans[i + 1][1]))
            i, changed = i + 2, True
            continue
        if x < 0.65 and split(spans[i]):
            out += split(spans[i])
            i, changed = i + 1, True
            continue
        out.append(spans[i])
        i += 1
    if not changed:
        k = rng.randrange(len(spans) - 1)
        return spans[:k] + [(spans[k][0], spans[k + 1][1])] + spans[k + 2:]
    return out


# ----------------------------------------------------------------------------- unit alignment

def clause_split(text: str, span: tuple[int, int], min_words: int = 3) -> list[tuple[int, int]] | None:
    """Two spans of one sentence divided after a comma, semicolon, colon or dash (the delimiter
    stays with the first part), each with at least min_words words; the most balanced split."""
    a, b = span
    s = text[a:b]
    best = None
    for m in _CLAUSE_BREAK.finditer(s):
        left, right = s[:m.start()] + s[m.start():m.end()].rstrip(), s[m.end():]
        nl, nr = len(words(left)), len(words(right))
        if nl < min_words or nr < min_words:
            continue
        cut = abs(nl - nr)
        if best is None or cut < best[0]:
            best = (cut, (a, a + len(left)), (a + m.end(), b))
    return [best[1], best[2]] if best else None


def resegment(text: str, spans: list[tuple[int, int]], rng) -> list[tuple[int, int]] | None:
    """Sentences merged with the next one (2:1) or split at a clause boundary (1:2); at least one
    of the units is changed."""
    out, i, changed = [], 0, False
    while i < len(spans):
        x = rng.random()
        if x < 0.3 and i + 1 < len(spans):
            out.append((spans[i][0], spans[i + 1][1]))
            i, changed = i + 2, True
            continue
        if x < 0.65:
            parts = clause_split(text, spans[i])
            if parts:
                out += parts
                i, changed = i + 1, True
                continue
        out.append(spans[i])
        i += 1
    if not changed:
        for i in rng.sample(range(len(spans)), len(spans)):
            parts = clause_split(text, spans[i])
            if parts:
                return [s for k, sp in enumerate(spans) for s in (parts if k == i else [sp])]
        k = rng.randrange(len(spans) - 1)
        return spans[:k] + [(spans[k][0], spans[k + 1][1])] + spans[k + 2:]
    return out


def line_units(text: str, span: tuple[int, int], width: int) -> list[tuple[int, int]]:
    """The span laid out as printed lines of at most `width` characters (breaks at spaces only;
    a line may end inside a sentence and the next sentence may start inside a line)."""
    lines, cur = [], None
    for m in _WORD.finditer(text, span[0], span[1]):
        if cur is not None and m.end() - cur[0] > width:
            lines.append(cur)
            cur = None
        cur = (m.start(), m.end()) if cur is None else (cur[0], m.end())
    if cur is not None:
        lines.append(cur)
    return lines


def _foreign_unit(ctx, task, doc, item_words, seg: str, width: int, purpose: str, unit: str = "sentence"):
    """A sentence (a paragraph) of another document of the same split, period, genre and text
    origin (another component); for line (page) units its first line (page)."""
    cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
    rng = ctx.rng(task["id"], purpose, doc["id"])
    for _ in range(12):
        if not cands:
            return None
        other = cands[rng.randrange(len(cands))]
        if other["component"] == doc["component"]:
            continue
        if unit == "paragraph":
            ss = [b for b in units.block_spans(other["text"]) if good_paragraph(other["text"][b[0]:b[1]])]
        else:
            ss = [s for s in _sentences(other) if _good_item(other["text"][s[0]:s[1]], *item_words)
                  and other["text"][s[0]:s[1]][:1].isupper()]
        if not ss:
            continue
        span = ss[rng.randrange(len(ss))]
        if unit == "paragraph":
            if seg == "lines":
                span = page_units(other["text"], span, width)[0]
        elif seg == "lines":
            span = line_units(other["text"], span, width)[0]
        elif seg == "resegmented" and rng.random() < 0.4:
            parts = clause_split(other["text"], span)
            span = parts[rng.randrange(2)] if parts else span
        return other, span
    return None


def _sentences(doc):
    return units.sentence_spans(doc["text"])


class AlignVersions(DetSampler):
    """seg.unit_align: version 1 = 3-8 consecutive sentences of one paragraph (ids 1..n);
    version 2 (ids A, B, ...) = the same text as source spans of the document, divided by
    `segmentation`, with `noise` as a recorded transform of every unit, with `reordered` one or
    two units moved, and with allow_unaligned 0-2 units left out and 0-2 sentences of another
    document added (both may be 0). A plain copy (same segmentation, no noise, no reordering, no
    unaligned units) is never generated."""
    name = "align_versions"
    version = "1"
    ITEM_WORDS = (4, 45)
    MAX_RIGHT = 20
    SUPPORTED = {"segmentation": ("same", "resegmented", "lines"), "noise": ("none", "ocr", "diacritics"),
                 "unit": ("sentence", "paragraph")}
    N_PARAGRAPHS = (3, 5)

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        seg, noise = params["segmentation"], params["noise"]
        unit = params.get("unit", "sentence")
        reordered, unaligned = bool(params["reordered"]), bool(params["allow_unaligned"])
        if seg == "same" and noise == "none" and not reordered and not unaligned:
            return None                                   # the input would answer itself
        tid, did = task["id"], doc["id"]
        rng = ctx.rng(tid, "n", did)
        if unit == "paragraph":
            n = rng.randint(*self.N_PARAGRAPHS)
        else:
            n = int(params["n_units"]) if "n_units" in (spec.get("parameters") or {}) \
                else rng.randint(*spec.get("n_units", [3, 8]))
        text = doc["text"]
        left = paragraph_runs(text, n) if unit == "paragraph" else sentence_runs(text, n, self.ITEM_WORDS)
        left = left[int(ctx.u(tid, "pos", did) * len(left))] if left else None
        if not left:
            return None
        joined = " ".join(text[a:b] for a, b in left)
        if not ctx.text_ok(joined, spec) or not looks_clean(joined):
            return None
        width = rng.randint(35, 70) if unit == "sentence" else rng.randint(40, 90)    # characters / words
        if seg == "same":
            right = list(left)
        elif seg == "resegmented":
            right = paragraph_resegment(text, left, rng) if unit == "paragraph" else resegment(text, left, rng)
        elif unit == "paragraph":
            right = page_units(text, (left[0][0], left[-1][1]), width)
        else:
            right = line_units(text, (left[0][0], left[-1][1]), width)
        if not right or len(right) < 2:
            return None
        right = [(doc, s) for s in right]
        if unaligned:
            k_del = min(rng.choice([0, 1, 1, 2]), len(right) - 2)
            for _ in range(k_del):
                del right[rng.randrange(len(right))]
            for k in range(rng.choice([0, 1, 1, 2])):
                x = _foreign_unit(ctx, task, doc, self.ITEM_WORDS, seg, width, f"foreign{k}", unit)
                if x is None:
                    return None
                right.insert(rng.randint(0, len(right)), x)
        if reordered:
            before = list(right)
            for _ in range(rng.choice([1, 1, 2])):
                u = right.pop(rng.randrange(len(right)))
                right.insert(rng.randrange(len(right) + 1), u)
            if right == before:
                right[0], right[1] = right[1], right[0]
        if len(right) > self.MAX_RIGHT:
            return None
        params["n_units"] = n
        params["unit"] = unit
        if not words_ok([joined] + [d["text"][a:b] for d, (a, b) in right], spec):
            return None
        inp = {"left": {str(i + 1): text[a:b] for i, (a, b) in enumerate(left)}, "right": {}}
        sources = [source_ref(doc, s, "main", f"left.{i + 1}") for i, s in enumerate(left)]
        derived = []
        for k, (d, s) in enumerate(right):
            rid = LETTERS[k]
            raw = d["text"][s[0]:s[1]]
            if noise == "ocr":
                tp = {"cer": round(0.02 + 0.05 * ctx.u(tid, "cer", did), 3), "seed": seed_of(ctx, tid, "noise", did, k)}
                value = apply_transform("ocr_noise", raw, tp)
                derived.append({"field": f"right.{rid}", "kind": "transform", "transform": "ocr_noise", "params": tp})
            elif noise == "diacritics":
                tp = {"share": 1.0 if ctx.u(tid, "share", did) < 0.5 else 0.6, "seed": seed_of(ctx, tid, "noise", did, k)}
                value = apply_transform("strip_diacritics", raw, tp)
                derived.append({"field": f"right.{rid}", "kind": "transform", "transform": "strip_diacritics",
                                "params": tp})
            else:
                value = raw
            inp["right"][rid] = value
            sources.append(source_ref(d, s, "main" if d is doc else "distractor", f"right.{rid}"))
        if len(set(inp["right"].values())) < len(inp["right"]):
            return None
        # a unit of another document must not read exactly like a unit of version 1 (it is labelled
        # unmatched): neither its source text nor its shown text
        left_texts = {_norm(t) for t in inp["left"].values()}
        for k, (d, s) in enumerate(right):
            if d is not doc and ({_norm(d["text"][s[0]:s[1]]), _norm(inp["right"][LETTERS[k]])} & left_texts):
                return None
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


def alignment_pairs(sources: list[dict]) -> list[list]:
    """Pairs [left id, right id] of units whose spans in the main document overlap, in left id
    order then right id order; [left id, None] for a left unit without a counterpart and
    [None, right id] (after them) for a right unit without one."""
    main = next(s["doc_id"] for s in sources if s["field"].startswith("left."))
    left = [(s["field"].split(".", 1)[1], (s["start"], s["end"])) for s in sources if s["field"].startswith("left.")]
    right = [(s["field"].split(".", 1)[1], s) for s in sources if s["field"].startswith("right.")]
    left.sort(key=lambda x: int(x[0]))
    right.sort(key=lambda x: x[0])
    pairs, matched = [], set()
    for lid, ls in left:
        hits = [rid for rid, s in right if s["doc_id"] == main and s["role"] == "main" and _overlap(ls, (s["start"], s["end"]))]
        pairs += [[lid, r] for r in hits] or [[lid, None]]
        matched.update(hits)
    pairs += [[None, rid] for rid, _ in right if rid not in matched]
    return pairs


class AlignedUnits(LocalGenerator):
    """The alignment computed from the units' source spans."""
    name = "aligned_units"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        return {"pairs": alignment_pairs(instance["sources"])}

    def validate(self, rec, target):
        p = []
        left, right = set(rec["input"]["left"]), set(rec["input"]["right"])
        pairs = [tuple(x) for x in target["pairs"]]
        if len(set(pairs)) != len(pairs):
            p.append("a repeated pair")
        if {a for a, _ in pairs if a is not None} != left:
            p.append("not every unit of version 1 occurs exactly in the pairs")
        if {b for _, b in pairs if b is not None} != right:
            p.append("not every unit of version 2 occurs in the pairs")
        foreign = {s["field"].split(".", 1)[1] for s in rec["sources"] if s["role"] == "distractor"}
        if any(b in foreign and a is not None for a, b in pairs):
            p.append("a unit of another document is aligned")
        if not rec["parameters"].get("allow_unaligned") and any(a is None or b is None for a, b in pairs):
            p.append("an unaligned unit although allow_unaligned is false")
        if any(a is None and b not in foreign for a, b in pairs):
            p.append("a unit of the document without a counterpart")
        left_texts = {_norm(t) for t in rec["input"]["left"].values()}
        if any(_norm(rec["input"]["right"][b]) in left_texts for b in foreign if b in rec["input"]["right"]):
            p.append("a unit of another document reads exactly like a unit of version 1")
        return p


# ----------------------------------------------------------------------------- continuation

def _runs(text: str, m: int, item_words) -> list[tuple[int, int]]:
    """Spans of m consecutive good sentences inside one paragraph."""
    return [(r[0][0], r[-1][1]) for r in sentence_runs(text, m, item_words)]


class ContinuationCandidates(DetSampler):
    """seg.continuation_select: k = 2-5 consecutive sentences of a paragraph as the context and
    the next m = 1-2 sentences of the same paragraph as the original continuation; the other
    candidates are runs of m sentences from other documents of the same period, genre and text
    origin (another component) and/or from other places of the same document, never adjacent
    to the context or the continuation, with 0.6-1.6 times the continuation's word count. With
    may_be_none a share (spec none_share, default 0.15) shows only such distractors."""
    name = "continuation_candidates"
    version = "2"
    ITEM_WORDS = (4, 45)
    SUPPORTED = {"distractors": ("other_documents", "same_document", "mixed", "similar_documents"),
                 "unit": ("sentences", "paragraph")}
    SIMILAR_POOL = 40          # other documents whose runs are ranked by lexical similarity

    def _runs_of(self, text: str, m: int, unit: str) -> list[tuple[int, int]]:
        if unit == "paragraph":
            return [b for b in units.block_spans(text) if good_paragraph(text[b[0]:b[1]])]
        return _runs(text, m, self.ITEM_WORDS)

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        unit = params.get("unit", "sentences")
        tid, did, text = task["id"], doc["id"], doc["text"]
        rng = ctx.rng(tid, "n", did)
        k, m = (rng.randint(1, 2), 1) if unit == "paragraph" else (rng.randint(2, 5), rng.choice([1, 1, 2]))
        n_cand = int(params["n_candidates"]) if "n_candidates" in (spec.get("parameters") or {}) \
            else rng.randint(*spec.get("n_candidates", [2, 5]))
        runs = paragraph_runs(text, k + m) if unit == "paragraph" else sentence_runs(text, k + m, self.ITEM_WORDS)
        run = runs[int(ctx.u(tid, "pos", did) * len(runs))] if runs else None
        if not run:
            return None
        cspan, tspan = (run[0][0], run[k - 1][1]), (run[k][0], run[-1][1])
        context, cont = text[cspan[0]:cspan[1]], text[tspan[0]:tspan[1]]
        if not ctx.text_ok(context + " " + cont, spec) or not looks_clean(context + " " + cont):
            return None
        if not cont[:1].isupper():                    # the same rule as for every distractor
            return None
        none = bool(params.get("may_be_none")) and ctx.u(tid, "none", did) < spec.get("none_share", 0.15)
        need = n_cand if none else n_cand - 1
        w = len(words(cont))
        fits = lambda s: 0.6 * w <= len(words(s)) <= 1.6 * w            # noqa: E731
        mode = params["distractors"]
        n_same = {"same_document": need, "other_documents": 0, "similar_documents": 0}.get(
            mode, rng.randint(1, max(1, need - 1)) if need > 1 else rng.randint(0, 1))
        chosen = []
        if n_same:
            # the unit right before the context and right after the continuation are excluded
            sents = units.block_spans(text) if unit == "paragraph" else _sentences(doc)
            lo = max([s[0] for s in sents if s[1] <= cspan[0]][-1:] or [cspan[0]])
            hi = min([s[1] for s in sents if s[0] >= tspan[1]][:1] or [tspan[1]])
            pool = [s for s in self._runs_of(text, m, unit) if not _overlap(s, (lo, hi)) and fits(text[s[0]:s[1]])]
            pool = [s for s in pool if text[s[0]:s[1]][:1].isupper()]
            rng.shuffle(pool)
            picked = []
            for s in pool:
                if all(not _overlap(s, t) for t in picked):
                    picked.append(s)
                if len(picked) == n_same:
                    break
            if len(picked) < n_same:
                return None
            chosen += [(doc, s) for s in picked]
        cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
        tries, used = 0, {doc["component"]}
        if mode == "similar_documents" and len(chosen) < need:
            # hard distractors: runs of SIMILAR_POOL other documents ranked by BM25 against the
            # context; one per document. Lexical similarity only picks distractors, it is not a
            # relevance label: the target is still the provenance of the candidates
            others = [d for d in (cands[rng.randrange(len(cands))] for _ in range(3 * self.SIMILAR_POOL) if cands)
                      if d["component"] != doc["component"]]
            seen, pool = set(), []
            for d in others:
                if d["id"] in seen or len(seen) >= self.SIMILAR_POOL:
                    continue
                seen.add(d["id"])
                pool += [(d, sp) for sp in self._runs_of(d["text"], m, unit)
                         if fits(d["text"][sp[0]:sp[1]]) and d["text"][sp[0]:sp[1]][:1].isupper()]
            if not pool:
                return None
            index = BM25([terms(d["text"][sp[0]:sp[1]]) for d, sp in pool])
            for i in index.top(terms(context), len(pool)):
                d, sp = pool[i]
                if d["component"] in used:
                    continue
                used.add(d["component"])
                chosen.append((d, sp))
                if len(chosen) == need:
                    break
            if len(chosen) < need:
                return None
        while len(chosen) < need:
            tries += 1
            if tries > 30 or not cands:
                return None
            other = cands[rng.randrange(len(cands))]
            if other["component"] in used:
                continue
            pool = [s for s in self._runs_of(other["text"], m, unit)
                    if fits(other["text"][s[0]:s[1]]) and other["text"][s[0]:s[1]][:1].isupper()]
            if not pool:
                continue
            used.add(other["component"])
            chosen.append((other, pool[rng.randrange(len(pool))]))
        entries = ([] if none else [(doc, tspan, "candidate")]) + [(d, s, "distractor") for d, s in chosen]
        rng.shuffle(entries)
        texts = [d["text"][s[0]:s[1]] for d, s, _ in entries]
        if len(set(texts)) < len(texts) or not all(looks_clean(t) for t in texts):
            return None
        if none and shows_continuation(cont, texts):
            return None
        if not words_ok([context] + texts, spec):
            return None
        params["n_candidates"] = n_cand
        params["unit"] = unit
        cand = {item_id(d["id"], *s): t for (d, s, _), t in zip(entries, texts)}
        sources = [source_ref(doc, cspan, "main", "text")] + \
                  [source_ref(d, s, role, f"candidates.{item_id(d['id'], *s)}") for d, s, role in entries]
        return make_instance(task_id=tid, parameters=params, input={"text": context, "candidates": cand},
                             sources=sources, sampler=self.info(), seed=ctx.seed, strata=stratum)


def shows_continuation(cont: str, texts: list[str]) -> bool:
    """With the original continuation left out (none), a distractor elsewhere may still be its
    exact text (a repeated passage); such an item would label the right answer as wrong."""
    return _norm(cont) in {_norm(t) for t in texts}


def continuation_of(sources: list[dict]) -> list[str]:
    """The candidate whose span in the context's document starts right after the context (only
    the whitespace between two sentences or two paragraphs in between), or none. Same-document
    distractors never start there: the unit after the continuation is excluded with it, and any
    other run starting so close would overlap the continuation."""
    ctx = next(s for s in sources if s["field"] == "text")
    return [s["field"].split(".", 1)[1] for s in sources
            if s["field"].startswith("candidates.") and s["doc_id"] == ctx["doc_id"]
            and 0 < s["start"] - ctx["end"] <= MAX_GAP]


class OriginalContinuation(LocalGenerator):
    """The candidate that follows the context in the source (by span), or none."""
    name = "original_continuation"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        return {"selected": continuation_of(instance["sources"])}

    def validate(self, rec, target):
        p = []
        sel = target["selected"]
        roles = {s["field"].split(".", 1)[1]: s["role"] for s in rec["sources"] if s["field"].startswith("candidates.")}
        if len(sel) > 1:
            p.append("more than one original continuation")
        if any(roles.get(x) != "candidate" for x in sel) or sum(r == "candidate" for r in roles.values()) != len(sel):
            p.append("the selection disagrees with the candidates' source roles")
        if not sel and not rec["parameters"].get("may_be_none"):
            p.append("no original continuation although may_be_none is false")
        if len(roles) != rec["parameters"].get("n_candidates"):
            p.append("n_candidates differs from the number of candidates")
        return p


SAMPLERS = [AlignVersions(), ContinuationCandidates()]
GENERATORS = [AlignedUnits, OriginalContinuation]
TASKS = {"seg.unit_align": ("align_versions", "aligned_units"),
         "seg.continuation_select": ("continuation_candidates", "original_continuation")}
