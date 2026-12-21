"""Segmentation and discourse-order tasks with known targets (#22).

The target is the document's own structure: the original order of sentences, paragraphs or OCR
lines, the gold sentence segmentation of UD, the paragraph breaks of the source, the position a
sentence was removed from, or the item inserted from another document. Items keep opaque, stable
canonical ids (schema.item_id); student-facing letters or numbers are a rendering (#24).
"""

from __future__ import annotations

import re

from czech_bench.cases import _shuffle_ids
from czech_bench.text import letter_ratio, looks_clean, words

from .. import units
from ..fixtures import ReorderTarget
from ..interfaces import LocalGenerator, Reject
from ..schema import item_id, make_instance, source_ref
from ..transforms import apply as apply_transform
from . import ud
from .common import DetSampler, clean_kind, words_ok

TEXT_ORIGINS_WITH_SENTENCES = ("born_digital", "transcription", "ocr_corrected")
_LIST_ITEM = re.compile(r"^\s*([-•*–]|\d+[.)]|[a-z][.)])\s")


def _good_item(t: str, lo: int, hi: int) -> bool:
    n = len(words(t))
    return lo <= n <= hi and letter_ratio(t) >= 0.75 and not _LIST_ITEM.match(t) and "\n" not in t


def sentence_runs(text: str, n: int, item_words: tuple[int, int]) -> list[list[tuple[int, int]]]:
    """Runs of n consecutive sentences inside one paragraph block, each a good item."""
    runs = []
    for a, b in units.block_spans(text):
        ss = units.sentence_spans(text, a, b)
        for k in range(len(ss) - n + 1):
            run = ss[k:k + n]
            ts = [text[x:y] for x, y in run]
            if all(_good_item(t, *item_words) for t in ts) and len(set(ts)) == n:
                runs.append(run)
    return runs


def _pick(runs: list, u: float):
    return runs[int(u * len(runs))] if runs else None


def _items_instance(ctx, task, doc, stratum, spans, shown, params, sampler, extra=None):
    """items {id: text} in the presentation order `shown` (indices into spans)."""
    ids = [item_id(doc["id"], a, b) for a, b in spans]
    items = {ids[i]: doc["text"][spans[i][0]:spans[i][1]] for i in shown}
    sources = [source_ref(doc, spans[i], "main", f"items.{ids[i]}") for i in shown]
    if extra:
        pos, xdoc, xspan = extra
        xid = item_id(xdoc["id"], *xspan)
        keys = list(items)
        keys.insert(pos, xid)
        items = {k: (items[k] if k != xid else xdoc["text"][xspan[0]:xspan[1]]) for k in keys}
        sources.insert(pos, source_ref(xdoc, xspan, "distractor", f"items.{xid}"))
    return make_instance(task_id=task["id"], parameters=params, input={"items": items}, sources=sources,
                         sampler=sampler.info(), seed=ctx.seed, strata=stratum)


# ----------------------------------------------------------------------------- reorder

class ReorderUnits(DetSampler):
    """seg.reorder: n consecutive units of one document in a shuffled presentation order that is
    not the identity and keeps at most half of the items in place.

    unit=sentence: sentences of one paragraph (edited text, transcriptions);
    unit=paragraph: consecutive single-line paragraphs;
    unit=line: consecutive lines of one OCR block (the original line breaks are the units)."""
    name = "reorder_units"
    version = "1"
    LIMITS = {"sentence": (4, 50), "paragraph": (12, 150), "line": (3, 20)}
    SUPPORTED = {"unit": ("sentence", "paragraph", "line")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        unit = params["unit"]
        rng = ctx.rng(task["id"], "n", doc["id"])
        if "n_items" in params:                        # configured: a value or a choice
            n = int(params["n_items"])
        else:                                          # else uniform within the catalogue's 3-8
            n = rng.randint(3, 8)
        item_words = tuple(spec.get("item_words", self.LIMITS[unit]))
        text = doc["text"]
        u = ctx.u(task["id"], "pos", doc["id"])
        if unit == "sentence":
            if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
                return None
            spans = _pick(sentence_runs(text, n, item_words), u)
        elif unit == "paragraph":
            blocks = units.block_spans(text)
            runs = [blocks[k:k + n] for k in range(len(blocks) - n + 1)
                    if all(_good_item(text[a:b], *item_words) for a, b in blocks[k:k + n])]
            spans = _pick(runs, u)
        elif unit == "line":
            if doc["text_origin"] != "ocr":
                return None
            runs = []
            for a, b in units.block_spans(text):
                ls = units.line_spans(text, a, b)
                runs += [ls[k:k + n] for k in range(len(ls) - n + 1)
                         if all(_good_item(text[x:y], *item_words) for x, y in ls[k:k + n])]
            spans = _pick(runs, u)
        else:
            raise ValueError(f"{self.name}: unit={unit} is not generated")
        if not spans:
            return None
        joined = " ".join(text[a:b] for a, b in spans)
        if not ctx.text_ok(joined, spec) or not words_ok([joined], spec) or \
                (unit != "line" and not looks_clean(joined)):
            return None
        perm = _shuffle_ids(n, rng)                    # perm[k] = original index shown at position k
        params["n_items"] = n
        return _items_instance(ctx, task, doc, stratum, spans, perm, params, self)


class DocumentOrder(ReorderTarget):
    """The item ids in document order (by source offset)."""
    name = "document_order_v2"
    version = "1"

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if target["order"] == list(rec["input"]["items"]):
            p.append("the presentation order is already the document order")
        if len(target["order"]) != rec["parameters"].get("n_items"):
            p.append("n_items differs from the number of items")
        return p


# ----------------------------------------------------------------------------- split

class SplitUnits(DetSampler):
    """seg.split, input_layout single_line: consecutive segments joined into one line.

    unit=sentence: UD documents only, so the boundaries are the treebank's gold sentence
    segmentation (including abbreviations and ordinals). A share of the inputs (spec
    single_share, default 0.08) is one sentence that contains a non-final period.
    unit=paragraph: whole paragraphs of clean text (the source's blank-line breaks)."""
    name = "split_units"
    version = "1"
    SUPPORTED = {"unit": ("sentence", "paragraph"), "input_layout": ("single_line",)}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        unit = params["unit"]
        u = ctx.u(task["id"], "pos", doc["id"])
        lo, hi = spec["length_words"]
        if unit == "sentence":
            sents = ud.sentence_spans(doc)
            if not sents:
                return None
            # gold sentences only where every segment is a real sentence: >= 3 words and final
            # punctuation (UD also keeps headings and captions as sentences)
            good = [len(words(doc["text"][a:b])) >= 3 and re.search(r"[.!?…:\"“”)]$", doc["text"][a:b])
                    for a, b in sents]
            single = ctx.u(task["id"], "single", doc["id"]) < spec.get("single_share", 0.08)
            if single:
                cands = [[s] for s, g in zip(sents, good) if g and re.search(r"\.\s+\S", doc["text"][s[0]:s[1]].rstrip(". "))
                         and lo <= len(words(doc["text"][s[0]:s[1]])) <= hi]
            else:
                n = ctx.rng(task["id"], "n", doc["id"]).randint(*spec.get("n_segments", [2, 6]))
                cands = []
                for k in range(len(sents) - n + 1):
                    if not all(good[k:k + n]):
                        continue
                    run = sents[k:k + n]
                    nw = len(words(doc["text"][run[0][0]:run[-1][1]]))
                    if lo <= nw <= hi:
                        cands.append(run)
            run = _pick(cands, u)
            if not run:
                return None
            span = (run[0][0], run[-1][1])
        elif unit == "paragraph":
            if clean_kind(doc) is None:
                return None
            n = ctx.rng(task["id"], "n", doc["id"]).randint(*spec.get("n_segments", [2, 5]))
            blocks = units.block_spans(doc["text"])
            cands = [(blocks[k][0], blocks[k + n - 1][1]) for k in range(len(blocks) - n + 1)
                     if lo <= len(words(doc["text"][blocks[k][0]:blocks[k + n - 1][1]])) <= hi]
            span = _pick(cands, u)
            if not span:
                return None
        else:
            raise ValueError(f"{self.name}: unit={unit} is not generated")
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        tp = {"keep_paragraphs": False}
        text = apply_transform("join_lines", raw, tp)
        derived = [{"field": "text", "kind": "transform", "transform": "join_lines", "params": tp}] if text != raw else []
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata=stratum, derived=derived)


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class GoldSegments(LocalGenerator):
    """The segments of the source span: UD gold sentences (unit sentence) or the source's
    paragraph blocks (unit paragraph), with whitespace collapsed as in the input."""
    name = "gold_segments"
    version = "1"
    method = "deterministic"
    tools = {"ud_czech": ud.version()}

    def target(self, instance):
        s = instance["sources"][0]
        doc = self.pool.get(s["doc_id"])
        if instance["parameters"]["unit"] == "sentence":
            spans = [x for x in (ud.sentence_spans(doc) or []) if x[0] >= s["start"] and x[1] <= s["end"]]
        else:
            spans = [x for x in units.block_spans(doc["text"]) if x[0] >= s["start"] and x[1] <= s["end"]]
        if not spans:
            raise Reject("no gold segments in the source span")
        return {"segments": [_collapse(doc["text"][a:b]) for a, b in spans]}

    def validate(self, rec, target):
        p = []
        if " ".join(target["segments"]) != rec["input"]["text"]:
            p.append("the segments joined by a space are not the input")
        if any(not x.strip() for x in target["segments"]):
            p.append("an empty segment")
        return p


# ----------------------------------------------------------------------------- distractors

def _distractor_index(pool) -> dict:
    """(period, genre, text_origin) -> documents, built once per pool."""
    idx = getattr(pool, "_distractor_index", None)
    if idx is None:
        idx = {}
        for d in pool.docs():
            idx.setdefault((d.get("period"), d.get("genre"), d["text_origin"]), []).append(d)
        for v in idx.values():
            v.sort(key=lambda d: d["id"])
        pool._distractor_index = idx
    return idx


def distractor_sentence(ctx, task, doc, item_words, purpose: str):
    """A sentence from another document of the same split, period, genre and text origin (another
    split component, so not the same text in another edition): same orthography and noise, so
    surface cues do not give it away. Easy difficulty: a random such document (no retriever)."""
    cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
    rng = ctx.rng(task["id"], purpose, doc["id"])
    for _ in range(12):
        if not cands:
            return None
        other = cands[rng.randrange(len(cands))]
        if other["component"] == doc["component"]:
            continue
        ss = [s for s in units.sentence_spans(other["text"]) if _good_item(other["text"][s[0]:s[1]], *item_words)
              and other["text"][s[0]:s[1]][:1].isupper()]
        if ss:
            return other, ss[rng.randrange(len(ss))]
    return None


# ----------------------------------------------------------------------------- intruder

class IntruderItems(DetSampler):
    """seg.intruder, unit sentence, difficulty easy: 3-9 consecutive sentences of one paragraph
    in document order, with one sentence of another document (distractor_sentence) inserted at
    a non-initial position; with may_be_none, a share (spec none_share, default 0.15) has none."""
    name = "intruder_items"
    version = "1"
    ITEM_WORDS = (4, 40)
    SUPPORTED = {"unit": ("sentence",), "difficulty": ("easy",)}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        rng = ctx.rng(task["id"], "n", doc["id"])
        n = rng.randint(*spec.get("n_items", [3, 9]))
        spans = _pick(sentence_runs(doc["text"], n, self.ITEM_WORDS), ctx.u(task["id"], "pos", doc["id"]))
        if not spans:
            return None
        joined = " ".join(doc["text"][a:b] for a, b in spans)
        if not ctx.text_ok(joined, spec) or not looks_clean(joined):
            return None
        none = params.get("may_be_none") and ctx.u(task["id"], "none", doc["id"]) < spec.get("none_share", 0.15)
        if none:
            if not words_ok([joined], spec):
                return None
            return _items_instance(ctx, task, doc, stratum, spans, list(range(n)), params, self)
        x = distractor_sentence(ctx, task, doc, self.ITEM_WORDS, "intruder")
        if x is None or not words_ok([joined, x[0]["text"][x[1][0]:x[1][1]]], spec):
            return None
        pos = rng.randint(1, n)                        # never first
        return _items_instance(ctx, task, doc, stratum, spans, list(range(n)), params, self, extra=(pos, *x))


class InsertedItem(LocalGenerator):
    """The id of the item that comes from another document, or none."""
    name = "inserted_item"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        return {"selected": [s["field"].split(".", 1)[1] for s in instance["sources"] if s["role"] == "distractor"]}

    def validate(self, rec, target):
        p = []
        ids = list(rec["input"]["items"])
        if len(target["selected"]) > 1:
            p.append("more than one intruder")
        if target["selected"] and target["selected"][0] == ids[0]:
            p.append("the intruder is the first item")
        if not target["selected"] and not rec["parameters"].get("may_be_none"):
            p.append("no intruder although may_be_none is false")
        return p


# ----------------------------------------------------------------------------- insertion point

ANCHOR_START = re.compile(r"^(Proto|Však|Avšak|Ale|Pak|Potom|Poté|Tento|Tato|Toto|Tím|Ten|Ta|To|Tam|Také|Dále|"
                          r"Kromě|Jeho|Její|Jejich|Načež|Nato|Tehdy|Později|Zároveň|Přesto|Díky|Ty|Tyto|Takto)\b")


class InsertionGaps(DetSampler):
    """seg.insertion_point, unit sentence: n+1 consecutive sentences of one paragraph; one is
    removed (preferably one anchored by a connective or a demonstrative at its start) and the
    remaining n are shown with gap markers [1] ... [n+1] (transform gap_markers); the removed
    sentence is the `sentence` input. With may_be_none, a share (spec none_share, default 0.1)
    shows all sentences and a sentence of another document instead."""
    name = "insertion_gaps"
    version = "1"
    ITEM_WORDS = (4, 40)
    SUPPORTED = {"unit": ("sentence",)}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        rng = ctx.rng(task["id"], "n", doc["id"])
        n = rng.randint(*spec.get("n_sentences", [3, 9]))
        none = params.get("may_be_none") and ctx.u(task["id"], "none", doc["id"]) < spec.get("none_share", 0.1)
        spans = _pick(sentence_runs(doc["text"], n if none else n + 1, self.ITEM_WORDS),
                      ctx.u(task["id"], "pos", doc["id"]))
        if not spans:
            return None
        span = (spans[0][0], spans[-1][1])
        raw = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(raw, spec) or not looks_clean(raw):
            return None
        rel = [[a - span[0], b - span[0]] for a, b in spans]
        if none:
            x = distractor_sentence(ctx, task, doc, self.ITEM_WORDS, "insertion")
            if x is None:
                return None
            removed, sdoc, sspan, role = -1, x[0], x[1], "distractor"
        else:
            anchored = [k for k in range(1, len(spans)) if ANCHOR_START.match(doc["text"][spans[k][0]:spans[k][1]])]
            pool_k = anchored if anchored and rng.random() < 0.7 else list(range(len(spans)))
            removed = pool_k[rng.randrange(len(pool_k))]
            sdoc, sspan, role = doc, tuple(spans[removed]), "main"
        if not words_ok([raw, sdoc["text"][sspan[0]:sspan[1]]] if none else [raw], spec):
            return None                 # the whole input: the shown sentences plus the one to insert
        tp = {"units": rel, "removed": removed}
        text = apply_transform("gap_markers", raw, tp)
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text, "sentence": sdoc["text"][sspan[0]:sspan[1]]},
                             sources=[source_ref(doc, span, "main", "text"), source_ref(sdoc, sspan, role, "sentence")],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "gap_markers", "params": tp}])


class RemovedGap(LocalGenerator):
    """The gap marker where the sentence was removed (position = marker number), or none."""
    name = "removed_gap"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        sent = next(s for s in instance["sources"] if s["field"] == "sentence")
        if sent["role"] == "distractor":
            return {"selected": [], "position": None}
        d = next(d for d in instance["derived"] if d["field"] == "text")
        pos = d["params"]["removed"] + 1
        return {"selected": [str(pos)], "position": pos}

    def validate(self, rec, target):
        p = []
        markers = re.findall(r"\[(\d+)\]", rec["input"]["text"])
        if target["selected"] and target["selected"][0] not in markers:
            p.append("the selected gap is not a marker of the input")
        if not target["selected"] and not rec["parameters"].get("may_be_none"):
            p.append("no gap although may_be_none is false")
        return p


SAMPLERS = [ReorderUnits(), SplitUnits(), IntruderItems(), InsertionGaps()]
GENERATORS = [DocumentOrder, GoldSegments, InsertedItem, RemovedGap]
TASKS = {"seg.reorder": ("reorder_units", "document_order_v2"),
         "seg.split": ("split_units", "gold_segments"),
         "seg.intruder": ("intruder_items", "inserted_item"),
         "seg.insertion_point": ("insertion_gaps", "removed_gap")}
