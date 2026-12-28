"""Segmentation and discourse-order tasks with known targets (#22).

The target is the document's own structure: the original order of sentences, paragraphs or OCR
lines, the gold sentence segmentation of UD, the paragraph breaks of the source, the position a
sentence was removed from, or the item inserted from another document. Items keep opaque, stable
canonical ids (schema.item_id); student-facing letters or numbers are a rendering (#24).
"""

from __future__ import annotations

import itertools
import re

from czech_bench.cases import _shuffle_ids
from czech_bench.silver import BM25, terms
from czech_bench.text import letter_ratio, looks_clean, words

from .. import units
from ..fixtures import ReorderTarget
from ..interfaces import LocalGenerator, Reject
from ..schema import item_id, make_instance, source_ref
from ..transforms import apply as apply_transform
from . import chunks, ud
from .common import DetSampler, clean_kind, configured_values, words_ok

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

CLAUSE_GAP = re.compile(r"^[\s,;–—-]*$")


def clause_segments(doc: dict, span: tuple[int, int]) -> list[tuple[int, int]] | None:
    """seg.split unit clause (#28): the clauses of one UD sentence (czech_gen.det.syntax.clauses:
    main and subordinate clauses from the manual dependencies, the same rules as
    morph.syntax_constituents) as absolute segments that tile the sentence, each cut where the next
    clause begins (the separating comma stays with the clause before it). None unless the sentence
    has at least two clauses, every clause is contiguous, and only commas, semicolons, dashes and
    spaces stand between them; never with quotation marks, a colon or an abbreviation."""
    from . import syntax
    toks = syntax._sentence_tokens(doc, span)
    if not toks:
        return None
    if any(t["form"] in syntax.QUOTES for t in toks) or any(t["feats"].get("Abbr") == "Yes" for t in toks):
        return None
    res = syntax.clauses(toks, syntax.CLAUSES)
    if isinstance(res, str):
        return None
    cl = sorted(x for v in res.values() for x in v)
    if len(cl) < 2:
        return None
    text = doc["text"][span[0]:span[1]]
    for (_, e), (s2, _) in zip(cl, cl[1:]):
        if s2 < e or not CLAUSE_GAP.match(text[e:s2]):
            return None
    if text[:cl[0][0]].strip() or re.search(r"\w", text[cl[-1][1]:]):
        return None
    cuts = [0] + [s2 for s2, _ in cl[1:]] + [len(text)]
    out = []
    for a, b in zip(cuts, cuts[1:]):
        seg = text[a:b].strip()
        if not seg:
            return None
        a2 = a + text[a:b].index(seg)
        out.append((span[0] + a2, span[0] + a2 + len(seg)))
    return out


class SplitUnits(DetSampler):
    """seg.split: consecutive segments joined into one line (input_layout single_line), or laid out
    as a narrow column whose line breaks are not segment boundaries (ocr_lines, #28: transform
    column, without hyphenation, so every segment is the column's words up to whitespace).

    unit=sentence: UD documents only, so the boundaries are the treebank's gold sentence
    segmentation (including abbreviations and ordinals). A share of the inputs (spec
    single_share, default 0.08) is one sentence that contains a non-final period.
    unit=paragraph: whole paragraphs of clean text (the source's breaks); every segment reads as
    prose (chunks.prose_line / prose_block, #171: no headings or list items). A share (spec
    paragraph_single_share, default 0.08) is one paragraph of two or more sentences.
    unit=clause (#28): one UD sentence of two or more clauses (clause_segments), single_line only
    (a column of one sentence would be nearly all layout)."""
    name = "split_units"
    version = "3"           # 3: only prose paragraphs, single paragraphs (#171); 2: unit clause, ocr_lines (#28)
    SUPPORTED = {"unit": ("sentence", "paragraph", "clause"), "input_layout": ("single_line", "ocr_lines")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        unit = params["unit"]
        u = ctx.u(task["id"], "pos", doc["id"])
        lo, hi = spec["length_words"]
        if unit == "clause" and params.get("input_layout") == "ocr_lines":
            return None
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
            if ctx.u(task["id"], "single", doc["id"]) < spec.get("paragraph_single_share", 0.08):
                n = 1
            # block_spans too: the generator reads the segments from the blocks of the source span
            blocks = set(units.block_spans(doc["text"]))
            runs = [list(g) for r in chunks.paragraph_runs(doc)
                    for own, g in itertools.groupby(r, key=lambda x: x in blocks) if own]
            cands = [(r[k][0], r[k + n - 1][1]) for r in runs for k in range(len(r) - n + 1)
                     if lo <= len(words(doc["text"][r[k][0]:r[k + n - 1][1]])) <= hi
                     and (n > 1 or len(units.sentence_spans(doc["text"], *r[k])) > 1)]
            span = _pick(cands, u)
            if not span:
                return None
        elif unit == "clause":
            sents = ud.sentence_spans(doc)
            if not sents or doc.get("genre") == "spoken":
                return None
            order = sorted(range(len(sents)), key=lambda k: ctx.u(task["id"], "clause", doc["id"], k))
            span = None
            for k in order[:int(spec.get("tries", 15))]:
                a, b = sents[k]
                if "\n" in doc["text"][a:b] or not lo <= len(words(doc["text"][a:b])) <= hi:
                    continue
                if clause_segments(doc, (a, b)):
                    span = (a, b)
                    break
            if span is None:
                return None
        else:
            raise ValueError(f"{self.name}: unit={unit} is not generated")
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        if params.get("input_layout") == "ocr_lines":
            # the joined segments as one column: paragraph breaks are not shown either
            tp = {"width": ctx.rng(task["id"], "width", doc["id"]).randint(30, 60)}
            text = apply_transform("column", raw, tp)
            if "\n" not in text:
                return None
            derived = [{"field": "text", "kind": "transform", "transform": "column", "params": tp}]
        else:
            tp = {"keep_paragraphs": False}
            text = apply_transform("join_lines", raw, tp)
            derived = [{"field": "text", "kind": "transform", "transform": "join_lines", "params": tp}] if text != raw else []
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata=stratum, derived=derived)


def _collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class GoldSegments(LocalGenerator):
    """The segments of the source span: UD gold sentences (unit sentence), the source's paragraph
    blocks (unit paragraph) or the UD clauses (unit clause, clause_segments), with whitespace
    collapsed as in the input (whose ocr_lines layout breaks are not boundaries)."""
    name = "gold_segments"
    version = "2"           # 2: clauses, ocr_lines (#28)
    method = "deterministic"
    tools = {"ud_czech": ud.version()}

    def target(self, instance):
        s = instance["sources"][0]
        doc = self.pool.get(s["doc_id"])
        unit = instance["parameters"]["unit"]
        if unit == "sentence":
            spans = [x for x in (ud.sentence_spans(doc) or []) if x[0] >= s["start"] and x[1] <= s["end"]]
        elif unit == "clause":
            spans = clause_segments(doc, (s["start"], s["end"])) or []
        else:
            spans = [x for x in units.block_spans(doc["text"]) if x[0] >= s["start"] and x[1] <= s["end"]]
        if not spans:
            raise Reject("no gold segments in the source span")
        return {"segments": [_collapse(doc["text"][a:b]) for a, b in spans]}

    def validate(self, rec, target):
        p = []
        if " ".join(target["segments"]) != _collapse(rec["input"]["text"]):
            p.append("the segments joined by a space are not the input")
        if any(not x.strip() for x in target["segments"]):
            p.append("an empty segment")
        if rec["parameters"].get("unit") == "clause" and len(target["segments"]) < 2:
            p.append("unit clause with fewer than two clauses")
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


PARAGRAPH_WORDS = (12, 150)      # words of a paragraph item (seg.intruder / seg.insertion_point unit paragraph)


def paragraph_runs(text: str, n: int, item_words: tuple[int, int] = PARAGRAPH_WORDS) -> list[list[tuple[int, int]]]:
    """Runs of n consecutive paragraph blocks, each a good single-line item (no list items or
    headings: an item ends like a sentence), all distinct."""
    blocks = units.block_spans(text)
    ok = [_good_item(text[a:b], *item_words) and text[a:b].rstrip()[-1:] in ".!?…\"“”)" for a, b in blocks]
    return [blocks[k:k + n] for k in range(len(blocks) - n + 1)
            if all(ok[k:k + n]) and len({text[a:b] for a, b in blocks[k:k + n]}) == n]


def distractor_paragraph(ctx, task, doc, purpose: str, item_words: tuple[int, int] = PARAGRAPH_WORDS):
    """A paragraph (a good item ending like a sentence) of another document of the same split,
    period, genre and text origin (another split component); easy difficulty only (#28)."""
    cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
    rng = ctx.rng(task["id"], purpose, doc["id"])
    for _ in range(12):
        if not cands:
            return None
        other = cands[rng.randrange(len(cands))]
        if other["component"] == doc["component"]:
            continue
        ps = [r[0] for r in paragraph_runs(other["text"], 1, item_words) if other["text"][r[0][0]:r[0][1]][:1].isupper()]
        if ps:
            return other, ps[rng.randrange(len(ps))]
    return None


# hard intruders (#136): a sentence of a topically similar document of the same source
SIMILAR_DOCS = 3000             # documents per (period, genre, text origin, source) indexed for hard intruders
SIMILAR_TOP = 40                # BM25 hits examined per host passage
MIN_SHARED_TERMS = 2            # content terms the intruder shares with the host (it is on the topic)
MAX_TRIGRAM_JACCARD = 0.5       # ... but it is not a near-copy of a host sentence


def _similar_index(pool, key: tuple, ctx, task) -> tuple[list, BM25 | None]:
    """Sentences (good items, capitalized) of up to SIMILAR_DOCS documents of one (period, genre,
    text origin, source), in a seeded document order, and their BM25 index; built once per pool
    and key."""
    cache = pool.__dict__.setdefault("_similar_index", {})
    if key not in cache:
        docs = [d for d in _distractor_index(pool).get(key[:3], []) if d.get("source") == key[3]]
        docs = sorted(docs, key=lambda d: ctx.u(task["id"], "similar", d["id"]))[:SIMILAR_DOCS]
        sents = []
        for d in docs:
            for a, b in units.sentence_spans(d["text"]):
                t = d["text"][a:b]
                if _good_item(t, *IntruderItems.ITEM_WORDS) and t[:1].isupper():
                    sents.append((d, (a, b)))
        cache[key] = (sents, BM25([_stem_list(d["text"][a:b]) for d, (a, b) in sents]) if sents else None)
    return cache[key]


def _trigrams(t: str) -> set[str]:
    t = re.sub(r"\s+", " ", t.casefold())
    return {t[i:i + 3] for i in range(max(1, len(t) - 2))}


def _word_ngrams(t: str, n: int = 4) -> set[tuple]:
    w = [x.casefold() for x in words(t)]
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _stem_list(t: str) -> list[str]:
    """Content-word stems for topical similarity: the BM25 index terms of the benchmark cut to
    four characters (škola, školy, škole -> skol)."""
    return [x[:4] for x in terms(t)]


def _stems(t: str) -> set[str]:
    return set(_stem_list(t))


def intruder_problems(host: list[str], intruder: str) -> list[str]:
    """Why a hard intruder may not be identifiable (#136), from the texts alone: it repeats a fact
    of the host verbatim (a shared run of four words), it is a near-copy of a host sentence
    (character-trigram Jaccard >= MAX_TRIGRAM_JACCARD), it is off the topic (fewer than
    MIN_SHARED_TERMS content terms shared with the host, so not hard), or it shares more of the
    host's terms than the host sentences share on average with the rest of the host (it would fit
    in better than a typical host sentence)."""
    probs = []
    hn = set().union(*(_word_ngrams(h) for h in host))
    if _word_ngrams(intruder) & hn:
        probs.append("repeats four words of the host")
    tg = _trigrams(intruder)
    if any(len(tg & _trigrams(h)) / max(1, len(tg | _trigrams(h))) >= MAX_TRIGRAM_JACCARD for h in host):
        probs.append("a near-copy of a host sentence")
    ht = [_stems(h) for h in host]
    allt = set().union(*ht)
    mine = _stems(intruder)
    if len(mine & allt) < MIN_SHARED_TERMS:
        probs.append("off the topic")

    def overlap(ts: set, rest: set) -> float:
        return len(ts & rest) / max(1, len(ts))
    cohesion = [overlap(t, set().union(*(ht[:i] + ht[i + 1:]))) for i, t in enumerate(ht)]
    if host and overlap(mine, allt) > sum(cohesion) / len(cohesion):
        probs.append("fits the host's vocabulary better than its own sentences")
    return probs


def similar_sentence(ctx, task, doc, host: list[str], purpose: str):
    """A hard intruder: a sentence of another document of the same split, period, genre, text
    origin and source (another split component), retrieved by BM25 with the host passage as the
    query, that passes intruder_problems. Of the passing hits a seeded one of the best five. None
    when no hit passes."""
    key = (doc.get("period"), doc.get("genre"), doc["text_origin"], doc.get("source"))
    sents, index = _similar_index(ctx.pool, key, ctx, task)
    if index is None:
        return None
    hits = index.top(_stem_list(" ".join(host)), SIMILAR_TOP,
                     allowed=lambda i: sents[i][0]["component"] != doc["component"])
    ok = []
    for i in hits:
        d, (a, b) = sents[i]
        if not intruder_problems(host, d["text"][a:b]):
            ok.append(sents[i])
        if len(ok) == 5:
            break
    if not ok:
        return None
    return ok[ctx.rng(task["id"], purpose, doc["id"]).randrange(len(ok))]


# ----------------------------------------------------------------------------- intruder

class IntruderItems(DetSampler):
    """seg.intruder, unit sentence: 3-9 consecutive sentences of one paragraph in document order
    (unit paragraph, #28: 3-6 consecutive paragraphs of clean text, easy difficulty only),
    with one sentence of another document inserted at a non-initial position; with may_be_none,
    a share (spec none_share, default 0.15) has none. difficulty easy: a random sentence of a
    document of the same period, genre and text origin (distractor_sentence); hard (#136): a
    sentence of a topically similar document of the same source as well (similar_sentence, BM25
    neighbours that pass the identifiability checks of intruder_problems). The catalogue default
    is hard, but an unconfigured difficulty stays easy: hard must be configured (the configs
    written before #136 meant easy)."""
    name = "intruder_items"
    version = "3"           # 3: unit paragraph (#28)
    ITEM_WORDS = (4, 40)
    SUPPORTED = {"unit": ("sentence", "paragraph"), "difficulty": ("easy", "hard")}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        if configured_values(spec, "difficulty") is None:
            params["difficulty"] = "easy"      # hard must be asked for (configs before #136 meant easy)
        if params.get("unit") == "paragraph":
            return self._paragraphs(ctx, task, spec, doc, stratum, params)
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
        if params.get("difficulty") == "hard":
            x = similar_sentence(ctx, task, doc, [doc["text"][a:b] for a, b in spans], "intruder")
        else:
            x = distractor_sentence(ctx, task, doc, self.ITEM_WORDS, "intruder")
        if x is None or not words_ok([joined, x[0]["text"][x[1][0]:x[1][1]]], spec):
            return None
        pos = rng.randint(1, n)                        # never first
        return _items_instance(ctx, task, doc, stratum, spans, list(range(n)), params, self, extra=(pos, *x))

    def _paragraphs(self, ctx, task, spec, doc, stratum, params):
        """unit paragraph (#28): 3-6 consecutive paragraphs and one paragraph of another document
        (distractor_paragraph), easy difficulty only (BM25 neighbours are retrieved per sentence)."""
        if params.get("difficulty") == "hard" or clean_kind(doc) is None:
            return None
        rng = ctx.rng(task["id"], "n", doc["id"])
        n = rng.randint(*spec.get("n_paragraphs", [3, 6]))
        spans = _pick(paragraph_runs(doc["text"], n), ctx.u(task["id"], "pos", doc["id"]))
        if not spans:
            return None
        joined = "\n\n".join(doc["text"][a:b] for a, b in spans)
        if not ctx.text_ok(joined, spec) or not looks_clean(joined):
            return None
        none = params.get("may_be_none") and ctx.u(task["id"], "none", doc["id"]) < spec.get("none_share", 0.15)
        if none:
            if not words_ok([joined], spec):
                return None
            return _items_instance(ctx, task, doc, stratum, spans, list(range(n)), params, self)
        x = distractor_paragraph(ctx, task, doc, "intruder")
        if x is None or not words_ok([joined, x[0]["text"][x[1][0]:x[1][1]]], spec):
            return None
        pos = rng.randint(1, n)
        return _items_instance(ctx, task, doc, stratum, spans, list(range(n)), params, self, extra=(pos, *x))


class InsertedItem(LocalGenerator):
    """The id of the item that comes from another document, or none. A hard intruder must pass
    intruder_problems against the other items (#136)."""
    name = "inserted_item"
    version = "2"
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
        if target["selected"] and rec["parameters"].get("difficulty") == "hard":
            items = rec["input"]["items"]
            x = target["selected"][0]
            p += [f"hard intruder: {q}" for q in intruder_problems([v for k, v in items.items() if k != x], items[x])]
        return p


# ----------------------------------------------------------------------------- insertion point

ANCHOR_START = re.compile(r"^(Proto|Však|Avšak|Ale|Pak|Potom|Poté|Tento|Tato|Toto|Tím|Ten|Ta|To|Tam|Také|Dále|"
                          r"Kromě|Jeho|Její|Jejich|Načež|Nato|Tehdy|Později|Zároveň|Přesto|Díky|Ty|Tyto|Takto)\b")


class InsertionGaps(DetSampler):
    """seg.insertion_point, unit sentence: n+1 consecutive sentences of one paragraph (unit
    paragraph, #28: n+1 consecutive paragraphs of clean text, 3-5 shown, with the markers and
    paragraphs separated by blank lines); one is
    removed (preferably one anchored by a connective or a demonstrative at its start) and the
    remaining n are shown with gap markers [1] ... [n+1] (transform gap_markers); the removed
    sentence is the `sentence` input. With may_be_none, a share (spec none_share, default 0.1)
    shows all sentences and a sentence of another document instead."""
    name = "insertion_gaps"
    version = "2"           # 2: unit paragraph (#28)
    ITEM_WORDS = (4, 40)
    SUPPORTED = {"unit": ("sentence", "paragraph")}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
            return None
        params = self.params(ctx, task, spec, doc)
        para = params.get("unit") == "paragraph"
        if para and clean_kind(doc) is None:
            return None
        rng = ctx.rng(task["id"], "n", doc["id"])
        n = rng.randint(*spec.get("n_paragraphs" if para else "n_sentences", [3, 5] if para else [3, 9]))
        none = params.get("may_be_none") and ctx.u(task["id"], "none", doc["id"]) < spec.get("none_share", 0.1)
        runs = paragraph_runs(doc["text"], n if none else n + 1) if para else \
            sentence_runs(doc["text"], n if none else n + 1, self.ITEM_WORDS)
        spans = _pick(runs, ctx.u(task["id"], "pos", doc["id"]))
        if not spans:
            return None
        span = (spans[0][0], spans[-1][1])
        raw = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(raw, spec) or not looks_clean(raw):
            return None
        rel = [[a - span[0], b - span[0]] for a, b in spans]
        if none:
            x = distractor_paragraph(ctx, task, doc, "insertion") if para else \
                distractor_sentence(ctx, task, doc, self.ITEM_WORDS, "insertion")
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
        if para:
            tp["joiner"] = "\n\n"      # paragraphs and markers on lines of their own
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
