"""Document segmentation with known boundaries (#34): seg.topic_segment, seg.section_type and
seg.article_split.

* **seg.topic_segment** (`topic_sections`): consecutive sections of a Wikisource page whose
  headings are marked in the wikitext (the line map of `structure.structure_index`, #28). The
  headings are removed; the section breaks are the target and the headings the `original`
  titles. Only topical sections are used: a heading with a word of its own (not "I.", "Článek 3",
  "Obsah", "Poznámky"; a leading number such as "II. " or "§ 4 " is dropped from the title), of at
  most `max_title_words` words, over single-line paragraphs that end like sentences, at least two
  sentences a section, no list items, verse or unreliable lines. A titles=generated record gets
  its headings from the teacher (teacher_ext/topics.py), which never moves a boundary. A share
  (`single_share`, the catalogue's edge case) is one section: one segment. Instances whose
  sampled document is a Wikipedia article use the article's own sections (#171, headings
  recognized by chunks.wikipedia_sections) or, in the spec's `synthetic_share` (default 1, as before
  #171), the synthetic multi-document variant (the catalogue allows at most 25 % of the task): 2-4 runs of whole paragraphs of
  different documents of the same period, genre and text origin (titles none or generated
  only).
* **seg.section_type** (`typed_blocks`): 3-12 consecutive blocks of such a Wikisource page; the
  type of each comes from the markup: heading, list item (shown with its bullet "•" or its number,
  as the page renders it) or paragraph. The label set is a subset of a small pool (with
  distractor types that do not occur in Wikisource transcriptions) in catalogue or user-defined
  wording; a present type left out of the set (`omit_share`) makes its blocks "jiné".
* **seg.article_split** (`page_fragments`): a synthetic page: 2-6 fragments of OCR text of
  different periodical documents of the same period, genre and text origin, joined in reading
  order. The first fragment may start inside a sentence (a continuation from the previous page)
  and the last may end inside one; the others start and end at sentence boundaries on line
  starts and ends. Short items (2-5 lines) are frequent. Some items end with the separator " —".
  The fragments' document boundaries are the target (provenance, not a guarantee that a reader
  could find every one; an unmarked article boundary inside a fragment of a page excerpt is
  possible and is not labelled).
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..pool import matches
from ..schema import item_id, make_instance, source_ref
from ..transforms import apply as apply_transform
from .chunks import wikipedia_sections
from .common import DetSampler, clean_kind
from .segmentation import _distractor_index
from .structure import _blocks, structure_index

_SENT_END = re.compile(r"[.!?…:;“”\"»)]$")
_NUMBERING = re.compile(r"^(?:[IVXLC]+\.|\d+\.|§\s*\d+[a-z]?\.?|[A-Z]\.|\(\w+\))\s+")
_NONTOPICAL = re.compile(
    r"^(?:[IVXLC]+\.?|\d+\.?|[A-Z]\.?|§\s*\d+\w?\.?|(?:článek|čl\.|kapitola|oddíl|pododdíl|část|hlava|díl|"
    r"odstavec|příloha|dodatek|tabulka|zpěv|kniha|svazek)(?:\s+\S+)?\.?|obsah:?|odkazy|reference|poznámky|"
    r"literatura|prameny|zdroje|externí odkazy|související články|preambule|úvod|závěr|předmluva|doslov|"
    r"obsah díla)$", re.I)


def topical_title(heading: str, max_words: int) -> str | None:
    """The heading as a topical title, or None: a leading number dropped and a final period
    stripped; non-topical headings (numbers, "Článek 3", "Obsah", "Poznámky", ...) give None."""
    h = " ".join(heading.split())
    if _NONTOPICAL.match(h):
        return None
    h = _NUMBERING.sub("", h).strip()
    h = re.sub(r"\s*[.:]$", "", h).strip()
    if not h or _NONTOPICAL.match(h) or not re.search(r"[^\W\d_]{3}", h) or len(words(h)) > max_words:
        return None
    return h


def prose_blocks(text: str, marked: list) -> list[list | None]:
    """The page as blocks [start, end, kind] like structure._blocks, except that a paragraph may
    span several wrapped lines when it reads as prose (lines of 45+ characters on average; verse
    and tables do not); such blocks are None, as are unreliable lines."""
    marks = {(a, b): k for a, b, k in marked}
    out: list[list | None] = []
    for a, b in units.block_spans(text):
        para: list = []

        def close():
            if not para:
                return
            lines = [text[x:y] for x, y in para]
            ok = len(para) == 1 or sum(len(t) for t in lines) / len(lines) >= 45
            out.append([para[0][0], para[-1][1], "paragraph"] if ok else None)
            para.clear()
        for x, y in units.line_spans(text, a, b):
            k = marks.get((x, y))
            if k:
                close()
                out.append(None if k == "unreliable" else [x, y, k])
            else:
                para.append((x, y))
        close()
    return out


def page_sections(text: str, marked: list) -> list[dict | None]:
    """The page as sections {head: (a, b), body: [(a, b), ...], ok}: a heading line and the
    paragraphs after it. None stands for a break (an unreliable or verse block before the first
    heading); a section with a list item or such a block is not ok."""
    out: list[dict | None] = []
    cur = None
    for b in prose_blocks(text, marked):
        if b is None:
            if cur is not None:
                cur["ok"] = False
            else:
                out.append(None)
            continue
        a, e, k = b
        if k == "heading":
            if cur is not None:
                out.append(cur)
            cur = {"head": (a, e), "body": [], "ok": True}
        elif cur is None:
            continue
        elif k == "paragraph":
            cur["body"].append((a, e))
        else:
            cur["ok"] = False
    if cur is not None:
        out.append(cur)
    return out


def _good_section(text: str, s: dict | None, max_title_words: int) -> str | None:
    """The section's title if it can be used, else None."""
    if s is None or not s["ok"] or not s["body"]:
        return None
    title = topical_title(text[s["head"][0]:s["head"][1]], max_title_words)
    if title is None:
        return None
    for a, b in s["body"]:
        t = text[a:b]
        if not _SENT_END.search(t.rstrip()) or re.search(r"[ \t]{3,}|-\n", t):
            return None                      # no sentence end, table-like spacing or line-end hyphenation
    if sum(len(units.sentence_spans(text, a, b)) for a, b in s["body"]) < 2:
        return None
    return title


def section_runs(text: str, marked: list, max_title_words: int) -> list[list[tuple[dict, str]]]:
    return good_runs(text, page_sections(text, marked), max_title_words)


def good_runs(text: str, sections: list, max_title_words: int) -> list[list[tuple[dict, str]]]:
    """Maximal runs of consecutive usable sections, as (section, title)."""
    runs, cur = [], []
    for s in sections:
        t = _good_section(text, s, max_title_words)
        if t is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append((s, t))
    if cur:
        runs.append(cur)
    return runs


def _join(texts: list[str], breaks: str) -> str:
    return ("\n" if breaks == "kept" else " ").join(texts)


class TopicSections(DetSampler):
    """seg.topic_segment instances (see the module docstring). Parameters: titles (none / original /
    generated), n_segments (given: the number of sections is part of the instruction),
    paragraph_breaks (kept: one paragraph a line; removed: one line)."""
    name = "topic_sections"
    version = "2"           # 2: natural sections of Wikipedia articles (#171)
    SUPPORTED = {"titles": ("generated", "original", "none"), "n_segments": ("free", "given"),
                 "paragraph_breaks": ("kept", "removed")}

    def make(self, ctx, task, spec, doc, stratum):
        p = self.params(ctx, task, spec, doc)
        if p is None:
            return None
        text, max_title = doc["text"], int(spec.get("max_title_words", 8))
        if doc["source"] == "wikipedia":
            # synthetic_share: the share of Wikipedia instances made of several documents; the
            # default 1 is the behaviour of the configs written before #171
            if ctx.u(task["id"], "route", doc["id"]) < float(spec.get("synthetic_share", 1)):
                if p.get("titles") == "original":
                    return None               # no original headings across documents
                return self._synthetic(ctx, task, spec, doc, stratum, p)
            runs = good_runs(text, wikipedia_sections(text), max_title)
        elif doc["source"] == "wikisource":
            marked = structure_index(ctx.pool).get(doc["id"])
            if not marked:
                return None
            runs = section_runs(text, marked, max_title)
        else:
            return None
        if not runs:
            return None
        rng = ctx.rng(task["id"], "sections", doc["id"])
        single = rng.random() < spec.get("single_share", 0.07)
        lo, hi = spec["length_words"]
        lo_n, hi_n = (1, 1) if single else tuple(spec.get("n_sections", [2, 6]))
        cands = []
        for run in runs:
            for i in range(len(run)):
                for n in range(lo_n, hi_n + 1):
                    w = run[i:i + n]
                    if len(w) < n:
                        break
                    nw = sum(len(words(text[a:b])) for s, _t in w for a, b in s["body"])
                    if nw > hi:
                        break
                    titles = [t for _s, t in w]
                    if nw >= lo and len(set(t.casefold() for t in titles)) == n:
                        cands.append(w)
        if not cands:
            return None
        w = cands[int(ctx.u(task["id"], "pos", doc["id"]) * len(cands))]
        a0, b0 = w[0][0]["body"][0][0], w[-1][0]["body"][-1][1]
        spans, seps, sections = [], [], []
        for k, (s, _t) in enumerate(w):
            for j, (a, b) in enumerate(s["body"]):
                if spans:
                    seps.append("\n" if p["paragraph_breaks"] == "kept" else " ")
                spans.append([a - a0, b - a0])
            sections.append(len(s["body"]))
        raw = text[a0:b0]
        recipe = {"rule": f"{self.name}-{self.version}", "route": f"{doc['source']}_headings",
                  "sections": sections, "titles": [t for _s, t in w]}
        tp = {"spans": spans, "seps": seps, "collapse": True, "recipe": recipe}
        inp = apply_transform("join_spans", raw, tp)
        if not looks_clean(inp) or not ctx.text_ok(inp, spec):
            return None
        p["n_sections"] = len(w)
        return make_instance(task_id=task["id"], parameters=p, input={"text": inp},
                             sources=[source_ref(doc, (a0, b0), "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "join_spans", "params": tp}])

    def _synthetic(self, ctx, task, spec, doc, stratum, p):
        """2-4 runs of 1-3 whole paragraphs, each of another document (another component) of the
        same period, genre and text origin; boundaries known by construction."""
        if clean_kind(doc) is None:
            return None
        rng = ctx.rng(task["id"], "synthetic", doc["id"])
        n = rng.randint(2, 4)
        lo, hi = spec["length_words"]
        per = (max(30, lo // n), max(60, hi // n))
        parts, used = [], {doc["component"]}
        first = _paragraph_run(doc, rng, per)
        if first is None:
            return None
        parts.append((doc, first))
        cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
        for _ in range(12 * n):
            if len(parts) == n or not cands:
                break
            other = cands[rng.randrange(len(cands))]
            if other["component"] in used or clean_kind(other) is None or not matches(other, spec["select"]):
                continue
            span = _paragraph_run(other, rng, per)
            if span is None:
                continue
            used.add(other["component"])
            parts.append((other, span))
        if len(parts) < n:
            return None
        texts = [[d["text"][a:b] for a, b in spans] for d, spans in parts]
        sep = "\n" if p["paragraph_breaks"] == "kept" else " "
        inp = sep.join(sep.join(t) for t in texts)
        if not lo <= len(words(inp)) <= hi or not ctx.text_ok(inp, spec):
            return None
        sources, fields = [], []
        for k, (d, spans) in enumerate(parts):
            for j, sp in enumerate(spans):
                f = f"part_{k}_{j}"
                fields.append(f)
                sources.append(source_ref(d, sp, "context", f))
        recipe = {"rule": f"{self.name}-{self.version}", "route": "synthetic_documents",
                  "sections": [len(s) for _d, s in parts], "sep": sep, "parts": fields}
        p["n_sections"] = n
        return make_instance(task_id=task["id"], parameters=p, input={"text": inp}, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "generated", "method": "deterministic",
                                       "generator": self.name, "generator_version": self.version, "from": fields,
                                       "rule": "whole paragraphs of different documents (same period, genre and "
                                               "text origin) joined; the document changes are the section breaks",
                                       "params": recipe}])


def _paragraph_run(doc, rng, per: tuple[int, int]) -> list[tuple[int, int]] | None:
    """1-3 consecutive single-line paragraphs ending like sentences, with at least two sentences."""
    text = doc["text"]
    blocks = [(a, b) for a, b in units.block_spans(text)
              if "\n" not in text[a:b] and _SENT_END.search(text[a:b].rstrip()) and letter_ratio(text[a:b]) >= 0.7]
    if not blocks:
        return None
    for _ in range(6):
        k = rng.randrange(len(blocks))
        m = rng.randint(1, 3)
        run = blocks[k:k + m]
        if len(run) < m or any(run[i + 1][0] - run[i][1] > 3 for i in range(len(run) - 1)):
            continue
        nw = sum(len(words(text[a:b])) for a, b in run)
        if per[0] <= nw <= per[1] and sum(len(units.sentence_spans(text, a, b)) for a, b in run) >= 2:
            return run
    return None


def topic_target(pool, instance: dict) -> dict:
    """segments (in the input's layout) and the original titles (titles=original) of a
    topic_sections instance."""
    d = next(x for x in instance.get("derived") or [] if x["field"] == "text")
    inp = instance["input"]["text"]
    if d["kind"] == "transform":
        recipe, sep = d["params"]["recipe"], None
        s = instance["sources"][0]
        raw = pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        paras = [" ".join(raw[a:b].split()) if d["params"].get("collapse") else raw[a:b]
                 for a, b in d["params"]["spans"]]
        seps = d["params"]["seps"]
        segs, k = [], 0
        for n in recipe["sections"]:
            seg = paras[k]
            for j in range(1, n):
                seg += seps[k + j - 1] + paras[k + j]
            segs.append(seg)
            k += n
        titles = recipe["titles"]
    else:
        recipe = d["params"]
        sep = recipe["sep"]
        by = {s["field"]: s for s in instance["sources"]}
        paras = [pool.get(by[f]["doc_id"])["text"][by[f]["start"]:by[f]["end"]] for f in recipe["parts"]]
        segs, k = [], 0
        for n in recipe["sections"]:
            segs.append(sep.join(paras[k:k + n]))
            k += n
        titles = None
    if inp != (sep or "").join(segs) and d["kind"] != "transform":
        raise Reject("the input is not the recorded paragraphs")
    out = {"segments": segs, "titles": None, "labels": None}
    if instance["parameters"].get("titles") == "original":
        if titles is None:
            raise Reject("titles=original needs the source headings")
        out["titles"] = list(titles)
    return out


def check_segments(text: str, segs: list[str]) -> list[str]:
    """The segments are consecutive parts of the input (whitespace between them dropped)."""
    p, cur = [], 0
    for k, s in enumerate(segs):
        while cur < len(text) and text[cur].isspace():
            cur += 1
        if not s or text[cur:cur + len(s)] != s:
            return [f"segment {k + 1} is not the next part of the input"]
        cur += len(s)
    if text[cur:].strip():
        p.append("the segments do not cover the input")
    return p


class TopicSegments(LocalGenerator):
    """The recorded section breaks; titles: the source headings (titles=original) or none.
    titles=generated needs the teacher generator topic_titles_teacher (teacher_ext/topics.py)."""
    name = "topic_segments"
    version = "1"
    method = "deterministic"
    SUPPORTED = {"titles": ("none", "original")}
    tools = {"structure": "Wikisource wikitext headings (czech_gen.det.structure) / document changes"}

    def target(self, instance):
        return topic_target(self.pool, instance)

    def validate(self, rec, target):
        p = check_segments(rec["input"]["text"], target["segments"])
        if rec["parameters"].get("n_sections") and len(target["segments"]) != rec["parameters"]["n_sections"]:
            p.append("the number of segments is not n_sections")
        if target.get("titles") is not None and len(target["titles"]) != len(target["segments"]):
            p.append("one title per segment")
        return p


# ============================================================================ seg.section_type

KIND_LABELS = {
    "heading": {"default_pool_subset": ("nadpis", "krátký řádek, který uvozuje oddíl"),
                "user_defined": [("titulek oddílu", "krátký řádek, který uvozuje následující část textu"),
                                 ("nadpis části", "název oddílu na samostatném řádku")]},
    "item": {"default_pool_subset": ("položka seznamu", "bod výčtu uvozený odrážkou nebo číslem"),
             "user_defined": [("bod výčtu", "položka seznamu s odrážkou nebo číslem"),
                              ("položka", "jeden bod seznamu, uvozený odrážkou „•“ nebo pořadovým číslem")]},
    "paragraph": {"default_pool_subset": ("hlavní text", "souvislý odstavec textu"),
                  "user_defined": [("souvislý text", "běžný odstavec vět"),
                                   ("odstavec", "odstavec souvislého textu, ne nadpis ani výčet")]},
}
# types that never occur in a Wikisource transcription of a page's main text (distractors)
DISTRACTORS = {"default_pool_subset": [("popisek", "text pod obrázkem"), ("inzerát", "placená reklama nebo oznámení"),
                                       ("číslo stránky", "samotné číslo strany"),
                                       ("záhlaví stránky", "opakovaný řádek nahoře na každé straně"),
                                       ("tabulka", "údaje ve sloupcích")],
               "user_defined": [("reklama", "inzerát nebo nabídka zboží"), ("paginace", "číslo strany"),
                                ("popisek obrázku", "text vysvětlující obrázek"),
                                ("živé záhlaví", "řádek s názvem díla opakovaný na každé straně")]}
OTHER = "jiné"


def _kind(k: str) -> str:
    return "item" if k.startswith("item") else k


class TypedBlocks(DetSampler):
    """seg.section_type: 3-12 consecutive blocks of a Wikisource page with marked headings or list
    items (structure_index); each block's type from the markup (see the module docstring). A share
    (`plain_share`) is blocks of one type only (the catalogue's edge case)."""
    name = "typed_blocks"
    version = "1"
    SUPPORTED = {"label_set_kind": ("default_pool_subset", "user_defined"), "multi_label": (False,)}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["source"] != "wikisource":
            return None
        marked = structure_index(ctx.pool).get(doc["id"])
        if not marked:
            return None
        p = self.params(ctx, task, spec, doc)
        if p is None:
            return None
        text = doc["text"]
        blocks = _blocks(text, marked)
        rng = ctx.rng(task["id"], "blocks", doc["id"])
        plain = rng.random() < spec.get("plain_share", 0.08)
        lo_n, hi_n = spec.get("n_blocks", [3, 12])
        lo, hi = spec["length_words"]
        cands = []
        for i in range(len(blocks)):
            run = []
            for b in blocks[i:i + hi_n]:
                if b is None or (b[2] != "paragraph" and letter_ratio(text[b[0]:b[1]]) < 0.5):
                    break
                run.append(b)
                nw = sum(len(words(text[x:y])) for x, y, _k in run)
                if nw > hi:
                    break
                kinds = {_kind(k) for *_x, k in run}
                if len(run) >= lo_n and nw >= lo and ((len(kinds) == 1) == plain) and \
                        (plain or "paragraph" in kinds or len(kinds) >= 2):
                    cands.append(list(run))
        if not cands:
            return None
        run = cands[int(ctx.u(task["id"], "pos", doc["id"]) * len(cands))]
        if run[-1][2] == "heading" and len(run) > lo_n:
            run = run[:-1]
        if len({text[a:b] for a, b, _k in run}) != len(run):
            return None
        # item prefixes as the page shows them: "• " or the item's number in its numbered list
        items, sources, derived, kinds = {}, [], [], []
        num = 0
        for a, b, k in run:
            num = num + 1 if k == "item_number" else 0
            iid = item_id(doc["id"], a, b)
            t = text[a:b]
            if k == "item_bullet":
                derived.append({"field": f"blocks.{iid}", "kind": "transform", "transform": "prefix",
                                "params": {"prefix": "• "}})
                t = "• " + t
            elif k == "item_number":
                derived.append({"field": f"blocks.{iid}", "kind": "transform", "transform": "prefix",
                                "params": {"prefix": f"{num}. "}})
                t = f"{num}. " + t
            items[iid] = t
            sources.append(source_ref(doc, (a, b), "main", f"blocks.{iid}"))
            kinds.append(_kind(k))
        mode = p["label_set_kind"]
        present = list(dict.fromkeys(kinds))
        omitted = []
        if len(present) > 1 and rng.random() < spec.get("omit_share", 0.2):
            omitted = [present[rng.randrange(len(present))]]
        label_of, given = {}, []
        for k in KIND_LABELS:
            if k in omitted or (k not in present and rng.random() < 0.3):
                continue
            opt = KIND_LABELS[k][mode]
            name, definition = opt if mode == "default_pool_subset" else opt[rng.randrange(len(opt))]
            label_of[k] = name
            given.append((name, definition))
        pool_d = list(DISTRACTORS[mode])
        rng.shuffle(pool_d)
        given += pool_d[:rng.randint(1, 3)]
        rng.shuffle(given)
        defs = mode == "user_defined" or rng.random() < 0.5
        label_set = ", ".join(f"{n} ({d})" if defs else n for n, d in given) + f", {OTHER}"
        recipe = {"rule": f"{self.name}-{self.version}", "kinds": dict(zip(items, kinds)),
                  "labels": label_of, "omitted": omitted}
        derived.append({"field": "label_set", "kind": "given", "rule": "label set of the block types (markup "
                        "kinds named by the set, distractor types, jiné)", "recipe": recipe})
        return make_instance(task_id=task["id"], parameters=p, input={"blocks": items, "label_set": label_set},
                             sources=sources, sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _label_names(given: str) -> list[str]:
    return [re.sub(r"\s*\(.*\)\s*$", "", x).strip() for x in re.split(r",\s*(?![^()]*\))", given) if x.strip()]


class MarkupBlockTypes(LocalGenerator):
    """per_item labels from the recorded markup kinds: the set's name for the kind, else jiné."""
    name = "markup_block_types"
    version = "1"
    method = "deterministic"
    tools = {"structure": "Wikisource wikitext headings and list items (czech_gen.det.structure)"}

    def target(self, instance):
        d = next((x for x in instance.get("derived") or [] if x["field"] == "label_set"), None)
        if d is None or "recipe" not in d:
            raise Reject("no recorded block kinds")
        r = d["recipe"]
        per = {iid: [r["labels"].get(k, OTHER)] for iid, k in r["kinds"].items()}
        return {"per_item": per, "labels": None, "label_set": _label_names(instance["input"]["label_set"]),
                "multi_label": False}

    def validate(self, rec, target):
        p = []
        if set(target["per_item"]) != set(rec["input"]["blocks"]):
            p.append("every block is labelled once")
        names = set(target["label_set"])
        p += [f"label {v} not in the label set" for v in (x[0] for x in target["per_item"].values()) if v not in names]
        if OTHER not in names:
            p.append("the label set has no jiné")
        return p


# ============================================================================ seg.article_split

_SENT_LINE_END = re.compile(r"[.!?…“”\"»]$")


def _ocr_lines(doc) -> list[tuple[int, int]]:
    return [(a, b) for a, b in units.line_spans(doc["text"]) if doc["text"][a:b].strip()]


def _fragment(doc, rng, n_lines: int, start_mid: bool, end_mid: bool) -> tuple[int, int] | None:
    """A run of about n_lines consecutive lines: it starts at a sentence start (an upper-case line
    start after a line ending a sentence) unless start_mid, and ends at a line ending a sentence
    unless end_mid. No line inside the run looks like a separator or a headline."""
    text = doc["text"]
    lines = _ocr_lines(doc)
    if len(lines) < n_lines + 2:
        return None
    for _ in range(10):
        i = rng.randrange(1, len(lines) - n_lines)
        if not start_mid:
            while i < len(lines) - n_lines and not (
                    _SENT_LINE_END.search(text[lines[i - 1][0]:lines[i - 1][1]].rstrip())
                    and text[lines[i][0]:lines[i][1]].lstrip()[:1].isupper()):
                i += 1
        j = i + n_lines - 1
        if not end_mid:
            while j < len(lines) - 1 and j < i + n_lines + 6 and \
                    not _SENT_LINE_END.search(text[lines[j][0]:lines[j][1]].rstrip()):
                j += 1
            if not _SENT_LINE_END.search(text[lines[j][0]:lines[j][1]].rstrip()):
                continue
        if j >= len(lines):
            continue
        run = lines[i:j + 1]
        if "\n\n" in text[run[0][0]:run[-1][1]] or "\n \n" in text[run[0][0]:run[-1][1]]:
            continue                          # a blank line inside: maybe two articles
        inner = [text[a:b].strip() for a, b in run[1:]]
        if any(t in ("—", "-", "–", "* * *", "***") or (t.isupper() and len(t) > 3) or
               (len(words(t)) <= 6 and re.search(r"[.!?:]$", t)) or re.match(r"^(?:[IVX]+\.|[a-z]\)|\d+\.)\s", t)
               for t in inner[:-1]):
            continue                          # a separator, headline or list item inside: maybe two articles
        if any("—" in text[a:b].rstrip()[-3:] for a, b in run[:-1]):
            continue
        frag = text[run[0][0]:run[-1][1]]
        if letter_ratio(frag) < 0.7:
            continue
        return run[0][0], run[-1][1]
    return None


class PageFragments(DetSampler):
    """seg.article_split, page_kind=synthetic (see the module docstring)."""
    name = "page_fragments"
    version = "2"
    SUPPORTED = {"page_kind": ("synthetic",), "titles": ("none",), "include_ads": (True, False)}

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] not in ("ocr", "ocr_corrected"):
            return None
        p = self.params(ctx, task, spec, doc, page_kind="synthetic")
        if p is None:
            return None
        rng = ctx.rng(task["id"], "page", doc["id"])
        single = rng.random() < spec.get("single_share", 0.08)
        n = 1 if single else rng.randint(*spec.get("n_fragments", [2, 6]))
        cands = _distractor_index(ctx.pool).get((doc.get("period"), doc.get("genre"), doc["text_origin"]), [])
        docs, used = [doc], {doc["component"]}
        for _ in range(15 * n):
            if len(docs) == n or not cands:
                break
            o = cands[rng.randrange(len(cands))]
            if o["component"] not in used:
                used.add(o["component"])
                docs.append(o)
        if len(docs) < n:
            return None
        frags = []
        for k, d in enumerate(docs):
            short = rng.random() < spec.get("short_share", 0.5)
            n_lines = rng.randint(2, 5) if short else rng.randint(5, 14)
            start_mid = k == 0 and n > 1 and rng.random() < 0.5
            end_mid = k == n - 1 and n > 1 and rng.random() < 0.4
            span = _fragment(d, rng, n_lines, start_mid, end_mid)
            if span is None:
                return None
            frags.append((d, span))
        texts = [d["text"][a:b] for d, (a, b) in frags]
        if len(set(texts)) != len(texts):
            return None
        dash = [k < n - 1 and texts[k].rstrip().endswith(".") and rng.random() < spec.get("dash_share", 0.3)
                for k in range(n)]
        shown = [t + (" —" if dash[k] else "") for k, t in enumerate(texts)]
        inp = "\n".join(shown)
        lo, hi = spec["length_words"]
        if not lo <= len(words(inp)) <= hi or not ctx.text_ok(inp, spec):
            return None
        fields = [f"fragment_{k}" for k in range(n)]
        sources = [source_ref(d, span, "context", f) for (d, span), f in zip(frags, fields)]
        recipe = {"rule": f"{self.name}-{self.version}", "parts": fields, "dash": dash}
        return make_instance(task_id=task["id"], parameters=p, input={"text": inp}, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "generated", "method": "deterministic",
                                       "generator": self.name, "generator_version": self.version, "from": fields,
                                       "rule": "OCR line runs of different periodical documents joined in reading "
                                               "order (a synthetic page); some items end with \" —\"",
                                       "params": recipe}])


def page_segments(pool, instance: dict) -> list[str]:
    d = next(x for x in instance.get("derived") or [] if x["field"] == "text")
    r = d["params"]
    by = {s["field"]: s for s in instance["sources"]}
    segs = []
    for f, dash in zip(r["parts"], r["dash"]):
        s = by[f]
        segs.append(pool.get(s["doc_id"])["text"][s["start"]:s["end"]] + (" —" if dash else ""))
    return segs


class PageArticles(LocalGenerator):
    """The fragments of the synthetic page, in order (titles none)."""
    name = "page_articles"
    version = "1"
    method = "deterministic"
    tools = {"assembly": "czech_gen.det.sections.PageFragments (known fragment boundaries)"}

    def target(self, instance):
        segs = page_segments(self.pool, instance)
        if "\n".join(segs) != instance["input"]["text"]:
            raise Reject("the input is not the recorded fragments")
        return {"segments": segs, "titles": None, "labels": None}

    def validate(self, rec, target):
        p = check_segments(rec["input"]["text"], target["segments"])
        d = next(x for x in rec.get("derived") or [] if x["field"] == "text")
        if len(target["segments"]) != len(d["params"]["parts"]):
            p.append("the number of segments is not the number of fragments")
        return p


SAMPLERS = [TopicSections(), TypedBlocks(), PageFragments()]
GENERATORS = [TopicSegments, MarkupBlockTypes, PageArticles]
TASKS = {"seg.topic_segment": ("topic_sections", "topic_segments"),
         "seg.section_type": ("typed_blocks", "markup_block_types"),
         "seg.article_split": ("page_fragments", "page_articles")}
