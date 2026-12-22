"""Document and OCR-layout tasks with known targets (#28): page furniture, duplicated text and
discontinuities of a printed column.

Every input is a clean passage laid out as a printed column (czech_bench.corrupt.reflow: lines of
a seeded width, Czech hyphenation at line ends) to which explicitly recorded defects are added:

* corr.artifact_cleanup   running heads, page numbers, catchwords and footnote markers inserted at
                          seeded page breaks; the target is the column without them
* corr.duplicate_remove   repeated lines, sentences or paragraphs; the target is the text without
                          the second copies
* seg.discontinuity       repeated lines, missing lines (a gap inside a paragraph) and swapped
                          neighbouring lines, located as spans of the defective text

The defects are recorded transforms of the source span (`page_furniture`, `line_defects`,
`replace_spans`), so validation recomputes the input, and the generators recompute the target
from the same recorded parameters. The source passages are edited text or transcriptions
(common.clean_kind), never real OCR, whose own page furniture is not annotated.
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from ..layout import DEFECT_TYPES, column, furnish, line_defects
from .common import DetSampler, apply_edits, blocks_window, check_text_edit, clean_kind, configured_values, main_text

def _passage(ctx, task, spec, doc, single_line: bool = True) -> tuple[int, int] | None:
    if clean_kind(doc) is None:
        return None
    span = blocks_window(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]),
                         single_line=single_line)
    if span is None:
        return None
    raw = doc["text"][span[0]:span[1]]
    if not looks_clean(raw) or not ctx.text_ok(raw, spec):
        return None
    return span


def _instance(ctx, task, doc, stratum, span, params, sampler, transform: str, tp: dict):
    raw = doc["text"][span[0]:span[1]]
    text = apply_transform(transform, raw, tp)
    return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                         sources=[source_ref(doc, span, "main", "text")], sampler=sampler.info(), seed=ctx.seed,
                         strata=stratum, derived=[{"field": "text", "kind": "transform", "transform": transform,
                                                   "params": tp}])


def _derived(instance: dict, transform: str) -> dict:
    d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
    if d is None or d.get("transform") != transform:
        raise Reject(f"the input is not a recorded {transform} transform")
    return d["params"]


def _inner(lines: list[str], i: int) -> bool:
    """Line i lies inside a paragraph: it and both neighbours are text lines."""
    return 0 < i < len(lines) - 1 and all(lines[k].strip() for k in (i - 1, i, i + 1))


# ============================================================================ page furniture

ARTIFACT_TYPES = ("running_head", "page_number", "catchword", "footnote_marker")
EDIT_TYPES = set(ARTIFACT_TYPES) | {"page_header"}          # page_header: number and head on one line
NUMBER_STYLES = ("{n}", "— {n} —", "- {n} -", "[{n}]", "{n}.")
FOOTNOTE_MARKERS = ("*)", "**)", "1)", "2)", "¹", "²", "*")
_HEAD_OK = re.compile(r"^[^\W\d_][\w .,'’-]*[^\W_]$")


def running_heads(doc: dict) -> list[str]:
    """Plausible running heads of the document: the author and the title of the work (the part
    before a Wikisource '/') of a Wikisource transcription, the article title of Wikipedia, when
    they look like a heading (letters, 4-50 characters). Other sources' titles and collections
    (crawl names, file ids) are not headings."""
    if doc["source"] not in ("wikisource", "wikipedia"):
        return []
    out = []
    author = (doc.get("meta") or {}).get("author") if doc["source"] == "wikisource" else None
    title = (doc.get("title") or "").split("/")[0].strip()
    for c in (author, title):
        c = (c or "").strip()
        if 4 <= len(c) <= 50 and _HEAD_OK.match(c) and sum(ch.isalpha() for ch in c) >= 4 and c not in out:
            out.append(c)
    return out


class PageFurniture(DetSampler):
    """corr.artifact_cleanup: a clean passage laid out as 2-4 printed pages (a column of 40-72
    characters, 8-16 lines a page, starting mid-page) with page furniture at the page breaks, as
    OCR serializes it: running heads (the author or the title of the work, alternating on verso
    and recto pages), page numbers in one consistent style (at the top, at the bottom, or on one
    line with the head), catchwords (the first word of the next page, historical texts only unless
    requested) and footnote markers glued to words. artifact_types restricts the inserted types.
    A share (spec unchanged_share, default 0.1) is the bare column without furniture."""
    name = "page_furniture"
    version = "1"
    SUPPORTED = {"artifact_types": ("all", *ARTIFACT_TYPES), "return": ("clean_text", "removed_lines")}

    def make(self, ctx, task, spec, doc, stratum):
        span = _passage(ctx, task, spec, doc)
        if span is None:
            return None
        params = self.params(ctx, task, spec, doc)
        raw = doc["text"][span[0]:span[1]]
        rng = ctx.rng(task["id"], "pages", doc["id"])
        width = rng.randint(40, 72)
        lines = column(raw, width)
        if len([x for x in lines if x.strip()]) < 10:
            return None
        if ctx.u(task["id"], "unchanged", doc["id"]) < spec.get("unchanged_share", 0.1):
            return _instance(ctx, task, doc, stratum, span, params, self, "page_furniture",
                             {"width": width, "breaks": [], "markers": []})
        historical = clean_kind(doc) == "historical"
        only = params["artifact_types"]
        types = set(ARTIFACT_TYPES) if only == "all" else {only}
        if only == "all":
            if not historical:
                types.discard("catchword")
            if rng.random() < 0.6:
                types.discard("footnote_marker")
        heads = running_heads(doc)
        if not heads:
            if only == "running_head":
                return None
            types.discard("running_head")
        breaks = self._breaks(rng, lines, types, heads) if types - {"footnote_marker"} else []
        markers = self._markers(rng, lines, only == "footnote_marker") if "footnote_marker" in types else []
        if not breaks and not markers:
            return None
        return _instance(ctx, task, doc, stratum, span, params, self, "page_furniture",
                         {"width": width, "breaks": breaks, "markers": markers})

    @staticmethod
    def _breaks(rng, lines: list[str], types: set[str], heads: list[str]) -> list:
        page = rng.randint(8, 16)
        first = rng.randint(2, page - 1)
        style = rng.choice(NUMBER_STYLES)
        number_at = rng.choice(["top", "top", "bottom", "with_head"])
        upper = rng.random() < 0.6
        heads = [h.upper() if upper else h for h in heads]
        verso, recto = (heads[0], heads[-1]) if heads else (None, None)
        n = rng.randint(3, 380)
        out, i = [], first
        while i < len(lines) - 1:
            k = i
            while k < len(lines) - 1 and not (lines[k].strip() and lines[k + 1].strip()):
                k += 1                              # a break between two text lines
            if k >= len(lines) - 1:
                break
            n += 1
            num = style.format(n=n)
            head = (verso if n % 2 == 0 else recto) if "running_head" in types else None
            bottom, top = [], []
            if "catchword" in types:
                bottom.append(["catchword", lines[k + 1].split(" ")[0]])
            if "page_number" in types and number_at == "bottom":
                bottom.append(["page_number", num])
            if "page_number" in types and number_at == "with_head" and head:
                top.append(["page_header", f"{num} {head}" if n % 2 == 0 else f"{head} {num}"])
            else:
                if "page_number" in types and number_at != "bottom":
                    top.append(["page_number", num])
                if head:
                    top.append(["running_head", head])
            arts = bottom + top
            if arts:
                out.append([k, arts])
            i = k + page
        return out

    @staticmethod
    def _markers(rng, lines: list[str], only: bool) -> list:
        cands = [(li, wi) for li, line in enumerate(lines) for wi, tok in enumerate(line.split(" "))
                 if line.strip() and re.search(r"[^\W\d_]{3,}[.,;:]?$", tok) and not tok.endswith("-")]
        if not cands:
            return []
        k = rng.randint(1, 3 if only else 2)
        style = rng.choice(FOOTNOTE_MARKERS)
        chosen = sorted(rng.sample(cands, min(k, len(cands))))
        return [[li, wi, style] for li, wi in chosen]


class ArtifactTarget(LocalGenerator):
    """The column without the inserted furniture; each artifact is a deletion edit typed with its
    artifact type (an inserted line is deleted with its line break)."""
    name = "artifact_removal"
    version = "1"
    method = "deterministic"
    tools = {"layout": "czech_gen.det.documents.furnish (recorded page_furniture transform)"}

    def target(self, instance):
        tp = _derived(instance, "page_furniture")
        text, spans = furnish(main_text(self.pool, instance), **tp)
        if text != instance["input"]["text"]:
            raise Reject("the input differs from its recorded page layout")
        edits = [{"start": s, "end": e, "original": text[s:e], "replacement": "", "type": t} for s, e, t in spans]
        return {"text": apply_edits(text, edits), "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, EDIT_TYPES)
        if any(e["replacement"] for e in target["edits"] or []):
            p.append("an artifact edit is not a deletion")
        only = rec["parameters"].get("artifact_types", "all")
        if only != "all":
            bad = {e.get("type") for e in target["edits"]} - {only} - ({"page_header"} if only in (
                "page_number", "running_head") else set())
            if bad:
                p.append(f"artifact types {sorted(bad)} were not requested ({only})")
        tp = _derived(rec, "page_furniture")
        if target["text"] != "\n".join(column(main_text(self.pool, rec), tp["width"])):
            p.append("the target is not the column of the source")
        return p


# ============================================================================ line defects

DEFECT_LABELS = {"duplicate": "opakování", "gap": "výpadek", "swap": "přehození"}


def _hyphen_cue(lines: list[str], kind: str, i: int, m: int) -> bool:
    """A gap or swap at line i (m lines) breaks a word hyphenated across a line end, so the defect
    is visible in the text: a gap after a hyphenated line or of a block ending with one (the
    word's halves no longer meet), a swap touching a hyphenated line end."""
    if kind == "gap":
        ends = (i - 1, i + m - 1)
    elif kind == "swap":
        ends = (i - 1, i, i + 1)
    else:
        return True
    return any(lines[k].rstrip().endswith("-") for k in ends)


def _defect_ops(rng, lines: list[str], kinds: list[str], cue: bool = False) -> list | None:
    """Non-overlapping defects inside paragraphs, at least two lines apart. With cue, gaps and swaps
    must break a hyphenated word (_hyphen_cue)."""
    ops, taken = [], set()
    for kind in kinds:
        m = 2 if kind == "swap" else (rng.choice([1, 1, 2]))
        cands = []
        for i in range(1, len(lines) - m):
            block = range(i - 2, i + m + 2)
            if any(k in taken for k in block):
                continue
            inner = all(_inner(lines, k) for k in range(i, i + m)) and lines[i + m].strip()
            if not inner:
                continue
            if kind == "swap" and (lines[i] == lines[i + 1] or len(lines[i].split()) < 3 or
                                   len(lines[i + 1].split()) < 3):
                continue
            if kind == "gap" and not all(lines[k].strip() for k in range(i - 1, i + m + 1)):
                continue
            if cue and not _hyphen_cue(lines, kind, i, m):
                continue
            cands.append(i)
        if not cands:
            return None
        i = rng.choice(cands)
        taken.update(range(i, i + m))
        ops.append([kind, i, m])
    return sorted(ops, key=lambda o: o[1])


class LineDefects(DetSampler):
    """seg.discontinuity, unit line: a clean passage laid out as a printed column (40-72
    characters a line) with 0-2 defects of the configured types inside paragraphs: repeated lines
    (1-2 lines repeated right after themselves), a gap (1-2 lines left out mid-paragraph, so the
    text breaks off) and two neighbouring lines swapped. Gaps and swaps are a conservative subset:
    each breaks a word hyphenated across a line end (_hyphen_cue), so the defect is visible without
    the original; a gap or swap that could leave a coherent text is never labelled. n_defects is
    configured or drawn (0: a column without injected defects)."""
    name = "line_defects"
    version = "2"
    SUPPORTED = {"unit": ("line",)}

    def make(self, ctx, task, spec, doc, stratum):
        span = _passage(ctx, task, spec, doc)
        if span is None:
            return None
        params = self.params(ctx, task, spec, doc)
        raw = doc["text"][span[0]:span[1]]
        rng = ctx.rng(task["id"], "defects", doc["id"])
        width = rng.randint(40, 72)
        lines = column(raw, width)
        if len([x for x in lines if x.strip()]) < 8:
            return None
        allowed = list(DEFECT_TYPES) if params["defect_types"] == "all" else [params["defect_types"]]
        n = int(params["n_defects"]) if "n_defects" in params else rng.choice([0, 1, 1, 1, 2, 2])
        kinds = [rng.choice(allowed) for _ in range(n)]
        ops = _defect_ops(rng, lines, kinds, cue=True) if kinds else []
        if ops is None:
            return None
        params["n_defects"] = n
        return _instance(ctx, task, doc, stratum, span, params, self, "line_defects", {"width": width, "ops": ops})


class DefectSpans(LocalGenerator):
    """The defective lines as spans: the repeated copies (opakování), the line after a gap
    (výpadek: text is missing before it) and both swapped lines (přehození)."""
    name = "defect_spans"
    version = "1"
    method = "deterministic"
    tools = {"layout": "czech_gen.det.documents.line_defects (recorded line_defects transform)"}

    def target(self, instance):
        tp = _derived(instance, "line_defects")
        text, spans = line_defects(main_text(self.pool, instance), **tp)
        if text != instance["input"]["text"]:
            raise Reject("the input differs from its recorded line defects")
        allowed = instance["parameters"].get("defect_types", "all")
        kinds = DEFECT_TYPES if allowed == "all" else (allowed,)
        return {"label_set": [DEFECT_LABELS[k] for k in kinds],
                "spans": [{"start": s, "end": e, "text": text[s:e], "label": DEFECT_LABELS[k]} for s, e, k in spans]}

    def validate(self, rec, target):
        p = []
        src = rec["input"]["text"]
        for s in target["spans"]:
            if src[s["start"]:s["end"]] != s["text"] or s["text"] != s["text"].strip() or not s["text"]:
                p.append(f"span {s['start']}-{s['end']} is not a whole line of the input")
            if s["label"] not in target["label_set"]:
                p.append(f"unknown label {s['label']!r}")
        ops = _derived(rec, "line_defects")["ops"]
        if len(ops) != rec["parameters"].get("n_defects"):
            p.append("n_defects differs from the number of defects")
        allowed = rec["parameters"].get("defect_types", "all")
        if allowed != "all" and any(o[0] != allowed for o in ops):
            p.append(f"defects of other types than {allowed}")
        return p


# ============================================================================ duplicates

MAX_REPEATED = 0.4          # repeated text is at most this share of the passage


def _duplicate_sentences(text: str, rng, n: int) -> list | None:
    """Insertions [start, start, ' sentence'] repeating n sentences right after themselves."""
    cands = []
    for a, b in units.block_spans(text):
        ss = units.sentence_spans(text, a, b)
        cands += [(x, y) for x, y in ss[:-1] if 4 <= len(words(text[x:y])) <= 40]
        if ss and 4 <= len(words(text[ss[-1][0]:ss[-1][1]])) <= 40:
            cands.append(ss[-1])
    if len(cands) < n:
        return None
    chosen = sorted(rng.sample(cands, n))
    return [[y, y, " " + text[x:y], "duplicate"] for x, y in chosen]


def _duplicate_paragraphs(text: str, rng, n: int) -> list | None:
    blocks = units.block_spans(text)
    if len(blocks) < 2 or len(blocks) < n:
        return None
    chosen = sorted(rng.sample(blocks, n))
    return [[b, b, "\n\n" + text[a:b], "duplicate"] for a, b in chosen]


class DuplicateUnits(DetSampler):
    """corr.duplicate_remove: a clean passage in which 0-2 units are repeated right after
    themselves, as copy-paste or OCR serialization does: lines of a printed column (unit line),
    sentences (unit sentence) or whole paragraphs (unit paragraph). n_duplicates is configured or
    drawn; 0 gives an unchanged passage."""
    name = "duplicate_units"
    version = "1"
    SUPPORTED = {"unit": ("line", "sentence", "paragraph")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        unit = params["unit"]
        span = _passage(ctx, task, spec, doc)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        rng = ctx.rng(task["id"], "dup", doc["id"])
        n = int(params["n_duplicates"]) if "n_duplicates" in params else rng.choice([0, 1, 1, 1, 2])
        params["n_duplicates"] = n
        if unit == "line":
            width = rng.randint(40, 72)
            lines = column(raw, width)
            ops = _defect_ops(rng, lines, ["duplicate"] * n) if n else []
            if ops is None:
                return None
            return _instance(ctx, task, doc, stratum, span, params, self, "line_defects",
                             {"width": width, "ops": ops})
        edits = [] if n == 0 else (_duplicate_sentences(raw, rng, n) if unit == "sentence"
                                   else _duplicate_paragraphs(raw, rng, n))
        if edits is None or sum(len(e[2]) for e in edits) > MAX_REPEATED * len(raw):
            return None
        return _instance(ctx, task, doc, stratum, span, params, self, "replace_spans",
                         {"edits": edits, "recipe": {"duplicate": unit}})


class DuplicateRemoval(LocalGenerator):
    """The text without the second copies: each repeated unit (a block of 1-2 column lines, a
    sentence, a paragraph) is one deletion edit (type duplicate)."""
    name = "duplicate_removal"
    version = "2"
    method = "deterministic"
    tools = {"layout": "czech_gen.det.documents (recorded line_defects / replace_spans transforms)"}

    def target(self, instance):
        d = next(d for d in instance.get("derived") or [] if d["field"] == "text")
        src = main_text(self.pool, instance)
        text = instance["input"]["text"]
        if d["transform"] == "line_defects":
            out, spans = line_defects(src, **d["params"])
            if out != text:
                raise Reject("the input differs from its recorded line defects")
            # a repeated block of lines is one deletion, with the line break before it
            blocks: list[list[int]] = []
            for s, e, k in spans:
                if k != "duplicate":
                    continue
                if blocks and s == blocks[-1][1] + 1:
                    blocks[-1][1] = e
                else:
                    blocks.append([s, e])
            edits = [{"start": s - 1, "end": e, "original": text[s - 1:e], "replacement": "", "type": "duplicate"}
                     for s, e in blocks]
            target_text = "\n".join(column(src, d["params"]["width"]))
        elif d["transform"] == "replace_spans":
            edits, shift = [], 0
            for s, _e, rep, *_ in sorted(d["params"]["edits"], key=lambda x: x[0]):
                a = s + shift
                edits.append({"start": a, "end": a + len(rep), "original": rep, "replacement": "",
                              "type": "duplicate"})
                shift += len(rep)
            target_text = src
        else:
            raise Reject(f"unexpected transform {d['transform']}")
        return {"text": target_text, "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, {"duplicate"})
        if len(target["edits"] or []) != _n_units(rec):
            p.append("the number of removed copies differs from n_duplicates")
        for e in target["edits"] or []:
            if e["replacement"]:
                p.append("a duplicate edit is not a deletion")
            elif e["original"].strip() not in target["text"]:
                p.append(f"the removed text {e['original'][:30]!r} is not kept once in the target")
        return p


def _n_units(rec: dict) -> int:
    """Removed copies expected: n_duplicates units; a repeated block of lines counts once."""
    d = next(d for d in rec.get("derived") or [] if d["field"] == "text")
    if d["transform"] == "line_defects":
        return len(d["params"]["ops"])
    return int(rec["parameters"].get("n_duplicates", 0))


SAMPLERS = [PageFurniture(), LineDefects(), DuplicateUnits()]
GENERATORS = [ArtifactTarget, DefectSpans, DuplicateRemoval]
TASKS = {"corr.artifact_cleanup": ("page_furniture", "artifact_removal"),
         "seg.discontinuity": ("line_defects", "defect_spans"),
         "corr.duplicate_remove": ("duplicate_units", "duplicate_removal")}

__all__ = ["furnish", "line_defects", "column", "running_heads", "configured_values"]
