"""Document structure restoration with known targets (#28): seg.structure_restore.

The target is the Markdown rendering of a passage's explicit structure; the input is the passage
flattened into one line (the way text copied from a PDF or a web page loses its layout).

Where the structure comes from:

* **Wikisource markup** (headings and lists): the v0.2 Wikisource documents are the cleaned text
  of pages of the raw dump (data/raw/wikisource), whose wikitext marks headings (`== … ==`),
  bulleted items (`*`) and numbered items (`#`). `structure_index` maps these elements to the
  lines of the document text (a heading or an item is a line of its own after cleaning) and caches
  the map. Only reliable mappings are used: an element whose text is on exactly as many document
  lines as there are elements with that text, in the same order. Lines that an element could map
  to ambiguously (repeated text) and lines that contain an element's text without being it are
  marked `unreliable`, and no passage includes them. An element missing from the cleaned text
  altogether is ignored.
* **Paragraph breaks** of clean prose (contemporary edited text, transcriptions): the blank lines
  between single-line paragraphs, for elements=paragraphs. Every paragraph must end like a
  sentence, so an unmarked heading (Wikipedia section titles are plain lines in v0.2) is never
  taken for a paragraph.

The block labels of the passage are recorded in the `flatten_structure` transform (czech_gen
.layout), so validation recomputes the input and the generator the target without the dump.
"""

from __future__ import annotations

import gzip
import json
import re

from czech_bench.text import looks_clean, words
from czech_corpus.utils import DATA_ROOT

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..layout import restore_structure
from ..schema import make_instance, sha16, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, clean_kind, configured_values

DUMP = DATA_ROOT / "raw" / "wikisource" / "cswikisource-latest-pages-articles.xml.bz2"
_HEADING = re.compile(r"^(=+)\s*(.+?)\s*\1\s*$")
_ITEM = re.compile(r"^([*#]+)\s*(.*\S)\s*$")
_SENTENCE_END = re.compile(r"[.!?…:;“”\"»)]$")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def markup_elements(wikitext: str) -> list[tuple[str, str]]:
    """(kind, visible text) of the headings and list items of a page, in order."""
    import mwparserfromhell as mwp
    out = []
    for line in wikitext.split("\n"):
        m = _HEADING.match(line)
        if m:
            kind, raw = "heading", m.group(2)
        else:
            m = _ITEM.match(line)
            if not m:
                continue
            kind = "item_number" if m.group(1).endswith("#") else "item_bullet"
            raw = m.group(2)
        vis = _norm(mwp.parse(raw).strip_code(normalize=True, collapse=True))
        if vis:
            out.append((kind, vis))
    return out


def match_lines(text: str, elements: list[tuple[str, str]]) -> list[list]:
    """[start, end, kind] of the document lines that are the given elements (a line equals the
    element's visible text up to whitespace), sorted by position. A text shared by elements and
    lines maps only if there are as many lines as elements with it and the mapping keeps the
    element order; otherwise its lines get kind `unreliable`, as do lines that contain an
    unmatched element's text (of 2+ words) inside other text."""
    lines, pos = [], 0
    for line in text.split("\n"):
        lead = len(line) - len(line.lstrip())
        if line.strip():
            lines.append((pos + lead, pos + len(line.rstrip()), _norm(line)))
        pos += len(line) + 1
    by_text: dict[str, list] = {}
    for a, b, t in lines:
        by_text.setdefault(t, []).append((a, b))
    n_el: dict[str, int] = {}
    for _k, t in elements:
        n_el[t] = n_el.get(t, 0) + 1
    seen: dict[str, int] = {}
    mapped, bad = [], set()
    for k, t in elements:
        cands = by_text.get(t, [])
        if cands and len(cands) == n_el[t]:
            i = seen.get(t, 0)
            seen[t] = i + 1
            mapped.append([*cands[i], k])
        elif cands:
            bad.update(cands)
        elif len(t.split()) >= 2:
            bad.update((a, b) for a, b, lt in lines if t in lt)
    # the mapping must keep the element order; elements out of order are unreliable
    ok, last = [], -1
    for m in mapped:
        if m[0] > last:
            ok.append(m)
            last = m[0]
        else:
            bad.add((m[0], m[1]))
    out = [m for m in ok if (m[0], m[1]) not in bad] + [[a, b, "unreliable"] for a, b in bad]
    return sorted(out)


def structure_index(pool) -> dict[str, list[list]]:
    """doc_id -> structured lines [start, end, kind] of the pool's Wikisource documents that have
    headings or list items in their markup. Built from the raw dump once and cached under
    DATA_ROOT/generation/cache (keyed by the dump and the pool)."""
    memo = getattr(pool, "_structure_memo", None)
    if memo is not None:
        return memo
    ws = {d["source_id"]: d for d in pool.docs() if d["source"] == "wikisource"}
    if not DUMP.exists() or not ws:
        pool._structure_memo = {}
        return pool._structure_memo
    st = DUMP.stat()
    key = sha16({"dump": [st.st_size, int(st.st_mtime)], "matching": 2,
                 "docs": sorted((d["id"], d["text_sha1"]) for d in ws.values())})
    path = DATA_ROOT / "generation" / "cache" / f"wikisource-structure-{key}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            index = json.load(f)
    else:
        from czech_corpus.sources.wikisource import _iter_pages
        index = {}
        for title, _ns, wikitext in _iter_pages():
            d = ws.get(title)
            if d is None or not re.search(r"^(=+[^=\n]+=+|[*#]+\s*\S)", wikitext, re.M):
                continue
            lines = match_lines(d["text"], markup_elements(wikitext))
            if any(k != "unreliable" for *_x, k in lines):
                index[d["id"]] = lines
        if pool.dataset_build_sha256:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(index, f)
            tmp.replace(path)
    pool._structure_memo = index
    return index


def _blocks(text: str, marked: list[list]) -> list[list] | None:
    """The document as blocks [start, end, kind]: the marked lines, and paragraphs (blank-line
    separated runs of other lines, which must be single lines). None if a paragraph spans several
    lines (verse, unmarked layout) and for an unreliable line, so that no passage includes it."""
    marks = {(a, b): k for a, b, k in marked}
    out = []
    for a, b in units.block_spans(text):
        para_lines = []
        for x, y in units.line_spans(text, a, b):
            k = marks.get((x, y))
            if k == "unreliable":
                if para_lines:
                    out.append(None if len(para_lines) > 1 else [*para_lines[0], "paragraph"])
                    para_lines = []
                out.append(None)
            elif k:
                if para_lines:
                    out.append(None if len(para_lines) > 1 else [*para_lines[0], "paragraph"])
                    para_lines = []
                out.append([x, y, k])
            else:
                para_lines.append((x, y))
        if para_lines:
            out.append(None if len(para_lines) > 1 else [*para_lines[0], "paragraph"])
    return out


def _window(text: str, blocks: list, u: float, n_words: tuple[int, int], need: set[str]) -> list | None:
    """Consecutive blocks with lo-hi words, no multi-line paragraph, containing a block of one of
    the `need` kinds (any for an empty set)."""
    lo, hi = n_words
    starts = list(range(len(blocks)))
    k0 = int(u * len(starts))
    for k in starts[k0:] + starts[:k0]:
        n, run = 0, []
        for b in blocks[k:]:
            if b is None:
                break
            n += len(words(text[b[0]:b[1]]))
            if n > hi:
                break
            run.append(b)
            if n >= lo and (not need or any(x[2] in need for x in run)):
                if run[-1][2] == "heading":         # never end on a heading
                    continue
                return run
    return None


_ITEM_END = re.compile(r"[.,;:!?…“”\"»)]$")


def _recoverable(text: str, run: list, elements: str, bullets: bool, max_heading_words: int | None = None) -> bool:
    """Sampling preferences that keep the restored elements plausible to find in the flattened
    input (not a proof that the layout is unique): headings of at most max_heading_words words
    (spec option, an easy subset; no limit by default); without bullets every restored list item
    ends with punctuation (items run together without it, as in a table of contents, are
    ambiguous) and no restored item is numbered (its number is not in the input)."""
    for a, b, k in run:
        t = text[a:b]
        if k == "heading" and max_heading_words and len(words(t)) > max_heading_words:
            return False
        if k.startswith("item") and not bullets and elements in ("lists", "all") and (
                k == "item_number" or not _ITEM_END.search(t.rstrip())):
            return False                   # a dropped item number cannot be restored
    return True


KIND_OF = {"headings": {"heading"}, "lists": {"item_bullet", "item_number"}, "paragraphs": {"paragraph"}}


class StructurePassages(DetSampler):
    """seg.structure_restore: consecutive blocks of a document, flattened into one line.

    elements follows from the document (a configured choice only restricts it): a Wikisource page
    with matched markup (structure_index) gives headings / lists / all, whichever it has (drawn
    among them; pages without matched markup give no instance); any other clean document gives
    paragraphs: 2+ single-line paragraphs that all end like a sentence. bullets_kept: the bullet "•" (numbered items: their number) stays in the
    flattened input. A share (spec unchanged_share, default 0.06) is one plain paragraph of such
    a passage (nothing to restore)."""
    name = "structure_passages"
    version = "2"
    SUPPORTED = {"elements": ("headings", "paragraphs", "lists", "all"), "bullets_kept": (True, False),
                 "output_markup": ("markdown",)}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        marked = structure_index(ctx.pool).get(doc["id"]) if doc["source"] == "wikisource" else None
        conf = configured_values(spec, "elements")
        allowed = [e for e in self.SUPPORTED["elements"] if conf is None or e in conf]
        if marked:                                 # the markup decides which elements there are
            kinds = {k for *_x, k in marked}
            opts = [e for e in ("all", "headings", "lists") if e in allowed and KIND_OF.get(e, kinds) & kinds]
            if not opts:
                return None
            elements = opts[int(ctx.u(task["id"], "elements", doc["id"]) * len(opts))]
        elif doc["source"] == "wikisource":       # Wikisource pages give the markup route only
            return None
        else:
            elements = "paragraphs"
        params = self.params(ctx, task, spec, doc, elements=elements)
        if params is None:
            return None
        u = ctx.u(task["id"], "pos", doc["id"])
        lo_hi = tuple(spec["length_words"])
        if elements == "paragraphs":
            blocks = _blocks(doc["text"], [])
            run = _window(doc["text"], blocks, u, lo_hi, set()) if blocks else None
            if run is not None and (len(run) < 2 or not all(_SENTENCE_END.search(doc["text"][a:b])
                                                            for a, b, _k in run)):
                run = None
        else:
            blocks = _blocks(doc["text"], marked)
            run = _window(doc["text"], blocks, u, lo_hi, KIND_OF.get(elements, KIND_OF["headings"] | KIND_OF["lists"]))
        # the no-change share is taken from passages of the structured route (the longest plain
        # paragraph of the run), so that it does not grow with the documents the route rejects
        if run and ctx.u(task["id"], "unchanged", doc["id"]) < spec.get("unchanged_share", 0.06):
            paras = [x for x in run if x[2] == "paragraph" and _SENTENCE_END.search(doc["text"][x[0]:x[1]])]
            best = max(paras, key=lambda x: x[1] - x[0], default=None)
            run = [best] if best and len(words(doc["text"][best[0]:best[1]])) >= lo_hi[0] else None
        if not run or not _recoverable(doc["text"], run, elements, bool(params["bullets_kept"]),
                                       spec.get("max_heading_words")):
            return None
        a, b = run[0][0], run[-1][1]
        raw = doc["text"][a:b]
        if not looks_clean(raw) or not ctx.text_ok(raw, spec):
            return None
        tp = {"blocks": [[x - a, y - a, k] for x, y, k in run], "bullets": bool(params["bullets_kept"]),
              "recipe": {"structure": "wikisource markup" if elements != "paragraphs" else "paragraph breaks"}}
        text = apply_transform("flatten_structure", raw, tp)
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, (a, b), "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "flatten_structure",
                                       "params": tp}])


class MarkdownStructure(LocalGenerator):
    """The flattened passage with the requested elements restored in Markdown ("## " headings,
    "- " / "1. " items, a blank line between paragraphs and between a list and prose); edits =
    null. It is a plausible reconstruction of the known source layout, not the only one."""
    name = "markdown_structure"
    version = "2"
    method = "deterministic"
    tools = {"structure": f"Wikisource wikitext markup ({DUMP.name}, czech_gen.det.structure) / paragraph breaks",
             "layout": "czech_gen.layout.restore_structure"}

    def target(self, instance):
        d = next((x for x in instance.get("derived") or [] if x["field"] == "text"), None)
        if d is None or d["transform"] != "flatten_structure":
            raise Reject("the input is not a recorded flatten_structure transform")
        s = instance["sources"][0]
        raw = self.pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        return {"text": restore_structure(raw, d["params"]["blocks"], instance["parameters"]["elements"],
                                          d["params"]["bullets"]), "edits": None}

    def validate(self, rec, target):
        p = []
        if content(target["text"], markup=True) != content(rec["input"]["text"]):
            p.append("the target differs from the input in more than structure markup")
        el = rec["parameters"]["elements"]
        blocks = _derived_blocks(rec)
        if el in ("headings", "lists") and len(blocks) > 1 and not any(k in KIND_OF[el] for *_x, k in blocks):
            p.append(f"elements={el}, but the passage has none")
        return p


def content(text: str, markup: bool = False) -> str:
    """The text without structure: the Markdown heading and bullet markers at line starts (markup)
    and the "•" bullets of flattened items removed, whitespace collapsed. Words, numbers (item
    numbers included) and punctuation all count."""
    if markup:
        text = re.sub(r"(?m)^(## |- )", "", text)
    text = re.sub(r"(^|\s)• ", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _derived_blocks(rec: dict) -> list:
    return next(x for x in rec["derived"] if x["field"] == "text")["params"]["blocks"]


SAMPLERS = [StructurePassages()]
GENERATORS = [MarkdownStructure]
TASKS = {"seg.structure_restore": ("structure_passages", "markdown_structure")}

__all__ = ["structure_index", "markup_elements", "match_lines", "_norm"]
