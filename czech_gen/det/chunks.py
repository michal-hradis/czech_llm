"""Text chunking from the natural structure of documents (#171): seg.chunk_boundaries, and the
paragraph and section detection it shares with seg.split and seg.topic_segment.

* **Paragraphs.** A paragraph of the source is a line (Wikipedia, BUT-LCC) or block that reads as prose:
  it begins and ends like a sentence, has at least 8 words and mostly letters. Headings, list
  items, captions and table rows are not paragraphs (`prose_line`, `prose_block`).
* **Sections of Wikipedia articles.** Dataset v0.3 keeps section titles as plain lines without
  markup. `wikipedia_sections` takes one or two consecutive heading-like lines directly followed by a
  prose line as a heading (short, capitalised, no final punctuation). It is a heuristic. Longer
  runs of short lines are lists and make their section unusable, as does every other non-prose
  line. Sections of Wikisource pages come from the wikitext headings (sections.section_runs).
* **seg.chunk_boundaries** (`chunk_units` / `chunk_starts`): the text as numbered units
  (sentences, printed lines or whole paragraphs), and as the target the units where a new chunk
  begins, without the first one. level=paragraph: the paragraph breaks of the source;
  level=section: its section breaks (headings removed). chunk_words asks for chunks of about that
  many words: the target is then the subset of the real breaks whose chunks are closest to the size
  (`choose_breaks`). A share of the inputs (`single_share`) has no break.
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import item_id, make_instance, source_ref
from .common import DetSampler, clean_kind, words_ok

_PROSE_END = re.compile(r"[.!?…][“”\"»)\]]*$")
_PROSE_START = re.compile(r"^[„“”\"»«(\[–—]*\s*[^\W_]")
_HEAD_BAD_END = re.compile(r"[.!?…:;,“”\"»)\]\d–-]$")
Span = tuple[int, int]


def prose_line(t: str, min_words: int = 8) -> bool:
    """A single line that reads as a paragraph: not a heading, a list item or a table row."""
    t = t.strip()
    m = _PROSE_START.match(t)
    return bool(m) and "\n" not in t and not t[m.end() - 1].islower() and bool(_PROSE_END.search(t)) \
        and len(words(t)) >= min_words and letter_ratio(t) >= 0.7 and not re.search(r"[ \t]{3,}|\t|\|", t)


def prose_block(t: str, min_words: int = 8) -> bool:
    """A blank-line block that is one paragraph: one prose line, or wrapped lines of a printed
    column (long lines, of which some end inside a sentence). Two paragraphs, or a heading and its
    paragraph, on consecutive lines are not one paragraph."""
    lines = [x.strip() for x in t.strip().split("\n")]
    if len(lines) > 1 and (min(map(len, lines[:-1])) < 40 or all(_PROSE_END.search(x) for x in lines[:-1])):
        return False
    return prose_line(" ".join(lines), min_words)


def heading_line(t: str, max_words: int = 8) -> bool:
    t = t.strip()
    return 0 < len(t) <= 70 and t[:1].isupper() and len(t.split()) <= max_words and \
        not _HEAD_BAD_END.search(t) and not re.search(r"[|=•*\t]| – ", t) and letter_ratio(t) >= 0.7


def wikipedia_sections(text: str) -> list[dict | None]:
    """The article as sections {head, body, ok} like sections.page_sections: the lead (before the
    first heading) is None; a section with a line that is neither prose nor a heading is not ok."""
    lines = units.line_spans(text)
    kinds = ["prose" if prose_line(text[a:b]) else "head" if heading_line(text[a:b]) else "other" for a, b in lines]
    out: list[dict | None] = [None]
    cur, k = None, 0
    while k < len(lines):
        if kinds[k] == "head":
            e = k
            while e < len(lines) and kinds[e] == "head":
                e += 1
            if e - k <= 2 and e < len(lines) and kinds[e] == "prose" and (k == 0 or kinds[k - 1] == "prose"):
                cur = {"head": lines[k], "body": [], "ok": True}
                out.append(cur)
            else:                            # a list, a table or an empty section
                cur = None
                out.append(None)
            k = e
            continue
        if cur is not None:
            if kinds[k] == "prose":
                cur["body"].append(lines[k])
            else:
                cur["ok"] = False
        k += 1
    return out


def paragraph_runs(doc: dict) -> list[list[Span]]:
    """Maximal runs of consecutive paragraphs (nothing between them but line breaks)."""
    text = doc["text"]
    spans, test = (units.line_spans(text), prose_line) if doc["source"] in ("wikipedia", "butlcc") \
        else (units.block_spans(text), prose_block)
    runs, cur = [], []
    for a, b in spans:
        if test(text[a:b]):
            cur.append((a, b))
        elif cur:
            runs.append(cur)
            cur = []
    return runs + [cur] if cur else runs


def wrapped_lines(text: str, span: Span, width: int) -> list[Span]:
    """The paragraph as printed lines of at most `width` characters, broken between words."""
    out, start, end = [], None, None
    for m in re.finditer(r"\S+", text[span[0]:span[1]]):
        a, b = span[0] + m.start(), span[0] + m.end()
        if start is not None and b - start > width:
            out.append((start, end))
            start = None
        if start is None:
            start = a
        end = b
    return out + [(start, end)] if start is not None else out


def choose_breaks(sizes: list[int], target: int) -> list[int]:
    """Indices (>= 1) of the parts that start a chunk so that the chunks, made of whole
    consecutive parts, are closest to `target` words (least sum of squared differences; on a tie
    the fewest chunks)."""
    n = len(sizes)
    total = [0]
    for s in sizes:
        total.append(total[-1] + s)
    best = [(0, 0, None)] + [None] * n
    for j in range(1, n + 1):
        best[j] = min((best[i][0] + (total[j] - total[i] - target) ** 2, best[i][1] + 1, i) for i in range(j))
    cuts, j = [], n
    while j:
        j = best[j][2]
        if j:
            cuts.append(j)
    return cuts[::-1]


def section_groups(ctx, doc: dict, max_title_words: int) -> list[list[list[Span]]]:
    """Runs of consecutive usable sections, each the list of its paragraphs."""
    from . import sections as S
    if doc["source"] == "wikipedia":
        runs = S.good_runs(doc["text"], wikipedia_sections(doc["text"]), max_title_words)
    else:
        from .structure import structure_index
        marked = structure_index(ctx.pool).get(doc["id"]) if doc["source"] == "wikisource" else None
        runs = S.section_runs(doc["text"], marked, max_title_words) if marked else []
    return [[s["body"] for s, _t in run] for run in runs]


class ChunkUnits(DetSampler):
    """seg.chunk_boundaries instances (see the module docstring). The groups (paragraphs or
    sections) of the window are recorded as `groups`: the number of units of each."""
    name = "chunk_units"
    version = "1"
    SUPPORTED = {"level": ("paragraph", "section"), "unit": ("sentence", "line", "paragraph"),
                 "chunk_words": ("free", "100", "200", "300", "500")}

    @staticmethod
    def _windows(text, runs, lo, hi, single):
        """Windows of consecutive groups with lo-hi words, the longest from each start (single:
        one group); as (first, end, run, words per group)."""
        out = []
        for run in runs:
            size = [sum(len(words(text[a:b])) for a, b in g) for g in run]
            for i in range(len(run)):
                j, n = i, 0
                while j < len(run) and n + size[j] <= hi and (not single or j == i):
                    n += size[j]
                    j += 1
                if n >= lo and (single or j - i >= 2):
                    out.append((i, j, run, size))
        return out

    def make(self, ctx, task, spec, doc, stratum):
        p = self.params(ctx, task, spec, doc)
        if p is None or clean_kind(doc) is None or (p["level"], p["unit"]) == ("paragraph", "paragraph"):
            return None
        text, rng = doc["text"], ctx.rng(task["id"], "chunks", doc["id"])
        if p["level"] == "section":
            runs = section_groups(ctx, doc, int(spec.get("max_title_words", 8)))
        else:
            runs = [[[x] for x in run] for run in paragraph_runs(doc)]
        lo, hi = spec["length_words"]
        single = p["chunk_words"] == "free" and rng.random() < spec.get("single_share", 0.08)
        # a length band per instance, so that short texts do not fill the quota; the other bands in
        # random order when the document has no such text
        bands = [[lo, hi]] if single else [list(b) for b in spec.get("length_bands") or [[lo, hi]]]
        rng.shuffle(bands)
        cands = next((c for b in bands if (c := self._windows(text, runs, *b, single))), [])
        if not cands:
            return None
        i, j, run, size = cands[rng.randrange(len(cands))]
        groups, sizes = run[i:j], size[i:j]
        cuts = list(range(1, len(groups)))
        if p["chunk_words"] != "free":
            if sum(sizes) < 1.5 * int(p["chunk_words"]):
                return None                          # nothing to decide: one chunk
            cuts = choose_breaks(sizes, int(p["chunk_words"]))
        width = rng.randint(40, 75)
        spans, counts = [], []
        for g in groups:
            us = []
            for a, b in g:
                us += [(a, b)] if p["unit"] == "paragraph" else units.sentence_spans(text, a, b) \
                    if p["unit"] == "sentence" else wrapped_lines(text, (a, b), width)
            spans += us
            counts.append(len(us))
        if not 2 <= len(spans) <= int(spec.get("max_units", 150)) or 0 in counts:
            return None
        shown = "".join(re.sub(r"\s+", "", text[a:b]) for a, b in spans)
        if shown != "".join(re.sub(r"\s+", "", text[a:b]) for g in groups for a, b in g):
            return None                              # the sentence splitter lost a piece
        ids = [item_id(doc["id"], a, b) for a, b in spans]
        texts = [text[a:b] for a, b in spans]
        joined = " ".join(texts)
        if len(set(ids)) != len(ids) or any("\n" in t for t in texts) or not looks_clean(joined) \
                or not ctx.text_ok(joined, spec) or not words_ok(texts, spec):
            return None
        first = [sum(counts[:k]) for k in cuts]
        recipe = {"rule": f"{self.name}-{self.version}", "groups": counts, "starts": first,
                  "route": f"{doc['source']}_{p['level']}s", **({"width": width} if p["unit"] == "line" else {})}
        return make_instance(task_id=task["id"], parameters=p, input={"items": dict(zip(ids, texts))},
                             sources=[source_ref(doc, s, "main", f"items.{i}") for i, s in zip(ids, spans)],
                             sampler=self.info(), seed=ctx.seed, strata={**stratum, "chunking": recipe})


class ChunkStarts(LocalGenerator):
    """The units that begin a chunk, except the first unit."""
    name = "chunk_starts"
    version = "1"
    method = "deterministic"

    def _recipe(self, x: dict) -> dict:
        r = (x.get("strata") or {}).get("chunking")
        if not r:
            raise Reject("no recorded chunk structure")
        return r

    def target(self, instance):
        ids = list(instance["input"]["items"])
        return {"selected": [ids[k] for k in self._recipe(instance)["starts"]]}

    def validate(self, rec, target):
        ids, r = list(rec["input"]["items"]), self._recipe(rec)
        begins = {sum(r["groups"][:k]) for k in range(1, len(r["groups"]))}
        at = [ids.index(x) for x in target["selected"]]
        p = []
        if sum(r["groups"]) != len(ids):
            p.append("the groups do not cover the units")
        if at != sorted(set(at)) or not set(at) <= begins:
            p.append("a chunk start is not a break of the source")
        if rec["parameters"]["chunk_words"] == "free" and set(at) != begins:
            p.append("a break of the source is missing")
        spans = {s["field"]: s for s in rec["sources"]}
        for k in at:                                 # the source itself breaks here
            a, b = spans[f"items.{ids[k - 1]}"], spans[f"items.{ids[k]}"]
            if "\n" not in self.pool.get(b["doc_id"])["text"][a["end"]:b["start"]]:
                p.append("no line break in the source before a chunk start")
        return p


SAMPLERS = [ChunkUnits()]
GENERATORS = [ChunkStarts]
TASKS = {"seg.chunk_boundaries": ("chunk_units", "chunk_starts")}
