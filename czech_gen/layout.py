"""Pure layout functions of the #28 document tasks (recorded transforms, czech_gen.transforms):
a clean passage laid out as a printed column, with page furniture or line defects added. Each
returns the laid-out text and the spans of what was added, so generators recompute targets from
the same recorded parameters."""

from __future__ import annotations

import random
import re

from czech_bench import corrupt

DEFECT_TYPES = ("duplicate", "gap", "swap")


def column(text: str, width: int) -> list[str]:
    """The lines of `text` (single-line paragraphs) laid out at `width` characters with Czech
    line-end hyphenation; a blank line separates paragraphs."""
    pars = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if any("\n" in p for p in pars):
        raise ValueError("a column needs single-line paragraphs")
    return corrupt.reflow(pars, width, random.Random(0), 0).split("\n")


def furnish(text: str, width: int, breaks: list, markers: list) -> tuple[str, list[tuple[int, int, str]]]:
    """The column of `text` with page furniture, and the artifact spans (start, end, type) in it.

    breaks: [[line, [[type, artifact line], ...]], ...] inserts the artifact lines after column
    line `line` (never after the last line); markers: [[line, word, marker], ...] glues a footnote
    marker to the end of whitespace token `word` of column line `line`. Deleting the spans gives
    the column exactly (each inserted line is deleted with its line break)."""
    lines = column(text, width)
    after: dict[int, list] = {}
    for li, arts in breaks:
        if not 0 <= li < len(lines) - 1:
            raise ValueError(f"page break after line {li} outside the column of {len(lines)} lines")
        after.setdefault(li, []).extend(arts)
    marks: dict[int, dict[int, str]] = {}
    for li, wi, m in markers:
        marks.setdefault(li, {})[wi] = m
    out, spans, pos = [], [], 0
    for i, line in enumerate(lines):
        if i in marks:
            toks, buf = line.split(" "), ""
            if max(marks[i]) >= len(toks):
                raise ValueError(f"footnote marker after token {max(marks[i])} of a line of {len(toks)} tokens")
            for wi, tok in enumerate(toks):
                buf += (" " if wi else "") + tok
                if wi in marks[i]:
                    s = pos + len(buf)
                    buf += marks[i][wi]
                    spans.append((s, s + len(marks[i][wi]), "footnote_marker"))
            line = buf
        out.append(line + "\n")
        pos += len(line) + 1
        for typ, art in after.get(i, []):
            if "\n" in art or not art.strip():
                raise ValueError("an artifact is one non-empty line")
            spans.append((pos, pos + len(art) + 1, typ))
            out.append(art + "\n")
            pos += len(art) + 1
    return "".join(out)[:-1], spans


def page_furniture_t(text: str, width: int, breaks: list, markers: list) -> str:
    return furnish(text, width, breaks, markers)[0]


def line_defects(text: str, width: int, ops: list) -> tuple[str, list[tuple[int, int, str]]]:
    """The column of `text` with line defects, and the defect spans (start, end, kind) in it.

    ops ([kind, line, m], column line indices, not overlapping):
      duplicate  lines line..line+m-1 are repeated right after themselves; the copies are marked
      gap        lines line..line+m-1 are left out; the line after the gap is marked
      swap       lines line and line+1 change places (m = 2); both are marked"""
    lines = column(text, width)
    plan: dict[int, tuple[str, int]] = {}
    for kind, li, m in ops:
        if kind not in DEFECT_TYPES or not 0 <= li < len(lines) or m < 1 or li + m > len(lines):
            raise ValueError(f"bad line defect {[kind, li, m]}")
        # a gap also consumes (and marks) the line after it
        reach = li + m + (1 if kind == "gap" else 0)
        if reach > len(lines):
            raise ValueError("a gap needs a following line")
        if any(k in plan for k in range(li, reach)):
            raise ValueError("line defects overlap")
        plan.update({k: ("covered", 0) for k in range(li, reach)})
        plan[li] = (kind, m)
    out: list[tuple[str, bool]] = []        # (line, marked)
    i = 0
    while i < len(lines):
        kind, m = plan.get(i, (None, 1))
        if kind == "duplicate":
            out += [(x, False) for x in lines[i:i + m]] + [(x, True) for x in lines[i:i + m]]
        elif kind == "gap":
            if i + m >= len(lines):
                raise ValueError("a gap needs a following line")
            out.append((lines[i + m], True))
            m += 1
        elif kind == "swap":
            if m != 2:
                raise ValueError("a swap exchanges two lines")
            out += [(lines[i + 1], True), (lines[i], True)]
        else:
            out.append((lines[i], False))
        i += m
    text_out, spans, pos = [], [], 0
    labels = []
    for k, (line, marked) in enumerate(out):
        if marked:
            if not line.strip():
                raise ValueError("a marked line is empty")
            labels.append((pos, pos + len(line)))
        text_out.append(line)
        pos += len(line) + 1
    # the kind of each marked span, in order
    kinds = []
    for i in sorted(plan):
        kind, m = plan[i]
        if kind == "duplicate":
            kinds += ["duplicate"] * m
        elif kind == "gap":
            kinds.append("gap")
        elif kind == "swap":
            kinds += ["swap", "swap"]
    spans = [(s, e, kd) for (s, e), kd in zip(labels, kinds)]
    return "\n".join(text_out), spans


def line_defects_t(text: str, width: int, ops: list) -> str:
    return line_defects(text, width, ops)[0]




def ocr_variant(text: str, width: int, edits: list) -> str:
    """One OCR hypothesis of `text`: its column with explicit replacements [[start, end,
    replacement], ...] in column coordinates (recognition errors, a dropped or repeated line)."""
    base = "\n".join(column(text, width))
    out, cur = [], 0
    for s, e, rep in sorted(edits, key=lambda x: (x[0], x[1])):
        if s < cur or e > len(base) or s > e:
            raise ValueError(f"edit {s}-{e} overlaps or lies outside the column")
        out += [base[cur:s], rep]
        cur = e
    out.append(base[cur:])
    return "".join(out)


# ----------------------------------------------------------------------------- structure (#28)

STRUCTURE_KINDS = {"all": {"heading", "item_bullet", "item_number", "paragraph"}, "headings": {"heading"},
                   "lists": {"item_bullet", "item_number"}, "paragraphs": {"paragraph"}}


def _structure_parts(text: str, blocks: list, bullets: bool):
    """(kind, normalized text, flattened form, item number) of each block."""
    out, prev, num = [], None, 0
    for a, b, k in blocks:
        t = re.sub(r"\s+", " ", text[a:b].replace("\xa0", " ")).strip()
        if not t:
            raise ValueError("an empty structure block")
        num = num + 1 if (k == "item_number" and prev == k) else 1
        flat = t
        if bullets and k == "item_bullet":
            flat = "• " + t
        elif bullets and k == "item_number":
            flat = f"{num}. {t}"
        out.append((k, t, flat, num))
        prev = k
    return out


def flatten_structure_t(text: str, blocks: list, bullets: bool, recipe: dict | None = None) -> str:
    """The blocks [[start, end, kind], ...] of `text` joined into one line: headings run into the
    following text, list items keep their bullet "•" (numbered items their number) only with
    `bullets`. `recipe` records where the labels come from and is not used."""
    return " ".join(flat for _k, _t, flat, _n in _structure_parts(text, blocks, bullets))


def restore_structure(text: str, blocks: list, elements: str, bullets: bool) -> str:
    """The flattened text with the requested elements restored in Markdown: "## " headings
    (preceded by a blank line; one normalized level, not the original hierarchy), "- " and "1. "
    items on their own lines, a blank line between paragraphs and between a list and adjacent
    prose; elements that are not requested stay as flattened (joined by spaces)."""
    want = STRUCTURE_KINDS[elements]
    out, prev = "", None                   # prev: (kind, restored)
    for k, t, flat, num in _structure_parts(text, blocks, bullets):
        on = k in want
        shown = ("## " + t if k == "heading" else "- " + t if k == "item_bullet"
                 else f"{num}. {t}" if k == "item_number" else t) if on else flat
        if out:
            pk, pon = prev
            # a list is separated from prose by a blank line both ways (no Markdown parser takes
            # the prose for a continuation of the last item, or the list for part of a paragraph)
            item_before = pon and pk.startswith("item")
            if on and k == "heading":
                sep = "\n\n"
            elif on and k.startswith("item"):
                sep = "\n" if item_before or (pon and pk == "heading") else "\n\n"
            elif on and k == "paragraph":
                sep = "\n" if pon and pk == "heading" else "\n\n" if pon else " "
            elif pon and pk == "heading":
                sep = "\n"
            elif item_before:
                sep = "\n\n"
            else:
                sep = " "
            out += sep
        out += shown
        prev = (k, on)
    return out


# ----------------------------------------------------------------------------- text versions (#28)

def version_units(text: str, unit: str) -> list[str]:
    """The text with whitespace normalized to single spaces, as words or sentences (which,
    joined by single spaces, give the normalized text back)."""
    from .units import sentence_spans
    norm = " ".join(text.split())
    if unit == "word":
        return norm.split(" ") if norm else []
    if unit != "sentence":
        raise ValueError(f"unknown unit {unit!r}")
    sents = [norm[a:b] for a, b in sentence_spans(norm)]
    if " ".join(sents) != norm:
        raise ValueError("the sentences do not cover the text")
    return sents


def apply_version_ops(us: list[str], ops: list) -> list[str]:
    """Apply changes given in original unit positions: ["delete", i, n], ["replace", i, n,
    [units]], ["insert", p, [units]] (before unit p; p = len for the end), ["move", i, n, p] (units
    i..i+n-1 moved before unit p). Changes may not touch the same or adjacent units."""
    taken, inserts, repl = set(), {}, {}
    def claim(lo, hi):
        if any(k in taken for k in range(lo, hi)):
            raise ValueError("overlapping changes")
        taken.update(range(lo, hi))
    for op in ops:
        kind = op[0]
        if kind in ("delete", "replace", "move"):
            i, n = op[1], op[2]
            if n < 1 or i < 0 or i + n > len(us):
                raise ValueError(f"bad change {op}")
            claim(i - 1, i + n + 1)
            if kind == "replace":
                repl[i] = (n, list(op[3]))
            else:
                repl[i] = (n, [])
            if kind == "move":
                p = op[3]
                if not 0 <= p <= len(us):
                    raise ValueError(f"bad change {op}: destination outside the text")
                if i - 1 <= p <= i + n + 1:
                    raise ValueError("a move must leave its neighbourhood")
                claim(p - 1, p + 1)
                inserts[p] = list(us[i:i + n])
        elif kind == "insert":
            p = op[1]
            if not 0 <= p <= len(us) or not op[2]:
                raise ValueError(f"bad change {op}")
            claim(p - 1, p + 1)
            inserts[p] = list(op[2])
        else:
            raise ValueError(f"unknown change {kind!r}")
    out, p = [], 0
    while p <= len(us):
        out += inserts.get(p, [])
        if p == len(us):
            break
        if p in repl:
            n, new = repl[p]
            out += new
            p += n
        else:
            out.append(us[p])
            p += 1
    return out


def text_version_t(text: str, unit: str, ops: list, recipe: dict | None = None) -> str:
    """The whitespace-normalized text with the recorded changes applied (see apply_version_ops);
    with no changes, the normalized original. `recipe` records where inserted material came from."""
    return " ".join(apply_version_ops(version_units(text, unit), ops))


def diff_changes(a: list[str], b: list[str]) -> list[tuple]:
    """Changes between two unit sequences by difflib (autojunk off), in the order of `a`: (delete,
    old), (insert, new), (replace, old, new); a deletion and an insertion of the same units are a
    (move, units), each deletion paired with at most one insertion. This is one conventional edit
    script, not necessarily the only minimal one."""
    import difflib
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "delete":
            out.append(("delete", " ".join(a[i1:i2])))
        elif tag == "insert":
            out.append(("insert", " ".join(b[j1:j2])))
        elif tag == "replace":
            out.append(("replace", " ".join(a[i1:i2]), " ".join(b[j1:j2])))
    paired: set[int] = set()            # indices into out of a delete or insert paired as a move
    for i, c in enumerate(out):
        if c[0] != "delete":
            continue
        j = next((j for j, d in enumerate(out) if d == ("insert", c[1]) and j not in paired), None)
        if j is not None:
            paired.update((i, j))
    res = []
    for i, c in enumerate(out):
        if i not in paired:
            res.append(c)
        elif c[0] == "delete":
            res.append(("move", c[1]))
    return res
