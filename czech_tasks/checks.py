"""Format checks of an output in a given rendering (tasks/representations.yaml `checks`).

`check_output(target_type, rendering, output, ...)` returns a list of problems; an empty list
means that the output is well-formed for the rendering and grounded in the input. No reference
target is needed. The checks cover:

* structure: JSON shape, required keys and value types, line formats, numbering;
* grounding: verbatim spans and quotations (exact substrings, no whitespace normalization), ids
  from the candidates, offsets within bounds and matching the source;
* preservation: the source is reproduced exactly around markup or between segment boundaries;
  orderings are permutations (with multiplicities);
* label sets.

Malformed outputs give errors, never exceptions. A rendering without a checker is reported as
an error ("no format check implemented"), never as success. Semantic correctness (whether the
spans are the right ones) is the job of the #4 metrics, not of these checks.

Context arguments:
    source     the single source text (when the input has one)
    sources    {id: text} of all input texts (passages, candidates, documents, items)
    items      {id: text} of the labelled items/candidates (for id-based renderings)
    label_set  allowed labels; grades: allowed grades (ranking.graded_lines)
    allow_nested  nested markup allowed (spans.inline_tags)
"""

from __future__ import annotations

import json
import re
from typing import Callable

from .render import EMPTY, NO_ANSWER, UNCHANGED

EMPTY_LIST = {EMPTY}
EMPTY_FEM = {"Žádná"}
EMPTY_MASC = {"Žádný"}
_PREAMBLE = ("zde je", "jistě", "samozřejmě", "rád ", "ráda ", "here is", "sure", "certainly")


class Ctx:
    def __init__(self, source=None, sources=None, items=None, label_set=None, grades=None,
                 allow_nested=False, left=None, right=None):
        self.source = source
        self.sources = {str(k): v for k, v in (sources or {}).items()}
        self.items = {str(k): v for k, v in (items or {}).items()} if items is not None else None
        self.label_set = list(label_set) if label_set else None
        self.grades = grades
        self.allow_nested = allow_nested
        self.left = {str(k): v for k, v in (left or {}).items()} if left is not None else None
        self.right = {str(k): v for k, v in (right or {}).items()} if right is not None else None

    def verbatim(self, s: str, sid=None) -> bool:
        """s occurs exactly in the source (or in the source with id sid)."""
        if not isinstance(s, str) or not s:
            return False
        if sid is not None and self.sources:
            return str(sid) in self.sources and s in self.sources[str(sid)]
        if self.source is not None:
            return s in self.source
        if self.sources:
            return any(s in v for v in self.sources.values())
        return True     # nothing to check against

    def label_ok(self, lab) -> bool:
        return isinstance(lab, str) and (self.label_set is None or lab in self.label_set)


_BAD = object()     # JSON parse failure (distinct from a parsed null)


def _json(out: str, errs: list[str]):
    try:
        return json.loads(out)
    except (json.JSONDecodeError, ValueError) as e:
        errs.append(f"invalid JSON: {e}")
        return _BAD


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _lines(out: str) -> list[str]:
    return out.split("\n")


# ---------------------------------------------------------------------------- markup helpers

_TAG_RE = re.compile(r"<(/?)([^\s<>/=\"]+)((?:\s+[^<>]*?)?)\s*(/?)>")


def parse_markup(text: str, allowed: set[str] | None = None, allow_attrs: bool = False,
                 allow_nested: bool = False) -> tuple[str | None, list[tuple[str, int, int, dict]], list[str]]:
    """Strip XML-like tags. Returns (plain text, [(tag, start, end, attrs)], errors)."""
    errs: list[str] = []
    plain: list[str] = []
    stack: list[tuple[str, int, dict]] = []
    spans = []
    pos = cur = 0
    for m in _TAG_RE.finditer(text):
        plain.append(text[cur:m.start()])
        pos += m.start() - cur
        cur = m.end()
        closing, name, attrs, selfclose = m.group(1), m.group(2), m.group(3), m.group(4)
        if allowed is not None and name not in allowed:
            errs.append(f"unexpected tag <{name}>")
        if attrs.strip() and not allow_attrs:
            errs.append(f"unexpected attributes in <{name}>")
        if selfclose:
            spans.append((name, pos, pos, {}))
            continue
        if closing:
            if not stack or stack[-1][0] != name:
                errs.append(f"unbalanced </{name}>")
                continue
            n, start, a = stack.pop()
            spans.append((n, start, pos, a))
        else:
            if stack and not allow_nested:
                errs.append(f"nested <{name}> inside <{stack[-1][0]}>")
            stack.append((name, pos, dict(re.findall(r'(\w+)="([^"]*)"', attrs))))
    plain.append(text[cur:])
    for n, _, _ in stack:
        errs.append(f"unclosed <{n}>")
    return "".join(plain), spans, errs


def strip_tags(text: str) -> str:
    """Remove XML-like markup; <opr puv="x">y</opr> is reverted to x."""
    text = re.sub(r'<opr puv="([^"]*)">.*?</opr>', r"\1", text, flags=re.S)
    return _TAG_RE.sub("", text)


def tags_balanced(text: str) -> bool:
    return not parse_markup(text, allow_attrs=True, allow_nested=True)[2]


def _no_preamble(out: str, errs: list[str]):
    if out.strip().lower().startswith(_PREAMBLE):
        errs.append("conversational preamble")


# ---------------------------------------------------------------------------- per type

def _c_text(r, out, c, errs):
    if r == "plain":
        if not out.strip():
            errs.append("empty output")
        _no_preamble(out, errs)
    elif r == "json_wrapper":
        d = _json(out, errs)
        if d is not _BAD and not (isinstance(d, dict) and set(d) == {"text"} and isinstance(d["text"], str)):
            errs.append('expected {"text": "..."}')


def _c_text_list(r, out, c, errs):
    if r == "json_array":
        d = _json(out, errs)
        if d is _BAD:
            return
        if not isinstance(d, list) or not all(isinstance(x, str) and x.strip() for x in d):
            errs.append("expected a JSON array of non-empty strings")
            return
        items = d
    elif out.strip() in EMPTY_LIST:
        return
    elif r == "bullets":
        items = []
        for line in _lines(out):
            if not line.startswith("- ") or not line[2:].strip():
                errs.append(f"line {line!r} is not a '- ' bullet")
            items.append(line[2:].strip())
    elif r == "numbered":
        items = []
        for n, line in enumerate(_lines(out), 1):
            m = re.match(r"^(\d+)\. (\S.*)$", line)
            if not m or int(m.group(1)) != n:
                errs.append(f"line {line!r} is not item {n}.")
            else:
                items.append(m.group(2))
    elif r == "comma_separated":
        if "\n" in out.strip():
            errs.append("expected one line")
        items = [x.strip() for x in out.split(",")]
        if any(not x for x in items):
            errs.append("empty item")
    else:
        return _unknown("text_list", r, errs)
    folded = [x.casefold() for x in items]
    if len(set(folded)) != len(folded):
        errs.append("duplicate items")


def _c_text_edit(r, out, c, errs):
    src = c.source
    if r in ("corrected_text", "unchanged_marker"):
        if not out.strip():
            errs.append("empty output")
        elif r == "corrected_text" and src and not 0.5 <= len(out) / max(1, len(src)) <= 2.0:
            errs.append("length differs too much from the source")
        _no_preamble(out, errs)
    elif r == "edit_list":
        if out.strip() in EMPTY_LIST:
            return
        for line in _lines(out):
            if line.count(" → ") != 1:
                errs.append(f"line {line!r} is not 'původní → opravené'")
            elif not c.verbatim(line.split(" → ")[0]):
                errs.append(f"{line.split(' → ')[0]!r} is not in the source")
    elif r == "edit_json":
        d = _json(out, errs)
        if d is _BAD:
            return
        if not isinstance(d, list):
            errs.append("expected a JSON array")
            return
        last_end = -1
        for e in d:
            if not isinstance(e, dict) or not isinstance(e.get("puvodni"), str) or \
                    not isinstance(e.get("oprava"), str) or not _is_int(e.get("start")):
                errs.append(f"edit {e!r} needs string 'puvodni', 'oprava' and integer 'start'")
                continue
            st, orig = e["start"], e["puvodni"]
            if src is not None:
                if not 0 <= st <= len(src) or src[st:st + len(orig)] != orig:
                    errs.append(f"edit {orig!r} does not match the source at {st}")
                if st < last_end:
                    errs.append("edits overlap or are not sorted")
            last_end = st + len(orig)
    elif r == "inline_corrections":
        plain_parts, cur = [], 0
        for m in re.finditer(r'<opr puv="([^"]*)">(.*?)</opr>', out, flags=re.S):
            plain_parts.append(out[cur:m.start()])
            plain_parts.append(m.group(1))
            cur = m.end()
        plain_parts.append(out[cur:])
        reverted = "".join(plain_parts)
        if _TAG_RE.search(reverted):
            errs.append("malformed or unexpected markup")
        elif src is not None and reverted != src:
            errs.append("reverting the corrections does not give the source exactly")
    elif r == "flagged_spans":
        plain, spans, e = parse_markup(out, allowed={"chyba"})
        errs.extend(e)
        if not e and src is not None and plain != src:
            errs.append("text outside the marks was changed")
    else:
        _unknown("text_edit", r, errs)


def _c_spans(r, out, c, errs):
    if r in ("span_list", "grouped"):
        if out.strip() in EMPTY_LIST:
            return
        labelled = c.label_set is not None and len(c.label_set) > 1
        seen_labels = set()
        for line in _lines(out):
            if r == "grouped" or labelled:
                if ": " not in line:
                    if r == "span_list" and c.verbatim(line):
                        errs.append(f"line {line!r} has no label")
                    else:
                        errs.append(f"line {line!r} is not 'label: text'")
                    continue
                lab, val = line.split(": ", 1)
                if not c.label_ok(lab):
                    if r == "span_list" and c.verbatim(line):
                        continue
                    errs.append(f"label {lab!r} not in label set")
                if r == "grouped":
                    if lab in seen_labels:
                        errs.append(f"label {lab!r} repeated")
                    seen_labels.add(lab)
                vals = val.split("; ") if r == "grouped" else [val]
            else:
                vals = [line]
            for v in vals:
                if not c.verbatim(v):
                    errs.append(f"{v!r} is not verbatim in the source")
    elif r in ("json_records", "json_offsets"):
        d = _json(out, errs)
        if d is _BAD:
            return
        if not isinstance(d, list):
            errs.append("expected a JSON array")
            return
        for rec in d:
            if not isinstance(rec, dict) or not isinstance(rec.get("text"), str):
                errs.append(f"record {rec!r} needs a string 'text'")
                continue
            sid = rec.get("zdroj")
            if sid is not None and c.sources and str(sid) not in c.sources:
                errs.append(f"unknown source id {sid!r}")
                continue
            if not c.verbatim(rec["text"], sid):
                errs.append(f"{rec['text']!r} is not verbatim in the source")
            if "typ" in rec and rec["typ"] is not None and not c.label_ok(rec["typ"]):
                errs.append(f"type {rec['typ']!r} not in label set")
            if r == "json_offsets":
                st, en = rec.get("start"), rec.get("end")
                text = c.sources.get(str(sid)) if sid is not None else c.source
                if not (_is_int(st) and _is_int(en)):
                    errs.append(f"offsets of {rec['text']!r} must be integers")
                elif text is not None and not (0 <= st < en <= len(text) and text[st:en] == rec["text"]):
                    errs.append(f"offsets of {rec['text']!r} do not match the source")
    elif r == "inline_tags":
        allowed = set(c.label_set) if c.label_set else None
        plain, spans, e = parse_markup(out, allowed=allowed, allow_nested=c.allow_nested)
        errs.extend(e)
        if not e and c.source is not None and plain != c.source:
            errs.append("removing the tags does not give the source text exactly")
        if not e and any(s == en for _, s, en, _ in spans):
            errs.append("empty tagged span")
    elif r == "marked_source":
        depth, plain, k, spans_empty = 0, [], 0, False
        while k < len(out):
            if out.startswith("[[", k):
                if depth:
                    errs.append("nested [[ ]]")
                depth += 1
                k += 2
                spans_empty = out.startswith("]]", k)
            elif out.startswith("]]", k):
                if not depth:
                    errs.append("unmatched ]]")
                depth = max(0, depth - 1)
                k += 2
            else:
                plain.append(out[k])
                k += 1
        if depth:
            errs.append("unmatched [[")
        if spans_empty:
            errs.append("empty marked span")
        if c.source is not None and "".join(plain) != c.source:
            errs.append("removing the marks does not give the source text exactly")
    else:
        _unknown("spans", r, errs)


def _parse_md_table(out: str, errs: list[str]) -> list[list[str]] | None:
    rows = _lines(out.strip())
    if len(rows) < 2 or not all(r.startswith("|") and r.endswith("|") for r in rows):
        errs.append("not a Markdown table")
        return None
    cells = [[x.strip() for x in r[1:-1].split("|")] for r in rows]
    if not all(re.fullmatch(r":?-{3,}:?", x) for x in cells[1]):
        errs.append("missing header separator row")
        return None
    if any(len(r) != len(cells[0]) for r in cells):
        errs.append("rows have different numbers of cells")
        return None
    return [cells[0]] + cells[2:]


def _forms_in_order(forms: list[str], c: Ctx, errs: list[str]):
    if c.source is None:
        return
    cur = 0
    for f in forms:
        pos = c.source.find(f, cur)
        if pos < 0:
            errs.append(f"word {f!r} is not in the source (in order)")
            return
        cur = pos + len(f)


def _c_token_annotation(r, out, c, errs):
    if r == "word_slash":
        forms = []
        for tok in out.split():
            if "/" not in tok or tok.startswith("/") or tok.endswith("/"):
                errs.append(f"token {tok!r} is not 'slovo/hodnota'")
            else:
                forms.append(tok.rsplit("/", 1)[0])
        _forms_in_order(forms, c, errs)
    elif r == "lemmatized_text":
        if not out.strip():
            errs.append("empty output")
        elif c.source is not None and len(out.split()) != len(c.source.split()):
            errs.append("the number of words differs from the source")
    elif r == "table":
        t = _parse_md_table(out, errs)
        if t:
            _forms_in_order([row[0] for row in t[1:]], c, errs)
    elif r == "tsv":
        rows = [line.split("\t") for line in _lines(out.strip())]
        if any(len(x) < 2 or len(x) != len(rows[0]) for x in rows):
            errs.append("TSV rows need the same number (>= 2) of columns")
        else:
            _forms_in_order([x[0] for x in rows], c, errs)
    elif r == "json_tokens":
        d = _json(out, errs)
        if d is _BAD:
            return
        if not isinstance(d, list) or not all(isinstance(x, dict) and isinstance(x.get("slovo"), str) for x in d):
            errs.append('expected a JSON array of objects with "slovo"')
            return
        _forms_in_order([x["slovo"] for x in d], c, errs)
    elif r == "selected_answer":
        if not out.strip():
            errs.append("empty output")
        _no_preamble(out, errs)
    else:
        _unknown("token_annotation", r, errs)


def _labels_from(v, c: Ctx, errs: list[str]):
    vals = v if isinstance(v, list) else [v]
    if not vals:
        errs.append("empty label list")
    for x in vals:
        if not c.label_ok(x):
            errs.append(f"label {x!r} not in label set")


def _c_labels(r, out, c, errs):
    o = out.strip()
    if r == "label_only":
        if "\n" in o:
            errs.append("expected a single label")
        _labels_from(o, c, errs)
    elif r == "label_list":
        labs = [x.strip() for x in o.split(",")]
        _labels_from(labs, c, errs)
        if len(set(labs)) != len(labs):
            errs.append("duplicate labels")
    elif r == "label_with_reason":
        parts = o.split("\n")
        _labels_from([x.strip() for x in parts[0].split(",")], c, errs)
        if len(parts) < 2 or not parts[1].strip():
            errs.append("missing justification on the second line")
    elif r == "per_item_lines":
        seen = []
        for line in _lines(o):
            if ": " not in line:
                errs.append(f"line {line!r} is not 'id: label'")
                continue
            k, v = line.split(": ", 1)
            seen.append(k.strip())
            _labels_from([x.strip() for x in v.split(",")], c, errs)
        if c.items is not None and sorted(seen) != sorted(c.items):
            errs.append("every item must be labelled exactly once")
    elif r == "json":
        d = _json(o, errs)
        if d is _BAD:
            return
        if not isinstance(d, dict):
            errs.append("expected a JSON object")
            return
        if c.items is not None:
            if sorted(map(str, d)) != sorted(c.items):
                errs.append("keys must be exactly the item ids")
            for v in d.values():
                _labels_from(v, c, errs)
        else:
            if set(d) != {"kategorie"}:
                errs.append('expected {"kategorie": ...}')
            else:
                _labels_from(d["kategorie"], c, errs)
    else:
        _unknown("labels", r, errs)


def _ids_check(got: list[str], c: Ctx, errs: list[str], permutation: bool):
    if c.items is not None:
        for g in got:
            if g not in c.items:
                errs.append(f"unknown id {g!r}")
    if len(set(got)) != len(got):
        errs.append("duplicate ids")
    if permutation and c.items is not None and sorted(got) != sorted(c.items):
        errs.append("not a permutation of the input ids")


def _id_list(o: str) -> list[str]:
    return [x.strip() for x in o.split(",")] if o else []


def _json_ids(o: str, errs: list[str]) -> list[str] | None:
    d = _json(o, errs)
    if d is _BAD:
        return None
    if not isinstance(d, list) or not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in d):
        errs.append("expected a JSON array of ids")
        return None
    return [str(x) for x in d]


def _segment_items(out: str, items: list[str], sep_re: str) -> bool:
    """Can `out` be split into exactly the given items (any order, each once) separated by sep?"""
    from collections import Counter
    need = Counter(items)

    def rec(pos: int) -> bool:
        if pos == len(out) and not +need:
            return True
        for it in list(need):
            if need[it] and out.startswith(it, pos):
                end = pos + len(it)
                m = re.compile(sep_re).match(out, end)
                nxt = m.end() if m and m.end() > end else end
                if end != len(out) and nxt == end:
                    continue
                need[it] -= 1
                if rec(nxt if end != len(out) else end):
                    return True
                need[it] += 1
        return False
    return rec(0)


def _c_ordering(r, out, c, errs):
    o = out.strip()
    if r == "id_sequence":
        _ids_check(_id_list(o), c, errs, True)
    elif r == "json_ids":
        got = _json_ids(o, errs)
        if got is not None:
            _ids_check(got, c, errs, True)
    elif c.items is None:
        errs.append("checking this rendering needs the items")
    elif r == "reordered_text":
        if not _segment_items(o, list(c.items.values()), r"\s+"):
            errs.append("output is not the items, each exactly once, in some order")
    elif r in ("renumbered_items", "tagged_items"):
        texts, ids = [], []
        for n, line in enumerate(_lines(o), 1):
            if r == "renumbered_items":
                m = re.match(r"^(\d+)\. (.*)$", line)
                if not m or int(m.group(1)) != n:
                    errs.append(f"line {line!r} is not item {n}.")
                    continue
                texts.append(m.group(2))
            else:
                m = re.match(r"^\[([^\]]+)\] (.*)$", line)
                if not m:
                    errs.append(f"line {line!r} is not '[id] text'")
                    continue
                ids.append(m.group(1))
                if c.items.get(m.group(1)) != m.group(2):
                    errs.append(f"item {m.group(1)!r} was changed or does not exist")
        if r == "renumbered_items" and sorted(texts) != sorted(c.items.values()):
            errs.append("lines are not the items, each exactly once")
        if r == "tagged_items":
            _ids_check(ids, c, errs, True)
    else:
        _unknown("ordering", r, errs)


def _c_ranking(r, out, c, errs):
    o = out.strip()
    if r == "id_list":
        if o not in EMPTY_FEM:
            _ids_check(_id_list(o), c, errs, False)
    elif r == "json_ids":
        got = _json_ids(o, errs)
        if got is not None:
            _ids_check(got, c, errs, False)
    elif r == "graded_lines":
        ids = []
        for line in _lines(o):
            m = re.match(r"^(\S+): (-?\d+)$", line)
            if not m:
                errs.append(f"line {line!r} is not 'id: grade'")
                continue
            ids.append(m.group(1))
            if int(m.group(2)) not in (c.grades or (0, 1, 2)):
                errs.append(f"grade {m.group(2)} not allowed")
        _ids_check(ids, c, errs, True)
    elif r == "reordered_passages":
        if o in EMPTY_FEM:
            return
        if c.items is None:
            errs.append("checking this rendering needs the candidates")
            return
        blocks = o.split("\n\n")
        texts = set(c.items.values())
        for b in blocks:
            if b not in texts:
                errs.append(f"passage {b[:40]!r} is not one of the candidates (verbatim)")
        if len(set(blocks)) != len(blocks):
            errs.append("duplicate passages")
    else:
        _unknown("ranking", r, errs)


def _segments_reproduce(segs: list[str], src: str, errs: list[str]):
    cur = 0
    for k, seg in enumerate(segs):
        while cur < len(src) and src[cur].isspace():
            cur += 1
        if not seg:
            errs.append("empty segment")
            return
        if src[cur:cur + len(seg)] != seg:
            errs.append(f"segment {k + 1} does not reproduce the source exactly")
            return
        if k and cur and src[cur - 1].isalnum() and src[cur].isalnum():
            errs.append(f"segment {k + 1} starts inside a word")
            return
        cur += len(seg)
    if src[cur:].strip():
        errs.append("the segments do not cover the whole source")


def _c_segmentation(r, out, c, errs):
    src = c.source
    o = out.strip("\n")
    if r == "separator_tag":
        plain, spans, e = parse_markup(o, allowed={"předěl"})
        errs.extend(e)
        if not e and src is not None:
            if plain != src:
                errs.append("removing the separators does not give the source text exactly")
            for _, p, _, _ in spans:
                if 0 < p < len(src) and src[p - 1].isalnum() and src[p].isalnum():
                    errs.append("separator inside a word")
        return
    if r == "json_segments":
        d = _json(o, errs)
        if d is _BAD:
            return
        if not isinstance(d, list) or not all(isinstance(x, dict) and isinstance(x.get("text"), str) for x in d):
            errs.append('expected a JSON array of objects with "text"')
            return
        segs = [x["text"] for x in d]
    elif r == "line_per_segment":
        segs = _lines(o)
    elif r == "blank_line_separated":
        segs = o.split("\n\n")
    elif r == "numbered_segments":
        segs = []
        for n, line in enumerate(_lines(o), 1):
            m = re.match(r"^(\d+)\. (.*)$", line)
            if not m or int(m.group(1)) != n:
                errs.append(f"line {line[:40]!r} is not segment {n}.")
                return
            segs.append(m.group(2))
    elif r == "titled_segments":
        segs = []
        for block in o.split("\n\n"):
            head, _, body = block.partition("\n")
            if not head.startswith("## ") or not head[3:].strip() or not body:
                errs.append(f"block {block[:40]!r} is not '## nadpis' + text")
                return
            segs.append(body)
    elif r == "first_words":
        if src is None:
            return
        cur = 0
        for line in _lines(o):
            pos = src.find(line, cur)
            if not line or pos < 0:
                errs.append(f"{line[:40]!r} is not a part of the source (in order)")
                return
            cur = pos + len(line)
        return
    else:
        return _unknown("segmentation", r, errs)
    if src is not None:
        _segments_reproduce(segs, src, errs)


def _c_item_selection(r, out, c, errs):
    o = out.strip()
    if r == "ids":
        if o not in EMPTY_MASC:
            _ids_check(_id_list(o), c, errs, False)
    elif r == "json_ids":
        got = _json_ids(o, errs)
        if got is not None:
            _ids_check(got, c, errs, False)
    elif r == "quoted_items":
        if o in EMPTY_MASC:
            return
        if c.items is None:
            errs.append("checking this rendering needs the items")
            return
        lines = _lines(o)
        for line in lines:
            if line not in c.items.values():
                errs.append(f"{line[:40]!r} is not one of the items (verbatim)")
        if len(set(lines)) != len(lines):
            errs.append("duplicate items")
    elif r == "marked_items":
        if c.items is None:
            errs.append("checking this rendering needs the items")
            return
        texts = [line[1:] if line.startswith("*") else line for line in _lines(o)]
        if texts != list(c.items.values()):
            errs.append("output must list all items unchanged, in input order")
    else:
        _unknown("item_selection", r, errs)


def _c_records(r, out, c, errs, fields=None):
    o = out.strip()
    if r in ("json", "json_object"):
        d = _json(o, errs)
        if d is _BAD:
            return
        recs = d if r == "json" else [d]
        if r == "json" and not isinstance(d, list):
            errs.append("expected a JSON array of objects")
            return
        for rec in recs:
            if not isinstance(rec, dict):
                errs.append("expected JSON objects")
                return
            if fields:
                extra = set(rec) - set(fields)
                missing = set(fields) - set(rec)
                if extra:
                    errs.append(f"unexpected keys {sorted(extra)}")
                if missing:
                    errs.append(f"missing keys {sorted(missing)}")
                for k, spec in fields.items():
                    v = rec.get(k)
                    if isinstance(spec, dict) and spec.get("verbatim") and v is not None:
                        if not isinstance(v, str) or not c.verbatim(v, spec.get("in")):
                            errs.append(f"{k}={v!r} is not verbatim in the source")
                    if isinstance(spec, dict) and spec.get("enum") and v is not None and v not in spec["enum"]:
                        errs.append(f"{k}={v!r} not in {spec['enum']}")
    elif r == "markdown_table":
        if o in EMPTY_LIST:
            return
        _parse_md_table(o, errs)
    elif r in ("lines", "prose"):
        if not o:
            errs.append("empty output")
        _no_preamble(o, errs)
    else:
        _unknown("records", r, errs)


def _quote_lines(lines: list[str], c: Ctx, errs: list[str], with_ids: bool = True):
    for line in lines:
        m = re.match(r"^(?:\[([^\]]+)\] )?„(.+)“$", line)
        if not m:
            errs.append(f"line {line[:40]!r} is not a quotation „…“")
            continue
        sid = m.group(1) if with_ids else None
        if sid is not None and c.sources and sid not in c.sources:
            errs.append(f"unknown source id {sid!r}")
        elif not c.verbatim(m.group(2), sid):
            errs.append(f"quotation {m.group(2)[:40]!r} is not verbatim in the source")


def _c_grounded_answer(r, out, c, errs):
    o = out.strip()
    if r == "answer_only":
        if not o:
            errs.append("empty output")
        _no_preamble(o, errs)
    elif r == "answer_with_quote":
        if o == NO_ANSWER:
            return
        lines = _lines(o)
        if not lines[0].strip():
            errs.append("missing answer")
        if len(lines) < 2:
            errs.append("missing quotation")
        _quote_lines(lines[1:], c, errs, with_ids=False)
    elif r == "evidence_only":
        if o in EMPTY_MASC:
            return
        for line in _lines(o):
            if not c.verbatim(line):
                errs.append(f"{line[:40]!r} is not verbatim in the source")
    elif r == "json":
        d = _json(o, errs)
        if d is _BAD:
            return
        if not isinstance(d, dict) or set(d) != {"odpoved", "dukaz"}:
            errs.append('expected {"odpoved": ..., "dukaz": [...]}')
            return
        if d["odpoved"] is not None and not isinstance(d["odpoved"], str):
            errs.append("odpoved must be a string or null")
        if not isinstance(d["dukaz"], list) or not all(isinstance(x, str) for x in d["dukaz"]):
            errs.append("dukaz must be an array of strings")
            return
        if (d["odpoved"] is None) != (not d["dukaz"]):
            errs.append("an answer needs evidence, no answer needs an empty list")
        for q in d["dukaz"]:
            if not c.verbatim(q):
                errs.append(f"evidence {q[:40]!r} is not verbatim in the source")
    else:
        _unknown("grounded_answer", r, errs)


def _c_verdict(r, out, c, errs):
    o = out.strip()
    if r == "verdict_only":
        _labels_from(o, c, errs)
    elif r == "verdict_with_evidence":
        lines = _lines(o)
        _labels_from(lines[0], c, errs)
        _quote_lines(lines[1:], c, errs)
    elif r == "evidence_sources":
        if o not in EMPTY_MASC:
            _ids_check(_id_list(o), c, errs, False)
    elif r == "json":
        d = _json(o, errs)
        if d is _BAD:
            return
        if not isinstance(d, dict) or set(d) != {"vyrok", "dukazy"} or not isinstance(d["dukazy"], list):
            errs.append('expected {"vyrok": ..., "dukazy": [...]}')
            return
        _labels_from(d["vyrok"], c, errs)
        for e in d["dukazy"]:
            if not isinstance(e, dict) or not isinstance(e.get("text"), str):
                errs.append("evidence entries need a string 'text'")
                continue
            sid = e.get("zdroj")
            if sid is not None and c.sources and str(sid) not in c.sources:
                errs.append(f"unknown source id {sid!r}")
            elif not c.verbatim(e["text"], sid):
                errs.append(f"evidence {e['text'][:40]!r} is not verbatim in the source")
    else:
        _unknown("verdict", r, errs)


def _c_alignment(r, out, c, errs):
    o = out.strip()

    def side_ok(v, side):
        return v is None or side is None or str(v) in side
    if r == "pair_lines":
        if o in EMPTY_LIST:
            return
        for line in _lines(o):
            m = re.match(r"^(\S+) = (\S+)$", line)
            if not m:
                errs.append(f"line {line!r} is not 'id = id'")
                continue
            a, b = (None if x == "-" else x for x in m.groups())
            if a is None and b is None:
                errs.append("a pair needs at least one side")
            if not side_ok(a, c.left) or not side_ok(b, c.right):
                errs.append(f"unknown id in {line!r}")
    elif r == "json_pairs":
        d = _json(o, errs)
        if d is _BAD:
            return
        if not isinstance(d, list) or not all(isinstance(p, list) and len(p) == 2 for p in d):
            errs.append("expected a JSON array of pairs")
            return
        for a, b in d:
            if not side_ok(a, c.left) or not side_ok(b, c.right):
                errs.append(f"unknown id in pair {[a, b]}")
    elif r == "side_by_side":
        _parse_md_table(o, errs)
    else:
        _unknown("alignment", r, errs)


def _unknown(t, r, errs):
    errs.append(f"no format check implemented for {t}.{r}")


CHECKERS: dict[str, Callable] = {
    "text": _c_text, "text_list": _c_text_list, "text_edit": _c_text_edit, "spans": _c_spans,
    "token_annotation": _c_token_annotation, "labels": _c_labels, "ordering": _c_ordering,
    "ranking": _c_ranking, "segmentation": _c_segmentation, "item_selection": _c_item_selection,
    "records": _c_records, "grounded_answer": _c_grounded_answer, "verdict": _c_verdict,
    "alignment": _c_alignment,
}


def check_output(target_type: str, rendering: str, output, *, source: str | None = None,
                 sources: dict | None = None, items: dict | None = None,
                 label_set: list[str] | None = None, fields: dict | None = None,
                 grades=None, allow_nested: bool = False, left: dict | None = None,
                 right: dict | None = None, target_text: str | None = None) -> list[str]:
    if not isinstance(output, str):
        return [f"output must be a string, got {type(output).__name__}"]
    if target_type not in CHECKERS:
        return [f"no format check implemented for target type {target_type!r}"]
    ctx = Ctx(source, sources, items, label_set, grades, allow_nested, left, right)
    errs: list[str] = []
    try:
        if target_type == "records":
            _c_records(rendering, output, ctx, errs, fields=fields)
        else:
            CHECKERS[target_type](rendering, output, ctx, errs)
    except Exception as e:     # last resort: a malformed output must never crash validation
        errs.append(f"malformed output ({type(e).__name__}: {e})")
    return errs


# ---------------------------------------------------------------------------- catalogue examples

def example_context(task: dict, example: dict) -> dict:
    """check_output keyword arguments for a catalogue example."""
    from .catalogue import _primary_source
    from .render import _input_items
    tgt = example.get("target") or {}
    ct = task.get("canonical_target") or {}
    label_set = tgt.get("label_set") or ct.get("label_set")
    if not isinstance(label_set, list):
        label_set = None
    inp = example.get("input")
    sources: dict[str, str] = {}
    left = right = None
    if isinstance(inp, dict):
        for k, v in inp.items():
            if isinstance(v, str):
                sources[k] = v
            elif isinstance(v, dict) and all(isinstance(x, str) for x in v.values()):
                sources.update({str(kk): vv for kk, vv in v.items()})
            elif isinstance(v, list):
                sources.update({f"{k}.{i}": x for i, x in enumerate(v) if isinstance(x, str)})
        if isinstance(inp.get("left"), dict) and isinstance(inp.get("right"), dict):
            left, right = inp["left"], inp["right"]
    elif isinstance(inp, str):
        sources["text"] = inp
    source = _primary_source(example)
    items = _input_items(inp)
    return dict(source=source, sources=sources or None, items=items, label_set=label_set,
                fields=tgt.get("fields"), allow_nested=bool(tgt.get("allow_nested")), left=left, right=right)


def check_example_output(task: dict, example: dict, output: str | None = None,
                         rendering: str | None = None) -> list[str]:
    """Run check_output on a catalogue example's output (or on another output of the same input)."""
    ctx = example_context(task, example)
    rendering = rendering or example["representation"]
    out = str(example["output"]) if output is None else output
    return check_output(task["canonical_target"]["type"], rendering, out, **ctx)
