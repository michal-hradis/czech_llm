"""Verbatim spans of a document, with character offsets computed from the document text.

A unit is (start, end) in `doc["text"]`; the input text is exactly `text[start:end]`, so the
original OCR (line breaks, hyphenation, errors) is kept. Passages are contiguous and stay inside
one paragraph block where possible (locally coherent).
"""

from __future__ import annotations

import re

from czech_bench.text import split_sentences, window, words

Span = tuple[int, int]


# Czech first-name abbreviations before a surname ("Fr. Mikurda", "Jos. Krkoška") and the
# capitalized digraph initials; split_sentences already keeps one-letter initials and ABBREV.
NAME_ABBREVIATIONS = frozenset("""Ad Al Alf Alois Ant Aug Bed Boh Bohusl Bohum Ch Dra Ed Em Ferd Fr Frant Ign Jar
Jind Jiř Jos Kar Lad Leop Lud Mat Mil Mir Ot Ph Rud Stan Svat Th Vác Vend Vil Vl Vlad Vojt Zd Zdeň""".split())
_ROMAN = re.compile(r"(?:^|\s)[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][^\W\d_]*\s+[IVXLC]{2,}\.$")
_DAY_OR_MONTH = re.compile(r"(?:^|[\s(])(?:[1-9]|[12][0-9]|3[01])\.$")


def gate_sentences(text: str) -> list[str]:
    """Sentences for the sentence-count gates of teacher answers (#66): split_sentences, with
    the splits it makes in the middle of a sentence joined again: after a day or month number
    before another number ("3. 9. 2011"), after a Roman numeral that follows a capitalized word
    ("Karel IV. Lucemburský") and after a first-name abbreviation ("Fr. Mikurda"). A real
    sentence end after such a token ("Vládl Václav II. Jeho syn ...") is then not counted: the
    gates err towards accepting. Not used for the sentence numbering of prompts
    (sentence_spans), so prompts stay as they were."""
    out: list[str] = []
    for s in split_sentences(text):
        if out:
            prev, cur = out[-1].rstrip(), s.lstrip()
            last = re.search(r"([^\W\d_]+)\.$", prev)
            if (_DAY_OR_MONTH.search(prev) and cur[:1].isdigit()) or (_ROMAN.search(prev) and cur[:1].isupper()) \
                    or (last and last.group(1) in NAME_ABBREVIATIONS and cur[:1].isupper()):
                out[-1] = prev + " " + cur
                continue
        out.append(s)
    return out


def count_sentences(text: str) -> int:
    return len(gate_sentences(text))


def block_spans(text: str) -> list[Span]:
    """Paragraph blocks (separated by blank lines), without surrounding whitespace."""
    out, pos = [], 0
    for m in list(re.finditer(r"\n[ \t]*\n\s*", text)) + [None]:
        end = m.start() if m else len(text)
        a, b = _trim(text, pos, end)
        if b > a:
            out.append((a, b))
        if m:
            pos = m.end()
    return out


def line_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    end = len(text) if end is None else end
    out, pos = [], start
    while pos <= end:
        nl = text.find("\n", pos, end)
        e = end if nl < 0 else nl
        a, b = _trim(text, pos, e)
        if b > a:
            out.append((a, b))
        if nl < 0:
            break
        pos = nl + 1
    return out


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Sentences of each block in [start, end) (blocks are not joined)."""
    end = len(text) if end is None else end
    out = []
    for a, b in block_spans(text):
        if b <= start or a >= end:
            continue
        a, b = max(a, start), min(b, end)
        cursor = a
        for s in split_sentences(text[a:b]):
            s = s.strip()
            k = text.find(s, cursor, b)
            if k < 0:
                continue
            out.append((k, k + len(s)))
            cursor = k + len(s)
    return out


def _trim(text: str, a: int, b: int) -> Span:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def _window(text: str, spans: list[Span], n_words: tuple[int, int], u: float) -> Span | None:
    w = window([text[a:b] for a, b in spans], n_words, u, " ")
    if not w:
        return None
    return spans[w[0]][0], spans[w[1] - 1][1]


_SENT_END = re.compile(r"[.!?…:;\"“”»)]\s*$")


def _line_runs(text: str, lines: list[Span], n_words: tuple[int, int]) -> list[Span]:
    """Runs of consecutive lines with lo-hi words, the ones that start and end at a sentence
    boundary first (OCR lines usually break inside sentences)."""
    lo, hi = n_words
    counts = [len(words(text[a:b])) for a, b in lines]
    good, other = [], []
    for i in range(len(lines)):
        tot = 0
        for j in range(i, len(lines)):
            tot += counts[j]
            if tot > hi:
                break
            if tot >= lo:
                starts = i == 0 or bool(_SENT_END.search(text[lines[i - 1][0]:lines[i - 1][1]]))
                ends = bool(_SENT_END.search(text[lines[j][0]:lines[j][1]]))
                (good if starts and ends else other).append((lines[i][0], lines[j][1]))
                if starts and ends:
                    break
    return good or other


def passage(text: str, u: float, n_words: tuple[int, int]) -> Span | None:
    """Consecutive paragraph blocks with lo-hi words; if no such run exists (long blocks, OCR
    without blank lines), consecutive lines inside one block, preferably starting and ending at a
    sentence boundary."""
    blocks = block_spans(text)
    sp = _window(text, blocks, n_words, u)
    if sp:
        return sp
    runs, good = [], []
    for a, b in blocks:
        lines = line_spans(text, a, b)
        rs = _line_runs(text, lines, n_words)
        runs += rs
        good += [r for r in rs if _bounded(text, r, a)]
    pick = good or runs
    return pick[int(u * len(pick))] if pick else None


def _bounded(text: str, span: Span, block_start: int) -> bool:
    a, b = span
    before = text[block_start:a].rstrip()
    return (not before or bool(_SENT_END.search(before))) and bool(_SENT_END.search(text[a:b]))


def sentences_run(text: str, u: float, n_items: tuple[int, int], max_words: int = 60) -> list[Span] | None:
    """A run of n consecutive sentences inside one block (n in [lo, hi], each <= max_words)."""
    lo, hi = n_items
    runs = []
    for a, b in block_spans(text):
        ss = [s for s in sentence_spans(text, a, b)]
        good = [len(words(text[x:y])) <= max_words and len(words(text[x:y])) >= 3 for x, y in ss]
        for i in range(len(ss)):
            n = 0
            while i + n < len(ss) and good[i + n] and n < hi:
                n += 1
            if n >= lo:
                runs.append(ss[i:i + n])
    if not runs:
        return None
    return runs[int(u * len(runs))]


def document_start(text: str, n_words: tuple[int, int]) -> Span | None:
    lines = line_spans(text)
    w = window([text[a:b] for a, b in lines], n_words, 0.0, " ")
    if not w or w[0] != 0:
        return None
    return lines[0][0], lines[w[1] - 1][1]


def whole(text: str, n_words: tuple[int, int]) -> Span | None:
    n = len(words(text))
    a, b = _trim(text, 0, len(text))
    return (a, b) if n_words[0] <= n <= n_words[1] else None


# catalogue unit -> how a generic sampler takes it (others need a task-specific sampler)
GENERIC_UNITS = {"passage": "passage", "paragraph": "passage", "document_excerpt": "passage",
                 "multi_paragraph": "passage", "page": "passage", "document_start": "document_start",
                 "document": "whole"}


def take(unit: str, text: str, u: float, n_words: tuple[int, int]) -> Span | None:
    kind = GENERIC_UNITS.get(unit)
    if kind is None:
        raise NotImplementedError(f"unit {unit!r} needs a task-specific sampler")
    if kind == "passage":
        return passage(text, u, n_words)
    if kind == "document_start":
        return document_start(text, n_words)
    return whole(text, n_words)
