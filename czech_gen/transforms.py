"""Deterministic input transforms (`derived` fields of an instance).

A derived input field is `TRANSFORMS[name](span_text, **params)`; validation recomputes it, so
the input is reproducible from the source span. Randomized transforms take their seed in params.

* strip_diacritics   {share, seed}: all words, or a seeded share of them
* ocr_noise          {cer, seed}: synthetic OCR confusions (czech_bench.corrupt.ocr_noise)
* reflow             {width, seed, boundary_errors, hyphenate}: a narrow column of the paragraphs,
                     hyphenated at line ends unless hyphenate is false
* column             {width}: joined into one line, then one unhyphenated column (seg.split ocr_lines)
* remove_punctuation {scope}: commas_only | all_punctuation | punctuation_and_case
* mask_years         {}: four-digit years and full dates -> [rok] / [datum]
* join_lines         {keep_paragraphs}: every line break (and blank line, unless kept) -> one space
* replace_spans      {edits: [[start, end, replacement, label?], ...], recipe}: explicit
                     replacements (the optional label, e.g. an error type, is not applied);
                     `recipe` records how they were chosen (e.g. the spelling corruption, its
                     seed and lexicon) and is not used to recompute them
* mask_gaps          {gaps: [[start, end], ...], numbered}: gaps -> [DOPLŇ] / [DOPLŇ k]
* gap_markers        {units: [[start, end], ...], removed, joiner}: drop unit `removed`, number the
                     gaps [1] ... [n+1] around the remaining units (joined by `joiner`, default a
                     space; a blank line for paragraphs)
* page_furniture     {width, breaks, markers}: a printed column with running heads, page numbers,
                     catchwords and footnote markers (czech_gen.layout.furnish, #28)
* line_defects       {width, ops}: a printed column with repeated, left-out or swapped lines
                     (czech_gen.layout.line_defects, #28)
* ocr_variant        {width, edits}: one synthetic OCR hypothesis of a printed column
                     (czech_gen.layout.ocr_variant, #28)
* flatten_structure  {blocks, bullets, recipe}: labelled blocks (headings, list items,
                     paragraphs) joined into one line (czech_gen.layout, #28)
* text_version       {unit, ops, recipe}: whitespace-normalized text with recorded word or
                     sentence changes (czech_gen.layout.text_version_t, #28)
* recase             {mode}: lower | upper, letter by letter; a letter whose other case is not
                     one letter that folds back to it (ß, ſ, İ) stays (#57)
* join_spans         {spans: [[start, end], ...], seps: [...], collapse, recipe}: the given spans
                     of the source in order, joined by the separators (len(spans) - 1 of them);
                     text between the spans (e.g. removed headings) is left out; collapse: the
                     whitespace inside each span (wrapped lines) becomes single spaces (#34)
* wrap_spans         {spans: [[start, end, open, close], ...]}: each span wrapped in its marks
                     (inline tags, quotation marks of a marked part)
* prefix             {prefix}: the text with a prefix (a list bullet or item number shown with an
                     item, #34)
* asr_view           {subs, inserts, words, disfluencies, punctuation, recipe}: a view of a spoken
                     transcription with recorded ASR-like substitutions and disfluencies
                     (czech_gen.speech, corr.asr_cleanup, #28)
"""

from __future__ import annotations

import random
import re

from czech_bench import corrupt
from czech_bench.text import mask_years, strip_diacritics

from .layout import flatten_structure_t, line_defects_t, ocr_variant, page_furniture_t, text_version_t
from .speech import asr_view_t

_WORD = re.compile(r"\w+")


def strip_diacritics_t(text: str, share: float = 1.0, seed: int = 0) -> str:
    """Remove diacritics from all words (share 1) or a seeded share of the words that have any."""
    if share >= 1.0:
        return strip_diacritics(text)
    rng = random.Random(seed)
    return _WORD.sub(lambda m: strip_diacritics(m.group()) if rng.random() < share else m.group(), text)


def ocr_noise_t(text: str, cer: float, seed: int) -> str:
    return corrupt.ocr_noise(text, cer, random.Random(seed))


def reflow_t(text: str, width: int, seed: int, boundary_errors: int = 0, hyphenate: bool = True) -> str:
    pars = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if any("\n" in p for p in pars):
        raise ValueError("reflow needs single-line paragraphs")
    return corrupt.reflow(pars, width, random.Random(seed), boundary_errors, hyphenate)


def column_t(text: str, width: int) -> str:
    """The text joined into one line (join_lines) and laid out as one column of about `width`
    characters without hyphenation (seg.split input_layout ocr_lines, #28)."""
    return corrupt.reflow([join_lines_t(text)], width, random.Random(0), 0, hyphenate=False)


# punctuation removed per scope; hyphens inside words, apostrophes, digits' separators stay
# (only before whitespace or the end: "iDNES.cz", "3,5" and "1.5." inside a token stay)
_COMMA = re.compile(r"\s*,(?=\s|$)")
_BRACKETS = re.compile(r"[\"„“”«»()\[\]]")
_PUNCT = re.compile(r"\s*[,.!?;:…]+(?=\s|$)|\s+[–—-](?=\s)")


def remove_punctuation_t(text: str, scope: str) -> str:
    if scope == "commas_only":
        return _COMMA.sub("", text)
    out = _PUNCT.sub("", _BRACKETS.sub("", text))     # quotes first: „přijdu.“ -> přijdu
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    if scope == "punctuation_and_case":
        out = out.lower()
    elif scope != "all_punctuation":
        raise ValueError(f"unknown punctuation scope {scope!r}")
    return out


def mask_years_t(text: str) -> str:
    return mask_years(text)


def join_lines_t(text: str, keep_paragraphs: bool = False) -> str:
    if keep_paragraphs:
        pars = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        return "\n\n".join(re.sub(r"\s+", " ", p).strip() for p in pars)
    return re.sub(r"\s+", " ", text).strip()


def replace_spans_t(text: str, edits: list, recipe: dict | None = None) -> str:
    out, cur = [], 0
    for s, e, rep, *_label in sorted(edits, key=lambda x: x[0]):
        if s < cur or e > len(text) or s > e:
            raise ValueError(f"edit {s}-{e} overlaps or lies outside the text")
        out.append(text[cur:s])
        out.append(rep)
        cur = e
    out.append(text[cur:])
    return "".join(out)


def mask_gaps_t(text: str, gaps: list, numbered: bool = False) -> str:
    out, cur = [], 0
    for k, (s, e) in enumerate(sorted(gaps), 1):
        if s < cur or e > len(text) or s >= e:
            raise ValueError(f"gap {s}-{e} overlaps or lies outside the text")
        out.append(text[cur:s])
        out.append(f"[DOPLŇ {k}]" if numbered else "[DOPLŇ]")
        cur = e
    out.append(text[cur:])
    return "".join(out)


def gap_markers_t(text: str, units: list, removed: int, joiner: str = " ") -> str:
    kept = [text[s:e].strip() for k, (s, e) in enumerate(units) if k != removed]
    parts = []
    for k, u in enumerate(kept, 1):
        parts += [f"[{k}]", u]
    parts.append(f"[{len(kept) + 1}]")
    return joiner.join(parts)


TRANSFORMS = {"strip_diacritics": strip_diacritics_t, "ocr_noise": ocr_noise_t, "reflow": reflow_t, "column": column_t,
              "remove_punctuation": remove_punctuation_t, "mask_years": mask_years_t,
              "join_lines": join_lines_t, "replace_spans": replace_spans_t, "mask_gaps": mask_gaps_t,
              "gap_markers": gap_markers_t, "page_furniture": page_furniture_t, "line_defects": line_defects_t,
              "ocr_variant": ocr_variant, "flatten_structure": flatten_structure_t,
              "text_version": text_version_t}


def recase_char(c: str, upper: bool) -> str:
    """c in upper (or lower) case, if that is one character with the same lower case as c:
    the length and the case-folded text never change (ß, ſ and İ stay as they are)."""
    n = c.upper() if upper else c.lower()
    return n if len(n) == 1 and n.lower() == c.lower() else c


def recase_t(text: str, mode: str) -> str:
    if mode not in ("lower", "upper"):
        raise ValueError(f"unknown recase mode {mode!r}")
    return "".join(recase_char(c, mode == "upper") for c in text)


TRANSFORMS["recase"] = recase_t


def join_spans_t(text: str, spans: list, seps: list, collapse: bool = False, recipe: dict | None = None) -> str:
    if len(seps) != max(len(spans) - 1, 0):
        raise ValueError("join_spans needs one separator between every two spans")
    cur, parts = 0, []
    for k, (s, e) in enumerate(spans):
        if s < cur or e > len(text) or s >= e:
            raise ValueError(f"span {s}-{e} overlaps, is empty or lies outside the text")
        if k:
            parts.append(seps[k - 1])
        parts.append(" ".join(text[s:e].split()) if collapse else text[s:e])
        cur = e
    return "".join(parts)


def prefix_t(text: str, prefix: str) -> str:
    return prefix + text


def wrap_spans_t(text: str, spans: list) -> str:
    """Each span [start, end, open, close] (sorted, not overlapping) wrapped in its marks."""
    out, cur = [], 0
    for s, e, o, c in spans:
        if s < cur or e > len(text) or s >= e:
            raise ValueError(f"span {s}-{e} overlaps, is empty or lies outside the text")
        out += [text[cur:s], o, text[s:e], c]
        cur = e
    return "".join(out) + text[cur:]


TRANSFORMS["wrap_spans"] = wrap_spans_t
TRANSFORMS["join_spans"] = join_spans_t
TRANSFORMS["prefix"] = prefix_t
TRANSFORMS["asr_view"] = asr_view_t


def apply(name: str, text: str, params: dict | None = None) -> str:
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}")
    return TRANSFORMS[name](text, **(params or {}))
