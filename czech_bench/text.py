"""Text utilities shared by case builders and metrics: sentences, passages, tokens, masking."""

from __future__ import annotations

import re
import unicodedata

# Abbreviations after which a period does not end a sentence (lower-cased, without the period).
ABBREV = set("""
a.s atd tj tzv tzn např resp popř příp srv viz str čís č s r roč sv ul nám tel kč mil mld tis
mj aj apod zvl zejm prof doc ing mudr judr phdr rndr mgr bc dr p pí sl mr st sr ml kpt gen plk
pplk mjr por npor arch ev odd obr tab kap cca max min hod
""".split())

_SENT_END = re.compile(r"([.!?…]+[\"“”»«'’)\]]*)(\s+)(?=[\"„“«»(\[]?[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9])")
WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*")
TOKEN_RE = re.compile(r"\S+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def strip_diacritics(s: str) -> str:
    d = unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", "".join(c for c in d if not unicodedata.combining(c)))


def words(s: str) -> list[str]:
    return WORD_RE.findall(s)


def tokens(s: str) -> list[str]:
    """Whitespace tokens (punctuation stays attached), the unit of WER and edit scoring."""
    return TOKEN_RE.findall(s)


def split_sentences(text: str) -> list[str]:
    """Rule-based Czech sentence splitter for one paragraph (no line breaks inside sentences
    are assumed; they are kept as found). Returns the sentences with their original text."""
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        before = text[start:m.start()]
        last = re.search(r"(\w+)$", before)
        if m.group(1) == ".":
            if last and (last.group(1).lower() in ABBREV or len(last.group(1)) == 1):
                continue                                     # abbreviation or initial
            if last and last.group(1).isdigit() and text[m.end():m.end() + 1].islower():
                continue                                     # ordinal: "28. října"
        end = m.start() + len(m.group(1))
        out.append(text[start:end])
        start = m.end()
    tail = text[start:]
    if tail.strip():
        out.append(tail)
    return [s for s in out if s.strip()]


def paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n\s*\n", text) if p.strip()]


def letter_ratio(s: str) -> float:
    vis = [c for c in s if not c.isspace()]
    return sum(c.isalpha() for c in vis) / max(1, len(vis))


def looks_clean(s: str, min_letters: float = 0.75) -> bool:
    """A passage without markup remnants, tables or lists dominated by numbers."""
    if letter_ratio(s) < min_letters:
        return False
    if re.search(r"[|{}<>_\\]|==|https?:|www\.", s):       # "=" alone is old-print hyphenation
        return False
    from czech_corpus.utils import guess_language
    return guess_language(s) == "cs"


def window(units: list[str], n_words: tuple[int, int], u: float, joiner: str) -> tuple[int, int] | None:
    """A run of consecutive units with a total word count in [lo, hi]. `u` in [0, 1) picks the
    start among the feasible ones (deterministically). Returns (start, end) unit indices."""
    lo, hi = n_words
    counts = [len(words(x)) for x in units]
    feasible = []
    for s in range(len(units)):
        tot = 0
        for e in range(s, len(units)):
            tot += counts[e]
            if tot > hi:
                break
            if tot >= lo:
                feasible.append((s, e + 1))
                break
    if not feasible:
        return None
    return feasible[int(u * len(feasible))]


_YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d\d|20[0-2]\d)(?!\d)")
_DATE_RE = re.compile(r"(?<!\d)\d{1,2}\.\s?\d{1,2}\.\s?(1[5-9]\d\d|20[0-2]\d)(?!\d)")
_ROMAN_YEAR_RE = re.compile(r"\b(M{1,2}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3}))\b")


def mask_years(s: str) -> str:
    """Replace full dates and four-digit years 1500-2029 by [datum] / [rok]; Roman numeral years
    (MDCCCLX) too, because old prints use them."""
    s = _DATE_RE.sub("[datum]", s)
    s = _YEAR_RE.sub("[rok]", s)
    return _ROMAN_YEAR_RE.sub(lambda m: "[rok]" if len(m.group(1)) >= 4 else m.group(1), s)


def has_year(s: str) -> bool:
    return bool(_YEAR_RE.search(s))
