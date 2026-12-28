"""Offsets and item ids are computed by code, never taken from the teacher (#23).

* `occurrences` finds every exact occurrence of a mention in the source, at word boundaries (a
  mention "Novák" does not match inside "Nováková"); `find` falls back to occurrences up to
  whitespace and OCR line-break hyphenation (`normalize`, one shared reversible normalization
  with an offset map back to the source, #66), then also at glued OCR token boundaries
  ("lasagníchThe"), still as exact source offsets. No fuzzy matching: letters must be equal.
* `anchor_located` turns teacher mentions located by sentence (and occurrence within the
  sentence, where a string repeats) into labelled spans: only the listed occurrences, an
  ambiguous match is a Reject. `anchor_mentions` labels every occurrence of a string (for spans
  that are the same item wherever they occur). Both resolve overlaps: without nesting, a span
  inside a longer one is dropped; crossing spans and one span with two labels are a Reject.
* `IdMap` shows canonical item ids to the teacher as consecutive numbers (or letters) and maps
  the teacher's answer back; an unknown or repeated id is a Reject.
"""

from __future__ import annotations

import re

from .interfaces import Reject


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def occurrences(source: str, mention: str) -> list[tuple[int, int]]:
    """(start, end) of every occurrence of `mention` in `source` that does not start or end
    inside a word (a mention that itself starts or ends with punctuation needs no boundary
    there)."""
    return _occurrences(source, mention, glued=False)


# Line-break hyphens: the hyphen, "=" and "⸗" (the double hyphen of Fraktur prints, OCR'd as "="),
# "¬", the soft hyphen and the Unicode hyphens. Only at a line end between two letters.
LINE_HYPHENS = "-=\u2e17\u00ac\u00ad\u2010\u2011"
_LINE_HYPHEN = re.compile(f"[{re.escape(LINE_HYPHENS)}][ \\t]*\\n\\s*")
# "=", "⸗" and "¬" are never a hyphen of running text: followed by spaces only (the teacher wrote
# the line break of "Moraw=\nského" as a space, "Moraw= ského"), they are a line-break hyphen too.
# A plain hyphen before a space stays ("dvou- a třípokojový"). The pre-#150 anchoring accepted these
# copies through whitespace matching; 25 accepted NER/custom-entity records would otherwise be lost.
_SPACED_HYPHEN = re.compile("[=\u2e17\u00ac][ \\t]+")
HYPHEN_MODES = ("join", "hyphen", "keep")


def normalize(s: str, hyphen: str = "join") -> tuple[str, list[int]]:
    """The shared, reversible normalization for verbatim anchoring (#66): whitespace runs (line
    breaks included) become one space, a soft hyphen inside a line is dropped, and a line-break
    hyphen between two letters ("povodňo-\\nvých", "Wlassj=\\nmi") is joined (hyphen="join"),
    written as a plain hyphen ("hyphen": "Frýdek-\\nMístek" -> "Frýdek-Místek") or kept as the
    character it is ("keep"). Returns the normalized text and, for every character of it, its
    index in `s`: a match [a, b) in the normalized text is the source span
    [idx[a], idx[b - 1] + 1) (see `source_span`). Nothing else is changed: no case folding, no
    diacritics, no fuzzy matching."""
    if hyphen not in HYPHEN_MODES:
        raise ValueError(f"unknown hyphen mode {hyphen!r}")
    out, idx, i = [], [], 0
    while i < len(s):
        c = s[i]
        m = (_LINE_HYPHEN.match(s, i) or (_SPACED_HYPHEN.match(s, i) if c in "=\u2e17\u00ac" else None)) \
            if c in LINE_HYPHENS else None
        if m and i > 0 and s[i - 1].isalpha() and m.end() < len(s) and s[m.end()].isalpha():
            if hyphen != "join":
                out.append("-" if hyphen == "hyphen" else c)
                idx.append(i)
            i = m.end()
            continue
        if c == "\u00ad":                          # a soft hyphen inside a line is invisible
            i += 1
            continue
        if c.isspace():
            j = i
            while j < len(s) and s[j].isspace():
                j += 1
            out.append(" ")
            idx.append(i)
            i = j
            continue
        out.append(c)
        idx.append(i)
        i += 1
    return "".join(out), idx


def source_span(idx: list[int], a: int, b: int) -> tuple[int, int]:
    """The source span of the normalized span [a, b) (`normalize`'s offset map)."""
    return idx[a], idx[b - 1] + 1


def _glued_ok(left: str, right: str) -> bool:
    """A word boundary inside glued OCR text: a lower-case letter before an upper-case one
    ("lasagníchThe"), or a letter next to a digit ("c2007", "reklamy31.7.2011")."""
    return (left.islower() and right.isupper()) or (left.isalpha() and right.isdigit()) or \
        (left.isdigit() and right.isalpha())


def _occurrences(source: str, mention: str, glued: bool) -> list[tuple[int, int]]:
    out, pos = [], source.find(mention)
    n = len(mention)
    while pos >= 0 and n:
        end = pos + n
        left_ok = pos == 0 or not (_is_word(source[pos - 1]) and _is_word(mention[0])) or \
            (glued and _glued_ok(source[pos - 1], mention[0]))
        right_ok = end == len(source) or not (_is_word(source[end]) and _is_word(mention[-1])) or \
            (glued and _glued_ok(mention[-1], source[end]))
        if left_ok and right_ok:
            out.append((pos, end))
        pos = source.find(mention, pos + 1)
    return out


def loose_occurrences(source: str, mention: str, glued: bool = False) -> list[tuple[int, int]]:
    """Occurrences up to whitespace (a line break for a space) and OCR line-break hyphenation
    (the teacher writes "povodňových" or "povodňo-vých" for "povodňo-\\nvých"); the spans are
    exact source offsets, so their text is the source text with its line breaks. With `glued`, a
    mention may also start or end where OCR glued two tokens together (`_glued_ok`)."""
    found = set()
    for hy in HYPHEN_MODES:
        m, _ = normalize(mention, hy)
        m = m.strip()
        if not m:
            continue
        norm, idx = normalize(source, hy)
        for a, b in _occurrences(norm, m, glued):
            found.add(source_span(idx, a, b))
    return sorted(found)


def find(source: str, mention: str) -> list[tuple[int, int]]:
    """Exact occurrences at word boundaries; else occurrences up to whitespace and line-break
    hyphenation; else those also at a glued OCR token boundary. Each stage is used only when the
    previous one finds nothing, so an exact match always wins; every span is an exact source
    span, and callers keep their own handling of several matches."""
    return occurrences(source, mention) or loose_occurrences(source, mention) or \
        loose_occurrences(source, mention, glued=True)


def anchor_mentions(source: str, mentions: list[tuple[str, str | None]], allow_nested: bool = False) -> list[dict]:
    """Spans {start, end, text, label} for every occurrence of every (text, label) mention,
    sorted by (start, -end). Raises Reject for a mention that does not occur, a span with two
    labels, or crossing spans."""
    missing = [t for t, _ in mentions if not find(source, t)]
    if missing:
        raise Reject("not found verbatim in the text (copy each mention exactly, including its form and spelling): "
                     + "; ".join(repr(m) for m in missing[:10]))
    by_span: dict[tuple[int, int], set] = {}
    for text, label in mentions:
        for a, b in find(source, text):
            by_span.setdefault((a, b), set()).add(label)
    return _resolve(source, by_span, allow_nested)


def _valid_occurrence(j) -> bool:
    """A teacher's occurrence number: a positive int (not a bool, float or string)."""
    return type(j) is int and j >= 1


def _assign(occs: list[tuple[int, int]], entries: list[dict]) -> tuple[list[tuple[tuple[int, int], object]], str]:
    """(span, label) pairs of one string's entries in one sentence over its occurrences `occs`,
    and "" or the reason it is ambiguous ("bad:<j>" for an occurrence number beyond `occs`)."""
    fixed = [e for e in entries if e.get("occurrence") is not None]
    free = [e for e in entries if e.get("occurrence") is None]
    out = []
    for e in fixed:
        j = e["occurrence"]
        if j > len(occs):
            return [], f"bad:{j!r}"
        out.append((occs[j - 1], e["label"]))
    if free:
        taken = {e["occurrence"] for e in fixed}
        rest = [o for j, o in enumerate(occs, 1) if j not in taken]
        labels = {e["label"] for e in free}
        if len(rest) == 1 or (len(free) == len(rest) and len(labels) == 1):
            out += [(o, lab) for o in rest for lab in labels]
        else:
            return [], "repeated"
    return out, ""


def _inside(o: tuple[int, int], covers) -> bool:
    return any(c[0] <= o[0] and o[1] <= c[1] and c != o for c in covers)


def anchor_located(source: str, sentences: list[tuple[int, int]], mentions: list[dict],
                   allow_nested: bool = False) -> list[dict]:
    """Spans for mentions located by the teacher: {text, label, sentence (index into
    `sentences`), occurrence (1-based within the sentence, optional)}. Only the occurrences the
    teacher lists are labelled (a string can be an entity in one sentence and not in another).
    Within a sentence, entries without `occurrence` take the string's occurrences in order when
    there are as many entries as occurrences, or the only occurrence; otherwise the match is
    ambiguous and rejected. A mention may run past its sentence end (a splitter error), but it
    must start inside it. An occurrence that is not a positive int (a bool, 0, -1, "2", 1.0) is
    a Reject.

    Occurrence numbers counted per entity rather than per string (#66) are resolved only where
    that reading is unambiguous: without nesting, occurrences inside the longer mentions the
    teacher listed (the occurrences actually selected for them) are not counted when the
    per-string reading would pick one of them or is ambiguous ("Praha 10 a Praha": "Praha",
    occurrence 1, is the second one). Where readings that skip the selected longer occurrences,
    skip every occurrence of the longer strings, or count per string give different valid
    answers (the longer string repeats and only some of its occurrences are listed), the match
    is a Reject. A number beyond the sentence's occurrences is read as counted over the whole
    text when that occurrence lies in the sentence, and is ignored when the string occurs once
    in the sentence, is listed once there and the number is within the string's occurrences in
    the whole text. Everything else stays a Reject."""
    malformed = [m for m in mentions if m.get("occurrence") is not None and not _valid_occurrence(m["occurrence"])]
    if malformed:
        raise Reject("\"occurrence\" must be a positive integer (1 = first in the sentence): "
                     + "; ".join(f"{m['text']!r}: {m['occurrence']!r}" for m in malformed[:5]))
    groups: dict[tuple[str, int], list[dict]] = {}
    for m in mentions:
        groups.setdefault((m["text"], m["sentence"]), []).append(m)

    def occs_in(text, k):
        a, b = sentences[k]
        b2 = sentences[k + 1][1] if k + 1 < len(sentences) else len(source)
        return [(a + x, a + y) for x, y in find(source[a:b2], text) if a + x < b]

    found = {key: occs_in(*key) for key in groups}
    # longer mentions first, so that a shorter one sees the occurrences selected for them
    order = sorted(groups, key=lambda key: -max((b - a for a, b in found[key]), default=0))
    missing, ambiguous, by_span = [], [], {}
    selected: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for key in order:
        (text, k), entries = key, groups[key]
        occs = found[key]
        if not occs:
            missing.append(f"{text!r} (sentence {k + 1})")
            continue
        pairs, why = _assign(occs, entries)
        if not allow_nested:                     # per entity: skip occurrences inside a listed longer mention
            others = [k2 for k2 in found if k2 != key and k2[1] == k]
            potential = [o for k2 in others for o in found[k2]]
            chosen = [o for k2 in others for o in selected.get(k2, [])]
            inner_all = [o for o in occs if _inside(o, potential)]
            inner_sel = [o for o in occs if _inside(o, chosen)]
            if inner_all and (why or any(sp in inner_all for sp, _ in pairs)):
                readings = []
                if not why and not any(sp in inner_sel for sp, _ in pairs):
                    readings.append(pairs)
                for skip in (inner_sel, inner_all):
                    alt, why2 = _assign([o for o in occs if o not in skip], entries)
                    if not why2:
                        readings.append(alt)
                distinct = {tuple(sorted(r)) for r in readings}
                if len(distinct) == 1:
                    pairs, why = readings[0], ""
                elif len(distinct) > 1:
                    ambiguous.append(f"{text!r} in sentence {k + 1}: it is unclear which occurrence is meant, "
                                     "since a longer listed mention repeats; give \"occurrence\" counted over "
                                     "every occurrence of the string in the sentence")
                    continue
        if why.startswith("bad:"):
            every = find(source, text)
            a, b = sentences[k]
            if len(entries) == 1 and len(occs) == 1 and entries[0]["occurrence"] <= len(every):
                pairs, why = [(occs[0], entries[0]["label"])], ""     # the only occurrence, listed once
            else:                                # numbered over the whole text
                alt = []
                for e in entries:
                    j = e.get("occurrence")
                    if j is not None and j <= len(every) and a <= every[j - 1][0] < b:
                        alt.append((every[j - 1], e["label"]))
                if len(alt) == len(entries):
                    pairs, why = alt, ""
        if why.startswith("bad:"):
            ambiguous.append(f"{text!r} has no occurrence {why[4:]} in sentence {k + 1} ({len(occs)} found)")
            continue
        if why:
            ambiguous.append(f"{text!r} occurs {len(occs)} times in sentence {k + 1}; give \"occurrence\" "
                             "(1 = first in the sentence) for each listed one")
            continue
        selected[key] = [sp for sp, _ in pairs]
        for sp, lab in pairs:
            by_span.setdefault(sp, set()).add(lab)
    if missing:
        raise Reject("not found verbatim in the sentence given (copy each mention exactly, including its form and "
                     "spelling, with the number of its sentence): " + "; ".join(missing[:10]))
    if ambiguous:
        raise Reject("ambiguous mentions: " + "; ".join(ambiguous[:5]))
    return _resolve(source, by_span, allow_nested)


def _resolve(source: str, by_span: dict[tuple[int, int], set], allow_nested: bool) -> list[dict]:
    """Labelled spans sorted by (start, -end); a span with two labels or crossing spans are a
    Reject; a span inside another is dropped unless nesting is allowed."""
    clash = [(source[a:b], sorted(map(str, ls))) for (a, b), ls in by_span.items() if len(ls) > 1]
    if clash:
        raise Reject("the same mention is listed with different types: "
                     + "; ".join(f"{t!r} as {', '.join(ls)}" for t, ls in clash[:5]))
    spans = sorted(({"start": a, "end": b, "text": source[a:b], "label": next(iter(ls))}
                    for (a, b), ls in by_span.items()), key=lambda s: (s["start"], -s["end"]))
    kept: list[dict] = []
    for s in spans:
        outer = [k for k in kept if k["start"] <= s["start"] and s["end"] <= k["end"]]
        crossing = [k for k in kept if k["start"] < s["start"] < k["end"] < s["end"]]
        if crossing:
            raise Reject(f"mentions overlap without one containing the other: {crossing[0]['text']!r} and {s['text']!r}")
        if outer and not allow_nested:
            continue
        kept.append(s)
    return kept


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class IdMap:
    """Canonical item ids <-> the ids shown to the teacher (1, 2, ... or A, B, ...), in the
    presentation order of the items."""

    def __init__(self, canonical: list[str], scheme: str = "numeric"):
        if scheme == "numeric":
            shown = [str(i) for i in range(1, len(canonical) + 1)]
        elif scheme == "letters":
            if len(canonical) > len(LETTERS):
                raise ValueError("too many items for letter ids")
            shown = list(LETTERS[:len(canonical)])
        else:
            raise ValueError(f"unknown id scheme {scheme!r}")
        self.to_shown = dict(zip(canonical, shown))
        self.to_canonical = dict(zip(shown, canonical))

    def shown(self, cid: str) -> str:
        return self.to_shown[cid]

    def canonical(self, values: list, *, allow_empty: bool = True) -> list[str]:
        """The canonical ids of the teacher's ids (numbers may come as int or str)."""
        out = []
        for v in values:
            k = str(v).strip().strip("[]()")
            if k not in self.to_canonical:
                raise Reject(f"unknown item id {v!r} (valid: {', '.join(self.to_canonical)})")
            out.append(self.to_canonical[k])
        if len(set(out)) != len(out):
            raise Reject("an item id is listed more than once")
        if not out and not allow_empty:
            raise Reject("no item id given")
        return out
