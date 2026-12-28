"""Views of a clean spoken transcription with recorded ASR-like noise (corr.asr_cleanup, #28).

A transcription span and a recorded plan (word substitutions and inserted disfluencies) give
every view the task needs: the noisy input (substituted words, disfluencies, no punctuation or
capitals) and each target (original or substituted words, with or without the disfluencies, with
the original punctuation and case or without them). The input transform `asr_view` and the
generator use the same function, so validation recomputes both.

* subs: [[start, end, replacement, type], ...]: one word of the span (a WORD match) replaced by
  one word; type recognition | number.
* inserts: [[pos, token, type], ...]: a disfluency inserted before the word starting at pos;
  type hesitation ("ehm"), repetition (the next word or two, as written) or fragment (the
  beginning of the next word; written "zá-" when punctuation is shown, "zá" without it).
"""

from __future__ import annotations

import re

# a word: letters and digits, with inner hyphens ("česko-slovenský")
WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def _check(text: str, subs: list, inserts: list) -> tuple[dict, dict]:
    starts = {m.start(): m for m in WORD.finditer(text)}
    by_start = {}
    for s, e, rep, *_ in subs:
        m = starts.get(s)
        if m is None or m.end() != e:
            raise ValueError(f"substitution {s}-{e} is not a word of the text")
        if not WORD.fullmatch(rep):
            raise ValueError(f"substitution {rep!r} is not one word")
        by_start[s] = rep
    ins: dict[int, list] = {}
    for pos, tok, kind in inserts:
        if pos not in starts:
            raise ValueError(f"insertion at {pos} is not at a word start")
        ins.setdefault(pos, []).append((tok, kind))
    return by_start, ins


def _ins_text(tok: str, kind: str, punctuation: bool) -> str:
    return tok + "-" if kind == "fragment" and punctuation else tok


def asr_view_t(text: str, subs: list, inserts: list, words: str = "substituted", disfluencies: bool = True,
               punctuation: bool = False, recipe: dict | None = None) -> str:
    """One view of the span (see the module doc). words: original | substituted. With
    punctuation the original punctuation, case and words are kept and every whitespace run
    becomes one space; without it the text is the lower-cased words joined by single spaces."""
    if words not in ("original", "substituted"):
        raise ValueError(f"unknown words view {words!r}")
    by_start, ins = _check(text, subs, inserts)      # the whole plan must be valid in every view
    if words == "original":
        by_start = {}
    if punctuation:
        out, cur = [], 0
        for m in WORD.finditer(text):
            out.append(text[cur:m.start()])
            if disfluencies:
                for tok, kind in ins.get(m.start(), []):
                    out.append(_ins_text(tok, kind, True) + " ")
            out.append(by_start.get(m.start(), m.group()))
            cur = m.end()
        out.append(text[cur:])
        return re.sub(r"\s+", " ", "".join(out)).strip()
    toks = []
    for m in WORD.finditer(text):
        if disfluencies:
            toks += [_ins_text(tok, kind, False) for tok, kind in ins.get(m.start(), [])]
        toks.append(by_start.get(m.start(), m.group()))
    return " ".join(toks).lower()
