"""Deterministic input transforms (`derived` fields of an instance).

A derived input field is `TRANSFORMS[name](span_text, **params)`; validation recomputes it, so
the input is reproducible from the source span. Randomized transforms take their seed in params.
"""

from __future__ import annotations

import random
import re

from czech_bench.text import strip_diacritics

_WORD = re.compile(r"\w+")


def strip_diacritics_t(text: str, share: float = 1.0, seed: int = 0) -> str:
    """Remove diacritics from all words (share 1) or a seeded share of the words that have any."""
    if share >= 1.0:
        return strip_diacritics(text)
    rng = random.Random(seed)
    return _WORD.sub(lambda m: strip_diacritics(m.group()) if rng.random() < share else m.group(), text)


TRANSFORMS = {"strip_diacritics": strip_diacritics_t}


def apply(name: str, text: str, params: dict | None = None) -> str:
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}")
    return TRANSFORMS[name](text, **(params or {}))
