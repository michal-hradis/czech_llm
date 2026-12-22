"""Helpers shared by the #34 teacher generators."""

from __future__ import annotations

import unicodedata


def _script(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if name else None


def foreign_letters(text: str, source: str) -> list[str]:
    """Letters of a script (Cyrillic, Greek, CJK, ...) that the output has and the source does not:
    a known glitch of teacher models ("odнесла"). Latin letters never count."""
    have = {_script(c) for c in source}
    return sorted({c for c in text if _script(c) not in (None, "LATIN") and _script(c) not in have})
