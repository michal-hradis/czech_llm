"""Helpers shared by the #34 teacher generators."""

from __future__ import annotations

import re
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


_TOKEN = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_LOWER_UPPER = re.compile(r"[a-záčďéěíňóřšťúůýž][A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]")
_UNITS = {"kW", "kWh", "MWh", "GWh", "kHz", "MHz", "GHz", "pH", "dB", "mAh", "kB", "MB", "GB", "TB", "kJ", "MJ",
          "kV", "mV", "kPa", "MPa", "hPa"}
_CAPS_SUFFIX = re.compile(r"^([A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]{2,})([a-záčďéěíňóřšťúůýž]+)$")


def garbled_tokens(text: str, source: str) -> list[str]:
    """Words of a free-text output with a letter-case glitch that the source does not have: a
    capital after a small letter inside the word ("TřebízskéhoH"), or an inflected upper-case word
    whose upper-case stem is not in the source ("COURTy" for "dvorce"). A known teacher slip of the
    #142 pilot. Words of the source ("iPhone", "McDonald", "ODSka" after "ODS") never count."""
    have = set(_TOKEN.findall(source))
    out = []
    for w in _TOKEN.findall(text):
        if w in have or w in _UNITS:
            continue
        m = _CAPS_SUFFIX.match(w)
        if _LOWER_UPPER.search(w) or (m and m.group(1) not in source):
            out.append(w)
    return list(dict.fromkeys(out))
