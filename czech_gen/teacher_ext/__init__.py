"""Teacher generators for more catalogue tasks (#34), on the #23 teacher infrastructure.

* ocr.py          corr.ocr_correct / corr.ocr_flag, teacher route on real uncorrected OCR
* orthography.py  hist.orthography_normalize (historical -> current spelling, orthographic edits only)
* shorten.py      rw.shorten (word limit, kept items, no new information)

See docs/teacher_generation_ext.md for what each generator checks and its limits.
"""

from __future__ import annotations

from . import ocr, orthography, shorten

MODULES = (ocr, orthography, shorten)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
