"""Teacher generators for more catalogue tasks (#34), on the #23 teacher infrastructure.

* ocr.py          corr.ocr_correct / corr.ocr_flag, teacher route on real uncorrected OCR
* orthography.py  hist.orthography_normalize (historical -> current spelling, orthographic edits only)
* shorten.py      rw.shorten (word limit, kept items, no new information)
* keywords.py     ext.keyphrases (verbatim, ranked), sum.keywords_generate (generated keywords, topic labels)
* classify.py     cls.topic (label set with a keyword hint), cls.custom_categories (per-paragraph labels)
* rename.py       rw.entity_replace, teacher route (mentions located by the teacher, names inflected by code)
* summaries.py    sum.extractive (oracle against a teacher reference), sum.title, sum.structured

See docs/teacher_generation_ext.md for what each generator checks and its limits.
"""

from __future__ import annotations

from . import classify, keywords, ocr, orthography, rename, shorten, summaries

MODULES = (ocr, orthography, shorten, keywords, classify, summaries, rename)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
