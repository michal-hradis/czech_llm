"""Evaluation and verification training tasks (#36).

* responses.py   flawed responses with known errors from presented upstream records:
                 eval.response_errors (typed, localized errors) and eval.refine (the corrected
                 response, optionally with feedback)

The shared perturbation primitives are in czech_gen/perturb.py. See docs/generation_evaluation.md.
"""

from __future__ import annotations

from . import responses

MODULES = (responses,)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
TASKS = {tid: pair for m in MODULES for tid, pair in m.TASKS.items()}
