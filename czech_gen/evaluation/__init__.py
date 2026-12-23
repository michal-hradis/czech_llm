"""Evaluation and verification training tasks (#36).

* responses.py   flawed responses with known errors from presented upstream records:
                 eval.response_errors (typed, localized errors) and eval.refine (the corrected
                 response, optionally with feedback)
* claims.py      atomic claims (ext.atomic_claims, one teacher annotation per passage) and the
                 tasks derived from it: sem.claim_verify, sem.nli (blind teacher verification of
                 the construction label) and ext.statements (a projection)
* injected.py    known factual errors injected into accepted teacher outputs: sum.faithfulness_check
                 (from summaries), sem.version_diff (from modernizations), tr.error_detect (from
                 translations, the original Czech is the reference)
* compliance.py  eval.instruction_compliance: the requirement clauses of a presented request
                 (stated, format, empty) and a response that breaks 0-2 of them

The shared perturbation primitives are in czech_gen/perturb.py. See docs/generation_evaluation.md.
"""

from __future__ import annotations

from . import claims, compliance, injected, responses

MODULES = (responses, claims, compliance, injected)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
TASKS = {tid: pair for m in MODULES for tid, pair in m.TASKS.items()}
