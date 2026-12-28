"""Evaluation and verification training tasks (#36).

* responses.py   flawed responses with known errors from presented upstream records:
                 eval.response_errors (typed, localized errors) and eval.refine (the corrected
                 response, optionally with feedback)
* claims.py      atomic claims (ext.atomic_claims, one teacher annotation per passage) and the
                 tasks derived from it: sem.claim_verify, sem.nli (blind teacher verification of
                 the construction label) and ext.statements (a projection)
* second.py      a second, different verifier for sem.claim_verify and sem.nli: re-verifies
                 accepted records of an earlier run, keeps those both models agree on
* verbalized.py  claim subsets verbalized by a teacher (gen.data_to_text, route claims) and the
                 tasks projected from them: eval.claim_coverage, eval.citation_check,
                 sem.shared_unique
* injected.py    known factual errors injected into accepted teacher outputs: sum.faithfulness_check
                 (from summaries), sem.version_diff (from modernizations), tr.error_detect (from
                 translations, the original Czech is the reference)
* compliance.py  eval.instruction_compliance: the requirement clauses of a presented request
                 (stated, format, empty) and a response that breaks 0-2 of them
* paraphrase.py  sem.paraphrase_identify: pairs from accepted paraphrases (rw.paraphrase) and
                 claims (ext.atomic_claims), negatives by known edits or a neighbouring passage
* assertion.py   sem.assertion_status: statements made from single-cue sentences by cue rules,
                 labelled blind by a teacher that must agree
* student.py     real student responses (candidate: student) for eval.response_errors and
                 eval.refine: exact errors in code for tasks with one correct answer, a teacher
                 assessment (errors, feedback, minimal correction) for free-text tasks
* alignment.py   eval.claim_alignment: claims vs differently worded statements of a verbalized
                 claim subset (shoda, částečná shoda, rozpor, navíc, chybí), confirmed blind
* pairwise.py    eval.pairwise_compare: two real student responses to one request compared under
                 explicit criteria (content criteria from the exact assessment, requirement clauses)

The shared perturbation primitives are in czech_gen/perturb.py. See docs/generation_evaluation.md.
"""

from __future__ import annotations

from . import (alignment, assertion, claims, compliance, injected, pairwise, paraphrase, responses, second, student,
               verbalized)

MODULES = (responses, claims, compliance, second, verbalized, injected, paraphrase, assertion, student, alignment,
           pairwise)

SAMPLERS = {s.name: s for m in MODULES for s in m.SAMPLERS}
GENERATORS = {g.name: g for m in MODULES for g in m.GENERATORS}
TASKS = {tid: pair for m in MODULES for tid, pair in m.TASKS.items()}
