# Evaluation, verification and refinement tasks (#36)

Training tasks that teach a small Czech model to judge a response, find its errors and correct
them. They are training-only tasks: there is no benchmark for them, and the frozen bench-0.2 is
unchanged. The roadmap is #33; this document covers what is implemented so far.

| Task | Input | Target | Route |
|---|---|---|---|
| `eval.response_errors` | a task request (instruction and input) and a response | the response's errors: type, the erroneous text of the response, what the correct answer has; none for a correct response | deterministic, from presented records |
| `eval.refine` | the request, a response and optionally feedback that names its errors | the corrected response | deterministic, from presented records |
| `eval.instruction_compliance` | the request, a response, requirement clauses quoted from the request | splněno / nesplněno per requirement | deterministic, from presented records |

The code is in `czech_gen/evaluation/` (one module per area) and the shared perturbation
primitives in `czech_gen/perturb.py`. The tasks form the new catalogue family `evaluation`
(prefix `eval`, `tasks/families/evaluation.yaml`).

## Flawed responses with known errors

**Where requests and answers come from.** The sampler `flawed_response` takes accepted records
of earlier runs (`from_runs`), for example the #22 batch `det-22` or the #23 teacher runs. It
presents a record with the #24 presenter, exactly as a training example would show it: the
request is the user message (instruction, format clause, the input in its layout and identifier
scheme), and the correct answer is the rendered canonical target.

The eval instance keeps the upstream record's sources, so the exclusions apply as for any other
record. The request and the response are `generated` inputs whose contexts are those sources.
The response's `derived` entry records:
- the upstream record (id, task, generation method, model, run mode and fingerprint);
- the correct answer, the rendering and the perturbation ops;
- the error records, with their offsets in the response.

**How errors are made** (`czech_gen/perturb.py`):

- **Content errors** are chosen on the canonical target, in the presented identifiers, and
  re-rendered in the same rendering. So a changed label appears as it would in that format,
  whether that is a line, a JSON object or an inline tag.

  The op kinds a target type offers:

  | Target type | Errors |
  |---|---|
  | labels | another label of the label set, for a single-label item (an ordered set: at least `ordinal_gap` places off) |
  | ordering | an item missing; two items swapped only when the order is unique (`unique_order`) |
  | ranking | two passages whose grades differ by at least `grade_gap` swapped (a same-grade order is a valid alternative) |
  | item_selection | another identifier; a selection where there is none |
  | spans | a wrong label; a span cut short (no dropped or added spans: span annotations are rarely exhaustive) |
  | text_edit | a correction left out (neopravená chyba); a wrong correction; a correct word changed (nežádoucí změna) |
  | token_annotation | a wrong lemma (often the form itself), UPOS (a confusable tag) or feature value |
  | text_list | an item repeated; an item missing only for exhaustive lists (`exhaustive`; not "at most N") |
  | text | a number of the source changed into one the source does not contain |
  | segmentation | a boundary missing; a boundary added inside a segment |

- **Which errors a task gets is an explicit policy** (`POLICY` in
  `czech_gen/evaluation/responses.py`). A perturbation proves a synthetic difference, not an
  error, so each upstream task lists the op kinds that are errors *for that task*:

  | Upstream | Content errors |
  |---|---|
  | corr.diacritics_restore, ocr_correct, punctuation_restore, spelling_correct, whitespace_hyphenation | a correction left out, a wrong correction, a correct word changed |
  | corr.ocr_flag | a flag missing, a correct word flagged |
  | morph.lemmatize / pos_tag / feature_identify (UD gold) | a wrong lemma / UPOS / feature |
  | seg.split | a merged or split sentence |
  | seg.reorder | an item missing (no swaps: two sentences may read as well in either order) |
  | seg.intruder | an original sentence named as the intruder; an intruder where there is none |
  | cls.period_estimate | a decade or period at least two places off |
  | ext.ner (silver) | a wrong type; an entity cut short |
  | ret.rerank (silver) | passages two or more grades apart swapped |
  | ret.query_generate (silver) | a repeated query (no missing query: "at most N") |
  | hist.modernize, sum.abstractive, tr.translate (silver) | a number of the source changed |

  Tasks not listed (gen.infill, seg.insertion_point, ret.relevance_classify,
  ret.relevant_span_highlight, the #34/#35 tasks) get format errors only. A silver upstream
  record (teacher, hybrid or tool) is further limited to perturbations that are wrong whatever
  the teacher missed (`SILVER_OPS`: a changed number, a wrong type, a cut span, a cross-grade
  swap, a repeated item). Gold records are `deterministic` and `annotation` (UD) records.

- **Format errors** are applied to the rendered answer: an unclosed JSON array or object (JSON
  renderings); and a preamble ("Zde je odpověď:") or closing commentary only when the *selected
  format clause* explicitly asks for the answer alone (`perturb.bare_clause`: "a nic jiného",
  "bez komentáře", "Odpověz pouze polem JSON …"). The core is not read for this ("vyber pouze
  osoby" restricts the content, not the output), and an omitted or core-borne format clause
  never makes commentary an error.

Ops are keyed by canonical ids, span offsets or token indices, so several ops chosen on the same
target commute. A response has 0–3 errors (`n_errors`, not stated in the instruction).

**Localization.** The error records are the difference between the correct and the flawed answer
(`perturb.localize`). It is a word and punctuation diff, attributed to the perturbations by
diffing each perturbation alone. Each record has:
- `typ`: the error type;
- `uryvek`: the erroneous text of the response, verbatim. It is null when a whole item is
  missing. When the text alone occurs more than once, it is widened to its JSON object or its
  line;
- `spravne`: what the correct answer has there. It is null when the text should be removed;
- internally, the offsets and the replacement. Applying the replacements to the response gives
  the correct answer exactly.

An instance whose errors touch, or cannot be told apart, is not used; another perturbation is
tried. An op that does not apply to its target (a missing field) is skipped, never a failed
batch. Several errors are combined only when they are on different items, spans or tokens
(different op keys); the localization machinery is kept as it is (it is covered by the undo
check on every record) and is not extended to further target types.

Error types (the `typ` enum): chybějící údaj, nadbytečný údaj, chybná hodnota, chybné pořadí,
chybný identifikátor, chybný formát, neopravená chyba, nežádoucí změna.

**Renderings.** Some renderings change as a whole when one item changes, because their items
are renumbered or re-serialized: segmentation json_segments and numbered_segments, ordering
reordered_text and renumbered_items, ranking reordered_passages, item_selection marked_items.
These are not used. The same rule applies to correct and flawed responses, so the rendering
says nothing about the errors.

**eval.refine.** The target is the correct answer. With `feedback: given`, the input has one
line per error, in fixed Czech templates. Some templates give the fix ("„X“ má být „Y“"), others
only the place. With `feedback: none` the model finds the errors itself, and a correct response
is returned unchanged.

## Instruction compliance

`czech_gen/evaluation/compliance.py`. An upstream record is presented as in eval.response_errors
(the shared `UpstreamSampler` of responses.py: presenter, `from_runs`, production filter, the
upstream record and its example). The **requirements** are the composed clauses that a program can
check on a response and that apply to this request; each must occur verbatim in the request:

| Requirement | Labelled when | Met when |
|---|---|---|
| format | a format clause is in the instruction | the #3 format check of the requested rendering passes, and, if the clause asks for the answer alone (`perturb.bare_clause`, as in #38), no preamble/epilogue from the known lists surrounds it |
| empty | the target is empty and the clause on what to answer then is in the instruction | the response is the prescribed answer |
| stated n_queries | always (text_list) | the list has exactly that many items |
| stated length | one_sentence, 2-3_sentences, max_N_words | the answer text (the JSON wrapper's value) has that many sentences / at most N words |
| stated keep_line_breaks | true | the response has as many line breaks as the correct answer |

Every other clause (audience, query style, lemma convention, label sets, ...) is not labelled:
this deterministic route cannot check it, and a later semantic route can. A requirement's
identity is its clause (`format`, `empty`, `stated.<index>`), with its parameter beside it, so
two clauses on one parameter (e.g. #39's `rw.shorten.keep`) are two requirements.

The core instruction is not a requirement: content correctness is eval.response_errors. The
requirements are listed in the input as labelled items (input kind `requirements`). The target is
a per-item label, splněno or nesplněno; the default rendering is `per_item_lines`.

**Violations** (`n_violations` 0–2):

| Requirement | Violation |
|---|---|
| format | **Another rendering.** The answer in another offered rendering of the same target, on which the format check of the requested rendering fails. |
| format | **Unclosed JSON.** A JSON answer left unclosed. |
| format | **Commentary.** A preamble or closing commentary, only when the format clause asks for the answer alone. |
| empty | **Prose for nothing.** A prose sentence instead of the prescribed empty answer (not with JSON renderings). |
| n_queries | **One query fewer**: the canonical list without its last item, re-rendered. |
| length | **Too long.** Whole source sentences (at least 5 words, headings left out) appended to the canonical summary until it breaks the limit, then re-rendered in the requested rendering (a JSON wrapper stays valid JSON). |
| keep_line_breaks | **Joined lines.** At least two line breaks of the answer joined; paragraph breaks kept. |

**Every requirement is checked on the final response and on the correct answer.** The correct
answer must meet all of them: an upstream answer that does not (a teacher summary over its length,
a short query list) is not used, so the baseline is never assumed compliant. The response must
break exactly the intended requirements; a combination with a side effect (commentary that
changes a word count, a format change that hides the length, a check that cannot be evaluated)
is not used, and another combination or record is drawn. The labels are these check results.

**Checks:**
- the broken requirements are exactly the `n_violations` recorded violations;
- the length, item count, line break and empty-answer checks are recomputed from the record (the
  format check needs the presenter context and is recorded);
- the correct answer meets every requirement;
- every requirement is verbatim in the request;
- the response equals the correct answer exactly when nothing is violated;
- the target is recomputed from the instance (`rechecked`);
- a production record needs a production upstream record.

## Checks

On top of the common record checks (exclusions, recomputed inputs, rendering in the default
representation and the #3 format validator):

- undoing the recorded errors on the response gives the correct answer;
- every `uryvek` lies in its region of the response;
- the number of errors is `n_errors`, a correct response equals the correct answer, and the
  types are from the enum;
- the target is recomputed from the instance and compared (`rechecked`);
- **a production record needs a production upstream record**. Records made from smoke records
  (for example the OpenRouter teacher smoke runs) can only come from a smoke run, so the
  production export never takes them. A production run filters smoke upstream records before
  sampling, so none is generated only to be rejected; the validator keeps the check.

## Presentation

`tasks/presentation/tasks.yaml` has entries for the eval tasks:
- input kinds `request`, `response` and `feedback`, with labels in `layouts.yaml`;
- the clauses of the `records` renderings in `formats.yaml`. Their {json_keys}, {columns} and
  {line_template} are filled per task;
- for eval.response_errors, a stated clause that names the error types and fields;
- for eval.refine, a partition by `feedback`.
- for eval.instruction_compliance, a stated clause that names the labels, and the input kind
  `requirements`: labelled items, like candidates, with display identifiers
  (`compose.ITEM_KINDS`).

The cores are the catalogue seeds; no instruction pool has been generated yet. The fixture
`tests/fixtures/present/records.jsonl` has 3 records of each task.

## Runs

```bash
uv run czech-gen sample   --config configs/generation/eval_responses.yaml --out data/generation/eval-36-responses
uv run czech-gen generate --config configs/generation/eval_responses.yaml --out data/generation/eval-36-responses
uv run czech-gen validate --config configs/generation/eval_responses.yaml --out data/generation/eval-36-responses
```

| Run | Config | Upstream | Mode | Records |
|---|---|---|---|---|
| eval-36-responses | `eval_responses.yaml` | det-22 (15 tasks, production) | production | 60 response_errors, 40 refine; all accepted (rerun after the policy change) |
| eval-36-responses-teacher | `eval_responses_teacher.yaml` | teacher-smoke-or, teacher-morph-or (OpenRouter Gemma 4 31B) | smoke | 30 response_errors, 20 refine; all accepted |

Both runs are on v0.2 train with the bench-0.2 exclusions, stored on internal storage
(`data/generation/`). They use no teacher calls and cost nothing; sampling and generation take
about 25 s.

Breakdown of eval-36-responses (with the task policy):

| | eval.response_errors | eval.refine |
|---|---|---|
| n_errors 0 / 1 / 2 | 18 / 28 / 14 | 4 / 28 / 8 |
| upstream tasks | 14 | 14 |

Errors by type in both tasks: chybná hodnota 29, nežádoucí změna 28, chybný formát 19,
neopravená chyba 14, chybějící údaj 7, chybný identifikátor 2, nadbytečný údaj 1. gen.infill and
seg.insertion_point records get format errors only.

The teacher-based run (50 records, all accepted) has: chybná hodnota 22 (changed numbers in
modernizations and translations, wrong NER types), chybný formát 13, nadbytečný údaj 3 (repeated
queries), chybné pořadí 2 (cross-grade rerank swaps). Its morphology, highlight and relevance
records get format errors only.

**Instruction compliance** (`configs/generation/eval_compliance.yaml` and
`eval_compliance_teacher.yaml`). Both runs are deterministic: no teacher calls, $0.

| Run | Upstream | Mode | Records | n_violations 0 / 1 / 2 | Violations |
|---|---|---|---|---|---|
| eval-36-compliance | det-22 (14 tasks) | production | 60, all accepted | 20 / 40 / 0 | rendering 25, preamble 6, epilogue 6, unclosed 3 |
| eval-36-compliance-teacher | teacher-smoke-or, teacher-morph-or (10 tasks) | smoke | 40, all accepted | 13 / 26 / 1 | rendering 17, too long 4, unclosed 3, epilogue 2, preamble 1, one query fewer 1 |

Rerun after the review: only checkable clauses are labelled now. The det-22 requests label the
format (60) and kept line breaks (2); the teacher-based ones the format (37), length (4) and the
number of queries (3). Requests have 1–2 labelled requirements.

Two violations are rarely possible: most requests have one checkable requirement, the format.
Draws of n_violations 2 then fail and are replaced by other records, so the realized
distribution has almost no 2s.

## Limitations

- **Simpler than real errors.** Perturbations are simpler and more regular than the errors of
  real models. Real model responses judged by a teacher are the planned complement (a later
  route).
- **Only canonical answers.** Only the canonical answer and its perturbations occur as
  responses. Another valid answer, such as a paraphrased summary or a same-grade order, is never
  shown, so the task does not teach accepting one.
- **Skewed mixture.** The error types follow the upstream mixture and the task policy. det-22 is
  mostly correction tasks, so nežádoucí změna and chybná hodnota dominate; a mixture over more
  upstream runs balances this.
- **Conservative policy.** Omissions in non-exhaustive annotations, plausible reorderings,
  neighbouring insertion points and relabelled relevance are left out rather than labelled as
  errors. Semantic errors of silver tasks (an omitted entity, a missed relevant passage) need a
  teacher assessment, a later route.
- **A perturbed answer is wrong, but not always visibly so.** For the gold tasks the error is a
  fact (the decade, the original word, the intruder); a student may still be unable to see it
  from the input alone in hard cases.
- **Compliance covers few requirement kinds.** Only requirements a program can check are
  labelled: format, empty answer, count, summary length and line breaks. Other clauses (audience,
  query style, lemma convention, label sets) stay in the request unlabelled, so the task does not
  teach detecting their violation. A teacher judge of real responses would cover them.
- **Commentary detection is the known lists.** The format check finds commentary from the
  preamble/epilogue lists the violations use; it is a check of these records, not a general
  detector of chatter.
- **Silver stays silver.** An upstream teacher record makes the record silver: its "correct"
  answer can itself be wrong.
- **Few semantic errors in free text.** The only content error in free text (summaries,
  translations, modernizations) is a changed number. Changed names, negation and omitted claims
  are left to the claim-level tasks.
