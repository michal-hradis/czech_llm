# Evaluation, verification and refinement tasks (#36)

Training data that teaches the student to judge a response, localize and correct its errors, check
instruction compliance, and decompose and verify claims. Most targets are built in code from known
perturbations of accepted records; the claim tasks reuse one teacher annotation per passage. The
`eval.*` tasks and `ext.atomic_claims` have no benchmark; `sem.claim_verify` and `sem.nli` are
benchmark tasks, but these records are training data only and pass the bench-0.2 exclusions.

Related: record schema, validation and projections in [generation.md](generation.md); the teacher
path in [teacher_generation.md](teacher_generation.md); presentation in [instructions.md](instructions.md);
production runs in [production.md](production.md).

Code: `czech_gen/evaluation/` (one module per section below) and the perturbation primitives in
`czech_gen/perturb.py`. The `eval.*` tasks form the catalogue family `evaluation`
(`tasks/families/evaluation.yaml`). `uv run czech-gen coverage` lists each generator's checks.

## Overview

Status: **prod** = in a production config of the first dataset ([production.md](production.md));
**prod2** = of the second ([production2.md](production2.md)); **smoke** = smoke config only. Configs are in
`configs/generation/`.

| Task | Sampler → generator | Method | Config | Status |
|---|---|---|---|---|
| `eval.response_errors` | `flawed_response` → `response_errors` | deterministic | `eval_responses.yaml`, `eval_responses_teacher.yaml` | prod (`prod_eval.yaml`); prod2 (`prod2_eval.yaml`) |
| `eval.refine` | `flawed_response` → `refined_response` | deterministic | as above | prod (`prod_eval.yaml`); prod2 (`prod2_eval.yaml`) |
| `eval.instruction_compliance` | `compliance_response` → `compliance_labels` | deterministic | `eval_compliance.yaml`, `eval_compliance_teacher.yaml` | prod (`prod_eval.yaml`); prod2 (`prod2_eval.yaml`) |
| `ext.atomic_claims` | `generic_text` → `claims_teacher` | teacher | `eval_claims_teacher.yaml` | prod (`prod_teacher_ext.yaml`) |
| `sem.claim_verify` | `claims_to_verify` → `claim_verifier` | teacher (blind verification) | `eval_claims_teacher.yaml` | prod (`prod_teacher_ext.yaml`) |
| `sem.nli` | `claims_to_nli` → `nli_verifier` | teacher (blind verification) | `eval_claims_teacher.yaml` | prod (`prod_teacher_ext.yaml`) |
| `ext.statements` (fact, opinion) | `statements_from_claims` → `statements_projection` | projection | `eval_claims_teacher.yaml` | prod (`prod_teacher_ext.yaml`) |
| `sem.claim_verify`, `sem.nli` (second verifier) | `reverify` → `claim_reverifier`, `nli_reverifier` | teacher (another model) | `eval_claims_second_verifier.yaml` | smoke |
| `gen.data_to_text` (route `claims`) | `claims_to_facts` → `facts_verbalizer` | teacher | `eval_claims_verbalized.yaml` | prod2 (`prod2_derived.yaml`) |
| `eval.claim_coverage` | `coverage_from_verbalized` → `coverage_projection` | projection | `eval_claims_verbalized.yaml` | prod2 (`prod2_derived.yaml`) |
| `eval.citation_check` | `citations_from_verbalized` → `citation_projection` | projection | `eval_claims_verbalized.yaml` | prod2 (`prod2_derived.yaml`) |
| `sem.shared_unique` (shared, unique_to_b) | `shared_from_verbalized` → `shared_projection` | projection | `eval_claims_verbalized.yaml` | prod2 (`prod2_derived.yaml`) |
| `sum.faithfulness_check` | `summary_with_errors` → `faithfulness_errors` | hybrid (errors injected in code) | `eval_injected.yaml` | prod2 (`prod2_local.yaml`) |
| `sem.version_diff` | `version_with_edits` → `version_differences` | hybrid | `eval_injected.yaml` | prod2 (`prod2_local.yaml`) |
| `tr.error_detect` | `translation_with_errors` → `translation_corrections` | hybrid | `eval_injected.yaml` | prod2 (`prod2_local.yaml`) |
| `sem.paraphrase_identify` (binary) | `paraphrase_pairs` → `paraphrase_verifier` | hybrid (construction + blind teacher agreement) | `eval_paraphrase.yaml` | smoke |
| `sem.assertion_status` | `assertion_statements` → `assertion_status_teacher` | hybrid (cue rules + blind teacher agreement) | `eval_assertion.yaml` | smoke |
| `eval.response_errors`, `eval.refine` (candidate student, exact) | `student_response` → `response_errors`, `refined_response` | deterministic (real student answers, errors against the one correct answer) | `eval_student.yaml` | smoke |
| `eval.response_errors` (route `student_teacher`) | `student_response` → `student_assessment` | teacher (verdict, localized errors, feedback, minimal correction) | `eval_student_teacher.yaml` | smoke |
| `eval.refine` (route `student_teacher`) | `refine_from_assessment` → `assessed_refinement` | projection of the assessment | `eval_student_teacher.yaml` | smoke |
| `eval.claim_alignment` | `alignment_from_verbalized` → `alignment_verifier` | hybrid (construction from verbalized claims + blind teacher alignment) | `eval_claim_alignment.yaml` | production config `prod_claim_alignment.yaml` |
| `eval.pairwise_compare` | `student_pair` → `pairwise_labels` | deterministic (real student answers; exact errors, requirement checks) | `eval_pairwise.yaml` | smoke (production needs candidates from a real student-train split) |

Inputs and targets:

| Task | Input | Target |
|---|---|---|
| `eval.response_errors` | a request (instruction and input) and a response | errors: `typ`, `uryvek` (erroneous text), `spravne`; none for a correct response |
| `eval.refine` | request, response, optional feedback naming the errors | the corrected response |
| `eval.instruction_compliance` | request, response, requirement clauses quoted from the request | splněno / nesplněno per requirement |
| `ext.atomic_claims` | a passage | standalone claims with kind (fakt / názor / předpoklad), explicitness, source sentence, optional triple |
| `sem.claim_verify` | a claim and 1–3 passages | podporováno / vyvráceno / nedostatek informací with quoted evidence |
| `sem.nli` | a premise (1–3 sentences) and a hypothesis | vyplývá / je v rozporu / nelze určit |
| `ext.statements` | a passage | the sentences stating facts / opinions |
| `gen.data_to_text` (claims) | a fact list | the text, one sentence per fact |
| `eval.claim_coverage` | reference claims and a text | obsaženo / chybí / v rozporu per claim |
| `eval.citation_check` | two sources and sentences each citing one | doloženo / jiný zdroj / v rozporu / nepodloženo per sentence |
| `sem.shared_unique` | passage (A) and text (B) | the shared claims / the claims only B states |
| `sum.faithfulness_check` | a source passage and a summary with 0–3 injected errors | records typ (zkresleno / přidáno / vynecháno), uryvek, v_textu |
| `sem.version_diff` | version A (period passage) and B (its modernization) with 0–4 differences | records A, B |
| `tr.error_detect` | source (teacher's en / de translation) and a Czech translation with 0–3 errors | text_edit: the original Czech passage |
| `sem.paraphrase_identify` | text_a (a source span) and text_b | parafráze / není parafráze; the differing property as the reason |
| `sem.assertion_status` | a passage (1–6 sentences) and 1–5 numbered statements | one of six statuses per statement |
| `eval.claim_alignment` | reference claims A1.. and statements B1.. (sentences of one text) | per statement: výrok, vztah (shoda / částečná shoda / rozpor / navíc), odpovídá (claim ids); uncovered claims as chybí |
| `eval.pairwise_compare` | request, responses A and B, criteria k1.. | per criterion: A, B (splněno / nesplněno), chyby_A, chyby_B (localized errors) |

## Flawed responses (`eval.response_errors`, `eval.refine`)

`responses.py`. The sampler takes an accepted record of `from_runs` (optionally `from_tasks`),
presents it with the #24 presenter exactly as a training example (the request is the user message,
the correct answer the rendered canonical target), and perturbs the answer. Spec keys: `from_runs`
(required), `from_tasks`, `format_share` (share of format errors, default 0.25), `max_words`
(request + response, default 700); parameter `n_errors` (catalogue 0–3, not stated to the student).
A `from_runs` entry may contain environment variables (`$CZECH_CORPUS_DATA/generation/prod-local`);
an unset variable or a directory without `records.jsonl` is an error, here and for the
second-annotation and verbalized-claim samplers, so a typo cannot silently give no upstream
records.

The instance keeps the upstream sources (exclusions apply as usual). The response's `derived` entry
records the upstream record (id, task, method, model, mode, fingerprint), the correct answer, the
rendering, the ops and the error records with offsets.

**Content errors** are chosen on the canonical target (keyed by canonical ids, offsets or token
indices, so ops commute) and re-rendered in the same rendering:

| Target type | Ops |
|---|---|
| labels | another label (ordered sets: ≥ `ordinal_gap` places off) |
| ordering | an item missing; a swap only when the order is unique |
| ranking | a swap of passages ≥ `grade_gap` grades apart |
| item_selection | another identifier; a selection where there is none |
| spans | a wrong label; a span cut short (no dropped or added spans) |
| text_edit | a correction left out; a wrong correction; a correct word changed |
| token_annotation | a wrong lemma, UPOS (confusable tag) or feature |
| text_list | an item repeated; an item missing only for exhaustive lists |
| text | a source number changed to one the source lacks |
| segmentation | a boundary missing; a boundary added |

**Per-task policy** (`POLICY` in `responses.py`): only op kinds that are errors for that task.

| Upstream | Content errors |
|---|---|
| corr.diacritics_restore, ocr_correct, punctuation_restore, spelling_correct, whitespace_hyphenation | correction left out, wrong correction, correct word changed |
| corr.ocr_flag | flag missing, correct word flagged |
| morph.lemmatize / pos_tag / feature_identify | wrong lemma / UPOS / feature |
| seg.split | merged or split sentence |
| seg.reorder | item missing (no swaps) |
| seg.intruder | wrong intruder; an intruder where there is none |
| cls.period_estimate | label ≥ 2 places off |
| ext.ner | wrong type; entity cut short |
| ret.rerank | swap ≥ 2 grades apart |
| ret.query_generate | repeated query |
| hist.modernize, sum.abstractive, tr.translate | changed number |

Other tasks get format errors only. Silver upstream records (teacher, hybrid, tool) are limited to
`SILVER_OPS` (changed number, wrong type, cut span, cross-grade swap, repeated item), which are
wrong whatever the teacher missed.

**Format errors** on the rendered answer: unclosed JSON (JSON renderings); a preamble or closing
commentary only when the selected format clause demands the answer alone (`perturb.bare_clause`:
"a nic jiného", "bez komentáře", ...).

**Localization** (`perturb.localize`): a word/punctuation diff between correct and flawed answers,
attributed per perturbation. `uryvek` is verbatim (null for a missing item; widened to its JSON
object or line when ambiguous); `spravne` is null when text should be removed. Applying the stored
replacements to the response gives the correct answer exactly. Instances whose errors touch or
cannot be told apart are redrawn; an op that does not apply is skipped. Renderings that change as a
whole when one item changes (segmentation `json_segments` / `numbered_segments`, ordering
`reordered_text` / `renumbered_items`, ranking `reordered_passages`, item_selection `marked_items`)
are not used, for correct and flawed responses alike.

`typ` enum: chybějící údaj, nadbytečný údaj, chybná hodnota, chybné pořadí, chybný identifikátor,
chybný formát, neopravená chyba, nežádoucí změna.

**eval.refine:** the target is the correct answer. `feedback: given` adds one line per error in
fixed Czech templates (some give the fix, some only the place); with `feedback: none` a correct
response is returned unchanged.

## Real student responses (`candidate: student`)

`student.py`, `scripts/student_candidates.py`, `scripts/calibrate_assessment.py`. The perturbation
routes above only ever show the canonical answer and controlled edits of it. This route shows
what small student models actually answer, so the evaluation and correction data contain
realistic errors, correct answers worded by a student and valid alternatives.

**Candidates.** `student_candidates.py prompts` takes accepted records of training runs on the
train split, a stratified sample per task, and presents each exactly as `responses.py` does (a
localizable rendering; seed and epoch recorded). Only records of the actual student-train
partition are used: `--train-split` (required) names the split directory of `czech-train split`
(#135: `split.json`, `train.jsonl`, `validation.jsonl`, `validation_new.jsonl`) or its
`train.jsonl`. Every source of a record (main, context and auxiliary inputs) and of a
demonstration of its presented example must have its split key (component without the `base:`
prefix, as `czech_train.data.unit_key`) among the sources of `train.jsonl`, and neither its key nor
its document may occur in a validation file; a `split.json` with an unclean audit is refused.
Held-out compositions and held-out evaluation runs are refused through the shared guard
(`czech_gen.heldout.training_problem`); benchmark documents are excluded by the upstream runs'
`exclusions`. Each prompt row records the split files read and their sha256 (`train_split`).
`student_candidates.py generate` (the
vLLM environment) lets every student answer every request with its training chat template
(`apply_chat_template(..., enable_thinking=False)`, then tokenized without special tokens, as in
`scripts/fluency_eval.py`). A candidate row keeps the request, the correct answer, the rendering,
the presentation seed/epoch and version, the train-split provenance, the model, its path and a
checkpoint fingerprint (config, tokenizer config, weight file names, sizes and first/last MiB), the
decoding settings, the chat template, the output, the finish reason and the token counts. A cached
row is reused only when its checkpoint, decoding settings, chat template, request and train split
match the current run; any mismatch stops `generate` (write to a new directory). The
`student_response` sampler re-presents the upstream record and refuses a candidate whose request,
correct answer or rendering no longer match, a record the held-out guard refuses, and in production
mode a candidate without train-split and checkpoint/decoding provenance. The
response's `derived` entry is `generator: student`, `method: student_model`, with the student
information and the upstream record. Parameters `candidate: student` and `error_scheme` (exact |
semantic) mark these records (catalogue defaults: perturbation, exact). Spec keys: `from_runs`,
`candidates`, `assess` (exact | semantic), optional `models`, `decoding`, `max_errors` (default 5),
`max_words` (default 900), `prefer_flawed` (take a student answer with errors when one of the
document's candidates has some).

**Exact assessment** (`assess: exact`, error_scheme exact). Only upstream tasks with one correct
answer and a gold target (`EXACT`: synthetic corrections, selections, segmentation, UD-derived
morphology and syntax, metadata, format conversion, record operations; not seg.reorder,
corr.grammar_correct, morph.agreement_transform (assessed semantically), ext.text_diff (a change can
be divided into hunks in more than one way), gen.infill, query rewriting or rule-based extraction
that may be incomplete). Before any diff the answers are compared by meaning (`canonical`): parsed
JSON with key order and layout ignored, markdown table cells, an unordered selection (item_selection,
seg.unit_align pairs) as a set, text with runs of spaces (also no-break) and spaces at line ends
normalised (not for corr.whitespace_hyphenation, seg.split, seg.structure_restore, where whitespace
is the answer). An equivalent rendering is not an error, but not the canonical text either, so the
candidate is not used; nor is one where object keys or selected items both answers share are in
another order and other differences exist (a token diff would report the valid reordering as
errors). Free correction tasks (`FREE_EDIT`: corr.spelling_correct, corr.ocr_correct,
corr.punctuation_restore, corr.artifact_cleanup), whose input may hold real errors the gold keeps,
are assessed only in the corrected-text rendering, and a candidate that changes text the gold keeps
from the input (a possibly valid alternative correction) is not used. On the third-campaign
candidates this removes 50 corrected-text answers (31 of corr.punctuation_restore) and the
other renderings of these tasks. The student's answer is compared with the correct one by units: words for running
text, single labels, identifiers and one JSON object; lines for other multi-line answers and
labels; objects for JSON arrays of objects. Each differing region is one error (regions separated
only by a space, or within a line by up to three non-word characters, are merged, so "1900–1944"
is one label). Types:

| Situation | `typ` |
|---|---|
| correction task in the corrected-text rendering: the student keeps the input's text where a correction is needed | neopravená chyba |
| ... changes text that the correct answer keeps from the input | nežádoucí změna |
| ... any other differing correction | chybná hodnota |
| text only in the response / only in the correct answer / in both | nadbytečný údaj / chybějící údaj / chybná hodnota |
| another item identifier (item_selection) | chybný identifikátor |
| only JSON brackets, quotes or commas; commentary around an answer the format clause wants alone | chybný formát |

Localization is `perturb.localize` (word units) or whole units, so undoing the records gives the
correct answer and the existing generators and checks (`check_errors`) apply unchanged. Not used:
more than `max_errors` errors, errors that touch or cannot be told apart, an error quoting more than
40 words, commentary that the request allows (its correction would not be the canonical answer),
an empty answer. An answer equal to the correct one is an error-free record.

**Teacher assessment** (`assess: semantic`, route `student_teacher`). Free-text upstream tasks
(`SEMANTIC`: sum.abstractive, sum.structured, sum.title, rw.simplify, rw.shorten, rw.paraphrase,
rw.register_transfer, hist.modernize, ret.grounded_answer, sem.multi_passage_qa,
gen.question_for_answer) whose sources all have `redistribution: allowed` (the sampler refuses any
other record, so nothing else reaches a hosted teacher). One call (`student_assessment`, prompt
`student-assess-2`) gets the request, the response and the upstream answer as a non-binding
reference, and returns a verdict (correct / flawed / unusable), up to 6 errors (type, verbatim
quote, fix, one Czech feedback sentence) and the corrected response. Types: unsupported →
nepodložené tvrzení, contradiction → rozpor se zdrojem, omission → chybějící údaj, meaning_shift →
posun významu, scope → mimo zadání, extra → nadbytečný údaj, format → chybný formát, language →
jazyková chyba. The prompt says that valid alternatives (other wording, another valid selection, a
shorter adequate answer, details only the reference has) are not errors. Checks (Reject and retry
with the reason): every quote verbatim and unique (whitespace-tolerant), quotes not overlapping,
verdict consistent with the errors, feedback present; the corrected response is **built in code**
from the quote → fix replacements; an omission's insertion is taken from the teacher's corrected
text, which may differ from the replacements only by insertions; the result may not contain a
new repeated word, space before punctuation or conjunction before punctuation (a fix that does not
fit its quote). The target is the records (`typ`, `uryvek`, `spravne`) plus the `assessment`.
The route is smoke-only until calibrated: the generator refuses production records. A "correct"
(no error) verdict has no independent check (no exact answer exists for these tasks), so the
assessment marks it `uncertain: true`; there is no second judge per record.

**Refinement projection** (`eval.refine`, route `student_teacher`, `from_task:
eval.response_errors`): the corrected response (flawed), the response itself (correct; feedback
none only; only with `include_uncertain: true`, since the verdict is uncertain), or the canonical
upstream answer (unusable: no local fix exists). With feedback given,
the feedback is the teacher's sentences, one per error. Silver, `n_errors` = the teacher's count.

**Presentation.** The error-type clause of eval.response_errors is chosen per generator
(`_generator`): the exact scheme for `response_errors`, the semantic one for `student_assessment`
(which also says that another correct solution is not an error). The explicit-types seed core is
limited to `response_errors`.

### Smoke run (2026-12-27)

Upstream: a stratified sample of 120 accepted records per task of the v0.3 production runs
`prod3-local`, `prod3-teacher`, `prod3-topup-local`, `prod3-topup-teacher`, `prod3-topup-rag`
(train split; teacher tasks only from allowed sources), copied to `$G/fb36-upstream`. Candidates
(`$G/fb36-candidates`): 50 prompts per task, 52 tasks, 2,600 prompts, answered greedily by three
0.6B students: D (`qwen3-0.6b-prod-v3-lr5e-5-b128-s0/final`, trained on prod-export-v3, which does
not contain these v0.3 records) and the #137 runs A and B (120k-example subsets of prod-export-v4);
7,800 candidates in about 10 minutes on the RTX 4090 (under 16 GB).

Exact tasks: the student answer equals the correct one for 61 % (D), 43 % (A) and 42 % (B) of the
1,600 candidates each. Of all 4,800: 2,334 correct, 1,836 with 1–5 localized errors, 372 with
too many errors, 147 with an error quoting too much, 77 not localizable, 34 with allowed
commentary. Run `$G/fb36-exact` (`eval_student.yaml`): 700 eval.response_errors and 500 eval.refine
records, all accepted, from 32 upstream tasks.

Teacher route, run `$G/fb36-teacher` (`eval_student_teacher.yaml`, Gemma 4 31B through OpenRouter):
450 assessments, 414 accepted, 36 rejected after 3 attempts (10 corrected texts with other changes
than the listed fixes, 6 overlapping quotes, 3 fixes leaving a seam, the rest quotes not verbatim or
not unique); 366 eval.refine projections. Cost $0.16 (557 calls).

Error and verdict distribution, real vs synthetic:

| | real, exact (700 eval.response_errors) | real, teacher (414 assessments) | synthetic `prod-eval` (15,000) |
|---|---:|---:|---:|
| correct responses | 41 % | 22 % (correct), 69 % flawed, 9 % unusable | 34 % |
| errors per flawed response | 1.5 | 1.9 | 1.2 |
| chybná hodnota | 56 % | – | 34 % |
| nadbytečný údaj | 15 % | 1 % | 6 % |
| neopravená chyba | 12 % | – | 9 % |
| chybný identifikátor | 8 % | – | 3 % |
| chybějící údaj | 5 % | 13 % | 8 % |
| nežádoucí změna | 4 % | – | 12 % |
| chybné pořadí | 0 | – | 3 % |
| chybný formát | 0 | 0 | 26 % |
| jazyková chyba | – | 29 % | – |
| posun významu | – | 21 % | – |
| mimo zadání | – | 17 % | – |
| rozpor se zdrojem | – | 9 % | – |
| nepodložené tvrzení | – | 9 % | – |

(Shares of errors: 640 exact, 602 teacher, 11,908 synthetic.) The students hardly ever break the output
format of these tasks, while a quarter of the synthetic errors are format errors; the real errors
are mostly wrong values and missed or wrong corrections, several per answer, often whole wrong
lines. In free text the students mostly write ungrammatical Czech, shift the meaning of what they
rewrite, ignore the requested register or simplification, and invent or contradict facts. Verdicts
per student: D 43 correct / 89 flawed / 2 unusable, A 23 / 92 / 20, B 25 / 104 / 16.

**Calibration** (`calibrate_assessment.py`, 50 accepted assessments stratified by verdict 15/25/10
and by task; judge Claude Sonnet 5.5 through OpenRouter with the teacher's prompt; Sonnet 5.6 was
unavailable to the account at the time; $0.57): the judge's answer failed the checks in 4 cases
(truncated), so 49 verdicts compare. Verdict agreement 0.88 (Cohen's κ 0.79), correct vs not 0.90.
Teacher → judge: correct→correct 11, correct→flawed 4, flawed→flawed 24, flawed→correct 1,
unusable→unusable 8, unusable→flawed 1. On responses both call flawed or unusable, 41 of the
teacher's 49 errors overlap a judge error (precision 0.84) and 41 of the judge's 56 errors are found
by the teacher (recall 0.73); matched errors have the same type in 78 %. Reading the disagreements:
the judge is right in the four "correct→flawed" cases (an archaic spelling left in a modernization,
a summary that misattributes who stabilizes what, a shortened speech that changes the subject of a
clause, a title that narrows the topic); the one "flawed→correct" is a strict reading of "do not copy
the sentence" by the teacher. So the teacher's errors are mostly real, but it misses subtle meaning
errors: about a quarter of its "correct" verdicts are not, and these records teach accepting a
flawed answer. Records: `$G/fb36-calibration`.

### Teacher assessment with the local teacher and an independent check (2026-12-28)

Run `$G/w2c36-teacher` (`eval_student_teacher.yaml`, now the local production teacher Gemma 4 31B
IT FP8, prompt `student-assess-2`, the same fb36 candidates): 144 assessments, 134 accepted
(10 rejected after 3 attempts: overlapping or non-verbatim quotes, a fix leaving a seam), 118
eval.refine projections. Verdicts 16 correct (12 %), 112 flawed, 6 unusable: the FP8 teacher
says "correct" about half as often as the hosted bf16 Gemma of the pilot (22 %).

Independent check (`calibrate_assessment.py --shares correct=0.32,flawed=0.56,unusable=0.12`,
Claude Haiku 5.5 with the teacher's prompt, $0.02, `$G/w2c36-calibration`): of 50 records 17
judge answers failed the checks (verdict only kept), verdict agreement 0.60 (κ 0.18), correct vs
not 0.73; on responses both call flawed the teacher's errors are 83 % matched (29 of 35), the
judge reports more (recall 0.54) and types agree on only 31 % of matched errors. Teacher →
judge: correct→correct 4, correct→flawed 12, flawed→flawed 25, flawed→correct 1,
unusable→flawed 6. Reading the 12 "correct→flawed" cases: the judge is right in 2 (an obsolete
spelling "spůsobem" left in a mild modernization; a summary that gives the lips the role of the
teeth), 2 have no usable judge answer, and the other 8 are nitpicks or wrong (word order of a
generated question, the choice of distractors, an abridged but faithful summary item). So about
2–3 of the 16 "correct" verdicts are wrong, the same picture as the Sonnet calibration (4 of
15). Haiku is too noisy (κ 0.18, a third of its answers unusable) to serve as the per-record
second check of "correct" verdicts. **Decision:** the semantic route stays smoke-only; "correct"
verdicts stay `uncertain` and are not projected to eval.refine. Releasing it needs a stronger
second check for no-error verdicts, which belongs to the #142 judge comparison (this route's
prompt `student-assess-2` should be in its inventory).

## Instruction compliance (`eval.instruction_compliance`)

`compliance.py`, sharing the upstream sampler of `responses.py`. Requirements are the composed
clauses a program can check and that apply to the request; each is verbatim in the request and is
identified by its clause (`format`, `empty`, `stated.<index>`), so two clauses on one parameter are
two requirements.

| Requirement | Labelled when | Met when | Violation |
|---|---|---|---|
| format | a format clause is present | the #3 format check passes; no commentary if the clause asks for the answer alone | another offered rendering that fails the check; unclosed JSON; commentary |
| empty | target empty and the empty-answer clause present | the prescribed answer | a prose sentence instead (not with JSON) |
| n_queries | stated (text_list) | exactly that many items | one item fewer |
| length | one_sentence, 2-3_sentences, max_N_words | the answer text fits | whole source sentences appended past the limit, re-rendered |
| keep_line_breaks | true | as many line breaks as the correct answer | ≥ 2 line breaks joined |

Other clauses (audience, style, label sets, ...) are not labelled. `n_violations` is 0–2. Every
requirement is checked on the final response **and** on the correct answer: an upstream answer that
fails one is not used, and a response must break exactly the intended requirements (side effects
cause a redraw). The labels are these check results; `per_item_lines` is the default rendering.
Most requests have only the format requirement, so 2 violations are rarely realized.

## Atomic claims and their verification

`claims.py`. **One teacher call per passage** (numbered sentences) gives the annotation
(`ext.atomic_claims`, stored as `annotation`):
- **Claims** (≤ 12, distinct): standalone Czech sentences with pronouns resolved and negation,
  modality, conditions and attribution kept; kind, explicit / inferred, sentence number, optional
  subject / relation / object, and `also` (further evidence sentences). `doklad` is the source text
  from the first to the last evidence sentence.
- **Contradictions:** up to 3 minimal edits of explicit claims, typed negation, quantity, name,
  date, temporal or modality.
- **Unstated claims:** plausible claims about the passage's entities that it neither states nor
  contradicts.

Gates: valid sentence numbers (invalid `also` dropped), no foreign script (retried). Claims over 45
words get a note. Items dropped with a note: a contradiction changing more than 6 words, a quantity
or date edit using a number of the claim's sentence, an unstated claim repeating a claim.

**Derived tasks** (no further claim call):
- **`sem.claim_verify`:** `claim_kind` picks a claim (supported), an edit (refuted) or an unstated
  claim (not enough info); passages = the annotated passage plus `n_passages − 1` BM25 neighbours
  from other split components (`retrieval_docs` passages), seeded order.
- **`sem.nli`:** the hypothesis is a claim, edit or unstated claim; the premise is 1–3 sentences
  containing all its evidence sentences; `perturbation` records the change type. The whole passage
  is a `context` source of the hypothesis, never shown.
- **`ext.statements`:** only passages with both fact and opinion sentences; opinion = a sentence
  stating an explicit opinion claim, fact = one stating explicit fact claims only. Silver
  projection (`upstream` names the annotation).

**Blind verification.** The construction is only a sampling intention (a cut premise or a BM25
distractor can change the answer), so `claim_verifier` (verdict with evidence quotes anchored
verbatim) and `nli_verifier` label each item without seeing the construction. A claim more certain
than the text is "not enough info" / neutral. `label_from` chooses the target:
- `verifier` (default, used in production): the blind verdict is the silver label;
- `agreement`: only items where verdict = construction are kept, others skipped; modality edits are
  not used.

Both `construction` and `verifier` are stored. In the smoke run 10 % of items disagreed, and on
reading the verifier was right or defensible in 6 of 8, which motivated `label_from: verifier`.

### Second verifier

`second.py`, `eval_claims_second_verifier.yaml`. A different model (Qwen3.5-397B-A17B, Apache 2.0,
via OpenRouter) re-verifies accepted `sem.claim_verify` / `sem.nli` records of `from_runs` blind,
with the same prompts. The first verdict is kept in `strata.first_verifier`, never shown. A record
is kept only if both agree (label and evidence are the first verifier's; `second_verifier` and
`second_evidence` stored); disagreement is skipped. Validation rejects a second verifier equal to
the first model. `max_per_component` is set high so the upstream records decide coverage. Smoke:
77 of 79 agreed.

## Verbalized claim subsets

`verbalized.py`, `eval_claims_verbalized.yaml`. From an accepted annotation of `from_runs`:
- **Plan** (`claims_to_facts`, `gen.data_to_text` route `claims`): 2–6 explicit fact claims (kept),
  0–2 unstated claims and 0–1 contradicting edit of a claim not kept (no modality edits), shuffled
  into a fact list; unused explicit facts are `left_out`.
- **Verbalization** (`facts_verbalizer`): one sentence per fact; each sentence has exactly its
  fact's numbers, no foreign script. Target: text plus sentence-to-fact map. No meaning check.
- **`eval.claim_coverage`:** reference claims = kept (obsaženo), edited (v rozporu), 0–3 left out
  (chybí).
- **`eval.citation_check`:** sentences end with [A] / [B]; one source is the passage, the other a
  random passage of another document and component (≤ 20 tries, else skip). Kept facts cite the
  passage (doloženo) or, 0–2, the other source (jiný zdroj); the edit cites the passage (v rozporu);
  unstated claims cite either (nepodloženo). Labels per sentence (`items_field: sentences`).
- **`sem.shared_unique`** (plans without an edit): `shared` = kept claims in A's order;
  `unique_to_b` = unstated claims in B's order. `unique_to_a` / `missing_in_b` are not generated
  (the annotation is not exhaustive).

## Injected factual errors

`injected.py`, `eval_injected.yaml`. Each task reads accepted outputs of an upstream teacher task of
the same run (`from_task`) and changes a few facts in code; edits are recorded in `derived` and the
input and target are recomputed (`rechecked`). Records are silver: the upstream output may already
differ from its source.

| Change | How | Quoted as |
|---|---|---|
| number, date | a whole digit group becomes a number absent from both texts (`perturb.change_number`); a day before a month stays 1–28 | number with the next word, or year with the preceding one |
| negation | a verb of a short table flipped; never "je" / "má", never with a negative pronoun or "ani" | verb with the next word |
| modality | a certainty word (zřejmě, údajně, ...) after an affirmative table verb | "byl zřejmě zvolen" |
| added sentence | a 6–30-word sentence of another document's output (other component), no shared number, < 20 % shared content words; most similar of 40 | the sentence |
| omitted sentence | one sentence of a text with ≥ 2 | the sentence |

- **`sum.faithfulness_check`** (from `sum.abstractive`): zkresleno (number, date, negation;
  `v_textu` = the original wording, unique in the source), přidáno, and with `check_omissions`
  vynecháno (quoted by the most similar source sentence). Omissions are off in `eval_injected.yaml`:
  the teacher summary may already omit essentials. No modality changes.
- **`sem.version_diff`** (from `hist.modernize`): B's wording of a change must occur once in both
  versions; an omitted sentence is paired by index only when both have equally many sentences and
  the pair is similar (ratio ≥ 0.6).
- **`tr.error_detect`** (from `tr.translate` cs-en, cs-de): back-translation, as CzEng is unavailable
  and WMT is benchmark-only. The source is the teacher's translation; the text to check is the
  original Czech with errors (number changed to one the source contradicts, negation, omission).
  The target is the original passage; an omission is restored by an insertion after the preceding
  token.

Not covered: entity and role swaps, word sense, false friends.

## Paraphrase identification (`sem.paraphrase_identify`)

`paraphrase.py`, `eval_paraphrase.yaml`. Binary mode only; labels are known by construction and
confirmed by one blind teacher call. A derived task over accepted records (`from_task:
[rw.paraphrase, ext.atomic_claims]`, also through `upstream_runs`):

| Route | Positive (parafráze) | Negatives (není parafráze) |
|---|---|---|
| `rewrite` (from `rw.paraphrase`) | the teacher's paraphrase of the whole passage (6–80 words), or 1–3 sentences paired by position when the sentence count was kept (equal numbers, every sentence overlapping its counterpart most, word ratio 0.6–1.6) | one edit of the paraphrase with the primitives above: negation, number (quantity), date, modality |
| `claims` (from `ext.atomic_claims`) | an explicit claim that is the only claim of its sentence, its evidence the whole sentence, not verbatim | the claims teacher's contradicting edits of that claim (negation, quantity, name, date, temporal, modality) |
| both | | `topic_neighbour`: the next or previous 1–3 sentences of the same paragraph sharing a content word (< 50 % overlap) |

text_a is always a verbatim source span; text_b is a recorded `generated` field (the upstream
output, the edits) or, for `topic_neighbour`, an extracted span (role distractor). Pairs are
dropped when text_a is no standalone sentence (a fragment, a heading) or text_b says more than
text_a: a capitalized word or an added source ("autor", "podle") whose stem text_a lacks (claims
often name their subject from the context), more than two new content stems for claims. The
construction is recomputed: the recorded edits applied to the upstream wording must give text_b.

A construction does not guarantee the meaning (a teacher paraphrase may omit or change something,
a claim need not carry the whole sentence, a neighbouring passage may say the same), so
`paraphrase_verifier` sends the displayed pair alone to the teacher, which answers for each
direction whether the other text conveys everything (yes / no / unclear; typos and style
ignored). Both yes: equivalent; any no: non-equivalent; otherwise ambiguous. The record is kept
only when the verdict equals the constructed label; disagreements and ambiguous answers are
skipped, never retried towards the label. Records are silver (`generation.label_quality`) and
name the upstream record (`generation.upstream`); the answers are in `target.verifier`. The target keeps a reason (`explanation`) that names the property and quotes text_b's
changed wording; `label_with_reason` is not presented yet (no format clauses).
Not generated: the graded mode (instruction seed 1, excluded), entity and role swaps.

## Assertion status (`sem.assertion_status`)

`assertion.py`, `eval_assertion.yaml`. The catalogue's cue-rule route; the teacher is a blind
labeller that must agree with the rules (`label_from: agreement`, the default; `verifier` takes
its labels and keeps the construction as a diagnostic).

| Status | Rule (exactly one cue in the sentence, regular expressions) | Statement |
|---|---|---|
| tvrzení připsané jinému | "X uvedl / řekl / tvrdí ..., že Y."; "Y, řekl X."; prý / údajně | Y; the sentence without the word |
| pouze možnost | one of možná, pravděpodobně, zřejmě, snad, nejspíš(e), patrně; "Je možné / pravděpodobné, že Y." | the sentence without the word; Y |
| pouze podmínka nebo předpoklad | "Pokud / Jestliže / Jestli X, (pak) Y."; "Y, pokud X." (Y in the indicative, affirmative) | Y |
| text to popírá | one negated verb of the table above (no negated modals, no contrast "ale / nýbrž / jen", no "zatím / dosud") | the affirmative sentence |
| text to tvrdí | no cue at all (no negation, hedge, condition, conditional mood, modal, attribution, quotation) | the sentence |
| názor | no rule: the teacher's "opinion" for an asserted sentence is a disagreement | |

Sentences are not used when they are questions, contain quotations, start a clause with a verb,
clitic or a discourse word (A, Ale, To, On ...), speak in the first or second person, or end in a
short reporting tag. The hedge / negation must lie before the first comma (not in a relative
clause). Each statement is a `replace_spans` transform of its source span, so instance validation
recomputes it; the generator re-runs the rules on the source sentence. A passage is 1–6 sentences
of one paragraph with at least one cued statement (or, at `plain_share`, only asserted ones);
`n_statements` is fixed to the number found (≤ the configured one). With one statement and
agreement, the target keeps a reason naming the cue (not presented yet, as above). Not generated: "názor" constructions, minimal pairs,
teacher-written statements of multi-cue clauses, the UD-parse route.

## Claim alignment (`eval.claim_alignment`)

`alignment.py`, `eval_claim_alignment.yaml` (trial), `prod_claim_alignment.yaml` (production).
Claims written differently are aligned with known relations: an accepted verbalization
(gen.data_to_text, route claims, a record of `from_runs`) is a short text whose every sentence the
teacher wrote from one known fact of a claim annotation of a real passage. The reference claims
(A1, A2, ... in passage order) are the kept claims, the original of the edited claim and 0–3
left-out claims; the statements (B1, B2, ... in text order) are the sentences.

| Relation | Construction |
|---|---|
| shoda | a kept claim's sentence; two adjacent kept sentences joined into one statement (the same as both claims together: decomposition is not unique) |
| částečná shoda | a kept and an unstated sentence joined (the statement says more); two kept claims joined into one reference statement while only the first one's sentence stays (the dropped sentence must be the text's last, so no later sentence refers to it) |
| rozpor | the contradicting edit's sentence against its original claim |
| navíc | an unstated claim's sentence (information no claim has; absence is not contradiction) |
| chybí | a reference claim no statement states, fully or in part (left-out claims) |

Target: one record per statement in order (`výrok`, `vztah`, `odpovídá`: claim ids), then one per
uncovered claim (`chybí`, no ids); JSON only (the id lists do not fit the line rendering). Spec:
`merges` (weights of 0–2 joins), `missing` (weights of 0–3 left-out claims shown). The relations
are recomputed from the construction (sentence indices per statement, claim indices per
reference statement, the facts of the sentences), and the shown texts must be the construction's.

The construction is a sampling intention (the verbalization is checked for numbers only, claims of
one passage overlap, a joined sentence may lean on a dropped one), so `alignment_verifier`
(prompt `align-verify-1`) aligns the displayed lists blind (same / partial / conflict / new /
unclear per statement, with claim ids); the record is kept only when every statement agrees.
Disagreements and "unclear" are skipped, never retried. Silver; `generation.upstream` names the
verbalization, `derived` the verbalization and the annotation.

**Trial** (`$G/w2c36-align`, 300 instances from prod2-derived, local Gemma 4 31B FP8): 268 accepted
(89 %), 32 skipped (mostly shoda vs částečná shoda, a few verbalized edits the verifier reads as
the original claim, a left-out claim the verifier finds stated). Relations of the accepted:
shoda 716 (93 of them with two claims), chybí 377, navíc 148, rozpor 130, částečná shoda 86; 0–2
joins in 119 / 112 / 37 records; 2–8 statements. Teacher calls: 300 (+ retries), no cost.
**Independent check** (`scripts/calibrate_alignment.py`, Claude Haiku 5.5 with the same blind
prompt on all 177 accepted allowed-source records, $0.03, `$G/w2c36-align-judge`): 85 % of the
statements (and uncovered claims) get the same relation and ids, 46 % of whole records; by target
relation chybí 0.95, rozpor 0.94, navíc 0.94, shoda 0.81, částečná shoda 0.57. Most disagreements
are shoda → částečná shoda (81): reading them, the judge marks a statement partial when it uses
a pronoun or "zde" for the subject named in the claim, or a near-synonym; the construction is
right in these. A few are real: a verbalization that turned "oxid měďný" into "oxid měďnatý"
(the judge says conflict). So rozpor / navíc / chybí labels are reliable, and the shoda /
částečná shoda boundary carries some silver noise.

## Pairwise comparison under criteria (`eval.pairwise_compare`)

`pairwise.py`, `eval_pairwise.yaml`. Two responses to the same presented request: answers of two
different students (the candidate file of `student_candidates.py`), or a student answer and the
correct answer (`with_correct`, default 0.15); A/B order random. The user names 1–4 criteria and
only those are judged, for A and B separately, with the errors that break each:

| Criterion | When | Errors |
|---|---|---|
| správnost | upstream task with one correct answer (`student.EXACT`, gold upstream) | every content error of the exact assessment |
| úplnost | as above | chybějící údaj, neopravená chyba, chybná hodnota, chybný identifikátor |
| přesnost | as above | nadbytečný údaj, nežádoucí změna, chybná hodnota, chybný identifikátor |
| a requirement clause (format, empty answer, number of items, length, line breaks) | quoted verbatim from the request (`compliance.requirements`), the correct answer meets it | the format errors of the exact assessment, else a phrase ("2 věty", "2 položky místo 3") |

Errors are written „úryvek“ → „oprava“, „úryvek“ navíc or chybí „text“. An equivalent rendering of
the correct answer (key order, spacing, a set in another order) meets the content criteria (a
differently worded valid answer); limits are met by shorter answers. Free-text upstream tasks get
requirement criteria only. Spec: `prefer_different` (share of instances that take a pair whose
results differ, default 0.7), `ties` (share of all-met pairs kept, default 0.3), `content`
(weights of 0–2 content criteria), and the student_response keys. The generator recomputes the
target: the recorded errors must undo each response to the correct answer (or the response is an
equivalent rendering), requirement checks are re-run (the format check's stored result must agree
with the format errors). In production the sampler and the generator refuse candidates without
train-split and checkpoint provenance, so the route needs candidates generated from a real
student-train split (#143 split manifest at export time).

**Trial** (`$G/w2c36-pairwise2`, fb36 candidates of D, A, B): 515 records, all accepted; 45 upstream
tasks, 368 with content criteria; outcomes a_better 143, b_better 133, tie_both_meet 131,
tie_both_fail 107, mixed 1; criteria format 330 (both met in 292), správnost 150, úplnost 138,
přesnost 125, length 16, empty 9, line breaks 2; 90 pairs with the correct answer. A first trial
without `ties` gave 51 % all-met ties, almost all a format clause both students keep.

## Filtering generated records with a local judge

Three teacher routes are too weak to export unfiltered: `rw.paraphrase`, `rw.simplify` and
`gen.question_for_answer` ([next-steps.md](experiments/142/next-steps.md)). `scripts/judge_filter.py` sends their
accepted records to a local judge and lists the ones to leave out. The judge sees the teacher's instructions and
its final answer, one record per request, in the prompt of the local-judge trial.

```bash
G=$CZECH_CORPUS_DATA/generation; T="rw.paraphrase rw.simplify gen.question_for_answer"
uv run python scripts/judge_filter.py run $G/prod4-teacher-66 --task $T --out $G/prod5-judge/new.jsonl \
    --base-url http://127.0.0.1:8021/v1 --model Qwen/Qwen3.5-122B-A10B-FP8
uv run python scripts/judge_filter.py drop $G/prod5-judge/new.jsonl $G/prod4-teacher-66 --task $T \
    --out $G/prod5-judge/drop_new.json      # {record id: reason}, for drop_records of the export
```

A record is kept if the judge calls it usable and scores it at least 5 (paraphrase) or 4 (the other two).
Repeating the `run` command continues an interrupted run. `drop` stops if a record has no verdict yet. Only a
server on this machine is accepted as the judge, and the verdict files stay under `$CZECH_CORPUS_DATA`.

## Checks and presentation

On top of the common record checks ([generation.md](generation.md#validation)):
- undoing the recorded errors gives the correct answer; every `uryvek` lies in its region; the
  error count is `n_errors` and types are from the enum;
- compliance: the broken requirements are exactly the recorded violations, the correct answer meets
  all, every requirement is verbatim in the request;
- targets are recomputed from the instance (`rechecked`);
- **a production record needs a production upstream record**; smoke upstream records are filtered
  before sampling in production runs.

Presentation (`tasks/presentation/tasks.yaml`): input kinds `request`, `response`, `feedback`,
`requirements` (labelled items), `claim`, `premise`, `hypothesis`, `data`, `claims`, `sentences`,
`text_a`, `text_b`; `records` renderings fill keys, columns and line template from the record's
fields (`compose.fill_values`, overridable by `fill`); `verdict` format clauses; stated clauses name
the error types, labels and fields; `eval.refine` is partitioned by `feedback`. Cores are catalogue
seeds; no instruction pools yet. Fixture: `tests/fixtures/present/records.jsonl`.

## Running

```bash
C=configs/generation/eval_responses.yaml; D=data/generation/eval-responses
uv run czech-gen sample   --config $C --out $D
uv run czech-gen generate --config $C --out $D
uv run czech-gen validate --config $C --out $D
```

The deterministic configs (`eval_responses*`, `eval_compliance*`) need only accepted upstream runs
(`from_runs`) and no teacher; the claim and injected configs also need `teacher-run`
([teacher_generation.md](teacher_generation.md#running)) before `generate` for the projections.
`eval_claims_second_verifier.yaml` and `eval_claims_verbalized.yaml` read an earlier
`eval_claims_teacher.yaml` run. Production: `prod_eval.yaml` runs after all other production runs.
Tests: `tests/test_eval_{responses,compliance,claims,verbalized,injected,paraphrase,assertion,student,alignment,pairwise}.py`.
`eval_student.yaml` needs the candidate file of `scripts/student_candidates.py`; `eval_student_teacher.yaml`
follows the claims pattern (sample, teacher-run, sample again for the refine projections, generate).

## Limitations

- **Simpler than real errors:** perturbations are regular and local; only the canonical answer and
  its perturbations appear, so another valid answer is never shown. Real student responses
  (`candidate: student`) complement them; only their teacher route shows valid alternatives.
- **Student route:** the exact assessment is only as good as the "one correct answer" assumption
  (equivalent renderings, reorderings and free corrections are skipped, but a segmentation or
  diacritics variant that is also acceptable still counts as an error); answers with
  many errors are dropped, so the hardest failures are under-represented. The teacher route is one
  teacher's silver judgement that misses subtle meaning errors (calibration above) and sees the
  upstream answer, which may bias it towards that answer's content. Pairwise comparison judges
  content only for exact tasks; free text is compared on mechanical requirements only.
- **Claim alignment** uses the composition's own facts (rewordings of one claim, joins); no real
  cross-document pairs, and ambiguous alignments are skipped rather than labelled uncertain.
- **Conservative policy:** omissions in non-exhaustive annotations, plausible reorderings and
  semantic errors of silver tasks are not labelled; free text gets only changed-number content
  errors.
- **Skewed mixture:** error types follow the upstream mixture (correction tasks dominate).
- **Compliance** covers only format, empty answer, count, length and line breaks; commentary
  detection uses the known preamble/epilogue lists.
- **Injected facts are easy to spot:** added sentences come from unrelated documents.
- **Paraphrase pairs inherit the upstream style:** typos of a teacher paraphrase stay in
  positives; meaning changes are filtered only as far as one blind verifier catches them.
- **Assertion status covers clean single-cue sentences** and skews towards asserted and attributed
  statements; most passages have one or two statements.
- **Silver stays silver:** a teacher upstream record makes the record silver. Claim decomposition,
  kinds and sentence labels are one teacher's; the second verifier covers only verification and
  removes only disagreements.
- **Claim data:** inferred claims are rare; the sentence splitter breaks at some abbreviations of
  historical text, so an `ext.statements` answer can be half a sentence; verbalized facts are
  checked for numbers only.
