# Evaluation, verification and refinement tasks (#36)

Training tasks that teach a small Czech model to judge a response, find its errors and correct
them. They are training-only tasks: there is no benchmark for them, and the frozen bench-0.2 is
unchanged. The roadmap is #33; this document covers what is implemented so far.

| Task | Input | Target | Route |
|---|---|---|---|
| `eval.response_errors` | a task request (instruction and input) and a response | the response's errors: type, the erroneous text of the response, what the correct answer has; none for a correct response | deterministic, from presented records |
| `eval.refine` | the request, a response and optionally feedback that names its errors | the corrected response | deterministic, from presented records |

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

  | Target type | Errors |
  |---|---|
  | labels | another label of the label set (for one item of a per-item target) |
  | ordering | two items swapped; an item missing |
  | ranking | two passages of *different* grades swapped (a same-grade order is a valid alternative, never an error) |
  | item_selection | another identifier or insertion marker; nothing selected (may_be_none); a selection where there is none |
  | spans | a span missing; a wrong label; a span cut short; a span that is not one (a lower-case word) |
  | text_edit | a correction left out (neopravená chyba); a wrong correction; a correct word changed (nežádoucí změna) |
  | token_annotation | a wrong lemma (often the form itself), UPOS (a confusable tag) or feature value |
  | text_list | an item missing; an item repeated |
  | text | a number of the source changed into one the source does not contain |
  | segmentation | a boundary missing; a boundary added inside a segment |

- **Format errors** are applied to the rendered answer: an unclosed JSON array or object; and,
  only when the instruction asks for the answer alone ("pouze", "jen", "nic jiného", JSON), a
  preamble ("Zde je odpověď:") or closing commentary.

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
tried.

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
  production export never takes them.

## Presentation

`tasks/presentation/tasks.yaml` has entries for both tasks:
- input kinds `request`, `response` and `feedback`, with labels in `layouts.yaml`;
- the clauses of the `records` renderings in `formats.yaml`. Their {json_keys}, {columns} and
  {line_template} are filled per task;
- for eval.response_errors, a stated clause that names the error types and fields;
- for eval.refine, a partition by `feedback`.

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
| eval-36-responses | `eval_responses.yaml` | det-22 (15 tasks, production) | production | 60 response_errors, 40 refine; all accepted |
| eval-36-responses-teacher | `eval_responses_teacher.yaml` | teacher-smoke-or, teacher-morph-or (OpenRouter Gemma 4 31B) | smoke | 30 response_errors, 20 refine; all accepted |

Both runs are on v0.2 train with the bench-0.2 exclusions, stored on internal storage
(`data/generation/`). They use no teacher calls and cost nothing; sampling and generation take
about 25 s.

Breakdown of eval-36-responses:

| | eval.response_errors | eval.refine |
|---|---|---|
| n_errors 0 / 1 / 2 | 17 / 28 / 15 | 4 / 29 / 7 |
| feedback given / none | – | 18 / 22 |
| upstream tasks | 14 | 13 |

Errors by type in both tasks:
- chybná hodnota 29;
- nežádoucí změna 30;
- chybný formát 18;
- neopravená chyba 12;
- chybné pořadí 7;
- chybějící údaj 3;
- chybný identifikátor 2.

The teacher-based run adds NER, query, highlight, rerank, summary and translation requests. It
therefore has more nadbytečný údaj and chybějící údaj errors.

## Limitations

- **Simpler than real errors.** Perturbations are simpler and more regular than the errors of
  real models. Real model responses judged by a teacher are the planned complement (a later
  route).
- **Only canonical answers.** Only the canonical answer and its perturbations occur as
  responses. Another valid answer, such as a paraphrased summary or a same-grade order, is never
  shown, so the task does not teach accepting one.
- **Skewed mixture.** The error types follow the upstream mixture. det-22 is mostly correction
  tasks, so nežádoucí změna and chybná hodnota dominate; a mixture over more upstream runs
  balances this.
- **Silver stays silver.** An upstream teacher record makes the record silver: its "correct"
  answer can itself be wrong.
- **Few semantic errors in free text.** The only content error in free text (summaries,
  translations, modernizations) is a changed number. Changed names, negation and omitted claims
  are left to the claim-level tasks.
