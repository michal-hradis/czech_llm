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
Tests: `tests/test_eval_{responses,compliance,claims,verbalized,injected,paraphrase,assertion}.py`.

## Limitations

- **Simpler than real errors:** perturbations are regular and local; only the canonical answer and
  its perturbations appear, so another valid answer is never shown. Real model responses judged by a
  teacher are a later route.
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
