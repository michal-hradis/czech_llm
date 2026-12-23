# Evaluation, verification and refinement tasks (#36)

Training data for tasks that teach a small Czech model to judge a response, find its errors and
correct them, and to decompose and verify claims. The `eval.*` and ext.atomic_claims tasks have
no benchmark. sem.claim_verify and sem.nli are benchmark tasks, but these records are training
data only: their sources pass the bench-0.2 exclusions like any other record, and the frozen
benchmark is unchanged. The roadmap is #33; this document covers what is implemented so far.

| Task | Input | Target | Route |
|---|---|---|---|
| `eval.response_errors` | a task request (instruction and input) and a response | the response's errors: type, the erroneous text of the response, what the correct answer has; none for a correct response | deterministic, from presented records |
| `eval.refine` | the request, a response and optionally feedback that names its errors | the corrected response | deterministic, from presented records |
| `ext.atomic_claims` | a passage | standalone minimal claims with kind (fakt / názor / předpoklad), explicitness, source sentence, optional triple | teacher (one annotation per passage) |
| `sem.claim_verify` | a claim and 1–3 passages | podporováno / vyvráceno / nedostatek informací with quoted evidence | from the annotation; blind teacher verification; optional second verifier (another model) |
| `sem.nli` | a premise (1–3 sentences) and a hypothesis | vyplývá / je v rozporu / nelze určit | from the annotation; blind teacher verification; optional second verifier (another model) |
| `ext.statements` (fact, opinion) | a passage | the sentences that state facts / opinions | projection of the annotation |
| `eval.instruction_compliance` | the request, a response, requirement clauses quoted from the request | splněno / nesplněno per requirement | deterministic, from presented records |
| `gen.data_to_text` (route claims) | a fact list: claims of a claim annotation, an unstated claim, a contradicting edit | the text, one sentence per fact, with the fact each sentence states | teacher |
| `eval.claim_coverage` | reference claims and a text | obsaženo / chybí / v rozporu per claim | projection of the verbalization |
| `eval.citation_check` | two sources and the text's sentences, each citing one | doloženo / jiný zdroj / v rozporu / nepodloženo per sentence | projection of the verbalization |
| `sem.shared_unique` (shared, unique_to_b) | the passage (A) and the text (B) | the shared claims / the claims only B states | projection of the verbalization |
| `sum.faithfulness_check` | a source passage and a summary with 0–3 injected errors | records typ (zkresleno / přidáno / vynecháno), uryvek, v_textu | errors injected in code into accepted sum.abstractive summaries |
| `sem.version_diff` | version A (a period passage) and version B (its modernization) with 0–4 injected differences | records A, B | differences injected in code into accepted hist.modernize outputs |
| `tr.error_detect` | a source (the teacher's English or German translation) and a Czech translation with 0–3 injected errors | text_edit: the original Czech passage | back-translation: errors injected in code into the original side of accepted tr.translate records |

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

## Atomic claims and their verification

`czech_gen/evaluation/claims.py`. **One teacher call per passage** produces the reusable
intermediate record, the annotation (`ext.atomic_claims`, stored in the target as `annotation`).
The passage is shown as numbered sentences (the code's splitter), and the teacher returns three
lists.

- **Claims.** Each claim is a standalone Czech sentence: pronouns are resolved; negation,
  modality, conditions and attribution are kept. It carries its kind (fact / opinion /
  assumption), whether it is explicit or inferred, the number of the sentence that states it, and
  optionally subject / relation / object, and `also`: other sentences it needs as evidence (the
  sentence naming the referent of a pronoun, the other premises of an inferred claim). Offsets are
  the code's: the `doklad` of a record is the source text from the first to the last evidence
  sentence, verbatim (one sentence for most claims).
- **Contradictions.** Up to 3 minimal edits of explicit claims that the passage contradicts. Each
  has its change type: negation, quantity, name, date, temporal or modality. A modality edit must
  state the opposite as certain; a mere strengthening ("bude" for "může") is not asked for, and
  modality edits are not used as contradictions when only agreeing items are kept (below).
- **Unstated claims.** Plausible claims about entities of the passage that it neither states nor
  contradicts.

Mechanical checks of the annotation:
- at most 12 distinct claims, each with a valid sentence number (invalid `also` numbers are
  dropped);
- no claim introduces letters of a script the passage does not have. Gemma once wrote a
  Ukrainian word inside a Czech claim; such answers are rejected and retried with feedback. A
  name or quotation in another script that the passage has is fine (the same rule as
  `teacher_ext.common.foreign_letters` of #39, which this task now reuses);
- a claim over 45 words gets a diagnostic note, not a rejection: length is no test of
  atomicity, and qualifiers or attribution must not be dropped to pass a gate.

Mechanical filters on the contradictions and unstated claims, which drop the item with a note
instead of rejecting the answer:
- a contradiction changes at most 6 words of an explicit claim (this selects small edits; it is
  no proof that an edit contradicts the passage: the blind verification decides);
- a quantity or date edit must not use a number that the claim's sentence contains;
- an unstated claim must not repeat a claim.

**Derived tasks.** They reuse the claims and ask the teacher for no claims again:

- **sem.claim_verify** (`claims_to_verify`):
  - `claim_kind` selects a claim (supported), a contradicting edit (refuted) or an unstated
    claim (not enough info);
  - the passages are the annotated passage plus `n_passages − 1` BM25 neighbours of the claim
    from other split components (`retrieval_docs` passages of the selection), in a seeded order.
- **sem.nli** (`claims_to_nli`): the hypothesis is an explicit claim, a contradicting edit or an
  unstated claim. The premise is 1–3 sentences of the passage containing all evidence sentences
  of the hypothesis. `perturbation` records the change type. The hypothesis was written from the
  whole annotated passage (its references resolved there), so that passage is recorded as a
  `context` source (`hypothesis_context`, a generation context of the hypothesis), never shown to
  the student; the verifier sees only the premise.
- **ext.statements**, `statement_type` fact or opinion (`statements_from_claims`):
  - only passages that have both fact and opinion sentences are used, as the catalogue asks;
  - opinion = a sentence stating an explicit opinion claim;
  - fact = a sentence stating explicit fact claims only;
  - a deterministic projection of a non-exhaustive teacher annotation: silver, a `teacher` record
    whose `upstream` names the annotation;
  - the instruction says that only sentences with facts alone count (sentences that also carry
    an opinion or an evaluation are left out), in the stated clause and in the catalogue seed.

**Blind verification.** The construction is a sampling intention, not the truth. Cutting the
premise to 1–3 sentences can turn a supported claim into a neutral one, a BM25 distractor can
bear on the claim, a contradiction may be compatible after all, and an "unstated" claim may follow
from the passage. So the same teacher labels each item without seeing the construction, for the
context actually shown:
- `claim_verifier` gives the verdict with evidence quotes. The quotes are anchored in their
  passages by code, and must be found verbatim;
- `nli_verifier` gives the label. Both prompts say that a claim more certain than the text
  ("will" where the text says "may") is not enough information / neutral, not a contradiction.

The spec's `label_from` chooses the target:
- `verifier` (the default, the production choice): the blind verdict for the shown context is the
  silver label, whatever the construction;
- `agreement`: an optional high-confidence subset: only items whose blind verdict equals the
  construction are kept; the others are *skipped*, never retried towards the construction;
  modality edits are not used as contradictions.

Both the construction and the verdict are recorded in the target (`construction`, `verifier`);
disagreement is a diagnostic. No hypothesis-only baseline gate: the blind verification produces
these targets and their evidence, it is not an extra filter. A second verifier of another model
is an optional later run over these records (below).
### Second verifier

`czech_gen/evaluation/second.py`, run config `configs/generation/eval_claims_second_verifier.yaml`.
A second, different model re-verifies the accepted sem.claim_verify and sem.nli records of an
earlier run, blind, with the same prompts (verify-2, nli-2):

- the `reverify` sampler takes an accepted record of `from_runs` whose primary document is the
  sampled one and makes an instance with the same input, sources and derivations. The first
  verdict, its evidence and its model are kept in the instance's `strata.first_verifier`, never
  shown to the second verifier. `max_per_component` is set high: the upstream records, not the
  sampling order, decide which documents occur;
- `claim_reverifier` / `nli_reverifier` keep a record only when the second verdict equals the
  first. The label and the evidence are the first verifier's (both anchored); the target records
  `verifier`, `second_verifier` and, for claim_verify, the second verifier's own evidence
  (`second_evidence`). A disagreement is skipped, with both verdicts in the reason, never retried;
- validation rejects a record whose second verifier is the first verifier's model.

The second verifier is Qwen3.5-397B-A17B (open weights, Apache 2.0) through OpenRouter, so its
records may be training data.

## Verbalized claim subsets

`czech_gen/evaluation/verbalized.py`, run config `configs/generation/eval_claims_verbalized.yaml`.
The claim annotation of a passage (an accepted ext.atomic_claims record of `from_runs`) gives
facts whose relation to the passage is known: its explicit fact claims (stated), its unstated
claims (neither stated nor contradicted) and its contradicting edits. A plan picks some of them,
a teacher writes a text from the plan, and the derived tasks know what each sentence says
relative to the passage.

- **The plan** (`claims_to_facts`, gen.data_to_text, route claims): 2–6 explicit fact claims
  (kept), 0–2 unstated claims and 0–1 contradicting edit of a claim that is not kept (modality
  edits are not used), shuffled into a fact list (input_format fact_list). The explicit fact
  claims not used are the plan's `left_out`.
- **The verbalization** (`facts_verbalizer`, one call): one sentence per fact, every fact once,
  reworded but with negation, modality, attribution and qualifiers kept. Code checks that each
  sentence has exactly the numbers of its fact and no letters of a foreign script. The target is
  the text and the sentence-to-fact map. Meaning beyond numbers is not checked (no judge).
- **eval.claim_coverage** (`coverage_from_verbalized`): reference claims = the kept claims
  (obsaženo), the claims whose edit the text states (v rozporu) and 0–3 left-out claims (chybí).
- **eval.citation_check** (`citations_from_verbalized`): the text's sentences, each ending with
  the source it cites ([A] / [B]). One source is the passage, the other a random passage of
  another document and split component (not a retrieval neighbour, so that it bears on none of
  the sentences). The eligible documents are indexed once per pool and task; a distractor is
  drawn with at most 20 tries (another component, a passage of the configured length), and a
  record without one is skipped. Kept facts cite the passage (doloženo) or, 0–2 of them, the other source (jiný
  zdroj); the contradicting edit cites the passage (v rozporu); unstated claims cite either
  source (nepodloženo). The labels are per sentence (`items_field: sentences`, fixed ids).
- **sem.shared_unique** (`shared_from_verbalized`, plans without a contradicting edit): A = the
  passage, B = the text. `shared`: the kept claims, in the order of A; `unique_to_b`: the unstated
  claims, in the order of B (possibly none). `unique_to_a` and `missing_in_b` are not generated:
  the annotation is not exhaustive, so what A says beyond B is not known.

The projections ask the teacher nothing more. Presentation: input kinds `data`, `claims`,
`sentences`, `text_a`, `text_b`; a task can now name its `items_field` (eval.citation_check has
two item inputs, the sources and the sentences, and its labels are per sentence), and with
`fixed_ids` the JSON-shape clause shows the displayed ids.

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

The claim tasks add:
- input kinds `claim`, `premise` and `hypothesis`;
- the `verdict` format clauses (verdict_only, verdict_with_evidence, evidence_sources, json);
- stated clauses for the verdict and NLI label names, and for the fields of ext.atomic_claims.

The keys, columns and line template of a `records` rendering come from the record's own fields:
`compose.fill_values`, overridden by a task's `fill`. ext.statements gains a catalogue seed for
`statement_type: fact`, since its other seeds name opinions or two types.

`czech-gen validate` now gives projections their upstream records, as `generate` already did. Before,
re-validating a ret.rerank or ext.statements record that recomputes its target failed.


## Known factual errors in teacher outputs

`czech_gen/evaluation/injected.py`. Three tasks reuse accepted outputs of upstream teacher tasks
of the same run (`from_task`) and change a few facts in code, so the answer needs no teacher or
judge call. The record names its upstream record (`generation.upstream`) and is silver: the
upstream summary, modernization or translation may already differ from its source, and that
difference is not listed.

**The changes** (shared candidates, each with the wording that quotes it):

| Change | How | Wording |
|---|---|---|
| number, date | a whole digit group (not a decimal, a time or part of an identifier) becomes a number that occurs in neither text (`perturb.change_number`); a day before a month stays 1–28; a date is a number before a month name or a year 1000–2100 | the number with the following word ("25 milionů", "3. května") or, for a year, the preceding one ("roce 2019") |
| negation | a verb of a short table flipped (byl → nebyl, jsou → nejsou, není → je, …); never "je" or "má" (also pronouns), never in a sentence with a negative pronoun or "ani" (double negation) | the verb with the following word ("nebyl zvolen") |
| modality | a certainty word (zřejmě, pravděpodobně, údajně, asi, možná) after an affirmative verb of a table, in a sentence with no negation or certainty word | "byl zřejmě zvolen" |
| added sentence | a declarative sentence (6–30 words) of another document's output (another split component), sharing no number and under 20 % of the content words with the texts; of 40 drawn candidates the most similar one | the sentence |
| omitted sentence | one whole sentence of a text with at least two | the sentence |

Edits are a word apart and of distinct kinds where possible. They are recorded in the
instance's `derived` entry (the original text and the edits); the generators recompute the
changed text and the target from them and the upstream record (`rechecked`).

**sum.faithfulness_check** (from sum.abstractive, Czech summaries): zkresleno for a number, date
or negation, with `v_textu` the original wording, which must occur exactly once in the source
(a number alone when only the number does); přidáno for an added sentence; vynecháno (only with
`check_omissions`) for a removed summary sentence, quoted by the source sentence that shares the
largest share (at least half) of its content words. Records follow the summary; omissions come
last. The variant is off in `eval_injected.yaml`: the projection knows the
injected deletion but not whether the teacher summary already left out essential information,
so asking for every omission could mislabel ordinary summarization omissions. Enable it only
for summaries checked against a reference or a list of required facts. Modality changes are not used here (a hedge in a summary is not clearly a distortion).

**sem.version_diff** (from hist.modernize): A is the period passage, B its modernization with
the differences. The B wording of a change must occur exactly once in both versions, so its A
side is the same wording. An omitted sentence is paired with A's sentence of the same index,
only when both versions have as many sentences and the two are similar (character ratio ≥ 0.6).
`kinds` records the kinds used; the catalogue's select now admits fiction and nonfiction (a
modernization keeps the facts of any genre).

**tr.error_detect** (from tr.translate cs-en and cs-de): CzEng is not available and WMT is
benchmark-only, so the route is back-translation: the source is the teacher's translation, the
translation to check is the original Czech passage with errors (a `replace_spans` transform of
its span). A changed number must occur in the source, so the source contradicts it. The target
is the original passage; each edit inverts one error, typed number, negation or omission. An
omitted sentence is restored by an insertion anchored to the preceding token ("korun." →
"korun. Starosta byl zvolen.").

Not covered: entity and role swaps, wrong word sense and false friends (they need agreement fixes
or a teacher), paraphrase pairs for sem.paraphrase_identify (no reliable source of positive
pairs yet: the planned rw.paraphrase teacher route).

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
| eval-36-injected | `eval_injected.yaml` | its own sum.abstractive (56 accepted of 60), hist.modernize (60), tr.translate (60) (OpenRouter Gemma 4 31B) | smoke | 48 faithfulness_check, 46 version_diff, 43 error_detect; all accepted |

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

**eval-36-claims** (`configs/generation/eval_claims_teacher.yaml`): mode smoke, v0.2 train,
bench-0.2 exclusions, seed 36.
- **Teacher:** Gemma 4 31B IT (`google/gemma-4-31b-it`) through OpenRouter
  (`configs/teachers/gemma-4-31b.openrouter.yaml`), non-thinking, temperature 0, 3 attempts.
- **Selection:** news, periodical and encyclopedic passages of 60–180 words, two thirds
  contemporary.

Rerun after the review (annotation prompt claims-2 with evidence sentences, verify-2 / nli-2,
`label_from: verifier`, so every verified item is kept with both labels), enlarged for the
inspection sample the re-review asked for:

| Task | Instances | Accepted | Rejected | Teacher attempts | Cost |
|---|---|---|---|---|---|
| ext.atomic_claims | 55 | 53 (564 claims, 101 with extra evidence sentences) | 2 (a Ukrainian word, 3 attempts) | 65 | $0.042 |
| sem.claim_verify | 40 | 39 | 1 (a quote not verbatim, 3 attempts) | 44 | $0.006 |
| sem.nli | 40 | 40 | – | 40 | $0.002 |
| ext.statements | 12 | 12 | – | 0 (projection) | $0 |

Construction → blind verdict: 71 of 79 agree, **8 disagree (10 %)**.

| | agrees | disagrees |
|---|---|---|
| sem.claim_verify | supported 12, refuted 11, not enough info 12 | not enough info → supported 3, supported → not enough info 1 |
| sem.nli | entailment 13, contradiction 10, neutral 13 | entailment → neutral 3, neutral → entailment 1 |

The 8 disagreements, read one by one:
- **verifier right for the shown context (3):** two NLI hypotheses whose subject ("srpice",
  the book's title) is named only outside the premise, and an "unstated" claim that a BM25
  distractor passage supports (Smetana's salon polkas);
- **construction right (2):** an entailment the verifier missed (a paraphrase of the premise),
  and "Arolsen is in today's Germany", which the verifier took from outside knowledge;
- **borderline (3):** two "unstated" claims the passage arguably implies ("naše ekonomika" as the
  Czech economy; a ministry's goals for future generations), and a claim drawn from a Wikipedia
  category list that the verifier would not accept as stated.

So among the 8 disagreements the verifier's label is right or defensible in 6 and clearly wrong
in 2. These 2 are 2 of 79 items found by adjudicating the *disagreements* only; the agreeing items
were mostly not adjudicated one by one (only spot-checked), so this is not an estimate of the
overall label error rate: an agreeing item can still be wrong when construction and verifier
share a mistake. Both construction and verifier errors occur, which supports keeping the
verifier's verdict as a silver label. Wikipedia category tails still slip
into the passages (one disagreement); a later selection filter can drop them. The contradicting
edits are negation 69, name 20, quantity 20, date 20. The run cost $0.049 (the earlier 30-passage
rerun $0.028).

What the annotations contain:
- **Claims:** 10.6 per passage; 273 facts, 37 opinions, 7 assumptions; only 2 inferred.
- **Contradictions:** negation 39, date 13, name 13, quantity 9, temporal 1.
- **Unstated claims:** 60.
- **Dropped edits:** 14, either too long (7) or with a number the sentence supports (7).

What reading the records showed:

- **Claims.** Most are faithful and standalone, with attribution kept ("Podle představitelů
  Střediska … byla … prakticky ukončena"). Some kind labels are debatable: a fable's "Lev si
  připadá zcela nezranitelný" is labelled a fact. A few claims are clumsy ("Autor navrhuje, zda
  by …").
- **Unstated claims.** They are often world knowledge that the passage does not state
  ("Bělehrad se nachází v Srbsku"). By the task definition (judge only from the passages) this
  is correctly "nedostatek informací".
- **Distractors.** With 4000 retrieval passages the distractors were mostly off-topic. With
  15000 they are more often on the same subject, for example another passage on Moroccan
  fundamentalism or on the same company. They are still easier than same-entity hard negatives.
- **Skipped items.** The blind filter removes some invalid constructions, for example an
  "unstated" area comparison that the passage's numbers do state. It also removes valid items
  the teacher got wrong: an NLI contradiction 1 074 000 → 500 000 investors judged as entailment.
  NLI contradictions survive least often.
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

**eval-36-claims-second** (`configs/generation/eval_claims_second_verifier.yaml`): mode smoke,
upstream eval-36-claims, second verifier Qwen3.5-397B-A17B (`qwen/qwen3.5-397b-a17b`) through
OpenRouter, non-thinking, temperature 0.

| Task | Instances | Accepted (both agree) | Skipped (disagree) | Cost |
|---|---|---|---|---|
| sem.claim_verify | 39 | 38 | 1 (Gemma not enough info, Qwen supported) | |
| sem.nli | 40 | 39 | 1 (Gemma entailment, Qwen neutral) | |
| total | 79 | 77 (97 %) | 2 | $0.032 |

Of the 8 items where Gemma's verdict had overridden the construction, Qwen agreed with Gemma on 6
(3 claim_verify not enough info → supported, 3 NLI entailment → neutral): the overrides were not
a Gemma quirk. The two disagreements and those 6 items are in
`data/generation/eval-36-claims-second/sample.md`. Agreement this high also means the second
verifier removes few items: its value is the check, not a large filter.

**eval-36-verbalized** (`configs/generation/eval_claims_verbalized.yaml`): mode smoke, upstream
eval-36-claims, Gemma 4 31B IT through OpenRouter, temperature 0.

| Task | Records | Labels / content |
|---|---|---|
| gen.data_to_text | 40 accepted (45 attempts) | |
| eval.claim_coverage | 40 accepted | obsaženo 155, chybí 51, v rozporu 13 |
| eval.citation_check | 40 accepted | doloženo 129, jiný zdroj 26, nepodloženo 35, v rozporu 13 |
| sem.shared_unique | 27 accepted (plans without an edit) | shared 14; unique_to_b 13 (4 empty) |

All 147 records are presentable; `czech-gen validate` found no problems. Cost $0.005. Samples:
`data/generation/eval-36-verbalized/sample.md`. Reading the verbalizations: the sentences keep
the facts; a long claim of the annotation can become two sentences in one entry, and an
encyclopedic annotation inherits its claims' clumsiness.

The `claims_to_verify` sampler (version 2) now records the construction's evidence offsets
relative to the passage; version 1 subtracted the passage's document offset a second time
(negative offsets in `derived[].evidence`, a diagnostic field; targets were not affected).

eval-36-injected (v0.2 train): sum.faithfulness_check has 12 records with no error and
changes added 26, date 8, number 7, negation 5, omitted 4; sem.version_diff 12 without a
difference and added_fact 18, omitted_fact 14, negation 12, modality 4, date 3, number 1;
tr.error_detect 13 correct translations and omission 22, negation 20, number 19. Draws that
cannot be realized (3 errors in a short summary without numbers) are replaced by other records,
so higher counts are rarer than configured. Presented examples: `data/generation/eval-36-injected/sample.md`.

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
- **Injected facts are easy to spot.** An added sentence comes from an unrelated document (the
  most similar of a few candidates, still off-topic in a small run), a flipped negation or a
  changed number is a local change. Topically close additions need a retrieval of related
  outputs or a teacher; real summarization and translation errors need judged model outputs.
- **Commentary detection is the known lists.** The format check finds commentary from the
  preamble/epilogue lists the violations use; it is a check of these records, not a general
  detector of chatter.
- **Silver stays silver.** An upstream teacher record makes the record silver: its "correct"
  answer can itself be wrong.
- **Claim tasks are silver.** The decomposition, the kinds and the sentence labels are one
  teacher's (Gemma). The second verifier (Qwen) removes verdicts the two models disagree on, but
  errors both models share remain, and it covers only sem.claim_verify and sem.nli, not the
  annotation itself (ext.atomic_claims, ext.statements).
- **Thin claim-task data.** Inferred claims are rare (2 of 317). The smoke run has too few NLI
  contradictions and opinion sentences for balance: a production config needs larger n and
  rebalancing.
- **Splitter errors.** The sentence splitter breaks at some abbreviations of historical
  encyclopedic text ("něm.", "Sev."), so an ext.statements answer can be half a sentence.
- **Verbalized claims are checked for numbers only.** A reworded fact can drift in meaning, and a
  left-out claim can still follow from a kept one (labelled chybí); a judge pass is the next
  step. The other source of eval.citation_check is unrelated, so a wrong citation is easy to see.
- **Few semantic errors in free text.** The only content error in free text (summaries,
  translations, modernizations) is a changed number. Changed names, negation and omitted claims
  are left to the claim-level tasks.
