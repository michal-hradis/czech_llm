# Prompt and validator re-trial of the weak pilot routes (#66 wave 2)

The #142 pilot ([report.md](report.md), sections 6–7) found that only 63 % of Gemma 31B's accepted
outputs were usable, with the weakest routes `hist.modernize` (37 %), `ext.events` (40 %),
`ret.query_generate` (41 %), `rw.paraphrase` (47 %), `rw.simplify` (50 %) and `sum.abstractive`
(53 %), plus prompt/validator findings on `ext.atomic_claims` and `gen.question_for_answer`. The
final #142 benchmark should run on the final prompts, so these eight routes were revised first.

## Setup

* **Cases.** The same pilot cases (`benchmark/teacher-routes-0.1`, 239 instances of the eight
  routes, validation split, allowed sources). The case sets are now excluded from every pool
  (`benchmark/extra_exclusions.yaml`), so the evaluation config
  [`configs/generation/w2q66_routes.yaml`](../../../configs/generation/w2q66_routes.yaml) uses the
  run key `evaluates_benchmarks: [teacher-routes-0.1]` (only with `purpose: heldout_evaluation`;
  the runs themselves used an equivalent earlier `case_set` key, replaced by main's mechanism), and the instances
  are copied from the pilot run with `scripts/teacher_routes_bench.py seed-cases` (checked against
  the case manifest's input hashes). A changed sampler (`answer_passage` 3) therefore does not change
  the cases.
* **Teacher.** The local production teacher, Gemma 4 31B IT FP8 (vLLM, no thinking), with the
  production retries (3 attempts, sampled retries). No paid judge: before/after is measured
  mechanically and by inspection (about 20–30 outputs per route); the paired judged comparison is
  part of the full #142 benchmark. Cost: local GPU time only.
* **Runs** (`$CZECH_CORPUS_DATA/generation/` on sophie4): `w2q66-cs-before` (the prompts of main),
  `w2q66-cs-after` (first revision), `w2q66-cs-after2` (final versions, after inspecting the first
  revision). `w2q66-fresh-before/after`: the same specs on freshly sampled validation documents (not
  the pilot cases), as an out-of-sample check.

## New versions (for the #142 inventory)

| route | generator | version | prompt | main change |
|---|---|---|---|---|
| `ext.atomic_claims` | `claims_teacher` | 3 → 4 | claims-2 → claims-3 | the cap scales with the passage (12, one per 10 words, at most 24); coverage before fine splitting |
| `ext.events` | `events_teacher` | 2 → 3 | events-1 → events-3 | every event (births/deaths in lifespan parentheses, periods); descriptions name what they concern; misto a geographical place; no attitudes or document references; leading v/ve (places na/u/při) removed from datum_text/misto; pronoun participants and other scripts rejected |
| `gen.question_for_answer` | `question_teacher` | 2 → 3 | qfa-2 → qfa-3 | question word in the case of the stored answer; kterého dne / ve kterém roce / jaký počet / jak vysoký / v jaké vzdálenosti accepted |
| | sampler `answer_passage` | 2 → 3 | | no number before an adjective/adverb/verb ("25 dramatických", "20 mnohem", "1 přijede"), no year inside a name ("Natura 2000") |
| `hist.modernize` | `modernize` | 4 → 5 | mod-2 → mod-4 | what to change (spelling, -ti infinitives, archaic forms, obsolete words by exact equivalents) and what not (no lexical substitution, abbreviations kept, verse kept, unknown words kept); other scripts and letter-case glitches rejected |
| `rw.paraphrase` | `paraphrase_teacher` | 2 → 3 | paraphrase-1 → paraphrase-2 | existing words only, keep the original wording when unsure; letter-case glitches rejected |
| `rw.simplify` | `simplify_teacher` | 2 → 3 | simplify-1 → simplify-2 | explanations only when certainly correct; names kept; letter-case glitches rejected |
| `sum.abstractive` | `summary` | 5 → 6 | sum-3 → sum-4 | relations kept (who did what, accusation ≠ fact); commentary openers ("Text popisuje"), other scripts / Polish letters and letter-case glitches rejected |
| `ret.query_generate` | `query_bundle` | 7 → 8 | bundle-6 → bundle-7 | a query pointing at the passage is rejected; such forms, a follow-up repeating the context's names, a context naming none of the query's names and an underspecified form equal to the follow-up are left out |

Other version changes of the PR: `ner_teacher` 5, `custom_entities_teacher` 2, `coref_teacher` 4
(the shared anchoring, below), `topic_bundle` 3 (catalogue leakage), `quotation_teacher` 4
(overlapping quotations). `QueryTeacher` (7 / query-6) is unchanged.

## Mechanical results (same 239 cases, FP8 Gemma)

accepted / first-attempt valid out of 30 (29 for queries); completion tokens per instance.

| route | before (main) | after2 (final) | tokens before → after2 |
|---|---|---|---|
| `ext.atomic_claims` | 30 / 22 | 30 / 24 | 1436 → 1399 |
| `ext.events` | 26 / 24 | 26 / 24 | 393 → 730 |
| `gen.question_for_answer` | 28 / 25 | 29 / 26 | 44 → 38 |
| `hist.modernize` | 30 / 29 | 30 / 29 | 242 → 243 |
| `ret.query_generate` | 23 / 23 | 26 / 24 | 961 → 816 |
| `rw.paraphrase` | 28 / 27 | 29 / 28 | 165 → 153 |
| `rw.simplify` | 30 / 27 | 30 / 28 | 232 → 226 |
| `sum.abstractive` | 30 / 30 | 28 / 28 | 104 → 115 |

* Claims: the scaled cap removes most "N claims, at most 12" retries (7 → 5 first-attempt, and
  those are now on the longest passages); up to 17 claims on 170-word passages, mean 11.2 → 11.6.
* Events: 2.3 → 3.0 events per accepted passage (more complete, the pilot's main complaint);
  descriptions again name what they concern after the second revision; one Cyrillic slip in a
  description ("vzятí") is now caught.
* Questions: the five pilot cases whose answer span was no counted noun phrase ("25 dramatických",
  "1 přijede", "20 mnohem", "94 historickém", "2000" from Natura 2000) are exactly the five the new
  sampler no longer draws; no well-formed case is lost. Case agreement improved ("Koho … se týkala
  obžaloba?" for an accusative answer).
* Queries: 3 more bundles accepted; 0.9 → 0.8k tokens. Of the variants, context/follow-up pairs
  are kept for 95 % of the queries and underspecified/clarification pairs for 71 %: the dropped
  ones were mostly underspecified forms identical to the follow-up, which would have made
  `ret.query_clarify` and `ret.query_rewrite resolve_context` items with the same input.
* Summaries: the 2 new rejections are real: FP8 Gemma wrote Polish words ("postępowání",
  "ze środków") into the summary on every attempt. Before, such glitches passed.

**Out of sample** (`w2q66-fresh-*`, about 30 freshly sampled validation passages per route, the
final versions only; the question route draws other cases with the new sampler):

| route | before | after2 | tokens before → after2 |
|---|---|---|---|
| `ext.atomic_claims` | 30 / 28 | 30 / 29 | 1141 → 1160 |
| `ext.events` | 26 / 22 (of 28) | 26 / 21 (of 28) | 527 → 838 |
| `gen.question_for_answer` | 26 / 17 (of 26) | 23 / 16 (of 25) | 44 → 48 |
| `hist.modernize` | 30 / 30 | 29 / 29 | 288 → 319 |
| `ret.query_generate` | 27 / 25 | 27 / 25 | 1579 → 1419 |
| `rw.paraphrase` | 28 / 25 | 29 / 27 | 145 → 135 |
| `rw.simplify` | 30 / 29 | 30 / 29 | 224 → 216 |
| `sum.abstractive` | 30 / 30 | 30 / 30 | 103 → 104 |

No mechanical regression; the one new `hist.modernize` rejection is a Cyrillic word ("белоті") in
the answer, which the earlier version accepted. The question route's first-attempt failures are
mostly the paraphrase copy check (unchanged).

## Inspection (about 20–30 per route, before vs after2)

* `hist.modernize`: the largest change. The lexical substitutions of the pilot are gone on these
  cases (odvece → odvětil instead of "odvedl", "kafírnách" and "Svatvečer" kept, "půl drahého sta
  let" kept instead of "padesát let", abbreviations no longer expanded into guesses such as "pš." →
  "pražský sbor", pronunciations kept). Remaining errors are rarer meaning shifts in full mode
  ("Viďte" → "Vidíte", "vězelo" → "leželo"). The first revision was too conservative (light mode
  left -ti infinitives); mod-4 states them explicitly.
* `ext.events`: more complete lists and lifespan births/deaths with consistent dates; over-
  extraction of document references and attitude statements seen in the first revision is
  addressed in events-3. Empty answers remain for descriptive passages (6 of 26), as intended.
* `rw.paraphrase`, `rw.simplify`: the FP8 outputs are already free of the garbled words the hosted
  pilot produced (those look like a provider artefact); the new versions mostly differ in fewer
  unsupported glosses. One invented gloss remains ("systém turnajů pro nejlepší tenistky světa").
* `sum.abstractive`: no commentary openers; faithfulness unchanged on inspection.
* `gen.question_for_answer`, `ret.query_generate`: see above.

The paired judged comparison on these cases (and the alternative teachers) belongs to the full
#142 benchmark, which should use these versions.

## Re-check of accepted NER / custom-entity / coreference records (#150 anchoring)

All accepted records of `pilot-teacher`, `pilot-teacher-2`, `prod-teacher`, `prod2-teacher`,
`prod3-teacher`, `prod3-topup-teacher` (75,582 records) were re-parsed from their ledger answers with
the current anchoring:

* First pass (main): 25 records would now be rejected, all because the teacher wrote a Fraktur
  line-break hyphen as "Moraw= ského" (the line break as a space). `normalize` now treats "=", "⸗"
  and "¬" followed by spaces as a line-break hyphen (a plain hyphen before a space stays, "dvou- a
  třípokojový"); after the fix 0 are rejected.
* 378 targets (0.5 %) change, every one by additional spans (268 NER, 68 custom entities, 42
  coreference, 4 of which also lose a span): mentions the old anchoring dropped (per-entity
  occurrence numbers, OCR hyphenation) and the new one recovers. The stored targets of these records
  miss entities, so they teach false negatives. Their ids are in
  `$CZECH_CORPUS_DATA/generation/w2q66-anchor-recheck2.json` (sophie4); the next export should
  exclude or relabel them (re-parse from the ledger). Frozen exports stay unchanged.

## #66 remaining items

| item | status |
|---|---|
| leakage of catalogue metadata into document-free clarifications / forms (`topic_bundle`) | fixed (`topic_bundle` 3) |
| `ret.evidence_sufficiency` teacher vs projection conflicts | fixed at export by `conflicting_sufficiency` (f9ab86f), listed in the export configs |
| query bundle forms pointing at the passage, underspecified = follow-up | fixed (`query_bundle` 8) |
| `ext.quotations` duplicates | exact duplicates rejected since #34; overlapping parts now rejected (`quotation_teacher` 4) |
| event places in another case / with a preposition | prepositions stripped; a nominative place not in the citation is still a reject (yield only) |
| number corruption giving impossible years, unbounded omissions in `tr.error_detect` | fixed in #150 (58c9188); 3-digit years still change multiplicatively, `omission_edits` of summaries unbounded (one sentence) |
| `rw.apply_inline_edits` / `rw.selective_edit` empty tags and sub-word patterns | deferred: deliberate design (no-change examples, distractors); targets are computed and correct; quality only |
| off-topic injected sentences (`sum.faithfulness_check`, `sem.version_diff`, `ext.language_spans`) | deferred: needs topical retrieval of the inserted sentence (data-dependent); targets correct, examples too easy |
| templated filler inside direct speech (`corr.numeric_normalize`) | deferred: needs a quotation-aware insertion slot; targets correct |
| `ext.metadata` date only a year | deferred: the catalogue has only the year; the field description should say "rok" |
| `rw.entity_replace` false rejections | deferred: yield only; the coverage check protects the labels |
