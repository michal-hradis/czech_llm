# Further teacher-generated catalogue tasks (#34)

Teacher generators for 33 catalogue tasks that [teacher_generation.md](teacher_generation.md) (#23)
does not cover, plus a `tr.translate` pivot variant: correction and historical text, rewriting,
keywords and classification, summaries, extraction, text generation, section headings and
translation on Czech originals. This document is
the per-task reference: inputs, parameters, how the target is built and what is checked.

Related: the shared teacher path (prompts, answers parsing, retries, ledger, running) is in
[teacher_generation.md](teacher_generation.md); records, validation, fingerprints and projections
(`from_task`) in [generation.md](generation.md); presentation in [instructions.md](instructions.md);
the claim annotation reused by `rw.expand_notes` in [generation_evaluation.md](generation_evaluation.md).

Code: `czech_gen/teacher_ext/`, one module per area, registered in `czech_gen/registry.py`.
`uv run czech-gen coverage` prints every generator's version, prompt version, checks, diagnostics
and limitations; it is the authoritative short form of this document.

## Overview

Status: **prod** = in `configs/generation/prod_teacher_ext.yaml` (see [production.md](production.md));
**prod2** = in the second production dataset (#108, [production2.md](production2.md));
**smoke** = only a smoke config (Gemma 4 31B through OpenRouter, `mode: smoke`); **opt-in** = kept
out of production on purpose. All configs are in `configs/generation/`.

| Task | Sampler → generator | Target | Config | Status |
|---|---|---|---|---|
| `corr.ocr_correct` (route `teacher`) | `real_ocr_passage` → `ocr_teacher_conservative` (`ocr_teacher` for analysis) | text_edit of a real OCR passage | `teacher_ext_rewrite.yaml`, `teacher_lexical.yaml` | deferred (#34 trial: 50/59 passages unchanged, 4 of 11 edits wrong) |
| `corr.ocr_flag` (route `teacher`) | `real_ocr_passage` → `ocr_teacher_conservative` | the same edits as flagged spans | `teacher_ext_rewrite.yaml` | opt-in |
| `hist.orthography_normalize` | `orthography_passage` → `orthography_teacher_conservative` or `orthography_teacher` | text_edit of spelling changes | `teacher_ext_rewrite.yaml` | dropped after the 1 % check |
| `hist.orthography_normalize` (strict, #34) | `orthography_passage` → `orthography_teacher_strict` | text_edit, edits only by a whitelist of spelling rules | `prod5_lexical_teacher.yaml` | prod5 (bratrský semANT text, local teacher); 19th century deferred |
| `hist.archaism_explain` (`find_and_explain`) | `generic_text` → `archaism_teacher` | records (vyraz, vyznam) | `teacher_ext_history.yaml` | opt-in |
| `hist.archaism_explain` (`given_expressions`, #34) | `archaism_candidates` → `archaism_gloss_teacher` | records (vyraz, vyznam), glosses grounded in Wiktionary's archaic senses | `prod5_lexical_teacher.yaml` | prod5 |
| `lex.word_sense` (route `teacher`, #34) | `corpus_sense_context` → `sense_teacher` | item_selection: the Wiktionary sense, two agreeing runs | `prod5_lexical_teacher.yaml` | prod5 |
| `lex.lexical_relations` (route `teacher`, #34) | `corpus_relation_context` → `relation_fit_teacher` | Wiktionary synonyms that fit the context, two runs intersected | `teacher_lexical.yaml` | deferred (independent check: 62 % of records fully right); the gold route covers the task |
| `lex.expression_explain` (route `teacher`, #34) | `corpus_phrase_context` → `phrase_explain_teacher` | records (vyraz, vyznam), gloss grounded in the phrase's definition | `prod5_lexical_teacher.yaml` | prod5 |
| `rw.shorten` | `shorten_passage` → `shorten_teacher` | text within `max_words` | `teacher_ext_rewrite.yaml` | prod |
| `rw.shorten` of a summary (`from_task: sum.abstractive`, #138 follow-ups) | `followup_shorter` → `shorter_followup_teacher` | a shorter version of the summary | `followup_shorter.yaml` | production-ready (trial 300/300) |
| `rw.paraphrase` | `rewrite_passage` → `paraphrase_teacher` | text | `teacher_ext_rewriting.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `rw.simplify` | `rewrite_passage` → `simplify_teacher` | text | `teacher_ext_rewriting.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `rw.register_transfer` (teacher registers) | `rewrite_passage` → `register_teacher` | text | `teacher_ext_rewriting.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `rw.speech_perspective` | `rewrite_passage` → `perspective_teacher` | text | `teacher_ext_rewriting.yaml` | prod2 (`prod2_teacher.yaml`) |
| `rw.expand_notes` (`from_task: ext.atomic_claims`) | `notes_from_claims` → `expand_notes_original` | the original passage (no call) | `teacher_ext_rewriting.yaml` | smoke |
| `rw.entity_replace` (route `teacher`, #58) | `person_passage` → `rename_teacher` | text_edit | `teacher_entity_rename.yaml` | prod2 (`prod2_teacher_b.yaml`) |
| `ext.keyphrases` | `generic_text` → `keyphrase_teacher` | ranked verbatim spans | `teacher_ext_keywords.yaml` | prod |
| `sum.keywords_generate` | `generic_text` → `keywords_teacher` | text_list | `teacher_ext_keywords.yaml` | prod |
| `cls.topic` | `topic_passage` → `topic_teacher` | labels | `teacher_ext_keywords.yaml` | prod |
| `cls.custom_categories` | `category_items` → `categories_teacher` | per-paragraph labels | `teacher_ext_keywords.yaml` | prod |
| `cls.taxonomy_generate` (route `teacher`) | `taxonomy_collection` → `taxonomy_teacher` | records (categories, descriptions, item ids) | `teacher_taxonomy.yaml` | smoke |
| `cls.genre_register` (register, document_type) | `label_passage` → `genre_register_teacher` | label, two agreeing runs | `teacher_ext_labels.yaml` | prod2 (`prod2_teacher.yaml`) |
| `cls.sentiment_stance` | `label_passage` → `sentiment_teacher` | label, two agreeing runs | `teacher_ext_labels.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `cls.text_type` | `text_type_items` → `text_type_teacher` | per-paragraph labels, two agreeing runs | `teacher_ext_labels.yaml` | prod2 (`prod2_teacher.yaml`) |
| `sum.extractive` | `sentence_run` → `extractive_teacher` | item_selection (code oracle) | `teacher_ext_summaries.yaml` | prod |
| `sum.title` | `title_passage` → `title_teacher` | text | `teacher_ext_summaries.yaml` | prod |
| `sum.structured` | `structured_passage` → `structured_teacher` | text_list | `teacher_ext_summaries.yaml` | prod |
| `ext.custom_entities` | `custom_entities_passage` → `custom_entities_teacher` | labelled spans | `teacher_ext_extract.yaml` | prod2 (`prod2_teacher.yaml`) |
| `ext.relations` | `relations_passage` → `relations_teacher` | records (subjekt, vztah, objekt) | `teacher_ext_extract.yaml` | prod2 (`prod2_teacher.yaml`) |
| `ext.events` | `events_passage` → `events_teacher` | event records | `teacher_ext_extract.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `ext.coreference` | `coref_passage` → `coref_teacher` | spans or clusters (silver) | `teacher_ext_mentions.yaml` | prod2 (`prod2_teacher.yaml`) |
| `ext.quotations` | `quotation_passage` → `quotation_teacher` | records (citace, mluvci, typ) | `teacher_ext_mentions.yaml` | prod2 (`prod2_teacher.yaml`) |
| `ext.schema_records` | `schema_passage` → `schema_teacher` | records following a schema | `teacher_ext_schema.yaml` | prod2 (`prod2_teacher.yaml`) |
| `gen.data_to_text` (catalogue records) | `data_record` → `data_to_text_teacher` | text | `teacher_ext_generate.yaml` | prod2 (`prod2_teacher.yaml`) |
| `gen.question_for_answer` | `answer_passage` → `question_teacher` | record {otazka, odpoved, distraktory} | `teacher_ext_generate.yaml` | prod2 (`prod2_teacher.yaml`) |
| `ext.entity_link` (route `teacher_checked`, #14) | `wiki_mention_candidates` → `entity_link_checked` | item_selection (gold identity kept when the teacher agrees) | `entity_link_checked.yaml` | production config ready (local teacher), see [generation_deterministic.md](generation_deterministic.md#entities-normalization-linking-and-consolidation-14) |
| `sem.consolidate` (route `retrieved`, #14) | `wiki_entity_bundle` → `consolidate_teacher` | records with located quotes | `consolidate_retrieved.yaml` | production config ready (local teacher), same section |
| `gen.brief_for_text` (#141, intermediate, not presented) | `brief_source` → `brief_teacher` | a brief of a human text | `teacher_briefs.yaml` (trial), `prod4_briefs.yaml` | smoke; production config ready (local teacher) |
| `gen.text_from_brief_teacher` (`from_task: gen.brief_for_text`) | `brief_from_record` → `brief_original` | the human text verbatim (no call) | `teacher_briefs.yaml`, `prod4_briefs.yaml` | smoke |
| `seg.topic_segment` (titles=generated) | `topic_sections` → `topic_titles_teacher` | segmentation with headings | `teacher_ext_segments.yaml` | prod2 (`prod2_teacher.yaml`) |
| `tr.translate` (pivot input) | `sentence_lines` → `translate` (#23) | text, one sentence a line | `teacher_ext_translation.yaml` | prod2 (`prod2_teacher.yaml`) |
| `tr.constrained_translate` (cs → en / de) | `constrained_passage` → `constrained_translate_teacher` | text | `teacher_ext_translation.yaml` | prod2 (`prod2_teacher.yaml`, `prod2_teacher_c.yaml`) |
| `tr.align` (`from_task: tr.translate`) | `pivot_align` → `pivot_alignment` | alignment (no call) | `teacher_ext_translation.yaml` | prod2 (`prod2_teacher.yaml`) |
| `tr.crosslingual_summary` (`from_task: tr.translate`) | `pivot_summary` → `crosslingual_summary_teacher` | text | `teacher_ext_translation.yaml` | prod2 (`prod2_teacher.yaml`) |
| `comp.classify_then_extract` (`from_task: ext.ner`) | `classify_extract_from_ner` → `classify_extract_teacher` | spans of the passages in a category (#107) | `comp_select.yaml` | smoke |
| `comp.filter_sort_extract` (`from_task: ext.events`) | `filter_sort_from_events` → `filter_sort_teacher` | event records filtered by topic and year, sorted (#107) | `comp_select.yaml` | smoke |

`generic_text` and `topic_sections` are shared samplers (`interfaces.py`, `det/sections.py`);
`translate` is the #23 generator. `ext.atomic_claims` (upstream of `rw.expand_notes`) is a #36
task. Every task has a `tasks/presentation/tasks.yaml` entry with catalogue seeds as cores; only
`corr.ocr_correct` and `corr.ocr_flag` have generated instruction pools.

**Validation policy** (as in #23):
- **Gates:** mechanically checkable or explicitly requested constraints (schema, anchoring, edit
  classes, word limits, required numbers); a failed gate is fed back and retried (`max_attempts`,
  usually 3).
- **Trusted:** the teacher's semantic decisions.
- **Diagnostics:** proxies (lost names, near-duplicates, language id) are `generation.notes`,
  never gates.
- **No per-record judge.** Offsets are always computed in code, never taken from the teacher.
- Most generators reject letters of a script the input does not have
  (`teacher_ext.common.foreign_letters`); the rewriting, archaism and generation tasks also reject
  letters outside the Czech alphabet that the input lacks.

## Correction and historical text

### Real OCR correction (`corr.ocr_correct`, `corr.ocr_flag`)

Optional, **not in the production mix**: synthetic OCR noise and aligned real OCR
([generation_deterministic.md](generation_deterministic.md)) are the main source. At most a small,
inspected `ocr_teacher_conservative` subset may be added; `ocr_teacher` is for analysis only.

- **Input:** a real semANT OCR passage without a manual transcription, as numbered lines in the
  original layout.
- **Teacher:** lists misread words as `{line, original, replacement}` (with `occurrence` for a
  repeated string); it does not rewrite the text.
- **Allowed corrections:** one word; two words joined (wrong split); one word split (glued word).
- **Gates:** anchoring at word boundaries in the line, no overlaps, no foreign script, at most 30 %
  of the words changed.
- **Doubtful corrections:** more than 2 character edits or a third of the word; changed letters of
  the older orthography (w, g, au; j and y in such a passage); the OCR form is a pool-lexicon word.
  `ocr_teacher` keeps them with a `diagnostic:` note; `ocr_teacher_conservative` rejects them and
  asks the teacher to leave those words, so it never fixes real-word errors.
- **Target:** the input with the accepted edits; layout, line breaks and hyphenation kept, nothing
  reconstructed. `ocr_flag` renders the same edits as flagged spans.
- **Provenance:** `generation.route: teacher`, `input_kind: teacher`; silver. `noise_level` is
  unset; the corrected share is a note. Unchanged passages are **not verified clean OCR**.

### Orthography normalization (`hist.orthography_normalize`)

Historical spelling to current spelling, word by word; vocabulary, forms and syntax stay
(changing those is `hist.modernize`). **Dropped from production** after the 1 % check (gate passed
wrong edits, 17/31 accepted; [production.md](production.md)).

- **Parameter `orthography`:** inferred from the passage: `bratrsky` when ≥ 3 % of the words start
  with w- or end in -au, else `19th_century`, or `early_20th_century` for 1900–1944. A configured
  value only selects passages. Old orthography comes mainly from semANT OCR (Wikisource
  transcriptions are almost all modernized); OCR errors stay (spelling only is normalized).
- **Teacher:** rewrites the passage; for `bratrsky` the prompt lists the letter correspondences.
- **Target:** code aligns rewritten words to input words (runs of up to 3 words a side for splits
  and merges) and applies every change to the input; the layout is the input's.
- **Edit typing** (diagnostic): `graph`, `digraph`, `quantity`, `capitalization` when the old form
  maps letter by letter (kept, length mark, old print letter, or a pair of `CORRESPONDENCES`:
  w/v, g/j, j/í, au/ou, ss/š, cz/č, rž/ř, ie/í, th/t, ...); `word_separation` for splits and merges;
  else `other` (`jest` → `je`, `swýho` → `svého`).
- **Gates:** words added or removed (other than split or merge), a run over 3 words, a change
  across a line break.
- **`other` edits:** `orthography_teacher` keeps them with a note "suspected lexical change".
  `orthography_teacher_conservative` retries once (`max_attempts: 2`) with the edits listed, then
  rejects the record (answers stay in the ledger). Some excluded edits may be valid spellings.
- **Diagnostics:** old spellings left in a `bratrsky` target (w, final -au, consonant + j, ss).

**Strict variant (#34, `orthography_teacher_strict`, opt-in).** Only `allowed` sources are sent.
Every changed word must be explained, by character-level alignment, by a whitelist of the
orthography's rules (`STRICT_RULES`: bratrský w→v, g→j, j→í, au→ou, ss/ſ→š/s, cž→č, rž→ř,
ie→í, vowel + y → vowel + j, = → -; 19th century ſ→s, th→t, ph→f, intervocalic s→z; ú/ó→ů
inside a word); any other change, and old spellings left in a bratrský target, are fed back and
rejected after 3 attempts. **Trial** (`teacher_lexical.yaml`, 40 Wikisource passages, pre-1800 to
1850–1899): 31 accepted, 9 rejected — and 30 of the 31 accepted passages needed no change
(Wikisource transcriptions are modernized; real bratrský text is in ~10–20 train documents). The
rejections are partly right (ssoužení → sounce, ſenž → jenž) and partly rules missing from the
whitelist (žádosť → žádost, oučel → účel, předkuv → předkův, Whltava → Vltava). The route gives
no-change controls, not normalization targets. **Update (wave 2):** with the local teacher the
route runs on bratrský semANT text before 1850 and is in `prod5_lexical_teacher.yaml`; see
[Wave 2](#wave-2-local-teacher-trials-and-production-routes-34-prod5_lexical_teacheryaml).

### Archaisms (`hist.archaism_explain`)

**`find_and_explain` is opt-in only:** Gemma 4 31B invented or misexplained some glosses. The config
keeps `mode: smoke`, and `tests/test_correction_history.py` fails if a production config lists the
task with another route than `given_expressions` / `archaism_gloss_teacher` (below).

- **Input:** historical transcriptions, 20–150 words, pre-1800 to 1900–1944; `max_items` 3/5/8.
- **Teacher:** lists archaic or obsolete expressions with a contemporary gloss in context; the
  prompt names the period.
- **Gates:** at most `max_items`; each expression verbatim at word boundaries, ≤ 5 words, distinct,
  non-overlapping; glosses 1–12 words, not the expression itself. An empty list is the "Žádné"
  case. Records in text order, spans stored.
- **Not generated:** period-frequency contrast, judge.

**`given_expressions` from Wiktionary (#34, smoke).** `archaism_candidates` takes a historical
passage of an `allowed` source (20–150 words) and up to `max_items` words that are forms of
Wiktionary entries whose senses are all labelled archaic (zast., arch., dř., stč., zastar.;
dialect senses aside); a form shared with a non-archaic entry, form-description senses
("třetí osoba … slovesa brát"), names and words under 3 letters are excluded; very frequent forms
are thinned (`FREQUENT`: jest kept with p 0.08, neb, sou 0.3). The entries are reference sources.
`archaism_gloss_teacher` gets the archaic definitions of each word, picks the sense and glosses it
in contemporary Czech. **Gates:** ≤ 12 words, not repeating the expression (as words), not a
grammatical description (genitiv, plurál, tvar …), at least one word shared with the chosen
definition, at most half of the content words new; sense null → skipped. **Trials:** first run 50
→ 42 accepted, but "jest" in two thirds of them; with the thinning (seed 3436) 50 → 38 accepted,
7 skipped, 5 rejected; 37 distinct words (juž → již, berně → daň, sirek → zápalka, purkmistrem →
nejvyšší představitel obce, neteří → dcera sestry nebo bratra). Of the 38, 4 were form
descriptions (béře, béřeme, spat, polednách; now excluded) and ~3 doubtful (fysiky is a spelling,
not an archaism; odpočine, sklán). Promoted after the wave-2 trials (below).

## Lexical tasks (#34)

`teacher_lexical.yaml` (smoke), `czech_gen/teacher_ext/lexical.py`. The corpus routes complement
the Wiktionary gold routes ([generation_deterministic.md](generation_deterministic.md#wiktionary-gold-lexical-tasks-34)):
the teacher only chooses among, or checks, what Wiktionary states; it never invents senses or
synonyms. Only `allowed` sources are sampled and sent (`check_allowed` skips anything else); the
matching Wiktionary entries are reference sources of the instance.

- **`lex.word_sense`** (`corpus_sense_context` → `sense_teacher`): a corpus sentence with a form
  of a polysemous Wiktionary lemma (unambiguous form → lemma); candidates are its usable senses
  (2–5). Two runs with different prompts; accepted when they agree; both "none" → skipped;
  disagreement or "unclear" → rejected.
- **`lex.lexical_relations`** (`corpus_relation_context` → `relation_fit_teacher`): the synonyms of
  all senses of the lemma are candidates; two runs choose those that fit the context; the target
  is their intersection; empty → skipped. DeriNet derivations are never synonyms.
- **`lex.expression_explain`** (`corpus_phrase_context` → `phrase_explain_teacher`): a corpus
  occurrence of a Wiktionary phrase (stem pattern over its words); the teacher says whether it is
  used in the defined sense (literal or unclear → skipped) and paraphrases the definition for the
  context. Gates as for archaism glosses (≤ 12 words, shared word with the definition, ≤ 50 % new
  content words).

**Smoke** (v0.3 train; Wikipedia, Wikisource, psp; Gemma 4 31B, 381 calls with the orthography
and archaism trials, **$0.022**): word_sense 60 → 43 accepted, 8 skipped, 9 rejected
(disagreement); relations 40 → 29 accepted, 11 skipped; expressions 60 → 49 accepted, 11 skipped.
Inspected 15 / 14 / 18: word_sense right in 14 (ekonomické účinnosti → "související s
ekonomičností", debatable); relations right (operace → zákrok; nedostatek → chudoba, nouze, bída;
"Diagnóza vražda", a title, → zavraždění); expressions mostly right (stůj co stůj → za všech
podmínek, hrobové ticho), 1 wrong sense (záhadnými nápisy glossed as the puzzle) and 2 glosses
tied to the context rather than the definition (a sice, na rozdíl od). Wave 2 (below) promoted
word sense and expressions with the local teacher and deferred relations.

### Wave 2: local-teacher trials and production routes (#34, `prod5_lexical_teacher.yaml`)

All routes now follow the run-level source policy (`czech_gen.policy`): the samplers no longer
filter by redistribution class, so with the local production teacher (Gemma 4 31B IT FP8 on vLLM)
restricted semANT text may be read (since 2026-12-28 also by a hosted teacher).
Trials (`teacher_lexical.yaml` and two narrower variants, v0.3 train, local teacher, no hosted
spending): trial 1 (739 + retries requests), trial 2 (relations, expressions, archaisms,
orthography), trial 3 (archaisms, orthography). Every accepted sample was checked by an
independent annotator (a separate model instance that saw only the sheets; for word sense and
relations without the teacher's answer).

| Route | Final version | Accepted | Independent check | Outcome |
|---|---|---|---|---|
| `lex.word_sense` teacher | `sense_teacher` v1, prompt `sense-1` | 94/120 (6 none, 20 disagreement or unclear) | blind re-labelling: 40/50 same sense, 5 within senses the annotator found ambiguous, 5 different (all overlapping Wiktionary senses) | prod5, n 3000 |
| `lex.expression_explain` teacher | `phrase_explain_teacher` v2, `phrase-2`; sampler v2 | 84/99, 87/99 | 28 OK, 9 minor, 3 wrong of 40 (2 restated the sentence) | prod5, n 900 (capacity ~920 instances) |
| `hist.archaism_explain` given_expressions | `archaism_gloss_teacher` v2, `archgloss-2`; sampler v3 | 76/100, 71/100, 45/60 | trial 2: 6 wrong of 40 (4 "aneb"); trial 3: 34 OK, 4 minor, 6 wrong of 44 (3 "toť"); ~10 % flagged as current words | prod5, n 1200 |
| `hist.orthography_normalize` strict bratrský | `orthography_teacher_strict` v2, `ortho-3` | 16/80, 18/100, 22/80 | 27 right, 11 with one old spelling left, 2 wrong of 40 | prod5, n 5000 instances (~1,000 records) |
| `lex.lexical_relations` teacher | `relation_fit_teacher` v2, `relfit-2` | 54/80 | 25/40 records fully right, 41/58 items confirmed (wrong senses, antonyms such as hostitel for návštěvník, "game" for hra) | deferred |
| `corr.ocr_correct` teacher (conservative) | `ocr_teacher_conservative` v3, `ocr-2` | 59/60 | 50 passages unchanged (not verified clean), 4 of 11 edits wrong (shořelať → shořela, loďovitý → lodovité, guesses) | deferred |

Changes made from the checks:

- **Expressions:** "slovní spojení" entries starting with a function word (a to, a sice, mimo jiné,
  na rozdíl od, dejme tomu) are not sampled; the prompt asks for the meaning, not the sentence;
  a gloss that takes capitalized words from the sentence (not in the definition) is refused.
- **Archaisms:** finite forms of an archaic `-ti` infinitive entry (odpočinul of odpočinouti) are
  not candidates, only the infinitive itself; `aneb`, `ana` and `toť` are never candidates (their
  Wiktionary senses miss the usual use or describe a function); `jest` is kept with p 0.04; glosses
  describing grammar or function (spojka, částice, vyjadřuje ...) are refused; the prompt asks for
  null when the use is not one of the listed senses.
- **Relations:** the prompt asks for substitutes of the same meaning and style (no broader or
  narrower terms, diminutives or colloquial words in neutral text, true opposites only). Still
  62 % fully right: Wiktionary's candidate lists are mostly off-sense or of another register, and
  the gold route (`det_wiktionary_lex.yaml`) remains the source of the task.
- **Orthography:** see below.

**Old-spelling text in v0.3 (measured).** A lower-case word counts as an old spelling when MorfFlex
does not know it as a standard form while a rewrite by the bratrský whitelist is one
(`geho` → `jeho`). In a sample of up to 3,000 train documents per cell, 150-word passages with at
least 5 such words: semANT pre-1800 6,955 of 7,567, semANT 1800–1849 32,086 of 33,775 (of 4,695
documents), semANT 1850–1899 851 of 31,497, semANT 1900–1944 100 of 30,880, Wikisource
1800–1849 43 of 1,577, 1850–1899 25 of 23,826 (Wikisource transcriptions are modernized), psp
1850–1944 13 of 31,513. So bratrský text is plentiful in semANT before 1850 (restricted: local
teacher only); 19th-century orthography after 1849 differs from today's only in rare loanword
spellings (spůsob, analysa), mostly not checkable by rules: **deferred**.

**Strict bratrský route.** The whitelist gained positional rules (`^ou`/`^au` → ú, final `sť` →
st, final `uw`/`uv` → ův) and `cy`/`cý` → ci/cí, `sy`/`sý`/`zy`/`zý` → si/sí/zi/zí, the conjunction
`y` → i. A completeness gate refuses targets with words left in the old spelling: besides the
regular expression of `left_old`, any word (capitalized included) unknown to MorfFlex as a standard
form whose rule rewrite is a MorfFlex form (any variant, so archaic `pohnouti` counts), and the
homographs `gest`, `gen`. Teacher errors refused by the gates are frequent (gesstě → jestě,
wessel → všel, Persšanského; Polish or Slovak passages): 18–28 % of passages are accepted, from
~4,700 documents × 2 passages. Re-checking the accepted targets of trials 2–3 with the final
completeness gate refuses 6 more of the 11 with a left word. The remaining misses are isolated
words that MorfFlex does not know in any spelling (Nowinárna, Hamalejewky).

**Final teacher prompt versions for the #142 benchmark:** `sense-1` (sense_teacher v1),
`phrase-2` (phrase_explain_teacher v2), `archgloss-2` (archaism_gloss_teacher v2), `ortho-3`
(orthography_teacher_strict v2). Only the first two can be run with hosted teachers (allowed
sources); the bratrský route needs semANT and so a local teacher, and archaisms with a hosted
teacher are limited to Wikisource.

## Rewriting

### Shortening (`rw.shorten`)

- **Parameters (sampler):** `max_words` from the catalogue limits (30–200) between 20 % and 60 % of
  the passage; `keep` = `main_message` plus up to two item kinds present (dates, numbers, persons,
  places), each only if all its items fit in 70 % of the limit. Passages of mostly short lines are
  skipped. `within_limit_share` (0.06 in the configs) of passages already meet the limit: the
  target is the passage itself, without a request.
- **Gates:** ≤ `max_words` and ≥ half of it; digit groups of kept dates/numbers present; no digit
  group absent from the passage; no foreign script.
- **Diagnostics:** lost capitalized words (no NER); persons and places are not checked.

**Shorter follow-up (#138).** `followup_shorter` (`from_task: sum.abstractive`, `upstream_runs`)
makes an rw.shorten instance of an accepted summary: the input is the summary itself (a generated
input, `derived` names the summary's record), the source is the summarized passage as the
generation context, so the record is in the summary's split unit. `max_words` is a catalogue limit
between 30 % and 70 % of the summary (and below its length; shorter summaries are skipped), `keep`
only the main message. `shorter_followup_teacher` asks with the same prompt (`shorten-2`) and adds a
containment gate to the rw.shorten gates: at most max(1, 10 %) of the output's content-word stems
(5-letter prefixes of 4+ letter words) may be absent from the summary, and no capitalized word whose
stem the summary lacks. The export pairs the two records into the dialogue summary → „Zkrať to.“ →
shorter summary (structure follow-up `shorter`, [instructions.md](instructions.md#prompt-structure-138)).
Trial (`w2p138-followup-shorter`, 300 summaries of `prod-teacher`, local Gemma 4 31B FP8): 300
accepted (238 at the first attempt, 61 at the second, 1 at the third), output/summary length median
0.52 (0.32–0.67), almost all at the 30-word limit (the summaries are 43–100 words). In the inspected
samples the shorter version keeps the main facts and adds none; rare slips: a grammatical error in
a rephrased plural, a conditional made indicative.

### Paraphrase, simplification, register, perspective

`rewrite.py`; one sampler, `rewrite_passage`, takes running text and sets passage-dependent
parameters. Meaning, register and audience fit are trusted. Common gates: digit groups kept and
none added, no foreign script or non-Czech letters absent from the input.

| Task | Parameters set by the sampler | Extra gates |
|---|---|---|
| `rw.paraphrase` | `preserve` = item kinds present (names, numbers, quotations); with `keep_share` one unique expression becomes the `keep` input (`preserve` gains `terms`) | length ratio 0.75–1.35; `keep` and quotations verbatim; `keep_sentence_count`; copy check chrF ≤ 0.75 (strong) / 0.9 (light) with kept items removed |
| `rw.simplify` | – | length ratio 0.6–1.8; with `may_split_sentences` mean sentence length not above the input's, else sentence count about the same |
| `rw.register_transfer` | – (formal, informal, journalistic, scientific, administrative) | length ratio 0.5–2.0 |
| `rw.speech_perspective` | `transformation` among the configured ones whose surface cue the passage has (quotation marks, verb of saying + "že", gendered 1st-person past, 2nd person singular, polite capitalized forms, past verbs, passive participle) | ≥ 60 % of words kept in order (50 % for narrator changes); direct → indirect removes quotation marks; ty → vy leaves no 2nd sg forms |

An unchanged `speech_perspective` answer (construction absent) is accepted with a note.
`third_to_first_person` is not generated. `standard_from_colloquial` is the deterministic route
`colloquial_injection` ([generation_deterministic.md](generation_deterministic.md)). Not checked:
`terms` keep/replace, readability, spoken syntax.

### Notes expansion (`rw.expand_notes`)

Reverse construction, no teacher call: the notes are the explicit claims of an accepted
`ext.atomic_claims` record ([generation_evaluation.md](generation_evaluation.md)); the target is
the passage itself, verbatim. A passage is used only if: 3–10 explicit claims; every sentence states
a claim; every digit group occurs in the notes; contemporary; one paragraph of 2–8 sentences and
30–150 words. `ordered: false` shuffles the notes (seeded); `max_sentences` is the passage's count;
`target_style` follows the genre (news / periodical → news, encyclopedic, administrative → report,
else neutral). Approximate: a missed claim leaves a target detail absent from the notes; the notes
are full sentences, not terse fragments.

### Renaming a person (`rw.entity_replace`, route `teacher`)

`rename.py`; the deterministic routes are in [generation_deterministic.md](generation_deterministic.md).
- **Sampling:** a clean born-digital passage naming a person in the nominative with one of the 24
  first names of the `det/rename.py` table plus a surname (a woman's surname ends in -á), not part
  of a longer capitalized chain; the surname stem occurs ≥ `min_stem_count` (2) times. The new name
  is drawn from the table, same gender, absent from the passage.
- **Teacher:** lists the mentions (verbatim, occurrence, kind `full` / `surname` / `other`, case);
  code inflects the new name from the table and applies the edits.
- **Gates:** 1–6 non-overlapping mentions found; a full mention is a case form of the first name
  plus a word with the surname stem; every word starting with the stem is inside a mention; the
  nominative full name is among them; a vocalized preposition (s/se, z/ze, k/ke, v/ve) keeps its
  form. A mention of kind `other` (first name alone, initials, possessive) skips the passage.

## Keywords and classification

### Keyphrases (`ext.keyphrases`)

- **Teacher:** `k` phrases in importance order, as written. Code anchors each to its first
  occurrence (exact, else up to whitespace).
- **Gates:** exactly `k`; length by `phrase_length` (words: 1; phrases: 2–5; both: 1–5); no exact
  duplicates. A phrase may cross a plain line break (the presenter then avoids `span_list`); a
  phrase hyphenated at a line end is refused.
- **Diagnostics:** generic words (text, článek, ...), rough-stem near-duplicates.
- **Not generated:** UDPipe noun-phrase candidates.

### Keywords and topic labels (`sum.keywords_generate`)

- **Teacher:** `n` items in importance order, nominative, contemporary spelling, lower case except
  names; a bare name is not a topic label.
- **Gates:** exactly `n` distinct items; keywords 1–4 words, topic labels 2–5; no commas, no final
  period; no foreign script.
- **Diagnostics:** as for keyphrases, plus a note when over half of the items share no stem with
  the text.

### Topic (`cls.topic`)

- **Label set:** drawn from 18 broad topics (each with definition, exclusion, keyword stems),
  `jiné` always last. `hint_share` (0.6): all hinted topics among random distractors; otherwise a
  random set. `escape_share` (0.1): no hinted topic offered, `jiné` expected (a note if not).
- **One teacher call.** Gates: labels from the set, exactly one in single mode, `jiné` only alone.
- **Not generated:** `hierarchical`, metadata-mapped labels.

### User-defined categories (`cls.custom_categories`)

- **Items:** 2–10 consecutive paragraphs of one non-fiction document.
- **Categories:** 2–6 topics (hinted ones included in `hint_share`, 0.75), or for news, periodical,
  web and administrative text a content-type schema (zpráva o události, oznámení nebo výzva, názor
  nebo hodnocení, popis nebo výklad). `definitions`: names only / with definitions / with
  exclusions. `jiné` always; `nelze rozhodnout` when `uncertain_label` offers it. The categories
  fill the cores' `{categories}`.
- **One teacher call** labels all numbered paragraphs (no source genre shown). Gates: each paragraph
  labelled once, labels from the set, single vs multi label, `jiné` / `nelze rozhodnout` only alone.

### Category proposals (`cls.taxonomy_generate`, route `teacher`)

- **Collection:** 5–12 passages of 15–80 words (`item_words`, `n_items`), each from another
  document and split component of the news, periodical, encyclopedic, web and administrative
  pool. The keyword hints of `cls.topic` build `n_categories` (2–6) clusters of at least two
  passages: a passage's hinted topic needs ≥ 3 hint words and twice as many as any other topic.
  In `stray_share` (0.15) one passage without any hint word is added. The hints only build the
  collection (strata `hints`); they are not a reference grouping and never enter the target.
- **One teacher call** names exactly `n_categories` categories (≤ 4 words, a one-line
  description) and assigns every numbered passage to one of them or to an extra `jiné`.
  Gates: every passage exactly once; exactly n named categories, each with a passage; distinct
  non-empty names of ≤ 4 words; no catch-all name (ostatní, různé …: those must be `jiné`); a
  description; `jiné` for at most a quarter of the passages. Records are ordered by their first
  passage, `jiné` last; the presenter keeps that order for the shuffled ids (field type `ids`),
  and the instruction states it (with `jiné` last as the exception).
- **assign_items false:** names and descriptions only (no `jiné`, which validation rejects); the
  assignment is still required from the teacher and checked. The instruction asks for no order:
  without item ids the presenter cannot follow shuffled items.
- **Stray passage:** counted in `n_items` (never more than its maximum).
- **Diagnostic:** adjusted Rand index of the teacher's grouping against the hint clusters (a note).
- **Smoke** (v0.2 train, 24 collections, Gemma 4 31B, prompt `tax-3`): 22 accepted, 2 rejected
  after 3 attempts (passages left out, too many in `jiné`); 29 calls, $0.008; ARI vs hints 0.78 on
  average. Names are broad newspaper rubrics (Sport, Politika, Ekonomika a finance, Kultura a
  umění); with a noisy collection the exact count can force a joined name (Právo a politika).
- **Not generated:** two-level taxonomies, ranges of n_categories, known groupings (Wikipedia
  categories, rubrics: not in the v0.2 pool), judge of names.

### Labels from two agreeing runs (`cls.genre_register`, `cls.sentiment_stance`, `cls.text_type`)

`agreement.py`. Two requests per instance: the student's label order with one wording, and the
reversed order (`jiné` stays last) with another. The record is kept only if both agree (text_type:
on every paragraph); a disagreement rejects it.

| Task / dimension | Input and label set |
|---|---|
| `genre_register` register | a clean passage (`label_span`); the catalogue's 4 functional styles or all 6, shuffled, `jiné` last |
| `genre_register` document_type | 4–7 of 17 document types and `jiné`; in `hint_share` (0.7) types likely for the source genre included |
| `sentiment_stance` sentiment / emotion / rhetorical_intent | the dimension's catalogue labels (sentiment with or without `smíšený` by `granularity`) |
| `text_type` | 1–5 paragraphs (10–150 words) of a news, periodical, web or discussion document; zpráva, názor, reklama, citace, plus 1–2 of oznámení, úřední vyhláška, výzva in `extra_share` (0.3), and `jiné` |

Gates: labels from the set, one unless multi-label, `jiné` alone, `citace` only for a paragraph
≥ 60 % inside quotation marks. Dimension `genre` of `cls.genre_register` is deterministic. Not
generated: stance towards a target, 5-way sentiment, difficulty, judge, czech_sentiment calibration.

## Summaries

### Extractive summary (`sum.extractive`)

- **Input:** a contiguous run of 5–40 sentence spans under opaque ids (8–25 in the configs); runs
  with a sentence over 100 words or one crossing a paragraph break are refused (up to 4 other
  positions tried). `k` ≤ 30 % of the sentences, except `select_all_share` (0.02): exactly `k`
  sentences, all selected, no request.
- **Teacher:** writes only a reference summary of about `k` sentences (gated: no new numbers, no
  foreign script, not longer than the text).
- **Code:** greedily selects `k` sentences maximizing ROUGE-2 + chrF/100 against the reference
  (ties to the earlier one; soft penalty for chrF > 60 to a selected sentence). `reference` and
  `oracle_score` stay in the target.

### Titles and annotations (`sum.title`)

- **Input:** a passage with a heading-like first line cut off.
- **Gates:** title ≤ 12 words, subtitle ≤ 20, one line, no final period, not all capitals;
  annotation 1–2 sentences, abstract and lead 2–5; no quotes around the answer; no label
  (`Nadpis:`) unless the text uses that word; no foreign script.
- **Diagnostics:** capitalization differing from the text, digit groups or capitalized words not in
  the text, the first sentence copied.
- **Presentation:** only `title` and `annotation` have cores (`supported: {kind: [title,
  annotation]}`); `subtitle`, `abstract`, `lead` are generated but not presented.

### Structured summaries (`sum.structured`)

- **Passages:** timeline: ≥ 2 distinct years, plus `sparse_share` (0.15) with fewer (empty or
  one-date timelines). Arguments / thesis: argumentative passages (≥ 3 argument markers per 150
  words) plus `plain_share` (0.15) others, where an empty answer is allowed (stated by the
  presentation's `empty` clause).
- **Timeline:** the teacher gives (date as written, normalized date, event). Checks: the written
  date occurs in the text; the normalized year is written there or in its sentence; numeric, Roman
  and named dates are parsed by position (same day and month, valid date, written precision kept,
  no invented day or month); other forms (feast days) keep the teacher's value with a note. Code
  sorts and prefixes `YYYY – ` or `D. M. YYYY – `; the events stay in the target.
- **Other modes:** ≤ `max_items` (thesis ≤ 1), distinct items ≤ 45 words, no new digit groups, no
  foreign script. `key_facts` is generated but has no core.

## Extraction

`extract.py` (`teacher_ext_extract.yaml`), `mentions.py` (`teacher_ext_mentions.yaml`), `schema.py`
(`teacher_ext_schema.yaml`). One teacher call per record, no judge; passages are shown as numbered
sentences and mentions are anchored by code (`anchor_located`). Values in parentheses are the
smoke-config settings.

### User-defined entity categories (`ext.custom_entities`)

- **Categories:** 1–4 from 14 open categories (plodiny a potraviny, nemoci a zranění, ...) and 7
  role constraints (pořadatelé, autoři, zemřelí, ...), each with definition and exclusion (shown
  with `exclusion: explicit`).
- **Sampling:** passages with a hinted category (two stem hits); `random_share` (0.15) random
  categories (mostly empty answers). A role constraint needs two capitalized names.
- **Teacher:** every occurrence per category and rejected same-kind candidates (`excluded`), both
  anchored; a role-constraint record without a hard negative is skipped. Hard negatives are stored
  (`hard_negatives`), not rendered.
- **Not available:** CNEC fine types, NameTag/UDPipe hints.

### Relations (`ext.relations`)

- **Relation set** (list parameter): 2–6 of the catalogue's 10 relations (narozen_v, zemřel_v,
  datum_narození, datum_úmrtí, funkce, člen_organizace, sídlo, zakladatel, vlastník, příbuzný),
  cue-word hinted, `random_share` (0.15) random.
- **`attributes_of_entity`:** the entity is a 2–3-word capitalized name of the passage.
- **Gates:** relation from the set; subjekt and objekt verbatim (exact source text stored); subjekt
  is a name except for vlastník; distinct triples; in `attributes_of_entity` every subjekt mentions
  the entity (stem of its last word). Text order.
- **Not available:** Wikipedia infobox supervision, NameTag type signatures.

### Events (`ext.events`)

- **Sampling:** passages with an event cue; others kept with `plain_share` (0.05). Requested fields
  (list parameter, always `udalost`) from `field_sets`; `event_filter: type` draws one of 8 event
  types, the hinted one in `hint_share` (0.75).
- **Gates:** citace, misto and ucastnici verbatim; misto and the date expression inside the
  citation; `datum` is `YYYY`, `YYYY-MM` or `YYYY-MM-DD` with its year written, day and month by
  position, precision kept (other forms keep the teacher's value with a note); `udalost` ≤ 12 words;
  no event twice; ordered by citation; only requested fields kept.
- **Not generated:** several documents (`n_documents` 2–3); relative dates are null.

### NER scope variants (`ext.ner` `roles`, `organizations`; #136)

`ner_scope.py` (`prod5_ner_scope.yaml`, trials `w2s136_ner_scope_trial.yaml`). Two requests for the
same kind of passage whose answers the plain NER annotation cannot give:

- **`roles: included`** (label_set `osoba`, `titles: included`): a person span also covers the
  function, office, occupation or rank written directly next to the name, before it ("náměstek
  hejtmana František Talíř") or as an apposition behind a comma or dash ("Jan Novák, ředitel
  školy"), with the academic titles next to the name.
- **`organizations: no_parties`** (label_set `organizace`): the organizations without political
  parties and movements (abbreviations, historical and foreign parties included).
- **Teacher (`ner-scope-1`):** one call lists the mentions of the one type, as numbered sentences
  with the ner_teacher's occurrence rules, each with its role phrase and side, or party
  `yes` / `no` / `organ`. Offsets are computed in code.
- **Gates, roles:** the role stands verbatim directly before the name (only spaces and titles
  between) or after it behind a comma or dash. It has at most 10 words, no sentence end and a
  lower-case word (or a capitalized role noun starting the sentence: "Starosta Jan Novák").
  It contains no courtesy word, saint's epithet or relation word (pan, p., sv., kolega,
  předchůdce) and covers no other person. Extended spans do not overlap.
- **Gates, parties:** a mention with the word "strana" or a known party abbreviation labelled `no`
  is rejected (lexicon cross-check). A party organ or club ("poslanecký klub ODS", "ÚV KSČ") skips
  the instance, because whether it counts as a party is not defined by the request.
- **Sampling (`ner_scope_passage`):** in `hint_share` (0.95) of the documents the passage is taken
  around a hint: a role noun before a capitalized word, or a party name or abbreviation.
  `scopes` (`{no_parties: 1.0, roles: 0.2}`) is the probability that a hinted document is used for
  that scope, in order: party hints are rare and role hints common. An answer without any role (or
  party) equals the plain NER answer; it is kept in `plain_keep` (0.3) of the documents.
- **Contrast:** the record keeps the name-only spans (roles) or all organization spans and the party
  spans (`target.components`, not rendered). The export projects the opposite request on the same
  text from them (`ext.ner.scope_contrast`; docs/instructions.md).
- **Trials (local teacher, $0):**

  | trial | sampled | accepted | skipped | rejected | with a role / party |
  |---|---|---|---|---|---|
  | 1 (seed 13631, no `plain_keep`, scope drawn per document) | 150 | 144 | 3 | 3 | roles 47 of 94; parties 5 of 50 |
  | 2 (seed 13632, `plain_keep` 0.3) | 150 | 99 | 48 | 3 | roles 70 of 89; parties 6 of 10 |
  | 3 (seed 13635, rare party hints first) | 80 | 43 | 37 | 0 | roles 12 of 16; parties 18 of 27 |

  Reading the trial-2 roles: about 95% of the 110 role phrases are right. The errors were
  "kolega" (three times), "předchůdce", an evaluative "slavný" kept in the phrase and one OCR
  garbage word. Relation words are now gated. The party judgements of trial 3 were all right
  on reading, including historical parties ("Německý svaz zemědělců", "národně socialistické
  strany") and foreign ones (PSOE, RN). One named party in a skipped passage was missed (recall
  of mentions is not checked).
- **Limitations:** a role written apart from the name (a predicate, "byl francouzský lékař", or
  another sentence) is not attached, by definition. Whether a borderline phrase is a role
  ("prorokem", "piráta" for a party member) is the teacher's judgement.

### Coreference (`ext.coreference`, silver)

- **Sampling:** a 2–3-word capitalized name referred to ≥ `min_mentions` (3) times by capitalized
  words with its last word's stem; salutations and titles do not open an entity. `given_entity`
  uses the most frequent name in its text form (possibly inflected); `absent_share` (0.08) ask for
  another first name with the same surname (expected answer empty).
- **Teacher:** mentions or clusters by numbered sentence; code anchors, drops nested mentions
  (maximal wins), numbers clusters E1, E2, ... and drops one-mention clusters.
- **Gates:** no reflexive pronouns or frequent verb forms; `include_pronouns: false` → no pronoun;
  `include_descriptions: false` → each mention is a pronoun or contains a name.
- **Not available:** PDT-C gold, NameTag/UDPipe candidates.

### Quotations (`ext.quotations`)

- **Sampling:** passages with quotation marks or a reporting verb; others with `plain_share` (0.05).
- **Direct:** spans between matching marks („…“, »…«, "…"), found in code, listed as Q1, Q2, ...;
  the teacher decides speech vs. quoted title or term and the speaker.
- **Indirect:** the content clause from the teacher, verbatim, without `že`, not inside marks.
- **Speaker:** verbatim in the quotation's sentence or the previous one, outside quotations; else
  null with a note. `with_speaker: false` drops the field; `quote_type` limits types. Text order.
- **Not handled:** dialogue dashes.

### Records following a schema (`ext.schema_records`)

- **Schemas:** 9 record kinds (advertisements, persons and functions, deaths, prices of goods,
  published works, matches, life data, organizations, events), each with cue stems and typed fields
  (text, date, number, place, enum). A passage needs ≥ `hint_min_hits` (3) cue words; the most
  hinted kind in 70 %. `n_fields` fields, always including the identifying first field; unfilled
  fields stay null. The schema is an input (`schema`) in `schema_style`.
- **Gates:** exactly the schema's fields; the identifying field present; text values verbatim; enum
  values from the schema; with `verbatim_policy: normalized`, ISO dates, integers and nominative
  places each with a verbatim source expression (`_zdroj`), checked by date position, digits and
  place stem; no repeated record; text order.
- **Not done:** self-consistency second call, judge. `ext.metadata` is deterministic.

## Text generation

### Text from a record (`gen.data_to_text`, catalogue records)

The claims route of this task is in [generation_evaluation.md](generation_evaluation.md).
- **Input:** one catalogue record (`det/records.py`, `catalogue_row`): a Wikisource work (název,
  autor, rok, žánr, překladatel) or a semANT Kramerius item (název, druh, místo vydání, vydavatel,
  rok), ≥ 3 values; titles with "/" or "(" skipped. Fields shuffled; `null_share` (0.2) shows one
  empty field as missing. Formats: key-value lines, JSON, table row, fact list. Recomputed from the
  source document on validation.
- **Gates:** every value expressed (numbers exactly, words by a shared prefix of max(3, len − 3)
  letters, so inflection passes); no number or capitalized word outside the record; a missing field
  not mentioned; sentence count of `length`; Czech alphabet.
- **Not generated:** Wikipedia infoboxes, psp.cz records, the synthetic records of
  `det/record_synth.py`. Added claims without a number or name are not detected.

### Questions for an answer (`gen.question_for_answer`)

- **Input:** 1–6 sentences and one answer span chosen in code, occurring once: a full date, year,
  number with its noun, or a name (1–3 capitalized words inside a sentence). The kind is drawn
  evenly among those present; name-only passages are mostly skipped (`name_only_skip` 0.85);
  `confusable_share` (0.3) picks an answer with a same-kind competitor. `question_type`: kdy for
  dates, kolik (or an inflected kolika, kolikem) for numbers, any for names.
- **Gates:** one question ending in "?" (not in a preposition), the answer not in it, the question
  word when required; `paraphrased`: ≤ half of its content words from the answer's sentence;
  multiple choice: `n_distractors` distinct same-kind distractors absent from the passage.
- **Not generated:** judge round-trip QA, NameTag/UDPipe answer spans.

### Teacher briefs for human texts (`gen.brief_for_text` → `gen.text_from_brief_teacher`, #141)

`briefs.py`. `gen.text_from_brief` (#140) takes its briefs from the document (headline, entry title,
section heading). Here the teacher reads a human text and writes the brief it could have been
commissioned with; the target stays the human text, verbatim. Two stages, like `rw.expand_notes`:
the teacher records (`gen.brief_for_text`) are intermediate annotations (not presented), and
`gen.text_from_brief_teacher` takes their brief as the input and the text as the target, with no
further call.

- **Why a new task id, not `brief: teacher` on gen.text_from_brief:** the inputs differ (a brief,
  a list of points, an outline or a summary instead of title / section / perex), the partition is
  the brief style instead of the text type, the method is hybrid (teacher brief) instead of
  deterministic, and the cores of gen.text_from_brief all need `{title}`. A parameter would
  partition every core twice and mix two validation regimes under one id.
- **Relation to `rw.expand_notes`:** that task is the grounded one (atomic claims of one paragraph,
  the text adds nothing); here the target is a whole human text that may add facts (by design at
  low detail). `key_points` at high detail is the nearest variant. Both catalogue entries say so.
- **Texts:** `BriefFromDocument.select` of gen.text_from_brief (Wikipedia leads and sections, BUT-LCC
  news and web, the quality band) plus `prose_work`: the first run of prose paragraphs (each ≥ 10
  words, mean ≥ 20, so verse drops out) of a pre-1945 Wikisource fiction / nonfiction work, only with
  the instruction and constraints styles. `redistribution: [allowed]` in the spec keeps restricted
  documents (BUT-LCC) from a hosted teacher; the trial config also selects Wikipedia and Wikisource.
- **Parameters:** `brief_style` key_points / instruction / outline / summary / constraints; `detail`
  low / medium / high (a text under 80 words never gets high: redrawn among the configured details);
  `text_type`; `length` from the text's word count.
- **Teacher prompt:** the kind of text and its title / heading, the style and detail, an explicit
  word range for the brief (per style and detail, capped at 35 / 45 / 55 % of the text), no reference
  to the text or a source, no copied phrases, only facts the text supports, no length requirement;
  constraints must name form features specific to the text.
- **Gates:** no word 8-gram shared with the text, at most 20 % of the brief's content-word 4-grams;
  every digit group of the brief in the text, every capitalised non-initial word in the text, title
  or heading by stem (`gen.data_to_text`'s rule, short names may change the last letter; initials
  and "19. století" of prose works are not checked); word range, item counts (key_points 3–4 / 3–6 /
  5–8, outline 2–5 / 2–7 / 3–8, item length 10 / 16 / 25 words) and sentence counts (summary 1 / 1–2
  / 2–3); requests for instruction and constraints, statements for summaries and items (no
  imperative, no topic label such as "Popis …"); meta references, length requirements, markup;
  Czech alphabet and script, English function words not in the text.
- **Presentation:** instruction / constraints: the brief is the instruction (`{brief}`, optionally
  "Zadání:" or a short frame); key_points and outline as list input fields, summary as a labelled
  input (Souhrn / Shrnutí obsahu / Abstrakt); the text type is stated for these three; the length
  clause always comes from the target.

**Trial** (`teacher_briefs.yaml`, v0.3 train, 160 Wikipedia + 40 Wikisource texts, Gemma 4 31B via
OpenRouter; four tuning rounds of 200 before the final one, $0.20 in all with the judge): final
round 196/200 accepted (156 at the first attempt, 35 after one retry, 5 after two). First-attempt
gate hits: summary written as a request 15, ungrounded name or number 12 (mostly abbreviations the
text does not use, such as USA, SSSR, CHKO), item counts 8, word range 4, too long for the text 3.
Final rejections: too long for the text 2, ungrounded 1, copied 4-grams 1. Every style/detail cell
≥ 91 %. Thresholds changed during the trial: the ratio cap was the main reject (high detail on
40–70-word texts restated the text) until the prompt stated the word range and high detail
needed ≥ 80 words; "originální název" and "územní rozsah" were false meta / length hits; English
titles of the text ("Black and Blue") were false English hits; outline numbering counted as numbers.

**Does the human text fulfil the brief?** A Gemma judge on all 196 accepted pairs (diagnostic, same
model family, so lenient): fulfils yes / partly / no = 48 / 4 / 0 at high detail, 93 / 3 / 0 at
medium, 44 / 3 / 1 at low; no contradiction found. The judged share of the text's facts not
inferable from the brief has a median of 60 % at high, 80 % at medium and 100 % at low detail. Read
samples agree: high-detail briefs are fulfilled almost by construction (they are written from the
text) but leave connective detail open; low-detail briefs name topic, kind and reader, so the
target is free writing with many facts the brief does not give (the hallucination risk the issue
names). The "partly" cases are mostly constraints that claim a form the text does not fully have
(an "encyclopedic style" for a chatty Wikipedia section, "angry tone" for a pleading one, original
titles "for every example") and outline / key points promising an explanation the text only
announces. Encyclopedia sections are the weakest group (72/80 yes): the human sections are uneven.
Instructions repeat openings ("Napiš úvod do encyklopedického hesla …" in a third of the requests;
the prompt now asks for varied phrasings). BUT-LCC news and web were sampled locally (26 instances,
nothing sent) but have no teacher trial.

**Grounded and open briefs, fulfilment gates (brief-5, `brief_teacher` v5, `brief_source` v2).**
After the review of #147:

- `grounding` (parameter of both tasks, from the text, not configured): `grounded` for factual texts
  (news, encyclopedia, web, Wikisource nonfiction such as histories and biographies), `open` for
  Wikisource fiction, where the request is creative and the writer invents the details. The prompt
  adds a rule per case: a grounded medium / high brief names the facts the text is built on (high:
  nearly all), a grounded low brief names only the subject and asks for no specifics it does not
  give; an open brief asks for a piece of writing (kind, subject, situation, mood, form).
- Low detail stays a minority: the configured weight of `low` is at most 25 % (`MAX_LOW_SHARE`,
  refused otherwise), and a grounded text gets a low-detail brief only when it has at most 4
  specific facts (digit groups and non-initial capitalised words, `text_facts`); otherwise the
  detail is drawn again among medium / high. In 1,000 sampled instances of the pilot config: grounded
  high 282, medium 583, low 40 (4 %); open 95.
- Fulfilment gates (`fulfilment_problems`, retried with the problem as feedback):
  * grounded medium / high: the brief names at least 40 % / 60 % of the text's facts, unless at most
    3 / 2 are left to the writer; the feedback lists missing facts (`fact_coverage`, by stem);
  * grounded low: no request for specifics the brief does not give ("uveď konkrétní data a jména",
    "latinské názvy");
  * medium / high points, outline items and summary sentences: each has a content word (5-letter
    prefix) or number of the text (`unsupported_units`; requests are not checked);
  * list items in the text's order: at most a third of the item pairs inverted by the median
    position of their anchors (3 or more pairs);
  * form claims of the brief that the text must meet (`form_mismatches`): dialogue, quotations, first
    person, addressing the reader, questions, numbers, and their negation ("bez přímé řeči");
  * a summary that labels its topic ("Krátký historický přehled …", "Zpráva o …", "Seznam …") is
    refused, as before for "Popis …".
- Code checks cannot prove fulfilment: anchoring by word prefix misses paraphrase in both directions,
  and form claims beyond the six above (tone, register) are the teacher's.

**Local pilot** (`pilot_briefs_local.yaml`, Gemma 4 31B IT FP8 on the shared vLLM server, thinking off,
concurrency 32; v0.3 train; BUT-LCC news and web included, as inference is local; the texts avoid
every `prod4-writing` target; no cost). Records in `$G/w2w137-briefs-pilot1` and `-pilot2` on sophie4.

| | round 1 (brief-4, measured only) | round 2 (brief-5, gated) |
|---|---|---|
| accepted | 235 / 250 (174 first attempt) | 217 / 250 (132 first attempt) |
| texts | news 74, encyclopedia section 50 / lead 28, web 43, Wikisource 40 | news 69, section 48 / lead 23, web 41, Wikisource 36 |
| grounded low / medium / high | 38 / 109 / 48 | 13 / 122 / 63 |
| fact coverage (texts with ≥ 4 facts), median medium / high | 0.50 / 0.85 | 0.68 / 0.87 |
| open (Wikisource fiction) | 40 (all prose works then) | 19 |

Round 2's final rejections: too few facts named 5, a point the text does not cover 4, too long for
the text 4, word or sentence range 5, copying 2. Its 13 grounded low briefs include fact-dense texts:
the short-text redraw (high needs 80 words) ran after the fact-sparse rule and could draw low again;
fixed (`brief_source` v2), which gives the 4 % above.

Read by hand (63 records of round 1, stratified by grounding, detail and style; the 43 low- and medium-detail records of round 2's 55-record sample):

- Grounded medium and high briefs are fulfilled by their texts: names, numbers and dates are right,
  outline items follow the text, constraints match (first person, a closing question to the
  reader, technical style). The target still adds connective detail and some facts.
- Round 1's grounded low briefs were the problem: requests such as "Použij faktický styl s přesnými
  daty a označením vojenských jednotek" or "uveď konkrétní data a jména osob" over texts with 15–40
  names and numbers, and low news instructions whose targets bring named quotations and dates the
  brief never mentions. These led to the fact-sparse rule and the low-detail gate; round 2's
  low briefs ask for topic and form only.
- Round 1 classed Wikisource histories and biographies (Leopold I., Palacký's funeral, Prague music
  institutions) as open; they are as factual as encyclopedia sections, hence the genre rule.
- Remaining weaknesses: a key point promising content the text only announces ("Celkové dojmy z
  používání" over a review's opening paragraph: caught by the unsupported-point gate in round 2),
  a dialogue claim for unquoted direct speech (a false rejection), and occasional teacher Czech
  errors in the brief ("cukrovarnictwa", "o dvou muži"): inputs, not targets, but not clean.
- Low key points and outlines often begin with a label item ("Encyklopedický úvod o …"): harmless.

**Production** (`prod4_briefs.yaml`, `mode: production`, not run): brief-5, detail low 1 / medium 3 /
high 3, sources Wikipedia 3 / BUT-LCC 3 / Wikisource 1, `avoid_targets` prod4-writing, n 24,000
instances (about 21k accepted records, about 2.7M target words, roughly 2 % of the response tokens
of an export of prod-export-v4's size). The teacher prompt to benchmark in #142 is brief-5.

## Section headings (`seg.topic_segment`, titles=generated)

`topics.py`. The sections are fixed by `det.sections` (removed Wikisource headings or a synthetic
multi-document page; [generation_deterministic.md](generation_deterministic.md#document-segmentation-34)).
The teacher writes exactly one heading per numbered section (`{"headings": [...]}`). Gates: count,
1–8 words, one line, no final period, not all capitals, no foreign script, distinct. `titles` none
or original need no request. No judge of heading fit.

## Translation on Czech originals

`translation.py`. WMT is benchmark-only and CzEng and a word aligner are not available, so every
foreign text is a teacher translation of a contemporary Czech original (silver); only cs → en / de.

- **`tr.translate` (pivot):** `sentence_lines` gives 4–15 Czech sentences, one a line, paragraphs
  separated by a blank line, `preserve: structure`; line k of the translation translates sentence k.
- **`tr.constrained_translate`:** four constraints, checked in code:

  | Constraint | Input | Check |
  |---|---|---|
  | `markup` | 1–3 phrases of a paragraph wrapped in `<b>` / `<i>` (recorded `wrap_spans`) | same tag sequence, no empty element |
  | `layout_lines` | 3–8 consecutive lines verbatim | same lines and empty lines |
  | `translate_only_marked` | one sentence marked „…“ (no other quotation marks) | teacher translates only it; code inserts it, the rest is byte-identical |
  | `keep_quotations_original` | 1–3 own quotations, replaced by `[[Q1]]` placeholders before the request | each placeholder back exactly once |

  Glossary constraints are not generated. The config weights `keep_quotations_original` up (it
  fits about 6 % of documents).
- **`tr.align`:** Czech sentences (ids 1, 2, ...) vs translated lines (ids A, B, ...), with
  deterministic changes on the foreign side: two lines merged, a line split after a comma or
  semicolon (both parts 3+ words), with `allow_unaligned` a line or sentence left out, and one
  neighbour swap with probability 0.5. Pairs follow from the recipe; no teacher call.
- **`tr.crosslingual_summary`:** the translation (lines joined per paragraph) is the input; the
  teacher summarizes the Czech original, never seeing the translation. Gates: length (one sentence,
  2–3 sentences, ≤ 80 words), plain paragraph, language id not the input's. `mode: summary` only.

## Agreement transforms (`morph.agreement_transform`)

`agreement_transform.py`, route `teacher`; chains and exclusions are those of the deterministic
route ([generation_deterministic.md](generation_deterministic.md#agreement-transforms-28)). UD
documents use their manual annotation; other contemporary passages (BUT-LCC web and news,
Wikisource fiction and nonfiction transcriptions of 1990+) the stored UDPipe annotation (#52).
The smoke config samples by genre with news down-weighted (news subjects are mostly named
persons, excluded for number). Gender passages that the deterministic route can rewrite
are left to it. Gender on UDPipe-annotated documents needs spec `silver_gender: true` (#66): in
prod-export-v4 about 1 in 25–33 accepted gender records changed a word that does not refer to
the narrator (a coordinated or subjectless third-person predicate the parse attached to the
narrator chain, which the re-parse check cannot catch because the chain itself is wrong); all
inspected cases were on UDPipe-annotated documents. The prompt names the direction (and for number the subject noun), lists the
chain words as a hint and asks for only the rewritten text. Unchanged instances (7 %, the
direction asks for the value the text already has) need no request.

The answer is re-parsed by UDPipe and accepted only if:

* it has the same number of sentences and, after the 1st/2nd person present auxiliaries of chain
  verbs a tense change drops (jsem seděl -> sedím), the same number of tokens, aligned one to one;
* a changed word keeps its lemma and its negation, and differs only in the category's features,
  with the requested value; when the tool's analysis of the new form fails this, a reading of
  the form in the UD treebanks that passes is accepted (Aspect is not compared: the tool often
  guesses it differently for two forms of one verb);
* tense: each present form has the person and number recorded at sampling (from the auxiliary,
  the subject or the first conjunct: jsem seděl a četl -> sedím a čtu, never sedí a čte);
* number: a chain pronoun (3rd person, after the noun, no other possible antecedent before it)
  keeps its person and case and changes its lemma only within its class (mu -> jim, never nám;
  jeho -> jejich, the possessor's number);
* every chain word changes, unless its form is the same with the requested value (aktivní,
  nesouhlasí);
* any other word is unchanged, except (number, tense) an agreeing dependent of a chain word in
  the tool's parse (an adjective, determiner or auxiliary) as another form of itself in the
  requested direction; never a noun or a pronoun outside the chain, never for gender.

Problems are sent back to the teacher (up to three attempts). Targets are silver
(`label_quality`), with the UDPipe model identity in `generation.tools`; no judge.
Config: `configs/generation/teacher_agreement.yaml`.

## Composite tasks (#107)

`select_extract.py`. The composition is code over component targets of the same run; a teacher
call is made only for a component label that does not exist yet. `comp.retrieve_summarize` is in
[generation_rag.md](generation_rag.md); `comp.ocr_extract_normalize` and `comp.translate_extracted`
are held-out compositions (`tasks/variation.yaml`), never exported as training data.

### Classify, then extract (`comp.classify_then_extract`)

- **Passages:** 3–6 (config `n_passages`) accepted `label_set: all` `ext.ner` records of the run:
  the upstream record and partner records of other documents and components from the task's
  selection, each `item_words` long (default 20–150) and running text (at least one sentence end
  per 40 words; menus, category lists and tables are not used). The entity spans are the ext.ner
  records', not annotated again.
- **Requested types:** records with nested annotation (`allow_nested: true`) give 1–3 types, the
  first present in a passage hinted for the target category, the others drawn with osoba / místo /
  organizace preferred; the answer keeps the outermost spans among the requested types ("Praze"
  in "Univerzita Karlova v Praze" when only places are asked for). Outermost-only records give the
  full type set only, since a requested entity inside an outer one of another type is missing
  from them. The instruction says that the longer of two nested requested expressions is listed.
- **Categories:** 2–4 topics of the `cls.custom_categories` inventory, hinted ones (two or more
  stem hits in a passage) first, the rest random; names only, definitions or definitions with
  exclusions (`definitions` weights). The target category is a topic hinted by the upstream
  passage; in `empty_share` (0.12) of the instances one hinted by no passage.
- **One teacher call** labels every passage with the `cls.custom_categories` prompt and checks
  (multi-label, `jiné` alone), without seeing the target category or the entities. The answer is
  then computed in code: the spans of the passages labelled with the target category, restricted
  to the requested types, with the passage id as `source_id` (`zdroj` in `json_records`). The
  labels, the selected passages and the hard negatives (passages outside the category with
  entities of the requested types) are kept in `target.components`, never rendered; validation
  recomputes the spans from them and the upstream records.
- **Empty answers:** the unhinted target categories, plus `hinted_empty_keep` (0.25) of the hinted
  ones that end empty (no passage labelled, or no entity of the types); the other hinted empty
  ones are skipped after the call.
- **Not generated:** `report_classification: true` (the passage ids in the answer); no second
  classification prompt or judge.

### Filter, sort and quote events (`comp.filter_sort_extract`)

- **Documents:** 2–4 (config `n_documents`) accepted `ext.events` records of the run with
  `event_filter: none` and the `datum` and `citace` fields, `doc_words` long (default 30–300),
  running text. Partners are taken from the upstream record's component (other passages of the
  same periodical volume or chronicle) first, then from its source and period, then from any
  document (`strata.grouping`). The upstream record needs a dated event and the documents
  together at least two distinct years. Events, ISO dates, descriptions, places and citations
  are the ext.events records'. A date is there only when its year is written in the reporting
  sentence; relative dates ("téhož roku", "později") are undated.
- **Year condition** (`date_condition`): `po roce A`, `před rokem A`, `v letech A až B`, with A and
  B drawn from the dated events' years so that events fall on both sides. Thresholds are whole
  years, so a date of month or year precision never straddles one; the catalogue's
  whole-interval rule is satisfied trivially.
- **Topic:** a topic of the `cls.custom_categories` inventory hinted (stem hits) by the dated
  events inside the condition; instances without such a hint are not made. In `hint_share`
  (0.85) the most hinted topic, else a random other one (mostly empty answers). Names only or
  with a definition (`definitions`).
- **One teacher call** decides for each dated event inside the condition whether it concerns the
  topic. It sees each event's description and citation, never the documents or the other
  fields. Filter, sort and projection are code: the on-topic events, by date (chronological or
  reverse), fields from `field_sets` (`datum` and `citace` always; `popis`, `misto`, `dokument`).
  `dokument` is the document id and is shown as the displayed id (`czech_gen.present.ids`
  remaps record fields of type `id`).
- **Ties and duplicates:** equal dates in one document keep the text order, and the instruction
  says so. An instance is skipped after the call when selected events of different documents
  have the same or overlapping dates (possibly one event reported twice; there is no semantic
  deduplication), or when two dates overlap without being equal (1938 and 1938-03 have no
  defined order).
- **Empty answers:** the random topics, plus `hinted_empty_keep` (0.25) of the hinted ones that
  end empty; the other hinted empty ones are skipped after the call.
- **Held-out:** the catalogue's example of a reserved heldout_composition combination ("topic
  filter + reverse chronological + dokument field") is never generated (a reverse-sorted instance
  drops `dokument`, and validation rejects the combination). bench-0.2 has no composite cases.
  The held-out seed is not used, as for every task. Decided in review (#115): keep this
  reservation, and version it in the catalogue when a benchmark with composite cases is frozen.
  Skipping overlapping dates (no deduplication) and the empty-answer parameters were kept as
  they are.
- **Not generated:** `undated: include_null`, relative-date resolution, merging duplicate reports,
  a second topic prompt or a judge.

## Running

The smoke configs use `configs/teachers/gemma-4-31b.openrouter.yaml` (needs `OPENROUTER_API_KEY`);
production uses the local FP8 endpoint of `prod_teacher_ext.yaml`
([production.md](production.md)). Per config:

```bash
C=configs/generation/teacher_ext_summaries.yaml; D=data/generation/teacher-ext-summaries
uv run czech-gen sample      --config $C --out $D
uv run czech-gen teacher-run --config $C --out $D   # teacher tasks
uv run czech-gen generate    --config $C --out $D   # no-call tasks: tr.align, rw.expand_notes, ...
uv run czech-gen validate    --config $C --out $D
uv run czech-gen render --runs $D --record ID     # inspect one record's presentations
```

Tasks with `from_task` need the upstream task's accepted records in the same run; see
[teacher_generation.md](teacher_generation.md) for retries, the ledger and `teacher-status`.
Tests: `tests/test_teacher_ext.py`, `tests/test_teacher_{extract,generate,labels,mentions,
rewriting,schema}.py`, `tests/test_gen_translation.py`, `tests/test_gen_rename_routes.py`,
`tests/test_correction_history.py`, `tests/test_select_extract.py`.

## Smoke results and known weaknesses

All smoke runs: Gemma 4 31B IT via OpenRouter, v0.2 train, bench-0.2 exclusions, 8–40 instances per
task, together well under $1; every accepted record validated and presented. Acceptance was high
(most tasks 90–100 %); exceptions were two-run label disagreement (`cls.sentiment_stance` 14/19,
`cls.genre_register` 16/18) and orthography (11/16 with the conservative retry). Weaknesses seen
when reading the samples and not caught by any gate:

- **OCR (`ocr_teacher`):** many accepted corrections are modernizations or lexical guesses; the
  conservative route leaves most passages unchanged.
- **Orthography:** incomplete normalization of bratrský text; `other` edits are mostly real word
  changes.
- **Titles and annotations:** formulaic openings ("Text popisuje"), teacher typos, stray foreign
  words; invented names on OCR text (production lowered the OCR share).
- **Generation:** formulaic data-to-text sentences; an ungrammatical inflected question word for
  numbers in the locative; possessives taken as names.
- **Extraction:** places that are not places (a note), thin relation records, entity given in an
  inflected form, cluster mode merging different entities of one kind, quoted terms taken as
  speech.
- **Archaisms:** invented words and wrong glosses (hence opt-in).
- **Labels:** emotion almost always `žádná` on these sources.
- **Classify, then extract** (`comp_select.yaml`, 120 ext.ner passages, 38 composite instances,
  $0.006 for the classification calls): 31 accepted, 7 skipped (hinted target categories that
  ended empty, beyond `hinted_empty_keep`), none rejected; 6 accepted answers empty (19 %), 27 with
  a hard negative passage, on average 4.8 entities. The entity errors are the ext.ner teacher's
  (an initialism taken as an organization).
- **Filter, sort and quote events** (`comp_select.yaml`, 300 ext.events passages of which 65 have a
  dated event, 28 composite instances, $0.0013 for the topic calls and $0.069 for ext.events): 24
  accepted, 4 skipped (hinted topics that ended empty), none rejected; 9 accepted answers empty,
  1.2 events per answer on average. Few passages have a sentence with a written year, so the
  composite uses about one ext.events record in ten as its upstream record; some topic
  decisions are generous (a death of a teacher counted as školství).

## Limitations

- **Silver throughout:** recall, faithfulness, coverage, label choice, importance and which records
  a passage contains are the teacher's; there is no judge or second annotator.
- **Small fixed inventories** in code: topics, categories, relation sets, event types, record kinds,
  rename names.
- **Rough patterns** instead of NER, UDPipe or MorfFlex: capitalized names, stems, closed lists of
  pronouns and verb forms; names and kept items are checked by digits and stems only.
- **Translation-based foreign text** is translationese; benchmark items need human originals.
- **Orthography classes** are an approximation; the parameter is inferred from the passage.

## Text traits (`cls.text_traits`, #172)

One property of a passage (communicative mode, register, reliability signals, geographic scope, ...) by
the inventories of the library annotation app: 18 dimensions, 161 classes
(`tasks/classification/library_app/`, Czech in `text_traits.yaml`) plus "no subject" for the app's empty
answer. Code: `czech_gen/teacher_ext/traits.py`.

- **Teacher:** the app's prompt for the offered classes, twice with opposite class orders. Only equal
  sets of classes are kept. The Czech reason of the first run becomes the explanation.
- **Variation:** two sets of Czech class names or the app's identifiers; with or without definitions; with
  or without the preceding 120 words; some classes left out where the inventory has an "other" class
  (rules that name them are left out of the prompt); answers as a label, a list, JSON (also with the keys of the app), or with a reason.
- **Passages:** 40-250 words, whole sentences; 20 % start and end at any line (headers, lists, tables).
- **Balance:** a natural sample is dominated by the frequent classes.
  `scripts/traits_balance.py RUN --out drop.json` caps them per dimension for `drop_records` of an export; a record with two classes counts for both.
- **Limits:** agreement is consistency, not correctness; there are no human annotations.
  `text_quality` is not generated (`docs/experiments/172/trial.md`).
