# Deterministic and annotation-based canonical targets (#22)

Training records whose targets need no teacher. Each target comes from one of four places:

- **a corruption:** the target is the clean original, and the edits invert the corruption;
- **the document's own structure:** its order, paragraphs or gold sentences;
- **metadata:** the year of the text;
- **manual annotation:** UD Czech.

The records use the shared foundation of #21 ([generation.md](generation.md)):
- the sampler, the exclusions and the pool;
- the canonical record schema `gen-0.1`;
- input provenance, with corruptions recorded as transforms that validation recomputes;
- validation, plus a task-specific `validate` for each generator.

The records render through the #3 renderers without any further generation.

Further deterministic tasks of the #33 roadmap (#28: document and OCR layout, exact text
processing, structured operations) are described in [generation_documents.md](generation_documents.md).

The code is in `czech_gen/det/`, one module per family. `czech_gen/registry.py` merges these
samplers and generators with the #21 fixtures, and the run config `configs/generation/deterministic.yaml`
lists all the tasks below.

```bash
uv run czech-gen sample   --config configs/generation/deterministic.yaml --out data/generation/det-22
uv run czech-gen generate --config configs/generation/deterministic.yaml --out data/generation/det-22
uv run czech-gen validate --config configs/generation/deterministic.yaml --out data/generation/det-22
```

## Supported tasks

| Task | Sampler → generator | Input and target | Configurations generated |
|---|---|---|---|
| `corr.diacritics_restore` | `strip_diacritics` → `restore_diacritics` | A clean passage is stripped of diacritics, fully or for a seeded 30–70 % of the words. The original is the target, with word edits. | removal full / partial / none; contemporary and historical (Wikisource before 1945) |
| `corr.whitespace_hyphenation` | `layout_reflow` → `restore_layout` | Single-line paragraphs are laid out as a narrow column with Czech hyphenation; 0–2 words are glued or split. Real hyphens are never split. Edits come from a character alignment widened to words. | operations all / word_boundaries; a share unchanged |
| `corr.spelling_correct` | `spelling_noise` → `spelling_inverse` | Clean contemporary text gets n typed misspellings: i/y, mě/mně, s-/z-, ú/ů, bje/bě, doubled letters, keyboard typos, capitalization. A misspelling that is itself a word form of the pool lexicon is never used. Each edit is typed and inverts one corruption. | error_types all / typos / orthography / capitalization; n_errors 0–8 |
| `corr.capitalization_restore` | `case_corruption` → `restore_case` | Only the letter case of a clean passage (contemporary text or a historical transcription, whose period capitalization is kept) is corrupted: the whole passage lower- or upper-cased, the capitals of sentence starts dropped, every capitalized or upper-case word inside a sentence lower-cased (names, places, acronyms as the source writes them), or a random 15–40 % of the words given missing or wrong case. Letters whose other case is not one letter (ß, ſ) are never recased. The original is the target, with one capitalization edit per changed word. Run config `configs/generation/det_capitalization.yaml` (#57). | corruption lowercase / uppercase / sentence_start / names / mixed / none |
| `gen.format_convert` | `catalogue_records` → `catalogue_records` (route `catalogue_metadata`) | 2–8 real catalogue records of one source with a subset of its fields: Wikisource works (název, autor, rok, žánr, překladatel), Kramerius items of semANT (název, druh, místo vydání, vydavatel, rok) and PSP stenographic records (označení, schůze, den, datum). The input is the records rendered as running text (fixed sentence phrases), bullets, a Markdown table, JSON, key-value blocks or a flattened table (table reconstruction: `flat_cells`, one cell per line with the header first, or `aligned_columns`, space-padded columns; how the table was flattened is stated in the instruction, `–` is an empty cell, and validation reads the cells back); the target is the records, presented as a Markdown table or JSON. Missing values (no author, no place) stay null; a field without any value is not shown. Values are verbatim unless `numbers` (years and sitting numbers become JSON numbers; JSON output only) or `dates` (the Czech date of a sitting becomes ISO) is asked for. Run config `configs/generation/det_records.yaml` (#28). | from_format text / bullets / markdown_table / json / key_value_lines / flat_cells / aligned_columns; to_format markdown_table / json; type_normalization none / numbers / dates |
| `corr.numeric_normalize` | `numeric_normalize_passages` → `numeric_normalize` | A clean prose passage with no number, date or time word gets 1–5 template sentences carrying full dates, counts, money amounts or measures of known value (see [Dates, times and numbers](#dates-times-and-numbers-28)). The target rewrites the requested types in the target form; an edit covers the number only (`pět` → `5`, `dvanáctého` → `12.`) or the whole date (→ ISO), with the value in `attrs`. Run config `configs/generation/det_numeric.yaml`. | target_form iso_date (dates) / digits (any) / words (numbers, currency, units); 8 % unchanged |
| `gen.record_operations` | `record_operations` → `record_operations` (route `catalogue_metadata`) | 4–10 catalogue records of one source (the records of `gen.format_convert`) and a Czech command derived in code from a JSON plan: filter (an exact text value, a present or missing value, a number or sitting date less than / greater than / in a closed range; records without the value never match), sort (numbers and dates only, ties in input order, missing values last), project, project + deduplicate (first occurrence kept), count per value (groups in first-occurrence order, missing values as one group), join of two tables A and B by the unique title or designation (left or inner, A's order), and the combinations filter + sort, filter + sort + project and filter + count. `result` = empty asks for a filter nothing satisfies. Text fields are never sorted (Czech collation is not stated). Run config `configs/generation/det_record_ops.yaml` (#28). | operation; from_format bullets / markdown_table / json / key_value_lines (join: markdown_table / json); to_format markdown_table / json; result nonempty / empty |
| `ext.metadata` | `metadata_start` → `catalogue_metadata` | The first 20–300 words of a Wikisource or semANT document text and one record of the catalogue values visible in it: nazev, autor, vydavatel (the source's exact form), misto (the catalogue's nominative, written in the text) and datum (the catalogue year). Only located values are requested (`fields`, at least two, one of them a title, author or publisher), so no field is null. Run config `configs/generation/det_metadata.yaml` (#34). | fields (subset of nazev, autor, vydavatel, datum, misto); noise transcription / ocr (from the document) |
| `gen.record_operations` | `record_operations` → `record_operations` (route `catalogue_metadata`) | 4–10 catalogue records of one source (the records of `gen.format_convert`) and a Czech command derived in code from a JSON plan: filter (an exact text value, a present or missing value, a number or sitting date less than / greater than / in a closed range; records without the value never match), sort (numbers and dates only, ties in input order, missing values last), project, project + deduplicate (first occurrence kept), count per value (groups in first-occurrence order, missing values as one group), join of two tables A and B by the unique title or designation (left or inner, A's order), and the combinations filter + sort, filter + sort + project and filter + count; #75 adds membership, substring / whole-word and AND / OR / AND NOT / NOT filters, two-field groups, min / max per group and keyed deduplication (first or last). **Route `synthetic_records`** (`record_operations_synthetic`, `czech_gen/det/record_synth.py`): 5–16 synthetic library holdings (and reader ratings) drawn in code with missing values, exact duplicates and repeated keys, for every operation including exact deduplication, two-key sorting, sums and joins on non-unique or two-field keys. `result` = empty asks for a filter nothing satisfies. Text fields are never sorted (Czech collation is not stated). Run configs `configs/generation/det_record_ops.yaml` (#28) and `det_record_ops_synthetic.yaml` (#75). | operation; from_format bullets / markdown_table / json / key_value_lines (join: markdown_table / json); to_format markdown_table / json; result nonempty / empty |
| `corr.punctuation_restore` | `punctuation_strip` → `restore_punctuation` | Punctuation of the scope is removed (and the text lower-cased) from Wikipedia, written UD or BUT-LCC news text. The target is the original. | scope commas_only / all_punctuation / punctuation_and_case; a share unchanged |
| `corr.ocr_correct` | `ocr_passages` → `ocr_reference` | **synthetic:** a clean historical transcription with OCR noise (the benchmark's confusion model) at the requested level. **aligned_real:** a real OCR passage, with its manual transcription as a `reference` source (see below). The original OCR lines are kept. | noise_level clean / light / medium / heavy; input_kind synthetic / aligned_real |
| `corr.ocr_flag` | `ocr_passages` → `ocr_reference` | The same target as `corr.ocr_correct`, rendered as flagged spans. | granularity word |
| `ext.temporal_expressions` | `temporal_passages` → `temporal_spans` | The same construction with dates (full, month, year), relative day and year words, times, durations, periods and weekly repetition, plus numeric distractors. Spans of the requested types with `attrs.hodnota`; relative words resolved against `reference_date`, else null. | types (drawn: all five, datum, or 2–3 of them); resolve_relative; 8 % empty |
| `seg.reorder` | `reorder_units` → `document_order_v2` | n consecutive units, shown in an order that is not the identity and keeps at most half of the items in place. The target is the document order. | unit sentence / paragraph / line (OCR lines); id_style; anchor_first |
| `seg.split` | `split_units` → `gold_segments` | Segments joined into one line. **sentence:** UD gold sentences only, and only where every segment has at least 3 words and final punctuation. **paragraph:** the source's paragraph breaks. | unit sentence / paragraph; a share of single sentences with an inner period |
| `seg.intruder` | `intruder_items` → `inserted_item` | 3–9 sentences of one paragraph, with one sentence inserted at a non-initial position. The inserted sentence comes from another document of the same split, period, genre and text origin, in another component. | difficulty easy; may_be_none with a share without an intruder |
| `seg.insertion_point` | `insertion_gaps` → `removed_gap` | One sentence is removed, preferably one anchored by a connective or demonstrative. The remaining sentences are shown with the markers [1]…[n+1]. | may_be_none: a sentence of another document, empty target |
| `seg.unit_align` | `align_versions` → `aligned_units` | Version 1: 3–8 sentences of one paragraph (ids 1, 2, …). Version 2 (ids A, B, …): the same text as source spans, resegmented (sentences merged 2:1 or split after a comma, semicolon, colon or dash 1:2) or laid out as lines of 35–70 characters (n:m), with OCR noise or stripped diacritics as a recorded transform of every unit, one or two units moved, 0–2 units left out and 0–2 sentences (lines) of another document added. Units correspond when their spans overlap (see [Unit alignment and continuation](#unit-alignment-and-continuation-28)). With `unit` paragraph (#14) version 1 is 3–5 paragraphs, merged or split at sentence ends, or cut into page-like chunks of 40–90 words. Run config `configs/generation/det_align.yaml`. | segmentation same / resegmented / lines; noise none / ocr / diacritics; reordered; allow_unaligned; unit sentence / paragraph; no plain copy |
| `seg.topic_segment` | `topic_sections` → `topic_segments` | **Wikisource:** 1–6 consecutive sections of a page whose wikitext marks the headings, with the headings removed; wrapped prose paragraphs collapsed to one line each, paragraph breaks kept (one a line) or removed. Only topical headings are used (not "I.", "Článek 3", "Obsah", "Poznámky"; a leading "II. " or "§ 4 " is dropped). **Synthetic:** a sampled Wikipedia document and 1–3 others of the same period, genre and text origin give 1–3 whole paragraphs each, joined; the document changes are the breaks. See [Document segmentation](#document-segmentation-34). Teacher titles: `topic_titles_teacher` ([teacher_generation_ext.md](teacher_generation_ext.md)). | titles none / original (Wikisource only); n_segments free / given (n_sections stated); paragraph_breaks; 7 % one section |
| `seg.section_type` | `typed_blocks` → `markup_block_types` | 3–12 consecutive blocks of a Wikisource page with marked headings or list items; the type of each from the markup (nadpis, položka seznamu shown with its "•" or number, hlavní text). The label set adds 1–3 distractor types that never occur in a transcription (popisek, inzerát, …) and ends with `jiné`; a present type left out (`omit_share` 0.2) makes its blocks `jiné`. | label_set_kind default_pool_subset / user_defined (other wordings with definitions); 8 % blocks of one type |
| `seg.article_split` | `page_fragments` → `page_articles` | A synthetic page: OCR line runs of 2–6 semANT periodical documents (different components, same period, genre and text origin) joined in reading order. The first may start and the last may end inside a sentence; the others start and end at sentence ends; runs with a blank line, a separator, a headline-like or list-like line inside are refused; some items end with " —". The fragments are the segments. | page_kind synthetic; titles none; 8 % one fragment |
| `seg.continuation_select` | `continuation_candidates` → `original_continuation` | 2–5 sentences of a paragraph as the context; the next 1–2 sentences are the original continuation among 2–5 candidates of as many sentences and 0.6–1.6 times its length, from other documents of the same kind and/or other places of the same document (not adjacent). The target is the candidate whose span starts right after the context. With `unit` paragraph (#14) the context is 1–2 paragraphs and the candidates whole paragraphs; `similar_documents` draws BM25-ranked hard distractors. | distractors other_documents / same_document / mixed / similar_documents; unit sentences / paragraph; may_be_none with a share (none_share 0.15) without the continuation |
| `gen.infill` | `infill_gaps` → `masked_original` | Gaps that the context constrains: a repeated word or a connective, a non-initial sentence, or a middle paragraph. The target is the removed text or the full passage. | gap_unit word / sentence / paragraph; n_gaps 1–3; output_scope |
| `cls.genre_register` (dimension genre) | `genre_passage` → `metadata_genre` | The label is the document's genre where it is fixed per source or sub-source: psp.cz, Wikipedia, Wikisource (by category), BUT-LCC news / discussions / web, UD by treebank (not Faust). semANT genres (guessed from periodical titles, defaulted for books) and `other` are not used. The label set is drawn without looking at the gold genre, so the offered labels say nothing about the answer: one of the fixed menus of 4 genres no two of which are easily confused (news / periodical / web, web / discussion, discussion / parliament, nonfiction / encyclopedic / scientific / periodical are never offered together), in a third of the records with one genre left out, and `jiné`. The answer is the gold genre if offered, `jiné` if it is left out and not confusable with any offered genre; otherwise the passage is not used. Run config `configs/generation/det_genre.yaml` (#34). | label_names czech_default / paraphrased |
| `cls.period_estimate` | `period_passage` → `metadata_period` | The label is the bucket of the document's year. Only documents whose year dates the language are used (the benchmark rule). Years and dates are masked. The label set is a `given` input. | granularity period / coarse / decade; years_masked |
| `morph.lemmatize` | `ud_sentences` → `ud_annotation` | 1–3 UD sentences, with the treebank lemmas anchored to the input. Selected words are verbatim token spans. With `length_bins`, longer contiguous passages of one document (#59). | mode all_words / selected; lemma_convention ud / dictionary |
| `morph.text_restore` | `text_restore_from_lemmas` → `restore_from_lemmas` | Derived from accepted `morph.lemmatize` records (`from_task`): the same passage with lemmas written over the words; the target is the original. See [inverse lemmatization](#inverse-lemmatization-59). | mode all_words / selected; n_selected 1–6; features none / given |
| `morph.word_extract` | `ud_word_passages` → `ud_word_spans` | 1–3 UD sentences and a criterion of the manual annotation sampled in code (see [Words by UD annotation](#words-by-ud-annotation-and-every-form-of-a-lemma-28-35)): a part of speech, a part of speech with one feature value, or the head words of a dependency relation. The target is the matching tokens, verbatim with offsets, label `slovo`. Run config `configs/generation/det_ud_extract.yaml`. | criterion upos / feature / deprel; result nonempty / empty |
| `morph.pos_tag` | `ud_sentences` → `ud_annotation` | UD UPOS, as above. In selected mode, categorially ambiguous words. | mode; tag_names; tagset_scope (rendering) |
| `morph.feature_identify` | `ud_sentences` → `ud_annotation` | One word with 1–3 requested UD features, or "all". Forms that the treebank annotates with several feature sets are preferred. | features; n_words 1 |
| `rw.anonymize` | `identifier_insertion` → `anonymize_target` | Two routes (spec `synthetic_share`, 0.35 by default). **Synthetic:** a short notice, letter or minutes assembled from a fixed pool of neutral sentences (no digit, identifier or identifier cue), so the annotation is complete by construction; it includes empty records (nothing requested, or no identifier at all); the sampled document is only the sampling unit (a context source), none of its text is used. **Insertion:** a clean contemporary passage with no identifier-like string of its own (digit groups, e-mails, birth or address cues) — a heuristic screen, see the limitations. Either gets 1–4 carrier sentences or contact blocks with synthetic identifiers at recorded positions: phone numbers, e-mails (reserved example domains, RFC 2606/6761), birth dates, rodná čísla (agreeing with the person's birth date but deliberately failing the mod-11 check) and ID card numbers, bank accounts (deliberately failing mod-11) and postal addresses. Besides the n_targets mentions of the 1–3 requested types, identifiers of other types and never-requested distractors (other dates, case reference numbers) are inserted and must stay; a value may be mentioned twice. Fictitious person names are context only. The target replaces exactly the requested identifiers. Run config `configs/generation/det_anonymize.yaml` (#28). | types (subset of phone_numbers, emails, birth_dates, id_numbers, bank_accounts, addresses); mode placeholder ([TELEFON 1], numbered per type in order of first mention, the same value the same number) / marker ([ANONYMIZOVÁNO]) / mask (letters and digits → X); n_targets 0–6 |
| `rw.entity_replace` | `person_mentions` → `rename_target` | The instruction names one person (first name and surname) and a new name of the same gender. Template sentences (all seven cases, prepositions, agreeing verbs, titles, addresses) mention the person n_mentions times and 0–3 distractor people: another person, the same first name, a family member of the other gender (Nováková next to Novák), a similar surname (Nováček), the same surname with another first name. Names come from an explicit declension table (12 + 12 first names, 22 surname families; see [Renaming a person](#renaming-a-person-58)). **Synthetic:** the sentences with 0–3 neutral fillers form the passage (the sampled document is only the sampling unit). **Insertion:** the sentences go, in order, after sentence ends of a clean contemporary passage that holds no surname form of the table. The target replaces each mention of the person by the new name in the same case and form. Run config `configs/generation/det_entity_rename.yaml` (#58). | gender male / female; mention_style full_name / full_and_surname; n_mentions 0–6 |
| `rw.register_transfer` (route `colloquial_injection`, target_register `standard_from_colloquial`) | `colloquial_forms` → `standard_original` | 1–4 standard sentences of the UD Czech treebanks get common colloquial forms (obecná čeština) in a seeded 50–90 % of the words a rule applies to, chosen by the manual UPOS, lemma and features: adjective endings -ej / -ýho / -ýmu / -ým / -ejch / -ejm / -ejma / -ý for -é, instrumental plural -ama / -ema, sem / sme / ste, the protetic v- (von, vokno, vobchod), bejt, mlíko, polívka. The original span is the target; only the injected forms differ (keep_vocabulary true). A share (`unchanged_share`) is already standard and stays unchanged. Run config `configs/generation/det_colloquial.yaml` (#34). Smoke: 80 records, all accepted, 1–13 injected forms. | sentences 1–4; unchanged_share |
| `corr.grammar_correct` (error_source `synthetic`) | `grammar_corruption` → `grammar_inverse` | 1–3 UD Czech sentences.<br>**Errors:** 1–5 grammatical errors, written by replacing a word with another form of its lemma. The form must be attested at least twice in the same treebank file and differ only in the error's feature. The treebank's dependency relations name the word it agrees with:<br>• *agreement:* an adjective or determiner of a noun gets another case or number;<br>• *case:* a noun governed by a preposition gets another case. The case must be one the preposition never governs, by an explicit table and by the treebank;<br>• *verb_form:* a verb with a subject of the same number gets the other number. For a past participle the subject must be a common noun or a pronoun.<br>**Excluded:** syncretic forms that could be correct, and capitalized words inside a sentence (names).<br>**Edits:** typed MORPH. With also_spelling, 60 % of the inputs also get 1–2 SPELL misspellings from `corr.spelling_correct`. The finer error kind is in the derivation recipe. At most 30 % of the words are edited.<br>**Unchanged:** 15 % of the inputs.<br>**Config:** `configs/generation/det_grammar.yaml` (#34). | also_spelling; error_source synthetic |
| `corr.abbreviation_expand` | `abbreviate_full_forms` → `expand_abbreviations` | A clean contemporary passage. Full forms are abbreviated by an explicit table of 24 rules, which apply only where the abbreviation is usual and unambiguous:<br>• expressions such as například → např., a tak dále → atd., mimo jiné → mj., takzvaný → tzv.;<br>• a word before a number or a name: roku/roce → r., číslo → č., náměstí → nám., svatý → sv., profesor → prof.;<br>• a unit word after a number: min., hod., Kč, km, tis., mil., mld., %.<br>**Edits:** at most 6 per passage, and at most 2 of one abbreviation. A period that ends the sentence merges with the abbreviation's own ("a tak dále." → "atd.").<br>**Target:** the original passage; each edit is exactly one abbreviation span.<br>**Excluded:** passages that already contain an abbreviation.<br>**Unchanged:** a few passages without full forms are kept (`unchanged_keep`).<br>**Config:** `configs/generation/det_abbreviations.yaml` (#34). | scope all; inflect true |
| `ext.lexical_match` | `lexical_passages` → `lexical_spans` | A clean passage (contemporary or historical transcription) and a search request derived in code from a JSON plan (see [Exact lexical search](#exact-lexical-search-and-delimited-spans-28)): occurrences of a term under a stated matching rule, the sentences or paragraphs containing it, the unit a verbatim excerpt comes from, units by a Boolean condition or word proximity, or the text between named delimiters. The target is verbatim spans with offsets, label `shoda`. Run config `configs/generation/det_lexical.yaml`. | operation occurrences / context / quote_source / boolean / proximity / delimited; matching exact_word / exact_string / ignore_case / ignore_case_diacritics; result nonempty / empty |
| `ext.language_spans` | `mixed_language_from_translations` → `language_spans` (`from_task: tr.translate`) | A clean Czech passage (3–7 sentences of one paragraph) of another document gets 0–2 runs of 1–2 sentences of an accepted teacher translation (cs-en / cs-de / cs-sk) inserted at sentence boundaries (see [Mixed-language passages](#mixed-language-passages-14)). The target is the inserted runs labelled angličtina / němčina / slovenština. Run config `configs/generation/det_mixed_language.yaml`. | n_runs 0 / 1 / 2; language en / de / sk (one per passage) |
| `ext.lexical_match` (route `ud_gold`) | `ud_lexical_passages` → `ud_lexical_spans` | 1–3 UD sentences; every form of a noun, adjective or verb lemma, or the sentences containing them, from the manual UD lemmas (see [Words by UD annotation](#words-by-ud-annotation-and-every-form-of-a-lemma-28-35)). Run config `configs/generation/det_ud_extract.yaml`. | operation occurrences / context; matching any_form; result nonempty / empty |

Every record records how its target was made:
- `generation.method` is `deterministic`, or `annotation` for UD.
- `generation.tools` names the algorithm, or the annotation source and its version, for example
  the commits of the UD treebanks in `data/raw/ud`.
- The corruption's seed and settings are the `derived` transform of the input.

## Parameters and input length

Samplers derive from `DetSampler` (`czech_gen/det/common.py`), which follows these rules:

- **A configured value is never replaced.** A spec value, fixed or a choice, is what the record
  says and what the input is.
- **Unsupported values are refused up front.** Each sampler declares which values it can
  generate (`SUPPORTED`). A spec that asks for another value stops the run when it is set up
  (`check_spec`, a `SpecError`). Examples:
  - seg.intruder difficulty `hard` or unit `paragraph`;
  - corr.ocr_correct `keep_line_breaks: false`;
  - gen.infill gap_unit `paragraph` with only `n_gaps: 3`;
  - feature_identify `n_words: 2`.
- **Unconfigured defaults.** An unconfigured parameter takes its catalogue default. If the
  sampler cannot generate that default (seg.intruder defaults to `hard`), it takes the first
  supported value, and the record says so (`easy`).
- **Values that follow from the document** are the period, the OCR input kind and the measured
  OCR noise level. When the spec configures such a parameter, a document whose value is not
  among the configured ones gives no instance.
- **Combinations of independent choices** that cannot be generated give no instance, for
  example gen.infill `paragraph` drawn together with `n_gaps: 2`. The count is never reduced.

**Word budget.** The whole semantic input must fit the spec's `length_words`, which
`resolve_spec` keeps within the catalogue's limits. This covers all items, the intruder and the
sentence to insert, not only the host passage.

## What the generators check

The common record checks of #21 apply to every record:
- the instance id is the hash of its content;
- every source passes the exclusions;
- every input is recomputed from its source span and recorded transform;
- the record provenance matches the run;
- the target renders in the default representation and passes the #3 format validator.

On top of these, each generator checks its own target:

- **text_edit:**
  - applying the edits to the input gives the target text;
  - edits are sorted and do not overlap;
  - `original` is the input span;
  - edit types come from the task's inventory.

  Some checks are per task:
  - **diacritics:** input and target differ only in diacritics.
  - **layout:** they differ only in spaces, hyphens and line breaks.
  - **punctuation:** the words and their order are the same, and removing the scope's
    punctuation from the target gives the input.
  - **spelling:** the number of edits equals n_errors, and their types are within error_types.
  - **capitalization:** input and target have the same length and the same case-folded text
    (punctuation, whitespace, diacritics and digits unchanged); a whole-text corruption is
    exactly the target lower- or upper-cased; corruption none has no edits, any other has some.
  - **dates and numbers:** the grammar (`scan`) finds in the input exactly the recorded
    expressions with their values (so the background has none); every remaining expression
    of the target parses to the same kind and value, and none of the requested types is left
    in the source form; spans are the input at their offsets and values are TIMEX-like.
  - **anonymization:** every inserted identifier has the form of its type; the requested mentions
    number n_targets; no requested value remains in the output and every other identifier is
    unchanged; the source passage (route insertion) holds nothing that looks like an identifier, and a
    synthetic background (route synthetic) holds no digit or identifier cue and, with the recorded
    insertions, gives exactly the input.
  - **OCR:** at least 70 % of the words are unchanged; a clean input has no edits; a noisy input
    has edits; an aligned_real record has its reference transcription.
- **ordering:** the order is a permutation of the item ids, not the presented order, and its
  length is n_items.
- **segmentation:** the segments, joined by a space, are the input.
- **item_selection:**
  - the selected id is an input item or marker;
  - an intruder is never first;
  - an empty selection only occurs with may_be_none.
- **gen.infill:** filling the gaps with the target reproduces the source, and the gap count
  matches.
- **labels:** the label set is the granularity's, the label is in it, and a masked text holds
  no year.
- **token_annotation:**
  - every token is its input span;
  - lemmas are present;
  - UPOS comes from the UD inventory;
  - the selected tokens are the requested words.

**The known answer is recomputed.** Every target here is a function of the record's sources and
recorded transforms, which `check_instance` verifies. So validation also recomputes the target
from them and compares it with the stored one (`rechecked` in `czech_gen/det/__init__.py`).
This catches a target that is consistent but wrong, such as another label of the inventory,
another permutation, or another gap marker.

Instances that do not support a target are never stored. Examples are a passage without the
needed units, a corruption that changed nothing, or synthetic OCR noise that changed more than
30 % of the words.

## Inverse lemmatization (#59)

`morph.text_restore` turns lemmas back into the text: `malý dítě si hrát s nový hračka.` →
`Malé děti si hrály s novými hračkami.` It is the inverse of `morph.lemmatize`, and both directions
come from one annotation (`czech_gen/det/lemma_restore.py`, config
`configs/generation/det_morph_inverse.yaml`).

- **One annotation, two directions.** The inverse task is derived (`from_task: morph.lemmatize`)
  from accepted forward records of the same run. It reuses the forward record's passage (the
  same source span) and token annotation (form, offsets, lemma, UPOS); nothing is annotated
  again. The instance names the forward record (`strata.from_record`), and the record's
  `generation.upstream` names it with its annotation route and quality (`ud_gold`, `gold`).
  Each task has its own `n` and parameter mixture; an inverse instance takes at most one forward
  record, and the run is sampled and generated twice (forward, then inverse).
- **Input.** The original passage with lemmas written over the token spans (transform
  `replace_spans`, which validation recomputes from the source span): punctuation, whitespace,
  paragraph breaks and order are the original's. Lemmas follow the forward record's convention
  (UD lemmas: no negation or degree, lowercase except proper names), so sentence-initial
  capitals are part of what is restored.
- **Variants.**
  - `mode: all_words`: every word is its lemma (the forward task's lemmatized_text rendering).
  - `mode: selected`: 1–6 words are bracketed lemmas `[lemma]` in otherwise original text, which
    must stay unchanged. A share of them (`unchanged_share`, default 0.1) are their own lemma, so
    the answer for them is the word itself.
  - `features: given`: a lemma carries the inflectional features of its form,
    `[lemma | 4. pád, množné číslo]` (case, number, gender and animacy except of nouns, person,
    tense, mood, infinitive / participle / transgressive, passive, comparative / superlative,
    negation; prepositions carry no case, they do not inflect). In all_words mode, words with such features are bracketed. The features come from
    the UD treebank of the same sentences, never from a guess.
- **Target.** A `text_edit`: the original passage, with one edit per written lemma (its input
  span, brackets and features included, → the original form). Renderings: corrected_text
  (default) and edit_list; edit_list only in selected mode (an all_words edit list would repeat
  the whole passage and is ambiguous when one lemma is restored to different forms).
- **Checks.** The input is recomputed from the source span and the recorded replacements; the
  target is recomputed from the source (`rechecked`); applying the edits gives the target; every
  edit restores one word; in selected mode the number of bracketed words is n_selected. The
  corrected_text length check of #3 compares the output with the input without its feature
  annotations, for morph.text_restore only (`ANNOTATED_SOURCE_TASKS` in `czech_tasks/checks.py`);
  other tasks keep the plain check.
- **Longer passages, both directions.** With `length_bins` (e.g. `{"5-30": 2, "30-120": 2,
  "120-500": 1}`), `ud_sentences` draws a length bin per document and takes a run of consecutive
  usable UD sentences of that document whose word count is in the bin, across paragraph breaks.
  It never joins sentences of different documents. Without `length_bins`, it samples 1–3
  sentences as before.
- **Routes** (`ROUTES` in `lemma_restore.py`; a spec's `route` picks one, and only forward
  records of that route are used):
  - default, **UD gold** (`ud_annotation`): manual lemmas and features; contemporary text and CAC.
  - **`teacher_silver`** (`morph_teacher`, generator `restore_from_teacher_lemmas`, config
    `configs/generation/teacher_morph_inverse.yaml`): the teacher lemmas of #23 on
    general-corpus passages, contemporary and historical transcriptions. It is the task's
    historical route (UD has no historical text). The teacher gives no features, so only
    `features: none`; OCR passages are not selected, because the target would be the OCR text
    with its errors. Records carry `label_quality: silver` and the forward record's model in
    `generation.upstream`; a wrong silver lemma only makes the input harder, the target is
    still the original text.
  - A tool silver route (#52, UDPipe or MorphoDiTa) is added once #52 provides it. A record of an
    unregistered forward generator gives no inverse instance.
- **Ambiguity.** Lemmas lose number, tense, negation and degree. In all_words mode without
  features, the original is one plausible reconstruction, not the only one, so exact match is a
  diagnostic. The selected and feature-conditioned variants are more recoverable.

Smoke batch (2026-12-22, `data/generation/det-59-inverse`, production, v0.2 train, bench-0.2
exclusions): 60 forward and 50 inverse records, all accepted, `czech-gen validate` without
problems; each inverse record restores exactly its forward record's passage. In selected mode, 9 of
the 75 bracketed words are their own lemma (no change). Readable paired examples:
`data/generation/det-59-inverse/paired_sample.md` (internal storage).

| Direction | Variant | 5–30 words | 30–120 | 120–500 |
|---|---|---|---|---|
| forward | all_words | 18 | 17 | 4 |
| forward | selected | 6 | 14 | 1 |
| inverse | all_words, no features | 3 | 8 | 1 |
| inverse | all_words, features | 2 | 5 | 0 |
| inverse | selected, no features | 11 | 9 | 3 |
| inverse | selected, features | 3 | 4 | 1 |

Long passages with features (2026-12-22, `data/generation/det-59-inverse/long-features`, 120–500
words, features given): 40 forward and 38 inverse records, all accepted; presented as student
examples (4 epochs, Qwen3.5 tokenizer; min / median / max). Prepositions carry no case.

| Variant | Rendering | Input tokens | Output tokens |
|---|---|---|---|
| all_words, features | corrected_text | 1558 / 2023 / 4908 | 268 / 324 / 737 |
| selected, features | corrected_text | 395 / 493 / 727 | 270 / 348 / 599 |
| selected, features | edit_list | 426 / 489 / 724 | 17 / 54 / 88 |

The feature notes make the all_words input about six times its output: 4 of the 24 all_words
passages exceed the pilot trainer's `max_length: 4096` (input + output)
and would be dropped there. Selected mode stays under 800 input tokens. The configs' length bins
set the share of such passages; no extra filter.
Presented samples: `data/generation/det-59-inverse/long_features_presented.md`.

Teacher-silver smoke (2026-12-23, `data/generation/det-59-inverse/teacher-silver`, smoke mode,
Gemma 4 31B on OpenRouter, v0.2 train): 32 forward teacher records (16 contemporary, 16
historical transcriptions; lemma conventions ud and dictionary), all accepted; 31 inverse records
(16 contemporary, 15 historical; 6 all_words, 25 selected), all accepted, `czech-gen validate`
without problems. Silver lemma errors are visible in the inputs (e.g. `[uši]` for *uší*,
`[kráslit]` for *krášlí*); the targets are the original passages. Sample:
`data/generation/det-59-inverse/teacher-silver/sample.md`.

## Dates, times and numbers (#28)

`czech_gen/det/numeric.py` builds `corr.numeric_normalize` and `ext.temporal_expressions` from
values drawn in code, so the value of every expression is known.

- **Two backgrounds** (run-config key `synthetic_share`, default 0.35, the share of the
  contemporary documents tried that take the synthetic route; since only ~4 % of real
  passages pass the screen, the realised share of records is higher: 72 of 120 in the smoke
  batch):
  - **synthetic**: 2–7 filler sentences written for this purpose (`numeric.FILLERS`, a test
    checks each against the screen below) and the template sentences. The annotation is
    complete by construction, empty cases included. The input is a generated text; the sampled
    document is only its anchor source (role `context`, field `anchor`: split component,
    exclusions, stratum), its text is not used.
  - **real**: a passage of whole single-line paragraphs of running text (4+ words, ending a
    sentence: no headings or link lists) from contemporary edited text or a historical
    transcription. It must contain no digit, Roman numeral, number word, ordinal, month,
    weekday, money or measure word, and no time word (rok, den, ráno, tehdy, doba, letopočet,
    ...). About 4 % of the documents tried pass. **The screen is a curated word list, not a
    temporal annotator**, and it is not extended further: an expression outside its tables
    (`o Velikonocích`, `za úsvitu`, `v adventu`) can pass and is then a missing span or an
    unconverted value. These records keep natural, on-topic backgrounds; check them by reading
    (the smoke sample lists the real backgrounds separately).
- **Insertion.** 1–5 template sentences go between the passage's sentences (a recorded
  `replace_spans` transform; the recipe lists each expression's kind, form and value).
  Prepositions (v/ve, dne, roku, v letech) are outside the span.
- **Forms**, from small explicit tables, no general morphology:
  - full dates `12. března 1868`, `12. 3. 1868`, `12.3.1868`, `12. III. 1868`, `1868-03-12`,
    `dvanáctého března 1868`; `v březnu 1868`, `roku 1868`, `v letech 1880–1889`;
  - relative `předevčírem`, `včera`, `dnes`, `zítra`, `pozítří`, `loni`, `letos`;
  - times `ve 14:30`, `v 8.15 hod.`, `v devět hodin večer`; weekly `každou středu`;
  - durations, counts, money (koruny, zlaté, eura, dolary) and measures (km, kg, l, m, ha, %)
    with the noun in the accusative: `tři dny`, `25 návrhů`, `jednu korunu`.
  Numbers in words are 1–9999 with fixed agreement: 1–4 with the noun's gender, otherwise not
  ending in 1–4 (except teens), written `dvacet pět` (not `pětadvacet`).
- **Targets** are built from the recipe (offsets, kind, value, form; for numbers the numeral's
  offsets, value and noun). The grammar (`scan()`) is the round-trip check, when sampling and
  in `validate()`: it must read exactly the recorded expressions from the whole input.
  Values: dates `1868-03-12` / `1868-03` / `1868`, times `T14:30`, durations `P3D`, `P2W`,
  `P5M`, `P1Y`, `PT4H`, `PT30M`, periods `1880/1889`, weekly `XXXX-WXX-3`.
- **Parameters.** `target_form` and `expression_types` are drawn independently; a pair that is
  not generated is drawn again from the configured compatible pairs (weight w(form) × w(types)),
  never an unconfigured value.
- **Distractors.** `corr.numeric_normalize`: expressions of the other types, in any form (never
  a written-out date unless dates are requested; never a date with `words`, since its year
  would be a number). `ext.temporal_expressions`: temporal expressions of the other types and
  counts, money and measures. About 8 % of the records have no target (unchanged text, `[]`).
- **Not generated:** `written_out_for_speech`; words with dates or `all`; `iso_date` with
  anything but dates (refused when the run is set up); years, decimals and times in words for
  normalization; abbreviated units (Kč, km); dates without a year; feast-day datings, centuries
  and decades; the CNEC and teacher routes of the catalogue.
- **Limits.** The template sentences are not about the passage's topic, and relative words
  are shown with a tense that fits them but not the passage. The reference date is drawn in
  the document's year (or its period).

## Record operations (#28)

`gen.record_operations` reuses the catalogue records of `gen.format_convert`
(`czech_gen/det/records.py`) and adds an operation. The sampler draws a small JSON plan (input
field `plan`, never shown to the student) from the shown records; the Czech command (`command`,
part of the instruction) and the target both follow from it in code (`czech_gen/det/record_ops.py`),
and validation re-derives the input rendering, the command and the target. Policies the
student cannot guess are stated in the command: records without a compared value never match a
filter, ties keep the input order, records without the sort value go last, groups follow first
occurrence and a missing value is its own group, a left join keeps every A record with missing
values. Filters select a strict non-empty subset (or nothing, for `result` = empty);
project + deduplicate and counting are only sampled when values repeat; a sort needs at least two
records to order.

Smoke batch on v0.2 train (`configs/generation/det_record_ops.yaml`, 120 records, all accepted,
`czech-gen validate` without problems, every record presented): filter 23, filter + sort 25,
count 14, sort 13, project + deduplicate 11, project 11, filter + sort + project 9, join 8,
filter + count 5; 6 empty results; output sizes 0-10 records (median 3). The sample is in
`/mnt/maia/czech_llm_data/generation/det-28-recops/` (`sample.md`); after the review of #76 the batch was
regenerated in `v2/` (120 accepted, every record presented; the empty-result clause is chosen by
operation, not by the result).

### Extensions (#75)

The same task and plan mechanism, with more operations (`czech_gen/det/record_ops.py`) and a
second route of synthetic records (`czech_gen/det/record_synth.py`):

- **Filters** (step `filter_cond`): `filter_in` (the value is one of 2–3 listed values; for an
  empty result values of the catalogue or vocabulary that are not shown), `filter_text` (a
  case-sensitive substring, or a whole word: not part of a longer word), `filter_bool` (two
  conditions with AND, OR, AND NOT, or one negated condition; each condition must change the
  result). A condition on a missing value is false, so its negation is true; the command says so.
  Presence tests are never negated ("neplatí, že údaj chybí" is avoided).
- **sort_multi**: two numeric or date keys with their own directions, lexicographic and stable;
  a missing value goes after the present ones at its level (stated). The primary key always has
  a tie, otherwise the second key would not matter.
- **group_multi** (count per pair of values; missing is a value of its own) and
  **group_aggregate** (`součet` / `minimum` / `maximum` of a numeric field per value of one
  field, an integer; missing values ignored, a group without any value gets null). Sums only for
  `výtisky` and `cena`; for years and sitting numbers only min / max.
- **deduplicate** (exact records, first occurrence) and **deduplicate_key** (1–2 key fields,
  first or last occurrence kept, the kept records in input order; a record missing a key value
  is never a duplicate).
- **join_multi**: A and B by `kód` or by the pair `název` + `autor`; one output record per
  matching pair (A's order, then B's), left (an unmatched A record once, with nulls) or inner; a
  missing key value never matches. A or B always repeats a key value, and the pair key has a
  distractor with the same title by another author.
- **Combinations**: `filter_bool_project`, `deduplicate_key_sort`.

**Synthetic route.** The catalogue records are distinct, a join key is unique and no catalogue
has two numeric fields with ties (one record per PSP sitting), so exact deduplication, two-key
sorting and non-unique joins are generated only on synthetic holdings: kód, název, autor, rok,
pobočka, výtisky, cena, datum, with fictitious titles, authors, branches and readers, 3–6 distinct
years, about 10 % missing values, 0–2 exact duplicates and 0–2 rows repeating a kód with other
values. The rows are stored in the hidden plan, so the input, the command and the target are
recomputed from it; validation also checks that every value comes from the vocabularies. The
sampled document is only the anchor (its split, exclusions and stratum); none of its text or
metadata is used. A bullets input is not used when a record lacks the first field (the bullet's
head).

Smoke batches on v0.2 train (2026-12-23), 120 + 120 records, all accepted, `czech-gen validate`
without problems, every record presented in 3 epochs:

- synthetic (`det_record_ops_synthetic.yaml`): deduplicate_key 16, group_aggregate 14,
  sort_multi 13, filter_bool 12, filter_in 11, filter_bool_project 11, join_multi 8,
  deduplicate 7, group_multi 6, filter 5, group_count 4, sort 4, deduplicate_key_sort 3,
  filter_sort 3, filter_text 3; 6 empty results; output sizes median 6, at most 17.
- catalogue (`det_record_ops.yaml`): the #76 operations plus filter_bool 12, filter_in 10,
  filter_text 7, group_aggregate 6, filter_bool_project 5, deduplicate_key 3,
  deduplicate_key_sort 3, group_multi 2; 6 empty results.

Samples: `/mnt/maia/czech_llm_data/generation/det-75-recops/sample.md`. Operations a draw cannot
serve (e.g. join_multi with a bullets input, an empty result for a non-filtering operation) are
refused, not replaced, so the realised mixture is below the configured weights for them.

## Renaming a person (#58)

`rw.entity_replace` (`czech_gen/det/rename.py`) renames one specified person in the
grammatical case of each mention; the deterministic route generates the mentions, so the
annotation is complete by construction (validation checks that no surname form of the table
occurs outside the recorded mentions, also in the real background of the insertion route).

- **Declension table.** Explicit forms (nominative to instrumental) of regular first names
  (Jan, Petr, Pavel, Tomáš, Jiří, Martin, Karel, Josef, Lukáš, Ondřej, Michal, David; Eva, Jana,
  Marie, Lucie, Petra, Hana, Kateřina, Lenka, Tereza, Alena, Zuzana, Martina) and surnames
  (Novák, Svoboda, Černý, Němec, Marek, …, and the similar Nováček, Horáček, Dvořáček, Králík,
  Mareš); female surnames (-ová, -á) follow the adjectival declension. The dative and locative
  of a male first name take -u before a surname (Janu Novákovi), as the codified norm prefers;
  the input uses the same convention, so the student can mirror it. A readable copy of the
  table is in the smoke sample (`data/generation/det-58-rename/sample.md`).
- **Mentions.** The first mention of a person is the full name. Under `full_and_surname`,
  later ones may be a title and the surname (pan Novák, s panem Novákem, paní Novákovou) or an
  address („Pane Nováku, …“); only the surname is edited, the title stays (the gender does not
  change). A surname alone is used only when no other person of the text has that surname and
  gender. Distractors are never edited: the same first name, a family member of the other gender
  (whose surname contains the target's: Novák / Nováková), a similar surname, the same surname
  with another first name (then the target is always named in full).
- **Limits.** Person names of one gender and number only (no agreement changes), a small name
  table, no aliases, pronoun coreference or first-name-only mentions; template sentences are not
  about the passage's topic.
- **Real text, route `ud_gold`** (`czech_gen/det/rename_ud.py`, config
  `configs/generation/det_entity_rename_ud.yaml`). Passages are consecutive sentences of one UD
  document, the text unchanged, and the mentions are read from the manual annotation:
  - a full mention is exactly two adjacent PROPN tokens, NameType=Giv then NameType=Sur, of one
    singular case;
  - a surname mention is a lone NameType=Sur token with the person's lemma and gender, used only
    when no other person of the passage has that surname and gender;
  - the case is the UD Case feature.

  A passage is used only when the reference is unambiguous and complete: the given name never
  alone, no name inside a longer chain (Jan Amos Komenský), no word derived from the surname
  (a possessive would keep the old name), 1–6 mentions. Among up to six candidate windows of a
  document, the one with the most mentions is taken.

  The instruction's nominative is the passage's nominative full mention, or for a man the UD
  lemmas. UD lemmatizes women's surnames to the male form, so a woman needs a nominative
  mention. `old_acc` is given only when the passage has an accusative full mention; otherwise
  the cores naming the person in the nominative are used.

  `no_match_share` (default 0.1) asks to rename a person of the table who does not occur, in a
  passage with other named people. The new name comes from the table, and the vocalization
  guard covers s/se, z/ze, k/ke and v/ve. Validation re-derives the mentions from the treebank.
- **Natural text, route `teacher`:** see docs/teacher_generation_ext.md. The teacher locates
  the mentions and their cases; code inflects the new name.

Smoke runs (2026-12-23, v0.2 train):
- **`ud_gold`** (`data/generation/det-58-rename/ud`): 100 records, all accepted. Mentions per
  record: 0 (13), 1 (74), 2 (12), 3 (1). 8 records have surname mentions. Cases: nom 72, gen 13,
  ins 8, acc 4, dat 3, loc 1. 81 men, 19 women. Sample: `data/generation/det-58-rename/ud/sample.md`.
- **`teacher`** (Gemma 4 31B on OpenRouter, `data/generation/det-58-rename/teacher` and
  `teacher-v2`): 31 + 9 instances, 29 + 7 accepted. One skip, a mention of another kind
  ("Ondrej Gizman"). One rejection: overlapping mentions, and "Harbour" taken for the surname
  stem. Mostly one or two nominative mentions; `min_stem_count` raises the share of inflected
  ones. Sample: `data/generation/det-58-rename/teacher/sample.md`.

## Unit alignment and continuation (#28)

`czech_gen/det/alignment.py`. Both tasks label **origin**, not meaning:

- **seg.unit_align.** Every unit of version 2 is a source span (of the same document, or of
  another document of the same split, period, genre and text origin for an added unit), with
  the noise as a recorded `ocr_noise` (character error rate 2–7 %) or `strip_diacritics`
  transform; validation re-derives every unit from its span. Two units correspond when their
  spans in the document overlap, so a merged sentence or a printed line aligns with every
  sentence it touches (a line holding one word of a sentence included); a sentence that
  version 2 leaves out is `[id, null]` and an added unit `[null, id]`; an added unit whose
  source or shown text is exactly that of a version-1 unit is never used. The ids are fixed
  (numbers for version 1, letters for version 2) and are part of the input. A plain copy (same
  segmentation, no noise, no reordering, no unaligned units) is not generated. Monolingual:
  `tr.align` is the cross-lingual task (the Czech-original pivot, [teacher_generation_ext.md](teacher_generation_ext.md)).
- **seg.continuation_select.** The original continuation is the next 1–2 sentences of the
  context's paragraph. The continuation and the distractors all start with a capital letter
  (no case cue), distractors have the same number of
  sentences and 0.6–1.6 times the continuation's word count; same-document distractors never
  overlap the sentence before the context or the sentence after the continuation, and
  other-document distractors come from different components. Without the continuation, no
  distractor may be its exact text (a repeated passage). A same-document distractor can
  read as a plausible continuation; the label says which candidate continues the source, and
  the instructions ask for the original continuation, not the only possible one.

Batch on v0.2 train (`configs/generation/det_align.yaml`, 2026-12-22): 60 + 60 records, all
accepted, all presentable. Alignment: segmentation same 15 / resegmented 22 / lines 23; noise
none 19 / ocr 27 / diacritics 14; 17 reordered; 22 with a left-out sentence and 38 with an added
unit; 51 with 1:n or n:m pairs; at most 20 units in version 2. Continuation: distractors
other_documents 18 / same_document 11 / mixed 31; 7 without the continuation. Samples:
`data/generation/det-28-align/sample.md`.

**Paragraph level and hard distractors (#14).** `unit: paragraph` works on one-line paragraph
blocks of 12–120 words (no layout line breaks, mostly letters, not list items). For
`seg.unit_align` version 1 is 3–5 consecutive paragraphs; `resegmented` merges a paragraph with
the next one (the unit then contains the blank line) or splits it at a sentence end, and
`lines` cuts the whole text into page-like chunks of 40–90 words at sentence ends that run over
paragraph ends (n:m); an added unit is a paragraph (a chunk) of another document. For
`seg.continuation_select` the context is 1–2 paragraphs and every candidate one paragraph of
0.6–1.6 times the continuation's words; the continuation is the candidate whose span starts at
most 12 characters (the blank line) after the context. `distractors: similar_documents` takes
the runs (paragraphs) of 40 other documents of the same strata, ranks them by BM25 against the
context and keeps the best one per document: lexical similarity only makes the distractors
harder, it is not a relevance label, and the target stays the provenance of the candidates.

Limits: random other-document distractors (`other_documents`, `mixed`) are easier than
same-document or BM25-ranked ones; noise is synthetic; real edition and OCR alignment stay with
#14.

## Document segmentation (#34)

`czech_gen/det/sections.py`; run config `configs/generation/teacher_ext_segments.yaml` (it also
runs the titles teacher).

- **Where the boundaries come from.** seg.topic_segment and seg.section_type use the Wikisource
  line map of #28 (`structure.structure_index`): lines matched to the headings and list items of
  the page's wikitext, ambiguous matches unreliable. Wikipedia headings are unmarked plain lines
  in dataset v0.2, so they are not gold (#28); Wikipedia documents feed only the synthetic
  multi-document variant of seg.topic_segment, which the catalogue caps at 25 % (the run's
  source mixture sets the share; `titles=original` is refused there). seg.article_split uses
  synthetic pages only: semANT documents in v0.2 are about 1600-word line excerpts without
  article grouping, so a real page's article boundaries are unknown.
- **What is checked.** The segments reproduce the input exactly (whitespace between segments
  skipped) and are re-derived from the recorded spans; for topic sections the count is
  `n_sections`, and the original titles are the recorded headings. A section needs at least
  two sentences and sentence-final paragraphs; sections with lists, verse, tables (runs of
  spaces) or line-end hyphenation are not used. Block types are the markup kinds named in the
  given label set, else `jiné`.
- **Limits.** About 130 Wikisource pages of v0.2 have two or more consecutive usable sections,
  so the natural topic route is small; the synthetic route has sharper topic changes than
  natural sections. Article fragments are provenance labels: an unmarked article boundary
  inside one excerpt is possible and not labelled. No teacher labels for seg.section_type
  (introductions, conclusions, captions on real pages) and no real pages for
  seg.article_split.

Smoke run (`teacher-34-segments`, v0.2 train, 2026-12-23): 39 topic, 40 section-type and 39
article records, all accepted and presentable (an article_split re-run with stricter fragment
gates: `teacher-34-segments-pages`, 39 accepted).

## Exact lexical search and delimited spans (#28)

`ext.lexical_match` (new task) covers the #28 items "explicit lexical retrieval and highlighting"
and "quote/delimiter and context extraction". No existing task had this contract:
`ret.relevant_span_highlight` is semantic relevance (teacher), `ext.quotations` attributes direct
and indirect speech to speakers, and `rw.selective_edit` edits the text instead of returning what
was found. The sampler draws a small JSON plan (input field `plan`, never shown); the Czech request
(`command`, part of the instruction) and the answer spans both follow from it in code
(`czech_gen/det/lexical.py`), and validation re-derives the request and the spans.

- **Operations.** `occurrences` (every, first, second, third or last match);
  `context` (the sentences or paragraphs containing every / the first / the last match, each
  listed once); `quote_source` (the sentence or paragraph a verbatim excerpt of 5–12 words comes
  from); `boolean` (units containing A and B, A or B, A but not B); `proximity` (sentences in which
  A and B stand at most 1, 2, 3 or 5 other words apart, in any order; a word is a run of letters
  or digits); `delimited` (the text between „ “, » «, ( ) or [ ], with or without them; the request
  says that nothing is decided about direct speech).
- **Matching rules**, stated in every request with a term: `exact_word` (the exact form as a whole
  word, case and diacritics count), `exact_string` (also inside a longer word), `ignore_case`,
  `ignore_case_diacritics` (the term is given without diacritics; other word forms never match).
  Terms prefer distractors: exact_string fragments that also occur inside longer words,
  ignore_case terms with another-case occurrences, a case variant as an empty-result term.
- **Empty answers** (`result: empty`, about 15 %): a word of the same document absent from the
  passage, a case variant only a looser rule would match, an excerpt from elsewhere in the
  document, an unsatisfied condition or proximity, a delimiter that does not occur.
- **Refused as ambiguous:** passages without clear sentence boundaries (unit operations), units
  with identical text, unbalanced, nested, empty or multi-line delimited spans, Boolean answers
  that select every unit, and the [[ ]] marker in the text.
- **Presentation.** Occurrences are shown only as the text with `<shoda>…</shoda>` tags (a list
  would just repeat the term); the other operations as a list of lines or JSON records.
  `marked_source` is supported but held out globally.
- **Batch on v0.2 train** (`data/generation/det-28-lexical`, 120 records): all accepted and all
  presentable; occurrences 58, delimited 23, context 13, boolean 10, proximity 10, quote_source 6;
  17 empty. Samples: `data/generation/det-28-lexical/sample.md`.
- **Limits.** Literal matching only (every form of a lemma is the UD route below); no regular expressions. Terms
  are words or two-word phrases of the passage, so most answers have one or two spans. The
  catalogue's metadata-constrained selection is `gen.record_operations` (#76), not this task.

## Words by UD annotation and every form of a lemma (#28, #35)

Both read the manual annotation of the UD Czech treebanks (`czech_gen/det/ud_extract.py`; the
CoNLL-U reader now keeps heads and relations) and recompute the answer from it when validating.
A small JSON plan (input field `plan`, never shown) gives both the Czech request (`command`) and
the answer.

- **`morph.word_extract` (new task, #28 priority 3).** "List the words that are X", where X is a
  UD part of speech (NOUN, PROPN, ADJ, VERB, ADV, ADP, NUM, CCONJ, SCONJ), a part of speech with
  one feature value (noun or adjective case, noun number, noun gender with animacy, adjective
  degree, negative verbs, infinitives) or the head words of a relation (nsubj with
  nsubj:pass, obj, amod, advmod; coordinated non-verbal members included). The request names
  the UD label, says that UD and not school analysis decides, and spells out the conventions
  that differ from school grammar, checked against the treebanks: AUX for "být"; VERB includes
  modals ("moci", "muset"); passive participles ("zvolen"), ordinals and possessive adjectives
  are ADJ; "ten", "můj", "několik", "mnoho" are DET; "Česká republika" is ADJ + NOUN, not
  PROPN; obj is mostly the accusative object (other objects are iobj or obl:arg); advmod
  includes particles such as "asi"; the head word of "pět lidí" is "lidí". It never says the
  label is the school category. Neither `morph.pos_tag` (one tag per word) nor
  `ext.lexical_match` (string matching) has this contract, so it is a new ID.
- **Refused as ambiguous:** a feature request where a word of that part of speech has no single
  value ("Masc,Neut", dual) or a foreign word (X, Foreign=Yes) is present; a relation request in
  sentences with `dep`/`orphan`, where a selected head word heads a multiword name (flat,
  fixed, compound: the UD head of "John Smith" is "John") or has a coordinated verb (a member
  or a coordinated clause; the request could not say which). nmod was tried and dropped: its heads
  ("asi" in "asi 800 milionů") follow conventions a request cannot state briefly.
- **`ext.lexical_match`, matching `any_form` (route `ud_gold`, #35).** "Every form of the word
  X" (occurrences with every / first / second / third / last, or the sentences containing them),
  defined operationally: the tokens whose UD lemma is X. Words of another lemma (obecní for obec)
  do not match. UD lemmas do not separate senses ("stát" noun and verb share a lemma), so the
  request says that only the base form counts, not the meaning, and passages where the lemma's
  tokens differ in part of speech are not used; empty
  requests prefer a lemma of another sentence of the document that shares four letters with a
  passage word (návrh vs navrhne). Lemmas whose passage forms include a negative or graded form,
  a suppletive form (other first letter) or a participial adjective are not asked, so the answer
  never depends on those UD lemma conventions. Sentence units must agree with the prose splitter.
  Tool-silver lemmas (UDPipe, MorphoDiTa) wait for #52.
- **Batch on v0.2 train** (`data/generation/det-28-ud-extract`, 180 records): all accepted and
  all presentable over 3 epochs. word_extract 100 (upos 36, feature 29, deprel 35; 12 empty);
  lexical any_form 80 (occurrences 60, context 20; 15 empty). Samples:
  `data/generation/det-28-ud-extract/sample.md` and `presented.md`. Rerun after the review
  fixes (reworded requests, the part-of-speech and coordinated-verb guards):
  `data/generation/det-28-ud-extract-r2` (180 records, all accepted, the same parameter mix;
  `presented.md`).
- **Limits.** Contemporary UD text only; most lemma searches find one or two forms. School
  constituents (`morph.syntax_constituents`) are not generated: the catalogue's mapping is
  unreliable for předmět (obl:arg is only partly annotated), přívlastek and the compound
  predicate (modal + infinitive is xcomp in UD), and clauses need non-nested, non-coordinated
  subtrees.
## Document metadata (#34)

`ext.metadata` (`czech_gen/det/metadata.py`) takes its reference values from the document's own
catalogue record and keeps only the ones written in the input; nothing is filled by a teacher.

- **Sources.** Wikisource works (title without the disambiguation in parentheses, author, edition
  year) and semANT/Kramerius items (title, a single author, the first publisher, place, year).
  psp.cz records are not used: their text never shows the record title or date line.
- **Located** case-insensitively, the words separated by any whitespace or a line-break hyphen, at
  word boundaries; a value never spans a blank line. A title, author or publisher must start with
  a capital letter where it is written (a lower-case word is running text). A year or a place
  counts only on a short line (at most 12 words: a title page, masthead or colophon line).
- **Records.** The input is cut at a random word boundary between the last located value and 300
  words. The requested `fields` are a random subset (at least `min_fields`, 2) of the located
  ones that always contains a title, author or publisher: semANT texts are excerpts, and a year
  and a place alone are often running text. Values: the exact source form for nazev, autor and
  vydavatel (capitals and OCR errors kept, edge punctuation stripped), the catalogue's
  nominative for misto, the year for datum. Validation recomputes the target.
- **Presentation.** Two new seeds name the fields (`{columns}`); the catalogue's seeds that list
  all fields with null, or ask only for a periodical's title and date, are excluded.
- **Batch on v0.2 train** (`data/generation/det-34-metadata`, 100 records, 75 semANT, 25
  Wikisource; 5203 documents tried): all accepted, valid and presentable. Fields: datum 80, nazev
  51, vydavatel 35, autor 29, misto 16. Sample: `data/generation/det-34-metadata/sample.md`.
- **Limits.** No null fields: the catalogue's "field not visible → null" needs to know that a
  value is absent from the page, and a page can show a value the catalogue lacks. So the
  edge case of a page without metadata is not generated. Also not generated: `rocnik` and `cislo`
  (Kramerius part numbers are ambiguous), `typ_dokumentu` (not written in the text), full dates
  (the catalogue has a year), OCR-tolerant matching, and the teacher fill of fields without a
  reference. A located value can still be a mention rather than the document's own metadata (a
  journal title on an inner page is the catalogue's "running head" case; a place named on a
  short line of an excerpt is not always the place of publication).

## Real OCR and its transcriptions

`aligned_real` uses OCR documents that the #2 deduplication links to a manual transcription in
the pool: semANT pages, and their Wikisource editions. In the v0.2 train split, 82 OCR documents
have such a partner in the pool.

**How a passage is aligned.** `find_reference` aligns an OCR passage to the transcription with
fuzzy matching on whitespace-normalized text. `aligned_target` then aligns the words:
- **Kept as they are, not edits:** line breaks, line-end hyphenation, and differences in quote,
  dash or long-s style.
- **Accepted as an edit:** a substituted, split or merged word, if it is an explainable OCR
  error (at most 2 characters and a third of the word) **and** the OCR form is not a word form
  of the pool lexicon.
- **Rejected, whole passage:**
  - missing or extra words;
  - edition spellings (w/v, au/ou, g/j, s/z, jest/je);
  - an OCR form that is a known word.

**Finding: these transcriptions are not faithful references.** Most differences between a
semANT page and its Wikisource text are not OCR errors:
- errors in the transcription itself ("hlouček" → "hlouoek", "mladšího" → "mladšlho",
  "Vídni" → "Vídní");
- edition spellings ("peron" → "perón", "sterilisovanou" → "sterilizovanou");
- punctuation and case changes.

Of the 452 passages tried in the train split:
- 244 found no matching transcription span;
- 181 had differences that are not OCR errors;
- 27 more were rejected by the lexicon rule;
- 16 were accepted, all with no edits (noise_level clean).

**What the real pairs are used for.** They give real OCR inputs with a verified "no change"
target: controls against over-correction on real OCR. The correction signal itself comes from
synthetic noise. A faithful real-OCR reference needs transcriptions of the same edition, such as
a semANT ground-truth set, which v0.2 does not have.

**How much weight these references carry.**
- **Agreement is evidence, not verification.** An aligned_real record only shows that the OCR
  agrees with a transcription that may be of another edition. The alignment also leaves out
  partially matching first and last words.
- **Records stay distinguishable.** These records keep `input_kind: aligned_real` and their
  `reference` source, so #8 can inspect or weight them apart from synthetic records.
- **OCR line order is weaker too.** seg.reorder with unit `line` takes the order of lines as
  semANT serialized them, which can contain discontinuities. These records have `text_origin:
  ocr` and unit `line`.

## Batch on v0.2 (2026-12-21)

The batch is `configs/generation/deterministic.yaml`, run as production (no teacher). It is
stored in `data/generation/det-22`, internal storage, not committed. It was made on v0.2 train
with the bench-0.2 exclusions: 57,291 pool documents, with 333 WMT documents excluded.

| Task | Records | Historical | 1945–1989 | Contemporary | OCR input | No change / empty |
|---|---|---|---|---|---|---|
| corr.diacritics_restore | 60 | 30 | 0 | 30 | 0 | 10 |
| corr.whitespace_hyphenation | 40 | 20 | 0 | 20 | 0 | 6 |
| corr.spelling_correct | 39 | 0 | 0 | 39 | 0 | 7 |
| corr.punctuation_restore | 30 | 0 | 0 | 30 | 0 | 0 |
| corr.ocr_correct | 34 | 31 | 3 | 0 | 4 (aligned_real) | 9 |
| corr.ocr_flag | 21 | 20 | 1 | 0 | 1 (aligned_real) | 3 |
| seg.reorder | 50 | 21 | 2 | 27 | 10 (OCR lines) | 0 |
| seg.split | 40 | 4 | 0 | 36 | 0 | 0 |
| seg.intruder | 30 | 15 | 0 | 15 | 0 | 2 |
| seg.insertion_point | 30 | 15 | 0 | 15 | 0 | 0 |
| gen.infill | 40 | 20 | 0 | 20 | 0 | 0 |
| cls.period_estimate | 48 | 24 | 8 | 16 | 37 | 0 |
| morph.lemmatize | 40 | 0 | 0 | 40 | 0 | 0 |
| morph.pos_tag | 30 | 0 | 1 | 29 | 0 | 0 |
| morph.feature_identify | 30 | 0 | 0 | 30 | 0 | 0 |
| **total** | **562** | 200 | 15 | 347 | 52 | 37 |

- **Status:** every record is accepted, and `czech-gen validate` finds no problems.
- **Time:** sampling took 52 s and generation 37 s. Most of the generation time is the
  pool lexicon, which is then cached in `data/generation/cache/`.
- **Shortfall:** the real-OCR cells are short (aligned_real gave 5 of the 40 requested, see
  above). Every other cell is full.
- **Licences:**
  - 176 records rest on CC BY-NC-SA sources, nearly all the morphology records (PDT
    annotation).
  - 100 rest on restricted documents (semANT, BUT-LCC).
  - Each record's source `doc_id` leads to the document licence, so #24 can build an NC-free
    or a redistributable subset.

## Mixed-language passages (#14)

`ext.language_spans` (new task, `czech_gen/det/mixed_language.py`): no catalogue task identified
the language of spans. The data hold no gold language spans: the dataset is Czech by construction,
WMT is benchmark-only, and semANT's `language_meta` tags whole documents (`ces; deu`), not spans,
so they are not used as labels. The foreign text therefore comes from accepted teacher
translations of Czech passages (`tr.translate`, `from_task`), whose language is known by
construction; a run must also read as that language and not as Czech by the stop-word profile of
`czech_corpus.utils.language_scores` (margin 0.05), and the remaining text must read as Czech.

- **Base:** 3–7 sentences of one paragraph of a clean Czech passage (`text_ok`) of another
  component of the same split, period, genre and text origin as the translated passage, so the
  inserted sentences never translate their neighbours.
- **Insertion:** `n_runs` (0–2) distinct runs of 1–2 consecutive sentences of the translation,
  inserted before a sentence or after the last one (`replace_spans` with empty spans, recorded
  as the input's transform); one foreign language per passage. `n_runs` 0 is a Czech passage
  with an empty answer.
- **Target:** the runs as spans labelled `angličtina`, `němčina` or `slovenština`; Czech is the
  base and is never a span. The instruction states the label set, never the passage's language.
- **Provenance:** the translated passage is a `reference` source; `generation.upstream` names the
  tr.translate record, its generator and model, quality silver (the wording is the teacher's,
  the spans and labels are exact).

Smoke batch (`configs/generation/det_mixed_language.yaml`, Gemma 4 31B via OpenRouter,
2026-12-23): 24 translations (cs-sk 13, cs-de 9, cs-en 2: the direction is drawn per document),
23 mixed passages accepted (n_runs 0: 2, 1: 15, 2: 6), validation without problems, all
presentable. Samples: `data/generation/det-14-mixed-language/sample.md`.

Limits: whole sentences only (no word or phrase switching inside a Czech sentence); English,
German and Slovak only (no stop-word check for Polish or a Latin translator); the teacher's
Slovak can keep a Czech word (`chytrém telefóne`), which the profile does not catch; real mixed
documents stay with #14.

## Not generated here, and other limits

Each of the following is a known gap. For each one, the sampler refuses a configuration it
doesn't make, rather than mislabelling it.

- **Deterministic or annotation tasks of the catalogue not done yet:**
  - morph.inflect, lex.derivation and morph.syntax_constituents: they need MorfFlex, DeriNet or
    a reliable UD-to-school-constituent mapping (see [Words by UD annotation](#words-by-ud-annotation-and-every-form-of-a-lemma-28-35)).
  - tr.error_detect: it needs CzEng; WMT is benchmark-only. tr.align is generated from the
    Czech-original pivot (teacher translations; [teacher_generation_ext.md](teacher_generation_ext.md)).
  - corr.asr_cleanup: it needs spoken-style source text with a disfluency model.
  - seg.structure_restore: the v0.2 Wikipedia text has lost its markup, so headings could only
    be guessed.
  - The deterministic parts of hybrid tasks (metadata labels in cls.topic and cls.genre_register,
    infobox relations, connective-based discourse labels): these sit next to teacher targets
    and are left to #23 and the pilot (#8).
- **rw.anonymize:** only patterned identifiers are generated here. Persons, institutions and
  pseudonyms (inflected to the original case) need NER, coreference and morphology: the
  catalogue's teacher route and #58. Identifiers are inserted into contemporary text only, in
  fixed carrier wordings; real identifiers in running text are not used, so the passages that
  contain any are skipped. That screen is heuristic: a real passage can still hold an unscreened
  requested identifier (e.g. an address cued by a town only, with no postal code), which then
  stays unchanged in the target, wrongly. The synthetic route (complete annotation by
  construction, including the empty records) is mixed in for that reason; the insertion route is
  kept for natural backgrounds and checked by reading samples, not by ever more filters. Values
  are synthetic: reserved e-mail domains, rodná čísla and accounts that fail their checks; phone
  and ID card numbers have no public check and are random strings in realistic formats. A removal mode (deleting the value) is not offered: the remaining cue
  ("tel. ,") has no single right form.
- **Unsupported configurations:**
  - gen.format_convert to_format lines (records.lines is a held-out representation) and prose (the
    fixed sentence phrases cannot be stated to the student); the teacher route from enumerations in
    running text is not implemented;
  - whitespace_hyphenation operations dehyphenate and join_lines;
  - seg.split unit clause and input_layout ocr_lines;
  - seg.intruder difficulty hard (it needs a retriever);
  - gen.infill gap_unit phrase and continuation;
  - feature_identify with "neurčuje se", which the #3 renderer cannot express yet;
  - morphology on historical text (needs UDPipe and MorfFlex).
- **No MorfFlex:**
  - Spelling corruptions are checked against the pool's word forms (seen at least 3 times in
    non-OCR text) instead of MorfFlex. Context-dependent errors that are real words (mě/mně,
    byli/bily) are therefore never produced.
  - The ambiguity of a form in feature_identify comes from the treebank file, not from MorfFlex.
- **UD splits:** UD documents are assigned to splits by #2, not by the UD train/dev/test files.
  Training records may therefore contain sentences from UD test files, so UD-based scores
  elsewhere are not clean held-out scores.
- **Rendering (left to #24):**
  - Some combinations of representation and parameters do not yet match: selected-word
    lemmatization renders the whole lemmatized passage by default, and the default `word_slash`
    POS rendering shows UD codes when `tag_names` is `czech`.
  - `include_punctuation` and `tagset_scope` are not reflected by the renderer.
  - The canonical annotations are complete; the export must choose only compatible
    representations.
- **Ambiguous targets:**
  - Some reorderings and insertion points are ambiguous, and some intruders are coherent by
    accident.
  - The catalogue's judge filters for these belong to the pilot (#8) and are not applied here.
  - The scoring metrics (Kendall tau, within-one-gap) tolerate this ambiguity.
