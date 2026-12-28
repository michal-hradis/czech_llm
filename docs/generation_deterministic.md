# Deterministic and annotation-based targets (#22)

Generators whose target needs no teacher: it is the clean original behind a recorded corruption,
the document's own structure (order, paragraphs, gold sentences, wikitext markup), catalogue
metadata, manual UD annotation, or a value drawn in code (dates, identifiers, records, names).
Every target is therefore recomputed from the sources during validation. Page, OCR-layout and
text-processing tasks of the same kind are in [generation_documents.md](generation_documents.md);
the shared schema, sampling and runs are in [generation.md](generation.md).

- **Code:** `czech_gen/det/`, one module per family, collected in `det/__init__.py` (`MODULES`,
  and `TASKS`: task id → default sampler and generator).
- **Configs:** `configs/generation/deterministic.yaml` holds the original 15 tasks (diacritics,
  layout, spelling, punctuation, OCR correct/flag, reorder, split, intruder, insertion point,
  infill, period, the three UD morphology tasks). The other tasks have their own
  `configs/generation/det_*.yaml`, named in the table; seg.topic_segment, seg.section_type and
  seg.article_split run in `teacher_ext_segments.yaml`.
- **Records:** `generation.method` is `deterministic`, or `annotation` for UD; `generation.tools`
  names the algorithm or annotation source and version (e.g. the UD treebank commits in
  `$CZECH_CORPUS_DATA/raw/ud`); the corruption's seed and settings are the input's `derived` transform.

```bash
OUT=$CZECH_CORPUS_DATA/generation/det
uv run czech-gen sample   --config configs/generation/deterministic.yaml --out $OUT
uv run czech-gen generate --config configs/generation/deterministic.yaml --out $OUT
uv run czech-gen validate --config configs/generation/deterministic.yaml --out $OUT
```

Derived configs (`det_morph_inverse.yaml`, `det_mixed_language.yaml`) need sample and generate
twice, or `scripts/gen_chain.sh`; `det_mixed_language.yaml` also runs a teacher.

Production: the routes of the first production dataset are in `prod_local.yaml`
([production.md](production.md)). The second one (#108) adds capitalization, grammar, numeric,
temporal, abbreviation, lexical, UD-extraction, metadata, record, anonymization, inline-edit,
command-edit, renaming, alignment, continuation, text-restoration, language-span, section-type
and article-split routes (`prod2_local*.yaml`, `prod2_teacher.yaml`;
[production2.md](production2.md)).

## Supported tasks

| Task | Sampler → generator | Input and target | Configurations generated |
|---|---|---|---|
| `corr.diacritics_restore` | `strip_diacritics` → `restore_diacritics` | A clean passage is stripped of diacritics, fully or for a seeded 30–70 % of the words. The original is the target, with word edits. | removal full / partial / none; contemporary and historical (Wikisource before 1945) |
| `corr.whitespace_hyphenation` | `layout_reflow` → `restore_layout` | Single-line paragraphs are laid out as a narrow column with Czech hyphenation; 0–2 words are glued or split. Real hyphens are never split. Edits come from a character alignment widened to words. **join_lines** (#28): a column without word-boundary errors, unhyphenated in half the inputs; the target is the paragraph lines joined. **dehyphenate:** a hyphenated column; the target only rejoins the hyphenated words (the second part moves up a line), all other line breaks stay. keep_paragraphs false (join_lines / all only) also joins the paragraphs. | operations all / word_boundaries / join_lines / dehyphenate; keep_paragraphs; a share unchanged |
| `corr.spelling_correct` | `spelling_noise` → `spelling_inverse` | Clean contemporary text gets n typed misspellings: i/y, mě/mně, s-/z-, ú/ů, bje/bě, doubled letters, keyboard typos, capitalization. A misspelling that is itself a word form of the pool lexicon is never used. Each edit is typed and inverts one corruption. With `correct_only` (#136, error_types all) only the errors of one kind are inverted. The others stay in the target text, and the input always has at least one error of another kind (`configs/generation/prod5_spelling_scope.yaml`). | error_types all / typos / orthography / capitalization; n_errors 0–8; correct_only all / typos / orthography / capitalization |
| `corr.capitalization_restore` | `case_corruption` → `restore_case` | Only the letter case of a clean passage (contemporary text or a historical transcription, whose period capitalization is kept) is corrupted: the whole passage lower- or upper-cased, the capitals of sentence starts dropped, every capitalized or upper-case word inside a sentence lower-cased (names, places, acronyms as the source writes them), or a random 15–40 % of the words given missing or wrong case. Letters whose other case is not one letter (ß, ſ) are never recased. The original is the target, with one capitalization edit per changed word. Run config `configs/generation/det_capitalization.yaml` (#57). | corruption lowercase / uppercase / sentence_start / names / mixed / none |
| `gen.format_convert` | `catalogue_records` → `catalogue_records` (route `catalogue_metadata`) | 2–8 real catalogue records of one source with a subset of its fields: Wikisource works (název, autor, rok, žánr, překladatel), Kramerius items of semANT (název, druh, místo vydání, vydavatel, rok) and PSP stenographic records (označení, schůze, den, datum). The input is the records rendered as running text (fixed sentence phrases), bullets, a Markdown table, JSON, key-value blocks or a flattened table (table reconstruction: `flat_cells`, one cell per line with the header first, or `aligned_columns`, space-padded columns; how the table was flattened is stated in the instruction, `–` is an empty cell, and validation reads the cells back); the target is the records, presented as a Markdown table or JSON. Missing values (no author, no place) stay null; a field without any value is not shown. Values are verbatim unless `numbers` (years and sitting numbers become JSON numbers; JSON output only) or `dates` (the Czech date of a sitting becomes ISO) is asked for. Run config `configs/generation/det_records.yaml` (#28). | from_format text / bullets / markdown_table / json / key_value_lines / flat_cells / aligned_columns; to_format markdown_table / json; type_normalization none / numbers / dates |
| `corr.numeric_normalize` | `numeric_normalize_passages` → `numeric_normalize` | A clean prose passage with no number, date or time word gets 1–5 template sentences carrying full dates, counts, money amounts or measures of known value (see [Dates, times and numbers](#dates-times-and-numbers-28)). The target rewrites the requested types in the target form; an edit covers the number only (`pět` → `5`, `dvanáctého` → `12.`) or the whole date (→ ISO), with the value in `attrs`. Run config `configs/generation/det_numeric.yaml`. | target_form iso_date (dates) / digits (any) / words (numbers, currency, units); 8 % unchanged |
| `ext.metadata` | `metadata_start` → `catalogue_metadata` | The first 20–300 words of a Wikisource or semANT document text and one record of the catalogue values visible in it: nazev, autor, vydavatel (the source's exact form), misto (the catalogue's nominative, written in the text) and datum (the catalogue year). Only located values are requested (`fields`, at least two, one of them a title, author or publisher), so no field is null. Run config `configs/generation/det_metadata.yaml` (#34). | fields (subset of nazev, autor, vydavatel, datum, misto); noise transcription / ocr (from the document) |
| `gen.record_operations` | `record_operations` → `record_operations` (route `catalogue_metadata`) | 4–10 catalogue records of one source (the records of `gen.format_convert`) and a Czech command derived in code from a JSON plan: filter (an exact text value, a present or missing value, a number or sitting date less than / greater than / in a closed range; records without the value never match), sort (numbers and dates only, ties in input order, missing values last), project, project + deduplicate (first occurrence kept), count per value (groups in first-occurrence order, missing values as one group), join of two tables A and B by the unique title or designation (left or inner, A's order), and the combinations filter + sort, filter + sort + project and filter + count; #75 adds membership, substring / whole-word and AND / OR / AND NOT / NOT filters, two-field groups, min / max per group and keyed deduplication (first or last). **Route `synthetic_records`** (`record_operations_synthetic`, `czech_gen/det/record_synth.py`): 5–16 synthetic library holdings (and reader ratings) drawn in code with missing values, exact duplicates and repeated keys, for every operation including exact deduplication, two-key sorting, sums and joins on non-unique or two-field keys. `result` = empty asks for a filter nothing satisfies. Text fields are never sorted (Czech collation is not stated). Run configs `configs/generation/det_record_ops.yaml` (#28) and `det_record_ops_synthetic.yaml` (#75). | operation; from_format bullets / markdown_table / json / key_value_lines (join: markdown_table / json); to_format markdown_table / json; result nonempty / empty |
| `corr.punctuation_restore` | `punctuation_strip` → `restore_punctuation` | Punctuation of the scope is removed (and the text lower-cased) from Wikipedia, written UD or BUT-LCC news text. The target is the original, with runs of spaces collapsed as in the input (#66). A passage whose removal would glue or split words ("O(n)" -> "On") is not used. | scope commas_only / all_punctuation / punctuation_and_case; a share unchanged |
| `corr.ocr_correct` | `ocr_passages` → `ocr_reference` | **synthetic:** a clean historical transcription with OCR noise (the benchmark's confusion model) at the requested level. **aligned_real:** a real OCR passage, with its manual transcription as a `reference` source (see below). The original OCR lines are kept. Where word-level edits cannot restore the target exactly (a line break moved between unchanged words), the edits come from the character alignment (`common.restore_edits`, #66). | noise_level clean / light / medium / heavy; input_kind synthetic / aligned_real; spec `synthetic_from: transcription` also uses clean Wikisource transcriptions of 1945–1989 (default: historical clean text only) |
| `corr.ocr_flag` | `ocr_passages` → `ocr_reference` | The same target as `corr.ocr_correct`, rendered as flagged spans. | granularity word |
| `ext.temporal_expressions` | `temporal_passages` → `temporal_spans` | The same construction with dates (full, month, year), relative day and year words, times, durations, periods and weekly repetition, plus numeric distractors. Spans of the requested types with `attrs.hodnota`; relative words resolved against `reference_date`, else null. | types (drawn: all five, datum, or 2–3 of them); resolve_relative; 8 % empty |
| `seg.reorder` | `reorder_units` → `document_order_v2` | n consecutive units, shown in an order that is not the identity and keeps at most half of the items in place. The target is the document order. | unit sentence / paragraph / line (OCR lines); id_style; anchor_first |
| `seg.split` | `split_units` → `gold_segments` | Segments joined into one line. **sentence:** UD gold sentences only, and only where every segment has at least 3 words and final punctuation. **paragraph:** the source's paragraph breaks. **clause** (#28): 2+ contiguous UD clauses of one sentence (`syntax.clauses`), the gaps between them only spaces, commas, semicolons or dashes, no quotation, colon or abbreviation; each segment runs to the next clause start. **input_layout ocr_lines:** the joined text laid out as an unhyphenated column of 30–60 characters (transform `column`); segments are checked against the input with whitespace collapsed. | unit sentence / paragraph / clause; input_layout single_line / ocr_lines (not with clause); a share of single sentences with an inner period. Paragraph segments are prose only, with a share of single paragraphs (#171) |
| `seg.chunk_boundaries` | `chunk_units` → `chunk_starts` | 60–1,500 words as numbered units; the target is the numbers where a new paragraph or section begins, without the first unit. See [Text chunking](#text-chunking-171). | level section / paragraph; unit sentence / line / paragraph; chunk_words free / 100 / 200 / 300 / 500; a share without a break |
| `seg.intruder` | `intruder_items` → `inserted_item` | 3–9 sentences of one paragraph, with one sentence inserted at a non-initial position. The inserted sentence comes from another document of the same split, period, genre and text origin, in another component. **unit paragraph** (#28): 3–6 paragraphs of 12–150 words, the intruder a paragraph of another document chosen the same way (easy only). | unit sentence / paragraph; difficulty easy, or hard (#136, see below); may_be_none with a share without an intruder |
| `seg.insertion_point` | `insertion_gaps` → `removed_gap` | One sentence is removed, preferably one anchored by a connective or demonstrative. The remaining sentences are shown with the markers [1]…[n+1]. **unit paragraph** (#28): a middle paragraph of 3–5 removed, markers between paragraphs. | unit sentence / paragraph; may_be_none: a unit of another document, empty target |
| `seg.unit_align` | `align_versions` → `aligned_units` | Version 1: 3–8 sentences of one paragraph (ids 1, 2, …). Version 2 (ids A, B, …): the same text as source spans, resegmented (sentences merged 2:1 or split after a comma, semicolon, colon or dash 1:2) or laid out as lines of 35–70 characters (n:m), with OCR noise or stripped diacritics as a recorded transform of every unit, one or two units moved, 0–2 units left out and 0–2 sentences (lines) of another document added. Units correspond when their spans overlap (see [Unit alignment and continuation](#unit-alignment-and-continuation-28)). With `unit` paragraph (#14) version 1 is 3–5 paragraphs, merged or split at sentence ends, or cut into page-like chunks of 40–90 words. Run config `configs/generation/det_align.yaml`. | segmentation same / resegmented / lines; noise none / ocr / diacritics; reordered; allow_unaligned; unit sentence / paragraph; no plain copy |
| `seg.topic_segment` | `topic_sections` → `topic_segments` | **Wikisource:** 1–6 consecutive sections of a page whose wikitext marks the headings, with the headings removed; wrapped prose paragraphs collapsed to one line each, paragraph breaks kept (one a line) or removed. Only topical headings are used (not "I.", "Článek 3", "Obsah", "Poznámky"; a leading "II. " or "§ 4 " is dropped). **Synthetic:** a sampled Wikipedia document and 1–3 others of the same period, genre and text origin give 1–3 whole paragraphs each, joined; the document changes are the breaks. See [Document segmentation](#document-segmentation-34). Teacher titles: `topic_titles_teacher` ([teacher_generation_ext.md](teacher_generation_ext.md)). | titles none / original (not for synthetic); n_segments free / given (n_sections stated); paragraph_breaks; 7 % one section |
| `seg.section_type` | `typed_blocks` → `markup_block_types` | 3–12 consecutive blocks of a Wikisource page with marked headings or list items; the type of each from the markup (nadpis, položka seznamu shown with its "•" or number, hlavní text). The label set adds 1–3 distractor types that never occur in a transcription (popisek, inzerát, …) and ends with `jiné`; a present type left out (`omit_share` 0.2) makes its blocks `jiné`. | label_set_kind default_pool_subset / user_defined (other wordings with definitions); 8 % blocks of one type |
| `seg.article_split` | `page_fragments` → `page_articles` | A synthetic page: OCR line runs of 2–6 semANT periodical documents (different components, same period, genre and text origin) joined in reading order. The first may start and the last may end inside a sentence; the others start and end at sentence ends; runs with a blank line, a separator, a headline-like or list-like line inside are refused; some items end with " —". The fragments are the segments. | page_kind synthetic; titles none; 8 % one fragment |
| `seg.continuation_select` | `continuation_candidates` → `original_continuation` | 2–5 sentences of a paragraph as the context; the next 1–2 sentences are the original continuation among 2–5 candidates of as many sentences and 0.6–1.6 times its length, from other documents of the same kind and/or other places of the same document (not adjacent). The target is the candidate whose span starts right after the context. With `unit` paragraph (#14) the context is 1–2 paragraphs and the candidates whole paragraphs; `similar_documents` draws BM25-ranked hard distractors. | distractors other_documents / same_document / mixed / similar_documents; unit sentences / paragraph; may_be_none with a share (none_share 0.15) without the continuation |
| `gen.continue` | `continuation_prefix` → `source_continuation` | The beginning of a run of prose paragraphs (30–300 words) and its original continuation: the next 1–2 sentences, the rest of the paragraph (at least 20 words) or the next one, or 150–450 words of whole paragraphs. With `cut` mid_sentence the input stops inside a sentence. Wikipedia, BUT-LCC news and web, Wikisource transcriptions; not UD (headlines are merged into the text). See [Open-ended writing](#open-ended-writing-137). Run config `configs/generation/prod4_writing.yaml`. | length sentence / paragraph / long; cut sentence_end / mid_sentence |
| `gen.text_from_brief` | `brief_from_document` → `source_text` | A document split into its brief and the text the brief introduces: a news headline (the first line, or the catalogue title) and optionally its perex → the article; a Wikipedia entry title → its lead; an entry title and a section heading → the section; a web page title without the site name → the page text. The target is whole prose paragraphs of 40–450 words; `length` is its word count class. See [Open-ended writing](#open-ended-writing-137). | text_type news_article / encyclopedia_lead / encyclopedia_section / web_article; given title / title_lead (news); length short / medium / long |
| `gen.infill` | `infill_gaps` → `masked_original` | Gaps that the context constrains: a repeated word or a connective, a non-initial sentence, or a middle paragraph. **phrase** (#28, UD sources): the whole subtree (2–5 words, contiguous) of a non-initial NOUN/PROPN whose lemma occurs elsewhere in the passage, at most 2 gaps 40+ characters apart. The target is the removed text or the full passage. Continuation (text after the end) is gen.continue (#137). | gap_unit word / phrase / sentence / paragraph; n_gaps 1–3; output_scope |
| `cls.genre_register` (dimension genre) | `genre_passage` → `metadata_genre` | The label is the document's genre where it is fixed per source or sub-source: psp.cz, Wikipedia, Wikisource (by category), BUT-LCC news / discussions / web, UD by treebank (not Faust). semANT genres (guessed from periodical titles, defaulted for books) and `other` are not used. The label set is drawn without looking at the gold genre, so the offered labels say nothing about the answer: one of the fixed menus of 4 genres no two of which are easily confused (news / periodical / web, web / discussion, discussion / parliament, nonfiction / encyclopedic / scientific / periodical are never offered together), in a third of the records with one genre left out, and `jiné`. The answer is the gold genre if offered, `jiné` if it is left out and not confusable with any offered genre; otherwise the passage is not used. Run config `configs/generation/det_genre.yaml` (#34). | label_names czech_default / paraphrased |
| `cls.period_estimate` | `period_passage` → `metadata_period` | The label is the bucket of the document's year. Only documents whose year dates the language are used (the benchmark rule). Years and dates are masked. The label set is a `given` input. | granularity period / coarse / decade; years_masked |
| `morph.lemmatize` | `ud_sentences` → `ud_annotation` | 1–3 UD sentences, with the treebank lemmas anchored to the input. Selected words are verbatim token spans. With `length_bins`, longer contiguous passages of one document (#59). | mode all_words / selected; lemma_convention ud / dictionary |
| `morph.text_restore` | `text_restore_from_lemmas` → `restore_from_lemmas` | Derived from accepted `morph.lemmatize` records (`from_task`): the same passage with lemmas written over the words; the target is the original. See [inverse lemmatization](#inverse-lemmatization-59). | mode all_words / selected; n_selected 1–6; features none / given |
| `morph.word_extract` | `ud_word_passages` → `ud_word_spans` | 1–3 UD sentences and a criterion of the manual annotation sampled in code (see [Words by UD annotation](#words-by-ud-annotation-and-every-form-of-a-lemma-28-35)): a part of speech, a part of speech with one feature value, or the head words of a dependency relation. The target is the matching tokens, verbatim with offsets, label `slovo`. Run config `configs/generation/det_ud_extract.yaml`. | criterion upos / feature / deprel; result nonempty / empty |
| `morph.syntax_constituents` | `ud_syntax_sentences` → `ud_syntax_spans` | One UD sentence and a plan sampled in code (see [School constituents and clauses](#school-constituents-and-clauses-28)): 1–3 members (podmět, přísudek, předmět, příslovečné určení, přívlastek) of a simple sentence, or the main and/or subordinate clauses of a sentence of at least two clauses. The Czech request (`command`) states the conventions of the answer. The target is spans of the sentence labelled with the requested names, recomputed from the manual dependencies. Run config `configs/generation/det_syntax.yaml`. | constituents (sampled); extent full_phrase / head_word |
| `morph.pos_tag` | `ud_sentences` → `ud_annotation` | UD UPOS, as above. In selected mode, categorially ambiguous words. | mode; tag_names; tagset_scope (rendering) |
| `morph.feature_identify` | `ud_sentences` → `ud_annotation` | One word with 1–3 requested UD features, or "all". Forms that the treebank annotates with several feature sets are preferred. | features; n_words 1 |
| `morph.lemmatize`, `morph.pos_tag`, `morph.feature_identify` (route `tool_silver`) | `tool_sentences` → `tool_annotation` | The same tasks on general-corpus passages (contemporary, historical, OCR) from one stored UDPipe annotation; silver. See [Tool-silver morphology](#tool-silver-morphology-52). Config `configs/generation/morph_tool.yaml`. | as above; period contemporary / historical; lemma_convention dictionary |
| `morph.text_restore` (route `tool_silver`) | `text_restore_from_lemmas` → `restore_from_tool_lemmas` | Derived from tool-route `morph.lemmatize` records; features from the same stored annotation; no OCR. | as the UD route |
| `morph.word_extract`, `ext.lexical_match` any_form (route `tool_silver`) | `tool_word_passages` → `tool_word_spans`, `tool_lexical_passages` → `tool_lexical_spans` | The UD-route plans over the stored tool annotation (predicted UPOS, features, relations, lemmas); silver. | as the UD routes |
| `morph.agreement_transform` (route `ud_gold`) | `agreement_ud_passages` → `agreement_rules` | 1–5 UD sentences narrated in the first person singular; the narrator's gendered words (l-participles, past být, predicative adjectives and passive participles) get the other gender. Every new form must be attested ≥ 2 times in the UD treebanks with ≥ 95 % of its lemma+features (otherwise the passage goes to the teacher route). See [Agreement transforms](#agreement-transforms-28).<br>**Unchanged:** 7 % (fem->masc of an already masculine passage, or the reverse). **Config:** `configs/generation/det_agreement_ud.yaml`. | category gender; direction masc->fem / fem->masc |
| `gen.minimal_pairs` (route `ud_gold`) | `minimal_pair_passages` → `minimal_pair_rules` | 1–3 UD sentences of one paragraph changed in one property by rule (see [Minimal pairs](#minimal-pairs-28)): negation of the predicate of one-clause sentences (form attested in the UD treebanks), an explicit new date / year or every year shifted, a number in digits replaced within its agreement class or ×10. The target is {puvodni, zmenena} per sentence with the property; every changed sentence is re-analysed with UDPipe.<br>**Empty:** 10 % of date and quantity instances have no sentence with the property (`[]`). **Config:** `configs/generation/det_minimal_pairs.yaml`. | property negation / date / quantity; n_sentences 1–3 |
| `morph.inflect` (route `morfflex`) | `inflect_ud_phrases` → `inflect_morfflex` | A phrase of a UD Czech sentence (a noun with 0–2 agreeing adjectives, a proper name, an adjective, a verb), every form generated by MorfFlex CZ 2.0 (see [Lexical resources](#lexical-resources-inflection-and-derivation-127)): a requested form, a paradigm ({pad, cislo, tvar} or {osoba, cislo, tvar}) or the original form in the sentence with a gap. Variants by MorfFlex's variant mark.<br>**Empty:** the singular of a plurale tantum (`empty_share`). **Config:** `configs/generation/det_inflect.yaml`. | mode single_form / paradigm / in_context; pos noun_phrase / proper_name / adjective / verb; paradigm_scope singular / plural / both / present / imperative; variants |
| `lex.derivation` (route `derinet`) | `derivation_ud_words` → `derivation_derinet` | A noun, adjective or verb lemma of a UD Czech sentence and its base word or derivatives of a DeriNet-labelled type from DeriNet 2.3 (DeriNet as the authority, see [Lexical resources](#lexical-resources-inflection-and-derivation-127)), items frequent (DeriNet corpus count ≥ `min_count`), MorfFlex lemmas, by frequency, cut to max_items. DeriNet links include etymological ones (neděle ← dělat); no synchronic filter is reliable, so the base_word and all_derivatives instructions say that etymological derivation counts (#66).<br>**Empty:** diminutives of abstract and action nouns only (`empty_share`). **Config:** `configs/generation/det_derivation.yaml`. | relation (base_word, diminutive, female, possessive, aspect_counterpart, all_derivatives, adjective (#28: denominal ADJ children of a noun, possessives excluded); root, abstract_noun, agent_noun disabled: etymological roots and no DeriNet label); depth direct / all (diminutive, all_derivatives); max_items 1–6 |
| `rw.anonymize` | `identifier_insertion` → `anonymize_target` | Two routes (spec `synthetic_share`, 0.35 by default). **Synthetic:** a short notice, letter or minutes assembled from a fixed pool of neutral sentences (no digit, identifier or identifier cue), so the annotation is complete by construction; it includes empty records (nothing requested, or no identifier at all); the sampled document is only the sampling unit (a context source), none of its text is used. **Insertion:** a clean contemporary passage with no identifier-like string of its own (digit groups, e-mails, birth or address cues) — a heuristic screen, see the limitations. Either gets 1–4 carrier sentences or contact blocks with synthetic identifiers at recorded positions: phone numbers, e-mails (reserved example domains, RFC 2606/6761), birth dates, rodná čísla (agreeing with the person's birth date but deliberately failing the mod-11 check) and ID card numbers, bank accounts (deliberately failing mod-11) and postal addresses. Besides the n_targets mentions of the 1–3 requested types, identifiers of other types and never-requested distractors (other dates, case reference numbers) are inserted and must stay; a value may be mentioned twice. Fictitious person names are context only. The target replaces exactly the requested identifiers. Run config `configs/generation/det_anonymize.yaml` (#28). | types (subset of phone_numbers, emails, birth_dates, id_numbers, bank_accounts, addresses); mode placeholder ([TELEFON 1], numbered per type in order of first mention, the same value the same number) / marker ([ANONYMIZOVÁNO]) / mask (letters and digits → X); n_targets 0–6 |
| `rw.entity_replace` | `person_mentions` → `rename_target` | The instruction names one person (first name and surname) and a new name of the same gender. Template sentences (all seven cases, prepositions, agreeing verbs, titles, addresses) mention the person n_mentions times and 0–3 distractor people: another person, the same first name, a family member of the other gender (Nováková next to Novák), a similar surname (Nováček), the same surname with another first name. Names come from an explicit declension table (12 + 12 first names, 22 surname families; see [Renaming a person](#renaming-a-person-58)). **Synthetic:** the sentences with 0–3 neutral fillers form the passage (the sampled document is only the sampling unit). **Insertion:** the sentences go, in order, after sentence ends of a clean contemporary passage that holds no surname form of the table. The target replaces each mention of the person by the new name in the same case and form. Run config `configs/generation/det_entity_rename.yaml` (#58). | gender male / female; mention_style full_name / full_and_surname; n_mentions 0–6 |
| `rw.register_transfer` (route `colloquial_injection`, target_register `standard_from_colloquial`) | `colloquial_forms` → `standard_original` | 1–4 standard sentences of the UD Czech treebanks get common colloquial forms (obecná čeština) in a seeded 50–90 % of the words a rule applies to, chosen by the manual UPOS, lemma and features: adjective endings -ej / -ýho / -ýmu / -ým / -ejch / -ejm / -ejma / -ý for -é, instrumental plural -ama / -ema, sem / sme / ste, the protetic v- (von, vokno, vobchod), bejt, mlíko, polívka. The original span is the target; only the injected forms differ (keep_vocabulary true). A share (`unchanged_share`) is already standard and stays unchanged. Run config `configs/generation/det_colloquial.yaml` (#34). | sentences 1–4; unchanged_share |
| `corr.grammar_correct` (error_source `synthetic`) | `grammar_corruption` → `grammar_inverse` | 1–3 UD Czech sentences.<br>**Errors:** 1–5 grammatical errors, written by replacing a word with another form of its lemma. The form must be attested at least twice in the same treebank file and differ only in the error's feature. The treebank's dependency relations name the word it agrees with:<br>• *agreement:* an adjective or determiner of a noun gets another case or number;<br>• *case:* a noun governed by a preposition gets another case. The case must be one the preposition never governs, by an explicit table and by the treebank;<br>• *verb_form:* a verb with a subject of the same number gets the other number. For a past participle the subject must be a common noun or a pronoun.<br>**Excluded:** syncretic forms that could be correct, and capitalized words inside a sentence (names).<br>**Edits:** typed MORPH. With also_spelling, 60 % of the inputs also get 1–2 SPELL misspellings from `corr.spelling_correct`. The finer error kind is in the derivation recipe. At most 30 % of the words are edited.<br>**Unchanged:** 15 % of the inputs.<br>**Config:** `configs/generation/det_grammar.yaml` (#34). | also_spelling; error_source synthetic |
| `corr.abbreviation_expand` | `abbreviate_full_forms` → `expand_abbreviations` | A clean contemporary passage. Full forms are abbreviated by an explicit table of 24 rules, which apply only where the abbreviation is usual and unambiguous:<br>• expressions such as například → např., a tak dále → atd., mimo jiné → mj., takzvaný → tzv.;<br>• a word before a number or a name: roku/roce → r., číslo → č., náměstí → nám., svatý → sv., profesor → prof.;<br>• a unit word after a number: min., hod., Kč, km, tis., mil., mld., %.<br>**Edits:** at most 6 per passage, and at most 2 of one abbreviation. A period that ends the sentence merges with the abbreviation's own ("a tak dále." → "atd.").<br>**Target:** the original passage; each edit is exactly one abbreviation span.<br>**Excluded:** passages that already contain an abbreviation.<br>**Unchanged:** a few passages without full forms are kept (`unchanged_keep`).<br>**Config:** `configs/generation/det_abbreviations.yaml` (#34). | scope all; inflect true |
| `ext.lexical_match` | `lexical_passages` → `lexical_spans` | A clean passage (contemporary or historical transcription) and a search request derived in code from a JSON plan (see [Exact lexical search](#exact-lexical-search-and-delimited-spans-28)): occurrences of a term under a stated matching rule, the sentences or paragraphs containing it, the unit a verbatim excerpt comes from, units by a Boolean condition or word proximity, or the text between named delimiters. The target is verbatim spans with offsets, label `shoda`. Run config `configs/generation/det_lexical.yaml`. | operation occurrences / context / quote_source / boolean / proximity / delimited; matching exact_word / exact_string / ignore_case / ignore_case_diacritics; result nonempty / empty |
| `ext.language_spans` | `mixed_language_from_translations` → `language_spans` (`from_task: tr.translate`) | A clean Czech passage (3–7 sentences of one paragraph) of another document gets 0–2 runs of 1–2 sentences of an accepted teacher translation (cs-en / cs-de / cs-sk) inserted at sentence boundaries (see [Mixed-language passages](#mixed-language-passages-14)). The target is the inserted runs labelled angličtina / němčina / slovenština. Run config `configs/generation/det_mixed_language.yaml`. | n_runs 0 / 1 / 2; language en / de / sk (one per passage) |
| `ext.lexical_match` (route `ud_gold`) | `ud_lexical_passages` → `ud_lexical_spans` | 1–3 UD sentences; every form of a noun, adjective or verb lemma, or the sentences containing them, from the manual UD lemmas (see [Words by UD annotation](#words-by-ud-annotation-and-every-form-of-a-lemma-28-35)). Run config `configs/generation/det_ud_extract.yaml`. | operation occurrences / context; matching any_form; result nonempty / empty |

## Parameters and input length

Samplers derive from `DetSampler` (`czech_gen/det/common.py`), which follows these rules:

- **A configured value is never replaced.** A spec value, fixed or a choice, is what the record
  says and what the input is.
- **Unsupported values are refused up front.** Each sampler declares which values it can
  generate (`SUPPORTED`). A spec that asks for another value stops the run when it is set up
  (`check_spec`, a `SpecError`). Examples:
  - seg.intruder unit `paragraph`;
  - corr.ocr_correct `keep_line_breaks: false`;
  - gen.infill gap_unit `paragraph` with only `n_gaps: 3`;
  - feature_identify `n_words: 2`.
- **Unconfigured defaults.** An unconfigured parameter takes its catalogue default. If the
  sampler cannot generate that default, it takes the first supported value, and the record says
  so. One exception: seg.intruder defaults to `hard` in the catalogue, but an unconfigured
  difficulty stays `easy` (the configs written before #136 meant easy); hard must be configured.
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
  - **`tool_silver`** (`tool_annotation`, generator `restore_from_tool_lemmas`, config
    `configs/generation/morph_tool.yaml`, #52): UDPipe lemmas of general-corpus passages,
    contemporary and historical, with `features: given` from the same stored annotation. No OCR
    passages, as for the teacher route. Silver; the tool and model are in `generation.upstream`.
    A record of an unregistered forward generator gives no inverse instance.
- **Ambiguity.** Lemmas lose number, tense, negation and degree. In all_words mode without
  features, the original is one plausible reconstruction, not the only one, so exact match is a
  diagnostic. The selected and feature-conditioned variants are more recoverable.

- **Length.** With `features: given` in all_words mode the input is about six times the output;
  120–500-word passages can then exceed a 4096-token training `max_length`. The configs'
  `length_bins` set the share of such passages.

## Tool-silver morphology (#52)

A CPU route for morphology on general-corpus text, next to UD gold (#22) and the teacher route
(#23). UDPipe 1 (`ufal.udpipe`, MPL 2.0; `uv sync --extra morph`) with the UD 2.5 Czech-PDT model
(`czech-pdt-ud-2.5-191206.udpipe`, CC BY-NC-SA 4.0, LINDAT handle 11234/1-3131; under
`$CZECH_CORPUS_DATA/resources/udpipe/`, never in the repository) annotates a window of each
document once. Six tasks project that one annotation (route `tool_silver`):

- **One annotation, stored** (`czech_gen/det/tool_annotation.py`). The store is a directory named
  by the spec (`annotation: {store: PATH}`, relative to the data root; optional `model`, `parse`,
  `window_chars`, `seed`). `manifest.json` records the tool version, the model file and its
  sha256, the parser setting, the window rule and the convention (UD Czech, UD 2.5 Czech-PDT
  conventions, predicted). `part-*.jsonl` holds one document per line: its id, text sha1, the
  window and its sentences with tokens (form, lemma, UPOS, PDT tag, features, head, relation,
  offsets) and multiword tokens. A store of another configuration in the same directory is
  refused; a document whose text changed is not served.
- **Alignment is checked, not repaired.** Offsets come from the UDPipe tokenizer
  (`tokenizer=ranges`). Every token and multiword token must be the document text at its
  offsets, and the offsets must increase. A sentence that fails is dropped and counted.
- **Windows.** A document of at most `window_chars` (default 6000) characters is annotated whole.
  From a longer one, whole paragraph blocks are annotated from a seeded block on, up to
  `window_chars`. The window depends only on the document and the store's rule.
- **On demand or in advance.** A sampler annotates a document the first time it reads one, so a
  run needs no separate step. `czech-gen annotate --config C --workers N` fills the store in
  advance, for the documents the tool-route tasks will try first: per task, in the sampler's own
  seeded order and one per split component, `--factor` (default 3) per wanted instance of each
  mixture cell. Both ways give the same entries. Every task of every run that names the store
  sees the same tokens for a document; nothing is annotated twice.
- **Changed documents.** A stored document whose text changed since (another text sha1) is an
  error naming the document and the fix, in sampling, validation and `annotate`; it is never
  silently skipped. `czech-gen annotate --config C --refresh` annotates the changed documents
  again (the planned ones and every changed stored document of the pool); the new entry
  replaces the old. A new dataset version can instead use a new store.
- **The same samplers and generators as UD gold.** `tool_sentences` / `tool_annotation`,
  `tool_word_passages` / `tool_word_spans` and `tool_lexical_passages` / `tool_lexical_spans`
  are the UD-route classes of `morphology.py` and `ud_extract.py`, reading the stored annotation
  instead of the treebank (`czech_gen/det/morph_tool.py`). The UD-route sampling is unchanged.
  Differences:
  - Passages are 1–3 tool-segmented sentences, or with `length_bins` longer runs within a
    paragraph. They must look like prose: a capital at the start, sentence punctuation at the
    end, no blank line, no word broken over a line, at least 60 % letters, Czech. A single line
    break is kept in OCR and transcriptions (layout) but not used in born-digital text, where
    it ends a heading the tool joined with the next sentence.
  - Multiword tokens (abych) and several words in one whitespace token are excluded, as in the
    UD route. UD treebank documents are never used, because they have gold.
  - The period follows the document (historical before 1945). The lemma convention is
    `dictionary`: UDPipe gives modern lemmas where it knows the form, and the three period
    lemmas of the UD route are mapped. Selected words have at least two letters.
  - Hard words for feature_identify are forms ambiguous across all UD treebanks, a stand-in for
    MorfFlex.
  - Features are harmonized with the newer UD release of the treebanks
    (`tool_annotation.harmonize`):
    - Polarity is kept only on ADJ, ADV, VERB and AUX. UD 2.5 also put `Polarity=Pos` on
      nouns, numerals and pronouns.
    - `Aspect=Imp` is added to `být` (AUX).

    The tool gives no aspect for many full verbs, so a feature_identify "all" request on such a
    verb is rejected. Other convention differences remain: PDT-C tags some particles PART where
    UDPipe gives ADV, foreign words X where it gives PROPN, and "milion" NUM where it gives NOUN.
- **Provenance.** Records carry `label_quality: silver`, and `generation.tools.udpipe` holds
  the tool, the model and its sha256, the parser and window settings, and the store. Validation
  recomputes every target from the stored annotation (`rechecked`).
- **Throughput and coverage** (Ryzen 5 2600X, measured on the v0.2 train split):
  - `czech-gen annotate --workers 4` (tagger and parser) annotated 2,822 documents (94,202
    sentences, 1.67 M tokens with punctuation) in 233 s. That is 7.2 k tokens/s and 12
    documents/s, or 1.8 k tokens/s per process. No sentence failed the alignment check.
  - A single process tags without parsing at about 4.7 k tokens/s and with parsing at about
    2.3 k tokens/s. `parse: false` is therefore about twice as fast, but the dependency
    criteria of `morph.word_extract` then have no relations.
  - The store takes about 60 KB per document (204 MB for 3,469 documents).
  - The full `morph_tool.yaml` run then needed no further annotation:
    - 1,500 records: 400 lemmatize, 200 pos_tag, 200 feature_identify, 300 text_restore,
      200 word_extract and 200 lexical_match;
    - all accepted except 1 feature_identify "all" request on a full verb without a tool
      aspect, which was rejected;
    - each `sample` and each `generate` took under 40 s, including the 7 s pool load;
    - export: 1,697 training examples.
  - **Yield on corpus documents** (not the token coverage below): about a quarter to a third
    of the documents tried give no passage:
    - 208 of 608 for lemmatize;
    - 121 of 321 for lexical_match, which needs a lemma with several forms.
  - Of the forward lemmatization records, 78 were OCR passages, which text_restore does not
    use.
- **Against UD gold** (`czech-gen tool-agreement --config configs/generation/pilot_morph_check.yaml
  --out DIR`, `czech_gen/det/morph_eval.py`):
  - **Sample.** UDPipe tokenizes and annotates the input text of every instance sampled by the
    teacher check of #8, the same sentences. Tokens are matched by exact offsets. On these usable
    UD instances the exact-offset token coverage was 100 % (all 900 instances, 27,530 gold
    tokens; the tokens of the three tasks are counted together; 460 requested feature values).
    This is not the yield on corpus documents, which is above.
  - **Feature scoring** counts spurious features as well as missing ones: exact match of the
    token's whole feature set, and micro F1 of (feature, value) pairs, over the inventory of
    feature_identify.
  - **Groups.** The model was trained on PDT training data, which the PDT-C training files
    contain, so results are split by group. All values are %:

    | group | tokens | UPOS | lemma | feature set exact | feature F1 | requested features (feature_identify) |
    |---|---:|---:|---:|---:|---:|---:|
    | PDT-C train (in the tool's training data) | 21,275 | 95.1 | 97.6 | 89.3 | 96.1 | 95.6 |
    | PDT-C dev + test | 5,117 | 95.1 | 96.4 | 87.0 | 94.6 | 98.8 |
    | CAC, FicTree, CLTT, PUD | 1,138 | 97.9 | 96.5 | 85.7 | 93.5 | 96.8 |

  - **Training overlap.** Accuracy on the PDT-C training files is close to that on dev + test.
    This alone does not show how much of the remaining disagreement is convention rather than
    model error; that would need a manual error analysis.
  - **Known convention differences.** Without the harmonization, feature-set exact match is
    57 % and feature F1 is 89 %, almost all from `Polarity=Pos` on nouns. Among the remaining
    UPOS disagreements, some recurring ones are known convention differences of the newer
    release:
    - particles (jen, ještě, už) tagged ADV where the treebank has PART;
    - foreign words in names tagged PROPN where it has X (New, Inc);
    - "milion" tagged NOUN where it has NUM;
    - common nouns in names.

    Recurring lemma differences include "milión" for milion, "lepší → dobrý" (the treebank keeps
    "lepší"), "lidé → člověk" and "léta → rok".
  - **Teacher for comparison.** On the same sentences the teacher route (Gemma 4 31B, #8,
    docs/pilot.md) had UPOS 92 %, lemma 93 % and requested features 79 %. It also had 82–93 %
    accepted records, against 100 % here.
  - **Inspection.** A human-readable sample of contemporary, historical and OCR annotations,
    and the tool–gold disagreements, is in
    `$CZECH_CORPUS_DATA/generation/morph-tool-smoke/inspect.md`. It contains restricted text.
    Historical text shows the expected losses: archaic verbs are taken for nouns ("jmu" →
    NOUN "jma"), and subject and object are confused around them.
- **Recommendations (#52; provisional starting point, to revisit with more measurements).**
  - **Routes.** On general contemporary text, the tool route can be the main silver source. It
    costs CPU only, and on the evaluated UD sentences it agreed with the gold better than the
    teacher did: UPOS 95 % against 92–95 %, lemma 96–98 % against 93–95 %, requested features
    96–99 % against 73–79 %. This was measured on contemporary treebank text only. On historical
    and OCR text neither route has been measured against gold, so no claim is made about which
    is better there. UD gold stays the reference for the conventions.
  - **Starting mixture per task**, gold : tool silver : teacher silver (provisional):
    - contemporary text: 1 : 2 : 0;
    - historical transcriptions: 0 : 1 : 1, with no gold. The two silver routes are mixed
      because neither is measured on this domain;
    - OCR: tool silver only, for the forward tasks. No inverse restoration (text_restore) from
      uncorrected OCR, whose target would be OCR text.

    Lower the share of word_extract's deprel criterion (dependencies are the tool's least
    checked output) and of feature_identify "all", which lacks the aspect of many verbs.
  - **Mechanical checks only.** Keep every mechanically valid silver record; there is no
    accuracy gate.
  - **Follow-ups (non-blocking).** These would refine the weights:
    - a MorfFlex check of historical tool lemmas;
    - a MorphoDiTa comparison;
    - the paired rerun on the local FP8 teacher.
- **Limits.** The labels are the tool's, trusted as given, so errors of UDPipe 1 carry into the
  targets. UDPipe 1 is less accurate than UDPipe 2 or MorphoDiTa, and less accurate on
  historical spelling and OCR text than on its PDT training data. The catalogue's MorfFlex check
  of historical lemmas is not done (MorfFlex is not installed).
- **Rights (#52 decision).** Newly generated annotations are not treated as inheriting the
  model's licence. No copyright is claimed in automatically generated annotations, and they need
  no CC0 or other label. A tool-silver record carries no tool licence and is not excluded from
  any subset because UDPipe made it. The source texts keep their actual rights (the record's
  sources and their redistribution class, as in every route), and so do existing gold
  annotations, including database rights. The model, its sha256 and the tool version are kept
  in `generation.tools.udpipe` for reproducibility.

## Dates, times and numbers (#28)

`czech_gen/det/numeric.py` builds `corr.numeric_normalize` and `ext.temporal_expressions` from
values drawn in code, so the value of every expression is known.

- **Two backgrounds** (run-config key `synthetic_share`, default 0.35, the share of the
  contemporary documents tried that take the synthetic route; since only ~4 % of real
  passages pass the screen, the realised share of synthetic records is higher, about 60 %):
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
    unconverted value. These records keep natural, on-topic backgrounds; check them by reading.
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

Operations a draw cannot serve (e.g. join_multi with a bullets input, an empty result for a non-filtering operation) are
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
  the input uses the same convention, so the student can mirror it. The table is in
  `czech_gen/det/rename.py`.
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
  the page's wikitext, ambiguous matches unreliable. Wikipedia headings are unmarked plain lines;
  seg.topic_segment recognizes them by a heuristic (#171, below). Its synthetic multi-document
  variant is capped at 25 % by the catalogue (`synthetic_share`, default 1 as in the configs
  before #171; `titles=original` is refused there). seg.article_split uses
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

## Text chunking (#171)

`czech_gen/det/chunks.py`; `configs/generation/chunks_smoke.yaml`, `prod5_chunks.yaml`.

- **Task.** `seg.chunk_boundaries` numbers the sentences, printed lines or paragraphs of a text and
  asks only for the numbers where a new chunk begins. The model does not copy the text, so long
  inputs are cheap and the wording cannot change.
- **Boundaries.** Level *paragraph*: consecutive prose paragraphs of Wikipedia, BUT-LCC and
  Wikisource. Level *section*: consecutive sections of Wikipedia articles and Wikisource pages, with
  the headings removed. Documents are never joined. Asking for both levels means two requests.
- **Wikipedia headings** have no markup. One or two short capitalised lines without final
  punctuation, after prose and directly before prose, are a heading. A section with any other
  non-prose line (list, table, formula) is not used, nor are "Literatura", "Reference" and the like.
- **Chunk size.** With `chunk_words`, the target is the subset of the real breaks whose chunk lengths
  have the least squared difference from the size. The text must have at least 1.5 times that many
  words.
- **Paragraph filter.** `seg.split` with unit paragraph uses the same prose test. Before it, about
  45 % of the paragraph records had a target that was very short or did not end like a sentence.
  `scripts/paragraph_drop_list.py` lists the older records that fail it, for `drop_records` of an export.
- **Limits.** Historical breaks come only from Wikisource, mostly paragraphs: few of its pages have
  usable sections. OCR pages have no reliable breaks. Dialogue in fiction gives a paragraph per
  utterance. A source's division is one of several valid ones, so scoring needs a tolerance.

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
- **Limits.** Contemporary UD text only; most lemma searches find one or two forms. School
  constituents are generated separately (next section).

## School constituents and clauses (#28)

`morph.syntax_constituents` (`czech_gen/det/syntax.py`) maps the manual UD dependencies of one
sentence to Czech school analysis. As for `morph.word_extract`, a JSON plan (`plan`, never shown)
gives the Czech request (`command`) and the answer, and validation recomputes the answer from the
treebank. The request names the constituents and states every convention the answer depends on;
sentences whose analysis the mapping does not decide are skipped, never labelled.

- **Members, simple sentences only** (one clause; the root a verbal predicate or a nominal
  predicate with a copula; no coordinated predicates):
  - podmět = nsubj, nsubj:pass; předmět = obj, iobj, obl:arg; příslovečné určení = obl and
    advmod (not particles: PART, advmod:emph); přívlastek = amod, nmod, det, nummod and a
    non-finite acl. Coordinated members belong to the first member's label.
  - přísudek = the root with aux, aux:pass, cop, expl:pv, expl:pass; a modal or phase verb
    (moci, muset, chtít, mít, smět, umět, začít, přestat …) with its infinitive. One span per
    contiguous piece ("nebude | spěchat"). Other xcomp (doplněk) are skipped.
  - full_phrase: the member's subtree with its preposition, dependents and coordinated members,
    without edge punctuation or edge particles ("také na syna" → "na syna"); a span inside
    another of the same label is not listed. head_word: the head word of each member and of
    each coordinated member, without the preposition.
  - obl:arg is annotated in every treebank we use (UD 2.x from PDT-C: CAC 10.9k obl:arg vs
    26.8k obl, FicTree 4.9k vs 9.8k, PDT 79k vs 169k), so předmět vs příslovečné určení follows
    the treebank's valency decision; the request defines předmět as a required complement.
- **Clauses:** heads of advcl, ccomp, csubj, acl:relcl and finite acl are subordinate; a verb
  coordinated with a clause head is a clause of its own with its own subject or conjunction, or
  when its person, number or gender (with its auxiliary) differs from the head's, so its
  unexpressed subject is another one ("Petr zůstává doma | a večer mu zavolám"); otherwise it is
  a multiple predicate, one clause, as the request says. A coordinated predicate whose subject
  features cannot be read (an infinitive, an imperative) makes the sentence unusable. Clause
  requests are worded neutrally ("v následujícím textu"), never presupposing a souvětí. A clause is its
  words minus embedded clauses, without separating commas; the subordinating conjunction or
  relative word belongs to it, a coordinating conjunction to the clause it introduces. Requests
  with an answer use sentences of at least two clauses; the empty request asks a simple
  sentence for its subordinate clauses.
- **Skipped:** sentences with quotation marks or a colon (direct speech is ccomp in UD) or an
  abbreviation (Abbr=Yes: its period is a token of its own), a
  subordinate clause without a conjunction or a relative / interrogative word (reported speech
  without quotation marks: "…, nastal čas uvažovat o prodeji, říká"), appos,
  dep, orphan, parataxis, obl:agent (a předmět in school grammar), transgressives (advcl:pred,
  non-finite advcl such as "než nemít souseda"), numeral heads (nummod:gov, det:numgov: "pět
  lidí"), copulas with an adverbial, numeral or prepositional predicate ("tady je", "školáků je
  málo", "jsem v záhadě"), prepositional nmod of a
  nominal predicate (UD attaches clause adverbials there: "jsou ve skutečnosti příspěvky"), a
  requested span that is not contiguous (a main clause interrupted by a relative clause), and
  for head_word a head of a multiword name (flat, fixed, compound).
- **Yield:** of the 18,929 PDT-C dev sentences of 4-40 words, 22 % are usable for members (the
  main losses: quotation marks or a colon 12 %, abbreviations 10 %, coordinated predicates 9 %,
  relative and other clauses 18 %, adverbial copulas 6 %) and 60 % for subordinate clauses.
- **Smoke** (`det_syntax.yaml`, 200 records, v0.2 train, 8,317 eligible UD documents): 337
  documents tried, 137 without a usable sentence; 200 accepted, 0 rejected; 150 member and 50
  clause requests (30 head_word), 27 empty answers; sampling took 29 s; 200 exported examples (grouped, span_list,
  json_records; inline_tags is excluded because most labels are not valid tag names). A
  reading of 40 random records found the answers consistent with school analysis except where
  the treebank's attachment differs from it (a locative attached to a noun object: "má sídlo v
  Duncanu" gives the předmět "sídlo v Duncanu").
- **Not done:** a tool_silver route over the UDPipe annotation (#52): the catalogue requires two
  parsers to agree and one UDPipe model is installed; historical text (no treebank);
  doplněk, přístavek and several-clause member analysis.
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
semANT page and its Wikisource text are transcription errors, edition spellings ("peron" →
"perón") or punctuation and case changes, not OCR errors. Of 452 passages tried in v0.2 train,
244 found no matching span, 208 had differences that are not OCR errors (27 of them by the
lexicon rule), and 16 were accepted, all without edits. So `aligned_real` gives real OCR inputs
with a verified "no change" target (controls against over-correction) and its cells stay short;
the correction signal comes from synthetic noise. A faithful reference needs a ground-truth set
of the same edition, which v0.2 does not have.

**How much weight these references carry.**
- **Agreement is evidence, not verification.** An aligned_real record only shows that the OCR
  agrees with a transcription that may be of another edition. The alignment also leaves out
  partially matching first and last words.
- **Records stay distinguishable.** These records keep `input_kind: aligned_real` and their
  `reference` source, so #8 can inspect or weight them apart from synthetic records.
- **OCR line order is weaker too.** seg.reorder with unit `line` takes the order of lines as
  semANT serialized them, which can contain discontinuities. These records have `text_origin:
  ocr` and unit `line`.

## Licences and caches

- **Licences.** Most morphology records rest on CC BY-NC-SA sources (PDT annotation), and
  semANT and BUT-LCC documents are restricted. Each record's source `doc_id` leads to the
  document licence, so the export can build an NC-free or redistributable subset.
- **Caches.** The pool lexicon (spelling, OCR checks), the Wikisource structure index and the
  DeriNet index are cached in `$CZECH_CORPUS_DATA/generation/cache/` on first use.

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

Limits: whole sentences only (no word or phrase switching inside a Czech sentence); English,
German and Slovak only (no stop-word check for Polish or a Latin translator); the teacher's
Slovak can keep a Czech word (`chytrém telefóne`), which the profile does not catch; real mixed
documents stay with #14.

## Agreement transforms (#28)

`czech_gen/det/agreement.py` finds agreement chains in UD-annotated passages for
morph.agreement_transform; the deterministic route `ud_gold` rewrites the simplest of them, and the
teacher route (`czech_gen/teacher_ext/agreement_transform.py`,
[teacher_generation_ext.md](teacher_generation_ext.md#agreement-transforms-morphagreement_transform))
the rest. Passages are 1–5 consecutive sentences in one paragraph, 8–120 words, without direct
speech (quotation marks, a dash opening a sentence). MorfFlex is not available, so the only form
lexicon is the manual annotation of all UD Czech treebanks: (lemma, UPOS, features) → forms, and
a verb lemma → its aspects.

| Category | Chain | Directions | Passages refused |
|---|---|---|---|
| gender | the narrator: verbs with a 1st person singular auxiliary or subject já, their auxiliaries, copulas, passive participles, predicative adjectives (and xcomp adjectives), conjuncts without a subject of their own | masc->fem, fem->masc | a nominal predicate (jsem učitel), another nominative dependent, dependents of já, a verb of saying with another subject (…, říká Ivanov: an interview quoted without marks), neuter or mixed genders |
| number | one masculine animate common noun as the subject: its occurrences with their adjectives and determiners, its predicates (with auxiliaries, copulas, xcomp adjectives, conjuncts), later pro-drop past participles and 3rd person personal and possessive pronouns after its first mention with no other possible antecedent before them (mu -> jim, jeho -> jejich); ≥ 3 words | sg->pl, pl->sg; the instruction names the noun (`referent`, its lemma) | another subject of the same number, a coordinated subject (studenti a učitelé), a pronoun before the noun or with another possible antecedent, a relative clause on the noun, a subject noun with a name nearby (ministr Günter Rexrodt: one named person; another occurrence may be another person), relative or interrogative subjects, quantifiers and numerals (každý, několik), an impersonal present-tense pro-drop verb |
| tense | the past l-participles and past forms of být (copula, passive) of imperfective verbs, each with the person and number its present form must keep (from its auxiliary, a pronoun subject, any other subject: 3rd, the first conjunct for a conjunct without its own subject, otherwise 3rd) | past->present | a verb whose person is not certain (auxiliary and subject disagree, polite vy jste byl), a time adverb (včera, loni, tehdy, příští …), a conditional, a future form, a clausal complement or subject (reported speech, sequence of tenses), a perfective or unknown aspect, a modal past, past perfect |

**Deterministic route (`ud_gold`, gender only).** Every chain word gets the form of its lemma
with the other gender (Animacy dropped or, for the masculine, Anim/Inan/none tried), which must
be attested ≥ 2 times and be ≥ 95 % of that lemma+features' forms; capitals are kept. Otherwise
the passage is left to the teacher route. Validation recomputes the target from the treebank.
Unchanged instances (7 %): the direction asks for the gender the narrator already has.

**Not generated** (deferred): person changes (2nd ↔ 3rd, several referents), present ->
past/future (aspect choice, perfective future), feminine and neuter subjects for number, pronominal
subjects, každý → všichni rewrites, named subjects for number, and passages with mixed narrators.

## Minimal pairs (#28)

`czech_gen/det/minimal_pairs.py` makes gen.minimal_pairs from the manual annotation of the UD Czech
treebanks (route `ud_gold`): 1–3 consecutive sentences of one paragraph (5–40 words, no direct
speech) and a requested change (`property`, given text); one record {puvodni, zmenena} per
sentence that has the property. MorfFlex is not available, so only properties whose change is a
form of the same lemma attested in the treebanks, or a number, are made.

| Property | Change | Passages refused |
|---|---|---|
| negation (`zápor`) | every sentence negated at its predicate: the finite verb or l-participle (podpořil → nepodpořil, by přišel → by nepřišel), the future auxiliary (bude → nebude), the copula (je → není) or the passive auxiliary; the new form is the lemma+UPOS+features form with Polarity=Neg attested ≥ 2 times and ≥ 95 % | another clause (advcl, ccomp, csubj, acl, parataxis), coordinated predicates, an existing negation, an imperative, a question or exclamation, interrogative and relative words, words whose meaning or form changes under negation (někdo → nikdo, každý, všichni, už, ještě, také, jen, až, …), a lemma without an attested negative form |
| date | day-month dates (12. května [1920]) and years after roku / v roce / rok / r.: an explicit new date or year for a one-sentence instance (`datum na 14. května 1920`, new days 1–28; `rok na 1925`, ±20 years), or every year shifted by 1–10 years (`každý letopočet o 3 roky později`) | a numeric date (12. 5.), a year range, any other four-digit number 1000–2099, a day-month date without a year in a shift instance |
| quantity | a number in digits counting a following noun (UD nummod): an explicit new number of the same agreement class for a one-sentence instance (`počet na 85`; 2–4 stays 2–4, five and more stays five and more, not ending in 1–4 above 20; within a factor of about three), or every number ten times larger (no 2–4 then) | a numeral in words, a decimal or separated number, an ordinal, a number of thousands or millions (300 tisíc), a number that does not count a following noun (linka 900), 1 or a number ending in 1–4 above 20 |

**Empty answers.** `edge_share` (0.1) of the date and quantity instances have no sentence with the
property (the target is []); negation instances change every sentence.

**Checks.** Validation recomputes the target from the treebank and the recorded change. Every
changed sentence is re-analysed with UDPipe (the #52 model, spec `annotation`): the same number of
words, changed words only those of the property (a negated word keeps its lemma with
Polarity=Neg, by the tool or by a UD treebank reading of the form; a date: a day, month or year; a
quantity: a number).

**Smoke run** (v0.2 train, n 240, `det-minimal-pairs-smoke` on internal storage): 240 accepted, 0
rejected by the UDPipe re-check, 817 documents tried; 117 negation, 58 date (11 empty), 65 quantity
(5 empty); 201 one-sentence instances. Yield per tried passage is lowest for quantity (most numbers
are in words, decimals or thousands) and dates (few explicit dates), hence the config's property
weights. Reading 26 records: the changes are grammatical; negation of a sentence with a manner
adverb in front can sound odd (Skvěle nevstoupil …).

**Not generated** (the catalogue's teacher or MorfFlex cases): number, tense, person_name, place,
modality and certainty; negation of complex sentences and negative concord; numerals in words.

## Lexical resources, inflection and derivation (#127)

**Resources.** `czech-gen resources fetch [NAME ...]` downloads MorfFlex, DeriNet and the Czech
Wiktionary dump into `$CZECH_CORPUS_DATA/resources/<name>/` (never into the repository) and, on
the first install, writes `manifest.json` (title, version, handle, url, licence, date, size and
sha256 of every file); `czech-gen resources verify` recomputes the checksums
(`czech_gen/lexres.py`). A later `fetch` checks the files against the manifest and fails on any
difference; an intentional replacement is `fetch --rebaseline NAME` (the old manifest is kept).
Each process checks a resource file against its manifest once before using it (MorfFlex before
loading the dictionary, DeriNet before using or building the index cache); the cache records the
TSV's sha256 and is rebuilt when it is from another file or corrupt.

| Resource | Version | Size | Licence | Use |
|---|---|---|---|---|
| morfflex | MorfFlex CZ 2.0 in the MorphoDiTa Czech models 220710 (hdl 11234/1-4794) | 99 MB zip, 3.7 MB dictionary | CC BY-NC-SA 4.0 | `lexres.MorfFlex`: lemma + tag pattern → forms, form → (lemma, tag), via ufal.morphodita (extra `morph`), no guesser |
| derinet | DeriNet 2.3, 2025-01-29 (hdl 11234/1-5846) | 439 MB TSV | CC BY-NC-SA | `lexres.derinet_index()`: lemma → nodes, parent, children, relation type, semantic label, corpus count; built once (~30 s, 1.3 GB peak) and cached as a 13 MB pickle in `generation/cache/` (verify and load: ~3.5 s) |
| wiktionary | cswiktionary pages-articles dump 20261201 (pinned) | 49 MB bz2 | CC BY-SA 4.0 | `czech_gen/wiktionary.py`: Czech sections → entries (senses with labels, definitions, usage examples and the headword located in them, synonyms/antonyms per sense, phrases, inflection-table forms); index cached as a pickle; entries as pool resource documents ([below](#wiktionary-gold-lexical-tasks-34)) |

No resource needed an interactive licence acceptance. Generated targets do not inherit the
licence of a lexicon (project decision); every record names the resource, version and checksum in
`generation.tools`. Tests use a synthetic mini-lexicon in MorfFlex's tag format and a synthetic
DeriNet file, never excerpts of either.

**morph.inflect** (`czech_gen/det/inflect.py`, route `morfflex`). A phrase of a UD sentence:

- noun_phrase / proper_name: a noun with 0–2 adjectives directly before it (amod, positive,
  affirmative); a noun with dual forms (oči, ruce) without adjectives; proper names in the
  singular only, place, person and nationality names only (UD NameType; organisation names such
  as Federal are often indeclinable), not parts of multi-word or foreign names (Det Norske
  Veritas); a capitalised
  adjective is part of a name (Česká republika), so the noun is then used alone;
- adjective: an adjective alone, inflected for a sampled gender, number and case;
- verb: present tense (imperfective and biaspectual verbs) and imperative.

Every word's MorfFlex lemma is found by analysing its form: the lemma without MorfFlex's technical
suffixes (pes_^(zvíře), Praha_;G, oko-1) is the UD lemma and the tag agrees with the UD case and
number; homonymous lemmas are used only when they give the same forms. Nouns go to the requested
case and number, adjectives to the noun's gender, number and case.

**Variants.** MorfFlex's basic mark ("-") is not a stylistic ranking: můžu is basic and the
neutral mohu a variant ("1"). A cell's standard forms are its basic form and its "1" variants,
the latter trusted only for known standard alternations: noun dative and locative (člověku /
člověkovi, zákoně / zákonu) and present-tense verbs (mohu / můžu, musejí / musí). A "1" variant
anywhere else (a genitive "zákonu", the imperative "pones" of nést) makes the cell uncertain and it
is not used; marks 2–9 (bookish, archaic, colloquial) are never used. standard_only uses only
cells with exactly one standard form, so exact match is safe; all_standard_variants lists every
standard form in Czech alphabetical order joined with " / ", and the instruction says so.

| Mode | Input | Target |
|---|---|---|
| single_form | phrase (base form) + form ("7. pád množného čísla", "2. pád jednotného čísla, rod ženský", "2. osoba množného čísla rozkazovacího způsobu") | one record {tvar}; a requested form equal to the base form is mostly skipped |
| paradigm | phrase; the scope is stated | 7 or 14 records {pad, cislo, tvar}, 6 {osoba, cislo, tvar} (present) or 3 (imperative) |
| in_context | the UD sentence with "___ (base form)" in place of the phrase (not sentence-initial); the base form has the number of the phrase in the sentence | the original (attested) form, used only when it is the one standard form of its UD case and number, whatever `variants`: the instruction asks for the single form the sentence needs |

**Empty answers:** the singular of a plurale tantum (UD lemma a plural form, no singular form
under any MorfFlex lemma of that spelling): dveře, kalhoty, noviny.

**lex.derivation** (`czech_gen/det/derivation.py`, route `derinet`). The word is a lower-case
noun, adjective or verb lemma of a UD sentence, exactly one DeriNet lemma and a MorfFlex lemma of
that part of speech only: the student sees only the word, so homographs (stát noun / verb) are
not used. Only DeriNet derivation and conversion edges are followed. DeriNet is the authority:
its links and semantic labels are taken as they are and not corrected, and nothing is guessed on
an unlabelled link. DeriNet-level noise (an etymological parent such as zbraň → bránit, a
lexicalised "diminutive" such as přípravka) is acceptable for pre-training data. A run gives
each (word, relation) once.

| Relation | Items |
|---|---|
| base_word | the DeriNet parent |
| diminutive / female / possessive | the children labelled Diminutive / Female / Possessive |
| aspect_counterpart | label Aspect, in either direction; prefixed perfectives (udělat) are not labelled and not given |
| all_derivatives | every child |
| root, adjective, abstract_noun, agent_noun | **disabled** (#130 review): DeriNet's tree roots are mostly etymology; DeriNet has no label for the other three, which needed suffix guesses on unlabelled links |

depth all follows diminutive chains (domek → domeček) and the whole subtree for all_derivatives;
other relations are direct only. Items are lower case (no surnames such as Svoboda), have a
DeriNet corpus count of at least `min_count` (default 1000; DeriNet's counts come from a large
reference corpus, so the catalogue's "≥ 3 occurrences in the dataset" is not used), are MorfFlex
lemmas, distinct, ordered by count and cut to max_items.

**Empty answers**: a diminutive of an abstract or action noun (-ost, -ství, -ení, -ání, -tí,
-ence, -ance, -ismus, -ita, -ace, -ika) with no diminutive-like child in DeriNet at all. No other
relation is ever empty.

**Checks.** Validation re-derives the phrase or word from the treebank sentence, MorfFlex and
DeriNet and recomputes the target.

**Smoke runs** (v0.2 train, n 200 each, `det-inflect` and `det-derivation` on internal storage,
with `samples.md`), after the #130 review: both 200 accepted, 0 rejected; 272 and 264 documents
tried. morph.inflect: 137 single_form, 31 paradigm, 31 in_context, 1 empty (peníze); 113 noun
phrase, 36 adjective, 33 verb, 18 proper name; 1 record with two standard forms (musejí / musí).
lex.derivation: 44 base_word, 29 adjective, 28 all_derivatives, 19 root, 19 diminutive, 18
female, 15 abstract_noun, 11 aspect_counterpart, 9 possessive, 8 agent_noun; 6 empty (all
diminutives of abstract or action nouns); 29 with more than one item. After the #130 re-review (DeriNet as the
authority; root, adjective, abstract_noun, agent_noun disabled; each (word, relation) once a
run), the same configs: both 200 accepted, 0 problems; lex.derivation 72 base_word, 40
all_derivatives, 36 diminutive, 20 aspect_counterpart, 20 female, 12 possessive; 3 empty; no
repeated (word, relation).

**Manual check** (stratified by mode × part of speech and by relation, all empty targets). Before
the last fixes: inflection 2 of 48 wrong (a name's capitalised adjective lower-cased: česká
republika, jižní Afrika), derivation 5 of 63 doubtful (DeriNet's etymological roots: obchodník →
jít ×2, zbraň → bránit; nabízet → nabídnout). After them: inflection 0 of 40 plus all 18 proper
names correct; derivation 1 of 56 doubtful (zpráva → root pravý: visible, but remote); the 6
empty diminutives (bilance, budoucnost, pravost, zamyšlení, zvýšení, žurnalistika) are reliable.

**Not done:** pronouns, numerals, past tense, past/all scopes, adjective paradigms and names
with titles (morph.inflect); the UDPipe re-analysis and the Wiktionary cross-check of the
catalogue; benchmark lemma disjointness. DeriNet's tree directions are kept (all_derivatives of
nabízet includes nabídnout).

## Wiktionary gold lexical tasks (#34)

`configs/generation/det_wiktionary_lex.yaml`, `czech_gen/det/wiktionary_lex.py`, route
`wiktionary`. No teacher: the target is what Wiktionary states about one of its own usage examples.

**Resource documents.** `resource_documents: [wiktionary]` adds the Czech Wiktionary entries to
the pool as documents (`wiktionary:<title>#<pos>[/n]`, source `wiktionary`, CC BY-SA, `allowed`):
text "title (pos)", numbered definitions with their examples, spans of every definition, example
and headword occurrence in `meta`. They are split by a hash of the title (test ~10 %, validation
~5 %, train the rest), so a lemma's entries stay on one side; test entries are never loaded,
validation ones only when the run selects that split. They are eligible only where `select.source`
names `wiktionary` (the `wiktionary` routes), never in `docs()`, so no other task samples them;
`in pool` and `pool.get()` see them (a record quoting one validates). The exclusions apply to
them like to dataset documents: listing `wiktionary:<title>` as a component drops every block of
that title (the title group). Each document carries its provenance: licence (`id`, `url`,
`redistribution: allowed`, so the texts may go to a hosted teacher), the page URL, the resource
name, dump version, URL and sha256, and the `text_sha1`; the pool refuses (raises) a document
without them, or one whose split, component or licence differs from what `wiktionary.document()`
makes of its title, so a held-out title cannot be added relabelled. The run's provenance lists
the licences of the added documents; the fingerprint records the dump's sha256. Dump 20261201: 71,534 entries, 59,335 train after the
split; ~40.9k examples with the headword located (bold, else the single occurrence of the title
or a table form); senses of form pages ("genitiv množného čísla …") and senses with unrendered
templates are never shown.

| Task | Sampler → generator | Input → target | Parameters |
|---|---|---|---|
| `lex.word_sense` | `wiktionary_sense_example` → `wiktionary_sense_label` | An example sentence, the headword occurrence, 2–5 distinct senses of the same title (all its parts of speech: other senses and homonyms are the hard distractors) → the id of the sense the example belongs to. No two candidates are near-duplicates (one definition contains the other, or they share two or more content stems and half of the shorter's). `none_share` (0.1) asks for "none of them", made only conservatively: the candidates are then senses of *other homonym blocks* that share no content stem with any sense of the example's entry (the entry's own other senses never: that Wiktionary attached the example to one sense does not show that no other sense fits); without two such senses the example keeps its sense. | n_senses, include_correct |
| `lex.lexical_relations` | `wiktionary_relation_example` → `wiktionary_relation_items` | An example of a sense that has synonyms (or antonyms) in Wiktionary's per-sense lists; the word of a polysemous entry; titles in capitals (given names) excluded → the lemmas of that sense, cut to `n_items`. DeriNet derivations are not used as synonyms. | relation synonym / antonym, n_items, form lemma |
| `lex.expression_explain` | `wiktionary_phrase_example` → `wiktionary_phrase_gloss` | An example of a phrase entry (or of the Slovní spojení / Frazeologismy of an entry) in which the phrase's words are located → the phrase's definition (≤ 12 words, labels removed) as the gloss. Names (capitalized titles) excluded. | mode explain, given |

**Capacity and smoke** (v0.3 train, bench-0.2 exclusions): a full sample reaches 3,787 word_sense,
1,706 relations and 315 expression instances (one instance per entry and task); the config asks
3,700 / 1,600 / 300. `--n-scale 0.1`: 740 records, all accepted, 0 validation problems
(2.5 min). Manual check of the earlier 3 × 200 fixture trial and of the smoke: word_sense
targets right; some senses near-duplicates (Wiktionary's granularity, e.g. prudina);
relations lemma-level and sense-correct (primát → prvenství, nadřazenost); expressions mostly
idioms (v cuku letu → velmi rychle, ihned), a few compositional "slovní spojení" (na 99 procent).

**"None" negatives (review of #153).** The first version dropped the correct sense and kept the
entry's other senses, which does not prove that none fits. With the homonym-only rule the whole
train universe gives 49 "none" instances out of 3,612 word_sense instances (`none_share: 1.0`),
so at `none_share: 0.1` about 0.1–0.2 % of the records are "none": the route is in practice a
with-sense task. Inspected 30 of them: 28 valid (pan Orel → not a Russian city or a sports
club; to byla klika → not a handle or a crank; Papež Lev → not the constellation or the zodiac
sign), 1 borderline (Rudého oblaka, part of a name, against two cloud senses), 1 ambiguous (a
sentence using both senses of protestovat). A larger "none" share would need another source of
clear negatives (e.g. senses of unrelated words), not other senses of the same entry.

**Limits.** Examples are short constructed sentences (median ~8 words), unlike corpus text; the
teacher routes ([teacher_generation_ext.md](teacher_generation_ext.md#lexical-tasks-34)) cover
corpus contexts. Synonym lists are lemma-level, so the target words do not take the example's
form (`form: lemma` only). Vulgar or expressive idioms are kept as Wiktionary lists them.

## Open-ended writing (#137)

Every other task maps an input to an output derived from it, and a student trained on them copies or
restates its input when asked to write ([experiments/137/report.md](experiments/137/report.md)).
`gen.continue` and `gen.text_from_brief` (`czech_gen/det/writing.py`) take human-written targets from
real documents instead. Nothing is generated: the target is a verbatim source span, so validation
recomputes it.

- **Prose only.** A paragraph is a line of the text; it is prose when it has at least 6 words, final
  punctuation and no markup (`is_prose`). Headings, list items, navigation and short lines end a run, so
  a target never contains them. Quotation marks and brackets must be balanced in the target (the
  sentence splitter can cut inside a quotation).
- **gen.continue** cuts a run into a beginning and its continuation. The beginning starts at a paragraph
  start (or a sentence start of its first paragraph) and has 30–300 words. `long` continuations start at
  a paragraph and are whole paragraphs; `mid_sentence` cuts a sentence of at least 8 words at 40–70 % of
  its words.
- **gen.text_from_brief.** News (BUT-LCC `cs_media`): the first line is the headline when the catalogue
  title starts with it, otherwise the catalogue title is used (75 % of the texts have no headline line);
  `title_lead` gives the first paragraph (12–90 words) as the perex and asks for the rest. Wikipedia: the
  lead is the prose before the first heading and must name the entry; a section is a heading line (not
  Odkazy, Literatura and similar) and the prose under it. Web (TenTen, HPLT, CulturaX, BUT crawls,
  `prose_fraction` ≥ 0.9): the catalogue title before a separator (" | ", " – ", " - "), 3–15 words; the
  text starts after the title line if the page repeats it, and its first paragraphs must share a content
  word with the title. Texts that open with their own title or heading are not used, since the
  instructions ask not to repeat it. A catalogue title is a `generated` input (rule recorded) whose
  context is the target span.
- **Corpus quality** (`quality` in the task spec). `scripts/corpus_quality.py` scores the non-OCR train
  documents with Qwen3-0.6B-Base: the negative log-likelihood of consecutive 512-token windows (up to 8
  per document), each scored on its own. A span is used only when every scored window it overlaps lies
  between the given quantiles (10th and 98th percentile in `prod4_writing.yaml`) of the window
  perplexity of its source group (BUT-LCC per collection, other sources per text origin) and the span lies inside
  the scored part of the document. The low tail is template text (Wikipedia stubs with a missing
  number, formulaic notices); the windows around the 85th–95th percentile are mostly lively, colloquial
  text and are kept. Windows under 64 tokens (a document's end, starting inside a word) are ignored:
  their perplexity is meaningless and they made up most of the top tail. Every span must overlap at
  least one usable window, and a source group with no usable window has no band (its spans are never
  used). The scores are in `$CZECH_CORPUS_DATA/resources/quality/v0.3-train.qwen3-0.6b.jsonl.gz`.
- **Score-file provenance.** A manifest next to the file (`*.manifest.json`) names the dataset
  version and build (sha256 of `build.json`), the split, the model and revision and the window
  settings; every record carries the `text_sha1` of the scored text. The spec must name the scorer it
  expects (`quality.scorer`: model, revision, window, max_windows). The run fails closed
  (`QualityFileError`, checked when the run is set up and again per span) on a file without a
  manifest, a scorer other than the spec's, a dataset version or build other than the pool's (a pool
  without a build hash is refused too), or a scored document whose text no longer has the scored hash.
  The hash is that of the full text: a source rule's cut (`wikipedia_body`) keeps it in
  `doc["text_sha1"]`. Before this fix the check hashed the cut text, so every Wikipedia article with
  an appendix heading was silently ineligible (the existing `prod4-writing` run was sampled so). The
  score file's sha256 and manifest are part of the run fingerprint (`quality_files`). The v0.3 file
  got its manifest and hashes afterwards (`--add-provenance`, which first checks every record's
  length and window offsets against the dataset text).
- **Overlapping targets** (`czech_gen/target_spans.py`). The routes with verbatim human targets
  (`gen.continue`, `gen.text_from_brief`, `gen.text_from_brief_teacher`, `rw.expand_notes`) can pick
  the same passage. In `prod4-writing`, 7.1k of the 25k `gen.text_from_brief` targets overlap a
  `gen.continue` target by more than half of the shorter span. A sampler spec can skip passages that
  overlap a target of earlier runs (`avoid_targets: {runs: [...], max_overlap: 0}`, `brief_from_document`
  and `brief_source`); the export keeps one record per overlapping passage and at most N targets per
  document (`target_overlap`, [instructions.md](instructions.md#training-export-czech_genpresentexportpy)).
- **Continuation parameters.** `length=long` starts at a paragraph, so it never combines with
  `cut=mid_sentence`. A spec where some configured value has no compatible partner (for example a
  fixed `long` with a fixed `mid_sentence`) is refused when the run is set up; when both vary, an
  incompatible draw is redrawn from the configured compatible pairs by their weights.

Limits: the targets are one good answer among many, and `gen.text_from_brief` targets contain facts
that the brief does not give, so the student also learns to supply plausible details (see the catalogue
limitations). Wikipedia and web text may be in the base model's pre-training data. Documents used by
`prod-export-v4` for other tasks are not avoided.
Teacher-written, specific briefs for the same texts (the human text still the target) are
`gen.text_from_brief_teacher` (#141, [teacher_generation_ext.md](teacher_generation_ext.md)).

**Found summaries, deferred (#137).** A Wikipedia lead as the summary of the article body (lead
removed from the input) is not a reliable pair in v0.3: of 9,780 articles with a 40–150-word lead
and a 200–1,500-word body, the body states a median of 60 % of the lead's specific facts (digit
groups, names; p25 41 %) and 45 % of its content words; all lead facts (3 or more) are in the body in
5 % of the articles, and 316 articles (3 %) reach 90 % of the facts and 70 % of the content words.
Leads add birth dates, alternative names and definitions the body does not repeat, so the target
would teach unsupported summary content. News headline / perex ↔ article for `sum.title` is
already the reverse direction of `gen.text_from_brief` and needs no new route.

## Spoken transcriptions with ASR noise (#28)

`corr.asr_cleanup` (`czech_gen/det/asr.py`, `configs/generation/det_asr.yaml`) corrupts a clean
spoken transcription with a recorded plan, and the target is the transcription in the view the
parameters ask for. `czech_gen.speech.asr_view_t` (transform `asr_view`) renders the input and every
target from the same plan, so validation recomputes both.

- **Sources.** The PDTSC dialogues of UD Czech-PDT (edited transcriptions; noncommercial, local
  only), anchored token by token (`ud.anchored_sentences`, since their `# text` is detokenized), and
  born-digital psp.cz stenographic records (1993-), one speech after its speaker line. iDNES comments
  (genre spoken) are written text with their own typos and are not used. Spans with digits, quotes,
  brackets, abbreviations or acronyms are skipped, so the targets write every number in words.
- **Noise.** Real-word homophone confusions checked against MorfFlex: i/y after b f l m p s v z, mě/mně,
  s/z (se/ze only where UD says ADP), the voicing of a single final consonant. The replacement must be a
  standard MorfFlex form and not a spelling variant of the same form. Two forms of one lemma (byli/byly)
  are confused only on a UD l-participle whose subject is expressed, never on psp.cz text. Cardinals
  tři to devadesát in nominative or accusative form become digits. Hesitations (ehm, hm, eh, eee, em),
  repetitions of the next one or two words and false starts ("zá zákon") go between two words that no
  punctuation separates. Lexical fillers (no, jako) are not inserted: the transcriptions use them as
  words, so removing them is not defined. The input is lower case without punctuation.
- **Parameters.** `correct_words` (undo substitutions), `remove_disfluencies`, `restore_punctuation`
  (otherwise the target stays lower case without punctuation). At least one is true. A kept false start
  is written "zá-" in punctuated text. `unchanged_share` gives the clean transcription itself.
  No unrecoverable cases are made.
- Smoke run (v0.3, 160 records: 80 PDTSC, 80 psp.cz): all accepted. The plans held 106 recognition
  confusions, 12 number substitutions, 91 hesitations, 80 repetitions and 20 false starts; 18 records were
  the unchanged edge case.

Limits: the noise is synthetic. Real recognizers also make non-homophone errors and split words
differently. PDTSC is reconstructed (edited) speech, so its register is milder than raw speech.

## Discourse, temporal and causal relations from explicit connectives (#28)

PDiT's discourse annotation is not in the UD release, but UD Czech-PDT keeps every t-node's
tectogrammatical functor in MISC (`Functor=...`, now `functor` on the tokens of `ud.read_conllu`).
`czech_gen/det/discourse.py` (`configs/generation/det_discourse.yaml`, route
`explicit_connective` of both tasks) uses a relation only when a connective from a fixed table and the
manual functor agree. Examples: protože/jelikož + CAUS, pokud/jestliže/když/kdyby + COND,
poté co / jakmile / než + TWHEN, zatímco + TWHEN (simultaneous) or CONTRD (contrast),
ačkoli/přestože/i když + CNCS, takže / a + CSQ, neboť + REAS, ale/avšak/jenže + ADVS. "když" + TWHEN is
not used, because the order is not fixed. The connective's clause must be a contiguous prefix or suffix
of the sentence, separated by a comma. Between sentences PDT-C gives only an untyped PREC, so
sentence-initial connectives come from the table alone: Proto, Přesto, Naopak, Například, Potom, Poté,
Avšak, Jenže, Nicméně, and "totiž" in second position.

- **seg.discourse_relation** (connective kept). The second segment relative to the first is labelled
  příčina, důsledek, podmínka (either direction), časová následnost (only when the second segment is
  the later event), kontrast (contrast and concession) or příklad. "bez vztahu" (#28) is a
  constructed negative: two sentences of different documents of the same treebank and genre (up to 6
  documents × 8 sentences tried), kept only when neither is a question or lacks a finite predicate
  (headings, elliptical spoken answers), B does not open with a connective, conjunction, pronoun or
  determiner that points back, and the two share no content lemma (NOUN/PROPN/VERB/ADJ other than
  být/mít). Such records carry `strata.construction: constructed_negative` (explicit ones
  `explicit_connective`); the validator refuses a cross-document pair without it. The share is
  `none_share` (0.08 in prod5). rozvedení and shrnutí are never produced.
  Removed and implicit connectives are not generated: without the connective, the label is a reader's
  inference, not the annotation.
- **sem.temporal_causal.** Temporal and causal relations are sampled by separate specs
  (`relation_type temporal` in `configs/generation/prod5_det28_temporal.yaml`, since a config has
  one spec per task). The events are the two clauses as verbatim phrases, without the connective
  or a correlative tak/proto, in a seeded A/B order. The text is the sentence, plus neighbouring
  sentences up to length_words. "nelze určit" and "bez příčinné souvislosti" are not generated.
- Smoke run (v0.3 train, 400 records per task, all accepted):
  - seg.discourse_relation: kontrast 164, příčina 75, důsledek 61, podmínka 49, časová následnost 28,
    bez vztahu 13, příklad 10.
  - sem.temporal_causal: 374 causal/conditional, 26 temporal. Temporal connectives with agreeing
    functors are rare; in a pilot of 14 temporal records, 7 mention the later event first.

Limits: PDT-C is CC BY-NC-SA (records are noncommercial). Only
the t-annotated PDT-C files carry functors: most PDTSC dialogues and newspaper text of the 1990s. The
label set is always the full default set.

## Entities: normalization, linking and consolidation (#14)

Three tasks of #14 section 1. Production configs (provisional quotas, local production teacher
for the teacher routes):

| Config | Task / route | Quota | Teacher prompt |
|---|---|---|---|
| `det_entities.yaml` | `ext.entity_normalize` ud_gold, `sem.consolidate` synthetic | 3000, 1500 | none |
| `det_entity_normalize_synthetic.yaml` | `ext.entity_normalize` synthetic | 600 | none |
| `entity_link_checked.yaml` | `ext.entity_link` teacher_checked | 700 (all eligible) | `entity-link-check-1` (`entity_link_checked` v2) |
| `consolidate_retrieved.yaml` | `sem.consolidate` retrieved | 800 (all eligible) | `consolidate-retrieved-2` (`consolidate_teacher` v1) |

The heuristic-only gold route of `ext.entity_link` (`entity_link_gold`) stays for tests and
diagnostics but is not a production route: an article's subject identity does not prove that
the passage lets a reader choose, and the teacher check also catches wrong gold (below).

**`ext.entity_normalize`** (`czech_gen/det/entity_normalize.py`). The answer gives each mention
as written (verbatim, value-span anchored) and its normalized form, the name in the nominative.
The normalized form is not an identity: two people called Jan Novák share it.

* Route default (`ud_entity_mentions` → `ud_entity_normalize`, annotation). Real UD passages.
  A mention is a maximal run of UD `NameType` tokens. Its type is osoba when the run has only
  Giv/Sur values and proper nouns, místo when it has only Geo values. A run of adjectives only
  (Millova, Masarykova) is a possessive, not a mention. Runs with Oth, Pro, Com or mixed values
  have unknown type.
* How the normalized form is chosen:
  1. a nominative mention is its own normalized form;
  2. otherwise, the nominative attested in the pool's UD documents for a run with the same
     lemmas, parts of speech, gender and number, when exactly one spelling is attested (an
     all-capitals variant is ignored);
  3. otherwise, for a person, each token's attested nominative.
  The attestation is a `reference` source of the record, and validation re-reads it. Lemmas are
  never joined: that would give "Karlův Vary" or "Novák" for Nováková.
* Mentions that are left out:
  * runs that continue a longer name (Ústí | nad Labem; Jan | z Rožmberka);
  * plural person mentions;
  * mentions without a single attested nominative.
  An all_mentions passage needs every requested mention resolved and no name of unknown type.
  Organizations are not generated, because their NameType annotation is incomplete.
* Modes: all_mentions lists every distinct mention of `entity_type` all / person / place. When
  there is none, the answer is `[]`, and the passage then has names of another type (spec
  `no_match_share`). given_mention quotes one mention; spec `nominative_share` controls how
  often that mention is already nominative.
* Route `synthetic` (`synthetic_entity_mentions` → `synthetic_entity_normalize`). The
  case-diverse rename.py templates about people of its declension table, with neutral fillers.
  A full-name mention normalizes to the full name and a surname mention to the surname.

**`ext.entity_link`** (`czech_gen/det/entity_link.py`, `teacher_ext/entity_link.py`). A mention
in a passage and 2–6 candidate records (opaque ids). The answer is the matching id, or none.

* Candidates are the first sentences of pool Wikipedia articles. They share a title apart from
  the qualifier (same_title, places and buildings only, by the first sentence), or they are
  people (life dates in the first sentence) who share a surname (same_surname).
* People are titles of 2–4 capitalized words whose first sentence gives life dates after the
  name ("(* 1950)", "(1878–1949)", "(* 3. února 1893 Praha", "(rozená X; * ...") and does not
  describe a place. Version 2 accepts full dates and birth names, which doubled the eligible
  articles (311 → 662).
* The passage is a later paragraph of one candidate's article that mentions its own subject:
  * a person's surname stem, optionally with the given name. The occurrence is skipped when a
    different capitalized word precedes it, when it is followed by "&" or another capitalized
    word, or when it comes after firm, street or prize words. An adjectival surname (Španělský,
    Kinský) needs a singular adjectival ending (the stem with a noun ending is a land:
    Španělska, Sasku, Dánsku), and plural forms (Kinských, Fürstenbergů, Novákové) are the
    family, not the person (version 2; 7 of the 18 skips of the first trial were lands);
  * or the exact title of a place, not at a sentence start.
* Gold is the article identity. With match=none the article is removed from the candidates, and
  people may be added for small groups.
* The default route does not check that the context supports the choice. The `teacher_checked`
  route asks the teacher the same question without the gold. A malformed answer is retried.
  Any answer other than the gold (a different id, "none" for a present match, "unclear") skips
  the item and never relabels it.

**`sem.consolidate`** (`czech_gen/det/consolidate.py`). A bundle of 2–5 sources with fixed ids,
drawn in code: key-value records and/or template passages about a person or an association,
optionally plus one source about a similar entity (same surname, a relative, another
association of the same kind). The facts are:

* duplicated in other wording (12. března 1874 / 12. 3. 1874 / ISO; v Plzni / Plzeň);
* spread over sources (each field in 1–3 sources, 0–2 fields in none);
* in conflict on 0–2 single-valued fields only (birth date and place, death date, founding
  year). Occupation, residence, chairman, membership and activity can legitimately change over
  time.

The target has one record per field: údaj, hodnota (ISO dates, nominatives, digits), zdroje
and stav (shoda / jeden zdroj / rozpor / neuvedeno). A conflict gives one record per value with
its sources, and no value is picked. Distractor sources are never cited. The answer is `[]`
when no source is about the entity. Validation re-renders every source from the recipe's facts
and recomputes the target.

**`sem.consolidate`, route `retrieved`** (`czech_gen/teacher_ext/consolidate.py`, sampler
`wiki_entity_bundle`, generator `consolidate_teacher`). Real passages of different documents
about one person:

* the lead (first sentences, 15–90 words) of a person article of the pool (role main);
* windows (20–100 words, one prose paragraph: no lists, tables or bibliographies) of 1–3 other
  Wikipedia articles of other split components that name the person's full title, found with
  the #35 link recovery (`multihop.title_mentions`; role candidate). At least one window has a
  field cue (a year, narodil, zemřel...). Names that are the title of several pool articles are
  not used;
* in 40 % of the bundles, the lead of another person with the same surname (role distractor).

The fields are datum narození, místo narození, datum úmrtí, místo úmrtí, povolání. The target
has the synthetic route's records plus `evidence`, the located quotes {údaj, hodnota, source_id,
start, end, text} in the representation of the #35 grounded answers and the #36 claim
verifier. Code checks every quote (located in the source it names), the states (shoda / jeden
zdroj are set from the number of sources), dates against their quotes (year in every quote, a
full date's day in one; compatible dates such as 1874 and 1874-03-12 are no conflict), places
(inflected, in every quote) and occupations (a shared word, at most 12 words). Skipped, never
retried: a distractor cited; a birth or death year of the person's own lead missing; a conflict
that involves the person's own lead. In the first trial such conflicts were another person of
the same name (Oldřich Černý * 1946 and a violinist * 1901), so only conflicts among the other
sources are kept; real conflicts are rare and the synthetic route covers them.
Whether a window is about the person is the teacher's judgement; full-name matches of
homonyms (Karel Kraus 1920–2014 and Karel Kraus 1891–1944) were left uncited in the samples.

**Trial on v0.3 train (bench-0.2 exclusions).**

| Task | Route | Accepted | Rejected | Skipped | Mix |
|---|---|---|---|---|---|
| `ext.entity_normalize` | default | 300 | 0 | 0 | 164 all_mentions (21 with an empty answer), 136 given_mention. 285 of the main sources are noncommercial PDT-C/FicTree, 15 allowed. Of the 422 mention records, 204 are inflected and 218 nominative. |
| `ext.entity_normalize` | synthetic | 200 | 0 | 0 | 130 all_mentions, 70 given_mention |
| `ext.entity_link` | gold | 300 | 0 | 0 | present 244, none 56; same_surname 244, same_title 56 |
| `ext.entity_link` | teacher_checked (Gemma 4 31B, OpenRouter) | 293 | 0 | 18 | The 18 skipped are 12 "none", 5 another id and 1 "unclear". Cost about $0.06. |
| `ext.entity_link` | teacher_checked v1 (local Gemma 4 31B FP8, w2e14) | 293 | 0 | 18 | the same 311 instances and outcome as on OpenRouter; 7 skips were lands of territorial surnames (fixed in v2) |
| `ext.entity_link` | teacher_checked v2 (local, w2e14) | 570 | 0 | 30 | 600 of 662 eligible; present 458 (same_surname 409), none 112. Skips: context without overlapping facts ("unclear", 6), a relative or namesake with the same name (gold wrong: Horáček ml., Harcourt's father), the place vs. its castle |
| `sem.consolidate` | synthetic | 300 | 0 | 0 | 150 person, 150 association; 171 with conflicts, 187 with a distractor |
| `sem.consolidate` | retrieved (local, w2e14, prompt 2) | 736 | 20 | 17 | all 773 eligible; 417 of 1049 mention windows cited; shoda: povolání 350, datum narození 17, datum úmrtí 42; 0 conflicts kept; skips: 6 conflicts with the own lead, 11 missing lead years |

A teacher-checked linking record is kept only when a teacher answering without the gold agrees,
so the gold of the kept records is confirmed twice; ambiguous contexts are skipped, not labelled.

**Not done yet, and why.**
* Aliases, historical spellings and alternative place names: the pool has no redirect or alias
  list. Wikipedia leads state some (německy 363, dříve 162, latinsky 107, rodným jménem 48
  leads of 27.5k), but an occurrence of an alias in another document (Neustadt, Beneschau) is
  not shown to be that place; a route would need a teacher check like linking. Deferred.
* Organizations in normalization: the usable UD documents have 36 NameType=Com tokens (mostly
  PUD company names); organization names with common nouns (Národní divadlo) carry no NameType,
  so targets would be incomplete. Deferred.
* More linking candidates: the raw cs Wikipedia dump (parquet, no redirects) would give
  candidates for many more pool articles, but its articles are outside the v0.3 split and the
  record validation reads every source from the pool; it needs a pool-level decision on how
  such candidate-only documents get split units. Deferred.

## Wave-2 deterministic coverage (#28, #136)

Production configs with provisional quotas: `configs/generation/prod5_det28.yaml` (whitespace
join_lines/dehyphenate/keep_paragraphs false, seg.split clause and ocr_lines, gen.infill phrase,
paragraph intruders and insertion points, corr.asr_cleanup, seg.discourse_relation with constructed
negatives, sem.temporal_causal causal, rw.selective_edit second/third occurrence) and
`configs/generation/prod5_det28_temporal.yaml` (temporal relations). Export: the
`corr.abbreviation_expand` variant `selected` (2+ distinct abbreviations, a random proper subset listed
in `input.abbreviations`, the target re-derived); the export manifest counts examples by
redistribution class (`counts.redistribution`, the most restrictive source of an example).

Not made, by decision: corr.numeric_normalize written_out_for_speech (years and dates in words have
several acceptable case forms), corr.ocr_flag character_span (the minimal character alignment is not
unique), morph.inflect pronoun / numeral / past (context-dependent variants mi/mně, ho/jeho/něho; past
needs a gender field), agreement person, minimal pairs beyond the existing kinds (need re-inflection or
semantics), seg.reorder section (headings are not in the text), seg.discourse_relation
multi_label / removed / implicit connectives.

## Not generated here, and other limits

Each of the following is a known gap. For each one, the sampler refuses a configuration it
doesn't make, rather than mislabelling it.

- **Catalogue tasks without a generator** (no config in `configs/generation/`): morph.inflect
  needs MorfFlex and lex.derivation DeriNet. gen.definition_examples is deferred (see #28): Wiktionary
  usage examples are attached to word senses (the lexical tasks of #34), not to the property
  definitions the catalogue task asks for. The only exactly checkable definitions are DeriNet labels
  (diminutive, female, possessive, aspect), which lex.derivation already covers in the other
  direction; the syntactic and semantic definitions need a UD-pattern or judge checker at evaluation,
  and a single reference list for an open request teaches one arbitrary answer. Teacher-side tasks that use deterministic
  parts (cls.topic, tr.align, tr.error_detect, discourse labels) are in the teacher and
  evaluation docs.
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
  and ID card numbers are random strings in realistic formats. A removal mode is not offered:
  the remaining cue ("tel. ,") has no single right form.
- **Unsupported configurations:**
  - gen.format_convert to_format lines (records.lines is a held-out representation) and prose (the
    fixed sentence phrases cannot be stated to the student); the teacher route from enumerations in
    running text is not implemented;
  - whitespace_hyphenation operations dehyphenate and join_lines;
  - seg.split unit clause and input_layout ocr_lines;
  - gen.infill gap_unit phrase and continuation;
  - feature_identify on the UD route asks only for features the word carries (no "neurčuje se"
    answers; those come from the teacher route);
  - UD morphology is contemporary text only; historical text uses the teacher route
    ([teacher_generation.md](teacher_generation.md#the-teacher-route-for-morphology)).
- **No MorfFlex:**
  - Spelling corruptions are checked against the pool's word forms (seen at least 3 times in
    non-OCR text) instead of MorfFlex. Context-dependent errors that are real words (mě/mně,
    byli/bily) are therefore never produced.
  - The ambiguity of a form in feature_identify comes from the treebank file, not from MorfFlex.
- **UD splits:** UD documents are assigned to splits by #2, not by the UD train/dev/test files.
  Training records may therefore contain sentences from UD test files, so UD-based scores
  elsewhere are not clean held-out scores.
- **Rendering.** The catalogue renderer (`czech_tasks/render.py`) does not read `tag_names`,
  `include_punctuation` or `tagset_scope`, and the default representation of selected-word
  lemmatization is the whole lemmatized passage. The canonical annotations are complete; the
  presentation layer must choose compatible representations ([instructions.md](instructions.md)).
- **Ambiguous targets:**
  - Some reorderings and insertion points are ambiguous, and some intruders are coherent by
    accident.
  - No judge filter is applied here; the scoring metrics (Kendall tau, within-one-gap) tolerate
    this ambiguity.

## Hard intruders (`seg.intruder`, #136)

`difficulty: hard` takes the inserted sentence from a topically similar document instead of a
random one (`similar_sentence` in `czech_gen/det/segmentation.py`):

* **Candidates.** Sentences of up to 3,000 documents of the same period, genre, text origin and
  source (another Wikipedia article, another psp.cz session, another Wikisource text), from
  another split component. They are indexed by BM25 over 4-character stems of the benchmark's
  index terms, built once per pool and key.
* **Retrieval.** The host passage is the query. Of the first 40 hits that pass the checks, a
  seeded one of the best five is inserted.
* **Identifiability checks** (`intruder_problems`, rechecked by the `inserted_item` validator).
  The intruder is rejected if it:
  * repeats four consecutive words of the host;
  * is a near-copy of a host sentence (character-trigram Jaccard ≥ 0.5);
  * shares fewer than two content stems with the host (then it is not hard);
  * shares more of the host's stems than the host sentences do on average (it would fit in better
    than a typical host sentence).

Smoke run (`configs/generation/det_intruder_hard_smoke.yaml`, v0.3 train, Wikipedia, Wikisource
and psp.cz only, `$G/i136-intruder-smoke`): 240 sampled from 830 tried documents, all accepted
(140 hard, 100 easy). Identifiability trial: Gemma 4 31B (OpenRouter, $0.01) was shown the
numbered sentences and asked which one was inserted. It found 99 of 100 easy intruders (99%)
and 131 of 140 hard ones (93.6%). So the hard items are harder, and about 6% of them may be
unidentifiable. These are coherent sentences from a biography of a similar person, for example.
Production runs on restricted sources could not use the hosted model for this check before 2026-12-28 (czech_gen/policy.py).

**Local-teacher check (#136).** A second sample on every source class
(`configs/generation/w2s136_intruder_hard_check.yaml`, 83 hard and 77 easy items,
`$G/w2s136-intruder-hard-check` on sophie4) was judged by the local teacher with
`scripts/intruder_judge.py`. The script asks two independent questions: blind identification
(the number of the inserted sentence, or 0), and whether the marked intruder could belong to the
passage.

* Hard items: 95.2% identified and 10 "belongs: yes", so 10 of 83 (12%) were flagged.
* Easy items: 96.1% identified and 4 of 77 flagged.
* My own reading of the flagged hard items: 9 of 10 were indeed not identifiable without
  outside knowledge. They are a sentence about the same subject from another article: another
  operation of the same war, the stem of another sedge, another section of the same street,
  another Venus cult. The tenth was a judge false alarm: a new encyclopedia headword is clearly
  foreign.
* Of 10 unflagged hard items read, all were identifiable. So the judge agrees with the reading
  on 19 of 20, and the unfiltered hard data would carry about 10% unanswerable items.

Hard intruders are therefore produced only through the teacher-checked route
`judge_checked` (`czech_gen/teacher_ext/intruder_check.py`, `configs/generation/prod5_intruder_hard.yaml`).
It keeps an item only when the teacher identifies the intruder blind **and** answers "no" to
"belongs". Disagreement skips the item; the label is never changed. Trial
(`w2s136_intruder_checked_trial.yaml`): 95 of 120 kept (79%), all valid. The 25 skipped are 11
misidentified (5 of them "cannot tell") and 14 judged as belonging ("yes" or "unsure"). The check biases the data towards
intruders a capable reader resolves, which is the catalogue's intent.

