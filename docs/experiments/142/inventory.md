| task | generator | kind | route | n (sum over prod configs) | configs | derived from | earlier teacher evidence | #142 pilot |
|---|---|---|---|---:|---|---|---|---|
| `cls.custom_categories` | `categories_teacher` | teacher |  | 14,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `cls.genre_register` | `genre_register_teacher` | teacher |  | 12,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `cls.sentiment_stance` | `sentiment_teacher` | teacher |  | 15,000 | prod2_teacher, prod2_teacher_c, prod3_topup_teacher |  | – |  |
| `cls.taxonomy_generate` | `taxonomy_teacher` | teacher | teacher | 1,500 | prod3_taxonomy |  | – |  |
| `cls.text_type` | `text_type_teacher` | teacher |  | 12,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `cls.topic` | `topic_teacher` | teacher |  | 23,000 | prod3_topup_teacher, prod_teacher_ext |  | – | yes |
| `comp.classify_then_extract` | `classify_extract_teacher` | teacher |  | 4,000 | prod3_teacher | ext.ner | – |  |
| `comp.filter_sort_extract` | `filter_sort_teacher` | teacher |  | 3,000 | prod3_teacher | ext.events | – |  |
| `comp.retrieve_summarize` | `retrieve_summarize_teacher` | teacher |  | 8,000 | prod2_derived | ret.relevance_classify | – |  |
| `ext.atomic_claims` | `claims_teacher` | teacher |  | 16,000 | prod3_teacher, prod_teacher_ext |  | – | yes |
| `ext.coreference` | `coref_teacher` | teacher |  | 8,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `ext.custom_entities` | `custom_entities_teacher` | teacher |  | 21,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `ext.events` | `events_teacher` | teacher |  | 24,000 | prod2_teacher, prod2_teacher_c, prod3_teacher |  | – | yes |
| `ext.keyphrases` | `keyphrase_teacher` | teacher |  | 22,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `ext.ner` | `ner_teacher` | teacher |  | 52,000 | prod3_teacher, prod_teacher |  | bench-0.2 | yes |
| `ext.quotations` | `quotation_teacher` | teacher |  | 12,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `ext.relations` | `relations_teacher` | teacher |  | 14,000 | prod2_teacher, prod3_topup_teacher |  | – | yes |
| `ext.schema_records` | `schema_teacher` | teacher |  | 12,000 | prod2_teacher, prod3_topup_teacher |  | – |  |
| `gen.data_to_text` | `data_to_text_teacher` | teacher |  | 2,500 | prod2_teacher |  | – |  |
| `gen.data_to_text` | `facts_verbalizer` | teacher | claims | 7,000 | prod2_derived |  | – |  |
| `gen.question_for_answer` | `question_teacher` | teacher |  | 20,000 | prod2_teacher, prod3_topup_teacher |  | – | yes |
| `hist.modernize` | `modernize` | teacher |  | 12,000 | prod3_topup_teacher, prod_teacher |  | bench-0.2, pilot-alt (Qwen3.8) | yes |
| `morph.agreement_transform` | `agreement_teacher` | teacher | teacher | 3,000 | prod3_teacher_b |  | – |  |
| `morph.feature_identify` | `morph_teacher` | teacher | teacher | 8,000 | prod_teacher |  | ud-gold |  |
| `morph.lemmatize` | `morph_teacher` | teacher | teacher | 10,000 | prod_teacher |  | bench-0.2, ud-gold |  |
| `morph.pos_tag` | `morph_teacher` | teacher | teacher | 8,000 | prod_teacher |  | ud-gold |  |
| `ret.crosslingual_relevance` | `crosslingual_grades` | teacher | translated_query | 6,000 | prod2_derived | ret.query_generate | – |  |
| `ret.evidence_sufficiency` | `sufficiency_teacher` | teacher |  | 5,000 | prod2_derived | ret.grounded_answer, sem.multi_passage_qa | – |  |
| `ret.grounded_answer` | `grounded_answer_teacher` | teacher |  | 27,000 | prod3_topup_rag, prod_rag | ret.query_generate | bench-0.2 | yes |
| `ret.query_classify` | `classify_teacher` | teacher |  | 14,000 | prod2_topics, prod_rag | ret.query_generate | – |  |
| `ret.query_decompose` | `facets_teacher` | teacher |  | 8,000 | prod2_derived | ret.query_generate | – |  |
| `ret.query_generate` | `query_bundle` | teacher |  | 74,000 | prod3_topup_rag, prod_rag, prod_rag_focus |  | – | yes |
| `ret.query_generate` | `search_bundle` | teacher |  | 10,000 | prod_search |  | – |  |
| `ret.query_generate` | `topic_bundle` | teacher | document_free | 8,000 | prod2_topics |  | – |  |
| `ret.query_title` | `query_title_teacher` | teacher |  | 8,000 | prod_rag_focus | ret.query_generate | – |  |
| `ret.relevance_classify` | `relevance_grades` | teacher |  | 56,000 | prod3_topup_rag, prod_rag | ret.query_generate | bench-0.2 (relevance, other format) | yes |
| `ret.relevant_span_highlight` | `highlight_teacher` | teacher |  | 35,000 | prod3_topup_rag, prod_rag | ret.query_generate | bench-0.2 |  |
| `rw.entity_replace` | `rename_teacher` | teacher | teacher | 4,000 | prod2_teacher_b |  | – |  |
| `rw.paraphrase` | `paraphrase_teacher` | teacher |  | 31,000 | prod2_teacher, prod2_teacher_c, prod3_teacher |  | – | yes |
| `rw.register_transfer` | `register_teacher` | teacher |  | 26,000 | prod2_teacher, prod2_teacher_c, prod3_topup_teacher |  | – |  |
| `rw.shorten` | `shorten_teacher` | teacher |  | 23,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `rw.simplify` | `simplify_teacher` | teacher |  | 28,000 | prod2_teacher, prod2_teacher_c, prod3_topup_teacher |  | – | yes |
| `rw.speech_perspective` | `perspective_teacher` | teacher |  | 5,000 | prod2_teacher |  | – |  |
| `seg.topic_segment` | `topic_titles_teacher` | teacher |  | 6,000 | prod2_teacher, prod3_teacher |  | – |  |
| `sem.assertion_status` | `assertion_status_teacher` | teacher |  | 6,000 | prod3_teacher |  | – |  |
| `sem.claim_verify` | `claim_verifier` | teacher |  | 10,000 | prod_teacher_ext | ext.atomic_claims | bench-0.2 (claims, other format) |  |
| `sem.multi_passage_qa` | `grounded_answer_teacher` | teacher |  | 10,000 | prod3_topup_rag, prod_rag | ret.query_generate | – |  |
| `sem.nli` | `nli_verifier` | teacher |  | 10,000 | prod_teacher_ext | ext.atomic_claims | – |  |
| `sem.paraphrase_identify` | `paraphrase_verifier` | teacher |  | 8,000 | prod3_teacher | ext.atomic_claims, rw.paraphrase | – |  |
| `sum.abstractive` | `summary` | teacher |  | 46,000 | prod3_topup_teacher, prod_teacher |  | bench-0.2 | yes |
| `sum.extractive` | `extractive_teacher` | teacher |  | 10,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `sum.focused` | `focused_teacher` | teacher |  | 10,000 | prod_rag_focus | ret.query_generate | – |  |
| `sum.keywords_generate` | `keywords_teacher` | teacher |  | 22,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `sum.structured` | `structured_teacher` | teacher |  | 14,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `sum.title` | `title_teacher` | teacher |  | 22,000 | prod3_topup_teacher, prod_teacher_ext |  | – |  |
| `tr.constrained_translate` | `constrained_translate_teacher` | teacher |  | 19,000 | prod2_teacher, prod2_teacher_c, prod3_topup_teacher |  | – |  |
| `tr.crosslingual_summary` | `crosslingual_summary_teacher` | teacher |  | 6,000 | prod2_teacher | tr.translate | – |  |
| `tr.translate` | `translate` | teacher |  | 45,000 | prod2_teacher, prod_teacher |  | bench-0.2, pilot-alt (Gemma 26B) | yes |
| `eval.citation_check` | `citation_projection` | projection |  | 7,000 | prod2_derived | gen.data_to_text |  |  |
| `eval.claim_coverage` | `coverage_projection` | projection |  | 7,000 | prod2_derived | gen.data_to_text |  |  |
| `ext.statements` | `statements_projection` | projection |  | 6,000 | prod3_teacher, prod_teacher_ext | ext.atomic_claims |  |  |
| `sem.shared_unique` | `shared_projection` | projection |  | 5,000 | prod2_derived | gen.data_to_text |  |  |
| `cls.genre_register` | `metadata_genre` | deterministic |  | 8,000 | prod2_local_b |  |  |  |
| `cls.period_estimate` | `metadata_period` | deterministic |  | 21,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.abbreviation_expand` | `expand_abbreviations` | deterministic |  | 13,000 | prod2_local, prod2_local_c, prod3_topup_local |  |  |  |
| `corr.artifact_cleanup` | `artifact_removal` | deterministic |  | 16,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.capitalization_restore` | `restore_case` | deterministic |  | 29,000 | prod2_local, prod2_local_c, prod3_topup_local |  |  |  |
| `corr.diacritics_restore` | `restore_diacritics` | deterministic |  | 48,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.duplicate_remove` | `duplicate_removal` | deterministic |  | 9,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.grammar_correct` | `grammar_inverse` | deterministic |  | 28,000 | prod2_local, prod2_local_c, prod3_topup_local |  |  |  |
| `corr.numeric_normalize` | `numeric_normalize` | deterministic |  | 15,000 | prod2_local, prod3_topup_local |  |  |  |
| `corr.ocr_consolidate` | `consolidated_text` | deterministic |  | 8,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.ocr_correct` | `ocr_reference` | deterministic |  | 40,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.ocr_flag` | `ocr_reference` | deterministic |  | 20,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.ocr_select` | `best_hypothesis` | deterministic |  | 7,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.punctuation_restore` | `restore_punctuation` | deterministic |  | 43,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.spelling_correct` | `spelling_inverse` | deterministic |  | 50,000 | prod3_topup_local, prod_local |  |  |  |
| `corr.whitespace_hyphenation` | `restore_layout` | deterministic |  | 38,000 | prod3_topup_local, prod_local |  |  |  |
| `eval.instruction_compliance` | `compliance_labels` | deterministic |  | 18,000 | prod2_eval, prod_eval |  |  |  |
| `eval.refine` | `refined_response` | deterministic |  | 18,000 | prod2_eval, prod_eval |  |  |  |
| `eval.response_errors` | `response_errors` | deterministic |  | 25,000 | prod2_eval, prod_eval |  |  |  |
| `ext.language_spans` | `language_spans` | deterministic |  | 8,000 | prod2_local | tr.translate |  |  |
| `ext.lexical_match` | `lexical_spans` | deterministic |  | 18,000 | prod2_local, prod2_local_c, prod3_topup_local |  |  |  |
| `ext.lexical_match` | `ud_lexical_spans` | annotation | ud_gold | 8,000 | prod2_local_b |  |  |  |
| `ext.metadata` | `catalogue_metadata` | deterministic |  | 9,000 | prod2_local, prod3_local |  |  |  |
| `ext.temporal_expressions` | `temporal_spans` | deterministic |  | 18,000 | prod2_local, prod3_topup_local |  |  |  |
| `ext.text_diff` | `version_changes` | deterministic |  | 15,000 | prod3_topup_local, prod_local |  |  |  |
| `gen.continue` | `source_continuation` | deterministic |  | 40,000 | prod4_writing |  |  |  |
| `gen.format_convert` | `catalogue_records` | deterministic | catalogue_metadata | 14,000 | prod2_local, prod3_topup_local |  |  |  |
| `gen.infill` | `masked_original` | deterministic |  | 38,000 | prod3_topup_local, prod_local |  |  |  |
| `gen.minimal_pairs` | `minimal_pair_rules` | annotation | ud_gold | 6,000 | prod3_local |  |  |  |
| `gen.record_operations` | `record_operations` | deterministic | catalogue_metadata | 11,000 | prod2_local, prod3_topup_local |  |  |  |
| `gen.record_operations` | `record_operations_synthetic` | deterministic | synthetic_records | 8,000 | prod2_local_b |  |  |  |
| `gen.text_from_brief` | `source_text` | deterministic |  | 25,000 | prod4_writing |  |  |  |
| `lex.derivation` | `derivation_derinet` | annotation | derinet | 5,000 | prod3_lex |  |  |  |
| `morph.agreement_transform` | `agreement_rules` | annotation | ud_gold | 3,000 | prod3_local |  |  |  |
| `morph.feature_identify` | `ud_annotation` | annotation |  | 20,000 | prod_local |  |  |  |
| `morph.inflect` | `inflect_morfflex` | tool | morfflex | 10,000 | prod3_lex |  |  |  |
| `morph.lemmatize` | `ud_annotation` | annotation |  | 25,000 | prod_local |  |  |  |
| `morph.pos_tag` | `ud_annotation` | annotation |  | 20,000 | prod_local |  |  |  |
| `morph.syntax_constituents` | `ud_syntax_spans` | annotation |  | 10,000 | prod3_local |  |  |  |
| `morph.text_restore` | `restore_from_lemmas` | annotation |  | 8,000 | prod2_local | morph.lemmatize |  |  |
| `morph.text_restore` | `restore_from_teacher_lemmas` | annotation | teacher_silver | 5,000 | prod2_local_b | morph.lemmatize |  |  |
| `morph.word_extract` | `ud_word_spans` | annotation |  | 11,000 | prod2_local, prod2_local_c |  |  |  |
| `ret.evidence_sufficiency` | `sufficiency_from_grounded` | deterministic |  | 16,000 | prod3_topup_rag, prod_rag | ret.grounded_answer |  |  |
| `ret.query_clarify` | `clarify_from_bundle` | deterministic |  | 6,500 | prod2_topics, prod_rag | ret.query_generate |  |  |
| `ret.query_decompose` | `decompose_from_bundle` | deterministic |  | 12,000 | prod3_topup_rag, prod_rag | ret.query_generate |  |  |
| `ret.query_rewrite` | `rewrite_from_bundle` | deterministic |  | 27,000 | prod2_topics, prod3_topup_rag, prod_rag | ret.query_generate |  |  |
| `ret.rerank` | `rank_from_grades` | deterministic (projection) |  | 25,000 | prod_rag | ret.relevance_classify |  |  |
| `ret.search_request` | `search_request_ext` | deterministic |  | 4,000 | prod2_derived | ret.query_generate |  |  |
| `ret.search_request` | `search_request_from_bundle` | deterministic |  | 10,000 | prod_search | ret.query_generate |  |  |
| `rw.anonymize` | `anonymize_target` | deterministic |  | 12,000 | prod2_local, prod3_topup_local |  |  |  |
| `rw.apply_inline_edits` | `inline_applied` | deterministic |  | 13,000 | prod2_local, prod3_topup_local |  |  |  |
| `rw.entity_replace` | `rename_target` | deterministic |  | 9,000 | prod2_local, prod3_topup_local |  |  |  |
| `rw.entity_replace` | `ud_rename_target` | annotation | ud_gold | 5,000 | prod2_local_b |  |  |  |
| `rw.register_transfer` | `standard_original` | deterministic | colloquial_injection | 6,000 | prod2_local_b |  |  |  |
| `rw.selective_edit` | `selective_target` | deterministic |  | 22,000 | prod2_local, prod_local |  |  |  |
| `seg.article_split` | `page_articles` | deterministic |  | 11,000 | prod2_teacher, prod3_teacher |  |  |  |
| `seg.continuation_select` | `original_continuation` | deterministic |  | 15,000 | prod2_local, prod3_topup_local |  |  |  |
| `seg.discontinuity` | `defect_spans` | deterministic |  | 12,000 | prod3_topup_local, prod_local |  |  |  |
| `seg.insertion_point` | `removed_gap` | deterministic |  | 24,000 | prod3_topup_local, prod_local |  |  |  |
| `seg.intruder` | `inserted_item` | deterministic |  | 24,000 | prod3_topup_local, prod_local |  |  |  |
| `seg.reorder` | `document_order_v2` | deterministic |  | 36,000 | prod3_topup_local, prod_local |  |  |  |
| `seg.section_type` | `markup_block_types` | deterministic |  | 6,000 | prod2_teacher, prod3_teacher |  |  |  |
| `seg.split` | `gold_segments` | deterministic |  | 26,000 | prod3_topup_local, prod_local |  |  |  |
| `seg.structure_restore` | `markdown_structure` | deterministic |  | 8,000 | prod3_local, prod_local |  |  |  |
| `seg.unit_align` | `aligned_units` | deterministic |  | 19,000 | prod2_local, prod2_local_c, prod3_topup_local |  |  |  |
| `sem.version_diff` | `version_differences` | hybrid |  | 5,000 | prod2_local | hist.modernize |  |  |
| `sum.faithfulness_check` | `faithfulness_errors` | hybrid |  | 10,000 | prod2_local | sum.abstractive |  |  |
| `tr.align` | `pivot_alignment` | deterministic |  | 12,000 | prod2_teacher | tr.translate |  |  |
| `tr.error_detect` | `translation_corrections` | hybrid |  | 8,000 | prod2_local | tr.translate |  |  |
| `tr.translate` | `czech_original` | deterministic |  | 40,000 | prod3_reverse | tr.translate |  |  |
