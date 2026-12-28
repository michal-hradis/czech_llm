# Statistics of the training export (`prod-export-v4`)

What the current training data contains, per family, per task and per source. How it was made:
[production3.md](production3.md), [production2.md](production2.md), [production.md](production.md).

## Summary

- **Size:** 1,895,730 examples of 112 tasks in 15 families, 1.11 billion tokens (78 % prompt, 22 % response).
  492,630 examples are new since `prod-export-v3`.
- **Sources:** 124,132 documents with 122 million words, 980 words on average. semANT (scanned historical
  text) gives 39 % of the words, BUT-LCC (web) 18 %, Wikisource 16 %, Wikipedia 15 %, psp.cz
  (parliament) 10 %, UD treebanks 3 %. An example usually shows one passage, not the whole document.
- **Balance:** retrieval (17.6 %), correction (15.9 %) and extraction (14.5 %) hold almost half of the
  tokens. The largest single task is `ret.relevance_classify` with 4.3 %.
- **Lengths:** the average prompt has 457 tokens and the average response 131. Responses range from 3 tokens
  (`corr.ocr_select`, `seg.insertion_point`) to 1,577 (`ext.atomic_claims`). 310 examples exceed the
  4,096-token limit of training.
- **Thin tasks:** `ext.metadata` (373), `seg.section_type` (428), `comp.filter_sort_extract` (810) and
  `cls.taxonomy_generate` (875) have under 1,000 examples.
- **Most response words repeat the prompt** (#137): 56 % of the response words lie in a word 4-gram the
  prompt already has, so about 110 of the 249 million response tokens are new text. Correction,
  segmentation, rewriting and extraction copy the most (`seg` 91 %, `corr` 70 %, `rw` 66 %, `ext` 62 %);
  translation, morphology, summaries and labels the least. No writing route with a human target
  (`gen.continue`, `gen.text_from_brief`, `gen.text_from_brief_teacher`, `rw.expand_notes`) is in this export.
- **Instruction variety is uneven.** 24 tasks have a generated instruction pool or many seeds and use 14–162
  instruction texts. The other 88 tasks, with 54 % of the examples, use 8 or fewer, and 54 of them at most 3.
  `morph.syntax_constituents`, `sem.paraphrase_identify` and `sum.faithfulness_check` have a single text; in
  `rw.shorten`, `tr.error_detect`, `rw.speech_perspective` and `sem.multi_passage_qa` one text covers
  94–99 % of the examples. Students may depend on that wording; more texts can be added by re-exporting,
  without generating new records.

## Columns

- **new**: examples not in `prod-export-v3`.
- **source documents**: distinct documents behind the examples, in any role (also distractor passages);
  **avg document**: their average full length in words. A document serves several tasks, so the family and
  task counts do not add up to the total.
- **instructions**: distinct instruction texts used; **most used**: share of the task's examples with the
  most frequent one. Parameter and output-format clauses, input labels, wrappers and identifiers vary
  further and are not counted.
- **output formats**: distinct answer formats (e.g. JSON, lines, label only).
- **copied**: share of the response words that the prompt already contains: a response word is copied when
  it lies in a lower-cased word 4-gram that also occurs in the prompt (system, user and earlier turns); a
  response under 4 words is copied when the prompt contains it (a label listed in the instruction). Family
  and total values are weighted by response tokens. Interleaved outputs (a tag after every word, as in
  `morph.pos_tag`) break the 4-grams and count as new. **new response tokens** (last table) applies a task's
  uncopied share to its response tokens: an estimate (words, not tokenizer tokens).
- **writing routes** (last table): the tasks with human-written targets of #137 / #141 together, their
  supervised response tokens and share of all response tokens. The 5–10 % of #137 is a provisional
  planning range for these routes together, not a quota.
- **prompt / response**: tokens of the Qwen3-0.6B tokenizer, chat template included; **p95 total** is prompt
  plus response. Measured before the length limit.

## Tables

| family | tasks | examples | new | source documents | avg document (words) | avg prompt | avg response | copied | share of tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| corr | 14 | 318,622 | 83,910 | 58,662 | 665 | 339 | 216 | 70% | 15.9% |
| ret | 13 | 312,601 | 74,496 | 53,600 | 1,008 | 583 | 45 | 39% | 17.6% |
| ext | 15 | 231,385 | 79,402 | 80,984 | 933 | 518 | 182 | 62% | 14.5% |
| rw | 9 | 167,752 | 41,110 | 59,901 | 679 | 380 | 227 | 66% | 9.1% |
| morph | 8 | 162,038 | 11,970 | 31,349 | 948 | 201 | 101 | 7% | 4.4% |
| seg | 11 | 158,520 | 34,528 | 68,698 | 925 | 456 | 108 | 91% | 8.0% |
| sum | 7 | 111,256 | 36,490 | 56,079 | 867 | 664 | 83 | 21% | 7.5% |
| tr | 5 | 109,441 | 42,715 | 33,008 | 532 | 304 | 192 | 9% | 4.9% |
| cls | 7 | 92,513 | 32,402 | 57,897 | 1,027 | 500 | 14 | 33% | 4.3% |
| gen | 6 | 85,720 | 25,171 | 52,947 | 982 | 418 | 134 | 59% | 4.2% |
| eval | 5 | 74,103 | 0 | 43,194 | 901 | 719 | 51 | 66% | 5.1% |
| sem | 7 | 41,487 | 15,767 | 31,714 | 863 | 616 | 38 | 63% | 2.4% |
| hist | 1 | 13,455 | 5,656 | 5,612 | 1,377 | 362 | 262 | 74% | 0.8% |
| comp | 3 | 12,067 | 4,243 | 20,284 | 923 | 1,100 | 63 | 45% | 1.3% |
| lex | 1 | 4,770 | 4,770 | 4,770 | 433 | 128 | 7 | 1% | 0.1% |
| **all** | 112 | 1,895,730 | 492,630 | 124,132 | 980 | 457 | 131 | 56% | 100.0% |

| task | examples | new | source documents | avg document (words) | instructions | most used | output formats | avg prompt | avg response | copied | p95 total | share of tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cls.custom_categories` | 9,893 | 4,489 | 9,893 | 1,175 | 2 | 63% | 2 | 954 | 36 | 8% | 1,585 | 0.88% |
| `cls.genre_register` | 16,897 | 3,270 | 13,045 | 1,191 | 8 | 19% | 2 | 384 | 9 | 67% | 741 | 0.59% |
| `cls.period_estimate` | 20,018 | 5,999 | 14,140 | 1,413 | 162 | 1% | 2 | 419 | 11 | 62% | 720 | 0.77% |
| `cls.sentiment_stance` | 13,712 | 5,554 | 11,915 | 1,106 | 6 | 31% | 2 | 328 | 7 | 49% | 718 | 0.41% |
| `cls.taxonomy_generate` | 875 | 875 | 6,208 | 623 | 5 | 26% | 2 | 1,602 | 182 | 0% | 2,438 | 0.14% |
| `cls.text_type` | 8,118 | 4,215 | 7,147 | 790 | 4 | 54% | 2 | 515 | 14 | 0% | 1,023 | 0.39% |
| `cls.topic` | 23,000 | 8,000 | 23,000 | 890 | 3 | 40% | 3 | 515 | 7 | 60% | 949 | 1.08% |
| `comp.classify_then_extract` | 3,433 | 3,433 | 6,529 | 827 | 5 | 39% | 3 | 1,183 | 68 | 11% | 1,773 | 0.39% |
| `comp.filter_sort_extract` | 810 | 810 | 2,017 | 1,462 | 5 | 47% | 2 | 1,472 | 112 | 56% | 2,297 | 0.12% |
| `comp.retrieve_summarize` | 7,824 | 0 | 12,414 | 888 | 2 | 66% | 2 | 1,025 | 55 | 61% | 1,629 | 0.76% |
| `corr.abbreviation_expand` | 13,000 | 3,000 | 11,612 | 508 | 2 | 55% | 3 | 332 | 148 | 94% | 1,022 | 0.56% |
| `corr.artifact_cleanup` | 14,174 | 5,968 | 11,569 | 976 | 5 | 41% | 5 | 772 | 466 | 98% | 2,084 | 1.57% |
| `corr.capitalization_restore` | 28,999 | 3,999 | 23,284 | 661 | 5 | 51% | 6 | 365 | 259 | 76% | 1,437 | 1.62% |
| `corr.diacritics_restore` | 44,125 | 7,983 | 29,066 | 668 | 152 | 1% | 5 | 260 | 246 | 25% | 1,074 | 2.00% |
| `corr.duplicate_remove` | 9,000 | 3,000 | 7,880 | 967 | 4 | 57% | 5 | 505 | 282 | 99% | 1,548 | 0.64% |
| `corr.grammar_correct` | 24,490 | 7,957 | 6,624 | 347 | 2 | 55% | 5 | 197 | 83 | 77% | 480 | 0.62% |
| `corr.numeric_normalize` | 12,609 | 4,569 | 11,555 | 756 | 5 | 32% | 3 | 282 | 107 | 79% | 563 | 0.44% |
| `corr.ocr_consolidate` | 8,000 | 4,000 | 3,860 | 1,824 | 3 | 48% | 2 | 615 | 194 | 95% | 1,418 | 0.58% |
| `corr.ocr_correct` | 24,460 | 9,922 | 6,444 | 1,411 | 134 | 1% | 6 | 344 | 232 | 59% | 1,197 | 1.26% |
| `corr.ocr_flag` | 20,677 | 4,951 | 6,342 | 1,443 | 74 | 2% | 1 | 315 | 296 | 58% | 1,280 | 1.13% |
| `corr.ocr_select` | 6,773 | 3,773 | 3,695 | 1,833 | 3 | 41% | 2 | 599 | 3 | 100% | 1,030 | 0.37% |
| `corr.punctuation_restore` | 33,695 | 7,872 | 21,719 | 525 | 89 | 2% | 3 | 287 | 183 | 79% | 880 | 1.42% |
| `corr.spelling_correct` | 45,121 | 8,916 | 32,146 | 501 | 143 | 1% | 6 | 285 | 165 | 88% | 868 | 1.82% |
| `corr.whitespace_hyphenation` | 33,499 | 8,000 | 19,036 | 762 | 60 | 10% | 4 | 344 | 269 | 73% | 1,205 | 1.84% |
| `eval.citation_check` | 6,814 | 0 | 11,176 | 665 | 2 | 56% | 2 | 895 | 41 | 0% | 1,285 | 0.57% |
| `eval.claim_coverage` | 6,854 | 0 | 6,854 | 528 | 3 | 48% | 2 | 480 | 43 | 0% | 767 | 0.32% |
| `eval.instruction_compliance` | 17,836 | 0 | 20,298 | 908 | 3 | 48% | 2 | 726 | 10 | 0% | 1,406 | 1.18% |
| `eval.refine` | 17,819 | 0 | 19,834 | 932 | 3 | 45% | 1 | 638 | 128 | 99% | 1,593 | 1.22% |
| `eval.response_errors` | 24,780 | 0 | 26,075 | 888 | 3 | 48% | 2 | 789 | 30 | 33% | 1,488 | 1.82% |
| `ext.atomic_claims` | 12,656 | 5,227 | 12,656 | 572 | 3 | 49% | 2 | 528 | 1,577 | 70% | 3,391 | 2.39% |
| `ext.coreference` | 4,814 | 2,062 | 4,635 | 601 | 3 | 51% | 4 | 604 | 114 | 40% | 1,274 | 0.31% |
| `ext.custom_entities` | 18,183 | 8,299 | 16,876 | 909 | 2 | 50% | 5 | 585 | 74 | 38% | 1,172 | 1.07% |
| `ext.events` | 21,144 | 11,331 | 18,109 | 1,274 | 2 | 56% | 2 | 635 | 148 | 54% | 1,415 | 1.49% |
| `ext.keyphrases` | 20,153 | 6,964 | 20,153 | 620 | 2 | 51% | 2 | 494 | 62 | 15% | 930 | 1.01% |
| `ext.language_spans` | 8,000 | 0 | 12,934 | 530 | 4 | 39% | 3 | 437 | 101 | 96% | 864 | 0.39% |
| `ext.lexical_match` | 26,000 | 3,000 | 19,585 | 734 | 4 | 39% | 3 | 447 | 168 | 95% | 1,280 | 1.43% |
| `ext.metadata` | 373 | 169 | 373 | 1,885 | 2 | 51% | 2 | 723 | 30 | 24% | 1,092 | 0.03% |
| `ext.ner` | 60,026 | 14,884 | 44,459 | 963 | 134 | 1% | 5 | 402 | 93 | 38% | 924 | 2.67% |
| `ext.quotations` | 9,522 | 4,693 | 8,580 | 732 | 3 | 76% | 2 | 561 | 109 | 80% | 1,321 | 0.57% |
| `ext.relations` | 12,100 | 6,870 | 11,305 | 662 | 3 | 42% | 2 | 582 | 56 | 15% | 1,087 | 0.69% |
| `ext.schema_records` | 8,963 | 4,963 | 8,446 | 761 | 2 | 55% | 3 | 836 | 93 | 24% | 1,506 | 0.75% |
| `ext.statements` | 3,941 | 1,553 | 3,941 | 541 | 2 | 50% | 3 | 449 | 152 | 94% | 934 | 0.21% |
| `ext.temporal_expressions` | 13,193 | 4,553 | 12,782 | 612 | 5 | 36% | 4 | 394 | 82 | 21% | 657 | 0.56% |
| `ext.text_diff` | 12,317 | 4,834 | 10,502 | 939 | 5 | 39% | 2 | 801 | 64 | 64% | 1,485 | 0.96% |
| `gen.data_to_text` | 5,951 | 0 | 5,951 | 1,069 | 4 | 40% | 2 | 215 | 107 | 32% | 567 | 0.17% |
| `gen.format_convert` | 11,421 | 5,782 | 18,110 | 1,555 | 6 | 38% | 2 | 344 | 211 | 67% | 945 | 0.57% |
| `gen.infill` | 34,470 | 8,000 | 23,963 | 633 | 62 | 4% | 2 | 388 | 98 | 74% | 1,035 | 1.50% |
| `gen.minimal_pairs` | 2,359 | 2,359 | 2,359 | 478 | 6 | 40% | 2 | 237 | 111 | 90% | 515 | 0.07% |
| `gen.question_for_answer` | 14,426 | 6,030 | 13,655 | 718 | 6 | 22% | 2 | 340 | 61 | 9% | 624 | 0.52% |
| `gen.record_operations` | 17,093 | 3,000 | 23,295 | 1,306 | 4 | 38% | 2 | 688 | 228 | 54% | 1,650 | 1.40% |
| `hist.modernize` | 13,455 | 5,656 | 5,612 | 1,377 | 135 | 2% | 2 | 362 | 262 | 74% | 1,162 | 0.75% |
| `lex.derivation` | 4,770 | 4,770 | 4,770 | 433 | 4 | 62% | 3 | 128 | 7 | 1% | 180 | 0.06% |
| `morph.agreement_transform` | 1,499 | 1,499 | 1,478 | 765 | 4 | 34% | 2 | 280 | 120 | 91% | 655 | 0.05% |
| `morph.feature_identify` | 33,115 | 0 | 16,342 | 819 | 151 | 1% | 3 | 177 | 28 | 7% | 288 | 0.61% |
| `morph.inflect` | 5,439 | 5,439 | 5,439 | 411 | 6 | 40% | 3 | 126 | 37 | 0% | 363 | 0.08% |
| `morph.lemmatize` | 48,945 | 0 | 18,871 | 934 | 154 | 1% | 6 | 178 | 97 | 4% | 568 | 1.21% |
| `morph.pos_tag` | 44,008 | 0 | 17,122 | 853 | 77 | 2% | 5 | 185 | 199 | 0% | 1,035 | 1.52% |
| `morph.syntax_constituents` | 5,032 | 5,032 | 5,032 | 449 | 1 | 100% | 3 | 408 | 32 | 55% | 656 | 0.20% |
| `morph.text_restore` | 13,000 | 0 | 9,553 | 784 | 4 | 34% | 2 | 249 | 72 | 46% | 715 | 0.37% |
| `morph.word_extract` | 11,000 | 0 | 6,490 | 411 | 4 | 39% | 3 | 321 | 38 | 51% | 521 | 0.35% |
| `ret.crosslingual_relevance` | 6,000 | 0 | 9,562 | 995 | 2 | 68% | 2 | 762 | 19 | 0% | 1,206 | 0.42% |
| `ret.evidence_sufficiency` | 20,883 | 6,000 | 25,281 | 934 | 3 | 49% | 1 | 981 | 35 | 9% | 1,523 | 1.90% |
| `ret.grounded_answer` | 26,266 | 11,656 | 32,271 | 952 | 2 | 73% | 2 | 980 | 24 | 82% | 1,511 | 2.37% |
| `ret.query_clarify` | 6,500 | 0 | 6,312 | 1,033 | 3 | 49% | 2 | 108 | 19 | 25% | 157 | 0.07% |
| `ret.query_classify` | 14,000 | 0 | 12,945 | 1,034 | 3 | 55% | 3 | 171 | 8 | 58% | 234 | 0.23% |
| `ret.query_decompose` | 19,842 | 4,000 | 16,141 | 990 | 4 | 34% | 3 | 141 | 49 | 47% | 262 | 0.34% |
| `ret.query_generate` | 64,908 | 17,424 | 41,001 | 936 | 143 | 1% | 3 | 395 | 63 | 14% | 752 | 2.67% |
| `ret.query_rewrite` | 26,999 | 5,999 | 23,808 | 975 | 6 | 31% | 2 | 120 | 25 | 34% | 217 | 0.35% |
| `ret.query_title` | 3,151 | 0 | 3,151 | 1,224 | 2 | 55% | 2 | 638 | 20 | 22% | 949 | 0.19% |
| `ret.relevance_classify` | 52,173 | 19,426 | 42,444 | 946 | 160 | 1% | 3 | 896 | 28 | 1% | 1,574 | 4.32% |
| `ret.relevant_span_highlight` | 32,310 | 9,991 | 30,715 | 899 | 119 | 1% | 3 | 417 | 77 | 83% | 722 | 1.43% |
| `ret.rerank` | 31,101 | 0 | 25,291 | 948 | 148 | 3% | 3 | 934 | 59 | 81% | 1,663 | 2.77% |
| `ret.search_request` | 8,468 | 0 | 4,722 | 1,505 | 3 | 48% | 2 | 630 | 96 | 4% | 1,158 | 0.55% |
| `rw.anonymize` | 12,000 | 4,000 | 11,571 | 420 | 4 | 39% | 3 | 489 | 214 | 83% | 1,280 | 0.76% |
| `rw.apply_inline_edits` | 13,000 | 3,000 | 10,999 | 849 | 5 | 39% | 2 | 463 | 297 | 96% | 1,640 | 0.89% |
| `rw.entity_replace` | 9,486 | 3,000 | 9,130 | 450 | 4 | 39% | 3 | 333 | 223 | 90% | 1,276 | 0.47% |
| `rw.paraphrase` | 30,073 | 5,749 | 28,905 | 561 | 3 | 55% | 2 | 287 | 193 | 32% | 907 | 1.29% |
| `rw.register_transfer` | 31,719 | 7,908 | 25,996 | 564 | 4 | 74% | 2 | 246 | 176 | 44% | 854 | 1.20% |
| `rw.selective_edit` | 18,485 | 0 | 14,373 | 789 | 14 | 15% | 3 | 474 | 316 | 96% | 1,629 | 1.31% |
| `rw.shorten` | 20,247 | 7,538 | 20,247 | 600 | 2 | 99% | 2 | 576 | 172 | 56% | 1,372 | 1.36% |
| `rw.simplify` | 27,752 | 9,915 | 22,063 | 538 | 4 | 76% | 2 | 378 | 287 | 59% | 1,232 | 1.66% |
| `rw.speech_perspective` | 4,990 | 0 | 4,990 | 743 | 3 | 94% | 2 | 254 | 182 | 88% | 732 | 0.20% |
| `seg.article_split` | 3,806 | 2,550 | 7,857 | 1,603 | 2 | 55% | 3 | 835 | 755 | 97% | 2,889 | 0.54% |
| `seg.continuation_select` | 14,999 | 2,999 | 26,787 | 943 | 3 | 46% | 3 | 526 | 14 | 100% | 966 | 0.73% |
| `seg.discontinuity` | 11,235 | 4,000 | 9,791 | 870 | 6 | 28% | 5 | 525 | 76 | 89% | 1,021 | 0.61% |
| `seg.insertion_point` | 20,672 | 4,000 | 17,548 | 932 | 42 | 3% | 2 | 393 | 3 | 100% | 629 | 0.73% |
| `seg.intruder` | 26,500 | 4,000 | 27,324 | 851 | 43 | 3% | 4 | 397 | 54 | 100% | 804 | 1.07% |
| `seg.reorder` | 39,741 | 5,924 | 26,508 | 1,079 | 143 | 3% | 4 | 362 | 90 | 86% | 921 | 1.61% |
| `seg.section_type` | 428 | 61 | 428 | 4,926 | 2 | 54% | 2 | 851 | 56 | 0% | 1,988 | 0.03% |
| `seg.split` | 19,021 | 6,000 | 14,785 | 654 | 83 | 2% | 5 | 363 | 292 | 99% | 1,217 | 1.12% |
| `seg.structure_restore` | 2,511 | 1,184 | 2,233 | 1,144 | 8 | 49% | 2 | 335 | 249 | 100% | 1,566 | 0.13% |
| `seg.topic_segment` | 1,248 | 810 | 3,436 | 877 | 2 | 68% | 5 | 1,010 | 939 | 97% | 3,288 | 0.22% |
| `seg.unit_align` | 18,359 | 3,000 | 22,519 | 841 | 3 | 57% | 2 | 704 | 42 | 0% | 1,181 | 1.23% |
| `sem.assertion_status` | 5,263 | 5,263 | 5,263 | 903 | 2 | 82% | 2 | 500 | 18 | 2% | 786 | 0.24% |
| `sem.claim_verify` | 7,318 | 0 | 11,179 | 658 | 2 | 76% | 4 | 800 | 29 | 81% | 1,306 | 0.54% |
| `sem.multi_passage_qa` | 9,758 | 5,852 | 16,150 | 861 | 2 | 94% | 4 | 952 | 68 | 63% | 1,539 | 0.89% |
| `sem.nli` | 7,189 | 0 | 7,189 | 531 | 2 | 56% | 2 | 267 | 8 | 61% | 396 | 0.18% |
| `sem.paraphrase_identify` | 4,652 | 4,652 | 4,652 | 597 | 1 | 100% | 1 | 291 | 6 | 100% | 508 | 0.12% |
| `sem.shared_unique` | 3,490 | 0 | 3,490 | 538 | 2 | 50% | 3 | 549 | 78 | 60% | 912 | 0.20% |
| `sem.version_diff` | 3,817 | 0 | 2,100 | 2,111 | 2 | 54% | 2 | 676 | 65 | 73% | 1,255 | 0.25% |
| `sum.abstractive` | 40,867 | 13,906 | 36,313 | 898 | 117 | 1% | 2 | 692 | 137 | 16% | 1,444 | 3.04% |
| `sum.extractive` | 9,642 | 4,879 | 9,642 | 790 | 2 | 81% | 2 | 916 | 38 | 85% | 1,648 | 0.82% |
| `sum.faithfulness_check` | 9,077 | 0 | 10,860 | 873 | 1 | 100% | 2 | 960 | 63 | 60% | 1,561 | 0.83% |
| `sum.focused` | 3,140 | 0 | 3,140 | 1,379 | 2 | 67% | 3 | 683 | 100 | 25% | 1,096 | 0.22% |
| `sum.keywords_generate` | 20,982 | 6,998 | 20,982 | 978 | 2 | 67% | 3 | 531 | 37 | 2% | 1,109 | 1.07% |
| `sum.structured` | 7,021 | 3,722 | 7,021 | 704 | 3 | 93% | 3 | 621 | 81 | 30% | 1,457 | 0.44% |
| `sum.title` | 20,527 | 6,985 | 20,527 | 842 | 2 | 60% | 2 | 505 | 51 | 10% | 1,389 | 1.02% |
| `tr.align` | 4,079 | 0 | 3,554 | 887 | 2 | 58% | 2 | 780 | 41 | 0% | 1,415 | 0.30% |
| `tr.constrained_translate` | 17,224 | 4,995 | 14,769 | 579 | 4 | 56% | 2 | 279 | 129 | 15% | 780 | 0.63% |
| `tr.crosslingual_summary` | 4,172 | 0 | 3,632 | 881 | 3 | 53% | 2 | 309 | 163 | 1% | 717 | 0.18% |
| `tr.error_detect` | 8,000 | 0 | 7,785 | 500 | 2 | 95% | 5 | 517 | 191 | 81% | 1,403 | 0.51% |
| `tr.translate` | 75,966 | 37,720 | 29,035 | 511 | 108 | 2% | 2 | 262 | 216 | 2% | 944 | 3.26% |

| source | documents | words | avg document (words) |
|---|---:|---:|---:|
| butlcc | 38,327 | 21,790,156 | 569 |
| semant | 29,072 | 46,859,419 | 1,612 |
| wikipedia | 28,165 | 18,368,096 | 652 |
| wikisource | 14,545 | 19,451,614 | 1,337 |
| ud | 8,313 | 3,335,717 | 401 |
| psp | 5,710 | 11,897,060 | 2,084 |
| **all** | 124,132 | 121,702,062 | 980 |

| supervised response tokens | examples | response tokens | share of response tokens | share of all tokens | copied | new response tokens |
|---|---:|---:|---:|---:|---:|---:|
| **writing routes** (0 of 4 present) | 0 | 0 | 0.0% | 0.0% | 0% | 0 (0.0% of new) |
| **all tasks** | 1,895,730 | 249,120,888 | 100.0% | 22.3% | 56% | 109,883,379 (100.0% of new) |

## Reproduction

```bash
python scripts/token_stats.py $G/prod-export-v4 --config configs/training/qwen3-0.6b-pilot.yaml --out tokens.json
python scripts/export_stats.py $G/prod-export-v4 --previous $G/prod-export-v3 --tokens tokens.json \
    --dataset $CZECH_CORPUS_DATA/dataset/v0.3 --out stats.md
```
