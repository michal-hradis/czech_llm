# Third production dataset (#133)

485,396 more accepted training records: the tasks that were missing from `prod-export-v3`, translation into
Czech, and a top-up of existing tasks from dataset v0.3. Additive: the earlier runs and
`prod-export-v3` are unchanged ([production2.md](production2.md)). The combined export is
`$G/prod-export-v4`.

- Dataset v0.3 (build `2e623d33…`), train split, with the carried bench-0.2 exclusions
  (`splits/v0.3/exclusions/bench-0.2.json`); `prod3-reverse` reads v0.2 runs and stays on v0.2.
- Teacher: Gemma 4 31B FP8 with the profile of the earlier runs, one vLLM server on one GPU.
- Runs, exports, reports and samples quote restricted texts: they stay in `$CZECH_CORPUS_DATA`.

## Runs

| run | config | what | accepted | rejected | skipped |
|---|---|---|---:|---:|---:|
| `prod3-local` | `prod3_local.yaml` | new rule-based and UD-gold tasks, metadata, structure restoring | 8,819 | 2 | 0 |
| `prod3-teacher` | `prod3_teacher.yaml` | new teacher tasks with their upstream records, article splitting, thin segmentation tasks (3 rounds) | 52,331 | 1,305 | 1,816 |
| `prod3-teacher-b` | `prod3_teacher_b.yaml` | teacher route of `morph.agreement_transform`, gender only | 1,425 | 70 | 0 |
| `prod3-taxonomy` | `prod3_taxonomy.yaml` | `cls.taxonomy_generate`, apart because its sampler is slow | 927 | 96 | 0 |
| `prod3-reverse` | `prod3_reverse.yaml` | accepted cs→X translations of the earlier runs reversed (no inference; stays on dataset v0.2) | 37,811 | 0 | 0 |
| `prod3-lex` | `prod3_lex.yaml` | `morph.inflect`, `lex.derivation` (#130) | 10,623 | 0 | 0 |
| `prod3-topup-local` | `prod3_topup_local.yaml` | top-up of 31 deterministic tasks | 159,083 | 270 | 0 |
| `prod3-topup-teacher` | `prod3_topup_teacher.yaml` | top-up of 22 teacher tasks | 137,911 | 4,071 | 319 |
| `prod3-topup-rag` | `prod3_topup_rag.yaml` | top-up of the retrieval and grounded-answer tasks (3 rounds) | 76,466 | 1,703 | 0 |
| **total** | | | **485,396** | 7,517 | 2,135 |

The v0.3 runs that repeat earlier tasks `continue` the v0.2 runs, so a passage used there for the same
task is not used again. That is allowed because v0.3 contains the v0.2 documents unchanged (`build.json`
`base`) and its exclusions are the v0.2 ones carried over; any other dataset difference is still refused.

## Export

| | |
|---|---|
| directory | `$G/prod-export-v4` (read-only) |
| examples | **1,895,730** (1,403,100 of `prod-export-v3`, all with unchanged text, and 492,630 new), 112 tasks |
| sha256 (`train.jsonl`, = manifest) | `4fa65803be2b83e0a4bdb1ba75969b02046586e664407cdce20edd960f8ddfb9` |
| presentation version | `e8bebdc8` |
| independent check (`freeze_check.json`) | 124,132 source documents, every role: 0 violations, 0 unknown; no held-out composition; no empty message |
| new runs alone | `$G/prod3-export`, 492,630 examples |

New examples exceed the new records because the export adds exact projections (e.g. one entity type of an
NER record), as before. 52 `cls.taxonomy_generate` records have no applicable rendering and are not exported.

Tokens (Qwen3-0.6B tokenizer, before the length filter):

| export | examples | prompt | response | total |
|---|---:|---:|---:|---:|
| prod3-export | 492,630 | 235,082,493 | 72,067,587 | 307,150,080 |
| prod-export-v4 | 1,895,730 | 865,554,322 | 249,120,888 | 1,114,675,210 |

Examples, documents, instruction variety and lengths per task: [dataset_statistics.md](dataset_statistics.md).

**Training split:** do not use the trainer's `val_fraction` on this export. v0.3 records name a carried
document's group `base:<group>`, v0.2 records `<group>`, so one document can land in both splits. Use the
files in `$CZECH_CORPUS_DATA/training/splits/prod-export-v4-s0` (#135).

## Sanity check, filtered and dropped

All finished runs went through automatic checks (exclusions, held-out compositions, duplicates, empty
outputs) and a quick look at samples: about 10 per new task, 3 per topped-up teacher task. This finds
systematic breakage only; it is not a quality estimate. No judge was used.

**Filtered from the new runs: 654 records (0.13 %)**, by record id (`drop_records` in
`configs/presentation/export_prod3.yaml`, list in `$G/prod3-logs/drop_records.json`):
- 426 duplicates (task, input, parameters) within the new runs, 414 of them `morph.inflect`;
- 137 duplicates of `prod-export-v3`, mostly `seg.reorder` (76) and `ext.ner` (46). 34 have the same record
  id as the v3 record, so the combined export keeps that one (its `not_exported` shows 103);
- 91 reversed translations whose Czech original has gaps (lost formulas or words).

The content rules of `prod-export-v3` apply unchanged to its records (4,117 left out, as before).

**Dropped or reduced before the full runs, after reading a trial:**
- `morph.agreement_transform`, teacher route: number and tense left out (accepted records with wrong
  agreement, e.g. "tolik lidí" → "tolik člověka"); gender kept, with about one error in 25–33 samples;
- `cls.taxonomy_generate`: 1,500 instead of 5,000 (slow sampler).

**Not generated:** `hist.archaism_explain`, `ret.query_expansion`, `rw.expand_notes`,
`hist.orthography_normalize` (dropped for quality in earlier campaigns).

**Kept, known:**
- about 10 % of the `rw.apply_inline_edits` texts contain an empty tag (`<insert></insert>`); the targets
  handle it, and `prod-export-v3` has the same share;
- `lex.derivation` follows DeriNet, including its etymological links (neděle from dělat);
- 13 of 66 (`comp.classify_then_extract`) and 8 of 27 (`comp.filter_sort_extract`) accepted trial answers
  were empty by design.

## Shortfalls

The target was about 500k. Several tasks ran out of suitable documents rather than being rejected, most of
all `morph.agreement_transform` from UD, `ext.metadata`, `seg.section_type`, `seg.topic_segment`.

| run | task | wanted | accepted | rejected | skipped |
|---|---|---:|---:|---:|---:|
| local | `morph.agreement_transform` | 3,000 | 74 | 0 | 0 |
| local | `morph.syntax_constituents` | 10,000 | 5,033 | 0 | 0 |
| local | `gen.minimal_pairs` | 6,000 | 2,359 | 0 | 0 |
| local | `ext.metadata` | 6,000 | 169 | 0 | 0 |
| local | `seg.structure_restore` | 4,000 | 1,184 | 2 | 0 |
| teacher | `ext.ner` | 12,000 | 10,879 | 370 | 0 |
| teacher | `comp.classify_then_extract` | 4,000 | 3,433 | 0 | 567 |
| teacher | `ext.events` | 12,000 | 11,342 | 658 | 0 |
| teacher | `comp.filter_sort_extract` | 3,000 | 810 | 0 | 122 |
| teacher | `ext.atomic_claims` | 6,000 | 5,227 | 28 | 0 |
| teacher | `ext.statements` | 3,000 | 1,553 | 0 | 0 |
| teacher | `rw.paraphrase` | 6,000 | 5,751 | 249 | 0 |
| teacher | `sem.paraphrase_identify` | 8,000 | 4,652 | 0 | 390 |
| teacher | `sem.assertion_status` | 6,000 | 5,263 | 0 | 737 |
| teacher | `seg.topic_segment` | 4,000 | 810 | 0 | 0 |
| teacher | `seg.section_type` | 4,000 | 61 | 0 | 0 |
| teacher | `seg.article_split` | 6,000 | 2,550 | 0 | 0 |
| teacher-b | `morph.agreement_transform` | 3,000 | 1,425 | 70 | 0 |
| taxonomy | `cls.taxonomy_generate` | 1,500 | 927 | 96 | 0 |
| reverse | `tr.translate` | 40,000 | 37,811 | 0 | 0 |
| lex | `morph.inflect` | 10,000 | 5,853 | 0 | 0 |
| lex | `lex.derivation` | 5,000 | 4,770 | 0 | 0 |
| topup-local | `corr.diacritics_restore` | 8,000 | 7,985 | 15 | 0 |
| topup-local | `corr.whitespace_hyphenation` | 8,000 | 8,000 | 0 | 0 |
| topup-local | `corr.spelling_correct` | 10,000 | 8,916 | 0 | 0 |
| topup-local | `corr.punctuation_restore` | 8,000 | 7,873 | 127 | 0 |
| topup-local | `corr.ocr_correct` | 10,000 | 9,922 | 78 | 0 |
| topup-local | `corr.ocr_flag` | 5,000 | 4,951 | 49 | 0 |
| topup-local | `corr.artifact_cleanup` | 6,000 | 5,968 | 0 | 0 |
| topup-local | `corr.duplicate_remove` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `corr.ocr_select` | 4,000 | 3,773 | 0 | 0 |
| topup-local | `corr.ocr_consolidate` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `seg.reorder` | 6,000 | 6,000 | 0 | 0 |
| topup-local | `seg.split` | 6,000 | 6,000 | 0 | 0 |
| topup-local | `seg.intruder` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `seg.insertion_point` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `seg.discontinuity` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `ext.text_diff` | 5,000 | 4,834 | 0 | 0 |
| topup-local | `gen.infill` | 8,000 | 8,000 | 0 | 0 |
| topup-local | `cls.period_estimate` | 6,000 | 6,000 | 0 | 0 |
| topup-local | `corr.capitalization_restore` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `corr.grammar_correct` | 8,000 | 7,958 | 0 | 0 |
| topup-local | `corr.numeric_normalize` | 5,000 | 4,569 | 0 | 0 |
| topup-local | `ext.temporal_expressions` | 6,000 | 4,553 | 0 | 0 |
| topup-local | `corr.abbreviation_expand` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `ext.lexical_match` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `gen.format_convert` | 6,000 | 5,782 | 0 | 0 |
| topup-local | `gen.record_operations` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `rw.anonymize` | 4,000 | 4,000 | 0 | 0 |
| topup-local | `rw.apply_inline_edits` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `rw.entity_replace` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `seg.unit_align` | 3,000 | 3,000 | 0 | 0 |
| topup-local | `seg.continuation_select` | 3,000 | 2,999 | 1 | 0 |
| topup-teacher | `sum.abstractive` | 16,000 | 13,906 | 536 | 0 |
| topup-teacher | `hist.modernize` | 6,000 | 5,656 | 1 | 0 |
| topup-teacher | `ext.keyphrases` | 7,000 | 6,964 | 36 | 0 |
| topup-teacher | `sum.keywords_generate` | 7,000 | 6,998 | 2 | 0 |
| topup-teacher | `sum.extractive` | 5,000 | 4,879 | 12 | 0 |
| topup-teacher | `sum.title` | 7,000 | 6,985 | 15 | 0 |
| topup-teacher | `sum.structured` | 6,000 | 3,722 | 65 | 0 |
| topup-teacher | `cls.topic` | 8,000 | 8,000 | 0 | 0 |
| topup-teacher | `cls.custom_categories` | 6,000 | 4,489 | 0 | 0 |
| topup-teacher | `rw.shorten` | 8,000 | 7,538 | 402 | 0 |
| topup-teacher | `rw.simplify` | 10,000 | 9,915 | 85 | 0 |
| topup-teacher | `rw.register_transfer` | 8,000 | 7,908 | 92 | 0 |
| topup-teacher | `cls.genre_register` | 4,000 | 3,270 | 435 | 0 |
| topup-teacher | `cls.sentiment_stance` | 6,000 | 5,554 | 446 | 0 |
| topup-teacher | `cls.text_type` | 6,000 | 4,215 | 681 | 0 |
| topup-teacher | `ext.custom_entities` | 9,000 | 8,299 | 382 | 319 |
| topup-teacher | `ext.relations` | 8,000 | 6,870 | 28 | 0 |
| topup-teacher | `ext.coreference` | 3,000 | 2,062 | 114 | 0 |
| topup-teacher | `ext.quotations` | 6,000 | 4,693 | 279 | 0 |
| topup-teacher | `ext.schema_records` | 6,000 | 4,963 | 168 | 0 |
| topup-teacher | `gen.question_for_answer` | 8,000 | 6,030 | 287 | 0 |
| topup-teacher | `tr.constrained_translate` | 5,000 | 4,995 | 5 | 0 |
| topup-rag | `ret.query_generate` | 22,000 | 17,427 | 1,204 | 0 |
| topup-rag | `ret.relevance_classify` | 16,000 | 15,538 | 0 | 0 |
| topup-rag | `ret.relevant_span_highlight` | 10,000 | 9,993 | 7 | 0 |
| topup-rag | `ret.query_rewrite` | 6,000 | 6,000 | 0 | 0 |
| topup-rag | `ret.query_decompose` | 4,000 | 4,000 | 0 | 0 |
| topup-rag | `ret.grounded_answer` | 12,000 | 11,656 | 344 | 0 |
| topup-rag | `sem.multi_passage_qa` | 6,000 | 5,852 | 148 | 0 |
| topup-rag | `ret.evidence_sufficiency` | 6,000 | 6,000 | 0 | 0 |

## Reproduction

```bash
export CZECH_CORPUS_DATA=...; G=$CZECH_CORPUS_DATA/generation
# teacher configs name the endpoint http://127.0.0.1:8017/v1
scripts/gen_chain.sh configs/generation/prod3_<name>.yaml $G/prod3-<name> "" 1     # 3 rounds: teacher, topup-rag
czech-gen export --config configs/presentation/export_prod3.yaml --runs <v3 runs> <prod3 runs> --out $G/prod-export-v4
```
