# Second production dataset (#108)

About 500k more training records, from the tasks merged after the first production dataset
([production.md](production.md), #9). The dataset is additive and versioned separately: the
#9 runs and their export are unchanged, and the new runs continue them, so a task samples
spans it has not used before (derived tasks and second routes excepted; see
[Duplicates](#duplicates)). Use it with [training.md](training.md); the combined export is
`$G/prod-export-v3`.

**Data constraints** (the same as #9):
- frozen dataset v0.2 (build `254228fd…`), train split only;
- the bench-0.2 exclusions (`benchmark/bench-0.2/exclusions.json`; WMT is benchmark-only, so
  its 333 train documents are excluded too);
- `mode: production`.

**Teacher.** Gemma 4 31B FP8 (`RedHatAI/gemma-4-31B-it-FP8-block`, revision `5f5219032b1e…`),
with the #9 profile (`configs/teachers/gemma-4-31b-fp8.nothink.yaml`: temperature 0, no
thinking, up to 3 attempts with the gate's feedback). It ran on one data-parallel vLLM endpoint
on 3 GPUs.

**Quality control.**
- Mechanical validation: every validator and gate, plus `czech-gen validate` at the end of each
  chain (0 records with problems).
- A 1 % check before the full runs: the teacher runs at 1 % scale (`$G/prod2-check-report`) and
  the local runs (`$G/prod2-local-report`). The inspection samples were read and the configs
  adjusted ([below](#1--check-and-config-changes)).
- Sample inspection of the final runs (`$G/prod2-report/inspect.md`).
- No new per-record judges.

**Left out of the default mix:**
- `hist.archaism_explain` (poor glosses);
- the real-OCR teacher routes (opt-in);
- `ret.query_expansion` (dropped in #9);
- `rw.expand_notes` (dropped after the 1 % check).

**Sharing.** The records quote restricted texts. Runs, exports, reports and samples stay in
`$CZECH_CORPUS_DATA` and are never committed or uploaded.

## Runs

| config | what | rounds |
|---|---|---:|
| `prod2_local.yaml` | deterministic and UD-gold routes; projections of accepted #9 records (`upstream_runs`): mixed-language spans of #9 translations, injected errors in #9 summaries, modernizations and translations, text restoration from UD lemmas | 1 |
| `prod2_local_b.yaml` | second local routes of tasks listed elsewhere (a task appears once per config): UD lexical matching and renaming, synthetic record operations, colloquial-to-standard rewriting, metadata genre labels, text restoration from #9 teacher lemmas | 1 |
| `prod2_local_c.yaml` | top-up of clean local routes that `prod2_local` left with room in the pool | 1 |
| `prod2_teacher.yaml` | teacher rewriting, classification, extraction, mentions, schemas, generation, translation (constrained; a sentence-per-line pivot with alignment and cross-lingual summaries), topic segmentation, section types, article splitting | 2 |
| `prod2_teacher_b.yaml` | the teacher route of `rw.entity_replace` | 1 |
| `prod2_teacher_c.yaml` | top-up of the teacher tasks that filled their quota with room left and clean 1 % checks | 2 |
| `prod2_derived.yaml` | derived from #9 records (`upstream_runs`): verbalized claims (data-to-text, claim coverage, citation check, shared / unique), retrieve-and-summarize, need facets, cross-lingual relevance, teacher evidence sufficiency, extended search requests | 3 |
| `prod2_topics.yaml` | document-free search requests from catalogue information, and their rewrites, clarifications and classifications | 2 |
| `prod2_eval.yaml` | response evaluation over accepted records of the new runs (flawed responses, refinement, instruction compliance; deterministic) | 1 |

Each run `continues` its #9 counterparts (`pilot-*`, `prod-*`); the top-ups also continue
`prod2-local` and `prod2-teacher`. Each task therefore samples document spans it has not used
before. Exceptions: derived tasks repeat their parent's passage, and a task appearing in two
configs (second routes, `*_b`) is not continued across them.

`upstream_runs` (new here, [generation.md](generation.md)) lets a derived task read accepted
records of other runs. #9 translations, lemmas, claims and RAG bundles are reused without
repeating their upstream tasks. Each derived record names its upstream record
(`generation.upstream.record_id`, `strata.from_record`).

## Quota plan

The plan puts the new capabilities first:
- 46 of the 57 exported tasks are absent from #9, and they give 416,916 of the 485,568
  rendered examples (86 %);
- the other 11 contribute new routes of existing tasks: topic-based queries, teacher evidence
  sufficiency, command edits, pivot translation, extended search requests, and response
  evaluation over the new records.

Quotas follow pool size and the 1 % check. Weak routes are kept small (coreference 5k,
speech perspective 5k, catalogue data-to-text 2.5k). Scarce pools are asked for what they can
give.

| run | wanted | accepted |
|---|---:|---:|
| prod2-local | 203,000 | 186,744 |
| prod2-local-b | 40,000 | 34,218 |
| prod2-local-c | 22,000 | 17,892 |
| prod2-teacher | 176,500 | 131,950 |
| prod2-teacher-b | 4,000 | 352 |
| prod2-teacher-c | 30,000 | 25,768 |
| prod2-derived | 57,000 | 54,749 |
| prod2-topics | 19,500 | 19,464 |
| prod2-eval | 26,000 | 26,000 |
| **total** | **578,000** | **497,137** |

The first seven configs planned 526k. The pools left about 453k, so the two top-ups (52k
wanted, 43.7k accepted) bring the total to about 500k.

## Results

### Size: canonical, projection, rendered

`czech-gen report` over the nine runs (`$G/prod2-report`) and `czech-gen export`
(`$G/prod2-export`):

| | count |
|---|---:|
| records | 503,633: 497,137 accepted, 6,028 rejected, 468 skipped |
| **canonical accepted records** (all distinct instances) | **497,137** |
| · teacher | 215,081: 214,042 Gemma 4 31B FP8; 1,039 controls without a request (retrieve-and-summarize with no relevant passage, single-section topic segmentation) |
| · deterministic | 205,449 |
| · projection of another record (eval over records, rewrites / clarifications of query bundles, alignments of pivot translations, search requests, …) | 57,473 |
| · annotation (UD gold) | 19,134 |
| not exported: verbalized contradictions (`contradicted_facts`, [instructions.md](instructions.md)) | 3,442 |
| not exported: response evaluation built on those records' answers (`upstream_excluded`: 65 response errors, 63 refinements, 35 compliance labels) | 163 |
| not rendered: document-free `ret.query_generate` bundles (intermediate annotations, presented only through their rewrites, clarifications and classifications; [generation_rag.md](generation_rag.md)) | 7,964 |
| exact projections added at export | 0 (none of the projected tasks is in prod2) |
| **rendered training examples** (one presentation per record) | **485,568** |
| distinct main documents / main spans | 52,426 / 303,494 |
| export sha256 / presentation version | `264dd40a6caaa078…` / `5d5aafc8` |

Combined with the corrected #9 export (`prod-export-v2`, 918,044 examples):
`$G/prod-export-v3` has **1,403,100 examples** over 102 catalogue tasks. It is the frozen
training input of #120: see [Frozen combined export](#frozen-combined-export-120).

### Reuse and provenance

| | records |
|---|---:|
| derived from an accepted #9 record (`upstream_runs`) | 79,485 |
| derived from a record of another prod2 run (`from_task` / `from_runs`) | 62,909 |
| without an upstream record | 354,743 |

- **Documents.** 50,988 of the 52,426 main documents (97 %) were also used in #9: both draw on
  the same v0.2 train pool (54,123 main documents in #9).
- **Spans.** 142,903 of the 303,494 distinct main spans (47 %) also occur in #9, mostly through
  derived records and through other tasks on the same passage. A continuation run excludes spans
  only for its own task.
- **Repeated spans.** Within prod2, 3,357 main spans recur within a task. Derived tasks repeat
  their parent's passage, and two routes of one task may draw the same span (1,497 spans). These
  are reuses of a passage with another input or setting, not duplicates.
- Script: `$G/prod2-logs/reuse.json`.

### Duplicates

A duplicate here means the same task with an identical input; "with parameters" also requires
identical parameters (`$G/prod2-logs/duplicates.json`).

**Within prod2:**
- 120 records repeat another's task and input; 90 also repeat its parameters.
- By task: `ret.query_clarify` 35 and `ret.query_classify` 29 (the same bundle reached twice),
  `ext.language_spans` 11, `ret.query_rewrite` 6, and at most 3 in each other task.

**Against #9:**
- 3,389 records repeat a #9 task and input; 1,123 also repeat its parameters.
- Nearly all of the latter are `ret.evidence_sufficiency` (1,114): the new teacher route
  judged #9 bundles that #9 had projected deterministically. 1,004 reach the same decision (the
  query wording differs); **110 reach a different one**.
- The rest repeat the input with other parameters: `ret.query_generate` 1,533 (another query
  intent; not rendered) and `ret.query_decompose` 733 (another facet setting).

The combined export drops the teacher side of these 110 pairs (`conflicting_sufficiency`,
#120) and keeps #9's records. It also drops the 12 response-evaluation records built on them.
All of them stay in their runs.

### Distributions

Accepted records by the main source's metadata (per task and route:
`$G/prod2-report/report.md`, "Accepted records by …"):

| | |
|---|---|
| text origin | born-digital 76.1 %, transcription 15.9 %, OCR 8.0 % |
| period | 2010+ 52.7 %, 1990–2009 24.9 %, 1900–1944 9.7 %, 1850–1899 9.4 %, 1945–1989 1.6 %, 1800–1849 0.6 %, pre-1800 0.2 %, unknown 0.9 % |
| source | butlcc 26.5 %, wikipedia 25.1 %, ud 24.7 %, wikisource 15.5 %, semant 6.9 %, psp 1.2 % |
| genre | news 30.8 %, encyclopedic 28.8 %, web 15.9 %, nonfiction 7.8 %, periodical 5.8 %, fiction 5.4 %, spoken 3.0 %, administrative 1.8 %, scientific 0.8 % |
| licence (most restrictive source) | allowed 199,951, restricted 163,518, noncommercial 119,142, unknown 14,526 |

The licence mix is like #9's: the dataset is for internal training and is not redistributed.

**Presentation** (the corrected presenter of #65):
- 0.1 % of prompts mix formal and informal address;
- all 57 exported tasks have instruction pools;
- per-task core use, renderings and wrappers: report section "Presentation".

### Exclusions (fail-closed)

- The samplers drop excluded documents before sampling (`excluded: {source:wmt: 333}` in each
  run log).
- The report's independent check covers every source document of every record, in every role
  (main, context, candidate, distractor, reference). Result: **0 violations and 0 unknown
  documents in all nine runs**.
- The export filter itself checks the mode (production), the dataset version (v0.2), the
  benchmark version of the exclusions (bench-0.2) and that the exclusions are not a fixture. It
  refused none here.
- The stronger checks come from elsewhere:
  - the build hash, splits and exclusion hash are checked when a run is opened, and between a
    run and its `continues` / `upstream_runs`;
  - each source document is checked by the report's independent audit (above).

### Compatibility with the #9 export

- `prod-export-v3` holds 917,654 examples of `prod-export-v2` and 485,446 of prod2; no record id
  is shared.
- The other v2 examples (905,597) have identical messages; rendering depends only on the record,
  its pools and the seed. Intended changes:
  - 12,057 `ret.relevant_span_highlight` JSON examples (records and offsets) now state
    `"typ": "relevantní"`, as the answer has (#7);
  - 390 evaluation records embedding the old highlight instruction are dropped.
- The prod2 examples of v3 equal those of `prod2-export`, less the 122 excluded in combination
  with #9 (110 conflicting sufficiency records and 12 evaluation records built on them).
- The presentation version is `5d5aafc8` (v2: `57f9d4ae`): the #7 fix, plus pools for tasks
  merged into main since (#107), which no exported task uses.

### Frozen combined export (#120)

`$G/prod-export-v3` is frozen as the input of the first production training runs (#120). Its
files are read-only; a later export goes to a new directory.

| | |
|---|---|
| examples | **1,403,100** (102 tasks); 1,411,064 records, of which 7,964 document-free query bundles are not rendered |
| not exported | contradicted facts 3,442; stale highlight instructions 390; conflicting sufficiency 110; response evaluation built on excluded records 175 |
| sha256 (`train.jsonl`, = manifest) | `6f091bf2b38a5d1bc0fae336cbd6ebde8d41c7b32c7cd89f0ac509e4957f0ed6` |
| presentation version | `5d5aafc8` |
| runs | the 11 #9 runs (with `prod-eval-r2`) and the 9 prod2 runs (manifest `runs`) |
| dataset / exclusions | v0.2 build `254228fd…`, train split; bench-0.2 exclusions `11ce6567…` |
| independent check (`freeze_check.json`) | 56,086 source documents of all examples, every role: **0 violations, 0 unknown**; no held-out composition (`comp.ocr_extract_normalize`, `comp.translate_extracted`), alternative-teacher or smoke run |
| tokens (Qwen3-0.6B, as training encodes) | see [Tokens](#tokens) |

### Tokens

Measured with the student tokenizer as `czech_train.data.encode` builds the examples
(`scripts/token_stats.py`; Qwen3-0.6B-Base `da87bfb6`, its chat template, `enable_thinking:
false`; responses cut at the template's `<|im_end|>` 151645 and ended with `data.end_token`
`<|endoftext|>` 151643; `max_length` 4096):

| export | examples | prompt | response | total | p50 / p95 / p99 / max total | over 4,096 |
|---|---:|---:|---:|---:|---|---:|
| prod2-export | 485,568 | 226,426,501 | 63,023,213 | 289,449,714 | 510 / 1,271 / 1,701 / 5,676 | 19 (16 topic segmentation, 2 article split, 1 events) |
| prod-export-v3 | 1,403,612 | 630,839,271 | 177,073,311 | 807,912,582 | 482 / 1,283 / 1,755 / 15,734 | 173 |

After the length filter: prod2 485,549 examples and 289,359,875 tokens; v3 1,403,439 examples
and 806,988,312 tokens.

| family | examples | prompt tokens | response tokens | total | share of tokens |
|---|---:|---:|---:|---:|---:|
| rw | 105,682 | 36,252,053 | 24,254,440 | 60,506,493 | 20.9 % |
| ext | 76,352 | 40,428,390 | 9,248,843 | 49,677,233 | 17.2 % |
| eval | 39,505 | 29,372,319 | 1,920,076 | 31,292,395 | 10.8 % |
| corr | 59,573 | 18,001,663 | 10,215,860 | 28,217,523 | 9.8 % |
| gen | 34,079 | 16,138,189 | 5,758,453 | 21,896,642 | 7.6 % |
| seg | 29,420 | 18,937,073 | 2,197,444 | 21,134,517 | 7.3 % |
| tr | 32,726 | 13,930,181 | 5,013,203 | 18,943,384 | 6.5 % |
| ret | 34,335 | 15,551,615 | 1,304,276 | 16,855,891 | 5.8 % |
| cls | 25,688 | 9,824,713 | 234,815 | 10,059,528 | 3.5 % |
| sum | 9,077 | 8,711,937 | 575,782 | 9,287,719 | 3.2 % |
| comp | 7,824 | 8,018,562 | 433,504 | 8,452,066 | 2.9 % |
| morph | 24,000 | 6,762,211 | 1,349,674 | 8,111,885 | 2.8 % |
| sem | 7,307 | 4,497,595 | 516,843 | 5,014,438 | 1.7 % |

Files: `$G/prod2-logs/tokens-prod2-export.json`, `tokens-prod-export-v3.json`.

### Teacher compute

| run | requests | prompt tokens | completion tokens | busy h (3 GPUs) | GPU-s / 1k requests |
|---|---:|---:|---:|---:|---:|
| prod2-teacher | 165,417 | 85,638,560 | 19,666,262 | 3.15 | 206 |
| prod2-teacher-b | 1,536 | 1,125,956 | 107,455 | 0.11 | 785 |
| prod2-teacher-c | 31,985 | 12,929,287 | 4,362,175 | 0.49 | 166 |
| prod2-derived | 46,518 | 22,739,096 | 3,168,427 | 1.04 | 242 |
| prod2-topics | 12,199 | 11,508,013 | 3,386,641 | 0.70 | 621 |
| **total** | **257,655** | **133,940,912** | **30,690,960** | **5.50 (16.5 GPU-h)** | |

- Busy hours are the report's per-run time with requests in flight.
- Runs that overlapped on the shared endpoint each count the shared time, so 16.5 GPU-h is an
  upper bound.
- 101 requests returned no usable answer (truncated or failed).
- The local, local-b, local-c and eval runs make no teacher call.

### Rejections

- 6,028 rejected records, 1.2 % of the records.
- Most come from teacher gates after three attempts (per task: the table below; reasons:
  `$G/prod2-report/report.md`, "Rejection reasons" and "Teacher usage").
- Leading reasons:
  - `rw.paraphrase` / `rw.simplify`: sentence count, length or overlap limits; numbers dropped
    or added;
  - `rw.register_transfer`: numbers changed;
  - `cls.text_type`: the quotation label used for paragraphs that are not mostly quotations;
  - `gen.question_for_answer`: the question copies the answer sentence, or does not ask for the
    answer's type;
  - `ext.custom_entities` / `ext.events` / `ext.quotations`: spans not copied verbatim,
    ambiguous occurrences, undecided quoted spans;
  - `rw.entity_replace` (teacher): the strict surname-stem check.
- Retries at temperature 0 often return the same answer, so the third attempt rarely helps
  (#66).

### Wanted and accepted per task

- A shortfall is a pool limit; the sampler reports it as "cells left short" and does not
  oversample.
- Derived tasks are also limited by their accepted upstream records.
- The `method` column is the generation method of the accepted records.

| run | task | method | wanted | accepted | rejected | skipped |
|---|---|---|---:|---:|---:|---:|
| prod2-local | corr.capitalization_restore | deterministic | 20,000 | 20,000 | 0 | 0 |
| prod2-local | corr.grammar_correct | deterministic | 15,000 | 15,000 | 0 | 0 |
| prod2-local | corr.numeric_normalize | deterministic | 10,000 | 8,040 | 0 | 0 |
| prod2-local | ext.temporal_expressions | deterministic | 12,000 | 8,640 | 0 | 0 |
| prod2-local | corr.abbreviation_expand | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-local | ext.lexical_match | deterministic | 12,000 | 12,000 | 0 | 0 |
| prod2-local | morph.word_extract | annotation | 8,000 | 8,000 | 0 | 0 |
| prod2-local | ext.metadata | deterministic | 3,000 | 204 | 0 | 0 |
| prod2-local | gen.format_convert | deterministic | 8,000 | 5,639 | 0 | 0 |
| prod2-local | gen.record_operations | deterministic | 8,000 | 6,093 | 0 | 0 |
| prod2-local | rw.anonymize | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-local | rw.apply_inline_edits | deterministic | 10,000 | 10,000 | 0 | 0 |
| prod2-local | rw.selective_edit | deterministic | 12,000 | 10,234 | 0 | 0 |
| prod2-local | rw.entity_replace | deterministic | 6,000 | 6,000 | 0 | 0 |
| prod2-local | seg.unit_align | deterministic | 12,000 | 12,000 | 0 | 0 |
| prod2-local | seg.continuation_select | deterministic | 12,000 | 12,000 | 0 | 0 |
| prod2-local | morph.text_restore | annotation | 8,000 | 8,000 | 0 | 0 |
| prod2-local | ext.language_spans | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-local | sum.faithfulness_check | hybrid | 10,000 | 9,077 | 0 | 0 |
| prod2-local | sem.version_diff | hybrid | 5,000 | 3,817 | 0 | 0 |
| prod2-local | tr.error_detect | hybrid | 8,000 | 8,000 | 0 | 0 |
| prod2-local-b | ext.lexical_match | annotation | 8,000 | 8,000 | 0 | 0 |
| prod2-local-b | gen.record_operations | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-local-b | rw.entity_replace | annotation | 5,000 | 134 | 0 | 0 |
| prod2-local-b | rw.register_transfer | deterministic | 6,000 | 6,000 | 0 | 0 |
| prod2-local-b | cls.genre_register | deterministic | 8,000 | 7,084 | 0 | 0 |
| prod2-local-b | morph.text_restore | annotation | 5,000 | 5,000 | 0 | 0 |
| prod2-local-c | corr.capitalization_restore | deterministic | 5,000 | 5,000 | 0 | 0 |
| prod2-local-c | corr.grammar_correct | deterministic | 5,000 | 1,533 | 0 | 0 |
| prod2-local-c | corr.abbreviation_expand | deterministic | 2,000 | 2,000 | 0 | 0 |
| prod2-local-c | ext.lexical_match | deterministic | 3,000 | 3,000 | 0 | 0 |
| prod2-local-c | morph.word_extract | annotation | 3,000 | 3,000 | 0 | 0 |
| prod2-local-c | seg.unit_align | deterministic | 4,000 | 3,359 | 0 | 0 |
| prod2-teacher | rw.paraphrase | teacher | 20,000 | 19,470 | 530 | 0 |
| prod2-teacher | rw.simplify | teacher | 12,000 | 11,895 | 105 | 0 |
| prod2-teacher | rw.register_transfer | teacher | 12,000 | 11,869 | 131 | 0 |
| prod2-teacher | rw.speech_perspective | teacher | 5,000 | 4,990 | 10 | 0 |
| prod2-teacher | cls.genre_register | teacher | 8,000 | 6,543 | 838 | 0 |
| prod2-teacher | cls.sentiment_stance | teacher | 6,000 | 5,570 | 430 | 0 |
| prod2-teacher | cls.text_type | teacher | 6,000 | 3,903 | 678 | 0 |
| prod2-teacher | ext.custom_entities | teacher | 12,000 | 9,884 | 422 | 374 |
| prod2-teacher | ext.events | teacher | 8,000 | 7,608 | 392 | 0 |
| prod2-teacher | ext.relations | teacher | 6,000 | 5,230 | 8 | 0 |
| prod2-teacher | ext.coreference | teacher | 5,000 | 2,752 | 213 | 0 |
| prod2-teacher | ext.quotations | teacher | 6,000 | 4,829 | 261 | 0 |
| prod2-teacher | ext.schema_records | teacher | 6,000 | 4,000 | 117 | 0 |
| prod2-teacher | gen.data_to_text | teacher | 2,500 | 2,461 | 39 | 0 |
| prod2-teacher | gen.question_for_answer | teacher | 12,000 | 8,396 | 414 | 0 |
| prod2-teacher | tr.constrained_translate | teacher | 8,000 | 7,992 | 8 | 0 |
| prod2-teacher | tr.translate | teacher | 15,000 | 4,246 | 9 | 0 |
| prod2-teacher | tr.align | deterministic | 12,000 | 4,079 | 0 | 0 |
| prod2-teacher | tr.crosslingual_summary | teacher | 6,000 | 4,172 | 74 | 0 |
| prod2-teacher | seg.topic_segment | teacher | 2,000 | 438 | 0 | 0 |
| prod2-teacher | seg.section_type | deterministic | 2,000 | 367 | 0 | 0 |
| prod2-teacher | seg.article_split | deterministic | 5,000 | 1,256 | 0 | 0 |
| prod2-teacher-b | rw.entity_replace | teacher | 4,000 | 352 | 347 | 94 |
| prod2-teacher-c | rw.paraphrase | teacher | 5,000 | 4,854 | 146 | 0 |
| prod2-teacher-c | rw.simplify | teacher | 6,000 | 5,942 | 58 | 0 |
| prod2-teacher-c | rw.register_transfer | teacher | 6,000 | 5,942 | 58 | 0 |
| prod2-teacher-c | cls.sentiment_stance | teacher | 3,000 | 2,588 | 222 | 0 |
| prod2-teacher-c | ext.events | teacher | 4,000 | 2,205 | 67 | 0 |
| prod2-teacher-c | tr.constrained_translate | teacher | 6,000 | 4,237 | 5 | 0 |
| prod2-derived | gen.data_to_text | teacher | 7,000 | 6,932 | 68 | 0 |
| prod2-derived | eval.claim_coverage | teacher | 7,000 | 6,854 | 0 | 0 |
| prod2-derived | eval.citation_check | teacher | 7,000 | 6,814 | 0 | 0 |
| prod2-derived | sem.shared_unique | teacher | 5,000 | 3,490 | 0 | 0 |
| prod2-derived | comp.retrieve_summarize | teacher | 8,000 | 7,824 | 176 | 0 |
| prod2-derived | ret.query_decompose | teacher | 8,000 | 7,842 | 158 | 0 |
| prod2-derived | ret.crosslingual_relevance | teacher | 6,000 | 6,000 | 0 | 0 |
| prod2-derived | ret.evidence_sufficiency | teacher | 5,000 | 4,993 | 7 | 0 |
| prod2-derived | ret.search_request | deterministic | 4,000 | 4,000 | 0 | 0 |
| prod2-topics | ret.query_generate | teacher | 8,000 | 7,964 | 37 | 0 |
| prod2-topics | ret.query_rewrite | deterministic | 6,000 | 6,000 | 0 | 0 |
| prod2-topics | ret.query_clarify | deterministic | 1,500 | 1,500 | 0 | 0 |
| prod2-topics | ret.query_classify | teacher | 4,000 | 4,000 | 0 | 0 |
| prod2-eval | eval.response_errors | deterministic | 10,000 | 10,000 | 0 | 0 |
| prod2-eval | eval.refine | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-eval | eval.instruction_compliance | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod2-local | 203,000 | 186,744 |
| prod2-local-b | 40,000 | 34,218 |
| prod2-local-c | 22,000 | 17,892 |
| prod2-teacher | 176,500 | 131,950 |
| prod2-teacher-b | 4,000 | 352 |
| prod2-teacher-c | 30,000 | 25,768 |
| prod2-derived | 57,000 | 54,749 |
| prod2-topics | 19,500 | 19,464 |
| prod2-eval | 26,000 | 26,000 |

**Main shortfalls:**
- `ext.metadata` 204 of 3k: few documents show their catalogue values in the text.
- `rw.entity_replace`:
  - UD route: 134 of 5k (few UD sentences have a person's full name and its surname);
  - teacher route: 352 of 4k (793 instances, and the strict surname check rejects many).
- `tr.translate` (pivot) 4,246 of 15k, and with it `tr.align` 4,079 and
  `tr.crosslingual_summary` 4,172: Wikipedia and butlcc passages of 4–15 sentences that #9 did
  not translate are scarce.
- `seg.topic_segment` 438, `seg.section_type` 367, `seg.article_split` 1,256: few pages with
  headings, typed blocks, or periodical fragments.
- Historical cells (`ext.coreference`, `ext.schema_records`, `gen.question_for_answer`,
  `ext.events`, `ext.temporal_expressions`, …) and `cls.text_type` (web, spoken).
- `corr.grammar_correct` top-up 1,533 of 5k: the pool was nearly used up.

## 1 % check and config changes

The teacher configs ran first at 1 % scale (`gen_chain.sh … 0.01`; 2,292 teacher records over
all teacher tasks); the local runs were inspected in full-size reports. Changes before the full
runs:

| finding | change |
|---|---|
| strong paraphrases drift in meaning | `degree` strong : light 1 : 2 |
| `direct_to_indirect` / `passive_to_active` chosen for inputs without direct speech or passive | dropped; `rw.speech_perspective` 5k |
| indirect-only quotations: reported thought taken as quotes | `quote_type` both or direct |
| coreference the weakest route | 5k |
| catalogue data-to-text pads short records | 2.5k, one sentence favoured |
| cross-lingual summaries: small factual slips | 6k |
| `rw.expand_notes`: the notes do not support the original's wording | dropped |
| psp known-document queries cannot name a document | `ret.query_generate` mixture Wikisource / semANT / Wikipedia |
| clarification questions leak passage information | `ret.query_clarify` 1.5k |
| verbalized claims carry contradictions | the export's `contradicted_facts` rule (#65) keeps them out of training |

## Findings for follow-ups (#66)

The full runs were not judged per record. These findings come from the 1 % check and from samples
of the final runs; they are not fixed here.

**Teacher output:**
- Foreign-script and Polish words. The Latin-script gate does not catch Polish.
- Rewrites sometimes omit a dateline or misstate a gloss (e.g. a simplification calling a
  "young formation" the oldest part).
- Metadata leaks into query clarifications and document-free queries.

**Gate false rejections:**
- occurrence counting in `rw.entity_replace`;
- Roman numerals and initials in the sentence counter;
- hyphenated OCR in the verbatim check;
- "Praha 10" counted as a number;
- duplicate quotes;
- nominative venue names;
- question overlap and question-type checks.

**Deterministic routes:**
- templated filler with implausible values, sometimes inserted inside direct speech;
- multiplicative number corruption giving impossible years;
- off-topic injected sentences (`sum.faithfulness_check`, `sem.version_diff`,
  `ext.language_spans`);
- nonsense inline and selective edits (empty tags, sub-word patterns);
- `ext.metadata`'s date holding only a year;
- unbounded omissions in `tr.error_detect`.

**Clean in the samples:** record operations, search requests, alignment, article splitting,
section types, topic segmentation, lexical matching, format conversion, text restoration, word
extraction, grammar correction, abbreviation expansion, capitalization restoration.

**Concentration** (as in #9): the presenter draws the style first, so tasks with few compatible
cores concentrate on one (top core 50–65 % for several local tasks; report section
"Presentation").

## Reproduction

```bash
export CZECH_CORPUS_DATA=/path/to/czech_llm_data; G=$CZECH_CORPUS_DATA/generation
# teacher endpoint (one, data parallel)
GPUS=1,3,6 DP=3 PORT=8016 MODEL=RedHatAI/gemma-4-31B-it-FP8-block MAX_LEN=16384 GPU_UTIL=0.92 \
    MAX_SEQS=256 REVISION=5f5219032b1eff7a928d54a3f89c363ec6d3f57e VLLM=../vllm-venv/bin/vllm \
    scripts/serve_vllm.sh --reasoning-parser gemma4 --limit-mm-per-prompt '{"image": 0, "video": 0}'
# runs; the #9 runs must exist (continues, upstream_runs). Teacher runs can run concurrently.
scripts/gen_chain.sh configs/generation/prod2_local.yaml      $G/prod2-local      "" 1
scripts/gen_chain.sh configs/generation/prod2_local_b.yaml    $G/prod2-local-b    "" 1
scripts/gen_chain.sh configs/generation/prod2_teacher.yaml    $G/prod2-teacher    "" 2
scripts/gen_chain.sh configs/generation/prod2_teacher_b.yaml  $G/prod2-teacher-b  "" 1
scripts/gen_chain.sh configs/generation/prod2_derived.yaml    $G/prod2-derived    "" 3
scripts/gen_chain.sh configs/generation/prod2_topics.yaml     $G/prod2-topics     "" 2
scripts/gen_chain.sh configs/generation/prod2_local_c.yaml    $G/prod2-local-c    "" 1   # after prod2-local
scripts/gen_chain.sh configs/generation/prod2_teacher_c.yaml  $G/prod2-teacher-c  "" 2   # after prod2-teacher
scripts/gen_chain.sh configs/generation/prod2_eval.yaml       $G/prod2-eval       "" 1   # after local, teacher, derived
# export, report, combined export, tokens
P2="$G/prod2-local $G/prod2-local-b $G/prod2-local-c $G/prod2-teacher $G/prod2-teacher-b $G/prod2-teacher-c \
    $G/prod2-derived $G/prod2-topics $G/prod2-eval"
R="$G/pilot-local $G/pilot-local-2 $G/pilot-teacher $G/pilot-teacher-2 $G/prod-local $G/prod-teacher \
   $G/prod-teacher-ext $G/prod-rag $G/prod-rag-focus $G/prod-search $G/prod-eval-r2"
uv run czech-gen export --runs $P2 --out $G/prod2-export
uv run czech-gen report $P2 --export $G/prod2-export --out $G/prod2-report --gpus gemma-31b-fp8=3
uv run czech-gen export --runs $R $P2 --out $G/prod-export-v3
python scripts/token_stats.py $G/prod-export-v3 --config configs/training/qwen3-0.6b-pilot.yaml \
    --out $G/prod2-logs/tokens-prod-export-v3.json      # needs transformers (train extra)
```

**Code version.** The records name the checkout's HEAD: 13f8943 for the earlier steps, whose
working tree already held the uncommitted #65 and #108 changes; c07345f for the later steps. The
code is that of 230b954 (#65, PR #117) and c07345f (#108). Later code with other generator
versions or spec defaults computes other fingerprints. To add more, use new directories that
continue these runs.
