# Production dataset (#9)

The production dataset extends the pilot (#8, docs/pilot.md) to the planned scale with the #7
pipeline. It also adds the task families merged since then: OCR (#34), structure and
documents (#35), the extended teacher tasks and claims (#36), retrieval and search (#28), and
the evaluation tasks.

**Status (2026-12-23):** generated, validated and exported, together with the pilot's primary
runs:
- **905,235 exported training examples** from 879,236 canonical records and 25,999
  exact projections;
- 56 tasks;
- the independent exclusion check is complete in all 12 runs, with no violation;
- the 599 alternative-teacher targets of the pilot stay apart (comparison only).

The run directories, the export and the report hold source text, some of it restricted. They
stay in `$CZECH_CORPUS_DATA/generation/` and are not committed.

## What was decided before generation

The #9 plan, after the pilot:
- **Pilot reuse.** The pilot's primary runs (`pilot-local`, `pilot-local-2`, `pilot-teacher`,
  `pilot-teacher-2`) are part of the dataset as they are. They keep their bf16 (round 1) and
  FP8 (round 2) provenance. The production configs continue them, so no span is used twice
  for a task.
- **One teacher.** All new teacher records come from Gemma 4 31B FP8 with the #6/#32 serving
  settings (GPU_UTIL 0.92, MAX_SEQS 256).
  - Qwen3.8-27B for modernization and Gemma 4 26B-A4B for cs-en/de translation were options
    after the pilot. Neither was used.
  - Modernization is small (pool-limited), and the 1 % check below found its errors mainly in
    the "full" degree, which is now down-weighted.
  - A second teacher would mean a second serving setup and a second provenance for a few
    thousand records.
- **Morphology:** both gold (UD) and silver (teacher) annotations, as in the pilot.
- **No new semantic filters or per-record judges.** Diagnostics stay descriptive. Quality was
  checked by reading samples (the 1 % check and the final report).
- **Wikipedia footers** are cut with a source-aware span rule (below), without rebuilding the
  frozen dataset v0.2.
- **Retrieval:** the OCR share of query generation is lowered from about a quarter to 15 %.
- **Synthetic OCR:** the clean-text pool is widened from Wikisource transcriptions before 1945 to all
  of them (below). Real-OCR correction stays with #34/#39.

## New pipeline features

- **Source rules** (`source_rules: [wikipedia_body]` in a config, `czech_gen/pool.py`).
  - Each Wikipedia document is cut before its first footer heading on a line of its own:
    "Odkazy", "Reference", "Externí odkazy" or "Související články".
  - The document keeps its id and the `text_sha1` of the full text, so the exclusion check and
    provenance are unchanged. It carries `source_rules`, and spans index the cut text.
  - "Poznámky", "Galerie" and "Bibliografie" are left alone because they also occur
    mid-article.
  - On dataset v0.2 train, the rule cuts 9,216 Wikipedia documents and removes 2.96 M characters
    (7 % of Wikipedia text).
  - The rule list is part of the run fingerprint and of the pool provenance.
- **Several passages per document** (`passages_per_document: k` in a task spec,
  `czech_gen/sample.py`).
  - Production needs more instances than there are documents in some cells. A task can then
    take up to k disjoint main spans from one document, in k seeded passes over the pool.
  - Pass 0 is the old sampler, so existing runs are unchanged, and a larger n still only adds
    instances.
  - The per-component cap becomes `max_per_component × passages_per_document`.
  - A continuation run avoids the continued runs' spans rather than their documents.
- **Batches of a run** (`czech-gen sample --n-scale f`): samples a fraction f of every task's n
  into the same run directory. A later full sample extends it, because n is not fingerprinted.
- **Synthetic OCR from any transcription** (`synthetic_from: transcription` on
  `corr.ocr_correct` and `corr.ocr_flag`): synthetic noise on every clean Wikisource
  transcription, not only those before 1945 (1945–1989 added). The catalogue still restricts the task to periods
  before 1990.
- **`from_runs` with environment variables** (`$CZECH_CORPUS_DATA/generation/prod-local`) for
  the evaluation tasks, which perturb accepted records of other runs.
- **Data-parallel serving** (`DP=4 scripts/serve_vllm.sh`): one endpoint over four GPUs, shared
  by every production teacher run.
- **`scripts/gen_chain.sh CONFIG RUN_DIR [N_SCALE] [ROUNDS]`**: sample → generate →
  teacher-run, repeated so that derived tasks (`from_task`) are sampled once their upstream
  records exist, then generate and `validate --complete`. It stops at the first failed step
  and reports success (CHAIN DONE) only if every sampled instance has a terminal record
  (accepted, rejected or skipped). A normally terminated teacher loop with open jobs is
  therefore a failure (review of #106), while cells left short by an exhausted pool are not.
- **Teacher answers with invalid Unicode escapes are rejected.** In production, one answer
  had `\uD8b4\uD834` inside a JSON string. It decoded to lone surrogates, which cannot be
  stored, and crashed `teacher-run`. `answers.parse_json` now rejects such an answer, so the
  job is retried or rejected.

## Configuration

All runs use dataset v0.2 train with the bench-0.2 exclusions (`mode: production`), seed 9 and
the `wikipedia_body` rule. Configs are in `configs/generation/`. Run directories are under
`$CZECH_CORPUS_DATA/generation/`.

| config | run | content | continues |
|---|---|---|---|
| `prod_local.yaml` | prod-local | 23 local tasks: correction, OCR (synthetic), segmentation, structure, documents, infill, period, UD gold morphology | pilot-local, pilot-local-2 |
| `prod_teacher.yaml` | prod-teacher | the pilot's teacher tasks: NER, abstractive summaries, modernization, translation, silver morphology | pilot-teacher, pilot-teacher-2 |
| `prod_teacher_ext.yaml` | prod-teacher-ext | #36 teacher tasks: keyphrases, keywords, extractive and structured summaries, titles, topic and custom categories, shortening, atomic claims and their verification, NLI and statements | – |
| `prod_rag.yaml` | prod-rag | query bundles and the retrieval chain: relevance, rerank, highlight, rewrite, decompose, clarify, classify, grounded answer, multi-passage QA, evidence sufficiency | pilot-teacher, pilot-teacher-2 |
| `prod_rag_focus.yaml` | prod-rag-focus | longer bundles for focused summaries and query titles | as above + prod-rag |
| `prod_search.yaml` | prod-search | search bundles and search requests | as above + prod-rag-focus |
| `prod_eval.yaml` | prod-eval | evaluation tasks: response errors, refinement, instruction compliance, as perturbations of accepted production records | – |

**Mixture choices:**
- **Caps.** `max_per_component` is 3 on tasks with historical cells, so that the pages of one
  transcribed work can serve as distinct passages, and 4 on the OCR tasks. Elsewhere it is 1.
- **Passes.** `passages_per_document` is 8 on the cheap local tasks with large wanted counts,
  6 on UD morphology, 2–3 elsewhere.
- **Translation:** cs-en 3 : cs-de 1. cs-sk was dropped after the 1 % check.
- **Summaries:** born-digital 3 : transcription 2 : OCR 1. Titles use 4 : 2 : 1.
- **Query bundles:** OCR 3 : transcription 6 : born-digital 11, i.e. 15 % OCR.
- **Modernization:** light 2 : full 1.

## The 1 % representative check

Before the full runs, a 1 % sample of every teacher config was run (`--n-scale 0.01`;
`prod-check-teacher`, `prod-check-rag`, report in `prod-check-report`).
- Mechanical acceptance was high everywhere, except orthography normalization: 17 of 31.
- Three independent reviewers (subagents) read the inspection sample. Their findings were
  verified against the whole check run before acting on them.

| finding | decision |
|---|---|
| query expansion mostly wrong (expansions unrelated or redundant) | `ret.query_expansion` dropped |
| orthography normalization: the gate passes wrong edits, 17/31 accepted | `hist.orthography_normalize` dropped |
| cs-sk translation wrong (Czech left in, invented words) | cs-sk dropped |
| modernization "full" changes meaning | light 2 : full 1 |
| atomic claims 2 of 5 wrong; multi-passage QA 2 of 6 wrong | claims 10k, multi-passage QA 4k |
| clarification questions leak passage information | clarify 5k |
| extractive selections weak | extractive 5k |
| structured summaries: timelines drop undatable events | modes evened (timeline : arguments : thesis 1 : 1 : 1) |
| titles invent names on OCR text | OCR share of titles lowered |
| evidence sufficiency collapsed? relevance one-sided? | checked on the whole run: 77 / 23 % answer / search-more; relevance 1,328 / 380 / 18 not / relevant / partially, as in the pilot. No change |
| rw.shorten identical copies, extractive k ≥ n | deliberate controls (6 % and 5 %). No change |

Bugs in validators and templates were posted to the follow-up issues instead of being fixed
here:
- #66: OCR hyphenation in quote and mention matching; the morphological feature parser with
  nested token ids; identical retries;
- #65: the `cls.topic` multi-label template asks for a string but the answer is a list.

## Results

### Size

`czech-gen report` over the eleven primary runs (`$G/prod-report`):

| | count |
|---|---:|
| records | 891,853: 879,236 accepted, 9,382 rejected, 3,235 skipped |
| canonical accepted records (all distinct instances) | 879,236 |
| · pilot (4 runs) / production (7 runs) | 90,680 / 788,556 |
| · teacher | 381,983: 364,219 Gemma 4 31B FP8, 17,044 bf16 (pilot round 1), 720 controls without a request (shortening within the limit, extractive k = all sentences) |
| · deterministic | 360,934 |
| · annotation (UD gold) | 68,963 |
| · projection of another record (rerank, statements, evidence sufficiency, …) | 67,356 |
| exact projections added at export (morph all → selected, NER all → subset) | 25,999 |
| **rendered training examples** (one presentation per record) | **905,235** |
| alternative teacher targets (pilot comparison only) | 599 |
| distinct main documents / main spans | 54,123 / 466,716 |
| export sha256 | `6388943e13d94a82…` |

### Wanted and accepted per run

"Wanted" is the config's n; the pilot's records come on top.
- A shortfall is a pool limit. The sampler reports it as "cells left short" and does not
  oversample.
- Derived tasks are also limited by their accepted upstream records.

| run | task | method | wanted | accepted | rejected | skipped |
|---|---|---|---:|---:|---:|---:|
| prod-local | cls.period_estimate | deterministic | 15,000 | 10,689 | 0 | 0 |
| prod-local | corr.artifact_cleanup | deterministic | 10,000 | 8,206 | 0 | 0 |
| prod-local | corr.diacritics_restore | deterministic | 40,000 | 32,145 | 15 | 0 |
| prod-local | corr.duplicate_remove | deterministic | 6,000 | 6,000 | 0 | 0 |
| prod-local | corr.ocr_consolidate | deterministic | 4,000 | 4,000 | 0 | 0 |
| prod-local | corr.ocr_correct | deterministic | 30,000 | 12,785 | 129 | 0 |
| prod-local | corr.ocr_flag | deterministic | 15,000 | 14,073 | 136 | 0 |
| prod-local | corr.ocr_select | deterministic | 3,000 | 3,000 | 0 | 0 |
| prod-local | corr.punctuation_restore | deterministic | 35,000 | 22,365 | 277 | 0 |
| prod-local | corr.spelling_correct | deterministic | 40,000 | 32,203 | 0 | 0 |
| prod-local | corr.whitespace_hyphenation | deterministic | 30,000 | 22,499 | 1 | 0 |
| prod-local | ext.text_diff | deterministic | 10,000 | 7,483 | 0 | 0 |
| prod-local | gen.infill | deterministic | 30,000 | 23,159 | 0 | 0 |
| prod-local | morph.feature_identify | annotation | 20,000 | 20,000 | 0 | 0 |
| prod-local | morph.lemmatize | annotation | 25,000 | 19,300 | 0 | 0 |
| prod-local | morph.pos_tag | annotation | 20,000 | 19,663 | 0 | 0 |
| prod-local | rw.selective_edit | deterministic | 10,000 | 8,251 | 10 | 0 |
| prod-local | seg.discontinuity | deterministic | 8,000 | 7,235 | 0 | 0 |
| prod-local | seg.insertion_point | deterministic | 20,000 | 14,172 | 0 | 0 |
| prod-local | seg.intruder | deterministic | 20,000 | 20,000 | 0 | 0 |
| prod-local | seg.reorder | deterministic | 30,000 | 30,000 | 0 | 0 |
| prod-local | seg.split | deterministic | 20,000 | 10,021 | 0 | 0 |
| prod-local | seg.structure_restore | deterministic | 4,000 | 1,327 | 0 | 0 |
| prod-teacher | ext.ner | teacher | 40,000 | 35,398 | 1,149 | 0 |
| prod-teacher | hist.modernize | teacher | 6,000 | 5,339 | 1 | 0 |
| prod-teacher | morph.feature_identify | teacher | 8,000 | 7,400 | 394 | 206 |
| prod-teacher | morph.lemmatize | teacher | 10,000 | 9,948 | 51 | 0 |
| prod-teacher | morph.pos_tag | teacher | 8,000 | 8,000 | 0 | 0 |
| prod-teacher | sum.abstractive | teacher | 30,000 | 23,108 | 896 | 0 |
| prod-teacher | tr.translate | teacher | 30,000 | 30,000 | 0 | 0 |
| prod-teacher-ext | cls.custom_categories | teacher | 8,000 | 5,404 | 0 | 0 |
| prod-teacher-ext | cls.topic | teacher | 15,000 | 15,000 | 0 | 0 |
| prod-teacher-ext | ext.atomic_claims | teacher | 10,000 | 7,429 | 32 | 0 |
| prod-teacher-ext | ext.keyphrases | teacher | 15,000 | 13,189 | 75 | 0 |
| prod-teacher-ext | ext.statements | teacher | 3,000 | 2,388 | 0 | 0 |
| prod-teacher-ext | rw.shorten | teacher | 15,000 | 12,709 | 508 | 0 |
| prod-teacher-ext | sem.claim_verify | teacher | 10,000 | 7,318 | 92 | 0 |
| prod-teacher-ext | sem.nli | teacher | 10,000 | 7,189 | 0 | 0 |
| prod-teacher-ext | sum.extractive | teacher | 5,000 | 4,763 | 15 | 0 |
| prod-teacher-ext | sum.keywords_generate | teacher | 15,000 | 13,984 | 9 | 0 |
| prod-teacher-ext | sum.structured | teacher | 8,000 | 3,299 | 57 | 0 |
| prod-teacher-ext | sum.title | teacher | 15,000 | 13,542 | 24 | 0 |
| prod-rag | ret.evidence_sufficiency | deterministic | 10,000 | 10,000 | 0 | 0 |
| prod-rag | ret.grounded_answer | teacher | 15,000 | 14,610 | 390 | 0 |
| prod-rag | ret.query_clarify | deterministic | 5,000 | 5,000 | 0 | 0 |
| prod-rag | ret.query_classify | teacher | 10,000 | 10,000 | 0 | 0 |
| prod-rag | ret.query_decompose | deterministic | 8,000 | 8,000 | 0 | 0 |
| prod-rag | ret.query_generate | teacher | 40,000 | 29,404 | 1,861 | 0 |
| prod-rag | ret.query_rewrite | deterministic | 15,000 | 15,000 | 0 | 0 |
| prod-rag | ret.relevance_classify | teacher | 40,000 | 20,888 | 0 | 0 |
| prod-rag | ret.relevant_span_highlight | teacher | 25,000 | 18,322 | 8 | 0 |
| prod-rag | ret.rerank | deterministic | 25,000 | 20,888 | 0 | 0 |
| prod-rag | sem.multi_passage_qa | teacher | 4,000 | 3,906 | 94 | 0 |
| prod-rag-focus | ret.query_generate | teacher | 12,000 | 7,646 | 1,190 | 0 |
| prod-rag-focus | ret.query_title | teacher | 8,000 | 3,151 | 18 | 0 |
| prod-rag-focus | sum.focused | teacher | 10,000 | 3,140 | 544 | 2,935 |
| prod-search | ret.query_generate | teacher | 10,000 | 5,150 | 562 | 0 |
| prod-search | ret.search_request | deterministic | 10,000 | 4,468 | 0 | 0 |
| prod-eval | eval.instruction_compliance | deterministic | 10,000 | 10,000 | 0 | 0 |
| prod-eval | eval.refine | deterministic | 10,000 | 10,000 | 0 | 0 |
| prod-eval | eval.response_errors | deterministic | 15,000 | 15,000 | 0 | 0 |

**Main shortfalls** (the samplers' "cells left short" warnings; nothing was oversampled):

The historical pool (Wikisource, semANT and psp transcriptions) is the binding limit almost
everywhere, even with 3 documents per component and up to 8 passages per document.
- **Correction.**
  - historical cells: diacritics 7.8k, whitespace 7.5k, artifact cleanup 1.8k;
  - the UD cell of spelling: 7.8k;
  - punctuation: 12.4k overall;
  - the transcription cell of synthetic OCR correction: 17.1k short, giving 12.8k of 30k.
- **Segmentation and documents.**
  - `seg.split`: 10k short overall;
  - historical insertion points: 5.8k;
  - Wikisource structure restoration: 2.7k, giving 1.3k of 4k;
  - historical text diff: 2.5k.
- **Teacher-ext.** Historical cells of every task:
  - keyphrases: 1.7k;
  - shortening: 1.8k;
  - atomic claims: 2.5k;
  - custom categories: 2.6k;
  - structured summaries: 3.5k historical and 1.2k contemporary, giving 3.3k of 8k;
  - transcription cells of keywords (1.0k) and titles (1.4k).
- **Derived tasks** are bounded by their accepted upstream records:
  - claim verification 7.3k and NLI 7.2k, from 7.4k atomic claims;
  - statements: 2.4k;
  - relevance: 20.9k of 40k, with rerank projected from it;
  - highlight: 18.3k of 25k.
- **Query bundles:** 29.4k of 40k, with the transcription cell 8.7k short. The focused bundles
  are 7.6k of 12k accepted and the search bundles 5.2k of 10k (5.7k sampled), both short in the contemporary cell. The
  earlier retrieval runs' spans are excluded by continuation. 4.5k search requests were
  derivable.
- **sum.focused** has 3,140 accepted. 2,935 instances were skipped by design: with an exact
  `n_points`, the teacher says when the text has fewer relevant points than asked. A further
  544 were rejected.

### Acceptance

Mechanical acceptance by task (accepted / all records, primary runs):

| task | method | route | accepted | rejected | skipped | acceptance |
|---|---|---|---:|---:|---:|---:|
| cls.custom_categories | teacher | default | 5,404 | 0 | 0 | 100.0 % |
| cls.period_estimate | deterministic | default | 14,019 | 0 | 0 | 100.0 % |
| cls.topic | teacher | default | 15,000 | 0 | 0 | 100.0 % |
| corr.artifact_cleanup | deterministic | default | 8,206 | 0 | 0 | 100.0 % |
| corr.diacritics_restore | deterministic | default | 36,142 | 18 | 0 | 100.0 % |
| corr.duplicate_remove | deterministic | default | 6,000 | 0 | 0 | 100.0 % |
| corr.ocr_consolidate | deterministic | default | 4,000 | 0 | 0 | 100.0 % |
| corr.ocr_correct | deterministic | default | 14,538 | 141 | 0 | 99.0 % |
| corr.ocr_flag | deterministic | default | 15,726 | 152 | 0 | 99.0 % |
| corr.ocr_select | deterministic | default | 3,000 | 0 | 0 | 100.0 % |
| corr.punctuation_restore | deterministic | default | 25,823 | 319 | 0 | 98.8 % |
| corr.spelling_correct | deterministic | default | 36,205 | 0 | 0 | 100.0 % |
| corr.whitespace_hyphenation | deterministic | default | 25,499 | 1 | 0 | 100.0 % |
| eval.instruction_compliance | deterministic | default | 10,000 | 0 | 0 | 100.0 % |
| eval.refine | deterministic | default | 10,000 | 0 | 0 | 100.0 % |
| eval.response_errors | deterministic | default | 15,000 | 0 | 0 | 100.0 % |
| ext.atomic_claims | teacher | default | 7,429 | 32 | 0 | 99.6 % |
| ext.keyphrases | teacher | default | 13,189 | 75 | 0 | 99.4 % |
| ext.ner | teacher | default | 41,706 | 1,341 | 0 | 96.9 % |
| ext.statements | teacher | default | 2,388 | 0 | 0 | 100.0 % |
| ext.text_diff | deterministic | default | 7,483 | 0 | 0 | 100.0 % |
| gen.infill | deterministic | default | 26,470 | 0 | 0 | 100.0 % |
| hist.modernize | teacher | default | 7,799 | 1 | 0 | 100.0 % |
| morph.feature_identify | annotation | default | 23,000 | 0 | 0 | 100.0 % |
| morph.feature_identify | teacher | teacher | 10,115 | 585 | 300 | 92.0 % |
| morph.lemmatize | annotation | default | 23,300 | 0 | 0 | 100.0 % |
| morph.lemmatize | teacher | teacher | 13,427 | 73 | 0 | 99.5 % |
| morph.pos_tag | annotation | default | 22,663 | 0 | 0 | 100.0 % |
| morph.pos_tag | teacher | teacher | 11,000 | 0 | 0 | 100.0 % |
| ret.evidence_sufficiency | deterministic | default | 10,000 | 0 | 0 | 100.0 % |
| ret.grounded_answer | teacher | default | 14,610 | 390 | 0 | 97.4 % |
| ret.query_clarify | deterministic | default | 5,000 | 0 | 0 | 100.0 % |
| ret.query_classify | teacher | default | 10,000 | 0 | 0 | 100.0 % |
| ret.query_decompose | deterministic | default | 8,000 | 0 | 0 | 100.0 % |
| ret.query_generate | teacher | default | 47,484 | 3,829 | 0 | 92.5 % |
| ret.query_rewrite | deterministic | default | 15,000 | 0 | 0 | 100.0 % |
| ret.query_title | teacher | default | 3,151 | 18 | 0 | 99.4 % |
| ret.relevance_classify | teacher | default | 26,151 | 0 | 0 | 100.0 % |
| ret.relevant_span_highlight | teacher | default | 22,319 | 11 | 0 | 100.0 % |
| ret.rerank | deterministic | default | 24,888 | 0 | 0 | 100.0 % |
| ret.search_request | deterministic | default | 4,468 | 0 | 0 | 100.0 % |
| rw.selective_edit | deterministic | default | 8,251 | 10 | 0 | 99.9 % |
| rw.shorten | teacher | default | 12,709 | 508 | 0 | 96.2 % |
| seg.discontinuity | deterministic | default | 7,235 | 0 | 0 | 100.0 % |
| seg.insertion_point | deterministic | default | 16,672 | 0 | 0 | 100.0 % |
| seg.intruder | deterministic | default | 22,500 | 0 | 0 | 100.0 % |
| seg.reorder | deterministic | default | 33,817 | 0 | 0 | 100.0 % |
| seg.split | deterministic | default | 13,021 | 0 | 0 | 100.0 % |
| seg.structure_restore | deterministic | default | 1,327 | 0 | 0 | 100.0 % |
| sem.claim_verify | teacher | default | 7,318 | 92 | 0 | 98.8 % |
| sem.multi_passage_qa | teacher | default | 3,906 | 94 | 0 | 97.7 % |
| sem.nli | teacher | default | 7,189 | 0 | 0 | 100.0 % |
| sum.abstractive | teacher | default | 26,961 | 1,043 | 0 | 96.3 % |
| sum.extractive | teacher | default | 4,763 | 15 | 0 | 99.7 % |
| sum.focused | teacher | default | 3,140 | 544 | 2,935 | 47.4 % |
| sum.keywords_generate | teacher | default | 13,984 | 9 | 0 | 99.9 % |
| sum.structured | teacher | default | 3,299 | 57 | 0 | 98.3 % |
| sum.title | teacher | default | 13,542 | 24 | 0 | 99.8 % |
| tr.translate | teacher | default | 34,000 | 0 | 0 | 100.0 % |

As in the pilot, this is structure and checks, not semantic correctness. The pilot's
inspection estimate stands: about one in six accepted teacher answers in retrieval and
summarization is wrong. The 1 % check found similar error types (see above). No per-record
judge was added.

### Teacher cost

Production teacher runs shared one data-parallel endpoint on four RTX PRO 6000 Blackwell (96 GB) GPUs
(GPUs 1, 3, 5, 6; FP8 Gemma 4 31B, MAX_LEN 16384).

| phase | GPUs | wall time | GPU-hours | teacher requests | GPU-s / 1,000 requests |
|---|---:|---:|---:|---:|---:|
| prod-teacher, -ext, -rag, -rag-focus concurrently (2026-12-22 14:58–22:55 UTC) | 4 | 7.95 h | 31.8 | 433,272 | 264 |
| prod-search (3 rounds; sampling between rounds included) | 4 | 0.62 h | 2.5 | 7,086 | 1,264 |
| prod-teacher-ext resumed after the Unicode fix (3 rounds) | 3 | 0.34 h | 1.0 | 15,086 | 242 |
| **production total** | | | **35.3** | **455,444** | **279** |

- **Per record.** 340,904 accepted production teacher records cost 0.37 GPU-s each. The pilot's
  round 2 cost 0.24 on one GPU. The difference comes from the new tasks' longer inputs
  (claims, structured and focused summaries, multi-passage QA) and the idle gaps while the
  derived rounds were sampled.
- **Ten idle hours.** prod-search was started late, and the GPUs sat idle overnight; they are
  not counted above.

- **Throughput.** The server was KV-cache-bound: about 85 running and 265 waiting requests per
  engine, giving 10–15 requests/s in aggregate.
- **Request mix.** Relevance classification is the largest consumer: about 141k short
  requests, at about 15 requests/s alone.
- **Per-run numbers.** The report's busy hours and GPU-s per 1,000 requests overlap, because
  the runs shared the server. They are not additive. Read the table above instead.

### Completion

Every sampled instance of every run has a terminal record (accepted, rejected or skipped). This
is checked by `czech_gen.run.unfinished`, the check behind `validate --complete`:

| run | instances | records | unfinished |
|---|---:|---:|---:|
| pilot-local | 22,815 | 22,815 | 0 |
| pilot-local-2 | 23,579 | 23,579 | 0 |
| pilot-teacher | 18,913 | 18,913 | 0 |
| pilot-teacher-2 | 26,311 | 26,311 | 0 |
| prod-local | 349,144 | 349,144 | 0 |
| prod-teacher | 121,890 | 121,890 | 0 |
| prod-teacher-ext | 107,026 | 107,026 | 0 |
| prod-rag | 158,371 | 158,371 | 0 |
| prod-rag-focus | 18,624 | 18,624 | 0 |
| prod-search | 10,180 | 10,180 | 0 |
| prod-eval | 35,000 | 35,000 | 0 |
| pilot-teacher-alt (comparison) | 599 | 599 | 0 |

No instance is intentionally left unfinished.
- The shortfalls above are cells the sampler could not fill. They have no instances.
- `prod-teacher-ext` was incomplete (15,224 instances: 7,402 claim verification, 7,181 NLI, 549 shortening, 52 structured summaries, 40 atomic claims) until it was resumed after the Unicode
  fix. That would now fail its chain.

### Reuse and exclusions

- **Exclusions.** The independent check (`czech_gen/exclusions.py`, fail-closed) is complete in
  every run: 12 primary and comparison runs, no violation, no unknown document.
- **Reuse.**
  - 54,123 distinct main documents carry 466,716 distinct main spans.
  - Most documents serve several tasks: the median document serves 10.
  - No main span repeats across the routes of a task.
  - 198 main spans repeat within a task, all in relevant-span highlighting. As in the pilot,
    its passages come from the query records, hard negatives included.
- **Licences.** The licence per task (most restrictive source) is in `report.md`. Over all
  accepted records:
  - allowed 400,657 (46 %);
  - restricted 246,651 (28 %);
  - noncommercial 189,823 (22 %);
  - unknown 42,105 (5 %).

  Restricted sources are about 40 % of NER, spelling and the eval tasks. The eval tasks
  inherit their upstream records' sources.

### Presentation

The export renders one presentation per record (#24). The report's presentation table counts
cores, wrappers and format clauses per task.
- Mixed formal and informal register (heuristic) is in 18.9 % of prompts.
- Single-core tasks such as `cls.custom_categories` and `cls.topic` use their 2–3 cores.

Both are #65, which re-renders existing records without new inference. Running #65 before the
final training export is preferred but not required: the canonical records do not change.

## Manual inspection

`prod-report/inspect.md` and `inspect.jsonl` hold the stratified sample of the report
(docs/pilot.md, Manual inspection) over all primary runs: accepted, historical,
OCR / transcription / born-digital, retried, rejected and skipped records per task × route ×
teacher. `compare.md` holds the pilot's alternative-teacher pairs.

## Reproduction

```bash
export CZECH_CORPUS_DATA=/path/to/czech_llm_data; G=$CZECH_CORPUS_DATA/generation
# teacher endpoint (one, data parallel)
GPUS=1,3,5,6 DP=4 PORT=8016 MODEL=RedHatAI/gemma-4-31B-it-FP8-block MAX_LEN=16384 GPU_UTIL=0.92 \
    MAX_SEQS=256 REVISION=5f5219032b1eff7a928d54a3f89c363ec6d3f57e VLLM=../vllm-venv/bin/vllm \
    scripts/serve_vllm.sh --reasoning-parser gemma4 --limit-mm-per-prompt '{"image": 0, "video": 0}'
# runs (rounds = depth of the from_task chain + 1); prod-teacher, -ext, -rag and -rag-focus can run concurrently
scripts/gen_chain.sh configs/generation/prod_local.yaml        $G/prod-local        "" 1
scripts/gen_chain.sh configs/generation/prod_teacher.yaml      $G/prod-teacher      "" 1
scripts/gen_chain.sh configs/generation/prod_teacher_ext.yaml  $G/prod-teacher-ext  "" 3
scripts/gen_chain.sh configs/generation/prod_rag.yaml          $G/prod-rag          "" 4
scripts/gen_chain.sh configs/generation/prod_rag_focus.yaml    $G/prod-rag-focus    "" 3   # after prod-rag sampled
scripts/gen_chain.sh configs/generation/prod_search.yaml       $G/prod-search       "" 3   # after prod-rag-focus sampled
scripts/gen_chain.sh configs/generation/prod_eval.yaml         $G/prod-eval         "" 1   # after all the above
# export and report
R="$G/pilot-local $G/pilot-local-2 $G/pilot-teacher $G/pilot-teacher-2 $G/prod-local $G/prod-teacher \
   $G/prod-teacher-ext $G/prod-rag $G/prod-rag-focus $G/prod-search $G/prod-eval"
uv run czech-gen export --runs $R --out $G/prod-export
uv run czech-gen report $R --comparison $G/pilot-teacher-alt --export $G/prod-export --out $G/prod-report \
    --gpus gemma-31b=1 gemma-31b-fp8=4 qwen38-27b=1 gemma-26b=1
```

**Code version.** The runs were generated with commit ea28d8f of this branch. After main (the
task PRs up to #104) was merged in, every production config's fingerprint differs from its
run's:
- catalogue entries and spec defaults changed;
- sampler and generator versions were bumped, e.g. `rw.selective_edit` for #89.

The records and their provenance are unaffected. The run directories, however, can only be
resumed with ea28d8f: the store refuses another fingerprint. More generation with current code
goes into new run directories that continue these (`continues: [prod-local, …]`).

**Continuation order.** A continuation run excludes the spans of the runs it names. Those runs
must therefore be sampled first: prod-rag-focus after prod-rag's bundles, and prod-search after
both.

## Follow-ups

- **#65:** instruction register and pool coverage of the presentation. Re-render the export;
  no new inference.
- **#66:**
  - NER anchoring;
  - summary length about 45 words;
  - a query evidence example;
  - deterministic whitespace fixes;
  - plus the check's OCR hyphenation, feature-parser and identical-retry findings.
- **#52:** morphology prompt conventions and the corrected agreement metric (silver).
- **#7:** highlight `typ` null vs "relevantní" in the highlight answers.
- **More data.** Reaching beyond this size needs new sources rather than more passes. The local
  historical, UD and contemporary retrieval pools are near exhaustion at these caps.
