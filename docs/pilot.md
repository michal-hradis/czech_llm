# Pilot dataset (#8)

The pilot generates a mid-sized dataset with the #7 pipeline: the deterministic and annotation
generators of #22 and the teacher adapters of #23. It then measures:
- coverage, quality, cost and rejections by task × method × source;
- whether the methodology holds before production generation (#9).

This document is the plan, the analysis tooling and the results so far. It is updated as the
parts run.

**Status (2026-12-22):**

| part | state |
|---|---|
| local part: deterministic and UD annotation targets | generated and analysed (below) |
| teacher part, Gemma 4 31B | generated and analysed (below) |
| silver morphology against UD gold | measured (below) |
| teacher comparison: Qwen3.8 for modernization, Gemma 26B for translation | generated; the quality comparison is pending (judge or inspection) |
| student-facing rendering, instruction pools, identifier variants | waits for #24 (in progress); their pilot checks follow its merge |
| manual inspection | sample tool ready; the inspection runs on the complete pilot |

## Configuration

Both parts use dataset v0.2 train with the definitive bench-0.2 exclusions (`mode: production`)
and seed 8. Each part is its own run directory, for two reasons:
- a task appears once per config;
- the two parts run on different resources.

| config | what | run directory |
|---|---|---|
| `configs/generation/pilot_local.yaml` | 15 tasks: deterministic and UD annotation (gold) | `$CZECH_CORPUS_DATA/generation/pilot-local` |
| `configs/generation/pilot_teacher.yaml` | 8 teacher tasks, the rerank projection, the morphology teacher route (silver) | `…/pilot-teacher` |
| `configs/generation/pilot_teacher_alt.yaml` | the #6 alternative teachers for two families, on the first 300 instances of each | `…/pilot-teacher-alt` |
| `configs/generation/pilot_morph_check.yaml` | evaluation only: the morphology teacher route on 900 UD sentences, against the gold | `…/pilot-morph-check` |

The run directories hold source text, some of it restricted, so they stay in the data area and
are not committed.

### Mixture

The local task specs are those of the #22 batch (`deterministic.yaml`), scaled up. The teacher
specs are those of the #23 smoke runs, scaled up.

| task | route · method | n | source mixture |
|---|---|---:|---|
| corr.diacritics_restore | deterministic | 2,000 | historical 1 : contemporary 1 |
| corr.whitespace_hyphenation | deterministic | 1,500 | historical 1 : contemporary 1 |
| corr.spelling_correct | deterministic | 2,000 | Wikipedia, BUT-LCC, UD equally |
| corr.punctuation_restore | deterministic | 1,500 | contemporary (catalogue) |
| corr.ocr_correct | deterministic | 2,500 | real OCR 1 : synthetic OCR noise 1 (real is short, below) |
| corr.ocr_flag | deterministic | 1,000 | real OCR 1 : synthetic 2 |
| seg.reorder | deterministic | 2,000 | OCR lines 1 : transcription 2 : born-digital 2 |
| seg.split | annotation / deterministic | 1,500 | catalogue selection |
| seg.intruder, seg.insertion_point | deterministic | 1,000 each | historical 1 : contemporary 1 |
| gen.infill | deterministic | 1,500 | historical 1 : contemporary 1 |
| cls.period_estimate | deterministic (metadata) | 2,000 | six periods equally |
| morph.lemmatize / pos_tag / feature_identify | default · UD gold | 2,000 / 1,500 / 1,500 | UD Czech treebanks |
| morph.lemmatize / pos_tag / feature_identify | teacher · silver | 2,000 / 1,500 / 1,500 | non-UD text: born-digital, transcription, OCR; historical 1 : contemporary 1 |
| ext.ner | teacher | 2,500 | OCR 1 : transcription 1 : born-digital 2; one third label subsets |
| sum.abstractive | teacher | 1,500 | historical 1 : contemporary 2 |
| hist.modernize | teacher | 1,500 | 1800–1849 : 1850–1899 : 1900–1944 = 1 : 28 : 28 (only 26 eligible 1800–1849 texts) |
| tr.translate | teacher | 1,500 | contemporary (catalogue); cs→en 3 : de 1 : sk 1 |
| ret.query_generate | teacher | 2,000 | OCR 1 : transcription 1 : born-digital 2 |
| ret.relevance_classify | teacher (derived) | 2,000 | from the queries |
| ret.relevant_span_highlight | teacher (derived) | 1,500 | from the queries, 20 % hard negatives |
| ret.rerank | deterministic projection of the grades | 1,500 | from the graded candidates |

That is about 26,000 local and 22,000 teacher instances: roughly 45,000 canonical records
after shortfalls and rejections. #24 renders each canonical record in one or more instruction
and output variants without new teacher calls. The pilot therefore reports canonical and
rendered counts separately, and the 50,000–100,000 examples of the issue are rendered examples
over about 45,000 canonical targets.

### Teachers

- **Main teacher:** Gemma 4 31B IT without thinking for every teacher family. It is the main
  teacher of #6 and runs on one GPU.
- **Relevance:** gpt-oss-120b, the #6 choice, is not used. #6 recommended it because Gemma
  stopped ranked lists early. The #23 relevance adapter instead asks for one grade per candidate
  and derives the ranking in code, which is the test #6 proposed for Gemma.
- **Teacher comparison** (`pilot_teacher_alt.yaml`), on the same instances:
  - modernization with Qwen3.8-27B, best on meaning preservation in #6;
  - translation with Gemma 4 26B-A4B, equal chrF at 4.5× lower cost.
- **FP8 weights:** RedHatAI/gemma-4-31B-it-FP8-block was checked on bench-0.2 in a separate PR
  (#32; docs/teachers.md, "FP8 weights"). Quality is equal within the intervals at 1.8× the throughput (131 vs 238 GPU-s per
  1,000 requests), so it can replace bf16 for the full-scale run (#9). The pilot itself uses bf16.

**Cost estimate:** about 22,000 jobs, plus retries (#23 smoke: 1.1–1.4 attempts per job;
relevance sends one request per candidate). At the #6 measurement of 238 GPU-s per 1,000
requests for Gemma 31B, that is roughly 2–3 GPU-hours. The comparison adds well under an hour.
The run reports the measured cost (`czech-gen report --gpus`).

## Analysis tool

```
uv run czech-gen report $G/pilot-local $G/pilot-teacher $G/pilot-teacher-alt \
    --out $G/pilot-report --gpus gemma-31b=1 qwen38-27b=1 gemma-26b=1 [--per-cell 3]
```

It reads the run directories read-only and writes the following files:

| file | contents |
|---|---|
| `report.md` | aggregates only, no source text (the version below) |
| `report.json` | the same, machine-readable |
| `inspect.md`, `inspect.jsonl` | the stratified inspection sample |

**What it reports** (`czech_gen/pilot.py`):
- **Records:** by task × method × route × status. Accepted records are broken down by text
  origin, period group, period, source and genre. Instances without a record are listed too.
- **Rejections:** the reasons, normalized so that the same check groups together.
- **Sizes:** input and target words, and target items (edits, spans, tokens, IDs), as p10,
  median and p90. Accepted empty or no-change targets are counted.
- **Parameters:** the sampled value shares, so a configured choice that never appears stands
  out.
- **Teacher, from the ledger:**
  - jobs, attempts and attempts per job;
  - outcomes per attempt and why attempts were retried;
  - tokens and diagnostic notes.
- **Teacher, from the runner:** busy time (the union of request intervals), requests per hour
  and GPU-seconds per 1,000 requests.
- **Exclusions, checked independently.** Every source document of every instance and record
  is looked up in the dataset's own split files. Each must be in an allowed split and pass the
  run's exclusion manifest, re-read and hash-checked. Any violation makes the command exit 1.
- **Reuse:** distinct main documents and spans, documents used by several tasks, and spans
  repeated within a task or across the routes of a task. The same input is not counted as
  independent data twice.
- **Licences:** records by the most restrictive redistribution class of their sources.
- **Inspection sample:** up to `--per-cell` records per (task, route, status, period group),
  seeded, rejected records included with their candidate and problems. Each entry has a
  verdict line (correct / minor issue / wrong / false rejection) to fill in.

## Results: local part

The run took 1 min 47 s to sample and 1 min 1 s to generate, on CPU only. It produced 22,815
instances and 22,779 accepted records (99.8 %); 36 were rejected and none skipped.

| task | method | accepted | rejected | no-change / empty |
|---|---|---:|---:|---:|
| cls.period_estimate | deterministic | 1,893 | 0 | – |
| corr.diacritics_restore | deterministic | 1,999 | 1 | 212 |
| corr.ocr_correct | deterministic | 1,243 | 9 | 214 |
| corr.ocr_flag | deterministic | 661 | 8 | 122 |
| corr.punctuation_restore | deterministic | 1,482 | 18 | 80 |
| corr.spelling_correct | deterministic | 2,001 | 0 | 203 |
| corr.whitespace_hyphenation | deterministic | 1,500 | 0 | 132 |
| gen.infill | deterministic | 1,500 | 0 | – |
| morph.feature_identify | annotation (UD) | 1,500 | 0 | – |
| morph.lemmatize | annotation (UD) | 2,000 | 0 | – |
| morph.pos_tag | annotation (UD) | 1,500 | 0 | – |
| seg.insertion_point | deterministic | 1,000 | 0 | – |
| seg.intruder | deterministic | 1,000 | 0 | – |
| seg.reorder | deterministic | 2,000 | 0 | – |
| seg.split | annotation | 1,500 | 0 | – |

- **Exclusions:** all 16,892 source documents were checked: 16,341 main, 938 distractors and
  3 references. None is in the test split, a benchmark document or component, or WMT, and
  every one is in train.
- **Reuse:**
  - the records rest on 16,318 distinct main documents and 21,836 distinct main spans;
  - no span repeats within a task;
  - 943 records share their span with a record of another task, for example diacritics and
    layout restoration of the same passage;
  - 4,630 documents are used by two or more tasks.
- **Licences (most restrictive source):**

  | class | records |
  |---|---:|
  | allowed | 9,998 |
  | non-commercial | 8,168 |
  | restricted | 3,884 |
  | unknown | 729 |

  Nearly all UD morphology records are non-commercial (PDT, CC BY-NC-SA).
- **Periods:**
  - Historical text is half of correction, infill and the segmentation probes, and 956 of the
    period records.
  - Morphology gold is contemporary only (1,959 of 2,000 lemmatization records).
  - The silver teacher route adds the historical and OCR morphology.

### Findings from the local part

1. **Real OCR has no gold target in v0.2.** Only 2 of 1,250 requested real-OCR correction
   passages were found (2 of 333 for OCR flagging).
   - Few OCR pages have a linked transcription, and the transcriptions are of other editions
     (#22 finding, docs/generation_deterministic.md).
   - Real OCR is therefore almost absent from the local correction data: 1,241 of 1,243
     records are synthetic noise on Wikisource transcriptions, a single source.
   - **Recommendation:** OCR correction of real semANT text needs a teacher route (Gemma 31B
     was the best local corrector in #6), or a same-edition ground-truth set. Until then, set
     the real-OCR mixture cell to what exists, so the run does not report a shortfall of 1,248.
2. **Scarce historical cells.**
   - Only 26 transcriptions from 1800–1849 are eligible for modernization; the mixture is set
     accordingly.
   - Period estimation is 43 records short for 1800–1849 and 62 short for 1990–2009, after
     its suitability filters.
   - Translation is contemporary only by catalogue design.
3. **Mechanical rejections are generator edge cases, not data errors.** 33 of the 36 rejections
   are "applying the edits to the input does not give the target text" (punctuation, OCR).
   - Their inputs have runs of whitespace or a line break that the sampler normalized
     differently from the target ("Reference \n  Tento" against "reference \n tento").
   - The validator catches them, so nothing wrong is stored, but the generators should
     normalize the same way. The rate is 0.15 %.
4. **No-change cases are present:** 80–214 per correction task (5–17 %), the controls
   against over-correction that #22 builds in.

## Results: teacher part

Gemma 4 31B IT (bf16, non-thinking) on one GPU. The run took 3.1 busy GPU-hours for 26,166
requests: three rounds, because the derived retrieval tasks wait for the query answers. With
the local part and the comparison run, the pilot has **42,327 records: 41,922 accepted, 356
rejected, 49 skipped**. The independent exclusion check found no violation in any run (14,399
source documents of the teacher part, including 1,912 context and 4,446 candidate documents).

| task | accepted | rejected | skipped | attempts / job | main retry reason |
|---|---:|---:|---:|---:|---|
| ext.ner | 2,433 | 67 | | 1.10 | mention not found verbatim, or occurrence number wrong |
| hist.modernize | 1,500 | 0 | | 1.00 | |
| morph.feature_identify (silver) | 1,342 | 109 | 49 | 1.20 | a requested feature left out of the answer |
| morph.lemmatize (silver) | 1,987 | 14 | | 1.48 | output limit (903 attempts) |
| morph.pos_tag (silver) | 1,500 | 0 | | 1.15 | output limit (230 attempts) |
| ret.query_generate | 1,919 | 81 | | 1.10 | evidence quote not exact |
| ret.relevance_classify | 1,912 | 0 | | 1.00 (4.5 requests: one per candidate) | |
| ret.relevant_span_highlight | 1,499 | 1 | | 1.01 | unknown item id |
| ret.rerank (projection) | 1,500 | 0 | | – | |
| sum.abstractive | 1,452 | 48 | | 1.08 | summary over the word limit, wrong sentence count |
| tr.translate | 1,500 | 0 | | 1.00 | |

Comparison run, same instances: Qwen3.8-27B modernized 299 of 299 and Gemma 4 26B-A4B
translated 300 of 300, all on the first attempt.

**Throughput and cost:**
- 426 GPU-s per 1,000 requests, against 238 on bench-0.2. Three causes:
  - the pilot server ran with vLLM's default memory settings (GPU_UTIL 0.85, 1,024
    sequences), not the #6 ones (0.92, 256). Its KV cache held about 21k tokens, so vLLM ran
    about 30 requests at once with preemptions;
  - longer requests than the benchmark mix: relevance prompts with the candidate passage,
    morphology answers of 15–22 tokens per word;
  - 1,133 truncated lemmatization and POS attempts: each generated its full budget and was
    resent.
- About 0.65 GPU-s per accepted teacher record (17,044 records). At that rate a million
  teacher records need about 180 GPU-hours. The #6 settings, the corrected morphology budgets
  and the FP8 weights (#32, 1.8×) should cut that to roughly a third; #9 should measure it.
- Comparison profiles: Gemma 26B 83 GPU-s and Qwen3.8 271 GPU-s per 1,000 requests.

### Silver morphology against UD gold

The morphology teacher route on UD sentences, against the treebank annotation of the same
tokens (`pilot_morph_check.yaml`, `czech-gen morph-agreement`).

| task | accepted / 300 | skipped | UPOS | UPOS without punctuation | lemma | features |
|---|---:|---:|---:|---:|---:|---:|
| morph.lemmatize | 257 | 41 | 92.4 % | 91.2 % | 92.8 % (93.4 % ignoring case) | |
| morph.pos_tag | 278 | 22 | 91.6 % | 90.2 % | | |
| morph.feature_identify | 246 | 41 | 91.4 % | 90.1 % | | 78.8 % of values; 61.8 % of words all right |

Token coverage is 100 %: every accepted answer covers every gold token.
- **UPOS:** about 60 % of the errors are UD Czech conventions the prompt does not state, not
  mistakes:

  | gold → teacher | POS-tagging errors |
  |---|---:|
  | NOUN → PROPN (common nouns inside names) | 133 |
  | DET → PRON (ten, který, každý) | 101 |
  | X → PROPN (foreign words inside names) | 92 |
  | PART → ADV | 74 |
  | CCONJ → PART | 40 |

  ADJ → VERB (participles, 53) is partly convention too.
- **Lemmas:** the same mix. Conventions: reflexive si → se, vocalized ze → z, myslit for
  myslet. Real errors: říc for říci, toml for ten, jít for být.
- **Features:** most errors are a null answer where UD has a value: the defaults Polarity=Pos
  and Degree=Pos, but also cases (Loc, Acc, Gen). Real value errors are few (Acc → Nom 7).
- **Skipped:** 7–14 % of UD sentences cannot be tokenized one word per whitespace token. The
  route now skips them before any request; the pilot first exposed this as a crash (fixed).

### Findings from the teacher part

5. **Morphology output budgets were too low.** The answers need about 21–22 output tokens per
   word with lemmas and 15 without (p99). The budgets were 16 and 11, so 30 % of the
   lemmatization attempts were truncated and resent. Raised to 26 and 18.
6. **The silver morphology route is about 92 % UPOS and 93 % lemma accuracy against UD**, and
   most of the gap is convention. **Recommendation:** add the UD Czech conventions above to the
   prompt (DET for determiner pronouns, NOUN/X inside names, the reflexive and vocalized lemmas,
   always give default Polarity and Degree), and rerun this check. Until then, weight the silver
   route below the gold route and use it for what gold cannot cover: historical and OCR text.
7. **Feature answers leave requested features out** (335 retries; 100 records rejected after
   three attempts). The feedback names the missing feature, but the model repeats the omission.
   A prompt that lists the requested features in the JSON template would likely fix it.
8. **Retrieval and generation tasks are reliable**: 96–100 % acceptance, mostly at the first
   attempt. NER loses 2.7 %, mostly to mention offsets (verbatim copy, occurrence numbers).
9. **Serve with the #6 settings.** The pilot's own server script left out GPU_UTIL 0.92 and
   MAX_SEQS 256; Qwen3.8 does not even start without the latter (its Mamba cache holds 546
   sequences). Production runs should use `scripts/serve_vllm.sh` with those settings.

## Pending checks (#8 scope)

- **Teacher part:**
  - teacher errors in the inspection sample, especially historical and OCR inputs;
  - the paired teacher comparison (Qwen3.8 modernization, Gemma 26B translation, against
    Gemma 31B on the same 300 instances): needs the judge or manual inspection;
  - whether the diagnostic notes (language ID, numbers, length ratio) predict real errors
    found by inspection, before any of them becomes a filter.
- **Rendering, after #24:**
  - distinct cores per task, sampled and unused;
  - concentration and near-duplicates;
  - output format and identifier coverage;
  - canonical against rendered counts and the target reuse ratio;
  - inspection of final prompts with their answers.
- **Recommendation for #9:** route and source weights per task, prompt and validation changes,
  and production pool sizes.
