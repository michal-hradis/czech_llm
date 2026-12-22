# Pilot dataset (#8)

The pilot generates a mid-sized dataset with the #7 pipeline: the deterministic and annotation
generators of #22 and the teacher adapters of #23. It then measures:
- coverage, quality, cost and rejections by task × method × source;
- whether the methodology holds before production generation (#9).

This document is the plan, the analysis tooling and the results so far. It is updated as the
parts run.

**Status (2026-12-21):**

| part | state |
|---|---|
| local part: deterministic and UD annotation targets | generated and analysed (below) |
| teacher part, Gemma 4 31B | configured and sampled; waits for a free GPU |
| teacher comparison: Qwen3.8 for modernization, Gemma 26B for translation | configured and sampled; waits for a GPU |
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

### Findings so far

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

## Pending checks (#8 scope)

- **Teacher part:**
  - acceptance and retry reasons per task and source;
  - throughput and GPU-seconds;
  - teacher errors in the inspection sample, especially historical and OCR inputs;
  - the paired teacher comparison;
  - whether the diagnostic notes (language ID, numbers, length ratio) predict real errors
    found by inspection, before any of them becomes a filter.
- **Silver morphology against gold:** `pilot_morph_check.yaml` runs the teacher route's
  generator on UD sentences, sampled as by the gold route (300 per task).
  - `czech-gen morph-agreement --config configs/generation/pilot_morph_check.yaml --out $D`
    compares each accepted answer with the treebank annotation of the same tokens.
  - It reports token coverage, UPOS accuracy (with and without punctuation), lemma accuracy
    (exact and ignoring case), the accuracy of the requested features, UPOS confusions and
    lemma error examples.
  - About 10 % of the UD sentences cannot be tokenized one word per whitespace token
    (hyphenated compounds, decimals). The teacher route skips them, as it does on general
    text.
  - The result sets the weight of the silver route against the gold one. These records are
    never exported: the same sentences have gold records.
- **Rendering, after #24:**
  - distinct cores per task, sampled and unused;
  - concentration and near-duplicates;
  - output format and identifier coverage;
  - canonical against rendered counts and the target reuse ratio;
  - inspection of final prompts with their answers.
- **Recommendation for #9:** route and source weights per task, prompt and validation changes,
  and production pool sizes.
