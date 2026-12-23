# Pilot dataset (#8)

Report of the pilot run (2026-12-21/22): about 100,000 training examples generated with the
generation pipeline ([generation.md](generation.md): deterministic and annotation generators,
teacher adapters, presentation layer) to measure coverage, cost, rejections and semantic quality by
task × method × source before production. It also documents `czech-gen report`, the analysis tool
used for both runs. For the current dataset, read [production.md](production.md); the pilot's
primary runs are part of it.

**Result:** two rounds (round 2 with the FP8 teacher, continuing round 1 without reusing a document
for a task):
- **95,368 exported training examples** from 90,680 canonical records and 4,688 exact projections;
- 599 alternative teacher targets kept apart for the comparison;
- the independent exclusion check is complete in all five runs, with no violation.

The [recommendations](#recommendations-and-what-production-did) were acted on in #9.

## Decisions

- **Size:** about 100,000 accepted training examples, mostly distinct canonical records rather
  than repeated renderings. The report counts canonical records, deterministic projections,
  alternative teacher targets and rendered examples separately. Scarce mixture cells are dropped
  or left short, not oversampled.
- **Teacher:** round 2 uses the FP8 Gemma 4 31B (#32) with the #6 serving settings and corrected
  morphology budgets. Round 1 keeps its bf16 provenance and is not regenerated.
- **Alternative teachers:** outputs kept for the paired comparison only, not training data.
- **Morphology:** both gold (UD) and silver (teacher) annotations, no accuracy threshold. Prompt
  conventions, a dedicated Czech tool and a corrected agreement metric are #52.
- **OCR:** synthetic corruption of clean text with exact targets is the main correction route.
  Teacher correction of real OCR is #34.
- **Diagnostics** stay descriptive: no automatic semantic filters or per-record judges.

## Configuration

All runs use dataset v0.2 train with the definitive bench-0.2 exclusions (`mode: production`)
and seed 8.

| config | what | run directory | role |
|---|---|---|---|
| `pilot_local.yaml` | round 1, 15 tasks: deterministic and UD annotation (gold) | `$CZECH_CORPUS_DATA/generation/pilot-local` | primary |
| `pilot_teacher.yaml` | round 1, 8 teacher tasks, the rerank projection, the morphology teacher route (silver); Gemma 4 31B bf16 | `…/pilot-teacher` | primary |
| `pilot2_local.yaml` | round 2 of the local part | `…/pilot-local-2` | primary |
| `pilot2_teacher.yaml` | round 2 of the teacher part; Gemma 4 31B FP8 | `…/pilot-teacher-2` | primary |
| `pilot_teacher_alt.yaml` | Qwen3.8-27B (modernization) and Gemma 4 26B-A4B (translation) on 300 round-1 instances each | `…/pilot-teacher-alt` | comparison |
| `pilot_morph_check.yaml` | the morphology teacher route on 900 UD sentences, against the gold | `…/pilot-morph-check` | evaluation only |

The configs are in `configs/generation/`. The run directories hold source text, some of it
restricted, so they stay in the data area and are not committed.

**Continuation runs.** A round-2 config names the run it continues (`continues: [pilot-local]`).
For each task, the sampler skips the documents the continued run sampled (since #9, with several
passages per document, its spans; see [production.md](production.md)). They still count towards
the per-component cap. With the same specs and seed, a continuation gives exactly the instances a
larger `n` would have added (tested); with changed specs, it still never reuses a document for a
task.

A continuation is needed for the teacher part because a run directory cannot change its teacher:
jobs are keyed by the teacher, so the FP8 teacher would redo every round-1 job. Round 2 drops the
mixture cells that round 1 exhausted:
- real-OCR correction;
- the 1800–1849 and 1990–2009 period cells;
- 1800–1849 modernization.

### Mixture

| task | route · method | round 1 n | round 2 n | source mixture |
|---|---|---:|---:|---|
| corr.diacritics_restore | deterministic | 2,000 | 2,000 | historical 1 : contemporary 1 |
| corr.whitespace_hyphenation | deterministic | 1,500 | 1,500 | historical 1 : contemporary 1 |
| corr.spelling_correct | deterministic | 2,000 | 2,000 | Wikipedia, BUT-LCC, UD equally |
| corr.punctuation_restore | deterministic | 1,500 | 2,000 | contemporary (catalogue) |
| corr.ocr_correct | deterministic | 2,500 | 2,000 | round 1: real OCR 1 : synthetic noise 1; round 2: synthetic only |
| corr.ocr_flag | deterministic | 1,000 | 1,000 | as corr.ocr_correct |
| seg.reorder | deterministic | 2,000 | 2,000 | OCR lines 1 : transcription 2 : born-digital 2 |
| seg.split | annotation / deterministic | 1,500 | 1,500 | catalogue selection |
| seg.intruder, seg.insertion_point | deterministic | 1,000 each | 1,500 each | historical 1 : contemporary 1 |
| gen.infill | deterministic | 1,500 | 2,000 | historical 1 : contemporary 1 |
| cls.period_estimate | deterministic (metadata) | 2,000 | 1,600 | round 1: six periods equally; round 2: the four not exhausted |
| morph.lemmatize / pos_tag / feature_identify | default · UD gold | 2,000 / 1,500 / 1,500 | same | UD Czech treebanks |
| morph.lemmatize / pos_tag / feature_identify | teacher · silver | 2,000 / 1,500 / 1,500 | 1,500 each | non-UD text by text origin or period group |
| ext.ner | teacher | 2,500 | 4,000 | OCR 1 : transcription 1 : born-digital 2 |
| sum.abstractive | teacher | 1,500 | 2,500 | historical 1 : contemporary 2 |
| hist.modernize | teacher | 1,500 | 1,500 | round 1: 1800–1849 : 1850–1899 : 1900–1944 = 1 : 28 : 28; round 2: 1850–1944 only |
| tr.translate | teacher | 1,500 | 2,500 | contemporary (catalogue); cs→en 3 : de 1 : sk 1 |
| ret.query_generate | teacher | 2,000 | 3,500 | OCR 1 : transcription 1 : born-digital 2 |
| ret.relevance_classify | teacher (derived) | 2,000 | 3,500 | from the queries |
| ret.relevant_span_highlight | teacher (derived) | 1,500 | 2,500 | from the queries, 20 % hard negatives |
| ret.rerank | deterministic projection of the grades | 1,500 | 2,500 | from the graded candidates |

## Analysis tool: `czech-gen report`

```bash
G=$CZECH_CORPUS_DATA/generation
uv run czech-gen export --runs $G/pilot-local $G/pilot-teacher $G/pilot-local-2 $G/pilot-teacher-2 --out $G/pilot-export
uv run czech-gen report $G/pilot-local $G/pilot-teacher $G/pilot-local-2 $G/pilot-teacher-2 \
    --comparison $G/pilot-teacher-alt --export $G/pilot-export --out $G/pilot-report \
    --gpus gemma-31b=1 gemma-31b-fp8=1 qwen38-27b=1 gemma-26b=1
```

The positional run directories are the primary (dataset) runs; `--comparison` runs are reported
apart; `--gpus PROFILE=N` gives GPUs per teacher profile for every run, `RUN:PROFILE=N` for one
run (it wins); per-run busy time of runs that shared a server is not additive;
`--per-cell K` multiplies the inspection records per stratum. The run directories are read only.
The full list of tables is the module docstring of `czech_gen/pilot.py`.

| file | contents |
|---|---|
| `report.md`, `report.json` | aggregates only, no source text |
| `inspect.md`, `inspect.jsonl` | the stratified inspection sample (source text: keep in the data area) |
| `compare.md`, `compare.jsonl` | the paired teacher comparison sample |

**What it reports:**
- **Runs:** role (primary or comparison) and unfinished instances (no record yet) per run.
- **Dataset size** (primary runs only): canonical accepted records by kind (deterministic,
  annotation, teacher, projection of another record), teacher models, alternative teacher targets;
  from the export, rendered examples and projected records.
- **Records** by task × method × route × status; accepted / rejected / skipped by text origin,
  period group and source.
- **Rejection reasons, sizes** (p10 / median / p90) and the shares of sampled parameter values.
- **Presentation of the export (#24)** per task: instruction cores used out of the pool, share of
  the top core and top 5, distinct instructions, renderings, wrappers, format clauses, identifier
  schemes, prompt length, and prompts mixing formal and informal imperatives (a heuristic).
- **Teacher usage** per run and task: jobs, attempts, outcomes, retry reasons, tokens, diagnostic
  notes, busy time, requests per hour, GPU-seconds per 1,000 requests.
- **Comparison runs**, paired with the primary record by instance id.
- **Exclusions, checked independently.** Every source document of every instance and record is
  looked up in the dataset's split files and judged by the exclusion manifest and allowed splits.
  The check is complete only if the manifest and dataset are present, the manifest hash matches
  the run's, the dataset build agrees across run, records, benchmark manifest and current
  `build.json`, and every document is known. The command exits 1 if any run violates the
  exclusions or a production run's check is incomplete (`tests/test_pilot.py`).
- **Reuse** (distinct main documents and spans, repeats within a task or across routes) and
  **licences** (records by the most restrictive redistribution class of their sources).

## Results

### Size

`czech-gen report`, primary runs only:

| | count |
|---|---:|
| records | 91,618: 90,680 accepted, 844 rejected, 94 skipped |
| canonical accepted records (all distinct instances) | 90,680 |
| · teacher | 40,359: 17,044 Gemma 4 31B bf16 (round 1), 23,315 FP8 (round 2) |
| · deterministic | 36,321 |
| · annotation (UD gold) | 10,000 |
| · projection of another record (rerank from relevance grades) | 4,000 |
| exact projections added at export (morph all words → selected, NER all → subset) | 4,688 |
| **rendered training examples** (one presentation per record) | **95,368** |
| alternative teacher targets (comparison only) | 599 |
| distinct main documents / main spans | 36,521 / 70,087 |

**Reuse:**
- No main span repeats across the routes of a task.
- 60 spans repeat within a task, all in relevant-span highlighting across the two rounds. A
  derived task takes its passages from the query records, hard negatives included, and the
  continuation skips only primary documents. This is 1.5 % of that task.
- Most documents serve one to three tasks; 3 serve 15.

**Shortfalls in round 2** (pool limits, left short as decided):

| task · cell | short |
|---|---:|
| corr.ocr_correct, synthetic | 1,487 (only 513 of 2,000) |
| seg.reorder, OCR lines | 183 |
| gen.infill, historical | 189 |
| cls.period_estimate, 1945–1989 | 163 |
| hist.modernize | 540 (960 of 1,500) |
| ret.relevance_classify | 149: queries rejected in the parent task |

The size per task, acceptance by origin, period and source, sizes, rejection reasons and
licences are in `report.md` in the data area.

### Acceptance

| task | method | accepted | rejected | skipped | acceptance |
|---|---|---:|---:|---:|---:|
| deterministic tasks (12, with seg.split) | deterministic | 36,321 | 73 | 0 | 99.8 % |
| morph.* gold | annotation | 10,000 | 0 | 0 | 100 % |
| ext.ner | teacher | 6,308 | 192 | 0 | 97.0 % (OCR 96.1 %) |
| sum.abstractive | teacher | 3,853 | 147 | 0 | 96.3 % (OCR 95.0 %) |
| hist.modernize | teacher | 2,460 | 0 | 0 | 100 % |
| tr.translate | teacher | 4,000 | 0 | 0 | 100 % |
| ret.query_generate | teacher | 5,284 | 216 | 0 | 96.1 % (OCR 89.5 %, historical 92.7 %) |
| ret.relevance_classify | teacher | 5,263 | 0 | 0 | 100 % |
| ret.relevant_span_highlight | teacher | 3,997 | 3 | 0 | 99.9 % |
| morph.lemmatize (silver) | teacher | 3,479 | 22 | 0 | 99.4 % |
| morph.pos_tag (silver) | teacher | 3,000 | 0 | 0 | 100 % |
| morph.feature_identify (silver) | teacher | 2,715 | 191 | 94 | 90.5 % |

This is mechanical acceptance: the answer has the required structure and passes the checks. For
the semantic quality, see Manual inspection.

### Teacher cost

| | round 1: bf16, default vLLM memory settings | round 2: FP8, #6 settings, corrected budgets |
|---|---:|---:|
| requests | 26,166 | 37,013 |
| busy GPU-hours | 3.10 | 1.57 |
| GPU-s per 1,000 requests | 426 | 153 |
| requests per hour (1 GPU) | 8,444 | 23,542 |
| accepted teacher records | 17,044 | 23,315 |
| GPU-s per accepted teacher record | 0.65 | 0.24 |
| truncated attempts | 1,150 | 12 |

- Round 2 is 2.7× cheaper per record. That is FP8 (1.8× on bench-0.2, #32), the larger KV cache
  of the #6 settings (62,683 tokens against about 21,000), and almost no truncation retries.
- At the round-2 rate, a million teacher records take about 67 GPU-hours.
- Relevance is the largest request consumer: 15,205 requests, one per candidate, but short
  ones (14.5 requests/s).
- Comparison profiles, round 1: Gemma 4 26B-A4B 83 GPU-s and Qwen3.8-27B 271 GPU-s per 1,000
  requests.

### Silver morphology against UD gold

The morphology teacher route on UD sentences, against the treebank annotation of the same
tokens (`pilot_morph_check.yaml`, `czech-gen morph-agreement`, bf16).

| task | accepted / 300 | UPOS | lemma | features |
|---|---:|---:|---:|---:|
| morph.lemmatize | 257 | 92.4 % | 92.8 % | |
| morph.pos_tag | 278 | 91.6 % | | |
| morph.feature_identify | 246 | 91.4 % | | 78.8 % of values |

- About 60 % of the UPOS errors are UD Czech conventions the prompt does not state: common nouns
  and foreign words inside names, DET for determiner pronouns, PART/ADV.
- Feature errors are mostly null answers where UD has a value, such as Polarity=Pos.

Both routes are kept (decision above). #52 covers the prompt conventions, a dedicated tool and
a corrected metric.

**Corrected feature metric (#52).** `morph-agreement` now matches the selected word by its
span. For `features: all` it reports the exact match of the whole set and the micro
precision/recall/F1 of (feature, value) pairs (`features_all`), so a spurious feature counts as
an error. `feature_accuracy` covers explicitly requested features only. `acceptance` gives the
share of accepted records; the accuracies are conditional on acceptance. The numbers above use
the earlier metric.

**Tool route (#52).** The UDPipe tool route on the same sentences (`czech-gen tool-agreement`)
reaches:
- UPOS 95 %, lemma 96–98 % and requested features 96–99 %;
- 100 % exact-offset token coverage on these UD instances (not a corpus yield).

See [generation_deterministic.md](generation_deterministic.md#tool-silver-morphology-52).

### Presentation of the export (#24)

The export renders each record once (`presentations_per_record` 1). Instruction diversity is
high for most tasks:
- the top core is 1–3 % of a task's examples;
- the top 5 cores are 5–13 %;
- distinct instructions are about half the examples, or more.

Exceptions:
- **corr.whitespace_hyphenation** uses 60 of 118 cores: top core 10.7 %, top 5 41.5 %.
- **seg.insertion_point, seg.intruder, gen.infill, ret.rerank and ret.relevance_classify** use
  about half their pools (42/83, 43/86, 61/90, 63/148, 76/160). Their top 5 cores are 10–20 %.

Probably a parameter-conditional part of the pool is never selected. The rest of the pool is
fine.

**26 % of the prompts mix formal and informal address.** The heuristic in `export_stats` checks
sentence-initial imperatives. In these prompts a formal core ("Upravte…", "Seřaďte…") is
combined with an informal format or stated clause ("Vrať…", "neměň…", "Napiš…"). It reaches
49 % in feature identification and 45 % in period estimation. The examples in the inspection
sample confirm it, e.g. #98: "Seřaďte všechny pasáže… Zopakuj všechny pasáže…". This is a #24
composition issue, open in #65 (production: 18.9 %).

## Manual inspection

**Where:** `$CZECH_CORPUS_DATA/generation/pilot-report/`. It stays in the data area: the samples
contain restricted source text.

**The sample (`inspect.md`, `inspect.jsonl`).** It has cells per task × route × teacher model,
with one record per stratum:
- accepted;
- historical;
- real OCR, transcription and born-digital;
- accepted after a retry: some part of the job was answered again, read from the ledger (a
  multi-part job answered at once on every part is not a retry);
- two rejected;
- skipped.

Each cell is seeded on its own, so adding runs does not change existing picks.
- Accepted records show the exported student-facing prompt and answer in full, without clipping.
- Teacher records show every attempt from the ledger, including the raw answer of a rejected
  attempt that could not be parsed. The JSONL keeps each raw teacher response in full.
- The JSONL has `verdict` and `note` fields for an external annotation tool.

**The comparison sample (`compare.md`, `compare.jsonl`):** 15 pairs per task, the primary and
the alternative teacher on the same instance.

To review, open the Markdown files, or load the JSONL into an annotation tool. The verdicts are
correct / minor issue / wrong / false rejection, and for pairs: primary better / alternative
better / equal / both wrong.

**Verdicts (2026-12-22):** Claude's reading of the round-1 bf16 teacher cells, the FP8 cells of four
tasks and the comparison sample, to be confirmed by a human reviewer. The local cells were
read for format and target correctness; no wrong target was found.

| task | accepted: correct / minor / wrong | rejected: right / false rejection | main issues |
|---|---|---|---|
| ext.ner | 4 / 2 / 0 | 0 / 2 | both rejections were right answers that failed exact matching: an OCR hyphenation copied with an extra space, and text glued in the source ("šestáSlovenská") |
| sum.abstractive | 3 / 2 / 1 | 2 / 0 | one inverted fact (samizdat named where the source says only official and exile literature); a non-word ("přejšli"); word-limit retries return the same answer |
| ret.query_generate | 3 / 1 / 2 | 2 / 0 | a table of contents read as a book; an inverted, ungrammatical question; a non-word ("úlej") |
| ret.relevance_classify | 4 / 1 / 1 | – | grades right; the two flawed items come from bad queries (not self-contained, a typo). Negatives are mostly unrelated, so easy |
| ret.relevant_span_highlight | 4 / 1 / 1 | 1 / 0 | one empty answer where the passage plainly answers |
| morph (silver) | 11 / 4 / 2 | 2 / 0 | the wrong ones are garbled 1840s OCR and machine-translated spam; rejections are multi-word lemmas ("Jindřichův Hradec" for both tokens) |
| hist.modernize | see the comparison | | |
| tr.translate | see the comparison | | |
| FP8 cells, round 2: modernize, translate, summary, query | 15 / 3 / 1 | 3 / 0 | same error types as bf16: "31 km jjz." modernized to "jižněji západně", a Czech heading left in a Slovak translation, an awkward keyword query; the rejections again put the query or summary over the limit |

**Mechanical acceptance is not semantic correctness.** The retrieval and generation tasks
accept 96–100 % structurally. Of the accepted answers inspected:
- about two thirds were fully correct;
- about one in six had a minor issue;
- about one in six was wrong.

The sample is small: 6 per task. It shows what the error types are, not their rates.

**Paired teacher comparison** (15 pairs each, round 1):

| task | primary better | alternative better | equal | both wrong |
|---|---:|---:|---:|---:|
| hist.modernize: Gemma 31B vs Qwen3.8-27B | 3 | 5 | 5 | 2 |
| tr.translate: Gemma 31B vs Gemma 26B-A4B | 4 | 0 | 10 | 1 |

- **Modernization:** Gemma 31B often writes Czech words that do not exist when it rewrites
  ("kosky", "vznecenou", "prokínal", "žebrak", "na rovnou", "psbanství"). It expands
  encyclopedia abbreviations wrongly ("260 n." = německých → "260 národností"), modernizes a
  quoted hymn title ("pomiluj ny"), and changes meaning in verse ("nesouží" → "nesoudí").
  Qwen3.8 changes less. Twice it altered the meaning: it reversed who looks at whom, and turned
  "vznešeně" into "přezíravě".
- **Translation:** Gemma 26B equals the 31B for cs-en and cs-de. It is worse for cs-sk: Czech
  forms are left in the Slovak ("dovézt", "za dob Incké ríše"), and it wrote a non-word
  ("vysúchanie"). The 31B also makes Slovak errors ("Výmena mieny", "previezenej").

**Diagnostics** (descriptive notes of the teacher adapters):
- On translation, the language-ID note ("language id cs, expected sk"; 46 + 20 + 9 + 9) is
  mostly a false alarm: Czech names in correct translations. But it concentrates on low-value
  inputs: Wikipedia footers (category lists, "Externí odkazy") and name indexes.
- On summaries, the "digit groups of the source not in the output" note fires on most records,
  because summaries leave numbers out by design. It does not separate errors.
- Neither note flagged the semantic errors found above.

## Findings

1. **About 95,000 examples of distinct content.** Every rendered example comes from a distinct
   canonical record or an exact projection; nothing is a repeated rendering.
   - The deterministic, annotation and teacher shares are 40 / 11 / 45 %, plus 4 % rerank
     projections.
   - Reaching more would need more teacher tasks, not more renderings. The local pools that
     ran short are below.
2. **Pools that are nearly exhausted at this scale:**
   - synthetic OCR correction, which draws on Wikisource transcriptions only: 1,753 records in
     two rounds;
   - real OCR with a gold target: 2;
   - modernization 1850–1944: 2,460, and 1800–1849: 26;
   - period estimation outside 1850–1989;
   - historical infill;
   - OCR-line reordering.

   Recommended: widen the clean-text pool that synthetic OCR noise is applied to (done in #9 for
   all Wikisource transcriptions). Real OCR correction stays with #34.
3. **The FP8 teacher is accepted for production.**
   - Quality on bench-0.2 is equal within the intervals (#32), and the FP8 cells of the
     inspection sample show the same error types as bf16.
   - It is 2.7× cheaper per record than round 1 in practice.
   - Serve it with GPU_UTIL 0.92 and MAX_SEQS 256 (`scripts/serve_vllm.sh`).
4. **Mechanical acceptance is high, semantic quality lower.** In the small inspection sample,
   about one in six accepted teacher answers in retrieval and summarization was wrong. Typical
   cases:
   - an inverted fact;
   - a question with the relation reversed;
   - a table of contents taken as a title;
   - an empty highlight for a passage that answers.

   The diagnostics did not flag these. Nothing shows a cheap automatic filter for them, and
   none is added, as decided.
5. **OCR inputs cost acceptance and quality.**
   - Query generation on OCR accepts 89.5 % against 98.6 % on born-digital text; the inspected
     errors include interleaved columns.
   - NER and summaries lose about 2 points on OCR.
6. **Retries do not fix repeated mistakes.** Most rejections after three attempts repeat the
   first error:
   - a 54-word summary resent unchanged;
   - an evidence field holding the query itself;
   - a missing morphological feature.
7. **Modernization:** Gemma 31B writes non-words and over-modernizes. Qwen3.8-27B was better in
   5 of 15 pairs and worse in 3; both changed meaning at times.
8. **Translation:** Gemma 26B-A4B equals the 31B for cs-en and cs-de at 5× lower cost, but is
   worse for cs-sk.
9. **Wikipedia footers** (category lists, "Externí odkazy", name indexes) are about 11 % of the
   accepted records on Wikipedia text: 644 of 5,881 with a text input. They make low-value
   spelling, translation and query inputs.
10. **Generator edge cases:** 73 of 36,394 deterministic records were rejected (0.2 %), mostly
    when the sampler and the generator normalize whitespace differently. The validator catches
    them.

## Recommendations and what production did

The pilot's recommendations for #9 and their outcome ([production.md](production.md)):

| recommendation | outcome in #9 |
|---|---|
| keep the correction, segmentation, infill, period and gold/silver morphology families; cap scarce historical cells instead of oversampling | kept; cells left short, not oversampled; silver morphology weighted below gold |
| synthetic OCR as the main OCR route, with a wider clean-text pool | `synthetic_from: transcription`: all Wikisource transcriptions, not only those before 1945 |
| FP8 Gemma 4 31B as the teacher (GPU_UTIL 0.92, MAX_SEQS 256) | sole teacher for all new records |
| lower the OCR share of query generation to about 15 % | done (OCR 3 : transcription 6 : born-digital 11) |
| prefer born-digital and transcription inputs for summaries | summaries 3 : 2 : 1 (born-digital : transcription : OCR) |
| strip Wikipedia footer sections | `source_rules: [wikipedia_body]` |
| modernization: Qwen3.8-27B as teacher or a lexicon check | neither; "full" degree down-weighted (light 2 : full 1) after the 1 % check |
| translation: Gemma 26B-A4B for cs-en/de, Gemma 31B for cs-sk | Gemma 31B only; cs-sk dropped after the 1 % check |
| prompt and validation fixes: summaries about 45 words validated at 50, whitespace-tolerant NER anchoring, an exact evidence quote example for query generation | open in #66 |
| feature identification: list the requested features in the JSON template | open in #52 |
| #24: one register per prompt; why five tasks use half their pools | open in #65 |
