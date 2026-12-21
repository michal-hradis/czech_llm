# Teacher selection (#6)

Which local models, in which settings, should generate the synthetic Czech training data
(#7–#9)? Every candidate configuration was run on the frozen benchmark **bench-0.2** (#4) with
the inference runner (#5), scored with the benchmark protocol, judged by a validated LLM judge on
the open-ended tasks, and costed on the GPUs that will run the generation.

## Recommendation

| task family (bench tasks) | teacher and setting | why | GPU-s / 1k req |
|---|---|---|---:|
| correction: diacritics, OCR, spelling, whitespace | **Gemma 4 31B IT, non-thinking** | best family rank (1.25); Qwen3.8-27B non-thinking close (2.75); every thinking setting is worse (reasoning loops on OCR, see below) | 238 |
| extraction (NER) | **Gemma 4 31B IT, non-thinking** | F1 0.862; thinking settings of Gemma 31B / Qwen3.8 equal within the interval at 6–10× the cost | 238 |
| morphology (lemmatization) | **Gemma 4 31B IT, non-thinking**, with word-count validation and a retry | strict 0.867 vs 0.933 thinking, but lenient 0.931 vs 0.949: the gap is mostly dropped or merged words, which validation catches | 238 |
| claim verification | **Gemma 4 31B IT, non-thinking**, output normalized to the verdict format | strict scores are all ≤ 0.31 because of the ambiguous verdict format (below); lenient 1.00 for Gemma 31B / Qwen3.8 | 238 |
| reordering | **Gemma 4 31B IT, non-thinking**; thinking if the budget allows | 0.764 vs 0.816 thinking (intervals ±0.05 overlap) at 10.6× the cost | 238 |
| retrieval: grounded answers, relevant spans | **Gemma 4 31B IT** or **Qwen3.8-27B**, non-thinking | grounded QA 0.935 / 0.976, spans 0.897 / 0.902; Qwen4 answers in full sentences instead of the asked span | 238 / 175 |
| retrieval: ranking and relevance labels | **gpt-oss-120b, reasoning medium** | non-thinking models stop ranked lists early (rerank valid 35–48 %); gpt-oss medium completes them (rerank 0.999, relevance 0.752 strict) at the lowest cost of the reasoning settings | 356 |
| translation | **Gemma 4 26B-A4B IT, non-thinking** | chrF 61.9 vs 62.4 (Gemma 31B), within ±1.4, at 4.5× lower cost | 53 |
| classification (period) | **Gemma 4 26B-A4B IT, non-thinking** | 0.650, top group (all within ±0.1) at the lowest cost | 53 |
| summarization (judge) | **Gemma 4 31B IT, non-thinking** | among the fewest hallucinations (0.077 of claims) and language errors (1.6 / 100 words) of the affordable settings; Gemma 26B thinking is better on both but 7× the cost and truncates 5 % | 238 |
| historical modernization (judge) | **Qwen3.8-27B, non-thinking**, prompt to modernize more | best meaning preservation (0.43 of texts without a meaning error, 1.0 errors per text) and fewest language errors, but leaves most archaisms (4.4 / 100 words); both judges agree on this ordering | 175 |

* **One main teacher, Gemma 4 31B IT without thinking.** Best mean rank of the affordable
  settings (3.75 strict, 3.07 lenient, out of 13). Gemma 31B with thinking ranks 3.61 strict, a
  difference well inside the intervals, at 10.6× the GPU time.
* **Two cheaper or complementary teachers.**
  * Qwen3.8-27B without thinking: the second family, best on modernization and grounded
    answers, and relatively strongest on historical text.
  * Gemma 4 26B-A4B without thinking: the throughput option for translation and simple labels,
    at 53 GPU-s per 1,000 requests.
* **Reasoning only where it pays.** It pays for ranking and relevance labels (gpt-oss-120b
  medium). Elsewhere thinking did not buy quality worth 6–15× the cost: it improved some
  strict scores mainly through format compliance, and it hurt correction (loops, truncation,
  ASCII quotation marks).
* **Not recommended:**
  * Qwen4-35B-A3B. Thinking-low ranks 6.04, the best of its settings. It is fast for its size,
    but writes full-sentence answers, more language errors and long summaries.
  * gpt-oss-120b outside ranking. It is weak in Czech production: 2.0–3.4 language errors per
    100 words, NER lines with trailing Markdown spaces, misspelled names.
  * EuroLLM-22B. Its rank is 10.1: weak on lemmatization, NER and QA format compliance, though
    it has the cleanest language in the judged tasks.
  * Qwen3-30B-A3B (the reference). It ranks 10.5.
* **Generation-time filters**, derived from the failures seen below, are needed whichever
  teacher is used:
  * strict format validation with a retry;
  * removal of chat preambles ("Zde je mírně modernizovaná verze …", Markdown headings);
  * rejection of outputs that contain Cyrillic or CJK letters absent from the source (0.2–1.2 % of
    outputs of every model except EuroLLM and Qwen3-30B, mostly Cyrillic look-alike letters
    inside Czech words);
  * length checks on summaries and modernizations.
* **Reasoning traces are not kept as targets.** They are stored only in the runner records.

## Results

All numbers: bench-0.2, all 1,095 requests per configuration, strict scoring unless stated.

* Full report, with every table per configuration and per task: [teachers_report.md](teachers_report.md),
  generated by `czech-bench teacher-report`.
* Per-case results and outputs: internal storage only.

### Quality versus cost

| configuration | mean rank, strict (14 tasks) | lenient | format valid (all requests) | truncated | completion tok / req | GPU-s / 1k req | Pareto front |
|---|---:|---:|---:|---:|---:|---:|---|
| gemma-4-31b.think | **3.61** | 3.68 | 80.2 % | 0.9 % | 1,719 | 2,526 (TP 2) | yes |
| gemma-4-31b.nothink | **3.75** | **3.07** | 74.7 % | 0.0 % | 119 | 238 | yes |
| qwen3.8-27b.nothink | 5.14 | 6.04 | 76.6 % | 0.9 % | 122 | 175 | yes |
| qwen3.8-27b.think-low | 5.39 | 5.36 | 79.7 % | 0.1 % | 1,313 | 1,524 | |
| qwen4-35b-a3b.think-low | 6.04 | 4.68 | 79.9 % | 1.6 % | 1,051 | 643 (TP 2) | |
| gemma-4-26b-a4b.nothink | 6.39 | 6.25 | 69.2 % | 0.4 % | 127 | **53** | yes |
| gemma-4-26b-a4b.think | 6.79 | 6.32 | 73.7 % | 5.0 % | 3,774 | 1,685 | |
| qwen4-35b-a3b.think-high | 7.64 | 6.21 | 71.2 % | 4.1 % | 1,898 | 965 (TP 2) | |
| gpt-oss-120b.medium | 7.68 | 8.36 | 82.7 % | 0.0 % | 964 | 356 | |
| qwen4-35b-a3b.nothink | 8.57 | 9.04 | 66.1 % | 3.1 % | 129 | 99 (TP 2) | |
| gpt-oss-120b.low | 9.46 | 10.1 | 75.4 % | 0.0 % | 296 | 116 | |
| eurollm-22b.nothink | 10.1 | 10.9 | 66.7 % | 5.4 % | 129 | 134 | |
| qwen3-30b-a3b.nothink | 10.5 | 11.0 | 69.2 % | 1.9 % | 154 | 74 | |

* Interval half-widths of the per-task scores are about ±0.04–0.11 for accuracies and F1 (60–80
  cases per task) and ±1.2–2.7 chrF for translation. Mean-rank differences below about 1 are not
  meaningful.
* GPU-seconds are measured on the benchmark mix, on one RTX PRO 6000 Blackwell per server unless
  TP 2 is stated. At 238 GPU-s per 1,000 requests, Gemma 31B without thinking would need about
  66 GPU-hours per million requests of this mix; its thinking mode would need about 700.
* No request failed in any run.

### Per task family (mean rank of the 13 configurations)

| family | Gemma 31B nothink | Gemma 31B think | Qwen3.8 nothink | Qwen3.8 think-low | Qwen4 think-low | Gemma 26B nothink | gpt-oss medium |
|---|---:|---:|---:|---:|---:|---:|---:|
| classification | 6.0 | **1.0** | 7.0 | 5.0 | 4.0 | 2.0 | 8.0 |
| correction (4 tasks) | **1.25** | 5.25 | 2.75 | 6.13 | 6.25 | 5.13 | 10.5 |
| extraction | **1.0** | 2.0 | 9.0 | 3.0 | 5.0 | 7.0 | 10.0 |
| morphology | 4.0 | **1.0** | 10.0 | 5.0 | 7.0 | 12.0 | 2.0 |
| retrieval (4 tasks) | 6.88 | 5.63 | 5.13 | 4.38 | 5.75 | 7.75 | **3.5** |
| reordering | 3.0 | **1.0** | 7.0 | 5.0 | 2.0 | 9.0 | 10.0 |
| claim verification | 4.0 | **1.0** | 2.5 | 9.5 | 9.5 | 5.0 | 9.5 |
| translation | 2.0 | **1.0** | 5.0 | 6.0 | 9.0 | 3.0 | 12.0 |

The family ranks of single tasks swing on differences inside the intervals: the period
classification top group spans 0.59–0.68 at ±0.10. The recommendation above weighs these
families by cost.

### Contemporary versus historical Czech

The mean rank within each period group is taken over 10 tasks with period metadata, in two
groups: historical (before 1945) and contemporary (from 1990).

| | Gemma 31B think | Gemma 31B nothink | Qwen3.8 nothink | Qwen3.8 think-low | Qwen4 think-low | Gemma 26B nothink | gpt-oss medium |
|---|---:|---:|---:|---:|---:|---:|---:|
| contemporary | **3.35** | 4.55 | 6.40 | 4.95 | 5.80 | 5.75 | 7.65 |
| historical | **3.55** | 5.25 | 4.75 | 5.90 | 5.15 | 6.00 | 7.60 |

* Every model is worse on historical text. For the leading configurations:
  * diacritics word accuracy drops from 0.95–0.97 to 0.85–0.93;
  * reordering drops from 0.78–0.84 to 0.67–0.80;
  * NER (Gemma 31B nothink) from 0.90 to 0.81.
* Qwen3.8 without thinking is relatively better on historical text: rank 4.75 there vs 6.40 on
  contemporary text.
* Gemma 31B is the most even across periods.
* EuroLLM loses most on historical reordering (0.75 → 0.55).

### Open-ended tasks (judge)

Judge `claude-sonnet-5.5`, 30 cases per task. The table shows the configurations of the
recommendation; all 13 are in the full report.

| task / property | metric | Gemma 31B nothink | Gemma 31B think | Gemma 26B think | Qwen3.8 nothink | Qwen3.8 think-low | Qwen4 think-low | Qwen4 think-high | gpt-oss medium | EuroLLM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| summary, fidelity | faithful (no unsupported claim) ↑ | 0.63 | 0.63 | **0.73** | 0.53 | 0.43 | 0.34* | 0.30 | 0.13 | 0.27 |
| | hallucinated claims ↓ | 0.077 | 0.068 | **0.041** | 0.074 | 0.103 | 0.114* | 0.116 | 0.221 | 0.148 |
| summary, completeness | omissions per summary ↓ | 3.1 | 3.0 | 2.9 | 2.6 | 2.6 | 2.0* | **1.8** | 2.7 | 3.1 |
| summary, language | errors / 100 words ↓ | 1.65 | 1.30 | 0.84 | 1.70 | 2.86 | 4.23* | 4.37 | 3.38 | **0.81** |
| summary, adherence | three sentences | 100 % | 100 % | 100 % | 100 % | 100 % | 90 % | 87 % | 93 % | 93 % |
| summary | words | 44 | 43 | 48 | 58 | 59 | 97 | 104 | 76 | 56 |
| modernization, fidelity | no meaning error ↑ | 0.23 | 0.17 | 0.07 | **0.43** | 0.13 | 0.07 | 0.10 | 0.00 | 0.00 |
| | meaning errors per text ↓ | 1.6 | 1.9 | 3.7 | **1.0** | 2.0 | 2.2 | 2.6 | 4.1 | 4.3 |
| modernization, task | archaisms left / 100 words ↓ | 4.2 | 2.3 | 1.2 | 4.4 | 1.3 | 1.9 | 1.5 | 1.8 | **0.4** |
| | unnecessary changes per text ↓ | 2.4 | 3.4 | 4.6 | **2.3** | 2.9 | 3.8 | 3.9 | 4.4 | 5.5 |
| modernization, language | errors / 100 words ↓ | 1.36 | 1.30 | 1.55 | **0.77** | 1.44 | 1.84 | 1.13 | 2.91 | 0.87 |
| modernization, adherence | length within bounds | 47 % | 60 % | 30 % | 97 % | 10 % | 100 % | 73 % | 100 % | 50 % |

\* Qwen4 think-low: one summary judgement stayed invalid after eight retries, so its summary
metrics are over 29 of 30 cases (the report marks it "incomplete"). The judge kept answering
the summary's description of the text ("the artist's name is missing in the excerpt") with a
supported claim without a quotation.

* The task trades fidelity against modernization. Models that change more (EuroLLM, Gemma 26B
  thinking, gpt-oss) leave fewer archaisms but introduce more meaning errors.
* Qwen3.8 and Gemma 31B without thinking preserve meaning best, but modernize too little.
* For teacher data fidelity matters more, so Qwen3.8 is recommended, with a prompt that asks for
  somewhat more modernization; that change should be re-checked with the judge.
* Gemma 31B fails the length bound in half of the cases because it prefixes a preamble ("Zde je
  mírně modernizovaná verze …", with LaTeX arrows). Qwen3.8 with thinking appends a table of
  changes.

### Judge reliability and favouritism check

The second judge, `gpt-6.2-sol`, judged the same 10 + 10 cases for every configuration
(`czech-bench judge-agreement`).

| metric | case-level agreement | rank correlation of configurations (13) |
|---|---|---:|
| modernization: no meaning error | 97 % same verdict | 0.82 |
| modernization: meaning errors per text | r = 0.81 | 0.91 |
| modernization: archaisms left | r = 0.74 | 1.00 |
| modernization: language errors | r = 0.60 | 0.47 |
| summary: faithful | 80 % same verdict | 0.15 |
| summary: hallucinated claims | r = 0.60 | 0.68 |
| summary: omissions | r = 0.28 | 0.24 |
| summary: language errors | r = 0.74 | 0.95 |

* **Robust across judges:** the modernization ranking, summary language quality and, less
  strongly, summary hallucination rate. The recommendations rest on these.
* **Not robust:** which configuration has more fully faithful summaries, and omissions. With
  10 cases the faithful rate of a configuration moves in steps of 0.1, and the second judge marks
  0.2–0.6 fewer summaries faithful for most configurations. Small differences there are not used.
* **Severity:** the second judge is stricter throughout. It finds 0.01–0.13 more hallucinated
  claims, 0.7–2.1 more archaisms per 100 words, and more meaning errors.
* **Favouritism:** the second judge shares a family with gpt-oss. For gpt-oss it adds the
  smallest hallucination increase (+0.01 / +0.02, against up to +0.13 for others) and leaves the
  faithful rate unchanged. That is at most a slight leniency, far from enough to move gpt-oss
  out of the bottom group under either judge.
* **The primary judge is Anthropic's,** and no candidate is from Anthropic.
* **Judge outputs are not training data.** They are not used as targets, only as evaluation.

### Manual inspection

The inspection used `teacher-inspect` (the cases with the largest score spread per task, for 7
configurations) and the judge samples (`judge/sonnet/*.sample.md`). About 40 cases and 30
judgements were read.

* **Judge annotations are mostly right, and strict.** In modernization it correctly flags
  invented or shifted forms:
  * "Neklamem se", a wrong form (gpt-oss);
  * "Neklamte se", a changed grammatical person (Qwen4);
  * "Ti muži" for "Ti páni", a meaning shift (gpt-oss);
  * modernized dialect quotations in a linguistic text, where the quotations are the subject.

  Borderline calls:
  * it marks "the author uses archaeological findings" as unsupported where the source
    mentions excavated walls;
  * it sometimes counts the same span as both an archaism and a language error.

  Neither changes the ordering, and both judges agree on it (above).
* **Language errors in reasoning-mode output are real.** The flagged spans include English or
  Chinese words inside Czech text ("s subsequentním přechodem", "15th-century nižší šlechty",
  "几乎"), Cyrillic look-alike letters ("vládcе", "poетickou") and misspelled names ("Jana
  Calcata"). These come from Qwen4 thinking-high, gpt-oss and Qwen3.8 thinking.
* **Gemma summaries are short and generic.** "The text analyses the historical architecture …"
  leaves out names and dates. That gives few claims, hence few hallucinations but more omissions.
  Qwen4 and gpt-oss summaries carry many more details and many more errors.
* **Reasoning loops on OCR correction.**
  * Gemma 26B with thinking truncated 41 of 80 OCR cases, and Qwen4 thinking-high 38 of 80.
    The traces end in repetition ("uběžně? No." dozens of times) or in endless
    reconsideration of one damaged word.
  * The truncations produce no answer, hence CER 0.52–0.54.
  * Without thinking the same models score 0.037–0.044.
* **Ranking.** Non-thinking models stop the ranked list after the clearly relevant items ("E,A",
  "E, A, D"), which is invalid. Thinking models return the full order.
* **NER and lemmatization.**
  * gpt-oss ends NER lines with two spaces (Markdown line breaks), so the entity is not verbatim
    and the case is invalid. It also extends spans ("pákistánský Nejvyšší soud").
  * Qwen3.8 without thinking drops words in lemmatization ("vloni"), which changes the word
    count and makes the case invalid.
  * Gemma 26B substituted a wrong lemma for a word.
* **Grounded answers.** Qwen4 answers in full sentences ("Blázen seděl na židli.") instead of the
  short answer ("Na židli"), hence its low QA score (0.63–0.70) despite correct content.
* **Qwen3.8 thinking** writes ASCII `"` instead of Czech „…“ in corrections, which raises OCR CER.
  It also adds explanations after the verdicts in claim verification.

### Licences

All evaluated models are released under **Apache 2.0**, so their outputs can be used as training
data:

* Gemma 4 is Apache 2.0, unlike the earlier Gemma terms;
* gpt-oss adds OpenAI's usage policy, which does not restrict training on outputs;
* Qwen3.8, Qwen4, EuroLLM and Qwen3-30B are plain Apache 2.0.

The judges (Claude Sonnet 5.5, GPT-6.2 sol) only evaluate. Their outputs are not used as
training data, which keeps clear of the providers' terms on training competing models.
NemoChonk's Mistral 5 Ecosystem licence would also allow this project's use (see Candidates).

### Limitations

* **Two benchmark format ambiguities lower strict scores of every model.** The benchmark is
  frozen, so they are reported here and flagged for bench-0.3.
  * `per_item_lines` (relevance labels): models write `[A]: relevantní`, which the strict parser
    rejects. Gemma, Qwen3.8 and Qwen4 without thinking get 0 % valid.
  * `verdict_with_evidence` (claim verification): models place the quotation before or after the
    `[id]` in other ways.

  The lenient table shows the skill apart from these: relevance F1 0.82–0.94 and claim
  verification ~1.0 for the leading models.
* **The samples are small.** There are 30 judged cases per task, 60–80 cases per reference task
  and one seed for the sampled (thinking) settings. Family ranks rest on one to four tasks.
* **The judge is not deterministic.** There is no temperature; a validation re-run moved summary
  detection by up to 0.1.
* **Prompts were not tuned.** Benchmark prompts were used as they are. Generation prompts for
  #7–#9 (shorter answers for Qwen4, no preambles for Gemma, more modernization for Qwen3.8) will
  change some of these results.
* **Not evaluated:** Mistral 5 Nano (NemoChonk), which needs Mistral's vLLM fork, and Command A+
  W4A4, which needs `cohere_melody`. Neither was installed in this round.
* **Throughput is from the benchmark mix.** The generation workload has longer outputs, so the
  absolute GPU-hours will differ; the ratios between configurations are the usable part.
* **Cost of this evaluation:**
  * about 13 GPU-hours of local inference;
  * about $21 on OpenRouter: judge validation $6.4, primary judge $9.7, second judge $3.6, and a
    discarded judge run $1.0 before the runner fix.

## Method

### Candidates and configurations

The shortlist of the issue, plus three models that fit the two GPUs and cover other families,
and a smaller reference. Every model was served locally with vLLM; nothing of the candidates ran
through a hosted API.

| model | type | licence | served with |
|---|---|---|---|
| Qwen/Qwen3.8-27B | dense, hybrid attention, thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| Qwen/Qwen4-35B-A3B | MoE (3B active), thinking levels | Apache 2.0 | vLLM 0.36 nightly (Qwen4 is not in the release), TP 2 |
| google/gemma-4-26B-A4B-it | MoE (4B active), thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| google/gemma-4-31B-it | dense, thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU (thinking: TP 2, see below) |
| openai/gpt-oss-120b | MoE (5B active), MXFP4, always reasons | Apache 2.0 (+ usage policy) | vLLM 0.35.0, 1 GPU |
| utter-project/EuroLLM-22B-Instruct-2512 | dense, European languages, no reasoning | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| Qwen/Qwen3-30B-A3B-Instruct-2507 | MoE (3B active), smaller reference, no reasoning | Apache 2.0 | vLLM 0.35.0, 1 GPU |

Not evaluated:

* **Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)**, downloaded. It needs Mistral's vLLM fork
  (the release has no implementation of the architecture); installing the fork was not done in
  this round. Its licence (Mistral 5 Ecosystem Open-Weight License) allows research and
  commercial use except a model-as-a-service business or organizations above $1B revenue.
* **Command A+ (command-a-plus-05-2026-w4a4)**, downloaded, Apache 2.0. Its W4A4 checkpoint and
  chat format need Cohere's `cohere_melody` package in the vLLM environment, which was not
  installed in this round.

Each model ran in its non-reasoning mode and in one or two reasoning settings
(`configs/teachers/<model>.<mode>.yaml`):

* **Non-reasoning** (`nothink`): greedy decoding (temperature 0, seed 0), thinking switched off
  in the chat template (`enable_thinking: false`, Qwen4 `reasoning_effort: off`). Output budget:
  the request's `max_output_tokens` (the benchmark budgets).
* **Reasoning**: the sampling recommended by each model card for its thinking mode (Qwen:
  temperature 1.0, top-p 0.95, top-k 20; Gemma: temperature 1.0, top-p 0.95, top-k 64; gpt-oss:
  temperature 1.0, top-p 1.0), seed 0, the request's budget **plus 16,384 tokens** for the
  reasoning. Levels: Qwen3.8 `low` (of low / medium / xhigh), Qwen4 `low` and `high` (the default),
  Gemma thinking on (no levels), gpt-oss `low` and `medium`. An answer that runs out of the budget
  is `truncated` and scored as produced (usually no answer at all).

The reasoning is recorded separately (`reasoning` of the runner records) and is never scored or
kept as a training target.

### Serving

`scripts/run_teachers.sh <model>` starts the server (`scripts/serve_vllm.sh`), runs every
configuration of the model through the runner, exports, scores and writes the judge requests.
Common settings: BF16 (gpt-oss: its MXFP4 weights), `--gpu-memory-utilization 0.92`,
`--max-num-seqs 256`, prefix caching on, text only (no vision encoder memory), offline weights
pinned to the snapshot recorded as `model_revision` in each config. Runner concurrency 128 per
server. GPUs: NVIDIA RTX PRO 6000 Blackwell (96 GB), one per server unless stated. The serving
configuration of each run is stored next to its results (`servers/<config>.json`).

Gemma 4 31B with thinking had only room for about 22 concurrent sequences on one GPU (its KV
cache is large) and averaged ~4,800 generated tokens per request; at ~340 tokens/s the run
would have taken over four hours. It was stopped after 42 requests and run again from scratch
with tensor parallelism 2, so that its throughput is measured under one serving configuration.

Setup issues found on the way (fixed in the script): the hybrid-attention Qwen models need
`--max-num-seqs` ≤ the number of their state-cache blocks (vLLM's default 1024 is too many);
gpt-oss JIT-compiles its MXFP4 kernels, which on these GPUs needs nvcc ≥ 12.8 (the CUDA 13
toolkit of the vLLM environment) and `ninja` on `PATH`.

### Benchmark, scoring and fixed subsets

All 1,095 requests of bench-0.2 (`czech-bench requests --version bench-0.2 --all`): 865 main
cases of 16 tasks and 230 format variants. No subset was used. Scoring follows
`docs/benchmark.md`: strict primary metric per task (an output that breaks the requested format
scores as empty), lenient score as a diagnostic, 95 % bootstrap intervals, breakdowns by period,
paired format robustness. The only cross-task summary is the mean rank over the 14
reference-based tasks (rank 1 = best, ties share the mean rank), also computed per task family
and per period group.

### Judge

The open-ended tasks (`sum.abstractive`, `hist.modernize`, 30 cases each) are judged with the
error-annotation protocol of `czech_bench/judge.py`.

* **Primary judge: `anthropic/claude-sonnet-5.5`** through OpenRouter
  (`configs/teachers/judge_sonnet.yaml`). No candidate is an Anthropic model, so the judge is
  independent of every evaluated family. No temperature (the model does not accept it) and no
  reasoning setting: through OpenRouter it returned no reasoning tokens with any setting, so
  none is claimed in the recorded settings.
* **Second judge: `openai/gpt-6.2-sol`** (reasoning effort medium,
  `configs/inference/openrouter_primary.yaml`) on a fixed subset of 10 + 10 cases
  (`czech-bench judge-subset`) of every configuration, for the favouritism check. It shares the
  family of gpt-oss, which is what the check looks for.
* **Validation** (`czech-bench judge-validation`, the 245 requests of the two judges used):

  | judge | detection (min over perturbation kinds) | false alarm (summary / modernization) | invalid judgements |
  |---|---|---|---|
  | claude-sonnet-5.5 | summary 0.84, modernization 1.00 | 0.03 / 0.00 | 2 of 245 (0.8 %) |
  | gpt-6.2-sol | summary 0.81, modernization 1.00 | 0.03 / 0.00 | 2 of 245 (0.8 %) |

  Both pass the acceptance thresholds (detection ≥ 0.8, false alarm ≤ 0.2, invalid < 2 %).
  Without a temperature the judge is not deterministic: a first validation run of the same
  judge gave summary detection 0.93–1.00 and a false-alarm rate of 0.17.
* The first validation run also found two defects of the validation tooling, fixed before the
  run reported above: the `dropped_sentence` perturbation left a stray "." behind (the judge
  correctly reported it as a language error, quoting "."), and a quotation consisting only of
  punctuation was rejected even where it occurs in the text. A punctuation-only quotation is now
  accepted only where it occurs; a placeholder („…“, quotation marks) is still invalid.
* Invalid or truncated judgements are re-run (`scripts/judge_teachers.sh`, at most three retry
  rounds, merged with `czech-infer export --later-wins`). Every judge result is complete except one
  summary judgement of qwen4-35b-a3b.think-low (see Results).

### Throughput and cost

Measured on the benchmark run itself: one server per configuration, runner concurrency 128, all
1,095 requests. *GPU-seconds per 1,000 requests* = wall time × GPUs / requests × 1,000, the
quantity that scales the generation budget. The benchmark mix (short answers, budgets of
48–2,480 tokens) is not the generation workload of #7–#9, so the numbers compare
configurations rather than predict the generation time.

### Runner fix found during the evaluation

With a server-side reasoning parser, Qwen's answers kept the two line breaks that separate
`</think>` from the answer in the chat format. A leading empty line broke every line-based answer
format (NER lines, highlighted sentences, verdict + quotations) and added characters to CER.
The runner now removes leading line breaks from the answer when the reasoning was split off
(`docs/inference.md`), and `czech-infer reparse` re-derived the affected runs from their stored
raw responses without regenerating (recorded in their `run.json`).

## Workflow

```bash
export CZECH_CORPUS_DATA=...; R=$CZECH_CORPUS_DATA/runs/teachers
uv run czech-bench requests --version bench-0.2 --all --out $R/requests.jsonl
uv run czech-bench judge-validation --version bench-0.2 --out $R/judge/validation.jsonl   # judge acceptance
uv run czech-bench judge-subset --version bench-0.2 --out $R/judge/second_judge_cases.txt
GPUS=6 PORT=8016 scripts/run_teachers.sh qwen3.8-27b             # per model: serve, run, export, score
OPENROUTER_API_KEY=... scripts/judge_teachers.sh                 # judge, retries, merge, second judge
uv run czech-bench teacher-report --run-dir $R --out $R/report.md --json $R/report.json
uv run czech-bench judge-agreement --version bench-0.2 --run-dir $R --a sonnet --b gpt --out $R/judge_agreement.json
uv run czech-bench teacher-inspect --version bench-0.2 --run-dir $R --per-task 3 --out $R/inspection.md
```

Outputs (internal storage, not committed; the inputs contain restricted texts): `runs/` (runner
records with reasoning), `predictions/`, `results/` (scores with judge metrics, per-case
results), `judge/`, `servers/`, `report.md`, `inspection.md`.
