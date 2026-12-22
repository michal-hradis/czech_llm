# Teacher selection (#6)

Which local models, in which settings, should generate the synthetic Czech training data
(#7–#9)? Every candidate configuration was run on the frozen benchmark **bench-0.2** (#4) with
the inference runner (#5), scored with the benchmark protocol, judged by a validated LLM judge on
the open-ended tasks, and costed on the GPUs that will run the generation. Two closed models
(GPT-6 Luna, Gemini 3.5 Flash-Lite, Claude Haiku 5.5) were run the same way as reference points.

## Recommendation

| task family (bench tasks) | teacher and setting | why | GPU-s / 1k req |
|---|---|---|---:|
| correction: diacritics, OCR, spelling, whitespace | **Gemma 4 31B IT, non-thinking** | best local family rank (5.5 of 22; only the closed Haiku 5.5, Gemini 3.5 Flash-Lite and GPT-6 Luna with reasoning are ahead, 3.5–4.0); Qwen3.8-27B non-thinking next; every local thinking setting is worse (reasoning loops on OCR, see below) | 238 |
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

* **One main teacher, Gemma 4 31B IT without thinking.**
  * It has the best mean rank of the affordable local settings: 7.25 of the 22 evaluated
    configurations, 95 % interval 6.64–8.64.
  * In the paired bootstrap it beats every other local configuration in ≥ 97 % of resamples,
    except its own thinking mode.
  * Its thinking mode ranks 6.54 and is ahead in 93 % of resamples, at 10.6× the GPU time.
  * The only configurations clearly better are the closed Gemini 3.5 Flash-Lite with reasoning
    (5.14) and, on the gold-reference tasks only, GPT-6 Luna with reasoning. GPT-6 Luna and
    Claude Haiku 5.5 with reasoning are level with it (7.57 / 7.89, not resolved). Both are reference
    points, not teachers (below).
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
  * Qwen4-35B-A3B. Thinking-low ranks 11.5 of 22, the best of its settings. It is fast for its size,
    but writes full-sentence answers, more language errors and long summaries.
  * gpt-oss-120b outside ranking. It is weak in Czech production: 2.0–3.4 language errors per
    100 words, NER lines with trailing Markdown spaces, misspelled names.
  * EuroLLM-22B. It ranks 17.9 of 22: weak on lemmatization, NER and QA format compliance,
    though its language in the judged tasks is among the cleanest.
  * Qwen3-30B-A3B (the reference). It ranks last.
  * Command A+ (W4A4, reasoning). It ranks 14.9 of 22. It is the slowest local configuration (4,421
    GPU-s per 1,000 requests on 2 GPUs) and makes the most meaning errors in modernization.
  * Mistral 5 Nano. It ranks 9.3 with high reasoning and 9.8 with low, evaluated through
    OpenRouter. Its quantized expert kernels do not run on these GPUs, and on the
    gold-reference tasks it is below Gemma 31B (10.6 vs 6.3).
* **Closed references.** GPT-6 Luna, Gemini 3.5 Flash-Lite and Claude Haiku 5.5, with reasoning,
  are among the strongest configurations and show the headroom above the local teachers. That is most visible in
  modernization and summary language quality, where Luna makes 3–5× fewer language errors than
  any local model. They were evaluated as reference points only: hosted outputs are not used as
  training data (Licences).
* **Generation-time filters**, derived from the failures seen below, are needed whichever
  teacher is used:
  * strict format validation with a retry;
  * removal of chat preambles ("Zde je mírně modernizovaná verze …", Markdown headings);
  * rejection of outputs that contain Cyrillic or CJK letters absent from the source (0.2–1.2 % of
    outputs of every model except EuroLLM and Qwen3-30B, mostly Cyrillic look-alike letters
    inside Czech words);
  * length checks on summaries and modernizations.
* **Reasoning traces are not kept as targets.** They are stored only in the runner records.
* **These are initial teacher configurations**, the starting point of the generation work in
  #23 and #8, not a final choice. Three recommendations are explicitly provisional:
  * **Ranking and relevance labels.** Before committing to gpt-oss-120b, test Gemma 4 31B with
    an explicit grade per candidate in structured output, check that every candidate is
    graded, and derive the ranking programmatically. Gemma's failure here is incomplete lists,
    not wrong judgements, so this may remove the need for a second model. To be done in #18 / #23.
  * **Modernization.** Qwen3.8 non-thinking is best on meaning preservation but leaves most
    archaisms; no setting is good on both. The choice depends on the modernization prompt and
    filters of the generation pipeline.
  * **Ambiguous formats** (the claim-verification verdict, the ranked lists) are measured here as
    the benchmark defines them. How much of the gap is the format and not the model belongs to
    the controlled format variant of #18.

## Results

All numbers: bench-0.2, all 1,095 requests per configuration, strict scoring unless stated.

* Full report, with every table per configuration and per task: [teachers_report.md](teachers_report.md),
  generated by `czech-bench teacher-report`.
* Per-case results and outputs: internal storage only.

### Quality versus cost

22 configurations:

* 14 local: 8 models, served with vLLM;
* 8 hosted on OpenRouter: Mistral 5 Nano, which cannot run on these GPUs (Candidates), and the
  closed references GPT-6 Luna, Gemini 3.5 Flash-Lite and Claude Haiku 5.5.

| configuration | where | mean rank (22) | 95 % interval | gold tasks only | lenient | truncated | completion tok / req | requests / hour | GPU-s / 1k req | $ / 1k req |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite.medium | API | 5.14 | 4.29–6.25 | 3.12 | 3.14 | 0.0 % | 1,477 | 26,163 | – | 3.81 |
| gemma-4-31b.think | 2 GPU | 6.54 | 5.29–7.50 | 6.50 | 6.86 | 0.9 % | 1,719 | 2,851 | 2,526 | – |
| gemma-4-31b.nothink | 1 GPU | 7.25 | 6.64–8.64 | 6.25 | 6.75 | 0.0 % | 119 | 15,123 | 238 | – |
| gpt-6-luna.medium | API | 7.57 | 7.11–8.93 | 3.50 | 6.79 | 0.0 % | 468 | 28,951 | – | 0.27 |
| claude-haiku-5.5.medium | API | 7.89 | 6.93–9.04 | 8.62 | 7.11 | 0.0 % | 773 | 28,827 | – | 0.44 |
| mistral-5-nano.high | API | 9.25 | 8.21–10.39 | 10.56 | 9.79 | 3.5 % | 2,880 | 10,344 | – | 0.45 |
| mistral-5-nano.low | API | 9.75 | 8.68–10.79 | 10.44 | 8.50 | 0.9 % | 1,316 | 21,783 | – | 0.22 |
| qwen3.8-27b.nothink | 1 GPU | 9.96 | 9.07–11.18 | 10.75 | 11.29 | 0.9 % | 122 | 20,583 | 175 | – |
| qwen3.8-27b.think-low | 1 GPU | 10.32 | 9.04–11.50 | 11.69 | 10.14 | 0.1 % | 1,313 | 2,362 | 1,524 | – |
| gemini-3.5-flash-lite.minimal | API | 10.39 | 9.18–11.68 | 7.81 | 9.82 | 0.0 % | 125 | 170,487 | – | 0.43 |
| gpt-6-luna.none | API | 10.71 | 9.57–11.57 | 7.12 | 11.00 | 0.0 % | 116 | 82,495 | – | 0.10 |
| gemma-4-26b-a4b.nothink | 1 GPU | 11.25 | 10.18–12.36 | 11.19 | 11.25 | 0.4 % | 127 | 68,281 | 53 | – |
| qwen4-35b-a3b.think-low | 2 GPU | 11.46 | 10.29–12.39 | 11.50 | 9.07 | 1.6 % | 1,051 | 11,195 | 643 | – |
| gemma-4-26b-a4b.think | 1 GPU | 11.68 | 9.82–12.36 | 14.06 | 11.18 | 5.0 % | 3,774 | 2,136 | 1,685 | – |
| claude-haiku-5.5.none | API | 13.14 | 12.36–14.14 | 12.38 | 15.29 | 7.3 % | 174 | 101,261 | – | 0.14 |
| gpt-oss-120b.medium | 1 GPU | 13.64 | 12.96–14.46 | 16.56 | 14.54 | 0.0 % | 964 | 10,108 | 356 | – |
| qwen4-35b-a3b.think-high | 2 GPU | 13.96 | 12.79–15.00 | 14.94 | 11.57 | 4.1 % | 1,898 | 7,463 | 965 | – |
| command-a-plus.think | 2 GPU | 14.86 | 13.93–15.36 | 17.25 | 16.93 | 0.1 % | 1,690 | 1,628 | 4,421 | – |
| qwen4-35b-a3b.nothink | 2 GPU | 15.43 | 14.57–16.11 | 14.88 | 16.36 | 3.1 % | 129 | 73,057 | 99 | – |
| gpt-oss-120b.low | 1 GPU | 16.39 | 15.50–17.11 | 17.88 | 17.29 | 0.0 % | 296 | 30,951 | 116 | – |
| eurollm-22b.nothink | 1 GPU | 17.93 | 17.04–18.32 | 18.00 | 19.21 | 5.4 % | 129 | 26,777 | 134 | – |
| qwen3-30b-a3b.nothink | 1 GPU | 18.46 | 17.96–18.89 | 18.00 | 19.14 | 1.9 % | 154 | 48,739 | 74 | – |

* **Mean rank** is over the 14 reference-based tasks, strict scoring; 1 is best.
* **95 % interval:** from the paired case bootstrap (Confidence intervals, below).
* **Gold tasks only:** the mean rank over the 8 tasks whose references were not made by LLM
  annotators. The six silver-reference tasks (NER, relevance, ranking, spans, grounded QA,
  claims) were drafted and checked by GPT-6.2 sol and Gemini 3.8 Flash, the families of two
  closed references. The gold rank is the fair comparison for those two: they rank 3.50 and 3.12
  there.
* **Requests / hour:** completed requests per hour of one server with its GPUs, at runner
  concurrency 128, on the benchmark mix. For hosted models it is measured at client concurrency
  32 and limited by the provider, not by hardware.
* **GPU-s / 1k req:** wall time × GPUs per 1,000 requests, on RTX PRO 6000 Blackwell (96 GB).
  At 238 GPU-s, Gemma 31B without thinking needs about 66 GPU-hours per million requests of this
  mix; its thinking mode needs about 700.
* **$ / 1k req:** OpenRouter's reported cost.
* **Pareto front** of mean rank against GPU time, local configurations only: Gemma 31B think,
  Gemma 31B nothink, Qwen3.8 nothink and Gemma 26B nothink.
* **No request failed** in any run.

### FP8 weights (checked in #8)

[RedHatAI/gemma-4-31B-it-FP8-block](https://huggingface.co/RedHatAI/gemma-4-31B-it-FP8-block)
(FP8 block-quantized weights, bf16 KV cache) was run on bench-0.2 with the same workflow,
config `gemma-4-31b-fp8.nothink`. It was added after this table, so the ranks below come from the
23-configuration report, in which every rank shifts slightly.

| | bf16 (`gemma-4-31b.nothink`) | FP8 (`gemma-4-31b-fp8.nothink`) |
|---|---:|---:|
| weights in GPU memory | 57.9 GiB | 30.6 GiB |
| KV cache at GPU_UTIL 0.92, one GPU | 25.5 GiB | 53.6 GiB (85k tokens) |
| requests / s (runner concurrency 128) | 4.20 | 7.63 |
| GPU-s / 1k requests | 238 | 131 |
| mean rank (23 configurations), 95 % interval | 7.50 (6.93–9.07) | 7.96 (7.21–9.36) |
| gold-reference tasks only | 6.44 | 7.38 |
| P(bf16 ranks ahead), paired bootstrap | | 73 % |

* **Quality:** the observed per-task differences are small relative to the reported 95 %
  confidence intervals. Small losses on
  spelling (edit F0.5 0.830 → 0.815), NER (0.862 → 0.854) and claim verification; gains on
  lemmatization (0.867 → 0.896 strict, fewer dropped words; lenient 0.931 vs 0.928) and relevant
  spans (0.897 → 0.928). Translation chrF 62.4 vs 62.3, OCR CER 0.025 vs 0.026.
* **Judge:** summaries faithful 0.63 vs 0.57 (30 items), hallucinated claims 0.077 vs 0.073,
  language errors 1.6 vs 1.2 per 100 words; modernization meaning preserved 0.23 vs 0.27, fewer
  unnecessary changes (2.4 vs 1.8). No consistent direction.
* **Throughput:** the observed 1.82× speed-up reflects this benchmark and serving configuration,
  with a larger KV cache (more sequences per batch) and FP8 matrix kernels on Blackwell.
  Actual generation throughput may differ with input and output lengths.
* **Conclusion:** FP8 achieves broadly comparable benchmark performance while providing
  1.82× higher throughput. These results justify selecting FP8 for the initial large-scale
  data generation experiments, although statistical non-inferiority has not been established.
  The bf16 model stays the reference.

### Confidence intervals

* **Per task.** Every task score has a 95 % percentile bootstrap interval over its main cases
  (1,000 resamples), listed in the full report.
  * Accuracies and F1 scores (40–80 cases per task): about ±0.04–0.12.
  * Translation: ±1.2–2.7 chrF.
  * Classification and claim verification are the widest (±0.10 / ±0.03–0.10).
* **Mean rank: paired bootstrap** (`rank_bootstrap` in `czech_bench/selection.py`). Each
  resample does three things:
  1. draws the main cases of every task with replacement, the same cases for every configuration;
  2. recomputes each task's strict primary metric exactly as `czech-bench score` does;
  3. re-ranks.

  The interval column of the table above comes from it. The full report adds, for every pair of
  the eight best configurations, the share of resamples in which one ranks better.
* **Resolved:**
  * Gemini 3.5 Flash-Lite medium is first in 94 % of resamples.
  * Gemma 31B nothink beats Mistral 5 Nano high in 98 % of resamples and every other local
    configuration in ≥ 99 %, except its own thinking mode.
* **Not resolved:**
  * Gemma 31B think vs nothink: 93 % for think.
  * Gemma 31B nothink vs GPT-6 Luna medium and vs Haiku 5.5 medium: 72 % / 70 %.
  * Luna medium vs Haiku medium: 50 %.
  * Qwen3.8 nothink vs think-low: 56 %.
  * Mistral 5 Nano high vs low: 73 %.
* **What the intervals cover.** They are case-sampling intervals only. The thinking settings
  were sampled once (seed 0), so sampling variance across seeds is not in them, and neither is
  judge variance.

### Per task family

Mean rank among the 22 configurations. Single-task families swing on differences inside the
intervals: the period-classification top group spans 0.65–0.79 at ±0.10. The recommendation
weighs the families by cost.

| family | Gemma 31B nothink | Gemma 31B think | Qwen3.8 nothink | Gemma 26B nothink | gpt-oss medium | Command A+ think | Mistral 5 Nano high (API) | Gemini 3.5 FL medium (API) | GPT-6 Luna medium (API) | Haiku 5.5 medium (API) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| classification | 10.0 | 4.0 | 12.0 | 5.0 | 13.5 | 19.0 | 13.5 | 1.0 | 2.0 | 20.0 |
| correction (4) | 5.5 | 10.5 | 8.0 | 10.9 | 18.8 | 17.8 | 11.0 | 3.8 | 4.0 | 3.5 |
| extraction | 2.0 | 4.0 | 14.0 | 12.0 | 17.0 | 19.0 | 3.0 | 1.0 | 5.0 | 6.0 |
| morphology | 9.0 | 3.0 | 19.0 | 21.0 | 7.0 | 15.0 | 2.0 | 5.0 | 1.0 | 13.0 |
| retrieval (4) | 11.4 | 8.6 | 9.2 | 12.2 | 6.2 | 10.8 | 6.4 | 10.0 | 14.1 | 4.8 |
| reordering | 6.0 | 1.0 | 13.0 | 15.0 | 16.0 | 18.0 | 17.0 | 3.0 | 2.0 | 10.0 |
| claim verification | 4.0 | 1.0 | 2.5 | 7.0 | 16.5 | 8.0 | 16.5 | 6.0 | 16.5 | 16.5 |
| translation | 3.0 | 2.0 | 10.0 | 5.0 | 21.0 | 15.0 | 8.0 | 1.0 | 7.0 | 12.0 |

### Contemporary versus historical Czech

The mean rank within each period group is taken over 10 tasks with period metadata, in two
groups: historical (before 1945) and contemporary (from 1990).

| | Gemma 31B nothink | Gemma 31B think | Qwen3.8 nothink | Gemma 26B nothink | gpt-oss medium | Command A+ think | Mistral 5 Nano high (API) | Gemini 3.5 FL medium (API) | GPT-6 Luna medium (API) | Haiku 5.5 medium (API) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contemporary | 8.20 | 5.75 | 10.85 | 9.55 | 13.15 | 14.00 | 10.45 | 5.70 | 10.15 | 9.40 |
| historical | 9.30 | 6.25 | 9.10 | 11.00 | 13.45 | 13.65 | 9.25 | 5.65 | 9.25 | 7.60 |

* Every model is worse on historical text. For the leading configurations:
  * diacritics word accuracy drops from 0.95–0.98 to 0.85–0.95;
  * reordering drops from 0.78–0.84 to 0.67–0.80;
  * NER (Gemma 31B nothink) drops from 0.90 to 0.81.
* Qwen3.8 without thinking is relatively better on historical text: rank 8.0 there vs 10.0 on
  contemporary text. Mistral 5 Nano high shows the same pattern, 8.2 vs 9.6.
* Gemma 31B and Gemini 3.5 Flash-Lite are the most even across periods.
* EuroLLM loses most on historical reordering (0.75 → 0.55).

### Open-ended tasks (judge)

Judge `claude-sonnet-5.5`, 30 cases per task. The table shows the configurations of the
recommendation; the added models follow below, and all 22 are in the full report.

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

The added configurations, with the same judge and cases. The best local value is shown for
comparison.

| task / property | metric | best local | Luna none | Luna medium | Gemini FL minimal | Gemini FL medium | Haiku none | Haiku medium | Mistral 5 Nano low | Mistral 5 Nano high | Command A+ think |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| summary, fidelity | faithful ↑ | 0.73 (Gemma 26B think) | **0.77** | 0.67 | 0.47 | 0.50 | 0.37 | 0.53 | 0.70 | 0.70 | 0.17 |
| | hallucinated claims ↓ | 0.041 (Gemma 26B think) | **0.035** | 0.053 | 0.091 | 0.077 | 0.092 | 0.072 | 0.037 | 0.052 | 0.153 |
| summary, completeness | omissions per summary ↓ | 1.8 (Qwen4 think-high) | 2.5 | 2.5 | 2.7 | 2.6 | 2.4 | 2.6 | 2.5 | 2.4 | 2.4 |
| summary, language | errors / 100 words ↓ | 0.81 (EuroLLM) | **0.40** | **0.40** | 1.39 | 0.65 | 1.17 | 1.09 | 1.31 | 1.43 | 1.89 |
| summary | words | | 44 | 44 | 53 | 54 | 50 | 57 | 49 | 53 | 75 |
| modernization, fidelity | no meaning error ↑ | 0.43 (Qwen3.8 nothink) | 0.23 | 0.40 | 0.17 | 0.17 | 0.27 | 0.30 | 0.13 | 0.20 | 0.03 |
| | meaning errors per text ↓ | 1.0 (Qwen3.8 nothink) | 1.7 | 1.1 | 1.4 | 1.6 | 2.3 | 1.6 | 2.7 | 2.1 | 4.6 |
| modernization, task | archaisms left / 100 words ↓ | 0.4 (EuroLLM) | 1.2 | 1.0 | 4.5 | 2.1 | 1.4 | 0.9 | 1.2 | 1.2 | 1.3 |
| | unnecessary changes per text ↓ | 2.3 (Qwen3.8 nothink) | 4.5 | 3.6 | **1.4** | 2.1 | 4.4 | 4.2 | 4.6 | 4.2 | 5.6 |
| modernization, language | errors / 100 words ↓ | 0.77 (Qwen3.8 nothink) | 0.70 | **0.28** | 0.96 | 0.73 | 0.62 | 0.84 | 1.15 | 1.33 | 1.25 |
| modernization, adherence | length within bounds | | 100 % | 100 % | 60 % | 57 % | 100 % | 100 % | 100 % | 100 % | 100 % |

* **GPT-6 Luna writes the cleanest Czech of all 22 configurations.** It makes 0.3–0.4 language
  errors per 100 words, against 0.8 for the best local model.
* **Luna with reasoning is the only configuration that preserves meaning about as well as
  Qwen3.8 while modernizing far more:** 1.0 archaisms left per 100 words against Qwen3.8's 4.4.
* **Luna also has the most faithful summaries** (0.77, without reasoning).
* **Mistral 5 Nano summarizes faithfully** (0.70, hallucination 0.04–0.05), but its language
  errors are at the level of the local models.
* **Claude Haiku 5.5 is in the middle of the closed references on both judged tasks.** Its
  scores come from a judge of its own family (Judge reliability, below).
* **Command A+ is the weakest in both judged tasks.**

### Judge reliability and favouritism check

The second judge, `gpt-6.2-sol`, judged the same 10 + 10 cases for every configuration
(`czech-bench judge-agreement`, 220 judgements per task).

| metric | case-level agreement | rank correlation of configurations (22) |
|---|---|---:|
| modernization: no meaning error | 92 % same verdict | 0.44 |
| modernization: meaning errors per text | r = 0.76 | 0.90 |
| modernization: archaisms left | r = 0.70 | 0.68 |
| modernization: language errors | r = 0.60 | 0.83 |
| summary: faithful | 74 % same verdict | 0.46 |
| summary: hallucinated claims | r = 0.62 | 0.81 |
| summary: omissions | r = 0.28 | 0.34 |
| summary: language errors | r = 0.75 | 0.89 |

* **Robust across judges:** the counted metrics (meaning errors, language errors, hallucinated
  claims), with rank correlations 0.81–0.90. The recommendations rest on these.
* **Not robust:**
  * the binary verdicts ("no meaning error", "faithful"): with 10 cases a configuration's rate
    moves in steps of 0.1;
  * omissions.

  Small differences there are not used.
* **Severity:** the second judge is stricter on most configurations. It finds 0.01–0.13 more
  hallucinated claims and more archaisms, and marks up to 0.6 fewer summaries faithful.
* **Favouritism.** The second judge shares a family with gpt-oss and GPT-6 Luna, and the
  benchmark's silver annotators include Gemini 3.8 Flash.
  * Toward the GPT family the second judge is slightly milder. It adds +0.01–0.04 hallucinated
    claims, against a typical +0.07 for the others, and finds fewer meaning errors in Luna's
    modernizations than Sonnet does (−0.1 / −0.4, where most configurations get more).
  * It is also milder on Gemini's meaning errors (−0.2 / −0.5).
  * **Claude Haiku 5.5 shares a family with the primary judge** (Claude Sonnet 5.5), and the
    judges were kept unchanged. On Haiku the second judge finds the same or fewer meaning
    errors than Sonnet (−0.9 / −0.1, against a median +0.3 for the others), the usual extra
    hallucinated claims (+0.06 / +0.09, median +0.07), and marks 0.3–0.4 fewer summaries
    faithful (others 0–0.6). That shows no sign of Sonnet being lenient on Haiku, but 10 cases
    cannot rule out a small effect.
  * Such relations are inherent in the setup. Benchmark sources, annotators, judges and models
    may share training data or lineage in ways we cannot see, so judge differences between
    closely ranked configurations should not be over-read.
  * Neither moves a conclusion. gpt-oss stays in the bottom group under both judges, and the
    numbers in this report are the primary judge's, which belongs to no evaluated family.
* **The primary judge is Anthropic's,** and no evaluated model is from Anthropic.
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

The local candidates are released under **Apache 2.0**, so their outputs can be used as training
data:

* Gemma 4 is Apache 2.0, unlike the earlier Gemma terms;
* gpt-oss adds OpenAI's usage policy, which does not restrict training on outputs;
* Qwen3.8, Qwen4, EuroLLM, Qwen3-30B and Command A+ are plain Apache 2.0.

Mistral 5 Nano's open weights carry the Mistral 5 Ecosystem Open-Weight License. It allows
research and commercial use except a model-as-a-service business or organizations above $1B
revenue, which would cover this project's use if the model is ever served locally.

The closed references (GPT-6 Luna, Gemini 3.5 Flash-Lite, Claude Haiku 5.5) and the judges (Claude Sonnet 5.5,
GPT-6.2 sol) are used only for evaluation. Their outputs are not training data, which keeps clear
of the providers' terms on training competing models.

### Limitations

* **Two benchmark format ambiguities lower strict scores of every model.** The benchmark is
  frozen, so they are reported here and flagged for bench-0.3.
  * `per_item_lines` (relevance labels): models write `[A]: relevantní`, which the strict parser
    rejects. Gemma, Qwen3.8 and Qwen4 without thinking get 0 % valid.
  * `verdict_with_evidence` (claim verification): models place the quotation before or after the
    `[id]` in other ways.

  The lenient table shows the skill apart from these: relevance F1 0.82–0.94 and claim
  verification ~1.0 for the leading models.
* **Silver references favour the annotator families.** Six of the 14 reference tasks have
  references drafted and checked by GPT-6.2 sol and Gemini 3.8 Flash. GPT-6 Luna and Gemini 3.5
  Flash-Lite should therefore be compared on the gold-reference rank.
* **The samples are small.**
  * There are 30 judged cases per task and 40–80 cases per reference task.
  * The sampled (thinking) settings ran with one seed only.
  * Family ranks rest on one to four tasks.

  The intervals (Confidence intervals) cover case sampling only.
* **The judge is not deterministic.** There is no temperature; a validation re-run moved summary
  detection by up to 0.1.
* **Prompts were not tuned.** Benchmark prompts were used as they are. Generation prompts for
  #7–#9 (shorter answers for Qwen4, no preambles for Gemma, more modernization for Qwen3.8) will
  change some of these results.
* **Mistral 5 Nano is measured hosted, not locally.** Mistral's vLLM fork (installed in
  `vllm-nemochonk-venv`, commit 16916ca) has MXFP4 expert kernels only for SM90 / SM100 / SM103,
  and stops on the SM120 RTX PRO 6000 ("ML5 MXFP4 CuTe experts: kernel does not support current
  device"). Its OpenRouter provider's quantization and serving are unknown, and there is no local
  throughput number.
* **Command A+ was evaluated with reasoning only.** It has no working non-reasoning mode here.
  * Through the melody renderer, which the W4A4 card requires, vLLM ignores every switch:
    `reasoning: false`, `reasoning_effort: none`, `reasoning_type: disabled` and
    `thinking: {type: disabled}`.
  * With the plain Hugging Face template (`--tokenizer-mode hf`) the empty thinking block is
    rendered correctly, but the model still writes its reasoning before closing the block and
    answering.

  A "non-reasoning" run was therefore reasoning under a too-small budget (95 % truncated). It
  was discarded.
* **Throughput is from the benchmark mix.** The generation workload has longer outputs, so the
  absolute GPU-hours will differ; the ratios between configurations are the usable part.
  Hosted requests per hour depend on the provider and the account limits.
* **Cost of this evaluation:**
  * about 16 GPU-hours of local inference;
  * about $36 on OpenRouter:

    | item | cost |
    |---|---:|
    | judge validation | $6.4 |
    | primary judge, 22 configurations | $15.7 |
    | second judge | $5.3 |
    | hosted benchmark runs | $6.4 |
    | discarded judge run before the runner fix | $1.0 |

## Method

### Candidates and configurations

The candidates are the issue's shortlist, three more models that fit the GPUs and cover other
families, Command A+, and a smaller reference. All were served locally with vLLM, except Mistral
5 Nano, which ran through OpenRouter (below). Two closed models were added as reference points.

| model | type | licence | served with |
|---|---|---|---|
| Qwen/Qwen3.8-27B | dense, hybrid attention, thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| Qwen/Qwen4-35B-A3B | MoE (3B active), thinking levels | Apache 2.0 | vLLM 0.36 nightly (Qwen4 is not in the release), TP 2 |
| google/gemma-4-26B-A4B-it | MoE (4B active), thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| google/gemma-4-31B-it | dense, thinking switch | Apache 2.0 | vLLM 0.35.0, 1 GPU (thinking: TP 2, see below) |
| openai/gpt-oss-120b | MoE (5B active), MXFP4, always reasons | Apache 2.0 (+ usage policy) | vLLM 0.35.0, 1 GPU |
| utter-project/EuroLLM-22B-Instruct-2512 | dense, European languages, no reasoning | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| Qwen/Qwen3-30B-A3B-Instruct-2507 | MoE (3B active), smaller reference, no reasoning | Apache 2.0 | vLLM 0.35.0, 1 GPU |
| CohereLabs/command-a-plus-05-2026-w4a4 | MoE (25B active, 218B), NVFP4 experts, reasons | Apache 2.0 | vLLM 0.35.0 + `cohere_melody` 0.15.3, TP 2 |
| mistralai/mistral-5-nano (open weights NemoChonk-Nano-95B-A7B-Preview) | MoE (6.7B active), MXFP4, always reasons (low / high / max) | Mistral 5 Ecosystem | **OpenRouter** (the fork's kernels do not run on SM120, see Limitations) |
| openai/gpt-6-luna | closed reference, reasoning levels none … max | proprietary | OpenRouter |
| anthropic/claude-haiku-5.5 | closed reference, reasoning levels none … max; same family as the primary judge | proprietary | OpenRouter |
| google/gemini-3.5-flash-lite | closed reference ("small fast Gemini"), reasoning minimal … high | proprietary | OpenRouter |

Configurations of the added models:

* **Command A+:** `think` only, with the model card's sampling (temperature 0.9, top-p 0.95,
  repetition penalty 1.04, +16,384 tokens). Its non-reasoning mode does not work (Limitations).
* **Mistral 5 Nano:** `low` and `high` reasoning. Top-p 1.0, +16,384 tokens; the recommended
  temperature 1.0 is not accepted through OpenRouter.
* **GPT-6 Luna:** `none` and `medium` (the default). No temperature setting is accepted.
* **Gemini 3.5 Flash-Lite:** `minimal` (the default, temperature 0) and `medium`.
* **Claude Haiku 5.5:** `none` and `medium`. Neither temperature nor seed is accepted. Without
  reasoning it often writes its reasoning into the answer and runs out of the short benchmark
  budgets (7.3 % truncated, mostly reordering and lemmatization).

The hosted runs use `scripts/run_hosted_references.sh` with client concurrency 32 and seed 0.
They are scored and judged exactly like the local ones. Benchmark texts sent to OpenRouter are
the ones the benchmark's silver references were already made from through the same API.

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
`--max-num-seqs 256`, prefix caching on, text only (no vision encoder memory), offline weights.
Runner concurrency 128 per server. GPUs: NVIDIA RTX PRO 6000 Blackwell (96 GB), one per server
unless stated.

* **Revisions.** Every configuration of a server must name the same model and `model_revision`,
  and that revision is passed to vLLM (`--revision`), so the served snapshot is the recorded one
  (`czech_bench/serving.py`).
* **Serving records.** `servers/<config>.json` holds the serving record of each run: model,
  revision, vLLM version, GPUs, tensor parallelism, context length and arguments. A repeated or
  resumed invocation never rewrites the record of a finished run: finished configurations are
  skipped. A partial run is resumed only by a compatible server (same model, revision, vLLM
  version, tensor parallelism, GPU type and arguments), and is refused otherwise. Each
  invocation writes its own temporary record, so parallel servers share nothing.
* **Checked for the runs reported here.** Revision enforcement was added after the runs. For each
  run, the server log covering its start was checked against the recorded GPUs and tensor
  parallelism and against the snapshot loaded. All 14 local runs match, and each served model has
  exactly one snapshot in the cache, the configured one. For example, Gemma 31B non-thinking
  ran on 1 GPU and thinking on 2, and Qwen4 ran on 2.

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
* **Validation.** The acceptance test of `docs/benchmark.md` (#20, `czech-bench
  judge-validation`) was run on the 245 summary and modernization requests:

  | judge | detection (min over perturbation kinds) | false alarm (summary / modernization) | invalid judgements |
  |---|---|---|---|
  | claude-sonnet-5.5 | summary 0.84, modernization 1.00 | 0.03 / 0.00 | 2 of 245 (0.8 %) |
  | gpt-6.2-sol | summary 0.83, modernization 0.96 | 0.03 / 0.00 | 0 of 245 |

  Both pass the acceptance thresholds (detection ≥ 0.8, false alarm ≤ 0.2, invalid < 2 %).
  * The GPT-6.2 sol row is #20's committed run (`benchmark/bench-0.2/judge_validation.json`, where
    it is the primary judge).
  * The Sonnet row was computed on the same requests (identical hash) with #20's final parser.
    Its acceptance result, with hashes and no texts, is in
    `benchmark/bench-0.2/teacher_selection.json`.
  * Without a temperature the judge is not deterministic: a first validation run of Sonnet gave
    summary detection 0.93–1.00 and a false-alarm rate of 0.17.
* This work and #20 found the same two defects of the validation tooling, and #20's fixes are
  the ones in use:
  * the `dropped_sentence` perturbation left a stray "." behind;
  * a quotation made only of punctuation was rejected even where it occurs in the text.

  After merging #20 all 22 configurations were judge-scored again with its parser. The judge
  requests were byte-identical, and no number in the report changed.
* Invalid or truncated judgements are re-run (`scripts/judge_teachers.sh`, `RETRIES` rounds,
  default 3, merged with `czech-infer export --later-wins`). The judgements are exported and
  scored after every round, the last one included. Some configurations needed extra manual
  rounds; all were scored again from all their rounds after the merge (above). Every judge result is complete except one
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
GPUS=3,6 PORT=8016 scripts/run_teachers.sh command-a-plus         # needs cohere_melody in vllm-venv
OPENROUTER_API_KEY=... scripts/run_hosted_references.sh mistral-5-nano.low gpt-6-luna.medium   # hosted, no server
OPENROUTER_API_KEY=... scripts/judge_teachers.sh                 # judge, retries, merge, second judge
uv run czech-bench teacher-report --run-dir $R --out $R/report.md --json $R/report.json
uv run czech-bench judge-agreement --version bench-0.2 --run-dir $R --a sonnet --b gpt --out $R/judge_agreement.json
uv run czech-bench teacher-inspect --version bench-0.2 --run-dir $R --per-task 3 --out $R/inspection.md
cp $R/report.md docs/teachers_report.md
uv run czech-bench teacher-manifest --run-dir $R --report docs/teachers_report.md --date 2026-12-21 \
    --acceptance $R/judge/validation_report.sonnet.json --acceptance-requests $R/judge/validation_sum_mod.jsonl \
    --acceptance-judgements $R/judge/validation.sonnet.jsonl --out benchmark/bench-0.2/teacher_selection.json
```

Outputs (internal storage, not committed; the inputs contain restricted texts): `runs/` (runner
records with reasoning), `predictions/`, `results/` (scores with judge metrics, per-case
results), `judge/`, `servers/`, `report.md`, `inspection.md`.

The committed, text-free record of the runs is `benchmark/bench-0.2/teacher_selection.json`
(analogous to #20's `judge_validation.json`). It holds:
* the hashes of the requests, of every configuration's predictions, scores, per-case results,
  judge requests and judgements, and of the committed report;
* every configuration's runner settings, run fingerprint, sessions and serving record;
* validity, token, throughput and cost statistics;
* the judge configurations and the primary judge's acceptance result.
