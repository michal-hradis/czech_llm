## Per route and teacher

first-ok: accepted at the first attempt of every part; acc: accepted after at most 3 attempts; req/inst: requests per instance (parts and retries); judged: mean overall score of the accepted targets (1-5) with a 95 % bootstrap interval; usable: share of judged accepted targets the judge would keep; yield: usable accepted targets per instance (rejected = 0); tok: prompt / completion tokens per instance (all attempts); $/1k usable: OpenRouter cost per 1,000 usable accepted targets.

| route | teacher | n | first-ok | acc | req/inst | judged overall | usable | yield | tok in/out | $/1k inst | $/1k usable |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `cls.topic` | gemma-31b-or | 30 | 100% | 100% | 1.00 | 4.54 [4.23, 4.81] | 96% | 96% | 451 / 9 | 0.051 | 0.053 |
| `cls.topic` | gemma-26b-or | 30 | 83% | 97% | 1.20 | 4.44 [4.04, 4.76] | 88% | 85% | 573 / 11 | 0.032 | 0.038 |
| `cls.topic` | qwen-27b-or | 30 | 100% | 100% | 1.00 | 4.54 [4.27, 4.77] | 96% | 96% | 452 / 16 | 0.084 | 0.087 |
| `ext.atomic_claims` | gemma-31b-or | 30 | 77% | 100% | 1.23 | 3.43 [3.13, 3.73] | 57% | 57% | 1,813 / 1,602 | 0.759 | 1.339 |
| `ext.atomic_claims` | gemma-26b-or | 30 | 63% | 100% | 1.37 | 2.87 [2.53, 3.17] | 27% | 27% | 2,144 / 1,559 | 0.426 | 1.598 |
| `ext.atomic_claims` | qwen-27b-or | 30 | 93% | 100% | 1.07 | 3.23 [2.87, 3.60] | 43% | 43% | 1,261 / 1,690 | 2.804 | 6.471 |
| `ext.events` | gemma-31b-or | 30 | 77% | 93% | 1.30 | 3.29 [2.82, 3.71] | 43% | 40% | 1,123 / 297 | 0.203 | 0.506 |
| `ext.events` | gemma-26b-or | 30 | 63% | 83% | 1.57 | 3.36 [2.96, 3.76] | 48% | 40% | 1,600 / 617 | 0.191 | 0.478 |
| `ext.events` | qwen-27b-or | 30 | 60% | 93% | 1.47 | 3.64 [3.29, 4.04] | 57% | 53% | 1,423 / 631 | 1.205 | 2.259 |
| `ext.ner` | gemma-31b-or | 31 | 90% | 97% | 1.13 | 4.14 [3.76, 4.48] | 76% | 73% | 950 / 256 | 0.193 | 0.263 |
| `ext.ner` | gemma-26b-or | 31 | 81% | 94% | 1.26 | 3.89 [3.50, 4.32] | 61% | 57% | 1,113 / 271 | 0.097 | 0.171 |
| `ext.ner` | qwen-27b-or | 31 | 81% | 97% | 1.26 | 3.83 [3.38, 4.24] | 69% | 67% | 1,094 / 329 | 0.682 | 1.023 |
| `ext.relations` | gemma-31b-or | 30 | 93% | 97% | 1.10 | 3.88 [3.48, 4.24] | 68% | 65% | 816 / 80 | 0.126 | 0.192 |
| `ext.relations` | gemma-26b-or | 30 | 80% | 93% | 1.27 | 3.42 [2.92, 3.96] | 54% | 50% | 968 / 114 | 0.071 | 0.143 |
| `ext.relations` | qwen-27b-or | 30 | 80% | 93% | 1.30 | 3.40 [2.96, 3.84] | 56% | 52% | 959 / 108 | 0.281 | 0.542 |
| `gen.question_for_answer` | gemma-31b-or | 30 | 73% | 93% | 1.37 | 3.43 [2.93, 3.89] | 64% | 60% | 571 / 48 | 0.070 | 0.116 |
| `gen.question_for_answer` | gemma-26b-or | 30 | 77% | 93% | 1.30 | 3.21 [2.71, 3.68] | 50% | 47% | 524 / 46 | 0.033 | 0.071 |
| `gen.question_for_answer` | qwen-27b-or | 30 | 77% | 93% | 1.33 | 3.18 [2.71, 3.64] | 64% | 60% | 543 / 61 | 0.163 | 0.272 |
| `hist.modernize` | gemma-31b-or | 30 | 97% | 100% | 1.03 | 3.03 [2.67, 3.43] | 37% | 37% | 484 / 242 | 0.138 | 0.377 |
| `hist.modernize` | gemma-26b-or | 30 | 97% | 100% | 1.03 | 2.37 [2.10, 2.63] | 10% | 10% | 484 / 243 | 0.081 | 0.805 |
| `hist.modernize` | qwen-27b-or | 30 | 100% | 100% | 1.00 | 3.43 [3.03, 3.80] | 53% | 53% | 458 / 221 | 0.408 | 0.765 |
| `ret.grounded_answer` | gemma-31b-or | 23 | 91% | 100% | 1.09 | 4.13 [3.83, 4.43] | 87% | 87% | 951 / 54 | 0.123 | 0.142 |
| `ret.grounded_answer` | gemma-26b-or | 23 | 96% | 100% | 1.04 | 3.65 [3.26, 4.00] | 74% | 74% | 909 / 53 | 0.053 | 0.071 |
| `ret.grounded_answer` | qwen-27b-or | 23 | 96% | 96% | 1.09 | 4.09 [3.68, 4.45] | 86% | 83% | 980 / 75 | 0.259 | 0.313 |
| `ret.query_generate` | gemma-31b-or | 29 | 83% | 93% | 1.24 | 3.11 [2.78, 3.44] | 44% | 41% | 1,541 / 868 | 0.453 | 1.096 |
| `ret.query_generate` | gemma-26b-or | 29 | 76% | 90% | 1.38 | 2.73 [2.46, 3.04] | 19% | 17% | 1,851 / 972 | 0.292 | 1.692 |
| `ret.query_generate` | qwen-27b-or | 29 | 93% | 100% | 1.07 | 2.76 [2.48, 3.07] | 31% | 31% | 1,200 / 805 | 1.450 | 4.673 |
| `ret.relevance_classify` | gemma-31b-or | 23 | 100% | 100% | 4.61 | 4.74 [4.48, 4.91] | 96% | 96% | 1,802 / 179 | 0.248 | 0.259 |
| `ret.relevance_classify` | gemma-26b-or | 23 | 100% | 100% | 4.61 | 4.74 [4.43, 4.96] | 96% | 96% | 1,806 / 198 | 0.128 | 0.134 |
| `ret.relevance_classify` | qwen-27b-or | 23 | 96% | 100% | 4.65 | 4.83 [4.65, 4.96] | 100% | 100% | 1,836 / 198 | 0.542 | 0.542 |
| `rw.paraphrase` | gemma-31b-or | 30 | 97% | 97% | 1.07 | 3.31 [2.93, 3.69] | 48% | 47% | 358 / 142 | 0.089 | 0.190 |
| `rw.paraphrase` | gemma-26b-or | 30 | 90% | 97% | 1.13 | 2.97 [2.62, 3.34] | 34% | 33% | 408 / 161 | 0.053 | 0.160 |
| `rw.paraphrase` | qwen-27b-or | 30 | 87% | 97% | 1.17 | 3.28 [2.93, 3.62] | 41% | 40% | 442 / 173 | 0.330 | 0.825 |
| `rw.simplify` | gemma-31b-or | 30 | 97% | 100% | 1.03 | 3.33 [3.07, 3.60] | 50% | 50% | 423 / 224 | 0.116 | 0.233 |
| `rw.simplify` | gemma-26b-or | 30 | 80% | 97% | 1.23 | 3.07 [2.76, 3.38] | 41% | 40% | 583 / 282 | 0.087 | 0.218 |
| `rw.simplify` | qwen-27b-or | 30 | 80% | 100% | 1.20 | 3.07 [2.77, 3.37] | 20% | 20% | 607 / 324 | 0.580 | 2.902 |
| `sum.abstractive` | gemma-31b-or | 30 | 100% | 100% | 1.00 | 3.33 [3.10, 3.57] | 53% | 53% | 652 / 101 | 0.108 | 0.202 |
| `sum.abstractive` | gemma-26b-or | 30 | 100% | 100% | 1.00 | 3.07 [2.70, 3.40] | 47% | 47% | 651 / 102 | 0.055 | 0.118 |
| `sum.abstractive` | qwen-27b-or | 30 | 83% | 87% | 1.30 | 3.23 [2.96, 3.50] | 38% | 33% | 906 / 161 | 0.363 | 1.088 |
| `tr.translate` | gemma-31b-or | 30 | 100% | 100% | 1.00 | 4.03 [3.77, 4.27] | 83% | 83% | 523 / 291 | 0.149 | 0.179 |
| `tr.translate` | gemma-26b-or | 30 | 100% | 100% | 1.00 | 3.33 [3.07, 3.57] | 50% | 50% | 524 / 292 | 0.085 | 0.171 |
| `tr.translate` | qwen-27b-or | 30 | 97% | 100% | 1.03 | 3.70 [3.40, 4.00] | 63% | 63% | 576 / 313 | 0.582 | 0.920 |

## Paired differences against the baseline (Gemma 4 31B, OpenRouter)

Δ overall: mean difference of the judged overall score on the cases where both teachers have an accepted, judged target; Δ yield: mean difference of usable-accepted (1/0) over all cases judged or rejected for both. 95 % paired bootstrap intervals; an interval excluding 0 is marked *.

| route | gemma-26b-or: Δ overall | gemma-26b-or: Δ yield | qwen-27b-or: Δ overall | qwen-27b-or: Δ yield |
|---|---|---|---|---|
| `cls.topic` | -0.12 [-0.32, 0.00] (n=25) | -0.12 [-0.27, 0.00] (n=26) | 0.00 [-0.27, 0.31] (n=26) | 0.00 [-0.12, 0.12] (n=26) |
| `ext.atomic_claims` | -0.57 [-0.97, -0.17]* (n=30) | -0.30 [-0.57, -0.03]* (n=30) | -0.20 [-0.63, 0.27] (n=30) | -0.13 [-0.40, 0.13] (n=30) |
| `ext.events` | 0.00 [-0.40, 0.44] (n=25) | 0.00 [-0.20, 0.20] (n=30) | 0.33 [-0.11, 0.78] (n=27) | 0.13 [-0.07, 0.33] (n=30) |
| `ext.ner` | -0.15 [-0.56, 0.26] (n=27) | -0.17 [-0.37, 0.03] (n=30) | -0.29 [-0.82, 0.25] (n=28) | -0.07 [-0.27, 0.13] (n=30) |
| `ext.relations` | -0.43 [-0.91, 0.00] (n=23) | -0.15 [-0.35, 0.04] (n=26) | -0.54 [-1.00, -0.08]* (n=24) | -0.12 [-0.31, 0.08] (n=26) |
| `gen.question_for_answer` | -0.26 [-0.63, 0.11] (n=27) | -0.13 [-0.30, 0.00] (n=30) | -0.19 [-0.52, 0.19] (n=27) | 0.00 [-0.17, 0.17] (n=30) |
| `hist.modernize` | -0.67 [-1.10, -0.23]* (n=30) | -0.27 [-0.43, -0.10]* (n=30) | 0.40 [-0.17, 0.97] (n=30) | 0.17 [-0.10, 0.43] (n=30) |
| `ret.grounded_answer` | -0.48 [-0.87, -0.09]* (n=23) | -0.13 [-0.30, 0.04] (n=23) | -0.05 [-0.50, 0.27] (n=22) | -0.04 [-0.17, 0.09] (n=23) |
| `ret.query_generate` | -0.46 [-0.92, -0.04]* (n=24) | -0.24 [-0.45, -0.03]* (n=29) | -0.41 [-0.74, -0.04]* (n=27) | -0.10 [-0.34, 0.14] (n=29) |
| `ret.relevance_classify` | 0.00 [-0.26, 0.26] (n=23) | 0.00 [-0.13, 0.13] (n=23) | 0.09 [0.00, 0.26] (n=23) | 0.04 [0.00, 0.13] (n=23) |
| `rw.paraphrase` | -0.29 [-0.68, 0.11] (n=28) | -0.13 [-0.37, 0.10] (n=30) | -0.11 [-0.57, 0.32] (n=28) | -0.07 [-0.30, 0.17] (n=30) |
| `rw.simplify` | -0.28 [-0.69, 0.14] (n=29) | -0.10 [-0.30, 0.10] (n=30) | -0.27 [-0.57, 0.03] (n=30) | -0.30 [-0.50, -0.10]* (n=30) |
| `sum.abstractive` | -0.27 [-0.70, 0.17] (n=30) | -0.07 [-0.30, 0.17] (n=30) | -0.04 [-0.42, 0.35] (n=26) | -0.20 [-0.47, 0.07] (n=30) |
| `tr.translate` | -0.70 [-0.97, -0.43]* (n=30) | -0.33 [-0.53, -0.13]* (n=30) | -0.33 [-0.70, 0.07] (n=30) | -0.20 [-0.43, 0.03] (n=30) |
| **all routes (pooled cases)** | -0.34 [-0.45, -0.24]* (n=374) | -0.16 [-0.21, -0.10]* (n=397) | -0.11 [-0.22, -0.00]* (n=378) | -0.07 [-0.12, -0.01]* (n=397) |

## Overall per teacher (all routes)

| teacher | first-ok | accepted | grounding | completeness | conventions | czech | adherence | overall | usable | cost $ | instances |
|---|---:|---:|---|---|---|---|---|---|---:|---:|---:|
| gemma-31b-or | 90.9% | 97.8% | 4.12 [4.01, 4.21] | 4.15 [4.07, 4.24] | 3.86 [3.76, 3.96] | 3.69 [3.56, 3.80] | 4.10 [4.02, 4.19] | 3.66 [3.55, 3.77] | 63.4% | 0.082 | 406 |
| gemma-26b-or | 84.2% | 95.8% | 3.87 [3.75, 3.98] | 3.94 [3.86, 4.04] | 3.61 [3.50, 3.71] | 3.42 [3.29, 3.54] | 3.87 [3.78, 3.97] | 3.33 [3.21, 3.43] | 48.4% | 0.049 | 406 |
| qwen-27b-or | 86.9% | 96.8% | 4.05 [3.95, 4.15] | 4.08 [3.98, 4.17] | 3.79 [3.69, 3.89] | 3.81 [3.70, 3.92] | 3.98 [3.88, 4.07] | 3.55 [3.44, 3.66] | 57.1% | 0.286 | 406 |

## Rejections and first-attempt problems

| route | teacher | final rejections (reason classes) | first-attempt problems |
|---|---|---|---|
| `cls.topic` | gemma-26b-or | … must be a non-empty list of labels (1) | … must be a non-empty list of labels (5) |
| `ext.atomic_claims` | gemma-31b-or | – | N claims, at most N (7) |
| `ext.atomic_claims` | gemma-26b-or | – | N claims, at most N (11) |
| `ext.atomic_claims` | qwen-27b-or | – | the output limit was reached (2) |
| `ext.events` | gemma-31b-or | datum_text … has a written year: give datum (1); datum … does not keep the date as written in … (day -, month N) (1) | datum … does not keep the date as written in … (day -, month N) (2); datum_text … is not written in its citation (1); citace … is not copied exactly from the text; citace … is not copied exactly from the text (1) |
| `ext.events` | gemma-26b-or | citace … is not copied exactly from the text (2); datum … is not YYYY, YYYY-MM or YYYY-MM-DD (1); participant … is not copied exactly from the text (1) | misto … is not written in its citation (2); participant … is not copied exactly from the text; citace … is not copied exactly from the (2); participant … is not copied exactly from the text; participant … is not copied exactly fro (2) |
| `ext.events` | qwen-27b-or | participant … is not copied exactly from the text (1); datum … does not keep the date as written in … (day -, month N) (1) | … must be a list (3); participant … is not copied exactly from the text (2); participant … is not copied exactly from the text; datum … does not keep the date as writt (1) |
| `ext.ner` | gemma-31b-or | ambiguous mentions: … has no occurrence N in sentence N (N found); … has no occurrence N i (1) | ambiguous mentions: … has no occurrence N in sentence N (N found); … has no occurrence N i (2); ambiguous mentions: … occurs N times in sentence N; give … (N = first in the sentence) for (1) |
| `ext.ner` | gemma-26b-or | ambiguous mentions: … occurs N times in sentence N; give … (N = first in the sentence) for (1); each entity needs a non-empty text, a type from […, …, …, …, …, …, …] and a sentence numbe (1) | not found verbatim in the sentence given (copy each mention exactly, including its form an (2); … must be a list (2); ambiguous mentions: … occurs N times in sentence N; give … (N = first in the sentence) for (1) |
| `ext.ner` | qwen-27b-or | ambiguous mentions: … occurs N times in sentence N; give … (N = first in the sentence) for (1) | not found verbatim in the sentence given (copy each mention exactly, including its form an (2); … must be a list (2); ambiguous mentions: … has no occurrence N in sentence N (N found) (1) |
| `ext.relations` | gemma-31b-or | … is not written like this in the text (copy it exactly) (1) | … is not written like this in the text (copy it exactly) (2) |
| `ext.relations` | gemma-26b-or | relation None is not one of […, …, …, …, …, …] (1); … is not written like this in the text (copy it exactly) (1) | … is not written like this in the text (copy it exactly) (3); subjekt … of příbuzný must be a named person or organization (a name as written in the tex (1); … is not written like this in the text (copy it exactly); … is not written like this in th (1) |
| `ext.relations` | qwen-27b-or | … must be a list (1); … is not written like this in the text (copy it exactly) (1) | … is not written like this in the text (copy it exactly) (3); subjekt … of zakladatel must be a named person or organization (a name as written in the t (1); … must be a list (1) |
| `gen.question_for_answer` | gemma-31b-or | the question does not ask kdy (year answer) (1); the question does not ask kolik (number answer) (1) | the question does not ask kolik (number answer) (3); the question does not ask kdy (year answer) (2); the question does not ask kolik (number answer); the question copies the wording of the an (2) |
| `gen.question_for_answer` | gemma-26b-or | the question does not ask kdy (year answer) (2) | the question copies the wording of the answer's sentence (more than half of its content wo (5); the question does not ask kdy (year answer) (2) |
| `gen.question_for_answer` | qwen-27b-or | the question copies the wording of the answer's sentence (more than half of its content wo (1); the question does not ask kolik (number answer) (1) | the question copies the wording of the answer's sentence (more than half of its content wo (3); … must be a non-empty string (1); the question contains the answer (1) |
| `hist.modernize` | gemma-31b-or | – | the output limit was reached (1) |
| `hist.modernize` | gemma-26b-or | – | the output limit was reached (1) |
| `ret.grounded_answer` | gemma-31b-or | – | the answer must be copied exactly from one of the quotes (2) |
| `ret.grounded_answer` | gemma-26b-or | – | the answer must be copied exactly from one of the quotes (1) |
| `ret.grounded_answer` | qwen-27b-or | the answer must be copied exactly from one of the quotes (1) | the answer must be copied exactly from one of the quotes (1) |
| `ret.query_generate` | gemma-31b-or | an evidence quote of … is not quoted exactly from the passage (2) | an evidence quote of … is not quoted exactly from the passage (3); the output limit was reached (1); an evidence quote of … is not quoted exactly from the passage; an evidence quote of … is n (1) |
| `ret.query_generate` | gemma-26b-or | an evidence quote of … is not quoted exactly from the passage (3) | N queries given, exactly N required (3); an evidence quote of … is not quoted exactly from the passage (2); the output limit was reached (1) |
| `ret.query_generate` | qwen-27b-or | – | … must be a list of objects (2) |
| `ret.relevance_classify` | qwen-27b-or | – | … must be one of […, …, …] (got None) (1) |
| `rw.paraphrase` | gemma-31b-or | the paraphrase has N sentences; the text has N: keep the number of sentences (1) | the paraphrase has N sentences; the text has N: keep the number of sentences (1) |
| `rw.paraphrase` | gemma-26b-or | letters that are not Czech: ćś (write in Czech) (1) | the quotation … must stay verbatim (1); the wording is too close to the original (character overlap N.N > N.N): rephrase more (1); letters that are not Czech: ćś (write in Czech) (1) |
| `rw.paraphrase` | qwen-27b-or | numbers of the text missing: N (keep every number and date) (1); the paraphrase has N sentences; the text has N: keep the number of sentences (1) | numbers of the text missing: N (keep every number and date) (2); letters that are not Czech: дир (write in Czech) (1); the expression … must occur exactly as written (1) |
| `rw.simplify` | gemma-31b-or | – | numbers of the text missing: N (keep every number and date) (1) |
| `rw.simplify` | gemma-26b-or | numbers of the text missing: N (keep every number and date) (1) | sentences are on average N words long, the text's N: use shorter sentences (4); numbers of the text missing: N, N, N (keep every number and date) (1); numbers not in the text: N, N, N (add no new information) (1) |
| `rw.simplify` | qwen-27b-or | – | numbers of the text missing: N, N, N, N (keep every number and date) (1); numbers not in the text: N, N, N, N (add no new information) (1); sentences are on average N words long, the text's N: use shorter sentences (1) |
| `sum.abstractive` | qwen-27b-or | the summary has N words; at most N are allowed (4) | the summary has N words; at most N are allowed (5) |
| `tr.translate` | qwen-27b-or | – | the translation has N paragraphs, the text N (1) |

## Upstream providers (OpenRouter routing, all requests)

- gemma-31b-or: Inworld 183, ModelRun 103, KT 64, PrimeIntellect 53, NextBit 35, Inferact vLLM 30, Friendli 28, CoreWeave 23, Amazon Bedrock 14, Modal 2, Chutes 1
- gemma-26b-or: NextBit 183, Inworld 182, Makora 103, CoreWeave 41, Darkbloom 30, Inferact vLLM 20, AkashML 8, Amazon Bedrock 4, PrimeIntellect 1
- qwen-27b-or: Wafer 193, Inferact vLLM 120, ModelRun 85, Reka 75, Tenstorrent 25, Crusoe 17, PrimeIntellect 16, Modal 12, CoreWeave 10, DeepInfra 3, Parasail 1, River 1

## Second judge (agreement on the subset)

28 cases, 76 judged targets. Overall score: mean 3.58 (primary) vs 3.24 (second), Pearson r = 0.63, identical 50%, within 1 point 87%. Usable verdict agreement 61% (76 targets). Pairwise preference between teachers of one case (pairs where either judge has a preference): same strict preference 23/42.

## Same judge, candidates shown as canonical targets instead of final answers

Routes judged both ways: mean overall and usable share of the same accepted outputs (same candidate order), canonical-target display -> final-answer display (the primary results above).

| route | teacher | n | overall: target -> answer | usable: target -> answer | Δ overall vs baseline: target -> answer |
|---|---|---:|---|---|---|
| `ext.atomic_claims` | gemma-31b-or | 30 | 3.27 -> 3.43 | 30% -> 57% |  |
| `ext.atomic_claims` | gemma-26b-or | 30 | 2.93 -> 2.87 | 23% -> 27% | -0.33 -> -0.57 |
| `ext.atomic_claims` | qwen-27b-or | 30 | 3.07 -> 3.23 | 27% -> 43% | -0.20 -> -0.20 |
| `ext.events` | gemma-31b-or | 26 | 2.19 -> 3.23 | 12% -> 42% |  |
| `ext.events` | gemma-26b-or | 23 | 2.26 -> 3.30 | 9% -> 48% | +0.09 -> +0.00 |
| `ext.events` | qwen-27b-or | 26 | 2.42 -> 3.62 | 23% -> 58% | +0.28 -> +0.36 |
| `ext.ner` | gemma-31b-or | 28 | 3.43 -> 4.11 | 57% -> 75% |  |
| `ext.ner` | gemma-26b-or | 27 | 3.26 -> 3.85 | 44% -> 59% | -0.12 -> -0.15 |
| `ext.ner` | qwen-27b-or | 28 | 3.21 -> 3.79 | 57% -> 68% | -0.26 -> -0.30 |
| `gen.question_for_answer` | gemma-31b-or | 28 | 3.11 -> 3.43 | 39% -> 64% |  |
| `gen.question_for_answer` | gemma-26b-or | 28 | 2.82 -> 3.21 | 32% -> 50% | -0.33 -> -0.26 |
| `gen.question_for_answer` | qwen-27b-or | 28 | 3.00 -> 3.18 | 43% -> 64% | -0.07 -> -0.19 |
