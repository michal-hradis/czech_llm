# First production training runs: Qwen3-0.6B-Base on prod-export-v3 (#120)

Report of the four one-epoch runs of 2026-12-23/24: Qwen3-0.6B-Base fine-tuned from the original
base checkpoint on the frozen `prod-export-v3`, learning rate 2e-5 or 5e-5 × effective batch 64 or
128 examples, everything else identical. The models are compared on the validation split and on
bench-0.2 with the unmodified Qwen3-0.6B (instruct).

**Result**

- **Fine-tuning works on every automatic task.** All four models beat the instruct baseline on all
  14 automatic bench-0.2 tasks, by intervals far from zero, and format compliance rises from 70.5 %
  to 99.9–100 %. On the judged summaries and modernizations most metrics improve, but not all: the
  share of fully faithful summaries, for one, is not significantly better ([LLM judge](#llm-judge-30-cases-per-task)).
- **The learning rate is the main factor.** 5e-5 beats 2e-5 at both batch sizes, more so at batch
  128. Batch size matters only at 2e-5, where batch 128 is worse.
- **B (5e-5, batch 64) and D (5e-5, batch 128) tie on validation loss:** 0.14281 against 0.14278.
  The paired difference is −0.00002 [−0.00042, +0.00041]: indistinguishable. Every other
  pairwise difference is significant.
- **Bench-0.2 doesn't separate B, D and A.** Their mean-rank intervals overlap. C (2e-5, batch 128)
  is last on validation loss and on bench: its mean rank is worse than each other run's in about
  98 % or more of the bootstrap replicates.
- **The 5e-5 runs fall back to copying when translating into Czech.** In 19 of 30 English→Czech
  cases B returned the English source almost unchanged; D did so in 5, A in 1 and C in none.
  Training contains no English→Czech translation, only translation from Czech.
- **Selected model: D**, `qwen3-0.6b-prod-v3-lr5e-5-b128-s0` (final checkpoint, step 10,822).
  - It ties B on overall validation loss and has a significantly lower validation loss on
    translation (D − B = −0.016 [−0.020, −0.012]).
  - It shares B's copying failure, but to a lesser degree.
  - The margin is small: see [Limits](#limits).
- **Next:**
  - batch 128 at higher learning rates (7e-5, 1e-4), with a limit on the en→cs copy rate;
  - a second seed of D to measure seed variance, which first needs a split seed separate from the
    training seed;
  - en→cs translation data ([recommendation](#recommendation)).

Run outputs (models, predictions, judgements, per-case scores) are in `$CZECH_CORPUS_DATA` and are
not committed: they contain restricted source texts.

## Setup

| | |
|---|---|
| data | `$G/prod-export-v3/train.jsonl`, frozen ([production2.md](../../production2.md#frozen-combined-export-120)): 1,403,100 examples, 102 tasks, sha256 `6f091bf2…0ed6`, presentation `5d5aafc8` |
| split | `val_fraction` 0.01, seed 0, by source document (`czech_train.data.assign_split`): 45,215 training sources, 480 validation sources, none shared |
| dropped | 5,997 examples whose sources straddle both splits; 173 longer than 4,096 tokens |
| training set | **1,385,131 examples**, 794,686,022 tokens, of which 174,242,581 response tokens (supervised) |
| validation set | **11,799 examples**, 6,268,743 tokens, of which 1,596,627 response tokens |
| tokenised cache | `a82218fb7423f7cf2be6`, the same for all four runs |
| model | `Qwen/Qwen3-0.6B-Base` @ `da87bfb6`, its chat template, `enable_thinking: false`, end token `<|endoftext|>` |
| preset | `configs/training/qwen3-0.6b-pilot-fast.yaml`: fp32 master weights with bf16 autocast, flash-attention 2, packing (4,096 tokens), `group_by_length` sampling, compiled layers, loss on response tokens only |
| optimiser | AdamW (fused), cosine schedule, warmup 3 % of the steps, weight decay 0, gradient clipping 1.0 |
| epochs, seed | 1 epoch, seed 0 |
| code | commit `f9ab86f` (the freeze commit of #119), torch 2.16, transformers 5.27.1 |
| hardware | one RTX PRO 6000 Blackwell Max-Q (96 GB) per run; A and B ran at the same time on GPUs 6 and 7, then C and D |

What varied (micro-batch 32 examples in every run; `--set` overrides of the preset):

| run | name | learning rate | effective batch | grad. accumulation | steps | validation / checkpoint every | ClearML task |
|---|---|---:|---:|---:|---:|---|---|
| A | `qwen3-0.6b-prod-v3-lr2e-5-b64-s0` | 2e-5 | 64 | 2 | 21,643 | 1,000 / 2,000 steps | `119449c866ff44a0b2594a323470c96d` |
| B | `qwen3-0.6b-prod-v3-lr5e-5-b64-s0` | 5e-5 | 64 | 2 | 21,643 | 1,000 / 2,000 | `a8eb15d0c67c462e9bfdccd8d660981b` |
| C | `qwen3-0.6b-prod-v3-lr2e-5-b128-s0` | 2e-5 | 128 | 4 | 10,822 | 500 / 1,000 | `5ede3df80e53497e804c281ab0c8077e` |
| D | `qwen3-0.6b-prod-v3-lr5e-5-b128-s0` | 5e-5 | 128 | 4 | 10,822 | 500 / 1,000 | `357650a703ec4434878e367592e26adf` |

All four runs are in the ClearML project `czech_llm/students`, tagged `issue-120`. ClearML holds
the configuration, run metadata and scalars only, no weights or data. Each run keeps its last three
checkpoints and the exported final model in `$CZECH_CORPUS_DATA/training/runs/<name>/`:
`final/` is a 1.2 GB Hugging Face directory with its tokenizer and chat template.

## Training

| run | wall time | examples/s | tokens/s | peak memory (allocated / reserved) | mean training loss | final validation loss |
|---|---:|---:|---:|---|---:|---:|
| A | 5.27 h | 73.1 | 41,844 | 54.1 / 56.8 GiB | 0.1701 | 0.14770 |
| B | 5.14 h | 74.8 | 42,847 | 54.1 / 56.8 GiB | 0.1744 | **0.14281** |
| C | 5.23 h | 73.5 | 42,109 | 50.3 / 53.0 GiB | 0.1711 | 0.15320 |
| D | 5.11 h | 75.3 | 43,106 | 50.3 / 53.0 GiB | 0.1686 | **0.14278** |

- **Throughput doesn't depend on the batch size:** the micro-batch is the same and accumulation is
  nearly free. The small differences come from the shared machine: A's and B's evaluations served a
  model on C's and D's GPUs for a few minutes.
- **No resumes, no failures.** Every run finished its epoch in a single session.
- **Steps and samples:** batch 128 takes half the optimizer steps of batch 64 over the same examples.

![Validation loss](val_loss.svg)

![Training loss](train_loss.svg)

The validation loss falls until the last tenth of the epoch in every run, then flattens as the cosine
schedule anneals.

- **2e-5 against 5e-5:** at 2e-5 the loss is lower early in the epoch. At 5e-5 it starts higher
  but falls faster as the learning rate decays. D overtakes C at about 45 % of the epoch, B
  overtakes A at about two thirds.
- **Batch 128 at 5e-5:** D is below B at every evaluation. The gap is largest in the first half
  (0.274 against 0.288 at 5 %) and closes from about 90 % of the epoch.
- **Batch 128 at 2e-5:** C tracks A for the first quarter, then falls behind and stays behind
  (0.1532 against 0.1477 at the end).

Taken together, at batch 128 the update size limits the 2e-5 run, and 5e-5 is not yet clearly too
high for either batch size.

## Validation loss with confidence intervals

The per-example losses of the four final models were recomputed on the 11,799 validation examples
(`scripts/vloss.py`; token-level cross-entropy over response tokens, as the trainer's `eval_loss`).
The recomputed losses equal the trainer's to four decimals (column 3 below).

Intervals come from a **paired bootstrap over source clusters**: connected components of the
examples' source documents (472 clusters). Every replicate resamples whole clusters, the
same ones for every model (2,000 replicates, `scripts/vboot.py`). Resampling single examples would
understate the uncertainty, because examples from one document are correlated.

| run | validation loss [95 %] | trainer's `eval_loss` |
|---|---|---:|
| A 2e-5/64 | 0.14770 [0.13855, 0.15698] | 0.14771 |
| B 5e-5/64 | 0.14280 [0.13377, 0.15186] | 0.14281 |
| C 2e-5/128 | 0.15323 [0.14393, 0.16279] | 0.15320 |
| D 5e-5/128 | 0.14278 [0.13385, 0.15160] | 0.14278 |

The absolute intervals are wide (about ±0.009) because whole documents differ in difficulty. The
paired differences are much narrower, since all models see the same clusters:

| comparison | difference [95 %] | share of replicates in which the first is lower |
|---|---|---:|
| B − A (learning rate, batch 64) | −0.00490 [−0.00545, −0.00439] | 100 % |
| D − C (learning rate, batch 128) | −0.01045 [−0.01114, −0.00982] | 100 % |
| C − A (batch, 2e-5) | +0.00553 [+0.00516, +0.00593] | 0 % |
| D − B (batch, 5e-5) | −0.00002 [−0.00042, +0.00041] | 54 % |
| D − A | −0.00492 [−0.00537, −0.00451] | 100 % |
| C − B | +0.01043 [+0.00973, +0.01120] | 0 % |

- **Significant:** every difference except D − B, including the batch-size effect at 2e-5
  (C − A, +0.0055).
- **D − B:** −0.00002 with an interval of ±0.0004; D is lower in 54 % of the replicates. On
  validation loss the two are indistinguishable.

Validation loss by task family (point estimates; examples per family in the second column):

| family | examples | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| cls | 635 | 0.0621 | 0.0629 | 0.0644 | **0.0593** |
| corr | 2,131 | 0.0333 | **0.0296** | 0.0363 | 0.0307 |
| eval | 581 | 0.0151 | 0.0143 | 0.0164 | **0.0139** |
| ext | 1,468 | 0.0591 | 0.0577 | 0.0612 | **0.0574** |
| gen | 465 | 0.2641 | 0.2605 | 0.2687 | **0.2594** |
| hist | 53 | 0.1985 | **0.1843** | 0.2077 | 0.1893 |
| morph | 1,503 | 0.0210 | **0.0189** | 0.0234 | 0.0194 |
| ret | 1,357 | 0.3172 | **0.3077** | 0.3264 | 0.3097 |
| rw | 1,223 | 0.2470 | **0.2353** | 0.2570 | 0.2376 |
| seg | 845 | **0.0329** | 0.0330 | 0.0336 | 0.0330 |
| sem | 137 | 0.1037 | 0.1017 | 0.1077 | **0.0987** |
| sum | 711 | 0.6707 | 0.6619 | 0.6859 | **0.6593** |
| tr | 690 | 0.4634 | 0.4590 | 0.4789 | **0.4481** |

- **C is highest in every family.**
- **B against D:** B is lower on corr, morph, rw (rewriting), ret and hist. D is lower on tr
  (0.448 against 0.459), cls, sem, ext, gen, eval and sum. The differences mostly cancel out.
- **Highest losses:** sum (0.66–0.69), tr (0.45–0.48) and ret (0.31–0.33).

## bench-0.2

The 865 main cases of bench-0.2; its 230 format-robustness variants are not in the default request set
and were not run. Same serving and inference settings as
[training.md](../../training.md#evaluating-a-student): vLLM, greedy decoding, `czech-bench score`,
LLM judge `openai/gpt-6.2-sol` (OpenRouter) for the 30 summaries and 30 modernizations. Every judge
task is complete: 0 invalid or missing judgements. The baseline is `Qwen/Qwen3-0.6B` (instruct,
thinking off), evaluated the same way.

**Intervals.** In brackets: 95 % percentile bootstrap over the task's main cases, 2,000 replicates
(`scripts/boot.py`). Differences between models are **paired**: every replicate resamples the same
cases for every model and recomputes the metric exactly as `czech-bench score` aggregates it
(micro-averages, F-scores from aggregated counts).

### Automatic metrics (strict primary metric per task)

| task (metric) | n | baseline | A 2e-5/64 | B 5e-5/64 | C 2e-5/128 | D 5e-5/128 |
|---|---:|---:|---:|---:|---:|---:|
| format valid (all 865 cases) | 865 | 70.5 % | 99.9 % | 100 % | 99.9 % | 99.9 % |
| ocr_correct (CER ↓) | 80 | 0.054 | 0.028 [0.022, 0.033] | **0.026** [0.020, 0.032] | 0.032 [0.025, 0.041] | 0.028 [0.022, 0.033] |
| diacritics_restore (word accuracy) | 70 | 0.549 | 0.960 [0.951, 0.968] | **0.967** [0.960, 0.973] | 0.950 [0.941, 0.959] | 0.964 [0.955, 0.971] |
| spelling_correct (edit F0.5) | 60 | 0.141 | 0.846 [0.787, 0.902] | 0.850 [0.800, 0.896] | 0.823 [0.766, 0.884] | **0.880** [0.828, 0.927] |
| whitespace_hyphenation (WER ↓) | 50 | 0.112 | **0.007** [0.004, 0.011] | 0.008 [0.004, 0.013] | 0.009 [0.005, 0.014] | 0.010 [0.005, 0.017] |
| reorder (pairwise order) | 70 | 0.341 | **0.614** [0.563, 0.669] | 0.609 [0.558, 0.663] | 0.603 [0.551, 0.656] | 0.603 [0.551, 0.655] |
| lemmatize (lemma accuracy) | 60 | 0.411 | 0.970 [0.954, 0.983] | **0.980** [0.969, 0.989] | 0.964 [0.949, 0.976] | 0.979 [0.969, 0.987] |
| period_estimate (accuracy) | 80 | 0.087 | 0.700 [0.588, 0.800] | **0.738** [0.637, 0.825] | 0.650 [0.537, 0.750] | 0.713 [0.600, 0.812] |
| translate (chrF) | 60 | 29.4 | 50.1 [46.5, 53.3] | 45.8 [41.5, 50.0] | **51.5** [49.0, 54.0] | 50.5 [47.1, 53.7] |
| ner (typed F1) | 60 | 0.000 | 0.863 [0.806, 0.906] | 0.878 [0.820, 0.921] | **0.882** [0.836, 0.919] | 0.859 [0.794, 0.909] |
| relevance_classify (macro F1) | 40 | 0.000 | 0.549 [0.502, 0.591] | **0.567** [0.521, 0.605] | 0.561 [0.514, 0.601] | 0.563 [0.518, 0.602] |
| rerank (nDCG) | 40 | 0.000 | 0.968 [0.944, 0.987] | 0.953 [0.913, 0.983] | 0.965 [0.941, 0.984] | **0.971** [0.949, 0.988] |
| relevant_span_highlight (span F1) | 40 | 0.000 | 0.946 [0.874, 0.998] | 0.939 [0.860, 0.990] | 0.912 [0.824, 0.979] | **0.947** [0.888, 0.992] |
| grounded_answer (QA score) | 50 | 0.200 | **0.514** [0.437, 0.602] | 0.480 [0.402, 0.562] | 0.512 [0.436, 0.597] | 0.498 [0.420, 0.583] |
| claim_verify (macro F1) | 45 | 0.000 | 0.933 [0.845, 1.000] | **0.934** [0.848, 1.000] | 0.910 [0.817, 0.979] | 0.899 [0.800, 0.977] |

↓: lower is better. Bold: best of the four runs, not necessarily a significant difference.

- **Baseline zeros are format failures.** The baseline's 0 on ner, relevance_classify, rerank,
  span_highlight and claim_verify is strict scoring of invalid output: 0 % format-valid on those
  tasks. Typical failures: spans not verbatim in the source, labels outside the label set, wrong
  ranked ids.
- **Every run beats the baseline on every task**, with the 95 % interval of the paired difference
  excluding zero. The smallest gains are reorder (+0.26 to +0.27 pairwise) and grounded_answer
  (+0.28 to +0.31).
- **Results by family:**
  - corr (correction) and morph are nearly solved;
  - seg.reorder stays around 0.61;
  - ret.relevance_classify stays around 0.56: macro F1 over three relevance grades;
  - ret.grounded_answer is the weakest task at around 0.50.

**Paired differences between runs** (95 % interval; ✓ = interval excludes zero in favour of the
first run, ✗ = in favour of the second):

| task | B − A (lr, b64) | D − C (lr, b128) | A − C (batch, 2e-5) | B − D (batch, 5e-5) |
|---|---|---|---|---|
| ocr_correct (CER ↓) | −0.002 [−0.005, 0.001] | −0.005 [−0.012, −0.000] ✓ | −0.005 [−0.012, −0.001] ✓ | −0.002 [−0.004, 0.001] |
| diacritics_restore | +0.007 [0.001, 0.012] ✓ | +0.013 [0.007, 0.020] ✓ | +0.010 [0.006, 0.014] ✓ | +0.003 [−0.001, 0.007] |
| spelling_correct | +0.004 [−0.042, 0.050] | +0.057 [0.013, 0.105] ✓ | +0.023 [−0.010, 0.056] | −0.030 [−0.073, 0.010] |
| lemmatize | +0.010 [0.002, 0.018] ✓ | +0.015 [0.008, 0.022] ✓ | +0.006 [0.001, 0.011] ✓ | +0.001 [−0.004, 0.007] |
| period_estimate | +0.038 [−0.038, 0.125] | +0.062 [0.000, 0.137] | +0.050 [−0.025, 0.137] | +0.025 [−0.037, 0.100] |
| translate (chrF) | −4.3 [−6.9, −1.8] ✗ | −1.0 [−3.0, 0.9] | −1.4 [−3.5, 0.3] | −4.6 [−7.3, −2.3] ✗ |
| ner | +0.015 [−0.022, 0.048] | −0.023 [−0.063, 0.010] | −0.019 [−0.041, 0.002] | +0.019 [−0.014, 0.049] |
| relevance_classify | +0.017 [0.000, 0.039] | +0.002 [−0.021, 0.023] | −0.012 [−0.034, 0.010] | +0.004 [−0.014, 0.023] |
| rerank | −0.015 [−0.049, 0.005] | +0.006 [−0.001, 0.015] | +0.003 [0.000, 0.007] | −0.018 [−0.054, 0.004] |
| span_highlight | −0.007 [−0.096, 0.078] | +0.035 [0.000, 0.111] | +0.034 [−0.061, 0.135] | −0.008 [−0.092, 0.063] |
| grounded_answer | −0.035 [−0.094, 0.010] | −0.015 [−0.050, 0.017] | +0.002 [−0.027, 0.029] | −0.018 [−0.073, 0.022] |
| claim_verify | +0.001 [−0.063, 0.064] | −0.011 [−0.101, 0.082] | +0.023 [−0.050, 0.111] | +0.035 [0.000, 0.091] |

reorder and whitespace_hyphenation show no difference in any pair. A boundary written as 0.000
rounds a value that is not exactly zero.

- **Learning rate:** the higher rate is significantly better on the correction and morphology
  tasks, more consistently at batch 128 (D − C) than at batch 64.
- **Batch size:** at 2e-5 batch 64 is better (A − C). At 5e-5 nothing separates B from D except
  translation, where B is worse.

**Mean rank** of the four runs over the 14 automatic tasks (rank 1 = best per task;
paired bootstrap of the mean rank, `czech_bench.selection.rank_bootstrap`):

| run | mean rank | 95 % interval | share of replicates with the best mean rank |
|---|---:|---|---:|
| B | 2.07 | [1.82, 2.61] | 60 % |
| A | 2.36 | [2.07, 2.79] | 20 % |
| D | 2.50 | [1.96, 2.71] | 25 % |
| C | 3.07 | [2.68, 3.36] | 0 % |

- **B against the others:** B ranks above D in 68 % of the replicates and above A in 72 %.
- **C against the others:** C ranks below B, D and A in 99.3 %, 98.7 % and 98.0 % of the
  replicates.
- **Weighting:** the mean rank weights every task equally and ignores effect sizes, so B's
  4.6-point translation loss counts as much as a 0.001 gain in lemma accuracy.

### Translation into Czech

B's translation deficit is in English→Czech only. cs→en is 59.7–60.5 chrF in every run.

| | baseline | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| chrF cs→en (30 cases) | 45.6 | 60.3 | 60.5 | 59.7 | 60.2 |
| chrF en→cs (30 cases) | 13.2 | 39.9 | 31.2 | 43.2 | 40.7 |
| output in the target language (all 60) | 88 % | 95 % | 68 % | 100 % | 90 % |
| en→cs copies of the English source | 4 | 1 | **19** | 0 | **5** |
| cs→en copies of the Czech source | 3 | 0 | 0 | 0 | 0 |

A copy is an output whose difflib similarity ratio to the source is at least 0.8 (whole texts;
`scripts/copies.py bench`). B's typical copy is the English source lightly edited, with an article
dropped, for example. D has the same failure, less often.

**en→cs is not in the training data.** The 50,475 translation examples of `prod-export-v3`
(`tr.translate` and `tr.constrained_translate`) are all from Czech: cs→en 37,156, cs→de 12,514,
cs→sk 805. The bench-0.2 en→cs cases therefore test a direction the students never saw.

- **Where the models copy:** they translate English into Czech reasonably (C 43.2 chrF) but fall
  back to copying the input in that unseen direction. Copying the input is the right answer for
  many training tasks: correction, normalisation and span extraction.
- **By learning rate:** 24 of 60 en→cs outputs are copies at 5e-5 (B and D) against 1 of 60 at 2e-5
  (A and C). The learning rate is the more obvious suspect, though with one seed per configuration
  this is not proven ([Limits](#limits)).
- **On validation there is no difference.** The four models translate the 394 validation
  translation examples (cs→en, cs→de, cs→sk) equally well, without copying beyond the noise floor
  (`scripts/copies.py val`).

| validation, generated (greedy) | references | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| chrF cs→en (301) | 100 | 78.3 | **78.7** | 77.5 | **78.7** |
| chrF cs→de (85) | 100 | 68.4 | **70.4** | 65.3 | 69.7 |
| copies cs→en / cs→de | 1 / 1 | 1 / 1 | 2 / 1 | 1 / 1 | 1 / 1 |

The references row calibrates the criterion: a few sources are mostly names and numbers, so even a
correct translation counts as a copy. cs→sk (8 examples) is left out, because Slovak is close enough
to Czech that 7 of the 8 references pass the threshold.

The en→cs gap belongs in the data, not in the training configuration. Adding X→cs translation, at
least en→cs, to the generator would make the direction a trained task and measurable on validation.

### LLM judge (30 cases per task)

| metric | baseline | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| **sum.abstractive** faithful (no unsupported claim) | 0.10 [0.00, 0.20] | 0.17 [0.03, 0.30] | 0.17 [0.03, 0.30] | 0.20 [0.07, 0.33] | 0.17 [0.03, 0.30] |
| hallucination rate ↓ (unsupported claims) | 0.407 [0.329, 0.486] | 0.277 [0.200, 0.357] | 0.340 [0.244, 0.440] | 0.301 [0.219, 0.378] | **0.264** [0.186, 0.349] |
| omissions per summary ↓ | 4.47 [4.23, 4.70] | **3.73** [3.43, 4.03] | 3.97 [3.63, 4.33] | 4.07 [3.73, 4.37] | 3.87 [3.50, 4.20] |
| language errors / 100 words ↓ | 12.6 [9.8, 15.4] | **4.1** [3.0, 5.2] | 5.2 [3.5, 7.1] | 4.3 [3.1, 5.5] | 4.3 [3.0, 5.7] |
| **hist.modernize** meaning preserved | 0.40 [0.23, 0.57] | 0.73 [0.57, 0.90] | 0.70 [0.53, 0.87] | **0.77** [0.60, 0.90] | **0.77** [0.60, 0.90] |
| archaisms left / 100 words ↓ | 11.9 [9.4, 14.7] | 10.9 [9.2, 12.5] | 10.5 [8.9, 12.1] | 10.0 [8.3, 11.7] | **9.4** [7.9, 10.9] |
| unnecessary changes (share of outputs) ↓ | 0.60 [0.30, 0.93] | **0.10** [0.00, 0.23] | 0.17 [0.03, 0.30] | **0.10** [0.00, 0.27] | **0.10** [0.00, 0.23] |
| language errors / 100 words ↓ | 2.69 [1.84, 3.64] | 2.05 [1.19, 2.95] | 2.03 [1.29, 2.89] | 1.86 [1.15, 2.64] | **1.79** [1.12, 2.49] |

No model ever reached `no_omission` or `no_archaism_left`: 0 for all five.

- **Against the baseline:** every run significantly improves the paired difference on:
  - summary language errors (−7.5 to −8.6 per 100 words) and omissions (−0.4 to −0.7);
  - modernization meaning preservation (+0.30 to +0.37) and unnecessary changes (−0.43 to −0.50).

  The summary hallucination rate improves significantly for A (−0.13) and D (−0.14).
- **Not significantly better than the baseline** (paired interval includes zero):
  - summary `faithful`, all four runs (D: +0.07 [−0.10, +0.27]);
  - summary hallucination rate, B and C;
  - modernization archaisms left and language errors, A and B (C and D improve both).
- **Between runs:** with 30 cases no difference is significant except two:
  - D leaves fewer archaisms than A (−1.5 per 100 words [−2.6, −0.5]) and than B (−1.2 [−2.3, −0.2]);
  - B omits more than A (+0.23 [0.00, 0.47]; borderline, the lower bound is at zero).
- **Weakest area:** summaries are still the weakest. About 30 % of summary claims are unsupported
  in every run, and only 17–20 % of summaries are fully faithful.

## Inference speed

From the bench-0.2 runs (vLLM 0.35, `GPU_UTIL` 0.22, concurrency 128, greedy). These are not
clean throughput measurements:

- **A and B:** served on a GPU running a training job at 100 % utilisation.
- **C and D:** served on an otherwise idle GPU.
- **Baseline:** served next to training, like A and B.

| | baseline | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| GPU shared with training | yes | yes | yes | no | no |
| wall time, 865 requests | 30 s | 25 s | 21 s | 9.9 s | 10.6 s |
| mean output tokens | 149 | 125 | 120 | 125 | 125 |
| latency median / p90 | 2.7 / 8.2 s | 2.2 / 7.4 s | 2.2 / 6.8 s | 1.0 / 3.2 s | 0.9 / 3.1 s |
| truncated (output limit) | 84 | 2 | 0 | 0 | 2 |

- **Throughput on a free GPU:** a 0.6B student answers the whole benchmark in about 10 s, about
  85 requests/s, using a fifth of the card's memory.
- **Baseline output:** it is longer, and 84 of its answers hit the output limit.

## Selection

By the rule of #120, the model is selected by **validation loss**. Overall, D and B tie: 0.14278
against 0.14281, with a paired difference of −0.00002 [−0.00042, +0.00041].

The tie-break also uses validation data: the family where the two differ most. On the 394
validation translation examples D has the lower loss:

| `tr.translate` validation loss (394 examples, 297 clusters) | loss [95 %] |
|---|---|
| A | 0.5153 [0.4835, 0.5469] |
| B | 0.5168 [0.4853, 0.5485] |
| C | 0.5317 [0.4994, 0.5640] |
| D | **0.5008** [0.4698, 0.5322] |
| D − B, paired | −0.0160 [−0.0202, −0.0119]; D lower in 100 % of the replicates |

Two further results are consistent with this choice but don't decide it:

- **Validation translations:** the generated translations of B and D are equally good (see
  [above](#translation-into-czech)).
- **bench-0.2:** B has the better mean rank, but its interval overlaps D's. Its lead comes from many
  small, mostly non-significant differences. B also copies the source in 19 of 30 en→cs cases
  against D's 5, in a direction neither model was trained on.

**Selected: D**, `qwen3-0.6b-prod-v3-lr5e-5-b128-s0`, final model at step 10,822,
`$CZECH_CORPUS_DATA/training/runs/qwen3-0.6b-prod-v3-lr5e-5-b128-s0/final`.

The final model was used for every run. The validation loss is flat over the last evaluations of
every run (A: 0.147700 at 97 % of the epoch, 0.147705 at the end), so no intermediate checkpoint is
meaningfully better.

## Recommendation

1. **Batch 128 at 1e-4, otherwise the D configuration.**
   - **Why:** 5e-5 beat 2e-5 at both batch sizes, more so at batch 128, and the 5e-5 runs don't yet
     show the late-epoch damage of a too-high rate. Batch 128 costs the same wall time as 64 and
     halves the optimizer steps.
   - **Also 7e-5.** It separates the effect of the rate from the copying risk better than a single
     larger step.
   - **Acceptance limit:** besides validation loss and bench, accept a configuration only if its
     bench-0.2 en→cs copy rate is at most D's: 5 of 30, by `scripts/copies.py bench`. While en→cs is
     absent from training, this is the only check of the fallback.
2. **A second seed of D, on the same validation split.**
   - **Why:** the differences between B and D, and most differences between runs on bench-0.2, are
     smaller than what a seed change could plausibly produce. It is not measured yet.
   - **Prerequisite:** `seed` also sets the split. `czech_train.data` passes `cfg["seed"]` to
     `assign_split` and to the cache key, so a plain `seed: 1` run would move most of the current
     validation examples into training. Its validation loss would not be comparable with D's, and
     the paired bootstrap would not apply. Before the run, either:
     - add a separate split seed, defaulting to `seed` so that existing caches stay valid; or
     - pass the current validation set explicitly.
   - **Cost:** one more 5-hour run, in parallel with 1.
3. **Not yet: more epochs.** The loss at the end of one epoch reflects the annealed schedule, not a
   plateau. Before a two-epoch run, the learning-rate question (1) should be settled.
4. **Separately:** bench-0.2 has no title task, though `sum.title` and `ret.query_title` are in
   training (16,693 examples). The 100 inspected query-based titles of model B are fluent but
   sometimes vague or over length (7 of 100 exceed the word limit). A small title task in the next
   bench version would make this measurable.
5. **Separately: X→cs translation data.** Training has translation from Czech only, so bench-0.2's
   en→cs cases test an untrained direction. Adding en→cs (and possibly de→cs) to the generator would
   make the direction trainable and visible on validation. This is a dataset change for its own
   issue, not part of the next training runs.

## Limits

- **One seed.** Every run used seed 0. Seed variance is not measured, so a difference within the
  bootstrap intervals, or a little outside them, should not decide anything on its own. The
  intervals cover case (sampling) variance only.
- **Small bench samples.** 40–80 main cases per automatic task and 30 per judge task. An interval of
  ±0.1 on a judge share is typical.
- **Bench-0.2 is in-distribution.** Its tasks are among the training tasks, rendered by the same
  presentation layer, with held-out source documents. It measures how well the tasks were learned,
  not general ability.
- **Judge.** A single LLM judge (GPT-6.2 Sol, reasoning effort medium). Its
  absolute rates (hallucination, omissions) depend on its strictness. The comparison between models
  is paired and uses the same judge and prompts (`db67a0b33d7800d6`).
- **Throughput.** Training and inference were measured on a shared machine, not in a clean benchmark.

## Reproducing

The training command for each run (from a checkout at `f9ab86f`, training environment as
[training.md](../../training.md#quickstart)); `GPU`, `NAME`, `LR`, `ACC` (accumulation),
`EVAL` and `SAVE` as in the [setup table](#setup):

```bash
CUDA_VISIBLE_DEVICES=$GPU python -m czech_train.cli train configs/training/qwen3-0.6b-pilot-fast.yaml \
  --set 'data.train=["${CZECH_CORPUS_DATA}/generation/prod-export-v3/train.jsonl"]' \
  --set name=$NAME --set training.learning_rate=$LR --set training.num_train_epochs=1 \
  --set training.per_device_train_batch_size=32 --set training.gradient_accumulation_steps=$ACC \
  --set training.eval_steps=$EVAL --set training.save_steps=$SAVE \
  --set 'clearml.tags=[production,v3,qwen3-0.6b,issue-120]'
```

Each final model was evaluated as in [training.md](../../training.md#evaluating-a-student), with
judge retries:

- `czech-bench requests` → `czech-infer run` → `export --strict` → `czech-bench score --per-case`;
- `judge-requests` → `czech-infer run` (OpenRouter) → `judge-score`.

Results are in `$CZECH_CORPUS_DATA/runs/students/<name>/`, the baseline in `baseline-qwen3-0.6b/`.

The analysis scripts of this report (`scripts/`), run from the repository root with
`CZECH_CORPUS_DATA` set; their outputs are in `$CZECH_CORPUS_DATA/training/analysis-120/`:

| script | needs | output |
|---|---|---|
| `fetch.py OUT.json` | clearml, `~/clearml.conf` | ClearML scalars (`scalars.json`) |
| `curves.py scalars.json docs/experiments/120` | – | `val_loss.svg`, `train_loss.svg` |
| `vloss.py OUT.npz runs/*/final` | training environment, one GPU (about 4 min per model) | per-example validation losses (`vloss.npz`) |
| `vboot.py vloss.npz OUT.json` | training environment | validation-loss intervals, overall and for `tr.translate` (`vboot.json`) |
| `boot.py OUT.json` | main environment | bench-0.2 intervals, paired differences, mean rank (`boot.json`) |
| `copies.py bench` | main environment | source copies in the bench-0.2 translations |
| `val_translate.py vloss.npz OUT.jsonl` | main environment | the validation translation examples with direction and source (`val_translate.jsonl`) |
| `copies.py generate val_translate.jsonl OUT.jsonl MODEL` | vLLM environment, one GPU | greedy validation translations of one model (`val_translate_out/`) |
| `copies.py val val_translate.jsonl DIR` | main environment | validation copies and chrF per direction |
