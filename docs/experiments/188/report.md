# Students on prod-export-v6.1, preliminary: Qwen3-0.6B-Base (#188)

This is the first of the four v6.1 students to finish: Qwen3-0.6B-Base, trained on the frozen export
`prod-export-v6.1` (#185, #186). It is compared with the v4 student of the same size and settings
(#135). Qwen3-1.7B, Qwen3.5-2B and Gemma 4 E2B are still training; this report will be extended
when they finish.

**Result**

- **v6.1 is better than v4 on the v4 validation set.** Task answers NLL per token is
  0.1245 against 0.1340. Per answer character (comparable across tokenizers) the ratio v6.1 / v4
  is **0.929 [0.925, 0.933]**. The 0.6B v6.1 student is now close to the v4 Gemma 4 E2B
  (0.1208), a model about three times larger.
- **Plain Czech text is modelled better than by the base model.** The v4 fine-tuning made plain
  Czech text worse than the untrained base (NLL/token 2.674 → 2.937). v6.1 is below the base
  (2.628), close to the v4 Qwen3-1.7B (2.608).
- **The gains follow the growth of each task's training data.** On the v4 validation set:
  - tasks whose data did not grow: 0.986 [0.980, 0.993];
  - data grown 1.05–1.5×: 0.916;
  - data grown 1.5–2.5×: 0.907;
  - data grown ≥ 2.5×: 0.902.

  Across tasks, Spearman ρ = −0.57 (59 tasks). The log-log fit is NLL ∝ data^−0.086: doubling a
  task's data lowers its answers NLL by about 6 %.
- **No sign of saturation at 0.6B.** The tasks whose data grew the most still gained the most.
  Returns per task are diminishing, but they are not zero.
- **About a fifth of the training data is in near-solved tasks.** 29 tasks with 20 % of the
  v6.1 training examples have an answers NLL below 1 per 100 characters. Several such tasks got
  slightly worse from v4, but from near-zero values (for example `ret.relevance_classify`
  0.17 → 0.34).
- **Recommendation: expand further, but targeted, not uniformly.** See
  [Should the dataset be expanded further?](#should-the-dataset-be-expanded-further)

Run outputs (model, per-example scores) are in `$CZECH_CORPUS_DATA` and are not committed: they
contain restricted source texts.

## Setup

| | v4 student (#135) | v6.1 student |
|---|---|---|
| run | `qwen3-0.6b-prod-v4-lr5e-5-b128-s0` | `qwen3-0.6b-prod-v6-lr5e-5-b128-s0` |
| export | `prod-export-v4` | `prod-export-v6.1` (2,594,674 examples, 131 tasks) |
| split | `prod-export-v4-s0` | `prod-export-v6.1-s0`: the v4 validation sources are kept fixed in validation |
| training examples | 1,871,178 | 2,558,399 (2,555,282 after the 4,096-token limit) |
| tokens seen | 1.09 B | 1.73 B |
| steps (1 epoch, batch 128) | 14,617 | 19,964 |
| run time, one RTX PRO 6000 | 7.1 h | 11.8 h |
| code | | commit `871ec3c` (branch `issue-135-gemma4`) |
| ClearML | | `865d6036030f4fd9858d86b342a15e95` |

Everything else is identical: Qwen3-0.6B-Base @ `da87bfb6`, learning rate 5e-5, cosine schedule,
loss on response tokens only, packing to 4,096 tokens, seed 0.

The v6.1 training also saw more steps. The tasks whose data did not grow bound that effect: they
improved by 1.4 %.

## Perplexity

The tokenizer-independent perplexity of #168 (`text_perplexity.py score`), on the same texts as
for the v4 students:

- **plain**: 2,744 documents of the v0.3 validation split, as raw text;
- **in a chat prompt**: the same documents as the answer of a chat turn;
- **answers**: the 11,799 answers of the v4 validation split, given their prompts.

NLL per token of the model's own tokenizer, lower is better:

| model | plain text | text in a chat prompt | answers |
|---|---:|---:|---:|
| Qwen3-0.6B-Base (untrained) | 2.674 | 2.675 | 0.5597 |
| Qwen3-0.6B v4 | 2.937 | 2.462 | 0.1340 |
| **Qwen3-0.6B v6.1** | **2.628** | **2.167** | **0.1245** |
| *reference:* Qwen3-1.7B v4 | 2.608 | 2.231 | 0.1066 |
| *reference:* Gemma 4 E2B v4 | 3.147 | 2.849 | 0.1208 |
| *reference:* Qwen3.5-2B v4 | 3.335 | 2.906 | 0.1353 |

The plain-text gain is probably due to the new writing tasks of v5 and v6: `gen.continue`,
`gen.text_from_brief` and `gen.text_from_instruction`. These tasks train the model to produce
long, real Czech text.

### Validation loss during training

This is the validation loss of the runs themselves, on their own validation sets. The two sets
differ: the v6.1 set has the new open-ended writing tasks, whose answers are much harder to
predict. So the two columns can't be compared with each other.

| step | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 | end |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4, v4 validation | 0.5594 | 0.2116 | 0.1836 | 0.1540 | 0.1364 | | 0.1340 (14,617) |
| v6.1, v6.1 validation | 0.6944 | 0.3509 | 0.3135 | 0.2790 | 0.2554 | 0.2411 | 0.2375 (19,964) |

## Per task

Answers NLL is summed per task and divided by the answer characters. Ratio is v6.1 / v4; below 1
means v6.1 is better. The intervals come from 1,000 bootstrap replicates over the validation
source documents. The script is [`scripts/tasks.py`](scripts/tasks.py).

### v4 validation set (11,799 answers, 93 tasks)

This is the clean comparison: the prompts and answers come from the v4 generators, so the v4
student is not at a disadvantage.

| training data of the task, v6.1 / v4 | tasks | answers | NLL ratio v6.1 / v4 |
|---|---:|---:|---|
| unchanged (< 1.05×) | 53 | 6,510 | 0.986 [0.980, 0.993] |
| 1.05–1.5× | 18 | 3,436 | 0.916 [0.911, 0.922] |
| 1.5–2.5× | 13 | 1,472 | 0.907 [0.901, 0.914] |
| ≥ 2.5× | 9 | 381 | 0.902 [0.880, 0.923] |
| **all** | 93 | 11,799 | **0.929 [0.925, 0.933]** |

![NLL ratio against data growth per task](growth_0.6b.svg)

The chart shows the 59 tasks with at least 30 answers and a v4 loss of at least 1 per 100
characters; near-zero losses give unstable ratios. Dot area grows with the number of answers.
The dashed line is the least-squares fit in log-log: NLL ∝ data^−0.086.

Largest gains, tasks with at least 30 answers:

| task | data v4 → v6.1 | NLL / 100 chars, v4 → v6.1 | ratio |
|---|---|---|---:|
| `sem.nli` | 7,119 → 23,565 | 2.31 → 1.76 | 0.76 |
| `cls.topic` | 22,755 → 18,162 | 3.61 → 3.01 | 0.83 |
| `sem.shared_unique` | 3,456 → 11,683 | 6.01 → 5.01 | 0.83 |
| `cls.custom_categories` | 9,801 → 43,793 | 2.58 → 2.22 | 0.86 |
| `sum.structured` | 6,967 → 20,034 | 13.60 → 11.67 | 0.86 |
| `tr.translate` | 75,179 → 101,766 | 12.35 → 10.92 | 0.88 |
| `sum.abstractive` | 40,471 → 99,403 | 30.72 → 27.43 | 0.89 |
| `tr.constrained_translate` | 17,052 → 36,905 | 11.10 → 9.90 | 0.89 |

`cls.topic` gained although its data shrank (0.8×): a sign of transfer between related tasks.

Worse than v4, tasks with at least 30 answers:

- `ext.schema_records`: 2.96 → 3.45, ratio 1.16. This is expected: v6.1 replaced its data with the
  schema-3 prompt and values (#185), and these v4 answers use the old format.
- The other tasks that got worse are short labels or spans whose loss is near zero: `seg.split`,
  `eval.instruction_compliance`, `eval.claim_coverage`, `seg.unit_align`, `ret.relevance_classify`,
  `eval.refine`, `ext.text_diff`. The ratios go up to 1.9, but the largest absolute change is 0.3
  per 100 characters.

### v6.1 validation set (18,964 answers)

On its own validation set the v6.1 student is at 0.831 [0.823, 0.837] of the v4 student. This
set favours v6.1, because it uses the new prompt presentations, pools and task variants of v5
and v6. For example, `morph.pos_tag` has unchanged data but a ratio of 0.04: the v4 student does
not know its new output format. The comparison therefore says little about data growth. It does
show how the new tasks were learned:

| new task | training examples | NLL / 100 chars, v4 → v6.1 |
|---|---:|---|
| `cls.text_traits` | 25,505 | 55.4 → 22.1 |
| `seg.chunk_boundaries` | 15,513 | 207.9 → 42.7 |
| `gen.continue` | 33,756 | 108.3 → 91.5 |
| `gen.text_from_brief` | 14,900 | 100.0 → 82.3 |
| `gen.text_from_brief_teacher` | 9,473 | 89.1 → 71.1 |
| `lex.lexical_relations` | 1,625 | 152.8 → 100.1 |
| `lex.word_sense` | 5,834 | 14.9 → 11.2 |
| `lex.expression_explain` | 788 | 51.9 → 39.5 |
| `ret.query_expansion` | 4,521 | 41.5 → 3.0 |
| `ext.entity_normalize` | 3,623 | 11.5 → 0.8 |

The 170 combined requests (several tasks in one prompt) fall to 0.47 of the v4 student's loss.

## Should the dataset be expanded further?

**Yes, but targeted.** What the 0.6B student shows:

1. **More data per task still helps.** The effect is consistent: ρ = −0.57, and it grows
   monotonically by bin. With the fit NLL ∝ data^−0.086, each doubling of a task gives about
   6 % lower NLL on that task. The tasks with the largest growth (≥ 2.5×) still gain the most,
   so there is no saturation at the amounts of v6.1.
2. **Returns are diminishing.** Another uniform 1.5× (about 3.8 M examples) would give about
   3.5 % lower answers NLL, at about 1.5× the training time (≈ 18 h for the 0.6B student, about
   2.5 days for Gemma 4 E2B).
3. **A fifth of the data is in near-solved tasks.** These are deterministic correction and
   morphology tasks and short labels: 29 tasks and 20 % of the examples, with a loss below 1 per
   100 characters. Expanding them is not worth it. Capping them would free compute for the tasks
   that respond.

Proposed for the next export:

- **Expand** the tasks that responded strongly and still have high loss:
  - summarisation: `sum.abstractive`, `sum.structured`, `sum.focused`, `sum.title`;
  - translation: `tr.translate`, `tr.constrained_translate`, `tr.crosslingual_summary`;
  - semantic relations: `sem.nli`, `sem.shared_unique`;
  - `gen.data_to_text`, `cls.topic`, `cls.custom_categories`.
- **Expand the small new tasks:** `lex.*`, `hist.orthography_normalize`,
  `sem.temporal_causal`, `sem.consolidate` and `seg.discourse_relation` have 0.8–2.6 k
  examples each.
- **Don't expand, and consider capping,** the near-solved tasks: for example
  `ret.relevance_classify`, the `corr.*` restoration tasks and `morph.pos_tag`.
- **Decide on the open-ended writing tasks** (`gen.continue`, `gen.text_from_*`) after the
  benchmark. Their NLL is high mostly because the answers are open-ended, so NLL doesn't say how
  much more data would help. Their plain-text gain is the clearest benefit of v6 so far.

Before committing to a large expansion:

- The larger students (1.7B, 2B, E2B) will show whether the data response is stronger or weaker
  at larger sizes. Larger models usually gain more from the same data.
- NLL is a proxy. The benchmark-guided expansion planned after v6 (#185) should confirm the
  gains on generated output.

## Limits

- **Likelihood only.** No generated output was evaluated yet (bench, judge).
- **Data and training length are confounded.** v6.1 had 37 % more steps. The tasks whose data did
  not grow improved by 1.4 %, which bounds the effect of the extra steps and of transfer from
  other tasks.
- **The data growth is not a controlled intervention.** The expanded tasks also got v5/v6 prompt
  changes, judge filtering (#179), new documents and new variants, so the per-task slope mixes
  quantity with quality.
- **One seed, one model size.**

## Reproduction

```bash
D=$CZECH_CORPUS_DATA/training
# perplexity, same texts as for the v4 students (ppl-135)
$D/logs/ppl-v6.sh qwen3-0.6b GPU
# answers on the v6.1 validation set, both students
python text_perplexity.py score --out $D/eval/ppl-v6val --sets answers \
  --answers $D/splits/prod-export-v6.1-s0/validation.jsonl $D/runs/qwen3-0.6b-prod-v{4,6}-lr5e-5-b128-s0/final
# per-task analysis and the chart
python docs/experiments/188/scripts/tasks.py \
  $D/eval/ppl-135/qwen3-0.6b-prod-v{4,6}-lr5e-5-b128-s0.jsonl \
  $D/splits/prod-export-v4-s0/train.jsonl $D/splits/prod-export-v6.1-s0/train.jsonl \
  out.json docs/experiments/188/growth_0.6b.svg
```
