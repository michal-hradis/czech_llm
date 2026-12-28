# Student training (#60, #62, #63)

How to fine-tune a small student model on a training export, and how the trainer works. For anyone
who wants to train or benchmark a student; the data comes from `czech-gen export`
([generation.md](generation.md), [production.md](production.md)).

`czech_train` does full-parameter supervised fine-tuning of small causal LMs (0.5–4B, starting with
`Qwen/Qwen3-0.6B-Base`) with the transformers `Trainer` and Accelerate: single GPU or single-node
DDP via `torchrun`; no FSDP, DeepSpeed or LoRA. Two paths train the same way and differ only in
speed: the reference (padded batches, SDPA) and the optimized one (packing, FlashAttention,
compiled layers), which is the one to use ([Optimized path](#optimized-path)).

## Quickstart

```bash
# 1. Environment: torch.compile needs a Python with headers (Python.h); a uv-managed Python has them.
uv venv --managed-python --python 3.13
uv sync --extra train --extra dev        # torch, transformers, accelerate, clearml, kernels (+ pytest)
export CZECH_CORPUS_DATA=/path/to/czech_llm_data

# 2. Tokenise into the cache, print statistics and the batch plan (optional: train does it too).
uv run czech-train prepare configs/training/qwen3-0.6b-pilot-fast.yaml [--world-size 2]

# 3. Train on one GPU (optimized path, 64 examples per step; pick an idle GPU).
CUDA_VISIBLE_DEVICES=0 uv run czech-train train configs/training/qwen3-0.6b-pilot-fast.yaml

# 3a. One 24 GB GPU (RTX 4090, A5500); --memory-gib caps PyTorch's memory on a card shared with other processes.
CUDA_VISIBLE_DEVICES=0 uv run czech-train train configs/training/qwen3-0.6b-pilot-24gb.yaml --memory-gib 17.5

# 3b. DDP: keep per-device batch x accumulation x GPUs = 64 (here 32 x 1 x 2).
CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --nproc-per-node 2 -m czech_train.cli train \
    configs/training/qwen3-0.6b-pilot-fast.yaml --set training.gradient_accumulation_steps=1

# 4. Continue an interrupted run from its last checkpoint.
uv run czech-train train configs/training/qwen3-0.6b-pilot-fast.yaml --resume

# 5. The final model is exported to runs/<name>/final/; export an intermediate checkpoint with
uv run czech-train export $CZECH_CORPUS_DATA/training/runs/qwen3-0.6b-pilot-fast/checkpoints/checkpoint-1000 --out DIR

# 6. Evaluate on bench-0.2: see Evaluating a student below.
```

* The presets train on the pilot export. For the production export, override the data:
  `--set 'data.train=["${CZECH_CORPUS_DATA}/generation/prod-export-v2/train.jsonl"]'` (variables are
  expanded after overrides) and give the run its own `--set name=...`. `prod-export-v2` is the
  corrected export of #65 ([production.md](production.md#corrected-export-65)), with its token
  statistics for the Qwen3-0.6B tokenizer; the first `prod-export` has mixed-address instructions.
  `prod-export-v3` adds the second production dataset (1.40M examples;
  [production2.md](production2.md)).
* Any config value can be overridden with `--set key.path=value` (repeatable; the value is parsed as
  YAML, e.g. `--set training.learning_rate=1e-5 --set clearml.tags=[a,b]`).
* ClearML reads `~/clearml.conf` (or `CLEARML_CONFIG_FILE`, or `CLEARML_API_*` variables). Without
  credentials the run reports offline ([ClearML](#clearml)).
### Evaluating a student

Evaluation is not integrated into the trainer yet (#61). The manual route is the benchmark
pipeline of [inference.md](inference.md#benchmark-evaluation) with the exported model.
Outputs contain benchmark text, so they stay under `$CZECH_CORPUS_DATA`.

```bash
# terminal 1: serve the exported model (vLLM runs from its own environment, docs/inference.md)
GPUS=0 PORT=8015 MODEL=$CZECH_CORPUS_DATA/training/runs/qwen3-0.6b-pilot-fast/final SERVED_NAME=student \
    VLLM=/path/to/vllm-venv/bin/vllm scripts/serve_vllm.sh

# terminal 2: wait for the server, then requests -> answers -> automatic scores
until curl -sf http://127.0.0.1:8015/v1/models >/dev/null; do sleep 10; done
R=$CZECH_CORPUS_DATA/runs/student-qwen3-0.6b-pilot-fast; V="--version bench-0.2"
uv run czech-bench requests $V --out $R/requests.jsonl
uv run czech-infer run --config configs/inference/vllm_local.yaml --model student \
    --requests $R/requests.jsonl --out $R/gen
uv run czech-infer export $R/gen --requests $R/requests.jsonl --out $R/predictions.jsonl --strict
uv run czech-bench score $V $R/predictions.jsonl --out $R/results.json --per-case $R/cases.jsonl

# LLM judge for the open-ended cases (summaries, modernization): their primary quality metrics
uv run czech-bench judge-requests $V $R/predictions.jsonl --out $R/judge_requests.jsonl --model student
OPENROUTER_API_KEY=... uv run czech-infer run --config configs/inference/openrouter_primary.yaml \
    --requests $R/judge_requests.jsonl --out $R/judge
uv run czech-infer export $R/judge --kind judgements --out $R/judgements.jsonl
uv run czech-bench judge-score $V $R/predictions.jsonl $R/judgements.jsonl --results $R/results.json \
    --retry-out $R/judge_retry.jsonl     # retry invalid judgements as in docs/inference.md
```

Without the judge stage, `results.json` has only the automatic metrics; the open-ended cases
then lack their primary scores. `vllm_local.yaml` sends
`chat_template_kwargs: {enable_thinking: false}`, which must match the
`data.chat_template_kwargs` the student was trained with ([Outputs](#outputs-and-export)).

### Perplexity comparable between models

The eval loss in the training log is per token, so it cannot be compared between models with different
tokenizers. `scripts/text_perplexity.py` divides the summed negative log-likelihood of the same texts by their
words (word perplexity) or characters (bits per character) instead. It scores held-out corpus documents as plain
text (`raw`) and as a chat answer (`chat`), and the reference answers of a training export's validation file
(`answers`). `RUN/final:base` scores the untrained base model of a run.

```bash
D=$CZECH_CORPUS_DATA; R=$D/training/runs; O=$D/training/eval/ppl
CUDA_VISIBLE_DEVICES=0 uv run python scripts/text_perplexity.py score --out $O \
    --docs $D/dataset/v0.3/validation.jsonl.gz --answers $D/training/splits/<export>/validation.jsonl \
    $R/<run>/final $R/<run>/final:base
uv run python scripts/text_perplexity.py report $O --reference <run>    # paired differences, bootstrap intervals
```

Results hold counts and likelihoods per text, never the text. Perplexity measures how well a model predicts
given text, not the quality of what it writes; use it next to the benchmark. Base models have not been trained
on our chat format, so read their `raw` and `chat` results together.

### Commands

| command | does | options |
|---|---|---|
| `prepare CONFIG` | tokenise into the cache, print statistics and the batch plan | `--world-size N`, `--num-proc N`, `--set` |
| `train CONFIG` | train, checkpoint, export `final/` (launch with `torchrun` for DDP) | `--resume`, `--allow-config-change`, `--memory-gib` (cap PyTorch's memory per process, for a shared GPU), `--set` |
| `bench CONFIG` | training throughput and peak memory, no checkpoints or eval | `--steps` (60), `--warmup` (15), `--memory-gib` (cap: a shared or emulated smaller card), `--set` |
| `export CHECKPOINT` | BF16 HF model for inference | `--out DIR` (required) |

`bench` writes `$CZECH_CORPUS_DATA/training/bench/<name>/bench.json` and refuses an existing one,
so each benchmark needs its own name (`--set name=...`). Warm-up plus measured steps must fit in
one epoch.

### Presets (`configs/training/`)

All give 64 examples per optimizer step and pin the model revision; all but `-24gb` are for one RTX PRO 6000 (96 GB).

| preset | path | micro-batch × accumulation |
|---|---|---|
| `qwen3-0.6b-pilot-fast` | optimized | 32 × 2 |
| `qwen3-0.6b-pilot-24gb` | optimized + activation budget + chunked loss, for 24 GB cards (verified on an RTX 4090, [24 GB GPUs](#24-gb-gpus)) | 16 × 4 |
| `qwen3-0.6b-pilot` | reference (padded, SDPA) | 4 × 16 |
| `qwen3-1.7b-pilot`, `qwen3-4b-pilot`, `eurollm-1.7b-pilot` | optimized | 16 × 4, 4 × 16, 16 × 4 |
| `qwen3.5-2b-pilot` | padded `batch_rebalance` + compiled layers ([Models](#models)) | 8 × 8 |

## Configuration

A YAML file over the defaults in `czech_train/config.py` (the defaults are documented there).
Unknown sections, and unknown keys in `model`, `data` and `clearml`, are errors.

| section | keys (default) |
|---|---|
| `name` | run name: the run directory and the ClearML task name (required) |
| `seed` | model/Trainer seed, data order and the validation split (0) |
| `output_root`, `cache_root` | `${CZECH_CORPUS_DATA}/training/runs`, `.../training/cache` |
| `model` | `name` (Hub id or local directory), `revision` (`main`; resolved to a commit and recorded), `attn_implementation` (`sdpa`), `dtype` of the weights (`float32`), `use_kernels` (`false`), `supervised_logits_only` (`true`), `loss_chunk_tokens` (null), `compile_layers` (`false`), `activation_memory_budget` (null; see [24 GB GPUs](#24-gb-gpus)) |
| `data` | `train` and `validation` export files, `val_fraction` (0.01), `max_length` (4096), `chat_template_kwargs`, `chat_template` (Jinja file, for models without one), `end_token` (`eos`), `packing` (`false`), `max_tokens_per_device` (null) |
| `training` | passed unchanged to `transformers.TrainingArguments`, so any Trainer option works |
| `clearml` | `enabled`, `project`, `tags`, `offline` (null = offline when there are no credentials or the server does not answer) |

* `training.output_dir`, `seed`, `run_name` and `resume_from_checkpoint` are set by the runner and
  refused in the config.
* `report_to` must stay `none`: ClearML reporting is done by `czech_train` with uploads disabled.
* `push_to_hub` and every `hub_*` option are refused, and the runner passes `push_to_hub=False`:
  checkpoints and models are never uploaded.
* `model.use_kernels: false` matters: transformers 5 otherwise swaps in Hub kernels (Liger RMSNorm
  through Triton) without being asked.

## Data

**Examples.** Each export line is one example. Its `messages` end with the assistant target;
earlier messages are context. Several `data.train` files are concatenated. To vary presentation
across epochs, export with `presentations: E` in `configs/presentation/export.yaml`: the file then
holds E renderings of every record, and one Trainer epoch covers the data E times, shuffled
together ([instructions.md](instructions.md)).

**Encoding.** Each example is encoded the way inference sees it:
* *Prompt:* the chat template applied to the earlier messages with `add_generation_prompt=True` and
  `data.chat_template_kwargs`.
* *Response:* what the template appends for the assistant message, cut at the template's end token
  and closed with the end-of-response token.

The prompt is tokenised on its own and the response as its continuation, so the training prompt
matches the served prompt token for token. For Qwen3 with `{enable_thinking: false}`, the prompt
ends with an empty `<think>\n\n</think>\n\n` block and the response is `content<|endoftext|>`.

**System messages and multi-turn examples** (#138, [instructions.md](instructions.md#prompt-structure-138)).
A system message and the earlier user and assistant turns of a follow-up example are all prompt:
only the last assistant turn is supervised, as in a single-turn example. Checked with the real
Qwen3 (0.6B-Base) and Qwen3.5 templates and with `chatml.jinja`: the system message is rendered
first, an earlier assistant turn is rendered without a `<think>` block (as the template renders
conversation history at inference) and the last answer gets the empty think block of the
generation prompt. A combined-request example whose parts (`meta.structure.parts`) include a
held-out composition is refused like the composition itself.

**Loss and end token.** The loss covers the response tokens only, the end token included. Every
answer ends with the model's own EOS (`data.end_token: eos`: `<|endoftext|>` for Qwen3, `</s>` for
EuroLLM), not with the template's `<|im_end|>`: a base model already uses its EOS to end a text,
whereas `<|im_end|>` is untrained (EuroLLM's embedding of it is zero). The prompt still follows the
chat template. `null` selects the template's token; a token string selects that token. Changing it
builds a new cache and is not compatible with resuming older runs.

**Empty answers.** An empty assistant string is a legitimate answer (nothing to extract, nothing to
change; #24). It is trained as the end token alone. The statistics count such examples per split
and task (`empty_targets`).

**Plain text (language-model replay, #137).** A line with `text` instead of `messages` is plain
text: no chat template, and the loss covers every token of the text and the end token after it. The
text follows a document separator as in pretraining (the tokenizer's BOS if it has one, otherwise the
end token, i.e. `<|endoftext|>` for Qwen), which is the one-token prompt and is not a target. Such a
line still needs `meta.task_id` (`lm.text`) and `meta.sources`, so the split treats it like any other
example. A line with both `text` and `messages`, or neither, stops the build. `scripts/lm_replay.py`
writes such a file from clean prose of the dataset's train split (benchmark exclusions, the
prod4-writing quality band, documents with a writing-task target skipped); its docstring has the
selection rules, and a manifest next to the output records counts and words per source. Why: after
v4 training every student predicts held-out Czech worse as plain text than its base model (#168,
`scripts/text_perplexity.py`), whose raw set is also the before/after check for a replay mix.

**File weights.** A `data.train` entry may be `{path: ..., weight: w}`. The file's training examples
are used w times per epoch: the whole part of w for every example, plus one more for a seeded share
equal to the fraction (`weight: 0.5` keeps about half, counted as `weight_subsample` among the
dropped examples). A repeated example is stored once in the cache and indexed several times;
validation examples drawn from the file (`val_fraction`) are not weighted. With every weight 1 the
cache key is the same as for plain paths, so existing caches and runs are unaffected.

```yaml
data:
  train:
    - ${CZECH_CORPUS_DATA}/training/splits/v5-s0/train.jsonl
    - {path: "${CZECH_CORPUS_DATA}/training/replay/lm-replay-v0.3.jsonl", weight: 1}
  validation: [...]
```

Size the replay file (`--words`) for the share of supervised tokens you want; the cache statistics
report `response_tokens` per task, `lm.text` included.

**Dropped examples** (counted in the cache statistics):
* no assistant target, or one whose content is missing or not a string (`invalid_target`); a
  plain-text line whose text is empty or not a string (`invalid_text`);
* a template that does not render as prompt + response;
* no end token;
* a text containing a control token such as `<|im_end|>` or the EOS string
  (`control_token_in_text`), which would be read as chat structure or end of answer;
* longer than `max_length`;
* split conflicts (`split_straddle`, `validation_overlap`; below).

**Validation split.** The two splits never share a source document. The split key of a source is
`meta.sources[].unit` when the export gives it, otherwise its `component` (the dataset's connected
document component) without a `base:` prefix, failing that the document id; an example without
sources is keyed by its record id or a hash of the messages. Keys are joined into **split units**
when some document occurs under both: an export can mix dataset versions, and v0.3 names a
component carried over from v0.2 `base:<component>` and may join several v0.2 components into one
(#135: the per-key rule put 799 of the 1,526 validation documents of `prod-export-v4` into
training as well).
* *From `data.train`:* a unit goes to validation when any of its keys falls into `val_fraction`
  (seeded hash of the key), so every key the earlier per-key rule held out is still held out. An
  example goes to validation if all its units are held out, to training if none is, and is dropped
  if it has units on both sides (`split_straddle`; 419 of the 95,368 pilot examples, mostly
  multi-document ones).
* *Separate files:* `data.validation` exports are used whole; training examples sharing a unit
  with them are dropped (`validation_overlap`).

For a fixed split across runs, write the files once and train with `data.validation`:

```bash
czech-train split $D/generation/prod-export-v5/train.jsonl --out $D/training/splits/v5-s0 \
    --fraction 0.01 --seed 0 --fixed-validation $D/training/splits/prod-export-v4-s0/validation.jsonl
czech-train check-split train=.../train.jsonl validation=.../validation.jsonl validation_new=.../validation_new.jsonl
```

`split` copies the established validation file(s) byte for byte into `validation.jsonl` (so
validation loss stays comparable between runs even when a new export renders, replaces or drops
those records) and holds out every split unit of every source of those examples, whether or not the
new export still contains them; it refuses a fixed validation example without `meta.sources`. New
renderings of the fixed records are dropped (`fixed_rerendered`), the other examples of held-out units
go to `validation_new.jsonl`, and `split.json` records counts (including fixed records missing from the
export and duplicate ids), hashes and the audit. Both split paths (`split` and the trainer's
`data.validation` / `val_fraction`) refuse a held-out composition, also as a part of a combined
request. `check-split` (also run by `split`, which fails on a leak) needs a file named `train` and
counts documents, components, keys and units that it shares with each other file; all must be zero. The export writes `unit` per source
(`czech_gen.present.export.split_unit`).

The cache build records the distinct source keys of each split and their intersection
(`stats.json` → `sources`, also in `run.json`) and refuses to continue if it is not empty. The
benchmark is held out at generation time (exclusion manifest, #4/#7); the validation split is for
model selection.

**Cache.** Tokenisation runs once, in parallel processes, into `<cache_root>/<key>/` (`tokens.npy`,
`index.npy`, `tasks.json`, `stats.json`). The key covers the export contents, model revision, chat
template and kwargs, end token, `max_length` and the split, so any change builds a new cache. The
pilot export (95k examples, 48.7M training tokens for Qwen3) takes about 18 s. The cache can be
deleted at any time.

## Training

**Precision.** Weights load in FP32. `training.bf16: true` runs forward and backward under BF16
autocast; master weights, gradients and the fused AdamW state (`adamw_torch_fused`) stay FP32.

**Loss normalisation.** The causal-LM loss is summed over supervised tokens and divided by the
number of supervised tokens in the whole optimizer step: all accumulated micro-batches and, with
`average_tokens_across_devices` (default), all DDP ranks. Every response token weighs the same
whatever the batching (checked by a CPU test).

**Evaluation loss.** The mean over all supervised validation tokens, whatever the evaluation batch
size, layout or number of GPUs; ranks share the validation batches without repeating an example.
(The Trainer's own value averages batch means; values from before #62 are not comparable.)

**Batching** (`training.train_sampling_strategy`, unless `data.packing`). Both are the Trainer's own
samplers, fed the cached lengths and re-seeded from (seed, epoch), so a resumed run sees the same
order:
* `group_by_length` (default, the reference): shuffled, length-grouped, padded micro-batches of
  `per_device_train_batch_size`. The longest batch comes first, so an out-of-memory error shows at
  step 1.
* `batch_rebalance`: a fixed number of samples per optimizer step, micro-batch sizes varied to
  balance padded cost across accumulation steps and ranks.

**Batch plan.** `prepare` and `train` log the planned padding efficiency and the largest
micro-batch in padded tokens. `data.max_tokens_per_device` is only a preflight check: the run stops
if the planned largest micro-batch exceeds it. It does not size batches by a token budget.

**Memory.** For a 151k-token vocabulary FP32 logits are about 0.6 MB per token, so by default
logits are computed only for supervised positions (`model.supervised_logits_only`; 24% of the
pilot tokens). With all logits, 8 × 3,553 tokens ran out of memory on 96 GB; hence 4 per device in
the reference preset (peak 62–65 GiB at the longest micro-batch, 4 × 3,553).

## Optimized path

`qwen3-0.6b-pilot-fast.yaml` changes three things against the reference; data, loss, optimizer and
precision stay the same:
* `data.packing: true`: a micro-batch is whole examples concatenated without padding. Every
  optimizer step is 64 *random* examples (not length-grouped), split into micro-batches of nearly
  equal token counts across accumulation steps and ranks.
* `model.attn_implementation: flash_attention_2`: a prebuilt kernel
  (`kernels-community/flash-attn2`, via the `kernels` package, a dependency of transformers 5), given the
  example boundaries, so attention never crosses examples.
* `model.compile_layers: true`: `torch.compile` of each decoder layer with dynamic shapes. It fuses
  the element-wise work (RMSNorm, rotary, MLP), otherwise about a third of the GPU time. About 15 s
  at the start.

**Packing check.** With `data.packing`, `train` and `bench` first replace one packed example by
other tokens and require the loss of the next one to stay bit-identical, and stop otherwise. This
catches attention without the block mask and recurrent layers that ignore example boundaries.

**Packing and `use_cache`.** With SDPA and a model's default `use_cache=True`, transformers does
not build the mask that separates packed examples. The packed collator therefore passes
`use_cache=False`; keep it when changing the collator.

**Measured (2026-12-22)** with `czech-train bench` on the pilot export (RTX PRO 6000 Blackwell
Max-Q, 300 W; 64 examples per step, 100 steps after 15 warm-up). Peak memory is allocated memory
over training steps, including the planned micro-batches with the most tokens and the most
supervised tokens; it does not cover evaluation, checkpoints or export.

| configuration (examples × accumulation) | tokens/s | response tokens/s | examples/s | step | peak memory | GPU util. | pilot epoch |
|---|---|---|---|---|---|---|---|
| reference, all logits (4 × 16) | 17.5k | 4.3k | 33.6 | 1.91 s | 66.6 GiB | 87% | 46 min |
| + supervised logits only | 19.0k | 4.7k | 36.4 | 1.76 s | 51.1 GiB | 81% | 43 min |
| packing + FlashAttention (16 × 4) | 30.1k | 7.3k | 57.7 | 1.11 s | 38.5 GiB | 98% | 27 min |
| **+ compiled layers (32 × 2)**: `-fast` preset | **46.5k** | 11.3k | 89.0 | 0.72 s | 47.9 GiB | 99% | **17 min** |
| same, 64 × 1 | 45.0k | 11.0k | 86.1 | 0.74 s | 83.4 GiB | 99% | 18 min |
| same, 8 × 8, capped at 22.5 GiB (the first 24 GB preset) | 40.8k | 9.9k | 78.1 | 0.82 s | 19.8 GiB | 86% | 20 min |
| reference, 2 GPUs (4 × 8 × 2) | 31.5k | 7.7k | 60.5 | 1.06 s | 68.8 GiB | 86% | 26 min |
| **optimized, 2 GPUs (32 × 1 × 2)** | **81.8k** | 19.9k | 156.6 | 0.41 s | 52.4 GiB | 99% | **10 min** |

* Two GPUs give 1.8× one GPU at the same 64 examples per step.
* Padding efficiency is 0.997 for the length-grouped reference and 1.0 packed: the gain comes from
  faster attention, fused operations and larger micro-batches, not from padding. What remains is
  mostly matrix multiplication at the card's power limit.
* **Production estimate (rough).** The production export (905,235 examples) is about 10× the
  pilot export's size, i.e. roughly 480M Qwen3 tokens, about 3 h per epoch on one GPU with the
  `-fast` preset. Run `czech-train prepare` on it for the real token count.

**Correctness.** Gradients of a full step (64 real examples), against the same step in FP32:

| cosine similarity to the FP32 gradient | step A | step B |
|---|---|---|
| reference (BF16, SDPA, padded) | 0.9893 | 0.9995 |
| optimized | 0.9995 | 0.9995 |

The number of targets is identical and all parameters get gradients. In 60-step runs the initial
eval loss agreed (0.7364, reference 0.7362); after 60 steps it was 0.350 (reference 0.372, one run
each). Resuming the optimized run from step 30 gave weights within 1e-4 of the uninterrupted ones.

**Tried and not used:**
* *Liger kernels* (RMSNorm, rotary, SwiGLU): same speed as compiled layers (46–48k tokens/s), an
  extra dependency. Its fused cross-entropy was slower (21–29k tokens/s) and saved 3–6 GiB on top
  of supervised-only logits.
* *FlashAttention 3:* the prebuilt kernel does not support Blackwell GPUs.
* *Activation checkpointing* (`training.gradient_checkpointing`): halves the speed on an RTX 4090
  ([24 GB GPUs](#24-gb-gpus)). *Unsloth:* not tested.

### 24 GB GPUs

`qwen3-0.6b-pilot-24gb.yaml`: the optimized path with the same data, 64 examples per step, loss and optimizer, plus
two memory options:
* `model.activation_memory_budget: 0.3`: `torch.compile` keeps 30% of each layer's activations for the backward pass
  and recomputes the rest, mostly the FP32 norms and element-wise products. Fused into the compiled kernels, the
  recomputation is cheap.
* `model.loss_chunk_tokens: 1024`: the loss over the supervised positions is computed in chunks of 1,024 under
  activation checkpointing, so at most 1,024 × 151,936 logits exist at a time, also in the backward pass. The CPU
  tests check that loss and gradients equal those of the unchunked path. Only for Qwen3 (refused for other
  architectures): it replaces the model's own forward from the decoder output on, which is equivalent only
  where that is just the output projection and the standard loss, not e.g. Gemma's logit soft-capping.

**Measured** on an RTX 4090 (450 W) with `czech-train bench`, 100 steps after 15 warm-up steps, PyTorch capped
at 17.5 GiB (`--memory-gib`): the card was shared, and the process had to stay below 19 GB with about 5 GB free
for others. *Process* is the largest `nvidia-smi` reading of the process, CUDA context included. Data: the
local part of the pilot regenerated on this machine (see *Data* below), 48k examples:

| configuration (examples × accumulation) | tokens/s | response tokens/s | examples/s | step | peak allocated | process | GPU util. | power | pilot epoch |
|---|---|---|---|---|---|---|---|---|---|
| first 24 GB preset (8 × 8) | out of memory (1.5 GiB of logits) | | | | | | | | |
| same, 4 × 16 | 16.3k | 5.5k | 34.8 | 1.84 s | 15.4 GiB | 16.5 GiB | 67% | 304 W | 50 min |
| + budget 0.3 + chunked loss, 8 × 8 | 20.1k | 6.8k | 42.9 | 1.49 s | 13.8 GiB | 15.0 GiB | 90% | 393 W | 40 min |
| **+ budget 0.3 + chunked loss, 16 × 4: preset** | **22.8k** | 7.8k | 48.7 | 1.31 s | 16.3 GiB | 17.6 GiB | 98% | 427 W | **36 min** |
| budget 0.3 without chunked loss, 16 × 4 | out of memory (2.4 GiB of logits) | | | | | | | | |

*Pilot epoch* is the pilot export's 48.7M tokens at the measured rate. The production export, roughly 480M tokens (above), would take about **5.9 h per epoch**. The PRO 6000 `-fast` preset is 2.0× faster.

**End to end** with the preset and `--memory-gib 17.5`:
* 120 steps with validation at 0, 40, 60 (after the resume), 80 and 120. The eval loss went 0.459 → 0.163 → 0.148 → 0.138 → 0.132.
* SIGTERM after checkpoint 60, `--resume` from it, then the final export.
* Peak 16.3 GiB allocated and 17.6 GiB for the process, including validation and saving checkpoints.
* ClearML reported offline because the server answered with HTTP 502 (see [ClearML](#clearml)).
* Validation of 467 examples takes 3.3 s.
* A checkpoint (6.7 GB: FP32 weights and optimizer state) takes about 8 s to save.
* Compilation and warm-up take 27–35 s.

**Why it is slower than on the RTX PRO 6000:**
* *CPU overhead.* The machine has a Ryzen 5 2600X, and a micro-batch costs about 100 ms of CPU time (Python,
  autograd, kernel launches) whatever its size. The profile of a 2k-token micro-batch: 165 ms CPU, 96 ms GPU.
  * Forward and backward of one micro-batch: 107 ms at 1k tokens, 108 ms at 2k and 142 ms at 4k.
  * Small micro-batches therefore leave the GPU idle: 4 × 16 reached 67% utilisation, 2 × 32 8.6k tokens/s at 45%.
  * Fewer, larger micro-batches are what makes the preset fast. The cap on the allocator caused no slowdown:
    `alloc_retries` stayed at 0–2.
* *Memory.* A token costs about 1.75 MB of activations with FP32 weights under BF16 autocast. Static memory is
  8.9 GiB: FP32 weights 2.2 GiB, gradients 2.2 GiB, AdamW state 4.4 GiB. The bf16 weight copies of autocast add
  1.1 GiB during the step.

**Memory options measured** on single 4k-token micro-batches (forward and backward, without optimizer state). The
budget 0.3 more than halves the activations for 13% more time per token:

| option | peak | time | tokens/s |
|---|---|---|---|
| compiled layers | 11.5 GiB | 138 ms | 30.7k |
| + `activation_memory_budget` 0.5 | 8.5 GiB | 154 ms | 27.5k |
| + `activation_memory_budget` 0.3 (0.1 the same) | 7.8 GiB | 159 ms | 26.8k |
| + `activation_memory_budget` 0.0 | 7.9 GiB | 163 ms | 26.1k |
| gradient checkpointing, compiled or not | 6.2 GiB | 267 ms | 15.9k |
| + chunked loss, 8k tokens | 6.8 GiB | 566 ms | 14.8k |

The chunked loss does not change the peak of a single 4k micro-batch, where activations dominate. In whole steps,
the largest micro-batches hold up to 3,300 supervised tokens, and their logits would no longer fit; see
*budget 0.3 without chunked loss* above. Gradient checkpointing works with compiled layers, but it disables
their benefit and adds a full recomputation, so it is no faster than the 4 × 16 setting that needs neither option.

**Headroom.** A stress run with 18 × 4 (72 examples per step, micro-batches up to 10.6k tokens, more than the
pilot's at 16 × 4) peaked at 16.7 GiB allocated and 17.8 GiB for the process: it ran at 23.1k tokens/s within the cap.

**Data.** The pilot export (#8) lives on the PRO 6000 machine, which this one could not reach. The 24 GB
measurements therefore use the local part of the pilot (`pilot_local.yaml` and `pilot2_local.yaml`), regenerated
here with the same configs and seed, without the teacher part:

| | local export | pilot export |
|---|---|---|
| examples | 48,656 | 95,368 |
| tokens | 22.7M | 48.7M |
| mean length | 472 | about 520 |
| longest | 2,977 | about 3,550 |
| response tokens | 34% | 24% |

* Lengths are close, so the token counts per micro-batch are comparable.
* Its larger share of response tokens makes it the harder case for the logits.
* The stress run covers the pilot's somewhat larger micro-batches.

Packing balances the token counts of micro-batches, so for memory the micro-batch size in tokens matters more than
the longest example.

**Presets:**
* *A dedicated 24 GB card:* the preset runs as is. The cap is only needed when other processes share the GPU.
* *A shared card with less than 17.5 GiB:* use 8 × 8 (`--set training.per_device_train_batch_size=8 --set
  training.gradient_accumulation_steps=8`). It peaked at 15.0 GiB for the process and is 12% slower.

## Models

Any causal LM that transformers loads can be trained by setting `model.name` and `model.revision`.
Measured with `bench` (2026-12-22) on one RTX PRO 6000, 64 examples per step, over 25–50 steps
(the 0.6B over 100):

| preset | pilot tokens | micro-batch | tokens/s | peak memory | pilot epoch |
|---|---|---|---|---|---|
| `qwen3-0.6b-pilot-fast` | 48.7M | 32 × 2 | 46.5k | 47.9 GiB | 17 min |
| `qwen3-1.7b-pilot` | 48.7M | 16 × 4 | 19.8k | 55.8 GiB | 41 min |
| `qwen3-4b-pilot` | 48.7M | 4 × 16 | 7.1k | 79.8 GiB | 1.9 h |
| `eurollm-1.7b-pilot` | 37.5M | 16 × 4 | 24.1k | 42.3 GiB | 26 min |
| `qwen3.5-2b-pilot` | 39.7M | 8 × 8 | 14.0k | 50.3 GiB | 47 min |

Compare models by epoch time, not tokens/s: for the same Czech examples EuroLLM needs 23% fewer
tokens than Qwen3, and Qwen3.5 18% fewer. The same factor applies at inference. Production epochs
are roughly 10× the pilot epoch (above).

**Qwen3.5** has recurrent layers (gated delta net with a short convolution) in 18 of its 24 layers.
Without `flash-linear-attention` (`uv sync --extra train --extra train-qwen35`) they fall back
to a reference implementation: a clean-install bench took 8 min of warm-up instead of 30 s and a
60 % longer epoch. To pack, they also need `causal-conv1d` built against torch's CUDA
version (13.2 at the time of writing), which needs a matching CUDA toolkit to build. The preset therefore uses padded `batch_rebalance` batches
(padding efficiency 0.88), which are safe because the layers only look back. Compilation takes
about 3 min.

**Models without a chat template** (EuroLLM base, SmolLM3 base) need `data.chat_template`, a Jinja
file; `configs/training/templates/chatml.jinja` fits those with `<|im_start|>`/`<|im_end|>` tokens.
The export contains it.

**Stopping.** With the native EOS, 12 of 12 greedy validation answers of EuroLLM-1.7B stopped after
60 training steps, and 10 of 12 of Qwen3-1.7B after 30 (limit 120 new tokens). With `<|im_end|>`
as end token it was 0 of 12 for both.

## Resuming

`--resume` continues from the last checkpoint in `checkpoints/`. Before training it compares the
run with the stored `config.yaml` and `run.json`:

| check | on mismatch |
|---|---|
| config (ClearML section excluded) | refused unless `--allow-config-change` |
| tokenised cache key (export contents, tokenizer, template, `max_length`, split) | always refused; catches an export regenerated under the same path |
| resolved model commit | always refused; catches a moved branch. Model and tokenizer load from the commit |
| batch layout (world size, samples per step) | refused unless `--allow-config-change` (logs a warning) |

SIGTERM (`kill`, scheduler preemption) stops the run; resume from the last saved checkpoint.

## Outputs and export

Everything goes to `<output_root>/<name>/` on the data filesystem: models trained on restricted
texts are never committed or uploaded.

| path | contents |
|---|---|
| `config.yaml` | the resolved config; `--resume` checks it |
| `run.json` | config hash, model commit, end token and template kwargs, cache key and data statistics (with the split's source counts), batch plan, git commit, versions, GPUs, start/finish, final metrics, resume count |
| `checkpoints/checkpoint-N/` | resumable Trainer state (FP32 weights, optimizer, scheduler, RNG, tokenizer); `save_total_limit` kept |
| `final/` | the inference export |
| `clearml_task_id` | the online ClearML task, so a resumed run continues it |
| `clearml_task_id.offline` | offline sessions of the run (one per start without a server), to import into that task later |

**Export** (`final/`, or `czech-train export` for a checkpoint):
* a BF16 HF model with the chat template and the base model's *original* tokenizer files
  (re-saving them changed EuroLLM's tokenisation; the export checks that the result tokenises as in
  training);
* `generation_config.json` with the end-of-response token first in `eos_token_id`;
* `czech_train.json`: run, step, base model and revision, `chat_template_kwargs`, end token, config
  hash and cache key.

Serve it with the same `chat_template_kwargs`; no stop settings are needed, because vLLM reads the
EOS from `generation_config.json`. Checked (2026-12-22, vLLM 0.35) on 40 validation prompts with
short answers each for Qwen3-0.6B, EuroLLM-1.7B and Qwen3.5-2B after 20–60 training steps: every
answer stopped by itself and all prompt tokens were identical to those of training.

## ClearML

* **Sent** (main process only): configurations (`config`, `run`, per-task data statistics); the
  Trainer's scalars (loss, grad norm, learning rate, tokens/s, eval loss, peak GPU memory);
  end-of-training summaries.
* **Never sent:** the task is created with `output_uri=False` (no artifact or model upload,
  whatever `default_output_uri` says) and `auto_connect_frameworks=False` (no `torch.save` hooks, so
  checkpoints are not registered as models). No weights, checkpoints or examples.
* **Resumed runs** continue the same task (`clearml_task_id`) with the automatic iteration offset
  disabled (`continue_last_task=0`). The Trainer's scalars use absolute global steps, so curves
  continue at the right steps.
* **SIGTERM.** Online, ClearML's own handler swallowed the signal and training continued. The
  tracker replaces it with a handler that closes the task (at most 30 s) and then terminates.
* **Offline mode.** The session is stored under `~/.clearml/cache/offline/`; upload it later with
  `clearml-task --import-offline-session <zip>`. A run also reports offline, with a warning, when
  the configured API server does not answer its ping within 10 s. Such a resume leaves
  `clearml_task_id` unchanged and lists its session in `clearml_task_id.offline`, so the next online
  resume continues the original task; importing the offline sessions into it stays manual
  (`Task.import_offline_session`).
* **Stalls.** The offline `close()` once stalled after a finished run; it is capped at 300 s with a
  warning, and outputs are written before it. `Task.init` hangs while the server fails: the
  client retries without a time limit, as it did with HTTP 502 on 2026-12-23, the likely cause of an
  earlier unreproduced stall. Hence the ping above; should `Task.init` hang anyway, a watchdog writes
  all thread stacks to the log after 120 s.

## Tests and verified runs

**CPU tests** (`tests/test_train.py`, a tiny Qwen3 with an offline tokenizer, about 30 s): config
overrides and refused keys; encoding equal to the served prompt, labels, end token and drop
reasons; empty answers; source-disjoint validation (both modes); cache reuse and invalidation,
parallel = serial tokenisation; collators and samplers (seeding, coverage, packed balance and
resume); packed vs padded loss and gradients; the packing check; bench memory probes; eval loss
independent of batching; ClearML init arguments; train → export → resume bit-identical to an
uninterrupted run; resume refusals; per-token loss normalisation; two ranks = one.

```bash
.venv/bin/python -m pytest -q tests/test_train.py
```

**Verified on GPUs (2026-12-22, before the #62 changes):**
- a 1-GPU and a 4-GPU DDP smoke run of the reference preset on the pilot export;
- resuming the DDP run from step 20 reproduced the later losses to about 1e-4;
- an online ClearML run, SIGTERMed and resumed, reported without an iteration offset.

**Clean install (2026-12-23):** a fresh Python 3.12 environment with a non-editable
`pip install '.[train,dev]'` passes `tests/test_train.py`. `czech-train bench` (2 warm-up and
3 measured steps on one RTX PRO 6000) runs every preset in `configs/training/`. The Qwen3.5
preset also needs `--extra train-qwen35`.

Current throughput is in [Optimized path](#optimized-path).

**Production runs (#120, 2026-12-23/24):** four one-epoch runs of Qwen3-0.6B-Base on
`prod-export-v3` with the fast preset (learning rate 2e-5 / 5e-5 × effective batch 64 / 128), each
about 5.2 h on one RTX PRO 6000, with validation, checkpoints, export, ClearML reporting and the
bench-0.2 evaluation. Results, intervals and the selected model are in
[experiments/120/report.md](experiments/120/report.md).

**Czech fluency of D (#137, 2026-12-27):** held-out perplexity in raw and chat format, and open-ended
generation on 32 prompts against Qwen3-0.6B instruct: [experiments/137/report.md](experiments/137/report.md).

## Known limits

* The 24 GB preset is verified on an RTX 4090 with the local part of the pilot, not the full pilot
  export ([24 GB GPUs](#24-gb-gpus)); not measured on an A5500 (same memory, slower).
* The optimized path was measured with DDP on 2 GPUs only; the 4-GPU runs used the reference path.
* No training run on the production export yet.
