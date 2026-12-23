# Student training (#60, #63)

Full-parameter supervised fine-tuning of small causal LMs (0.5–4B, starting with
`Qwen/Qwen3-0.6B-Base`) on a training export (#24, `czech-gen export`). Built on the transformers
`Trainer` and Accelerate. Single GPU and single-node DDP via `torchrun`; no FSDP, DeepSpeed or LoRA.

Two paths train the same way and differ only in speed: the reference (padded batches, SDPA) and the
optimized one (packing, FlashAttention, compiled layers; #62), which is the one to use. See
[Efficiency](#efficiency). Evaluating checkpoints with the benchmark belongs to #61.

## Setup

```bash
uv venv --managed-python --python 3.13   # torch.compile needs a Python with headers; the system 3.14 has none
uv sync --extra train --extra dev        # torch, transformers, accelerate, clearml (+ pytest)
export CZECH_CORPUS_DATA=/homes/ihradis/llm/czech_llm_data
```

ClearML reads `~/clearml.conf` (or `CLEARML_CONFIG_FILE`, or `CLEARML_API_*` environment variables).
Without credentials the run reports in offline mode; see [ClearML](#clearml).

## Commands

```bash
# Tokenise into the cache and show statistics and the batch plan (optional: train does it too).
czech-train prepare configs/training/qwen3-0.6b-pilot.yaml [--world-size 4]

# Optimized path, one RTX PRO 6000 (2.6x the reference).
CUDA_VISIBLE_DEVICES=7 czech-train train configs/training/qwen3-0.6b-pilot-fast.yaml

# One 24 GB GPU (RTX 4090, A5500); --memory-gib caps PyTorch's memory on a card shared with other processes.
CUDA_VISIBLE_DEVICES=0 czech-train train configs/training/qwen3-0.6b-pilot-24gb.yaml --memory-gib 17.5

# Throughput and peak training memory of any config (torchrun for DDP; --memory-gib caps the memory).
# Each benchmark needs its own name.
CUDA_VISIBLE_DEVICES=7 czech-train bench configs/training/qwen3-0.6b-pilot-fast.yaml --steps 100

# Reference, one RTX PRO 6000: 4 per device x 16 accumulation = 64 samples per step.
CUDA_VISIBLE_DEVICES=7 czech-train train configs/training/qwen3-0.6b-pilot.yaml

# Reference, DDP on four RTX PRO 6000: 4 per device x 4 accumulation x 4 GPUs = the same 64 samples per step.
CUDA_VISIBLE_DEVICES=1,3,6,7 torchrun --nproc-per-node 4 -m czech_train.cli train configs/training/qwen3-0.6b-pilot.yaml \
    --set training.gradient_accumulation_steps=4

# Continue an interrupted run from its last checkpoint (see "Resuming").
czech-train train configs/training/qwen3-0.6b-pilot.yaml --resume

# Export an intermediate checkpoint for inference.
czech-train export $CZECH_CORPUS_DATA/training/runs/qwen3-0.6b-pilot/checkpoints/checkpoint-1000 --out DIR
```

Any config value can be overridden with `--set key.path=value` (repeatable; the value is parsed as YAML,
e.g. `--set training.learning_rate=1e-5 --set clearml.tags=[a,b]`).

## Configuration

A YAML file over the defaults in `czech_train/config.py`:

| section | contents |
|---|---|
| `name` | run name: the run directory and the ClearML task name |
| `seed` | model/Trainer seed, data order and the validation split |
| `model` | `name` (Hub id or local directory), `revision` (resolved to a commit and recorded), `attn_implementation` (`sdpa`), `dtype` of the weights (`float32`), `use_kernels` (`false`), `supervised_logits_only` (`true`), `loss_chunk_tokens` (`null`), `compile_layers` (`false`), `activation_memory_budget` (`null`); see [24 GB GPUs](#24-gb-gpus) |
| `data` | `train` and `validation` export files, `val_fraction`, `max_length`, `chat_template_kwargs`, `chat_template` (file, for models without one), `end_token`, `packing` (`false`), `max_tokens_per_device` |
| `training` | passed unchanged to `transformers.TrainingArguments`, so any Trainer option works; see the defaults in `config.py` |
| `clearml` | `enabled`, `project`, `tags`, `offline` (null = offline when there are no credentials or the server does not answer) |

`training.output_dir`, `seed`, `run_name` and `resume_from_checkpoint` are set by the runner and refused
in the config. `report_to` must stay `none`, because ClearML reporting is done by `czech_train` with
uploads disabled. `push_to_hub` and every `hub_*` option are refused, and the runner passes
`push_to_hub=False`: checkpoints and models are never uploaded anywhere. `model.use_kernels: false` matters: transformers 5 otherwise swaps in Hub kernels
(Liger RMSNorm through Triton) without being asked.

## Data

**Examples.** Each export line is one example. Its `messages` end with the assistant target, and
earlier messages are context. Several `data.train` files are concatenated. To vary presentation
across epochs, export one rendering per epoch (`epoch` = 0..E−1) and list them all. One Trainer epoch
over E renderings then covers the data E times, shuffled together.

**Encoding.** Each example is encoded the way inference sees it:
* *Prompt:* the chat template applied to the earlier messages with `add_generation_prompt=True` and
  `data.chat_template_kwargs`.
* *Response:* what the template appends for the assistant message, cut at the template's end token
  and closed with the end-of-response token.

The prompt is tokenised on its own and the response as its continuation, so the training prompt matches the
served prompt token for token. For Qwen3 with `{enable_thinking: false}`, the prompt ends with an
empty `<think>\n\n</think>\n\n` block and the response is `content<|endoftext|>`.

**Loss and end token.** The loss covers the response tokens only, the end token included. Every answer
ends with the model's own EOS (`data.end_token: eos`: `<|endoftext|>` for Qwen3, `</s>` for EuroLLM), not
with the template's `<|im_end|>`: a base model already uses its EOS to end a text, whereas `<|im_end|>` is
untrained (EuroLLM's embedding of it is zero) and would have to be learned from nothing. The prompt still
follows the chat template. `null` restores the template's token; a token name selects another one. Changing
it builds a new cache and is not compatible with resuming older runs.

**Empty answers.** An empty assistant string is a legitimate answer (nothing to extract, nothing to
change; #24). It is trained as the end token alone, so the model learns to answer nothing and stop.
The statistics count such examples per split and task (`empty_targets`).

**Dropped examples.** The adapter drops and counts:
* no assistant target, or one whose content is missing or not a string (`invalid_target`);
* a template that does not render as prompt + response;
* no end token;
* a text containing a control token such as `<|im_end|>` or the EOS string (`control_token_in_text`), which
  would be read as chat structure or as the end of the answer;
* longer than `max_length`;
* split conflicts (`split_straddle`, `validation_overlap`; see below).

The counts go into the cache statistics.

**Validation.** The two splits never share a source key. The keys are `meta.sources[].component`,
the export's connected document components; failing that, the document id, the record id or a hash of
the messages.
* *From `data.train`:* each source key is assigned to validation with probability `val_fraction`
  (seeded hash). An example goes to validation if all its keys are held out, to training if none
  is. An example with keys in both partitions is dropped (`split_straddle`; 419 of 95k pilot
  examples, mostly multi-document ones).
* *Separate files:* `data.validation` exports are used whole. Training examples sharing any source
  key with a validation example are dropped (`validation_overlap`).

The cache build computes the distinct source keys of each split and their intersection
(`stats.json` → `sources`, also in `run.json`), and refuses to continue if it is not empty.

The benchmark stays held out at generation time (the exclusion manifest, #4/#7). The validation split
is for model selection.

**Cache.** Tokenisation runs once, in parallel processes, into
`$CZECH_CORPUS_DATA/training/cache/<key>/` (`tokens.npy`, `index.npy`, `tasks.json`, `stats.json`).
* *Key:* export contents, model revision, chat template, template kwargs, end token, `max_length`
  and the split. Any change builds a new cache.
* *Speed:* the pilot export (95k examples, 49.5M tokens) takes 18 s.
* *Disposable:* it can be deleted at any time and rebuilt.

## Training

**Precision.** Weights load in FP32. `training.bf16: true` runs forward and backward under BF16
autocast, so master weights, gradients and the fused AdamW state (`adamw_torch_fused`) stay FP32.

**Loss normalisation.** The causal-LM loss is summed over supervised tokens and divided by the
number of supervised tokens in the whole optimizer step: all accumulated micro-batches and, with
`average_tokens_across_devices` (default), all DDP ranks. Every response token weighs the same
whatever the batching. The CPU test checks this: one SGD step on two examples of different lengths
gives the same weights as one micro-batch of 2 or as two accumulated micro-batches of 1.

**Evaluation loss.** The mean over all supervised validation tokens, whatever the evaluation batch size,
layout or number of GPUs: the ranks share the validation batches without repeating any example. (The Trainer's own value averages batch means and changes with the batch size; values from
before #62 are not comparable.)

**Batching** (`training.train_sampling_strategy`; `data.packing` replaces both, see
[Efficiency](#efficiency)). Both are the Trainer's own samplers, fed the cached
lengths and re-seeded from (seed, epoch), so a resumed run sees the same order:
* `group_by_length` (default, the reference): shuffled, length-grouped, padded micro-batches of
  `per_device_train_batch_size`. The longest batch comes first, so an out-of-memory error shows at
  step 1.
* `batch_rebalance`: a fixed number of samples per optimizer step, with micro-batch sizes varied to
  balance padded cost across accumulation steps and ranks (dynamic micro-batching).

**Batch plan.** Training logs the planned padding efficiency and the largest micro-batch in padded
tokens. `data.max_tokens_per_device` is a preflight check: the run stops before training if the
planned largest micro-batch exceeds it. It does not size batches by a token budget; micro-batches
stay `per_device_train_batch_size` examples (or `batch_rebalance`'s sizes; with packing, equal shares of
the step's tokens).

**Memory.** For a 151k-token vocabulary FP32 logits are about 0.6 MB per token, so by default logits are
computed only for supervised positions (`model.supervised_logits_only`, 24% of the pilot tokens). With
all logits (the setting of the table below), 8 × 3,553 tokens ran out of memory on 96 GB.

**Reference configuration** (`configs/training/qwen3-0.6b-pilot.yaml`, verified on RTX PRO 6000, 96 GB):

| setting | 1 GPU | 4 GPUs (DDP) |
|---|---|---|
| `per_device_train_batch_size` | 4 | 4 |
| `gradient_accumulation_steps` | 16 | 4 (`--set`) |
| samples per optimizer step | 64 | 64 |
| `per_device_eval_batch_size` | 8 | 8 |
| `data.max_tokens_per_device` (preflight) | 16384 | 16384 |
| peak memory (longest micro-batch, 4 × 3,553) | 62.3 GiB | 64.5 GiB |

The model revision is pinned to a commit in the config.

## Resuming

`--resume` continues from the last checkpoint in `checkpoints/`. Before training it compares the run
with the stored `config.yaml` and `run.json`:
* **Config** (ClearML section excluded): must match, or pass `--allow-config-change`.
* **Data:** the tokenised cache key must match. It covers the export contents, tokenizer, template,
  `max_length` and split, so an export regenerated under the same path is caught. Always refused.
* **Model:** the resolved commit must match, so a branch such as `main` that moved is caught. Always
  refused. Model and tokenizer are loaded from the resolved commit, never from the branch name.
* **Batch layout:** a different world size or samples per step changes what the remaining steps
  mean (data order, effective batch). Refused unless `--allow-config-change`, which logs a warning.

SIGTERM (`kill`, scheduler preemption) stops the run; resume from the last saved checkpoint.

## Outputs

Everything goes to `$CZECH_CORPUS_DATA/training/runs/<name>/`, on the data filesystem: models trained
on restricted texts are never committed or uploaded.

| path | contents |
|---|---|
| `config.yaml` | the resolved config; `--resume` checks it |
| `run.json` | config hash, model commit, end token and template kwargs, cache key and data statistics (with the split's source counts), batch plan, git commit, versions, GPUs, start/finish, final metrics, resume count |
| `checkpoints/checkpoint-N/` | resumable Trainer state (FP32 weights, optimizer, scheduler, RNG, tokenizer); `save_total_limit` kept |
| `final/` | the inference export |
| `clearml_task_id` | so a resumed run continues the same ClearML task |

**Export** (`final/`, or `czech-train export` for a checkpoint):
* a BF16 HF model with the chat template and the base model's *original* tokenizer files (re-saving them
  changed EuroLLM's tokenisation; the export checks that the result tokenises as in training);
* `generation_config.json` with the end-of-response token first in `eos_token_id`;
* `czech_train.json` with run, step, base model and revision, `chat_template_kwargs`, end token,
  config hash and cache key.

Serve it with the same `chat_template_kwargs`; no stop settings are needed, vLLM reads the EOS from
`generation_config.json`. Checked with vLLM 0.35 on 40 validation prompts with short answers each, for
Qwen3-0.6B, EuroLLM-1.7B and Qwen3.5-2B after 20–60 training steps: every answer stopped by itself and all prompt
tokens were identical to those of training.

## ClearML

**What is sent.** Only the main process reports:
* configurations: `config`, `run` and per-task data statistics;
* the Trainer's scalars: loss, grad norm, learning rate, tokens/s, eval loss and peak GPU memory;
* end-of-training summaries.

**What is never sent.** The task is created with `output_uri=False` (no artifact or model upload,
whatever `default_output_uri` says) and `auto_connect_frameworks=False` (no `torch.save` hooks, so
checkpoints are not even registered as models). Nothing else is sent: no weights, checkpoints or
examples.

**Resumed runs** continue the same task (`clearml_task_id`) with ClearML's automatic iteration
offset disabled (`continue_last_task=0` with the stored task id). The Trainer's scalars already use
absolute global steps, so a resumed run's curves continue at the right steps.

**SIGTERM.** Online, ClearML's own SIGTERM handler swallowed the signal: the process ran its exit
callback and kept training. The tracker replaces it with a handler that closes the task (at most
30 s) and then terminates with the default action.

**Offline mode.** Without credentials the session is stored under `~/.clearml/cache/offline/` and can
be uploaded later with `clearml-task --import-offline-session <zip>`. The same happens, with a warning,
when the configured API server does not answer its ping within 10 s: the ClearML client retries a failing
server without a time limit, so `Task.init` hung for as long as the server returned HTTP 502 (seen on
2026-12-23).

## Verified

* **CPU tests** (`tests/test_train.py`, a tiny Qwen3 with an offline tokenizer):
  * config overrides;
  * encoding: prompt equal to the served prompt, labels, end token, error reasons;
  * empty answers trained as the end token alone;
  * source-disjoint validation, both from `val_fraction` (multi-source examples) and from explicit
    validation files, checked as the actual intersection of source keys;
  * `push_to_hub` and `hub_*` refused;
  * cache reuse and invalidation; parallel and serial tokenisation give the same result;
  * collator; per-epoch sampler seeding and coverage;
  * ClearML init arguments, including the resume with offset 0;
  * train → export, with the generation config checked;
  * resume from a checkpoint, bit-identical to the uninterrupted run; resume refused after the export
    changed, after a model commit change and (without the flag) after a world-size change;
  * per-token loss normalisation across accumulation.
* **Qwen3-0.6B-Base on the pilot export, RTX PRO 6000 (smoke runs, not tuned):**

  | run | steps × samples | throughput | peak memory | eval loss |
  |---|---|---|---|---|
  | 1 GPU, 4 × 16 accumulation | 60 × 64 | 14–18k tokens/s (183 s incl. evaluation) | 62.7 GiB | 0.551 (step 30) → 0.432 (step 60) |
  | DDP 4 GPUs, 4 × 4 accumulation × 4 | 40 × 64 | 24–28k tokens/s | 64.4 GiB | 0.976 (step 0) → 0.476 → 0.414 |

  Resuming the DDP run from step 20 reproduced the step-30/40 losses and eval loss to about 1e-4
  (GPU nondeterminism). The exported model served with vLLM, stopped at `<|im_end|>` and produced
  well-formed answers.
* **Reference configuration, online ClearML (semant.cz):**
  * *1 GPU:* run SIGTERMed after checkpoint 10, then `--resume`d to step 20. On the server, train
    loss is at steps 1–20 and eval at 0, 10 and 20, with no offset. Losses match an uninterrupted
    run to about 1e-4. The task has no artifacts, no input or output models, and `output_uri` is None.
  * *4-GPU DDP:* 12 steps with `--set training.gradient_accumulation_steps=4`. Peak 64.5 GiB, eval
    batch 8 fine.
* **Pilot estimate:** 94k training examples, 48.7M tokens, 1,471 steps of 64 samples per epoch. That
  is roughly 1 h per epoch on one GPU at the reference throughput, before #62.

## Efficiency

**The optimized path** (`qwen3-0.6b-pilot-fast.yaml`) changes three things; data, loss, optimizer and
precision stay the same:
* `data.packing: true`: a micro-batch is whole examples concatenated without padding. Every optimizer
  step is 64 *random* examples (not length-grouped), split into micro-batches of nearly equal token
  counts, across accumulation steps and ranks.
* `model.attn_implementation: flash_attention_2`: a prebuilt kernel (`kernels-community/flash-attn2`),
  given the example boundaries, so attention never crosses examples.
* `model.compile_layers: true`: `torch.compile` of each decoder layer with dynamic shapes. It fuses the
  element-wise work (RMSNorm, rotary embedding, MLP), which otherwise takes about a third of the GPU time.

**Measured** on the pilot export with `czech-train bench` (RTX PRO 6000 Blackwell Max-Q, 300 W; 64 examples
per step, 100 steps after 15 warm-up steps). Peak memory is measured over training steps, including the planned
micro-batches with the most tokens and with the most supervised tokens. It does not cover evaluation,
checkpoints or export, and is not a guarantee for a whole run:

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

Two GPUs give 1.8× one GPU at the same 64 examples per step.
Padding efficiency is 0.997 for the length-grouped reference and 1.0 packed: the gain is not from padding
but from faster attention, fused operations and larger micro-batches. What remains is mostly
matrix multiplication at the card's power limit. Compilation takes about 15 s at the start.

**Time estimates** at 46.5k tokens/s: a pilot epoch (48.7M tokens) 17 min. The production data (#9), as
sampled on 2026-12-22, has 707k instances; at the pilot's mean lengths that is about 350M tokens, or
**2.1 h per epoch** on one GPU. This is rough: 202k of them are of tasks the pilot did not have. Run
`czech-train prepare` on the final export for the real token count.

**Correctness.** Gradients of a full step (64 real examples), compared with the same step in FP32:

| cosine similarity to the FP32 gradient | step A | step B |
|---|---|---|
| reference (BF16, SDPA, padded) | 0.9893 | 0.9995 |
| optimized | 0.9995 | 0.9995 |

The number of targets is identical and all parameters get gradients. In 60-step runs the initial eval loss agrees
(0.7364, reference 0.7362); after 60 steps it was 0.350 (reference 0.372, one run each). Resuming the
optimized run from step 30 gave weights within 1e-4 of the uninterrupted ones. CPU tests check loss and
gradients of packed against padded batches, sampler coverage and balance, and packed resume.

**Tried and not used:**
* *Liger kernels* (RMSNorm, rotary, SwiGLU): same speed as compiled layers in a short test (46–48k
  tokens/s), an extra dependency. Its fused cross-entropy was slower (21–29k tokens/s) and saved
  3–6 GiB on top of supervised-only logits.
* *FlashAttention 3:* the prebuilt kernel does not support Blackwell GPUs.
* *Activation checkpointing* (`training.gradient_checkpointing`): halves the speed on an RTX 4090; see
  [24 GB GPUs](#24-gb-gpus). *Unsloth:* not tested.

**Packing and `use_cache`.** With SDPA and a model's default `use_cache=True`, transformers does not build
the mask that separates packed examples, and they silently attend to each other. The packed collator
therefore passes `use_cache=False`; keep it when changing the collator.

### 24 GB GPUs

`qwen3-0.6b-pilot-24gb.yaml`: the optimized path with the same data, 64 examples per step, loss and optimizer, plus
two memory options:
* `model.activation_memory_budget: 0.3`: `torch.compile` keeps 30% of each layer's activations for the backward pass
  and recomputes the rest, mostly the FP32 norms and element-wise products. Fused into the compiled kernels, the
  recomputation is cheap.
* `model.loss_chunk_tokens: 1024`: the loss over the supervised positions is computed in chunks of 1,024 under
  activation checkpointing, so at most 1,024 × 151,936 logits exist at a time, also in the backward pass. The CPU
  tests check that loss and gradients equal those of the unchunked path.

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

*Pilot epoch* is the pilot export's 48.7M tokens at the measured rate. The production data (#9), roughly 350M
tokens (see above), would take about **4.3 h per epoch**. The PRO 6000 `-fast` preset is 2.0× faster.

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

Any causal LM that transformers loads can be trained by setting `model.name` and `model.revision`. Presets with
the optimized path, all 64 examples per step on one RTX PRO 6000. Measured over 25–50
steps, the 0.6B over 100:

| preset | pilot tokens | micro-batch | tokens/s | peak memory | pilot epoch | production epoch (rough) |
|---|---|---|---|---|---|---|
| `qwen3-0.6b-pilot-fast` | 48.7M | 32 × 2 | 46.5k | 47.9 GiB | 17 min | 2.1 h |
| `qwen3-1.7b-pilot` | 48.7M | 16 × 4 | 19.8k | 55.8 GiB | 41 min | 5 h |
| `qwen3-4b-pilot` | 48.7M | 4 × 16 | 7.1k | 79.8 GiB | 1.9 h | 14 h |
| `eurollm-1.7b-pilot` | 37.5M | 16 × 4 | 24.1k | 42.3 GiB | 26 min | 3 h |
| `qwen3.5-2b-pilot` | 39.7M | 8 × 8 | 14.0k | 50.3 GiB | 47 min | 6 h |

Compare models by epoch time, not tokens/s: for the same Czech examples EuroLLM needs 23% fewer tokens than Qwen3,
and Qwen3.5 18% fewer. The same factor applies at inference.

**Packing check.** With `data.packing`, `train` and `bench` first replace one packed example by other tokens and
require the loss of the next one to stay bit-identical, and stop otherwise. This catches attention
without the block mask and recurrent layers that ignore example boundaries.

**Qwen3.5** has recurrent layers (gated delta net with a short convolution) in 18 of its 24 layers. Without
`flash-linear-attention` they are very slow; to pack, they also need `causal-conv1d`, which must be compiled with
torch's CUDA version (13.2; the machine has 12.4). So the preset uses padded batches (`batch_rebalance`, padding
efficiency 0.88), which are safe because the layers only look back. Compilation takes about 3 min.
Packing would make it faster.

**Stopping.** With the native EOS, 12 of 12 greedy validation answers of EuroLLM-1.7B stopped after 60
training steps, and 10 of 12 of Qwen3-1.7B after 30 (limit 120 new tokens). With `<|im_end|>` it was 0 of 12 for both.

**Models without a chat template** (EuroLLM base, SmolLM3 base) need `data.chat_template`, a Jinja file;
`configs/training/templates/chatml.jinja` fits those with `<|im_start|>`/`<|im_end|>` tokens. The export contains it.

## Known limits

* The 24 GB preset is verified on an RTX 4090 (above), with the local part of the pilot rather than the full
  pilot export. Not measured on an A5500. The A5500 is slower than a 4090, but its memory is the same.
* In #62 DDP was measured on 2 GPUs; 4 were not free.
* In one of the smoke runs, ClearML's offline `close()` stalled after the run had finished. It is now
  capped at 300 s with a warning; outputs are written before the close.
* `Task.init` hangs while the ClearML server fails, as it did with HTTP 502 on 2026-12-23. That is the likely
  cause of an earlier stall that could not be reproduced. The tracker now pings the server first and reports
  offline if it does not answer. If `Task.init` hangs anyway, a watchdog writes all thread stacks to the log after 120 s.
