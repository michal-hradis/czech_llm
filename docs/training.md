# Student training (#60, #63)

Full-parameter supervised fine-tuning of small causal LMs (0.5–4B, starting with
`Qwen/Qwen3-0.6B-Base`) on a training export (#24, `czech-gen export`). Built on the transformers
`Trainer` and Accelerate. Single GPU and single-node DDP via `torchrun`; no FSDP, DeepSpeed or LoRA.

Performance options (padding-free packing, FlashAttention, Liger, `torch.compile`) and their
measurement belong to #62. Evaluating checkpoints with the benchmark belongs to #61. This document
covers the reference path, which those issues build on.

## Setup

```bash
uv sync --extra train --extra dev        # torch, transformers, accelerate, clearml (+ pytest)
export CZECH_CORPUS_DATA=/homes/ihradis/llm/czech_llm_data
```

ClearML reads `~/clearml.conf` (or `CLEARML_CONFIG_FILE`, or `CLEARML_API_*` environment variables).
Without credentials the run reports in offline mode; see [ClearML](#clearml).

## Commands

```bash
# Tokenise into the cache and show statistics and the batch plan (optional: train does it too).
czech-train prepare configs/training/qwen3-0.6b-pilot.yaml [--world-size 4]

# One RTX PRO 6000: 4 per device x 16 accumulation = 64 samples per step.
CUDA_VISIBLE_DEVICES=7 czech-train train configs/training/qwen3-0.6b-pilot.yaml

# DDP on four RTX PRO 6000: 4 per device x 4 accumulation x 4 GPUs = the same 64 samples per step.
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
| `model` | `name` (Hub id or local directory), `revision` (resolved to a commit and recorded), `attn_implementation` (`sdpa`), `dtype` of the weights (`float32`), `use_kernels` (`false`) |
| `data` | `train` and `validation` export files, `val_fraction`, `max_length`, `chat_template_kwargs`, `end_token`, `max_tokens_per_device` |
| `training` | passed unchanged to `transformers.TrainingArguments`, so any Trainer option works; see the defaults in `config.py` |
| `clearml` | `enabled`, `project`, `tags`, `offline` (null = offline when there are no credentials) |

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
* *Response:* what the template appends for the assistant message, cut after the end-of-response
  token.

Prompt and response are tokenised separately and concatenated, so the training prompt matches the
served prompt token for token. For Qwen3 with `{enable_thinking: false}`, the prompt ends with an
empty `<think>\n\n</think>\n\n` block and the response is `content<|im_end|>`.

**Loss and end token.** The loss covers the response tokens only, the end token included. The
template's trailing newline after the end token is not part of the example. `data.end_token: null`
picks the last special token the template puts after a response.

**Empty answers.** An empty assistant string is a legitimate answer (nothing to extract, nothing to
change; #24). It is trained as the end token alone, so the model learns to answer nothing and stop.
The statistics count such examples per split and task (`empty_targets`).

**Dropped examples.** The adapter drops and counts:
* no assistant target, or one whose content is missing or not a string (`invalid_target`);
* a template that does not render as prompt + response;
* no end token;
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

**Batching** (`training.train_sampling_strategy`). Both are the Trainer's own samplers, fed the cached
lengths and re-seeded from (seed, epoch), so a resumed run sees the same order:
* `group_by_length` (default, the reference): shuffled, length-grouped, padded micro-batches of
  `per_device_train_batch_size`. The longest batch comes first, so an out-of-memory error shows at
  step 1.
* `batch_rebalance`: a fixed number of samples per optimizer step, with micro-batch sizes varied to
  balance padded cost across accumulation steps and ranks (dynamic micro-batching).

**Batch plan.** Training logs the planned padding efficiency and the largest micro-batch in padded
tokens. `data.max_tokens_per_device` is a preflight check: the run stops before training if the
planned largest micro-batch exceeds it. It does not size batches by a token budget; micro-batches
stay `per_device_train_batch_size` examples (or `batch_rebalance`'s sizes). Token-budget batching
belongs to #62.

**Memory.** For a 151k-token vocabulary the logits dominate: FP32 logits are about 0.6 MB per token.
On a 96 GB GPU, 8 × 3,553 tokens ran out of memory, and 4 per device peaked at 62.7 GiB. Until #62
(fused linear cross-entropy), keep `per_device_train_batch_size × max length` around 15k tokens on
96 GB and much lower on 24 GB.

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
* a BF16 HF model with the tokenizer and chat template;
* `generation_config.json` with the end-of-response token first in `eos_token_id`. Qwen3-Base's own
  EOS is `<|endoftext|>`, so without this the served model would not stop;
* `czech_train.json` with run, step, base model and revision, `chat_template_kwargs`, end token,
  config hash and cache key.

Serve it with the same `chat_template_kwargs`. Checked with vLLM: the prompt ends with the empty
think block and generation stops at `<|im_end|>`.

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
be uploaded later with `clearml-task --import-offline-session <zip>`.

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

## Known limits (for #62)

* Logit memory limits the micro-batch; fused linear cross-entropy (Liger) is the obvious fix.
* DDP throughput scales poorly at this batch shape (1.6× on 4 GPUs).
* The project venv uses the system Python 3.14, which has no headers, so Triton cannot compile its
  driver. Liger and `torch.compile` need a Python with headers, such as a uv-managed interpreter.
* In one of the smoke runs, ClearML's offline `close()` stalled after the run had finished. It is now
  capped at 300 s with a warning; outputs are written before the close.
* One online run stalled inside `Task.init`. It could not be reproduced (4 later inits took under
  1 s). If it happens again, a watchdog writes all thread stacks to the log after 120 s.
