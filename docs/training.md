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

# One GPU.
CUDA_VISIBLE_DEVICES=1 czech-train train configs/training/qwen3-0.6b-pilot.yaml

# DDP on four GPUs: same config; keep samples per step comparable through gradient_accumulation_steps.
CUDA_VISIBLE_DEVICES=1,5,6,7 torchrun --nproc_per_node 4 -m czech_train.cli train configs/training/qwen3-0.6b-pilot.yaml \
    --set training.gradient_accumulation_steps=1

# Continue an interrupted run from its last checkpoint (same config, or --allow-config-change).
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
uploads disabled. `model.use_kernels: false` matters: transformers 5 otherwise swaps in Hub kernels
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

**Dropped examples.** The adapter drops and counts:
* no assistant target, or an empty one;
* a template that does not render as prompt + response;
* no end token;
* longer than `max_length`.

The counts go into the cache statistics.

**Validation.**
* *From `data.train`:* `val_fraction` of the source documents (`meta.sources[].component`) are held
  out. An example touching any held-out document goes to validation, so held-out documents never
  appear in training.
* *Separate files:* `data.validation` exports are used whole instead.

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
tokens. `data.max_tokens_per_device` stops the run before training if that micro-batch is too large.

**Memory.** For a 151k-token vocabulary the logits dominate: FP32 logits are about 0.6 MB per token.
On a 96 GB GPU, 8 × 3,553 tokens ran out of memory, and 4 per device peaked at 62.7 GiB. Until #62
(fused linear cross-entropy), keep `per_device_train_batch_size × max length` around 15k tokens on
96 GB and much lower on 24 GB.

## Outputs

Everything goes to `$CZECH_CORPUS_DATA/training/runs/<name>/`, on the data filesystem: models trained
on restricted texts are never committed or uploaded.

| path | contents |
|---|---|
| `config.yaml` | the resolved config; `--resume` refuses a different one |
| `run.json` | config hash, model commit, end token and template kwargs, cache key and data statistics, batch plan, git commit, versions, GPUs, start/finish, final metrics, resume count |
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

**Offline mode.** Without credentials the session is stored under `~/.clearml/cache/offline/` and can
be uploaded later with `clearml-task --import-offline-session <zip>`.

## Verified

* **CPU tests** (`tests/test_train.py`, a tiny Qwen3 with an offline tokenizer):
  * config overrides;
  * encoding: prompt equal to the served prompt, labels, end token, error reasons;
  * the document-level validation split;
  * cache reuse and invalidation; parallel and serial tokenisation give the same result;
  * collator; per-epoch sampler seeding and coverage;
  * ClearML init arguments;
  * train → export, with the generation config checked;
  * resume from a checkpoint, bit-identical to the uninterrupted run;
  * per-token loss normalisation across accumulation.
* **Qwen3-0.6B-Base on the pilot export, RTX PRO 6000 (smoke runs, not tuned):**

  | run | steps × samples | throughput | peak memory | eval loss |
  |---|---|---|---|---|
  | 1 GPU, 4 × 16 accumulation | 60 × 64 | 14–18k tokens/s (183 s incl. evaluation) | 62.7 GiB | 0.551 (step 30) → 0.432 (step 60) |
  | DDP 4 GPUs, 4 × 4 accumulation × 4 | 40 × 64 | 24–28k tokens/s | 64.4 GiB | 0.976 (step 0) → 0.476 → 0.414 |

  Resuming the DDP run from step 20 reproduced the step-30/40 losses and eval loss to about 1e-4
  (GPU nondeterminism). The exported model served with vLLM, stopped at `<|im_end|>` and produced
  well-formed answers.
* **Pilot estimate:** 94k training examples, 48.7M tokens, 1,471 steps of 64 samples per epoch. That
  is roughly 1 h per epoch on one GPU at the reference throughput, before #62.

## Known limits (for #62)

* Logit memory limits the micro-batch; fused linear cross-entropy (Liger) is the obvious fix.
* DDP throughput scales poorly at this batch shape (1.6× on 4 GPUs).
* The project venv uses the system Python 3.14, which has no headers, so Triton cannot compile its
  driver. Liger and `torch.compile` need a Python with headers, such as a uv-managed interpreter.
* In one of the smoke runs, ClearML's offline `close()` stalled after the run had finished. It is now
  capped at 300 s with a warning; outputs are written before the close.
