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
  `--set 'data.train=["${CZECH_CORPUS_DATA}/generation/prod-export/train.jsonl"]'` (variables are
  expanded after overrides) and give the run its own `--set name=...`. That export is for
  exploratory runs; substantive training waits for the corrected export of #65
  ([production.md](production.md#presentation)).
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

### Commands

| command | does | options |
|---|---|---|
| `prepare CONFIG` | tokenise into the cache, print statistics and the batch plan | `--world-size N`, `--num-proc N`, `--set` |
| `train CONFIG` | train, checkpoint, export `final/` (launch with `torchrun` for DDP) | `--resume`, `--allow-config-change`, `--set` |
| `bench CONFIG` | training throughput and peak memory, no checkpoints or eval | `--steps` (60), `--warmup` (15), `--memory-gib` (cap to emulate a smaller card), `--set` |
| `export CHECKPOINT` | BF16 HF model for inference | `--out DIR` (required) |

`bench` writes `$CZECH_CORPUS_DATA/training/bench/<name>/bench.json` and refuses an existing one,
so each benchmark needs its own name (`--set name=...`). Warm-up plus measured steps must fit in
one epoch.

### Presets (`configs/training/`)

All give 64 examples per optimizer step on one RTX PRO 6000 (96 GB) and pin the model revision.

| preset | path | micro-batch × accumulation |
|---|---|---|
| `qwen3-0.6b-pilot-fast` | optimized | 32 × 2 |
| `qwen3-0.6b-pilot-24gb` | optimized, for 24 GB cards (not verified on one, see [Known limits](#known-limits)) | 8 × 8 |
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
| `model` | `name` (Hub id or local directory), `revision` (`main`; resolved to a commit and recorded), `attn_implementation` (`sdpa`), `dtype` of the weights (`float32`), `use_kernels` (`false`), `supervised_logits_only` (`true`), `compile_layers` (`false`) |
| `data` | `train` and `validation` export files, `val_fraction` (0.01), `max_length` (4096), `chat_template_kwargs`, `chat_template` (Jinja file, for models without one), `end_token` (`eos`), `packing` (`false`), `max_tokens_per_device` (null) |
| `training` | passed unchanged to `transformers.TrainingArguments`, so any Trainer option works |
| `clearml` | `enabled`, `project`, `tags`, `offline` (null = offline when there are no credentials) |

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

**Loss and end token.** The loss covers the response tokens only, the end token included. Every
answer ends with the model's own EOS (`data.end_token: eos`: `<|endoftext|>` for Qwen3, `</s>` for
EuroLLM), not with the template's `<|im_end|>`: a base model already uses its EOS to end a text,
whereas `<|im_end|>` is untrained (EuroLLM's embedding of it is zero). The prompt still follows the
chat template. `null` selects the template's token; a token string selects that token. Changing it
builds a new cache and is not compatible with resuming older runs.

**Empty answers.** An empty assistant string is a legitimate answer (nothing to extract, nothing to
change; #24). It is trained as the end token alone. The statistics count such examples per split
and task (`empty_targets`).

**Dropped examples** (counted in the cache statistics):
* no assistant target, or one whose content is missing or not a string (`invalid_target`);
* a template that does not render as prompt + response;
* no end token;
* a text containing a control token such as `<|im_end|>` or the EOS string
  (`control_token_in_text`), which would be read as chat structure or end of answer;
* longer than `max_length`;
* split conflicts (`split_straddle`, `validation_overlap`; below).

**Validation split.** The two splits never share a source key: `meta.sources[].component` (the
export's connected document components), failing that the document id, the record id or a hash of
the messages.
* *From `data.train`:* each source key goes to validation with probability `val_fraction` (seeded
  hash). An example goes to validation if all its keys are held out, to training if none is, and is
  dropped if it has keys in both (`split_straddle`; 419 of the 95,368 pilot examples, mostly
  multi-document ones).
* *Separate files:* `data.validation` exports are used whole; training examples sharing any source
  key with them are dropped (`validation_overlap`).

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
| same, 8 × 8, capped at 22.5 GiB: `-24gb` preset | 40.8k | 9.9k | 78.1 | 0.82 s | 19.8 GiB | 86% | 20 min |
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
* *Activation checkpointing:* not needed for 24 GB. *Unsloth:* not tested.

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
| `clearml_task_id` | so a resumed run continues the same ClearML task |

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
  `clearml-task --import-offline-session <zip>`.
* **Stalls.** The offline `close()` once stalled after a finished run; it is capped at 300 s with a
  warning, and outputs are written before it. One online run stalled inside `Task.init` (not
  reproduced); a watchdog writes all thread stacks to the log after 120 s.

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

## Known limits

* The 24 GB preset has run only on an RTX PRO 6000 capped at 22.5 GiB, not on an RTX 4090 or A5500
  (#62). Under the cap, 40 steps with evaluation, checkpoints and a resume passed, but the allocator
  reserved up to 22.1 GiB: little headroom, and expect lower speed on a real card.
* The optimized path was measured with DDP on 2 GPUs only; the 4-GPU runs used the reference path.
* No training run on the production export yet.
