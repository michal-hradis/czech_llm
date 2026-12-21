# Inference runner (#5)

`czech-infer` sends dataset requests to an OpenAI-compatible chat-completions endpoint and keeps a
durable, resumable result per request. The same client, request/result format and CLI serve:

* **local vLLM** (teacher-model evaluation for #6, synthetic data generation for #7);
* **OpenRouter** (hosted annotators and LLM judges for #4);
* any other OpenAI-compatible API (`provider: openai`).

Serving, inference and scoring are separate. vLLM serves a model (`scripts/serve_vllm.sh`),
`czech-infer` runs requests, and `czech-bench` builds the requests and scores the exported
predictions. Inference does not depend on the benchmark, so other request sets, e.g. generation
prompts of #7, go through the same runner.

| | |
|---|---|
| code | `czech_infer/`: `config.py` (validation, fingerprint, request body), `client.py` (call, retries, response parsing), `store.py` (resumable results), `runner.py` (async execution, statistics), `sweep.py` (throughput sweep), `cli.py` |
| configs | `configs/inference/`: `vllm_local.yaml`, `openrouter_primary.yaml`, `openrouter_secondary.yaml` |
| server | `scripts/serve_vllm.sh` |
| tests | `tests/test_infer.py` (mocked endpoints, no GPU or paid API needed) |

## Requests and results

**Requests** are JSONL (optionally `.gz`), one record per line, as `czech-bench requests` and
`czech-bench judge-requests` write them:

```json
{"id": "seg.reorder/0016", "messages": [{"role": "user", "content": "..."}], "max_output_tokens": 64,
 "task_id": "seg.reorder", "benchmark_version": "bench-0.1", "representation": "id_sequence"}
```

* `id` (required, unique) and `messages` (required).
* `max_output_tokens`, the request's output budget.
* Optional generation parameters: `temperature`, `top_p`, `seed`, `stop` and `response_format`.
  Judge requests, for example, set `temperature: 0` and `response_format: {"type": "json_object"}`.
* Every other field is metadata. It is kept with the result (`meta`) and is never sent.

**Results** go to an output directory:

```
RUN/run.json        settings, fingerprint, and one entry per session (endpoint, model info from
                    GET /models, selection, concurrency, counts, wall-clock time)
RUN/results.jsonl   one record per request, appended as soon as it finishes (in completion order)
```

Each result record has these fields:

| field | content |
|---|---|
| `id`, `meta`, `request_sha256` | the stable request id, its metadata, a hash of the request |
| `status` | `ok`, `truncated` (the output limit was hit: `finish_reason: length`), or `failed` |
| `output` | the final answer, without reasoning. A truncated answer is kept as it is. It is null if the request failed, or if the limit was hit before any answer (e.g. during reasoning). When reasoning was split off, the line breaks that separate it from the answer in the chat format (`</think>\n\n`) are removed from the start of the answer: a server's reasoning parser leaves them there, and they would break line-based answer formats |
| `reasoning` | the reasoning, kept separate from the answer: vLLM `reasoning_content`/`reasoning`, OpenRouter `reasoning`, or a `<think>` block split from the content (`strip_think`) |
| `finish_reason`, `error`, `http_status`, `retry_errors`, `attempts` | the outcome |
| `usage` | `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `cached_tokens`, `cost` (OpenRouter: the actual cost) where the endpoint returns them |
| `latency_s`, `elapsed_s`, `started_at`, `finished_at` | latency of the successful attempt; time including retries |
| `model`, `provider`, `endpoint`, `config_fingerprint`, `params` | what was asked for: the parameters actually sent (without messages) |
| `response_model`, `model_mismatch`, `upstream_provider`, `system_fingerprint`, `response_id` | what answered |
| `raw` | the complete response |

API keys are read from the environment variable named by `api_key_env` when a request is sent.
They are never written to configs, results or logs, and a config that contains a key is refused.

**Re-parsing.** Every record keeps the complete response (`raw`), so a fix of the response
parser can be applied to finished runs without sending anything again:
`czech-infer reparse RUN --config C.yaml --note "..."` (the config's fingerprint must match the
run). All records are rewritten atomically under the run's lock; the previous file stays as
`results.jsonl.bak.<n>`, and `run.json` records the change under `reparses`. Records without a
raw response (HTTP errors) are kept as they are.

### Resuming and failures

A request is done when its latest record is `ok` or `truncated`. Running the same command again
sends only the missing and failed requests and appends their records. A successful output is
never repeated or overwritten, and the latest record of an id wins. `run` exits with status 3
while requests remain failed, and `export --strict` does the same. Failed requests are never
skipped: they appear in the export with `output: null` and an `error`, and `czech-bench score`
counts them as failed requests. A failed request never has an output, even when the endpoint
returned text (e.g. another model answered under `require_model_match`); the rejected response
stays in `raw`.

**Provenance.** Every exported record carries the `request_sha256` of the request it answers.
`export --requests R.jsonl` refuses results whose hash differs from the current request with the
same id (a prompt changed after the run), and merging run directories refuses two results of
one id for different request contents.

An output directory belongs to one configuration. The **fingerprint** hashes everything that can
change an output: provider, model, revision, generation settings, reasoning, chat-template
options, response format, `extra_body`, `drop_params`, `request_params`, `strip_think` and
`require_model_match`. A
session with another fingerprint is refused. So is a request whose content changed under an id
that is already done, and so is a duplicate id. The transport settings (base URL, concurrency,
timeouts, retries) are not part of the fingerprint. A run can therefore be resumed with another
concurrency, or split over replicas.

An interrupted write (a crash or kill in mid-record) leaves a last line without a newline. The
next session repairs it before it reads the resume state. A complete record is kept and
terminated. A cut record is removed, and its request runs again; this includes a record cut
inside a multibyte character. Readers (`status`, `export`) skip such a line. A lock file prevents
two runners from writing to one directory.

## Configuration

One YAML file per model and setting (`configs/inference/`). Unknown keys are errors.

```yaml
name: local-vllm                     # label
provider: vllm                       # vllm | openrouter | openai
base_url: http://127.0.0.1:8015/v1
api_key_env: null                    # env var with the key (openrouter default: OPENROUTER_API_KEY)
model: Qwen/Qwen3-30B-A3B-Instruct-2507
model_revision: null                 # recorded (vLLM serves whatever revision it loaded)
generation:                          # defaults; temperature, top_p, seed, stop, presence/frequency_penalty,
  temperature: 0.0                   #   top_k, min_p, repetition_penalty (not for openai)
  seed: 0
  max_tokens: request                # the request's max_output_tokens, or a fixed integer
  extra_max_tokens: 0                # added to the limit: room for reasoning
reasoning: null                      # openrouter: {effort, max_tokens, exclude, enabled}; vllm/openai: {effort}
chat_template_kwargs: null           # vLLM only, e.g. {enable_thinking: false} for Qwen3 hybrid models
response_format: null                # default structured output (requests may set their own)
extra_body: {}                       # other provider-specific body fields (e.g. OpenRouter provider routing)
drop_params: []                      # parameters never sent, also when a request sets them
request_params: allow                # allow: request-level parameters override the defaults; error: refuse
strip_think: false                   # split <think>...</think> out of the content
require_model_match: false           # fail a request answered by another model id
client:
  concurrency: 32                    # in-flight requests (per replica)
  timeout_s: 600
  connect_timeout_s: 30
  max_retries: 6
  backoff_initial_s: 2
  backoff_max_s: 120
```

**Unsupported options are never dropped or changed silently.**

* An option that the provider type does not support is a config error. Examples:
  `chat_template_kwargs` outside vLLM, `top_k` for `openai`, reasoning keys other than `effort`
  for vLLM. `extra_body` may not set any parameter that has its own key.
* Before a run, `run` fetches the model's entry from `GET /models`. If the endpoint does not list
  the configured model, the run is refused (`--no-check-model` overrides this). OpenRouter lists
  each model's `supported_parameters`. If the requests would send a parameter outside that list,
  the run is refused before anything is sent. A parameter that a model does not accept goes in
  `drop_params`, where it is explicit and part of the fingerprint. For example, `openai/gpt-6.2-sol`
  takes no `temperature`, so its config drops the judge requests' `temperature: 0`.
* The OpenRouter configs set `provider.require_parameters: true`. OpenRouter then routes only to
  hosts that support every parameter sent, and otherwise answers with an error.
* An endpoint error such as 400, 404 or 422 (e.g. an unsupported `response_format`) fails the
  request at once with the endpoint's message. Only transient errors are retried: timeouts,
  connection errors, 408/409/425/429/5xx, and errors reported inside a 200 response. Retries use
  exponential backoff with jitter and honour `Retry-After`.
* The model id that answered is recorded. vLLM must answer with the served name
  (`require_model_match: true` in `vllm_local.yaml`). OpenRouter may report a dated id, so a
  mismatch is recorded per result (`model_mismatch`) and `status` warns about it.

The judge protocol of #4 compares judge runs by `model`, `provider` and `settings`. `export` writes
all three into every record.

## CLI

```bash
# check the endpoint, the model and (OpenRouter) its supported parameters
uv run czech-infer models --config configs/inference/vllm_local.yaml

# show the settings, the fingerprint and the first request body; send nothing
uv run czech-infer run --config C.yaml --requests R.jsonl --out RUN --dry-run

# run, or resume after an interruption or failures (same command)
uv run czech-infer run --config C.yaml --requests R.jsonl --out RUN [--tasks a,b] [--ids F] [--limit N]

uv run czech-infer status RUN --requests R.jsonl        # counts, top errors, throughput of the last session
uv run czech-infer export RUN --requests R.jsonl --out P.jsonl [--strict] [--with-reasoning] [--with-meta]
```

The command-line options `--model`, `--base-url` and `--concurrency` override the config. A
different model gives a different fingerprint and therefore needs a new output directory.

### Benchmark evaluation (#4/#15)

```bash
export CZECH_CORPUS_DATA=../czech_llm_data
M=qwen3-30b-a3b; R=$CZECH_CORPUS_DATA/runs/$M
uv run czech-bench requests --out $R/requests.jsonl                        # main cases (--all: + format variants)
uv run czech-infer run --config configs/inference/vllm_local.yaml --requests $R/requests.jsonl --out $R/gen
uv run czech-infer export $R/gen --requests $R/requests.jsonl --out $R/predictions.jsonl --strict
uv run czech-bench score $R/predictions.jsonl --out $R/results.json --per-case $R/cases.jsonl

# judge (another model family than the evaluated one), through the same runner
uv run czech-bench judge-requests $R/predictions.jsonl --out $R/judge_requests.jsonl --model $M
OPENROUTER_API_KEY=... uv run czech-infer run --config configs/inference/openrouter_primary.yaml \
    --requests $R/judge_requests.jsonl --out $R/judge
uv run czech-infer export $R/judge --kind judgements --out $R/judgements.jsonl
uv run czech-bench judge-score $R/predictions.jsonl $R/judgements.jsonl --results $R/results.json \
    --retry-out $R/judge_retry.jsonl
# retries: invalid (schema), missing or truncated judgements are in judge_retry.jsonl (see below)
OPENROUTER_API_KEY=... uv run czech-infer run --config configs/inference/openrouter_primary.yaml \
    --requests $R/judge_retry.jsonl --out $R/judge_retry1
uv run czech-infer export $R/judge $R/judge_retry1 --later-wins --kind judgements \
    --requests $R/judge_requests.jsonl --out $R/judgements.jsonl
uv run czech-bench judge-score ... --retry-out $R/judge_retry2.jsonl     # repeat until complete
uv run czech-bench report $R/results.json $CZECH_CORPUS_DATA/runs/other/results.json
```

* **Judgements and retries.** `export --kind judgements` exports a truncated judgement as null,
  so `judge-score` writes it to the retry file instead of accepting JSON that merely parses. A
  judgement can also be transport-successful (`ok`) and still invalid against the judge's
  schema. The run directory counts such a request as done, so retries go into a **new** output
  directory with the same config, and the merged export lists the directories in order with
  `--later-wins`: a done result of a later directory replaces an earlier one. Without
  `--later-wins`, overlapping done results with different outputs are refused (they mean
  overlapping shards). A rerun with other settings, e.g. a larger output budget, has another
  fingerprint and cannot be merged: run all judge requests again with the new settings.
* **Selective runs.** `--tasks` and `--ids` select requests, and so does `czech-bench requests
  --tasks`. For a fair comparison, score every model on the same request set. `czech-bench report`
  compares a task only if the scored cases are identical.
* **Reasoning runs.** The benchmark's `max_output_tokens` is sized for answers without reasoning.
  For reasoning, set `generation.extra_max_tokens`. If a run is truncated during reasoning, the
  output is null with an error and the request counts as `truncated`, not failed. Changing the
  budget changes the fingerprint, so such a rerun goes into a new directory.
* **Annotation requests** (silver references of #4) and **generation requests** (#7) are plain
  request files. They need no benchmark code.
* **Hosted services.** Only send texts that may be sent to them. Restricted sources (semANT after
  1900) and sources of unknown licence (WMT) are listed in `docs/sources.md`.

### Smoke test (OpenRouter, 2026-12-21)

The test used five benchmark cases from Wikipedia and Wikisource only: two diacritics, one
reorder, one summary, one modernization. `google/gemini-3.8-flash` generated the answers, with
reasoning effort low. `openai/gpt-6.2-sol` judged them, with reasoning effort medium and a JSON
response format.

* All 5 generations were `ok`. Reasoning came back separately (475 reasoning tokens for the
  reorder case), with token counts, actual cost ($0.0049), upstream provider and latency.
  `czech-bench score` consumed the export, including the inference cost table.
* The first judge run was refused: OpenRouter returned 404 because gpt-6.2-sol takes no
  `temperature`. This led to the `supported_parameters` pre-check and to `drop_params`. After
  the fix, both judgements were valid JSON (`judge-score`: complete, no retries), and the judge
  config was recorded unmixed. The cost was $0.026.

### Smoke test (local vLLM, 2026-12-21)

Qwen3-30B-A3B-Instruct-2507 on one GPU:

* Generation returned outputs, usage and latency, and `require_model_match` was satisfied.
* The two judge requests (JSON-object format) gave valid judgements; `judge-score` was complete.
* A `json_schema` request with an enum was followed. It reached its 200-token limit and was
  recorded as `truncated`, with the partial output kept.

## Local vLLM serving

`scripts/serve_vllm.sh` starts a temporary server on the GPUs you name. It binds to 127.0.0.1
only, and its settings come from environment variables:

```bash
nvidia-smi                                                     # which GPUs are free? take only assigned ones
GPUS=6 MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 PORT=8015 MAX_LEN=8192 scripts/serve_vllm.sh
GPUS=5,6 TP=2 MODEL=<model too large for one GPU> scripts/serve_vllm.sh                 # tensor parallel
```

The script prints the current GPU usage and the command it runs, then execs
`CUDA_VISIBLE_DEVICES=$GPUS vllm serve ... --host 127.0.0.1`. Stop it with Ctrl-C when you are
done. Settings:

* `GPUS`, the assigned GPU index(es). Required: never take all GPUs, and remember that
  `--gpu-memory-utilization` caps memory, it does not reserve it.
* `MODEL`, `SERVED_NAME`, `REVISION`.
* `PORT`, `MAX_LEN` (prompt plus output), `DTYPE` (bfloat16) or `QUANT` (e.g. fp8).
* `GPU_UTIL` (0.85).
* `TP` (tensor parallel size; it must equal the number of GPUs).
* `MAX_SEQS` (`--max-num-seqs`) and `MAX_BATCHED` (`--max-num-batched-tokens`).
* `API_KEY_ENV` (makes the server require a key).
* `VLLM` (the executable).

Extra arguments go to `vllm serve`.

vLLM is not a project dependency. Install it in its own environment, e.g.
`uv venv --python 3.12 ../vllm-venv && VIRTUAL_ENV=../vllm-venv uv pip install vllm`, then
`VLLM=../vllm-venv/bin/vllm`.

Deployment choices are ordinary endpoint configuration:

* **One model, one GPU, BF16** is the default when the model fits with KV-cache headroom. A ~30B
  model takes ~61 GB in BF16 and leaves ~20 GB of KV cache at `GPU_UTIL=0.85` on a 96 GB GPU.
* **Tensor parallelism** (`TP=2`, two GPUs) is for a model that does not fit on one GPU.
* **Independent replicas** (one server per GPU, each on its own port) give throughput. Give each
  replica a disjoint shard and its own output directory, then merge them in the export:

  ```bash
  uv run czech-infer run --config C.yaml --requests R.jsonl --out RUN/s0 --shard 0/2 --base-url http://127.0.0.1:8015/v1 &
  uv run czech-infer run --config C.yaml --requests R.jsonl --out RUN/s1 --shard 1/2 --base-url http://127.0.0.1:8016/v1 &
  wait; uv run czech-infer export RUN/s0 RUN/s1 --requests R.jsonl --out P.jsonl --strict
  ```

  Shards come from a stable hash of the id, so they are disjoint and complete. `export` refuses to
  merge directories that have different settings or overlapping results.

Useful vLLM settings:

* **Prefix caching** is on by default in vLLM V1. It helps here, because benchmark prompts share
  instructions and judge prompts share the long evaluator instruction.
* **`--max-model-len`**: set it to what the requests need (8192 covers the benchmark). A larger
  value costs nothing per request, but it limits how much a single sequence may occupy.
* **`--max-num-seqs`** caps the sequences in one batch; the default is 256 in recent versions.
  Raise it only if the server stays saturated, with requests waiting, while KV cache is free.
* **`--max-num-batched-tokens`** is the token budget per scheduler step, which controls chunked
  prefill. Larger values speed up prefill of long prompts, and smaller ones lower decode latency.
  Tune it only if needed.
* `VLLM_SERVER_DEV_MODE=1` enables `POST /reset_prefix_cache`, which the sweep uses to keep cache
  conditions comparable. It is fine on a loopback-only server.

## Efficient parallel inference

* **One client per endpoint.** A single `httpx.AsyncClient` serves the whole run, with a
  connection pool the size of the concurrency. A fixed pool of `concurrency` workers takes
  requests from a bounded queue, twice the concurrency deep. A finished request is replaced at
  once, without fixed groups. The request file is read lazily, so the dataset never sits in an
  unbounded queue.
* **Continuous batching is left to vLLM**, which batches the in-flight requests. Tune the
  concurrency per replica with the sweep below: 32 is a conservative start, and 256 was best
  for a 30B MoE model on one GPU (see [Results](#results-qwen3-30b-a3b-instruct-2507-on-one-rtx-pro-6000-blackwell-2026-12-21)). Set hosted concurrency
  independently (`client.concurrency` in the OpenRouter configs, default 16). A 429 response is
  retried after `Retry-After`.
* **Writes are incremental.** Each result is appended and flushed when it completes, and fsynced
  at least every 5 s. Out-of-order completion is harmless, because records are keyed by id. Resume
  reads only the status fields of earlier records.

## Throughput evaluation

`czech-infer sweep` runs the same measured requests at each client concurrency, and leaves the
server untouched. Before each measurement it runs a warm-up on a disjoint set of requests, then
resets the prefix cache (when the server allows it), so that cache conditions are comparable.
Throughput is measured over elapsed wall-clock time. During each run, the server's Prometheus
metrics (running and waiting requests, KV-cache usage, preemptions, token counters) and
`nvidia-smi` are sampled every second.

```bash
uv run czech-bench requests --all --out sweep_requests.jsonl
uv run czech-infer sweep --config configs/inference/vllm_local.yaml --requests sweep_requests.jsonl \
    --out sweep/ --concurrency 1,16,32,64,128,256 --limit 400 --warmup 32 --gpu-index 6
```

The results go to `sweep/sweep.json` and `sweep/sweep.md`, plus `sweep/c<N>.jsonl` with the
records of each run.

### Results: Qwen3-30B-A3B-Instruct-2507 on one RTX PRO 6000 Blackwell (2026-12-21)

**Setup**

* **Server:** vLLM 0.35.0 on GPU 6, alone on that GPU. BF16, `--max-model-len 8192`,
  `--gpu-memory-utilization 0.85` (58 GB weights, 228k-token KV cache), default
  `max_num_seqs`, `max_num_batched_tokens` 8192, prefix caching on.
* **Cache conditions:** the prefix cache was reset before every measured run, and every run
  had 19,392 prefix-cache hits, so the conditions were equal.
* **Other GPU activity:** GPUs 2 and 4 carried other users' jobs at 90–99 % utilization
  throughout. GPU 7 carried a small job. None of them shared GPU 6.
* **Client:** `vllm_local.yaml` (temperature 0, thinking off).
* **Workload:** the 745 bench-0.1 requests (main cases and format variants), plus 150
  generation-style requests of the kind #7 will send. Each generation request asks for a long
  Czech text (article, expanded rewrite, Q&A, commented summary) from a benchmark input, with
  `max_output_tokens` 1024. The requests were shuffled with seed 0.
* **Per run:** a warm-up of 32 disjoint requests.
* **Per request:** 350 input tokens and 322 generated tokens on average.
* **Data:** under `$CZECH_CORPUS_DATA/runs/sweep-qwen3-30b-a3b/`.

**Sweep 1:** 400 measured requests per concurrency (`sweep/`).

| concurrency | wall s | completed/s | gen tok/s | in tok/s | p50 s | p95 s | failed | truncated | running mean | KV max | preempt. | GPU util % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 854.5 | 0.47 | 150 | 164 | 1.36 | 6.74 | 0 | 55 | 0.98 | 0.01 | 0 | 99.6 |
| 16 | 172.1 | 2.33 | 750 | 815 | 4.31 | 20.96 | 0 | 57 | 15.2 | 0.07 | 0 | 100 |
| 32 | 117.4 | 3.41 | 1098 | 1194 | 5.72 | 27.64 | 0 | 58 | 28.8 | 0.12 | 0 | 100 |
| 64 | 80.5 | 4.97 | 1611 | 1742 | 7.35 | 35.62 | 0 | 56 | 54.7 | 0.24 | 0 | 99.9 |
| 128 | 58.8 | 6.81 | 2195 | 2385 | 10.16 | 43.93 | 0 | 61 | 89.5 | 0.40 | 0 | 97.8 |
| 256 | 46.5 | 8.60 | 2774 | 3015 | 14.71 | 44.50 | 0 | 58 | 133.1 | 0.57 | 0 | 96.0 |

**Sweep 2:** 863 measured requests (`sweep_large/`). Sweep 1 is short at high concurrency, and its
wall-clock time is dominated by the tail of long generations, so sweep 2 used a longer run.

| concurrency | wall s | completed/s | gen tok/s | in tok/s | p50 s | p95 s | failed | truncated | running mean | KV max | preempt. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 161.6 | 5.34 | 1715 | 1855 | 7.22 | 35.85 | 0 | 127 | 58.5 | 0.23 | 0 |
| 128 | 118.4 | 7.29 | 2345 | 2532 | 10.24 | 51.82 | 0 | 125 | 111.5 | 0.48 | 0 |
| 256 | 93.1 | 9.27 | 2973 | 3219 | 15.78 | 70.42 | 0 | 122 | 199.9 | 0.83 | 0 |
| 512 | 80.6 | 10.71 | 3443 | 3721 | 25.83 | 73.48 | 0 | 122 | 279.8 | 1.00 | 89 |

*completed/s* counts requests that ended `ok` or `truncated`; the sweep now also reports `ok/s`
(the truncations in each run are listed in the table).

**Findings**

* **The client is not the bottleneck.** The server's mean number of running requests is close to
  the client concurrency (15.2 of 16, 28.8 of 32, 58.5 of 64). The gap that remains is the
  drain at the end of a run, when fewer requests remain than the concurrency. GPU utilization is
  ~100 % at every concurrency. No request failed or timed out at any concurrency, so a
  comparison with `vllm bench serve` was not needed.
* **Throughput keeps rising up to the KV-cache limit.** It reaches about 3,000 gen tok/s at 256
  in-flight requests, 2.7× the throughput at 32. At 512 the KV cache is full (usage 1.0) and
  vLLM starts to preempt (89 preemptions): throughput gains only 16 % more while the median
  latency rises by 64 %. That is the practical plateau.
* **Truncations do not depend on concurrency.** About 14 % of the requests in every run hit
  their limit. Most are the 1024-token generation requests (54 of 58 at concurrency 32), which
  ask for long texts on purpose. The rest are 2 lemmatization and 2 diacritics benchmark cases
  where the model's output ran past `max_output_tokens`. These belong to the model's quality
  evaluation in #6; the budgets are not too small.

**Recommended operating point for #6/#7.** Batch jobs care about throughput, not latency, so use
**concurrency 256 per replica** for a ~30B MoE model with `--max-model-len 8192` and
`--gpu-memory-utilization 0.85` on one 96 GB GPU. The same server settings serve every
concurrency; tune nothing else first. Lower it if the server starts to preempt
(`vllm:num_preemptions_total` grows), which happens with longer contexts, a dense model, or
less KV cache. The default in `vllm_local.yaml` is 128, a safe value for unknown models. Run a
short sweep for each new model.

The optional replica comparison (two GPUs, disjoint shards) was not run: another user started a
job on the second assigned GPU (7) during the measurement. Replicas are independent servers,
so the aggregate throughput is expected to be about twice the single-GPU figure.
