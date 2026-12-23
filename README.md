# czech_llm

Czech multitask instruction dataset for small language models (milestone #1).

## Source-text dataset (#2)

A representative collection of contemporary and historical Czech source documents, sampled from
suitable corpora. Every document has provenance, licence information and a document-level split.

* [docs/sources.md](docs/sources.md): inventory and assessment of sources (coverage, access, terms)
* [docs/dataset.md](docs/dataset.md): target volume, sampling and access workflow, splits, benchmark reserve
* [docs/format.md](docs/format.md): the common document format
* [docs/stats.md](docs/stats.md): statistics of the current release
* `configs/sources.yaml`: all sampling parameters

```bash
uv sync --extra dev
scripts/download_public.sh                       # small public inputs (~1.1 GB)
uv run czech-corpus prepare wikipedia wikisource ud wmt psp
uv run czech-corpus prepare semant              # reads data/raw/semant (internal semANT sample)
HF_TOKEN=... uv run czech-corpus prepare butlcc  # gated, streamed selectively
uv run czech-corpus build --version v0.2
uv run pytest
```

Data is not committed. `data/` is a symlink to large storage (or set `CZECH_CORPUS_DATA`).

## Task catalogue (#3)

The text-processing tasks and instruction variations that the benchmark (#4) and the training data
(#7–#9) are generated from: canonical targets, output representations, sources, generation and
validation methods, Czech instruction seeds and examples.

* [docs/tasks.md](docs/tasks.md): design, conventions, benchmark subset, how to extend
* [docs/task_catalogue.md](docs/task_catalogue.md): the full catalogue (generated from `tasks/`)
* `tasks/`: machine-readable catalogue (YAML)

```bash
uv run czech-tasks validate   # structural and example checks
uv run czech-tasks summary    # counts by family, method, target type, benchmark slice
uv run czech-tasks docs       # regenerate docs/task_catalogue.md
```

## Benchmark (#4)

Fixed evaluation cases from the v0.2 test split and WMT, with parsers, format checks,
reference-based metrics and a structured LLM-judge protocol for open-ended tasks. bench-0.2 adds
application tasks (NER, relevance, reranking, highlighting, grounded QA, claim verification)
with silver references from two independent annotator models.

* [docs/benchmark.md](docs/benchmark.md): methodology, selected tasks, scoring protocol, judge, silver references, workflow
* `configs/benchmark.yaml` (bench-0.1), `configs/benchmark-0.2.yaml` (bench-0.2): the benchmark specifications
* `benchmark/<version>/`: manifest (case and document ids, hashes) and training exclusions
* `splits/<dataset version>/`: the fixed document-level split membership (ids only)

```bash
uv run czech-bench build                               # cases -> data/benchmark/<version>/
uv run czech-bench requests --out requests.jsonl       # chat requests for a model run
uv run czech-bench score predictions.jsonl --out results.json
uv run czech-bench report results_a.json results_b.json
uv run czech-bench silver-select                       # bench-0.2: items to annotate (then silver-next rounds, silver-freeze)
```

## Inference runner (#5)

One asynchronous client for local vLLM and OpenRouter (or any OpenAI-compatible API) with
durable, resumable per-request results; used for teacher evaluation (#6), judges/annotation (#4)
and data generation (#7).

* [docs/inference.md](docs/inference.md): request/result format, configuration, resuming, vLLM serving, throughput
* `configs/inference/`: endpoint configs; `scripts/serve_vllm.sh`: temporary local vLLM server

```bash
GPUS=6 MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 scripts/serve_vllm.sh      # on your assigned GPU
uv run czech-infer run --config configs/inference/vllm_local.yaml --requests run/requests.jsonl --out run/gen
uv run czech-infer export run/gen --requests run/requests.jsonl --out run/predictions.jsonl --strict
uv run czech-infer status run/gen
```

## Teacher selection (#6)

Candidate teacher models and settings evaluated on bench-0.2 with a validated LLM judge, with
throughput and GPU cost, and the recommended teachers per task family.

* [docs/teachers.md](docs/teachers.md): results, recommendations, method, workflow
* `configs/teachers/`: one runner config per model and setting, and the judge config
* `scripts/run_teachers.sh` (serve, run, export, score), `scripts/run_hosted_references.sh` (the same for
  hosted models), `scripts/judge_teachers.sh` (judge, retries, second judge)
* `czech-bench teacher-report`, `teacher-inspect`, `judge-subset`, `judge-agreement`

## Training-data generation (#7)

Foundation (#21): source sampling under the benchmark exclusions, versioned instances and
canonical records with provenance, resumable fingerprinted runs, and both generator paths
(deterministic and teacher through the runner). Student-facing renderings come from the records
via the #3 renderers.

* [docs/generation.md](docs/generation.md): exclusions, schema, interfaces, sampling, runs, fixtures
* [docs/generation_deterministic.md](docs/generation_deterministic.md): deterministic and UD-annotation
  targets for 15 tasks (#22), `configs/generation/deterministic.yaml`
* [docs/teacher_generation.md](docs/teacher_generation.md): teacher targets (#23): controlled prompts,
  task adapters (NER, summary, modernization, translation, retrieval chain, the teacher route for
  morphology on text without annotation), retries, teacher identity, resumable ledger
* [docs/pilot.md](docs/pilot.md): the pilot dataset (#8): mixture, teachers, `czech-gen report`
  (coverage, rejections, teacher cost, independent exclusion check, inspection sample), results
* [docs/production.md](docs/production.md): the production dataset (#9): mixture, the 1 % check and
  its decisions, wanted vs accepted counts, teacher cost, reproduction (`scripts/gen_chain.sh`)
* [docs/teacher_generation_ext.md](docs/teacher_generation_ext.md): more teacher-generated catalogue
  tasks (#34): real-OCR correction, orthography normalization, shortening
* [docs/generation_evaluation.md](docs/generation_evaluation.md): evaluation and refinement tasks (#36):
  flawed responses with known, localized errors (`eval.*`), instruction compliance, shared perturbation
  primitives; atomic claims, claim verification and NLI from one claim annotation
* [docs/generation_rag.md](docs/generation_rag.md): query understanding, structured search and retrieval
  evidence (#35): query bundles and the rewrite, decomposition, clarification, expansion and
  classification tasks; structured search requests in supplied schemas
* `configs/generation/`: run configs; `tests/fixtures/gen/`: fixture records for #22–#24

```bash
uv run czech-gen sample   --config configs/generation/smoke.yaml --out data/generation/smoke
uv run czech-gen generate --config configs/generation/smoke.yaml --out data/generation/smoke
uv run czech-gen teacher-requests --config configs/generation/smoke.yaml --out data/generation/smoke
uv run czech-gen status data/generation/smoke
uv run czech-gen teacher-run --config configs/generation/teacher_smoke.yaml --out DIR   # #23, retries included
```

## Student training (#60)

Full-parameter SFT of small causal LMs (starting with Qwen3-0.6B-Base) on a training export, on one
GPU or with single-node DDP; ClearML reporting without model uploads; resumable checkpoints and HF
inference exports (#63).

* [docs/training.md](docs/training.md): setup, data adapter, batching, precision and loss, outputs,
  ClearML, verified runs
* `configs/training/`: run configs

```bash
uv sync --extra train
czech-train prepare configs/training/qwen3-0.6b-pilot.yaml        # tokenise + batch plan
CUDA_VISIBLE_DEVICES=1 czech-train train configs/training/qwen3-0.6b-pilot.yaml
CUDA_VISIBLE_DEVICES=1,5,6,7 torchrun --nproc_per_node 4 -m czech_train.cli train CONFIG
```
