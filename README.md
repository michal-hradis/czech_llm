# czech_llm

A Czech multitask instruction dataset, and the tooling behind it, for small (0.5–4B) language models
that process Czech text. The models are meant to correct, restore, annotate, extract, summarize,
classify, translate and retrieve text, including historical and OCR text.

The repository holds the code, configs, task definitions and documentation. Data, model outputs and
trained models are kept outside it (see [Data](#data)).

## The pipeline

```
sources ─► source-text dataset ─► task catalogue ─► benchmark + training exclusions
             (czech-corpus)        (czech-tasks)      (czech-bench)
                                                            │
inference runner ─► teacher selection ─► training-data generation ─► export ─► student training
 (czech-infer)                           (czech-gen: pilot, production)        (czech-train)
```

1. **Source-text dataset:** Czech documents (Wikipedia, Wikisource, UD treebanks, BUT-LCC web and
   news, parliament transcripts, the semANT historical collection, WMT), with provenance, licence
   and a document-level train/validation/test split. Current release: **v0.2**.
2. **Task catalogue:** 125 text-processing tasks in 13 families. Each task has a canonical target,
   output representations, validation and Czech instruction seeds. They are defined in YAML
   (`tasks/`).
3. **Benchmark:** fixed evaluation cases from the test split, with parsers, metrics and an
   LLM-judge protocol (**bench-0.2**). Its documents are excluded from all training data.
4. **Inference runner:** one resumable client for local vLLM and OpenAI-compatible APIs. Used to
   evaluate teachers and to generate data.
5. **Teacher selection:** candidate models scored on bench-0.2. The data is generated with Gemma 4
   31B.
6. **Training-data generation:** sampling under the exclusions, then canonical records made by
   deterministic generators, treebank annotation and teacher models. The records are validated,
   given provenance and rendered into chat examples. The production export has about 905k
   examples ([docs/production.md](docs/production.md)); its corrected re-rendering (#65) has 918k.
   A second production dataset over the newly merged tasks adds 486k
   ([docs/production2.md](docs/production2.md)); that combined export has 1.40M.
   A third, from dataset v0.3, adds 493k ([docs/production3.md](docs/production3.md)): 1.90M in all.
7. **Student training:** full-parameter SFT of small causal LMs on an export, on one GPU or with
   DDP.

## Getting started

Requirements: Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/). The test suite needs no data
and no GPU.

```bash
uv sync --extra dev                 # core packages + pytest   (--extra train adds torch/transformers)
uv run pytest -q                    # core suite, a few minutes, synthetic data only; the training
                                    #   tests are skipped unless --extra train is installed
uv run czech-tasks summary          # the task catalogue: counts by family, method, target type
uv run czech-gen render --runs tests/fixtures/gen \
    --record 'corr.diacritics_restore/17803bcbd23efe39@25a9a6427de5a6ae'   # one record as a chat example
```

**With data access** (set `CZECH_CORPUS_DATA`, see below), a small generation run on the real
dataset needs no GPU:

```bash
export CZECH_CORPUS_DATA=/path/to/czech_llm_data
uv run czech-gen sample   --config configs/generation/smoke.yaml --out $CZECH_CORPUS_DATA/generation/my-smoke
uv run czech-gen generate --config configs/generation/smoke.yaml --out $CZECH_CORPUS_DATA/generation/my-smoke
uv run czech-gen status   $CZECH_CORPUS_DATA/generation/my-smoke
```

Teacher steps need a model server. vLLM runs from its own virtual environment
(`scripts/serve_vllm.sh`; [docs/inference.md](docs/inference.md)). Training needs
`uv sync --extra train`, a GPU and, for the compiled fast path, a uv-managed Python
([docs/training.md](docs/training.md)).

**Where to start reading:**

| you want to … | read |
|---|---|
| understand what the models should learn | [docs/tasks.md](docs/tasks.md), then the generated [task catalogue](docs/task_catalogue.md) |
| add or change a task's training data | [docs/generation.md](docs/generation.md) (the pipeline's entry point), then the task-family doc below |
| evaluate a model | [docs/benchmark.md](docs/benchmark.md), [docs/inference.md](docs/inference.md) |
| train a student | [docs/training.md](docs/training.md) |
| know what the current dataset contains | [docs/production.md](docs/production.md), [docs/production2.md](docs/production2.md), [docs/production3.md](docs/production3.md) |

## Repository map

| path | what |
|---|---|
| `czech_corpus/` | `czech-corpus`: source preparation and the dataset build (`prepare`, `build`, `stats`) |
| `czech_tasks/`, `tasks/` | `czech-tasks`: the task catalogue (YAML in `tasks/`), its validation, docs and renderers |
| `czech_bench/` | `czech-bench`: benchmark build, requests, scoring, judge, silver references, teacher reports |
| `czech_infer/` | `czech-infer`: the resumable inference runner (vLLM, OpenRouter, any OpenAI-compatible API) |
| `czech_gen/` | `czech-gen`: training-data generation: pool, sampling, generators, teacher jobs, validation, export, report |
| `czech_train/` | `czech-train`: student SFT (`prepare`, `train`, `bench`, `export`) |
| `configs/` | YAML configs: `sources.yaml`, `benchmark*.yaml`, `inference/`, `teachers/`, `generation/`, `presentation/`, `training/` |
| `benchmark/<version>/` | benchmark manifests and the training exclusions (ids and hashes only) |
| `splits/<dataset version>/` | the document-level split membership (ids only) |
| `scripts/` | shell entry points: model serving, teacher evaluation, generation chains, fixture builders |
| `tests/` | pytest suite (synthetic corpora; fixtures in `tests/fixtures/`) |
| `docs/` | documentation (below) |

## Data

Data is never committed. Everything large lives under `CZECH_CORPUS_DATA`, which defaults to
`data/` in the repository (a directory or a symlink to large storage). `czech-train` has no
default: its configs use `${CZECH_CORPUS_DATA}` and refuse to run when it is unset.

| subdirectory | content |
|---|---|
| `raw/`, `sources/` | downloaded inputs and per-source normalized documents |
| `dataset/<version>/` | built dataset releases |
| `benchmark/<version>/` | benchmark cases and model outputs |
| `generation/<run>/` | generation run directories, exports and reports |
| `runs/` | inference runner outputs (teacher evaluation, judges) |
| `training/` | tokenization caches and training runs |

Some sources are restricted: semANT is an internal sample and BUT-LCC is gated. Their texts, and
anything derived from them (generated records, inspection samples, trained models), stay in the
data area and are not published. API keys are passed as environment variables
(`OPENROUTER_API_KEY`, `HF_TOKEN`), never stored in configs.

**Getting the data.** The frozen release v0.2 (`dataset/v0.2/`) and the benchmark cases
(`benchmark/bench-0.2/`) are obtained as they are: copy the data area from the project's
storage and point `CZECH_CORPUS_DATA` at it. Do not rebuild v0.2. The benchmark manifests and
exclusions record the SHA-256 of its `build.json`, and the generation pool refuses a dataset
whose build hash does not match. A rebuild, even with the same documents, gets a different hash
(source manifests, commit).

**A new corpus version** (needs the internal semANT sample and an HF token for BUT-LCC) is built
under a new version name. It then needs its own benchmark version and exclusions
([docs/dataset.md](docs/dataset.md), [docs/benchmark.md](docs/benchmark.md)):

```bash
scripts/download_public.sh                       # small public inputs (~1.1 GB)
uv run czech-corpus prepare wikipedia wikisource ud wmt
uv run czech-corpus prepare psp --set cache_only=false     # the default replays only an existing page cache
uv run czech-corpus prepare semant                         # the internal sample, in $CZECH_CORPUS_DATA/raw/semant
HF_TOKEN=... uv run czech-corpus prepare butlcc            # gated, streamed selectively
uv run czech-corpus build --version v0.3                   # never an existing version
```

## Documentation

In pipeline order. GitHub issue numbers point to the design discussion.

**Source-text dataset** (`czech-corpus`)

| doc | content |
|---|---|
| [sources.md](docs/sources.md) | each source: periods, genres, text condition, access, licence; sources assessed and not used |
| [dataset.md](docs/dataset.md) | target volume, sampling, build, deduplication, splits; rebuilding and adding a source |
| [format.md](docs/format.md) | the document format (fields of the JSONL files) |
| [stats.md](docs/stats.md) | size and composition of release v0.2 |

**Tasks and presentation** (`czech-tasks`)

| doc | content |
|---|---|
| [tasks.md](docs/tasks.md) | catalogue design: task fields, target types, representations, conventions, how to extend |
| [task_catalogue.md](docs/task_catalogue.md) | the full catalogue, generated from `tasks/` (`czech-tasks docs`) |
| [instructions.md](docs/instructions.md) | how a record becomes a chat example: instruction pools, formats, identifiers, the training export |

**Evaluation and models** (`czech-bench`, `czech-infer`)

| doc | content |
|---|---|
| [benchmark.md](docs/benchmark.md) | bench-0.1 and bench-0.2: tasks, cases, scoring, LLM judge, silver references, how to run |
| [inference.md](docs/inference.md) | the inference runner and local vLLM serving (`scripts/serve_vllm.sh`) |
| [teachers.md](docs/teachers.md) | teacher selection: recommendation, evidence, method, reproduction |
| [teachers_report.md](docs/teachers_report.md) | the generated teacher-selection report behind teachers.md (do not edit) |

**Training-data generation** (`czech-gen`)

| doc | content |
|---|---|
| [generation.md](docs/generation.md) | **start here:** concepts, quickstart, CLI, exclusions, schema, validation, runs, adding a generator |
| [generation_deterministic.md](docs/generation_deterministic.md) | deterministic and UD-annotation targets: correction, segmentation, morphology, classification, … |
| [generation_documents.md](docs/generation_documents.md) | document, OCR-layout and exact text-processing tasks: page furniture, OCR hypotheses, structure, diffs, inline edits |
| [teacher_generation.md](docs/teacher_generation.md) | teacher targets: prompts, answer parsing, retries, the ledger, `teacher-run`; NER, summary, modernization, translation, morphology |
| [teacher_generation_ext.md](docs/teacher_generation_ext.md) | further teacher tasks: real-OCR correction, historical text, rewriting, keywords, classification, summaries, extraction, headings, translation |
| [generation_rag.md](docs/generation_rag.md) | retrieval, search and query tasks: query bundles, rewriting, structured search, grounded answers, evidence |
| [generation_evaluation.md](docs/generation_evaluation.md) | evaluation tasks: flawed responses, refinement, instruction compliance, atomic claims, verification, NLI |
| [pilot.md](docs/pilot.md) | the pilot dataset (~95k examples): findings, and the `czech-gen report` analysis tool |
| [production.md](docs/production.md) | the production dataset (~905k examples): mixture, quality check, counts, cost, reproduction |
| [production2.md](docs/production2.md) | the second production dataset (#108, ~486k examples of the newly merged tasks) and the combined export |
| [production3.md](docs/production3.md) | the third production dataset (#133, ~493k examples from dataset v0.3) and the current combined export |
| [dataset_statistics.md](docs/dataset_statistics.md) | statistics of the current training export per family, task and source |

**Student training** (`czech-train`)

| doc | content |
|---|---|
| [training.md](docs/training.md) | quickstart, configs and presets, batching, precision, outputs, ClearML, efficiency benchmark |

## Conventions

- **Benchmark exclusions are enforced, not advised.** Generation never uses a benchmark document
  or anything in its split component, in any role (input, candidate, distractor, context).
  Production runs require the definitive manifest (`benchmark/<version>/exclusions.json`), and
  `czech-gen report` re-checks every run independently and fails closed.
- **Runs are fingerprinted and resumable.** A run directory belongs to one configuration. Every
  step can be repeated and continues where it stopped.
- **No semantic filters by default.** Teacher outputs are validated mechanically. Quality is
  checked by reading stratified samples (`czech-gen report`).
- GitHub issue numbers (#N) in the docs point to the design discussion of a component.
