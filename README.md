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
uv run czech-bench silver-select                       # bench-0.2: annotation requests (then silver-check, silver-freeze)
```
