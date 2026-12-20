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
uv run czech-corpus prepare semant --set input_dir=/path/to/semant_export
HF_TOKEN=... uv run czech-corpus prepare butlcc  # gated, streamed selectively
uv run czech-corpus build --version v0.1
uv run pytest
```

Data is not committed. `data/` is a symlink to large storage (or set `CZECH_CORPUS_DATA`).
