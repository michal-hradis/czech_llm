# Czech source-text dataset: target, sampling, splits, workflow

## Status (v0.1, 2026-12-20)

`data/dataset/v0.1`: **51,358 documents, 41.9M words, 266M characters** from BUT-LCC,
Wikisource, Wikipedia, UD, psp.cz and WMT (see [stats.md](stats.md)). Splits: 48,641 train,
1,058 validation and 1,659 test (benchmark reserve). The frozen id lists are in `splits/v0.1/`.

**semANT is not included yet.** That is why uncorrected OCR is only about 8 % of the words and
pre-1990 text only about 39 %. Adding the semANT sample (up to 6k excerpts per period) and
rebuilding as v0.2 with `--freeze-from data/dataset/v0.1` brings historical OCR to the planned
share and keeps the v0.1 reserve.

## Purpose and target volume

The dataset is **source material** for task generation (#3, #7) and for benchmark construction (#4),
not pre-training data. What matters is diversity of periods, genres and text conditions (OCR noise,
historical orthography, spoken style), not raw size.

**Target: about 60–100k documents and 150–300M characters (about 25–50M words), at least 40 % of
the text from before 1990, and every period × genre cell that the sources offer.**

Rationale:

* Tasks work on passages of roughly 100–1,500 words. At a median of a few hundred to a few
  thousand words per document, 60–100k documents give **several hundred thousand distinct
  passages**. That is enough for the pilot (#8, about 10k examples) and the initial large-scale
  dataset (#9, about 0.5–1M examples) without heavy reuse of the same passage (at most about 2–5
  examples per passage, with different tasks).
* The test split (3 %, about 2–3k documents) gives the benchmark (#4, 500–1,000 examples) enough
  held-out documents in every period and genre. Validation (2 %) supports pilot analysis.
* At this size everything (MinHash dedup, stats, rebuilds) runs in minutes on one machine, and the
  compressed release is a few hundred MB.
* Historical Czech is the emphasis, so the historical sources are sampled more densely than the
  contemporary ones, which are abundant and easy to extend.

Per-source budgets (configs/sources.yaml):

| source | budget | expected share |
|---|---|---|
| semANT | ≤ 6,000 docs per period × 7 periods, one 8-chunk excerpt (~10k chars) each | largest historical OCR part |
| psp.cz | 8 sessions per term (16 before 1945) × 4 pages; v0.1 from cache (terms up to 1993–96) | 1.3k docs, 1850–1995 |
| Wikisource | all works, ≤ 20 pages each; 15 % of Ottův slovník entries | 11.6k docs, ~100M chars |
| Wikipedia | 4 % of articles with 1.5k–60k chars | ~10k docs |
| UD treebanks | all | ~8.8k docs |
| WMT | all (cs–en, cs–de) | 355 docs |
| BUT-LCC | per-part quotas: 3k each of CulturaX, HPLT, TenTen, news media and discussions; 1.5k each of 2 BUT crawls and undated historical OCR | ~19.5k docs |

The budget is a starting point. Raise a sampling rate or quota in the config and rebuild if a
period or genre cell turns out too thin for the task catalogue (#3).

## Sampling and access workflow

```
scripts/download_public.sh           # Wikipedia, Wikisource, UD, WMT (~1.1 GB raw)
uv run czech-corpus prepare wikipedia wikisource ud wmt
uv run czech-corpus prepare psp      # polite crawl, ~1-3 h, cached in data/raw/psp/http_cache
uv run czech-corpus prepare semant --set input_dir=/path/to/semant_export
HF_TOKEN=... uv run czech-corpus prepare butlcc
uv run czech-corpus build --version v0.1
```

* `prepare` runs one adapter (`czech_corpus/sources/*.py`) and writes
  `data/sources/<source>.jsonl.gz` plus `<source>.manifest.json` (config, git commit, time).
* All sampling is **deterministic**: decisions use `stable_unit(seed, source, id)`, a SHA-1 based
  hash, so the same raw inputs and config always give the same documents. Changing a rate only
  adds or removes the documents near the threshold.
* No large corpus is downloaded in full. BUT-LCC is streamed from the beginning of selected shards,
  psp.cz is sampled per term and session, and semANT is read in three streaming passes over a local
  export.
* `data/` is a symlink to large storage (`/mnt/maia/czech_llm_data`) and is not committed.

### Expanding later

Raise the quotas and rerun `prepare`, or add an adapter (a module with
`iter_documents(cfg) -> Iterator[Document]`, registered in `czech_corpus/sources/__init__.py`).
Then rebuild with `--freeze-from data/dataset/<previous version>` so that every document already
in test or validation stays there.

## Build: filtering, deduplication, splits

`czech-corpus build` (`czech_corpus/build.py`):

1. **Quality filter:** at least 300 characters, a letter ratio of at least 0.6, and Czech by a
   function-word heuristic. Slovak is rejected. Another language is rejected only when the Czech
   signal is also weak, so Czech articles that list foreign titles are kept. Counts per source and
   reason go to `build.json`.
2. **Exact duplicates** (normalized text) are dropped. Which copy survives follows a source priority.
3. **Near duplicates:** MinHash LSH over word 5-gram shingles at Jaccard 0.8, across all sources.
   Duplicates with the same text origin are dropped. Duplicates with a different origin (OCR vs.
   transcription) are kept, linked and placed in the same split.
4. **Splits:** documents are joined into components by `group_id` (same work, session, library
   document, article) and by near-duplicate links. A seeded hash of the component key assigns
   **test 3 %**, **validation 2 %** and **train 95 %**. A work, a session or two versions of the
   same text therefore never straddle splits.
5. **Statistics:** `stats.json` and `stats.md` give size, document count, words and characters by
   split, source, period, genre, text origin and redistribution class, a period × genre matrix and
   length percentiles.

### Benchmark reserve

`test` is the **benchmark reserve for #4**. Its documents, and anything in the same component,
must not be used for training-data generation (#7–#9). The id lists
`splits/{test,validation}.ids.txt` are copied to `splits/<version>/` in the repo, so the reserve
is frozen and visible in Git even though the data is not.

Caveats:

* Public sources (Wikipedia, Wikisource, WMT, UD) may be in the teachers' and students'
  pre-training data. Splits prevent leakage between our training and benchmark data, but they
  cannot prevent memorization from pre-training. Report benchmark results per source, and give
  most weight to the OCR'd semANT and psp.cz material.
* UD keeps its own train, dev and test labels in `meta.ud_split`. Our split ignores them, because
  documents are the unit here.

## Release outputs

```
data/dataset/<version>/
  train.jsonl.gz  validation.jsonl.gz  test.jsonl.gz
  splits/{train,validation,test}.ids.txt  splits/dropped_duplicates.tsv
  build.json      # build config, git commit, source manifests, filtering counts
  stats.json  stats.md
```
