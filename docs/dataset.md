# Czech source-text dataset: target, sampling, splits, workflow

## Status (v0.1, 2026-12-20)

`data/dataset/v0.1`: **51,362 documents, 41.9M words, 266M characters** from BUT-LCC,
Wikisource, Wikipedia, UD, psp.cz and WMT (see [stats.md](stats.md)). Splits: 48,626 train,
1,058 validation and 1,678 test.

**v0.1 is preliminary and its splits are not frozen.** semANT is not included yet, which is why
uncorrected OCR is only about 8 % of the words and pre-1990 text only about 39 %. The definitive
splits, including the benchmark reserve, are built and frozen only after the semANT sample
(10,000 documents) is integrated. **Do not start benchmark or training-data generation from v0.1.**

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
| semANT | 10,000 documents pre-selected from the semANT export (partially stratified by time and source); integrated in a follow-up | largest historical OCR part |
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
uv run czech-corpus prepare psp --set cache_only=false   # polite crawl, ~1-3 h, cached in data/raw/psp/http_cache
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
* `psp.cache_only: true` (the v0.1 setting) only replays the existing page cache in
  `data/raw/psp/http_cache`. On a fresh machine, run with `cache_only=false` to crawl.
* `data/` is a symlink to large storage (`/mnt/maia/czech_llm_data`) and is not committed.

### Expanding later

Raise the quotas and rerun `prepare`, or add an adapter (a module with
`iter_documents(cfg) -> Iterator[Document]`, registered in `czech_corpus/sources/__init__.py`),
then rebuild. Split assignment is recomputed on every build. Once the definitive split is frozen,
extending the dataset needs an explicit freezing mechanism. Such a mechanism must keep the frozen
documents and their text hashes, carry split constraints through duplicates, and reject
conflicting or missing frozen assignments. It is deliberately not implemented yet.

## Build: filtering, deduplication, splits

`czech-corpus build` (`czech_corpus/build.py`):

1. **Quality filter:** at least 300 characters, a letter ratio of at least 0.6, and Czech by a
   function-word heuristic. Slovak is rejected. Another language is rejected only when the Czech
   signal is also weak, so Czech articles that list foreign titles are kept. Counts per source and
   reason go to `build.json`.
2. **Relationships first:** group membership (`group_id`: same work, session, library document,
   article) and duplicate links are recorded for *all* documents before anything is dropped. A
   removed duplicate therefore still joins the groups it belonged to.
3. **Exact duplicates** (normalized text) are dropped. Which copy survives follows a source priority.
4. **Near duplicates:** MinHash LSH over word 5-gram shingles proposes candidates across all
   sources. Each candidate is verified by exact shingle Jaccard (≥ 0.8) on the full texts.
   Verified duplicates with the same text origin are dropped. Those with a different origin (OCR
   vs. transcription) are kept, linked and placed in the same split.
5. **Splits:** a seeded hash of each component's key assigns **test 3 %**, **validation 2 %** and
   **train 95 %**. A work, a session or two versions of the same text never straddle splits.
6. **Statistics:** `stats.json` and `stats.md` give size, document count, words and characters by
   split, source, period, genre, text origin and redistribution class, a period × genre matrix and
   length percentiles.

### Benchmark reserve

`test` is the **benchmark reserve for #4**. Its documents, and anything in the same component,
must not be used for training-data generation (#7–#9). The reserve becomes definitive with the
first release that includes semANT. Its id lists will then be committed to the repo so that it is
fixed and visible in Git even though the data is not.

Known limitations, to address before that release (review of PR #10):

* Whole-document Jaccard misses partial overlaps, e.g. a semANT excerpt vs. the full Wikisource
  transcription of the same work. The MinHash signature uses only the first 30k characters
  (verification uses the full text). Known Kramerius UUID links across sources should be used for
  grouping.
* Source manifests do not yet record immutable input revisions or checksums.
* Wikisource does not yet use translation licences in the licence record, and treats every CC
  licence as `allowed` (ignoring NC variants).
* Statistics do not yet separate online discussions from transcribed speech (both are `spoken`;
  `meta.subgenre` tells them apart).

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
