# Czech source-text dataset: target, sampling, splits, workflow

## Status (v0.2, 2026-12-20)

`data/dataset/v0.2`: **60,805 documents, 56.7M words, 359M characters** from semANT, BUT-LCC,
Wikisource, Wikipedia, UD, psp.cz and WMT (see [stats.md](stats.md)). Splits: 57,624 train,
1,163 validation and 2,018 test.

v0.2 adds the semANT sample: 9,443 excerpts of uncorrected OCR from Czech digital libraries,
1500s–2020s, mostly 1800–1945. With it, uncorrected OCR is 32 % of the words (8 % in v0.1) and
text from before 1990 is 53 % (39 % in v0.1). Documents are also linked into one split
component by shared Kramerius uuids and by partial text overlap. Of the 700 overlap links found,
138 join a semANT excerpt to a Wikisource or BUT-LCC text of the same work.

**The v0.2 splits are fixed for the initial benchmark and teacher experiments** (#4, #6): the
benchmark bench-0.1 is built from v0.2 as it is, and its manifest records the hash of the v0.2
`build.json` ([benchmark.md](benchmark.md)). The split membership is committed in
`splits/v0.2/` (document ids per split, gzipped, and the dropped duplicates; no text), so it can
be checked without the data. Do not rebuild v0.2 in place; a new build is a new version. The remaining limitations listed under [Benchmark reserve](#benchmark-reserve) are
accepted for now. v0.1 is superseded.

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
| semANT | the stratified 9,864-document sample `sample.cz.2` (books, periodicals and other items × historical periods, many periodical titles); one excerpt of 12 contiguous OCR chunks (about 10k characters) per document | 9.4k docs, ~93M chars, largest historical OCR part |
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
uv run czech-corpus prepare semant          # reads data/raw/semant (sample copied from the semANT export)
HF_TOKEN=... uv run czech-corpus prepare butlcc
uv run czech-corpus build --version v0.2
```

* `prepare` runs one adapter (`czech_corpus/sources/*.py`) and writes
  `data/sources/<source>.jsonl.gz` plus `<source>.manifest.json` (config, git commit, time).
* All sampling is **deterministic**: decisions use `stable_unit(seed, source, id)`, a SHA-1 based
  hash, so the same raw inputs and config always give the same documents. Changing a rate only
  adds or removes the documents near the threshold.
* No large corpus is downloaded in full. BUT-LCC is streamed from the beginning of selected shards,
  psp.cz is sampled per term and session, and semANT reads only the documents of a pre-drawn
  sample (`data/raw/semant/sample.cz.2`, selection described in
  `data/raw/semant/sample.cz.README.md` and [sources.md](sources.md)).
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
   article), shared Kramerius uuids (a semANT document or its parent volume, the scans a
   Wikisource page cites, the uuid in a BUT-LCC historical record id) and duplicate links are
   recorded for *all* documents before anything is dropped. A removed duplicate therefore still
   joins the groups it belonged to.
3. **Exact duplicates** (normalized text) are dropped. Which copy survives follows a source priority.
4. **Near duplicates:** MinHash LSH over word 5-gram shingles proposes candidates across all
   sources. Each candidate is verified by exact shingle Jaccard (≥ 0.8) on the full texts.
   Verified duplicates with the same text origin are dropped. Those with a different origin (OCR
   vs. transcription) are kept, linked and placed in the same split.
5. **Partial overlap:** a document is linked to every longer document that contains at least
   10 % of its word 5-grams (a 1-in-8 hash sample, at least 8 sampled hits; 5-grams found in more
   than 5 documents are ignored as boilerplate). This catches what whole-document Jaccard misses,
   e.g. a semANT OCR excerpt of a book that Wikisource transcribes chapter by chapter, or two
   anthologies printing the same poems. Nothing is dropped; the link is recorded in
   `dedup.overlaps` and puts both documents in one component.
6. **Splits:** a seeded hash of each component's key assigns **test 3 %**, **validation 2 %** and
   **train 95 %**. A work, a session or two versions of the same text never straddle splits.
7. **Statistics:** `stats.json` and `stats.md` give size, document count, words and characters by
   split, source, period, genre, text origin and redistribution class, a period × genre matrix and
   length percentiles.

### Benchmark reserve

`test` is the **benchmark reserve for #4**. Its documents, and anything in the same component,
must not be used for training-data generation (#7–#9). The ids of the documents and components
that the benchmark uses are committed in `benchmark/<version>/exclusions.json`, together with the
source-level exclusions (WMT in every split).

Known limitations (review of PR #10):

* Resolved in v0.2: partial overlaps (step 5) and Kramerius uuid links across sources (step 2).
  The near-duplicate MinHash signature still uses only the first 30k characters (verification
  uses the full text), but partial-overlap linking covers whole documents.
Still open before freezing:

* Source manifests do not yet record immutable input revisions or checksums.
* Wikisource does not yet use translation licences in the licence record, and treats every CC
  licence as `allowed` (ignoring NC variants).
* Statistics do not yet separate online discussions from transcribed speech (both are `spoken`;
  `meta.subgenre` tells them apart).
* semANT books have no genre in the catalogue, so all 2.7k book excerpts are `nonfiction`, which
  includes novels and poetry (see [sources.md](sources.md)). Per-genre benchmark slices of the
  historical material need a better genre signal first.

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
