# Czech source-text dataset: target, build, splits

How the document-level source dataset is sampled, built, deduplicated and split, and how to
rebuild or extend it (`czech_corpus/`, `czech-corpus`). The sources themselves are described in
[sources.md](sources.md), the document fields in [format.md](format.md) and the numbers of the
current release in [stats.md](stats.md).

## Current release: v0.2

`$CZECH_CORPUS_DATA/dataset/v0.2`: **60,805 documents, 56.7M words, 359M characters** from
semANT, BUT-LCC, Wikisource, Wikipedia, UD, psp.cz and WMT. Splits: 57,624 train, 1,163
validation, 2,018 test. Uncorrected OCR is 32 % of the words and text from before 1990 is 53 %.

**The v0.2 splits are fixed.** Benchmarks bench-0.1 and bench-0.2 are built from v0.2, and their
manifests record the SHA-256 of its `build.json` ([benchmark.md](benchmark.md)). The split
membership is committed in `splits/v0.2/` (document ids per split, gzipped, and the dropped
duplicates; no text), so it can be checked without the data. Do not rebuild v0.2 in place; a new
build is a new version. v0.1 is superseded.

## Building a version on top of another (v0.3)

A later version keeps an earlier one's splits, so benchmarks built from the earlier version stay
valid on training data drawn from the later one. `configs/sources.v0.3.yaml` sets
`build.base_version: v0.2`:

* Every v0.2 document is carried into v0.3 **unchanged and in its v0.2 split** (with
  `base: {version, split, component}` recording its v0.2 component). It is never re-filtered or
  dropped as a duplicate: a new document duplicating it is dropped instead. A new document with
  the id of a v0.2 document, or of a duplicate v0.2 dropped, is skipped.
* **v0.2 components stay whole.** Each v0.2 document carries its v0.2 component as a node, so
  its members stay in one component even where an edge that formed it is no longer seen. Each
  document v0.2 dropped as a duplicate (`splits/v0.2/dropped_duplicates.tsv`) joins its kept
  copy with its own group and Kramerius uuids, read from the frozen v0.2 inputs; the build fails
  if one is missing. So a new page of a dropped duplicate's work joins the kept copy's component.
* A new document joined to a v0.2 component (group, Kramerius uuid, exact or near duplicate,
  partial overlap) **inherits that component's split**. Components with no v0.2 document are
  split by hash as before.
* New documents are added one at a time (in source-priority and id order). A new document whose
  own group, Kramerius uuid or links would join components of two different v0.2 splits is left
  out, with its links; the other new documents of its work stay
  (`base.new_documents_removed_for_split_conflicts` in `build.json`). Two v0.2 documents of
  different splits in one component fail the build.
* **Fail-closed checks** after the split (`build.json` `base.checks`): every v0.2 document is
  present in its v0.2 split, no component spans two splits, and for each benchmark in
  `build.benchmarks` (bench-0.1, bench-0.2) every benchmark document is present and no new
  document sharing a component with a benchmark document or an excluded v0.2 component is in
  train. Counts of new documents joined to benchmark components are reported per split.
* **Benchmark exclusions carried over:** the build writes `exclusions/<bench>.json` next to the
  data. It keeps the benchmark's documents, splits and sources, lists this version's components
  that contain an excluded document or a document of an excluded v0.2 component, and records
  the original file's SHA-256 (`projected_from`) and this build's `build.json` SHA-256.
  `czech_gen` loads it like the original (`exclusions: <dataset>/exclusions/bench-0.2.json`) and
  fails closed if the original changed or the carried copy excludes less. Before a generation
  pool is built from it, `czech_gen.pool` checks it against the dataset: every benchmark
  document (test and `non_test_documents`) is present, and every component holding one, or
  holding a document of an excluded v0.2 component, is listed. The v0.2 exclusions are refused
  for v0.3 (dataset version and build hash). A document carried
  from v0.2 is also excluded by its v0.2 component (`base.component`). The frozen files in
  `benchmark/` are not modified. Committed copies are in `splits/v0.3/`.
* **Frozen versions are not rebuilt:** `build.frozen_versions` (v0.1, v0.2) and the base
  version are refused as build targets.
* **Prepared sources are versioned:** with `sources_dir: v0.3` in the config, `prepare` writes
  `sources/v0.3/<source>.jsonl.gz` and leaves the v0.2 inputs in `sources/` as they were; the
  build reads `sources/v0.3/` first and falls back to `sources/` for a source not prepared again
  (UD, WMT, BUT-LCC without the token). `build.json` records the file of each source.

## Purpose and target volume

The dataset is **source material** for task generation and for the benchmark, not pre-training
data. What matters is diversity of periods, genres and text conditions (OCR noise, historical
orthography, spoken style), not raw size.

**Target: about 60–100k documents and 150–300M characters (about 25–50M words), at least 40 % of
the text from before 1990, and every period × genre cell that the sources offer.** Why:

* Tasks work on passages of roughly 100–1,500 words, so this gives several hundred thousand
  distinct passages: enough for a training set of about a million examples with only a few
  examples per passage.
* The test split (3 %, about 2k documents) gives the benchmark held-out documents in every
  period and genre; validation (2 %) supports pilot analysis.
* Everything (MinHash dedup, stats, rebuilds) runs in minutes on one machine.
* Historical sources are sampled densely; contemporary ones are abundant and easy to extend.

Per-source budgets (`configs/sources.yaml`) and what they gave in v0.2:

| source | budget | v0.2 docs | v0.2 chars |
|---|---|---:|---:|
| semANT | the stratified 9,864-document sample `sample.cz.2`; one excerpt of 12 contiguous OCR chunks (about 10k characters) per document | 9,443 | 92.5M |
| psp.cz | 8 sessions per term (16 before 1945) × 4 pages; replayed from the page cache (terms up to 1993–96) | 1,280 | 20.3M |
| Wikisource | all works, ≤ 20 pages each; 15 % of Ottův slovník entries | 11,549 | 105.6M |
| Wikipedia | 4 % of articles with 1.5k–60k chars | 9,919 | 43.9M |
| UD treebanks | all documents | 8,761 | 22.8M |
| WMT | all (2019, 2020; cs–en, cs–de) | 355 | 0.7M |
| BUT-LCC | per-part quotas: 3k each of CulturaX, HPLT, TenTen, news media and discussions; 1.5k each of two BUT crawls and undated historical OCR | 19,498 | 72.9M |

Raise a sampling rate or quota in the config and rebuild (as a new version) if a period or genre
cell is too thin for the task catalogue.

## Building the dataset

```
scripts/download_public.sh                       # Wikipedia, Wikisource, UD, WMT (~1.1 GB raw)
uv run czech-corpus prepare wikipedia wikisource ud wmt
uv run czech-corpus prepare psp --set cache_only=false   # polite crawl, ~1-3 h, cached in raw/psp/http_cache
uv run czech-corpus prepare semant                # the internal sample in raw/semant
HF_TOKEN=... uv run czech-corpus prepare butlcc  # gated on Hugging Face, streamed selectively
uv run czech-corpus build --version vX.Y
uv run czech-corpus stats $CZECH_CORPUS_DATA/dataset/vX.Y   # recompute statistics only
```

* All data paths are under `$CZECH_CORPUS_DATA` (default: `data/` in the repository, a directory
  or a symlink to large storage; never committed). Relative input paths in
  `configs/sources.yaml` (semANT `input_dir`) are relative to it too.
* `prepare` runs one adapter (`czech_corpus/sources/<source>.py`) and writes
  `sources/<source>.jsonl.gz` plus `<source>.manifest.json` (config, document count, git commit,
  time). `--set key=value` overrides one key of the source's config section.
* psp.cz: `cache_only: true` (the setting used for v0.1 and v0.2) only replays the page cache in
  `raw/psp/http_cache`. On a fresh machine, set `cache_only=false` to crawl.
* semANT reads only the documents of a pre-drawn sample (`raw/semant/sample.cz.2`; selection in
  [sources.md](sources.md#semant-sample-samplecz2)). The sample is internal and not downloadable.
* No large corpus is downloaded in full. BUT-LCC is streamed from the start of selected shards and
  psp.cz is sampled per term and session.
* All sampling is **deterministic**: decisions use `stable_unit(seed, source, id)`
  (`czech_corpus/utils.py`), a hash, so the same raw inputs and config give the same documents.
  Changing a rate only adds or removes documents near the threshold.

### Adding a source

Write a module with `NAME` and `iter_documents(cfg) -> Iterator[Document]` (`czech_corpus/schema.py`),
register it in `ADAPTERS` in `czech_corpus/sources/__init__.py`, add its config section to
`configs/sources.yaml`, then `prepare` it and build a new version. Adapters must be deterministic
given the config. Split assignment is recomputed on every build; there is no mechanism yet that
keeps a frozen split when the dataset is extended (it would have to keep the frozen documents and
their text hashes, carry split constraints through duplicates and reject conflicting
assignments).

## Build steps

`czech-corpus build` (`czech_corpus/build.py`, parameters in the `build` section of
`configs/sources.yaml` and `DEFAULTS` in the module):

1. **Quality filter:** at least 300 characters, a letter ratio of at least 0.6, and Czech by a
   function-word heuristic. Slovak is rejected. Another language is rejected only when the Czech
   signal is also weak, so Czech articles that list foreign titles are kept. Counts per source and
   reason go to `build.json`.
2. **Relationships first:** group membership (`group_id`: same work, session, library document,
   article), shared Kramerius uuids (a semANT document or its parent volume, the scans a
   Wikisource page cites, the uuid in a BUT-LCC historical record id) and duplicate links are
   recorded for *all* documents before anything is dropped. A removed duplicate therefore still
   joins the groups it belonged to.
3. **Exact duplicates** (normalized text) are dropped. The surviving copy follows the source
   priority `ud, wikisource, psp, semant, wikipedia, butlcc, wmt`.
4. **Near duplicates:** MinHash LSH over word 5-gram shingles (signature from the first 30k
   characters) proposes candidates across all sources; each is verified by exact shingle Jaccard
   (≥ 0.8) on the full texts. Verified duplicates with the same text origin are dropped. Those
   with a different origin (OCR vs. transcription) are kept, linked (`dedup.near_duplicates`) and
   placed in the same split.
5. **Partial overlap:** a document is linked to every longer document that contains at least
   10 % of its word 5-grams (a 1-in-8 hash sample, at least 8 sampled hits; 5-grams found in more
   than 5 documents are ignored as boilerplate). This catches e.g. a semANT OCR excerpt of a book
   that Wikisource transcribes chapter by chapter. Nothing is dropped; the link goes to
   `dedup.overlaps` and joins both documents into one component. v0.2 has 700 such links, 138 of
   them between semANT and Wikisource or BUT-LCC.
6. **Splits:** a seeded hash of each component's key assigns **test 3 %**, **validation 2 %** and
   **train 95 %**. A work, a session or two versions of the same text never straddle splits.
7. **Statistics:** `stats.json` and `stats.md` (`czech_corpus/stats.py`): documents, words and
   characters by split, source, period, genre, text origin and redistribution class, a period ×
   genre matrix and length percentiles.

Output:

```
$CZECH_CORPUS_DATA/dataset/<version>/
  train.jsonl.gz  validation.jsonl.gz  test.jsonl.gz
  splits/{train,validation,test}.ids.txt  splits/dropped_duplicates.tsv
  build.json      # build config, git commit, source manifests, filtering counts
  stats.json  stats.md
```

## Using the splits

* `train`: training-data generation.
* `validation`: pilot analysis.
* `test`: the **benchmark reserve**. Its documents, and anything in the same component, are never
  used for training data. The documents and components a benchmark uses, plus source-level
  exclusions (WMT in every split), are committed in `benchmark/<version>/exclusions.json`, which
  generation enforces ([benchmark.md](benchmark.md)).

Caveats:

* Public sources (Wikipedia, Wikisource, WMT, UD) may be in the teachers' and students'
  pre-training data. Splits prevent leakage between our training and benchmark data, not
  memorization from pre-training. Report benchmark results per source, and give most weight to
  the OCR'd semANT and psp.cz material.
* UD keeps its own train, dev and test labels in `meta.ud_split`. Our split ignores them, because
  documents are the unit here.

## Known limitations (v0.2)

* Source manifests do not record immutable input revisions or checksums
  (`download_public.sh` writes the UD commits and the Wikisource download date next to the raw
  files).
* Wikisource ignores the translation licence in the licence record and treats every CC licence
  as `allowed`, including NC variants.
* Statistics do not separate online discussions from transcribed speech (both are `spoken`;
  `meta.subgenre` tells them apart).
* semANT books have no genre in the catalogue, so all 2.7k book excerpts are `nonfiction`,
  including novels and poetry ([sources.md](sources.md)). Per-genre slices of the historical
  material need a better genre signal.
