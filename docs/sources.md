# Source inventory and assessment

What each source of the Czech source-text dataset contributes (periods, genres, text condition),
how it is accessed, and its terms of use; also the sources that were assessed and not used. Read
it before adding a source or publishing anything derived from the texts. How the dataset is
built from these sources is in [dataset.md](dataset.md); the document format in
[format.md](format.md); the v0.2 numbers in [stats.md](stats.md) (v0.3: `$CZECH_CORPUS_DATA/dataset/v0.3/stats.md`).

**Access does not imply redistribution rights.** Every document carries a `license` record with a
`redistribution` value (`allowed`, `noncommercial`, `restricted`, `unknown`). Filter on it before
publishing source text or generated data that quotes it.

## Sources in use

| Source | v0.2 docs (v0.3) | Periods | Genres | Text origin | Access | Terms / redistribution |
|---|---|---|---|---|---|---|
| **semANT** (Kramerius digital libraries: periodicals, books, a few maps and prints) | 9,443 excerpts (37,871) | 1500s–2020s; 197 docs before 1800, 1,357 1800–49, 2,752 1850–99, 2,761 1900–44, 1,333 1945–89, 965 after 1989, 78 undated | periodical, news (by periodical title), nonfiction (all books, see below), other | uncorrected OCR (real OCR errors, historical orthography, line breaks, hyphenation) | stratified document samples `sample.cz.2` and (v0.3) `sample.cz.3` drawn from the semANT collection (see below); v0.2: one excerpt of 12 contiguous chunks (~10k chars) per document; v0.3: up to 8 non-overlapping excerpts per document within caps | All documents are public in at least one Kramerius library. Marked `unknown` before 1900 (likely public domain) and `restricted` from 1900 or undated (a crude cut-off, see below). Internal research use. |
| **psp.cz** – parliamentary stenographic records (Bohemian Diet 1861–1913, Czechoslovak and Czech parliaments 1918–today) | 1,280 (6,545) | v0.2: 1861–1995; v0.3: all 46 Czech and Czechoslovak terms 1848–2025 | administrative (debates, i.e. formal spoken language) | OCR before 1993, born-digital after | polite crawl (1 request/s) of a sample: 8 sessions per term (16 before 1945), 4 pages per session; stops early on scan-only terms; Slovak legislatures skipped. The v0.2 crawl was stopped after the term 1993–96 and v0.1/v0.2 replay the page cache (`cache_only: true`). v0.3 crawled all terms (2 h 10 min, ~7.8k new pages, plus two top-up runs; a cache-only replay reproduces it): 24 sessions per term (40 before 1945), 8 pages per session. | Official works, not protected by copyright (§3 zák. 121/2000 Sb.): `allowed` |
| **Czech Wikisource** | 11,549 (17,432) | 1500s–1940s, mostly 1850–1945; some modern translations | fiction, nonfiction, encyclopedic (Ottův slovník naučný 1888–1909), laws, Havlíček's journalism | manual transcription of historical editions (orthography of the edition, no OCR errors) | full dump (90 MB); at most 20 pages per work (v0.3: 60); Ottův slovník entries sampled at 15 % (v0.3: 40 %) | Mostly public domain; `allowed`. Pages with an unusual licence are `unknown`. |
| **Czech Wikipedia** (snapshot 2023-11-01) | 9,919 (29,938) | 2023 (contemporary) | encyclopedic | born-digital | HF `wikimedia/wikipedia` parquet; 4 % hash sample (v0.3: 12 %, a superset) of articles with 1.5k–60k characters | CC BY-SA 4.0: `allowed` with attribution and share-alike |
| **UD Czech treebanks** (PDT-C, CAC, CLTT, FicTree, PUD) | 8,761 | 1970s–80s (CAC), 1990s (PDT news), 2000s+ | news, business weekly, popular science, administrative/legal, fiction, **spoken dialogues (PDTSC)**, translated WSJ | born-digital / transcribed; **manual morphological and syntactic annotation** | git clone; all documents; the CoNLL-U annotation is referenced from `meta.ud` | PDT-C and FicTree: CC BY-NC-SA 4.0 (`noncommercial`); CAC, CLTT, PUD: CC BY-SA 4.0 (`allowed`) |
| **WMT19/20 news test sets** | 355 | 2018–2020 (WMT19 en–cs and cs–de share their Czech side and are merged: Czech + English + German) | news (**document-level parallel** cs–en, cs–de; Czech original or translation is marked) | born-digital | 9 MB tarballs | Released for research and evaluation; the articles themselves are copyrighted: `unknown`. Public benchmarks, so teachers may have seen them; benchmark-only (never used for training). |
| **BUT-LCC** (HF `BUT-FIT/BUT-LCC`, ~150 GB gz, 177M records) | 19,498 (47,991) | mostly 2015–2023 | web (CulturaX, HPLT, csTenTen17, BUT crawls), **news** (`cs_media`), **online discussions** (`idnes_comments` → `spoken`), undated historical OCR | born-digital; `historical` is OCR | **selective**: shards streamed from the start, reading stops once the per-part quotas are filled (at most 1.5M of the 177M records, `max_records_scanned`; v0.3: shards train_0–3, at most 6M records, doubled quotas, 12k `cs_media`, 6k `idnes_comments`); boilerplate filter (prose fraction ≥ 0.75); `ugly` records dropped | Packaging CC0; texts belong to their authors and sub-corpus licences apply (CulturaX, HPLT, NLP Centre licence for TenTen): `restricted` (the Wikipedia part would be `allowed` but is not sampled) |

## Assessed but not used

| Source | What it would add | Why not now |
|---|---|---|
| Czech Digital Library / Kramerius (NDK, MZK, NKP) directly | the same material as semANT, plus metadata | semANT already holds a processed export; re-harvesting would duplicate work. The Kramerius API is the expansion path if more historical text is needed. |
| ParlaMint-CZ (CLARIN, CC BY 4.0) | 2013–2023 parliamentary speeches with speaker metadata and linguistic annotation | psp.cz covers the same proceedings for all periods. Add it if speaker-level metadata is needed. |
| ČNK corpora (SYN, DIAKORP for older Czech, ORAL/ORTOFON for spoken Czech) | large balanced corpora, real spoken Czech, Old Czech | Available only through query interfaces under a licence; no bulk export of documents. |
| Old Czech text bank / Vokabulář webový (ÚJČ AV ČR) | Old and Middle Czech (before 1800) | Online access only; terms of reuse not checked. Our pre-1800 coverage (Wikisource, semANT) is thin, so this is worth a follow-up. |
| CzEng 2.0 | very large cs–en parallel corpus | Registration and non-commercial licence; mostly sentence-level and shuffled. WMT plus PUD cover document-level parallel needs for now. |
| OpenSubtitles (OPUS) | conversational Czech | Unclear rights; noisy; sentence-level. PDTSC and parliament debates give cleaner spoken data. |
| HPLT, FineWeb-2, CulturaX (Czech parts) directly | contemporary web | Already contained in BUT-LCC (deduplicated and filtered). |
| Czech court decisions and the Collection of Laws (e-Sbírka) | contemporary legal and administrative text | Official works (free), but need a dedicated crawler. UD-CLTT, Wikisource laws and psp.cz cover the genre for now. |
| Městská knihovna v Praze e-books, Project Gutenberg (cs) | public-domain literature in edited form | Largely overlaps Wikisource. |
| iDNES discussions (an earlier local scraping project) | online discussions | No data left locally; copyrighted. |

## Coverage gaps and notes

* **Parliament after 1995:** not crawled. Set `psp.cache_only: false` to extend (about 30–40
  minutes for the remaining terms), or use ParlaMint-CZ.
* **Before 1800:** about 200 semANT excerpts (mostly books; every public, mostly-Czech pre-1800
  item in the collection was sampled) and about 100 Wikisource pages. Consider ÚJČ resources if
  older Czech tasks are needed.
* **Conversational:** PDTSC dialogues, parliamentary debates (formal spoken language), and
  informal online discussions (BUT-LCC `idnes_comments`).
* **Scientific, contemporary:** PDT Vesmír, CAC scientific and BUT-LCC theses.
  **Scientific, historical:** semANT (scholarly journals, labelled `periodical`) and Ottův slovník.
* **Licence heuristic for semANT:** a work is public domain 70 years after its author's death, so
  the publication year is only a proxy. `public_domain_before_year` (default 1900) marks older
  documents `unknown` (likely public domain, not verified) and newer or undated ones `restricted`.
  Every sampled document is public in at least one Kramerius library
  (`provenance.public_libraries`), which libraries grant to works they consider free, or under a
  publisher agreement for some recent periodicals.
* **OCR vs. transcription:** Wikisource texts were often transcribed from Kramerius scans that
  semANT also contains. Cross-origin near-duplicates are kept, linked (`dedup.near_duplicates`) and
  forced into the same split. They are natural OCR-correction pairs. Detection uses word 5-gram
  MinHash, so heavily corrupted OCR can fall below the 0.8 threshold and go undetected. A semANT
  excerpt is also much shorter than the Wikisource work it comes from, so whole-document
  similarity misses it; the build links such partial overlaps (`dedup.overlaps`, at least 10 % of
  the shorter text's word 5-grams). In v0.2, 125 semANT–Wikisource and 13 semANT–BUT-LCC links
  were found, mostly later reprints of classics (*Babička*, *Kytice*, *R.U.R.*, *Psohlavci*).
  Kramerius uuids recorded on both sides (`meta.kramerius_uuids`, `provenance.kramerius_uuid`,
  the BUT-LCC historical record id) also link documents; none of them coincide in v0.2.

## semANT samples (`sample.cz.2`, `sample.cz.3`)

The sample was drawn from the semANT collection of OCR'd Kramerius documents (486k documents
with per-chunk language tags), by a separate sampler whose description is kept with the data in
`$CZECH_CORPUS_DATA/raw/semant/sample.cz.README.md`. In short:

* **Eligible:** public in at least one library, and more than 50 % of the document's characters
  in chunks tagged Czech (the catalogue language is often missing or wrong).
* **Quotas:** about 30 % books (3,000), 150 "other" items (maps, prints, sheet music; only 14
  exist) and 6,850 periodical issues, each spread evenly over the periods <1800, 1800–49,
  1850–79, 1880–99, 1900–18, 1919–45, 1946–89, 1990+ and unknown. A period that runs out of
  documents passes its share to the others; pre-1800 periodicals and post-1945 books are
  exhausted.
* **Many periodical titles:** issues are drawn round-robin over 1,163 title groups (the largest
  has 1.3 % of the periodical issues). Without this, a few large German-language papers and a
  single Czech daily dominated the collection.

The adapter (`czech_corpus/sources/semant.py`) keeps every document of the sample and takes one
excerpt of 12 contiguous chunks from each. The start is drawn (seeded) among windows that are at
least 90 % Czech. 375 documents shorter than 1,000 characters (title pages, near-empty scans)
are skipped, and the build's quality filter removes 46 more, mostly tables.

* **Genre:** the catalogue records carry no genre. Periodical issues are `news` when the title
  looks like a newspaper (*noviny*, *listy*, *deník*, *zprávy*, …) and `periodical` otherwise.
  All books are `nonfiction`, although many are novels, poetry or drama (`meta.genre_source`
  marks this).
* **Year:** the first valid year of the catalogue `start_date`, then `date_issued`
  (`meta.year_semantics`). Some old books are misdated in the catalogue.
* **Grouping:** volumes of one multi-volume book share a `group_id`. Issues of one periodical
  volume share a parent Kramerius uuid and so land in the same split.

### v0.3: `sample.cz.3` and several excerpts per document

`sample.cz.3` is a second stratified sample by the same sampler (seed 43; 9,862 documents,
~1.9G chars, disjoint from `sample.cz.2`; README in `raw/semant/sample.cz.README.md`). It has
books 1850–1945 only (the other book strata were used up by `sample.cz.2`) and periodicals spread
evenly 1850–1990+ over 827 title groups.

The v0.3 adapter (`configs/sources.v0.3.yaml`, `semant:`) takes several excerpts per document:

* Excerpt 0 of every document is the v0.2 excerpt (same seeded window), so the v0.2 semANT
  documents keep their ids and texts exactly. Further excerpts are complete windows of 12 chunks
  on the grid aligned to it (non-overlapping), at least 90 % Czech, in seeded order.
* Allocation goes round by round (one more excerpt per document per round), documents in seeded
  order, `sample.cz.2` first, within the caps: 8 excerpts per document, 60 per title group (a
  periodical title or a book, counted across both samples), 45M chars per period × genre cell
  and 420M chars in total. The first excerpts of `sample.cz.2` are always taken (v0.2 has them);
  where they alone exceed a cap (eight periodical titles, up to 90 excerpts), the prepare
  manifest lists them (`adapter_stats`).
* All excerpts of a document share its `group_id`, so they share a split. `meta.excerpt_index`
  and `meta.sample` record which excerpt and sample a document is.
* Result: 37,871 excerpts and 379M chars after the build (v0.2: 9,443, 92.5M). Five cells hit
  the 45M cap (periodicals 1850–1989, nonfiction 1850–1944). New excerpts: median letter ratio
  0.79 (p10 0.73), window Czech share ≥ 0.9 by construction. The largest periodical title holds
  0.10 % of all v0.3 characters, a single document at most 0.011 %.
