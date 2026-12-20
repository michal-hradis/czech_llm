# Document format (schema 1.0)

All sources are converted into one document-level JSONL format (gzip). Released splits live in
`data/dataset/<version>/{train,validation,test}.jsonl.gz`. The code definition is
`czech_corpus/schema.py`.

| field | type | description |
|---|---|---|
| `id` | str | globally unique, stable: `<source>:<source_id>` |
| `schema_version` | str | `1.0` |
| `source` | str | adapter name: `semant`, `psp`, `wikisource`, `wikipedia`, `ud`, `wmt`, `butlcc` |
| `source_id` | str | stable id within the source (page title, uuid + chunk offset, URL path ...) |
| `title` | str? | document or work title |
| `text` | str | **original text**: historical orthography, OCR errors, line breaks and hyphenation are kept as found. Paragraphs are separated by a blank line where the source marks them. |
| `variants` | {str: str} | alternative versions of the same text, e.g. `ocr_corrected`, `normalized`, `modernized`, or a translation keyed by language (`en`, `de`). Never mixed into `text`. |
| `genre` | enum | `news`, `periodical`, `fiction`, `nonfiction`, `scientific`, `administrative`, `spoken`, `encyclopedic`, `web`, `other` |
| `text_origin` | enum | `ocr` (uncorrected), `ocr_corrected`, `transcription` (manual), `born_digital` |
| `year` | int? | year that best describes the language of `text` (publication, edition or session year). How it was obtained is in `meta.year_semantics` when not exact. |
| `date` | str? | ISO date or partial date when known |
| `period` | enum | derived from `year`: `pre1800`, `1800-1849`, `1850-1899`, `1900-1944`, `1945-1989`, `1990-2009`, `2010+`, `unknown` |
| `language` | str | `cs`. Foreign-language paragraphs are removed (psp.cz) or the document is filtered at build time. |
| `url` | str? | public URL of the original where one exists |
| `group_id` | str | documents sharing a group (same work, parliamentary session, library document, Wikipedia article) always land in the same split |
| `collection` | str? | sub-collection: periodical title, work, parliamentary term, treebank part |
| `license` | object | `{id, redistribution, url, notes}`. `redistribution` ∈ `allowed`, `noncommercial`, `restricted`, `unknown`. |
| `provenance` | object | dataset or file it came from, sampling rule, page and chunk ranges, Kramerius uuid ... |
| `meta` | object | source-specific extras (author, publisher, UD sentence ids, Czech fraction, original language ...) |
| `n_chars`, `n_words`, `text_sha1` | | computed |

Fields added by the build (`czech_corpus/build.py`):

| field | description |
|---|---|
| `split` | `train`, `validation` or `test` (test = benchmark reserve, see dataset.md) |
| `component` | key of the split component (group, shared Kramerius uuids, duplicate and partial-overlap links) |
| `dedup.near_duplicates` | ids of near-duplicates of a different text origin that were kept (e.g. OCR vs. transcription of the same text) |
| `dedup.overlaps` | ids of documents in other groups that share much of this text (one contains at least 10 % of the shorter one's word 5-grams, e.g. a semANT OCR excerpt and the Wikisource chapters it covers); always in the same split |

Example (shortened):

```json
{"id": "psp:1883skc/4/stenprot/009schuz/s009003", "source": "psp",
 "title": "Stenoprotokol 1883skc/4 – Úterý 21. prosince 1886",
 "text": "Školská komise dospěla k tomu náhledu, že ve věci této jest zapotřebí ...",
 "genre": "administrative", "text_origin": "ocr", "year": 1886, "date": "1886-12-21",
 "period": "1850-1899", "group_id": "psp:1883skc/4/stenprot/009schuz/", "collection": "1883skc",
 "license": {"id": "Official work (§3 zák. 121/2000 Sb.)", "redistribution": "allowed", "...": "..."},
 "meta": {"czech_fraction": 0.63}, "split": "train"}
```
