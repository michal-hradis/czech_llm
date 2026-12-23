# Document, OCR-layout and exact text-processing tasks with known targets (#28)

Deterministic training tasks added under the #33 roadmap. They extend the generators of #22
([generation_deterministic.md](generation_deterministic.md)) with the same foundation:
- the sampler, the exclusions and the source pool (#21);
- the canonical record schema `gen-0.1`;
- corruptions recorded as transforms that validation recomputes;
- targets that validation recomputes from the sources (`rechecked`).

They are training-only tasks: the benchmark (bench-0.2) is frozen and unchanged. The records are
presented to students through the #24 presentation layer (`tasks/presentation/`), with the
catalogue's instructions as seed cores; instruction pools for these tasks are a later step.

This page grows with each #28 PR. Implemented so far:

| PR part | Tasks |
|---|---|
| Page furniture, duplicates, discontinuities | `corr.artifact_cleanup`, `corr.duplicate_remove` (new), `seg.discontinuity` (new) |
| OCR hypotheses | `corr.ocr_select` (new), `corr.ocr_consolidate` (new) |
| Document structure | `seg.structure_restore` |
| Text versions | `ext.text_diff` (new) |
| Selective edits | `rw.selective_edit` (new) |
| Edit commands (#55) | `rw.selective_edit`: literal, positional and compound commands |
| Inline edit markup (#56) | `rw.apply_inline_edits` (new); the `inline_edit_markup` representation of `rw.selective_edit` |

## Page furniture, duplicated text and discontinuities

Code: `czech_gen/layout.py` (pure layout functions, used as recorded transforms) and
`czech_gen/det/documents.py` (samplers and generators). Run config:
`configs/generation/det_documents.yaml`.

```bash
uv run czech-gen sample   --config configs/generation/det_documents.yaml --out data/generation/det-28
uv run czech-gen generate --config configs/generation/det_documents.yaml --out data/generation/det-28
uv run czech-gen validate --config configs/generation/det_documents.yaml --out data/generation/det-28
```

**Source passages.** Every input starts from a clean passage: contemporary edited text or a
historical transcription (`clean_kind`, the #22 rule). Real OCR is never a source, because its
own page furniture and discontinuities are not annotated, so a target derived from it would
be wrong.

**The printed column.** The passage is laid out as a printed column:
- 40–72 characters a line;
- Czech line-end hyphenation (`czech_bench.corrupt.reflow`);
- a blank line between paragraphs.

The defects below are added to this column. Each is a recorded transform:
- `page_furniture {width, breaks, markers}`;
- `line_defects {width, ops}`;
- `replace_spans` for repeated sentences and paragraphs.

Validation recomputes the input from the source span. The generator recomputes the target from the
same recorded parameters and compares it with the stored one.

| Task | Sampler → generator | Input | Canonical target | Configurations |
|---|---|---|---|---|
| `corr.artifact_cleanup` | `page_furniture` → `artifact_removal` | The column split into pages of 8–16 lines, starting mid-page, with page furniture at the breaks. | text_edit: the column without the furniture. Every edit is a deletion: a whole inserted line with its line break, or a marker glued to a word. Each edit is typed: running_head, page_number, page_header, catchword or footnote_marker. | artifact_types all / one type; return clean_text / removed_lines; a share without furniture |
| `corr.duplicate_remove` (new) | `duplicate_units` → `duplicate_removal` | The passage with 0–2 units repeated right after themselves. | text_edit: the source text. Each repeated unit (a block of 1–2 lines, a sentence, a paragraph) is one deletion edit of type duplicate. | unit line (column lines) / sentence / paragraph; n_duplicates 0–2 |
| `seg.discontinuity` (new) | `line_defects` → `defect_spans` | The column with 0–2 defects inside paragraphs, at least two lines apart. | spans, whole lines labelled `opakování` (the copy), `výpadek` (the line before which text is missing) or `přehození` (both swapped lines). The label set holds only the requested defect types, so a single type renders without labels. | defect_types all / duplicate / gap / swap; n_defects 0–2 |

**Furniture of `corr.artifact_cleanup`.** Each document gets one consistent page template, as a
book would have:
- **Page numbers:** one style, chosen from `24`, `— 24 —`, `- 24 -`, `[24]` and `24.`. They sit at
  the top of the page, at the bottom, or on one line with the running head ("24 KRONIKA OBCE",
  "KRONIKA OBCE 25").
- **Running heads:** they alternate between verso and recto pages. They come only from the author
  and the work title of a Wikisource transcription, or from a Wikipedia article title. Crawl
  collection names and file ids are never used.
- **Catchwords:** the first word of the next page, printed at the foot of the page. They are
  added for historical texts only, unless catchwords are requested.
- **Footnote markers:** `*)`, `1)`, `¹` and similar, glued to a word.

A word hyphenated across a page break stays hyphenated in the target, because the task removes the
furniture and changes nothing else.

**Defects of `seg.discontinuity`.** Every defect lies inside a paragraph, so the text visibly
breaks off:
- **Repeated lines:** 1–2 lines repeated right after themselves.
- **A gap:** 1–2 lines left out.
- **A swap:** two neighbouring, different lines exchanged.

Gaps and swaps are a conservative synthetic subset. Each one breaks a word hyphenated across a line
end: the line before a gap, or the last left-out line, ends with a hyphen, and a swap touches a
hyphenated line end. The defect is then visible without the original text. A left-out line or a
swap of whole sentences can leave coherent text, so such defects are not generated; repeated lines
need no cue. The pure transform `line_defects` also refuses a plan in which another defect starts
on the line that a gap marks.

The task asks for the location only. It never asks the student to reconstruct the missing text.

**New rendering `text_edit.removed_list`.** This rendering lists one removed part per line, in its
exact wording, or "Žádné". It serves `return: removed_lines` and the instruction "Vypiš řádky, které
jsou živým záhlavím…". It expresses deletions only. The format check requires every line to occur
in the input.

**Presentation (#24).**
- **`corr.artifact_cleanup`:** the core pool is partitioned by `return`. The text outputs
  (corrected_text, unchanged_marker) go with clean_text. The removal outputs (removed_list,
  edit_json) go with removed_lines. flagged_spans is excluded, because its clauses speak of errors
  and would mark an artifact line together with its line break.
- **`corr.duplicate_remove`:** partitioned by `unit`.
- **`seg.discontinuity`:** partitioned by `defect_types`.

The `when` conditions in `tasks/presentation/seeds.yaml` tie each seed instruction to compatible
records. For example, "Vypiš řádky, které jsou živým záhlavím nebo číslem stránky" is used only for
removed_lines records of running heads or page numbers.

### Checks

On top of the common record checks:
- **text_edit:**
  - applying the edits gives the target;
  - edits are sorted, do not overlap and are deletions only;
  - edit types come from the task's inventory.
- **artifact_cleanup:**
  - the target is exactly the column of the source;
  - only the requested artifact types occur.
- **duplicate_remove:**
  - one deletion edit for each repeated unit (a repeated block of lines is one unit);
  - the removed text is kept once in the target;
  - repeated text is at most 40 % of the passage, so the length ratio of the corrected text stays
    within the format check.
- **discontinuity:**
  - every span is a whole, non-empty line of the input;
  - labels come from the record's label set;
  - n_defects equals the number of recorded defects;
  - only the requested defect types occur.

### Batch on v0.2 (2026-12-22)

The batch is `configs/generation/det_documents.yaml` (seed 28). It ran as production, with no
teacher, on v0.2 train with the bench-0.2 exclusions, and is stored in `data/generation/det-28`
(internal storage, not committed). Sampling, generation and validation took about 30 s. Every
record is accepted, and `czech-gen validate` finds no problems.

| Task | Records | Historical / contemporary | Sources | Content | No change / empty |
|---|---|---|---|---|---|
| corr.artifact_cleanup | 40 | 20 / 20 | 20 Wikisource, 9 UD, 7 Wikipedia, 4 BUT-LCC | 61 page numbers, 26 running heads, 10 page headers, 38 catchwords, 19 footnote markers; 9 removed_lines | 2 |
| corr.duplicate_remove | 30 | 15 / 15 | 15 Wikisource, 9 UD, 6 Wikipedia | 26 removed units: 14 line, 8 sentence and 8 paragraph records | 7 |
| seg.discontinuity | 40 | 20 / 20 | 20 Wikisource, 11 UD, 9 Wikipedia | 25 repeated, 11 gap, 20 swapped lines | 8 |

### Limitations

- **Clean source text only.** These inputs have no OCR noise, so the tasks teach the layout
  defects in isolation. Combining them with the OCR noise model is a possible extension.
- **Real OCR pages** with repeated running heads (the catalogue's teacher-confirmed route) are not
  used. Real furniture is more varied than the injected patterns: column headers, signature
  marks, ornaments and marginalia.
- **Only visibly broken gaps and swaps.** Gaps and swaps always break a hyphenated word, so the
  subtler real cases (a whole sentence left out, swapped lines that still read well) are not
  taught. A column without injected defects is clean edited text, but it is not guaranteed to read
  as flawless everywhere.
- **Clean inputs of corr.duplicate_remove are not always unambiguous.** Repetitions already in the
  source (refrains, a repeated phrase or line) stay in the target, though an adjacent genuine
  repetition can look accidental.
- **Exact repetitions only.** Duplicates are always exact and immediately follow the original.
  Near-duplicates with OCR differences and distant repetitions are not generated.
- **Lines only.** seg.discontinuity works on lines. Sentence- and paragraph-level discontinuity is
  covered by seg.reorder, seg.intruder and seg.insertion_point.

## OCR hypothesis selection and consolidation

Code: `czech_gen/det/hypotheses.py` and the `ocr_variant` transform (`czech_gen/layout.py`). Run
config: `configs/generation/det_ocr_hypotheses.yaml`.

```bash
uv run czech-gen sample   --config configs/generation/det_ocr_hypotheses.yaml --out data/generation/det-28-ocr
uv run czech-gen generate --config configs/generation/det_ocr_hypotheses.yaml --out data/generation/det-28-ocr
uv run czech-gen validate --config configs/generation/det_ocr_hypotheses.yaml --out data/generation/det-28-ocr
```

**The input.** A clean historical transcription is laid out as one printed column, which all
hypotheses share. The record shows 2–5 synthetic OCR hypotheses of it as items, in a random
order.

**Each hypothesis** is a recorded `ocr_variant` transform: explicit replacements in column
coordinates. The misreadings come from the #4 confusion model (`czech_bench.corrupt.ocr_noise`),
applied word by word:
- **Severity:** each hypothesis has its own, 2–20 % of the words.
- **Shared errors:** about one word in twelve may get the same misreading in several hypotheses
  (correlated engine errors).
- **Concentrated errors:** in a quarter of the hypotheses, one line is damaged, with 70 % of its
  words misread.
- **Line errors:** one hypothesis may drop a whole line (25 %) or repeat one (12 %).

| Task | Canonical target | Guarantee |
|---|---|---|
| `corr.ocr_select` (new) | item_selection: the hypothesis with the lowest character error rate against the correct column | The best has the lowest known CER. With `margin: clear` it beats every other hypothesis by at least 3 character edits and 1 % of the length; with `margin: small`, by any difference. Ties are not generated. The CER is hidden: the student estimates it from the apparent quality of the text. |
| `corr.ocr_consolidate` (new) | text: the correct column, with its line breaks | Every character position and line boundary of the correct column is kept by at least one hypothesis. This is checked on the recorded edits in source coordinates, so whitespace, punctuation and dropped lines count. A dropped or repeated line always differs from its neighbours, so its position is known. Which hypothesis is right at a given place is left to majority and context. A share of inputs (`redundant_share`, 10 %) holds an already correct or a repeated hypothesis. |

**Parameters and presentation.**
- `n_hypotheses` is configured, or drawn from the spec's `n_hypotheses` range (default 2–4).
- `misreadings`: `any` keeps the confusion model's output, real word forms included (realistic
  real-word confusions that need context). `nonwords` is an easy subset: no misreading is a word
  form of the pool lexicon. The batch draws `any` for 2/3 of selection and half of consolidation.
- `margin` (selection): `clear` or `small`, drawn 2 : 1.
- `input_kind` is `synthetic`. Real alternative OCR outputs of the same page are a later route,
  kept apart by this parameter.
- `length_words` counts all hypotheses together.
- The tasks are presented with labelled items (#24 display ids). The consolidation seeds ask to
  keep the line breaks.

### Batch on v0.2 (2026-12-22)

The batch is `configs/generation/det_ocr_hypotheses.yaml` (seed 28), stored in
`data/generation/det-28-ocr`. It took about 27 s. All 60 records are accepted, and validation
finds no problems.

| Task | Records | Hypotheses (2 / 3 / 4) | Notes |
|---|---|---|---|
| corr.ocr_select | 30 | 9 / 13 / 8 | margin clear 14 / small 16; misreadings any 20 / nonwords 10. Display position of the best: 10 / 9 / 10 / 1 (positions 1–4). The best is the longest hypothesis in 17 records and the shortest in 8. |
| corr.ocr_consolidate | 30 | 7 / 10 / 13 | misreadings any 13 / nonwords 17; 2 inputs with an already correct hypothesis, 1 with a repeated one |

### Limitations

- **One synthetic model.** All hypotheses come from one confusion model and share the column
  layout. Real engines differ more: segmentation, reading order, different confusions.
- **Length is a cue for selection.** A dropped line shortens a hypothesis, so the best is the
  longest hypothesis in 17 of 30 records (about 10 by chance). It is not removed.
- **Consolidation is not proven decidable.** The coverage check guarantees that the information
  is present, not that the student can tell which reading is right: with two hypotheses or a
  real-word misreading, the choice relies on language knowledge, and rare historical forms or
  names can be hard. The `nonwords` subset is easier, but a lexicon is no proof either.
- **No ties in selection.** Equally good hypotheses would need an instruction and rendering that
  accept any of them.
- **No uncertainty.** Words misread by every hypothesis are never generated, so marking
  uncertain positions is not taught.

## Document structure restoration

Code: `czech_gen/det/structure.py` and the `flatten_structure` transform
(`czech_gen/layout.py`). Run config: `configs/generation/det_structure.yaml`.

```bash
uv run czech-gen sample   --config configs/generation/det_structure.yaml --out data/generation/det-28-structure
uv run czech-gen generate --config configs/generation/det_structure.yaml --out data/generation/det-28-structure
uv run czech-gen validate --config configs/generation/det_structure.yaml --out data/generation/det-28-structure
```

**The task.** A passage of consecutive blocks is joined into one line, the way text copied from
a PDF or a web page loses its layout. The target restores the requested elements in Markdown:
- `## ` before a heading, on its own line;
- `- ` before a bullet item and `1. ` before a numbered item, each on its own line;
- a blank line between paragraphs, and between a list and the prose before or after it, so that
  no Markdown parser reads the prose as a continuation of the last item.

Headings get one normalized level (`## `), not the original hierarchy. Elements that are not
requested stay as they are in the flattened text. Both input and target are recomputed from the
source span and the block labels recorded in the transform. Validation also checks that the
content is unchanged: the target without its `## ` and `- ` markers and the input without its `•`
bullets must be equal up to whitespace, numbers and punctuation included.

The target is a plausible reconstruction of a known source layout, not the only possible
Markdown: two paragraphs run together can often be split in more than one reasonable place.

**Where the labels come from.** The v0.2 documents are cleaned text without markup, so the
structure is taken from elsewhere:

| `elements` | Source of the labels |
|---|---|
| `headings`, `lists`, `all` | Wikisource pages: the wikitext of the raw dump (`data/raw/wikisource`, 2026-12-20) marks headings (`== … ==`), bullet items (`*`) and numbered items (`#`). `structure_index` matches their visible text to whole lines of the v0.2 document. Only reliable mappings are used: a text maps only if as many lines as elements have it, in element order. Otherwise its lines are marked `unreliable`, as are lines that contain an unmatched element's text inside other text, and no passage includes an unreliable line. An element missing from the cleaned text is ignored. The map is cached under `data/generation/cache/` (about 25 s to build). It covers 1,097 train pages with headings and 496 with lists; 26 pages have unreliable lines. |
| `paragraphs` | Clean contemporary prose (Wikipedia): 2+ single-line paragraphs separated by blank lines, all ending like a sentence. This rule keeps Wikipedia's unmarked section titles out. |

**Parameter choice.** `elements` follows from the document; a configured choice only restricts
it:
- a Wikisource page offers the markup elements it has (one is drawn);
- other clean documents give `paragraphs`;
- the source `mixture` sets the share of each route.

**Sampling preferences.** These keep the elements plausible to find in the flattened input. They
are not a proof that the layout is unique.
- `max_heading_words` (spec option, an easy subset; the batch uses 15, no limit by default).
- A passage never ends on a heading.
- With `bullets_kept: false`, a restored list item must end with punctuation, and a restored
  item may not be numbered, because the number is not in the input. Items run together without
  punctuation, as in a table of contents, are ambiguous.

**No-change records.** About 6 % (`unchanged_share`) are one plain paragraph: nothing to restore.
They are taken from passages of the structured route, so their share does not grow with the
documents the route rejects.

### Batch on v0.2 (2026-12-22)

The batch is `configs/generation/det_structure.yaml` (seed 28), stored in
`data/generation/det-28-structure`. All 60 records are accepted, and validation finds no
problems (after the review fixes: reliable mappings only, list/prose separation, content
check with numbers and punctuation). 1,314 documents were tried; most are Wikisource pages without
matched markup.

| elements | bullets kept / dropped | Records |
|---|---|---|
| all | 18 / 2 | 20 |
| headings | 12 / 8 | 20 |
| lists | 5 / 0 | 5 |
| paragraphs | 10 / 5 | 15 |

- **Restored elements:** 38 headings, 41 bullet items, 5 numbered items and 201 paragraphs.
- **No-change records:** 5.
- **Input length:** median 78 words.
- **Longest heading:** 7 words (the 15-word preference did not bind in this batch).

### Limitations

- **Sources.** The markup route is Wikisource only. Not yet used:
  - psp.cz agenda lists and statutes (§, odst.);
  - BUT-LCC web lists (its documents have no blank-line paragraphs, so they give no passages);
  - Wikipedia section structure (its headings are plain lines in v0.2).
- **Few list records.** Many Wikisource lists are tables of contents: link items without final
  punctuation, or pages where the items run together. Most of these are filtered out, which
  leaves 5 `lists` records in 60.
- **Historical and encyclopedic material.** The headings are mostly Wikisource chapter titles,
  e.g. "I.", "Rosice". Modern document headings (reports, web pages) are not represented.
- **Partial mapping.** An element that the cleaning removed is ignored, so a page can have
  structure that the map does not know. Unknown structure inside a passage is taken for a
  paragraph or plain text.
- **Shared knowledge across elements.** With `elements=headings`, list items in the passage
  stay flattened (`• …`); the model must leave them alone.

## Exact text-version comparison

Code: `czech_gen/det/versions.py` and the `text_version` transform (`czech_gen/layout.py`). Run
config: `configs/generation/det_versions.yaml`.

```bash
uv run czech-gen sample   --config configs/generation/det_versions.yaml --out data/generation/det-28-versions
uv run czech-gen generate --config configs/generation/det_versions.yaml --out data/generation/det-28-versions
uv run czech-gen validate --config configs/generation/det_versions.yaml --out data/generation/det-28-versions
```

**The task.** `ext.text_diff` (new) asks for the exact differences between two versions of a
passage:
- `text` is the original, with whitespace normalized;
- `revised` is the original with `n_changes` (0–5) recorded changes of words or sentences
  (`unit`).

Both inputs are recorded transforms of the same source span. The changes are of four kinds:

| Change | Words (`unit: word`) | Sentences (`unit: sentence`) |
|---|---|---|
| deletion | 1–3 words without punctuation | a sentence |
| insertion | 1–2 words (lowercase on the filtered route) | a sentence |
| replacement | the letters of one word (its punctuation stays) | a sentence |
| move | 1–3 words without punctuation, unique in the passage, to a position at least 3 words away | a sentence, unique in the passage |

**Rules for the material and the positions.**
- Inserted and replacing material comes from the same document, outside the passage. Its
  document spans are recorded in the transform's recipe (`material_spans`), next to the main
  source span.
- Word material has two routes, drawn per record (`lexicon_share`, 0.5 in the batch). The
  filtered route is a clean, easy subset: a lowercase word form of the pool lexicon, at least 4
  letters long, and not a common English, German or French function word. The other route takes
  any word of letters from the document: names, short words, capitalized words. These are
  difficulty options, not validity rules; the exact diff is the validation.
- Changes never touch the same or adjacent units.
- Passages must be running prose: 2+ sentences of at most 40 words, ending like a sentence. This
  excludes Wikipedia link and category lists.

**The reference diff.** The answer is the construction, and it must also be what `difflib` finds.
- A plan is kept only if `difflib` finds exactly the constructed changes between the original
  units and the re-split revised text. A deletion and an insertion of the same units count as a
  move; each deletion pairs with at most one insertion, so a second equal insertion stays an
  insertion.
- Otherwise the plan is redrawn, up to 8 times; after that the document gives no instance.
- This is one conventional, valid edit script, not necessarily the only minimal one. Moving one
  block past its neighbour can also be described as moving the neighbour, and repeated text can
  admit other equally short scripts. A moved block is unique in the passage, so the moved units
  themselves are not ambiguous. Moves are listed by their text; the outputs do not ask where a
  block moved.

**Target and renderings.** The canonical target is a `text_edit` on the original: `text` is the
revised version, and the edits are typed `delete`, `insert`, `replace` or `move`. A move is a
deletion and an insertion, both typed `move`. Two new renderings list the changes in the order
of the original:
- `change_list`: one line per change, e.g. `nahrazeno: levém → pravém`, `odstraněno: asi`,
  `vloženo: …`, `přesunuto: …`;
- `change_json`: a list of `{"typ", "puvodni", "nove"}`.

Checks of both renderings are mechanical, per change type: a deletion or move needs the original
text (and no new text), an insertion the new text (and no original), a replacement both. The
original text must occur in the original version, the new text in the revised version, and a
moved text in both. The two
inputs are shown with their own labels: `original` and `revised` input kinds in
`layouts.yaml`, e.g. "Původní znění" and "Nové znění".

### Batch on v0.2 (2026-12-22)

The batch is `configs/generation/det_versions.yaml` (seed 28), stored in
`data/generation/det-28-versions`. All 60 records are accepted, and validation finds no
problems (after the review fixes: one-to-one move pairing, unique moved blocks, two material
routes, recorded material spans). 118 documents were tried.

| | |
|---|---|
| Unit: word / sentence | 42 / 18 |
| Changes: 0 / 1 / 2 / 3 / 4 / 5 | 2 / 18 / 16 / 10 / 5 / 9 |
| Change kinds: insertion / replacement / deletion / move | 50 / 38 / 28 / 29 |
| Word material: filtered / any word | 21 / 21 records |
| Period: historical / contemporary | 30 / 30 |
| Original length | median 78 words |

### Limitations

- **The sentence unit is under-represented** (18 of 60 records instead of 30). It needs passages
  of 120+ words with enough sentences.
- **Few no-change records.** There are 2 of 60, from a configured weight of 1 in 14. A
  production run should raise that weight.
- **Mechanical changes.** A revised sentence can be ungrammatical: an inserted word can break
  agreement, and on the unfiltered route a capitalized word can appear mid-sentence. The task is
  about exact differences, not plausible editing; factual changes between real versions belong to
  `sem.version_diff`.
- **Not generated:** character-level edits (typos), punctuation-only, numeric and case-only
  changes, whitespace changes, and several unit sizes in one record. These are a possible later
  extension.

## Selective edits of a named string

Code: `czech_gen/det/selective.py`. Run config: `configs/generation/det_versions.yaml` (the
same batch as `ext.text_diff`).

**The task.** In `rw.selective_edit` (new), the instruction quotes an exact string (`pattern`)
and an operation:

| `operation` | What happens to the selected occurrences |
|---|---|
| `replace` | replaced by the quoted `replacement` |
| `remove` | deleted |
| `redact` | replaced by `[…]` |
| `remove_sentence` | every sentence containing one is deleted |

- **Which occurrences:** `occurrence` selects `all`, the `first` or the `last`.
- **Everything else stays as it is.**
- **Matching** is exact and case-sensitive, on whole words, and every instruction states this
  rule (stated parameter `matching: exact_word`).
- **The target** is computed in code from the match positions.
- **One whitespace policy for removals.** Removals separated only by spaces are merged, so
  adjacent matches ("slovo slovo") or adjacent selected sentences give one edit. A removal takes
  the space that joins it: the following space, or the preceding one before punctuation or a
  line end. A removal that empties a paragraph takes the paragraph with its blank line.

**Patterns and replacements.** All choices are configurable mixtures, not validity rules.
- **Pattern kind** (`pattern_kinds`, word 2 : phrase 1 : name 1): a word of 2+ letters, a phrase
  of 2–3 words, or a two-word name (both words capitalized).
- It has exactly `n_matches` (1–4) exact whole-word occurrences in the passage.
- **Distractors** (`distractor_share`, 0.5): half of the draws prefer a pattern that a looser
  reading would match more often: the string in another letter case, inside a longer word, or
  another form of its last word. These test the stated matching rule.
- **`n_matches: 0`:** the pattern is a word of the same document absent from the passage, or, on
  a distractor draw, a case variant of a passage word ("obec" when the passage has only "Obec").
  The text stays unchanged (`BEZ ZMĚN`).
- **Replacements** are arbitrary literal strings of the same document: a word, a phrase of the
  same length, or another two-word name for a name. The edit is mechanical.
- `remove_sentence` acts only in prose paragraphs: one line ending like a sentence. List and
  verse lines are not sentences.
- **Sampling preference** (`max_removed_share`, 0.5 in the batch; no limit by default): a
  removal keeps at least half of the passage.

**Presentation.**
- Cores are partitioned by `operation` and quote `{pattern}` (and `{replacement}`). The
  occurrence is a stated clause: "Uprav jen první výskyt." etc. For `remove_sentence` the clauses
  speak of sentences ("Odstraň jen větu s jeho prvním výskytem."), and its core no longer says
  "každou větu", which conflicted with first/last.
- The matching rule is a stated clause in every example, e.g. "Hledej přesně tento tvar jako
  celé slovo a rozlišuj velká a malá písmena."
- New presentation field `input_placeholders`: input strings that fill a placeholder of the
  same name. It is the same field and code as in #34 (PR #45).
- Examples with such placeholders get no demonstrations, because the strings are the record's
  own.

### Batch on v0.2 (2026-12-22)

The batch is stored in `data/generation/det-28-versions`. All 60 `rw.selective_edit` records are
accepted, and validation finds no problems (after the review fixes). 132 documents were tried.

| | |
|---|---|
| Operation: remove / redact / replace / remove_sentence | 19 / 17 / 17 / 7 |
| Occurrence: all / last / first | 35 / 14 / 11 |
| Matches: 0 / 1 / 2 / 3 / 4 | 9 / 28 / 16 / 6 / 1 |
| Pattern kind: word / phrase / name | 36 / 18 / 6 |
| With a distractor (a looser reading matches more) | 21, of which 6 with no exact match |
| Period: historical / contemporary | 30 / 30 |

### Limitations

- **Case-sensitive matching only.** Exact whole words, and since #55 exact strings anywhere
  (`matching: exact_string`); no case-insensitive mode.
- **Mechanical replacements.** They are arbitrary strings of the document (e.g. "byla" →
  "černými"). A removal can leave a sentence ungrammatical or starting in lower case.
- **Under-represented cases.** `remove_sentence` is rarer than configured, because it needs
  prose paragraphs. Occurrence 3–4 is rare.
- **Not covered:** regular-expression or character-class patterns, numbers, extraction and
  reordering. These belong to the lexical-match work of P2.

## Literal, positional and compound edit commands (#55)

Code: `czech_gen/det/commands.py` (plans, edits and Czech wording) and the sampler and generator
of `czech_gen/det/selective.py`. Run config: `configs/generation/det_commands.yaml`.

**The task.** These commands extend `rw.selective_edit`; they are not new task IDs. For each
record, a small plan (one JSON dict) is sampled in code. Both the Czech command and the edited
text are derived from it, so no natural-language command is ever parsed. The record stores:
- the plan, as input field `plan` (never shown to the student);
- the command, as input field `command`, which fills the `{command}` placeholder of the core.

Validation recomputes the target and checks that the stored command is the plan's.

| `operation` | Example command | Selection |
|---|---|---|
| `case` | „Napiš druhou větu velkými písmeny.“ | a pattern, a sentence or paragraph, or the whole text; `upper`, `lower`, `capitalize_words` |
| `wrap` | „Dej každý výskyt „X“ (…) do hranatých závorek.“ | a pattern, a sentence or a paragraph; quotes, parentheses, brackets, asterisks |
| `remove_chars` | „Odstraň z textu všechny číslice. Slovo, ze kterého nic nezbude, vynech i s mezerou.“ | digits, punctuation (Unicode P*), commas, quotation marks, parentheses |
| `replace_chars` | „Nahraď každou číslici znakem #.“ | digits → `#`, typographic quotes → `"`, dashes – — → `-` |
| `remove_unit` | „Odstraň druhou větu.“ | a sentence or paragraph by position |
| `swap_units` | „Prohoď první a poslední odstavec.“ | two positions |
| `move_unit` | „Přesuň předposlední větu na začátek textu.“ | to the start or the end of the text |
| `duplicate_unit` | „Zopakuj třetí větu: napiš ji ještě jednou hned za ni.“ | |
| `number_paragraphs` | „Očísluj odstavce: … („1. “, „2. “ …).“ | `1. ` or `1) ` |
| `regroup` | „Přeskup text do odstavců po třech větách (…).“ | 2 or 3 sentences per paragraph |
| `compound` | 2–3 commands of different operations | `sequencing`: `independent` or `sequential` |

**Pattern operations.** The four pattern operations (`replace`, `remove`, `redact`,
`remove_sentence`) also gained two options:
- `matching: exact_string`: the exact string anywhere, also inside a longer word. Patterns are
  3–4 letters that begin a longer word and occur inside one, so whole-word matching would count
  fewer. A part of a word is removed without the spaces around it.
- `occurrence: second | third`: the occurrence must exist; there are at least that many.

In compound commands the pattern operations are worded in code, with the matching rule in
parentheses.

**Definitions the commands state or the code fixes.**
- **Positions.** Positions count from 1 up to the tenth, plus "the last" and "the last but one".
  - Units are sentences and paragraphs of prose passages only: every paragraph is a single line
    that ends like a sentence.
  - Sentence boundaries must be unambiguous. The splitter's sentences cover each paragraph, each
    starts with a capital letter, and no sentence contains another likely boundary such as
    "J. Novák".
  - Words, lines and sections by position are not generated.
- **Nothing to do (`n_matches: 0`).** The pattern or character class is absent, or the position
  is past the end of the text. A positional command then adds a clause: „Pokud text tolik vět
  nemá, nech ho beze změny.“
  - To avoid giving the answer away, that clause also appears on a share of commands that do
    apply (`guard_share`, 0.25), but never inside a compound command.
  - For a command without a pattern, `n_matches` is 1 (it changes the text) or 0. `occurrence`
    and `matching` are then not parameters of the record.
- **Whitespace.**
  - Removals follow the policy of the pattern operations above.
  - Removing characters deletes only those characters, except that a whitespace-separated word
    left empty is removed together with its space. The command says so.
  - Moved and duplicated sentences are joined by one space, paragraphs by a blank line.
  - Regrouping replaces the whitespace between sentences: a space inside a paragraph, a blank
    line between paragraphs.
- **`capitalize_words`.** The first letter of each whitespace-separated word, after any leading
  punctuation, is uppercased; the other letters stay as they are. It is used for sentences,
  paragraphs and the whole text only, never for a pattern, which may be part of a word.
- **Compound, `independent`.**
  - Every command refers to the original text, including positions and occurrences, and the
    command says so.
  - The commands' edits may neither overlap nor touch. A sentence that is both changed and
    copied would be ambiguous.
  - The target's edits are the commands' edits.
- **Compound, `sequential`.**
  - The commands are numbered steps. Each step applies to the result of the previous ones, and
    positions are counted there.
  - Each step is sampled on the intermediate text and must change it.
  - The target's edits come from the character alignment of the input and the result (type
    `compound`).
  - The order is not required to matter.
- **Wording.** Each command has 2–3 phrasings, chosen by the plan's `v`. They are wrapped in
  seed cores such as "{command} Ostatní text ponech přesně tak, jak je." (a terse core is the
  command alone). Compound commands have their own cores ("Proveď v textu tyto úpravy.").

**Sampling.** The spec options `units`, `selectors`, `case_modes`, `delims`, `chars`,
`regroup_sizes`, `guard_share`, `string_share` and `compound_ops` weight the choices. They are
mixtures, not validity rules. A command operation may try up to three passages of a document to
find a prose one.

### Batch on v0.2 (2026-12-22)

The batch is stored in `data/generation/det-55-commands`, with readable examples in
`sample_commands.md`. All 150 records are accepted and validation finds no problems; 298
documents were tried.

| | |
|---|---|
| Operation | case 29, compound 25, wrap 15, remove_chars 12, replace_chars 11, remove 11, swap_units 10, move_unit 9, replace 6, remove_unit 6, regroup 5, duplicate_unit 5, number_paragraphs 3, remove_sentence 2, redact 1 |
| Compound | sequential 17 (2 commands: 14, 3 commands: 3), independent 8 (7 / 1) |
| Commands, counting the parts of compound ones | 179: a pattern 77, a sentence by position 46, characters 30, the whole text 12, a paragraph by position 6, regroup 5, number_paragraphs 3 |
| Nothing to do | 16 (5 of them a position past the end) |
| Pattern matching: exact_word / exact_string | 24 / 20; occurrence second 4 |
| Period: historical / contemporary | 75 / 75 |

### Limitations

- **Uneven realized mixture.** An operation that cannot act on a document's passages gives no
  record for that document, so the realized mixture leans towards operations that apply to any
  text.
  - Positional commands need prose with clear sentence boundaries; about half of the passages
    qualify.
  - Paragraph commands and `number_paragraphs` need several prose paragraphs, about 12% of the
    passages.
  - `independent` compound commands are rejected more often than `sequential` ones, because
    their edits must not touch.
  - The batch weights (`compound` 1.5, the rest 0.5–2) were set with this in mind; a production
    run should check the realized counts.
- **Mechanical results.** Commands are exact operations, not fluent edits: "obc" → "malý" turns
  "Zobchodovalo" into "Zmalýhodovalo", and removing digits can leave ". května". Changing the
  letter case of the whole text, or capitalizing every word, gives long unnatural outputs.
- **Ambiguity is avoided, not resolved.** Plans whose meaning would be unclear are not sampled:
  - positions in non-prose text;
  - touching edits of independent commands;
  - moving a unit to where it already is;
  - a capitalized-word mode for word fragments.
- **Not covered.** Case-insensitive matching, regular expressions, word, line or character
  positions, and nested selections ("the second word of the third sentence").

## Inline edit markup (#56)

Code:
- `czech_tasks/inline_edits.py`: the convention, with parse, apply, revert and marking.
- `czech_gen/det/inline.py`: the sampler and generator.
- The `inline_edit_markup` rendering in `czech_tasks/render.py` and its check in
  `czech_tasks/checks.py`.

Run config: `configs/generation/det_inline.yaml`.

**The convention.** One flat set of tags, neither nested nor overlapping:

| Tag | Meaning |
|---|---|
| `<delete>text</delete>` | delete the text |
| `<insert>text</insert>` | insert the text here |
| `<replace new="nové">text</replace>` | replace the text by `nové` |
| `<uppercase>text</uppercase>`, `<lowercase>text</lowercase>` | change the letter case |

- **Exact content.** Spaces inside a tag belong to the edit, and nothing outside the tags
  changes.
- **Escaping.** In `new`, `&` is written `&amp;`, `"` `&quot;`, `<` `&lt;` and `>` `&gt;`; a raw
  `<` or `>` there is an error. Only these four entities are read; everything else, and all tag
  content, is literal.
- **Only these exact tags are markup.** A `<` or a foreign tag such as `<b>` is ordinary text. A
  text that contains one of the convention's tag strings literally is not used, because its
  markup would be ambiguous.
- **Applying** the markup gives the edited text. **Reverting** it gives the original: the marked
  content is kept and the inserts are dropped.

**Two directions.**

1. **Applying inline instructions: `rw.apply_inline_edits`** (new task ID, because the input
   contract differs: the instructions are inside the text). The sampler places `n_edits` (0–6)
   tags in code on a clean passage, on words and phrases of 1–3 words within a line:
   - a deletion takes the space that joins it, so the result has no doubled space;
   - an insertion is a word of the same document with a following space, before a word;
   - a replacement is another word of the document;
   - a case change has something to change.

   Spec options set the shares of:
   - empty tags (`<insert></insert>`, `<delete></delete>`; `empty_share`);
   - a tag right after the previous one (`adjacent_share`);
   - replacement values in straight quotes, escaped as `&quot;` (`literal_share`).

   The marked input is a recorded `replace_spans` transform of the source span. The target is
   `text_edit` of the marked input: each tag is replaced by its result. Validation recomputes
   the target and checks two things: applying the markup gives the target, and reverting it
   gives the source span. `n_edits: 0` has no markup and expects the text unchanged.
2. **Marking a command's edits: the `inline_edit_markup` representation of
   `rw.selective_edit`.** This is a representation, not a new task. The canonical edits are
   rendered as tags:
   - an insertion → `<insert>`;
   - a deletion → `<delete>`;
   - an edit that only changes the case → `<uppercase>` / `<lowercase>` on the letters that
     change (`praha` → `<uppercase>p</uppercase>raha`);
   - an edit that only changes spaces, hyphens or punctuation → just that change
     (`zdestál` → `zde<insert> </insert>stál`, `pro-⏎blém` → `pro<delete>-⏎</delete>blém`);
   - text added around unchanged text (wrapping) → two inserts around it;
   - text removed around it (quotes, parentheses) → two deletes around it;
   - anything else → `<replace>`, with punctuation and spaces shared at either end left
     outside the tag (`pritelem,“` → `<replace new="přítelem">pritelem</replace>,“`).

   The format clause states the convention. The check parses the markup and requires that
   reverting it gives the source exactly.
3. **Marking corrections: the `inline_edit_markup` representation of the correction tasks**
   (follow-up to #56). The same rendering, format clauses and check, offered by
   `corr.ocr_correct`, `corr.spelling_correct`, `corr.capitalization_restore`,
   `corr.diacritics_restore`, `corr.punctuation_restore`, `corr.whitespace_hyphenation`,
   `corr.artifact_cleanup`, `corr.duplicate_remove` and `hist.orthography_normalize`, next to
   their `inline_corrections` (`<opr puv>`) representation. It is not offered where nearly
   every edit would be an invisible whitespace change or the whole text:
   - `corr.ocr_correct` with `keep_line_breaks: false` and `corr.whitespace_hyphenation` with
     `join_lines` / `all` (every joined line would be a replaced line break);
   - `corr.capitalization_restore` with `corruption: uppercase` (every word is marked);
   - `corr.artifact_cleanup` with `return: removed_lines` (the answer is the removed lines).

   Not enabled: tasks without a generator yet (`corr.grammar_correct`, `tr.error_detect`,
   `corr.abbreviation_expand`, `corr.numeric_normalize`, `corr.asr_cleanup`, `rw.anonymize`;
   add it with their generators); `morph.text_restore` (the edits replace bracketed
   `[lemma | features]` notes, so the markup would mostly repeat the notes);
   `seg.structure_restore` (line-break and blank-line edits only); `ext.text_diff` (its own
   change lists, with moves); `corr.ocr_flag` (flagging without correcting);
   `rw.apply_inline_edits` (its input is the markup).

### Batch on v0.2 (2026-12-22)

The batch is stored in `data/generation/det-56-inline`, with readable examples in
`sample_apply_inline.md` and `sample_selective_markup.md`. All 80 `rw.apply_inline_edits` records
are accepted, and validation finds no problems.

| | |
|---|---|
| Tags per record: 0 / 1 / 2 / 3 / 4 / 5 / 6 | 8 / 10 / 12 / 24 / 14 / 9 / 3 |
| Tags: delete / insert / replace / uppercase / lowercase | 67 / 61 / 53 / 28 / 16 |
| Empty tags / quoted replacement values / adjacent tag pairs | 6 / 8 / 11 |
| Period: historical / contemporary | 40 / 40 |

All 150 `rw.selective_edit` records of the #55 batch render as `inline_edit_markup`. Each
rendering round-trips: reverting it gives the input and applying it gives the target. Every
operation has presentable examples.

### Correction tasks on existing batches (2026-12-22)

Accepted records of the earlier batches (`det-22`, `det-28`, `det-57`, and
`teacher-ext-rewrite-7` for `hist.orthography_normalize`), rendered as `inline_edit_markup`.
Every record round-trips: reverting gives the input and applying gives the target. Samples and
counts are in `data/generation/det-56-markup-corrections`.

| Task | Records | Presented with markup | Tags |
|---|---|---|---|
| corr.ocr_correct | 34 | 34 | replace 147, delete 51, insert 22 |
| corr.spelling_correct | 39 | 39 | replace 56, uppercase 12, lowercase 11 |
| corr.capitalization_restore | 120 | 115 | uppercase 1045, lowercase 664 |
| corr.diacritics_restore | 60 | 60 | replace 1399 |
| corr.punctuation_restore | 30 | 30 | insert 216, uppercase 161, replace 60 |
| corr.whitespace_hyphenation | 40 | 7 | replace 309, delete 116, insert 17 |
| corr.artifact_cleanup | 40 | 31 | delete 154 |
| corr.duplicate_remove | 30 | 30 | delete 26 |
| hist.orthography_normalize | 11 | 11 | replace 119, delete 1 |

The replaced tags of `corr.whitespace_hyphenation` are almost all joined lines (`join_lines`,
`all`), for which the markup is not offered.

### Limitations

- **One flat convention.** No nesting, no overlapping tags, no other attributes or entities.
- **Mechanical instructions.** Inserted and replacing words are any words of the document.
  Tags act within a line on 1–3 words; there are no sentence-level tags in the apply direction.
- **Coarse marking.** The marking direction marks the canonical edits as they are, so a
  sequential compound command (edits from the character alignment, widened to whole words)
  gives coarser `<replace>` tags than its steps. Word-level correction edits (diacritics,
  spelling) are marked as whole words, not letters.
- **Free text.** No evaluation-time parser beyond the format check: `czech_bench` scoring of
  marked outputs is not part of the frozen benchmark.
