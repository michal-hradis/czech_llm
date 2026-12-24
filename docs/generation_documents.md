# Document, OCR-layout and exact text-processing tasks (#28, #55, #56)

Deterministic training tasks with known targets: page furniture, duplicates and discontinuities
of a printed column, synthetic OCR hypotheses, document structure, exact version diffs, selective
and command-directed edits, and inline edit markup. No teacher is involved, so every batch runs
as `mode: production`. They extend [generation_deterministic.md](generation_deterministic.md) on
the same foundation ([generation.md](generation.md)): inputs are recorded transforms of a source
span that validation recomputes, and targets are recomputed from the recorded parameters. Student
presentation: [instructions.md](instructions.md); no instruction pools exist for these tasks yet.

## Overview

| Task | Sampler → generator | Code | Smoke config | Production |
|---|---|---|---|---|
| `corr.artifact_cleanup` | `page_furniture` → `artifact_removal` | `det/documents.py` | `det_documents.yaml` | prod |
| `corr.duplicate_remove` | `duplicate_units` → `duplicate_removal` | `det/documents.py` | `det_documents.yaml` | prod |
| `seg.discontinuity` | `line_defects` → `defect_spans` | `det/documents.py` | `det_documents.yaml` | prod |
| `corr.ocr_select` | `ocr_hypotheses` → `best_hypothesis` | `det/hypotheses.py` | `det_ocr_hypotheses.yaml` | prod (3k) |
| `corr.ocr_consolidate` | `ocr_hypotheses` → `consolidated_text` | `det/hypotheses.py` | `det_ocr_hypotheses.yaml` | prod |
| `seg.structure_restore` | `structure_passages` → `markdown_structure` | `det/structure.py` | `det_structure.yaml` | prod |
| `ext.text_diff` | `text_versions` → `version_changes` | `det/versions.py` | `det_versions.yaml` | prod |
| `rw.selective_edit` (pattern operations) | `selective_edits` → `selective_target` | `det/selective.py` | `det_versions.yaml` | prod |
| `rw.selective_edit` (commands) | `selective_edits` → `selective_target` | `det/selective.py`, `det/commands.py` | `det_commands.yaml` | prod2 (`prod2_local.yaml`) |
| `rw.apply_inline_edits` | `inline_tags` → `inline_applied` | `det/inline.py` | `det_inline.yaml` | prod2 (`prod2_local.yaml`) |
| `inline_edit_markup` representation | rendering of existing records | `czech_tasks/inline_edits.py` | – | – |

Pure layout transforms (`page_furniture`, `line_defects`, `ocr_variant`, `flatten_structure`,
`text_version`) are in `czech_gen/layout.py`. Tests: `tests/test_gen_documents.py`,
`test_gen_hypotheses.py`, `test_gen_structure.py`, `test_gen_versions.py`,
`test_gen_commands.py`, `test_gen_inline.py`, `test_inline_markup_corrections.py`.

## Running

```bash
C=configs/generation/det_documents.yaml        # or any config in the table
D=$CZECH_CORPUS_DATA/generation/det-documents
uv run czech-gen sample   --config $C --out $D
uv run czech-gen generate --config $C --out $D
uv run czech-gen validate --config $C --out $D
```

The smoke configs use v0.2 train with the bench-0.2 exclusions and take under a minute.
Production batch sizes and weights: **prod** = `prod_local.yaml` ([production.md](production.md)),
**prod2** = the second production dataset (#108, [production2.md](production2.md)).

**Source passages.** Inputs start from clean text: contemporary edited text or a historical
transcription (`clean_kind`, see [generation_deterministic.md](generation_deterministic.md)).
Real OCR is never a source, because its own furniture and defects are not annotated.

## Page furniture, duplicates and discontinuities (`documents.py`)

The passage is laid out as a printed column: 40–72 characters a line, Czech line-end hyphenation
(`czech_bench.corrupt.reflow`), a blank line between paragraphs. Defects are recorded transforms:
`page_furniture {width, breaks, markers}`, `line_defects {width, ops}`, `replace_spans`.

| Task | Input | Target | Parameters |
|---|---|---|---|
| `corr.artifact_cleanup` | the column as 2–4 pages of 8–16 lines, starting mid-page, with furniture at the breaks | text_edit: the column without furniture; every edit a typed deletion (`running_head`, `page_number`, `page_header`, `catchword`, `footnote_marker`) | `artifact_types` all / one type; `return` clean_text / removed_lines; `unchanged_share` (default 0.1) without furniture |
| `corr.duplicate_remove` | the passage with 0–2 units repeated right after themselves | text_edit: the source; one `duplicate` deletion per repeated unit | `unit` line / sentence / paragraph; `n_duplicates` 0–2 |
| `seg.discontinuity` | the column with 0–2 defects inside paragraphs, at least two lines apart | spans of whole lines labelled `opakování` (the copy), `výpadek` (line before the gap), `přehození` (both swapped lines); the label set holds only the requested types | `defect_types` all / duplicate / gap / swap; `n_defects` 0–2 |

**Furniture.** One page template per document: a page-number style (`24`, `— 24 —`, `- 24 -`,
`[24]`, `24.`) at the top, bottom or on one line with the running head (`page_header`); running
heads alternating verso/recto, only from the Wikisource author and work title or the Wikipedia
article title; catchwords (first word of the next page) for historical texts only unless
requested; footnote markers (`*)`, `1)`, `¹`…) glued to a word. A word hyphenated across a page
break stays hyphenated in the target.

**Defects.** Repeated lines (1–2), a gap (1–2 lines left out), a swap of two neighbouring
different lines. Gaps and swaps are generated only where they break a hyphenated line end, so the
defect is visible without the original; repeated lines need no cue. The task asks for the location,
never for the missing text.

**Rendering `text_edit.removed_list`** (for `return: removed_lines`): one removed part per line,
verbatim, or „Žádné“; every line must occur in the input.

**Presentation.** artifact_cleanup cores are partitioned by `return` (text outputs with
clean_text, removed_list / edit_json with removed_lines; flagged_spans excluded);
duplicate_remove by `unit`; discontinuity by `defect_types`. `when` conditions in
`tasks/presentation/seeds.yaml` tie seeds to compatible records.

**Checks.** text_edit: applying the edits gives the target, edits sorted, non-overlapping,
deletions only, types from the inventory. artifact_cleanup: target equals the source column; only
requested types. duplicate_remove: one deletion per repeated unit; repeated text at most 40 % of
the passage. discontinuity: spans are whole non-empty input lines; labels from the label set;
`n_defects` equals the recorded defects; only requested types.

**Limitations.** No OCR noise combined with the layout defects; real furniture (column headers,
signature marks, marginalia) is richer; gaps and swaps always break a hyphenated word, so subtle
real cases are not taught; duplicates are exact and adjacent; repetitions already in the source
(refrains) stay in the target; discontinuity is line-level only (sentence and paragraph level:
`seg.reorder`, `seg.intruder`, `seg.insertion_point`).

## OCR hypothesis selection and consolidation (`hypotheses.py`)

A clean historical transcription is laid out as one column, shared by 2–5 synthetic OCR hypotheses
shown as items in random order. Each hypothesis is a recorded `ocr_variant` transform (explicit
replacements in column coordinates), with misreadings from the confusion model
`czech_bench.corrupt.ocr_noise`, word by word:
- severity per hypothesis 2–20 % of words;
- about one word in twelve may share the same misreading across hypotheses;
- in a quarter of hypotheses one line is damaged (70 % of its words);
- a hypothesis may drop a line (25 %) or repeat one (12 %).

| Task | Target | Guarantee |
|---|---|---|
| `corr.ocr_select` | item_selection: the hypothesis with the lowest CER against the correct column | `margin: clear`: beats every other by at least 3 character edits and 1 % of the length; `small`: any difference; no ties. CER is not shown. |
| `corr.ocr_consolidate` | text: the correct column with its line breaks | every character position and line boundary is kept by at least one hypothesis (checked on the recorded edits); `redundant_share` (default 0.1) adds an already correct or repeated hypothesis |

Parameters: `n_hypotheses` (configured, or drawn from spec `n_hypotheses`, default [2, 4]);
`misreadings` `any` (real-word confusions kept) or `nonwords` (no misreading is a pool-lexicon word
form; easier); `margin` (selection only); `input_kind: synthetic` (reserved for a later route with
real alternative OCR outputs); `length_words` counts all hypotheses together. Items have display
ids; consolidation seeds ask to keep line breaks.

**Limitations.** One confusion model and one layout for all hypotheses. Length is a cue: a dropped
line shortens a hypothesis, so the best is often the longest (production keeps selection at 3k
for this reason). Consolidation is covered, not proven decidable (real-word misreadings and two
hypotheses rely on language knowledge). No ties, no uncertain positions (no word is misread by
every hypothesis).

## Document structure restoration (`structure.py`)

A passage of consecutive blocks is joined into one line, as text copied from a PDF or web page.
The target restores the requested elements in Markdown: `## ` headings (one normalized level),
`- ` bullet items and `1. ` numbered items on their own lines, a blank line between paragraphs and
between a list and surrounding prose. Unrequested elements stay as flattened. Input and target are
recomputed from the source span and the recorded block labels. Validation also checks that the
content is unchanged (target without markers vs. input without `•` bullets, equal up to
whitespace). The target is one plausible reconstruction, not the only valid Markdown.

| `elements` | Source of the labels |
|---|---|
| `headings`, `lists`, `all` | Wikisource wikitext from the raw dump (`$CZECH_CORPUS_DATA/raw/wikisource/`): `== … ==`, `*`, `#`. `structure_index` maps element text to whole lines of the v0.2 document; only unambiguous mappings are used (lines of ambiguous ones are `unreliable` and never in a passage). Cached under `$CZECH_CORPUS_DATA/generation/cache/`. |
| `paragraphs` | clean contemporary prose (Wikipedia): 2+ single-line paragraphs ending like sentences |

`elements` follows from the document (a configured choice only restricts it); the source
`mixture` sets the route shares. Sampling preferences (not uniqueness proofs): `max_heading_words`
(spec option, no limit by default), a passage never ends on a heading, and with
`bullets_kept: false` a restored item must end with punctuation and may not be numbered.
`unchanged_share` (default 0.06) gives one plain paragraph with nothing to restore.

**Limitations.** Markup comes from Wikisource only (psp.cz agendas, BUT-LCC lists and Wikipedia
sections are unused); `lists` records are rare because many Wikisource lists are tables of
contents; headings are mostly chapter titles; elements removed by cleaning are unknown to the map.

## Exact text-version comparison (`versions.py`)

`ext.text_diff`: input `text` (the original, whitespace normalized) and `revised` (the original
with `n_changes` 0–5 recorded changes of `unit` word or sentence), both transforms of one span.

| Change | `unit: word` | `unit: sentence` |
|---|---|---|
| deletion | 1–3 words without punctuation | a sentence |
| insertion | 1–2 words | a sentence |
| replacement | the letters of one word (punctuation stays) | a sentence |
| move | 1–3 words, unique in the passage, at least 3 words away | a sentence, unique in the passage |

- Inserted and replacing material comes from the same document outside the passage; its spans are
  recorded (`material_spans`). Word material is lexicon-filtered (lowercase pool-lexicon form of
  4+ letters, not a common foreign function word) in `lexicon_share` (default 0.5) of records,
  else any word of the document.
- Changes never touch the same or adjacent units. Passages are running prose: 2+ sentences of at
  most 40 words.
- **Reference diff.** A plan is kept only if `difflib` on the units finds exactly the constructed
  changes (a deletion and an equal insertion pair one-to-one as a move); otherwise it is redrawn
  up to 8 times. This is one conventional edit script, not necessarily the only minimal one.
- **Target**: `text_edit` on the original (edits typed `delete`, `insert`, `replace`, `move`; a
  move is a deletion plus an insertion). Renderings: `change_list` (`nahrazeno: levém → pravém`,
  `odstraněno: …`, `vloženo: …`, `přesunuto: …`) and `change_json` (`{"typ", "puvodni", "nove"}`),
  checked per change type against both versions. Input kinds `original` / `revised` in
  `layouts.yaml`.

**Limitations.** Sentence-unit records are fewer than configured (they need longer passages);
changes are mechanical and can be ungrammatical (semantic diffs: `sem.version_diff`); no
character, punctuation-only, numeric, case or whitespace changes.

## Selective edits of a named string (`selective.py`)

`rw.selective_edit`: the instruction quotes an exact `pattern` and an `operation`; everything else
stays unchanged. The target is computed from the match positions.

| `operation` | Selected occurrences |
|---|---|
| `replace` | replaced by the quoted `replacement` |
| `remove` | deleted |
| `redact` | replaced by `[…]` |
| `remove_sentence` | every sentence containing one is deleted (prose paragraphs only) |

- `occurrence`: `all`, `first`, `last` (`second`, `third` with commands below).
- `matching: exact_word` (default; exact, case-sensitive, whole words) or `exact_string` (also
  inside a longer word); always a stated clause.
- `n_matches` 0–4 exact occurrences. With 0 the pattern is a document word absent from the passage
  or a case variant of a passage word; the text stays unchanged („BEZ ZMĚN“).
- Whitespace: removals separated only by spaces merge into one edit; a removal takes its joining
  space (following, or preceding before punctuation or a line end); a removal that empties a
  paragraph takes the paragraph and its blank line.
- Spec options (mixtures, not validity rules): `pattern_kinds` (word 2 : phrase 1 : name 1),
  `distractor_share` (default 0.5; prefer patterns a looser reading would match more often: other
  case, inside a longer word, another form of the last word), `max_removed_share` (no limit by
  default). Replacements are arbitrary literal strings of the same document.
- Presentation: cores partitioned by `operation`, quoting `{pattern}` / `{replacement}` via
  `input_placeholders`; occurrence and matching are stated clauses; records with such placeholders
  get no demonstrations.

### Literal, positional and compound commands (`commands.py`, #55)

Further operations of the same task. A plan (input field `plan`, never shown) is sampled in code;
both the Czech command (input field `command`, filling `{command}`) and the target derive from it.
Validation recomputes the target and checks that the command is the plan's.

| `operation` | Example command | Selection |
|---|---|---|
| `case` | „Napiš druhou větu velkými písmeny.“ | pattern, sentence, paragraph or whole text; `upper`, `lower`, `capitalize_words` |
| `wrap` | „Dej každý výskyt „X“ (…) do hranatých závorek.“ | pattern, sentence or paragraph; quotes, parentheses, brackets, asterisks |
| `remove_chars` | „Odstraň z textu všechny číslice. …“ | digits, punctuation (Unicode P*), commas, quotes, parentheses |
| `replace_chars` | „Nahraď každou číslici znakem #.“ | digits → `#`, typographic quotes → `"`, dashes → `-` |
| `remove_unit` | „Odstraň druhou větu.“ | sentence or paragraph by position |
| `swap_units` | „Prohoď první a poslední odstavec.“ | two positions |
| `move_unit` | „Přesuň předposlední větu na začátek textu.“ | to the start or end |
| `duplicate_unit` | „Zopakuj třetí větu: napiš ji ještě jednou hned za ni.“ | |
| `number_paragraphs` | „Očísluj odstavce: …“ | `1. ` or `1) ` |
| `regroup` | „Přeskup text do odstavců po třech větách (…).“ | 2 or 3 sentences per paragraph |
| `compound` | 2–3 commands of different operations (`n_commands`) | `sequencing`: `independent` or `sequential` |

- **Positions**: 1st–10th, last, last but one; sentences and paragraphs of prose passages only
  (single-line paragraphs ending like sentences, unambiguous sentence boundaries). No word, line
  or section positions.
- **Nothing to do** (`n_matches: 0`): pattern or character class absent, or position past the end;
  positional commands then add „Pokud text tolik vět nemá, nech ho beze změny.“, which also
  appears on `guard_share` (default 0.25) of applicable commands (never inside compounds).
  Commands without a pattern have `n_matches` 1 or 0 and no `occurrence` / `matching`.
- **Whitespace**: removed characters only, except that a word left empty goes with its space (the
  command says so); moved or duplicated sentences joined by a space, paragraphs by a blank line.
- **`capitalize_words`**: first letter of each whitespace-separated word uppercased; never on
  patterns.
- **Compound `independent`**: every command refers to the original text; edits may neither overlap
  nor touch; target edits are the commands' edits. **`sequential`**: numbered steps, each applied to
  the previous result and required to change it; target edits come from character alignment (type
  `compound`).
- **Spec options**: `units`, `selectors`, `case_modes`, `delims`, `chars`, `regroup_sizes`,
  `guard_share`, `string_share` (exact_string patterns inside compounds, default 0.2),
  `compound_ops`.

**Limitations.** The realized mixture leans towards operations that apply to any text (positional
commands need prose with clear sentence boundaries, paragraph commands several paragraphs;
independent compounds are rejected more often). Results are mechanical (replacing "obc" inside a
word, digits removed from dates). Ambiguous plans are avoided, not resolved. No case-insensitive
matching, regular expressions or nested selections.

## Inline edit markup (#56)

Convention (`czech_tasks/inline_edits.py`: parse, apply, revert, mark): one flat set of tags,
neither nested nor overlapping.

| Tag | Meaning |
|---|---|
| `<delete>text</delete>` | delete the text |
| `<insert>text</insert>` | insert the text here |
| `<replace new="nové">text</replace>` | replace the text by `nové` |
| `<uppercase>text</uppercase>`, `<lowercase>text</lowercase>` | change the letter case |

Spaces inside a tag belong to the edit; nothing outside the tags changes. In `new`, only `&amp;`,
`&quot;`, `&lt;`, `&gt;` are read, and a raw `<` or `>` is an error; tag content is literal. Other
`<…>` text is ordinary text; a source containing a convention tag string literally is not used.
Applying gives the edited text; reverting (keep marked content, drop inserts) gives the original.

### `rw.apply_inline_edits` (`inline.py`)

The input is a clean passage with `n_edits` (0–6) tags placed in code on 1–3 words within a line
(a recorded `replace_spans` transform); the target is the `text_edit` that applies them. A
deletion takes its joining space; an insertion is a document word with a following space; a
replacement is another document word; a case change must change something. Spec options:
`operations` (tag weights), `empty_share` (empty tags, default 0.1), `adjacent_share` (a tag right
after the previous one, 0.2), `literal_share` (replacement values in straight quotes, 0.1).
Validation recomputes the target and checks that applying gives the target and reverting gives the
source span. `n_edits: 0` expects the text unchanged.

### The `inline_edit_markup` representation

A rendering (`czech_tasks/render.py`, check in `czech_tasks/checks.py`) of canonical edits of
existing records, not a task: insertion → `<insert>`, deletion → `<delete>`, a case-only change
→ `<uppercase>` / `<lowercase>` on the changed letters, a whitespace/hyphen/punctuation-only change
→ just that change (`pro<delete>-⏎</delete>blém`), wrapping → two inserts or deletes, anything
else → `<replace>` with shared punctuation and spaces at either end left outside. The check
requires that reverting the markup gives the input exactly.

Offered by (catalogue `supported` and `tasks/presentation/tasks.yaml` restrictions):
`rw.selective_edit`, `rw.entity_replace`, `corr.ocr_correct` (only `keep_line_breaks: true`),
`corr.spelling_correct`, `corr.capitalization_restore` (not `corruption: uppercase`),
`corr.diacritics_restore`, `corr.punctuation_restore`, `corr.whitespace_hyphenation` (only
`dehyphenate`, `word_boundaries`), `corr.artifact_cleanup` (only `return: clean_text`),
`corr.duplicate_remove`, `hist.orthography_normalize`. Not offered by `morph.text_restore`,
`seg.structure_restore`, `ext.text_diff`, `corr.ocr_flag`, `rw.apply_inline_edits` (by design),
nor yet by `corr.grammar_correct`, `corr.abbreviation_expand`, `corr.numeric_normalize`,
`rw.anonymize`, `tr.error_detect` (generators exist; the representation is not enabled) or
`corr.asr_cleanup` (no generator).

**Limitations.** One flat convention; apply-direction tags act on 1–3 words within a line; marking
uses canonical edits as they are, so sequential compounds and word-level corrections give coarse
`<replace>` tags; no benchmark scoring of marked outputs.
