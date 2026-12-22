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
| `corr.duplicate_remove` (new) | `duplicate_units` → `duplicate_removal` | The passage with 0–2 units repeated right after themselves. | text_edit: the source text. Each second copy is one deletion edit of type duplicate. | unit line (column lines) / sentence / paragraph; n_duplicates 0–2 |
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
  - one removed copy for each repeated unit (each line of a repeated block);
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
| corr.duplicate_remove | 30 | 15 / 15 | 15 Wikisource, 9 UD, 6 Wikipedia | 32 removed copies: 14 line, 8 sentence and 8 paragraph records | 7 |
| seg.discontinuity | 40 | 20 / 20 | 20 Wikisource, 11 UD, 9 Wikipedia | 26 repeated, 14 gap, 26 swapped lines | 5 |

### Limitations

- **Clean source text only.** These inputs have no OCR noise, so the tasks teach the layout
  defects in isolation. Combining them with the OCR noise model is a possible extension.
- **Real OCR pages** with repeated running heads (the catalogue's teacher-confirmed route) are not
  used. Real furniture is more varied than the injected patterns: column headers, signature
  marks, ornaments and marginalia.
- **Some gaps are not detectable.** A left-out line occasionally leaves grammatical text, so the
  student cannot see the gap. Some swaps of short lines are also hard. Neither has a judge filter;
  these are training-only tasks.
- **Exact repetitions only.** Duplicates are always exact and immediately follow the original.
  Near-duplicates with OCR differences and distant repetitions are not generated.
- **Lines only.** seg.discontinuity works on lines. Sentence- and paragraph-level discontinuity is
  covered by seg.reorder, seg.intruder and seg.insertion_point.
