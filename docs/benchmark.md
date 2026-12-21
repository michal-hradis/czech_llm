# Czech text-processing benchmark (#4)

The benchmark compares teacher models for synthetic data generation (#6), and later the trained
student models, on the tasks of the catalogue (#3). It consists of:

* fixed **cases** built from the test split of source dataset **v0.2** (#2) and from WMT;
* reusable **evaluation tools** (`czech_bench/`):
  * output parsers and format checks;
  * reference-based metrics;
  * a structured LLM-judge protocol for open-ended tasks, with a validation set for the judge.

The first version, **bench-0.1**, covers the tasks that can be scored against a known reference
or with the judge. **bench-0.2** keeps bench-0.1 unchanged and adds six semANT application
tasks whose references are prepared once by two independent annotator models ([bench-0.2:
silver references](#bench-02-silver-references)).

| | |
|---|---|
| specification | [`configs/benchmark.yaml`](../configs/benchmark.yaml) (bench-0.1), [`configs/benchmark-0.2.yaml`](../configs/benchmark-0.2.yaml) (bench-0.2 = bench-0.1 + silver tasks) |
| manifest (committed) | [`benchmark/bench-0.1/manifest.json`](../benchmark/bench-0.1/manifest.json): case ids, source document ids, rendering, slices, per-case hash, hashes of the dataset build, spec, catalogue and cases file |
| training exclusions (committed) | [`benchmark/bench-0.1/exclusions.json`](../benchmark/bench-0.1/exclusions.json), consumed by #7 |
| cases (internal storage) | `data/benchmark/bench-0.1/cases.jsonl.gz`. They contain source text, part of it restricted (semANT after 1900) or of unknown licence (WMT), so they are not committed. |
| silver annotations (internal storage) | `data/benchmark/bench-0.2/silver/`: items, requests, annotator results, frozen references, agreement statistics, review sample; the summary (item and document ids, statistics, hashes) is committed as `benchmark/bench-0.2/silver.json` |
| code | `czech_bench/`: `cases.py`, `corrupt.py`, `parse.py`, `metrics.py`, `score.py`, `judge.py`, `silver.py`, `report.py`, `cli.py` |

## Evaluation approaches

Each task uses the simplest reliable approach. These are the three approaches of
`validation.evaluation.approach` in the catalogue:

1. **Reference.** The target is known independently of any model: synthetic corruption of clean
   text, shuffled sentences, UD annotation, document metadata, WMT human translations. Outputs are
   compared directly with the reference, and no judge is involved. bench-0.1 has 530 of these
   cases.
2. **Silver.** A reference prepared once by two independent strong models that are not being
   evaluated, kept only where they agree, validated and spot-checked, then frozen. All models are
   then scored against it automatically. bench-0.2 has 275 of these cases (1,095 cases in all with bench-0.1 and the format variants).
3. **Judge.** Used only for open-ended outputs: summaries and modernization (60 cases), and
   optionally reference-free translation adequacy. The judge annotates errors with quotations in
   a task-specific JSON format; it does not give a 1–10 rating. The error counts are computed by
   code.

## bench-0.1: tasks and cases

The tasks were selected to cover the intended applications: OCR post-processing and search over
digitized collections, older Czech, and the linguistic skills that small models lack. Selection
also required a reliable reference without a prepared annotation.

| task | cases | approach | inputs | primary metric | other metrics |
|---|---:|---|---|---|---|
| `corr.ocr_correct` | 80 | reference | Wikisource transcriptions before 1945 with synthetic OCR noise (none / light / medium / heavy: 10 / 26 / 28 / 16 cases), line breaks kept | CER ↓ | WER, input CER, error reduction, edit F0.5, false change on clean input |
| `corr.diacritics_restore` | 70 | reference | 40 contemporary (UD, Wikipedia), 30 historical (Wikisource); diacritics removed | word accuracy ↑ | accuracy on words that need diacritics, CER, false change |
| `corr.spelling_correct` | 60 | reference | contemporary; 1–5 typical spelling errors and typos per passage, 9 passages without errors | edit F0.5 ↑ | precision, recall, detection F0.5, false change |
| `corr.whitespace_hyphenation` | 50 | reference | 25 contemporary, 25 historical; laid out in 28–48-character lines with Czech hyphenation, 0–2 glued or split words | WER ↓ | CER, exact match, false change |
| `seg.reorder` | 70 | reference | 4–7 sentences of one paragraph, shuffled; 35 contemporary, 35 historical prose | pairwise order accuracy ↑ | exact permutation, adjacent pairs, first and last item |
| `morph.lemmatize` | 60 | reference (UD) | 1–3 UD sentences from test documents (55 from 1990 on, 5 from CAC 1970s–80s); every whitespace token is one UD word | lemma accuracy ↑ | content-word accuracy, sentence exact, lemma count match |
| `cls.period_estimate` | 80 | reference (metadata) | semANT periodicals, psp.cz, Wikipedia; years masked; 7 period labels | accuracy ↑ | mean absolute bucket distance, macro-F1 |
| `tr.translate` | 60 | reference (WMT) | 30 en→cs and 30 cs→en passages of 3–8 lines, original-language sources only | chrF ↑ (mean sentence chrF) | corpus chrF, lines kept, output language; optional judge |
| `sum.abstractive` | 30 | judge | 12 Wikipedia, 9 Wikisource, 9 semANT OCR passages (180–500 words); three-sentence summary | judge metrics side by side, not ranked: no unsupported claim ↑, no omission ↑, omissions ↓ | claim precision, hallucination rate, language errors, sentence-count constraint, length in words |
| `hist.modernize` | 30 | judge | Wikisource 1800–1944 passages; light modernization | judge metrics side by side, not ranked: no meaning change ↑, no archaism left ↑, archaisms ↓, unnecessary changes ↓ | language errors, numbers kept, length ratio, copied input, changed characters |

Totals:
* **590 main cases**:
  * 260 historical (before 1945), 313 contemporary (from 1990), 17 from 1945–1989;
  * 155 in the OCR slice (real OCR input, or synthetic OCR noise).
* **155 format variants**, a paired subset described under
  [Format robustness](#output-formats-parsing-and-format-compliance).
* 462 source documents from 388 split components.

Two task families are not selected for bench-0.1: tasks that need silver references (extraction,
retrieval, semantics) and tasks without a fixed reference. They are planned for bench-0.2. The
rest of the catalogue can use the same tools later.

### How cases are built

`uv run czech-bench build` reads the spec and the dataset and writes cases.

* **Sources.** Documents come from the v0.2 `test` split, plus WMT documents from every split,
  since WMT is benchmark-only (`resources.yaml#dataset.training_exclusions`). The splits are not
  rebuilt. The manifest records the dataset `build.json` hash.
* **Determinism.** Every random choice is
  `stable_unit(seed, task, document id, purpose)`: the passage start, the noise level, the
  shuffle, the corruption. The same spec, dataset and catalogue always give the same cases. The
  build refuses to overwrite a built version without `--force`.
* **Quotas and component cap.** Documents are taken in hash order until each stratum's quota is
  filled. A stratum is a period, a source kind or a translation direction. At most two cases per
  task come from one split component (`max_per_component`). The cap is needed because the test
  split is small for the oldest periods: for 1850–1899 it has 234 Wikisource documents but only
  38 components.
* **Passages.**
  * Consecutive paragraphs (or lines for OCR) within the word range.
  * They must pass a cleanliness filter: letters ≥ 75 % of characters, no markup or URL
    remnants, and the passage looks Czech.
* **Corruptions** (`corrupt.py`):
  * **OCR noise.** Character confusions are weighted from the alignment of 123 semANT OCR
    excerpts with their Wikisource transcriptions in the *train* split
    (`czech-bench ocr-stats`). The weights cover:
    * lost diacritics (the most frequent error);
    * glyph confusions (rn/m, li/h, c/e, n/u, l/1 …);
    * dropped and doubled letters, stray punctuation, split and glued words.

    Edition differences in that data (quotation marks, s/z) are excluded.
  * **Spelling errors.** These are rule-based: i/y after the ambiguous consonants, mě/mně,
    bě/bje, ú/ů, s-/z- prefixes, doubled or dropped letters, keyboard typos. A misspelling that
    is itself a word of the training split (≥ 2 occurrences) is rejected, so that the reference
    is unambiguous.
  * **Layout.** Line-end hyphenation uses Czech patterns (pyphen). Words that contain a real
    hyphen are never split.
* **No-change controls**, as the catalogue requires for each task (the case counts come from the
  hash draw at the spec's share):
  * 10 already-correct OCR inputs;
  * 9 passages without spelling errors;
  * 2 texts that already have diacritics;
  * 4 texts without layout artefacts.
* **Reordering.** Item ids are letters assigned in presentation order, so they carry no
  information. The shuffle is never the identity and keeps at most half of the items in place.
* **Lemmatization.** These cases are UD annotation in UD convention: negation and degree are
  removed, so `nejlepší → dobrý`. The instruction states this, using the catalogue seed that
  defines the convention plus one sentence about negation. Sentences are excluded if they contain
  multiword tokens or the CAC placeholders (`#`, `*`).
* **Period estimation.** Only documents whose year dates the *language* of the text are used:
  * semANT periodicals, which are first editions;
  * semANT monographs before 1850, needed for the oldest buckets;
  * psp.cz session records;
  * Wikipedia as the contemporary control.

  Years and dates, including Roman-numeral years, are masked.
* **Translation.** Lines of a WMT document are aligned, so a passage of consecutive lines has
  its human reference. Directions use only documents written originally in the source language;
  WMT has no German originals, so de→cs is not included.

### Prompts

Each case is one user message, with no system prompt:

```
<instruction core> <format clause of the rendering>

Text:            (or "Úseky:" with "[A] …" lines for item tasks)
<input>
```

* **The core** is a catalogue instruction seed. Where the held-out seed fits the configuration,
  it is used: 430 of 590 cases use a held-out seed, which training generation never uses.
  Otherwise the core is the best-fitting seed, possibly with one appended sentence (e.g. "keep
  the line breaks"). Every stated constraint holds for the reference, and no reference property
  that the instruction does not ask for is scored.
* **The format clause** comes from `tasks/representations.yaml`.
* **`max_output_tokens`** is a generous limit for non-reasoning runs, derived from the expected
  output in the case's own rendering (`cases.output_budget`): reference length / 1.2 characters
  per token + 32, rounded up to 16 (judge tasks: 512 for a summary; the input length times the
  maximum length ratio for modernization). Czech references take at least ~2.0 characters per
  token in the Qwen3.5 and Gemma-4 tokenizers, so every reference fits with ≥ 1.6× headroom; in
  bench-0.1 the longest reference uses 57 % of its budget
  (`czech-bench check-budgets --tokenizer tokenizer.json` checks any tokenizer). Reasoning runs
  need more; the runner (#5) decides.

## Output formats, parsing and format compliance

The catalogue renderers and format checks from #3 are reused unchanged. One renderer gap found
here was fixed in #3's `render.py`: `inline_corrections` cannot mark an original that contains
`"` or `<`, so it now raises `NotDetermined` for such edits.

* **Default rendering.** Each task is evaluated in its most natural rendering, which is the
  catalogue default.
* **Parsers** (`parse.py`) map every supported rendering back to one canonical prediction, so the
  same reference and metric apply to every rendering:
  * id list, JSON ids, reordered text and tagged items all become `{"order": [...]}`. Reordered
    text is segmented into complete, non-overlapping items, each used once, separated only by
    whitespace (lenient: also list markers such as `1.` or `-`). Extra text makes the output
    unparsable even in lenient mode, and an output that splits into the items in two different
    orders is rejected as ambiguous, so an item contained in another ("Je to tak." in "Řekl: Je
    to tak.") cannot produce a wrong order;
  * lemmatized text, word/lemma pairs and JSON tokens all become `{"lemmas": [...]}`. The cases
    are built so that every whitespace token of the source holds exactly one UD word
    (punctuation aside), so all three renderings have the same evaluation units and the paired
    comparison is like for like;
  * corrected text and inline corrections both become `{"text": ...}`;
  * a label and `{"kategorie": ...}` both become `{"labels": [...]}`.
* **Format robustness (paired subset).** For 20 cases of a task (15 for translation), the same
  input, target and instruction core are rendered in other renderings: 155 variants in total.

  | task | default rendering | other renderings |
  |---|---|---|
  | reorder | id sequence | JSON ids, reordered text, tagged items |
  | lemmatize | lemmatized text | JSON tokens, word/lemma |
  | period | label | JSON |
  | diacritics | corrected text | inline corrections |
  | translation | plain text | JSON wrapper |

  * Only renderings that can express the case losslessly are used.
  * `ordering.tagged_items` is a held-out rendering (`heldout_format` slice).
  * The report compares each rendering with the same cases in the default rendering.

### Handling of invalid outputs

This protocol is fixed before any comparison:

1. **Format compliance** is reported on its own:
   * `check_output` for the rendering, with the case input as context: valid JSON and keys,
     permutation of the given ids, labels from the set, the source unchanged around markup,
     non-empty output, plausible length;
   * plus the parser.

   A missing output or a failed request counts as invalid.
2. **Strict score (primary).** An invalid output is scored as an empty answer: CER and WER 1,
   accuracy 0, no edits, no order, chrF 0. Invalid outputs are never dropped from the
   denominator and never repaired.
3. **Lenient score (diagnostic).** The output is parsed after removing a Markdown code fence,
   surrounding quotes or a label's final period, and then scored whatever the format check said.
   The strict–lenient gap shows how much of a model's loss is formatting.
4. **Instruction constraints** are reported as compliance rates, separate from the format:
   * lines kept and output language (translation);
   * three sentences and Czech (summary);
   * numbers kept and length ratio 0.7–1.4 (modernization).
5. **Soft warnings** are counted but are not errors: a conversational preamble is one.

## Metrics

Every per-case metric is a pair (numerator, denominator), and a task score is
Σ numerators / Σ denominators.
* **Error rates and edit counts** are micro-averaged.
* **Accuracies over cases** are macro-averaged, with denominator 1 per case.
* **Uncertainty.** Every primary metric gets a 95 % percentile bootstrap interval over cases
  (1,000 resamples, seed 0).

| metric | definition |
|---|---|
| CER, WER | Levenshtein distance between output and reference (characters, or whitespace tokens) divided by reference length. Only NFC normalization and trailing whitespace removal are applied; case, punctuation and line breaks count. Values can exceed 1. Input CER is the same against the uncorrected input, and error reduction = 1 − CER / input CER. |
| edits (P, R, F0.5) | Whitespace-token edits of the source towards the reference and towards the output (`corrupt.word_edits`; adjacent token substitutions are separate edits, splits and merges one edit). A predicted edit is correct if span *and* replacement match (ERRANT-style); detection needs only the span. With no edits proposed, precision = 1 and F0.5 = 0 if any were due. |
| false change | No-change controls only: the share of outputs that differ from the input. |
| word accuracy | Reference tokens reproduced at their aligned position (Levenshtein alignment of token sequences) / reference tokens. The diacritics variant counts only tokens that contain diacritics. |
| pairwise order accuracy | Share of item pairs in the right relative order = (Kendall τ + 1) / 2. Exact permutation, adjacent pairs, first and last item are secondary. A non-permutation scores 0. |
| lemma accuracy | Case-insensitive match per word, ignoring leading and trailing punctuation of the lemma, aligned by position (or by sequence alignment if the word count differs). The unit is the UD word without punctuation, which is also the whitespace token of the source (see above). Sentence exact needs every lemma right *and* no extra lemmas; `count_match` reports the latter alone. The PDT lemmas `můj`/`tvůj` of the possessives náš/váš also accept `náš`/`váš`, and `léta` also accepts `rok`. Content-word accuracy uses NOUN, PROPN, VERB, ADJ, ADV, NUM. |
| period | Accuracy. Mean absolute distance in buckets, where an invalid label counts as the maximum distance 6. Macro-F1 over the 7 labels. |
| chrF | sacrebleu chrF2 (character 6-grams, β = 2): mean sentence-level per case (primary, bootstrappable) and corpus-level. Each direction is reported separately in the breakdown. |

## LLM-as-a-judge

Used for `sum.abstractive` and `hist.modernize`, and optionally for `tr.translate`
(`czech-bench judge-requests --tasks ...`). Translation is scored by chrF against the WMT
reference; the translation judge is off by default, did not pass the acceptance test (see the
validation run below) and its metrics never enter the mean rank. The prompts are in `judge.py`. They use an English
evaluator instruction with the Czech texts, temperature 0, and ask for a JSON object.

| judge | annotation | metrics |
|---|---|---|
| `summary_faithfulness` | every atomic claim of the summary: supported / unsupported / contradicted / not assessable, with a source quotation; omitted main points with quotations; language errors with summary quotations | share with no unsupported or contradicted claim, share with no omitted main point, omissions per summary, hallucination rate, language errors per 100 words; also claim precision, contradiction rate |
| `modernization` | meaning errors (changed / omitted / added) with source and output quotations; archaic forms left; changes beyond the light degree; language errors | share without a meaning error, share without a remaining archaism, archaisms per 100 words, unnecessary changes, language errors per 100 words |
| `translation_adequacy` | mistranslation, omission, addition, named entity or number, fluency; major or minor; quotations | share without a major error, major and all errors per 100 words |

**No single judge metric ranks a model.** A short but true summary is faithful, and a copied
historical text keeps its meaning. The key metrics of each judge (`judge.KEY_METRICS`) are shown
side by side with the constraint compliance (sentence count, output language, numbers kept,
length ratio) and automatic indicators of doing too little (`copied_input` and `changed_chars`
for modernization, length in words for summaries). Judge tasks are not part of the mean rank.

Rules:
* **Completeness and precision are separate.** Short or empty answers are therefore not
  rewarded: omissions are counted, and an invalid output is not judged and counts as a failure
  in the binary metrics (`no unsupported claim`, `no omission`, `no meaning change`, ...). The
  count metrics are averaged over the judged outputs; the number of invalid outputs is shown
  next to them.
* **Quotations are checked.** A quotation must occur in the source or output, up to whitespace
  and case. The share found (`judge_quotes_found`, `supported_evidence_found`) is reported as a
  judge-quality signal.
* **Strict judgement validation** (`parse_judgement`). A judgement is invalid if it is not a
  JSON object, lacks any of the judge's lists (an empty object is *not* "no errors"), has an
  item that is not an object, a missing or empty text field, a value outside its enum, or a
  missing required quotation (e.g. the evidence of a supported or contradicted claim, the source
  side of a changed or omitted passage). Only quotations that the schema makes optional (the
  source of an added passage, the output of an omission) may be null.
* **Invalid or missing judgements** are counted per task (`judge_invalid`, `judge_missing`, next
  to `candidate_invalid` for invalid model outputs), never scored as "no errors" and never
  silently dropped: `judge-score --retry-out` writes the requests to re-run. A task's judge
  result is `complete` only when every valid output has a valid judgement; reports mark
  incomplete results and the comparison does not show them.
* **Judge configuration.** The judgement records carry the judge `model`, `provider` and
  `settings` (reasoning effort, ...) as the runner writes them; `judge-score` stores them with a
  hash of the judge prompts. Judge metrics of two results are compared only if both match.
* **Judge independence.** The judge must not be one of the evaluated models, and should not be
  from the same model family. The judge model, its version and its settings are recorded with
  the results.
* **Favouritism check.** In #6, a second judge from another family re-judges a fixed subset; the
  agreement and any bias towards one model family are reported.

### Judge validation

Before a judge is used, it must pass a fixed acceptance test
(`czech-bench judge-validation`, 584 requests: every judge case gives an unperturbed control and
one output per perturbation kind its text allows, 12–60 per judge and kind). Each request is a
known-good output with one injected error, or the control:

* **Known-good outputs:**
  * the first three source sentences, as a summary;
  * the unchanged source, for modernization;
  * the WMT reference, for translation.
* **Injected errors:** a changed number, an inserted negation, a swapped name, a sentence from
  another document, or a dropped sentence.

Each request records **where** the error is: its span in the output, the corresponding span in
the source (the replaced number, name or word, the dropped sentence or line) and, for summaries,
the perturbed sentence and inserted token. An error counts as **detected** only if the judge
reports an item of the expected category at that place: an output quotation overlapping the
error, a source quotation overlapping its counterpart, or (summary claims, which are
paraphrases) a claim containing the inserted number or name, or made mostly of the words of the
perturbed sentence. Reporting some other error of the right category is not a detection; that
rate is shown as `category_hit_rate` for diagnosis only.

`czech-bench judge-validation-report` reports counts and rates per judge, task and
perturbation, the false-alarm rate on controls, the invalid-judgement rate (strict validation as
above) and the judge configuration. Initial acceptance (a sanity check; the sample is not meant
for precise estimates):
* detection ≥ 0.8 for every perturbation kind;
* false alarm ≤ 0.2;
* fewer than 2 % invalid judgements.

The report also gives, per judge, the **located false alarm** (a diagnostic, not a criterion): how
often the judgement of the unperturbed control already reports an alarm-category error at the
places where a number, negation or name swap is later injected. Unlike the whole-output false
alarm, it does not assume that the rest of the known-good output is free of errors.

### Judge validation run (2026-12-21)

All 584 requests of bench-0.2 (identical to bench-0.1 for these tasks) went to the two configured
judges: `openai/gpt-6.2-sol`, reasoning effort medium (primary), and `google/gemini-3.8-flash`,
reasoning effort low (secondary). Every request was answered `ok`. The run took four rounds:
round 1 exposed a bug and a prompt problem, and rounds 2–4 re-ran only the requests whose
contents changed. Total cost: $12.69 (Sol) and $1.79 (Gemini). The committed summary is
`benchmark/bench-0.2/judge_validation.json`. It holds rates, configurations and hashes, no texts.

| judge | Sol: detection | Sol: false alarm (located) | Sol: invalid | Sol | Gemini: detection | Gemini: false alarm (located) | Gemini: invalid | Gemini |
|---|---|---|---|---|---|---|---|---|
| summary | 0.83–1.00 | 0.03 (0.04) | 0 % | ✅ | 0.84–1.00 | 0.03 (0) | 0.9 % | ✅ |
| modernization | 0.96–1.00 | 0 (0) | 0 % | ✅ | 0.96–1.00 | 0 (0) | 0 % | ✅ |
| translation | 0.95–1.00 | **0.93** (0.10) | 0 % | ❌ | 0.92–1.00 | **0.30** (0.03) | 0 % | ❌ |

* **Sol is the primary judge** for summaries and modernization, the two tasks scored by a judge.
  Gemini, which also passes both, serves for the favouritism check. Its one invalid judgement
  uses an off-schema error type; `judge-score --retry-out` re-runs such judgements.
* **Fixes found by the run.**
  * The dropped-sentence perturbation left the sentence's final period behind (". ") and, for a
    quoted sentence, its opening quotation mark. Both judges reported the stray period, and their
    quotation "." failed validation: 12 of 25 modernization judgements per judge were invalid.
    The perturbation now removes the whole sentence with its quotation marks and punctuation.
  * The judgement parser rejected any quotation of punctuation alone ("." , "“", an OCR run of
    dots). These were genuine quotations of stray punctuation and caused almost all remaining
    invalid judgements. They are now valid; an empty or whitespace-only quotation is still
    invalid.
  * The translation prompt defined "major" only as "changes or loses information". It now means
    that a reader learns a different or incomplete fact. It also lists what is not an error:
    translated institution names, paraphrase, a changed sentence structure, a subject made explicit,
    and small losses of nuance. Detection was unchanged; Sol's whole-output false alarm fell only
    from 1.00 to 0.93.
* **Translation: the controls are not clean.** In 24 controls whose flags were read, about 14 WMT
  references contain a genuine major error by the prompt's definition. Examples: "Sabre deals
  with this problem" for "should deal with"; "the Commission is introducing bans" for "is
  considering"; "odvolací komise" (appeals committee) translated as "disciplinary committee",
  which both judges flag; a misspelled name. Sol also over-flags some legitimate choices. The
  whole-output criterion (false alarm ≤ 0.2) therefore cannot separate judge errors from reference
  errors. The located false alarm (0.10 and 0.03) suggests the judges are specific at the injected
  places, but it is not the acceptance criterion, so the translation judge stays **not accepted**
  and off by default. With Sol, "share without a major error" would be close to 0 for any model.
  Before using it, validate it against a hand-checked clean subset of references.
* **chrF caveat.** The same reference errors also add noise to chrF: copying a reference error
  is rewarded, and a correct alternative is penalized.

In addition, a sample of judgements of real model outputs is read (`judge-score --inspect
sample.md`, 10 per run by default; about 30 in #6).

## Reporting

`czech-bench score` writes per-task results and prints a Markdown report. `czech-bench report`
with several result files gives the model comparison. Each report contains:

* the strict primary metric with its 95 % CI, the lenient score, format-valid %, constraint
  compliance and secondary metrics;
* breakdowns by period group (historical / 1945–1989 / contemporary), OCR slice, input kind,
  noise level and translation direction;
* format robustness on the paired subset;
* the most frequent format errors;
* inference cost from the prediction records: prompt, completion and reasoning tokens,
  latency, output length.

Incompatible raw metrics (CER, accuracy, chrF, judge rates) are never averaged. Comparisons
(`czech-bench report a.json b.json ...`) are fair by construction:
* only results of the same benchmark version are compared (otherwise an error);
* a task is compared only if every result was scored on identical cases (`case_sets`: a hash of
  the scored cases per task, recorded by `score`); the other tasks are listed as not compared;
* the only cross-task summary is the **mean rank** over the reference-based tasks compared, by
  strict primary metric, with the tasks it covers stated; the per-task scores remain the main
  result;
* strict and lenient scores are separate tables; only strict is ranked;
* judge tasks are shown metric by metric, not ranked, and only for complete judgements with the
  same judge configuration.

Judge metrics are merged into a result file with `judge-score --results`, which refuses a result
file scored from other predictions (`predictions_sha256`) or other cases (`case_sets`). Results
with mixed judge runs are not compared.

Baselines that check the scorer (`czech-bench baseline`):

* `oracle`, the rendered reference: 100 % format-valid and perfect on every task and rendering;
* `copy`, the least-effort answer (input unchanged, ids in presented order, the latest period
  label), which gives the floor:

| task | copy baseline (primary) |
|---|---|
| ocr_correct | CER 0.043 (the input CER) |
| diacritics | word accuracy 0.544 |
| spelling | edit F0.5 0 |
| whitespace | WER 0.100 |
| reorder | pairwise 0.522 (exact 0) |
| lemmatize | lemma accuracy 0.488 |
| period | accuracy 0.175 |
| translate | chrF 23.2 (wrong output language) |

## Versioning, freezing and exclusions

* **Contents of a version.** A benchmark version is fixed by:
  * its spec;
  * the dataset version (v0.2, with its splits as built; they are not rebuilt or resplit);
  * the catalogue (instruction seeds and format clauses).

  The manifest records the hashes of all three, the cases file hash and a hash per case.
* **Changes.** Changing any of them requires a new version. bench-0.1 is frozen. bench-0.2 is
  frozen once its silver references are frozen and built; its manifest also records the hash of
  the included bench-0.1 spec and of the frozen silver references.
* **Fixed subsets.** An experiment may use a documented fixed subset (`--tasks`, main cases
  only, or main + format variants) without changing the method.
* **Exclusions for training generation (#7–#9).** `exclusions.json` lists the benchmark
  documents and their split components. Generation must not use any of the following as main
  input, candidate, distractor or demonstration:
  * the whole `test` split;
  * all WMT documents, whatever their split;
  * every listed component.

  All benchmark documents are in `test` or WMT, so the component list adds nothing today. It is
  there for later versions that might draw on other material.

## Workflow

```bash
uv run czech-bench build                                   # cases, manifest, exclusions (once per version)
uv run czech-bench requests --out run/requests.jsonl       # main cases; --all adds the format variants
# ... run the requests with the inference runner (#5): {id, output, usage, latency_s} per line ...
uv run czech-bench score run/predictions.jsonl --out run/results.json --per-case run/cases.jsonl
uv run czech-bench judge-requests run/predictions.jsonl --out run/judge_requests.jsonl --model <name>
# ... run the judge requests with the judge model ...
uv run czech-bench judge-score run/predictions.jsonl run/judgements.jsonl --results run/results.json \
    --retry-out run/judge_retry.jsonl --inspect run/judge_sample.md   # re-run the retries until complete
uv run czech-bench report run/results.json other/results.json   # model comparison

uv run czech-bench judge-validation --out judge/validation.jsonl          # judge acceptance test
uv run czech-bench judge-validation-report judge/validation.jsonl judge/answers.jsonl
uv run czech-bench baseline --kind oracle --all --out oracle.jsonl        # scorer self-check
uv run --with tokenizers czech-bench check-budgets --tokenizer path/to/tokenizer.json
```

## bench-0.2: silver references

bench-0.1 is correction-heavy and lacks the core semANT application tasks: finding entities,
judging and ordering search results, locating the relevant part of a page, answering from
supplied passages and checking claims. bench-0.2 adds them, with 30–60 cases per task. It
includes every bench-0.1 case unchanged (`include: benchmark.yaml`; only the version label
differs), so results of the two versions on the bench-0.1 tasks are directly comparable.

| task | cases | input | default rendering | primary metric | other metrics | format variants |
|---|---:|---|---|---|---|---|
| `ext.ner` | 60 (20 contemporary, 20 historical, 20 OCR) | passage of 40–150 words, line breaks kept for OCR | `osoba: Karel Čapek` lines | typed mention F1 (exact) ↑ | precision, recall, overlap F1, untyped F1, correct empty answer | JSON records, inline tags (15 each) |
| `ret.relevance_classify` | 40 (15 / 10 / 15) | query + 3–5 candidate passages | `A: relevantní` lines | macro-F1 over the 3 grades ↑ | graded and binary item accuracy | – |
| `ret.rerank` | 40 (15 / 10 / 15) | query + 4–6 candidate passages with ≥ 2 different grades | id list | nDCG ↑ | nDCG@3, pairwise accuracy, top-1 relevant | JSON ids (15) |
| `ret.relevant_span_highlight` | 40 (34 with relevant sentences, 6 without; mostly OCR) | query + passage of 60–200 words | relevant sentences, one per line | character F1 ↑ (cases with a relevant sentence) | precision, recall, IoU, correct "Žádné" | – |
| `ret.grounded_answer` | 50 (40 answerable, 10 not) | question + 2–3 passages (source + retrieved) | short answer or „V textu není uvedeno.“ | QA score ↑ (answer token F1, or 1 for a correct refusal) | exact answer, refusals of answerable, false answers to unanswerable, evidence F1 (JSON) | JSON with quotations (15) |
| `sem.claim_verify` | 45 (15 per verdict) | claim + 1–2 passages | verdict + quotations | verdict macro-F1 ↑ | accuracy, evidence F1 | JSON (15) |

### How the references are made

Two annotators, configured in the spec: **primary** `openai/gpt-6.2-sol` and **secondary**
`google/gemini-3.8-flash` through OpenRouter, run with the runner configs
`configs/inference/openrouter_{primary,secondary}.yaml`. Neither may be an evaluated teacher
candidate. Their prompts (English instructions, Czech texts, JSON answers) are in `silver.py`.

| task | draft (primary, unless stated) | check (blind) | kept when | not scored |
|---|---|---|---|---|
| NER | both annotators annotate the passage independently | the primary resolves the mentions they disagree on: a type, „žádný“ or „nejisté“ | at most 2 mentions „nejisté“ | „nejisté“ mentions (neither required nor penalized) |
| relevance, rerank | a search query (keywords or a question, alternating) for a seed passage, with the sentence that answers it | both grade every query–candidate pair separately (relevantní / částečně / nerelevantní) | both grade the seed passage relevantní; ≥ 3 (4 for rerank) candidates graded alike; rerank: ≥ 2 grades | candidates graded differently are removed |
| highlight | a query for a chosen target sentence of the passage | both mark the relevant sentences (numbered) | both mark the target sentence; ≤ 1 sentence marked by one only. Items without a relevant sentence: the query of another document (fixed at selection), and neither marks anything | a sentence marked by one annotator only |
| grounded QA | a question with a short answer span, accepted answer forms and the evidence; or (25 %) a question about an entity of the passage whose answer it does not give | the secondary answers from the passages and quotes its evidence | answerable: the blind answer is one of the accepted forms (`answers_match`, below) and each of its words is in its own quotations; unanswerable: blind answer null | – |
| claims | a claim of a given verdict (supported paraphrase, one-detail change, unstated fact) with its evidence sentence | the secondary verifies it from the passages and quotes its evidence | the blind verdict is the intended one (its evidence may differ from the primary's) | – |

**Which answers are used.** Every answer is checked before it is used. An answer that fails any
check is never read as an empty annotation: its request goes into the next round, and if it
never passes, the item is dropped.

1. **Current request.** The `request_sha256` that `czech-infer export` records must equal the
   hash of the request as generated from the current drafts. When a draft changes (a retry, a
   new query), the check requests built from it change under the same ids; their old answers
   are `stale` and the checks are run again. This also covers the candidates and passages
   assembled from the draft.
2. **Completed.** `status: ok`. A `truncated` or `failed` answer is never used, even if its
   text parses.
3. **The configured annotator.** `model` and `provider` of the role. The model that actually
   answered (`response_model`) must be that model or a dated alias of it. Otherwise the answer
   is `wrong_annotator` or `model_substituted`.
4. **Valid.** JSON of the required shape and labels from the set. Quotations must be verbatim in
   the text or in the passage they name. The blind checks must contain the `answer`/`verdict`
   field; they must quote evidence for an answer and for podporováno/vyvráceno, and quote none
   for null and for nedostatek informací.

Among acceptable answers to one request, the one from the latest round wins (the round is the
`round<N>` of the result file name, then the file, then the line). An invalid retry therefore
never replaces an earlier valid answer, and a valid retry always replaces an invalid one,
whatever the order of the files. Each frozen item records the answers it uses: request id,
round, actual model, upstream provider and config fingerprint. `stats.json` lists the distinct
annotator configurations and settings.

**QA agreement** (`answers_match`) is normalized exact matching, not token F1:

* the same number of words;
* numbers identical;
* other words identical, or differing only in their ending: at least 4 letters, a common stem
  of at least 3 letters, and at most 2 letters different at the end. So Praha / Prahy / Praze
  and Karel Čapek / Karla Čapka match;
* leading prepositions and "roku" are ignored.

"15. května 1920" / "15. května 1921" and "Karel Čapek" / "Josef Čapek" do not match. An item
whose match is less clear is dropped rather than accepted.

* **Candidates and passages** come from all test-split passages of the same stratum (15,099 passages of 40–120 words). The candidates, shuffled, are:
  * the seed passage;
  * its two nearest neighbours in the same document: the same subject, usually without the answer, which makes them the main source of „částečně relevantní“;
  * BM25 passages of other split components, retrieved by the query alone (its subject) and then by the query with the answer sentence;
  * a random passage only if too few were found.

  In the pilot, the first version (one random passage of the document, retrieval on query + answer, one random passage) gave almost only clearly irrelevant candidates (1 „částečně“ in 12 items). The grades define „částečně relevantní“ as the same specific subject without the requested information (or with only part of it), and „nerelevantní“ as another subject. The evaluated models get the same definition.

  Further notes: NER passages keep their OCR line breaks; an item with a mention across a line break is dropped (6 of 88), because a line-per-mention answer cannot write it verbatim. Line breaks of OCR passages for the other tasks are removed (hyphenated line ends joined) because candidates are shown one per line. Highlight passages with a repeated sentence are not selected (an answer listing sentences could not say which one it means).
* **Agreement and coverage** (`stats.json`, committed in `silver.json`):
  * agreement: NER mentions before adjudication, grades, sentences, blind QA (answerable and unanswerable), claims per verdict;
  * the reasons items were dropped;
  * drafted / kept / selected items per stratum and kind, and the shortfall against each quota;
  * coverage of the selected items: NER types, the relevance grade distribution (particularly částečně relevantní), answerable and unanswerable counts, the position of the source passage;
  * requests, accepted answers, problems, tokens and cost per request kind.

  Agreement is a diagnostic of reference reliability, not a model metric, and no minimum is required. Dropping disagreements favours easier cases, so the coverage numbers show what is left. A quota that cannot be filled is left short: a slightly smaller reliable task is preferable to dubious references. The build warns, and the manifest records the cases actually built.
* **Spot check.** `review.md` lists, per task, the first 8 items the benchmark is built from, in build order. A wrong item is rejected in the spec (`silver.rejected: {<item_id>: <reason>}`, committed and covered by the spec hash). The build then takes the next frozen item, which then appears in `review.md` to be read too. A systematic problem leads to a prompt change and a re-run instead. The disagreement rules already remove the items on which the two models differ, so the spot check looks for errors that both models make.
* **Scoring.**
  * NER mentions and highlighted sentences are compared by text, not position, so all renderings of a case get the same metric. A list cannot say which occurrence of a repeated string it means.
  * Mention sets are case-insensitive and whitespace-normalized. Overlap F1 accepts a mention that contains, or is contained in, a gold mention of the same type (one-to-one). A malformed record, such as a type that is not a string, makes the output invalid; it never crashes the scorer.
  * Highlights are scored per character on the cases with a relevant sentence. The cases without one are scored by `empty_correct`, reported next to it.
  * In a ranking, a missing candidate gains nothing and loses every pair it is part of, in strict and lenient scoring alike. The ranking check requires every candidate (no cut-off).
  * An empty or invalid answer scores 0 everywhere.
  * A refusal is recognized strictly („V textu není uvedeno.“). The lenient diagnostic also accepts paraphrases such as „není uvedeno“.
* **Budgets.** An answer to a silver task may legitimately be longer than the silver one, so its `max_output_tokens` is at least 256. For span answers it is enough to list the whole text.
* **Copy baseline** (least-effort answers): NER „Žádné“, every candidate relevantní, the presented order, every sentence highlighted, always „V textu není uvedeno.“, always „nedostatek informací“.

### Workflow (annotation runs with the #5 runner)

The annotation runs in **rounds**. `silver-next` checks every exported result against the
current requests. It writes the requests of the next round: every current request without an
accepted answer, which means first the drafts, then the checks of the valid drafts, then
retries and stale checks. A round's requests are run with the runner into a **new run
directory** and exported to `silver/results/round<N>.<role>.jsonl`. The raw run directories
are kept elsewhere (`silver/runs/`). A new directory is needed because a run directory
counts `truncated` answers as done and refuses changed request contents. Only exported results
are read.

```bash
S=data/benchmark/bench-0.2/silver
uv run czech-bench silver-select                     # items.jsonl.gz (incl. ~30 pilot items covering every request kind)
uv run czech-bench silver-next --pilot               # -> $S/requests/round1.{primary,secondary}.jsonl.gz
for role in primary secondary; do                    # (a role without requests in this round is skipped)
  uv run czech-infer run --config configs/inference/openrouter_$role.yaml \
      --requests $S/requests/round1.$role.jsonl.gz --out $S/runs/round1.$role
  uv run czech-infer export $S/runs/round1.$role --requests $S/requests/round1.$role.jsonl.gz \
      --out $S/results/round1.$role.jsonl
done
uv run czech-bench silver-next --pilot               # status table (accepted, problems, tokens, cost per
                                                     # request kind) and round 2 (the pilot's checks); run it the same way
# inspect the pilot: answers, schema problems, truncation, actual models, tokens and cost; adjust the
# runner configs if needed (a changed config gives other settings: start again from round 1)
uv run czech-bench silver-next                       # round 3: all remaining drafts; then round 4: their checks;
                                                     # then retries, until it reports nothing to run
uv run czech-bench silver-freeze                     # frozen.jsonl.gz, stats.json, review.md, benchmark/bench-0.2/silver.json
                                                     # (refuses while requests are unanswered; --final drops their items)
# read review.md; reject wrong items in the spec (silver.rejected), freeze again; then
uv run czech-bench build --spec configs/benchmark-0.2.yaml
```

The requests follow the benchmark request format: `id`, `messages`, `response_format`
(`json_object`), `temperature` 0 and `max_output_tokens` 2048, to which the runner config adds
room for reasoning. They also carry `role`, `annotator`, `item_id`, `task_id` and `stage` as
metadata. With the mock annotator on the real test split the run takes four rounds and 2,264
requests: 66 adjudications, 180 NER annotations, 1,392 grades, 130 queries, 56 highlight queries,
130 sentence markings, 90 questions and 90 blind answers, 75 claims and 75 blind verdicts.

### Annotation run (2026-12-21)

Both annotators ran through OpenRouter with the runner configs as committed:

* `openai/gpt-6.2-sol`, reasoning effort medium, upstream OpenAI, 1,251 answers;
* `google/gemini-3.8-flash`, reasoning effort low, upstream Google AI Studio, 1,034 answers.

Every answer came from the configured model. The total cost was $2.53.

* **Pilot (30 items, every request kind).** All answers were valid and none was truncated. All items were kept, but the relevance and rerank candidates were almost all clearly irrelevant: 1 „částečně relevantní“ in 12 items. The candidate selection and the grade definition were changed, which gave 9 in 7 of 12 items on the re-run. The changed grade requests became stale and were re-run automatically.
* **Full run.** Rounds 4–7. No answer was truncated or failed.
  * Two NER answers stayed invalid after retries: an entity split by a hyphenated OCR line break, and an entity not written verbatim. Their items were dropped (`--final`).
  * 430 items were frozen, counting the 6 NER items dropped after the spot check (see below), and every quota is filled.
* **Agreement.**
  * NER mentions 0.84 before adjudication;
  * relevance grades 0.88, rerank grades 0.93;
  * highlighted sentences 0.99;
  * blind QA 0.92 (answerable) and 1.00 (unanswerable);
  * claims 0.96 / 0.96 / 1.00 (supported / refuted / nei).
* **Coverage of the selected cases.**
  * NER: 303 mentions of all 7 types, mostly místo and osoba, and 15 cases without an entity.
  * Relevance: 118 nerelevantní, 39 relevantní and 23 částečně relevantní grades.
  * Rerank: 44 / 21 / 156 candidates of grade 2 / 1 / 0.
* **Spot check.** Of the 48 sampled items, 47 were correct. `ret.relevant_span_highlight/s042` was rejected because the OCR sentence split merged an advertisement fragment into the target sentence. The build check then found 6 NER items whose mentions cross an OCR line break; they are dropped (see above), and the review sample shows their replacements, which were read too.
* **Baselines on the built benchmark.** The correct answers score 1.000 on every task and format. An empty answer scores 0. The least-effort answers score: NER 0, relevance 0.12, rerank 0.64, highlight 0.32, QA 0.20, claims 0.17.

## Limitations

* **No real OCR pairs.** OCR correction uses synthetic noise only. The test split contains a
  single aligned real OCR/transcription pair, so real pairs need a dedicated alignment effort or
  a later version. Real OCR input does appear in period estimation and in summarization.
* **Reordering filter.** The catalogue's judge-based ambiguity filter for reordering is not
  applied; pairwise accuracy tolerates swaps of interchangeable sentences. Historical items are
  narrative prose, which keeps ambiguity low.
* **Period estimation sources.** The 2010+ bucket comes from Wikipedia only, which is born
  digital; every other bucket is OCR. OCR noise is therefore a partial shortcut for "not 2010+".
  The 1990–2009 bucket is OCR'd semANT periodicals, so OCR alone does not mean "old".
* **Bootstrap by case.** Cases from the same split component are resampled independently, which
  makes the intervals somewhat narrow where a component gives several cases (at most 2 per
  task). Resampling by component is planned.
* **Copy baseline.** The copy-input result is a baseline, not a guaranteed floor.
* **Few old documents.** The oldest periods have few test components: only 4 OCR-correction
  passages from before 1850, and 6 period cases from before 1800. Results for them are indicative only, and
  their CIs are wide.
* **Contemporary sources.** Contemporary inputs are mostly Wikipedia and UD (PDT news). BUT-LCC
  web text, whose paragraphs span several lines, rarely passes the passage selection.
* **Lemma conventions.** UD lemma conventions are partly arbitrary (pronoun lemmas, `léta`). The
  alternatives table and the content-word metric reduce, but do not remove, penalties for
  reasonable answers.
