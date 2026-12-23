# More teacher-generated catalogue tasks (#34)

Work group #34 of roadmap #33. It adds teacher generators for catalogue tasks that #23 did not
cover. The tasks, parameters, canonical types and renderers are the catalogue's own. The generators
reuse the #23 teacher path ([teacher_generation.md](teacher_generation.md)): versioned teacher
prompts, the #5 runner, the retry ledger and the common record validation. Student-facing
instructions come from the #24 presenter ([instructions.md](instructions.md)). Each task here has a
`tasks/presentation/tasks.yaml` entry and uses the catalogue's instruction seeds as cores; no
instruction pools have been generated for these tasks yet.

The code is in `czech_gen/teacher_ext/`, one module per sub-area, registered in
`czech_gen/registry.py`. `uv run czech-gen coverage` lists every generator's checks,
diagnostics and limitations.

**Validation policy (as in #23).**
- **Gates:** mechanically verifiable or explicitly requested constraints, with bounded retries
  (3 attempts) and feedback. Examples: schema, anchoring, edit classes, word limits, required
  numbers.
- **Trusted:** the teacher's semantic decisions.
- **Diagnostics:** proxies such as names missing from a shortened text are notes for the pilot
  analysis, never gates.
- **No per-record judge.**

## Supported tasks

| Task | Sampler → generator | Target and checks |
|---|---|---|
| `corr.ocr_correct` (route `teacher`, `input_kind: teacher`; optional, not in the initial production mix) | `real_ocr_passage` → `ocr_teacher_conservative` (configured); `ocr_teacher` for analysis only | text_edit on a real OCR passage. Each correction is checked as described in "Real OCR correction" below. |
| `corr.ocr_flag` (route `teacher`) | `real_ocr_passage` → `ocr_teacher` | The same target, rendered as flagged spans. |
| `hist.orthography_normalize` | `orthography_passage` → `orthography_teacher_conservative` (configured for the initial mix) or `orthography_teacher` | text_edit of the teacher's spelling changes, typed `graph`, `digraph`, `quantity`, `capitalization`, `word_separation` or `other`. The general generator keeps `other` edits with a note ("suspected lexical change"); the conservative route retries such an answer once and excludes the record if they remain. |
| `rw.shorten` | `shorten_passage` → `shorten_teacher` | text within `max_words`. The kept items are checked as far as they are mechanical. |
| `ext.keyphrases` | `generic_text` → `keyphrase_teacher` | Ranked spans: `k` verbatim phrases, anchored by code to their first occurrence. |
| `sum.keywords_generate` | `generic_text` → `keywords_teacher` | text_list of `n` generated keywords or topic labels, in importance order. |
| `cls.topic` | `topic_passage` → `topic_teacher` | labels from a drawn label set ending with `jiné`. The two label orders must agree. |
| `cls.custom_categories` | `category_items` → `categories_teacher` | per-paragraph labels. Each paragraph is labelled on its own in three category orders, and a majority decides. |
| `cls.genre_register` (dimension register, document_type) | `label_passage` → `genre_register_teacher` | labels from the label set; two runs must agree (see "Labels from two agreeing runs"). Dimension genre is deterministic, from metadata (docs/generation_deterministic.md). |
| `cls.sentiment_stance` (sentiment, emotion, rhetorical_intent) | `label_passage` → `sentiment_teacher` | labels from the dimension's catalogue label set; two runs must agree. |
| `cls.text_type` | `text_type_items` → `text_type_teacher` | per-paragraph labels; two runs must agree on every paragraph. |
| `gen.data_to_text` | `data_record` → `data_to_text_teacher` | text from one real catalogue record (Wikisource work, semANT item); code checks that every value is expressed and nothing is added (see "Text from a record"). |
| `gen.question_for_answer` | `answer_passage` → `question_teacher` | record {otazka, odpoved, distraktory}: the answer is a span chosen in code, the teacher writes the question (and distractors). |
| `sum.extractive` | `sentence_run` → `extractive_teacher` | item_selection of `k` sentence ids. The teacher writes a reference summary; code selects the sentences (a greedy ROUGE-2 + chrF oracle). |
| `sum.title` | `title_passage` → `title_teacher` | text: a title or annotation (all five kinds are generated). Gates on length, form, digits and script. |
| `sum.structured` | `structured_passage` → `structured_teacher` | text_list. Timelines are built and sorted in code from the teacher's (date as written, normalized date, event) triples. |
| `seg.topic_segment` (titles=generated) | `topic_sections` → `topic_titles_teacher` | segmentation of known sections (removed Wikisource headings or a synthetic multi-document page, see [generation_deterministic.md](generation_deterministic.md#document-segmentation-34)); the teacher writes one heading per section. titles none / original need no request. |
| `tr.constrained_translate` (cs → en / de) | `constrained_passage` → `constrained_translate_teacher` | text: a translation that keeps the constraint, checked in code (see "Translation on Czech originals" below). |
| `tr.translate` (pivot input) | `sentence_lines` → `translate` | text: 3–15 Czech sentences, one a line, translated with preserve=structure; the upstream of the two tasks below. |
| `tr.align` (`from_task: tr.translate`) | `pivot_align` → `pivot_alignment` | alignment of the Czech sentences with the translated lines after deterministic merges, splits, left-out units and a swap. No teacher call of its own. |
| `tr.crosslingual_summary` (`from_task: tr.translate`) | `pivot_summary` → `crosslingual_summary_teacher` | text: a Czech summary of the Czech original; the input is its translation. |
| `ext.custom_entities` | `custom_entities_passage` → `custom_entities_teacher` | spans labelled with 1-4 given categories (open categories or role constraints, drawn from an inventory), anchored by code; the teacher's rejected candidates are kept as hard negatives. |
| `ext.relations` | `relations_passage` → `relations_teacher` | records (subjekt, vztah, objekt) for a drawn relation set; both arguments verbatim, in text order. |
| `ext.events` | `events_passage` → `events_teacher` | records of the requested fields (udalost, datum, misto, ucastnici, vysledek, citace); verbatim citation, place and date checked in code. |
| `ext.coreference` | `coref_passage` → `coref_teacher` | spans (silver): every mention of a given entity (`zmínka`), or clusters E1, E2, ... of entities mentioned at least twice; offsets in code, maximal mention wins. |
| `ext.schema_records` | `schema_passage` → `schema_teacher` | records following a schema drawn per passage from 9 record kinds (field list, JSON object or table header); verbatim values anchored, normalized dates, numbers and places checked against their source expression. |
| `ext.quotations` | `quotation_passage` → `quotation_teacher` | records (citace, mluvci, typ). Direct quotations are found between quotation marks in code; the teacher decides speech vs. title and the speaker, and lists indirect quotations. |
| `rw.entity_replace` (route `teacher`, #58) | `person_passage` → `rename_teacher` | text_edit: the teacher lists the person's mentions (verbatim, occurrence, full name or surname, case); code inflects the new name from the explicit table and applies the edits. See "Renaming a person" below. |
| `rw.paraphrase` | `rewrite_passage` → `paraphrase_teacher` | text. Digit groups kept and none added; the `keep` expression and quotations verbatim; length ratio 0.75–1.35; a copy check (chrF ≤ 0.75 strong / 0.9 light, kept items left out). |
| `rw.simplify` | `rewrite_passage` → `simplify_teacher` | text for the audience. Digit groups kept and none added; length ratio 0.6–1.8; shorter mean sentence length when splitting is allowed. |
| `rw.register_transfer` (teacher registers) | `rewrite_passage` → `register_teacher` | text in formal / informal / journalistic / scientific / administrative register. Digit groups kept, length ratio 0.5–2.0. `standard_from_colloquial` is the deterministic route `colloquial_injection` ([generation_deterministic.md](generation_deterministic.md)). |
| `rw.speech_perspective` | `rewrite_passage` → `perspective_teacher` | text with one property changed. At least 60 % of the words kept in order (50 % for a narrator change); direct → indirect loses its quotation marks; ty → vy leaves no 2nd person singular forms. |
| `rw.expand_notes` (`from_task: ext.atomic_claims`) | `notes_from_claims` → `expand_notes_original` | The original passage, verbatim; the notes are the explicit claims of the passage's accepted claim annotation (#36). No further call. |
| `hist.archaism_explain` (mode `find_and_explain`) | `generic_text` → `archaism_teacher` | records (vyraz, vyznam) in text order. At most `max_items`; each expression anchored verbatim by code at word boundaries, at most 5 words, no overlaps; glosses of 1–12 words that do not repeat the expression; no foreign letters. An empty list is the "Žádné" case. |

### Real OCR correction (`corr.ocr_correct`, `corr.ocr_flag`, route `teacher`)

**Production decision (review of #39).** Synthetic OCR noise on clean text (#22) stays the main
source of OCR correction examples, supplemented by real OCR aligned to manual transcriptions
where available. This unverified real-OCR teacher route is optional and **not in the initial
production mix**. At most a small, inspected conservative subset (`ocr_teacher_conservative`,
the configured generator) may be added later, and it may be omitted entirely. The unrestricted
`ocr_teacher` stays available for analysis only. Unchanged records of either are not verified
clean OCR.

The catalogue's input kind (c) is real uncorrected OCR with a teacher target. It is used for OCR
pages that have no manual transcription to align to, which is most semANT pages.

**What the teacher is asked for.** The teacher sees the passage as numbered lines, with the
original layout. It lists the misread words, each as `{line, original, replacement}`. It does not
rewrite the text.

**How the code builds the target.**
1. **Anchoring.** Each correction is anchored to its line at word boundaries. A string repeated
   in a line needs an `occurrence` index. Offsets never come from the teacher.
2. **What a correction may be:**
   - one word;
   - two words joined into one, for a wrongly split word;
   - one word split into two, for a glued word.
3. **Gates (structural).** The anchoring above, no overlapping corrections, no letters of a
   script the passage does not use, and at most 30 % of the words changed.
4. **Diagnostics, not gates.** Recognition-error heuristics flag a correction, as a note
   `diagnostic: ...`, when:
   - it needs more than 2 character edits or more than a third of the word;
   - it changes letters of the older orthography (w, g, au; in a passage in that orthography
     also j and y), e.g. Gemma's `mauku` (bratrský for *mouku*) → `muku`;
   - the OCR form is a word form of the pool lexicon (`det.correction.lexicon`), i.e. at most a
     real-word error.

   These heuristics are imperfect: real-word OCR errors and misread w/g/au exist. So they do not
   decide the target in `ocr_teacher`, the unrestricted analysis generator.
   **Conservative route (`ocr_teacher_conservative`, configured).** The flags reject the
   correction, and the retry asks the teacher to leave those words. It is biased to light
   corrections and never corrects real-word errors.
5. **The target** is the input with the accepted edits. The layout, line breaks and hyphenation
   stay, and nothing is added, so missing or garbled text is never reconstructed. At most 30 % of
   the words may change.

**How the records stay apart from the other routes.**
- The records have `generation.route: teacher`, `method: teacher` and `input_kind: teacher`, plus
  the teacher's model and prompt hashes.
- They are silver. The synthetic and aligned_real records of #22 are known targets; these are not.
- A passage the teacher leaves unchanged is the teacher's judgement only. These no-op records are
  **not verified negatives** (verified clean OCR); the synthetic route stays the primary source.
- The noise level is unknown before the teacher answers, so `noise_level` is not set. The share of
  corrected characters is a note.

### Orthography normalization (`hist.orthography_normalize`)

The task changes historical spelling to current spelling, word by word. It keeps the period's
vocabulary, word forms and syntax; changing those is `hist.modernize`.

**The teacher's input and answer.** The teacher rewrites the passage. For the older orthography
(*bratrský pravopis*), the prompt lists its letter correspondences with examples.

**How the code builds the target.**
1. **Alignment.** The code aligns the rewritten words to the input words. A word split or merged
   by current spelling (`ne gen` → `nejen`) is one aligned run of up to 3 words a side.
2. **The teacher's changes are the edits.** The target is the input with every aligned change, so
   the layout is the input's. No change is dropped.
3. **Typing (a diagnostic).** An edit is typed by whether the old form can be rewritten into the
   new one letter by letter. Each letter must be:
   - kept;
   - given another vowel length mark (a/á, u/ú/ů);
   - an old print letter in its current form (ľ/l, ṡ/š, ċ/č);
   - or replaced by a listed correspondence (`CORRESPONDENCES`): w/v, g/j, j/í, j/ý, y/j, y/i,
     au/ou, ss/ſſ/š, cž/č, rž/ř, ie/í, ie/ě, ſ/s, ß/ss, cz/č, rz/ř, th/t, ph/f, s/z, c/k, =/-, and
     doubled consonants.

   Such edits are `graph`, `digraph`, `quantity` or `capitalization`; a split or merge is
   `word_separation`. Anything else (`jest` → `je`, `swýho` → `svého`, `Auřadu` → `Ouradu`) is
   typed `other`. The classes approximate Czech orthography; they are not an oracle, so they never
   remove individual edits.
4. **When an answer is rejected:**
   - structural gates: words were added or removed, other than a split or merged word; a
     rewritten run of more than 3 words, or a change across a line break;
   - **`other` edits: two policies (reviews of #39).** The classes are incomplete, so an
     `other` edit is a *suspected* change of the word or its form, not proof of one.
     - **General (`orthography_teacher`).** The edit stays in the target, typed `other`, with a
       note `diagnostic: suspected lexical change: ...`. Nothing is rejected or dropped, and a
       valid but unfamiliar spelling is never forced back to the original. Note that this route
       has no guard against a wholesale rewrite other than the structural gates.
     - **Conservative production route (`orthography_teacher_conservative`, configured for the
       initial mix).** An answer with `other` edits is retried once (`max_attempts: 2` in the
       config); the feedback lists them as suspected changes and asks to restore the word with
       only its spelling updated if it is one, or to keep a change that is spelling only. A record
       whose second answer still has `other` edits is rejected, i.e. excluded from the initial
       production set; its answers stay in the ledger for inspection. Some excluded edits may be
       valid spellings: this is a data-quality choice for the initial mix, not a judgement on each
       edit.
5. **Diagnostics.** For `bratrsky`, the old spellings left in the target (w, a final -au,
   consonant + j, ss) are a note, not a gate: such strings also occur in names (`Wagner`,
   `Strauss`) and foreign material.

**The `orthography` parameter follows from the passage.** A passage with at least 3 % of its
words written with w- or ending in -au is `bratrsky`. Otherwise the period decides:
`19th_century`, or `early_20th_century` for 1900–1944. A configured value only selects passages.

**Sources.** Wikisource transcriptions in v0.2 are almost all already in modern orthography. Of
the 1850–1899 transcriptions, 4,663 of 4,665 show no old orthography. Texts in the older
orthography come mainly from semANT OCR: 177 of 186 pre-1800 documents and 86 of 1850–1899.
These keep their OCR errors, because the task normalizes spelling only.

### Shortening (`rw.shorten`)

**How the sampler sets the parameters.**
- **`max_words`:** a catalogue value between 20 % and 60 % of the passage length.
- **Edge case:** for a share of the passages (`within_limit_share`), the limit is already met.
  The target is then the unchanged passage, made directly without a teacher request (the record
  has `attempts: 0` and a note).
- **`keep`:** always `main_message`, plus up to two kinds of items the passage has, each only if
  keeping all its items fits within 70 % of the limit (about 3 words a date, 2 a number or a
  name). Name- and date-rich passages are kept when the limit allows them.
- **Skipped passages:** those of mostly short lines, such as lists, references and categories.

**Gates:**
- at most `max_words` words, and at least half of it;
- `keep` dates or numbers: their digit groups appear in the output;
- no digit group that is not in the passage;
- no letters of another script.

The digit checks are lightweight proxies: a year can be a non-date, and a kept digit group does
not prove the date is kept.

**Not checked:** persons and places. There is no NER here, so this is a diagnostic note listing
the capitalized words that were lost.

### Keyphrases (`ext.keyphrases`)

**Selection.** The teacher selects `k` phrases, in importance order, as they are written in the
text. The code anchors each phrase to its first occurrence: exactly, else up to whitespace, which
covers no-break spaces and wrapped lines.

**Gates:**
- exactly `k` phrases;
- the length set by `phrase_length` (words: 1 word; phrases: 2–5 words; both: 1–5 words);
- no exact duplicates (after case and whitespace normalization).

**Line breaks.** A phrase may cross a plain line break (wrapped OCR or transcribed text); its span
keeps the break. The `span_list` rendering (one phrase per line) cannot show it, so the presenter
uses another supported rendering (`json_records`) for such a record. A phrase hyphenated at a line
end is refused.

**Diagnostics, not gates:** generic words (text, článek, informace, …), which can be the real
topic of a text about documents; and possible near-duplicates by a rough prefix stem, which also
pairs different words (`rada` / `radost`).

**Not generated:** the catalogue's UDPipe noun-phrase candidates. Any verbatim phrase is accepted.

### Keywords and topic labels (`sum.keywords_generate`)

The teacher writes `n` items in importance order:
- in the nominative and in contemporary spelling, also for historical and OCR text;
- lower case except proper names.

**Gates:**
- exactly `n` distinct items (after case and whitespace normalization);
- item length by `kind`: keywords 1–4 words, topic labels 2–5 words;
- no commas inside an item;
- no letters of another script.

**Diagnostics.** Generic words and possible near-duplicates, as for keyphrases; and, when more
than half of the items share no stem with the text, a note lists them. The prompt tells the
teacher that a bare name is not a topic label.

### Topic (`cls.topic`)

**Topic inventory.** The sampler draws the label set from 18 broad topics. Each topic has a
definition, an exclusion and keyword stems. The stems are only a hint of what the passage is
about; the labels come from the teacher.

**The label set** (`jiné` is always the last label):
- **Hinted** (`hint_share`, default 0.6, of passages with hint words): every hinted topic is
  offered, near-equal and multiple ones included, among random distractors. Multi-topic and
  ambiguous passages stay as they are.
- **Random** (the rest, and passages without hint words): a random set, independent of the hints.
- **Escape probe** (`escape_share`): no topic the text mentions is offered, so `jiné` is expected.
  A diagnostic notes when the teacher chose something else.

**Labelling.** One teacher call. Gates: labels from the set, exactly one in single mode, `jiné`
only alone. Label-order dependence is not a gate; it can be measured on a small optional sample.

**Not generated:** `hierarchical` and the metadata-mapped labels.

### User-defined categories (`cls.custom_categories`)

**Items.** 2–10 consecutive paragraphs of one non-fiction document.

**Categories.**
- **Topic categories:** 2–6 topics. In `hint_share` (default 0.75) of the instances the topics the
  paragraphs hint at are among them; the others are random. A set without hinted topics is still
  valid: the paragraphs then get `jiné`, or the teacher finds a fit the hints missed.
- **Content-type schema:** for news, periodical, web and administrative texts. The categories are
  zpráva o události, oznámení nebo výzva, názor nebo hodnocení and popis nebo výklad.
- **`definitions`** decides how the categories are written: names only, with definitions, or with
  definitions and exclusions.
- **`jiné`** is always available. **`nelze rozhodnout`** is available when `uncertain_label`
  offers it.

**Labelling.** One teacher call labels all the numbered paragraphs, as the student does. The
prompt shows the same information as the student's input; the source genre is not shown. Gates:
every paragraph labelled exactly once, labels from the set, single vs multi label, `jiné` and
`nelze rozhodnout` only alone.

**Presentation.** The categories are given text and fill the cores' `{categories}`
(`input_placeholders` in `tasks/presentation/tasks.yaml`).

### Labels from two agreeing runs (`cls.genre_register`, `cls.sentiment_stance`, `cls.text_type`)

Code: `czech_gen/teacher_ext/agreement.py`; run config `configs/generation/teacher_ext_labels.yaml`.

**Inputs.** A clean passage (`label_span`: whole paragraphs, no heading-only first line, no
Wikipedia apparatus or separator lines) and a label set:
- **register:** Czech functional styles, either the catalogue's four (spisovný neutrální, odborný,
  úřední, hovorový) or all six (plus publicistický, umělecký), shuffled, with `jiné` last.
- **document_type:** 4–7 of 17 document types (dopis, zápis ze schůze, inzerát, recenze, zákon nebo
  vyhláška, zpráva o události, komentář, báseň, projev, …) and `jiné`. In `hint_share` (0.7) of the
  instances the types likely for the source genre are among them; the label still comes from the
  teacher.
- **sentiment / emotion / rhetorical_intent:** the catalogue's label set of the dimension (sentiment
  with or without `smíšený` by `granularity`).
- **text_type:** 1–5 consecutive paragraphs (10–150 words) of one news, periodical, web or discussion
  document; zpráva, názor, reklama, citace, in `extra_share` (0.3) plus 1–2 of oznámení, úřední
  vyhláška, výzva, and `jiné`.

**Labelling.** Two independent requests per instance: the labels in the student's order with one
wording, and in reversed order (`jiné` stays last) with another. The record is kept only when both
give the same label (for text_type: the same labels for every paragraph); a disagreement rejects
it. Gates: labels from the set, one label unless multi_label, `jiné` only alone, `citace` only for a
paragraph at least 60 % inside quotation marks.

**Not generated.** Stance towards a given target, 5-way sentiment, difficulty, the catalogue's judge
for disagreements and the calibration on czech_sentiment (not available).

### Text from a record (`gen.data_to_text`)

Code: `czech_gen/teacher_ext/generate.py`; run config `configs/generation/teacher_ext_generate.yaml`.

**Input.** One catalogue record of `czech_gen/det/records.py` (`catalogue_row`): a Wikisource work
(název, autor, rok, žánr, překladatel) or a semANT Kramerius item (název, druh, místo vydání,
vydavatel, rok) with at least three values. Titles with a subpage path or a disambiguator ("/", "(")
are skipped. Fields are shuffled; in `null_share` (0.2) of the instances one field without a value
is shown as missing (`–`, JSON null). Formats: field-value lines, JSON object, one-row table, fact
list. The record is recomputed from the source document on validation.

**Checks in code** (a failed check is fed back for a retry):
- every value is expressed: numbers exactly, other words by a shared prefix of at least
  max(3, length − 3) letters, so inflected names and titles pass (Božena Němcová → Boženy Němcové);
- no number and no capitalized word (except sentence-initial) that the record does not contain;
- a missing field is not mentioned (neuvedeno, neznámý, chybí, …);
- sentence count: one sentence or 2–4 (values masked, so a title like "Sborník ÚVTI. 2" is not
  counted as a sentence end);
- Czech script.

**Not generated.** Records from Wikipedia infoboxes, psp.cz session records (their fields are
dates and numbers only) and the `record_synth` records of #84 (not on main); added claims without a
number or a name are not detected (no judge).

### Questions for an answer (`gen.question_for_answer`)

**Input.** A passage of 1–6 sentences (`label_span`) and one answer span chosen in code: a full
date, a year, a number with its counted noun (12 000 korun) or a name (1–3 capitalized words inside
a sentence, not adjectives or pronouns); the span occurs once in the passage. The answer kind is
drawn evenly among the kinds present; passages with names only are mostly skipped
(`name_only_skip`), because names dominate. In `confusable_share` (0.3) the answer is one of several
candidates of its kind. `question_type` follows from the kind: kdy for dates and years, kolik for
numbers (the question may use an inflected form that fits the answer's case: "kolika", "o kolika",
"v kolika"), any for names.

**Checks:** one question ending with "?", the answer not in it, kdy / kolik (or kolika, kolikem, with or without a preposition) when the type asks for
it; with `paraphrased`, at most half of the question's content words (≥ 4 letters) from the
answer's sentence; multiple choice: `n_distractors` distinct distractors of the answer's kind
(digits for numbers, full dates, capitalized names) not occurring in the passage.

**Not generated.** The catalogue's round-trip QA by a judge (answerability and uniqueness are the
teacher's); answer spans by NameTag or UDPipe.

### Extractive summary (`sum.extractive`)

**Input.** A contiguous run of 5–40 of the document's sentence spans, under opaque sentence ids,
as in the segmentation tasks. The run is chosen first, from all sentence spans, so no sentence in
it is left out. A run with a sentence over 100 words or one across a paragraph break (a
segmentation failure) is not used, and up to 4 other positions are tried. `k` is at most 30 % of
the sentences, except the catalogue's select-all edge case (`select_all_share`, 2 %): a run of
exactly `k` sentences, all selected, made without a teacher request.

**Selection.**
- **The teacher's part.** It writes only a reference summary, about `k` sentences long. The
  summary is gated: no new numbers, no other script, not longer than the text.
- **The code's part.** It selects the `k` sentences greedily, maximizing ROUGE-2 + chrF/100
  against the reference. Ties go to the earlier sentence. A sentence with chrF > 60 to one
  already selected gets a soft penalty (a surface overlap, not proof of redundancy). The
  teacher never names sentence ids.
- **Kept for inspection.** The target keeps the reference summary and the oracle score
  (`reference`, `oracle_score`), so a selection for another `k` can reuse the reference.

**Not done:** the Wikipedia-lead oracle and the judge.

### Titles and annotations (`sum.title`)

**Input.** A passage. A short heading-like first line is cut from the span, so the input does
not contain its own title.

**Gates (the explicit kind, length and shape):**
- **Length:** title ≤ 12 words and subtitle ≤ 20, both on one line; annotation 1–2 sentences;
  abstract and lead 2–5.
- **Form:** no final period in titles and not all capitals; no quotation marks around the
  answer; no letters of another script.
- **No label before the answer** (`Nadpis:`, `Anotace:`, …), unless the text itself uses that
  word: a title of a text about headings may start with `Nadpis`.

**Diagnostics, not gates** (notes):
- capitalization that differs from the text's surface forms (an inflected name or a
  sentence-initial word can differ legitimately);
- digit groups not in the text (numbers can be spelled out or reformatted);
- the first sentence of the text as the answer (a concise source sentence can be a valid title);
- capitalized words, not at a sentence start, that do not occur in the text.

**Presentation.** Only `title` and `annotation` have catalogue seeds, so the presentation entry
declares `supported: {kind: [title, annotation]}`. `subtitle`, `abstract` and `lead` can be
generated but are not presented until cores exist.

**Not done:** deterministic headings as references, and the judge.

### Structured summaries (`sum.structured`)

**Which passages get which mode.** Cues enrich the sampling; they do not decide which passages
are admissible.
- **timeline:** passages with at least two distinct years, plus `sparse_share` (15 %) of
  passages with fewer: the catalogue's no-date case (an empty timeline, `Žádné`) and one-date
  timelines. Several events in one year are allowed.
- **arguments and thesis:** passages of an argumentative genre. Argumentative passages (at
  least 3 argument markers per 150 words, little dialogue) are preferred; `plain_share` (15 %)
  are other passages, where the teacher may answer that there are no arguments or no thesis. The
  presentation states the empty answer for these modes (`empty` in
  `tasks/presentation/tasks.yaml`).

**Timeline items.** The teacher gives (date as written, normalized date, event) triples. The code
checks:
- **Date as written:** it occurs in the text.
- **Normalized date:**
  - its year is written in the date or in the date's sentence;
  - a numeric (`3. 4. 1920`, `16. XI. 1939`) or named (`14. května`, `listop.`) date is parsed by
    position: the normalized day and month must be the written ones (`3. 4.` is not `4. 3.`);
  - it is a valid calendar date (`31. 2. 1920` is refused);
  - the written precision is kept: a written day and month give `D. M. YYYY`; otherwise only the
    year (no invented day or month);
  - another form (a feast day, `období 1938–1945`) keeps the teacher's normalization, with a
    diagnostic note.

The code then sorts the items by date and prefixes them with `YYYY – ` or `D. M. YYYY – `. The
target also keeps the events: the date as written, its anchor in the text, the normalized date
and the event.

**Other modes:**
- at most `max_items` items (the thesis at most one sentence; arguments and thesis may be empty);
- distinct items of at most 45 words;
- no new digit groups and no other script.

**Presentation.** Seeds cover timeline, arguments and thesis. `key_facts` is generated, but it
has no core until pools exist. The extractive seed that said "Odpověz jejich čísly" now says
"označeními", since sentence ids can be letters or codes.

### Section headings (`seg.topic_segment`, titles=generated)

`czech_gen/teacher_ext/topics.py`. The sections are fixed before the request; the prompt lists
them numbered and asks for exactly one heading per section (JSON `{"headings": [...]}`), so the
teacher never chooses a boundary. Gates: the count, 1–8 words, one line, no final period, not all
capitals, no letters of another script, all distinct. Validation re-derives the sections from the
recorded spans. The catalogue's judge (heading fits its section, adjacent sections differ in
topic) is not run.

Smoke run (`teacher-34-segments`, Gemma 4 31B, 2026-12-23): 16 requests in the final run (30 in a
first run before the route fix), all accepted; titles generated 16 (6 synthetic pages, 10
Wikisource), original 17, none 6.

### Translation on Czech originals (`tr.constrained_translate`, `tr.align`, `tr.crosslingual_summary`)

`czech_gen/teacher_ext/translation.py`. WMT is benchmark-only and CzEng and a word aligner are not
available, so every foreign text is a teacher translation of a contemporary Czech original
(silver), and only cs → en / de is generated. X → cs would need human foreign originals.

- **tr.constrained_translate.** Four constraints, each checked in code:
  - `markup`: 1–3 phrases of a Czech paragraph wrapped in `<b>` / `<i>` (a recorded
    `wrap_spans` transform; no punctuation inside an element). The translation must have the same
    tag sequence and no empty element.
  - `layout_lines`: 3–8 consecutive lines of the document verbatim. The translation must have the
    same lines and empty lines.
  - `translate_only_marked`: one sentence marked with „…“ (the passage has no other quotation
    marks). The teacher translates only that sentence (JSON); the code puts it in place, so the
    rest is byte-identical by construction.
  - `keep_quotations_original`: a paragraph with 1–3 quotations of its own (3+ words, or a
    capitalized title or name). The quotations are replaced by `[[Q1]]` placeholders before the
    request and restored after it; each placeholder must come back exactly once.
  Glossary constraints are not generated (they need aligned reference terms). The constraint
  values fit documents unequally (quotations about 6 %), so the run config weights
  keep_quotations_original up.
- **The pivot.** `tr.translate` records of `sentence_lines` inputs (one sentence a line,
  paragraphs separated by a blank line, preserve=structure, so the translator gate requires the
  same lines) give line k = the translation of sentence k. From them (`from_task: tr.translate`):
  - `tr.align`: the Czech sentences (source spans, ids 1, 2, …) and the translated lines (ids A,
    B, …; generated inputs that record the upstream teacher). Deterministic changes on the
    foreign side: two adjacent lines merged, a line split after a comma or semicolon (both parts
    3+ words), and with allow_unaligned a translated line or a Czech sentence left out, plus one
    swap of neighbours with probability 0.5. Pairs follow from the recipe; validation recomputes
    the input from the upstream record. No added caption lines.
  - `tr.crosslingual_summary`: the translation with the lines of each paragraph joined is the
    foreign input; the teacher summarizes the Czech original (it never sees the translation).
    Gates: length (one sentence, 2–3 sentences, ≤ 80 words), plain paragraph, the language id of
    the summary is not the input's. mode=summary only (focused_points needs a focus and an
    absent-focus control). No judge or back-translation check.

Smoke run (`teacher-34-translation`, Gemma 4 31B, 2026-12-23): 124 requests ($0.013):
tr.translate 40/40 accepted, tr.constrained_translate 40/40 (markup 14, translate_only_marked 12,
layout_lines 10, keep_quotations_original 4), tr.align 39/39 (29 with a merge, 17 with a split,
9 with a left-out translated line, 8 with a left-out Czech sentence), tr.crosslingual_summary
39/40 (one rejected: two sentences for one_sentence after three attempts). Samples:
`data/generation/teacher-34-translation/sample.md`.

### Extraction (`ext.custom_entities`, `ext.relations`, `ext.events`)

Config `configs/generation/teacher_ext_extract.yaml`, code `czech_gen/teacher_ext/extract.py`.
One teacher call per record; no judge pass (the catalogue's judge_llm is a later route).

**User-defined categories (`ext.custom_entities`).**
- **Categories** come from two inventories in the code: 14 open categories (plodiny a
  potraviny, nemoci a zranění, peněžní částky a ceny, vodstvo, ...) and 7 role constraints on
  entities (pořadatelé, autoři, zemřelí, nositelé funkcí, místa konání, řečníci, obdarovaní). Each
  has a Czech definition and an exclusion, which is shown with `exclusion: explicit`.
- **Sampling:** only passages where a category is hinted (two words with its keyword stems) are
  used; the hinted categories are chosen, and in `random_share` (15 %) of the records the
  categories are random instead (mostly empty answers). A role constraint needs two capitalized
  names in the passage.
- **The teacher** lists every occurrence of each category by numbered sentence, and the
  candidates of the same kind it rejected (`excluded`). Both are anchored by code
  (`anchor_located`). A role-constraint record without a rejected candidate is skipped: the
  catalogue requires a hard negative. The hard negatives are stored with the target
  (`hard_negatives`); they are not rendered.
- **Not available:** the CNEC fine-type route (`cnec_fine_type`; no CNEC) and NameTag/UDPipe
  candidate hints.

**Relations (`ext.relations`).**
- **Relation set:** 2-6 relations of the catalogue pool (narozen_v, zemřel_v, datum_narození,
  datum_úmrtí, funkce, člen_organizace, sídlo, zakladatel, vlastník, příbuzný), given with
  Czech definitions. Relations hinted by a cue word (narodil, založil, otec, ...) are preferred;
  `random_share` (15 %) of the sets are random. `relation_set` is now a list parameter.
- **Mode `attributes_of_entity`:** the entity is a name of two or three capitalized words found
  in the passage (the most frequent first; a title at a sentence start is dropped).
- **Checks:** relation from the set; subjekt and objekt verbatim (stored as the source's exact
  text, also across a line break); a subjekt is a name (a capital letter), except for vlastník;
  distinct triples; in `attributes_of_entity` every subjekt is a mention of the entity (the stem
  of its last word). Records are in text order.
- **Not available:** Wikipedia infobox distant supervision and the NameTag type signature.

**Events (`ext.events`).**
- **Sampling:** passages with an event cue (two event words, or a year and one event word); a
  passage without a cue is kept with probability `plain_share` (5 %). The requested fields are
  drawn from `field_sets` (`fields` is now a list parameter; `udalost` always). With
  `event_filter: type`, a filter from an inventory of 8 event types (stavby a opravy, volby,
  požáry a živelní pohromy, ...) is drawn, the hinted one preferred.
- **The teacher** returns each event with its citation, the date as written and its ISO value,
  the place, participants and outcome.
- **Checks:**
  - the citation, the place and the participants are verbatim (exact source text stored); the
    place and the date expression lie inside the citation;
  - `datum` is `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, its year is written in the date expression,
    the day and month are the written ones by position, and the written precision is kept; a
    date in another form (a feast day) keeps the teacher's value with a note; a date expression
    with a written year needs a `datum`;
  - `udalost` has at most 12 words; an event listed twice is rejected; records are ordered by
    their citation; only the requested fields are kept.
- **Not generated:** several documents (`n_documents` 2-3, the merging test); relative dates
  are null (no anchor-date resolution).

**Presentation.** Each task has a `tasks/presentation/tasks.yaml` entry. Categories, relation
sets, the entity and the event filter fill the instruction (`input_placeholders`). New
catalogue seeds: two for `ext.relations` (one with `{entity}`) and two generic ones for
`ext.events`.
### Renaming a person (`rw.entity_replace`, route `teacher`)

`czech_gen/teacher_ext/rename.py`, config `configs/generation/teacher_entity_rename.yaml`.

- **Sampling.** A clean born-digital passage names a person in the nominative with one of the
  24 first names of the declension table of `det/rename.py`, followed by a surname. A woman's
  surname must end in -á, because "Petra Nováka" is a man in the genitive. The name must not
  be part of a longer capitalized chain. With `min_stem_count` (default 2) the surname's stem
  occurs at least twice, which favours inflected mentions. The new name is drawn from the
  table, same gender, not occurring in the passage. The person as written and the new name
  are part of the instruction before the teacher is asked.
- **Teacher.** It only locates the mentions: each verbatim with its occurrence, kind (`full`,
  `surname` or `other`) and case. Code inflects the new name in that case from the table and
  applies the edits.
- **Checks.**
  - every mention is found at its occurrence, with no overlaps, 1–6 mentions;
  - a full mention is a form of the first name fitting the case (the table form, or -ovi in the
    dative and locative of a man's name), followed by a word with the surname's stem;
  - a surname mention is one word with the stem;
  - every word of the passage starting with the stem is inside a mention, so no mention and no
    possessive is left behind;
  - the instruction's nominative full name is among the mentions;
  - a vocalizable preposition (s/se, z/ze, k/ke, v/ve) keeps its form with the new name.

  A mention of kind `other` (first name alone, initials, a possessive) cannot be renamed
  here: the passage gives no record (skip).
- **Limits.** Mention identity and the cases of surname mentions are silver; surname forms
  are checked by stem only. Most news passages name a person once or twice, mostly in the
  nominative.
### Rewriting (`rw.paraphrase`, `rw.simplify`, `rw.register_transfer`, `rw.speech_perspective`)

`czech_gen/teacher_ext/rewrite.py`, run config `configs/generation/teacher_ext_rewriting.yaml`.
One sampler, `rewrite_passage`, takes a verbatim passage of running text (not mostly short lines)
and sets the parameters that depend on it:

- `rw.paraphrase`: `preserve` lists the kinds of items the passage has (names = capitalized words
  inside sentences, numbers, quotations in quotation marks). With probability `keep_share` one
  expression of the passage that occurs once (a multiword name or a short quotation) becomes the
  `keep` input and `preserve` gains `terms`.
- `rw.speech_perspective`: the transformation is drawn among the configured ones whose surface
  cue the passage has: quotation marks (direct → indirect), a verb of saying with "že" and no
  quotation (indirect → direct), first-person forms with a gendered past tense (first → third
  person; `referent` is a name or "vypravěč / vypravěčka" of that gender), 2nd person singular
  forms (ty → vy), capitalized polite forms (vy → ty), past-tense verbs without a passive (active →
  passive), a passive participle with být (passive → active). `third_to_first_person` is not
  generated (the passage would have to name the new narrator).
  A cue is a sampling intention: the teacher returns the text unchanged when the construction is
  absent, and an unchanged answer is accepted with a note.

The teacher's semantic decisions (meaning kept, register reached, audience fit) are trusted. The
gates are the mechanical ones listed in the table, plus letters of another script or outside the
Czech alphabet that the input does not have (a Turkish "ı" in a Czech paraphrase). Names checked
by a 4-letter stem and language id are diagnostics.

**Not done.** No judge, readability model or tagger check (the catalogue's judge and udpipe
checks): meaning equivalence, register and audience fit are the teacher's. `terms` = keep /
replace is stated but not checked (the input lists no terms). Real colloquial input and the
syntax of spoken Czech are not covered.

### Notes expansion (`rw.expand_notes`, reverse construction)

`czech_gen/teacher_ext/notes.py`. The catalogue's main route is reverse construction: notes from a
paragraph, the paragraph as the target. The notes are the explicit claims of an accepted
`ext.atomic_claims` record (#36, `claims_teacher`), which decomposes the passage into standalone
claims covering all its informative content; the target is the passage itself, verbatim, so it
is human text and needs no further call. The derived instance names the claims record as the
generator of its `notes` input; the passage is its context source.

A passage is used only when the claims plausibly cover it:

- 3–10 explicit claims of every kind (`claim_types: all`; inferred claims are left out because the
  passage does not state them);
- every sentence of the passage states at least one claim;
- every digit group of the passage occurs in the notes;
- the passage is contemporary (claims are written in contemporary Czech) and one paragraph of
  2–8 sentences and 30–150 words.

`ordered` = false shuffles the notes (seeded by the run and the claims record, so validation
recomputes it). `max_sentences` is the passage's sentence count and `target_style` follows the
source genre (news / periodical → news, encyclopedic → encyclopedic, administrative → report, else
neutral).

**Limitations.** The notes are full claim sentences, not terse fragments or abbreviations. A
claim the teacher missed leaves a detail of the target that the notes do not state; the coverage
checks reduce this but cannot exclude it. About 30–40 % of claim records pass the checks. The route is therefore approximate: the target
is a real passage, but an accepted pair is no evidence that every fact of the passage is
recoverable from the notes, so a target may add a detail the notes lack.

### Archaisms (`hist.archaism_explain`)

`czech_gen/teacher_ext/archaism.py`, run config `configs/generation/teacher_ext_history.yaml`
(historical transcriptions, 1–150 words, all four historical periods). The teacher lists the
archaic or obsolete words and expressions of the passage that a reader today would not understand
or would misunderstand, and glosses each one in contemporary Czech as it is used in the passage.
The prompt names the passage's period. The code anchors each expression; offsets never come from
the teacher. It orders the records by position and stores the spans with them.

**Opt-in, not in the default mix.** With the tested teacher (Gemma 4 31B) some expressions are not
archaic, or the gloss is invented or wrong; such records would teach wrong lexical knowledge, so the
task stays out of large generation until a small sampled batch (a stronger teacher, or candidate
filtering) is reasonably good. Its config keeps `mode: smoke`; a test fails if a production config
lists the task.

**Not done.**
- `given_expressions` is not generated. Its expressions would come from accepted
  `find_and_explain` records of the same task. A run has one spec and one generator per task,
  so a task cannot be derived from itself.
- The Wiktionary candidates, the period-frequency contrast and the judge are not available.
  What counts as archaic, and the gloss, are the teacher's.

## Smoke run (2026-12-22)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_rewrite.yaml`, mode `smoke` |
| Data | v0.2 train, bench-0.2 exclusions |
| Teacher | `configs/teachers/gemma-4-31b.openrouter.yaml`: `google/gemma-4-31b-it` via OpenRouter, temperature 0, seed 0, reasoning off |
| Stored in | `data/generation/teacher-ext-rewrite-7` (internal storage, not committed), after the re-review of #39 |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is presented over 6 epochs |

| Task | Accepted | Rejected | Attempts per record | Content | Cost |
|---|---|---|---|---|---|
| corr.ocr_correct (conservative) | 15 | 0 | 1.53 | 13 unchanged, 6 corrections | $0.003 |
| corr.ocr_flag (conservative) | 8 | 0 | 1.12 | 6 unchanged, 2 flags | $0.001 |
| hist.orthography_normalize (conservative policy) | 11 | 5 | 1.50 | 8 retried for `other` edits: 3 fixed, 5 excluded; 120 edits, none `other` | $0.005 |
| rw.shorten | 15 | 1 | 1.25 | 1 within the limit (no request); persons or places requested in 8 of 16 | $0.003 |

Run `-7` predates the split into a general and a conservative orthography generator; its policy is
the conservative one (the retry feedback has since been reworded to "suspected" changes).
`teacher-ext-rewrite-6` corresponds to the general policy: the same config with the unrestricted
`ocr_teacher` and the `other` edits kept: OCR 15 accepted with 22 corrections and 28 flags; orthography 16 accepted with 33
`other` edits among 310. Five development runs preceded those (`-2` to `-5`). All seven runs
together cost $0.08.

### What the sample shows

**Real OCR.**
- **The pages are mostly clean.** The semANT OCR passages sampled are of good quality; the
  teacher leaves 5 of 15 unchanged. These are the teacher's judgement, not verified negatives.
- **The diagnostic flags matter.** Without the old gates, the default route now accepts what they
  refused before, and most of it is wrong:
  - modernizations of the period spelling (`hlaupými` → `hloupými`, `negsi` → `nejsi`,
    `gsi` → `jsi`);
  - lexical guesses (`vancům` → `návštěvníkům`, `vische` → `Deutsche`, `cl.` → `den.`,
    `hrdým` → `hrd`);
  - changes of valid words (`u` → `v`, `žílou` → `žilou`).

  Some flagged corrections are right (`ledař` → `lékař`, `Te-li` → `Je-li`, `leddem` → `ledem`),
  which is why the flags are not gates by default.
  (These are from run `-6` with the unrestricted `ocr_teacher`.)
- **Decision.** The route is not in the initial production mix (see above). The conservative run
  `-7` leaves 13 of 15 passages unchanged with 6 corrections: a light, still unverified subset.

**Orthography.**
- **Gemma 31B normalizes bratrský text incompletely and sometimes rewrites words.** In run `-6`
  the 33 `other` edits were mostly not spelling: lexical changes (`newděčnosti` → `nevědomosti`,
  `slowami` → `slovy`, `weliký` → `velký`), modernized forms (`swýho` → `svého`) and wrong letters
  (`Auřadu` → `Ouradu`, `wssak` → `vsak`).
- **The retry fixes some.** In run `-7`, 8 of 16 answers had `other` edits. After the feedback, 3
  were accepted, mostly by leaving the word as written (`Teynost`, `Raddy`, `slowami` stay in
  the old spelling: a recall loss, not a wrong edit), and 5 still had them
  (`Auřadu` → `Ouradu`, `wssak` → `vsak`, `přestupugjce` → `přestupující`, `djwá` → `djiá`,
  `swětleg=` → `světle=`) and were excluded. The excluded edits read as real errors, apart from
  possibly `swětleg=` (an OCR fragment).
- **Accepted bratrský targets keep a few old spellings,** listed in the notes.

**Shortening.**
- **Rejections.** 1 of 16 was rejected after 3 attempts at the word limit (101/100 words).
- **Names.** Persons or places are now requested whenever all names fit in the limit (8 of 16);
  the names lost are diagnostic notes.

## Smoke run of keyphrases, keywords and classification (2026-12-22)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_keywords.yaml`, mode `smoke` |
| Teacher | the same Gemma 4 31B profile |
| Stored in | `data/generation/teacher-ext-keywords-6`, after the review of #45 |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is presented over 6 epochs |

| Task | Accepted | Rejected | Requests per record | Content | Cost |
|---|---|---|---|---|---|
| ext.keyphrases | 16 | 0 | 1.31 | 101 phrases | $0.002 |
| sum.keywords_generate | 16 | 0 | 1.19 | 80 items | $0.002 |
| cls.topic | 16 | 0 | 1.0 | 8 hinted sets (1 jiné), 8 random sets (5 jiné) | $0.001 |
| cls.custom_categories | 12 | 0 | 1.0 | 49 paragraphs, 16 of them jiné | $0.002 |

Five development runs preceded this one (`-2` to `-5` with the earlier two- and three-order
agreement). All six runs together cost $0.06.

### What the sample shows

**Keyphrases.**
- **Mostly good.** The phrases are mostly good noun phrases and names.
- **Weak cases.** Lists and tables, such as a tennis draw, give weak phrases like `Pavouk`.
- **A no-break space** (`a\xa0Liburnie`) defeated exact anchoring until whitespace-tolerant
  anchoring was added.

**Keywords.**
- **Reasonable,** including contemporary forms for historical texts.
- **Bare names as topic labels.** The first runs used names (`José Mourinho`, `Petr Fiala`) as
  topic labels. The prompt now says that a topic label is built around a common noun.
- **Inferred topics.** For short passages, Gemma adds topics that the passage only implies, for
  example `lidové kroje` for a passage on a region. The diagnostic flags such items.

**Topic.**
- **Random label sets give `jiné` controls.** 5 of 8 random sets have no fitting topic; the
  hinted sets give plausible single labels.
- **An escape probe is not always `jiné`.** In an earlier run, chess-problem solvers were
  labelled `sport`.

**Custom categories.**
- **One call per record.** The earlier per-paragraph calls with three orders (13 requests a
  record) are replaced by one call; all 12 records were accepted.
- **More `jiné`.** Without the hint gate, 16 of 49 paragraphs are `jiné`, mostly in sets without
  hinted topics. In the earlier runs, two orders disagreed on 4 to 6 of 12 records, almost all on
  multi-label sets that differed by one label; that disagreement is now unmeasured noise in the
  silver labels.

## Smoke run of summaries (2026-12-22)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_summaries.yaml`, mode `smoke` |
| Teacher | Gemma 4 31B |
| Stored in | `data/generation/teacher-ext-summaries-6`, after the review of #50 |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is presented over 6 epochs |

| Task | Accepted | Rejected | Content | Cost |
|---|---|---|---|---|
| sum.extractive | 12 | 0 | 1 select-all (no request) | $0.002 |
| sum.title | 16 | 0 | 6 titles, 10 annotations | $0.002 |
| sum.structured | 16 | 0 | 12 timelines (3 sparse: empty), 2 thesis, 1 arguments, 1 plain thesis / arguments empty | $0.002 |

Five development runs preceded this one. All six runs together cost $0.05.

### What the sample shows

Each of these problems was found while reading the development runs and is now fixed:
- **Wrong months.** Timeline dates were normalized with invented days or months (`červnu 1948`
  became `1. 6. 1948`). Month abbreviations (`listop.`, `kv.`) were not recognized. Roman months
  (`16. XI. 1939`) are now parsed too.
- **Theses of stories.** Narrative texts labelled `nonfiction` got a "thesis". Non-argumentative
  passages are now a deliberate small share where an empty answer is allowed; in this sample both
  plain passages got an empty answer.
- **Script glitches.** A Devanagari glitch in an annotation (`přisूरतीvuje`) was rejected by the
  script gate.
- **Formulaic annotations.** Most annotations began with "Text popisuje". The prompt now asks for
  the content directly; a few still do.

**Remaining.** Annotations still contain teacher typos (`vraždvdu`, `přímlskem`) and a stray
Polish word (`udziałem`); no gate catches those.

## Smoke run of two-run label tasks (2026-12-23)

`configs/generation/teacher_ext_labels.yaml`, Gemma 4 31B IT via OpenRouter, 57 instances, 114
requests plus retries (under $0.02). Records and `sample.md` in `data/generation/teacher-34-labels/` (internal
storage); a first batch before the passage filter is in `teacher-34-labels-v1/`.

| Task | Accepted | Rejected (runs disagree) |
|---|---|---|
| cls.genre_register (register 11, document_type 5) | 16 | 2 |
| cls.sentiment_stance | 14 | 5 |
| cls.text_type (31 paragraphs) | 20 | 0 |

What the sample shows: registers spread over all six styles; emotion is almost always `žádná`
(5/5) on these sources, and sentiment mostly neutral or positive; text_type paragraphs are mostly
zpráva, with `jiné` for semANT tables of contents and legal paragraphs (whose label set did not
offer úřední vyhláška). Disagreements are the expected borderline pairs (spisovný neutrální /
odborný, hněv / znechucení, smíšený / pozitivní).

## Smoke run of generation tasks (2026-12-23)

`configs/generation/teacher_ext_generate.yaml`, Gemma 4 31B IT via OpenRouter, 40 instances, 48
requests (about $0.003). Records and `sample.md` of the final code in
`data/generation/teacher-34-generate-final/` (internal storage); earlier versions in
`teacher-34-generate/` and its subdirectories. All 40 records export.

| Task | Accepted | Rejected |
|---|---|---|
| gen.data_to_text (Wikisource 10, semANT 10; 3 with a missing field shown) | 20 | 0 |
| gen.question_for_answer (14 names, 4 years, 2 numbers; 9 multiple choice) | 20 | 0 |

Earlier versions: the first data_to_text generator rejected 4 of 20 correct texts (an initial "F."
of a value counted as a name, a title ending "… 3" counted as a sentence end) and admitted titles
with Wikisource subpage paths; a later one accepted a Polish phrase ("Do sprzedaży vstoupila …") and
a question ending "… jako v?", which the alphabet and dangling-preposition checks now reject.

What the sample shows: data_to_text texts are faithful but formulaic ("Jedná se o …", "Autorem díla
je …"), with occasional awkward phrases ("vyšlo v místě vydání Ostrava") and odd statements for
semANT items; the style parameter changes little. Questions are specific and mostly paraphrased;
distractors are plausible (other British prime ministers, other Mongol khans). Weak items: a number
answer in the locative gives an ungrammatical question ("Kolika miliardách …"), a possessive taken
as a name ("Chajsanovi"), and questions about an unnamed narrator ("Na kterou sestru si postava
vzpomněla?").

## Smoke run of extraction (2026-12-23)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_extract.yaml`, mode `smoke`, 20 records per task |
| Teacher | Gemma 4 31B |
| Stored in | `data/generation/teacher-ext-extract/run5` (`ext.custom_entities`) and `run6` (`ext.relations`, `ext.events`, after the last prompt change) |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is exported (`--allow-smoke`) |
| Sample | `data/generation/teacher-ext-extract/sample_part1.md` (inputs, targets, presented examples) |

| Task | Accepted | Rejected / skipped | Content |
|---|---|---|---|
| ext.custom_entities | 19 | 1 skipped (role constraint without a hard negative) | 12 non-empty, 49 mentions; 17 hinted, 2 random category sets |
| ext.relations | 20 | 0 | 9 non-empty, 10 triples (mostly funkce, also příbuzný, narozen_v, datum_narození) |
| ext.events | 19 | 1 (a truncated citation, three attempts) | 12 non-empty, 28 events |

Three development runs preceded these; all runs together cost about $0.09.

### What the sample shows

Fixed while reading the development runs:
- **Empty answers dominated** (7 of 23 custom-entity records, 10 of 30 relation records
  non-empty): random categories and relation sets rarely apply. Only hinted passages are used
  now, with an exact random share.
- **Function words as subjects** (`členem` – člen_organizace – `Čínské akademie věd`): the
  subject of a relation must now be a name.
- **Two events of one sentence** (born and died) were rejected as a repeated citation; only the
  same event listed twice is rejected now.
- **Citations with a normalized line break** failed the verbatim format check; the exact source
  text is stored now.
- **Names across lines and English titles** (`What Child Is This`) were offered as entities.

**Remaining.** Places are sometimes not places (`v něm`, `studny`; a diagnostic note), role
decisions are the teacher's (a co-author counted as a negative), and some relation records are
thin (`Blanket` – datum_narození – `21. února`).

### Mentions and quotations (`ext.coreference`, `ext.quotations`)

Config `configs/generation/teacher_ext_mentions.yaml`, code `czech_gen/teacher_ext/mentions.py`.
One teacher call per record; no judge pass.

**Coreference (`ext.coreference`, silver).**
- **Sampling:** a passage qualifies when a name of two or three capitalized words
  (`candidate_entities`) is referred to at least `min_mentions` (3) times by capitalized words
  with the stem of its last word (`Čapek`, `Čapka`). Salutations and titles (`Drahá`, `Svatý`,
  `Na`) do not open an entity. In mode `given_entity` the most frequent such name is the input
  entity, in the form it has in the text (possibly inflected). When its first word is a common
  first name, `absent_share` (8 %) of the records ask for another first name with the same
  surname, which the text does not mention: the expected answer is empty.
- **The teacher** lists the mentions (or clusters of mentions) by numbered sentence; offsets are
  computed by `anchor_located`, nested mentions are dropped (the maximal mention wins), clusters
  are numbered by first mention in code. A cluster left with one mention is dropped.
- **Checks:** reflexive pronouns and frequent verb forms (the teacher marking a dropped
  subject) are rejected; with `include_pronouns: false` no personal or possessive pronoun form;
  with `include_descriptions: false` every mention is a pronoun or contains a name (a capitalized
  word not only at a sentence start).
- **Not available:** PDT-C gold chains and NameTag/UDPipe candidates.

**Quotations (`ext.quotations`).**
- **Sampling:** passages with quotation marks or a reporting verb (řekl, uvedl, tvrdí, podle,
  ...); a passage with neither is kept with probability `plain_share` (5 %).
- **Direct quotations** are the spans between matching marks („…“, »…«, "…"), found in code
  (marks and edge whitespace excluded, never across a blank line). The prompt lists them as
  Q1, Q2, ...; the teacher decides for each whether it is speech or a quoted title or term, and
  gives the speaker.
- **Indirect quotations** come from the teacher: the content clause, verbatim, without `že`,
  anchored in its sentence; it may not lie inside quotation marks.
- **Speaker:** a verbatim mention in the quotation's sentence or the one before, outside
  quotations; a speaker named farther away becomes null (the catalogue convention), with a note.
- Records are in text order; `with_speaker: false` drops the field, `quote_type` limits the types.
- **Not handled:** dialogue dashes of fiction.

**Presentation.** Both tasks have `tasks/presentation/tasks.yaml` entries. Coreference states
the entity, the pronoun and description choices and the cluster convention; quotations state
the requested types and the speaker convention. New catalogue seeds: two for
`ext.coreference` (one for clusters) and one for `ext.quotations`.

### Records following a schema (`ext.schema_records`)

Config `configs/generation/teacher_ext_schema.yaml`, code `czech_gen/teacher_ext/schema.py`.
`ext.metadata` is deterministic (docs/generation_deterministic.md, "Document metadata").

- **Schemas** come from an inventory of 9 record kinds (advertisements, persons and functions,
  deaths, prices of goods, published works, matches, life data, organizations, events and
  meetings), each with cue-word stems and 4-5 fields of a kind (text, date, number, place or an
  enum). A passage is used only with at least `hint_min_hits` (3) cue words of a kind; the most
  hinted kind is taken in 70 % of the records. `n_fields` fields are drawn, always with the kind's
  first, identifying field; fields the text does not fill stay in the schema (null values). The
  schema is part of the input (`schema`, with the record description) in the style of
  `schema_style`.
- **The teacher** fills the records. Every record needs its identifying field; values must be
  what the field describes, otherwise null.
- **Checks:** exactly the schema's fields (a missing field is null, with a note); text values
  verbatim (stored as the exact source form); enum values from the schema. With
  `verbatim_policy: normalized`, dates are ISO, numbers integers and places nominative, each with
  its source expression (`_zdroj`), which must be verbatim. The date is checked by position of
  day, month and year (`iso_problem`), the number by its digits, the place by its first three
  letters after a preposition. Records are in text order; a repeated record is rejected.
- **Not done:** the catalogue's self-consistency second call with shuffled fields, the judge, and
  web listings or Wikipedia tables as sources (passages are chosen by cue words).
- **Presentation.** The schema fills `{schema}`; the policy and the null convention are stated.
  The catalogue's advertisement seed is excluded and one generic seed was added.

**Smoke run** (run2, 20 records, about 85 requests with run1, $0.01):
- all 20 accepted, 8 of them empty;
- record kinds: organizations 7, prices 4, matches 3, works 3, persons 3;
- sample: `data/generation/teacher-ext-schema/sample_part3.md`.

Run1 had a person record without a name, nonsense goods (`měsíc`, `u vás` in subscription
prices), a place as a publisher and a function as an organization. These led to the identifying
field rule and the prompt clause. Remaining: verbatim places keep their phrase (`Irvine ve
státě Kalifornie`), and organization schemas on business news are often empty or thin.

## Smoke run of mentions and quotations (2026-12-23)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_mentions.yaml`, mode `smoke` |
| Teacher | Gemma 4 31B |
| Stored in | `data/generation/teacher-ext-mentions/run2` (`ext.quotations`, v2), `run3` (`ext.coreference` v2, 20 records) and `run4` (v3, the first 8 of them again) |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is exported (`--allow-smoke`) |
| Sample | `data/generation/teacher-ext-mentions/sample_part2.md` |

| Task | Accepted | Rejected | Content |
|---|---|---|---|
| ext.coreference (run3) | 20 | 0 | 18 given_entity, 2 clusters; 1-12 mentions per record |
| ext.quotations (run2) | 19 | 1 (a quoted span left undecided, three attempts) | 14 non-empty; direct, indirect, speakers |

All four runs cost about $0.03.

### What the sample shows

Fixed while reading run1:
- **Quoted spans with `quote_type: indirect`** were reported as direct by the teacher and
  rejected; the prompt now tells it to leave them, and they are never indirect quotations.
- **A speaker named two sentences before** the quotation was rejected; it becomes null now.
- **Verbs as mentions:** for a dropped subject the teacher listed `byl`, `stal`, `pořídil`
  (run3). The prompt forbids verbs and frequent verb forms are rejected (v3, run4); rarer verbs
  can pass.
- **Salutations as entities** (`Drahá Isabello`).

**Remaining.**
- The entity is given in its text form, often inflected (`Janu Žižkovi`, `Černou Horou`).
- Some passages mention the entity once (the stem also matches a derived word: `Žižkov`).
- Cluster mode merges different entities of one kind (`Národním divadle`, `Dejvického
  divadla`).
- Quoted terms are sometimes taken as speech (`„politickém detoxu“` of a named politician).
- Quotation v3 only trims whitespace inside the marks (one run2 record has a leading space).
## Smoke run of rewriting (2026-12-23)

`configs/generation/teacher_ext_rewriting.yaml` on v0.2 train, Gemma 4 31B IT through
OpenRouter (Apache 2.0), thinking off. Records and a readable sample are in
`data/generation/teacher-34-rewriting/` (`sample.md`).

| Task | Accepted | Rejected |
|---|---|---|
| `rw.paraphrase` | 9 | 3 (2 too close to the original, 1 sentence count) |
| `rw.simplify` | 12 | 0 |
| `rw.register_transfer` (teacher) | 10 | 0 |
| `rw.speech_perspective` | 13 | 1 (Cyrillic letters) |
| `ext.atomic_claims` (upstream) | 27 | 3 |
| `rw.expand_notes` | 9 (from 27 claim records) | – |

All accepted records validate and are presented. Observed: Gemma occasionally writes a word in
another script or language (Cyrillic, Turkish letters); the script gate retries it. The first
run's copy check counted names and numbers, which a strong paraphrase must keep; it now leaves
them out (`_without_kept`), and the three rejections above predate that change.

## Smoke run of archaisms (2026-12-23)

`configs/generation/teacher_ext_history.yaml`, Gemma 4 31B IT through OpenRouter (Apache 2.0).
- **Result:** 29 accepted and 1 rejected (an expression not copied exactly).
- **Size:** 0–7 items per record; one record is empty.
- **Validation:** all records validate.
- **Location:** `data/generation/teacher-34-history/` (`sample.md`).

**Gloss quality is uneven.**
- *Good:* "žejdlíka → stará míra objemu", "ambit → krytý chodník kolem klášterního dvora",
  "zavedls → zavedl jsi".
- *Wrong or invented words:* "prosevy", "ovzevlán".
- *Questionable glosses* of poetic passages.
- *Letters outside the Czech alphabet:* one gloss had a Polish "ń". The gate was added after
  this run.

**Recommendation:** a stronger teacher or a judge pass before this task enters production.

## Limitations

- **The teacher's judgment is unchecked:**
  - the recall and precision of real OCR corrections (the heuristic flags are notes in the
    unrestricted analysis generator) and of orthographic normalization;
  - the main message of a shortened text, and persons and places in it;
  - no judge or second annotator.
- **The conservative OCR route** never corrects real-word OCR errors or errors that need more than
  two character edits.
- **The orthography classes** are a diagnostic approximation: a change they cover can really be
  another word form (a vowel length that marks a case), and a valid spelling they do not cover is
  typed `other`, which excludes its record when the retry keeps it.
- **The `orthography` parameter is inferred** from the passage and its period. 19th-century
  passages in Wikisource are mostly already modern, so they are "no change" items.
- **Keyphrases and keywords:**
  - their importance ranking and relevance are the teacher's;
  - there are no UDPipe candidates or lemma checks;
  - there is no Wikipedia link or category reference.
- **Classification:**
  - the label sets come from an 18-topic inventory (a keyword hint enriches them), not from real application
    schemas or metadata, such as Wikipedia categories, rubrics or psp.cz agendas;
  - one teacher call, no agreement check (label-order dependence can be measured on an optional
    sample);
  - `nelze rozhodnout` is the teacher's decision, not confirmed by a judge;
  - hierarchical topics are not generated.
- **Summaries:**
  - faithfulness and coverage are the teacher's; no judge checks them;
  - the extractive reference is a teacher summary, not a Wikipedia lead;
  - teacher typos and stray foreign words in titles and annotations are not caught;
  - the lower-casing of names and the other capitalization proxies are notes only.
- **Extraction:**
  - no judge pass: whether a mention satisfies a category definition, whether a relation is
    stated (not inferred) and which events a passage reports are the teacher's; recall is not
    checked;
  - categories, relation sets and event filters come from small fixed inventories in the code;
  - the entity of `attributes_of_entity` is found by a rough capitalized-name pattern.
- **Mentions and quotations:**
  - coreference is silver: no PDT-C gold, no judge; the entity is the most frequent capitalized
    name, in its text form; recall is not checked;
  - pronouns and verbs are checked against closed lists of forms;
  - quotations: dialogue dashes are not recognized; speech vs. title and indirect-quotation
    boundaries are the teacher's.
- **Schema records:** which records a passage contains and which value belongs to which field are
  the teacher's (no second call, no judge); schemas come from a small inventory of record kinds.
- **Not generated yet:**
  - `hist.orthography_normalize` with UDPipe or MorfFlex checks (the catalogue's "lemma
    unchanged");
  - `rw.shorten` with the catalogue's NameTag "no new entities" check and its judge.
