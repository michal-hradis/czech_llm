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
- **Not generated yet:**
  - `hist.orthography_normalize` with UDPipe or MorfFlex checks (the catalogue's "lemma
    unchanged");
  - `rw.shorten` with the catalogue's NameTag "no new entities" check and its judge.
