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
| `corr.ocr_correct` (route `teacher`, `input_kind: teacher`) | `real_ocr_passage` → `ocr_teacher` | text_edit on a real OCR passage. Each correction is checked as described in "Real OCR correction" below. |
| `corr.ocr_flag` (route `teacher`) | `real_ocr_passage` → `ocr_teacher` | The same target, rendered as flagged spans. |
| `hist.orthography_normalize` | `orthography_passage` → `orthography_teacher` | text_edit of orthographic edits only. Each edit is typed `graph`, `digraph`, `quantity`, `capitalization` or `word_separation`. |
| `rw.shorten` | `shorten_passage` → `shorten_teacher` | text within `max_words`. The kept items are checked as far as they are mechanical. |

### Real OCR correction (`corr.ocr_correct`, `corr.ocr_flag`, route `teacher`)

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
3. **Which changes are accepted.** Only explainable OCR confusions: at most 2 character edits,
   and at most a third of the word. These are refused:
   - **edition spellings:** w/v, au/ou, g/j, s/z, jest/je;
   - **older orthography:** a change of a letter of the older orthography (w, g, au; in a passage
     in that orthography also j and y). Gemma "corrected" `mauku` (bratrský for *mouku*) to `muku`
     without this rule.
   - **lexicon words:** an OCR form that is a word form of the pool lexicon (`det.correction.lexicon`,
     forms seen at least 3 times in edited text). A valid word is never "corrected".
   - **other scripts:** letters of a script the passage does not use.
4. **Retry.** A rejected answer is retried with the problems listed. The teacher is told to leave
   out the refused corrections and keep the others.
5. **The target** is the input with the accepted edits. The layout, line breaks and hyphenation
   stay, and nothing is added, so missing or garbled text is never reconstructed. At most 30 % of
   the words may change.

**How the records stay apart from the other routes.**
- The records have `generation.route: teacher`, `method: teacher` and `input_kind: teacher`, plus
  the teacher's model and prompt hashes.
- They are silver. The synthetic and aligned_real records of #22 are known targets; these are not.
- The noise level is unknown before the teacher answers, so `noise_level` is not set. The share of
  corrected characters is a note.

### Orthography normalization (`hist.orthography_normalize`)

The task changes historical spelling to current spelling, word by word. It keeps the period's
vocabulary, word forms and syntax; changing those is `hist.modernize`.

**The teacher's input and answer.** The teacher rewrites the passage. For the older orthography
(*bratrský pravopis*), the prompt lists its letter correspondences with examples.

**How the code builds the target.**
1. **Alignment.** The code aligns the rewritten words to the input words.
2. **Orthographic changes are kept.** A change counts as orthographic if the old form can be
   rewritten into the new one letter by letter. Each letter must be:
   - kept;
   - given another vowel length mark (a/á, u/ú/ů);
   - an old print letter in its current form (ľ/l, ṡ/š, ċ/č);
   - or replaced by a listed correspondence (`CORRESPONDENCES`): w/v, g/j, j/í, j/ý, y/j, y/i,
     au/ou, ss/ſſ/š, cž/č, rž/ř, ie/í, ie/ě, ſ/s, ß/ss, cz/č, rz/ř, th/t, ph/f, s/z, c/k, =/-, and
     doubled consonants.

   A difference in word separation also counts. Consonant háčeks are letters, not length marks:
   `Auřadu` → `Ouradu` is refused.
3. **Other changes are dropped:**
   - another word or word form (`swýho` → `svého`, `jest` → `je`);
   - an OCR correction;
   - changed punctuation.

   The target keeps the input word there, as the task requires, and a note lists the dropped
   changes.
4. **When an answer is rejected:**
   - words were added or removed;
   - more than 25 % of the changes are not orthographic;
   - for `bratrsky`, more than max(2, 2 % of the words) still show the old spelling (w, a final
     -au, consonant + j, ss). The retry names those words.
5. **The target** is the input with the kept edits, so the layout is the input's.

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
  The target is then the unchanged passage, which the teacher must return.
- **`keep`:** always `main_message`, plus up to two kinds of items the passage has:
  - **dates or numbers:** only if keeping them all needs at most 70 % of the limit;
  - **persons or places:** only if the passage has at most 6 capitalized non-initial words, and at
    most one per 8 words of the limit.
- **Skipped passages:** those of mostly short lines, such as lists, references and categories.

**Gates:**
- at most `max_words` words, and at least half of it;
- `keep` dates or numbers: their digit groups appear in the output;
- no digit group that is not in the passage;
- no letters of another script;
- a passage within the limit is returned unchanged.

**Not checked:** persons and places. There is no NER here, so this is a diagnostic note listing
the capitalized words that were lost.

## Smoke run (2026-12-22)

| | |
|---|---|
| Config | `configs/generation/teacher_ext_rewrite.yaml`, mode `smoke` |
| Data | v0.2 train, bench-0.2 exclusions |
| Teacher | `configs/teachers/gemma-4-31b.openrouter.yaml`: `google/gemma-4-31b-it` via OpenRouter, temperature 0, seed 0, reasoning off |
| Stored in | `data/generation/teacher-ext-rewrite-5` (internal storage, not committed) |
| Validation | `czech-gen validate` finds no problems |
| Presentation | every accepted record is presented over 6 epochs |

| Task | Accepted | Rejected | Attempts per record | Content | Cost |
|---|---|---|---|---|---|
| corr.ocr_correct | 15 | 0 | 1.60 | 12 unchanged, 5 corrections | $0.004 |
| corr.ocr_flag | 8 | 0 | 1.12 | 6 unchanged, 2 flags | $0.001 |
| hist.orthography_normalize | 13 | 3 | 1.75 | 5 unchanged (19th-century text), 230 edits | $0.005 |
| rw.shorten | 14 | 2 | 1.50 | | $0.003 |

Four development runs preceded this one, while the prompts and checks were being fixed. All five
runs together cost $0.06.

### What the sample shows

**Real OCR.**
- **The pages are mostly clean.** The semANT OCR passages sampled are of good quality, and the
  teacher finds few errors. Most records are verified "no change" controls on real OCR, like the
  aligned_real records of #22.
- **The checks catch a lot.** They rejected many of Gemma's proposals:
  - modernizations (`hlaupými` → `hloupými`, `negsi` → `nejsi`);
  - lexical guesses (`vancům` → `návštěvníkům`, `pořádáno` → `pořizáno`);
  - changes of valid words (`dílů` → `dílu`, `u` → `v`).
- **What passes is still not all right.** Some accepted corrections are plausible but uncertain
  (`nechcí` → `nechce`). The route's precision has not been measured, and its recall is low.
- **Recommendation.** Use this route only as a capped share (the catalogue says at most 30 % of
  the task), next to the synthetic and aligned routes.

**Orthography.**
- **Gemma 31B normalizes bratrský text incompletely.** It misses words (`wycwjčen`), modernizes
  forms (`swýho` → `svého`) and drops háčeks (`Auřadu` → `Ouradu`). The checks drop or refuse
  these changes.
- **The correspondence table in the prompt helped.** Over the development runs:
  - before the table, 9 of 16 passages were accepted;
  - with the table and the 2 % allowance, 13 of 16 were.
- **Accepted bratrský targets are mostly complete.** Each has at most a few remaining old
  spellings, listed in its notes.

**Shortening.**
- **Rejections.** 2 of 16 were rejected after 3 attempts at the word limit (32/30 and 114/100
  words).
- **A Cyrillic glitch.** An earlier run had an output with a Cyrillic word (`odнесла`); the script
  gate now catches it.
- **Names.** Passages full of names gave outputs that dropped many of them. The sampler now
  requests persons or places only for passages with few names.

## Limitations

- **The teacher's judgment is unchecked:**
  - the recall of real OCR corrections and of orthographic normalization;
  - the main message of a shortened text, and persons and places in it;
  - no judge or second annotator.
- **Real-word OCR errors** are never corrected (the lexicon rule). Neither are errors that need
  more than two character edits.
- **The orthography correspondence table** can accept a change it covers that is really another
  word form, for example a vowel length that marks a case. This is rare.
- **The `orthography` parameter is inferred** from the passage and its period. 19th-century
  passages in Wikisource are mostly already modern, so they are "no change" items.
- **Not generated yet:**
  - `hist.orthography_normalize` with UDPipe or MorfFlex checks (the catalogue's "lemma
    unchanged");
  - `rw.shorten` with the catalogue's NameTag "no new entities" check and its judge.
