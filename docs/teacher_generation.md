# Teacher-generated targets (#23)

How `czech_gen` gets targets from a teacher LLM through the `czech-infer` runner: prompts, answer
parsing, validation policy, retries, the attempt ledger, teacher identity and the `teacher-run`
loop. This machinery is shared by every teacher generator; this page also documents the first
adapters (NER, summary, modernization, translation, retrieval, morphology). The other teacher
tasks are in [teacher_generation_ext.md](teacher_generation_ext.md),
[generation_rag.md](generation_rag.md) and [generation_evaluation.md](generation_evaluation.md);
the shared schema and run model are in [generation.md](generation.md).

| file | contents |
|---|---|
| `czech_gen/teacher.py` | jobs, attempts, ledger, retries, teacher identity, the runner loop |
| `czech_gen/teacher_tasks.py` | prompts and adapters of the tasks below |
| `czech_gen/morph_teacher.py` | the teacher route for morphology (`morph_teacher`; `morph_teacher_ud` with the UD-convention prompt, #52) |
| `czech_gen/answers.py` | final-answer extraction, JSON and plain-text parsing |
| `czech_gen/anchor.py` | offsets and item ids (`IdMap`) |
| `configs/generation/teacher_smoke.yaml`, `teacher_morphology.yaml` | smoke configs |

## Supported tasks

| task (family) | sampler | generator | canonical target |
|---|---|---|---|
| `ext.ner` (extraction) | `ner_passage` (`generic_text`, and the chosen types for `label_set: subset`) | `ner_teacher` | spans: typed mentions, each listed occurrence anchored by code |
| `sum.abstractive` (summarization) | `generic_text` | `summary` | text |
| `hist.modernize` (historical) | `generic_text` | `modernize` | text |
| `tr.translate` cs → en/de/sk/pl (translation) | `generic_text` | `translate` | text |
| `ret.query_generate` (retrieval) | `generic_text` | `query_teacher` | text list |
| `ret.relevance_classify` | `relevance_candidates` (from `ret.query_generate`) | `relevance_grades`, one request per candidate | labels per candidate |
| `ret.rerank` | `rerank_from_relevance` (from `ret.relevance_classify`) | `rank_from_grades`: a projection, no teacher | ranking with grades |
| `ret.relevant_span_highlight` | `highlight_from_query` (from `ret.query_generate`) | `highlight_teacher` | spans of whole sentences |
| `morph.lemmatize`, `morph.pos_tag`, `morph.feature_identify` (route `teacher`) | `morph_passage` | `morph_teacher` | token annotation, as the UD route of #22 |

**Parameters an adapter does not honour are refused when the run is set up** (`SpecError`), never
silently replaced: each generator declares the values it generates (`SUPPORTED`) and the
parameters that must be configured (`REQUIRED_PARAMS`), checked against the spec's values or the
catalogue default.

| generator | refused |
|---|---|
| `ner_teacher` | `label_set: subset` with another sampler than `ner_passage` |
| `summary` | no `length` configured; `language_of_summary` other than cs |
| `modernize` | `preserve: quotations` |
| `translate` | no `direction`, or an X → cs direction (references come from humans or the pivot, #22) |
| `query_teacher` | `query_intent` other than factual (document-free intents: `topic_bundle`, [generation_rag.md](generation_rag.md)) |
| `relevance_grades` | `criteria: user_defined` |
| `rank_from_grades` | `cutoff` other than none |
| `highlight_teacher` | `granularity` clause or phrase |
| `morph_teacher` | `n_words` other than 1; a spec without `route: teacher` |

Values that follow from the input (the query style of a derived relevance item, the rerank mode
and size) are checked against a configured value: a record that cannot give it gives no instance.

`uv run czech-gen coverage` lists every generator with its prompt version, budget, checks and
limitations.

## Teacher prompts

**Teacher prompts are not student prompts.** A teacher prompt is a precise annotation
instruction: scope, boundaries, empty and no-change cases, constraints and the answer schema.
Student instructions and output formats are rendered from the records (#24). A different
wording, format or id scheme never calls the teacher again.

* **Versioned.** Every prompt has a `prompt_version`. The hash of its instance-independent part
  (`prompt_template`) is part of the generation key, so a changed prompt makes new records.
* **Guidelines.**
  * NER, relevance grading, relevant sentences and query writing reuse the annotation
    guidelines of the bench-0.2 silver references (`czech_bench/silver.py`). The targets
    therefore follow the conventions the benchmark scores (#18): exact mention boundaries,
    dates without prepositions, the three-grade relevance rubric, "all and only the sentences
    with the requested information".
  * Summary, modernization and translation prompts state the semantic parameters (length,
    audience, degree, style, target language) and the constraints the checks then verify
    (numbers, names, paragraphs, no comments).
* **Semantic parameters are chosen before the call.** The sampler draws them, and the prompt
  states them; a different value is a different target.
* **Structured answers.** JSON answers are requested with `response_format: json_object`.
  Free-text answers are plain text.
* **Offsets and ids are computed in code.**
  * NER: the text is shown as numbered sentences; the teacher lists every occurrence of an entity
    with its sentence number, and an `occurrence` index where a string repeats in a sentence.
    Code anchors exactly the listed occurrences: "Četl jsem knihu Růže. Růže ve váze zvadla."
    labels only the first "Růže". A repeated string without an index, where the teacher lists
    fewer entries than occurrences, is ambiguous and rejected (retried with that feedback).
    Occurrence numbers counted per entity are accepted only where that reading is unambiguous
    (#66): without nesting, occurrences inside the occurrences selected for another listed
    (longer) mention are not counted ("Praze 10 … Praze": "Praze", occurrence 1, is the
    standalone one). When the longer string repeats and only some of its occurrences are listed,
    and counting per string, skipping the selected longer occurrences and skipping all of them
    give different answers, the mention is rejected as ambiguous. A number beyond the sentence's
    occurrences is read over the whole text when that occurrence lies in the sentence; the only
    occurrence of a string listed once in its sentence is taken when its number is within the
    string's occurrences in the whole text. An occurrence that is not a positive integer (a
    bool, 0, a negative number, a string or a float) is rejected.
  * Verbatim anchoring (NER mentions, query evidence quotes, grounded-answer quotes and answers,
    and every other `anchor.find` user) goes exact match first, then through one shared
    reversible normalization (`anchor.normalize`, an offset map back to the exact source span):
    whitespace runs as one space, line-break hyphens between letters (`-`, `=`, `⸗`, `¬`, soft
    hyphen, Unicode hyphens) joined, written as `-` or kept, soft hyphens dropped; then also at a
    glued OCR token boundary ("lasagníchThe", "c2007"). Letters must match exactly: no case
    folding, no diacritics, no fuzzy matching; callers keep their handling of several matches.
  * `ret.grounded_answer` / `sem.multi_passage_qa`: an answer that occurs in a quote only across
    a line break or line-break hyphen is stored as the teacher's one-line reading
    (`answer_is_span: false`), with `answer_source` {source_id, start, end} pointing at the exact
    passage span; an exact answer keeps `answer_is_span: true` (and `answer_source`).
  * Sentences are shown as `[1]`, `[2]`, … and mapped back to sentence spans (`IdMap`).
  * Candidates are graded one request at a time, keyed by their canonical id.
  * Morphology: the tokens are computed by code and shown numbered; the teacher answers per
    token id.

## Answers

* **Reasoning is never part of a target.** The runner separates `reasoning_content` and
  `<think>` blocks. `answers.final_answer` removes the `<think>…</think>` blocks left before the
  answer (one or several); an unterminated trace, or reasoning markup after the answer has
  started, is the outcome `no_answer`. The ledger keeps only the final answer text,
  and records keep none.
* **Preambles.** A JSON value surrounded by prose is accepted and the removed text noted. Two
  JSON values, or no JSON at all, are a reject. In new free text (a summary), a leading label
  ("Shrnutí:") is removed and noted; comments to the user ("Here is…"), notes, Markdown headings
  and emphasis, and lists where prose was asked for are rejects. A rewrite or translation is
  kept as the teacher gave it, apart from the reasoning and a fence around the whole answer: a
  faithful translation can look like a comment ("Zde je návod" → "Here is a guide") or a label
  ("Znění:" → "Text:").
* **Malformed answers.** An answer of an unexpected shape (`"upos": ["NOUN"]`, a string id, a
  list instead of an object) is a per-item rejection and is retried; a parser, validator or
  renderer exception never stops the run (`teacher.MALFORMED`).
* **Fences.** Code fences around the whole answer are removed.

## Validation

Every target goes through the common record validation (#21, `validate.check_record`):
provenance, schema, the catalogue's allowed methods (or the method of the record's route, below),
and a rendering that passes the #3 format
validator in the record's own input context. If the task's default representation cannot express
a target, another supported representation must render and pass instead. Example: a span across
an OCR line break cannot be shown in a one-line-per-span list, but can be in JSON or inline tags.

**Policy (docs/tasks.md).** The selected teacher's semantic and linguistic
decisions are trusted. Generation enforces what is mechanically verifiable or explicitly
requested: schema and types, ids, coverage, inventories, exact anchoring, requested counts and
limits, requested structure. Proxies that a valid answer can fail (language id, length ratios,
numbers, lexical overlap, dictionaries) are recorded as **diagnostic notes** in
`generation.notes` for the pilot analysis (#8), never as rejections. Empty, unchanged and
not-applicable answers are valid where the task allows them.

| generator | checks (gates) | diagnostics (notes) |
|---|---|---|
| `ner_teacher` | JSON with known types (the instance's types for `label_set: subset`); every listed occurrence found in its sentence (exactly, or up to whitespace and OCR line-break hyphenation, still as exact source offsets); a repeated string needs its occurrence index; nested spans dropped unless `allow_nested`; one mention with two types, or crossing mentions, rejected | – |
| `summary` | non-empty, one paragraph without label, list, Markdown or comment; the requested sentence count or word limit | language id; digit groups added or missing; not shorter than the source |
| `modernize` | non-empty text, kept as given (an unchanged text is valid) | language id; digit groups; word ratio outside 0.7–1.4; paragraph count; unchanged |
| `translate` | only cs → X; non-empty text, kept as given; with `preserve: structure`, the same paragraphs and line breaks (asked for in the prompt only then) | language id (not for Polish); digit groups; character ratio outside 0.5–2.0 |
| `query_teacher` | exactly `n_queries` non-empty, distinct queries; each with one or more evidence quotes found verbatim in the passage; for `style: mixed`, the teacher's style of each query (kept in the target as `styles`); for `lexical_overlap: avoid` (#136), `n_queries` + 3 are asked and the first `n_queries` are kept that share no content word with the passage (`shared_terms`: the same stem after an inflectional ending, a movable e or ů/o; the same first six letters; or a stem of five or more letters that begins the other word. Numbers, function words and names are excepted; a name is a word capitalized inside a sentence of the passage or the query and never written in lower case in the passage, so a capital at the start of a sentence does not exempt a word) and do not point at it (`tento předpis`, `v textu`); fewer is a reject. The production bundle route (`query_bundle`, [generation_rag.md](generation_rag.md)) selects the same way and then leaves out `combined` | – |
| `relevance_grades` | one request per candidate, so no candidate can be skipped; labels from the parameter's label set | the query's own passage graded other than relevantní |
| `highlight_teacher` | known sentence numbers, no repeats; at most one for `max_spans: one`; an empty list is valid | – |
| `rank_from_grades` | ranking sorted by grade (2, 1, 0) and consistent with the grades; the order within a grade is arbitrary, and the grades are part of the target | – |
| `morph_teacher` | see [the morphology route](#the-teacher-route-for-morphology) | – |

Queries may be a surname, an exact title or phrase, or a question without a question mark; the
style and overlap variants are asked for in the prompt, not checked by length, punctuation or
n-gram rules. A derived relevance item takes its `query_style` from the query record (its
`style`, or the teacher's per-query style for `mixed`), never from punctuation; with an unknown
style the parameter is left unset, and a configured `query_style` uses only queries of that style. Numbers are compared as digit groups; this is approximate (a repeated number or a
changed relation between numbers is not found), which is one reason it is a diagnostic.

## Retries and resumable state

A **job** is one instance, one teacher generator (name, version, prompt) and one teacher (below).
It has one part, or
several independent parts (one per relevance candidate). Every part is sent as an **attempt**, a
runner request with a stable id:

| attempt | request id |
|---|---|
| attempt 1 of the main part | `<instance_id>` |
| attempt 1 of another part | `<instance_id>#<part>` |
| attempt k | `<id>~a<k>` |

The **ledger** `<run>/teacher/ledger.jsonl` is append-only and written under the run's lock. It
has one line per issued attempt (request id and hash, the hash of the part's base request, the
reason) and one per collected answer (runner status, outcome, problems, final answer text, model,
usage). The state of every job is a fold over the ledger, so every step can be repeated.

| outcome | what happens next (at most `max_attempts` per part, default 3) |
|---|---|
| `ok` | the part is done; a one-part job has also passed its target checks |
| `rejected` | the request is repeated with the previous answer and the list of problems as a follow-up message, sampled at `retry_temperature` (default 0.5, at least the request's own) with seed = the attempt number; the first attempt is unchanged (#66) |
| `truncated` | the output budget is doubled, up to `budget_cap` (default 4) times the base budget |
| `failed`, `no_answer` | the request is resent unchanged |
| `skip` | the instance is not applicable (the generator raises Skip when building the request); no request is sent |

* **Stale answers.** An answer counts only if its `request_sha256` is the issued request's. An
  attempt counts only while the part's base request is unchanged: a new budget or prompt starts
  the part again under new attempt numbers.
* **Records.** A job ends with one record:
  * accepted: every part ok, combined and validated;
  * rejected: a part ran out of attempts, or the parts do not combine; the candidate is kept
    under `validation.candidate`, with the reasons;
  * skipped.

  The record's `generation` has the model, provider, endpoint settings and fingerprint, the
  request hash (one part) or `requests` (part → hash), `attempts`, `teacher_profile`, the summed
  `usage` including cost, and the answer `notes`.
* **Teacher identity.** A job is pinned to the teacher of its profile: the model and the #5
  endpoint config fingerprint, which covers everything that can change an output (model,
  revision, sampling, reasoning, response format, chat template options), not the URL or the
  concurrency. A changed teacher or material setting is a new job: no earlier answer or record of
  another teacher is reused, and the old records stay. Every answer must come from the job's
  teacher (`model` and `config_fingerprint` of the result), otherwise it is ignored and counted
  as `wrong_teacher`, also when its request hash matches. Without a configured profile (manual
  runs), the first answer of a job pins the teacher for its other parts and retries. `--base-url`
  and `--concurrency` may override a profile; an override that changes the fingerprint is
  refused.
* **Scale.** Records are indexed by instance (`RunStore.records_of`) and ledger jobs by key, so
  issue, collect and progress are linear in the number of jobs (a test runs 20,000 jobs in a few
  seconds). Ledger and record lines of one step are synced once at its end (`RunStore.bulk`); a
  crash loses at most the unsynced tail, which the next session re-issues.
* **Retry sampling (#66).** At temperature 0 a teacher often repeated a rejected answer byte for
  byte. The retry's temperature and seed are part of its request (and hash), entered with the
  attempt in the ledger (`sampling`) and listed in the record's `generation.retry_sampling`.
  `retry_temperature: 0` retries greedily as before. The value is pinned by the ledger, so a
  resumed run never changes its retries silently: every attempt records the `retry_temperature`
  it was issued under and a job keeps the value of its first attempt (an outstanding retry is
  rebuilt byte for byte); a run whose attempts predate the setting keeps retrying as it did
  (greedily, or at the temperature its retries were sampled with), also for its new jobs. A
  configured value that differs from the pinned one is reported on stderr. In the
  #66 smoke (Gemma 4 31B via OpenRouter) 6 of 11 retries still repeated the rejected answer
  (13 of 20 with greedy retries): the feedback, not the sampling, does most of the work.
* **Raising `max_attempts`.** A later run with a higher `max_attempts` resumes the rejected jobs;
  their new record replaces the old one (`attempt` counted up).
* **Resuming.** A stopped session leaves outstanding attempts. The next session sends them again
  with the same id and content, so the runner's resumable directory skips what it already has.
  A job whose last answer arrived before the stop gets its record then.

## Running

```yaml
teachers:                         # profiles: a runner endpoint config (#5) plus overrides
  gemma-31b: {endpoint: configs/teachers/gemma-4-31b.nothink.yaml, concurrency: 64}
  gpt-oss:   {endpoint: configs/teachers/gpt-oss-120b.medium.yaml, base_url: http://127.0.0.1:8017/v1}
teacher: {profile: gemma-31b, max_attempts: 3}      # defaults
families: {ret: {profile: gpt-oss}}                 # by task family (task-id prefix)
tasks:
  ext.ner: {n: 24, sampler: ner_passage, generator: ner_teacher, teacher: {max_output_tokens: 3000}}
  morph.lemmatize: {n: 24, route: teacher, sampler: morph_passage, generator: morph_teacher}
  ret.relevance_classify: {n: 16, from_task: ret.query_generate, sampler: relevance_candidates,
                           generator: relevance_grades, n_candidates: [3, 6], retrieval_docs: 4000}
```

* **Settings.** They resolve as defaults < `teacher:` < `families.<family>` < the task's
  `teacher:` (a profile name, or a mapping with `profile`, `max_attempts`, `budget_cap` and
  `max_output_tokens`). The profile is not part of the run fingerprint, because records name
  their model and jobs are pinned to their teacher (Retries). A different teacher for the same
  instances can be used in the same directory: its jobs, answers and record ids are its own.
* **Derived tasks.** A task with `from_task` is sampled from the accepted records of an earlier
  task in the config. The same upstream record always gives the same instance, so running
  `sample` again after more upstream records only adds instances, up to `n`.
  * The query of a derived retrieval instance is a generated input with the query teacher's
    provenance (`derived` kind `generated`: model, prompt and request hashes, record id).
  * The positive passage is also the query's source context (role `context`).
  * The negatives are BM25 hard negatives over a seeded sample of `retrieval_docs` eligible
    documents, plus at most one random passage (more if BM25 finds too few). All of them come
    from other split components of the pool, so the exclusions apply.
  * **The downstream task's restrictions apply.** The primary document of a derived instance
    (the upstream record's primary source: the query's passage) must be in the task's own
    selection (`select` after the catalogue's), and the instances fill the task's mixture quotas,
    counting the stored ones. A historical-only relevance task does not inherit a contemporary
    query passage; `sample` reports `not_in_selection` and `cell_full_or_unwanted`.
  * Derived instances are identified with their upstream record (`strata.from_record` is part of
    the instance id): grades of the same candidates by another teacher give another rerank
    instance.

```bash
uv run czech-gen sample      --config configs/generation/teacher_smoke.yaml --out DIR
uv run czech-gen teacher-run --config configs/generation/teacher_smoke.yaml --out DIR   # retries included
uv run czech-gen sample      ...      # derived instances (relevance, highlights) from the accepted queries
uv run czech-gen teacher-run ...
uv run czech-gen sample      ...      # rerank instances from the graded candidates
uv run czech-gen generate    ...      # the rerank projection
uv run czech-gen validate    ...
uv run czech-gen teacher-status --config ... --out DIR
```

* **`teacher-run`.** It issues requests, sends them through the inference runner (#5) in-process and
  collects the answers, round after round. It stops when no job is open, when a round brings
  no new answer, or after `--max-rounds` (default 10); open jobs then leave the run unfinished
  (`validate --complete` fails, `status` lists them). Each profile has one resumable runner directory,
  `<run>/teacher/runs/<profile>.<endpoint fingerprint>`, and the request batches are kept
  (`teacher/requests/*.batch-NNN.jsonl`, immutable). `--base-url` and `--concurrency` override
  every profile, e.g. for a local port.
* **Manual path.** `teacher-requests` writes the pending requests (new, retries, outstanding),
  you run `czech-infer run` yourself, and `teacher-collect` reads the run directory or export
  file back.

## The teacher route for morphology

A task may have several generation routes (catalogue `generation.routes`). The morphology tasks
keep their gold route, the UD treebanks of #22 (`select: {requires: [ud_annotation]}`), and add a
`teacher` route: teacher annotation of general corpus passages that have no manual annotation
(contemporary, historical transcriptions, OCR). Both routes share the task's semantics,
parameters, canonical target (`token_annotation`) and renderings.

* **Spec.** `route: teacher` selects the route: its `select` and `length_words` replace the
  task's (`resolve_spec`), so the teacher route does not require `ud_annotation`, while the
  default route keeps it. A generator declares its route (`morph_teacher`: teacher; `ud_annotation`:
  the default) and the run refuses a spec for another route. The routes run in separate configs
  (`deterministic.yaml`, `teacher_morphology.yaml`).
* **Records.** `generation.route: teacher`, `method: teacher`, `label_quality: silver` and the
  model. Validation checks the method against the
  route and, for tasks with routes, the primary document against the route's selection: a gold
  (annotation) record needs a UD document, a teacher record cannot claim the gold route, and a
  gold record cannot claim the teacher route.
* **Sampler (`morph_passage`).** 1–3 consecutive sentences (default) of a non-UD document within
  the length range: sentence-like (a capital at the start, sentence punctuation at the end; no
  headings, lists or table rows), no line-break hyphenation (`-`, `=`, `¬` at a line end), no
  blank line. Tokens are words (`\w+`) and punctuation marks with exact offsets; only passages
  with one word per whitespace token are used (the units of the UD route), and passages with
  forms that UD splits into two words (aby, kdyby, naň; a fixed list) are skipped. `period` (lemmatization) is the
  document's: before 1945 historical. Selected words are unique, alphabetic forms; POS tagging
  prefers categorially ambiguous forms (a fixed list). Feature identification picks such a word
  at random and requests the configured features, else 1–3 random features or "all"
  (`all_share`, default 0.2). No dictionary or lexicon decides which word or feature to ask.
* **Prompt (`morph-2`).** UPOS guidelines with the UD Czech conventions (every form of "být" is
  AUX; DET for determiner pronouns; ordinals ADJ), lemma conventions (lexicon case, negation and
  degree removed, infinitive without "se"), the lemma convention of the instance (dictionary:
  modern lemma for a historical form; ud: the form's own spelling), the text, and the numbered
  tokens. The answer is JSON per token id; for feature identification also the requested
  features of the selected token (null if not applicable).
* **Prompt `morph-3` (`morph_teacher_ud`, opt-in, #52).** The same tokens, checks and target,
  with the UD Czech conventions behind the systematic differences of the #8 check stated with
  treebank examples:
  - DET against PRON: "to" is DET with the lemma "ten"; also "který", "všechen" and "sám".
  - PART against ADV: "také", "jen", "asi" are PART; "tak", "pak" are ADV.
  - Words of names: "Česká republika" is ADJ NOUN, and uninflected foreign words are X.
  - Numbers: "milion" is NUM.
  - Reflexive and vocalized lemmas: "si" → "se", "ve" → "v".
  - The treebank's own lemma exceptions: "nejlepší" → "lepší", "lidé" → "lidé",
    "let" → "léta".
  - For feature "all": the default Degree, Polarity and Aspect values.

  `morph_teacher` keeps `morph-2`, so existing runs are unchanged. The longer guide first made
  the teacher drop the `features` object, so the prompt now asks for both keys explicitly. Smoke
  comparison: Gemma 4 31B via OpenRouter, the first 40 instances per task of the #8 check, the
  same instances for both prompts (`configs/generation/morph_prompt_check.yaml`;
  `czech-gen morph-agreement`, corrected metric; accuracies conditional on acceptance):

  | task | prompt | accepted | UPOS | lemma | requested features |
  |---|---|---:|---:|---:|---:|
  | lemmatize | morph-2 | 31 / 40 | 92.1 % | 92.9 % | |
  | lemmatize | morph-3 | 32 / 40 | 95.3 % | 94.6 % | |
  | pos_tag | morph-2 | 38 / 40 | 91.4 % | | |
  | pos_tag | morph-3 | 38 / 40 | 94.5 % | | |
  | feature_identify | morph-2 | 30 / 40 | 89.2 % | | 74.4 % |
  | feature_identify | morph-3 | 30 / 40 | 95.1 % | | 72.7 % |

  - The skips are UD sentences with multiword tokens, which the teacher route does not use.
  - The remaining UPOS errors are mostly NOUN→PROPN inside names and ADJ→VERB for
    participles. Feature errors are mostly null cases.
  - Cost: 110 requests per prompt, about $0.04.
  - The sample is small; the paired rerun on the local FP8 teacher (all 300 instances per
    task) remains a non-blocking follow-up.
  - **Production decision (#52, provisional).**
    - morph-3 (`morph_teacher_ud`) for `morph.lemmatize` and `morph.pos_tag`.
    - morph-2 (`morph_teacher`) stays for `morph.feature_identify`: the paired smoke showed no
      improvement for requested features. It awaits a larger paired comparison.
    - Implemented in `configs/generation/morph_teacher_ud.yaml`, which samples teacher silver
      on historical text only, following the provisional mixture of
      [generation_deterministic.md](generation_deterministic.md#tool-silver-morphology-52).
    - Opt-in: existing configs and runs (`prod_teacher.yaml`, the pilots) keep morph-2 for
      every task, so their fingerprints are unchanged. The new run does not `continue` the
      earlier teacher runs, so it may annotate a passage they also used, with the other
      prompt.
  - The tool route measured on the same sentences: see
    [generation_deterministic.md](generation_deterministic.md#tool-silver-morphology-52).
* **Checks** (structural only).
  * every integer token id exactly once; values of the right type (a malformed answer is a
    rejection and a retry, not an exception);
  * UPOS from the UD inventory; for lemmatization a non-empty lemma string for every token;
  * features: every requested feature answered, with a UD value of that feature or null (not
    applicable, rendered "neurčuje se"); for "all", the features given a value (none: the item
    is skipped);
  * the selected tokens are the requested words.

  Which tag, lemma or value is right is the teacher's decision: there are no first-letter,
  casing, suppletion or period-lemma heuristics, no per-UPOS feature rules and no agreement
  check against a UD lexicon. The UD gold route of #22 is unchanged.

## Projections and reuse

* **No teacher call for a format change.** The teacher is never called for a student-facing
  format or paraphrase. Every record renders in each applicable representation of its task
  (`render.applicable_renderings`).
* **`ret.rerank`.** It is projected from a graded `ret.relevance_classify` record (same query and
  candidates), as #6 proposed for weak list ranking: grade every candidate separately, then rank
  in code. The rerank record is deterministic. Its instance's `strata.from_record` names the
  graded record, and its `generation.upstream` the graded record's id, generator, prompt, model,
  endpoint fingerprint and profile.
* **Several targets from one call.** `ret.query_generate` records feed both retrieval tasks.

## Smoke run

The first smoke run (2026-12-21, `teacher_smoke.yaml`, Gemma 4 31B non-thinking on local vLLM,
stored in `$CZECH_CORPUS_DATA/generation/teacher-smoke-23c`) used earlier adapter versions and
stricter checks: 126 instances, 122 accepted, every accepted record rendering in every
applicable representation, and a second `teacher-run` sent nothing. Its remaining rejections
show typical failure modes: NER mentions with altered spelling, a summary over the sentence
limit, a query whose evidence was never quoted exactly. Results of the current adapters at scale
are in [pilot.md](pilot.md) and [production.md](production.md).

## Teacher variants of #136

A small trial of the three variants that production configs never asked for
(`configs/generation/teacher_variants_trial.yaml`, Gemma 4 31B through OpenRouter, so only
Wikipedia, Wikisource and psp.cz passages of dataset v0.3; `$CZECH_CORPUS_DATA/generation/i136-teacher-trial2`).
The instructions already state each variant (`tasks/presentation/tasks.yaml`); all 270 records
validate and present.

* **`sum.abstractive` `audience`.** 88 of 90 accepted (2 over the sentence limit). Summaries for
  `children` have shorter sentences (10.4 words on average, against 19.0 for `general` and 20.2
  for `expert`) and half as many long words (4.2% of words have 10 or more letters, against 9%).
  `expert` and `general` are hardly distinguishable by these measures or by reading: the
  teacher keeps the terms in both. Audience fit is not checked by code.
* **`ret.query_generate` `lexical_overlap: avoid`.** Before #136 the rule was only noted. In the
  first trial run (the old adapter) 34.5% of `avoid` queries shared no index term with the
  passage, and 12% of records had no shared term in any query (`allowed`: 5% and 0%). The
  adapter now enforces it (the table above): 68 of 77 `avoid` instances were accepted (88%). On
  the stored answers, the additional filter for queries that point at the passage (9% of the
  `avoid` queries did, e.g. "Kdy začne platit tento předpis?") leaves 62 of 77 (81%) before
  any further retry. The kept queries are sometimes vaguer than `allowed` ones; whether they
  still pick out their passage is not checked (no retriever check, as for all queries).
* **`ret.relevant_span_highlight` `max_spans: one`.** 60 of 60 accepted: one sentence in each of
  the 44 items with their own passage, none in the 16 hard negatives. The highlight items come
  from the trial's queries, a mix of `avoid` and `allowed`.

**Audience clauses sum-3 (#136, wave 2).** The general and expert clauses were rewritten:

* general: use everyday words, replace or explain technical terms and abbreviations, and leave
  out specialist details;
* expert: keep the terms, abbreviations and precise figures unexplained, and use the space for
  specifics.

Paired trial (`configs/generation/w2s136_audience_trial.yaml`, the same 60 encyclopedic,
nonfiction, administrative and news passages summarized for each audience, local teacher,
`scripts/audience_judge.py`). A blind local judge is shown the text and both summaries in random
order:

| clauses | judge picks the expert summary | words | 10+ letter words (general / expert) | explanatory markers (general / expert) |
|---|---|---|---|---|
| sum-2 | 48 of 58 (82.8%) | 65 / 70 | 9.7% / 10.1% | 0.17 / 0.26 |
| sum-3 | 51 of 54 (94.4%) | 61 / 70 | 8.6% / 10.2% | 0.09 / 0.54 |

On reading, the sum-3 expert summaries keep figures, abbreviations and institution names (SZÚ,
"32 mutací na spike proteinu"); the general ones drop them. They are now distinguishable.
Production config: `configs/generation/prod5_summary_audience.yaml` (children 3 : general 2 :
expert 2, provisional n 6,000).

**sum-4 (#66 wave 2, SummaryTeacher 6).** On top of the sum-3 audience clauses: keep relations
exactly (who did what; an accusation or plan is not a fact), existing Czech words only, no comment
about the text. Commentary openers ("Text popisuje …"), letters of other scripts or languages and
letter-case glitches are rejected. Re-trial on the #142 pilot cases:
[docs/experiments/142/retrial_66.md](experiments/142/retrial_66.md). A run of
`prod5_summary_audience.yaml` now uses sum-4.

Cost of the trial: $0.06. The variants other than audience are not yet in a production config; suggested shares for
a next teacher run: `audience` children 0.15, general 0.1, the rest `none` (`expert` adds little);
`lexical_overlap: avoid` 0.25 of the queries; `max_spans: one` 0.3 of the highlights.

## Limitations

* **No judge or adjudication.** There is no live judge, no second annotator or NameTag
  adjudication for NER, and no judge confirmation of relevance labels or query answerability.
  Semantic correctness beyond the mechanical checks is assessed in #8.
* **Retrieval.**
  * Hard negatives come from BM25 over a document sample (`retrieval_docs`); there is no dense
    retriever and no top-10 retriever check of queries.
  * Highlight items pair a query with its own passage or, for `negative_share` (default 0.2)
    of the items, with a BM25 hard negative from another component of the same selection and
    mixture cell (a random passage there if BM25 finds none; `strata.passage`). The teacher
    decides which sentences are relevant in either; an empty answer is valid.
  * There is no `criteria: user_defined` and no clause or phrase granularity (refused when
    configured).
  * Dependent task chains with different teacher configurations use separate run directories.
  * The order within a rerank grade is arbitrary; there is no pairwise tie-breaking.
* **NER.** Recall is not checked: an occurrence the teacher omits stays unlabelled. Sentence
  numbers come from the code's sentence splitter; a mention may run past a split but must start
  in its sentence.
* **Translation.** X → cs targets come from human references or the Czech-original pivot, not
  from this teacher path; such directions are refused. Polish output cannot be identified by the
  language id.
* **Morphology.** One teacher, silver labels trusted as given: no second annotator, judge or
  lexicon. Historical spelling is annotated as written. Passages with multiword tokens,
  hyphenated compounds or decimal numbers are not sampled. Other morphology tasks
  (inflection, agreement) have no teacher route yet.
* **Semantic quality.** Faithfulness, language, style, relevance and linguistic correctness are
  the teacher's; the diagnostic notes and a stratified sample are analysed in #8, and filters are
  added only where the pilot shows a benefit.
* **New adapters** subclass `TeacherGenerator` (`requests` / `parse_part` / `combine` /
  `validate`, `SUPPORTED`, `route`) and are registered as described in
  [generation.md](generation.md#adding-a-task-generator); the retry, ledger, identity, runner and
  validation machinery is shared.
