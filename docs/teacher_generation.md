# Teacher-based canonical targets (#23)

The teacher path turns sampled instances (#21) into canonical records with a teacher LLM through
the #5 runner. It adds:
* controlled, versioned teacher prompts;
* task adapters that parse answers and compute offsets and item ids in code;
* validation, bounded retries and resumable state;
* teacher configuration per task or family.

It builds on `czech_gen` (docs/generation.md); the records use the shared `gen-0.1` schema and are
rendered by the #3 renderers without another teacher call.

* `czech_gen/teacher.py`: jobs, attempts, the ledger, retries, the runner loop.
* `czech_gen/teacher_tasks.py`: teacher prompts and task adapters.
* `czech_gen/answers.py`: final answer, JSON and plain-text parsing.
* `czech_gen/anchor.py`: offsets and item ids.
* `configs/generation/teacher_smoke.yaml`: the smoke configuration.

## Supported tasks

| task (family) | sampler | generator | canonical target |
|---|---|---|---|
| `ext.ner` (extraction) | `generic_text` | `ner_teacher` | spans: typed mentions, anchored by code at every occurrence |
| `sum.abstractive` (summarization) | `generic_text` | `summary` | text |
| `hist.modernize` (historical) | `generic_text` | `modernize` | text |
| `tr.translate` cs → en/de/sk/pl (translation) | `generic_text` | `translate` | text |
| `ret.query_generate` (retrieval) | `generic_text` | `query_teacher` | text list |
| `ret.relevance_classify` | `relevance_candidates` (from `ret.query_generate`) | `relevance_grades`, one request per candidate | labels per candidate |
| `ret.rerank` | `rerank_from_relevance` (from `ret.relevance_classify`) | `rank_from_grades`: a projection, no teacher | ranking with grades |
| `ret.relevant_span_highlight` | `highlight_from_query` (from `ret.query_generate`) | `highlight_teacher` | spans of whole sentences |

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
  * Mentions are anchored at every occurrence, at word boundaries.
  * Sentences are shown as `[1]`, `[2]`, … and mapped back to sentence spans (`IdMap`).
  * Candidates are graded one request at a time, keyed by their canonical id.

## Answers

* **Reasoning is never part of a target.** The runner separates `reasoning_content` and
  `<think>` blocks. `answers.final_answer` removes any `<think>…</think>` left in the content;
  an unterminated trace is the outcome `no_answer`. The ledger keeps only the final answer text,
  and records keep none.
* **Preambles.** A JSON value surrounded by prose is accepted and the removed text noted. Two
  JSON values, or no JSON at all, are a reject. In free text, a leading label ("Shrnutí:") is
  removed and noted; comments to the user ("Here is…"), notes, Markdown headings and emphasis,
  and lists where prose was asked for are rejects.
* **Fences.** Code fences around the whole answer are removed.

## Validation

Every target goes through the common record validation (#21, `validate.check_record`):
provenance, schema, the catalogue's allowed methods, and a rendering that passes the #3 format
validator in the record's own input context. If the task's default representation cannot express
a target, another supported representation must render and pass instead. Example: a span across
an OCR line break cannot be shown in a one-line-per-span list, but can be in JSON or inline tags.

The generators add task-specific checks:

| generator | checks |
|---|---|
| `ner_teacher` | JSON with known types; every mention found in the text (exactly, or up to whitespace and OCR line-break hyphenation, still as exact source offsets); every occurrence anchored; nested spans dropped unless `allow_nested`; one mention with two types, or crossing mentions, rejected |
| `summary` | one paragraph without label, list, Markdown or comment; sentence count or word limit; shorter than the input; Czech; every number of the summary occurs in the source (a note only for OCR sources) |
| `modernize` | every number of the source kept; word ratio 0.7–1.4 (catalogue); Czech; same paragraphs; not identical to the input |
| `translate` | only cs → X; target language by language id (en, de, sk; Polish cannot be identified and is noted); same paragraphs and line breaks; every number of the source; character ratio 0.5–2.0 |
| `query_teacher` | exactly `n_queries` distinct queries; each one's answer sentence found in the passage; style (questions end with "?", keyword queries have 2–8 words); `lexical_overlap`: at most three consecutive passage words (allowed) or no shared content word except names (avoid) |
| `relevance_grades` | one request per candidate, so no candidate can be skipped; labels from the parameter's label set; the positive (the query's own passage) must be graded relevant, otherwise the item is rejected |
| `highlight_teacher` | known sentence numbers, no repeats; at least one sentence (the passage is the query's source); exactly one for `max_spans: one` |
| `rank_from_grades` | ranking sorted by grade (2, 1, 0) and consistent with the grades; the order within a grade is arbitrary, and the grades are part of the target |

Numbers are compared as digit groups ("40 000" and "40,000" agree; "v roce 2011 16 810" stays two
numbers).

## Retries and resumable state

A **job** is one instance and one teacher generator (name, version, prompt). It has one part, or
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
| `rejected` | the request is repeated with the previous answer and the list of problems as a follow-up message |
| `truncated` | the output budget is doubled, up to `budget_cap` (default 4) times the base budget |
| `failed`, `no_answer` | the request is resent unchanged |
| `skip` | the instance is not applicable (e.g. an X → cs translation); no request is sent |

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
* **Raising `max_attempts`.** A later run with a higher `max_attempts` resumes the rejected jobs;
  their new record replaces the old one (`attempt` counted up).
* **Resuming.** A stopped session leaves outstanding attempts. The next session sends them again
  with the same id and content, so the runner's resumable directory skips what it already has.
  A job whose last answer arrived before the stop gets its record then.

## Running

```yaml
teachers:                         # profiles: a #5 endpoint config plus overrides
  gemma-31b: {endpoint: configs/teachers/gemma-4-31b.nothink.yaml, concurrency: 64}
  gpt-oss:   {endpoint: configs/teachers/gpt-oss-120b.medium.yaml, base_url: http://127.0.0.1:8017/v1}
teacher: {profile: gemma-31b, max_attempts: 3}      # defaults
families: {ret: {profile: gpt-oss}}                 # by task family (task-id prefix)
tasks:
  ext.ner: {n: 24, sampler: generic_text, generator: ner_teacher, teacher: {max_output_tokens: 2000}}
  ret.relevance_classify: {n: 16, from_task: ret.query_generate, sampler: relevance_candidates,
                           generator: relevance_grades, n_candidates: [3, 6], retrieval_docs: 4000}
```

* **Settings.** They resolve as defaults < `teacher:` < `families.<family>` < the task's
  `teacher:` (a profile name, or a mapping with `profile`, `max_attempts`, `budget_cap` and
  `max_output_tokens`). The profile is not part of the run fingerprint, because records name
  their model. A different teacher for the same jobs can be used in the same directory, and the
  record ids differ by model.
* **Derived tasks.** A task with `from_task` is sampled from the accepted records of an earlier
  task in the config. The same upstream record always gives the same instance, so running
  `sample` again after more upstream records only adds instances, up to `n`.
  * The query of a derived retrieval instance is a generated input with the query teacher's
    provenance (`derived` kind `generated`: model, prompt and request hashes, record id).
  * The positive passage is also the query's source context (role `context`).
  * The negatives are BM25 hard negatives over a seeded sample of `retrieval_docs` eligible
    documents, plus at most one random passage (more if BM25 finds too few). All of them come
    from other split components of the pool, so the exclusions apply.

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

* **`teacher-run`.** It issues requests, sends them through the #5 runner in-process and
  collects the answers, round after round. It stops when no job is open, or when a round brings
  no new answer. Each profile has one resumable runner directory,
  `<run>/teacher/runs/<profile>.<endpoint fingerprint>`, and the request batches are kept
  (`teacher/requests/*.batch-NNN.jsonl`, immutable). `--base-url` and `--concurrency` override
  every profile, e.g. for a local port.
* **Manual path.** `teacher-requests` writes the pending requests (new, retries, outstanding),
  you run `czech-infer run` yourself, and `teacher-collect` reads the run directory or export
  file back.

## Projections and reuse

* **No teacher call for a format change.** The teacher is never called for a student-facing
  format or paraphrase. Every record renders in each applicable representation of its task
  (`render.applicable_renderings`).
* **`ret.rerank`.** It is projected from a graded `ret.relevance_classify` record (same query and
  candidates), as #6 proposed for weak list ranking: grade every candidate separately, then rank
  in code. The rerank record is deterministic, and its instance's `strata.from_record` names the
  graded record.
* **Several targets from one call.** `ret.query_generate` records feed both retrieval tasks.

## Smoke run (2026-12-21)

The run used `configs/generation/teacher_smoke.yaml` (`mode: smoke`), v0.2 train with the
bench-0.2 exclusions, and Gemma 4 31B IT non-thinking (the initial #6 choice) on one local GPU
(vLLM 0.35, revision 842da379). It is stored in `$CZECH_CORPUS_DATA/generation/teacher-smoke-23c`.
Two earlier runs are kept as `*.superseded-smoke`; they found the two problems fixed below.

| task | instances | accepted | rejected | answers | first answer ok | accepted after a retry | input / output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| ext.ner | 24 | 22 | 2 | 28 | 22 | 0 | 20.7k / 2.7k |
| sum.abstractive | 12 | 11 | 1 | 15 | 10 | 1 | 10.8k / 1.3k |
| hist.modernize | 12 | 12 | 0 | 12 | 12 | 0 | 4.9k / 2.3k |
| tr.translate (cs → en/de/sk) | 12 | 12 | 0 | 12 | 12 | 0 | 3.6k / 1.6k |
| ret.query_generate | 24 | 23 | 1 | 34 | 17 | 6 | 18.1k / 5.3k |
| ret.relevance_classify | 16 | 16 | 0 | 75 (one per candidate) | 75 | 0 | 30.0k / 2.9k |
| ret.relevant_span_highlight | 10 | 10 | 0 | 10 | 10 | 0 | 3.8k / 0.1k |
| ret.rerank (projection) | 16 | 16 | 0 | 0 | – | – | – |
| **total** | **126** | **122** | **4** | **186** | | | **92k / 16k** |

* **Time.** 186 requests, 115 s of wall time for the whole chain, including three `sample` steps
  (9 s each for the pool).
* **Validation and rendering.** `validate` finds no problem in the 126 records. Every accepted
  record renders, and passes the #3 validator, in every applicable representation: 383
  renderings.
* **Resuming.** A second `teacher-run` sends nothing.
* **Rejections that stand:**
  * NER (2): the teacher alters the spelling of mentions ("Sedláèkové" for "Sedláčkové",
    "Čěchách"), also after feedback.
  * Summary (1): two sentences where one was asked.
  * Queries (1): a vague query ("Kde sídlí vydavatel tohoto díla?") whose answer sentence was not
    quoted exactly in three attempts.
* **What retries fixed.** Six of the seven query items rejected on the first answer (a copied
  4-word sequence or an inexact quotation), and one summary that was one word over the limit.
* **Fixed after the first runs:**
  * OCR line-break hyphenation in mentions and quotations: the teacher writes "povodňových" for
    "povodňo-\nvých". It is now matched loosely, with exact source offsets.
  * The default-representation check that rejected correct multi-line spans.
  * Numbers next to each other merging into one number.
* **Manual look at 15 records:**
  * Targets are faithful. The light and full modernization degrees differ as intended. The
    translations keep the lines.
  * One questionable NER type: an award labelled `událost`.
  * Relevance negatives from a 4,000-document BM25 sample are mostly easy, and one Wikipedia
    candidate is raw infobox markup.
  * A highlighted sentence includes a preceding heading, merged by the sentence splitter.

  These are for the semantic review of #8.

## Limitations

* **No judge or adjudication.** There is no live judge, no second annotator or NameTag
  adjudication for NER, and no judge confirmation of relevance labels or query answerability.
  Semantic correctness beyond the mechanical checks is assessed in #8.
* **Retrieval.**
  * Hard negatives come from BM25 over a document sample (`retrieval_docs`); there is no dense
    retriever and no top-10 retriever check of queries.
  * There are no empty highlight items, no `criteria: user_defined`, and no clause or phrase
    granularity.
  * The order within a rerank grade is arbitrary; there is no pairwise tie-breaking.
* **NER.** `label_set: subset` would need an input field naming the chosen types, which the
  gen-0.1 schema checks as an input text without a source. A string with two readings in one
  text is rejected.
* **Translation.** X → cs targets come from human references or the Czech-original pivot, not
  from this teacher path, so those instances are skipped without a request. Polish output
  cannot be identified by the language id.
* **Not covered here.** The other teacher and hybrid tasks of the catalogue have no adapter yet.
  New adapters subclass `TeacherGenerator` (`requests` / `parse_part` / `combine` / `validate`)
  and register in `teacher_tasks.py`; the retry, ledger, runner and validation machinery is
  shared.
* **Smoke only.** The smoke run is `mode: smoke` with a temporary teacher configuration. The final
  teachers, prompts and mixture are chosen in #8.
