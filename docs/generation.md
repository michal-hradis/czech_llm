# Training-data generation: sampling, canonical records, provenance (#21)

`czech_gen` is the shared foundation of the generation pipeline (#7):
* it samples task inputs from source dataset v0.2 under the benchmark exclusions of #4;
* it stores the inputs as versioned instances;
* it turns them into canonical records with a deterministic, annotation, tool or teacher
  generator.

Three sub-issues build on its interfaces:
* deterministic and annotation targets (#22);
* teacher targets with retries (#23);
* instruction pools, identifier variants and the training export (#24).

Student-facing renderings are never stored: they are rendered from the records. A different
format therefore never needs another teacher call.

The samplers and generators in `czech_gen/fixtures.py` are working examples of each kind, not the
final task implementations:

| task | sampler | generator | kind |
|---|---|---|---|
| `corr.diacritics_restore` | `diacritics_passage`: a passage; the input is the passage with diacritics removed, a recorded transform | `diacritics_restore`: the original passage with word-level edits | deterministic |
| `seg.reorder` | `sentence_items`: a run of 3–8 sentences of one paragraph as items with opaque ids, shown out of order | `document_order`: the ids in document order | deterministic |
| `sum.abstractive` | `generic_text`: a passage | `summary_teacher`: a temporary prompt; the parsed answer is checked for length and language | teacher |

## Exclusions (fail closed)

Every document goes through `SourcePool`. Main inputs, candidates, distractors, demonstrations
and any other context all come from the pool, and nothing else reads the dataset.

* **What the pool reads.** It reads only the configured splits: `train` by default, and
  `validation` only when asked for. The test split is never read, and asking for it is an error.
* **What it excludes.** It applies `benchmark/bench-0.2/exclusions.json`:
  * the test split;
  * WMT in every split;
  * the documents and split components the benchmark uses.

  A document without split or component information is excluded.
* **What it checks.** It compares the dataset's `build.json` with the build hash in the
  benchmark manifest; another build is an error. A production configuration without the
  manifest is an error too.
* **Smoke tests.** Only these may use an explicit `exclusions_fixture`, with `mode: smoke`.
  Their records carry `provenance.mode: smoke`.
* **Second check.** Validation checks every source span of every record against the pool again,
  whatever its role. A sampler that bypassed the pool is caught.

On v0.2 with the bench-0.2 manifest, 57,291 of the 57,624 train documents are available. The
333 WMT documents in train are excluded. The benchmark's components all lie in the test split,
which is not read.

## Instances and records (schema `gen-0.1`)

The fields are documented in `czech_gen/schema.py`. The main rules:

* **Input fields** use the task's input names from the catalogue (`text`, `items`, `query`,
  `candidates`, ...), as in the catalogue examples.
* **Every input text has a source.** It is either the exact span `doc.text[start:end]` (original
  OCR, line breaks and hyphenation kept) or a recorded deterministic transform of that span
  (`derived: [{field, transform, params}]`, e.g. `strip_diacritics` with its seed). Validation
  recomputes both.
* **Sources.** `sources` lists every span used:
  * the document and its split component, split, source, period, genre, text origin and
    redistribution class;
  * the role (`main`, `candidate`, `distractor`, `demonstration`, `context`) and the input field
    it fills;
  * its character offsets;
  * the hash of the document text.
* **Stable ids.**
  * `instance_id` = `<task>/<hash of the content>`;
  * `record_id` = `<instance_id>@<hash of the generation key>`: generator, version, model,
    settings fingerprint, prompt hash and tools.

  The same sample always gets the same id. A re-hashed edit is still caught, because the input no
  longer matches its source.
* **Canonical item ids are opaque** (`k3f9a1c`, from the document and span). They carry no order.
  Items are shown in a seeded order that is never the original one. Display ids (A, B, [1], ...)
  are a rendering (#24).
* **Target.** It follows the catalogue's target-type schema (`tasks/representations.yaml`), with
  offsets computed in code. Only accepted records have a `target`. A rejected record keeps its
  candidate under `validation.candidate` for analysis.
* **Status.** `validation.status` is `accepted`, `rejected` (malformed or demonstrably wrong) or
  `skipped` (not applicable), with the problems found.
* **Generation.** It records the method, generator and version, and for teachers the model,
  provider, settings, config fingerprint, prompt version and hash, request hash and response
  model.
* **Provenance.** Each record carries:
  * the run fingerprint;
  * the dataset version and build hash, and the splits;
  * the exclusion manifest and its hash;
  * the mode and the git commit.

Teacher requests are kept apart (`<run>/teacher/requests/`), and so are student-facing
renderings.

## Validation

`validate.check_instance` checks an instance:
* the id is the hash of its content;
* the task, parameter names and values, and input fields come from the catalogue;
* every source is in the pool, and its text hash and offsets are valid;
* every input text is its span or the recorded transform of it.

`validate.check_record` checks a record:
* the status and target agree;
* the generation method is one the catalogue allows for the task (a `hybrid` task allows any;
  a `deterministic` task, only a deterministic one);
* a teacher record names its model;
* the target renders in the task's default representation;
* that rendering passes the #3 format validator in the record's own input context. This catches
  spans not in the source, a non-permutation and invalid JSON.

Generators add their own checks (`validate`). Examples: the edits reproduce the text; the summary
length matches the parameter; the summary is not in another language.

## Interfaces

```python
class Sampler:                      # make(ctx, task, spec, doc, stratum) -> instance | None
class LocalGenerator:               # target(instance) -> target; raise Reject / Skip; validate(record, target)
class TeacherGenerator:             # prompt_template(); request(instance) -> runner request;
                                    # parse(instance, output) -> target; validate(record, target)
```

* **Samplers** get documents only from `ctx.pool`. They get positions and parameters from
  `ctx.u(...)`, `ctx.rng(...)` and `ctx.parameters(task, spec, doc, **fixed)`. They build
  instances with `schema.make_instance` and `schema.source_ref`, and spans with `units` (passage,
  sentence run, document start, whole document).
* **Teacher answers.** A teacher's answer is used only if it answers the current request
  (`request_sha256`). An answer to an older prompt or input is stale and ignored. A truncated or
  failed answer gets no record and stays pending.
* **Rendering (#24).** `render.as_example(record)` turns a record into a catalogue example, so
  `czech_tasks.render` and `czech_tasks.checks` apply unchanged. `render.render_target(record,
  rendering)` renders it, `render.check_rendered(...)` validates an output, and
  `render.applicable_renderings(record)` lists the renderings that can express the target.

## Sampling

A task spec in the run config: the selection narrows the catalogue's `sources.select` and never
widens it.

```yaml
tasks:
  corr.diacritics_restore:
    n: 60
    sampler: diacritics_passage
    generator: diacritics_restore
    select: {text_origin: [transcription]}       # must lie inside the catalogue's selection
    length_words: [20, 120]                      # inside the catalogue's sources.length_words
    parameters: {removal: {choice: {full: 3, partial: 1}}}   # value, or a weighted choice per document
    mixture: {by: period_group, weights: {historical: 1, "1945-1989": 1, contemporary: 1}}
    max_per_component: 1
```

* **Eligibility.** It comes from the catalogue: the select lists, the document flags of
  `requires` and the length range.
  * **Error:** an unknown task, parameter or value; a selection outside the catalogue's; a task
    whose catalogue names no dataset source.
  * **Unit:** a task whose unit is not a single text (items, candidates, several documents) needs
    its own sampler.
* **Order and quotas.** Documents are taken in a seeded hash order, one instance per split
  component and task by default. Each mixture cell gets the quota `round(n · w / Σw)`. Cells
  without enough eligible documents are reported as `short`.
* **Determinism.** The same pool, seed and spec give the same instances. A larger `n` only adds
  instances.
* **Passages.** A passage is a run of whole paragraph blocks with the requested word count. If
  no block run fits (OCR or web text without blank lines), it is a run of lines inside one
  block, preferably starting and ending at a sentence boundary. Passages are contiguous, so the
  text stays locally coherent.

## Runs: resumable, incremental, fingerprinted

```bash
uv run czech-gen sample           --config configs/generation/smoke.yaml --out data/generation/smoke
uv run czech-gen generate         --config configs/generation/smoke.yaml --out data/generation/smoke
uv run czech-gen teacher-requests --config configs/generation/smoke.yaml --out data/generation/smoke
OPENROUTER_API_KEY=... uv run czech-infer run --config configs/inference/openrouter_secondary.yaml \
    --requests data/generation/smoke/teacher/requests/sum.abstractive.summary_teacher.jsonl \
    --out data/generation/smoke/teacher/runs/r1
uv run czech-infer export data/generation/smoke/teacher/runs/r1 --requests ... --out answers.jsonl
uv run czech-gen teacher-collect  --config ... --out data/generation/smoke answers.jsonl
uv run czech-gen validate         --config ... --out data/generation/smoke
uv run czech-gen status data/generation/smoke
```

* **One configuration per directory.** A run directory (`run.json`, `instances.jsonl`,
  `records.jsonl`) belongs to one fingerprint. The fingerprint covers:
  * the schema version, dataset version and build, and the splits;
  * the exclusion manifest, the mode and the seed;
  * the task specs, without `n`;
  * the semantic part of each catalogue task (inputs, parameters, target, sources, generation;
    not its instructions or examples);
  * the sampler and generator versions.

  Any other configuration is refused, with the parts that changed named. Use a new directory.
* **Resuming.** Every step can be repeated. It continues where it stopped and adds only what is
  missing. Lines are flushed as they are written, and an interrupted last line is cut off when
  the next session opens the directory. A lock prevents two writing sessions.
* **No silent duplicates.** An instance id stored with other content is an error: a sampler
  changed without a version bump. A record id that already exists is an error, unless a retry
  is explicit (`add_record(..., replace=True)`); then the latest record wins with
  `attempt` counted up.
* **Done.** An instance counts as done for a generator when it has a record of that generator,
  version and prompt.

## Smoke run (2026-12-21)

The run used `configs/generation/smoke.yaml` on v0.2 train with the bench-0.2 exclusions.

* **Pool and sample:** 57,291 documents in the pool, loaded in 9 s with 1.1 GB of memory. 119
  instances were sampled and every quota cell was filled.
* **Deterministic targets:** 60 diacritics and 39 reorder records were accepted.
* **Teacher target:** 20 summary requests went through the #5 runner (google/gemini-3.8-flash,
  a temporary teacher, under $0.01). All 20 were accepted.
* **Validation:** `validate` found no problems in the 119 records.
* **Fingerprint:** a sampler change refused the old run directory (`changed: ['samplers']`).

## Fixtures

`tests/fixtures/gen/` holds instances, records, teacher requests and every supported rendering of
the three example tasks. They are made from a synthetic corpus of invented text
(`tests/gen_corpus.py`) by `scripts/make_gen_fixtures.py`. `tests/test_gen.py` checks that they
are reproducible.

## Limitations

* **Document flags are approximations.** `headings` is "Wikipedia or Wikisource". `ocr_pair`
  means a near-duplicate link and does not yet cover Kramerius uuid links. `multi_article` means
  semANT periodicals.
* **No reuse limit across tasks.** Reuse of a document is limited within a task
  (`max_per_component`), not across tasks. A cross-task cap would make the samples depend on the
  order of the tasks.
* **Memory.** The pool holds the train split in memory (about 1.1 GB). A lazy text store can
  replace it behind the same interface if the dataset grows.
* **Fixture generators are examples.** The final task samplers and generators, teacher prompts,
  retries and adjudication belong to #22 and #23.
