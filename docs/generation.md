# Training-data generation (`czech_gen`)

`czech_gen` turns source dataset v0.2 into canonical training records. It samples task inputs
from the corpus under the benchmark exclusions. It then computes each target with a
deterministic, annotation or teacher generator, validates the record, and stores it in a
resumable run directory. Student-facing prompts are rendered from the records at export time,
so a new instruction wording or output format never needs another teacher call.

This page is the entry point: concepts, a smoke run, the CLI, and the shared reference (schema,
interfaces, sampling, runs). Task-specific generators are described in the
[task-family docs](#task-family-docs).

## Pipeline and concepts

```
dataset v0.2 ──► SourcePool ──► sampler ──► instance ──► generator ──► record ──► validate
 (train split)   (exclusions)               (input +     (local or     (target +
                                             provenance)  teacher)      provenance)
                                                                            │
                                         czech-gen export / render ◄────────┘ (docs/instructions.md)
```

| concept | meaning | code |
|---|---|---|
| pool | the train documents (validation only when configured) minus the benchmark exclusions; the only way any code reads the dataset | `pool.py`, `exclusions.py` |
| mode | `production` or `smoke`, stated in every run config; smoke records cannot be exported for training without `--allow-smoke` | `run.py` |
| purpose | `training` (the default) or `heldout_evaluation`: required for the held-out compositions, validation split only; such records are never exported ([generation_heldout.md](generation_heldout.md)) | `heldout.py` |
| task spec | one entry of a run config's `tasks:`: `n`, sampler, generator, selection, parameters, mixture | `sample.py` |
| sampler | picks a span of an eligible document and builds an instance | `interfaces.Sampler` |
| instance | a task input with the provenance of every input text; id = `<task>/<content hash>` | `schema.make_instance` |
| generator | computes the target of an instance: `LocalGenerator` (deterministic, annotation, or a projection of other records) or `TeacherGenerator` (an LLM through the `czech-infer` runner) | `interfaces.py` |
| route | one of a task's catalogue generation routes (e.g. UD gold vs. teacher annotation); a generator implements one route | catalogue `generation.routes` |
| derived task | a spec with `from_task`: its instances are built from accepted records of an earlier task in the same config | `run.py` |
| record | instance + target + generation metadata + validation status (`accepted`, `rejected`, `skipped`) | `schema.make_record` |
| run directory | `run.json`, `instances.jsonl`, `records.jsonl`, `teacher/`; one configuration (fingerprint) per directory, every step resumable | `store.py` |
| registry | the sampler and generator names a run config can use | `registry.py` |
| presentation | instruction, stated parameters, output format and layout drawn per record and epoch; never stored in the record | `present/`, [instructions.md](instructions.md) |

## Quickstart: smoke run

Needs the dataset (`CZECH_CORPUS_DATA`; when unset, `data/` in the repository) and the
bench-0.2 exclusion manifest (committed). `configs/generation/smoke.yaml` has two deterministic
tasks and one teacher task, all with the example generators of `czech_gen/fixtures.py`.

```bash
OUT=$CZECH_CORPUS_DATA/generation/my-smoke
uv run czech-gen sample   --config configs/generation/smoke.yaml --out $OUT   # 119 instances
uv run czech-gen generate --config configs/generation/smoke.yaml --out $OUT   # 99 local records
uv run czech-gen validate --config configs/generation/smoke.yaml --out $OUT
uv run czech-gen status   $OUT          # sum.abstractive: 20 unfinished (teacher not run)
uv run czech-gen render   --runs $OUT --record '<record_id from records.jsonl>' --epochs 2
```

The pool loads in seconds.

**With a teacher.** Prefer a local model. The sampled texts include restricted sources (semANT,
BUT-LCC), and sending them to a hosted service is subject to their terms (`license.redistribution`
of every document; [sources.md](sources.md)).
`configs/generation/teacher_smoke.yaml` uses the profile `configs/teachers/gemma-4-31b.nothink.yaml`
(model `google/gemma-4-31B-it` at `http://127.0.0.1:8016/v1`). Serve exactly that model on that
port in a separate terminal; vLLM runs from its own environment ([inference.md](inference.md)).

```bash
# terminal 1: the teacher server (stays in the foreground)
GPUS=0 PORT=8016 MODEL=google/gemma-4-31B-it REVISION=842da3794eaa0b77d5f08bae87a17459d91ff475 \
    VLLM=/path/to/vllm-venv/bin/vllm scripts/serve_vllm.sh --reasoning-parser gemma4

# terminal 2: wait until the server answers, then run the whole config
until curl -sf http://127.0.0.1:8016/v1/models >/dev/null; do sleep 10; done
scripts/gen_chain.sh configs/generation/teacher_smoke.yaml $CZECH_CORPUS_DATA/generation/my-teacher-smoke
```

`scripts/gen_chain.sh CONFIG RUN_DIR [N_SCALE] [ROUNDS]` runs a config to completion. It
repeats sample → generate → `teacher-run` (ROUNDS times, default 3), so that derived tasks
(`from_task`, here relevance → rerank) are sampled once their upstream records exist. It then
ends with `validate --complete` and stops at the first failed step. `teacher-run` alone only
answers instances that were already sampled; it issues, sends, collects and retries in one step
([teacher_generation.md](teacher_generation.md)). To use another port, pass
`teacher-run --base-url` when running the steps by hand.

A hosted endpoint (`configs/inference/openrouter_*.yaml`, `OPENROUTER_API_KEY`) works through
the same runner, e.g. the manual path `teacher-requests` → `czech-infer run` →
`teacher-collect`. Check the inputs' terms first, or restrict the task specs to sources whose
terms allow it (`select: {source: [...]}`).

Tests need no data (synthetic corpus in `tests/gen_corpus.py`): `uv run pytest tests/test_gen.py`.

## CLI

`czech-gen <subcommand>`; `--config C --out DIR` is a run config and a run directory.

| subcommand | does |
|---|---|
| `sample --config C --out DIR [--n-scale F]` | sample instances (incremental; `--n-scale` takes a fraction of every task's `n`) |
| `generate --config C --out DIR` | targets of the local generators (deterministic, annotation, projections) |
| `teacher-run --config C --out DIR [--tasks ...] [--max-rounds 10] [--base-url U] [--concurrency N]` | issue, send through the runner, collect and retry teacher jobs |
| `teacher-requests --config C --out DIR` | write pending teacher requests as a new immutable batch (manual path) |
| `teacher-collect --config C --out DIR ANSWERS...` | records from `czech-infer` run directories or export files (manual path) |
| `teacher-status --config C --out DIR` | open / accepted / rejected / skipped teacher jobs |
| `validate --config C --out DIR [--complete]` | re-validate every record; `--complete` also fails on sampled instances without a terminal record |
| `status DIR` | instances and record statuses per task, including `unfinished` |
| `coverage` | every registered generator with version, method and, for teachers, prompt version, budget, checks and limitations |
| `export --runs DIR... --out D [--config] [--allow-smoke]` | training messages of accepted records ([instructions.md](instructions.md)) |
| `render --runs DIR... --record ID [--epochs N] [--seed S]` | the presentations of one record |
| `pools generate\|judge\|build --out DIR` | build the instruction core pools ([instructions.md](instructions.md)) |
| `report DIR... [--comparison DIR...] [--export D] --out R [--gpus [RUN:]P=N...] [--per-cell N]` | dataset report and inspection samples; exits 1 on an exclusion violation ([pilot.md](pilot.md)) |
| `morph-agreement --config C --out DIR` | teacher-route morphology vs. UD gold on the same sentences ([pilot.md](pilot.md)) |
| `tool-agreement --config C --out DIR [--raw]` | UDPipe on the sampled UD sentences vs. the gold, by training-overlap group ([generation_deterministic.md](generation_deterministic.md#tool-silver-morphology-52)) |
| `annotate --config C [--workers N] [--factor F] [--max-docs N] [--refresh]` | fill the UDPipe annotation store of the `tool_silver` routes in advance; sampling otherwise annotates on demand. `--refresh` annotates again stored documents whose text changed ([generation_deterministic.md](generation_deterministic.md#tool-silver-morphology-52)) |

## Task-family docs

| doc | covers |
|---|---|
| [generation_deterministic.md](generation_deterministic.md) | corruption inversion, document structure, metadata and UD-annotation targets (`czech_gen/det/`) |
| [generation_documents.md](generation_documents.md) | page/OCR layout, structure restoration, text versions, edit commands (`czech_gen/det/`) |
| [teacher_generation.md](teacher_generation.md) | teacher machinery (prompts, answers, retries, ledger, teacher identity) and the first teacher tasks |
| [teacher_generation_ext.md](teacher_generation_ext.md) | further teacher tasks (`czech_gen/teacher_ext/`) |
| [generation_rag.md](generation_rag.md) | query understanding, search, retrieval evidence (`czech_gen/rag/`) |
| [generation_evaluation.md](generation_evaluation.md) | evaluation, verification and refinement tasks (`czech_gen/evaluation/`, `perturb.py`) |
| [generation_heldout.md](generation_heldout.md) | held-out compositions: evaluation routes and the guards that keep them out of training (`heldout.py`, `heldout_tasks.py`) |
| [instructions.md](instructions.md) | presentation, instruction pools and the training export (`czech_gen/present/`) |
| [pilot.md](pilot.md), [production.md](production.md), [production2.md](production2.md), [production3.md](production3.md) | the generated datasets, their configs and reports |
| [training.md](training.md) | student training on an export |

`uv run czech-gen coverage` lists what is registered; `configs/generation/` holds one config
per task group.

## Exclusions (fail closed)

Every document, whatever its role (main input, candidate, distractor, demonstration, context),
comes from `SourcePool`.

* **Splits.** `splits: [train]` by default; `validation` only when configured. The test split
  cannot be requested.
* **Manifest.** `exclusions: benchmark/bench-0.2/exclusions.json` excludes the test split, WMT in
  every split, and the documents and split components the benchmark uses. A document without
  split or component information is excluded.
* **Checks on load.** The manifest is refused unless its splits, sources, components and
  documents are lists of non-empty strings, it excludes the test split and WMT, a `manifest.json`
  sits next to it and agrees with it (benchmark and dataset version, every benchmark document
  excluded, recorded counts), and the dataset's `build.json` hash matches the manifest's build.
* **Mode.** A production run needs the manifest. A smoke run may instead use an explicit
  `exclusions_fixture`. The mode is in the fingerprint and in every record's provenance.
* **Second check.** Validation checks every source span of every record against the pool again.
* **Held-out compositions.** A run with a held-out composition must state `purpose:
  heldout_evaluation` and read only the validation split. Export, presentation and czech_train
  refuse those records ([generation_heldout.md](generation_heldout.md)).

On v0.2 with bench-0.2, 57,291 of the 57,624 train documents are in the pool; the 333 WMT
documents are excluded, and the benchmark's components are all in the test split.

## Instances and records (schema `gen-0.1`)

The fields are documented in `czech_gen/schema.py`.

* **Input fields** use the task's input names from the catalogue (`text`, `items`, `query`,
  `candidates`, ...).
* **Every input text has a provenance**, at any depth (`candidates.k1.text`). It is one of:
  * **extracted:** exactly `doc.text[start:end]`, with OCR errors, line breaks and hyphenation;
  * **transformed:** a recorded deterministic transform of its span
    (`derived: [{field, kind: "transform", transform, params}]`, e.g. `strip_diacritics` + seed);
  * **generated:** e.g. a teacher-written query (`derived: [{field, kind: "generated", generator,
    generator_version, method, model, prompt_sha256, request_sha256, from}]`); its originating
    passages are sources with role `context`, so the exclusions apply to them;
  * **given:** a text set by the task configuration, e.g. a label set
    (`derived: [{field, kind: "given", rule}]`).

  Validation recomputes extracted and transformed texts. An input without provenance, or a
  source span that explains no input, is a problem, except a `reference` source that only the
  generator reads (e.g. a manual transcription of an OCR page).
* **`sources`** lists every span: document id, split component, split, source, period, genre,
  text origin, redistribution class, role (`main`, `candidate`, `distractor`, `demonstration`,
  `context`, `reference`), the input field, offsets and the document-text hash.
* **Ids.** `instance_id` = `<task>/<content hash>`; `record_id` = `<instance_id>@<hash of the
  generation key>` (generator, version, model, settings fingerprint, prompt hash, tools).
* **Item ids are opaque** (`k3f9a1c`) and carry no order; items are stored in a seeded order that
  is never the original. Display ids (A, B, [1]) are a presentation choice.
* **Target** follows the catalogue's target type (`tasks/representations.yaml`); offsets are
  computed in code. Only accepted records have a target; a rejected record keeps its candidate
  in `validation.candidate`.
* **`validation.status`**: `accepted`, `rejected` (malformed or demonstrably wrong) or `skipped`
  (not applicable), with the problems found.
* **`generation`**: method, generator, version, route; for teachers model, provider, settings,
  endpoint fingerprint, prompt version and hash, request hash(es), attempts, usage, notes.
* **`provenance`**: run fingerprint, dataset version and build hash, splits, exclusion manifest
  and hash, mode, git commit.

Teacher requests live under `<run>/teacher/`, not in the records.

## Validation

`validate.check_instance`: the id is the content hash; task, parameters and input fields come
from the catalogue; every source is in the pool with a valid text hash and offsets; every input
text is its span or the recorded transform of it.

`validate.check_record` additionally checks:
* the record id matches the instance and the generation key;
* the copied source metadata equals the document's;
* the provenance matches the validating run (fingerprint, build, mode, manifest);
* status and target agree;
* the method is one the catalogue allows for the task, or the method of the record's route; for
  a task with routes, the primary document is eligible for that route (a teacher annotation
  never claims the gold route);
* a teacher record names its model;
* the target renders in the default representation (or, if the default cannot express it, in
  another supported one) and that rendering passes the catalogue's format validator in the
  record's input context.

Each generator adds its own checks in `validate(record, target)`. Deterministic generators
also recompute the target from the sources and compare (`det.common.rechecked`).

## Interfaces

```python
class Sampler:            # name, version; make(ctx, task, spec, doc, stratum) -> instance | None
class LocalGenerator:     # name, version, method, tools; target(instance) -> target
class TeacherGenerator:   # name, version, prompt_version, max_output_tokens, checks, diagnostics,
                          # limitations; prompt_template(); request(instance) or
                          # requests(instance) -> {part: request}; parse / parse_part -> value;
                          # combine(instance, values) -> target; feedback(problems)
# every generator: validate(record, target) -> [problems]; raise Reject / Skip;
#   SUPPORTED (parameter -> values it generates) and REQUIRED_PARAMS, enforced by check_spec when
#   the run is set up; route (None = the default route); generation_for(instance)
```

* **Samplers** read documents only from `ctx.pool`, draw positions and parameters with
  `ctx.u(...)`, `ctx.rng(...)` and `ctx.parameters(task, spec, doc, **fixed)`, build spans with
  `units` (passage, sentence run, document start, whole document) and instances with
  `schema.make_instance` and `schema.source_ref`. `GenericSampler` (`generic_text`) takes one
  verbatim unit as `text`. Deterministic samplers derive from `det.common.DetSampler`, which
  refuses unsupported configured values instead of replacing them.
* **Teacher answers** are used only if they answer the issued request (`request_sha256`) and come
  from the job's teacher; see [teacher_generation.md](teacher_generation.md).
* **Rendering** (`render.py`): `as_example(record)` makes a catalogue example so that
  `czech_tasks.render` and `czech_tasks.checks` apply; `render_target`, `check_rendered` and
  `applicable_renderings` build on it.

## Adding a task generator

1. **Catalogue.** The task must exist in `tasks/families/*.yaml` with its inputs, parameters,
   target type, sources and generation method or routes ([tasks.md](tasks.md)).
2. **Code.** Write a `Sampler` (or reuse `generic_text`) and a `LocalGenerator` or
   `TeacherGenerator` in the matching package: `det/` (deterministic and annotation),
   `teacher_ext/` (teacher), `rag/` (retrieval), `evaluation/`. Declare `SUPPORTED`,
   `REQUIRED_PARAMS` and `route`. Bump `version` (and `prompt_version`) whenever outputs change:
   versions are part of the run fingerprint, so an old run directory is then refused instead of
   mixing old and new outputs.
3. **Register.** Add the module's `SAMPLERS` and `GENERATORS` to its package's `MODULES` tuple
   (`det/__init__.py` and `evaluation/__init__.py` also collect a `TASKS` table: task id →
   (sampler, generator)). `registry.py` merges the packages and fails on duplicate names.
4. **Config.** Add a run config in `configs/generation/` (`mode: smoke` while trying it).
5. **Tests.** Add or extend a test file of the family (`tests/test_gen_*.py`,
   `test_teacher_*.py`, `test_rag_*.py`, `test_eval_*.py`) on the synthetic corpus: sampling,
   accepted targets, rejection of wrong targets, rendering. Teacher generators are tested with
   mock answers (e.g. `tests/fixtures/gen/mock_teacher.yaml` in `test_teacher_gen.py`).
6. **Presentation.** The task needs instruction cores to be exported ([instructions.md](instructions.md)).
7. **Docs.** Describe the generator, its checks and limits in the task-family doc.

## Sampling

A task spec (full key list in the `czech_gen/sample.py` docstring):

```yaml
tasks:
  corr.diacritics_restore:
    n: 60
    sampler: diacritics_passage
    generator: diacritics_restore
    select: {text_origin: [transcription]}       # inside the catalogue's sources.select
    length_words: [20, 120]                      # inside the catalogue's sources.length_words
    parameters: {removal: {choice: {full: 3, partial: 1}}}   # a value, or a weighted choice per document
    mixture: {by: period_group, weights: {historical: 1, "1945-1989": 1, contemporary: 1}}
    max_per_component: 1                         # default 1
    passages_per_document: 1                     # default 1
    # route: teacher                             # a catalogue route: its select/length_words apply
    # from_task: ret.query_generate              # derived from accepted records of that task
                                                 # (of this config, or of the upstream_runs)
```

* **Eligibility** comes from the catalogue: select lists, `requires` document flags, length
  range. An unknown task, parameter or value, a selection wider than the catalogue's, or a task
  without a dataset source is an error.
* **Quotas.** Documents are taken in a seeded hash order; each mixture cell gets
  `round(n · w / Σw)`. Cells without enough documents are reported as `short`.
* **Component cap.** Each split component offers only its first `max_per_component` documents of
  that order. The cap counts the instance's primary source: its first `main` source, or its first
  `context` source if it has no `main` one.
* **Determinism.** The same pool, seed and spec give the same instances; a larger `n` only adds
  instances and keeps the cap (checked over stored and new instances together).
* **Passages per document.** With `passages_per_document: k` the candidate list is gone through
  k times; later passes take spans that do not overlap earlier ones of the same document and task.
* **Passages** are contiguous runs of whole paragraph blocks of the requested length, or, when no
  block run fits (OCR, web text), a run of lines in one block, preferably at sentence boundaries.

## Runs

* **Fingerprint.** A run directory belongs to one fingerprint: schema version, dataset version
  and build, splits, exclusion manifest, mode, seed, task specs without `n`, the semantic part of
  each catalogue task (not its instructions or examples), sampler and generator versions,
  `continues` and `source_rules`. Another configuration is refused with the changed parts named;
  use a new directory. Teacher profiles are not part of it (records are pinned to their teacher).
* **Continuation runs.** `continues: [other-run]` (sibling directory or path) makes each task skip
  the documents those runs sampled (with `passages_per_document > 1`: their spans), while still
  counting them towards the cap. The runs must share build, exclusions, mode and splits, except that a
  run on a later dataset version may continue runs on its base version (`build.json` `base`) when its
  exclusions are the base's carried over. With the
  same specs and seed this adds exactly what a larger `n` would. Derived tasks draw on their
  parent's records, so a passage can recur across runs.
* **Upstream runs.** `upstream_runs: [run, ...]` (top level; a path in which environment
  variables are expanded, or a sibling directory) makes the accepted records of those runs
  visible to `from_task` specs, so a task can be derived from another run's records without
  repeating its upstream task (#108: language spans from #9 translations, inverse lemmatization
  from #9 teacher lemmas). Each upstream run must share this run's dataset version, build,
  exclusions, mode and splits; a missing run, an unset variable or a mismatch is an error. A
  `from_task` must name a task listed earlier in the config or present in an upstream run; with
  `upstream_runs` it may be the task itself (reversed translations, `prod3_reverse.yaml`).
  The upstream runs are part of the fingerprint. `validate` resolves derived records against
  them too.
* **Redistribution.** `redistribution: [allowed]` (top level) keeps only documents whose
  `license.redistribution` is listed, for every role (main, candidate, context), e.g. for a run that
  sends its inputs to a hosted model (#142). It is part of the fingerprint, and `upstream_runs` must
  have the same setting.
* **Case set.** `case_set: benchmark/<case set>/exclusions.json` lifts exactly one registered extra
  exclusion manifest (`benchmark/extra_exclusions.yaml`) for an evaluation run over those cases,
  e.g. a prompt re-trial on the #142 pilot cases (`configs/generation/w2q66_routes.yaml`). Only with
  `purpose: heldout_evaluation` and `mode: smoke`; every other exclusion still applies, and it is
  part of the fingerprint. As a changed sampler would draw other cases, the instances are copied
  from the case-set run (`scripts/teacher_routes_bench.py seed-cases`, checked against the case
  manifest's input hashes).
* **Source rules.** `source_rules: [wikipedia_body]` cuts Wikipedia appendix sections (Odkazy,
  Reference, ...) from the pool's documents; offsets and text hashes stay those of the full text.
* **Resource documents.** `resource_documents: [wiktionary]` adds the Czech Wiktionary entries
  as documents of the pool, split by title hash, eligible only for tasks whose `select.source`
  names `wiktionary` ([generation_deterministic.md](generation_deterministic.md#wiktionary-gold-lexical-tasks-34)).
* **Pool filter.** `pool: {sources: [wikipedia, wikisource, psp]}` loads only documents of those
  sources (a smaller pool in memory). Part of the fingerprint. The licence classes a hosted
  teacher may see are the run-level `redistribution: [allowed]` (czech_gen/policy.py), also applied
  while loading.
* **Batches.** `sample --n-scale f` samples `ceil(f · n)` of every task into the same run; a later
  larger factor or the full config extends it ([production.md](production.md)).
* **Resuming.** Every step can be repeated and adds only what is missing. Lines are flushed as
  written; an interrupted last line is cut off on the next open. A lock prevents two writers.
* **No silent duplicates.** An instance id stored with other content is an error (a sampler
  changed without a version bump). An existing record id is an error unless the retry is
  explicit (`add_record(..., replace=True)`); the latest record then wins with `attempt` counted up.
* **Completion.** `validate --complete` fails if a sampled instance has no terminal record (e.g.
  `teacher-run` stopped at `max_rounds` with open jobs); `status` lists them as `unfinished`.
  Short cells are not unfinished.
* **Request batches.** Teacher requests are immutable numbered files
  (`teacher/requests/<task>.<generator>.batch-NNN.jsonl`).

## Fixtures

`tests/fixtures/gen/` holds instances, records, teacher requests and every supported rendering
of the three example tasks of `czech_gen/fixtures.py`, made from invented text
(`tests/gen_corpus.py`) by `scripts/make_gen_fixtures.py`; `tests/test_gen.py` checks they are
reproducible. `mock_teacher.yaml` is the mock endpoint of the teacher tests.

## Limitations

* **Document flags are approximations** (`pool.FLAGS`): `headings` means Wikipedia or Wikisource;
  `ocr_pair` means an OCR document with a near-duplicate link (not Kramerius uuid links);
  `multi_article` means semANT periodicals.
* **No reuse limit across tasks.** `max_per_component` limits reuse within a task; a cross-task
  cap would make samples depend on task order.
* **Memory.** The pool holds the train split in memory (about 1.1 GB).
