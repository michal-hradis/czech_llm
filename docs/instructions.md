# Student-facing presentation: instruction pools, identifiers and training export (#24)

How a canonical record becomes a chat training example, and how the instruction pools and the
static training export are made. Read it to change instructions, output formats or the export,
or to add a task to the presentation. The task-level conventions it builds on (target types,
renderings, held-out items) are in [tasks.md](tasks.md); how records are generated is in
[generation.md](generation.md).

Canonical records hold a task's parameters, input and target. They hold no instruction, no
output format and no identifiers shown to a student. `czech_gen/present` turns a record into a
training example, a user message and an assistant answer, and draws a new presentation for each
record and epoch:

* **Core.** The task instruction, drawn from the task's pool.
* **Stated parameters.** Clauses for the parameters the target depends on.
* **Format clause.** The specification of the drawn output rendering.
* **Input layout.** Wrappers, labels, item order and displayed identifiers.

The record's semantics never change. The parameters choose compatible cores and the wording
that states them. Presentation choices are free only where the canonical target does not depend
on them.

```
from czech_gen.present.compose import Presenter
from czech_gen.present.export import epoch_examples
p = Presenter()                                     # catalogue + tasks/presentation
ex = p.example(record, seed=0, epoch=3)             # {"messages": [user, assistant], "meta": {...}} or None
for ex in epoch_examples(p, records, epoch=e): ...  # the rendering API for per-epoch variation

uv run czech-gen export --runs RUN ... --out DIR    # static export: DIR/train.jsonl + manifest.json
uv run czech-gen render --runs RUN --record ID [--epochs N]   # one record's presentations
```

To try it without data, render a record of the test fixture:

```
uv run czech-gen render --runs tests/fixtures/gen \
    --record 'corr.diacritics_restore/17803bcbd23efe39@25a9a6427de5a6ae' --epochs 3
```

## Semantic parameters and presentation

| | determines the target | where |
|---|---|---|
| partition parameters (e.g. `unit`, `mode`, `scope`, `operations`) | yes | a core is written for each combination of their values (a cell) |
| stated parameters (e.g. `length`, `tag_names`, `may_be_none`, the label set, the selected words) | yes | a clause appended to the core, unless the core states the parameter itself |
| unstated parameters (e.g. `noise_level`, `n_items`, `difficulty`) | no, or the input shows it | never mentioned |
| supported values (e.g. `tagset_scope: upos`, `cutoff: none`) | yes | a record with another value is never presented |
| rendering, wrapper, labels, id scheme, item order, position | no | drawn per example |

`tasks/presentation/tasks.yaml` declares, for every presented task (106 of the 125), each catalogue
parameter as partition, stated, unstated or restricted to supported values. A record of a task
without a declaration is not presented. `spec_problems()` (`compose.py`, tested) checks that the
declarations cover every catalogue parameter, so a parameter added to the catalogue cannot be
silently dropped.

## Specification files (`tasks/presentation/`)

| file | content |
|---|---|
| `tasks.yaml` | per task: partition, stated clauses with conditions, input fields and kinds, renderings (exclude, require, render options), shuffle, empty-answer clause, unstated/supported parameters |
| `formats.yaml` | per rendering: 2–3 equivalent format clauses (the first is the catalogue's), optional empty-answer clauses; `optional` marks plain-text renderings whose clause may be left out in terse and user-request styles |
| `layouts.yaml` | instruction position, input wrappers (label, quotes, XML tag, code fence, bare), field labels, id schemes and decorations, with shares |
| `seeds.yaml` | how the catalogue's instruction seeds enter the pools: the cells they presuppose, the parameters they state, the renderings their wording fixes, their own output format, exclusions |
| `pools/<task>.yaml` | the core pool of a task (generated; see below). Most presented tasks have one; the other presented tasks draw only from their catalogue seeds |
| `pools/report.md`, `report.json` | coverage, counts and deduplication of the pools |

The spec version (`presentation_version` in every example's meta) is a hash of these files and
of the pool versions.

## Composition

For a record, seed and epoch, every choice is `stable_unit(seed, record_id, epoch, part)`:

1. **Layout.** The draws are the instruction position, the wrapper, the labels, the id scheme
   and the id decoration. An input with several fields always names each field.
2. **Displayed input.** Items and candidates are shown with displayed identifiers, described in
   the next section. Their order is shuffled only where it is not semantic: `seg.reorder`,
   `ret.rerank` and `ret.relevance_classify`. The input order of `seg.intruder` is the text order.
3. **Rendering.**
   * The draw is among the task's supported renderings, minus the held-out representations of
     `tasks/variation.yaml` and minus those excluded or not applicable for the parameters.
   * The task's default rendering comes first with probability `default_share` (0.4).
   * A rendering is used only if the catalogue renderer expresses the target losslessly, and
     only if the output passes `check_output` in the displayed context: the displayed items,
     the label set, the number of selected tokens and the ranking length. Otherwise the next
     rendering is tried.
4. **Core.**
   * The style is drawn by the catalogue shares (`tasks/variation.yaml`).
   * The core is drawn among the compatible cores of that style. A core is compatible when its
     cell matches, its fixed renderings include the drawn one, its placeholders can be filled,
     and it has no held-out mark.
5. **Instruction.** The parts are joined in this order: core, stated clauses, format clause,
   empty-answer clause.
   * **One form of address** (#65, `czech_gen/present/register.py`). The clause templates are
     written informally (second person singular). They are put into the core's register: a
     formal core (`Seřaďte…`) gets formal clauses (`Zopakujte…`), an informal core keeps them. A
     neutral core (no second-person verb, e.g. `Text bez diakritiky:`) takes the register of its
     first addressed clause. The conversion is a closed table of the verbs and pronouns that
     occur in the clause templates (`CLAUSE_VERBS`, inverted for formal → informal), not a
     rewriter of arbitrary Czech. Quoted strings, placeholders, tags and ALL-CAPS markers are
     left alone, and a word after a preposition is not a verb (`Bez oprav`). A test converts
     every clause template both ways and back. The wording `fill_values` writes into clauses
     (`label_clause`, `line_template`) follows the register too. The example's
     `meta["register"]` records it, and `Presenter.fill_addressed` recomputes a clause text in it
     (used by `eval.instruction_compliance` to find the requirements verbatim).
   * The empty-answer clause is added when the task allows an empty or unchanged answer.
   * A seed whose wording specifies its own output (`format: own`) gets neither clause.
   * In terse and user-request styles, half of the plain-text renderings leave the format
     clause out.
6. **Demonstration** (`with_demonstration`, 10% when enabled; **off by default in the export**:
   longer contexts, and the benefit for small models is not established).
   * Never added when the instruction names something specific to the input (selected words,
     the word and its categories, a label subset or the period labels, the first item), since
     the demonstration shares the instruction.
   * Candidates come from an index by task and partition/stated parameter values built once
     per demonstration list; at most 8 are tried per example.
   * The demonstration is a worked example of the same task, the same stated and partition
     parameters, and the same rendering.
   * It comes from another record of the export with a different source component, and is shown
     in the same layout.
   * Only accepted training records are used, so a demonstration can never come from the
     benchmark.

Instruction–answer consistency (beyond the format check):
* Ranking clauses ask for **all** passages (`cutoff: none`); `graded_lines` is not offered for
  `ret.rerank`, whose cores ask for an order (grades in input order are
  `ret.relevance_classify`).
* `flagged_spans` is not offered for `corr.spelling_correct` and `corr.ocr_correct`, whose cores
  ask to correct (flagging is `corr.ocr_flag`).
* May-be-none clauses of `seg.intruder` and `seg.insertion_point` do not prescribe an answer;
  the empty-answer clause does („Žádný“).
* Unlabelled span JSON (highlights) says that `typ` is null.

Parameter-consistent rendering:
* **POS tagging.** `tag_names` chooses the values. With `upos_codes` the output has UD codes
  and a clause says so; with `czech` it has Czech names. `include_punctuation` keeps or drops
  punctuation tokens and is stated. `tagset_scope: school_10` is not presented.
* **Selected-word lemmatization and tagging.** The output covers only the selected tokens; the
  checker is given their number. The clause names the words in singular or plural agreement.
  `lemmatized_text` (all words) is offered only for `all_words`.
* **Feature identification.** The clause names the word and the requested categories, or
  "all categories" for `all`, and says what to write for a category that does not apply.
* **NER.** The label set (all or subset) and `allow_nested` are stated. Span renderings name the
  types.

## Displayed identifiers (`czech_gen/present/ids.py`)

Records keep stable canonical item ids (hashes such as `k14fbd2`). Displayed ids are assigned
in presentation order from a scheme drawn per example:

* `A, B, …`
* `a, b, …`
* `1, 2, …`
* `0, 1, …`
* arbitrary codes `K4, P7, …`

They are shown with a decoration such as `[A] …`, `A) …`, `(A) …`, `A: …` or `A. …`. The
displayed ids therefore carry no information about the answer. `remap_target` expresses the
target in displayed ids:

* **Ordering.** The ids in the canonical order. `reordered_text` and `renumbered_items` carry
  no ids, and renumbered lines are always numbered from 1, whatever the displayed scheme.
* **Ranking.** Candidates with equal grades are ordered by their presentation position, as in
  the canonical rule ("within a grade in presentation order"). The grades are keyed by
  displayed ids.
* **Selection.** The selected ids, in presentation order.
* **Per-item labels.** Keyed by displayed id, in presentation order.

Insertion points (`seg.insertion_point`) keep the numbered markers of the text: they are part of
the input. `canonical_answer` reads an id-based answer back into canonical ids. The tests check
this round trip for every scheme and for each ordering, ranking, selection and per-item rendering.

The example ids in a format clause (e.g. "např. C, A, B") are a sample of the displayed ids. They
are drawn from the record id alone, independently of the target, so they cannot hint at the
answer. This is tested.

## Instruction pools (`czech_gen/present/pools.py`)

A pool holds the cores of one task: the catalogue seeds, annotated by `seeds.yaml`, plus
generated cores. Generation, checks and judging are configured in
`configs/presentation/pools.yaml`:

```
OPENROUTER_API_KEY=... uv run czech-gen pools generate --out DIR    # Gemma 4 31B (Apache 2.0)
OPENROUTER_API_KEY=... uv run czech-gen pools judge    --out DIR    # Claude Sonnet 5.5, filter only
uv run czech-gen pools build --out DIR                              # tasks/presentation/pools/
```

* **Generation.**
  * Tasks get a pool only if they have an entry under `tasks:` in `configs/presentation/pools.yaml`
    (23 in pool version 1). To add one, write its `brief` (and `cells`, `fixed`) there and run
    `pools generate --tasks T`, then `judge` and `build`.
  * There is one request per task, cell and style (terse, descriptive, precise, user request),
    each asking for up to 20 cores.
  * A request gets the task brief, the cell's meaning and the input fields. It also gets the
    choices stated elsewhere, which the core must not state, and the task's non-held-out seeds
    without stated parameters, for orientation.
  * A rotating hint varies grammatical form: ty-/vy-forms, questions, infinitive and nominal
    style.
  * Temperature is 1.0 with a per-request seed.
  * The generator, Gemma 4 31B, is an Apache 2.0 model, so its cores may be training data
    ([teachers.md](teachers.md)).
* **Cheap checks.** In request order, a candidate is rejected for any of these:
  * a placeholder other than the task's (`{to_lang}` in translation);
  * 3–60 words not respected;
  * output-format or answer wording (JSON, identifiers, "odpověz pouze", „Žádné“, BEZ ZMĚN …);
  * digits;
  * not Czech;
  * no final punctuation;
  * a paraphrase of a held-out catalogue instruction (char-trigram Jaccard ≥ 0.55);
  * a near-duplicate of a seed or an earlier core of the task (≥ 0.7).
* **Judge.**
  * Batches of 40 cores of one cell go to the judge. A batch with a truncated or unparsable
    answer is judged again in batches of 8.
  * A core is rejected for any of these problems:
    * `meaning`: the core asks for another task or variant;
    * `unnatural`: the Czech is not natural;
    * `hint`: an example or a hint about the answer;
    * `format`: an output format;
    * `fixed`: a choice that a stated clause makes;
    * `specific`: an assumption about the input.
  * The judge's text never enters a pool: only accept/reject decisions are used, as filtering.
* **Pools added by #136.** Generated by Gemma 4 31B and judged by Claude Haiku 5.5, a cheaper
  filter. The per-task `judge` and per-cell `judge_cells` settings choose the judge, and its runs
  go to `judge-<config stem>/`. The pool file records it (`judge`, `cell_judges`). `target`
  overrides the priority target, and `cell_descriptions` describes an extra cell. A `{command}`
  core (`morph.syntax_constituents`, `ext.lexical_match`) must keep the command a separate
  sentence and be informal, because the command is written in the ty-form (checks
  `command_frame`, `command_register`). The working directory is
  `$CZECH_CORPUS_DATA/presentation/pools-2`, a copy of `pools-1` plus the new requests: the
  version 1 pools rebuild byte-identically from it. Cost: generation $0.03, judging $0.04.
  Judge verdicts are keyed by batch, so a changed check that removes candidates of a task
  requires judging that task again.
* **Second batch (#136, pool version 2).** The 34 presented tasks over 1,000 examples that a
  single seed still dominated got pools of target 40 by the same route (cost: generation
  $0.06, judging $0.09). Where a brief listed the possible answers (`sem.nli`,
  `sem.claim_verify`, `eval.citation_check`), the judge first rejected cores that described
  them as stating the labels; revision 2 of these briefs allows a description in the core's
  own words and leaves only the exact label words to the stated clause. Tasks whose input
  placeholder has no stated clause require it in the core (`ext.schema_records` `{schema}`,
  `sum.focused` `{focus}`, `ret.query_classify` `{label_set}`).
* **Wave 2 (#28, #136).** New cells `seg.split` unit=clause and `corr.abbreviation_expand`
  scope=selected (judged by Gemma via `judge_cells`), and pools for eight tasks that had only
  catalogue seeds (`ret.query_clarify`, `ret.evidence_sufficiency`, `ext.atomic_claims`,
  `seg.structure_restore`, `corr.ocr_consolidate`, `ext.metadata`, `seg.section_type`,
  `cls.taxonomy_generate`, target 30–40), generated and judged by Gemma 4 31B. Merged into the
  existing pools by cell (other cells unchanged). After the build, generated cores of `ext.metadata`
  that ask for "all" metadata (the fields are stated per record) and of `ext.atomic_claims` that ask
  only for facts (opinions and assumptions are claims too) were removed. `metadat*` is on the
  lexicon allow list. `comp.filter_sort_extract` keeps its seven catalogue seeds (two placeholders
  in every core).
* **Lexicon check (build).** The judge lets misspelt or invented forms through ("Urč", "vyjmij",
  "Doplněte", "vyestrahovat"). `checks.lexicon` drops at build a generated core with a word that
  MorfFlex does not know, minus an allow list of valid technical words (`lemata`, `koreference`).
  It removed 3.7% of the generated cores of all pools (209 of 5,595). It runs after the judge,
  so judge batches stay valid. The build needs the morph extra
  (`uv run --extra morph czech-gen pools build ...`) and the morfflex resource.
* **Top-ups.** `extra_requests` adds full-size requests for a task after a first build. A task's
  `revision` regenerates only that task after its brief changes. Stored answers of the other
  tasks stay valid, and answers to outdated requests are ignored.
* **Build.**
  * Up to 1.5× the quota is kept per cell and style.
  * 10% of the generated cores are held out (`heldout: true`, by a stable hash) to test
    instruction generalization. Held-out catalogue seeds are held out as well.
  * The pool files record the pool version, the generator and judge models and their config
    fingerprints, and each core's cell condition, style and origin.

Targets of training cores per pooled task, by catalogue priority (`targets` in `pools.yaml`):

| priority | target |
|---|---|
| 1 (frequently sampled) | 120 |
| 2 (common) | 60 |
| 3 (specialized) | 30 |

The current counts, per cell and per style, are in `tasks/presentation/pools/report.md`.

## Training export (`czech_gen/present/export.py`)

`czech-gen export` (config `configs/presentation/export.yaml`) reads the accepted records of the
given runs. By default it takes only production records with the configured dataset version
(v0.2) and the definitive benchmark exclusions (bench-0.2, not the fixture); smoke and fixture
records need `--allow-smoke` (training-infrastructure tests). Records of a held-out composition,
and all records of a held-out evaluation run, are never exported, not even with `--allow-smoke`
([generation_heldout.md](generation_heldout.md)). It writes one example per record
and presentation (`presentations: 1` by default) in record-id order, plus a manifest. The
manifest holds:

* the configuration;
* the presentation and pool versions;
* the runs and their fingerprints;
* counts by task, rendering, style, core origin, id scheme and wrapper;
* the skipped records, counted by reason, and the demonstrations;
* the SHA-256 of the output.

The same runs, configuration and code give a byte-identical file (tested). Each example's meta
records:

* the record, task, seed and epoch;
* the core (id, style, origin) and the rendering;
* the format clause variant, and whether it was omitted, own or empty;
* the stated-clause variants;
* the layout and the id mapping;
* the demonstration;
* the sources (document, component, redistribution), the label quality and any projection;
* the versions.

**Exact projections.** These reuse annotations without a teacher call (`configs/presentation/export.yaml`):

| task | projection | target |
|---|---|---|
| `morph.lemmatize`, `morph.pos_tag` | `all_words` → `selected` | the same tokens, with 1–3 selected words (POS: one word). Only words whose form occurs once in the text are used, so naming the word identifies it. |
| `ret.relevance_classify` | several → single (#65) | one graded passage of a multi-passage record (`n_candidates: 1`), relevant in half of the draws when the record has both kinds; records with criteria are not projected. Single-passage cores were otherwise never eligible. |
| `ret.rerank` | listwise → pairwise (#65) | two passages with different grades, the more relevant (grade > 0) first; only from complete listwise rankings (`cutoff: none`) with at least three graded passages. Pairwise cores were otherwise never eligible. |
| `ext.ner` | `all` → `subset` | The spans of 1–3 of the types. Present types are preferred; 20% are drawn from all types, which can give an empty answer. Nested annotations (`allow_nested: true`) always qualify. Flat annotations qualify only if every left-out span is one word or a date (#136). Otherwise the left-out span could hide an entity inside it: "Praze" in "Univerzita Karlova v Praze" is not annotated, and a subset without organizations would miss it. In the prod-export-v4 runs this raises the eligible `all` records from 15,021 to about 33,500 of 38,351. |
| `ext.ner` | `excluded` → `titles` (#136, `ext.ner.titles`) | Person names including the academic titles written directly before or after them (`prof. MUDr. … , CSc.`; a closed list, `czech_gen/titles.py`). The original record then states "bez titulů", so both requests appear on the same input with distinct targets. Not derived when the annotation already put a title into a person span. Functions and roles (`starosta`) stay outside: that would need a teacher. 995 of the 38,351 `all` records of the v4 runs qualify. |
| `ext.ner` | `roles` → `names`, `no_parties` → `all_orgs` (#136, `ext.ner.scope_contrast`) | The contrasting request on the same text of a `ner_scope_teacher` record (docs/teacher_generation_ext.md): the person names without roles and titles (`roles: excluded`, `titles: excluded`), or every organization with the parties (`organizations: all`), from the annotation the record keeps in `target.components`. Only records with a role (or a title) or a party; the excluded / all clauses are stated only there (`_roled`, `_parties`). |
| `ext.relations` | relation set → 1–2 types (#136) | The records of 1–2 of the 3 or more requested relation types: exact, because the teacher listed every relation of the larger set. A type with records is included in `present_share` (0.85) of the projections, so the narrower request mostly has an answer (the v4 records are 48% empty). The `relation_set` input keeps the definitions of the kept types. |
| `ext.events` | fields → fewer fields (#136) | The same events with one of the configured `field_sets` that is a proper subset of the record's fields (always with `udalost`); skipped if two events become identical. `date_expressions` is dropped with `datum`. |

A projected record gets the id `<record_id>~selected` / `~subset` (`~single`, `~pairwise`, `~titles`, `~names`, `~all_orgs`, `~relations`, `~fields_subset`) and
`generation.projection = {from, rule}`. Each projection applies to the configured `share` of the
eligible records.

**Variants** (#136, `variants` in the export config) replace a share of a task's records by the
same record under another stated parameter whose target follows exactly from the annotation (id
`<record_id>~<rule>`, `generation.variant`, counted under `counts.variant`). The rules of a task
are exclusive:

| task | rule | target |
|---|---|---|
| `ret.rerank` | `relevant_only` | the candidates graded ≥ 1, possibly none („Žádná“) |
| `ret.rerank` | `top_k` | the k best, with k on a grade boundary (`top_k_values`: the k-th and (k+1)-th candidates differ in grade), so the set does not depend on tie-breaking |
| `seg.reorder` | `anchor_first` | unchanged; the instruction names the first item |
| `morph.pos_tag` | `upos_codes`, `include_punctuation`, both | the same tokens, rendered with UD codes and/or punctuation (whole texts only) |
| `ret.relevance_classify` | `binary` | the same labels; only records without a „částečně relevantní“ grade |

The rerank cutoffs are also generated directly (`rerank_from_relevance` with a configured
`cutoff`, `rank_from_grades` v2). Cutoff records draw cores from their own pool cells. A
ranking task declares `core_defaults: {cutoff: [none]}` and `extra_cells` in `tasks.yaml`: a
core without a cutoff condition orders every passage. The ranking format clauses have cutoff
`variants` ("vybraných pasáží", with an empty clause), resolved by `Presenter.format_spec`.

**Label balance** (#136, `balance` in the export config). Caps the share of a value per task,
after variants and projections. The value is the record's single label (target labels, every
item's label, or the enum values of every record row when they agree), `empty`, `mixed`, or a
field of the record rows (`key: "field:rozhodnuti"`). A task can have several caps. Leaving out
records of one value raises the share of every other value, so `balance_counts` applies the caps
again, each with the current total, until nothing changes. The result is the largest count per
value that keeps every cap; uncapped values are kept whole. A stable random subset of the
over-cap records is left out, and the export checks the caps on the records it keeps. A share
outside [0, 1], an unknown key, or caps that only an empty task meets are errors. That happens
when every value present is capped and the caps sum to less than 1. The manifest's `balance`
gives each value's count before and after and its share after, and every left-out record is
counted under `not_exported` as `balance:<task>:<value>`.

**Overlapping human targets** (#137, `target_overlap` in the export config,
`czech_gen/target_spans.py`). The writing routes take verbatim passages of source documents, and
routes or runs can pick the same passage (record ids do not show it, the source spans do). Of the
records of these tasks whose targets overlap by more than `max_overlap` of the shorter span, the
first by the `priority` list of tasks, then by a stable hash of the seed and record id, is kept;
`max_per_document` caps the kept targets per document. The manifest's `target_overlap` gives each
task's count before and after; left-out records are counted under `not_exported` as
`target_overlap:<task>`. On `prod4-writing` plus the brief pilot and `rw.expand_notes` (61.6k
records), `max_overlap: 0.5, max_per_document: 2` leaves out 7.2k `gen.text_from_brief` and 0.3k
`gen.continue` records.

**lexical_overlap re-check** (#136, always on, `export.overlap_gate`). Records stating
`ret.query_generate` `lexical_overlap: avoid` are checked at export with the current gate
(`shared_terms`, [teacher_generation.md](teacher_generation.md)), whatever generator version
made them. Records accepted before the gate was enforced, or under an earlier version of it,
can break the stated rule. If a query shares a word with the passage, the record is restated as
`lexical_overlap: allowed`. Its queries are valid there, so this is a relabel (`counts.relabel`,
`meta.relabel` with the shared words). If a query points at the passage instead („tento
předpis“), no variant allows it, and the record is left out (`not_exported`
`lexical_overlap_deictic`). The stored runs are not changed. None of the 29 prod-export-v4 runs
has an `avoid` record (every record with the parameter states `allowed`), so the re-check changes nothing
there. It matters for the #136 trial runs and the next teacher runs.

`configs/presentation/export_v5_example.yaml` proposes values for the next export: the v4
settings plus variants, caps, titles, and demonstrations on. A re-export of the 29 prod-export-v4
runs with it (on sophie4, `$G/i136-export-v5ex`, before the titles projection was added) gave
these results:

* **Size.** 1,876,908 examples (v4: 1,895,730).
* **Variants.** pos_tag upos 6,843, punctuation 3,004, both 2,034; reorder anchor_first 8,084;
  relevance binary 9,812; rerank relevant_only 3,779, top_k 3,655.
* **Caps** (records left out):
  * `cls.topic` „jiné“: 10,070 → 4,310 (−5,760);
  * `ext.relations` empty: 5,692 → 2,136 (−3,556);
  * `ret.evidence_sufficiency` odpovědět: 15,085 → 8,696 (−6,389);
  * `cls.text_type` zpráva: 3,918 → 2,800 (−1,118);
  * `cls.custom_categories` „jiné“: −141.
  * The fixed-point `balance_counts` gives the same counts from the same before-counts (checked
    on the `i136-export-v5ex2` manifest), except `ret.evidence_sufficiency` odpovědět 8,697
    instead of 8,696: the earlier code lost one record to floating-point rounding (8,697 of
    14,495 is exactly the 0.6 cap). The example config has one cap per task, so the stale
    totals of the earlier loop did not matter there.
* **Caps without effect.** The `ret.relevance_classify` and `sem.assertion_status` caps do not
  bind. Their skew is within multi-item records (only 7.6% of relevance records have every
  passage irrelevant; 43% of assertion records are all „text to tvrdí“), so caps on whole
  records cannot fix it. Sampling has to: candidates that are partly relevant, hints for
  modal and conditional sentences.
* **Demonstrations.** 137,289 examples (7.3%).
* **Core concentration.** Tasks with over 1,000 examples whose most frequent core gives more than
  half of them: 46 in v4, 34 here. The 16 newly pooled tasks fell, for example `rw.shorten` 99%
  → 7%, `sum.faithfulness_check` 100% → 6%, `sem.multi_passage_qa` 94% → 4%. After the second
  pool batch (a re-export with the same config, `i136-export-v5ex2`, 1,885,870 examples, now
  with the NER titles projection): **none of the 108 tasks with over 1,000 examples**, so the
  acceptance criterion of #136 holds, e.g. `sum.structured` 93% → 13%, `sem.assertion_status`
  82% → 5%, `sum.extractive` 81% → 5%, `ext.quotations` 76% → 3%. Five tasks without a pool
  are just under the limit (`ret.query_clarify` 49.2%, `ext.atomic_claims`,
  `ret.evidence_sufficiency`, `seg.structure_restore`, `corr.ocr_consolidate` 48–49%) and are
  the next pool candidates.

**Content rules** (`exclude` in the export config, `export.content_problem` and
`export.accepted`). Accepted records that should not be training targets are left out, stay in
their runs and are counted under `not_exported`:
- `contradicted_facts` drops `gen.data_to_text` records (route claims, #36) whose fact list
  contains the deliberately contradicted claim made for `eval.claim_coverage`. The text would
  state a false fact about a real entity. The coverage records are kept.
- `stale_highlight_instruction` drops response-evaluation records (`flawed_response`,
  `compliance_response`) that embed a `ret.relevant_span_highlight` JSON instruction from before
  the #7 fix. That instruction asked for `"typ": null` while the answer has `"relevantní"`
  (390 records of prod-eval-r2).
- `conflicting_sufficiency` compares records: `ret.evidence_sufficiency` records with the same
  input and parameters but different decisions keep the original projection and drop the
  teacher records (#108's route over #9 bundles; 110 in prod-export-v3).
- Response-evaluation records whose upstream record was dropped by `contradicted_facts` or
  `conflicting_sufficiency` are dropped too (`upstream_excluded`). The response samplers also
  skip records that a content rule excludes, so new runs never take such an answer as correct.

**Single records** can be left out with `drop_records` in the export config: the path of a JSON file
`{record id: reason}`, kept with the runs. They are counted under `not_exported` by reason
(`configs/presentation/export_prod3.yaml`).

**No semantic filter at export.** Records come in validated by generation. The export enforces
only format, identifier and grounding constraints, through the renderer and the catalogue's
format checks in the displayed context, so an invalid presentation is never written.

## Prompt structure (#138)

`czech_gen/present/structure.py` varies the structure of an example around the composed
instruction; the export applies it when its config has a `structure:` block
(`configs/presentation/export.yaml`; without it every example is one user turn, positioned by
`layouts.yaml`). The wording is in `tasks/presentation/structure.yaml` and
`tasks/presentation/english.yaml`. It is a re-export only: no new records and no teacher calls.
Every draw is `stable_unit(seed, record_id, epoch, "structure", part)`, so the same seed gives the
same export. `epoch_examples(..., structure=cfg["structure"])` gives the same per epoch.

| structure | share in `export.yaml` | what changes |
|---|---|---|
| position | before 0.6, after 0.25, split 0.15 | split: the core (the short task) before the input, the stated, format and empty-answer clauses after it; only when there are such clauses |
| system message | none 0.75, generic 0.1, task 0.08, instruction 0.07 | generic: a fixed assistant description; task: names the catalogue task („Jsi asistent pro úlohu „Abstraktivní shrnutí“.“); instruction: the whole instruction is the system message and the user turn is only the input |
| English instruction | 0.1 of the examples of the listed tasks and renderings | an English instruction over the unchanged Czech input and answer |
| combined requests | 0.15 of the eligible same-text groups, at most 2000 per task pair | an extra example: two requests about one text, one answer with a heading per part |
| follow-up turns | subset 0.15, correction 0.08, reformat 0.03, bullets 0.05, shorter 0.5 of the eligible records (`export_v5_example.yaml`) | an extra two-turn example |

**Direction words.** An instruction that points forward („následující text“, „níže“,
"following", "below"; prefixes match inflected forms) is never put after the input, one that
points back („výše“, "above") never before it. Some catalogue seeds and generated cores have
such words, which the plain `after` position of `layouts.yaml` (20%) still ignores.

**English instructions.** `english.yaml` (version 2) lists the 15 tasks whose English rendering
stays exact: 486k of the 1.9M examples of the integrated re-export (the first six tasks: 199k, which gave 15,303 English examples at share 0.1):
* corrected text, unchanged marker, edit list: `corr.diacritics_restore`, `corr.spelling_correct`,
  `corr.punctuation_restore`, `corr.capitalization_restore`, `corr.grammar_correct`,
  `corr.whitespace_hyphenation` (no unchanged marker);
* plain and JSON text: `sum.abstractive`, `sum.title`, `hist.modernize`, `rw.paraphrase`,
  `rw.simplify`, `rw.register_transfer`, `rw.shorten`;
* text lists (bullets, numbered, comma-separated, JSON array): `sum.keywords_generate`,
  `ret.query_generate`.

Other renderings of these tasks, and all other tasks, keep the Czech instruction. Not included:
label tasks and NER, whose label names and answer markers are Czech and would have to be quoted
inside an English sentence; translation, where the instruction language and the target language
interact; tasks with several inputs. Stated clauses with a parameter are filled like the Czech ones
(`{max_words}`, `{n}`, the given expression `„{keep}“`; the number of queries in English words,
"three queries"). The instruction is composed like the Czech one:
* an English core from `tasks/presentation/pools_en/<task>.yaml`. These are made by the same pool
  pipeline (`configs/presentation/pools_en.yaml`, `language: en`): the English generation prompt,
  checks for English (no Czech letters or words) and English format wording, and a Gemma 4 31B
  judge. Pool version 2: 376 training cores and 44 held out over 15 tasks (version 1 had the first
  six tasks; their requests and cores are unchanged), cost about $0.02 in all. `rw.shorten` (12
  cores, only terse and user-request styles passed the judge) and the rewriting tasks (13-19) have
  the smallest pools; `corr.capitalization_restore` and `rw.shorten` have no held-out core;
* the English text of every stated clause, under the same conditions as `tasks.yaml` (tested);
* the English format clause of the rendering. „BEZ ZMĚN“, „Žádné“ and „původní → opravené“ stay
  quoted literally, since they are the answer strings;
* „Answer in Czech.“ (or a variant) for tasks whose answer is new text (summaries, titles,
  modernization, rewriting, keywords, queries). The corrected texts are the input itself.

The input label is English (`Text`, `Passage`, `Input`) and the wrapper is the drawn one.
`english: {cores: heldout}` uses only the held-out English cores, for evaluating instruction
generalization in the English structure. The example's `meta.core` then names the English core,
with `language: en`.

**Two requests in one message** (`combined`). Two accepted records qualify when:
* both are of tasks listed in `combined.tasks`;
* both show only a `text` input, and the displayed text is identical;
* their source components are the same, so they are always in the same split;
* their tasks differ;
* together they cover no reserved held-out composition.

The held-out check uses the catalogue's `composes` of `comp.ocr_extract_normalize` and
`comp.translate_extracted`, widened by `heldout_related` in `structure.yaml`. For example,
`ext.keyphrases` counts as `ext.ner` and `corr.ocr_flag` as `corr.ocr_correct`, so no extraction is
ever combined with an OCR correction or a translation.

Each request is the instruction the presenter composes for its record, from a presentation:
* whose format clause does not say "only" or "nothing else" („pouze“, „jen“, „nic jiného“),
* that is not a seed with its own output format,
* whose answer is not empty,
* and whose form of address matches the other request.

A variant clause defines the combined answer: `Úkol 1:` / `Úkol 2:`, `1)` / `2)`, or `### Odpověď 1` /
`### Odpověď 2` on their own lines, each heading followed by that request's answer. The input is
shown once, after the requests. Both records also keep their own single examples. The example's
`meta.task_id` is the first part's task; `meta.structure.parts` names both records, tasks,
renderings and cores.

**Follow-up turns** (`followup`). The first turn is another presentation of an accepted record,
not the record's single example, with its answer. The second user turn asks for an exact
derivative of the same canonical target, and the second answer is that derivative:
* `subset`: an `ext.ner` record of all types with nested annotation, then „A teď z toho vypiš jen
  osoby a místa.“ The answer is the all → subset projection (as in the export projections), in the
  first turn's rendering. It must not be empty and must differ from the first answer. A single
  requested type is listed without type labels, as in every single-type NER answer, so the
  phrases do not promise an unchanged layout.
* `correction`: the first turn asks for a subset of types (a projection), then „Ne, myslel jsem
  data.“ The answer is another non-empty subset projection of the same annotation.
* `reformat`: any record whose target type is in `reformat_types` (text lists, spans, records,
  labels): „Totéž prosím jinak.“ plus the format clause of another offered rendering (for
  example bullets: „v bodech“). The answer is the same target in that rendering, rendered and
  checked in the first turn's displayed context. This is `gen.format_convert` applied to the
  first answer.

* `bullets`: a summary (`bullets_tasks`, default `sum.abstractive`) in the plain rendering, then „Napiš
  to v bodech.“ The answer is the same sentences as a dash list, one sentence a line: an exact
  restructuring of the first answer, made only when its sentence boundaries are unambiguous
  (`czech_gen.det.commands.sentences`, 2-8 sentences).
* `shorter`: a summary, then „Zkrať to na nejvýše 30 slov.“ (or „Kratší, prosím.“ without the
  limit). The answer is the rw.shorten record whose input is that summary
  (`configs/generation/followup_shorter.yaml`, sampler `followup_shorter`, teacher
  `shorter_followup_teacher`, [teacher_generation_ext.md](teacher_generation_ext.md#shortening-rwshorten)),
  in the first turn's rendering. A phrase without the limit is answered by the same text, since any
  shorter faithful version answers „kratší“. The two records share the summarized passage as their
  source, so they are in the same split unit. The rw.shorten record is also a single example of its
  own (shortening a given text).

czech_train supervises only the last assistant turn.

**More combined examples (#138 wave 2).** On the records of the integrated re-export of v4
(1.86M accepted), grouping single-text records by displayed text and source components gives
48,616 eligible groups for the 16 tasks of the first list, so the 5,323 combined examples were
limited by the share (0.15), not by the pairs. Other groupings add little: whitespace-normalized
text adds no group for these tasks; the same main source span adds 4.5k groups, but their displayed
texts differ (a transformed or truncated input), so a combined request would not be well defined.
27,700 texts occur in several source components (duplicated passages), which the same-split rule
correctly keeps apart. Derived records on the same passage are already in the groups (e.g.
statements projected from claims). `export_v5_example.yaml` therefore adds 8 single-text tasks
whose answers are well defined next to another request (`ret.query_generate`, `hist.modernize`,
`ext.quotations`, `cls.genre_register`, `cls.sentiment_stance`, `cls.period_estimate`,
`sum.structured`, `rw.speech_perspective`; corrections, `rw.selective_edit` and translation stay out:
an extraction next to a correction is ambiguous about which text it refers to) and raises the share
to 0.3. Simulated with the Structurer on those records: 5,193 combined examples with the first list
(the reserved held-out pairs removed), 8,092 with the extended list at 0.15 and 16,170 at 0.3 (264
task pairs). The bullets follow-up is eligible for 24,169 of 40,867 summaries (1,194 at 0.05).

**Held-out structures (evaluation only).** `structure.yaml` `heldout` reserves structures that no
training example shows: the position `split_reversed` (the clauses before the input, the core after
it), two generic and two task-describing system messages (Czech and English), three task pairs that
are never combined in training (`ext.keyphrases+sum.title`, `rw.paraphrase+rw.simplify`,
`cls.topic+ext.ner`), two combined variants (announcement, answer clause and headings) and
follow-up phrases for every kind, plus the held-out English cores. A structure config renders them
with `heldout: [english, position, system, combined_pairs, combined_wording, followup]`; the export
and `epoch_examples` refuse any of them, and a training config that draws a held-out position is
refused too. Every such example records `meta.structure.heldout`.

`scripts/make_structure_eval.py build` renders the validation-split records of a czech-train split
(every source split unit in the validation files and none in train.jsonl, no source document in
train.jsonl) in each held-out condition next to its control, the same records in the corresponding
seen structure:

| condition | control |
|---|---|
| `english_heldout` (held-out English cores) | `english_seen` (training English cores), itself controlled by `seen` (Czech, before, no system message) |
| `position_heldout` (`split_reversed`) | `position_seen` (`split`) |
| `system_heldout` | `system_seen` (training system messages) |
| `combined_heldout_wording`, `combined_heldout_pairs` | `combined_seen` (the pairs are other records: compared unpaired) |
| `followup_heldout` | `followup_seen` |

It writes `structure_eval.jsonl` (`meta.structure_eval`: condition, control, held-out parts),
`requests.jsonl` (the prompts without the answer, for `czech-infer run`) and `manifest.json`
(counts, runs, split file hashes, commit), at most `--per-task` examples per condition and task.
**How #60 uses it:** serve the student checkpoint (docs/training.md#evaluating-a-student), run
`czech-infer run` on `requests.jsonl` and export the predictions, then
`make_structure_eval.py score --out DIR PRED.jsonl` gives per condition the exact-match rate, the
mean character similarity to the reference, for combined answers whether both headings came in
order, and the paired difference to the control over the same records. A held-out condition far
below its control means the student depends on the seen structure; the wording conditions
(`english_heldout`, `combined_heldout_wording`, `followup_heldout`) separate wording from structure.
The file can also be audited with `czech-train check-split train=... structure_eval=...`. Built for
the integrated re-export: `$CZECH_CORPUS_DATA/generation/w2p138-structure-eval` (on sophie4).

**Statistics.** Every example's `meta.structure` records the kind, position, system mode and
variant, and the language (plus the English core, clause and answer-language variant). The manifest
counts them in `counts.structure`, including `pair:` counts of the combined task pairs, and
`scripts/export_stats.py` adds a prompt-structure table to the statistics page. Token statistics
(`scripts/token_stats.py`) count a combined example under its first task.

**Smoke re-export** (`$CZECH_CORPUS_DATA/generation/s138-*`, with the shares above):

| runs | examples | extra examples | English | position before/after/split/system | system none |
|---|---|---|---|---|---|
| subset of prod2/prod3 teacher runs (21,256 records) | 22,255 | 460 combined, 91 subset, 59 correction, 389 reformat | 164 | 58% / 22% / 13% / 7% | 76% |
| pilot-local-2 (corrections, morphology, segmentation; 24,658) | 24,702 | 44 reformat | 448 | 57% / 23% / 13% / 7% | 75% |
| prod4-writing (61,059) | 61,059 | none (no eligible tasks) | 0 | 37% / 12% / 8% / 4% (38% have no input block) | 78% |

## Tests (`tests/test_present.py`)

The fixture `tests/fixtures/present/records.jsonl` holds 308 actual accepted records
(deterministic, annotation and teacher records; the teacher ones from Gemma 4 31B), only from
redistributable sources. A test requires it to cover every presented task (106), so a task added
to `tasks/presentation/tasks.yaml` needs fixture records: `scripts/make_present_fixtures.py RUN ...
--tasks T --merge`. The tests cover:
* the spec's consistency with the catalogue;
* id schemes, and ordering round trips in every scheme;
* rerank ties in presentation order;
* several presentations of every record: valid, the same canonical answer, different prompts;
* variety of schemes, renderings and item order for ordering; rerank grades;
* the format-clause example's independence of the answer;
* held-out cores and representations never used;
* POS `tag_names` and `include_punctuation`, unsupported values, selected-word lemmatization,
  NER subset projections;
* empty and unchanged answers ("Žádné", "BEZ ZMĚN"), insertion markers;
* one form of address per instruction (the clauses follow a formal or informal core; every clause
  template converts both ways), the `cls.topic` multi-label JSON clause showing a list;
* the relevance several → single and rerank listwise → pairwise projections, the
  contradicted-facts content rule;
* demonstrations from other components, never for input-specific instructions;
* a reproducible export that takes production records only by default;
* pool checks, deduplication, judge parsing and the committed pools' targets.

## Limitations

* 73 tasks have generated pools: 23 from the first version, and 50 added by #136 with 30–60
  target cores each. The other presented tasks are shown with their catalogue seeds alone
  (mostly 2–5 seeds, minus the held-out one), so their wording varies little. In a re-export of the v4 runs no
  task with over 1,000 examples has one core in more than half of them, but five pool-less
  tasks are at 48–49%. See [production.md](production.md#presentation).
* Gemma writes non-words or mixed-language forms in about 4% of its cores, and Haiku accepts
  some of them. The lexicon check catches unknown words, but not existing words in the wrong
  form or a wrong word choice.
* Core concentration within a pooled task follows the style shares: the style is drawn first,
  so a style with few compatible cores gives each of them a large share
  (`corr.whitespace_hyphenation`: 3 descriptive cores at ~10% each).
* English instructions (#138) cover only six tasks (see Prompt structure). The catalogue's 5%
  English instructions for the other tasks are not supported.
* `school_10` POS tagging and user-defined relevance criteria are not generated. They are
  declared unsupported until they have clauses.
* Generated cores come in one pass. Raising the targets needs another generation with a new pool
  `version`: the pool is rebuilt, and the earlier version stays in git history.
* Gemma 4 through OpenRouter has no pinned weights revision. The provider and model are recorded
  in the runner output of the pool run.
