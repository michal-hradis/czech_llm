# Retrieval, search and query tasks (#35)

Training records for search and RAG systems: query-only tasks (rewriting, decomposition,
clarification, expansion, classification), structured search requests, and tasks over retrieved
passages (grounded answers, multi-passage QA, evidence sufficiency, selection, focused output).
Almost all of them derive from one teacher call per passage, the **query bundle**. The shared
foundation (sampling, exclusions, schema, validation, runs) is in [generation.md](generation.md);
teacher prompts, retries, the ledger and projections in
[teacher_generation.md](teacher_generation.md); student presentation in
[instructions.md](instructions.md).

Code: `czech_gen/rag/`. Tests: `tests/test_rag_*.py`. Every generator's checks and limitations
are also listed by `czech-gen coverage`. SQL generation is out of scope.

## Overview

Method: **teacher** (one request per record), **projection** (computed from an upstream record,
no teacher call; `generation.method: deterministic` with `generation.upstream`), **deterministic
+ teacher terms** (exact mapping of a sampled spec; only search terms are the teacher's).
Production configs are described in [production.md](production.md) and, for `prod2_*.yaml` (#108),
[production2.md](production2.md).

| Task (route / mode) | Method | Sampler → generator | Smoke config | Production |
|---|---|---|---|---|
| `ret.query_generate` (bundle) | teacher | `generic_text` → `query_bundle` | `rag_query.yaml` | `prod_rag.yaml`, `prod_rag_focus.yaml` |
| `ret.query_generate` (`document_free`) | teacher | `topic_seed` → `topic_bundle` | `rag_query_topics.yaml` | prod2 (`prod2_topics.yaml`) |
| `ret.query_rewrite` | projection | `rewrite_from_bundle` → `rewrite_from_bundle` | `rag_query.yaml` | `prod_rag.yaml` |
| `ret.query_decompose` (`subqueries`) | projection | `decompose_from_bundle` → `decompose_from_bundle` | `rag_query.yaml` | `prod_rag.yaml` |
| `ret.query_decompose` (`need_facets`) | teacher | `facets_from_bundle` → `facets_teacher` | `rag_facets.yaml` | prod2 (`prod2_derived.yaml`) |
| `ret.query_clarify` | projection | `clarify_from_bundle` → `clarify_from_bundle` | `rag_query.yaml` | `prod_rag.yaml` |
| `ret.query_expansion` (query-only) | teacher | `expansion_from_bundle` → `expansion_teacher` | `rag_query.yaml` | no (dropped) |
| `ret.query_expansion` (corpus-informed) | teacher | `expansion_corpus_from_bundle` → `expansion_corpus_teacher` | `rag_expansion_corpus.yaml` | no |
| `ret.query_classify` | teacher | `classify_from_bundle` → `classify_teacher` | `rag_query.yaml` | `prod_rag.yaml` |
| `ret.search_request` (basic) | deterministic + teacher terms | `search_request_from_bundle` (both); bundles from `search_bundle` | `rag_search.yaml` | `prod_search.yaml` |
| `ret.search_request` (extended) | deterministic + teacher terms | `search_request_ext` (both); bundles from `search_bundle` | `rag_search_ext.yaml` | prod2 (`prod2_derived.yaml`) |
| `ret.grounded_answer` | teacher | `grounded_from_bundle` → `grounded_answer_teacher` | `rag_evidence.yaml` | `prod_rag.yaml` |
| `sem.multi_passage_qa` (`aggregation`) | teacher | `multi_passage_from_bundle` → `grounded_answer_teacher` | `rag_evidence.yaml` | `prod_rag.yaml` |
| `ret.evidence_sufficiency` (projection) | projection | `sufficiency_from_grounded` (both) | `rag_evidence.yaml` | `prod_rag.yaml` |
| `ret.evidence_sufficiency` (teacher) | teacher | `sufficiency_teacher_input` → `sufficiency_teacher` | `rag_sufficiency.yaml` | prod2 (`prod2_derived.yaml`) |
| `comp.retrieve_summarize` | teacher | `retrieve_summarize_from_relevance` → `retrieve_summarize_teacher` | `rag_selection.yaml` | prod2 (`prod2_derived.yaml`) |
| `ret.crosslingual_relevance` (`translated_query`) | teacher | `crosslingual_from_bundle` → `crosslingual_grades` | `rag_selection.yaml` | prod2 (`prod2_derived.yaml`) |
| `sum.focused` | teacher | `focus_from_bundle` → `focused_teacher` | `rag_focused.yaml`, `rag_focused_exact.yaml` | `prod_rag_focus.yaml` (exact 2 or 3) |
| `ret.query_title` (`generate_title`) | teacher | `title_from_bundle` → `query_title_teacher` | `rag_focused.yaml` | `prod_rag_focus.yaml` |

`ret.relevance_classify`, `ret.rerank` and `ret.relevant_span_highlight` also take bundles as
their upstream in `prod_rag.yaml`; they are documented in
[teacher_generation.md](teacher_generation.md). `ret.query_expansion` was dropped from production
after the 1 % check (expansions mostly wrong; [production.md](production.md)).

Not generated: `inflected_forms` expansion (needs MorfFlex), German queries, `doptat se` in the
sufficiency projection, `show_selection=true`, `extract_heading`, `multi_document` focused
summaries, bridge/comparison/temporal multi-passage reasoning.

## Running

All smoke configs use dataset v0.2 train, the bench-0.2 exclusions, `mode: smoke` and Gemma 4
31B IT through OpenRouter (`configs/teachers/gemma-4-31b.openrouter.yaml`); smoke records are never
production data. Derived tasks (`from_task`) are sampled from accepted upstream records, so
sample, generate and teacher-run are repeated until the chain is complete; `scripts/gen_chain.sh`
does this:

```bash
D=$CZECH_CORPUS_DATA/generation/rag-query-smoke
export OPENROUTER_API_KEY="$(cat ~/.config/czech_llm/openrouter.key)"
scripts/gen_chain.sh configs/generation/rag_query.yaml $D   # default 3 rounds suffice for rag_*
# or step by step, repeated per chain level:
uv run czech-gen sample      --config configs/generation/rag_query.yaml --out $D
uv run czech-gen generate    --config configs/generation/rag_query.yaml --out $D   # projections
uv run czech-gen teacher-run --config configs/generation/rag_query.yaml --out $D
uv run czech-gen validate    --config configs/generation/rag_query.yaml --out $D
```

Each config's header comment lists its chain. Production runs: `prod_rag.yaml` (4 rounds), then
`prod_rag_focus.yaml` and `prod_search.yaml` (3 rounds each); they `continue` each other so no
query passage is used twice ([production.md](production.md)).

## Shared concepts

**Query bundle.** One teacher call per passage writes `n_queries` realistic queries with verbatim
evidence quotes (as `query_teacher`), and for every query the same information need in other
forms. The record is an ordinary `ret.query_generate` record: `target.items` are the queries;
`variants`, `combined` and `evidence` (quote offsets in the passage) are intermediate
annotations. The passage is a `context` source: no derived student input contains it.

| Variant | Content |
|---|---|
| `keywords` | the query as 2–6 keywords |
| `verbose` | a wordy informal message (15–40 words), same request, no added detail |
| `english` | the query in English |
| `context` + `followup` | an earlier user turn naming the subject; a follow-up referring to it by pronoun, "tam", "tehdy" or ellipsis |
| `underspecified` + `clarification` | the query with an unresolved reference, ambiguous subject or missing constraint; the question that asks for it |
| `broad` | a broader exploratory request, still clear (a control for clarification) |
| `combined` (once per bundle) | one question asking for all the queries' information |

Bundle checks: all `query_teacher` checks on queries and evidence (rejection, retried). Variant
checks (a failing variant is left out with a note, pairs only together; no retry, and only the
projections that need that variant skip the query): non-empty single line; keywords at most 8
words and not a question; followup, underspecified, broad and combined differ from the query; the
clarification is a question. Diagnostics (notes): English variant not detected as English,
verbose not longer than the query, underspecified not shorter than the query or equal to the
follow-up, a lexical cue of a reference to the passage ("v textu", "tento článek").

**Projections are silver.** Projection targets are computed from the bundle without another call,
but the bundle is a teacher's. Validation (`FromRecord`) recomputes both input and target from the
upstream record; a tampered input or target is a problem.

**Construction is a sampling control, not ground truth.** For passage tasks, removing a question's
own passage or a part of a combined question does not prove that the remaining passages lack the
answer. Answerability is the teacher's judgment; a mismatch with the construction is a diagnostic
note and never a retry target.

**Retrieved passages.** Candidates are the question's own passage plus BM25 hard negatives from
other split components of the pool (index of `retrieval_docs` documents), none containing the
question's evidence quote; seeded random passages only when BM25 finds too few.

**Presentation.** Entries in `tasks/presentation/tasks.yaml`, composed from the catalogue's seed
instructions; no instruction pool exists for these tasks yet. Added input kinds: `history`
(conversation context), `passages` (Pasáže / Nalezené pasáže / Výsledky vyhledávání / Zdroje,
with display ids), `schema`. `ret.query_generate` is presented only for `query_intent: factual`.

## Query understanding (`queries.py`)

### `ret.query_rewrite`, `ret.query_decompose`, `ret.query_clarify` (projections)

| Task / goal | Input | Target | Controls |
|---|---|---|---|
| rewrite `spelling` | the query with recorded typing noise (`query_noise`: diacritics all / half removed, lower case, one keyboard typo, or a combination) | the query | `unchanged_share` (default 0.12): the clean query |
| rewrite `clarity` | the verbose message | the query | as above |
| rewrite `resolve_context` | the follow-up with its context | the query | as above (clean query with the context) |
| rewrite `to_czech` | the English query (`query_language: en`) | the query | |
| rewrite `retrieval_keywords` | the query or the verbose message | the keyword variant | |
| decompose `subqueries` | the combined question | the queries (unordered) | `simple_share` (0.25): one query, which decomposes into itself |
| clarify | the underspecified query | the clarification | `clear_share` (0.4): target „Dotaz je dostatečně jasný.“ for the specific query or, `broad_share` (0.5) of controls, its broad form |

`query_language` is not configurable for rewrite (it follows the goal; configuring it is refused).
Decompose uses only bundles whose queries are all questions.

### `ret.query_decompose` with `mode: need_facets` (`facets.py`)

Input: a bundle's combined question (weight 3), one query (2) or its verbose form (1); a simple
query is a control with one facet. The teacher sees only the query and lists the facts a complete
answer must contain, ordered so that a fact needed to find another comes first. Target: an ordered
text list (silver). Gates (retry): 1–6 distinct facets of 2–10 words, no question (no "?" or
leading question word), no sentence (final "."). Diagnostics: fewer facets than the bundle's
queries for a combined question, more than one for a simple query, a pronoun or demonstrative,
words not in the pool lexicon. `mode` partitions the presentation seeds. `need_facets` with
`decompose_from_bundle` is refused.

### `ret.query_expansion`

Query-only route (`expansion_teacher`): input is a keyword form or query of a bundle; the teacher
lists at most `max_items` expressions of the requested `expansion_type` (`synonyms`,
`related_entities`, `historical_vocabulary`, `mixed`). More than `max_items` items is a rejection.
An expression of more than 4 words, not in Latin script, already in the query as whole words
("rada" is in "obecní rada", "radnice" is not) or repeated is left out with a note and the rest is
kept. An empty list is valid. Words not in the pool lexicon (seen 3+ times in non-OCR text) are a
note only. `inflected_forms` is refused.

Corpus-informed route (`expansion.py`, `expansion_corpus_teacher`):
- **Passages.** The bundle's own passage (`own_passage`, default true) plus `n_passages` (default
  5) passages retrieved by BM25 from other documents, one per document, interleaved by period
  group (historical first). They are `reference` sources (`expansion@reference.<i>`, ids in
  `strata.passage_ids`), never student input; the student sees the query only.
- **Attestation.** The teacher copies expressions from the numbered passages. An expression is
  kept only if `anchor.find` locates it exactly (case-sensitive, word boundaries, punctuation)
  in a passage; only whitespace runs and OCR line-break hyphenation may differ. Each item's
  `support` records passage, offsets and source text; validation repeats the test.
- **Empty answers.** If every proposed expression fails, the instance is skipped. An explicit
  empty answer is kept only for instances marked by `empty_keep_share` (default 0.25).

Attestation proves a form occurs in the collection, not that it means the query term. In a
comparison of 40 queries (`scripts/compare_expansion_teachers.py`), neither Gemma 4 31B nor
Qwen3.5-397B-A17B was reliable for query-only historical vocabulary.

### `ret.query_classify`

One `classify_teacher` call annotates every dimension of a query or variant (inputs drawn from
query, keywords, verbose, follow-up with context, underspecified, broad, combined):

| Dimension | Labels |
|---|---|
| `intent` (multi) | faktografický, hledání dokumentu, entita nebo událost, tematický přehled, srovnání, citace, objevování, nejasné |
| `answer_type` (multi) | osoba, místo, datum, číslo, vysvětlení, definice, výčet, dokument, jiné, nejasné |
| `form` | klíčová slova, otázka, fráze, pokyn, popis potřeby |
| `specificity` | konkrétní, obecný, nejednoznačný |
| `temporal_scope` | bez časového určení, konkrétní datum nebo rozmezí, historické období, současnost |
| `complexity` | jednoduchý, složený |
| `context_dependence` | samostatný, závislý na kontextu |
| `strategy` (multi) | přesná fráze, klíčová slova, sémantické vyhledávání, filtr metadat |

The record keeps the whole `annotation`; the target is the requested `dimension`
(`project_annotation` gives any dimension without another request). `taxonomy: user_defined`
groups the default labels (a deterministic projection). Checks: labels from the dimension's set,
exactly one for single-label dimensions, target equals the projection. Diagnostics: labels that
contradict how the input was made (a follow-up labelled samostatný, a combined question
jednoduchý, an underspecified query konkrétní). Topic is not a dimension (`cls.topic`).

### Document-free bundles (`topics.py`, route `document_free`)

`topic_bundle` uses the passage only as a seed and writes requests of one `query_intent`:
- `discovery`: an exploratory request about the passage's topic; the passage is one result among
  many;
- `known_document`: the user looks for this document by its catalogue metadata. `topic_seed`
  gives only real metadata (`czech_gen.det.records.catalogue_row` for Wikisource,
  semANT/Kramerius and PSP; the Wikipedia title). Documents without metadata are not sampled
  for this intent or for `mixed`;
- `mixed`: the document and a fact or topic in it, or a topic with a constraint.

Variants as in `query_bundle` minus `broad`; no `evidence` and no `combined`; the target has
`intents`. Rejections: fewer than `n_queries` distinct one-line requests, a reference to the
passage, a known_document request (in a mixed bundle at least one request) not naming a catalogue
value by stem (generic words such as "schůze", "číslo" excepted). A context/followup pair is left
out when a name of the request appears in neither part. These bundles feed rewrite, clarify,
classify and expansion; evidence tasks skip them. `query_teacher` and `query_bundle` refuse
intents other than `factual`. The intent itself is not judged.

## Structured search requests (`search.py`, `search_ext.py`)

`ret.search_request`: input is a user request (or a two-message conversation whose last message
completes it) and a search API schema; target is a JSON request.

### Basic route (`search_bundle` + `search_request_from_bundle`)

1. **Constraint spec** (`constraint_spec`, seeded per passage from reliable metadata, so the
   passage matches it): a year, range or bound (≥, >, ≤, <) containing the document's year, never
   after 2026; the document type of its genre (noviny, časopis, encyklopedie, úřední dokument,
   kniha…); the language; sort by date; a limit of 5, 10 or 20; 12 % without any constraint.
2. **Teacher.** `search_bundle` is a query bundle plus a search part: for the spec (as English
   constraints) and the passage topic it writes the Czech request, the same as two user messages
   (topic, then constraints) and the topic's search terms. It never sees a schema. A failing
   search part is set to `search: null` with a note; the rest of the bundle is kept.
   - Gates: each part a non-empty single line, terms at most 8 words, every spec year in digits
     in the request and the conversation, the limit stated (digits or a Czech number word).
   - Diagnostics: other years in the request, a constraint year or the limit in the terms, a term
     without a same-stem word in the request, a demonstrative instead of the topic, a passage
     reference, unknown words, a bound or sort direction without its usual cue (`wording_notes`).
3. **Schema**, drawn per record (a `given` input): key names (`dotaz/filtry/razeni`,
   `query/filters/sort`, `q/where/order_by`), a year (integer) or date (ISO) field, operators as
   symbols or words, document types as Czech values or codes, languages as codes or names, and
   distractor fields.
4. **Target** (`canonical_request`): the spec mapped to the schema; filters, sort and limit are
   exact, terms are silver. One filter per bound; a year range on a date field is `>= YYYY-01-01`
   and `<= YYYY-12-31`; "after 1918" is `> 1918-12-31` (`> 1918` on a year field). Unstated
   constraints are absent. `template_share` of requests use fixed Czech templates (recorded as a
   `transform`) with known boundary semantics ("až po roce 1918 (rok 1918 už ne)").

Validation recomputes input and target and checks them against the schema (`schema_problems`):
keys, fields, operators, enum values, integer years, ISO dates, sort, positive limit. The target is
the mapping of the sampled spec, not a parse of the teacher's wording: whether a teacher-written
bound is read as exclusive is by instruction only. Document type from genre is coarse.

### Extended route (`search_request_ext`)

Same bundles; an extension of the spec drawn per record, parameter `variant`:
- `metadata`: an author (`eq`; drawn only if the period can contain one of their editions), a
  title word (`contains`) or a place of publication (`eq`), from short lists of real catalogue
  values. They are the user's wishes, not facts about the passage.
- `boolean`: document types joined by OR (`in`, one of them the document's own) or an excluded
  type or language (`neq`).
- `multi`: two periods searched separately: two requests with the same terms.
- `unsupported`: a constraint the schema has no field for; it is named in the request's
  unsupported list (rok vydání, typ dokumentu, jazyk, autor, název, místo vydání).

Except for unsupported constraints of the bundle's own spec, the student input is a fixed Czech
template with the teacher's terms. Schemas are list-shaped (the response is a JSON list of
requests, each with an unsupported key `nepodporovano` / `unsupported` / `nelze`), with extra
operators `in`, `neq`/`!=`, `contains`/`~`, given in one `schema_format`: `prose`, `json_schema`
(filterable fields under `x-pole`) or `openapi` (`POST /search`). `variant`, `schema_format` and
`form` are taken as configured; a value the sampler cannot produce stops the run. The target
(`as_list: true`) renders as `records.json`. Validation: `ext_problems` (keys, fields, operators,
value types, enums, `in` lists of 2+, ISO dates, unsupported kinds without a field). Filter values
are drawn independently of the topic, so an author and a topic often do not belong together.

## Tasks over retrieved passages (`evidence.py`)

### `ret.grounded_answer`

- **Instance** (`grounded_from_bundle`): one bundle question (question style only) and 2–4
  passages (`n_passages`): the own passage and negatives, or in
  `unanswerable_share` (default 0.15) negatives only (construction `removed_source`).
- **Same-entity negatives**: for every removed_source instance (`same_entity_removed`, default
  true) and `same_entity_share` (default 0) of the others, the first negative is a passage among
  the BM25 top 60 for the question (then for the name alone) that mentions a name of the question,
  preferring one with a year not in the question's evidence. The name is the last capitalized
  non-initial word; matching is by stem, so namesakes count. Kinds are recorded in
  `strata.negative_kinds` (`same_entity_other_date`, `same_entity`, `bm25`, `random`). Such
  passages are rare in small indexes; a larger `retrieval_docs` raises the yield.
- **Target** (`grounded_answer_teacher`): an answer from the numbered passages with an exact
  quote per piece of evidence, or null. Quotes are stored as the passage's own text with its id.
- **Gates**: every quote found in the passage it names (exactly, or up to whitespace and
  line-break hyphenation), at most 60 words; `answer_type: span` at most 12 words and copied from
  a quote; `short_free` at most 15 words; null answer without evidence, answer with evidence.
- **Diagnostics**: the answer may refer to "the passages"; construction mismatches; evidence not
  citing the own passage.

### `sem.multi_passage_qa` (`reasoning: aggregation` only)

The question is the bundle's combined question. The bundle passage is cut at the sentence boundary
nearest the middle between consecutive queries' evidence, one part per query (bundles with
overlapping evidence or parts under 12 words, `min_part_words`, are skipped). Negatives fill up to
`n_passages` (at least 3; a bundle with more parts than allowed is skipped). In
`insufficient_share` (default 0.2) one part is left out (`missing_part`). Target: at most 25
words with all requested information, or null; same teacher and quote checks as grounded answers.
The parts come from one document, so this is aggregation over facts, not linked reasoning.

### `ret.evidence_sufficiency`

Target: one JSON record, `rozhodnuti` ∈ {`odpovědět`, `hledat dál`, `doptat se`}, `dotaz` (only
and always for hledat dál), `otazka` (only and always for doptat se). Presented as
`records.json_object`.

- **Projection** (`sufficiency_from_grounded`, production): odpovědět if the grounded teacher
  answered, else hledat dál with `follow_up_query` (the question reduced to its content words; no
  answer-derived term). `doptat se` is not produced; `clarify_share` is refused, because an
  underspecified question over passages retrieved for the specific one does not keep the label.
- **Teacher route** (`sufficiency_teacher_input` + `sufficiency_teacher`, prompt
  `sufficiency-3`): `from_task: [ret.grounded_answer, sem.multi_passage_qa]`. Input: the grounded
  record's passages with its question or, in `underspecified_share` (default 0.35), the
  underspecified form, or in `history_share` (default 0) the follow-up with its context as a
  conversation; or a multi-passage record's combined question (complete or missing_part). The
  teacher decides; `dotaz` at most 12 words, standalone, aimed at what is missing; `otazka` one
  question of at most 30 words ending with "?"; a one-sentence `reason` for inspection. The
  construction and input variant are diagnostics only; a follow-up query with a pronoun or
  "tam"/"tehdy" is a note.

Samplers with `needs_records = True` receive the run's records before `make_derived`;
`from_task` may list several upstream tasks (`run.from_tasks`).

Presentation: `grounded_answer` format clauses cover answer_only, answer_with_quote,
evidence_only and json, with empty forms („V textu není uvedeno.“, „Žádný“,
`{"odpoved": null, "dukaz": []}`); `answer_type` is stated.

## Selection over retrieved candidates (`selection.py`)

### `comp.retrieve_summarize`

- **Input**: query and candidates of an accepted graded `ret.relevance_classify` record
  (3–8 candidates, `min_candidates` default 3).
- **Selection**: candidates graded relevantní. None → the fixed answer „Žádná z pasáží se dotazu
  netýká.“ without a request. In `empty_share` (default 0.1) the relevantní and částečně
  relevantní candidates are removed (construction `no_relevant`; at least 3 must remain).
- **Target**: the teacher sees only the selected passages and writes one plain paragraph of at
  most `max_sentences` (1–4, default 3) sentences ("4.", "IV." do not end a sentence), not naming
  the passages. Rejected: a number or capitalized word found only in non-selected candidates
  (leakage); a stored selection that does not match the grades.
- `show_selection` is always false; the empty answer is a stated clause in every instruction.

### `ret.crosslingual_relevance` (route `translated_query`)

The catalogue's default route uses WMT documents, which are benchmark-only. Here the query is a
bundle's English variant; candidates are the bundle passage and BM25 negatives for the Czech
question. `crosslingual_grades` grades every candidate against the Czech question, so labels never
depend on the translation; an own passage graded below relevantní is a note. Only
`query_language: en` (others refused). BM25 negatives are easy (smoke: all graded nerelevantní).

## Query-focused output over a passage (`focused.py`)

### `sum.focused`

- **Instance** (`focus_from_bundle`): text = bundle passage; focus = a bundle question
  (`focus_kind: query`) or its keyword form (`aspect`). The focus is part of the instruction
  (`{focus}` placeholder). In `foreign_share` (default 0.12) the focus comes from a bundle of
  another document (construction `foreign`; its passage is the focus's `context`).
- **`n_points`**: `up_to_5` or an exact count. An exact count of 2+ requires `focus_kind: aspect`
  (the bundle's broad form) and `foreign_share: 0`, otherwise the run is refused; a text with
  fewer relevant points skips the instance without a retry (so exact counts never force padding).
  Exact counts have their own config (`rag_focused_exact.yaml`) so every weighted choice is
  homogeneous; production uses 2 and 3 only (5 was rarely available in 150–300 words).
- **Target** (`focused_teacher`): points, each one Czech sentence of at most 40 words, all
  different, each with exact supporting quotes; offsets stored in `support`. Empty list → „Žádné“.
- **Diagnostics**: no points for the own query, no quote overlapping its recorded evidence, points
  for a foreign focus, points not in text order. Whether the text covers the focus is the
  teacher's call.

### `ret.query_title` (`mode: generate_title`)

Input: a bundle question and its passage. Target: a title of the part of the text that answers
the query. Gates: at most `max_words` (default 8) words, one line, not a question, no final period
except after an abbreviation or ordinal ("Karel IV."), not the query. Diagnostics: no word sharing
a stem with the evidence, unknown words, a reference to the text.

## Known weaknesses

From smoke runs and the production 1 % check; all targets here are teacher silver without a judge.
- **Bundles**: OCR passages are rejected more often (inexact evidence quotes); production lowers
  the OCR share to 15 %. Some follow-up contexts name the subject loosely, so the standalone
  target adds a detail; some "specific" queries are vague.
- **Clarification**: questions sometimes name what only the passage says (production: 5k).
- **Expansion**: historical vocabulary is mostly modern synonyms or invented forms; related
  entities drift. Dropped from production.
- **Facets**: clumsy nominalizations, facets that keep the query's vague references.
- **Document-free bundles**: discovery requests sometimes ask for a single fact; Wikipedia
  known-document requests tend to mention "Wikipedie"; few known_document records.
- **Search requests**: a degenerate bound "do roku 2026" occurs; extended requests are templates.
- **Grounded / multi-passage**: short_free answers are often full sentences; a partially
  answerable combined question is sometimes answered in part instead of null; combined questions
  join unrelated facts (production: multi-passage QA 4k after 2 of 6 were wrong in the check).
- **Sufficiency (teacher)**: some clarifications only restate the pronoun; follow-up queries often
  restate the question.
- **Focused summaries**: bundle queries are narrow, so `up_to_5` summaries mostly have one point.
