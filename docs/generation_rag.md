# Query understanding, structured search and retrieval evidence (#35)

Training records for search and RAG systems: query-only tasks (rewriting, classification,
expansion, decomposition, clarification), structured search requests and tasks over retrieved
passages. They extend the #23 query/relevance chain and use the shared foundation of #21
(sampler, exclusions, canonical schema, validation; [generation.md](generation.md)) and the
student-facing presentation of #24 ([instructions.md](instructions.md)).

The code is in `czech_gen/rag/`. This page covers the first part, query understanding
(`czech_gen/rag/queries.py`, run config `configs/generation/rag_query.yaml`).

## Query understanding

### Query bundles: one teacher call per passage

`query_bundle` is a generator of `ret.query_generate`. For a v0.2 passage the teacher writes the
realistic queries the passage answers (as `query_teacher` of #23, with verbatim evidence quotes)
and, for every query, the same information need in other forms:

| variant | what it is |
|---|---|
| `keywords` | the query as 2–6 keywords |
| `verbose` | a wordy, informal user message with the same request and no added detail |
| `english` | the query in English |
| `context` + `followup` | an earlier user turn naming the subject, and a follow-up that refers to it by a pronoun, "tam", "tehdy" or ellipsis |
| `underspecified` + `clarification` | the query with an essential detail left out, and the question that asks for it |
| `combined` (once per bundle) | one question asking for all the queries' information |

The record is an ordinary `ret.query_generate` record: its target `items` are the queries. The
variants are intermediate annotations in the same target (`variants`, `combined`). The passage
grounds the generation only: no student input of the derived tasks contains it (the passage is a
`context` source, and the inputs are `generated` texts that name the bundle record, its model,
prompt and request).

### Derived tasks

The variants are written *from* the clean query, so the clean query is the known answer of the
inverse task (reverse generation). These targets are projections of the bundle record: no
further teacher call, `generation.method: deterministic` with `generation.upstream` naming the
bundle record and its teacher. They are silver, because the bundle is a teacher's.

| task | input | target | controls |
|---|---|---|---|
| `ret.query_rewrite` spelling | the query with deterministic typing noise: no diacritics (all or half of the words), lower case, a keyboard typo, or a combination (`query_noise`, its recipe recorded in the input derivation) | the query | 12 % the clean query, unchanged |
| `ret.query_rewrite` clarity | the wordy message | the query | 12 % the clean query, unchanged |
| `ret.query_rewrite` resolve_context | the follow-up and its context | the query | 12 % the clean query with the context, unchanged |
| `ret.query_rewrite` to_czech | the English query (`query_language: en`) | the query | |
| `ret.query_rewrite` retrieval_keywords | the question or the wordy message | the keyword variant | |
| `ret.query_decompose` (subqueries) | the combined question | the queries | 25 % one query, which decomposes into itself |
| `ret.query_clarify` (new) | the underspecified query | the clarifying question | 40 % the specific query: „Dotaz je dostatečně jasný.“ |

Two teacher annotations of the queries and variants follow:

- **`ret.query_expansion`** (`expansion_teacher`): a teacher list of expressions for the key
  terms of a keyword query (or of a question), for the requested `expansion_type` (synonyms,
  related_entities, historical_vocabulary, mixed) and at most `max_items`. An empty list is a
  valid answer.
- **`ret.query_classify`** (new, `classify_teacher`): one call annotates every dimension of the
  query, with label definitions:
  - intent (multi-label);
  - expected answer type (multi-label);
  - form;
  - specificity;
  - temporal scope;
  - complexity;
  - context dependence;
  - suitable retrieval strategy (multi-label).

  The record keeps the whole annotation (`annotation`), and its target is the record's
  dimension. `taxonomy: user_defined` shows a user-defined grouping of the default labels (for
  example vyhledání faktu / dohledání dokumentu / průzkum tématu), optionally with definitions.
  Its labels are a deterministic projection of the same annotation. The inputs are drawn from
  all variants (query, keywords, wordy message, follow-up with context, underspecified, combined),
  so form, specificity, complexity and context dependence vary.

### Checks

Every record gets the common validation of #21 and the format check of its default rendering.
On top of that:

- **Bundle** (rejected, with feedback for a retry):
  - all of `query_teacher`'s checks;
  - every variant is present and a single line;
  - keywords are at most 8 words and not a question;
  - follow-up, underspecified and combined differ from the queries;
  - underspecified has fewer words than the query and differs from the follow-up;
  - the clarification is a question;
  - no query or variant refers to the passage ("v textu", "tento článek"…): the user has not seen it.
- **Bundle diagnostics** (notes, not gates): the English variant is not identified as English,
  or the wordy variant is not longer than the query.
- **Projections** (`FromRecord`): validation recomputes both the input and the target from the
  bundle record. For spelling it recomputes the noise from the recorded recipe. A tampered input
  or target is a problem.
- **Expansion:**
  - at most `max_items` distinct expressions of at most 4 words;
  - none is already in the query;
  - every lower-case word is a word form of the pool lexicon (seen 3+ times in non-OCR text of
    the pool, the lexicon of corr.spelling_correct), which catches misspelled or invented words.
    Names and words with digits are not checked.
- **Classification:**
  - labels come from each dimension's set, and a single-label dimension has exactly one;
  - the target is the projection of the annotation;
  - diagnostics flag labels that contradict how the input was made, for example a follow-up
    labelled samostatný, a combined question labelled jednoduchý, or an underspecified query
    labelled konkrétní.
- **Settings that are refused when the run is set up:**
  - query_expansion `inflected_forms` (needs MorfFlex);
  - query_decompose `need_facets`;
  - a configured query_rewrite `query_language`: it follows the goal.

There is no retriever rank gate and no judge, as #33 asks.

### Presentation

The new tasks have presentation entries in `tasks/presentation/tasks.yaml`:
- query_rewrite cores are partitioned by goal;
- classification states the dimension and single- or multi-label;
- expansion states max_items.

They are composed from the catalogue's seed instructions (some added for to_czech, clarity,
retrieval_keywords, related_entities and simple decomposition). No instruction pool has been
generated for them yet.

Additions to the presentation files:
- format clauses for `labels.label_list` and `text_list.comma_separated`;
- empty clauses for text lists;
- a `history` input kind for a conversation context;
- integer parameters (max_items) available as placeholders.

`tests/fixtures/present/records.jsonl` holds smoke records of the new tasks (redistributable
sources only, `scripts/make_present_fixtures.py --merge --tasks …`).

### Smoke run (2026-12-22)

- **Configuration:** `configs/generation/rag_query.yaml` on v0.2 train with the bench-0.2
  exclusions, `mode: smoke`.
- **Teacher:** Gemma 4 31B IT through OpenRouter (`configs/teachers/gemma-4-31b.openrouter.yaml`:
  temperature 0, seed 0, thinking off).
- **Storage:** `data/generation/rag-query-35`, internal storage.
- **Cost:** $0.03 for the whole chain.

| task | accepted | rejected | composition |
|---|---|---|---|
| ret.query_generate (bundles) | 36 | 4 | 20 born-digital, 10 OCR, 10 transcriptions requested |
| ret.query_rewrite | 30 | 0 | spelling 10, resolve_context 10, retrieval_keywords 5, clarity 3, to_czech 2; 5 unchanged |
| ret.query_decompose | 16 | 0 | 12 combined, 4 simple |
| ret.query_clarify | 16 | 0 | 10 underspecified, 6 clear |
| ret.query_expansion | 18 | 2 | all four types; 2 empty |
| ret.query_classify | 20 | 0 | all eight dimensions; 5 user-defined taxonomies |

Bundles were rejected for:
- an evidence quote that was not verbatim (2);
- an underspecified variant that was not shorter (2).

Expansions were rejected for an invented word or a term already in the query. `czech-gen
validate` finds no problems.

### What the samples show

- **Good:**
  - spelling noise and its inverse;
  - English queries;
  - combined questions and their decomposition;
  - keyword forms;
  - most clarifying questions ("Kterého hraběte máte na mysli?").
- **Variable:**
  - **Follow-ups.** Some contexts name the subject only loosely, so the standalone target adds a
    detail the context does not give ("Hledám řešení konkrétního příkladu s kávou" → "… v
    příkladu s kávou"). Some follow-ups are already standalone, so their target is nearly the
    input.
  - **Specific queries.** Some "specific" queries from the passage are themselves vague
    ("Kde lze nejspíše najít dvě zsinalé a mlčelivé oči?"), but they are the clear controls of
    query_clarify.
  - **Wordy variants.** These sometimes added a detail; the prompt now forbids it, and they are
    better but not checked mechanically.
- **Weak:** Gemma's historical vocabulary is mostly modern synonyms, abbreviations or names
  ("Všeobecná fakultní nemocnice" for VFN). Its related entities sometimes drift ("Karel IV."
  for "pan Václav"). The lexicon check removes misspellings, but not drift. Expansion records
  need a stronger teacher, or review, before large-scale use. historical_vocabulary in
  particular should not be weighted up on this teacher.

### Limitations

- All query-only targets are teacher silver. The variants keep the information need by
  instruction only.
- Only one kind of ambiguity is constructed: a detail left out. Multiple word senses and vague
  topics are not.
- English is the only foreign query language (de is refused).
- Queries come only from passages. Document-free queries are not generated, so information
  needs follow the corpus.
- Topic is not a classification dimension (cls.topic covers it).
- inflected_forms expansion and need_facets decomposition are not generated.
