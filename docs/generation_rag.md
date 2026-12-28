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
| `ret.query_expansion` (corpus-informed) | teacher | `expansion_corpus_from_bundle` → `expansion_corpus_teacher` | `rag_expansion_corpus.yaml`, `rag_expansion_corpus_v0.3_smoke.yaml` | no |
| `ret.query_classify` | teacher | `classify_from_bundle` → `classify_teacher` | `rag_query.yaml` | `prod_rag.yaml` |
| `ret.search_request` (basic) | deterministic + teacher terms | `search_request_from_bundle` (both); bundles from `search_bundle` | `rag_search.yaml` | `prod_search.yaml` |
| `ret.search_request` (extended) | deterministic + teacher terms | `search_request_ext` (both); bundles from `search_bundle` | `rag_search_ext.yaml` | prod2 (`prod2_derived.yaml`) |
| `ret.grounded_answer` | teacher | `grounded_from_bundle` → `grounded_answer_teacher` | `rag_evidence.yaml` | `prod_rag.yaml` |
| `sem.multi_passage_qa` (`aggregation`) | teacher | `multi_passage_from_bundle` → `grounded_answer_teacher` | `rag_evidence.yaml` | `prod_rag.yaml` |
| `ret.query_generate` (`multi_hop` pairs, intermediate) | teacher | `multi_hop_pair` → `multi_hop_teacher` | `rag_multihop.yaml`, `rag_multihop_trial_local.yaml` | `prod5_multihop.yaml` |
| `sem.multi_passage_qa` (`bridge`, `comparison`, `temporal`) | teacher | `multi_hop_from_pair` → `grounded_answer_teacher` | `rag_multihop.yaml`, `rag_multihop_trial_local.yaml` | `prod5_multihop.yaml` |
| `ret.evidence_sufficiency` (route `iterative`) | teacher | `iterative_from_pair` → `iterative_search_teacher` | `rag_iterative.yaml`, `rag_multihop_trial_local.yaml` | no (premise) |
| `ret.query_expansion` (`inflected_forms`, route `morfflex`) | tool | `expansion_inflect_ud` → `expansion_inflect_morfflex` | `rag_expansion_inflect.yaml` | `prod5_expansion_inflect.yaml` |
| `ret.query_expansion` (`synonyms`, route `wiktionary`) | teacher over a lexicon | `expansion_wiktionary_from_bundle` → `expansion_wiktionary_teacher` | (`prod5_rag35.yaml` at `--n-scale`) | `prod5_rag35.yaml` |
| `ret.relevance_classify` (`criteria: user_defined`) | teacher | `criterion_from_relevance` → `criterion_grades` | (`prod5_rag35.yaml` at `--n-scale`) | `prod5_rag35.yaml` |
| `ret.rerank` (`criteria: user_defined`) | projection | `rerank_from_relevance` (spec `criteria`) → `rank_from_grades` | (`prod5_rag35.yaml` at `--n-scale`) | `prod5_rag35.yaml` |
| `ret.evidence_select` | projection / teacher | `evidence_select_from_multihop` → `evidence_select_teacher` | `rag_evidence_select_trial_local.yaml` | no (deferred) |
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

Not generated: German queries, `doptat se` in the sufficiency projection, `show_selection=true`,
`extract_heading`, `multi_document` focused summaries, conflicting evidence in multi-passage
questions, conflicting evidence in ret.evidence_select (a passage giving another value).

The v0.3 smoke configs of this section load only `allowed` sources (`pool: {sources: [...],
redistribution: [allowed]}`, a run-config section that filters the pool when it is loaded and is
part of the run fingerprint): their passages go to a hosted teacher.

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
note only. `inflected_forms` is refused (route `morfflex` below).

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

Grounding (prompt `expansion-corpus-2`, generator version 3): every item also names the query
`term` it stands for and its `relation` (synonymum, starší výraz, starší pravopis, související).
Left out with a note: a term not in the query, a relation the expansion type does not ask for
(synonyms: synonymum; historical_vocabulary: starší výraz / pravopis; related_entities:
související; mixed: any), a form of the term (the same MorfFlex lemma; without MorfFlex lengths
within three letters and a shared prefix: kina for kino, Viscontiův for Visconti), unless an older
spelling, and an older word or spelling not attested in a historical (pre-1945) passage.
Validation repeats the relation, term and historical checks.

Re-trial (`rag_expansion_corpus_v0.3_smoke.yaml`, v0.3 allowed sources, 47 instances, $0.024):
23 accepted, 24 skipped (nothing attested and grounded, or an empty answer not kept). The new
checks left out 28 items of a relation the type did not ask for and 5 forms of the query word
(the earlier failure "Mattea Viscontiho", "odvodňováním lesů"). The remaining quality is still
inadequate: historical_vocabulary is almost always empty or an inflected or older form of the query
word itself ("hudeb", "hlasovati"), synonyms drift ("obcí" for vesnice, "mozkovna",
"kanonýři" for kanon), and related items are often generic ("bezpečnostními složkami"). Roughly
half of the inspected items would help a search. The route stays out of production; the
deterministic inflected_forms route is the usable part of ret.query_expansion.

Synonyms from a lexicon (route `wiktionary`, `expansion_wiktionary_from_bundle` +
`expansion_wiktionary_teacher` v3, prompt `expansion-wiktionary-2`): the lower-case words (3+
letters) of a bundle query or its keyword form whose MorfFlex analysis gives one lemma of one
part of speech (noun, adjective, verb, adverb) with a train-split Czech Wiktionary entry of that
part of speech listing plain synonyms for a usable sense (labelled items such as "hovor." are
not offered; at most 3 words and 6 senses per word). The teacher sees only the query and, per
word, the senses with their synonyms; it names the sense the word has in the query, or null,
and chooses the synonyms that keep the query's meaning. Rejected (retried): a word not answered
once, an invalid sense, a synonym not listed for the chosen sense. Left out: forms of a query
word. Nothing chosen is a valid answer, kept for `empty_keep_share`. The entries are reference
sources (`expansion@lexicon.<i>`), the student sees only the query. This replaces the corpus
route's teacher-invented synonyms with resource candidates; historical vocabulary stays without a
production route.

Trials (`prod5_rag35.yaml` at `--n-scale 0.06` over `prod3-topup-rag`, local teacher): 180
keyword queries, 148 accepted (31 empty answers not kept, 1 rejected), 1.9 synonyms per record.
The first version offered verbs and adverbs of full questions ("mají" → vlastnit, "znovu" → zase)
and general nouns (rok → kalendářní rok), and expanded heads of fixed terms (olympijské hry →
soutěž, třída Halland → varianta): roughly three quarters of the items were usable. Version 3
(nouns and adjectives, no general nouns, keyword queries, the fixed-term rule in the prompt, the
word itself accepted for its number) reads at about 85 % usable items in a sample of 30 records
(misses: paralelní → současný, původ → počátek, vůdce → šéf). Production config prepared
(`prod5_rag35.yaml`, 3k); a judged #142 sample is advised before the export.

Attestation proves a form occurs in the collection, not that it means the query term. In a
comparison of 40 queries (`scripts/compare_expansion_teachers.py`), neither Gemma 4 31B nor
Qwen3.5-397B-A17B was reliable for query-only historical vocabulary.

Inflected forms (route `morfflex`, `expansion_inflect_ud` + `expansion_inflect_morfflex`,
deterministic): the query is a noun phrase of a UD treebank sentence (a common noun with 0-2
agreeing adjectives, or a place or person name; MorfFlex lemmas as in morph.inflect) in its base
form; the target is every other standard form MorfFlex generates for it (marks "-" and "1", since a
search should match standard variants too: "nového zákonu" is included), cases 1-7 without the
vocative, singular then plural (names singular only), in paradigm order, each once. A cell
without a basic form, homonymous lemmas that disagree or more than four combinations drop the
phrase; more forms than `max_items` (15) are not sampled; `max_items` is not stated in the
instruction. Smoke (`rag_expansion_inflect.yaml`, 200 records, all valid): e.g. "střední škola"
→ "střední školy, střední škole, …, středními školami"; "Praha" → "Prahy, Praze, Prahu, Prahou".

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

### `sem.multi_passage_qa` bridge, comparison, temporal (`multihop.py`)

Two passages of different Wikipedia articles that a question needs together.

- **Pairs** (`multi_hop_pair`, an intermediate ret.query_generate record with `query_intent:
  multi_hop`, not presented). `reasoning` is drawn per document (`reasonings` weights).
  - *bridge*: article A mentions the title of article B in its text. Titles are link targets only
    with 2-4 words, no disambiguation ("Paříž (Texas)", "Paříž, Texas") and capitalized words; a
    mention is the title's words, consecutive, mid-sentence, each the title word plus an
    inflectional ending (Karlem Čapkem; not Caesarovým for Caesars), matching exactly one title.
    Passage 1 is the window of A around the mention (`pair_words`), passage 2 the lead of B; B's
    lead must not name A.
  - *comparison* / *temporal*: two leads of the same kind of entity: BM25 over the definition
    terms of the first sentence (the words after "je" / "byl": "stratovulkán v Kolumbii"), the
    first definition term shared; neither lead names the other entity (when the main words are
    shared, as in Horní / Dolní Lhota, a distinguishing word); both with a number (comparison) or
    a year (temporal).
- **Teacher** (`multi_hop_teacher` v4, prompt `multi-hop-3`): question, answer (at most 12 words) and
  a verbatim quote from each passage, or `{"question": null}` (skipped). Gates (retry): quotes
  located, one from each passage; a one-line question ending with "?", no reference to the
  passages, no demonstrative or "uvedený / zmíněný" pointing at them, Latin script, every
  lower-case word in the pool lexicon (only for a lexicon of 20k+ forms). Bridge: the question
  does not name B, the passage-1 quote mentions B, the answer is not in passage 1 (as a string or
  all its numbers) and comes from the passage-2 quote (its numbers, or a shared word stem).
  Comparison and temporal: the question names both entities; temporal: a year in each passage's
  quotes, the years differ, and a non-year number in the answer is a difference of the two years,
  or the whole years between two full dates ("20. května 1900" / "10. března 1950": 49, an age);
  anything else, off by one included, is rejected. "Which is older / earlier / younger / later"
  questions (comparison and temporal): with exactly one year in each passage's quotes, the answer
  must pick the entity with the earlier (later) year.
- **Instance** (`multi_hop_from_pair`): the question with the pair plus BM25 negatives for it
  from other documents (`select`; the first a passage naming the bridge entity, or a name of the
  question, when one is found), none containing an evidence quote. In `insufficient_share` one
  pair passage is removed (bridge: always passage 2), and no remaining passage contains the
  answer string (`missing_pair`).
- **Target**: `grounded_answer_teacher` (v3) over all shown passages, independent of the pair
  record. Accepted only when it agrees: complete instances answered, both pair passages cited and
  `multihop.agreement` finds no difference; missing_pair instances answered null. Otherwise
  skipped (never retried towards the pair's answer). `agreement` is strict and treats anything it
  cannot show to agree as a disagreement: the numbers (thousands groups joined), month names and
  era (př. n. l.) not given by the question must be equal; yes / no answers have the same
  polarity, and a negation the question does not have must be in both answers or neither; for
  comparison and temporal the pick of the compared entities (one of them, both, neither) must be
  the same; every word of the shorter answer must be in the longer one in some inflected form;
  and a capitalized word of either answer that is not in the other, the question, the entity
  names or the pair passages is a new name, so the answers disagree. A shared year, or one shared
  word ("Nové Město" / "Staré Město"), is no longer enough.
- **Single-passage ablation.** For a complete instance the job has two more request parts,
  `without_1` and `without_2`: the same prompt with one pair passage removed and the distractors
  kept. The record is kept only when neither answer agrees with the pair record's (null, or a
  different answer). Otherwise it is skipped: one passage, with the distractors and the teacher's
  world knowledge, was enough. The outcomes are a generation note (`ablation: without_1: null;
  without_2: a different answer (...)`), and the part request hashes are in
  `generation.requests`. A two-way comparison guessed correctly without one passage is dropped
  too, which is a coin flip. The yield of comparison questions is therefore lower by design.

Smoke (`rag_multihop.yaml`, v0.3, 150 pairs, $0.044 in total): pairs 118 accepted, 16 declined by
the teacher (mostly comparison pairs of unrelated kinds), 16 rejected after 3 attempts (both
entities not named, lexicon false positives on rare forms such as "ocelotů"); instances 89 of 116
accepted (bridge 42, comparison 32, temporal 15; 17 missing_pair). Skips: the grounded teacher
cited only one pair passage (10; it often identifies the bridge entity from world knowledge),
answers disagree (8), missing_pair answered (6), complete not answered (3). Inspected: bridge
questions are mostly real two-hop questions ("Kde se narodil spoluautor díla Tiempo de morir?");
comparison questions are dominated by "who is older" over birth dates; some bridge questions
describe the entity too vaguely ("lékař a politik, který byl jedním z abiturientů"), which no
check catches. Grounded answers are full sentences that often name the bridge entity.

Re-run with the strict agreement and the ablation (`rag-35-multihop-v2`: the same 150 pair
instances, cached pair answers re-checked; $0.038 of new requests). Pairs: 117 accepted, 17
rejected, 16 declined (the off-by-one and order checks rejected none of the earlier accepted
pairs). Instances: 92 of 115 accepted. Of the 103 complete instances, 88 pass the main answer
(skips: one pair passage cited 9, not answered 2, disagreement 3, rejected 1). The ablation then
drops 5: in 4 a hard distractor holds the same fact (the lead of Leonard Cohen, Český Brod or Rudy
Ray Moore, an article on the same region), so the evidence is redundant; in 1 the teacher picked
the older film from one passage. 83 complete instances survive (bridge 36, comparison 31,
temporal 16). Without one pair passage the teacher answers null in 68 of them. In 15 it gives a
different answer, usually a partial one from the remaining passage, such as the city instead of
the state, or the bridge entity itself. The strict agreement now
rejects contradictory picks ("Vilém Körber" / "Starší byl Volin"), ranges ("21 až 23 let") and
years not in the pair passages. Missing_pair: 9 of 12 answered null; the 3 answered ones found
the fact in a same-entity or BM25 distractor (or wrote "the state is not given"), and were skipped.
These routes stay in smoke configs. Comparison questions are almost all "who is older".

**Production decision (wave 2, local teacher).** Trial `rag_multihop_trial_local.yaml` (Gemma 4 31B
FP8, 450 pairs, v0.3; Wikipedia pairs, distractors from Wikipedia, Wikisource and psp.cz): pairs
340 accepted (bridge 135 of 153, comparison 96 of 153, temporal 109 of 144); complete instances
accepted bridge 82 of 111, comparison 45 of 80, temporal 69 of 83, with the ablation dropping 9, 2
and 2; missing_pair 49 of 57 answered null. Without one pair passage the teacher answered null in
both ablations for 61 of 82 bridge and 68 of 69 temporal records. Inspected: bridge questions are
real two-hop questions; the prompt change of `multi-hop-3` (prefer properties other than age,
identify the bridge entity by a specific detail) cut "who is older" comparisons to 21 of 56, but
let in category questions answered "Oba" ("Kdo pochází z Norska, Rosenborg BK, nebo Jon Fosse?",
26 of 96 pairs), and 16 of 45 accepted comparisons had a non-null answer in both ablations.
`multi_hop_teacher` v5 therefore requires a number on each side of a comparison. Re-trial of the
production config (`prod5_multihop.yaml` at `--n-scale 0.04`, 360 pairs): comparison pairs 59 of
113 accepted; complete instances bridge 58 of 76, comparison 22 of 33 (both ablations null in 18),
temporal 51 of 58; missing_pair 29 of 33. **Bridge, comparison and temporal are production-ready**
(`prod5_multihop.yaml`, ablation on). Residual: rare misspelled names in the question
("Fügnerováy"), comparisons again mostly years (18 of 30).

Iterative search stays smoke-only: in the same trial 177 of 200 were accepted, but the user's
question alone ranks the missing passage in the BM25 top 10 for 68 of 81 found_first and all 47
nothing instances, so the "first search did not find it" premise holds for only 13 of 81
found_first steps. A premise gate would leave about 16 % of found_first; not done.

### Iterative search: `ret.evidence_sufficiency` route `iterative`

From an accepted pair record: the question, `searches` (the queries already issued, a numbered
list; presented as „Dosavadní vyhledávací dotazy“) and everything they returned. Steps (`steps`):
`found_first` (the question found passage 1 and BM25 negatives; bridge: the next query must name
the bridge entity passage 1 revealed; comparison / temporal: the passage of one entity was found,
the next query must name the other), `nothing` (only negatives: a reformulation) and `found_both`
(a second query, the missing entity's title, found the other passage: the answer).
`iterative_search_teacher` (v2, prompt `iterative-1`, the sufficiency format checks) decides; a
decision other than the step's policy, a follow-up query repeating an issued query or
(found_first) not naming the entity is skipped.

Retrieval check (`retrieval_check: {k, background, words, gate}` in the task spec, copied into
the instance strata): the follow-up query of `found_first` must rank the missing pair passage
within the top `k`, and the follow-up query of `nothing` must rank either pair passage there.
The ranking is BM25 (the existing `czech_bench.silver` index) over `background` article leads of
the pool (`words`: the lead length; the first documents by a hash of their id, without the pair's
documents) plus the passages already shown. The missing passage is itself a lead, so the other
leads are its natural competitors. The ranks of the follow-up query and of the user's question
are a generation note (`retrieval: ...`). With `gate` (default true), a miss is a skip.

Smoke (`rag_iterative.yaml`, 110 instances from the 118 pairs of the multi-hop smoke run, $0.016):
98 accepted (found_first 45, found_both 30, nothing 23). Skipped: found_first answered at once (9,
the teacher identifies the bridge entity or the date from world knowledge), found_both not
answered (2), a follow-up query not naming the bridge entity (1). Follow-up queries are mostly
good narrowing ("kdo jsou tvůrci seriálu Stranger Things", "v kterém okrese dnes leží město Český
Brod"); some are questions rather than keyword queries, and reformulations after `nothing` often
just reorder the question's names ("Samed Yeşil datum narození Serdar Tasci datum narození").

Retrieval check (`rag-35-iterative-v2`, `k` 10 over 6000 leads, $0.015): 96 of 110 accepted. Every
follow-up query that passed the other checks also passed the retrieval check: `found_first` 40 of
40 rank the missing passage in the top 5 (34 first), and `nothing` 29 of 29 rank a pair passage in
the top 5. The gate dropped nothing. The check also shows that the steps' premise is often false
for this retriever. For `found_first`, the user's question alone already ranks the missing
passage in the top 10 in 29 of 40 instances. For `nothing`, the question ranks a pair passage
first in all 29. The construction's "the first search did not find it" comes from the sampler's
BM25 over random passages, not from what a search over leads would return. Until the premise is
checked too, `nothing` (and partly `found_first`) stays smoke-only.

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

### `ret.relevance_classify` with `criteria: user_defined` and `ret.rerank` by the criterion (`criteria.py`)

Shares the annotations of an accepted general graded relevance record (production: the records of
`prod3-topup-rag`, read through `upstream_runs`). The student's query is the broad request of the
same bundle question (`broad` variant, weight 3, or the `context` turn, weight 1: "Jaká byla role
Jiřího Strejce při překladu Bible kralické?"); the criterion is the question's own need, turned
into a relative clause by rule ("které uvádějí, kdy se Jiří Strejc stal členem týmu
překladatelů"; only questions with a leading question word, a preposition and a question word,
or a frequent yes/no verb, which gets "zda"). The candidates are the general record's. The
presentation states the criterion in a clause ("Za relevantní považuj jen pasáže, …";
`input_placeholders: [criteria]`), on the binary scale.

`criterion_grades` (v1, prompt `criterion-grade-1`) grades each candidate again against the broad
request and the criterion. The question's general grades are a second annotation of the same
need: relevantní there must be relevantní here, nerelevantní must stay nerelevantní (částečně
relevantní may go either way); a disagreement is a skip, as is a record with no relevant
candidate. `plain_keep` keeps only a share of the records without a partially relevant candidate
(those show the difference between the broad request and the criterion best).
`rerank_from_relevance` with `criteria: user_defined` in the spec projects the accepted criterion
records into rankings (relevant first; mostly the relevant_only cutoff).

Trial (`prod5_rag35.yaml` at `--n-scale 0.06`): 240 instances, 232 accepted (5 with no relevant
candidate, 3 disagreeing with the general grades); 120 criterion rankings projected. Labels: 236
relevantní, 788 nerelevantní; of 23 candidates graded částečně relevantní for the question, 20 are
nerelevantní under the criterion. Nearly every record has exactly one relevant candidate (the
question's own passage), so these records teach applying a stated criterion over a broad
request, not label diversity. A first version let in requests with unresolved references ("Jaký
je vztah této rostliny k hmyzu?"); `criterion_from_relevance` v2 skips demonstratives.

Not generated: content-type criteria ("only passages that give a date") and free aspects that are
not a bundle question ("legal rather than economic aspects"); they would need their own
criterion annotation.

### `ret.crosslingual_relevance` (route `translated_query`)

The catalogue's default route uses WMT documents, which are benchmark-only. Here the query is a
bundle's English variant; candidates are the bundle passage and BM25 negatives for the Czech
question. `crosslingual_grades` grades every candidate against the Czech question, so labels never
depend on the translation; an own passage graded below relevantní is a note. Only
`query_language: en` (others refused). BM25 negatives are easy (smoke: all graded nerelevantní).

### `ret.evidence_select` (`complementary.py`)

The role of every passage for a question and its stated answer: `nezbytná` (the only passage
with a fact the answer needs), `zastupitelná` (a needed fact that another passage gives too) or
`nepodstatná`. Built from accepted complete linked-pair records of `sem.multi_passage_qa`, whose
support is verified: the single-passage ablation failed without either pair passage while the
distractors were shown.

- **Complementary** instances (no added passage): no request; the pair passages are nezbytná, the
  distractors nepodstatná.
- **Redundant** instances (`redundant_share`): a sentence window (`pair_words`) of another pool
  document that names the entity of pair passage i (the bridge entity for passage 2, or the
  compared entity) and contains the fact's key values (the numbers of passage i's evidence
  quotes; for a bridge answer without numbers its capitalized words). The pool is scanned once for
  the head words of all pair entities. `evidence_select_teacher` (v1, the grounded prompt
  `grounded-1`) sends two requests: `swap` (without pair passage i) must answer, cite the added
  passage and agree with the pair answer (`multihop.agreement`); `without_other` (without the
  other pair passage) must not agree. Then i and the added passage are zastupitelná, the other
  pair passage nezbytná. Otherwise skipped.

Trial (`rag_evidence_select_trial_local.yaml`, from the multi-hop trial, `redundant_share` 0.7):
100 instances sampled from 245 complete records (145 without a usable repeated fact); 76
complementary accepted, redundant 5 accepted of 24. Of the 5, two added passages only mention the
entity and the value together (a road "over the Hron" near Banská Bystrica, not "the town lies on
the Hron"). The production re-trial gave 4 of 16 redundant accepted. **Deferred**: the repeated-fact
construction is too rare and partly co-occurrence, and complementary-only instances do not teach
the contrast. The code, catalogue entry and trial config stay for a later source of repeated
facts (e.g. #14 cross-document consolidation).

Conflicting evidence (rozporná) is not generated: no reliable source of real conflicts, and
synthetic ones are not added.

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
  entities drift. Dropped from production; the grounded corpus re-trial (#35) removes forms of the
  query word and type mismatches but is still inadequate. Only inflected_forms (MorfFlex) is
  usable.
- **Multi-hop**: some bridge questions describe the entity too vaguely to identify it; the
  grounded teacher often answers from world knowledge (skipped when it cites only one pair
  passage); comparison is dominated by birth-date questions.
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
