# Query understanding, structured search and retrieval evidence (#35)

Training records for search and RAG systems: query-only tasks (rewriting, classification,
expansion, decomposition, clarification), structured search requests and tasks over retrieved
passages. They extend the #23 query/relevance chain and use the shared foundation of #21
(sampler, exclusions, canonical schema, validation; [generation.md](generation.md)) and the
student-facing presentation of #24 ([instructions.md](instructions.md)).

The code is in `czech_gen/rag/`:

- query understanding: `queries.py`, run config `configs/generation/rag_query.yaml`;
- structured search requests: `search.py`, `configs/generation/rag_search.yaml`;
- tasks over retrieved passages: `evidence.py`, `configs/generation/rag_evidence.yaml`;
- query-focused output over a passage: `focused.py`, `configs/generation/rag_focused.yaml`.

SQL generation is out of scope (#33). Read-only SQL over synthetic databases may follow the
search-request route later: a canonical query first, then the teacher writes the question.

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
| `underspecified` + `clarification` | the query with an unresolved reference, an ambiguous subject or a missing constraint the answer depends on, and the question that asks for it |
| `broad` | a broader, exploratory form of the query that is still clear without asking the user (a control for clarification) |
| `combined` (once per bundle) | one question asking for all the queries' information |

The record is an ordinary `ret.query_generate` record: its target `items` are the queries. The
variants are intermediate annotations in the same target (`variants`, `combined`). The passage
grounds the generation only: no student input of the derived tasks contains it (the passage is a
`context` source, and the inputs are `generated` texts that name the bundle record, its model,
prompt and request).

A bundle is accepted when its queries pass `query_teacher`'s checks. A variant that fails its own
format check is left out of the bundle with a note (context/follow-up and
underspecified/clarification only as pairs), and only the projections that need that variant skip
the query: one broken optional variant does not discard the bundle or cost a retry.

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
| `ret.query_clarify` (new) | the underspecified query | the clarifying question | 40 % a control: the specific query or (half of the controls, `broad_share`) its broad exploratory form; target „Dotaz je dostatečně jasný.“ |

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
  dimension. The request does not depend on the dimension, and `project_annotation` gives the
  target of any dimension and label set from the stored annotation, so a later projection route
  can make examples of other dimensions without another inference request. `taxonomy: user_defined` shows a user-defined grouping of the default labels (for
  example vyhledání faktu / dohledání dokumentu / průzkum tématu), optionally with definitions.
  Its labels are a deterministic projection of the same annotation. The inputs are drawn from
  all variants (query, keywords, wordy message, follow-up with context, underspecified, combined),
  so form, specificity, complexity and context dependence vary.

### Checks

Every record gets the common validation of #21 and the format check of its default rendering.
On top of that:

- **Bundle** (rejected, with feedback for a retry): all of `query_teacher`'s checks on the
  queries and their evidence.
- **Variants** (a failing variant is left out of the bundle, with a note; no retry):
  - a non-empty single line;
  - keywords are at most 8 words and not a question;
  - follow-up, underspecified, broad and combined differ from the query;
  - the clarification is a question.
- **Bundle diagnostics** (notes, not gates):
  - the English variant is not identified as English;
  - the wordy variant is not longer than the query;
  - the underspecified variant is not shorter than the query, or equals the follow-up;
  - a query or variant that may refer to the passage ("v textu", "tento článek"…). This is a
    lexical cue only: "Text státní hymny" is a meaningful standalone request.
- **Projections** (`FromRecord`): validation recomputes both the input and the target from the
  bundle record. For spelling it recomputes the noise from the recorded recipe. A tampered input
  or target is a problem.
- **Expansion:**
  - at most `max_items` distinct expressions of at most 4 words, in Latin script;
  - none is already in the query as whole words ("rada" is in "obecní rada", "radnice" is not);
  - diagnostic only: lower-case words not in the pool lexicon (seen 3+ times in non-OCR text).
    Rare inflections, historical spellings and technical terms are valid expansions, so this
    is a note for inspection, not a gate.
- **Classification:**
  - labels come from each dimension's set, and a single-label dimension has exactly one;
  - the target is the projection of the annotation;
  - diagnostics flag labels that contradict how the input was made, for example a follow-up
    labelled samostatný, a combined question labelled jednoduchý, or an underspecified query
    labelled konkrétní.
- **Settings that are refused when the run is set up:**
  - query_expansion `inflected_forms` (needs MorfFlex);
  - query_decompose `need_facets` with `decompose_from_bundle` (it has its own teacher route,
    `facets_teacher`, below);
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

### Smoke run (2026-12-22, after the review of #41)

- **Configuration:** `configs/generation/rag_query.yaml` on v0.2 train with the bench-0.2
  exclusions, `mode: smoke`.
- **Teacher:** Gemma 4 31B IT through OpenRouter (`configs/teachers/gemma-4-31b.openrouter.yaml`:
  temperature 0, seed 0, thinking off).
- **Storage:** `data/generation/rag-query-35b`, internal storage (the first run, with the
  stricter gates, is `rag-query-35`).
- **Cost:** $0.05 for the whole chain.

| task | accepted | rejected | composition |
|---|---|---|---|
| ret.query_generate (bundles) | 39 | 1 | 20 born-digital, 10 OCR, 10 transcriptions requested; no variant left out |
| ret.query_rewrite | 30 | 0 | spelling 14, resolve_context 7, retrieval_keywords 4, to_czech 3, clarity 2; 4 unchanged |
| ret.query_decompose | 16 | 0 | 11 combined, 5 simple |
| ret.query_clarify | 16 | 0 | 8 underspecified, 7 specific and 1 broad controls |
| ret.query_expansion | 20 | 0 | all four types; 2 empty |
| ret.query_classify | 20 | 0 | all eight dimensions; 2 user-defined taxonomies |

The rejected bundle quoted its evidence inexactly three times. The bundle diagnostics were: the
underspecified form equal to the follow-up (11; both lack the subject, which is expected), an
English variant identified as Czech (5, short names), an underspecified form not shorter than the
query (2) and a possible reference to the passage (7, among them "Kdo podle textu zajistil…",
which would deserve a rewrite; the cue is kept as a diagnostic, as the review asks). `czech-gen
validate` finds no problems.

The underspecified forms now leave a reference unresolved ("Kam se stěhují?" → "Které
organizace nebo stanice se stěhují?"; "Kdo to napsal?"); the broad forms are clear topic
requests ("Klimatické podmínky v Rabacu"). Without the lexicon gate, the expansions include
invented or garbled forms ("městsképřistupnice", "vázací datum") and one mixed-script word, now
rejected by the Latin-script check added after this run; they are diagnostics for inspection.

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
  for "pan Václav"). Without a lexicon gate misspellings remain too (a diagnostic). Expansion records
  need a stronger teacher, or review, before large-scale use. historical_vocabulary in
  particular should not be weighted up on this teacher.

### Limitations

- All query-only targets are teacher silver. The variants keep the information need by
  instruction only.
- Ambiguity is constructed from a specific query (an unresolved reference or a missing
  constraint); multiple word senses are not. A broad query is a control that needs no
  clarification.
- English is the only foreign query language (de is refused).
- Queries come only from passages, so every bundle starts from a narrowly answerable need.
  Document-free topic/discovery, known-document and mixed-intent needs are a follow-up.
- Topic is not a classification dimension (cls.topic covers it).
- inflected_forms expansion is not generated (needs MorfFlex or a complete paradigm source;
  UD gold attests too few full paradigms, vocatives especially). need_facets decomposition has
  its own route (below).

### Facets of an information need (`facets_teacher`, follow-up)

`ret.query_decompose` with `mode: need_facets` (`czech_gen/rag/facets.py`, run config
`configs/generation/rag_facets.yaml`). The input is a bundle's combined question (weight 3),
one of its queries (2) or its verbose form (1); a simple query is a control whose answer has one
facet. The teacher sees only the query and lists the facts a complete answer must contain: 1–6
short Czech noun phrases (2–10 words), each understandable alone, one fact each (a comparison
needs each compared value), ordered so that a fact needed to find another comes first. The
target is an ordered text list (silver).

- **Gates (retry):** 1–6 distinct facets of 2–10 words; no question ("?" or a leading question
  word) and no sentence (final ".").
- **Diagnostics:** fewer facets than the bundle's queries for a combined question, more than one
  for a simple query, a pronoun or demonstrative ("tehdy", "v tomto roce"), words not in the pool
  lexicon.
- **Presentation:** `mode` is a partition: the subquery seeds are used only for subqueries, the
  "Jaké dílčí informace…" seed and a new explicit seed only for need_facets.

**Smoke run (2026-12-23).** `data/generation/rag-facets-35`, Gemma 4 31B IT through
OpenRouter: 35 bundle and 35 facet requests (with retries); 28 of 30 bundles and 27 of 28 facet
records accepted; `czech-gen validate` no problems. Sample:
`data/generation/rag-facets-35/sample.md`. Most facets read well ("chemický vzorec bilirubinu",
"průběh Gmelinovy reakce s bilirubinem"); some are clumsy nominalizations ("časnost chození
Berchty po domech", "místo nacházení továren") and one misreads its question ("výdaje Hedbavy
na kouzelný stav" for "Co Hedbava utkala"), and facets keep the query's own vague references
("v tomto roce"). The facets are silver without a judge; a second-teacher comparison or a
sampled review should precede production use.

## Query expansion: teacher comparison and the corpus-informed route

### Query-only teachers compared (review of #41)

`scripts/compare_expansion_teachers.py` sends the same `expansion_teacher` request for 40
keyword queries of the `rag-query-35b` bundles (max_items 8, the four expansion types in
rotation) to Gemma 4 31B and to Qwen3.5-397B-A17B (open weights, Apache 2.0;
`configs/teachers/qwen3.5-397b-a17b.openrouter.yaml`), both through OpenRouter, and parses the
answers with the generator's checks (at the time, an expression repeating a query term rejected
the whole answer).

| teacher | accepted | rejected | expressions | empty lists | words not in the lexicon | cost |
|---|---|---|---|---|---|---|
| Gemma 4 31B | 34 | 6 | 109 | 7 | 5 | $0.002 |
| Qwen3.5-397B-A17B | 25 | 15 | 115 | 9 | 5 | $0.014 |

Neither teacher is reliable for query-only historical vocabulary. Qwen gives more inflected
forms and real exonyms ("Wittingau" for Třeboň, "Košuth", "Rabacu/Rabaci"), but it repeats
query terms and writes rewordings of more than 4 words (most of its rejections), and it invents
history to fill the type ("biograf Trafačka", "Pernštejn" for Pirna). Gemma is terser and
drifts too ("Francouzsko", "městské přistupnictvo", a Cyrillic word). The stronger teacher does
not justify 7× the cost for this route. Two consequences:
- the query-only route now leaves out a bad expression (repeating the query, more than 4 words,
  not Latin script, a repeat) with a note and keeps the rest, instead of rejecting the answer;
  rerun with this rule on the same 40 queries: Gemma 40 accepted, 138 expressions, 8 empty
  lists, 12 lexicon notes ($0.002); Qwen 40 accepted, 145 expressions, 15 empty lists (mostly
  every expression repeated a query term), 4 lexicon notes ($0.013);
- historical vocabulary should come from the corpus-informed route below.

### Corpus-informed expansion (`expansion_corpus_teacher`)

A separate route of `ret.query_expansion` (`configs/generation/rag_expansion_corpus.yaml`;
`czech_gen/rag/expansion.py`):

- **Passages.** `expansion_corpus_from_bundle` takes the query or its keyword form from a bundle
  (as the query-only route). Passage 1 is the bundle's own passage, a known relevant text
  (`own_passage`, default true). It adds `n_passages` (5) passages retrieved for the query from
  other documents with the BM25 index of #23 over the pool, one per document, interleaved by
  period group (historical first) so that both appear when the hits have both. The passages are
  `reference` sources of the instance
  (`expansion@reference.<i>`), with item ids in `strata.passage_ids`: provenance, never a
  student input. The student input is the query only.
- **Teacher.** The teacher sees the query and the numbered passages and copies at most
  max_items expressions from them (old spellings, variant and inflected forms, synonyms or
  closely related terms of a query term), naming the passage.
- **Attestation.** An expression is kept only if `anchor.find` (the span anchoring of #23)
  locates it in one of the passages: exactly, case-sensitive, at word boundaries and with its
  punctuation ("Karel IV" is not attested by "Karla, IV." or "karel IV"). Only whitespace runs (a
  line break for a space) and OCR line-break hyphenation ("Kar-⏎líně" for "Karlíně") may differ.
  Each item's `support` entry records the passage (`source_id`), the offsets in it and the
  attested source text; validation repeats the same test at the recorded span. Unattested,
  repeated, overlong or query-repeating expressions are left out with a note.
- **Empty answers.** If the teacher proposed expressions and none survived the checks, the
  instance is skipped: a failed generation, not a negative example. An explicitly empty answer is
  a valid no-result example, but it is kept only for the instances the sampler marked
  (`empty_keep_share`, default 0.25, `strata.keep_empty`); on the others it is skipped, so
  no-result examples stay a small share.

**Smoke run after the #53 review** (`data/generation/rag-expansion-corpus-35b`, same seed and
bundles, Gemma 4 31B, $0.049 with the bundles): 22 expansions; 20 accepted, all with
expressions (57 in total, 1–8 each), so the positive yield is 20/22. 2 were skipped: one
proposed only unattested or invalid expressions, one was an explicit empty answer not marked
to be kept. 41 of the 57 expressions come from the bundle's own passage and 16 from retrieved
passages: "Mattea Viscontiho", "Viscontiův" for Visconti; "kněhkupectví", "kněhkupectvích",
"racionelního včelařství" for a bookshop query; "pohřbův" for "pohřby"; "Božská miľost" in its
source spelling; "rozvodňo-⏎vání-se potoků a řek" across a line break. Weak points remain: the
own passage gives contextual terms more than variants of a query term ("generální ředitel",
"deficit" for a television budget query), and the relation is still the teacher's call.

**First smoke run** (`data/generation/rag-expansion-corpus-35`, whole-word case-insensitive
attestation, no own passage, Gemma 4 31B, $0.05): 20 bundles (half
historical), 20 expansions, all accepted; 10 with expressions (1–7), 10 empty. Attested
expressions came from historical passages as often as from contemporary ones (9 each, plus 5
from 1945–1989): "jesuity", "jesuité", "jesuita" for "Jesuiterové"; "Kněhkupectví",
"kněhkupectvích" for a bookshop query; "Visconta" for Visconti. Weak points: BM25 often finds
passages that share only a common word, so half of the lists are empty, and the teacher still
copies loosely related terms ("Palné střelné zbraně" from an encyclopedia list for a Karadžić
query; "Mařka" for Marka). Attestation proves that a form occurs in the collection, not that it
means the query term; the relation remains the teacher's (sample review, no judge).

## Document-free query bundles (`topics.py`, route `document_free`)

Run config: `configs/generation/rag_query_topics.yaml`.

### What the bundles are

Every `query_bundle` query asks for a fact its passage states. Real search needs are broader, so
`topic_bundle` (ret.query_generate, parameter `query_intent`) uses the passage only as a seed. It
writes requests of three intents:

- **discovery:** an exploratory request about the passage's topic (an overview, materials, a
  period, people, places). The passage would be one relevant result among many.
- **known_document:** the user looks for this document and names it by what its catalogue says
  (title, author, year, kind, place, publisher, PSP sitting). `topic_seed` gives the teacher
  only real metadata: `czech_gen.det.records.catalogue_row` for Wikisource, semANT/Kramerius and
  PSP, or the title of a Wikipedia article. Documents without metadata are not sampled for this
  intent or for mixed.
- **mixed:** two needs in one request: the document and a fact or topic in it, or a topic with a
  constraint (a period, a place, a kind of document).

### Variants and checks

- **Variants.** Every request gets the query-only variants of `query_bundle`: keywords, verbose,
  english, context/followup and underspecified/clarification. The broad form is left out
  (these requests are broad already).
- **Rejections.**
  - A bundle needs `n_queries` distinct one-line requests, and none may refer to the passage.
  - A known_document request must name a catalogue value, checked by stem: a title word, the
    author's surname or the PSP designation, generic words such as "schůze" or "číslo"
    excepted. In a mixed bundle at least one request must do so.
- **Dropped follow-up pairs.** The context/followup pair is left out, with a note, when a name of
  the request (a capitalized word that does not start it) appears in neither part. Such a
  conversation would not mean the request (an early smoke had "Zajímám se o postavy z české
  literatury." + "Kdo to byl?" for "Kdo byl Emil Šop…?").
- **Target.** The target has `intents`, and no `evidence` and no `combined` question.

### Where the bundles go

- **Query-only projections.** ret.query_rewrite, ret.query_clarify, ret.query_classify and
  ret.query_expansion take these bundles as they take factual ones.
- **Evidence tasks.** They need `evidence` and skip these bundles: grounded answers,
  multi-passage questions, sufficiency, focused summaries, titles, cross-lingual relevance.
- **Not presented as ret.query_generate.** Presentation sets `supported: {query_intent:
  [factual]}`. The student instruction asks for queries the passage answers, and known-document
  requests use metadata the student never sees.
- **The factual generators refuse other intents.** `query_teacher` and `query_bundle` refuse any
  configured `query_intent` other than factual.

### Smoke run (2026-12-23)

`/mnt/maia/czech_llm_data/generation/rag-query-topics-35b`, Gemma 4 31B over OpenRouter, three
rounds.

- **Records.**
  - 16 bundles were accepted at the first attempt: discovery 10, mixed 4, known_document 2.
  - Derived records: ret.query_rewrite 12, ret.query_clarify 10, ret.query_classify 12 and
    ret.query_expansion 8, all accepted. `czech-gen validate`: no problems.
- **Follow-up pairs.** 22 of the 32 requests kept a context/followup pair.
- **Spend.** About $0.013. The earlier iteration rag-query-topics-35a, before the follow-up
  check, cost about $0.014.
- **What the samples show.**
  - Discovery requests are mostly real topic requests ("materiály k sociální péči o legionáře a
    jejich rodiny", "Kina v Jaroměři a jejich programy v 30. letech 20. století"). Some drift to
    a single fact ("Jaké jsou různé disciplíny mistrovství ČR v orientačním běhu?").
  - Known-document requests name the title or the author ("ČSD Hradec Králové propagační
    měsíčník 1934"). Wikipedia known-document requests tend to add "Wikipedie" because the
    metadata names the source.
  - Mixed requests over Wikipedia often end with "v jakém zdroji to najdu", which is unnatural.
  - ret.query_classify, which does not know the intent, labelled discovery requests mostly
    `tematický přehled` (4 of 5 on the intent dimension).

### Limitations

- **The intent is not judged.** It is the instruction's; a discovery request can ask for one
  fact. ret.query_classify annotates the intent independently, but there is no agreement check
  yet.
- **Few known-document needs.** Known-document and mixed needs exist only for documents with a
  catalogue record or a Wikipedia title. In the smoke run, 2 of 16 bundles were known_document.
- **Follow-ups can still drop information.** The follow-up check covers names only; a
  follow-up can still lose a period or a constraint the context does not give.

## Structured search requests (`ret.search_request`, new)

The input is the user's request (or a two-message conversation whose last message completes it)
and a search API schema described in Czech. The target is one JSON request with the schema's
four keys:

- topic search terms;
- filter predicates `{field, op, value}`;
- sorting by date (or null);
- a result limit (or null).

### Reverse generation

1. **Constraint spec.** `constraint_spec` draws a spec per passage, seeded by the instance, from
   the document's reliable metadata, so that the passage matches it:
   - a year, a year range or a bound (≥, >, ≤, <) that contains the document's year, never later
     than 2026;
   - the document type of its genre (noviny, časopis, encyklopedie, úřední dokument, kniha…);
   - the language;
   - a sort order by date;
   - a limit of 5, 10 or 20;
   - in 12 % of cases, no constraint at all (control).
2. **Teacher request.** `search_bundle` is a query bundle (above) with a search part. For the
   spec, given as English constraints, and the passage's topic, the teacher writes:
   - the request in natural Czech;
   - the same request as two user messages: the topic, then the constraints with a reference
     back;
   - the topic's search terms.

   The teacher never sees a schema.
3. **Schema.** `ret.search_request` (`search_request_from_bundle`) draws a schema per record. It
   is a `given` input whose rule is the schema's parameters. Schemas vary in:
   - key and field names (Czech, English or short: `dotaz/filtry/razeni`, `query/filters/sort`,
     `q/where/order_by`);
   - a year field (integer) or a date field (ISO);
   - operators as symbols (`>=`) or words (`gte`);
   - document types as Czech values or English codes;
   - languages as codes or names;
   - distractor fields (page count, shelfmark) that no request uses.
4. **Target.** The target is the spec mapped to the schema (`canonical_request`). The filters,
   sort and limit are exact; the search terms are the teacher's (silver).
   - One filter per bound: a year range is two filters.
   - A year range on a date field is `>= YYYY-01-01` and `<= YYYY-12-31`.
   - "after 1918" is `> 1918-12-31` (`> 1918` on a year field); "before 1938" is `< 1938-01-01`.
   - A single year on a date field is two bounds.
   - Unstated constraints are absent.

   Validation recomputes the input and target from the bundle and checks them against the
   schema (`schema_problems`):
   - keys;
   - fields in the schema;
   - operators and enum values of the schema;
   - integer years and ISO dates;
   - sort field and order;
   - a positive limit.

### Checks of the teacher's search part

The search part is independent of the query variants. If it fails these format checks it is
left out of the bundle (`search: null`, a note) and the rest of the bundle is kept; a left-out
query variant does not affect it. There is no retry for it.

- **Shape.** Terms, a request and a two-message conversation, each a non-empty single line;
  terms of at most 8 words.
- **Requested values.** Every year of the spec is in the request and in the conversation, in
  digits; the limit is stated, in digits or as a Czech number word.

Diagnostics (notes for inspection, not gates; they do not prove or disprove that the wording
means the spec):
- other years in the request: a topic date ("1. světová válka, 1914") is valid;
- a constraint year or the limit repeated in the terms (a number of the topic, "Charta 77",
  "Škoda 120", is valid);
- a term word without a word of the same stem in the request (inflection changes such as
  Praha/Praze are valid);
- a demonstrative instead of the topic ("o této atletce"), a possible passage reference, words
  not in the pool lexicon;
- a bound or sort direction without its usual wording cue (`wording_notes`: "od", "po roce",
  "před", "nejpozději", "od nejnovějších"…).

The target is the exact mapping of the *sampled spec*, not a parse of the teacher's wording:
whether a request says a publication year rather than a historical date, or reads a bound as
exclusive, is by instruction. To cover the boundary conditions with known semantics,
`template_share` (0.2 in the smoke config) of the requests are fixed Czech templates of the same
spec and the teacher's terms (`template_request`, recorded as a `transform` of the input and
recomputed by validation): every bound in two wordings ("vydané až po roce 1918 (rok 1918 už
ne)", "vydané do roku 1938 včetně"), both sort directions, no constraint, and the conversation
form.

### Presentation

- The schema is shown as the input kind `schema`, the first message of a conversation as
  `history`.
- `records.json_object` format clauses list the target's keys (`json_keys` comes from the
  record's `fields`).
- The output is the request as JSON.

### Smoke run (2026-12-22, after the review of #43)

- **Configuration:** `configs/generation/rag_search.yaml`: v0.2 train with the bench-0.2
  exclusions, `mode: smoke`. The passages are 50–200 words, of genres with a reliable document
  type, half historical.
- **Teacher:** Gemma 4 31B IT through OpenRouter (temperature 0, seed 0, thinking off).
- **Storage:** `data/generation/rag-search-35b` (the first run, with the stricter gates, is
  `rag-search-35`).
- **Cost:** about $0.02.

| task | accepted | rejected |
|---|---|---|
| ret.query_generate (search bundles) | 36 | 0 |
| ret.search_request | 34 | 0 |

- **Bundles:** two search parts were left out (a one-message history, empty terms); their query
  bundles were kept. Diagnostics: terms without a same-stem word in the request (6), a range or
  single year without its usual cue in the conversation (4), one demonstrative ("o této
  atletce", with the terms "atletka sediboj", which the earlier gate rejected).
- **Requests:** 20 single requests and 14 conversations, 6 from templates; date constraints of
  every kind (≤ 7, ≥ 5, > 4, = 5, range 4, < 1), both sort directions, 9 without a date.
- `czech-gen validate`: no problems.

The first run (`rag-search-35`) rejected 5 bundles and needed retries for 16 of 36, mostly for
the lexical gates now turned into diagnostics. The inspected wordings read correctly: "do roku
2002", "po roce 1988", "v roce 1992 nebo dříve", "od roku 1759 do roku 1769", "seřaď je od
nejstaršího". A degenerate bound "do roku 2026" (the current year) still occurs.

### Limitations

- **Constraints.** The bundle route (`search_request_from_bundle`) has only dates, document
  type, language, sorting by date and a limit. Author, title-word and place filters, OR and
  NOT, several requests and unsupported constraints come from the extended route below.
- **Teacher silver.** The search terms are the teacher's. Exact match is too strict for them, so
  evaluation should use token F1 or retrieval with the terms.
- **Document type.** It comes from the document's genre (news → noviny, encyclopedic →
  encyklopedie…), which is coarse for periodicals and books.

### Extended requests (`search_request_ext`, follow-up of #35)

The same task, `ret.search_request`, from the same search bundles, with an **extension** of the
bundle's constraint spec drawn per record (`czech_gen/rag/search_ext.py`, run config
`configs/generation/rag_search_ext.yaml`). The parameter `variant` names it:

- **metadata:** an author (`eq`), a word of the title (`contains`, a word of the topic terms) or
  a place of publication (`eq`). Authors and places come from short fixed lists of real
  catalogue values (Wikisource authors, Kramerius places of publication). They are the user's
  wishes, not facts about the bundle's passage. An author is drawn only if the request's period
  can contain one of their editions (the earliest year of their works in the v0.2 catalogue).
- **boolean:** document types joined by OR (`in` with a list, in the order of the request; one
  of them the document's own type), or an excluded document type or language (`neq`). The
  passage still matches the request.
- **multi:** two periods searched separately ("porovnej období 1880–1890 a 1905–1920"): two
  requests with the same terms and shared constraints, one per period; the bundle's date
  constraint and sorting are replaced.
- **unsupported:** a constraint the schema has no field for. The request leaves it out and the
  request's list of unsupported constraints names its kind from the schema's fixed list (rok
  vydání, typ dokumentu, jazyk, autor, název, místo vydání). The constraint is the bundle's own
  document type or language (the **teacher's request is kept** and only the schema lacks the
  field) or an added author or place.

Except for unsupported constraints of the bundle's own spec, the student sees a **fixed Czech
template** of the whole spec with the teacher's topic terms (as the template route above), so
the semantics of every constraint is known. The two-turn conversation form gives the topic
first and the constraints second.

**Schemas** of this route are list-shaped (`shape: list`): the response is a JSON list of
requests, one or one per period. Every request has a fifth key for the unsupported constraints
(`nepodporovano` / `unsupported` / `nelze`), an empty list by default. The extra operators are
`in`, `neq`/`!=` and `contains`/`~`. The schema is given in one of three formats
(`schema_format`): the Czech description, a JSON Schema (an array of request objects, with the
filterable fields under `x-pole`) or an OpenAPI fragment (`POST /search`, the request body
schema and the fields as comments). The schema offers the fields the spec uses (minus the
unsupported one), sometimes unused ones, and distractor fields.

**Configuration.** `variant`, `schema_format` and `form` are taken as configured: a fixed value
or a weighted `choice`, drawn per record (`variant` uniform and the format drawn with the schema
when unset; `form` defaults to the catalogue's). A value this sampler cannot produce (e.g.
`variant: basic`, which is the template route of `search_request`) stops the run with a clear
error instead of being replaced. Two-period requests keep the configured form too.

The target is a records target with `as_list: true`: `records.json_object` cannot render it
(even with one request), and it is shown as `records.json`. Validation recomputes the input
from the bundle and the recorded extension, and checks the requests against the schema
(`ext_problems`): keys, fields, operators, value types, enum values, `in` lists of at least two
values, ISO dates, the unsupported kinds, and that no unsupported constraint has a field.

**Smoke run (2026-12-23).** `data/generation/rag-search-35-ext`, Gemma 4 31B IT through
OpenRouter for the bundles (48 requests with retries, about $0.02): 31 of 36 bundles accepted
(5 rejected for an evidence quote not copied exactly), 31 extended requests accepted, all
presentable. Variants: metadata 13, boolean 8, multi 7, unsupported 3 (all three on bundles
without a document type or language, so all templated); schema formats: JSON Schema 13,
OpenAPI 10, prose 8. `czech-gen validate`: no problems. Readable sample:
`data/generation/rag-search-35-ext/sample.md`.

Limitations of the extended route:

- the requests are templates: the teacher writes only the topic terms, so the wording of the
  new constraints is not varied beyond two forms each;
- filter values are drawn independently of the topic, so an author and a topic often do not
  belong together ("Jiří Wolker", encyclopedia articles on a footballer); the mapping is still
  exact;
- OR joins only document types, NOT excludes one document type or language, and several
  requests only compare two periods;
- read-only SQL over synthetic databases is left for later.

## Tasks over retrieved passages

These tasks start from query bundles: queries with verbatim evidence quotes. The bundle target
stores each quote's offsets in the passage (`evidence`, bundle version 3). Search results are the
question's own passage and BM25 hard negatives from other split components of the pool, as for
ret.relevance_classify (#23). None of the negatives contains the question's evidence quote.
Random fallback negatives are drawn (seeded, bounded) only when BM25 finds too few.

**The construction is a sampling control, not ground truth.** Removing the question's own
passage or a part of a combined question does not prove that the remaining passages lack
paraphrased or duplicate evidence, and a combined question may not need every part. Whether the
passages answer the question is the grounded teacher's judgment from the passages it was shown
(silver). A mismatch with the construction (a removed source or a missing part answered, an
answerable or complete instance not answered, a part not cited) is a diagnostic note; the teacher
is never retried towards an expected answerability.

### `ret.grounded_answer`

**Instance (`grounded_from_bundle`).**
- One bundle question (question-style queries only).
- 2–4 passages: the own passage and negatives, or, in `unanswerable_share` of the instances
  (0.2 in the smoke config), negatives only (construction `removed_source`).
- **Same-entity negatives** (sampler version 3): when the own passage is removed
  (`same_entity_removed`, default on) and in `same_entity_share` of the other instances, the
  first negative is a passage among the BM25 top 60 for the question (then for the name alone)
  that mentions a name of the question,
  preferring one with a year that the question's evidence does not have
  (`same_entity_other_date`, else `same_entity`). This is the catalogue's "same entity, other
  event or date" distractor: a plausible but wrong answer is available. When no such passage is
  found the negatives are ordinary BM25 ones. Every negative's kind is recorded in
  `strata.negative_kinds` (same_entity_other_date, same_entity, bm25, random), so the pilot can
  compare answer quality by distractor kind.

**Target (`grounded_answer_teacher`).** The teacher answers only from the numbered passages,
with an exact quote per piece of evidence, or answers null. The record stores each quote as the
passage's own text, located exactly or up to whitespace and line-break hyphenation, with the
passage's canonical id.

**Mechanical checks (rejection with feedback):**
- Every quote is in the passage it names and is at most one sentence (60 words).
- `answer_type: span`: the answer occurs in a quote and is stored as the passage text.
- `short_free`: at most 15 words.
- A null answer has no evidence, and an answer has evidence.
- Diagnostics: the answer may refer to "the passages" (a lexical cue); a construction mismatch.

### `sem.multi_passage_qa` (aggregation)

**Instance (`multi_passage_from_bundle`).**
- The question is the bundle's combined question, which asks for every query's information.
- The bundle passage is cut at the sentence boundary nearest the middle between consecutive
  queries' evidence, so each part holds one query's evidence. Bundles whose evidence overlaps,
  or whose parts would be shorter than 12 words, are skipped.
- Negatives bring the passages to `n_passages` (3–4 in the smoke config). Configured values
  below 3 are refused, and a bundle with more parts than the drawn `n_passages` allows is
  skipped; `n_passages` is never raised silently.
- In `insufficient_share` of the instances (0.25), one part is left out (construction
  `missing_part`). No other passage contains its exact evidence quote.

**Target.** The same teacher writes a short answer of at most 25 words with all the requested
information, or null when the passages give only part of it. The answerability is the
teacher's, whatever the construction.

Only `reasoning: aggregation` is generated. Bridge, comparison and temporal questions would
need linked documents and a judge (catalogue route).

### `ret.evidence_sufficiency` (new)

**Task.** The next step of a search assistant, given the question and the retrieved passages.
The target is one JSON record:
- `rozhodnuti`: `odpovědět`, `hledat dál` or `doptat se`;
- `dotaz`: the follow-up search query, for `hledat dál`;
- `otazka`: the question to the user, for `doptat se`.

**Route.** These are projections of ret.grounded_answer records (`sufficiency_from_grounded`,
no teacher call):
- **odpovědět:** the grounded teacher answered.
- **hledat dál:** the teacher found no answer. The follow-up query is the user's question
  reduced to its own content words (`follow_up_query`: interrogatives, auxiliaries,
  conjunctions and prepositions left out; the whole question if nothing is left). It carries no
  answer-derived term. A query aimed at the missing information is a later extension.
- **doptat se** is not generated by this projection (`clarify_share` is refused). Replacing the
  question by its underspecified form while keeping the passages retrieved for the specific
  question does not keep the label: the passages can resolve the reference (all of them about
  the same person). It needs a decision made from the new input: the teacher route below.

**Teacher route** (`sufficiency_teacher_input` + `sufficiency_teacher`,
`configs/generation/rag_sufficiency.yaml`, a separate run config):
- **Input.** The passages of an accepted ret.grounded_answer record with its question or, in
  `underspecified_share` (0.4) of the instances, the bundle's underspecified form of it (an
  unresolved reference or a missing constraint). Its own passage is present or removed as in the
  grounded record.
- **Decision.** The teacher sees the query and the passages and chooses odpovědět (the passages
  answer everything asked), hledat dál (a clear query the passages do not fully answer; a
  follow-up query of at most 12 words aimed at the part the passages leave open, without
  guessing the answer) or doptat se (a real ambiguity the passages do not settle; one question
  about the missing constraint or reference, offering options only when the query or the
  passages name them), with a one-sentence reason (`target.reason`, for inspection).
- **No label from the construction.** The underspecified form may be resolved by the passages,
  and a partial answer is not sufficiency; the grounded record's answerability and the input
  variant are diagnostics only.
- **Checks.** The decision is one of the three; `dotaz` only and always for hledat dál;
  `otazka` only and always for doptat se, a single question of at most 30 words.

Smoke run (`data/generation/rag-sufficiency-35`, Gemma 4 31B, $0.08): 27 decisions, all
accepted: odpovědět 14, doptat se 8, hledat dál 5.
- The 12 specific questions with their own passage were all answered; the 3 with it removed
  were searched further ("kdy byl vyhlášen okres Otsego").
- Of the 12 underspecified forms, 8 were clarified ("Kdy byla vydána ta kniha?" → "Kterou knihu
  máte na mysli?"; "Jak zareagovala na jeho nabídku?" → "Koho máte na mysli, paní Žofii z
  prvního textu, nebo princeznu Annu ze druhého?"), 2 were answered because the passages
  resolved the reference, and 2 were searched further.
- Weak points: some clarifying questions only restate the pronoun ("Koho přesně máte na mysli
  slovem „jeho“?") instead of naming candidates, and some follow-up queries repeat the question
  verbatim. A judge or a stronger teacher would help before production.

Rerun with prompt sufficiency-2 (`data/generation/rag-sufficiency-35b`, $0.07 with the
upstream tasks; the wording only, no new checks): 28 decisions, all accepted: odpovědět 16,
doptat se 9, hledat dál 3.
- Clarifying questions ask about the missing referent ("Kterou knihu máte na mysli?", "O jaké
  těleso nebo objekt se jedná?") and offer options only where the passages name candidates
  ("Kterou osobu máte na mysli (např. královnu Alžbětu II. nebo velkovévodkyni Alžbětu)?").
- Follow-up queries still mostly restate the question as keywords ("čistá ztráta SFE
  Technologies za devět měsíců ukončených 29. července"); when nothing of the question is
  answered, the missing information is the whole question. One clarification still only restates
  the question ("S čím jsou srovnány konkrétně které věci nebo pojmy?").

Validation recomputes the input and target from the grounded and bundle records. Sampling a
derived task may now read the run's records: a sampler with `needs_records = True` gets
`records` before `make_derived`. This is a two-line change to `run.py`.

**Conversations and partial evidence** (sampler version 2, prompt sufficiency-3; the second
evidence PR of #35):
- **Conversation** (`history_share`): the bundle's follow-up ("A kdy se to stalo?") with the
  earlier user message it refers to as the input `context` (shown as the conversation, input
  kind `history`). The prompt says to read the query as the conversation makes it (a pronoun
  resolved by the earlier message is not a reason to ask) and that a follow-up query must be
  standalone: names, places and dates instead of "on", "tam", "tehdy". A follow-up query that
  keeps such a word is a diagnostic note.
- **Partial evidence** (`from_task: [ret.grounded_answer, sem.multi_passage_qa]`): a
  multi-passage record's combined question with its passages, all parts present (`complete`)
  or one left out (`missing_part`). The prompt already asks for a follow-up query aimed at the
  part the passages leave open, so a partly answered combined question is `hledat dál` with a
  query for the rest. Which part is missing is not given to the teacher; the construction is
  a diagnostic, as everywhere here.
- `from_task` may now name several upstream tasks (`run.from_tasks`); derived instances are
  drawn from their accepted records in one seeded order.

### Presentation

- Passages are a new input kind `passages` (Pasáže / Nalezené pasáže / Výsledky vyhledávání /
  Zdroje), with displayed identifiers like candidates.
- `grounded_answer` format clauses cover answer_only, answer_with_quote, evidence_only and json,
  with their empty forms ("V textu není uvedeno.", "Žádný", `{"odpoved": null, "dukaz": []}`).
- `answer_type` is stated.
- `ret.evidence_sufficiency` uses `records.json_object`.

### Smoke run (2026-12-22, after the review of #44)

- **Configuration:** `configs/generation/rag_evidence.yaml`: v0.2 train with the bench-0.2
  exclusions, `mode: smoke`. The bundles were made on passages of 80–250 words, with 2–3
  questions each.
- **Teacher:** Gemma 4 31B IT through OpenRouter (temperature 0, seed 0, thinking off).
- **Storage:** `data/generation/rag-evidence-35b` (the first run, with the construction gates,
  is `rag-evidence-35`).
- **Cost:** under $0.1 for the whole chain.

| task | accepted | rejected | composition (construction, teacher's answerability) |
|---|---|---|---|
| ret.query_generate (bundles) | 38 | 2 | |
| ret.grounded_answer | 30 | 2 | answerable: 23 answered, 2 null; removed_source: 5 null |
| sem.multi_passage_qa | 24 | 0 | complete: 14 answered, 1 null; missing_part: 7 null, 2 answered |
| ret.evidence_sufficiency | 30 | 0 | odpovědět 23, hledat dál 7 |

The two rejected grounded answers had an inexact quote three times. 51 of 54 answers needed one
attempt. `czech-gen validate` finds no problems.

Cases from the sample:
- **Complete:** "Kdo navrhoval zrušení daňového zvýhodnění malých pivovarů a jaký je u nich
  limit ročního výstavu?" → "Zrušení navrhli Jiří Payne a Jiří Koháček z ODS a limit … je do 200
  tisíc hektolitrů piva", with evidence from both parts.
- **Part removed, answer still present:** for "Co znamená výraz abbás v kanonickém právu a jaké
  jiné názvy se pro tuto hodnost používají?" both quotes are in the kept part: the removed part
  only repeated the information. The earlier gate would have forced a null answer here.
- **Partially answerable:** "Jaké argumenty STAPRO uvedlo … a jakou finanční úsporu by … měla
  VFN získat?" with the savings part removed: the teacher answered only the arguments instead of
  null. This is the silver risk of trusting the teacher; it is flagged by the construction
  diagnostic.
- **Unanswerable:** all five removed-source questions were answered null; two answerable ones
  were too (a word problem needing arithmetic, "Kolik hektolitrů žita zbývá…", and "Kdy skončí
  povinnost nosit roušku venku?").
- **Ambiguous:** not generated (the clarify case is removed from the projection).
- **Follow-up queries:** "Kdy skončí povinnost nosit roušku venku?" → "skončí povinnost nosit
  roušku venku".

As in the first run: span answers are exact and short; short_free answers are mostly full
sentences; evidence is the supporting clause; questions from poor OCR give poor answers; and
combined questions join the bundle's queries, which can be unrelated (aggregation over two
facts, not reasoning that links them).

### Limitations

- **No judge.** Answers, their support and answerability are the teacher's (silver); the
  construction is only a diagnostic.
- **Negatives.** Hard negatives come from BM25. Same-entity negatives (below) are a lexical
  heuristic: the name is the last capitalized word of the question that does not start it, and
  a passage mentions it when a capitalized word starts with its stem (the word without its last
  two letters, or with a mobile e dropped: Čapek → Čapk-). Namesakes and other entities with
  the same stem count as the same entity.
  They are also rare in small runs. In the smoke run rag-sufficiency-35d (index of 4000
  documents), about 14 grounded instances asked for one and only 2 got one, none of them with
  another date. Most names occur in no other indexed passage; a larger `retrieval_docs`
  raises the yield.
- **Multi-passage reasoning.** Only aggregation, and the parts come from one document. Bridge
  and comparison questions over linked documents are not generated.
- **Evidence sufficiency:**
  - Partial cases and conversations come only from the teacher route; the projection route
    still has neither.
  - The projection's follow-up query is the question's own words, not a query aimed at the
    missing information; the teacher's follow-up query is not checked by retrieval.
  - `doptat se` comes only from the teacher route; the ambiguity is the bundle's
    underspecified forms, not word senses.

## Selection over retrieved candidates (`selection.py`)

Run config: `configs/generation/rag_selection.yaml`.

### `comp.retrieve_summarize`

- **Input.** `retrieve_summarize_from_relevance` takes the query and candidates of an accepted
  ret.relevance_classify record with graded labels (criteria none).
- **Selection.** The selection is the candidates graded relevantní. When there are none, the
  target is the fixed empty answer „Žádná z pasáží se dotazu netýká.“ and no request is sent.
- **Empty items.** In `empty_share` of the instances (default 0.1) the relevantní and
  částečně relevantní candidates are left out. Such an instance needs at least 3 remaining
  candidates (construction `no_relevant`, otherwise `all`).
- **Summary.** `retrieve_summarize_teacher` shows the teacher only the selected passages, so the
  distractors cannot leak by construction. The parameter `max_sentences` (1–4, default 3)
  limits the length.
- **Checks.** The summary is one paragraph of plain text with at most `max_sentences` sentences.
  An ordinal or Roman numeral with a full stop ("4.", "IV.") does not end a sentence. The
  summary must not name the passages. A number or capitalized word that occurs only in
  non-selected candidates is a rejection (leakage). The stored selection must match the
  graded labels.
- **Not generated yet.** `show_selection=true` (the id line) is not generated; presentation
  supports only false. There is no judge for faithfulness or coverage.
- **Presentation.** The empty answer is stated in every instruction, as a `stated` clause of
  `show_selection`. It never depends on the outcome (#89), because text.plain has no empty
  clause.

### `ret.crosslingual_relevance` (route `translated_query`)

- **Why a separate route.** The catalogue's default route uses WMT parallel documents, which
  are benchmark-only. The training route is a ret.query_generate bundle.
- **Input.** The query is the bundle's English variant, which is the bundle teacher's
  translation of a Czech question.
- **Candidates.** The bundle passage is the own passage. The rest are BM25 negatives retrieved
  with the Czech question, none containing its evidence quote, in a seeded order.
- **Grades.** `crosslingual_grades` is ret.relevance_classify's per-candidate grading, given
  for the Czech question. The labels therefore never depend on a translation of the query.
  The own passage graded below relevantní is a note, not a rejection.
- **Limits.** Only `query_language=en` is generated (bundles have no German variant). Czech
  queries over foreign passages and a judge on the English query are left for later.

### Smoke run (2026-12-23)

`/mnt/maia/czech_llm_data/generation/rag-selection-35a`, Gemma 4 31B over OpenRouter, four
sample and teacher rounds.

| Task | Records | Teacher requests |
|---|---|---|
| ret.query_generate | 15 accepted, 1 rejected | 19 |
| ret.relevance_classify | 8 accepted | 35 |
| comp.retrieve_summarize | 6 accepted | 5 |
| ret.crosslingual_relevance | 8 accepted | 22 |

- **Spend.** About $0.022 in total. `czech-gen validate`: no problems.
- **Retrieve-summarize.**
  - Two of the 8 relevance records gave no instance. In one, the best candidate was only
    částečně relevantní: it is not a selection, and outside the empty share such a record is
    skipped. In the other, the empty draw would have left 2 candidates.
  - One instance is `no_relevant`, with the fixed answer.
  - The others have one selected passage each. Their summaries restate it within the limit;
    one repeats an OCR passage's wording ("Rok má 4 hlavních počasí").
- **Cross-lingual.** All 8 own passages were graded relevantní and all BM25 negatives
  nerelevantní. The BM25 negatives are easy; same-entity negatives (as in
  ret.grounded_answer) would make them harder.

## Query-focused output over a passage

Both tasks take a query bundle's passage as the input text and one of its queries as the focus.
The query's evidence offsets make the focus check mechanical.

### `sum.focused`

**Instance (`focus_from_bundle`).**
- The text is the bundle passage.
- The focus is a bundle question (`focus_kind: query`) or its keyword form (`aspect`).
- Exact counts have their own run config, `configs/generation/rag_focused_exact.yaml`, so every
  weighted choice is homogeneous (`n_points: {choice: {2: 2, 3: 2, 5: 1}}`) and the config
  fingerprinting is unchanged. An exact count of 2 or more takes the bundle's `broad` form of a
  query (`focus_kind: aspect`, required) and no foreign focus (`foreign_share: 0`, required);
  other settings are refused. The teacher is told to list fewer points if the text has fewer;
  such an instance is skipped without a retry, so an exact count never pushes the teacher to
  invent, split or repeat a point. The own/foreign and empty controls stay in the up_to_5 route
  (`rag_focused.yaml`).
- In `foreign_share` of the instances (0.15), the focus comes from another bundle of another
  document (construction `foreign`). That bundle's passage is the focus's generation context
  (`focus@context`). It is drawn by seeded random sampling from an index of the accepted
  bundles, built once per record set (no scan of the run per instance).
- The focus is part of the instruction: the catalogue seeds contain `{focus}`, and it is a core
  placeholder.

**Target (`focused_teacher`).** Points, each one Czech sentence, with one or more exact
supporting quotes. The target keeps the quotes' offsets in the text (`support`, per point a list
of [start, end]) for inspection and reuse; the student output is the points. The checks are:
- the number of points (exact, or at most 5);
- one sentence each, at most 40 words (abbreviations such as "Jul." do not end a sentence);
- all points different;
- every quote located in the text.

Whether the text says anything about the focus is the teacher's call for every focus: the
query's recorded evidence is one span, not an exhaustive record of the relevant information (a
paraphrased point may rest on another valid quote), and a bundle query may not be supported as
intended. Diagnostics: no points for the passage's own query, no quote overlapping its recorded
evidence, points for a foreign focus, points not in text order (the target is unordered). An
empty list is presented as „Žádné“.

### `ret.query_title` (generate_title)

**Instance (`title_from_bundle`).** A bundle question and its passage.

**Target (`query_title_teacher`).** A title of the part of the text that answers the query. The
checks are:
- at most `max_words` words, one line;
- not a question; no final period, except after an abbreviation or ordinal ("Karel IV.",
  "č. 5.");
- not the query itself.

Diagnostics only: no word sharing a stem with the query's evidence (a synonym or higher-level
description is valid), words not in the pool lexicon (rare names, historical terms, acronyms),
a lexical cue of a reference to the text ("Text státní hymny" is a legitimate title).
Relevance and faithfulness are checked by sample review.

`extract_heading` needs documents with section headings and is not generated.

### Smoke run (2026-12-22, after the review of #48)

- **Configuration:** `configs/generation/rag_focused.yaml`: bundles of 3 questions on passages
  of 120–300 words with paragraphs, half historical.
- **Teacher:** Gemma 4 31B IT through OpenRouter (temperature 0, seed 0, thinking off).
- **Storage:** `data/generation/rag-focused-35b` (the first run, with the stricter gates, is
  `rag-focused-35`).
- **Cost:** under $0.1.

| task | accepted | rejected | composition |
|---|---|---|---|
| ret.query_generate (bundles) | 32 | 4 | |
| sum.focused | 24 | 0 | 22 own focus, 2 foreign (both empty); points: 17 × 1, 2 × 2, 1 × 3, 1 × 4, 1 × 5 |
| ret.query_title | 12 | 1 | max_words 6/8/10 |

- **Rejections:** bundles whose evidence quotes were not exact (OCR passages); one title over
  its word limit three times.
- All focused summaries needed one attempt; there were no focus diagnostics (every own focus
  had points overlapping the recorded evidence). One title shared no stem with the evidence
  ("Druhá fáze běžeckého závodu" for "Kdy přestane běžec vnímat všechno kolem sebe…"), a
  legitimate higher-level title that the earlier gate rejected.
- `czech-gen validate` finds no problems.
- **Samples.**
  - Points paraphrase the relevant sentence faithfully ("Návrh rozpočtu předpokládá po
    devalvaci pesety inflaci 5,2 procenta.").
  - Titles name the relevant part, not the passage's topic ("Rok dopadu meteoritu Allende",
    "Autoři textů knihy Trafology").

### Smoke run with exact counts (2026-12-22)

`configs/generation/rag_focused_exact.yaml`, Gemma 4 31B through OpenRouter, 24 bundles on
150–300-word passages, `data/generation/rag-focused-exact-35`, $0.05.

| n_points | accepted | skipped (fewer relevant points) | rejected |
|---|---|---|---|
| 2 | 7 | 3 | 0 |
| 3 | 4 | 1 | 0 |
| 5 | 0 | 4 | 1 (a point of two sentences, three times) |

The teacher declined to pad: it listed 1–4 points where the passage had no more ("the text
gives 4 relevant points, fewer than n_points=5"), and those instances were skipped. Five points
are rarely available in a 150–300-word passage about one broad focus: production should weight
2 and 3, or use longer passages for 5. The accepted points are distinct and supported ("Io byla
dcerou argolského Inacha." with its quote); one pair of points was close in content (both on
Io's parentage, from two different quotes). `czech-gen validate` finds no problems.

### Limitations

- **Narrow focuses.** A bundle query is narrow, so most focused summaries have one point. Broader
  aspects (a topic spanning several paragraphs) need another focus source.
- **No judge.** Whether each point follows from its quotes, and whether a title is relevant and
  faithful, is the teacher's call (sample review).
- **Single passages.** `multi_document` summaries are not generated.
