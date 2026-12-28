"""Query understanding, structured search and retrieval evidence (#35).

* queries.py   query bundles (ret.query_generate with variants), ret.query_rewrite,
               ret.query_decompose, ret.query_clarify (projections of the bundle),
               ret.query_expansion and ret.query_classify (teacher annotations)
* search.py    search bundles (constraint specs from document metadata, the teacher's request
               for them) and ret.search_request: the request in a supplied API schema
* search_ext.py ret.search_request extended: author / title / place filters, OR and NOT,
               several requests (two periods), unsupported constraints, JSON Schema and
               OpenAPI schemas (template requests over the search bundles)
* facets.py    ret.query_decompose need_facets: the facts an answer must contain (teacher)
* evidence.py  tasks over retrieved passages: ret.grounded_answer, sem.multi_passage_qa (a
               bundle's combined question over its passage cut by evidence) and
               ret.evidence_sufficiency (answer / search more / ask the user)
* expansion.py corpus-informed ret.query_expansion: expressions attested in corpus passages
               retrieved for the query (reference sources; the student input is the query)
* focused.py   sum.focused and ret.query_title (generate_title): query-focused points and
               titles over the bundle passage, checked against the query's evidence
* selection.py comp.retrieve_summarize (a summary of the candidates graded relevant only) and
               ret.crosslingual_relevance (English bundle queries over Czech candidates)
* criteria.py  ret.relevance_classify with a user-defined criterion (the need of a bundle question
               over its broad request) and ret.rerank by that criterion
* complementary.py ret.evidence_select: the role of each passage for a stated answer (nezbytná /
               zastupitelná / nepodstatná), from verified multi-hop pairs
* topics.py    document-free query bundles (ret.query_generate route document_free): topic /
               discovery, known-document and mixed-intent requests, without evidence

See docs/generation_rag.md.
"""

from __future__ import annotations

from . import complementary, criteria, evidence, expansion, facets, focused, multihop, queries, search, search_ext, selection, topics

MODULES = (queries, search, search_ext, evidence, multihop, focused, expansion, facets, selection, topics, criteria, complementary)

SAMPLERS = {k: v for m in MODULES for k, v in m.SAMPLERS.items()}
GENERATORS = {k: v for m in MODULES for k, v in m.GENERATORS.items()}
