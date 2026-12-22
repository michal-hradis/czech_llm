"""Query understanding, structured search and retrieval evidence (#35).

* queries.py   query bundles (ret.query_generate with variants), ret.query_rewrite,
               ret.query_decompose, ret.query_clarify (projections of the bundle),
               ret.query_expansion and ret.query_classify (teacher annotations)
* search.py    search bundles (constraint specs from document metadata, the teacher's request
               for them) and ret.search_request: the request in a supplied API schema

See docs/generation_rag.md.
"""

from __future__ import annotations

from . import queries, search

MODULES = (queries, search)

SAMPLERS = {k: v for m in MODULES for k, v in m.SAMPLERS.items()}
GENERATORS = {k: v for m in MODULES for k, v in m.GENERATORS.items()}
