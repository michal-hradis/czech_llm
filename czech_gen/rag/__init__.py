"""Query understanding, structured search and retrieval evidence (#35).

* queries.py   query bundles (ret.query_generate with variants), ret.query_rewrite,
               ret.query_decompose, ret.query_clarify (projections of the bundle),
               ret.query_expansion and ret.query_classify (teacher annotations)

See docs/generation_rag.md.
"""

from __future__ import annotations

from . import queries

MODULES = (queries,)

SAMPLERS = {k: v for m in MODULES for k, v in m.SAMPLERS.items()}
GENERATORS = {k: v for m in MODULES for k, v in m.GENERATORS.items()}
