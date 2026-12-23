"""ret.query_decompose with mode need_facets (#35): the facets of an information need, short Czech
noun phrases naming the facts an answer must contain, ordered so that what is needed first comes
first ("Kdo byl prvním starostou Zlína a jak se změnil počet obyvatel?" -> "první starosta Zlína
po vzniku Československa", "počet obyvatel Zlína v roce 1918", "počet obyvatel Zlína v roce
1938").

The query is a bundle's combined question (two or more needs), one of its queries or its verbose
form (one need, a control: the facets of a simple question are its one fact), drawn per record.
The teacher sees the query only, never the passage, and writes the facets (silver). The bundle's
queries are a reference decomposition of the combined question: their number is a diagnostic,
not a gate (one question can need two facts, two can share one).
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..answers import parse_json
from ..interfaces import Reject, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import one_line, unknown_words
from .queries import QueryFromBundle

FACETS_PROMPT = """A user asked a search engine over Czech documents the query below. List the facets of
the information need: the facts that an answer must contain to answer the query completely.

Rules:
- Each facet is a short Czech noun phrase (2 to 10 words) naming one fact, not a question and not
  a sentence: "rok založení pivovaru v Plzni", not "Kdy byl založen pivovar?".
- Make each facet understandable on its own: repeat the names, places and dates of the query
  instead of pronouns or "ten", "tam", "tehdy".
- Name the facts the query asks for, not their answers, and add nothing the query does not ask
  (no background, no related topics).
- One fact per facet; a comparison or a change over time needs each compared value as its own
  facet ("počet obyvatel Zlína v roce 1918", "počet obyvatel Zlína v roce 1938").
- Order the facets so that a fact needed to find another comes first; otherwise keep the order
  of the query.
- A simple query asking for one fact has exactly one facet.

QUERY: {query}

JSON: {"facets": ["..."]}"""

QUESTION_WORDS = re.compile(r"^(?:kdo|co|kdy|kde|jak|proč|kolik|který|která|které|jaký|jaká|jaké|čí|kam|odkud)\b",
                            re.I)
FILLER_REF = re.compile(r"\b(?:on|ona|ono|oni|ony|jeho|její|jejich|tam|tehdy|ten|ta|to|tento|tato|toto|tomto|této|"
                        r"tohoto|tyto|těchto)\b", re.I)
MAX_FACETS = 6


class FacetsFromBundle(QueryFromBundle):
    """ret.query_decompose (need_facets): a bundle's combined question (weight 3), one of its
    queries (2) or its verbose form (1); simple queries are controls with one facet."""
    name = "facets_from_bundle"
    version = "1"
    with_context = False

    def variants(self, spec):
        return spec.get("variants") or {"combined": 3, "query": 2, "verbose": 1}

    def fixed(self, ctx, task, spec, rec, doc, variant) -> dict:
        return {"mode": "need_facets"}


class FacetsTeacher(TeacherGenerator):
    """The facets of the query's information need (silver): 1-6 short noun phrases, ordered by
    need. Questions, sentences and over-long phrases are rejected (retry); diagnostics compare
    the count with the bundle's reference decomposition."""
    name = "facets_teacher"
    version = "1"
    prompt_version = "facets-1"
    max_output_tokens = 400
    SUPPORTED = {"mode": ("need_facets",)}
    checks = (f"1 to {MAX_FACETS} distinct facets, each a single line of 2-10 words",
              "a facet is not a question (no '?', no leading question word) and not a sentence (no final '.')")
    diagnostics = ("a combined question with fewer facets than the bundle's queries, or a simple query with more "
                   "than one facet; a facet with a pronoun or a vague reference (on, tam, tehdy, ten); words not in "
                   "the pool lexicon",)
    limitations = ("the facets are the teacher's (silver; no judge); facet granularity is not unique",
                   "the queries come from passages (bundles): document-free needs are not covered")

    def prompt_template(self):
        return FACETS_PROMPT

    def request(self, inst):
        prompt = fill(FACETS_PROMPT, query=inst["input"]["query"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        xs = d.get("facets")
        if not isinstance(xs, list) or not xs:
            raise Reject('"facets" must be a non-empty list')
        if len(xs) > MAX_FACETS:
            raise Reject(f"{len(xs)} facets, at most {MAX_FACETS}")
        out, problems = [], []
        for x in xs:
            f = one_line(x, "facet").rstrip(" ;,")
            n = len(words(f))
            if not 2 <= n <= 10:
                problems.append(f"facet {f!r} has {n} words (2-10)")
            if "?" in f or QUESTION_WORDS.match(f):
                problems.append(f"facet {f!r} is a question, not a noun phrase")
            if f.endswith("."):
                problems.append(f"facet {f!r} is a sentence")
            if f.casefold() in {o.casefold() for o in out}:
                problems.append(f"facet {f!r} is repeated")
            out.append(f)
        if problems:
            raise Reject("; ".join(problems))
        self._diagnose(inst, out)
        return {"items": out, "ordered": True}

    def _diagnose(self, inst, facets):
        st = inst.get("strata") or {}
        up = (getattr(self, "records", None) or {}).get(st.get("from_record")) or {}
        n_ref = len((up.get("target") or {}).get("items") or [])
        if st.get("input_variant") == "combined" and n_ref and len(facets) < n_ref:
            self.note(f"diagnostic: {len(facets)} facets for a combined question of {n_ref} queries")
        if st.get("input_variant") != "combined" and len(facets) > 1:
            self.note(f"diagnostic: {len(facets)} facets for a simple query")
        for f in facets:
            if FILLER_REF.search(f):
                self.note(f"diagnostic: facet {f!r} may have a vague reference")
            unknown = unknown_words(self.pool, f)
            if unknown:
                self.note(f"diagnostic: {', '.join(unknown)} not in the pool lexicon")


SAMPLERS = {s.name: s for s in (FacetsFromBundle(),)}
GENERATORS = {g.name: g for g in (FacetsTeacher,)}
