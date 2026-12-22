"""Corpus-informed query expansion (#35, the review of #41): ret.query_expansion whose expressions
are attested in passages of the collection.

The query-only route (`expansion_teacher` in queries.py) asks the teacher for expressions from its
own knowledge, which is weak for historical vocabulary. This route gives the teacher the query
together with several passages of the pool retrieved for it (the BM25 index of #23, the same as
the hard negatives of ret.grounded_answer) and drawn across period groups where the pool has
them, and asks for search expressions that occur in those passages: older names and spellings,
variant and inflected forms, synonyms and closely related terms actually used in the texts.

* `expansion_corpus_from_bundle` (sampler): the query or its keyword form from a bundle, as
  ExpansionFromBundle; `n_passages` (default 5) passages retrieved for it, interleaved by period
  group (historical / contemporary) in BM25 order, one per document. The passages are
  `reference` sources of the instance (`expansion@reference.<i>`): recorded provenance, never a
  student input. The student input is the query only.
* `expansion_corpus_teacher` (generator): the teacher lists at most max_items expressions, each
  with the number of the passage it is copied from. An expression is kept only if it occurs in
  one of the passages as whole words (the attestation, recorded per item in `support`), is not
  already in the query, has at most 4 words and is in Latin script; others are left out with a
  note. An empty list is valid: no fixed number is forced. Validation recomputes the attestation
  from the pool.
"""

from __future__ import annotations

from czech_bench.cases import period_group
from czech_bench.silver import terms

from ..answers import parse_json
from ..interfaces import Reject, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, _prepare_index, fill
from .common import context_source, one_line
from .queries import EXPANSION_EN, ExpansionFromBundle, clean_expressions, in_query

REF_FIELD = "expansion@reference"


def interleave_by_period(hits: list[dict], k: int) -> list[dict]:
    """At most k passages from BM25-ordered `hits`, one per document, taken in turn from each
    period group (historical first) so that both appear when the hits have both."""
    groups: dict[str, list[dict]] = {}
    seen = set()
    for p in hits:
        if p["doc"]["id"] in seen:
            continue
        seen.add(p["doc"]["id"])
        groups.setdefault(period_group(p["doc"].get("period")) or "other", []).append(p)
    order = sorted(groups, key=lambda g: (g != "historical", g))
    out = []
    while len(out) < k and any(groups[g] for g in order):
        for g in order:
            if groups[g] and len(out) < k:
                out.append(groups[g].pop(0))
    return out


class ExpansionCorpusFromBundle(ExpansionFromBundle):
    """ret.query_expansion with corpus passages retrieved for the query as reference sources (the
    teacher's evidence; not a student input)."""
    name = "expansion_corpus_from_bundle"
    version = "1"

    def __init__(self):
        self._index = {}

    def prepare(self, ctx, task, spec):
        self._key = _prepare_index(self._index, ctx, task, spec)

    def make_derived(self, ctx, task, spec, rec, stratum):
        cs = context_source(ctx, rec)
        if cs is None or not (rec.get("target") or {}).get("items"):
            return None
        doc, src = cs
        built = self.build(ctx, task, spec, rec, doc)
        if built is None:
            return None
        fixed, inp, derived, extra = built
        passages, index = self._index[self._key]
        k = int(spec.get("n_passages", 5))
        hits = [passages[i] for i in index.top(terms(inp["query"]), 8 * k, lambda i: True)]
        chosen = interleave_by_period(hits, k)
        if not chosen:
            return None
        refs = [source_ref(p["doc"], p["span"], "reference", f"{REF_FIELD}.{i}") for i, p in enumerate(chosen)]
        params = {k2: v for k2, v in ctx.parameters(task, spec, doc, **fixed).items() if v is not None}
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[src] + refs,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], **extra, "route": "corpus",
                                     "passage_ids": [item_id(p["doc"]["id"], *p["span"]) for p in chosen]})


CORPUS_PROMPT = """A user searches a collection of Czech documents (contemporary and historical, partly
OCR-scanned) with the query below. The numbered passages come from that collection; some are
relevant to the query, some are not. Collect from these passages at most {max_items} expressions
that would help the user find more relevant documents: {kind}.

Rules:
- Copy every expression exactly as it is written in one of the passages (with its old spelling,
  inflection or variant form) and give the number of that passage. Do not add expressions that
  are not in the passages, and do not copy obvious OCR errors.
- Each expression stands for a key term or name of the query: the same thing, its older or
  variant name or spelling, another of its forms, or a closely related term. Not a word that
  merely occurs in a passage about something else.
- At most 4 words each, all different, none already in the query.
- If the passages contain no such expression, return an empty list.

QUERY: {query}

PASSAGES:
{passages}

JSON: {"expressions": [{"expression": "...", "passage": 1}]}"""


class ExpansionCorpusTeacher(TeacherGenerator):
    name = "expansion_corpus_teacher"
    version = "1"
    prompt_version = "expansion-corpus-1"
    max_output_tokens = 600
    SUPPORTED = {"expansion_type": ("synonyms", "related_entities", "historical_vocabulary", "mixed")}
    checks = ("a list of at most max_items items {expression, passage}",
              "kept only if attested: the expression occurs as whole words in one of the passages "
              "(recorded in support, recomputed by validation); others left out with a note",
              "not already in the query, at most 4 words, Latin script, all different (else left out)",
              "an empty list is valid; no fixed number")
    diagnostics = ("an expression attested in another passage than the one named; words not in the pool lexicon",)
    limitations = ("attestation proves the form occurs in the collection, not that it means the same as the query "
                   "term (the relation is the teacher's; no judge)",
                   "the passages are BM25 hits for the query: historical texts that share no term with the query "
                   "are found only through the terms they share")

    def prompt_template(self):
        return CORPUS_PROMPT + repr(EXPANSION_EN)

    def passages(self, inst) -> list[tuple[str, str]]:
        """(item id, text) of the reference passages, in the instance's order."""
        out = []
        for s in inst["sources"]:
            if s["role"] == "reference" and s["field"].startswith(REF_FIELD):
                text = self.pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
                out.append((item_id(s["doc_id"], s["start"], s["end"]), text))
        return out

    def request(self, inst):
        p = inst["parameters"]
        shown = "\n\n".join(f"[{i + 1}] {t}" for i, (_, t) in enumerate(self.passages(inst)))
        prompt = fill(CORPUS_PROMPT, max_items=p.get("max_items", 8), kind=EXPANSION_EN[p["expansion_type"]],
                      query=inst["input"]["query"], passages=shown)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        xs = d.get("expressions")
        if not isinstance(xs, list):
            raise Reject('"expressions" must be a list of {"expression": "...", "passage": number}')
        mx = int(inst["parameters"].get("max_items", 8))
        if len(xs) > mx:
            raise Reject(f"{len(xs)} expressions, at most {mx} allowed")
        ps = self.passages(inst)
        named, raw = [], []
        for x in xs:
            e = x.get("expression") if isinstance(x, dict) else x
            try:
                e = one_line(e, "expression")
            except Reject as err:
                self.note(f"diagnostic: left out: {err}")
                continue
            raw.append(e)
            named.append(x.get("passage") if isinstance(x, dict) else None)
        kept = clean_expressions(raw, inst["input"]["query"], self.note, self.pool)
        items, support = [], []
        for e in kept:
            want = named[raw.index(e)]
            hit = [i for i, (_, t) in enumerate(ps) if in_query(e, t)]
            if not hit:
                self.note(f"diagnostic: left out: {e!r} is not in the passages")
                continue
            try:
                k = int(want) - 1
            except (TypeError, ValueError):
                k = -1
            if k not in hit:
                self.note(f"diagnostic: {e!r} is in passage {hit[0] + 1}, not {want}")
                k = hit[0]
            items.append(e)
            support.append(ps[k][0])
        return {"items": items, "ordered": False, "support": support}

    def validate(self, rec, target):
        ps = dict(self.passages(rec))
        p = []
        if len(target.get("support") or []) != len(target["items"]):
            return ["every expression needs its supporting passage"]
        for e, sid in zip(target["items"], target["support"]):
            if sid not in ps or not in_query(e, ps[sid]):
                p.append(f"{e!r} is not attested in its supporting passage")
        return p


SAMPLERS = {s.name: s for s in (ExpansionCorpusFromBundle(),)}
GENERATORS = {g.name: g for g in (ExpansionCorpusTeacher,)}
