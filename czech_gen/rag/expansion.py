"""Corpus-informed query expansion (#35, the review of #41): ret.query_expansion whose expressions
are attested in passages of the collection.

The query-only route (`expansion_teacher` in queries.py) asks the teacher for expressions from its
own knowledge, which is weak for historical vocabulary. This route gives the teacher the query
together with several passages of the pool retrieved for it (the BM25 index of #23, the same as
the hard negatives of ret.grounded_answer) and drawn across period groups where the pool has
them, and asks for search expressions that occur in those passages: older names and spellings,
variant and inflected forms, synonyms and closely related terms actually used in the texts.

* `expansion_corpus_from_bundle` (sampler): the query or its keyword form from a bundle, as
  ExpansionFromBundle; the bundle's own passage (a known relevant text, unless `own_passage:
  false`) and `n_passages` (default 5) passages retrieved for the query from other documents,
  interleaved by period group (historical / contemporary) in BM25 order, one per document. The
  passages are `reference` sources of the instance (`expansion@reference.<i>`): recorded
  provenance, never a student input. The student input is the query only.
* `expansion_corpus_teacher` (generator): the teacher lists at most max_items expressions, each
  with the number of the passage it is copied from. An expression is kept only if it is
  **attested**: `anchor.find` locates it in one of the passages exactly, case-sensitive, at word
  boundaries and with its punctuation, allowing only whitespace runs (a line break for a space)
  and OCR line-break hyphenation to differ. The attested source text and its offsets in the
  passage are recorded per item in `support`, and validation repeats the same test. Expressions
  that are not attested, already in the query, longer than 4 words, not in Latin script or
  repeated are left out with a note.
* Empty answers: if the teacher proposed expressions and none survived, the instance is skipped
  (a failed generation, not a negative example). An explicitly empty answer is kept only for
  the instances the sampler marked (`empty_keep_share`, default 0.25), so no-result examples
  stay a small share; the others are skipped.
"""

from __future__ import annotations

import re

from czech_bench.cases import period_group
from czech_bench.silver import terms
from czech_bench.text import words

from .. import lexres
from ..anchor import find
from ..answers import parse_json
from ..interfaces import LocalGenerator, Reject, Sampler, Skip, TeacherGenerator, configured_values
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
    version = "2"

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
        own = [{"doc": doc, "span": (src["start"], src["end"])}] if spec.get("own_passage", True) else []
        hits = [passages[i] for i in index.top(terms(inp["query"]), 8 * k, lambda i: passages[i]["doc"]["id"] != doc["id"])]
        chosen = own + interleave_by_period(hits, k)
        if not chosen:
            return None
        refs = [source_ref(p["doc"], p["span"], "reference", f"{REF_FIELD}.{i}") for i, p in enumerate(chosen)]
        params = {k2: v for k2, v in ctx.parameters(task, spec, doc, **fixed).items() if v is not None}
        keep_empty = ctx.u(task["id"], "keep_empty", rec["record_id"]) < spec.get("empty_keep_share", 0.25)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[src] + refs,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], **extra, "route": "corpus",
                                     "passage_ids": [item_id(p["doc"]["id"], *p["span"]) for p in chosen],
                                     "own_passage": bool(own), "keep_empty": keep_empty})


CORPUS_PROMPT = """A user searches a collection of Czech documents (contemporary and historical, partly
OCR-scanned) with the query below. The numbered passages come from that collection; some are
relevant to the query, some are not. Collect from these passages at most {max_items} expressions
that would help the user find more relevant documents: {kind}.

Rules:
- Copy every expression exactly as it is written in one of the passages (with its old spelling or
  variant form) and give the number of that passage. Do not add expressions that are not in the
  passages, and do not copy obvious OCR errors.
- For every expression give "term": the word or phrase of the query it stands for, copied from
  the query, and "relation", one of:
  "synonymum" (another word or name for exactly the same thing in this meaning),
  "starší výraz" (an older or historical word or name for the same thing),
  "starší pravopis" (the same word in an older spelling),
  "související" (a closely related entity or term a relevant document would mention).
- Not another grammatical form of the query word (no other case or number: those are found
  separately), not a broader or narrower topic, and not a word that merely occurs in a passage
  about something else. The meaning in the passage must be the meaning of the query term.
- At most 4 words each, all different, none already in the query.
- If the passages contain no such expression, return an empty list. This is a common and correct
  answer.

QUERY: {query}

PASSAGES:
{passages}

JSON: {"expressions": [{"expression": "...", "passage": 1, "term": "...", "relation": "synonymum"}]}"""
RELATIONS = ("synonymum", "starší výraz", "starší pravopis", "související")
# expansion_type -> the relations that serve it
RELATIONS_FOR = {"synonyms": ("synonymum",), "historical_vocabulary": ("starší výraz", "starší pravopis"),
                 "related_entities": ("související",), "mixed": RELATIONS}
HISTORICAL_RELATIONS = ("starší výraz", "starší pravopis")


def _fold(w: str) -> str:
    from czech_bench.text import strip_diacritics
    return strip_diacritics(w.casefold())


def same_word(a: str, b: str) -> bool:
    """`a` and `b` are forms of one word (or a word and its derivative: Visconti / Viscontiův):
    the same MorfFlex lemma when the lexicon knows both, else lengths within three letters and a
    shared prefix of all but the last two letters of the shorter word (at least three), diacritics
    ignored (kino / kina, Visconti / Viscontiův; not kino / kinematograf)."""
    from ..det import inflect as infl
    if infl.available():
        la = {lexres_raw(x) for x, _ in infl.lex().analyze(a)}
        lb = {lexres_raw(x) for x, _ in infl.lex().analyze(b)}
        if la and lb:
            return bool(la & lb)
    fa, fb = _fold(a), _fold(b)
    short, long_ = (fa, fb) if len(fa) <= len(fb) else (fb, fa)
    return len(long_) - len(short) <= 3 and long_.startswith(short[:max(3, len(short) - 2)])


def lexres_raw(lemma: str) -> str:
    from ..det import inflect as infl
    return infl.lex().raw(lemma)


def form_of_term(expr: str, term: str) -> bool:
    """Every content word of the expression is a form of a word of the term (another case or
    number of the query words, not an expansion)."""
    ews = [w for w in words(expr) if w.isalpha()]
    tws = [w for w in words(term) if w.isalpha()]
    return bool(ews) and all(any(same_word(e, t) for t in tws) for e in ews)


class ExpansionCorpusTeacher(TeacherGenerator):
    name = "expansion_corpus_teacher"
    version = "3"
    prompt_version = "expansion-corpus-2"
    max_output_tokens = 700
    SUPPORTED = {"expansion_type": ("synonyms", "related_entities", "historical_vocabulary", "mixed")}
    checks = ("a list of at most max_items items {expression, passage, term, relation}",
              "kept only if attested: anchor.find locates it in a passage exactly (case-sensitive, word "
              "boundaries, punctuation kept; only whitespace and OCR line-break hyphenation may differ); the "
              "source text and offsets are recorded in support and validation repeats the test",
              "not already in the query, at most 4 words, Latin script, all different (else left out)",
              "grounding (else left out with a note): the term is a word or phrase of the query; the relation is one "
              "the expansion_type asks for (synonyms: synonymum; historical_vocabulary: starší výraz, starší "
              "pravopis; related_entities: související; mixed: any); not a form of the term (the same MorfFlex "
              "lemma, or a shared stem) unless an older spelling; an older word or spelling is attested in a "
              "historical (pre-1945) passage",
              "proposed expressions of which none survives: skipped; an explicit empty list: kept only for the "
              "instances marked keep_empty (empty_keep_share), else skipped")
    diagnostics = ("an expression attested in another passage than the one named; words not in the pool lexicon",)
    limitations = ("attestation and the checks prove the form occurs in the collection with a declared relation to "
                   "a query term, not that it means the same as the query term (the relation is the teacher's; no "
                   "judge)",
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

    def historical(self, inst) -> set[str]:
        """Item ids of the reference passages from historical documents (period group)."""
        return {item_id(s["doc_id"], s["start"], s["end"]) for s in inst["sources"]
                if s["role"] == "reference" and s["field"].startswith(REF_FIELD)
                and period_group(s.get("period")) == "historical"}

    def request(self, inst):
        p = inst["parameters"]
        shown = "\n\n".join(f"[{i + 1}] {t}" for i, (_, t) in enumerate(self.passages(inst)))
        prompt = fill(CORPUS_PROMPT, max_items=p.get("max_items", 8), kind=EXPANSION_EN[p["expansion_type"]],
                      query=inst["input"]["query"], passages=shown)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def _grounded(self, x: dict, e: str, query: str, etype: str) -> tuple[str, str] | None:
        """(term, relation) of a proposed expression, or None (left out, with a note) when it is
        not grounded in a query term with a relation the expansion type asks for."""
        rel, term = x.get("relation"), x.get("term")
        if rel not in RELATIONS:
            self.note(f"diagnostic: left out: {e!r} has no valid relation ({rel!r})")
            return None
        if rel not in RELATIONS_FOR[etype]:
            self.note(f"diagnostic: left out: {e!r} is {rel!r}, not asked for by {etype}")
            return None
        if not isinstance(term, str) or not term.strip() or not in_query(term, query):
            self.note(f"diagnostic: left out: {e!r}: its term {term!r} is not in the query")
            return None
        if rel != "starší pravopis" and form_of_term(e, term):
            self.note(f"diagnostic: left out: {e!r} is a form of the query term {term!r}")
            return None
        return term.strip(), rel

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        xs = d.get("expressions")
        if not isinstance(xs, list):
            raise Reject('"expressions" must be a list of {"expression": "...", "passage": number, "term": "...", '
                         '"relation": "..."}')
        mx = int(inst["parameters"].get("max_items", 8))
        if len(xs) > mx:
            raise Reject(f"{len(xs)} expressions, at most {mx} allowed")
        query, etype = inst["input"]["query"], inst["parameters"]["expansion_type"]
        ps = self.passages(inst)
        hist = self.historical(inst)
        named, raw, meta = [], [], []
        for x in xs:
            x = x if isinstance(x, dict) else {"expression": x}
            try:
                e = one_line(x.get("expression"), "expression")
            except Reject as err:
                self.note(f"diagnostic: left out: {err}")
                continue
            raw.append(e)
            named.append(x.get("passage"))
            meta.append(x)
        kept = clean_expressions(raw, query, self.note, self.pool)
        items, support = [], []
        for e in kept:
            i = raw.index(e)
            g = self._grounded(meta[i], e, query, etype)
            if g is None:
                continue
            want, (term, rel) = named[i], g
            hit = {i: find(t, e) for i, (_, t) in enumerate(ps)}
            hit = {i: occ for i, occ in hit.items() if occ}
            if rel in HISTORICAL_RELATIONS:
                hit = {i: occ for i, occ in hit.items() if ps[i][0] in hist}
            if not hit:
                where = "in a historical passage" if rel in HISTORICAL_RELATIONS else "in the passages"
                self.note(f"diagnostic: left out: {e!r} is not {where} verbatim")
                continue
            try:
                k = int(want) - 1
            except (TypeError, ValueError):
                k = -1
            if k not in hit:
                k = min(hit)
                self.note(f"diagnostic: {e!r} is in passage {k + 1}, not {want}")
            a, b = hit[k][0]
            items.append(e)
            support.append({"source_id": ps[k][0], "start": a, "end": b, "text": ps[k][1][a:b], "term": term,
                            "relation": rel})
        if xs and not items:
            raise Skip("none of the proposed expressions is attested, grounded and valid (a failed generation, not "
                       "an empty answer)")
        if not xs and not (inst.get("strata") or {}).get("keep_empty"):
            raise Skip("an empty answer, not kept (empty_keep_share)")
        return {"items": items, "ordered": False, "support": support}

    def validate(self, rec, target):
        ps = dict(self.passages(rec))
        p = []
        if len(target.get("support") or []) != len(target["items"]):
            return ["every expression needs its supporting passage"]
        for e, sup in zip(target["items"], target["support"]):
            t = ps.get(sup.get("source_id")) if isinstance(sup, dict) else None
            if t is None or (sup["start"], sup["end"]) not in find(t, e) or t[sup["start"]:sup["end"]] != sup["text"]:
                p.append(f"{e!r} is not attested at its supporting span")
                continue
            rel = sup.get("relation")
            if rel not in RELATIONS_FOR[rec["parameters"]["expansion_type"]] or \
                    not in_query(sup.get("term") or "", rec["input"]["query"]):
                p.append(f"{e!r}: relation {rel!r} or term {sup.get('term')!r} does not fit the query and type")
            elif rel in HISTORICAL_RELATIONS and sup["source_id"] not in self.historical(rec):
                p.append(f"{e!r}: an older expression not attested in a historical passage")
        return p


SAMPLERS = {s.name: s for s in (ExpansionCorpusFromBundle(),)}
GENERATORS = {g.name: g for g in (ExpansionCorpusTeacher,)}


# ============================================================================ inflected forms (MorfFlex)
#
# ret.query_expansion with expansion_type inflected_forms (route morfflex): the query is a noun
# phrase of a UD treebank sentence in its base form (nominative singular; nominative plural of a
# plurale tantum), the target every other standard form MorfFlex generates for it (singular and
# plural cases; proper names: singular only), in paradigm order (1st-7th case, singular then
# plural), each form once. A search for "nový zákon" then also matches "nového zákona", "novým
# zákonům". The phrase and its MorfFlex lemmas come from czech_gen.det.inflect (UD lemma and
# features, homonymous lemmas only when they give the same forms); a cell MorfFlex cannot
# generate unambiguously drops the whole phrase. Deterministic (tool): no teacher.

def _cell(words: list, number: str, case: str) -> list[str] | None:
    """Every standard form of the phrase in a cell (MorfFlex marks "-" and "1": a search matches
    variants too, so a "1" variant such as the genitive "zákonu" is included, unlike in
    morph.inflect); [] when the head has no form in the number, None when a word has no basic
    form there, homonymous lemmas disagree, or there are more than four combinations."""
    import itertools
    from ..det import inflect as infl
    head = next(w for w in words if w[0] == "N")
    if not any(infl.noun_cands(lem, number) for lem in head[1]):
        return []
    genders = {infl.noun_gender(lem) for lem in head[1]}
    if len(genders) != 1 or None in genders:
        return None
    gender = genders.pop()
    per_word = []
    for kind, ids in words:
        out = None
        for lem in ids:
            c = infl.noun_cands(lem, number, case) if kind == "N" else infl.adj_cands(lem, gender, number, case)
            if not any(t[14] == "-" for _, t in c):
                return None
            forms = sorted({f for f, t in c if t[14] in lexres.STANDARD_VARIANTS}, key=infl.czech_key)
            if out is not None and forms != out:
                return None
            out = forms
        per_word.append(out)
    combos = [" ".join(x) for x in itertools.product(*per_word)]
    return combos if len(combos) <= 4 else None


def inflected_forms(words: list, pos: str) -> list[str] | None:
    """Every standard form of the phrase except its base form, in paradigm order (cases 1-7
    without the vocative, singular then plural; proper names singular only), each once; None
    when a cell is uncertain (_cell)."""
    from ..det import inflect as infl
    base = infl.phrase_base(words)
    if base is None:
        return None
    out = []
    for number in ("S",) if pos == "proper_name" else ("S", "P"):
        for case in "1234567":
            if case == "5":
                continue                # the vocative is not a form a document is searched by
            forms = _cell(words, number, case)
            if forms is None:
                return None
            out += [f for f in forms if f not in out and f != base]
    return out


class ExpansionInflectUd(Sampler):
    """A noun phrase (common noun with 0-2 agreeing adjectives, or a proper name) of a UD
    treebank sentence as the query of ret.query_expansion inflected_forms."""
    name = "expansion_inflect_ud"
    version = "1"
    KINDS = ("noun_phrase", "proper_name")

    def check_spec(self, task, spec):
        from ..sample import SpecError
        bad = [k for k in (spec.get("phrase_kinds") or {}) if k not in self.KINDS]
        vals = configured_values(spec, task, "expansion_type") or []
        if bad or any(v != "inflected_forms" for v in vals):
            raise SpecError(f"{task['id']}: {self.name} generates expansion_type inflected_forms of phrase_kinds "
                            f"{list(self.KINDS)}")

    def make(self, ctx, task, spec, doc, stratum):
        from ..det import inflect as infl, ud
        sents = ud.sentences(doc)
        if not sents or not infl.available():
            return None
        rng = ctx.rng(task["id"], "phrase", doc["id"])
        kinds = spec.get("phrase_kinds") or {"noun_phrase": 2, "proper_name": 1}
        pos = rng.choices(list(kinds), weights=list(kinds.values()))[0]
        mx = int(ctx.parameters(task, spec, doc).get("max_items", 15))
        order = list(range(len(sents)))
        rng.shuffle(order)
        for si in order[:30]:
            span, _ = sents[si]
            toks = infl.sentence_tokens(doc, span)
            if toks is None:
                continue
            cands = infl.candidates(toks, pos)
            rng.shuffle(cands)
            for c in cands:
                base = infl.phrase_base(c["words"])
                if not base or not infl.lo_hi(spec, base):
                    continue
                forms = inflected_forms(c["words"], pos)
                if not forms or not 2 <= len(forms) <= mx:
                    continue
                plan = {"offsets": [[toks[k]["start"], toks[k]["end"]] for k in c["toks"]], "words": c["words"],
                        "base": base, "pos": pos}
                params = {**ctx.parameters(task, spec, doc), "expansion_type": "inflected_forms", "max_items": mx}
                derived = [{"field": "query", "kind": "generated", "method": "deterministic", "generator": self.name,
                            "generator_version": self.version, "from": ["context"],
                            "rule": "the phrase of the context sentence in its base form (MorfFlex)"}]
                return make_instance(task_id=task["id"], parameters=params, input={"query": base},
                                     sources=[source_ref(doc, span, "context", "context")], sampler=self.info(),
                                     seed=ctx.seed, derived=derived,
                                     strata={**stratum, "route": "morfflex", "inflect": plan})
        return None


class ExpansionInflectMorfflex(LocalGenerator):
    """The phrase's other standard forms from MorfFlex; validation re-derives the phrase from the
    treebank sentence and regenerates every form."""
    name = "expansion_inflect_morfflex"
    version = "1"
    method = "tool"
    route = "morfflex"
    SUPPORTED = {"expansion_type": ("inflected_forms",)}

    @property
    def tools(self):
        from ..det import inflect as infl
        return {"lexicon": lexres.provenance("morfflex") if infl._LEX is None else "synthetic test lexicon",
                "annotation": "UD Czech treebanks (manual lemmas and features)"}

    def target(self, inst):
        from ..det import inflect as infl
        if not infl.available():
            raise Reject("MorfFlex is not installed (czech-gen resources fetch morfflex)")
        plan = (inst.get("strata") or {}).get("inflect") or {}
        src = next(s for s in inst["sources"] if s["role"] == "context")
        toks = infl.sentence_tokens(self.pool.get(src["doc_id"]), (src["start"], src["end"]))
        c = infl.rederive(toks, plan, plan.get("pos")) if toks else None
        if c is None or c["words"] != plan.get("words"):
            raise Reject("the phrase differs from the one the treebank and MorfFlex give")
        base = infl.phrase_base(plan["words"])
        if base != plan.get("base") or inst["input"].get("query") != base:
            raise Reject("the query is not the phrase's base form")
        forms = inflected_forms(plan["words"], plan["pos"])
        if not forms:
            raise Reject("MorfFlex gives no unambiguous forms")
        if len(forms) > int(inst["parameters"].get("max_items", 15)):
            raise Reject("more forms than max_items")
        return {"items": forms, "ordered": True}

    def validate(self, rec, target):
        try:
            want = self.target(rec)
        except Reject as e:
            return [str(e)]
        return [] if want == target else ["the forms differ from MorfFlex's"]


SAMPLERS[ExpansionInflectUd.name] = ExpansionInflectUd()
GENERATORS[ExpansionInflectMorfflex.name] = ExpansionInflectMorfflex


# ============================================================================ Wiktionary synonyms
#
# ret.query_expansion with expansion_type synonyms, route wiktionary (#35, review of #152): the
# candidate expressions come from a lexical resource, never from the teacher's own knowledge.
# For the lower-case content words of a bundle query (keyword form or the query), MorfFlex gives
# the lemmas (noun, adjective, verb, adverb); a Czech Wiktionary entry of that lemma and part of
# speech (a train-split resource document of the pool: run config resource_documents: [wiktionary])
# lists synonyms per sense (plain items only: labelled ones, "hovor.", "zast.", are a register or
# meaning shift and are not offered). The teacher sees the query and, per word, the senses with
# their synonyms; it names the sense the word has in the query (or none) and chooses the synonyms
# that keep the meaning of the query. Every chosen item must be listed for the chosen sense, and
# no item may be a form of a query word. Choosing nothing is a valid answer (kept for the share
# `empty_keep_share`, as the corpus route): expansion is never forced.

# nouns and adjectives only: in the wave-2 trial, verbs and adverbs of questions ("mají", "tvoří",
# "znovu", "předtím") were expanded with synonyms useless for search
WIKT_POS = {"N": "podstatné jméno", "A": "přídavné jméno"}
# general nouns whose synonyms do not help find documents (rok -> kalendářní rok, část -> díl)
GENERIC = frozenset("""rok část počet stav místo doba den druh typ způsob věc strana číslo případ oblast
skupina řada konec začátek začátek forma úroveň míra otázka informace údaj období""".split())
LEX_FIELD = "expansion@lexicon"
MAX_TERMS = 3
MAX_SENSES = 6


def _wikt_titles(pool) -> dict:
    """{(title, pos): [documents]} of the Wiktionary resource documents of the pool (train split
    only: the pool reads only its splits), cached on the pool."""
    idx = pool.__dict__.get("_wikt_by_title")
    if idx is None:
        idx = {}
        for d in pool.eligible({"source": ["wiktionary"]}):
            if "wiktionary" in d:
                idx.setdefault((d["wiktionary"]["title"], d["wiktionary"]["pos"]), []).append(d)
        pool.__dict__["_wikt_by_title"] = idx
    return idx


def _synonyms(doc: dict, k: int) -> list[str]:
    """The plain synonyms Wiktionary lists for sense k (not the title, not duplicates; at most 4
    words each)."""
    title = doc["wiktionary"]["title"].casefold()
    out = []
    for x in doc["wiktionary"]["senses"][k].get("synonyms") or []:
        x = " ".join(x.split()).strip(" ,;.")
        if x and x.casefold() != title and x not in out and len(x.split()) <= 4 and re.search(r"[^\W\d_]", x):
            out.append(x)
    return out


def lexicon_terms(pool, query: str) -> list[dict]:
    """The query words with Wiktionary synonyms: [{"term", "lemma", "pos", "senses": [{"doc_id",
    "sense", "definition", "synonyms"}]}] for lower-case words of 3+ letters whose MorfFlex lemma
    (one part of speech among N, A, V, D) has an entry of that part of speech with at least one
    usable sense listing synonyms. Words that MorfFlex reads as several lemmas of different
    parts of speech are left out (the sense is then unclear before the senses are even shown)."""
    from ..det import inflect as infl
    from ..wiktionary import usable
    if not infl.available():
        return []
    titles = _wikt_titles(pool)
    out, seen = [], set()
    ws = words(query)
    for i, w in enumerate(ws):
        if not w.isalpha() or len(w) < 3 or not w.islower() or w in seen:
            continue
        seen.add(w)
        an = {(lexres_raw(lem), tag[0]) for lem, tag in infl.lex().analyze(w) if tag[0] in WIKT_POS}
        if len({p for _, p in an}) != 1:
            continue
        (lemma, pos), *rest = sorted(an)
        if pos == "N" and _in_phrase(ws, i):
            continue                               # "olympijské hry", "třída Halland": a fixed phrase
        if rest or lemma in GENERIC:               # homonymous lemmas of one part of speech: unclear
            continue
        senses = []
        for d in titles.get((lemma, WIKT_POS[pos]), []):
            for k, s in enumerate(d["wiktionary"]["senses"]):
                syn = _synonyms(d, k)
                if syn and usable(s):
                    a, b = s["definition"]
                    senses.append({"doc_id": d["id"], "sense": k, "span": [a, b], "definition": d["text"][a:b],
                                   "synonyms": syn})
        if senses and len(senses) <= MAX_SENSES:
            out.append({"term": w, "lemma": lemma, "pos": WIKT_POS[pos], "senses": senses})
        if len(out) >= MAX_TERMS:
            break
    return out


def _in_phrase(ws: list[str], i: int) -> bool:
    """The noun ws[i] heads a multiword name or term: an adjective right before it ("biskupské
    konference") or a capitalized word right after it ("třída Halland"). Its own synonyms then
    drift from the phrase's meaning (wave-2 trial: hry -> soutěž, třída -> varianta)."""
    from ..det import inflect as infl
    if i + 1 < len(ws) and ws[i + 1][:1].isupper():
        return True
    if i > 0 and ws[i - 1].isalpha():
        return any(t[0] == "A" for _, t in infl.lex().analyze(ws[i - 1]))
    return False


class ExpansionWiktionaryFromBundle(ExpansionFromBundle):
    """ret.query_expansion (synonyms, route wiktionary): a bundle query or its keyword form whose
    words have Wiktionary synonyms (lexicon_terms); the entries' sense definitions are reference
    sources (`expansion@lexicon.<i>`), never student input."""
    name = "expansion_wiktionary_from_bundle"
    version = "3"

    def check_spec(self, task, spec):
        from ..sample import SpecError
        bad = [v for v in (configured_values(spec, task, "expansion_type") or []) if v != "synonyms"]
        if bad:
            raise SpecError(f"{task['id']}: route wiktionary generates expansion_type synonyms only (got {bad})")

    def make_derived(self, ctx, task, spec, rec, stratum):
        cs = context_source(ctx, rec)
        if cs is None or not (rec.get("target") or {}).get("items"):
            return None
        doc, src = cs
        built = self.build(ctx, task, spec, rec, doc)
        if built is None:
            return None
        fixed, inp, derived, extra = built
        terms_ = lexicon_terms(ctx.pool, inp["query"])
        if not terms_:
            return None
        refs, i = [], 0
        for t in terms_:
            for s in t["senses"]:
                d = ctx.pool.get(s["doc_id"])
                refs.append(source_ref(d, tuple(s["span"]), "reference", f"{LEX_FIELD}.{i}"))
                s["ref"] = i
                i += 1
        params = {k: v for k, v in ctx.parameters(task, spec, doc, expansion_type="synonyms", **fixed).items()
                  if v is not None}
        keep_empty = ctx.u(task["id"], "keep_empty", rec["record_id"]) < spec.get("empty_keep_share", 0.2)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[src] + refs,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], **extra, "route": "wiktionary",
                                     "lexicon": terms_, "keep_empty": keep_empty})


WIKT_PROMPT = """A user searches a collection of Czech documents with the query below. The search can add
synonyms of the query's words, so that documents using other words for the same thing are found
too. For some words of the query, the Czech Wiktionary lists senses and the synonyms of each sense.

For every listed word:
- "sense": the number of the sense the word has in this query, or null if none of the listed senses
  fits or the query does not make the sense clear.
- "synonyms": the listed synonyms of that sense that mean the same thing in this query, so that a
  document using one of them instead would still answer the user's need. Leave out synonyms that
  are broader or narrower in meaning, expressive, slang, archaic or rare, or that would change what
  the query asks for. If the word is part of a fixed multiword name or term (e.g. "olympijské
  hry", "biskupská konference", "třída Halland"), choose only synonyms that keep that term's
  meaning, usually none. An empty list is fine; never add a word that is not listed for the sense.

QUERY: {query}

WORDS:
{words}

JSON: {"words": [{"word": 1, "sense": 1, "synonyms": ["..."]}]}"""


class ExpansionWiktionaryTeacher(TeacherGenerator):
    """The teacher chooses among the Wiktionary synonyms (see the section comment)."""
    name = "expansion_wiktionary_teacher"
    version = "3"
    prompt_version = "expansion-wiktionary-2"
    route = "wiktionary"
    max_output_tokens = 500
    SUPPORTED = {"expansion_type": ("synonyms",)}
    checks = ("every listed word answered once with a listed sense number or null (else rejected, retried)",
              "every chosen synonym is listed by Wiktionary for the chosen sense (else rejected, retried)",
              "a synonym that is a form of a query word or already in the query is left out with a note",
              "at most max_items items (the rest left out with a note)",
              "nothing chosen: an empty answer, kept only for the instances marked keep_empty "
              "(empty_keep_share), else skipped")
    diagnostics = ("words answered with sense null",)
    limitations = ("the sense choice and the synonym choice are the teacher's (one prompt, no judge)",
                   "only words with a Wiktionary entry that lists synonyms; names, multiword terms and historical "
                   "vocabulary are not expanded on this route",
                   "items are lemmas (dictionary forms), not the query's inflected forms")

    def prompt_template(self):
        return WIKT_PROMPT

    @staticmethod
    def _words_block(terms_: list[dict]) -> str:
        lines = []
        for i, t in enumerate(terms_, 1):
            lines.append(f'{i}. "{t["term"]}" ({t["lemma"]}, {t["pos"]})')
            for j, s in enumerate(t["senses"], 1):
                lines.append(f"   sense {j}: {s['definition']} | synonyms: {', '.join(s['synonyms'])}")
        return "\n".join(lines)

    def request(self, inst):
        prompt = fill(WIKT_PROMPT, query=inst["input"]["query"], words=self._words_block(inst["strata"]["lexicon"]))
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        terms_ = inst["strata"]["lexicon"]
        ws = d.get("words")
        if not isinstance(ws, list):
            raise Reject('"words" must be a list of {"word": number, "sense": number or null, "synonyms": [...]}')
        by = {}
        names = [t["term"] for t in terms_]
        for x in ws:
            if isinstance(x, dict) and isinstance(x.get("word"), str) and x["word"].strip() in names:
                x = {**x, "word": names.index(x["word"].strip()) + 1}      # the word itself instead of its number
            if not isinstance(x, dict) or not isinstance(x.get("word"), int) or not 1 <= x["word"] <= len(terms_):
                raise Reject(f'every entry needs "word", a number from 1 to {len(terms_)}')
            if x["word"] in by:
                raise Reject(f"word {x['word']} is answered twice")
            by[x["word"]] = x
        if set(by) != set(range(1, len(terms_) + 1)):
            raise Reject(f"answer every listed word (1 to {len(terms_)}) once")
        query, mx = inst["input"]["query"], int(inst["parameters"].get("max_items", 8))
        items, support, problems = [], [], []
        for i, t in enumerate(terms_, 1):
            x, sense = by[i], by[i].get("sense")
            syn = x.get("synonyms") or []
            if sense is None:
                self.note(f"diagnostic: {t['term']!r}: no listed sense fits")
                if syn:
                    problems.append(f"word {i}: synonyms without a sense")
                continue
            if not isinstance(sense, int) or not 1 <= sense <= len(t["senses"]):
                problems.append(f"word {i}: sense must be null or a number from 1 to {len(t['senses'])}")
                continue
            s = t["senses"][sense - 1]
            if not isinstance(syn, list) or any(not isinstance(e, str) for e in syn):
                problems.append(f"word {i}: synonyms must be a list of strings")
                continue
            unlisted = [e for e in syn if e not in s["synonyms"]]
            if unlisted:
                problems.append(f"word {i}: {', '.join(unlisted[:3])} not listed for sense {sense} "
                                f"(listed: {', '.join(s['synonyms'])})")
                continue
            for e in syn:
                if e in items:
                    continue
                if in_query(e, query) or any(same_word(e, q) for q in words(query) if q.isalpha()):
                    self.note(f"diagnostic: left out: {e!r} is a form of a query word")
                    continue
                if len(items) >= mx:
                    self.note(f"diagnostic: left out: {e!r} (more than max_items {mx})")
                    continue
                items.append(e)
                support.append({"term": t["term"], "lemma": t["lemma"], "doc_id": s["doc_id"], "sense": s["sense"],
                                "relation": "synonymum"})
        if problems:
            raise Reject("; ".join(problems))
        if not items and not (inst.get("strata") or {}).get("keep_empty"):
            raise Skip("no synonym chosen: an empty answer, not kept (empty_keep_share)")
        return {"items": items, "ordered": False, "support": support}

    def validate(self, rec, target):
        terms_ = (rec.get("strata") or {}).get("lexicon") or []
        listed = {(s["doc_id"], s["sense"]): s["synonyms"] for t in terms_ for s in t["senses"]}
        sup = target.get("support") or []
        if len(sup) != len(target["items"]):
            return ["every synonym needs its Wiktionary sense"]
        p = []
        for e, s in zip(target["items"], sup):
            if e not in listed.get((s.get("doc_id"), s.get("sense")), []):
                p.append(f"{e!r} is not listed for its sense")
            elif in_query(e, rec["input"]["query"]):
                p.append(f"{e!r} is already in the query")
        if len(target["items"]) > int(rec["parameters"].get("max_items", 8)):
            p.append("more items than max_items")
        return p


SAMPLERS[ExpansionWiktionaryFromBundle.name] = ExpansionWiktionaryFromBundle()
GENERATORS[ExpansionWiktionaryTeacher.name] = ExpansionWiktionaryTeacher
