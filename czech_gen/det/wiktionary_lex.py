"""Lexical tasks with gold targets from the Czech Wiktionary (#34, route `wiktionary`): the
contexts are Wiktionary usage examples, which Wiktionary attaches to one sense of one entry.

The examples and definitions are spans of Wiktionary resource documents (czech_gen.wiktionary,
added to the pool by the run config `resource_documents: [wiktionary]`; one document per entry,
its split by a hash of the title). The samplers read the parsed entry (`doc["wiktionary"]`),
the generators recompute the target from it (validation compares).

* lex.word_sense (`wiktionary_sense_example` -> `wiktionary_sense_label`): the context is a usage
  example of sense k, the word its bold headword (verbatim; one distinct string), the candidates
  are definitions of the same title and part of speech (all blocks of the title: homonyms are the
  hardest distractors) as candidate spans; the answer is sense k, or nothing when the sense is
  left out (`include_correct: false`, `none_share`). Only clean senses, distinct definitions,
  entries with at least two senses; an example attached to two senses is not used. No two
  candidates are near-duplicates (`near_duplicate`: one definition contains the other, or they
  share two or more content stems and half of the shorter's). "None" is conservative: the candidates are
  then senses of other homonym blocks of the title that share no content stem with any sense of
  the example's own entry (the entry's own other senses never: that the example is attached to
  sense k does not show that no other sense fits); an example without two such senses keeps
  its sense.
* lex.lexical_relations (`wiktionary_relation_example` -> `wiktionary_relation_items`): the
  context is a usage example of sense k, the items the synonyms or antonyms Wiktionary lists for
  sense k (in its order, without the word itself, labelled items or items of other senses). No
  empty answers: a missing list in Wiktionary is not evidence that none exists.
* lex.expression_explain (`wiktionary_phrase_example` -> `wiktionary_phrase_gloss`): a phrase
  entry (idiom, fráze, rčení, přísloví, úsloví, pořekadlo, slovní spojení) with a usage example;
  the expression is the example's bold span (all words of the phrase, possibly inflected), the
  gloss the sense's definition as Wiktionary gives it (at most 12 words, without labels).

The definitions are Wiktionary's wording (uneven granularity; some definitions overlap); the
examples include literary quotations of any period.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..interfaces import LocalGenerator, Reject
from ..wiktionary import gloss_overlap, stems, usable
from ..schema import item_id, make_instance, source_ref
from .common import DetSampler, words_ok

VERSION = "2"
SOURCE = "wiktionary"
CONTENT_POS = ("podstatné jméno", "přídavné jméno", "sloveso", "příslovce")
PHRASE_POS = ("idiom", "fráze", "přísloví", "rčení", "úsloví", "pořekadlo", "slovní spojení", "idiomatická fráze",
              "sousloví")
IDIOM_POS = ("idiom", "fráze", "přísloví", "rčení", "úsloví", "pořekadlo", "idiomatická fráze")
MAX_GLOSS_WORDS = 12
# two definitions sharing at least two content stems and this share of the smaller one's (or one
# containing the other) are near-duplicates: never both candidates of one lex.word_sense record
NEAR_DUPLICATE = 0.5


def is_wiktionary(doc: dict) -> bool:
    return doc.get("source") == SOURCE and "wiktionary" in doc


def tools_of(pool) -> dict:
    res = (getattr(pool, "resources", None) or {}).get("wiktionary") or {}
    sha = res.get("sha256")
    return {"wiktionary": f"Czech Wiktionary, pages-articles dump 20261201, sha256 {sha[:12]}" if sha
            else "Czech Wiktionary (test entries)"}


def span_text(doc: dict, span) -> str:
    return doc["text"][span[0]:span[1]]


def group_docs(pool, doc: dict) -> list[dict]:
    """The documents of the same title and part of speech (homonym blocks), in id order."""
    groups = pool.__dict__.get("_wikt_groups")
    if groups is None:
        groups = {}
        for d in pool.eligible({"source": [SOURCE]}):
            if "wiktionary" in d:
                groups.setdefault((d["component"], d["wiktionary"]["pos"]), []).append(d)
        pool.__dict__["_wikt_groups"] = groups
    return groups.get((doc["component"], doc["wiktionary"]["pos"])) or [doc]


def senses_of(group: list[dict]) -> list[tuple[dict, int]]:
    """Clean senses of a group as (doc, sense index), definitions distinct (a repeated definition
    removes every sense that has it)."""
    out, seen = [], {}
    for d in group:
        for k, s in enumerate(d["wiktionary"]["senses"]):
            if not usable(s):
                continue
            t = span_text(d, s["definition"]).casefold()
            seen[t] = seen.get(t, 0) + 1
            out.append((d, k))
    return [(d, k) for d, k in out if seen[span_text(d, d["wiktionary"]["senses"][k]["definition"]).casefold()] == 1]


def _definition(doc: dict, k: int) -> str:
    return span_text(doc, doc["wiktionary"]["senses"][k]["definition"])


def near_duplicate(a: str, b: str) -> bool:
    """Two definitions too alike to be told apart as candidates (see NEAR_DUPLICATE)."""
    x, y = a.casefold(), b.casefold()
    if x in y or y in x:
        return True
    return len(stems(a) & stems(b)) >= 2 and gloss_overlap(a, b) >= NEAR_DUPLICATE


def _distinct(cands: list[tuple[dict, int]], taken: list[str], n: int) -> list[tuple[dict, int]]:
    """Up to n of the candidates (in order), none a near-duplicate of a taken definition or of an
    earlier chosen one."""
    out, seen = [], list(taken)
    for d, j in cands:
        if len(out) >= n:
            break
        t = _definition(d, j)
        if any(near_duplicate(t, x) for x in seen):
            continue
        out.append((d, j))
        seen.append(t)
    return out


def example_word(doc: dict, ex) -> tuple[int, int] | None:
    """The headword span of an example: its bold spans must all be the same string (a word or a
    continuous expression)."""
    targets = ex[2]
    if not targets:
        return None
    texts = {doc["text"][a:b] for a, b in targets}
    if len(texts) != 1:
        return None
    a, b = targets[0]
    return a, b


def word_fits(doc: dict, word: str) -> bool:
    """The headword of an example is the entry's word, not a longer phrase containing it: at most
    as many words as the title, plus a reflexive se / si."""
    n = len(words(doc["wiktionary"]["title"]))
    ws = words(word)
    extra = sum(1 for x in ws if x.lower() in ("se", "si"))
    return 1 <= len(ws) - min(extra, 1) <= n


def _example_counts(doc: dict) -> dict:
    """Example text -> number of senses of the document it is attached to."""
    c: dict = {}
    for s in doc["wiktionary"]["senses"]:
        for ex in s["examples"]:
            t = span_text(doc, ex[:2])
            c[t] = c.get(t, 0) + 1
    return c


def _pick_example(ctx, task, doc, spec, sense_filter, tag: str):
    """(sense index, example, headword span) of the document: a clean sense passing
    sense_filter with an example attached to that sense only, within the spec's length."""
    meta = doc["wiktionary"]
    counts = _example_counts(doc)
    cands = []
    for k, s in enumerate(meta["senses"]):
        if not usable(s) or not sense_filter(k, s):
            continue
        for ex in s["examples"]:
            t = span_text(doc, ex[:2])
            if counts[t] != 1 or not words_ok([t], spec):
                continue
            w = example_word(doc, ex)
            if w is None:
                continue
            cands.append((k, ex, w))
    if not cands:
        return None
    return cands[int(ctx.u(task["id"], tag, doc["id"]) * len(cands))]


# ----------------------------------------------------------------------------- lex.word_sense

class WiktionarySenseExample(DetSampler):
    """A usage example of one sense, the word, and candidate senses of the same title and part
    of speech (route wiktionary)."""
    name = "wiktionary_sense_example"
    version = VERSION
    SUPPORTED = {"include_correct": (True, False), "explain": (False,)}

    def make(self, ctx, task, spec, doc, stratum):
        if not is_wiktionary(doc) or doc["wiktionary"]["pos"] not in CONTENT_POS:
            return None
        group = group_docs(ctx.pool, doc)
        senses = senses_of(group)
        if len(senses) < 2:
            return None
        mine = {k for d, k in senses if d["id"] == doc["id"]}
        pick = _pick_example(ctx, task, doc, spec, lambda k, s: k in mine, "example")
        if pick is None:
            return None
        k, ex, w = pick
        if not word_fits(doc, span_text(doc, w)):
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        want_none = ctx.u(task["id"], "none", doc["id"]) < float(spec.get("none_share", 0.1))
        others = [(d, j) for d, j in senses if not (d["id"] == doc["id"] and j == k)]
        rng = ctx.rng(task["id"], "senses", doc["id"])
        rng.shuffle(others)
        lo, hi = 2, 5
        want = params.get("n_senses")
        n = int(want) if isinstance(want, int) else rng.randint(lo, hi)
        n = max(lo, min(hi, n))
        correct = _definition(doc, k)
        if want_none:
            # "none" only with candidates that clearly cannot be the example's meaning: senses of
            # another homonym block (another lexeme of the same spelling) sharing no content stem
            # with any sense of the example's own entry; the entry's own other senses never (that
            # Wiktionary attached the example to sense k does not show that no other sense fits)
            own = [_definition(doc, j) for j, s in enumerate(doc["wiktionary"]["senses"]) if usable(s)]
            far = [(d, j) for d, j in others if d["id"] != doc["id"]
                   and all(gloss_overlap(_definition(d, j), o) == 0 for o in own)]
            chosen = _distinct(far, [], n)
            include = len(chosen) < 2           # no clear negative: the example keeps its sense
        else:
            include = True
        if include:
            chosen = [(doc, k)] + _distinct(others, [correct], n - 1)
        if len(chosen) < 2:
            return None
        rng.shuffle(chosen)
        params.update(n_senses=len(chosen), include_correct=include, explain=False)
        cands, sources = {}, [source_ref(doc, (ex[0], ex[1]), "main", "text"), source_ref(doc, w, "main", "word")]
        for d, j in chosen:
            cid = item_id(d["id"], j)
            sp = d["wiktionary"]["senses"][j]["definition"]
            cands[cid] = span_text(d, sp)
            sources.append(source_ref(d, tuple(sp), "candidate", f"senses.{cid}"))
        strata = {**stratum, "route": "wiktionary", "construction": "with_sense" if include else "none_homonyms",
                  "wiktionary": {"sense": k, "senses_in_group": len(senses)}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": span_text(doc, ex[:2]), "word": span_text(doc, w), "senses": cands},
                             sources=sources, sampler=self.info(), seed=ctx.seed, strata=strata)


def _main_sense(pool, inst) -> tuple[dict, int]:
    """(document, sense index) whose usage example is the record's text span."""
    src = next(s for s in inst["sources"] if s["field"] == "text")
    doc = pool.get(src["doc_id"]) if pool is not None else None
    if doc is None or not is_wiktionary(doc):
        raise Reject("the context is not a Wiktionary usage example in the pool")
    hits = [k for k, s in enumerate(doc["wiktionary"]["senses"])
            for ex in s["examples"] if [ex[0], ex[1]] == [src["start"], src["end"]]]
    if len(hits) != 1:
        raise Reject("the context is not the usage example of exactly one sense")
    return doc, hits[0]


class WiktionarySenseLabel(LocalGenerator):
    """The candidate that is the definition of the example's sense, or none."""
    name = "wiktionary_sense_label"
    version = VERSION
    method = "annotation"
    route = "wiktionary"

    @property
    def tools(self):
        return tools_of(self.pool)

    def target(self, inst):
        doc, k = _main_sense(self.pool, inst)
        want = doc["wiktionary"]["senses"][k]["definition"]
        sel = [s["field"].split(".", 1)[1] for s in inst["sources"]
               if s["role"] == "candidate" and s["doc_id"] == doc["id"] and [s["start"], s["end"]] == list(want)]
        if bool(sel) != bool(inst["parameters"].get("include_correct", True)):
            raise Reject("include_correct does not match the candidates")
        return {"selected": sel}

    def validate(self, rec, target):
        p = []
        cands = rec["input"].get("senses") or {}
        if not 2 <= len(cands) <= 5:
            p.append("not 2-5 candidate senses")
        if any(x not in cands for x in target.get("selected") or []):
            p.append("a selected id is not a candidate")
        if len(target.get("selected") or []) > 1:
            p.append("more than one sense selected")
        vals = list(cands.values())
        if any(near_duplicate(a, b) for i, a in enumerate(vals) for b in vals[i + 1:]):
            p.append("two candidates have the same or near-duplicate definitions")
        word = rec["input"].get("word") or ""
        if word not in rec["input"].get("text", ""):
            p.append("the word is not in the context")
        return p


# ----------------------------------------------------------------------------- lex.lexical_relations

REL_KEY = {"synonym": "synonyms", "antonym": "antonyms"}


def relation_items(doc: dict, k: int, relation: str) -> list[str]:
    """The plain items Wiktionary lists for sense k (without the title, duplicates and items
    that are only punctuation)."""
    title = doc["wiktionary"]["title"].casefold()
    out = []
    for x in doc["wiktionary"]["senses"][k].get(REL_KEY[relation]) or []:
        x = " ".join(x.split()).strip(" ,;.")
        if not x or x.casefold() == title or x in out or not re.search(r"[^\W\d_]", x):
            continue
        out.append(x)
    return out


class WiktionaryRelationExample(DetSampler):
    """A usage example of a sense with Wiktionary synonyms or antonyms for that sense."""
    name = "wiktionary_relation_example"
    version = VERSION
    SUPPORTED = {"relation": ("synonym", "antonym"), "form": ("lemma",)}

    def make(self, ctx, task, spec, doc, stratum):
        if not is_wiktionary(doc) or doc["wiktionary"]["pos"] not in CONTENT_POS:
            return None
        if doc["wiktionary"]["title"][:1].isupper():
            return None                     # given names: their "synonyms" are hypocoristics (Jára, Jarda)
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rel = params.get("relation") or "synonym"
        params["relation"] = rel
        params["form"] = "lemma"
        n_senses = len(senses_of(group_docs(ctx.pool, doc)))
        if spec.get("polysemous_only", True) and n_senses < 2:
            return None
        pick = _pick_example(ctx, task, doc, spec, lambda k, s: bool(relation_items(doc, k, rel)), "rel")
        if pick is None:
            return None
        k, ex, w = pick
        if not word_fits(doc, span_text(doc, w)):
            return None
        n = params.get("n_items")
        params["n_items"] = int(n) if isinstance(n, int) else 3
        strata = {**stratum, "route": "wiktionary", "construction": rel,
                  "wiktionary": {"sense": k, "senses_in_group": n_senses,
                                 "listed": len(relation_items(doc, k, rel))}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": span_text(doc, ex[:2]), "word": span_text(doc, w)},
                             sources=[source_ref(doc, (ex[0], ex[1]), "main", "text"),
                                      source_ref(doc, w, "main", "word")],
                             sampler=self.info(), seed=ctx.seed, strata=strata)


class WiktionaryRelationItems(LocalGenerator):
    """The synonyms / antonyms Wiktionary lists for the example's sense (cut to n_items)."""
    name = "wiktionary_relation_items"
    version = VERSION
    method = "annotation"
    route = "wiktionary"

    @property
    def tools(self):
        return tools_of(self.pool)

    def target(self, inst):
        doc, k = _main_sense(self.pool, inst)
        its = relation_items(doc, k, inst["parameters"]["relation"])[:int(inst["parameters"].get("n_items", 3))]
        if not its:
            raise Reject("Wiktionary lists no item of this relation for the sense")
        return {"items": its}

    def validate(self, rec, target):
        its = target.get("items") or []
        p = []
        if not its:
            p.append("an empty list (never generated on this route)")
        if len(its) != len(set(its)):
            p.append("duplicate items")
        if len(its) > int(rec["parameters"].get("n_items", 3)):
            p.append("more items than n_items")
        return p


# ----------------------------------------------------------------------------- lex.expression_explain

def gloss_of(doc: dict, k: int) -> str | None:
    """The sense's definition without labels, if it is a usable gloss (1-12 words)."""
    s = doc["wiktionary"]["senses"][k]
    a, b = s["definition"]
    t = doc["text"][a:b]
    t = re.sub(r"^\([^)]*\)\s*", "", t).strip(" ;,.") if s["labels"] else t.strip(" ;,.")
    if not t or not 1 <= len(words(t)) <= MAX_GLOSS_WORDS:
        return None
    return t


class WiktionaryPhraseExample(DetSampler):
    """A usage example of a phrase entry with the expression as its bold span (given)."""
    name = "wiktionary_phrase_example"
    version = VERSION
    SUPPORTED = {"mode": ("explain",), "given": (True,), "expression_type": ("idiom", "any")}

    def make(self, ctx, task, spec, doc, stratum):
        if not is_wiktionary(doc) or doc["wiktionary"]["pos"] not in PHRASE_POS:
            return None
        title = doc["wiktionary"]["title"]
        n_title = len(words(title))
        if n_title < 2 or title[:1].isupper():         # a capitalized title is a name (Čapí hnízdo)
            return None
        etype = "idiom" if doc["wiktionary"]["pos"] in IDIOM_POS else "any"
        params = self.params(ctx, task, spec, doc, expression_type=etype)
        if params is None:
            return None

        def ok(k, s):
            return gloss_of(doc, k) is not None

        pick = _pick_example(ctx, task, doc, spec, ok, "phrase")
        if pick is None:
            return None
        k, ex, w = pick
        expr = span_text(doc, w)
        # the bold span is the whole expression (inflected), not one of its words
        if len(words(expr)) < max(2, n_title - 1) or len(words(expr)) > n_title + 2:
            return None
        params.update(mode="explain", given=True)
        strata = {**stratum, "route": "wiktionary", "construction": etype,
                  "wiktionary": {"sense": k, "title": title}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": span_text(doc, ex[:2]), "expressions": [expr]},
                             sources=[source_ref(doc, (ex[0], ex[1]), "main", "text"),
                                      source_ref(doc, w, "main", "expressions.0")],
                             sampler=self.info(), seed=ctx.seed, strata=strata)


EXPR_FIELDS = {"vyraz": {"type": "str", "verbatim": True, "in": "text"}, "vyznam": {"type": "str"}}


class WiktionaryPhraseGloss(LocalGenerator):
    """The given expression with the definition of the example's sense as its gloss."""
    name = "wiktionary_phrase_gloss"
    version = VERSION
    method = "annotation"
    route = "wiktionary"

    @property
    def tools(self):
        return tools_of(self.pool)

    def target(self, inst):
        doc, k = _main_sense(self.pool, inst)
        g = gloss_of(doc, k)
        if g is None:
            raise Reject("the definition is not a usable gloss")
        expr = inst["input"]["expressions"][0]
        text = inst["input"]["text"]
        a = text.find(expr)
        if a < 0:
            raise Reject("the expression is not in the context")
        return {"fields": EXPR_FIELDS, "records": [{"vyraz": expr, "vyznam": g}],
                "spans": [{"start": a, "end": a + len(expr)}]}

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        for r, s in zip(target["records"], target.get("spans") or []):
            if text[s["start"]:s["end"]] != r["vyraz"]:
                p.append(f"{r['vyraz']!r} is not its span")
            if not 1 <= len(words(r["vyznam"])) <= MAX_GLOSS_WORDS:
                p.append("the gloss has a bad length")
        return p


SAMPLERS = [WiktionarySenseExample(), WiktionaryRelationExample(), WiktionaryPhraseExample()]
GENERATORS = [WiktionarySenseLabel, WiktionaryRelationItems, WiktionaryPhraseGloss]
TASKS: dict = {}
