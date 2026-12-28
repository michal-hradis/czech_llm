"""Derivationally related words (lex.derivation, #127): route `derinet`, the base word or
derivatives of a labelled type from DeriNet 2.3 (czech_gen.lexres.derinet_index), for a lemma of a
UD Czech treebank sentence.

**The word.** A noun, adjective or verb of a UD sentence (manual lemma), lower case, whose lemma
is exactly one DeriNet lemma, of that part of speech, and a MorfFlex lemma of that part of speech
only: the student sees only the word, so homographs (stát noun / verb) are not used. Its corpus
count (DeriNet's `corpus_stats.absolute_count`) is at least `min_count`. A run gives each (word,
relation) once.

**Relations.** DeriNet is the authority: its links and semantic labels are taken as they are, not
corrected, and nothing is guessed on an unlabelled link (DeriNet-level noise is acceptable for
pre-training data). Derivation and conversion edges only; compounding and variant links are not
followed.

* base_word: the DeriNet parent;
* diminutive, female, possessive: the children DeriNet labels Diminutive, Female, Possessive;
* aspect_counterpart: the verb children labelled Aspect, and the parent of a word labelled Aspect;
* all_derivatives: every child;
* adjective (#28): the children of a noun whose DeriNet part of speech is ADJ, except those
  labelled Possessive (the request excludes possessive adjectives): no suffix guess, the part of
  speech is the resource's.

Disabled (in RELATIONS, the catalogue and the configs): root (DeriNet's tree roots are mostly
etymology), and abstract_noun and agent_noun (DeriNet has no label for them; they needed suffix
guesses on unlabelled links).

depth all follows chains of the same relation (diminutive: domek -> domeček) or the whole
subtree (all_derivatives); other relations are direct only. Items have a corpus count of at least
`min_count`, are lower-case MorfFlex lemmas (no proper names), distinct, ordered by count (most
frequent first) and cut to max_items.

**Empty answers** (`empty_share`, the catalogue's edge case): only a diminutive of an abstract or
action noun (-ost, -ství, -ení, -ání, -tí, -ence, -ance, -ismus, -ita, -ace, -ika) with no
diminutive-like child in DeriNet at all. No other relation is ever empty.
"""

from __future__ import annotations

import re

from .. import lexres
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .agreement import passage_tokens
from . import inflect
from .common import DetSampler

VERSION = "4"           # 4: adjective (#28)

# diminutive-like endings: an empty answer needs no noun child with one at all (koník, kuře)
LOOSE_DIM = ("eček", "íček", "ečka", "ička", "ečko", "íčko", "ek", "ko", "ka", "ík", "ínek", "átko", "e")
CHAIN = ("diminutive", "all_derivatives")
EMPTY_OK = ("diminutive",)
LABELS = {"diminutive": "Diminutive", "female": "Female", "possessive": "Possessive"}
# nouns that cannot form a diminutive: abstract and action nouns by suffix (the only reliable
# empty answers; absence from DeriNet alone is not evidence)
NO_DIMINUTIVE = ("ost", "ství", "ení", "ání", "tí", "ence", "ance", "ismus", "ita", "ace", "ika")
# disabled: root (DeriNet roots are mostly etymology); abstract_noun, agent_noun (no DeriNet label:
# they needed suffix guesses on unlabelled links). adjective (#28) needs no guess: the part of
# speech of a DeriNet child is part of the resource
RELATIONS = ("base_word", "diminutive", "female", "possessive", "aspect_counterpart", "all_derivatives", "adjective")
WORD = re.compile(r"^[a-záčďéěíňóřšťúůýž]+$")

_INDEX = None


def index() -> dict:
    return _INDEX or lexres.derinet_index()


def available() -> bool:
    return _INDEX is not None or lexres.derinet_available()


# node: (lemma, pos, gender, animacy, count, parent, type, label)
def _n(i):
    return index()["nodes"][i]


def _kids(i):
    return index()["children"][i]


def is_labelled(c: int, relation: str) -> bool:
    """A child DeriNet labels with the relation (the label as it is)."""
    return _n(c)[7] == LABELS[relation]


def related(i: int, relation: str, depth: str = "direct") -> list[int]:
    """Node indices of the relation (no frequency filter)."""
    n = _n(i)
    if relation == "base_word":
        return [n[5]] if n[5] >= 0 else []
    if relation == "aspect_counterpart":
        out = [c for c in _kids(i) if _n(c)[7] == "Aspect" and _n(c)[1] == "VERB"]
        return out + ([n[5]] if n[7] == "Aspect" and n[5] >= 0 and _n(n[5])[1] == "VERB" else [])
    if relation == "adjective":
        # denominal adjectives (#28): the ADJ children of a noun, not those DeriNet labels
        # Possessive (the request excludes possessives)
        if n[1] != "NOUN":
            return []
        return [c for c in _kids(i) if _n(c)[1] == "ADJ" and _n(c)[7] != "Possessive"]
    if relation == "all_derivatives":
        test = lambda j, c: True
    else:
        test = lambda j, c: is_labelled(c, relation)
    out = [c for c in _kids(i) if test(i, c)]
    if depth == "all" and relation in CHAIN:
        seen, todo = set(out), list(out)
        while todo:
            j = todo.pop()
            for c in _kids(j):
                if c not in seen and test(j, c):
                    seen.add(c)
                    out.append(c)
                    todo.append(c)
    return out


def lemma_ok(lemma: str) -> bool:
    """A MorfFlex lemma (some analysis of the string has it as its lemma)."""
    L = inflect.lex()
    return any(L.raw(x) == lemma for x, _ in L.analyze(lemma))


def items(i: int, relation: str, depth: str, max_items: int, min_count: int) -> list[str]:
    nodes = [j for j in related(i, relation, depth) if _n(j)[4] >= min_count]
    nodes.sort(key=lambda j: (-_n(j)[4], _n(j)[0]))
    out = []
    for j in nodes:
        lem = _n(j)[0]
        if lem != _n(i)[0] and lem not in out and WORD.match(lem) and lemma_ok(lem):
            out.append(lem)
    return out[:max_items]


def node_of(tok: dict, min_count: int) -> int | None:
    """The one DeriNet node of the token's lemma and part of speech."""
    if tok["upos"] not in ("NOUN", "ADJ", "VERB") or not WORD.match(tok["lemma"]) or not WORD.match(tok["form"].lower()):
        return None
    f = tok.get("feats") or {}
    if f.get("Abbr") == "Yes" or f.get("Foreign") == "Yes":
        return None
    # the student sees only the word: a homograph of another part of speech (stát noun / verb)
    # or of another DeriNet lemma is not used
    ns = index()["by_lemma"].get(tok["lemma"], [])
    if len(ns) != 1 or _n(ns[0])[1] != tok["upos"] or _n(ns[0])[4] < min_count or not lemma_ok(tok["lemma"]):
        return None
    if len(lemma_pos(tok["lemma"])) != 1:
        return None
    return ns[0]


def lemma_pos(lemma: str) -> set[str]:
    """The parts of speech MorfFlex has a lemma of this spelling for."""
    L = inflect.lex()
    return {t[0] for x, t in L.analyze(lemma) if L.raw(x) == lemma}


def target_of(i: int, params: dict, min_count: int) -> dict:
    return {"items": items(i, params["relation"], params.get("depth", "direct"), int(params.get("max_items", 3)),
                           min_count)}


# ----------------------------------------------------------------------------- sampler

class DerivationUdWords(DetSampler):
    """A lemma of a UD treebank sentence and its derivationally related words from DeriNet
    (route derinet)."""
    name = "derivation_ud_words"
    version = VERSION
    SUPPORTED = {"relation": RELATIONS, "depth": ("direct", "all")}

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or not available() or not inflect.available():
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rel = params.get("relation", "base_word")
        params["relation"] = rel
        if rel not in CHAIN:
            params["depth"] = "direct"
        if rel == "base_word":
            params["max_items"] = 1
        params["max_items"] = int(params.get("max_items", 3))
        min_count = int(spec.get("min_count", 1000))
        empty = rel in EMPTY_OK and ctx.u(task["id"], "empty", doc["id"]) < float(spec.get("empty_share", 0.1))
        rng = ctx.rng(task["id"], "derivation", doc["id"])
        seen = ctx.state.setdefault(("derivation", task["id"]), set())     # (word, relation) once a run
        order = list(range(len(sents)))
        rng.shuffle(order)
        for si in order[:40]:
            span, _s = sents[si]
            toks = passage_tokens(doc, span)
            if toks is None:
                continue
            ks = list(range(len(toks)))
            rng.shuffle(ks)
            for k in ks:
                if (toks[k]["lemma"], rel) in seen:
                    continue
                i = node_of(toks[k], min_count)
                if i is None:
                    continue
                tgt = target_of(i, params, min_count)
                if empty:
                    if tgt["items"] or not self._empty_ok(i, rel):
                        continue
                elif not tgt["items"]:
                    continue
                seen.add((toks[k]["lemma"], rel))
                return self._instance(ctx, task, doc, stratum, span, params, toks[k], tgt, empty, min_count)
        return None

    @staticmethod
    def _empty_ok(i: int, rel: str) -> bool:
        """A reliable negative: a diminutive of an abstract or action noun (by suffix) that has no
        diminutive-like child in DeriNet at all, whatever its count."""
        n = _n(i)
        return rel == "diminutive" and n[1] == "NOUN" and n[0].endswith(NO_DIMINUTIVE) and \
            not related(i, rel, "all") and \
            not any(_n(c)[1] == "NOUN" and _n(c)[0].endswith(LOOSE_DIM) for c in _kids(i))

    def _instance(self, ctx, task, doc, stratum, span, params, tok, tgt, empty, min_count):
        derived = [{"field": "word", "kind": "generated", "method": "deterministic", "generator": self.name,
                    "generator_version": VERSION, "from": ["context"],
                    "rule": "the UD lemma of a word of the context sentence"}]
        strata = {**stratum, "route": "derinet", "construction": "empty" if empty else params["relation"],
                  "derivation": {"offsets": [tok["start"], tok["end"]], "n_items": len(tgt["items"]),
                                 "min_count": min_count}}
        return make_instance(task_id=task["id"], parameters=params, input={"word": tok["lemma"]},
                             sources=[source_ref(doc, span, "context", "context")], sampler=self.info(),
                             seed=ctx.seed, strata=strata, derived=derived)


# ----------------------------------------------------------------------------- generator

class DerivationDerinet(LocalGenerator):
    """The related words from the DeriNet tree of the word (route derinet); validation re-derives
    the word from the UD sentence and recomputes the list."""
    name = "derivation_derinet"
    version = VERSION
    method = "annotation"
    route = "derinet"

    @property
    def tools(self):
        if _INDEX is not None:
            return {"lexicon": "synthetic test lexicon"}
        return {"derinet": lexres.provenance("derinet"), "morfflex": lexres.provenance("morfflex"),
                "annotation": "UD Czech treebanks (manual lemmas)"}

    @staticmethod
    def min_count(inst) -> int:
        return int(((inst.get("strata") or {}).get("derivation") or {}).get("min_count", 1000))

    def _node(self, inst) -> int:
        if not available() or not inflect.available():
            raise Reject("DeriNet or MorfFlex is not installed (czech-gen resources fetch)")
        src = next(s for s in inst["sources"] if s["role"] == "context")
        doc = self.pool.get(src["doc_id"]) if self.pool else None
        if doc is None:
            raise Reject("the source document is not in the pool")
        toks = passage_tokens(doc, (src["start"], src["end"]))
        off = ((inst.get("strata") or {}).get("derivation") or {}).get("offsets")
        tok = next((t for t in toks or [] if [t["start"], t["end"]] == off), None)
        if tok is None or tok["lemma"] != inst["input"].get("word"):
            raise Reject("the word is not the UD lemma at the recorded offsets")
        i = node_of(tok, self.min_count(inst))
        if i is None:
            raise Reject("the word is not one frequent DeriNet lemma of its part of speech")
        return i

    def target(self, instance):
        return target_of(self._node(instance), instance["parameters"], self.min_count(instance))

    def validate(self, rec, target):
        try:
            self._node(rec)
        except Reject as e:
            return [str(e)]
        its = target.get("items") or []
        p = []
        if len(its) != len(set(its)):
            p.append("duplicate items")
        if any(" " in x for x in its):
            p.append("an item is not a single lemma")
        if len(its) > int(rec["parameters"].get("max_items", 3)):
            p.append("more items than max_items")
        if not its and rec["parameters"].get("relation") not in EMPTY_OK:
            p.append("an empty answer for a relation that is never empty")
        return p


SAMPLERS = [DerivationUdWords()]
GENERATORS = [DerivationDerinet]
TASKS: dict = {}
