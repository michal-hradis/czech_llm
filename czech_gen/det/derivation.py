"""Derivationally related words (lex.derivation, #127): route `derinet`, the base word, the root or
derivatives of a requested type from DeriNet 2.3 (czech_gen.lexres.derinet_index), for a lemma of
a UD Czech treebank sentence.

**The word.** A noun, adjective or verb of a UD sentence (manual lemma), lower case, whose lemma
is exactly one DeriNet lemma, of that part of speech, and a MorfFlex lemma of that part of speech
only: the student sees only the word, so homographs (stát noun / verb) are not used. Its corpus
count (DeriNet's `corpus_stats.absolute_count`) is at least `min_count`.

**Relations** (DeriNet derivation and conversion edges only; compounding and variant links are
not followed):

* base_word: the parent; root: the root of the derivational tree (not the word itself); both
  only when the base's stem is visible in the word (DeriNet's etymological roots such as
  obchodník -> jít or ohrožený -> hrůza are not used);
* diminutive: a noun child of the same gender and lower count than the word, labelled Diminutive
  (with a diminutive suffix) or unlabelled with a reliable suffix (-ek, -ko, -eček, -íček, -ečka,
  -ička, -ečko, -íčko; not -ík or a plain -ka); DeriNet labels are evidence, not ground truth: a
  list of labelled non-diminutives is excluded (částka, choutka, pondělek, ...);
* female: a feminine noun child of a masculine animate noun, labelled Female or ending in -ka,
  -ice, -ová, -yně, -kyně;
* possessive: an adjective child labelled Possessive (-ův, -in);
* aspect_counterpart: a verb child labelled Aspect, or the parent of a verb labelled Aspect
  (prefixed perfectives such as udělat are not labelled and not given);
* adjective: an adjective child of a noun ending in -ský, -cký, -ní, -ný, -ový (not possessive);
* abstract_noun: a noun child of an adjective ending in -ost, -ství, -ota;
* agent_noun: a masculine animate noun child of a verb ending in -tel, -č, -ník, -ec, -ař;
* all_derivatives: every child.

Every child found by its suffix (not by a DeriNet label) begins with the word's first letter: a
suffix, not a prefix (přídomek is not a diminutive of dům, nezměrný not an adjective of míra).

depth all follows chains of the same relation (diminutive: domek -> domeček) or the whole
subtree (all_derivatives); other relations are direct only. Items have a corpus count of at least
`min_count`, are lower-case MorfFlex lemmas (no proper names), distinct, ordered by count (most frequent first) and cut to
max_items.

**Empty answers** (`empty_share`, the catalogue's edge case): only reliable negatives, a
diminutive of an abstract or action noun (-ost, -ství, -ení, -ání, -tí, -ence, -ance, -ismus,
-ita, -ace, -ika) with no diminutive-like child in DeriNet at all. Absence from DeriNet alone is
not evidence (female, possessive and agent nouns can be formed productively), so no other
relation is ever empty.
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

VERSION = "2"

# not -ík (zákoník, malík) and not a plain -ka (částka, informatika, choutka): labelled ones only
DIM = ("eček", "íček", "ečka", "ička", "ečko", "íčko", "ek", "ko")
LOOSE_DIM = DIM + ("ka", "ík", "ínek", "átko", "e")      # an empty answer needs no such child at all (koník, kuře)
FEMALE = ("kyně", "yně", "ová", "ice", "ka")
ADJ = ("ský", "cký", "ní", "ný", "ový")
ABSTRACT = ("ost", "ství", "ota")
AGENT = ("tel", "č", "ník", "ec", "ař")
CHAIN = ("diminutive", "all_derivatives")
EMPTY_OK = ("diminutive",)
# DeriNet-labelled "diminutives" whose meaning is not one (labels are evidence, not ground truth)
NOT_DIMINUTIVE = {"částka", "choutka", "informatika", "zákoník", "malík", "dílka", "kolečko",
                  "náměstíčko", "přídomek", "podomek", "stolice", "stolička", "nedělka", "pondělek",
                  "rohlík", "pivko"}
# nouns that cannot form a diminutive: abstract and action nouns by suffix (the only reliable
# empty answers; absence from DeriNet alone is not evidence)
NO_DIMINUTIVE = ("ost", "ství", "ení", "ání", "tí", "ence", "ance", "ismus", "ita", "ace", "ika")
RELATIONS = ("base_word", "root", "diminutive", "female", "adjective", "abstract_noun", "agent_noun",
             "possessive", "aspect_counterpart", "all_derivatives")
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


def _initial(i: int, c: int) -> bool:
    """The child begins with the word's first letter (a suffix, not a prefix: přídomek, nezměrný)."""
    return _n(c)[0][:1].lower() == _n(i)[0][:1].lower()


def _same_gender(a, b) -> bool:
    return _n(a)[2] == _n(b)[2] and _n(a)[3] == _n(b)[3]


def is_diminutive(i: int, c: int) -> bool:
    """A same-gender noun child, rarer than the word, not a known false diminutive, labelled
    Diminutive with a diminutive suffix or unlabelled with a reliable one."""
    n, k = _n(i), _n(c)
    if k[1] != "NOUN" or n[1] != "NOUN" or not _same_gender(i, c) or k[0] in NOT_DIMINUTIVE or k[4] >= n[4]:
        return False
    if k[7] == "Diminutive":
        return k[0].endswith(LOOSE_DIM)
    return k[0].endswith(DIM) and _initial(i, c)


def is_female(i: int, c: int) -> bool:
    n, k = _n(i), _n(c)
    return n[1] == "NOUN" and n[2] == "Masc" and n[3] == "Anim" and k[1] == "NOUN" and k[2] == "Fem" and \
        (k[7] == "Female" or (k[0].endswith(FEMALE) and _initial(i, c)))


_PLAIN = str.maketrans("áčďéěíňóřšťúůýž", "acdeeinorstuuyz")


def stem(lemma: str) -> str:
    """A rough visible stem: no diacritics, no infinitive -t / -ti, no last letter of a longer word
    (nárok -> naro, bránit -> bran, jít -> ji)."""
    s = lemma.lower().translate(_PLAIN)
    for end in ("ti", "t"):
        if len(s) > len(end) + 1 and s.endswith(end):
            s = s[: -len(end)]
            break
    return s[:-1] if len(s) >= 4 else s


def visible(word: str, base: str) -> bool:
    """The base's stem is visible in the word (obchodník -> jít, ohrožený -> hrůza are DeriNet's
    etymology, not a base a reader can see)."""
    return stem(base) in word.lower().translate(_PLAIN)


def related(i: int, relation: str, depth: str = "direct") -> list[int]:
    """Node indices of the relation (no frequency filter)."""
    n = _n(i)
    if relation == "base_word":
        return [n[5]] if n[5] >= 0 and visible(n[0], _n(n[5])[0]) else []
    if relation == "root":
        r = i
        while _n(r)[5] >= 0:
            r = _n(r)[5]
        return [r] if r != i and visible(n[0], _n(r)[0]) else []
    if relation == "aspect_counterpart":
        out = [c for c in _kids(i) if _n(c)[7] == "Aspect" and _n(c)[1] == "VERB"]
        return out + ([n[5]] if n[7] == "Aspect" and n[5] >= 0 and _n(n[5])[1] == "VERB" else [])
    test = {
        "diminutive": lambda c: is_diminutive(i, c),
        "female": lambda c: is_female(i, c),
        "possessive": lambda c: _n(c)[7] == "Possessive" and _n(c)[1] == "ADJ",
        "adjective": lambda c: n[1] == "NOUN" and _n(c)[1] == "ADJ" and _n(c)[7] != "Possessive"
        and _n(c)[0].endswith(ADJ) and _initial(i, c),
        "abstract_noun": lambda c: n[1] == "ADJ" and _n(c)[1] == "NOUN" and _n(c)[0].endswith(ABSTRACT)
        and _initial(i, c),
        "agent_noun": lambda c: n[1] == "VERB" and _n(c)[1] == "NOUN" and _n(c)[2] == "Masc"
        and _n(c)[3] == "Anim" and _n(c)[0].endswith(AGENT) and _initial(i, c),
        "all_derivatives": lambda c: True,
    }[relation]
    out = [c for c in _kids(i) if test(c)]
    if depth == "all" and relation in CHAIN:
        seen, todo = set(out), list(out)
        while todo:
            j = todo.pop()
            more = [c for c in _kids(j) if relation == "all_derivatives" or is_diminutive(j, c)]
            for c in more:
                if c not in seen:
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
        if rel in ("base_word", "root"):
            params["max_items"] = 1
        params["max_items"] = int(params.get("max_items", 3))
        min_count = int(spec.get("min_count", 1000))
        empty = rel in EMPTY_OK and ctx.u(task["id"], "empty", doc["id"]) < float(spec.get("empty_share", 0.1))
        rng = ctx.rng(task["id"], "derivation", doc["id"])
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
                i = node_of(toks[k], min_count)
                if i is None:
                    continue
                tgt = target_of(i, params, min_count)
                if empty:
                    if tgt["items"] or not self._empty_ok(i, rel):
                        continue
                elif not tgt["items"]:
                    continue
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
