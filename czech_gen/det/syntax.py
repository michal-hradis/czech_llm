"""Sentence constituents and clauses from the manual UD dependencies (#28): morph.syntax_constituents.

One UD sentence and a request for Czech school constituents (větné členy) or clauses, derived in
code from a small JSON plan (`plan`, never shown); the target is spans of the sentence, labelled
with the requested Czech names. The UD dependencies are mapped as the catalogue says; sentences
whose analysis the mapping does not decide are not used (the reason is recorded by `members()` /
`clauses()`), so every answer follows from the treebank annotation.

Members (`podmět`, `přísudek`, `předmět`, `příslovečné určení`, `přívlastek`), in simple sentences
only (one clause: no advcl, ccomp, csubj, relative or other finite acl, parataxis; the root is a
verbal or copular predicate without coordinated predicates):

* podmět = nsubj, nsubj:pass; předmět = obj, iobj, obl:arg; příslovečné určení = obl, advmod (not
  advmod:emph and not particles, PART); přívlastek = amod, nmod, det, nummod and a non-finite acl
  (a participle). Coordinated members (conj) belong to the label of their first member.
* přísudek = the root with its aux, aux:pass, cop, expl:pv and expl:pass dependents; with a modal
  or phase verb (moci, muset, chtít, mít, smět, umět, začít, přestat …) also the infinitive
  (xcomp) and its own such dependents ("musí se vrátit"). One span per contiguous piece. Any other
  xcomp (doplněk, "nechal ho čekat") makes the sentence unusable.
* extent full_phrase: the subtree of the member (with its preposition, dependents and coordinated
  members), without punctuation, emphasizing words and particles at its edges ("také na akcie"); a span inside another span of the same label is not
  listed. head_word: the member's head word and the head word of each coordinated member (no
  preposition); members whose head is a multiword name or expression (flat, fixed, compound) or
  a numeral phrase headed by its noun (nummod:gov, det:numgov: "pět lidí") are not used.
* A copula with an adverb, a numeral or determiner, or a prepositional phrase as its UD
  predicate ("tady je", "školáků je málo", "jsem v záhadě": být is the full verb in school
  grammar, or the subject is unclear) makes the sentence unusable.
* In a copular sentence, a prepositional nmod of the nominal predicate ("jsou ve skutečnosti
  příspěvky") may be an adverbial of the clause: such sentences are not used.
* Not used: appos, dep, orphan, reparandum, goeswith, list, dislocated, obl:agent (school grammar
  counts the passive agent as předmět, UD as obl:agent), advcl:pred and expl other than :pv/:pass.

Clauses (`hlavní věta`, `vedlejší věta`): a clause head is the root (a main clause), the head of
advcl, ccomp, csubj(:pass), acl:relcl or of a finite acl (a subordinate clause), or a verb
coordinated with a clause head that has its own subject or subordinating conjunction, or whose
person, number or gender (with its auxiliary) differs from the head's (an unexpressed other
subject: "Petr zůstává doma a večer mu zavolám"), is a clause of the same kind; otherwise it
shares the clause (a multiple predicate). A coordinated predicate whose subject features cannot
be read (an infinitive, an imperative) makes the sentence unusable. Every subordinate head
must be finite (a finite verb, an l-participle, or with an auxiliary or copula; "než nemít
souseda" is not a clause) and introduced by a subordinating conjunction or a relative / interrogative word in
its first two words ("o kterém"); otherwise (transgressive phrases, reported speech without
quotation marks: "…, nastal čas, říká") the sentence is unusable. A clause is its words minus the
words of the clauses inside it, without punctuation at its edges (the separating commas); the
subordinating conjunction or relative word belongs to the clause, a coordinating conjunction to
the clause it introduces. A requested clause that is not contiguous (a main clause interrupted by
a relative clause) makes the sentence unusable for that request. Sentences with quotation marks or
a colon are not used for either kind (direct speech is a ccomp in UD, not a subordinate clause),
nor sentences with an abbreviation (Abbr=Yes: "S. Gerštejn", "Corp."), whose period is a token of
its own that phrase edges would cut off.

Not done: a tool_silver route over the UDPipe annotation (#52). The catalogue asks for agreement of
two parsers and only one UDPipe model is installed, so tool parses are not used.
"""

from __future__ import annotations

import json

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .common import DetSampler, rechecked
from .morphology import _tokens_in, _usable

VERSION = "1"
MEMBERS = ("podmět", "přísudek", "předmět", "příslovečné určení", "přívlastek")
CLAUSES = ("hlavní věta", "vedlejší věta")
LABELS = MEMBERS + CLAUSES
EXTENTS = ("full_phrase", "head_word")

MEMBER_RELS = {"nsubj": "podmět", "nsubj:pass": "podmět", "obj": "předmět", "iobj": "předmět",
               "obl:arg": "předmět", "obl": "příslovečné určení", "advmod": "příslovečné určení",
               "amod": "přívlastek", "nmod": "přívlastek", "det": "přívlastek", "nummod": "přívlastek",
               "acl": "přívlastek"}
PRED_RELS = {"aux", "aux:pass", "cop", "expl:pv", "expl:pass"}
MODAL = {"moci", "muset", "chtít", "mít", "smět", "umět", "začít", "začínat", "přestat", "přestávat", "počít"}
SUB_RELS = {"advcl", "ccomp", "csubj", "csubj:pass", "acl:relcl"}
# relations whose school analysis the mapping does not decide
UNUSABLE = {"appos", "dep", "orphan", "reparandum", "goeswith", "list", "dislocated", "obl:agent", "advcl:pred",
            "expl", "nummod:gov", "det:numgov", "det:nummod"}
CLAUSE_UNUSABLE = {"parataxis", "dep", "orphan", "reparandum", "goeswith", "list", "dislocated", "advcl:pred"}
MULTIWORD = {"flat", "fixed", "compound"}
NOMINAL = {"NOUN", "PROPN", "ADJ", "PRON"}     # not DET / NUM: "školáků je málo" (podmět "málo školáků"?)


class Tree:
    """The dependency tree of one sentence (tokens anchored to the input, ids 1..n)."""

    def __init__(self, toks: list[dict]):
        self.toks = toks
        self.kids: list[list[int]] = [[] for _ in toks]
        self.root = None
        for k, t in enumerate(toks):
            if t["id"] != k + 1:
                raise ValueError("not one sentence")
            if t["head"] == 0:
                self.root = k
            elif 1 <= t["head"] <= len(toks):
                self.kids[t["head"] - 1].append(k)
            else:
                raise ValueError("a head outside the sentence")
        if self.root is None:
            raise ValueError("no root")

    def rel(self, k: int) -> str:
        return self.toks[k]["deprel"]

    def subtree(self, k: int, stop=frozenset()) -> set[int]:
        out, todo = set(), [k]
        while todo:
            x = todo.pop()
            out.add(x)
            todo += [c for c in self.kids[x] if c not in stop]
        return out

    def finite(self, k: int) -> bool:
        f = self.toks[k]["feats"]
        if f.get("VerbForm") == "Fin" or (f.get("VerbForm") == "Part" and f.get("Voice") == "Act"):
            return True
        return any(self.rel(c) in ("aux", "aux:pass", "cop") for c in self.kids[k])

    def predicate(self, k: int) -> bool:
        return self.toks[k]["upos"] in ("VERB", "AUX") or any(self.rel(c) in ("cop", "aux:pass") for c in self.kids[k])

    def edge(self, k: int, particles: bool) -> bool:
        t = self.toks[k]
        return t["upos"] == "PUNCT" or particles and (t["deprel"] == "advmod:emph" or t["upos"] == "PART")

    def piece(self, ks: set[int], particles: bool = False) -> tuple[int, int] | None:
        """(first, last) token of ks without punctuation (with particles, also emphasizing words
        and particles: "také na akcie") at its edges, or None if the tokens in between are not
        all in ks (a discontinuous span) or nothing is left."""
        core = sorted(k for k in ks)
        while core and self.edge(core[0], particles):
            core.pop(0)
        while core and self.edge(core[-1], particles):
            core.pop()
        if not core or core[-1] - core[0] + 1 != len(core):
            return None
        return core[0], core[-1]

    def runs(self, ks: set[int]) -> list[tuple[int, int]]:
        out = []
        for k in sorted(ks):
            if out and out[-1][1] == k - 1:
                out[-1] = (out[-1][0], k)
            else:
                out.append((k, k))
        return out

    def span(self, a: int, b: int) -> tuple[int, int]:
        return self.toks[a]["start"], self.toks[b]["end"]


def _conj_chain(tree: Tree, k: int) -> list[int]:
    out, todo = [], [k]
    while todo:
        x = todo.pop(0)
        out.append(x)
        todo += [c for c in tree.kids[x] if tree.rel(c) == "conj"]
    return out


def members(toks: list[dict], extent: str) -> dict[str, list[tuple[int, int]]] | str:
    """label -> spans (character offsets in the sentence) for the five members, or why the
    sentence is not used (module docstring)."""
    try:
        tree = Tree(toks)
    except ValueError as e:
        return str(e)
    r = tree.root
    if not tree.predicate(r):
        return "the root is not a verbal or copular predicate"
    if any(tree.rel(c) == "cop" for c in tree.kids[r]) and \
            (toks[r]["upos"] not in NOMINAL or any(tree.rel(c) == "case" for c in tree.kids[r])):
        return "a copula with an adverbial or prepositional predicate (být as a full verb in school grammar)"
    if any(tree.rel(c) == "cop" for c in tree.kids[r]) and \
            any(tree.rel(c) == "nmod" and any(tree.rel(x) == "case" for x in tree.subtree(c)) for c in tree.kids[r]):
        return "a prepositional nmod of a nominal predicate (a přívlastek or a příslovečné určení of the clause)"
    for k, t in enumerate(toks):
        rel = t["deprel"]
        if rel in UNUSABLE or rel in SUB_RELS or rel == "parataxis":
            return f"relation {rel}"
        if rel == "acl" and tree.finite(k):
            return "a finite acl (a clause)"
        if rel == "conj" and t["head"] == r + 1:
            return "coordinated predicates"
        if rel == "xcomp" and not (t["head"] == r + 1 and toks[r]["lemma"] in MODAL
                                   and t["feats"].get("VerbForm") == "Inf"):
            return "an xcomp other than the infinitive of a modal or phase verb"
        if rel == "conj" and toks[t["head"] - 1]["deprel"] == "xcomp":
            return "coordinated infinitives"
    heads = {r} | {k for k in tree.kids[r] if tree.rel(k) == "xcomp"}
    pred = set(heads) | {c for h in heads for c in tree.kids[h] if tree.rel(c) in PRED_RELS}
    out: dict[str, list[tuple[int, int]]] = {lab: [] for lab in MEMBERS}
    out["přísudek"] = [tree.span(a, b) for a, b in tree.runs(pred)]
    for k, t in enumerate(toks):
        lab = MEMBER_RELS.get(t["deprel"])
        if lab is None or k in pred:
            continue
        if t["deprel"] == "advmod" and t["upos"] == "PART":
            continue
        if extent == "head_word":
            for m in _conj_chain(tree, k):
                if any(tree.rel(c) in MULTIWORD for c in tree.kids[m]):
                    return f"{toks[m]['form']!r} heads a multiword expression"
                out[lab].append(tree.span(m, m))
        else:
            p = tree.piece(tree.subtree(k), particles=True)
            if p is None:
                return f"the {lab} {t['form']!r} is not contiguous"
            out[lab].append(tree.span(*p))
    if extent == "full_phrase":       # a span inside another one of the same label is not listed
        for lab in MEMBERS:
            spans = sorted(set(out[lab]))
            out[lab] = [s for s in spans if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in spans)]
    return {lab: sorted(set(v)) for lab, v in out.items()}


def agreement(tree: Tree, h: int) -> dict | None:
    """Person, number and gender of a predicate as its unexpressed subject requires them: from
    the finite verb or the auxiliary / copula (jsem, bych, byl), an l-participle or passive
    participle without a person-marking auxiliary being 3rd person; None for a predicate whose
    subject features cannot be read (an infinitive, a nominal predicate without a copula)."""
    words = [c for c in tree.kids[h] if tree.rel(c) in ("aux", "aux:pass", "cop")]
    if tree.toks[h]["upos"] in ("VERB", "AUX") or tree.toks[h]["feats"].get("VerbForm") == "Part":
        words.append(h)          # a nominal predicate's own number is not the subject's ("jsme lidé")
    out: dict[str, str] = {}
    for k in words:
        f = tree.toks[k]["feats"]
        for x in ("Person", "Number"):
            if x in f and x not in out:
                out[x] = f[x]
        if f.get("VerbForm") == "Part" and "Gender" in f:
            out.setdefault("Gender", f["Gender"] + f.get("Animacy", ""))
    f = tree.toks[h]["feats"]
    if "Number" not in out or f.get("VerbForm") in ("Inf", "Conv") or f.get("Mood") == "Imp":
        return None
    out.setdefault("Person", "3")
    return out


def introduced(tree: Tree, h: int) -> bool:
    """A subordinate clause has a subordinating conjunction (mark) or begins with a relative or
    interrogative word (který, kde, co, proč); a clause without one ("…, nastal čas, říká") is
    reported speech, not a subordinate clause in school grammar."""
    if any(tree.rel(c) == "mark" for c in tree.kids[h]):
        return True
    first = min(k for k in tree.subtree(h) if tree.toks[k]["upos"] != "PUNCT")
    return any({"Rel", "Int"} & set(tree.toks[k]["feats"].get("PronType", "").split(","))      # "Int,Rel"
               for k in tree.subtree(h) if first <= k <= first + 1)


def clauses(toks: list[dict], requested=CLAUSES) -> dict[str, list[tuple[int, int]]] | str:
    """label -> spans of the main and subordinate clauses, or why the sentence is not used."""
    try:
        tree = Tree(toks)
    except ValueError as e:
        return str(e)
    r = tree.root
    if not tree.predicate(r):
        return "the root is not a verbal or copular predicate"
    for t in toks:
        if t["deprel"] in CLAUSE_UNUSABLE:
            return f"relation {t['deprel']}"
    kind = {r: "hlavní věta"}
    order, queue = [r], [r]
    while queue:                   # top down, so a head is classified before its dependents
        h = queue.pop(0)
        for c in tree.kids[h]:
            queue.append(c)
            rel = tree.rel(c)
            sub = rel in SUB_RELS or (rel == "acl" and tree.finite(c))
            own = rel == "conj" and h in kind and tree.predicate(c) and \
                any(tree.rel(x) in ("nsubj", "nsubj:pass", "csubj", "mark") for x in tree.kids[c])
            if rel == "conj" and h in kind and tree.predicate(c) and not own:
                # a coordinated predicate without its own subject: one clause (a multiple
                # predicate) only if it agrees with the head's predicate in person, number and
                # gender; otherwise its unexpressed subject is another one ("Petr zůstává doma
                # a večer mu zavolám"): a clause of its own
                a, b = agreement(tree, h), agreement(tree, c)
                if a is None or b is None:
                    return "a coordinated predicate whose subject cannot be determined"
                own = any(a[f] != b[f] for f in a if f in b)
            if not (sub or own):
                continue
            if sub and not tree.finite(c):
                return f"a non-finite {rel} (not a clause)"
            if sub and not introduced(tree, c):
                return f"a {rel} without a conjunction or a relative word (reported speech?)"
            kind[c] = "vedlejší věta" if sub else kind[h]
            order.append(c)
    order.sort()
    heads = set(kind)
    out: dict[str, list[tuple[int, int]]] = {lab: [] for lab in CLAUSES}
    for h in order:
        mine = tree.subtree(h, stop=frozenset(heads - {h}))
        p = tree.piece(mine)
        if p is None:
            if kind[h] in requested:
                return f"a {kind[h]} is not contiguous"
            continue
        out[kind[h]].append(tree.span(*p))
    return {lab: sorted(v) for lab, v in out.items()}


QUOTES = set('"„“”‚‘’\'»«:')


def analyse(toks: list[dict], plan: dict) -> dict[str, list[tuple[int, int]]] | str:
    labs = plan["constituents"]
    if any(t["form"] in QUOTES for t in toks):
        return "direct speech or a colon (a quoted clause is not a subordinate clause)"
    if any(t["feats"].get("Abbr") == "Yes" for t in toks):
        return "an abbreviation (its period is a separate token: spans would cut it off)"
    if all(lab in CLAUSES for lab in labs):
        res = clauses(toks, labs)
    elif all(lab in MEMBERS for lab in labs):
        res = members(toks, plan["extent"])
    else:
        return "members and clauses in one request"
    if isinstance(res, str):
        return res
    return {lab: res[lab] for lab in labs}


def n_clauses(toks: list[dict]) -> int:
    res = clauses(toks, ())
    return 0 if isinstance(res, str) else sum(len(v) for v in res.values())


# ----------------------------------------------------------------------------- the request

PLURAL = {"podmět": "podměty", "přísudek": "přísudky", "předmět": "předměty",
          "příslovečné určení": "příslovečná určení", "přívlastek": "přívlastky",
          "hlavní věta": "hlavní věty", "vedlejší věta": "vedlejší věty"}


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " a " + xs[-1]


def describe(plan: dict) -> str:
    labs, v = plan["constituents"], plan.get("v", 0)
    names = [PLURAL[x] for x in labs]
    if labs[0] in CLAUSES:
        # neutral: the input may be a simple sentence (the empty request), so no "souvětí"
        head = [f"Vypiš všechny {_join(names)} v následujícím textu, každou v přesném znění.",
                f"Najdi v textu {_join(names)} a vypiš je přesně tak, jak jsou napsány."][v % 2]
        rules = ["Oddělovací čárky ani koncová interpunkce k větám nepatří.",
                 "Slovesa se stejným podmětem spojená do několikanásobného přísudku tvoří jednu větu; "
                 "sloveso s jiným, i nevyjádřeným podmětem tvoří větu samostatnou."]
        if "vedlejší věta" in labs:
            rules.append("Spojovací výraz (že, když, aby, který …, i s předložkou: o kterém) je součástí "
                         "vedlejší věty; vedlejší věta, která je uvnitř jiné vedlejší věty nebo na ni navazuje, "
                         "se uvádí zvlášť a z té druhé se vynechá.")
        if "hlavní věta" in labs:
            rules.append("Souřadicí spojka (a, ale, nebo …) patří k větě, kterou uvozuje; hlavní věta je to, co "
                         "zbude po vynechání vedlejších vět.")
        return " ".join([head] + rules)
    head = [f"Proveď větný rozbor této věty a vypiš z ní všechny {_join(names)}.",
            f"Najdi ve větě {_join(names)} a vypiš je přesně tak, jak jsou napsány v textu."][v % 2]
    rules = []
    nonpred = [PLURAL[x] for x in labs if x != "přísudek"]
    if nonpred:
        if plan["extent"] == "full_phrase":
            prep = ", i s předložkou a" if set(labs) - {"podmět", "přísudek"} else " i"
            rules.append(f"{_join(nonpred).capitalize()} uváděj celé{prep} se slovy, která je "
                         "rozvíjejí; několikanásobný člen uveď jako jeden celek i se spojkou. Člen, který je "
                         "součástí jiného členu stejného druhu, neuváděj zvlášť. Částice a interpunkce na "
                         "začátku nebo konci členu (také, jen, i) k němu nepatří.")
        else:
            rules.append(f"U členů ({_join(nonpred)}) uveď jen jejich řídící slovo, bez předložky a bez "
                         "rozvíjejících slov; u několikanásobného členu řídící slovo každé jeho části.")
    if "podmět" in labs:
        rules.append("Nevyjádřený podmět neuváděj.")
    if "přísudek" in labs:
        rules.append("Přísudek uveď i s pomocným slovesem (jsem, byl, by, bude), se sponou „být“ u jmenného "
                     "přísudku a se zvratným „se“ nebo „si“, které k slovesu patří; u způsobového nebo fázového "
                     "slovesa (může, musí, začal) i s infinitivem. Části přísudku, které ve větě nestojí vedle "
                     "sebe, uveď každou zvlášť.")
    if "předmět" in labs or "příslovečné určení" in labs:
        rules.append("Za předmět považuj doplnění, které si sloveso nebo přídavné jméno vyžaduje (čekat na "
                     "někoho, bát se něčeho), i předložkové; údaje o místě, čase, způsobu, míře a příčině jsou "
                     "příslovečná určení.")
    if "příslovečné určení" in labs:
        rules.append("Částice (např. jen, i, také, asi) mezi příslovečná určení nepočítej.")
    if "přívlastek" in labs:
        rules.append("Přívlastky hledej i uvnitř jiných členů; patří k nim i zájmena jako „ten“ nebo „můj“ a "
                     "číslovky jako „dva“, které rozvíjejí podstatné jméno.")
    rules.append("Člen, který ve větě není, neuváděj.")
    return " ".join([head] + rules)


# ----------------------------------------------------------------------------- sampler and target

MEMBER_SETS = (("podmět", "přísudek"), ("podmět", "přísudek", "předmět"), ("podmět",), ("přísudek",),
               ("předmět",), ("příslovečné určení",), ("přívlastek",), ("předmět", "příslovečné určení"),
               ("podmět", "přísudek", "příslovečné určení"))
CLAUSE_SETS = (("vedlejší věta",), ("hlavní věta", "vedlejší věta"), ("hlavní věta",))


def _sentence_tokens(doc: dict, span: tuple[int, int], sentences=ud.sentences) -> list[dict] | None:
    toks = _tokens_in(doc, span, sentences)
    if toks is None or any("deprel" not in t or t["head"] < 0 for t in toks):
        return None
    return toks


class UdSyntaxSentences(DetSampler):
    """morph.syntax_constituents: one UD sentence and a plan (module docstring). Spec `kinds`
    weights members / clauses (default 2 : 1), `empty_share` (default 0.12) the share of requests
    with no answer at all (an unexpressed subject, no subordinate clause), `tries` (default 15)
    the sentences tried per document. Clause requests with an answer use sentences of at least two
    clauses (a main clause alone would be the whole sentence); the empty clause request asks a
    simple sentence for its subordinate clauses."""
    name = "ud_syntax_sentences"
    version = "1"
    SUPPORTED = {"extent": EXTENTS}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        tid = task["id"]
        rng = ctx.rng(tid, "syntax", doc["id"])
        kinds = spec.get("kinds") or {"members": 2, "clauses": 1}
        kind = rng.choices(list(kinds), weights=[float(x) for x in kinds.values()])[0]
        empty = rng.random() < float(spec.get("empty_share", 0.12))
        sets = MEMBER_SETS if kind == "members" else CLAUSE_SETS
        lo, hi = spec["length_words"]
        order = list(range(len(sents)))
        rng.shuffle(order)
        for k in order[:int(spec.get("tries", 15))]:
            span, sent = sents[k]
            if not _usable(sent) or "\n" in doc["text"][span[0]:span[1]]:
                continue
            if not lo <= sum(1 for t in sent["tokens"] if t["upos"] != "PUNCT") <= hi:
                continue
            toks = _sentence_tokens(doc, span)
            if not toks:
                continue
            extent = params.get("extent", "full_phrase")
            cands = list(sets)
            rng.shuffle(cands)
            for labs in cands:
                plan = {"constituents": list(labs),
                        "extent": extent if kind == "members" and labs != ("přísudek",) else "full_phrase",
                        "v": int(rng.random() * 2)}
                res = analyse(toks, plan)
                if isinstance(res, str):
                    continue                      # unusable for this request (another may fit)
                n = sum(len(v) for v in res.values())
                if (n == 0) != empty:
                    continue
                if kind == "clauses" and (empty and labs != ("vedlejší věta",) or not empty and n_clauses(toks) < 2):
                    continue                      # a main clause alone is the whole sentence
                return self._instance(ctx, task, params, plan, doc, span, stratum)
        return None

    def _instance(self, ctx, task, params, plan, doc, span, stratum):
        params = dict(params, constituents=plan["constituents"], extent=plan["extent"])
        inp = {"text": doc["text"][span[0]:span[1]], "command": describe(plan), "plan": json.dumps(plan, ensure_ascii=False)}
        derived = [{"field": "command", "kind": "given",
                    "rule": "the Czech request derived in code from the plan (czech_gen.det.syntax.describe)"},
                   {"field": "plan", "kind": "given",
                    "rule": "the requested constituents sampled in code (JSON); the request and the target follow from it"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


@rechecked
class UdSyntaxSpans(LocalGenerator):
    """spans: the requested constituents from the treebank dependencies of the source sentence."""
    name = "ud_syntax_spans"
    version = "1"
    method = "annotation"
    tools = {"ud_czech": ud.version()}

    def target(self, instance):
        main = instance["sources"][0]
        toks = _sentence_tokens(self.pool.get(main["doc_id"]), (main["start"], main["end"]))
        if toks is None:
            raise Reject("the UD annotation does not cover the input")
        try:
            plan = json.loads(instance["input"]["plan"])
            res = analyse(toks, plan)
        except (KeyError, ValueError) as e:
            raise Reject(f"the plan: {e}") from e
        if isinstance(res, str):
            raise Reject(res)
        text = instance["input"]["text"]
        spans = sorted(({"start": a, "end": b, "text": text[a:b], "label": lab}
                        for lab, v in res.items() for a, b in v),
                       key=lambda s: (s["start"], -s["end"], plan["constituents"].index(s["label"])))
        return {"spans": spans, "label_set": list(plan["constituents"])}

    def validate(self, rec, target):
        p = []
        try:
            plan = json.loads(rec["input"]["plan"])
        except (KeyError, ValueError) as e:
            return [f"the plan: {e}"]
        par = rec["parameters"]
        if plan.get("constituents") != par.get("constituents") or plan.get("extent") != par.get("extent"):
            p.append("the plan differs from the parameters")
        if any(lab not in LABELS for lab in plan.get("constituents", [])):
            p.append("an unknown constituent")
        if describe(plan) != rec["input"].get("command"):
            p.append("the command is not the one the plan gives")
        text = rec["input"]["text"]
        p += [f"span {s['text']!r} is not the input at its offsets" for s in target["spans"]
              if text[s["start"]:s["end"]] != s["text"]]
        return p


SAMPLERS = [UdSyntaxSentences()]
GENERATORS = [UdSyntaxSpans]
TASKS = {"morph.syntax_constituents": ("ud_syntax_sentences", "ud_syntax_spans")}
