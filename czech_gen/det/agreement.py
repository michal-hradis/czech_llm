"""Agreement-preserving transformation (morph.agreement_transform, #28/#34): the agreement chain
of a passage read from its UD annotation, and the deterministic route `ud_gold`.

The task rewrites a passage to another gender, number or tense of one referent and changes every
word that agrees with it, nothing else. This module finds, in a UD-annotated passage (the manual
annotation of the UD Czech treebanks, or the stored UDPipe annotation of #52), the words whose
form carries the category for that referent (the *chain*), or says why the passage is unsuitable:

* **gender** (masc->fem, fem->masc) of a first-person singular narrator. A narrator clause is a
  predicate with a first-person singular auxiliary or copula (jsem, bych) or the subject "já";
  its chain words are the predicate, its auxiliaries and copula (byl jsem pozván, byl jsem
  unavený), predicative complements (xcomp) and coordinated predicates without their own subject
  (přišel jsem a sedl si), when they carry gender in the nominative singular (l-participles,
  passive participles, adjectives including the short forms rád / sám). Not used: a nominal
  predicate (jsem učitel: a lexical change), any other nominative word depending on a narrator
  predicate or on "já" (an apposition "já, malá holka"), a speaker named by a verb of saying
  (unmarked direct speech of news interviews: "..., říká Ivanov"), mixed genders, neuter.
* **number** (sg->pl, pl->sg) of a third-person subject: a masculine animate common noun as the
  subject (student, soused). Its chain is every occurrence of that noun in the passage (any case)
  with its agreeing modifiers (amod, det), the predicates it is the subject of, their
  auxiliaries and copula, coordinated predicates without their own subject, predicative
  adjectives, and later participles without a subject that agree with it in gender and number.
  Not used: a second subject of the same number, a relative or other pronominal subject, a
  present-tense predicate without a subject (possibly impersonal), a nominal predicate,
  quantifying words (každý, sám, jeden, oba, všichni, numerals).
* **tense** (past->present) of every past-tense verb: l-participles and past forms of být
  (auxiliary of the passive, copula), all of imperfective verbs only (a perfective verb has no
  present tense with the same meaning; the aspect is the lemma's aspect in the UD treebanks), the
  first- and second-person auxiliary disappearing (šel jsem -> jdu). Not used: conditionals,
  complement clauses (relative tense of reported speech: řekl, že byl), past time adverbs
  (včera, loni, tehdy, ...), a past perfect or future form.

Every passage also has: 1-5 consecutive usable sentences of one paragraph, no quotation marks or
dialogue dashes (other speakers' direct speech), at least two chain words.

**Route ud_gold** (this module, deterministic): gender only, on UD treebank passages. Each chain
word gets the form of the same lemma, part of speech and features with the other gender, taken
from the forms attested in all UD Czech treebanks (a lexicon of lemma + UPOS + features -> form;
MorfFlex is not installed); the passage is used only when every needed form is attested at least
twice with one form (95 %). Validation recomputes the chain and the forms from the treebank.
A share of the instances (`unchanged_share`, default 0.07) asks for the gender the narrator
already has (the catalogue's edge case): the target is the input.

The teacher route (czech_gen.teacher_ext.agreement_transform) uses the same chains for gender
passages the lexicon cannot inflect and for number and tense, and checks the teacher's text by
re-parsing it with UDPipe.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .common import DetSampler, configured_values
from .morphology import _tokens_in, _usable

VERSION = "2"
CATEGORY_OF = {"masc->fem": "gender", "fem->masc": "gender", "sg->pl": "number", "pl->sg": "number",
               "past->present": "tense"}
# direction -> (UD feature, source value, target value)
DIRECTION = {"masc->fem": ("Gender", "Masc", "Fem"), "fem->masc": ("Gender", "Fem", "Masc"),
             "sg->pl": ("Number", "Sing", "Plur"), "pl->sg": ("Number", "Plur", "Sing"),
             "past->present": ("Tense", "Past", "Pres")}
OPPOSITE = {"masc->fem": "fem->masc", "fem->masc": "masc->fem", "sg->pl": "pl->sg", "pl->sg": "sg->pl"}
# what the instruction asks to keep (the catalogue's `keep`, always the meaning); the word order is
# kept by every target (the check aligns the words one to one)
KEEP = {"gender": ["tense", "person", "meaning", "word_order"], "number": ["tense", "person", "meaning", "word_order"],
        "tense": ["person", "meaning", "word_order"]}
DIRECT_SPEECH = re.compile(r"[„“”\"«»]|(?:^|\n)\s*[-–—]")
QUANTIFIERS = {"každý", "sám", "jeden", "jediný", "oba", "všechen", "dva", "tři", "čtyři", "žádný", "některý",
               "mnohý", "několik"}
PAST_ADVERBS = {"včera", "předevčírem", "loni", "předloni", "tehdy", "kdysi", "dříve", "minulý", "nedávno",
                "zítra", "pozítří", "příští", "letos"}
# verbs of saying: "..., říká Ivanov" attributes unmarked first-person speech to a named speaker,
# whose gender the instruction would contradict
SAYING = {"říci", "říct", "říkat", "uvést", "uvádět", "dodat", "dodávat", "prohlásit", "prohlašovat", "tvrdit",
          "konstatovat", "zdůraznit", "zdůrazňovat", "poznamenat", "vysvětlit", "vysvětlovat", "sdělit", "napsat",
          "odpovědět", "připomenout", "upozornit", "mínit", "soudit", "doplnit", "podotknout", "svěřit"}
MIN_ATTESTED = 2
MIN_SHARE = 0.95


def vals(feats: dict, key: str) -> set[str]:
    """The values of a feature (UD 2.5 tool output may list several: Gender=Fem,Neut)."""
    v = feats.get(key)
    return set(v.split(",")) if v else set()


# ----------------------------------------------------------------------------- lexicon

_LEX: dict = {}


def lexicon() -> tuple[dict, dict, dict]:
    """From all UD Czech treebanks: (lemma, UPOS, sorted features) -> Counter of lower-case forms,
    verb lemma -> the set of its Aspect values, and lower-case form -> its readings
    {(lemma, UPOS, sorted features)}."""
    if "lex" not in _LEX:
        forms: dict = defaultdict(Counter)
        aspect: dict = defaultdict(set)
        readings: dict = defaultdict(set)
        for path in sorted(ud.UD_DIR.glob("UD_Czech-*/*.conllu")):
            for s in ud.read_conllu(path).values():
                for t in s["tokens"]:
                    key = (t["lemma"], t["upos"], tuple(sorted(t["feats"].items())))
                    forms[key][t["form"].lower()] += 1
                    readings[t["form"].lower()].add(key)
                    if t["upos"] == "VERB" and t["feats"].get("Aspect"):
                        aspect[t["lemma"]].add(t["feats"]["Aspect"])
        _LEX["lex"] = (dict(forms), dict(aspect), dict(readings))
    return _LEX["lex"]


def readings(form: str) -> set:
    """The (lemma, UPOS, features) readings of a form in the UD treebanks."""
    return lexicon()[2].get(form.lower(), set())


def imperfective(lemma: str) -> bool:
    return lexicon()[1].get(lemma) == {"Imp"}


def gender_form(tok: dict, to: str) -> str | None:
    """The attested form of the token's lemma with the other gender (features otherwise equal),
    if one form has at least MIN_ATTESTED attestations and MIN_SHARE of them."""
    f = dict(tok["feats"])
    f["Gender"] = to
    f.pop("Animacy", None)
    keys = [f] if to == "Fem" else [f, {**f, "Animacy": "Anim"}, {**f, "Animacy": "Inan"}]
    c: Counter = Counter()
    for k in keys:
        c.update(lexicon()[0].get((tok["lemma"], tok["upos"], tuple(sorted(k.items()))), {}))
    if not c:
        return None
    form, n = c.most_common(1)[0]
    if n < MIN_ATTESTED or n / sum(c.values()) < MIN_SHARE:
        return None
    return form[:1].upper() + form[1:] if tok["form"][:1].isupper() else form


# ----------------------------------------------------------------------------- passage tokens

def passage_tokens(doc: dict, span: tuple[int, int], sentences=ud.sentences) -> list[dict] | None:
    """The tokens of the sentences inside span (offsets relative to the span), each with its
    sentence index `sent`, its index `i` and the index of its head `h` (None for the root)."""
    sents = [s for (a, b), s in (sentences(doc) or []) if a >= span[0] and b <= span[1]]
    toks = _tokens_in(doc, span, sentences)
    if toks is None or len(toks) != sum(len(s["tokens"]) for s in sents):
        return None
    out, base = [], 0
    for si, s in enumerate(sents):
        n = len(s["tokens"])
        for j in range(n):
            t = dict(toks[base + j])
            h = t.get("head") or 0
            t.update(sent=si, i=base + j, h=base + h - 1 if 0 < h <= n else None)
            t.setdefault("udeprel", (t.get("deprel") or "").split(":")[0])
            out.append(t)
        base += n
    return out


def _children(toks: list[dict]) -> dict:
    kids = defaultdict(list)
    for t in toks:
        if t["h"] is not None:
            kids[t["h"]].append(t)
    return kids


def _first_sg(t: dict) -> bool:
    return "1" in vals(t["feats"], "Person") and vals(t["feats"], "Number") == {"Sing"}


def _gendered(t: dict) -> bool:
    f = t["feats"]
    return bool(vals(f, "Gender")) and "Sing" in vals(f, "Number") and \
        (f.get("VerbForm") == "Part" or t["upos"] == "ADJ" or t["lemma"] == "sám") and \
        vals(f, "Case") <= {"Nom"}


# ----------------------------------------------------------------------------- chains

def narrator_chain(toks: list[dict]) -> tuple[dict | None, str]:
    """Gender of a first-person singular narrator: ({value, chain: [token index]}, "") or
    (None, reason)."""
    kids = _children(toks)
    preds, seen = [], set()
    for p in toks:
        ks = kids[p["i"]]
        subj = [k for k in ks if k["udeprel"] in ("nsubj", "csubj")]
        if any(k["udeprel"] in ("aux", "cop") and _first_sg(k) for k in ks) or any(k["lemma"] == "já" for k in subj):
            if subj and not all(k["lemma"] == "já" for k in subj):
                return None, "a first-person auxiliary with another subject"
            preds.append(p)
    queue = list(preds)
    while queue:                                    # coordinated predicates sharing the subject
        p = queue.pop()
        if p["i"] in seen:
            continue
        seen.add(p["i"])
        for k in kids[p["i"]]:
            if k["udeprel"] == "conj" and k["i"] not in seen and \
                    not any(x["udeprel"] in ("nsubj", "csubj", "aux", "cop") for x in kids[k["i"]]) and \
                    (k["feats"].get("VerbForm") == "Part" or k["upos"] == "ADJ"):
                preds.append(k)
                queue.append(k)
    if not preds:
        return None, "no first-person singular narrator"
    chain = set()
    for p in {p["i"]: p for p in preds}.values():
        if p["upos"] in ("NOUN", "PROPN", "PRON", "DET", "NUM") and p["lemma"] != "sám":
            return None, "a nominal predicate of the narrator"
        members = [p] + [k for k in kids[p["i"]] if k["deprel"] in ("aux", "aux:pass", "cop", "xcomp")]
        for m in members:
            if m["udeprel"] == "xcomp" and m["upos"] in ("NOUN", "PROPN", "PRON", "NUM"):
                return None, "a nominal complement of the narrator"
            if _gendered(m):
                chain.add(m["i"])
        for k in kids[p["i"]]:
            if k in members or k["udeprel"] in ("nsubj", "conj", "punct"):
                continue
            if vals(k["feats"], "Case") == {"Nom"} and (vals(k["feats"], "Gender") or k["upos"] in ("ADJ", "DET")):
                return None, f"another nominative word of a narrator clause ({k['form']})"
    for t in toks:
        if t["lemma"] == "já" and any(k["udeprel"] not in ("punct", "case", "cc") for k in kids[t["i"]]):
            return None, "a word depending on 'já' (apposition)"
        if t["lemma"] in SAYING and any(k["udeprel"] == "nsubj" and k["lemma"] != "já" for k in kids[t["i"]]):
            return None, "a speaker named by a verb of saying (unmarked direct speech)"
    genders = {g for i in chain for g in vals(toks[i]["feats"], "Gender")}
    if len(genders) != 1 or genders & {"Neut"}:
        return None, "mixed or neuter gender of the narrator"
    return {"value": genders.pop(), "chain": sorted(chain)}, ""


def subject_chain(toks: list[dict]) -> tuple[dict | None, str]:
    """Number of a third-person masculine animate subject noun: ({value, lemma, chain}, "") or
    (None, reason)."""
    kids = _children(toks)
    subjects = [t for t in toks if t["udeprel"] == "nsubj"]
    nouns = [t for t in subjects if t["upos"] == "NOUN" and vals(t["feats"], "Animacy") == {"Anim"}
             and vals(t["feats"], "Gender") == {"Masc"} and len(vals(t["feats"], "Number")) == 1]
    if not nouns:
        return None, "no masculine animate subject noun"
    lemma, number = nouns[0]["lemma"], vals(nouns[0]["feats"], "Number").pop()
    if number not in ("Sing", "Plur"):
        return None, "dual number"
    for t in subjects:
        if t["lemma"] == lemma and t["upos"] == "NOUN":
            if vals(t["feats"], "Number") != {number}:
                return None, "the subject noun in both numbers"
            continue
        if t["upos"] == "PRON" and (t["feats"].get("PronType") in ("Rel", "Int") or t["lemma"] in ("který", "jenž")):
            return None, "a relative or interrogative subject"
        if number in vals(t["feats"], "Number") or not vals(t["feats"], "Number"):
            return None, f"another subject of the same number ({t['form']})"
    if any(t["lemma"] in QUANTIFIERS or t["upos"] == "NUM" for t in toks):
        return None, "a quantifying word"
    # coordinated subjects (studenti a učitelé přišli): the predicate agrees with the coordination
    if any(t["udeprel"] == "conj" and t["h"] is not None and toks[t["h"]]["udeprel"] == "nsubj" for t in toks):
        return None, "a coordinated subject"
    chain = set()
    preds = []
    for t in toks:
        if t["lemma"] == lemma and t["upos"] == "NOUN":
            if vals(t["feats"], "Number") != {number}:
                return None, "the noun in both numbers"
            # a capital inside a sentence is a title (Nezávislý Hlasatel); a noun with a name
            # (ministr Günter Rexrodt, mistr světa Lewis Hamilton) is a named
            # person: in the plural the name would be wrong, and another occurrence with another
            # name (s ministrem ... Vladimírem Dlouhým) is another person
            near = [x for x in toks[max(0, t["i"] - 1): t["i"] + 4] if x["sent"] == t["sent"]]
            if (t["form"][:1].isupper() and t["i"] > 0 and toks[t["i"] - 1]["sent"] == t["sent"]) or \
                    any(x["upos"] == "PROPN" for x in near) or \
                    any(k["upos"] == "PROPN" for k in kids[t["i"]]) or \
                    (t["h"] is not None and toks[t["h"]]["upos"] == "PROPN" and t["udeprel"] in ("appos", "nmod", "flat")):
                return None, "a subject noun with a name (a named person)"
            chain.add(t["i"])
            for k in kids[t["i"]]:
                if k["udeprel"] in ("amod", "det") and number in vals(k["feats"], "Number"):
                    chain.add(k["i"])
            if t["udeprel"] == "nsubj" and t["h"] is not None:
                preds.append(toks[t["h"]])
    queue = list(preds)
    seen = set()
    while queue:
        p = queue.pop()
        if p["i"] in seen:
            continue
        seen.add(p["i"])
        for k in kids[p["i"]]:
            if k["udeprel"] == "conj" and not any(x["udeprel"] in ("nsubj", "csubj") for x in kids[k["i"]]) and \
                    k["upos"] in ("VERB", "ADJ", "AUX"):
                preds.append(k)
                queue.append(k)
    gender = "Masc"
    for t in toks:          # later participles without a subject, agreeing with the noun
        if t["i"] in seen or t["upos"] != "VERB" or any(k["udeprel"] in ("nsubj", "csubj") for k in kids[t["i"]]):
            continue
        f = t["feats"]
        if vals(f, "Number") == {number} and "3" in vals(f, "Person") and f.get("VerbForm") == "Fin":
            return None, "a present-tense predicate without a subject (possibly impersonal)"
        if f.get("VerbForm") == "Part" and f.get("Voice") == "Act" and vals(f, "Number") == {number} and \
                gender in vals(f, "Gender") and \
                not any(k["udeprel"] == "aux" and vals(k["feats"], "Person") & {"1", "2"} for k in kids[t["i"]]):
            if t["sent"] >= min(toks[i]["sent"] for i in chain):
                preds.append(t)
                seen.add(t["i"])
    for p in {p["i"]: p for p in preds}.values():
        if p["upos"] in ("NOUN", "PROPN", "PRON", "NUM"):
            return None, "a nominal predicate"
        for m in [p] + [k for k in kids[p["i"]] if k["deprel"] in ("aux", "aux:pass", "cop", "xcomp")]:
            if m["udeprel"] == "xcomp" and m["upos"] not in ("ADJ",):
                continue
            if number in vals(m["feats"], "Number") and m["upos"] in ("VERB", "AUX", "ADJ"):
                chain.add(m["i"])
    pron, why = _subject_pronouns(toks, kids, lemma, number)
    if pron is None:
        return None, why
    chain |= pron
    if len(chain) < 3:
        return None, "the number is marked on fewer than three words"
    return {"value": number, "lemma": lemma, "chain": sorted(chain)}, ""


def _third_person(t: dict, number: str) -> str | None:
    """'prs' for a 3rd person personal pronoun (on, mu, jim; not reflexive) and 'poss' for a
    possessive one (jeho, jejich) that could refer to a masculine noun of `number`; else None."""
    f = t["feats"]
    if t["upos"] not in ("PRON", "DET") or f.get("PronType") != "Prs" or f.get("Reflex") == "Yes":
        return None
    if f.get("Poss") == "Yes":
        if vals(f, "Number[psor]") == {number} and (not vals(f, "Gender[psor]") or "Masc" in vals(f, "Gender[psor]")):
            return "poss"
        return None
    if "3" in vals(f, "Person") and number in vals(f, "Number") and \
            (not vals(f, "Gender") or "Masc" in vals(f, "Gender")):
        return "prs"
    return None


def _subject_pronouns(toks, kids, lemma, number) -> tuple[set | None, str]:
    """Indices of the 3rd person pronouns referring to the subject noun (they change with it), or
    (None, reason) when a reference is not certain: a pronoun before the noun's first mention, a
    pronoun with another possible antecedent before it (a noun of the same number other than the
    subject noun; dative and possessive pronouns cover neuter and inanimate nouns too), or a
    relative clause on the subject noun (jenž, jejichž)."""
    first = min((t["i"] for t in toks if t["lemma"] == lemma and t["upos"] == "NOUN"), default=None)
    out = set()
    for t in toks:
        if t["upos"] == "PRON" and t["feats"].get("PronType") == "Rel" or t["lemma"] in ("jenž", "jehož", "jejíž", "jejichž"):
            h = t["h"]
            while h is not None and toks[h]["udeprel"] != "acl":
                h = toks[h]["h"]
            if h is not None and toks[h]["h"] is not None and toks[toks[h]["h"]]["lemma"] == lemma:
                return None, "a relative clause on the subject noun"
        if _third_person(t, number) is None:
            continue
        if first is None or t["i"] < first:
            return None, f"a pronoun before the subject noun ({t['form']})"
        for o in toks[:t["i"]]:
            if o["upos"] in ("NOUN", "PROPN") and o["lemma"] != lemma and number in vals(o["feats"], "Number"):
                return None, f"a pronoun with another possible antecedent ({t['form']}: {o['form']})"
        out.add(t["i"])
    return out, ""


def past_chain(toks: list[dict]) -> tuple[dict | None, str]:
    """The past-tense verbs of a passage, all imperfective: ({value: Past, chain}, "") or
    (None, reason); a passage in the present tense only gives ({value: Pres, chain: []})."""
    kids = _children(toks)
    chain, present = [], 0
    for t in toks:
        f = t["feats"]
        if t["lemma"] in PAST_ADVERBS:
            return None, f"a time adverb ({t['form']})"
        if f.get("Mood") == "Cnd" or t["lemma"] in ("by", "aby", "kdyby"):
            return None, "a conditional"
        if t["udeprel"] in ("ccomp", "csubj"):
            return None, "a complement clause (relative tense)"
        if f.get("Tense") == "Fut" or (t["lemma"] == "být" and f.get("Tense") == "Fut"):
            return None, "a future form"
        if t["upos"] not in ("VERB", "AUX"):
            continue
        if f.get("Tense") == "Past" and f.get("VerbForm") == "Part" and f.get("Voice", "Act") == "Act":
            if t["upos"] == "VERB" and not imperfective(t["lemma"]):
                return None, f"a perfective or unknown-aspect verb ({t['form']})"
            if t["upos"] == "AUX" and t["lemma"] != "být":
                return None, "a past form of a modal auxiliary"
            if t["upos"] == "AUX" and t["deprel"] == "aux":
                return None, "a past perfect (byl jsem šel)"
            chain.append(t["i"])
        elif f.get("Tense") == "Pres" and f.get("VerbForm") == "Fin" and t["deprel"] != "aux":
            present += 1
    if chain:
        persons = {}
        for i in chain:
            pn = verb_person(toks, kids, i)
            if pn is None:
                return None, f"the person of „{toks[i]['form']}“ is not certain"
            persons[i] = pn
        return {"value": "Past", "chain": chain, "persons": persons}, ""
    if present >= 2:
        return {"value": "Pres", "chain": []}, ""
    return None, "no past-tense verb"


def verb_person(toks: list[dict], kids: dict, i: int, depth: int = 0) -> tuple[str, str] | None:
    """(Person, Number) the present-tense form of the past verb toks[i] must have, or None if not
    certain. A copula or passive být takes its predicate's. Then: a 1st/2nd person auxiliary
    (jsem seděl: 1st), a personal pronoun subject (my plnili: 1st plural), any other subject (3rd),
    a conjunct without its own subject or auxiliary takes its first conjunct's (jsem seděl a četl),
    otherwise the 3rd person (pro-drop: 1st and 2nd need the auxiliary). The auxiliary and the
    subject must agree; a polite plural auxiliary with a singular participle (vy jste byl) is
    not certain."""
    t = toks[i]
    if depth > 5:
        return None
    if t["udeprel"] in ("cop", "aux") and t["h"] is not None:
        # the person from the predicate, the number from the form itself (byly součástí: plural)
        pn = verb_person(toks, kids, t["h"], depth + 1)
        own = vals(t["feats"], "Number")
        if pn is None or len(own) != 1:
            return None
        return pn[0], next(iter(own))
    own_num = vals(t["feats"], "Number")
    aux = [k for k in kids[i] if k["udeprel"] == "aux" and k["lemma"] == "být" and k["i"] != i and
           k["feats"].get("Tense") == "Pres"]
    subj = [k for k in kids[i] if k["udeprel"] == "nsubj"]
    person = None
    if aux:
        ps, ns = vals(aux[0]["feats"], "Person"), vals(aux[0]["feats"], "Number")
        if len(ps) != 1 or len(ns) != 1:
            return None
        person, num = ps.pop(), ns.pop()
        if own_num and num not in own_num:
            return None
    if subj:
        s = subj[0]
        sp = vals(s["feats"], "Person") if s["upos"] == "PRON" and s["feats"].get("PronType") == "Prs" else {"3"}
        if len(sp) != 1:
            return None
        sp = sp.pop()
        if person is not None and sp != person:
            return None
        person = sp
    if person is None and t["udeprel"] == "conj" and t["h"] is not None and not subj:
        return verb_person(toks, kids, t["h"], depth + 1)
    if person is None:
        if any(k["udeprel"] in ("csubj", "expl") for k in kids[i]):
            return None
        person = "3"
    if len(own_num) != 1:
        return None
    return person, next(iter(own_num))


ANALYZE = {"gender": narrator_chain, "number": subject_chain, "tense": past_chain}


def runs(doc: dict, sents: list, spec: dict, rng) -> list[tuple[int, int]]:
    """Spans of 1-5 (spec `sentences`) consecutive usable sentences of one paragraph within
    length_words, without direct speech, in a seeded order."""
    lo, hi = spec["length_words"]
    smin, smax = spec.get("sentences", [1, 5])
    counts = [sum(1 for t in s["tokens"] if t["upos"] != "PUNCT") if _usable(s) else None for _, s in sents]
    out = []
    for k in range(len(sents)):
        nw = 0
        for j in range(k, min(len(sents), k + smax)):
            if counts[j] is None:
                break
            nw += counts[j]
            if nw > hi:
                break
            text = doc["text"][sents[k][0][0]:sents[j][0][1]]
            if "\n\n" in text or DIRECT_SPEECH.search(text):
                break
            if nw >= lo and j - k + 1 >= smin:
                out.append((sents[k][0][0], sents[j][0][1]))
    rng.shuffle(out)
    return out


def chain_offsets(toks: list[dict], chain: list[int]) -> list[list]:
    return [[toks[i]["start"], toks[i]["end"], toks[i]["form"]] for i in chain]


def gender_plan(toks: list[dict], a: dict) -> list[dict] | None:
    """The edits of the deterministic route, or None if a form is not attested unambiguously."""
    to = "Fem" if a["value"] == "Masc" else "Masc"
    edits = []
    for i in a["chain"]:
        t = toks[i]
        form = gender_form(t, to)
        if form is None or form == t["form"]:
            return None
        edits.append({"start": t["start"], "end": t["end"], "original": t["form"], "replacement": form})
    return edits


def apply(text: str, edits: list[dict]) -> str:
    out, cur = [], 0
    for e in sorted(edits, key=lambda e: e["start"]):
        out.append(text[cur:e["start"]] + e["replacement"])
        cur = e["end"]
    return "".join(out) + text[cur:]


def instance(ctx, task, spec, doc, stratum, span, params, toks, cat, direction, a, construction, sampler,
             route, extra=None):
    text = doc["text"][span[0]:span[1]]
    params.update({"category": cat, "direction": direction, "keep": list(KEEP[cat]), "scope": "whole_text"})
    if cat == "number":
        params["referent"] = a["lemma"]
    else:
        params.pop("referent", None)
    persons = {}
    if a.get("persons"):     # tense: the person and number each changed verb must keep
        persons = {"persons": [[toks[i]["start"], toks[i]["end"], p, n] for i, (p, n) in sorted(a["persons"].items())]}
    strata = {**stratum, "construction": construction, "route": route,
              "agreement": {"value": a["value"], "chain": chain_offsets(toks, a["chain"]), **persons,
                            **({"lemma": a["lemma"]} if cat == "number" else {}), **(extra or {})}}
    return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                         sources=[source_ref(doc, span, "main", "text")], sampler=sampler.info(), seed=ctx.seed,
                         strata=strata)


def _direction_for(value: str, cat: str, unchanged: bool) -> str:
    feat_dirs = [d for d, c in CATEGORY_OF.items() if c == cat]
    d = next(d for d in feat_dirs if DIRECTION[d][1] == value) if not unchanged else \
        next(d for d in feat_dirs if DIRECTION[d][2] == value)
    return d


# ----------------------------------------------------------------------------- route ud_gold

class AgreementUdPassages(DetSampler):
    """Gender of a first-person narrator in UD treebank passages whose every chain word has an
    attested form of the other gender (route ud_gold)."""
    name = "agreement_ud_passages"
    version = VERSION
    SUPPORTED = {"category": ("gender",), "direction": ("masc->fem", "fem->masc"), "scope": ("whole_text",)}

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        rng = ctx.rng(task["id"], "agreement", doc["id"])
        allowed = configured_values(spec, "direction") or list(self.SUPPORTED["direction"])
        for span in runs(doc, sents, spec, rng)[:30]:
            toks = passage_tokens(doc, span)
            if toks is None:
                continue
            a, _why = narrator_chain(toks)
            if a is None or len(a["chain"]) < int(spec.get("min_chain", 2)) or gender_plan(toks, a) is None:
                continue
            unchanged = ctx.u(task["id"], "unchanged", doc["id"]) < float(spec.get("unchanged_share", 0.07))
            direction = _direction_for(a["value"], "gender", unchanged)
            if direction not in allowed:
                continue
            params = self.params(ctx, task, spec, doc)
            if params is None:
                return None
            return instance(ctx, task, spec, doc, stratum, span, params, toks, "gender", direction, a,
                            "unchanged" if unchanged else "change", self, "ud_gold")
        return None


class AgreementRules(LocalGenerator):
    """The passage with the narrator's chain words in the other gender, forms from the UD
    lexicon (route ud_gold); recomputed from the treebank by validation."""
    name = "agreement_rules"
    version = VERSION
    method = "annotation"
    route = "ud_gold"
    tools = {"annotation": "UD Czech treebanks (manual UPOS, features, dependencies)",
             "lexicon": "forms of lemma + UPOS + features attested in all UD Czech treebanks (>= 2, one form >= 95 %)"}

    def _recompute(self, inst) -> tuple[str, list[dict]]:
        main = next(s for s in inst["sources"] if s["role"] == "main")
        doc = self.pool.get(main["doc_id"]) if self.pool else None
        if doc is None:
            raise Reject("the source document is not in the pool")
        toks = passage_tokens(doc, (main["start"], main["end"]))
        if toks is None:
            raise Reject("the passage has no usable UD annotation")
        a, why = narrator_chain(toks)
        if a is None:
            raise Reject(f"no narrator chain: {why}")
        rec = inst["strata"].get("agreement") or {}
        if chain_offsets(toks, a["chain"]) != rec.get("chain") or a["value"] != rec.get("value"):
            raise Reject("the chain differs from the treebank's")
        feat, src, dst = DIRECTION[inst["parameters"]["direction"]]
        text = inst["input"]["text"]
        if inst["strata"].get("construction") == "unchanged":
            if a["value"] != dst:
                raise Reject("an unchanged instance whose narrator does not have the requested gender")
            return text, []
        if a["value"] != src:
            raise Reject("the narrator's gender is not the direction's source")
        edits = gender_plan(toks, a)
        if edits is None:
            raise Reject("a form of the other gender is not attested unambiguously")
        return apply(text, edits), edits

    def target(self, instance):
        text, edits = self._recompute(instance)
        return {"text": text}

    def validate(self, rec, target):
        try:
            text, _ = self._recompute(rec)
        except Reject as e:
            return [str(e)]
        p = rec["parameters"]
        problems = []
        if p.get("category") != "gender" or CATEGORY_OF.get(p.get("direction")) != "gender":
            problems.append("route ud_gold makes gender instances only")
        if target.get("text") != text:
            problems.append("the target is not the passage with the recomputed forms")
        return problems


SAMPLERS = [AgreementUdPassages()]
GENERATORS = [AgreementRules]
TASKS: dict = {}
