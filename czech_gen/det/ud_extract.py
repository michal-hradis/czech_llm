"""Word extraction by UD annotation (#28) and lemma-aware search (#35), from the UD Czech treebanks.

morph.word_extract
    The words of a passage (1-3 consecutive UD sentences) that match one criterion of the manual
    UD annotation: a part of speech (UPOS), a part of speech with one feature value (case, number,
    gender, degree, polarity, infinitive) or a dependency relation (the head words of nsubj, obj,
    amod, advmod, coordinated members included). The criterion is a small JSON plan sampled
    in code; the Czech request (`command`) states it as a UD label (part of speech, feature or
    relation) and spells out the UD conventions a reader would otherwise get wrong (AUX for
    "být", passive participles and ordinals as ADJ, DET for "ten"/"můj"/"několik", names such as
    "Česká republika" as ADJ + NOUN, the UD head word of a subject); it never says the label is
    the school-grammar category. The target is the matching tokens, verbatim with offsets, in
    text order.

ext.lexical_match, matching any_form (route ud_gold)
    "Every form of the word X", defined operationally: the occurrences, or the sentences
    containing them, of every token whose manual UD lemma is X (a noun, adjective or verb
    lemma). Words of another lemma (derived words: "obecní" for "obec") do not match. UD lemmas
    do not separate senses ("stát" the noun and the verb share a lemma), so nothing is promised
    about meaning: passages where tokens of the lemma differ in part of speech are not used,
    and the request says that only the base form counts. Passages where the lemma has a negative or
    graded form (UD lemmatizes "nepřišel" to "přijít" and "lepší" to "dobrý") or a form that does
    not begin with the lemma's first letter (suppletion: lidé - člověk) are not used, so the
    request never depends on that convention. Units are UD sentences that the prose splitter of
    czech_gen.det.commands also finds.

Both recompute the answer from the treebank annotation of the source span; tool-silver lemmas
(UDPipe/MorphoDiTa, #52) are not used.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

from czech_tasks.render import ud_names

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import commands as C
from . import lexical as L
from . import ud
from .common import DetSampler, rechecked
from .morphology import _tokens_in, _usable

# ----------------------------------------------------------------------------- criteria

UPOS = {   # value -> (accusative plural, UD convention note)
    "NOUN": ("podstatná jména", "vlastní jména (PROPN) se nepočítají, obecná jména uvnitř názvů ano "
                                "(„republika“ v „Česká republika“)"),
    "PROPN": ("vlastní jména", "počítá se každé slovo značené PROPN zvlášť; slova názvů, která UD značí "
                               "jinak, se nepočítají (v „Česká republika“ jsou to ADJ a NOUN)"),
    "ADJ": ("přídavná jména", "v UD sem patří i řadové číslovky jako „první“, přivlastňovací přídavná jména "
                              "jako „otcův“ a trpná příčestí jako „napsaný“ i „napsán“; zájmena jako „ten“ "
                              "nebo „můj“ jsou DET a nepočítají se"),
    "VERB": ("slovesa", "počítají se i modální slovesa jako „moci“ nebo „muset“; pomocné a sponové "
                        "„být“ (AUX) se nepočítá a trpná příčestí jako „zvolen“ v „byl zvolen“ jsou v UD ADJ"),
    "ADV": ("příslovce", None),
    "ADP": ("předložky", None),
    "NUM": ("číslovky", "jen slova, která UD značí NUM, např. „dva“, „pět“ nebo „2021“; řadové "
                        "číslovky jako „první“ jsou v UD ADJ, neurčité jako „několik“ nebo „mnoho“ DET"),
    "CCONJ": ("souřadicí spojky", "např. „a“, „ale“, „nebo“"),
    "SCONJ": ("podřadicí spojky", "např. „že“, „když“, „protože“"),
}
# (upos, feature) -> {value: Czech wording after the noun phrase}
FEATURES = {
    ("NOUN", "Case"): {v: f"v {n.split(' (')[0]}ě" for v, n in ud_names()["Case"]["values"].items() if v != "Voc"},
    ("ADJ", "Case"): {v: f"v {n.split(' (')[0]}ě" for v, n in ud_names()["Case"]["values"].items() if v != "Voc"},
    ("NOUN", "Number"): {"Sing": "v jednotném čísle", "Plur": "v množném čísle"},
    ("NOUN", "Gender"): {"Masc_Anim": "rodu mužského životného", "Masc_Inan": "rodu mužského neživotného",
                         "Fem": "rodu ženského", "Neut": "rodu středního"},
    ("ADJ", "Degree"): {"Cmp": "ve 2. stupni (komparativu)", "Sup": "ve 3. stupni (superlativu)"},
    ("VERB", "Polarity"): {"Neg": "v záporném tvaru (se záporným ne- jako „nepřišel“)"},
    ("VERB", "VerbForm"): {"Inf": "v infinitivu"},
}
UD_FEAT = {"Case": "Case", "Number": "Number", "Gender": "Gender", "Degree": "Degree", "Polarity": "Polarity",
           "VerbForm": "VerbForm"}
DEPRELS = {   # name -> (relations, Czech wording)
    "nsubj": (("nsubj", "nsubj:pass"), "všechna slova ve vztahu nsubj nebo nsubj:pass, tedy podměty vyjádřené "
                                       "slovem (podmětné vedlejší věty, vztah csubj, se nepočítají)"),
    "obj": (("obj",), "všechna slova ve vztahu obj, tedy předměty, které UD značí jako přímé (většinou ve 4. pádě; "
                      "ostatní předměty mají v UD vztah iobj nebo obl:arg a nepočítají se)"),
    "amod": (("amod",), "všechna slova ve vztahu amod, tedy přídavná jména (i řadové číslovky a příčestí), která "
                        "rozvíjejí podstatné jméno; zájmena jako „ten“ nebo „můj“ mají vztah det a nepočítají se"),
    "advmod": (("advmod",), "všechna slova ve vztahu advmod, tedy hlavně příslovce, ale i částice jako „asi“ nebo "
                            "„spíš“; zdůrazňovací slova jako „jen“ nebo „také“ (advmod:emph) se nepočítají"),
}
CRITERIA = ("upos", "feature", "deprel")
LABEL = "slovo"
_VERBAL = {"VERB", "AUX"}


def _feat_ok(t: dict, upos: str, feat: str, value: str) -> bool:
    if t["upos"] != upos:
        return False
    if feat == "Gender":
        g, a = t["feats"].get("Gender"), t["feats"].get("Animacy")
        return value == (f"{g}_{a}" if g == "Masc" else g)
    return t["feats"].get(UD_FEAT[feat]) == value


def _sentence_index(toks: list[dict]) -> list[int]:
    """The sentence of each token (CoNLL-U ids restart at 1 in every sentence)."""
    out, s = [], -1
    for t in toks:
        if t["id"] == 1:
            s += 1
        out.append(s)
    return out


def word_matches(toks: list[dict], plan: dict) -> list[int]:
    """Indices of the tokens the plan selects, in text order."""
    by = plan["by"]
    if by == "upos":
        return [k for k, t in enumerate(toks) if t["upos"] == plan["upos"]]
    if by == "feature":
        return [k for k, t in enumerate(toks) if _feat_ok(t, plan["upos"], plan["feature"], plan["value"])]
    if by == "deprel":
        rels = DEPRELS[plan["deprel"]][0]
        sent = _sentence_index(toks)
        at = {(sent[k], t["id"]): k for k, t in enumerate(toks)}
        chosen = {k for k, t in enumerate(toks) if t["deprel"] in rels}
        grew = True
        while grew:          # coordinated members: conj of a chosen word (not a coordinated clause)
            grew = False
            for k, t in enumerate(toks):
                if k not in chosen and t["deprel"] == "conj" and t["upos"] not in _VERBAL \
                        and at.get((sent[k], t["head"])) in chosen:
                    chosen.add(k)
                    grew = True
        return sorted(chosen)
    raise ValueError(f"unknown criterion {by!r}")


def ambiguous(toks: list[dict], plan: dict) -> str | None:
    """Why the passage does not decide the plan unambiguously, else None: a word of the part of
    speech without a single value of the feature (UD gives "Masc,Neut" to some plural
    adjectives; dual nouns), a foreign word (X, Foreign=Yes) whose part of speech UD leaves
    open, dependencies the request does not cover (dep, orphan), or a selected head word with a
    multiword dependent (flat, fixed, compound: "John Snyder", whose head is "John" alone)."""
    if plan["by"] in ("upos", "feature") and any(t["upos"] == "X" or t["feats"].get("Foreign") == "Yes"
                                                 for t in toks):
        return "a foreign word"
    if plan["by"] == "feature":
        f = UD_FEAT[plan["feature"]]
        for t in toks:
            if t["upos"] != plan["upos"]:
                continue
            v = t["feats"].get(f)
            if plan["feature"] in ("Case", "Number", "Gender") and (v is None or "," in v or v == "Dual"):
                return f"{t['form']!r} has no single {f}"
            if plan["feature"] == "Gender" and v == "Masc" and t["feats"].get("Animacy") not in ("Anim", "Inan"):
                return f"{t['form']!r} has no animacy"
    if plan["by"] == "deprel":
        if any(t["deprel"] in ("dep", "orphan") or t["head"] < 0 for t in toks):
            return "an unspecified dependency"
        sent = _sentence_index(toks)
        chosen = {(sent[k], toks[k]["id"]) for k in word_matches(toks, plan)}
        if any(t["deprel"].split(":")[0] in ("flat", "fixed", "compound") and (sent[k], t["head"]) in chosen
               for k, t in enumerate(toks)):
            return "a selected word heads a multiword expression"
        if any(t["deprel"] == "conj" and t["upos"] in _VERBAL and (sent[k], t["head"]) in chosen
               for k, t in enumerate(toks)):
            return "a verb coordinated with a selected word (a member or a clause?)"
    return None


def describe_words(plan: dict) -> str:
    v = plan.get("v", 0)
    if plan["by"] == "deprel":
        what = DEPRELS[plan["deprel"]][1]
        head = [f"Vypiš z textu {what}. Rozhoduje závislostní anotace Universal Dependencies (UD), ne školní rozbor.",
                f"Najdi v textu {what}. Vztahy určuj podle závislostní anotace Universal Dependencies (UD), ne podle školního rozboru."][v % 2]
        example = " (u „pět lidí“ je to „lidí“)" if plan["deprel"] in ("nsubj", "obj") else ""
        return head + f" Uveď jen řídící slovo každého členu, jak ho určuje UD, ne celou skupinu slov{example}; " \
                      "u několikanásobného členu řídící slovo každé jeho části. Slova opiš přesně v pořadí, " \
                      "v jakém jsou v textu."
    noun, note = UPOS[plan["upos"]]
    if plan["by"] == "feature":
        noun = f"{noun} {FEATURES[(plan['upos'], plan['feature'])][plan['value']]}"
    head = [f"Vypiš z textu všechna {noun} podle značení slovních druhů Universal Dependencies (UD {plan['upos']}).",
            f"Najdi v textu {noun}; slovní druhy určuj podle konvence Universal Dependencies (UD {plan['upos']})."][v % 2]
    if noun.startswith(("předložky", "číslovky", "souřadicí", "podřadicí")):     # feminine plural
        head = head.replace("všechna ", "všechny ")
    if note:
        head += f" Pozor: {note}."
    return head + " Slova opiš přesně, každé tolikrát, kolikrát se v textu vyskytuje."


# ----------------------------------------------------------------------------- shared annotation

def _passage_tokens(doc: dict, span: tuple[int, int], sentences=ud.sentences) -> list[dict] | None:
    toks = _tokens_in(doc, span, sentences)
    if toks is None or any("deprel" not in t for t in toks):
        return None
    return toks


def _main_tokens(pool, instance: dict, sentences=ud.sentences) -> list[dict]:
    main = instance["sources"][0]
    toks = _passage_tokens(pool.get(main["doc_id"]), (main["start"], main["end"]), sentences)
    if toks is None:
        raise Reject("the annotation does not cover the input")
    return toks


def _ud_runs(doc: dict, spec: dict, rng, sentences=ud.sentences, single_line: bool = True) -> list[tuple[int, int]]:
    """Runs of 1-3 consecutive usable sentences of a UD document (or of the tool annotation of a
    document, `sentences`) within length_words; with single_line, without a line break."""
    sents = sentences(doc)
    if not sents or doc.get("genre") == "spoken":
        return []
    n = rng.randint(*spec.get("sentences", [1, 3]))
    lo, hi = spec["length_words"]
    out = []
    for k in range(len(sents) - n + 1):
        run = sents[k:k + n]
        if all(_usable(s) for _, s in run):
            nw = sum(1 for _, s in run for t in s["tokens"] if t["upos"] != "PUNCT")
            if lo <= nw <= hi and not (single_line and "\n" in doc["text"][run[0][0][0]:run[-1][0][1]]):
                out.append((run[0][0][0], run[-1][0][1]))
    rng.shuffle(out)
    return out


class _UdSource:
    """The annotation a sampler reads: the UD treebank (here) or the tool annotation (the
    tool_silver route, morph_tool.py)."""
    single_line = True

    def source(self, spec):
        return ud.sentences

    def passage_ok(self, ctx, spec, doc, span) -> bool:
        return True

    def runs(self, ctx, doc, spec, rng) -> list[tuple[int, int]]:
        return [s for s in _ud_runs(doc, spec, rng, self.source(spec), self.single_line)
                if self.passage_ok(ctx, spec, doc, s)]


# ----------------------------------------------------------------------------- morph.word_extract

class UdWordPassages(_UdSource, DetSampler):
    """morph.word_extract: 1-3 UD sentences and a criterion plan (module docstring). The spec's
    weights choose the criterion kind and result; the concrete part of speech, feature value or
    relation is drawn among those the passage decides (spec `upos`, `features`, `deprels` lists
    restrict them). An empty result asks for something absent from the passage."""
    name = "ud_word_passages"
    version = "1"
    SUPPORTED = {"criterion": CRITERIA, "result": ("nonempty", "empty")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rng = ctx.rng(task["id"], "words", doc["id"])
        for span in self.runs(ctx, doc, spec, rng)[:5]:
            toks = _passage_tokens(doc, span, self.source(spec))
            if not toks:
                continue
            plan = self._plan(params, spec, toks, rng)
            if plan is None:
                continue
            text = doc["text"][span[0]:span[1]]
            inp = {"text": text, "command": describe_words(plan), "plan": L.dumps(plan)}
            derived = [{"field": "command", "kind": "given",
                        "rule": "the Czech request derived in code from the plan (czech_gen.det.ud_extract.describe_words)"},
                       {"field": "plan", "kind": "given",
                        "rule": "the criterion sampled in code (JSON); the request and the target follow from it"}]
            return make_instance(task_id=task["id"], parameters=params, input=inp,
                                 sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                                 seed=ctx.seed, strata=stratum, derived=derived)
        return None

    @staticmethod
    def _plan(params, spec, toks, rng) -> dict | None:
        by, empty = params["criterion"], params["result"] == "empty"
        if by == "upos":
            cands = [{"by": "upos", "upos": u} for u in spec.get("upos") or UPOS]
        elif by == "feature":
            allowed = spec.get("features")
            cands = [{"by": "feature", "upos": u, "feature": f, "value": v}
                     for (u, f), vals in FEATURES.items() if not allowed or f"{u}.{f}" in allowed for v in vals]
        else:
            cands = [{"by": "deprel", "deprel": d} for d in spec.get("deprels") or DEPRELS]
        ok = []
        for c in cands:
            if ambiguous(toks, c):
                continue
            n = len(word_matches(toks, c))
            if (n == 0) == empty and n <= 15:
                ok.append(c)
        if not ok:
            return None
        if by == "feature" and empty:      # an empty feature request needs the part of speech present
            ok = [c for c in ok if any(t["upos"] == c["upos"] for t in toks)] or ok
        plan = dict(ok[int(rng.random() * len(ok))])
        plan["v"] = int(rng.random() * 2)
        return plan


@rechecked
class UdWordSpans(LocalGenerator):
    """spans: the tokens the plan selects, from the treebank annotation of the source span."""
    name = "ud_word_spans"
    version = "1"
    method = "annotation"
    tools = {"ud_czech": ud.version()}

    def source(self):
        return ud.sentences

    def target(self, instance):
        toks = _main_tokens(self.pool, instance, self.source())
        try:
            plan = json.loads(instance["input"]["plan"])
        except (KeyError, ValueError) as e:
            raise Reject(f"the plan: {e}") from e
        why = ambiguous(toks, plan)
        if why:
            raise Reject(why)
        text = instance["input"]["text"]
        return {"spans": [{"start": toks[k]["start"], "end": toks[k]["end"], "text": text[toks[k]["start"]:toks[k]["end"]],
                           "label": LABEL} for k in word_matches(toks, plan)],
                "label_set": [LABEL]}

    def validate(self, rec, target):
        p = []
        try:
            plan = json.loads(rec["input"]["plan"])
        except (KeyError, ValueError) as e:
            return [f"the plan: {e}"]
        if plan.get("by") != rec["parameters"]["criterion"]:
            p.append("the plan's criterion differs from the parameter")
        if describe_words(plan) != rec["input"].get("command"):
            p.append("the command is not the one the plan gives")
        if (rec["parameters"]["result"] == "empty") != (not target["spans"]):
            p.append("result does not fit the answer")
        text = rec["input"]["text"]
        p += [f"span {s['text']!r} is not the input at its offsets" for s in target["spans"]
              if text[s["start"]:s["end"]] != s["text"]]
        return p


# ----------------------------------------------------------------------------- ext.lexical_match, any_form

LEMMA_UPOS = ("NOUN", "ADJ", "VERB")
_FOLD = L.fold


def lemma_matches(toks: list[dict], lemma: str) -> list[int]:
    return [k for k, t in enumerate(toks) if t["lemma"] == lemma]


def lemma_problem(toks: list[dict], lemma: str) -> str | None:
    """Why the forms of the lemma in the passage depend on a UD convention (module docstring);
    participial adjectives ("vyřešen" has the lemma "vyřešený") are not used either, nor lemmas
    whose tokens in the passage differ in part of speech ("stát" noun and verb: UD lemmas do not
    separate homonyms, and the request promises nothing about meaning)."""
    if len({toks[k]["upos"] for k in lemma_matches(toks, lemma)}) > 1:
        return f"{lemma!r} occurs with several parts of speech"
    for k in lemma_matches(toks, lemma):
        t = toks[k]
        if t["upos"] == "ADJ" and t["feats"].get("VerbForm") == "Part":
            return f"{t['form']!r} is a participial adjective"
        if t["feats"].get("Polarity") == "Neg" or t["feats"].get("Degree") in ("Cmp", "Sup"):
            return f"{t['form']!r} is a negative or graded form of {lemma!r}"
        if _FOLD(t["form"])[:1] != _FOLD(lemma)[:1]:
            return f"{t['form']!r} is a suppletive form of {lemma!r}"
    return None


def any_form_spans(text: str, toks: list[dict], plan: dict) -> list[tuple[int, int]]:
    m = L.selected([(toks[k]["start"], toks[k]["end"]) for k in lemma_matches(toks, plan["term"])],
                   plan["occurrence"])
    if plan["op"] == "occurrences":
        return m
    if plan["op"] == "context":
        return [u for u in L.unit_spans(text, "sentence") if any(L._inside(s, u) for s in m)]
    raise ValueError(f"operation {plan['op']!r} has no any_form route")


def _ud_units_agree(doc, span, text, sentences=ud.sentences) -> bool:
    try:
        mine = L.unit_spans(text, "sentence")
    except C.NotApplicable:
        return False
    theirs = [(a - span[0], b - span[0]) for (a, b), _ in sentences(doc) if a >= span[0] and b <= span[1]]
    return mine == theirs


class UdLexicalPassages(_UdSource, DetSampler):
    """ext.lexical_match with matching any_form: UD passages and a lemma (module docstring).
    Nonempty requests prefer a lemma with a form other than the lemma itself or with a related
    word of another lemma in the passage (same first four letters); empty ones take a lemma of
    another sentence of the document absent from the passage (preferably sharing four letters
    with a passage word) or ask for an occurrence beyond the last one."""
    name = "ud_lexical_passages"
    version = "1"
    SUPPORTED = {"operation": ("occurrences", "context"), "matching": ("any_form",),
                 "occurrence": ("all", "first", "second", "third", "last"), "unit": ("sentence",),
                 "result": ("nonempty", "empty")}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        params["matching"] = "any_form"
        op = params["operation"]
        if op == "context":
            params["unit"] = "sentence"
            if params.get("occurrence") in ("second", "third"):
                return None
        rng = ctx.rng(task["id"], "any_form", doc["id"])
        sentences = self.source(spec)
        for span in self.runs(ctx, doc, spec, rng)[:5]:
            toks = _passage_tokens(doc, span, sentences)
            text = doc["text"][span[0]:span[1]]
            if not toks or (op == "context" and not _ud_units_agree(doc, span, text, sentences)):
                continue
            plan = self._plan(params, doc, span, toks, text, rng, sentences)
            if plan is None:
                continue
            p = {k: v for k, v in params.items() if k in L.KEEP[op] | {"operation", "result"}}
            inp = {"text": text, "command": L.describe(plan), "plan": L.dumps(plan)}
            derived = [{"field": "command", "kind": "given",
                        "rule": "the Czech request derived in code from the plan (czech_gen.det.lexical.describe)"},
                       {"field": "plan", "kind": "given",
                        "rule": "the search plan sampled in code (JSON); the answer follows from it and the UD lemmas"}]
            return make_instance(task_id=task["id"], parameters=p, input=inp,
                                 sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                                 seed=ctx.seed, strata=stratum, derived=derived)
        return None

    @staticmethod
    def _plan(params, doc, span, toks, text, rng, sentences=ud.sentences) -> dict | None:
        op, occ, empty = params["operation"], params.get("occurrence", "all"), params["result"] == "empty"
        by_lemma = defaultdict(list)
        for k, t in enumerate(toks):
            if t["upos"] in LEMMA_UPOS and re.fullmatch(r"[^\W\d_]{3,}", t["lemma"]) and t["lemma"].islower():
                by_lemma[t["lemma"]].append(k)
        prefixes = defaultdict(set)          # first four folded letters -> lemmas of passage words
        for t in toks:
            prefixes[_FOLD(t["form"])[:4]].add(t["lemma"])
        need = {"all": 1, "first": 1, "last": 1, "second": 2, "third": 3}[occ]

        def related(lemma):                  # a word of another lemma that looks related
            return bool(prefixes.get(_FOLD(lemma)[:4], set()) - {lemma})

        term = None
        if not empty or occ in ("second", "third") and rng.random() < 0.5:
            want = need if not empty else None
            cands = []
            for lemma, ks in by_lemma.items():
                if lemma_problem(toks, lemma):
                    continue
                n = len(lemma_matches(toks, lemma))
                if (want and n >= want) or (not want and 1 <= n < need):
                    cands.append(lemma)
            hard = [x for x in cands if related(x) or any(toks[k]["form"].lower() != x for k in by_lemma[x])]
            term = L._pick(rng, sorted(hard if hard and rng.random() < 0.8 else cands))
        else:
            seen = {t["lemma"] for t in toks}
            others = sorted({t["lemma"] for (a, b), s in sentences(doc) if not (a >= span[0] and b <= span[1])
                             for t in s["tokens"] if t["upos"] in LEMMA_UPOS and t["lemma"].islower()
                             and re.fullmatch(r"[^\W\d_]{3,}", t["lemma"]) and t["lemma"] not in seen})
            hard = [x for x in others if _FOLD(x)[:4] in prefixes]
            term = L._pick(rng, hard if hard and rng.random() < 0.7 else others)
        if term is None:
            return None
        plan = {"op": op, "term": term, "matching": "any_form", "occurrence": occ, "v": int(rng.random() * 2)}
        if op == "context":
            plan["unit"] = "sentence"
        spans = any_form_spans(text, toks, plan)
        if bool(spans) == empty:
            return None
        return plan


@rechecked
class UdLexicalSpans(LocalGenerator):
    """spans: every form of the lemma (or the sentences containing them) from the UD lemmas of
    the source span, selected as the plan says; labelled like the exact route (lexical.LABEL)."""
    name = "ud_lexical_spans"
    version = "1"
    method = "annotation"
    route = "ud_gold"
    tools = {"ud_czech": ud.version(), "search": "czech_gen.det.lexical (occurrence selection, units)"}

    def source(self):
        return ud.sentences

    def target(self, instance):
        toks = _main_tokens(self.pool, instance, self.source())
        text = instance["input"]["text"]
        try:
            plan = json.loads(instance["input"]["plan"])
            if plan.get("matching") != "any_form":
                raise Reject("the plan is not an any_form search")
            why = lemma_problem(toks, plan["term"])
            if why:
                raise Reject(why)
            spans = any_form_spans(text, toks, plan)
        except (KeyError, ValueError, C.NotApplicable) as e:
            raise Reject(str(e)) from e
        return {"spans": [{"start": a, "end": b, "text": text[a:b], "label": L.LABEL} for a, b in spans],
                "label_set": [L.LABEL]}

    def validate(self, rec, target):
        p = []
        inp, par = rec["input"], rec["parameters"]
        try:
            plan = json.loads(inp["plan"])
        except (KeyError, ValueError) as e:
            return [f"the plan: {e}"]
        if plan.get("op") != par["operation"] or plan.get("matching") != par.get("matching"):
            p.append("the plan's operation or matching differs from the parameters")
        if L.describe(plan) != inp.get("command"):
            p.append("the command is not the one the plan gives")
        if (par["result"] == "empty") != (not target["spans"]):
            p.append("result does not fit the answer")
        p += [f"span {s['text'][:30]!r} is not the input at its offsets" for s in target["spans"]
              if inp["text"][s["start"]:s["end"]] != s["text"]]
        return p


SAMPLERS = [UdWordPassages(), UdLexicalPassages()]
GENERATORS = [UdWordSpans, UdLexicalSpans]
TASKS = {"morph.word_extract": ("ud_word_passages", "ud_word_spans")}
