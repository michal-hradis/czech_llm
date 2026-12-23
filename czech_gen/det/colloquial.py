"""rw.register_transfer, target_register standard_from_colloquial, by deterministic injection
(#34): common Bohemian colloquial forms (obecná čeština) are written into 1-4 standard sentences of
the UD Czech treebanks, and the original standard text is the target.

The forms are chosen from the treebank's manual UPOS, lemma and features, so a rule applies only
to the words it is meant for:

* adjectives (ADJ, not part of a name): -ý -> -ej (dobrý -> dobrej), -ého -> -ýho, -ému -> -ýmu,
  -ém -> -ým, -ých -> -ejch, -ým -> -ejm, -ými -> -ejma, -é -> -ý (dobré -> dobrý);
* nouns in the instrumental plural: -ami / -emi / -ěmi -> -ama / -ema / -ěma;
* the auxiliary být: jsem / jsme / jste -> sem / sme / ste;
* the protetic v-: on, ona, ono, oni, ony and the forms of okno, oko, obchod, otec, opravdu,
  odpoledne, osm (von, vokno, vobchod, ...);
* být -> bejt (the infinitive), mléko / polévka -> mlíko / polívka.

The record keeps the edits (transform replace_spans), so validation recomputes the input; the
target is the original span. keep_vocabulary is true: only the injected forms differ. A share of
records (`unchanged_share`) are already standard: the target is the input itself (the edge case).
Not covered: real colloquial text (teacher route) and the syntax of spoken Czech; the injected
forms are a subset of obecná čeština, consistently applied only to the chosen words.
"""

from __future__ import annotations

import re

from ..interfaces import LocalGenerator
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from . import ud
from .common import DetSampler, main_text, seed_of
from .morphology import _tokens_in, _usable

ADJ_ENDINGS = (("ými", "ejma"), ("ého", "ýho"), ("ému", "ýmu"), ("ých", "ejch"), ("ém", "ým"), ("ým", "ejm"),
               ("ý", "ej"), ("é", "ý"))
INS_PL = (("ami", "ama"), ("ěmi", "ěma"), ("emi", "ema"))
AUX = {"jsem": "sem", "jsme": "sme", "jste": "ste"}
PROTHETIC_LEMMAS = {"on", "okno", "oko", "obchod", "otec", "opravdu", "odpoledne", "osm"}
WORDS = {"být": "bejt", "mléko": "mlíko", "mléka": "mlíka", "mlékem": "mlíkem", "polévka": "polívka",
         "polévku": "polívku", "polévky": "polívky"}


def _case_like(new: str, old: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def colloquial_form(tok: dict) -> str | None:
    """The colloquial form of a UD token, or None if no rule applies."""
    form, low, upos, lemma = tok["form"], tok["form"].lower(), tok["upos"], (tok["lemma"] or "").lower()
    feats = tok.get("feats") or {}
    if not re.fullmatch(r"[^\W\d_]+", form) or (form[1:] and not form[1:].islower()):
        return None
    if low in WORDS and (low != "být" or upos in ("AUX", "VERB")):
        return _case_like(WORDS[low], form)
    if upos == "AUX" and lemma == "být" and low in AUX:
        return _case_like(AUX[low], form)
    if upos == "ADJ" and not feats.get("NameType") and lemma and lemma[:1].islower():
        if feats.get("Variant") == "Short" or feats.get("VerbForm") == "Part" and feats.get("Variant") == "Short":
            return None
        for a, b in ADJ_ENDINGS:
            if low.endswith(a) and len(low) > len(a) + 2:
                return _case_like(low[:-len(a)] + b, form)
        return None
    if upos == "NOUN" and feats.get("Case") == "Ins" and feats.get("Number") == "Plur":
        for a, b in INS_PL:
            if low.endswith(a):
                return _case_like(low[:-len(a)] + b, form)
    if lemma in PROTHETIC_LEMMAS and low.startswith("o") and (upos != "PRON" or low in ("on", "ona", "ono", "oni", "ony")):
        return _case_like("v" + low, form)
    return None


class ColloquialForms(DetSampler):
    """1-4 consecutive usable UD sentences (5-200 words) with colloquial forms injected into a
    seeded 50-90 % of the words a rule applies to (at least one), or none (unchanged_share)."""
    name = "colloquial_forms"
    version = "1"
    SUPPORTED = {"target_register": ("standard_from_colloquial",), "keep_vocabulary": (True,)}

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        rng = ctx.rng(task["id"], "colloquial", doc["id"])
        n = rng.randint(*spec.get("sentences", [1, 4]))
        lo, hi = spec["length_words"]
        cands = []
        for k in range(len(sents) - n + 1):
            run = sents[k:k + n]
            if all(_usable(s) for _, s in run):
                nw = sum(1 for _, s in run for t in s["tokens"] if t["upos"] != "PUNCT")
                if lo <= nw <= hi and "\n" not in doc["text"][run[0][0][0]:run[-1][0][1]]:
                    cands.append((run[0][0][0], run[-1][0][1]))
        rng.shuffle(cands)
        for span in cands[:5]:
            toks = _tokens_in(doc, span)
            if not toks:
                continue
            rules = [(t["start"], t["end"], colloquial_form(t)) for t in toks]
            rules = [r for r in rules if r[2] and r[2] != doc["text"][span[0] + r[0]:span[0] + r[1]]]
            if not rules:
                continue
            params = self.params(ctx, task, spec, doc)
            params.update(target_register="standard_from_colloquial", keep_vocabulary=True)
            raw = doc["text"][span[0]:span[1]]
            src = source_ref(doc, span, "main", "text")
            if rng.random() < float(spec.get("unchanged_share", 0.07)):
                return make_instance(task_id=task["id"], parameters=params, input={"text": raw}, sources=[src],
                                     sampler=self.info(), seed=ctx.seed, strata=stratum)
            seed = seed_of(ctx, task["id"], "colloquial", doc["id"])
            share = 0.5 + 0.4 * rng.random()
            chosen = [r for r in rules if rng.random() < share] or [rng.choice(rules)]
            edits = [[s, e, new, "colloquial"] for s, e, new in sorted(chosen)]
            tp = {"edits": edits, "recipe": {"rule": f"{self.name}-{self.version}", "seed": seed,
                                             "ud": ud.version()}}
            return make_instance(task_id=task["id"], parameters=params,
                                 input={"text": apply_transform("replace_spans", raw, tp)}, sources=[src],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum,
                                 derived=[{"field": "text", "kind": "transform", "transform": "replace_spans",
                                           "params": tp}])
        return None


class StandardOriginal(LocalGenerator):
    """The original standard text of the treebank span."""
    name = "standard_original"
    version = "1"
    method = "deterministic"
    route = "colloquial_injection"
    tools = {"ud_czech": ud.version()}

    def target(self, instance):
        return {"text": main_text(self.pool, instance)}

    def validate(self, rec, target):
        p = []
        inp, out = rec["input"]["text"], target["text"]
        d = next((d for d in rec.get("derived") or [] if d["field"] == "text"), None)
        edits = d["params"]["edits"] if d else []
        if len(inp.split()) != len(out.split()):
            p.append("the input and the target differ in word count")
        changed = sum(a != b for a, b in zip(inp.split(), out.split()))
        if changed != len(edits):
            p.append(f"{changed} changed words, {len(edits)} injected forms")
        return p


SAMPLERS = [ColloquialForms()]
GENERATORS = [StandardOriginal]
TASKS = {}          # rw.register_transfer: the teacher route (teacher_ext.rewrite) is the task's default
