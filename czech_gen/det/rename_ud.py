"""Renaming a person in real UD text (#58): rw.entity_replace, route ud_gold.

The deterministic route of rename.py builds its passages from templates. This route takes real
passages of the UD Czech treebanks (consecutive sentences of one document, the text unchanged)
and finds the person's mentions in their manual annotation:

* A **full mention** is a chain of exactly two adjacent PROPN tokens, the first with
  NameType=Giv and the second with NameType=Sur, of one case, singular. The person is the pair
  of their lemmas and the surname's gender (Masc / Fem).
* A **surname mention** is a lone PROPN NameType=Sur token with the person's surname lemma and
  gender, used only when no other person of the passage has that surname lemma and gender.
* The case of a mention is its UD Case feature (both tokens agree).

A passage is used for a person only when the reference is unambiguous and complete: the person's
given-name lemma never occurs alone (a lone "Jan" could be another Jan), neither name is part of a
longer name chain (Jan Amos Komenský, Giv/Sur ambiguity), no other token is derived from the
surname (a possessive "Fučíkův" would keep the old name), and there are 1-6 mentions. A
no-match share (spec no_match_share) asks to rename a person of the name table who does not
occur, in a passage with other named people (n_mentions 0, the text stays).

The new name comes from the explicit declension table of rename.py (same gender, a surname
family and first name that do not occur in the passage); a full mention becomes the new full
name, a surname mention the new surname, in the mention's case. A mention after a vocalizable
preposition (s/se, z/ze, k/ke, v/ve) is used only when the old and the new name need the same
form of it, so the edit stays inside the name.

The instruction names the person in the nominative: the passage's own nominative full mention,
or for a man the lemmas (UD lemmas of male names are their nominative). Female surnames are
lemmatized to the male form in UD, so a woman needs a nominative mention in the passage. The
accusative (old_acc) is given only when the passage has an accusative full mention.

Labels: the mentions, cases and identity are read from manual annotation by explicit rules
(gold annotation); the new forms come from the explicit table. Validation re-derives the
mentions from the treebank.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .common import DetSampler, apply_edits, check_text_edit
from .morphology import _tokens_in, _usable
from .rename import FEMALE_OF, SIMILAR_ONLY, draw_person, family_of, firsts, full, surname, surnames

VERSION = "1"
UD_CASE = {"Nom": "nom", "Gen": "gen", "Dat": "dat", "Acc": "acc", "Voc": "voc", "Loc": "loc", "Ins": "ins"}
# a preposition and the initial letters before which it is vocalized (s -> se, k -> ke, ...)
VOCALIZED = {"s": "szšž", "z": "szšž", "k": "kg", "v": "vf"}
_PREP = re.compile(r"(?<!\w)([szkvSZKV])(e?)\s+$")
MAX_MENTIONS = 6


def prep_ok(before: str, old: str, new: str) -> bool:
    """A preposition right before the mention needs the same form before the new name."""
    m = _PREP.search(before[-5:])
    if not m:
        return True
    letters = VOCALIZED[m.group(1).lower()]
    return (old[:1].lower() in letters) == (new[:1].lower() in letters)


def _nametype(t: dict) -> str | None:
    return (t.get("feats") or {}).get("NameType")


def _chains(toks: list[dict], text: str) -> list[list[int]]:
    """Runs of PROPN tokens separated by single spaces only."""
    out, cur = [], []
    for k, t in enumerate(toks):
        if t["upos"] == "PROPN" and (not cur or text[toks[cur[-1]]["end"]:t["start"]] == " "):
            cur.append(k)
            continue
        if cur:
            out.append(cur)
        cur = [k] if t["upos"] == "PROPN" else []
    if cur:
        out.append(cur)
    return out


def _gender(t: dict) -> str | None:
    g = (t.get("feats") or {}).get("Gender")
    return {"Masc": "male", "Fem": "female"}.get(g)


def person_key(key: tuple) -> tuple:
    """Sort key of a person key (given lemma, surname lemma, gender); the gender may be None."""
    return (key[0], key[1], key[2] or "")


def _case(*ts: dict) -> str | None:
    cs = {(t.get("feats") or {}).get("Case") for t in ts}
    nums = {(t.get("feats") or {}).get("Number") for t in ts}
    if len(cs) != 1 or nums != {"Sing"}:
        return None
    return UD_CASE.get(cs.pop())


def analyze(toks: list[dict], text: str) -> dict:
    """The named people of a passage: full mentions per person key (given lemma, surname lemma,
    gender), lone surnames and lone given names, and names in longer or ambiguous chains."""
    full_m, lone_sur, lone_giv, complex_lemmas = {}, [], [], set()
    for ch in _chains(toks, text):
        nts = [_nametype(toks[k]) for k in ch]
        if len(ch) == 2 and nts == ["Giv", "Sur"]:
            g, s = toks[ch[0]], toks[ch[1]]
            key = (g["lemma"], s["lemma"], _gender(s))
            full_m.setdefault(key, []).append((ch[0], ch[1], _case(g, s)))
        elif len(ch) == 1 and nts == ["Sur"]:
            lone_sur.append(ch[0])
        elif len(ch) == 1 and nts == ["Giv"]:
            lone_giv.append(ch[0])
        elif any(n and ("Giv" in n or "Sur" in n) for n in nts):
            complex_lemmas.update(toks[k]["lemma"] for k in ch)
    return {"full": full_m, "lone_sur": lone_sur, "lone_giv": lone_giv, "complex": complex_lemmas}


def mentions_for(toks: list[dict], text: str, key: tuple) -> tuple[list[list], str | None]:
    """The person's mentions [[form, case, start, end]] (form full / surname) in text order, or
    ([], reason) when the reference is not unambiguous and complete."""
    giv, sur, gender = key
    a = analyze(toks, text)
    if key not in a["full"] or gender is None:
        return [], "no full mention"
    if giv in a["complex"] or sur in a["complex"]:
        return [], "a name of the person is part of a longer name"
    if any(toks[k]["lemma"] == giv for k in a["lone_giv"]):
        return [], "the given name occurs alone"
    if any(s == sur and gd == gender and g != giv for (g, s, gd) in a["full"]):
        return [], "another person with the same surname"
    out = []
    for gk, sk, case in a["full"][key]:
        if case is None:
            return [], "a full mention without one singular case"
        out.append(["full", case, toks[gk]["start"], toks[sk]["end"]])
    for k in a["lone_sur"]:
        t = toks[k]
        if t["lemma"] == sur and _gender(t) == gender:
            case = _case(t)
            if case is None:
                return [], "a surname mention without a singular case"
            out.append(["surname", case, t["start"], t["end"]])
    used = {k for _f, _c, s, e in out for k, t in enumerate(toks) if s <= t["start"] and t["end"] <= e}
    stem = sur[:max(4, len(sur) - 1)].lower()
    for k, t in enumerate(toks):
        if k not in used and t["upos"] != "PROPN" and t["lemma"].lower().startswith(stem):
            return [], f"a word derived from the surname ({t['form']})"
    if len(out) > MAX_MENTIONS:
        return [], "too many mentions"
    return sorted(out, key=lambda m: m[2]), None


def _names_in(text: str, person: dict) -> bool:
    """The new name (any form of its first name, or of its surname family) occurs in the text."""
    fam = family_of(person["last"])
    forms = set(firsts(person["female"])[person["first"]].values())
    forms |= set(surnames(False).get(fam, {}).values()) | set(surnames(True).get(FEMALE_OF.get(fam, ""), {}).values())
    return any(re.search(r"(?<!\w)" + re.escape(f) + r"(?!\w)", text) for f in forms)


def new_form(new: dict, form: str, case: str) -> str:
    return full(new, case) if form == "full" else surname(new, case)


class UdPersonMentions(DetSampler):
    """rw.entity_replace from UD gold proper nouns (see the module docstring): consecutive usable
    sentences of one UD document within length_words that mention a person by full name."""
    name = "ud_person_mentions"
    version = VERSION
    SUPPORTED = {"mention_style": ("full_name", "full_and_surname")}

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        rng = ctx.rng(task["id"], "rename-ud", doc["id"])
        lo, hi = spec["length_words"]
        has_full = [_usable(s) and any(_nametype(a) == "Giv" and _nametype(b) == "Sur" and a["upos"] == b["upos"] == "PROPN"
                                       for a, b in zip(s["tokens"], s["tokens"][1:])) for _, s in sents]
        if not any(has_full):
            return None
        counts = [sum(1 for t in s["tokens"] if t["upos"] != "PUNCT") if _usable(s) else None for _, s in sents]
        cands = []
        for k in range(len(sents)):
            nw, named = 0, False
            for j in range(k, min(len(sents), k + 12)):
                if counts[j] is None:
                    break
                nw += counts[j]
                named = named or has_full[j]
                if nw > hi:
                    break
                if nw >= lo and named:
                    cands.append((sents[k][0][0], sents[j][0][1]))
        rng.shuffle(cands)
        no_match = rng.random() < spec.get("no_match_share", 0.1)
        best = None
        for span in cands[:6]:          # the passage with the most mentions (real text mostly has one)
            toks = _tokens_in(doc, span)
            if toks:
                inst = self._make(ctx, task, spec, doc, stratum, span, toks, rng, no_match)
                if inst and (best is None or inst["parameters"]["n_mentions"] > best["parameters"]["n_mentions"]):
                    best = inst
                if best is not None and no_match:
                    break
        return best

    def _make(self, ctx, task, spec, doc, stratum, span, toks, rng, no_match):
        text = doc["text"][span[0]:span[1]]
        a = analyze(toks, text)
        people = sorted(a["full"], key=person_key)
        if no_match:
            if not people:
                return None                      # the other named people are the distractors
            female = rng.random() < 0.5
            target = draw_person(rng, female, set())
            if _names_in(text, target):
                return None
            mentions, key = [], None
            old, old_acc = full(target, "nom"), full(target, "acc")
            gender = "female" if female else "male"
        else:
            rng.shuffle(people)
            for key in people:
                mentions, why = mentions_for(toks, text, key)
                if mentions:
                    break
            else:
                return None
            gender = key[2]
            female = gender == "female"
            by_case = {}
            for form, case, s, e in mentions:
                if form == "full":
                    by_case.setdefault(case, text[s:e])
            if "nom" in by_case:
                old = by_case["nom"]
            elif not female:
                old = f"{key[0]} {key[1]}"
            else:
                return None                      # a woman's nominative surname is not in the lemma
            old_acc = by_case.get("acc")
            target = None
        new = None
        for _ in range(8):
            cand = draw_person(rng, female, set(SIMILAR_ONLY))
            if not _names_in(text, cand) and (target is None or family_of(cand["last"]) != family_of(target["last"])):
                new = cand
                break
        if new is None:
            return None
        for form, case, s, e in mentions:
            if not prep_ok(text[:s], text[s:e], new_form(new, form, case)):
                return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        params.update({"n_mentions": len(mentions), "gender": gender,
                       "mention_style": "full_and_surname" if any(m[0] == "surname" for m in mentions) else "full_name"})
        allowed = (spec.get("parameters") or {}).get("mention_style")
        if isinstance(allowed, str) and allowed != params["mention_style"]:
            return None
        if len(words(text)) > spec.get("max_words", 320):
            return None
        recipe = {"rule": f"{self.name}-{self.version}", "route": "ud_gold", "no_match": no_match,
                  "person": list(key) if key else None,
                  "new": {k: new[k] for k in ("first", "last", "female")}, "mentions": mentions}
        inp = {"text": text, "old": old, "new": full(new, "nom"), "new_acc": full(new, "acc")}
        if old_acc:
            inp["old_acc"] = old_acc
        derived = [{"field": "old", "kind": "given", "params": {"recipe": recipe},
                    "rule": ("a person of the name table who does not occur in the passage" if no_match else
                             "the person's nominative full mention in the passage, or (a man) its UD lemmas")},
                   {"field": "new", "kind": "given", "rule": "the new name, nominative (explicit name table)"},
                   {"field": "new_acc", "kind": "given", "rule": "the new name, accusative (explicit name table)"}]
        if old_acc:
            derived.append({"field": "old_acc", "kind": "given",
                            "rule": "a person of the name table, accusative" if no_match else
                            "the person's accusative full mention in the passage"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "text")],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _recipe(inst: dict) -> dict:
    d = next((d for d in inst.get("derived") or [] if d["field"] == "old"), None)
    r = ((d or {}).get("params") or {}).get("recipe")
    if not r or r.get("route") != "ud_gold":
        raise Reject("the instance has no recorded UD person recipe")
    return r


def ud_edits(text: str, recipe: dict) -> list[dict]:
    new = recipe["new"]
    return [{"start": s, "end": e, "original": text[s:e], "replacement": new_form(new, form, case),
             "type": "entity_replace", "case": case} for form, case, s, e in recipe["mentions"]]


class UdRenameTarget(LocalGenerator):
    """text_edit: the person's UD-annotated mentions replaced by the new name's table form of the
    mention's case (route ud_gold; validation re-derives the mentions from the treebank)."""
    name = "ud_rename_target"
    version = VERSION
    method = "annotation"
    route = "ud_gold"
    tools = {"declension": "czech_gen.det.rename (explicit declension table of regular Czech names)",
             "annotation": "UD Czech treebanks (NameType, Case, Number, Gender of PROPN)"}

    def target(self, instance):
        text = instance["input"]["text"]
        edits = ud_edits(text, _recipe(instance))
        return {"text": apply_edits(text, edits), "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, {"entity_replace"})
        try:
            r = _recipe(rec)
        except Reject as e:
            return p + [str(e)]
        inp, par, text = rec["input"], rec["parameters"], rec["input"]["text"]
        main = next(s for s in rec["sources"] if s["role"] == "main")
        doc = self.pool.get(main["doc_id"])
        toks = _tokens_in(doc, (main["start"], main["end"])) if doc else None
        if toks is None:
            return p + ["the passage has no usable UD annotation"]
        new = r["new"]
        if inp.get("new") != full(new, "nom") or inp.get("new_acc") != full(new, "acc"):
            p.append("the new name does not match the recipe")
        if _names_in(text, new):
            p.append("the new name already occurs in the passage")
        if r["no_match"]:
            if r["mentions"]:
                p.append("a no-match record with mentions")
            a = analyze(toks, text)
            if not a["full"]:
                p.append("a no-match passage without any named person")
        else:
            key = tuple(r["person"])
            mentions, why = mentions_for(toks, text, key)
            if why or mentions != r["mentions"]:
                p.append(f"the mentions are not those of the UD annotation ({why or 'they differ'})")
            if new["female"] != (key[2] == "female"):
                p.append("the new name has another gender")
            noms = [text[s:e] for f, c, s, e in r["mentions"] if f == "full" and c == "nom"]
            if inp.get("old") != (noms[0] if noms else f"{key[0]} {key[1]}"):
                p.append("old is not the person's nominative")
        if int(par.get("n_mentions", -1)) != len(r["mentions"]):
            p.append("n_mentions differs from the mentions")
        spans = {(e.get("start"), e.get("end")) for e in target.get("edits") or []}
        if spans != {(s, e) for _f, _c, s, e in r["mentions"]}:
            p.append("the edits are not exactly the mentions of the person")
        for form, case, s, e in r["mentions"]:
            if not prep_ok(text[:s], text[s:e], new_form(new, form, case)):
                p.append(f"the preposition before {text[s:e]!r} does not fit the new name")
        out = target.get("text", "")
        for _f, _c, s, e in r["mentions"]:
            if re.search(r"(?<!\w)" + re.escape(text[s:e]) + r"(?!\w)", out):
                p.append(f"the old mention {text[s:e]!r} survives in the output")
        return p


SAMPLERS = [UdPersonMentions()]
GENERATORS = [UdRenameTarget]
TASKS: dict = {}            # the default sampler and generator of the task are rename.py's
