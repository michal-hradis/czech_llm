"""corr.grammar_correct by synthetic morphological corruption of UD sentences (#34).

The catalogue's synthetic route: grammatical errors written into clean text, the original as the
target, with one edit per error (the inverse of the corruption), typed as in GECCC: MORPH for
the grammatical errors, SPELL for the optional misspellings; the finer error kind (agreement /
case / verb_form, or the spelling rule) is kept in the derivation recipe. Without MorfFlex the
other forms of a word come from the UD treebank itself: every (lemma, UPOS) with the forms and
feature sets the treebank file attests (at least twice). An error replaces one word by another
attested form of the same lemma that differs in exactly the feature the error type is about;
the treebank's dependency relations say which word it must agree with (grammar_candidates):

* `agreement`: an adjective or determiner of a noun gets another case or number (nová škola ->
  novou škola);
* `case`: a noun governed by a preposition gets another case (k mlýnu -> k mlýn);
* `verb_form`: a verb with a subject of the same number gets the other number (oni přišli ->
  oni přišel).

The replacement must not be a reading of the original features anywhere in the treebank file
(syncretic forms such as "nové" for several cases are never used as an error: they could be
correct). This makes an accidental correct sentence unlikely but not impossible; a dropped or
coordinated subject is not a candidate.

With `also_spelling` true, 60 % of the inputs also get 1-2 misspellings of corr.spelling_correct
(not capitalization), and the instruction asks to correct spelling too; with false the input has
none. The input has 1-5 grammatical errors (at most one per six words, at least three tokens
apart), or none (`unchanged_share`, the catalogue's 15 % edge case).
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from ..interfaces import LocalGenerator
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from . import ud
from .common import DetSampler, check_text_edit, main_text, seed_of
from .correction import EDIT_TYPES as SPELLING_TYPES, lexicon, spelling_edits, LEXICON_MIN
from .morphology import _tokens_in, _usable

GRAMMAR_KINDS = {"agreement", "case", "verb_form"}
EDIT_TYPES = {"MORPH", "SPELL"}          # the catalogue's GECCC edit types; the error kind is in the recipe
MIN_ATTESTED = 2          # a replacement form is attested at least twice with these features (no typos)
_FORMS: dict = {}
_AL, _AI = {"Acc", "Loc"}, {"Acc", "Ins"}
# every case a common preposition can govern (a replacement in any of them could be correct)
PREP_CASES = {"v": _AL, "na": _AL, "o": _AL, "po": _AL | {"Dat"}, "za": {"Gen"} | _AI, "před": _AI, "pod": _AI,
              "nad": _AI, "mezi": _AI, "s": {"Gen"} | _AI, "z": {"Gen", "Acc"}, "k": {"Dat"}, "od": {"Gen"},
              "do": {"Gen"}, "u": {"Gen"}, "bez": {"Gen"}, "pro": {"Acc"}, "proti": {"Dat"}, "podle": {"Gen"},
              "dle": {"Gen"}, "kromě": {"Gen"}, "během": {"Gen"}, "přes": {"Acc"}, "skrz": {"Acc"},
              "vůči": {"Dat"}, "díky": {"Dat"}, "včetně": {"Gen"}, "mimo": {"Gen", "Acc"}, "ohledně": {"Gen"},
              "kvůli": {"Dat"}, "naproti": {"Dat"}, "vedle": {"Gen"}, "kolem": {"Gen"}, "okolo": {"Gen"},
              "podél": {"Gen"}, "místo": {"Gen"}, "pomocí": {"Gen"}, "nedaleko": {"Gen"}, "uprostřed": {"Gen"}}


def _fkey(feats: dict, names) -> tuple:
    return tuple((k, feats.get(k)) for k in names)


def forms_index(doc: dict) -> tuple[dict, dict, dict]:
    """Of the treebank file of the document: (lemma, upos) -> [(feats, form)] attested at least
    MIN_ATTESTED times, form (lower) -> its readings (lemma, upos, features), and preposition
    lemma -> the cases of the nouns it governs there."""
    meta = doc["meta"]["ud"]
    key = (meta["treebank"], meta["file"])
    if key not in _FORMS:
        by_lemma: dict = defaultdict(Counter)
        readings: dict = defaultdict(set)
        governs: dict = defaultdict(set)
        for s in ud.read_conllu(ud.UD_DIR / meta["treebank"] / meta["file"]).values():
            toks = s["tokens"]
            for t in toks:
                low = t["form"].lower()
                fk = tuple(sorted(t["feats"].items()))
                by_lemma[(t["lemma"], t["upos"])][(fk, low)] += 1
                readings[low].add((t["lemma"], t["upos"], fk))
                if t["upos"] == "ADP" and t.get("udeprel") == "case" and 0 < (t.get("head") or 0) <= len(toks):
                    case = toks[t["head"] - 1]["feats"].get("Case")
                    if case:
                        governs[t["lemma"]].add(case)
        _FORMS[key] = ({k: [(dict(fk), f) for (fk, f), n in v.items() if n >= MIN_ATTESTED]
                        for k, v in by_lemma.items()}, readings, governs)
    return _FORMS[key]


def _case_like(new: str, old: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _alternatives(tok: dict, idx: tuple, same: tuple, differ: tuple, banned: set | None = None) -> list[str]:
    """Attested forms of the token's lemma whose features `same` equal the token's and at least
    one of `differ` differs, and which never carry the token's own `differ` values with this
    lemma (a syncretic form could be correct) nor a `banned` case."""
    by_lemma, readings, _ = idx
    own = tok["feats"]
    out = []
    for feats, form in by_lemma.get((tok["lemma"], tok["upos"]), []):
        if form == tok["form"].lower() or not re.fullmatch(r"[^\W\d_]+", form):
            continue
        if any(feats.get(k) != own.get(k) for k in same):
            continue
        if all(feats.get(k) == own.get(k) for k in differ):
            continue
        if banned and feats.get("Case") in banned:
            continue
        ok = True
        for lemma, upos, fk in readings[form]:
            f = dict(fk)
            if lemma == tok["lemma"] and all(f.get(k) == own.get(k) for k in differ):
                ok = False
                break
        if ok:
            out.append(form)
    return sorted(set(out))


def _heads(doc: dict, span: tuple[int, int]) -> list[int | None]:
    """For the tokens of _tokens_in(doc, span): the index of each token's head in that list
    (None for a root or a head outside the span)."""
    out, base = [], 0
    for (a, b), sent in ud.sentences(doc) or []:
        if a >= span[0] and b <= span[1]:
            n = len(sent["tokens"])
            out += [base + t["head"] - 1 if (t.get("head") or 0) > 0 else None for t in sent["tokens"]]
            base += n
    return out


def grammar_candidates(toks: list[dict], heads: list[int | None], idx: tuple) -> list[tuple[int, str, list[str]]]:
    """(token index, error kind, replacement forms) for the tokens an error rule applies to. The
    rules read the treebank's dependency relations, so the agreeing word is known:

    * agreement: an adjective or determiner (amod / det) of a noun, agreeing with it in case and
      number, gets another case or number (gender kept);
    * case: a noun with a preposition (case dependent) gets another case of the same number, one
      the preposition never governs (PREP_CASES and the nouns it governs in the treebank file);
    * verb_form: a finite verb with a subject (nsubj) of the same number gets the other number;
      an active past participle with a common-noun or pronoun subject of the same number gets
      the other number (gender kept). Names as subjects are skipped: a participle's gender
      cannot be checked against a name.
    """
    deps: dict = defaultdict(list)
    for k, h in enumerate(heads):
        if h is not None:
            deps[h].append(k)
    out = []
    for k, t in enumerate(toks):
        if not re.fullmatch(r"[^\W\d_]+", t["form"]) or (t["form"][1:] and not t["form"][1:].islower()):
            continue
        if t["form"][0].isupper() and k > 0 and toks[k - 1]["form"] not in (".", "!", "?", "\"", "„", ":"):
            continue                              # part of a name (Ústavní soud, Nový Zéland)
        f = t["feats"]
        h = heads[k] if k < len(heads) else None
        head = toks[h] if h is not None and h < len(toks) else None
        subj = [toks[j] for j in deps.get(k, []) if toks[j].get("udeprel") == "nsubj"]
        if t["upos"] in ("ADJ", "DET") and t.get("udeprel") in ("amod", "det") and head and head["upos"] == "NOUN" \
                and all(f.get(x) and f.get(x) == head["feats"].get(x) for x in ("Case", "Number")):
            alts = _alternatives(t, idx, ("Gender", "Degree", "Polarity", "Variant"), ("Case", "Number"))
            kind = "agreement"
        elif t["upos"] == "NOUN" and f.get("Case") and len(preps := [toks[j] for j in deps.get(k, [])
                                                                    if toks[j]["upos"] == "ADP"
                                                                    and toks[j].get("udeprel") == "case"]) == 1:
            # not a case the preposition also governs (na + Acc / Loc: "na stůl" and "na stole")
            alts = _alternatives(t, idx, ("Number", "Gender", "Polarity"), ("Case",),
                                 banned=idx[2].get(preps[0]["lemma"], set()) | PREP_CASES.get(preps[0]["lemma"], set()))
            kind = "case"
        elif t["upos"] in ("VERB", "AUX") and f.get("VerbForm") == "Fin" and f.get("Number") and len(subj) == 1 \
                and subj[0]["feats"].get("Number") == f["Number"]:
            alts = _alternatives(t, idx, ("VerbForm", "Person", "Tense", "Mood", "Aspect", "Polarity", "Voice"),
                                 ("Number",))
            kind = "verb_form"
        elif t["upos"] == "VERB" and f.get("VerbForm") == "Part" and f.get("Voice") == "Act" and len(subj) == 1 \
                and subj[0]["upos"] in ("NOUN", "PRON") and subj[0]["feats"].get("Number") == f.get("Number"):
            alts = _alternatives(t, idx, ("VerbForm", "Voice", "Tense", "Aspect", "Polarity", "Gender"), ("Number",))
            kind = "verb_form"
        else:
            continue
        if alts:
            out.append((k, kind, alts))
    return out


class GrammarCorruption(DetSampler):
    """1-3 consecutive usable UD sentences (5-150 words) with 1-5 grammatical errors (at most one
    a sentence region: errors are at least 3 tokens apart), or none (`unchanged_share`)."""
    name = "grammar_corruption"
    version = "1"
    SUPPORTED = {"error_source": ("synthetic",)}

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        rng = ctx.rng(task["id"], "grammar", doc["id"])
        n = rng.randint(*spec.get("sentences", [1, 3]))
        lo, hi = spec["length_words"]
        cands = []
        for k in range(len(sents) - n + 1):
            run = sents[k:k + n]
            if all(_usable(s) for _, s in run):
                nw = sum(1 for _, s in run for t in s["tokens"] if t["upos"] != "PUNCT")
                if lo <= nw <= hi and "\n" not in doc["text"][run[0][0][0]:run[-1][0][1]]:
                    cands.append((run[0][0][0], run[-1][0][1]))
        rng.shuffle(cands)
        idx = None
        for span in cands[:5]:
            toks = _tokens_in(doc, span)
            if not toks:
                continue
            params = self.params(ctx, task, spec, doc)
            params["error_source"] = "synthetic"
            raw = doc["text"][span[0]:span[1]]
            src = source_ref(doc, span, "main", "text")
            if rng.random() < float(spec.get("unchanged_share", 0.15)):
                return make_instance(task_id=task["id"], parameters=params, input={"text": raw}, sources=[src],
                                     sampler=self.info(), seed=ctx.seed, strata=stratum)
            idx = idx or forms_index(doc)
            cand = grammar_candidates(toks, _heads(doc, span), idx)
            if not cand:
                continue
            want = min(rng.randint(1, int(spec.get("max_errors", 5))), max(1, len(toks) // 6))
            rng.shuffle(cand)
            chosen, used = [], set()
            for k, typ, alts in cand:
                if len(chosen) >= want:
                    break
                if any(abs(k - j) < 3 for j in used):
                    continue
                t = toks[k]
                chosen.append([t["start"], t["end"], _case_like(rng.choice(alts), t["form"]), typ])
                used.add(k)
            seed = seed_of(ctx, task["id"], "grammar", doc["id"])
            if params.get("also_spelling") and rng.random() < 0.6:
                lex, digest = lexicon(ctx.pool)
                taken = [(s, e) for s, e, _, _ in chosen]
                extra = spelling_edits(raw, rng.randint(1, 2), random.Random(seed), lex, SPELLING_TYPES - {"capitalization"})
                extra = [e for e in extra if all(e[1] <= a or e[0] >= b for a, b in taken)]
                room = int(0.3 * len(raw.split())) - len(chosen)    # the catalogue's edit ratio <= 0.3
                chosen += extra[:max(0, room)]
                lexinfo = {"min_count": LEXICON_MIN, "sha16": digest}
            else:
                lexinfo = None
            tp = {"edits": sorted(chosen), "recipe": {"rule": f"{self.name}-{self.version}", "seed": seed,
                                                       "ud": ud.version(), **({"lexicon": lexinfo} if lexinfo else {})}}
            return make_instance(task_id=task["id"], parameters=params,
                                 input={"text": apply_transform("replace_spans", raw, tp)}, sources=[src],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum,
                                 derived=[{"field": "text", "kind": "transform", "transform": "replace_spans",
                                           "params": tp}])
        return None


class GrammarTarget(LocalGenerator):
    """The original treebank span; one typed edit per corrupted word (the inverse)."""
    name = "grammar_inverse"
    version = "1"
    method = "deterministic"
    tools = {"ud_czech": ud.version()}

    def target(self, instance):
        original = main_text(self.pool, instance)
        d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
        edits, shift = [], 0
        for s, e, new, typ in (d["params"]["edits"] if d else []):
            a = s + shift
            edits.append({"original": new, "replacement": original[s:e], "start": a, "end": a + len(new),
                          "type": "MORPH" if typ in GRAMMAR_KINDS else "SPELL"})
            shift += len(new) - (e - s)
        return {"text": original, "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, EDIT_TYPES)
        if not rec["parameters"].get("also_spelling"):
            p += ["a spelling edit without also_spelling" for e in target["edits"] if e["type"] == "SPELL"]
        n = len(rec["input"]["text"].split())
        if len(target["edits"]) > 0.3 * n:
            p.append(f"{len(target['edits'])} edits for {n} words (at most 30 %)")
        return p


SAMPLERS = [GrammarCorruption()]
GENERATORS = [GrammarTarget]
TASKS = {"corr.grammar_correct": ("grammar_corruption", "grammar_inverse")}
