"""Minimal pairs (gen.minimal_pairs, #28/#33): real sentences changed in exactly one property,
deterministically, route `ud_gold`.

The input is 1-3 consecutive sentences of a UD Czech treebank paragraph (the manual annotation
says where the property is) and the requested change (`property`, a given text); the target is
one record {puvodni, zmenena} per sentence that has the property, in text order (sentences
without it are left out; none: []). Three properties are made, each by rule:

* **negation** (`zápor`): the predicate of a one-clause sentence is negated. The negated word is
  the finite verb or l-participle (podpořil -> nepodpořil, by přišel -> by nepřišel), the future
  auxiliary (bude -> nebude), the copula (je -> není) or the passive auxiliary (byl postaven ->
  nebyl postaven). Its new form is the form of the same lemma, UPOS and features with
  Polarity=Neg attested in the UD Czech treebanks (at least twice, one form for 95 %; MorfFlex is
  not installed). Sentences with another clause (advcl, ccomp, csubj, acl, parataxis, a verbal
  conj), a negation already, an imperative, an indefinite or quantifying word whose meaning or
  form changes under negation (někdo -> nikdo, každý, všichni, už, ještě, také, jen, ...) are not
  used: there the opposite is not a one-word change (the teacher cases of the catalogue).
  Every sentence of the instance is negated.
* **date**: day-month dates ("12. května [1920]") and years after "roku / v roce / rok / r."
  are recognized on the tokens; any other four-digit number 1000-2099, a numeric date (12. 5.)
  or a year range makes the sentence unusable (the instance is not made). Changes: an explicit
  new date or year for a one-sentence instance ("datum na 14. května 1920", "rok na 1925"; a
  new day 1-28, or another month with a day up to 28), or a shift of every year by 1-10 years
  ("posuň každý letopočet o 3 roky později"), applied to every sentence (a sentence with a
  day-month date without a year makes a shift instance unusable).
* **quantity**: a number in digits counting a noun (UD nummod / nummod:gov), not in a date.
  The new number keeps the agreement class of the old one, so no other word changes: 2-4
  stays 2-4, a number of five or more stays one (not ending in 1-4 above 20, where the noun's
  case varies). Explicit new number for one sentence ("počet na 85"), or every number ten times
  larger (numbers 2-4 are not used then).

`edge_share` (default 0.1) of the date and quantity instances have no sentence with the
property: the target is [] (the catalogue's edge case). Negation instances always change every
sentence.

Every changed sentence is re-checked with UDPipe (spec `annotation: {store, model}` as for the
tool routes, #52): input and changed sentence must tokenize into the same number of words with
the same lemma except the changed words; a negated word must be analysed with the same lemma and
Polarity=Neg (by the tool, or by a UD treebank reading of the form). Validation recomputes the
target from the treebank and the recorded plan and repeats the check.

Not made (teacher or MorfFlex cases of the catalogue): number, tense, person_name, place,
modality, certainty; negative concord; numerals in words.
"""

from __future__ import annotations

import calendar
import re

from ..interfaces import LocalGenerator, Reject
from ..sample import SpecError
from ..schema import make_instance, source_ref
from . import ud
from .agreement import MIN_ATTESTED, MIN_SHARE, lexicon, passage_tokens, readings, runs
from .common import DetSampler, configured_values

VERSION = "2"
PROPERTIES = ("negation", "date", "quantity")
MONTHS = ("ledna", "února", "března", "dubna", "května", "června", "července", "srpna", "září", "října",
          "listopadu", "prosince")
MONTH_LEMMAS = {"leden", "únor", "březen", "duben", "květen", "červen", "červenec", "srpen", "září", "říjen",
                "listopad", "prosinec"}
YEAR_CUES = {"roku", "roce", "rok", "r."}
# words whose meaning or form changes under negation (negative concord, quantifier scope, focus
# particles): such sentences are not negated by rule
NEG_SENSITIVE = {"vždy", "vždycky", "také", "taky", "též", "už", "již", "ještě", "oba", "všechen", "každý", "jen",
                 "jenom", "pouze", "dokonce", "alespoň", "aspoň", "hlavně", "zejména", "i", "rovněž", "stále",
                 "pořád", "až", "teprve", "sám", "celý", "všude", "kdokoli", "cokoli", "kdekoli", "kdykoli", "jakýkoli",
                 "kterýkoli", "mnoho", "hodně", "většina", "zcela", "úplně", "spíše"}
CLAUSAL = {"advcl", "ccomp", "csubj", "acl", "parataxis", "list", "reparandum", "dislocated", "orphan"}
DIGITS = re.compile(r"^\d+$")
BIG = {"tisíc", "tisíce", "tisících", "tisícům", "tis.", "mil.", "mld.", "milion", "miliony", "milionů", "milión",
       "milióny", "miliónů", "miliarda", "miliardy", "miliard", "bilion", "bilionů"}
EMPTY_PROPERTIES = ("date", "quantity")
FIELDS = {"puvodni": {"type": "str", "verbatim": True, "label": "původní věta"},
          "zmenena": {"type": "str", "label": "změněná věta"}}


def _cz_years(k: int) -> str:
    return f"{k} rok" if k == 1 else f"{k} roky" if k < 5 else f"{k} let"


def few(n: int) -> bool:
    return 2 <= n <= 4


def many(n: int) -> bool:
    """Five or more, not ending in 1-4 above 20 (where the counted noun's case varies)."""
    return n >= 5 and not (n > 20 and n % 10 in (1, 2, 3, 4))


def nearby(n: int) -> list[int]:
    """Other numbers of the same class within a factor of three, rounded to two significant digits."""
    out = set()
    for f in (0.4, 0.5, 0.6, 0.75, 0.8, 1.2, 1.25, 1.5, 2, 2.5, 3):
        x = n * f
        if x >= 100:
            mag = 10 ** (len(str(int(x))) - 2)
            x = round(x / mag) * mag
        x = int(round(x))
        if x != n and many(x):
            out.add(x)
    return sorted(out) or [x for x in range(5, 21) if x != n]


# ----------------------------------------------------------------------------- analysis

def _sentences(toks: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for t in toks:
        if not out or out[-1][0]["sent"] != t["sent"]:
            out.append([])
        out[-1].append(t)
    return out


def dates(sent: list[dict]) -> tuple[list[dict] | None, str]:
    """The dates of a sentence: [{kind: daymonth | year, day, month, year: token indices}], or
    None with a reason if a number could be a date the rules do not read."""
    out, used = [], set()
    forms = [t["form"] for t in sent]
    for k, t in enumerate(sent):
        f = t["form"]
        if DIGITS.match(f) and k + 2 < len(sent) and forms[k + 1] == "." and forms[k + 2].lower() in MONTHS \
                and 1 <= int(f) <= 31:
            d = {"kind": "daymonth", "day": k, "month": k + 2, "year": None}
            if k + 3 < len(sent) and DIGITS.match(forms[k + 3]) and len(forms[k + 3]) == 4:
                d["year"] = k + 3
            out.append(d)
            used |= {k, k + 2} | ({d["year"]} if d["year"] is not None else set())
        elif DIGITS.match(f) and k + 2 < len(sent) and forms[k + 1] == "." and DIGITS.match(forms[k + 2]):
            return None, "a numeric date"
    for k, t in enumerate(sent):
        f = t["form"]
        if k in used or not (DIGITS.match(f) and len(f) == 4 and 1000 <= int(f) <= 2099):
            continue
        prev = sent[k - 1]["form"].lower() if k else ""
        nxt = forms[k + 1] if k + 1 < len(sent) else ""
        if prev in ("-", "–", "—", "až") or nxt in ("-", "–", "—"):
            return None, "a year range"
        if prev in YEAR_CUES or (k >= 2 and forms[k - 1] == "." and sent[k - 2]["form"].lower() == "r"):
            out.append({"kind": "year", "day": None, "month": None, "year": k})
            used.add(k)
        else:
            return None, "a four-digit number that may be a year"
    for d in out:
        y = d["year"]
        if y is not None and y + 1 < len(sent) and forms[y + 1] in ("-", "–", "—"):
            return None, "a year range"
    return out, ""


def quantities(sent: list[dict], date_tokens: set) -> tuple[list[int] | None, str]:
    """Token indices of numbers in digits counting a following noun, or None if any other number
    is in the sentence (a numeral in words, a decimal, an ordinal, an identifier, a number of
    thousands or millions): then "the number" of the sentence would be unclear."""
    out = []
    for k, t in enumerate(sent):
        if k in date_tokens:
            continue
        has_digit = any(c.isdigit() for c in t["form"])
        if t["upos"] == "NUM" and not has_digit:
            return None, "a numeral in words"
        if not has_digit:
            continue
        if not DIGITS.match(t["form"]):
            return None, "a number with a separator"
        nxt = sent[k + 1]["form"] if k + 1 < len(sent) else ""
        if nxt in (".", ",", ":", "/") and k + 2 < len(sent) and DIGITS.match(sent[k + 2]["form"]):
            return None, "a number with a separator"
        if nxt == "." and k + 1 < len(sent) - 1:
            return None, "an ordinal"
        if nxt.lower() in BIG:
            return None, "a number of thousands or millions"
        if t["deprel"] in ("nummod", "nummod:gov") and t["upos"] == "NUM" and t["h"] is not None and t["h"] > t["i"]:
            out.append(k)
        else:
            return None, "a number that does not count a following noun"
    return out, ""


def _date_tokens(ds: list[dict]) -> set:
    return {d[x] for d in ds for x in ("day", "month", "year") if d[x] is not None}


def negation_word(sent: list[dict]) -> tuple[dict | None, str]:
    """The word to negate in a one-clause sentence, or None with a reason."""
    roots = [t for t in sent if t["h"] is None]
    if len(roots) != 1:
        return None, "not one root"
    root = roots[0]
    if sent[-1]["form"] in ("?", "!") or not sent[0]["form"][:1].isupper():
        return None, "a question, an exclamation or a fragment"
    for t in sent:
        if t["feats"].get("Polarity") == "Neg" or t["lemma"] in ("ne", "ani", "nikdo", "nic", "nikdy", "nikde",
                                                                   "žádný", "nijak"):
            return None, "already negative"
        if t["feats"].get("PronType") in ("Int", "Rel") and t["upos"] in ("PRON", "DET", "ADV"):
            return None, "an interrogative or relative word"
        if t["lemma"] in NEG_SENSITIVE or (t["lemma"].startswith("ně") and t["upos"] in ("PRON", "DET", "ADV")):
            return None, f"a word sensitive to negation ({t['lemma']})"
        if t["udeprel"] in CLAUSAL:
            return None, f"another clause ({t['deprel']})"
        if t["udeprel"] == "conj" and t["upos"] in ("VERB", "AUX") or t["udeprel"] == "conj" and \
                any(c["udeprel"] in ("cop", "aux", "nsubj") for c in sent if c["h"] == t["i"]):
            return None, "coordinated predicates"
        if t["feats"].get("Mood") == "Imp":
            return None, "an imperative"
    kids = [t for t in sent if t["h"] == root["i"]]
    fut = [t for t in kids if t["udeprel"] == "aux" and t["lemma"] == "být" and t["feats"].get("Tense") == "Fut"]
    cop = [t for t in kids if t["udeprel"] == "cop"]
    passive = [t for t in kids if t["deprel"] == "aux:pass"]
    if fut:
        return fut[0], ""
    if cop:
        return cop[0], ""
    if passive:
        return passive[0], ""
    if root["upos"] not in ("VERB", "AUX"):
        return None, "a predicate without a verb"
    vf = root["feats"].get("VerbForm")
    if vf == "Fin" or (vf == "Part" and root["feats"].get("Tense") == "Past"):
        return root, ""
    return None, f"a predicate of the form {vf}"


def negated_form(tok: dict) -> str | None:
    """The attested form with Polarity=Neg of the token's lemma, UPOS and features."""
    feats = dict(tok["feats"])
    feats["Polarity"] = "Neg"
    forms = lexicon()[0].get((tok["lemma"], tok["upos"], tuple(sorted(feats.items()))))
    if not forms:
        return None
    form, n = forms.most_common(1)[0]
    if n < MIN_ATTESTED or n / sum(forms.values()) < MIN_SHARE or not form.startswith("ne"):
        return None
    return form[:1].upper() + form[1:] if tok["form"][:1].isupper() else form


# ----------------------------------------------------------------------------- plans

def analyse(toks: list[dict], prop: str) -> tuple[list[dict] | None, str]:
    """Per sentence: {start, end, found: [...] } (found empty: no property), or None + reason."""
    out = []
    for sent in _sentences(toks):
        a, b = sent[0]["start"], sent[-1]["end"]
        if prop == "negation":
            w, why = negation_word(sent)
            if w is None:
                return None, why
            form = negated_form(w)
            if form is None:
                return None, f"no attested negative form of {w['form']}"
            out.append({"start": a, "end": b, "found": [{"start": w["start"], "end": w["end"], "form": w["form"],
                                                         "new": form}]})
            continue
        ds, why = dates(sent)
        if ds is None:
            return None, why
        if prop == "date":
            out.append({"start": a, "end": b, "found": [
                {k: (None if d[k] is None else [sent[d[k]]["start"], sent[d[k]]["end"], sent[d[k]]["form"]])
                 for k in ("day", "month", "year")} | {"kind": d["kind"]} for d in ds]})
        else:
            qs, why = quantities(sent, _date_tokens(ds))
            if qs is None:
                return None, why
            out.append({"start": a, "end": b, "found": [[sent[k]["start"], sent[k]["end"], sent[k]["form"]]
                                                        for k in qs]})
    return out, ""


def _valid_shift(d: dict, k: int) -> bool:
    """The date `d` (a year, or a day-month date with a year) shifted by k years is still a date."""
    y = int(d["year"][2]) + k
    if not 1000 <= y <= 2099:
        return False
    if d["kind"] != "daymonth":
        return True
    month = MONTHS.index(d["month"][2].lower()) + 1
    return int(d["day"][2]) <= calendar.monthrange(y, month)[1]


def draw_change(prop: str, sents: list[dict], rng) -> tuple[dict | None, str]:
    """The change of an instance (part of the plan) and the property text shown, or None."""
    found = [s for s in sents if s["found"]]
    if prop == "negation":
        return {"kind": "negate"}, "zápor"
    if prop == "date":
        if len(sents) == 1 and len(found) == 1 and len(found[0]["found"]) == 1 and rng.random() < 0.6:
            d = found[0]["found"][0]
            if d["kind"] == "daymonth" and int(d["day"][2]) <= 28:
                day, month = int(d["day"][2]), MONTHS.index(d["month"][2].lower())
                if rng.random() < 0.5:
                    new_day = rng.choice([x for x in range(1, 29) if x != day])
                    new_month = month
                else:
                    new_day, new_month = day, rng.choice([m for m in range(12) if m != month])
                shown = f"{new_day}. {MONTHS[new_month]}" + (f" {d['year'][2]}" if d["year"] else "")
                return {"kind": "set_date", "day": new_day, "month": new_month}, f"datum na {shown}"
            if d["kind"] == "year":
                y = int(d["year"][2])
                new = y + rng.choice([x for x in range(-20, 21) if x and 1000 <= y + x <= 2099])
                return {"kind": "set_year", "year": new}, f"rok na {new}"
        if any(d["year"] is None for s in found for d in s["found"]):
            return None, "a day-month date without a year (a year shift would not change it)"
        # a shift every date survives: the years in range, and each full date a calendar date in
        # its new year (29. února only to leap years); never a changed day or month
        shifts = [k for k in range(-10, 11) if k and all(_valid_shift(d, k) for s in found for d in s["found"])]
        if not shifts:
            return None, "no year shift keeps every date valid"
        k = rng.choice(shifts)
        word = "později" if k > 0 else "dříve"
        return {"kind": "shift_years", "by": k}, f"každý letopočet o {_cz_years(abs(k))} {word}"
    # quantity
    nums = [int(q[2]) for s in found for q in s["found"]]
    if not all(few(n) or many(n) for n in nums):
        return None, "a number whose agreement class is unclear (1, or ending in 1-4 above 20)"
    if len(sents) == 1 and len(nums) == 1 and (rng.random() < 0.7 or few(nums[0])):
        n = nums[0]
        cands = [x for x in range(2, 5) if x != n] if few(n) else nearby(n)
        new = rng.choice(cands)
        return {"kind": "set_number", "value": new}, f"počet na {new}"
    if any(few(n) for n in nums):
        return None, "a number 2-4 (ten times larger would change the noun's case)"
    return {"kind": "times_ten"}, "každý počet desetkrát větší"


def apply_change(text: str, sents: list[dict], change: dict) -> list[dict]:
    """The target records: {puvodni, zmenena} for each sentence with the property."""
    recs = []
    for s in sents:
        if not s["found"]:
            continue
        edits = []                       # (start, end, new)
        for f in s["found"]:
            k = change["kind"]
            if k == "negate":
                edits.append((f["start"], f["end"], f["new"]))
            elif k == "set_date":
                edits.append((f["day"][0], f["day"][1], str(change["day"])))
                edits.append((f["month"][0], f["month"][1], MONTHS[change["month"]]))
            elif k == "set_year":
                edits.append((f["year"][0], f["year"][1], str(change["year"])))
            elif k == "shift_years":
                edits.append((f["year"][0], f["year"][1], str(int(f["year"][2]) + change["by"])))
            elif k == "set_number":
                edits.append((f[0], f[1], str(change["value"])))
            elif k == "times_ten":
                edits.append((f[0], f[1], str(int(f[2]) * 10)))
        new, cur = [], s["start"]
        for a, b, rep in sorted(e for e in edits if text[e[0]:e[1]] != e[2]):
            new.append(text[cur:a] + rep)
            cur = b
        new.append(text[cur:s["end"]])
        recs.append({"puvodni": text[s["start"]:s["end"]], "zmenena": "".join(new)})
    return recs


# ----------------------------------------------------------------------------- UDPipe re-check

def recheck(tool, old: str, new: str, prop: str) -> list[str]:
    """UDPipe analysis of the original and the changed sentence (see the module docstring)."""
    def words(text):
        sents, dropped = tool(text)
        if dropped:
            return None
        return [t for s in sents for t in s[2]]
    a, b = words(old), words(new)
    if a is None or b is None:
        return ["UDPipe could not anchor the sentence"]
    if len(a) != len(b):
        return [f"UDPipe: {len(a)} words in the original, {len(b)} in the changed sentence"]
    problems, changed = [], 0
    for x, y in zip(a, b):
        if x[0] == y[0]:
            continue
        changed += 1
        if prop == "negation":
            neg = "Polarity=Neg" in y[4] or any(r[0] == x[1] and ("Polarity", "Neg") in r[2] for r in readings(y[0]))
            same = y[1] == x[1] or any(r[0] == x[1] for r in readings(y[0]))
            if not (neg and same):
                problems.append(f"„{y[0]}“ is not a negative form of {x[1]}")
        elif prop == "date":
            if not (DIGITS.match(y[0]) or y[0].lower() in MONTHS):
                problems.append(f"„{y[0]}“ is not a day, month or year")
        elif not DIGITS.match(y[0]):
            problems.append(f"„{y[0]}“ is not a number")
    if not changed:
        problems.append("UDPipe finds no changed word")
    if prop == "negation" and changed != 1:
        problems.append(f"{changed} words changed by negation, one expected")
    return problems


def _tool(spec_conf: dict | None):
    from .tool_annotation import store_of
    if not spec_conf:
        return None
    return store_of(spec_conf).tool()


# ----------------------------------------------------------------------------- sampler / generator

class MinimalPairPassages(DetSampler):
    """1-3 consecutive sentences of a UD treebank paragraph with the property (or, edge_share,
    without it) and a drawn change; unusable sentences skip the instance."""
    name = "minimal_pair_passages"
    version = VERSION
    SUPPORTED = {"property": PROPERTIES}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if configured_values(spec, "property") is None:
            raise SpecError(f"{task['id']}: sampler {self.name} needs parameters.property configured")

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        p = self.params(ctx, task, spec, doc)
        if p is None or p.get("property") not in PROPERTIES:
            return None
        prop = p["property"]
        rng = ctx.rng(task["id"], "pairs", doc["id"])
        want_empty = prop in EMPTY_PROPERTIES and ctx.u(task["id"], "empty", doc["id"]) < float(spec.get("edge_share", 0.1))
        smax = 1 if prop == "negation" and ctx.u(task["id"], "one", doc["id"]) < 0.5 else 3
        conf = {"length_words": spec["length_words"], "sentences": [1, min(smax, int(spec.get("max_sentences", 3)))]}
        # an empty instance is taken only from a document that also has a usable change, so that
        # edge_share is the share of empty instances whatever the property's yield
        change_at = absent_at = None
        for span in runs(doc, sents, conf, rng)[:40]:
            toks = passage_tokens(doc, span)
            if toks is None:
                continue
            ana, _why = analyse(toks, prop)
            if ana is None:
                continue
            if not any(s["found"] for s in ana):
                absent_at = absent_at or (span, ana, None, "")
            elif change_at is None:
                change, shown = draw_change(prop, ana, rng)
                if change is not None:
                    change_at = (span, ana, change, shown)
            if change_at and (absent_at or not want_empty):
                break
        if change_at is None or (want_empty and absent_at is None):
            return None
        span, ana, change, shown = change_at
        if want_empty:
            span, ana = absent_at[0], absent_at[1]
            change, shown = draw_change(prop, ana, rng)       # the generic change: every year, every number
        params = dict(p, n_sentences=len(ana))
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": doc["text"][span[0]:span[1]], "property": shown},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "construction": "absent" if want_empty else "change",
                                     "change": change},
                             derived=[{"field": "property", "kind": "given", "rule": f"minimal_pair_{prop}"}])


class MinimalPairRules(LocalGenerator):
    """The records of the changed sentences, recomputed from the treebank and the plan, each
    changed sentence re-checked with UDPipe."""
    name = "minimal_pair_rules"
    version = VERSION
    method = "annotation"
    route = "ud_gold"
    tools = {"annotation": "UD Czech treebanks (manual UPOS, features, dependencies)",
             "lexicon": "negative forms of lemma + UPOS + features attested in all UD Czech treebanks "
                        "(>= 2, one form >= 95 %)",
             "check": "UDPipe re-analysis of every changed sentence (spec annotation.model)"}
    conf: dict | None = None

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        self.conf = spec.get("annotation")
        if not self.conf and not spec.get("no_recheck"):
            raise SpecError(f"{task['id']}: {self.name} re-checks every sentence with UDPipe: give "
                            "annotation: {store: PATH[, model: PATH]} (or no_recheck: true in tests)")

    def _recompute(self, inst) -> list[dict]:
        main = next(s for s in inst["sources"] if s["role"] == "main")
        doc = self.pool.get(main["doc_id"]) if self.pool else None
        if doc is None:
            raise Reject("the source document is not in the pool")
        toks = passage_tokens(doc, (main["start"], main["end"]))
        if toks is None:
            raise Reject("the passage has no usable UD annotation")
        prop = inst["parameters"]["property"]
        ana, why = analyse(toks, prop)
        if ana is None:
            raise Reject(f"the passage is not usable for {prop}: {why}")
        change = inst["strata"]["change"]
        if change["kind"] == "shift_years" and not all(_valid_shift(d, change["by"]) for x in ana for d in x["found"]):
            raise Reject("the year shift makes a date that does not exist (e.g. 29. února in a non-leap year)")
        return apply_change(inst["input"]["text"], ana, change)

    def _check(self, prop: str, recs: list[dict]) -> list[str]:
        tool = _tool(self.conf)
        if tool is None:
            return []
        out = []
        for r in recs:
            out += [f"„{r['puvodni'][:40]}…“: {p}" for p in recheck(tool, r["puvodni"], r["zmenena"], prop)]
        return out

    def target(self, instance):
        recs = self._recompute(instance)
        problems = self._check(instance["parameters"]["property"], recs)
        if problems:
            raise Reject("; ".join(problems[:4]))
        return {"fields": FIELDS, "records": recs}

    def validate(self, rec, target):
        try:
            recs = self._recompute(rec)
        except Reject as e:
            return [str(e)]
        problems = []
        if target.get("records") != recs:
            problems.append("the records differ from the ones recomputed from the treebank and the plan")
        for r in target.get("records") or []:
            if r["puvodni"] not in rec["input"]["text"]:
                problems.append("puvodni is not a sentence of the input")
            if r["puvodni"] == r["zmenena"]:
                problems.append("a record without a change")
        if rec["strata"].get("construction") == "absent" and target.get("records"):
            problems.append("an instance without the property has records")
        return problems + self._check(rec["parameters"]["property"], target.get("records") or [])

    def generation(self):
        g = super().generation()
        if self.conf:
            from .tool_annotation import store_of
            g["tools"] = {**(g.get("tools") or {}), "udpipe": {**store_of(self.conf).identity(),
                                                                "use": "re-check of every changed sentence"}}
        return g


SAMPLERS = [MinimalPairPassages()]
GENERATORS = [MinimalPairRules]
TASKS: dict = {}
