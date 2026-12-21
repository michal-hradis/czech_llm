"""Teacher route for morphology (#23): lemmas, parts of speech and features of general corpus text
without manual annotation.

The UD route of #22 (`det/morphology.py`) labels UD treebank sentences with their manual
annotation (gold). This route labels passages of the general corpus (contemporary, historical
transcriptions, suitable OCR) with a teacher LLM (silver). Both routes produce the same task
semantics and canonical target (`token_annotation`: tokens with form, offsets, upos, lemma or the
requested feats; `selected` token indices), so the #3 renderers and validators treat them alike.
The catalogue names the route (`generation.routes.teacher`): its own source selection (no
`ud_annotation` requirement) and method `teacher`; the record says `generation.route: teacher`.

* **Tokens by code.** `tokens()` splits a passage into words (`\\w+`) and punctuation marks, with
  exact offsets. Only passages in which every whitespace token holds one word (punctuation aside)
  are used, as in the UD route, so every rendering has the same units; passages with forms that
  UD splits into two words (abych, kdyby, naň), line-break hyphenation, or several words in one
  whitespace token (3,5; Frýdek-Místek) are skipped.
* **The teacher answers per token id**: UPOS for every token; for lemmatization also the lemma,
  for feature identification also the requested UD features of the selected word. It never gives
  offsets or forms.
* **Checks** (`MorphTeacher.validate`): every id exactly once; UPOS from the UD inventory;
  punctuation tagged PUNCT and only punctuation; digits NUM (or ADJ for ordinals); lemma case
  (lowercase unless PROPN or an all-capital form) and plausibility (it shares the form's first
  letter after removing ne-/nej-, unless a known suppletive lemma); the dictionary convention has
  no period lemmas; requested features present with UD values and observed with that UPOS in UD
  Czech; and **agreement with UD Czech** on frequent forms that the treebanks always analyse one
  way (contemporary text only; historical forms may legitimately differ).
* **The UD Czech lexicon** (`lexicon()`) is computed once from the train files of the local UD
  treebanks (data/raw/ud) and cached under $CZECH_CORPUS_DATA/cache. Without the treebanks the
  lexicon checks are not done, and the record says so (`generation.checks_skipped`).

Not done: UDPipe or MorfFlex (not installed) as a second annotator; a judge; historical-spelling
normalization before tagging.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from czech_bench.cases import period_group
from czech_bench.text import letter_ratio
from czech_tasks.render import ud_names

from . import units
from .answers import parse_json
from .det import ud
from .det.morphology import AMBIGUOUS, CASE_FEATS, PERIOD_LEMMAS
from .interfaces import Reject, Sampler, TeacherGenerator, configured_values
from .schema import make_instance, sha16, source_ref

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
# forms that UD Czech splits into two syntactic words (aby = aby + by, naň = na + něj)
MWT_FALLBACK = {"aby", "abych", "abys", "abychom", "abyste", "kdyby", "kdybych", "kdybys", "kdybychom",
                "kdybyste", "naň", "oň", "zaň", "proň", "nač", "oč", "zač", "poň", "přeň", "skrzeň", "zaňž", "naňž"}
SUPPLETIVE_LEMMAS = {"být", "jít", "člověk", "dobrý", "zlý", "malý", "velký", "dítě", "rok", "já", "ty", "on", "my",
                     "vy", "se", "můj", "tvůj", "svůj", "náš", "váš", "jeho", "ten", "dobře", "špatně", "mnoho",
                     "málo", "brzy", "hodně", "jeden", "kdo", "co"}
DIGITS = re.compile(r"\d+")
LINE_HYPHEN = re.compile(r"\w[-=¬]\s*\n")          # a word broken over a line (also the old "=" and "¬")
# a sentence: starts with a capital (or an opening quote / dash), ends with sentence punctuation;
# headings, list items and table rows are not used
SENTENCE_LIKE = re.compile(r"^[\"„“'(—–-]?\s*[^\W\d_][^\n]*(?:\n[^\n]+)*?[.!?…][\"“”'»)]*$", re.S)
LEXICON_SCHEMA = 2
FEATURE_UPOS = {"NOUN", "PROPN", "ADJ", "PRON", "DET", "NUM", "VERB", "AUX"}    # words asked about in feature_identify
MIN_COUNT, MIN_SHARE = 20, 0.98          # a form UD Czech analyses one way: seen >= 20 times, >= 98 % one analysis


# ----------------------------------------------------------------------------- tokens

def tokens(text: str) -> list[dict] | None:
    """Words and punctuation marks with offsets, or None if the passage does not have one word
    per whitespace token (punctuation aside)."""
    toks = [{"start": m.start(), "end": m.end(), "form": m.group(), "punct": not re.match(r"\w", m.group())}
            for m in TOKEN_RE.finditer(text)]
    for m in re.finditer(r"\S+", text):
        inside = [t for t in toks if t["start"] >= m.start() and t["end"] <= m.end() and not t["punct"]]
        if len(inside) > 1:
            return None
    return toks


def is_mwt(form: str) -> bool:
    return form.lower() in (lexicon().get("mwt") or MWT_FALLBACK)


# ----------------------------------------------------------------------------- the UD Czech lexicon

def _cache_path() -> Path:
    return ud.UD_DIR.parent.parent / "cache" / f"ud_lexicon-{sha16(ud.version())}.json"


@lru_cache(maxsize=1)
def lexicon() -> dict:
    """{version, analyses: form (lower case) -> [[lemma, upos, count], ...] for forms seen >= 3
    times, feats: form -> feature names seen with it under its most frequent UPOS, upos_feats:
    upos -> feature names, mwt: forms of multiword tokens}; {} without the treebanks."""
    files = sorted(ud.UD_DIR.glob("UD_Czech-*/*train*.conllu"))
    if not files:
        return {}
    version = ud.version()
    path = _cache_path()
    if path.exists():
        lex = json.loads(path.read_text(encoding="utf-8"))
        if lex.get("version") == version and lex.get("schema") == LEXICON_SCHEMA:
            lex["mwt"] = set(lex["mwt"])
            return lex
    ana: dict = defaultdict(Counter)
    feats: dict = defaultdict(lambda: defaultdict(set))         # form -> upos -> feature names
    upos_feats: dict = defaultdict(set)
    mwt: set = set()
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip() or line.startswith("#"):
                    continue
                cols = line.rstrip("\n").split("\t")
                if "-" in cols[0]:
                    mwt.add(cols[1].lower())
                    continue
                if "." in cols[0]:
                    continue
                form = cols[1].lower()
                ana[form][(cols[2], cols[3])] += 1
                fs = [kv.split("=", 1)[0] for kv in cols[5].split("|") if "=" in kv]
                feats[form][cols[3]].update(fs)
                upos_feats[cols[3]].update(fs)
    top = {f: c.most_common(1)[0][0][1] for f, c in ana.items()}
    lex = {"version": version, "schema": LEXICON_SCHEMA, "files": [p.name for p in files],
           "analyses": {f: [[lem, up, n] for (lem, up), n in c.most_common(4)]
                        for f, c in ana.items() if sum(c.values()) >= 3},
           "feats": {f: sorted(v[top[f]]) for f, v in feats.items() if sum(ana[f].values()) >= 3},
           "upos_feats": {u: sorted(v) for u, v in upos_feats.items()}, "mwt": sorted(mwt)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(lex, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    lex["mwt"] = mwt
    return lex


def fixed_analysis(form: str) -> tuple[str, str] | None:
    """(lemma, upos) if UD Czech analyses the form one way (frequent and unambiguous)."""
    a = (lexicon().get("analyses") or {}).get(form.lower())
    if not a:
        return None
    total = sum(n for *_, n in a)
    lemma, upos, n = a[0]
    return (lemma, upos) if total >= MIN_COUNT and n / total >= MIN_SHARE else None


# ----------------------------------------------------------------------------- sampler

def _period(doc: dict) -> str:
    return "contemporary" if period_group(doc.get("period")) in ("contemporary", "1945-1989") else "historical"


class MorphPassage(Sampler):
    """1-3 consecutive sentences of a general corpus document (spec `sentences`, default [1, 3])
    within the length range, tokenized by code; for selected modes the words to ask about (a form
    unique in the input). Documents of the UD treebanks are left to the annotation route."""
    name = "morph_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        if doc.get("source") == "ud":
            return None
        text = doc["text"]
        rng = ctx.rng(task["id"], "morph", doc["id"])
        pos = int(ctx.u(task["id"], "pos", doc["id"]) * len(text))
        lo_c, hi_c = max(0, pos - 3000), min(len(text), pos + 3000)
        sents = units.sentence_spans(text, lo_c, hi_c)
        if lo_c > 0:                     # the window may cut its first and last sentence
            sents = sents[1:]
        if hi_c < len(text):
            sents = sents[:-1]
        n = rng.randint(*spec.get("sentences", [1, 3]))
        lo, hi = spec["length_words"]
        cands = []
        for k in range(len(sents) - n + 1):
            a, b = sents[k][0], sents[k + n - 1][1]
            span = text[a:b]
            nw = len(re.findall(r"\w+", span))
            if lo <= nw <= hi and SENTENCE_LIKE.match(span) and not LINE_HYPHEN.search(span) and "\n\n" not in span:
                cands.append((a, b))
        rng.shuffle(cands)
        for a, b in cands[:6]:
            span = text[a:b]
            toks = tokens(span)
            if not toks or any(is_mwt(t["form"]) for t in toks):
                continue
            window = text[max(0, a - 400):b + 400]
            if not ctx.text_ok(window, {**spec, "max_chars": 10**6}) or letter_ratio(span) < 0.6:
                continue
            inst = self._make(ctx, task, spec, doc, stratum, (a, b), toks, rng)
            if inst:
                return inst
        return None

    def _make(self, ctx, task, spec, doc, stratum, span, toks, rng):
        tid = task["id"]
        text = doc["text"][span[0]:span[1]]
        params = ctx.parameters(task, spec, doc)
        if "period" in params or tid == "morph.lemmatize":
            per = _period(doc)
            vals = configured_values(spec, task, "period") if "period" in (spec.get("parameters") or {}) else None
            if vals is not None and per not in vals:
                return None
            if tid == "morph.lemmatize":
                params["period"] = per
        counts = Counter(t["form"] for t in toks)
        unique = [k for k, t in enumerate(toks) if counts[t["form"]] == 1 and re.match(r"[^\W\d_]", t["form"])]
        inp = {"text": text}
        sources = [source_ref(doc, span, "main", "text")]
        derived = []
        if tid == "morph.feature_identify":
            known = [k for k in unique if set((lexicon().get("feats") or {}).get(toks[k]["form"].lower(), []))
                     & set(CASE_FEATS) and lexicon()["analyses"][toks[k]["form"].lower()][0][1] in FEATURE_UPOS]
            asked = params.get("features")
            if asked is not None and not isinstance(asked, list):
                asked = [asked]
            if asked and asked != ["all"]:
                pool_k = [k for k in known if set(asked) <= set(lexicon()["feats"][toks[k]["form"].lower()])]
            else:          # forms UD Czech does not know (historical spelling, rare words): "all"
                pool_k = known or [k for k in unique if len(toks[k]["form"]) >= 4]
            if not pool_k:
                return None
            k = pool_k[rng.randrange(len(pool_k))]
            seen = [f for f in CASE_FEATS if f in (lexicon().get("feats") or {}).get(toks[k]["form"].lower(), [])]
            if asked is not None:
                req = asked if asked == ["all"] else sorted(asked, key=CASE_FEATS.index)
            elif not seen or rng.random() < spec.get("all_share", 0.2):
                req = ["all"]
            else:
                req = sorted(rng.sample(seen, min(len(seen), rng.randint(1, 3))), key=CASE_FEATS.index)
            names = "všechny určitelné kategorie" if req == ["all"] else ", ".join(ud_names()[f]["name"] for f in req)
            params["features"] = req
            params.setdefault("n_words", 1)
            t = toks[k]
            inp.update(word=t["form"], features=names)
            sources.append(source_ref(doc, (span[0] + t["start"], span[0] + t["end"]), "main", "word"))
            derived.append({"field": "features", "kind": "given", "rule": "ud_feature_names"})
        elif params.get("mode") == "selected":
            if tid == "morph.lemmatize":
                want = int(params.get("n_selected") or rng.randint(1, 4))
                params["n_selected"] = want
                pref = [k for k in unique if (fixed_analysis(toks[k]["form"]) or (toks[k]["form"].lower(),))[0]
                        != toks[k]["form"].lower()]
            else:
                want = 1
                pref = [k for k in unique if toks[k]["form"].lower() in AMBIGUOUS]
            pool_k = pref if len(pref) >= want else unique
            if len(pool_k) < want:
                return None
            ks = sorted(rng.sample(pool_k, want))
            inp["words"] = [toks[k]["form"] for k in ks]
            sources += [source_ref(doc, (span[0] + toks[k]["start"], span[0] + toks[k]["end"]), "main", f"words.{i}")
                        for i, k in enumerate(ks)]
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


# ----------------------------------------------------------------------------- the teacher

UPOS_GUIDE = """UPOS tags (Universal Dependencies, as in UD Czech):
NOUN noun; PROPN proper name (every word of a multi-word name); VERB full verb (also participles in
compound forms: "přišel", "napsán"); AUX every form of "být", in all its uses (compound tenses,
passive, conditional "bych"/"by", copula, and "být" meaning "exist / be somewhere"); ADJ adjective, also ordinal
numerals ("třetí", "28." as a date ordinal) and passive participles in attributive use; ADV adverb;
PRON personal, reflexive ("se", "si"), interrogative and relative pronouns used as nouns ("kdo", "co",
"jenž"); DET pronouns used as determiners ("ten", "můj", "svůj", "jeho", "který", "každý", "nějaký",
"všechen"); NUM cardinal numerals and numbers in digits ("dva", "pět", "1848"); ADP preposition;
CCONJ coordinating conjunction ("a", "ale", "nebo"); SCONJ subordinating conjunction ("že", "když",
"protože", "aby"); PART particle ("ať", "kéž", "prý", "asi" as a particle, "ne" as a particle);
INTJ interjection; PUNCT punctuation; SYM symbol; X foreign or unanalysable word."""
LEMMA_GUIDE = """Lemma conventions (UD Czech):
- Nouns: nominative singular (plural for pluralia tantum: "dveře", "kalhoty"). Adjectives:
  nominative singular masculine, positive degree ("nejlepší" -> "dobrý", "vyšší" -> "vysoký").
  Verbs: infinitive, without "se"/"si" ("usnesl se" -> "usnést" and "se"). Negation is removed
  ("nepřišel" -> "přijít", "nelze" -> "lze"). Pronouns: "mě" -> "já", "jí" -> "on", "nás" -> "my",
  "se" -> "se". Numbers in digits and punctuation: the form itself.
- Lexicon case: lowercase, except proper names ("Brně" -> "Brno"); a sentence-initial capital is
  not kept ("Zastupitelé" -> "zastupitel").
- {convention}"""
CONVENTION = {
    "dictionary": "Historical forms get the modern dictionary lemma: \"býti\" -> \"být\", \"jest\" -> \"být\", "
                  "\"kterýž\" -> \"který\", \"wůz\" -> \"vůz\".",
    "ud": "Historical forms get the lemma in the text's own spelling (\"býti\" stays \"býti\", \"kterýž\" stays "
          "\"kterýž\")."}
FEATURE_VALUES = {"Case": "Nom Gen Dat Acc Voc Loc Ins", "Number": "Sing Plur Dual", "Gender": "Masc Fem Neut",
                  "Animacy": "Anim Inan", "Person": "1 2 3", "Tense": "Past Pres Fut", "Aspect": "Imp Perf",
                  "Mood": "Ind Imp Cnd", "Voice": "Act Pass", "Degree": "Pos Cmp Sup", "Polarity": "Pos Neg"}
MORPH_PROMPT = """Annotate the Czech text below word by word, following Universal Dependencies (UD
Czech) conventions. The text is split into numbered tokens by code; answer for every token id,
in order. Do not change, merge or split tokens. OCR errors and historical spelling stay as they
are; annotate the word that is meant.

{guide}

TEXT:
<<<
{text}
>>>

TOKENS:
{numbered}
{task}"""
TASK_TEXT = {
    "morph.lemmatize": 'JSON: {"tokens": [{"id": 1, "lemma": "...", "upos": "NOUN"}, ...]} (every token id)',
    "morph.pos_tag": 'JSON: {"tokens": [{"id": 1, "upos": "NOUN"}, ...]} (every token id)',
    "morph.feature_identify": (
        'Also give the UD features of token {k} ("{word}"): {which}. Feature values: {values}. If a requested '
        'feature does not apply to this word in this sentence, give null for it.\n'
        'JSON: {"tokens": [{"id": 1, "upos": "NOUN"}, ...], "features": {"Case": "...", ...}}')}


class MorphTeacher(TeacherGenerator):
    """Lemmas, UPOS and features of code-computed tokens (the teacher route; see the module
    docstring)."""
    name = "morph_teacher"
    version = "1"
    prompt_version = "morph-1"
    route = "teacher"
    max_output_tokens = 600
    SUPPORTED = {"n_words": (1,), "lemma_convention": ("dictionary", "ud")}
    checks = ("tokens and offsets by code; every token id exactly once", "UPOS from the UD inventory; "
              "punctuation PUNCT and only punctuation; digits NUM or ADJ",
              "lemma: non-empty, one word, lexicon case, shares the form's first letter (ne-/nej- removed) "
              "unless a known suppletive lemma; punctuation and digits keep their form",
              "dictionary convention: no period lemmas (býti, jest, kterýž)",
              "features: requested ones present, UD values, observed with the UPOS in UD Czech",
              "agreement with UD Czech on frequent forms it analyses one way (contemporary text)")
    limitations = ("silver labels from one teacher: no UDPipe/MorfFlex second annotator, no judge",
                   "historical spelling is annotated as written (no normalization step); the UD agreement "
                   "check applies to contemporary text only",
                   "passages with multiword tokens (abych, kdyby, naň), hyphenated compounds or decimal numbers "
                   "are not sampled")

    def prompt_template(self):
        return MORPH_PROMPT + UPOS_GUIDE + LEMMA_GUIDE + repr(CONVENTION) + repr(TASK_TEXT) + repr(FEATURE_VALUES)

    def _tokens(self, inst):
        toks = tokens(inst["input"]["text"])
        if toks is None:
            raise Reject("the passage cannot be tokenized one word per whitespace token")
        return toks

    def _selected(self, inst, toks) -> list[int]:
        main = inst["sources"][0]
        by_span = {(t["start"], t["end"]): k for k, t in enumerate(toks)}
        out = [by_span.get((s["start"] - main["start"], s["end"] - main["start"])) for s in inst["sources"][1:]]
        if None in out:
            raise Reject("a selected word is not a token")
        return out

    def request(self, inst):
        toks = self._tokens(inst)
        tid, p = inst["task_id"], inst["parameters"]
        guide = UPOS_GUIDE
        if tid == "morph.lemmatize":
            guide += "\n\n" + LEMMA_GUIDE.replace("{convention}", CONVENTION[p.get("lemma_convention", "dictionary")])
        task = TASK_TEXT[tid]
        if tid == "morph.feature_identify":
            k = self._selected(inst, toks)[0]
            req = p["features"]
            which = "every feature UD gives it among " + ", ".join(CASE_FEATS) if req == ["all"] else ", ".join(req)
            feats = CASE_FEATS if req == ["all"] else req
            task = task.replace("{k}", str(k + 1)).replace("{word}", toks[k]["form"]).replace("{which}", which) \
                .replace("{values}", "; ".join(f"{f}: {FEATURE_VALUES[f]}" for f in feats))
        numbered = "\n".join(f"{i}\t{t['form']}" for i, t in enumerate(toks, 1))
        prompt = MORPH_PROMPT.replace("{guide}", guide).replace("{text}", inst["input"]["text"]) \
            .replace("{numbered}", numbered).replace("{task}", task)
        per = 16 if tid == "morph.lemmatize" else 11
        return {"messages": [{"role": "system", "content": "You are a meticulous linguistic annotator of Czech. "
                              "Answer with a single JSON object and nothing else."},
                             {"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "max_output_tokens": self.budget(len(toks), per_word=per, floor=self.max_output_tokens),
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        toks = self._tokens(inst)
        tid, p = inst["task_id"], inst["parameters"]
        rows = d.get("tokens")
        if not isinstance(rows, list):
            raise Reject('"tokens" must be a list with one entry per token id')
        by_id = {}
        for r in rows:
            if not isinstance(r, dict) or not isinstance(r.get("id"), int):
                raise Reject(f"every token entry needs an integer id: {r!r}")
            if r["id"] in by_id:
                raise Reject(f"token id {r['id']} is listed more than once")
            by_id[r["id"]] = r
        missing = [i for i in range(1, len(toks) + 1) if i not in by_id]
        extra = [i for i in by_id if not 1 <= i <= len(toks)]
        if missing or extra:
            raise Reject(f"answer for every token id 1-{len(toks)} exactly once (missing {missing[:10]}, "
                         f"unknown {extra[:10]})")
        out = []
        for i, t in enumerate(toks, 1):
            r = by_id[i]
            x = {"start": t["start"], "end": t["end"], "form": t["form"], "upos": r.get("upos")}
            if tid == "morph.lemmatize":
                x["lemma"] = r.get("lemma").strip() if isinstance(r.get("lemma"), str) else r.get("lemma")
            out.append(x)
        target = {"tokens": out}
        if tid == "morph.feature_identify" or p.get("mode") == "selected":
            target["selected"] = self._selected(inst, toks)
        if tid == "morph.feature_identify":
            k = target["selected"][0]
            got = d.get("features")
            if not isinstance(got, dict):
                raise Reject('"features" must be an object of the requested UD features')
            req = p["features"]
            feats = [f for f in CASE_FEATS if got.get(f) not in (None, "", "null")] if req == ["all"] else req
            na = [f for f in feats if got.get(f) in (None, "", "null")]
            if na or not feats:
                raise Reject(f"requested features without a value: {na or req} (the item needs every requested "
                             "feature)")
            out[k]["feats"] = {f: str(got[f]) for f in feats}
        return target

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        upos_names = set(ud_names()["UPOS"]["values"])
        contemporary = rec["parameters"].get("period", "contemporary") == "contemporary" and \
            _period({"period": rec["sources"][0].get("period")}) == "contemporary"
        lex = lexicon()
        lemmatize = rec["task_id"] == "morph.lemmatize"
        disagree = []
        for t in target["tokens"]:
            form, up = t["form"], t.get("upos")
            if text[t["start"]:t["end"]] != form:
                p.append(f"token {form!r} is not the input span")
                continue
            punct = not re.match(r"\w", form)
            if up not in upos_names:
                p.append(f"{form!r}: UPOS {up!r} not in the UD inventory")
                continue
            if punct != (up == "PUNCT") and not (punct and up == "SYM"):
                p.append(f"{form!r}: {'punctuation must be PUNCT' if punct else 'PUNCT only for punctuation'}")
            if DIGITS.fullmatch(form) and up not in ("NUM", "ADJ"):
                p.append(f"{form!r}: a number in digits is NUM (or ADJ as an ordinal), not {up}")
            if lemmatize:
                lem = t.get("lemma")
                if not isinstance(lem, str) or not lem or re.search(r"\s", lem):
                    p.append(f"{form!r}: the lemma must be one non-empty word")
                    continue
                if punct or DIGITS.fullmatch(form):
                    if lem != form:
                        p.append(f"{form!r}: punctuation and numbers keep their form as the lemma")
                    continue
                if up != "PROPN" and lem != lem.lower() and not (form.isupper() and len(form) > 1):
                    p.append(f"{form!r}: the lemma {lem!r} must be lowercase (only proper names keep capitals)")
                f0 = re.sub(r"^nej?", "", form.lower()) if up in ("ADJ", "ADV", "VERB", "NOUN", "AUX") else form.lower()
                if lem.lower()[:1] not in (form.lower()[:1], f0[:1]) and lem.lower() not in SUPPLETIVE_LEMMAS:
                    p.append(f"{form!r}: the lemma {lem!r} does not look like a base form of it")
                if rec["parameters"].get("lemma_convention", "dictionary") == "dictionary" and lem in PERIOD_LEMMAS:
                    p.append(f"{form!r}: the dictionary convention uses the modern lemma {PERIOD_LEMMAS[lem]!r}, "
                             f"not {lem!r}")
            if t.get("feats"):
                allowed = set((lex.get("upos_feats") or {}).get(up, CASE_FEATS)) if lex else set(CASE_FEATS)
                for f, v in t["feats"].items():
                    if v not in (ud_names().get(f) or {}).get("values", {}):
                        p.append(f"{form!r}: {f}={v} is not a UD value")
                    elif f not in allowed:
                        p.append(f"{form!r}: UD Czech does not give {f} to {up}")
            fixed = fixed_analysis(form) if contemporary and lex else None
            if fixed and (up != fixed[1] or (lemmatize and t.get("lemma") != fixed[0] and up != "PROPN")):
                disagree.append(f"{form!r} is {fixed[1]}" + (f" with lemma {fixed[0]!r}" if lemmatize else "")
                                + f" in UD Czech, not {up}" + (f" / {t.get('lemma')!r}" if lemmatize else ""))
        if disagree:
            p.append("disagrees with UD Czech on forms it always analyses one way: " + "; ".join(disagree[:6]))
        words = rec["input"].get("words") or ([rec["input"]["word"]] if "word" in rec["input"] else [])
        if [target["tokens"][k]["form"] for k in target.get("selected") or []] != words:
            p.append("the selected tokens are not the requested words")
        return p

    def generation(self):
        g = super().generation()
        lex = lexicon()
        g["checks_resource"] = {"ud_czech_lexicon": lex.get("version")} if lex else None
        g["label_quality"] = "silver"
        return g


SAMPLERS = {s.name: s for s in (MorphPassage(),)}
GENERATORS = {g.name: g for g in (MorphTeacher,)}
