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
  whitespace token (3,5; Frýdek-Místek) are skipped. This is a practical limitation of the first
  stage, not of the task.
* **The teacher answers per token id**: UPOS for every token; for lemmatization also the lemma,
  for feature identification also the requested UD features of the selected word (null where a
  feature does not apply, rendered "neurčuje se"). It never gives offsets or forms.
* **Checks** (`MorphTeacher.parse` / `validate`) are structural only: every integer id exactly once,
  values of the right type, UPOS from the UD inventory, feature values from the UD inventory of
  the feature (or null), non-empty lemma strings, the selected tokens are the requested words.
  The teacher's linguistic decisions (which UPOS, which lemma, which value) are trusted; their
  quality is measured on the pilot sample (#8), not filtered by heuristics or a lexicon.
* **Word and feature selection** is simple and configurable: a word whose form is unique in the
  passage; the configured features, else one to three random ones or "all" (`all_share`).

Not done: a second annotator (UDPipe, MorfFlex), a judge, historical-spelling normalization.
"""

from __future__ import annotations

import re
from collections import Counter

from czech_bench.cases import period_group
from czech_bench.text import letter_ratio
from czech_tasks.render import ud_names

from . import units
from .answers import parse_json
from .det.morphology import AMBIGUOUS, CASE_FEATS
from .interfaces import Reject, Sampler, Skip, TeacherGenerator, configured_values
from .schema import make_instance, source_ref

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
# forms that UD Czech splits into two syntactic words (aby = aby + by, naň = na + něj)
MWT_FORMS = {"aby", "abych", "abys", "abychom", "abyste", "kdyby", "kdybych", "kdybys", "kdybychom",
                "kdybyste", "naň", "oň", "zaň", "proň", "nač", "oč", "zač", "poň", "přeň", "skrzeň", "zaňž", "naňž"}
LINE_HYPHEN = re.compile(r"\w[-=¬]\s*\n")          # a word broken over a line (also the old "=" and "¬")
# a sentence: starts with a capital (or an opening quote / dash), ends with sentence punctuation;
# headings, list items and table rows are not used
SENTENCE_LIKE = re.compile(r"^[\"„“'(—–-]?\s*[^\W\d_][^\n]*(?:\n[^\n]+)*?[.!?…][\"“”'»)]*$", re.S)
NOT_APPLICABLE = (None, "", "null", "n/a", "N/A")      # a requested feature the word does not have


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
    return form.lower() in MWT_FORMS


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
            pool_k = [k for k in unique if len(toks[k]["form"]) >= 2]
            if not pool_k:
                return None
            k = pool_k[rng.randrange(len(pool_k))]
            asked = params.get("features")
            if asked is not None and not isinstance(asked, list):
                asked = [asked]
            if asked:
                req = ["all"] if "all" in asked else sorted(asked, key=CASE_FEATS.index)
            elif rng.random() < spec.get("all_share", 0.2):
                req = ["all"]
            else:
                req = sorted(rng.sample(CASE_FEATS, rng.randint(1, 3)), key=CASE_FEATS.index)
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
                pref = unique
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
    version = "3"           # 3: features nested under the selected token id or form accepted (#66)
    prompt_version = "morph-2"
    route = "teacher"
    max_output_tokens = 600
    SUPPORTED = {"n_words": (1,), "lemma_convention": ("dictionary", "ud")}
    checks = ("tokens and offsets by code; every integer token id exactly once",
              "values of the right type; UPOS from the UD inventory",
              "lemmatization: a non-empty lemma string for every token",
              "features: every requested feature answered, with a UD value of that feature or null "
              "(not applicable, rendered \"neurčuje se\")",
              "the selected tokens are the requested words")
    limitations = ("silver labels from one teacher, trusted as given: no second annotator, judge, lexicon or "
                   "plausibility heuristics; quality is measured on the pilot sample (#8)",
                   "historical spelling is annotated as written (no normalization step)",
                   "passages with multiword tokens (abych, kdyby, naň), hyphenated compounds or decimal numbers "
                   "are not sampled (a first-stage limitation)")

    def prompt_template(self):
        return MORPH_PROMPT + UPOS_GUIDE + LEMMA_GUIDE + repr(CONVENTION) + repr(TASK_TEXT) + repr(FEATURE_VALUES)

    # Properties of the input, not of an answer: the job is skipped (no request is sent). The
    # general-corpus sampler never draws such passages; ud_sentences (the gold check) can.
    def _tokens(self, inst):
        toks = tokens(inst["input"]["text"])
        if toks is None:
            raise Skip("the passage cannot be tokenized one word per whitespace token")
        return toks

    def _selected(self, inst, toks) -> list[int]:
        main = inst["sources"][0]
        by_span = {(t["start"], t["end"]): k for k, t in enumerate(toks)}
        out = [by_span.get((s["start"] - main["start"], s["end"] - main["start"])) for s in inst["sources"][1:]]
        if None in out:
            raise Skip("a selected word is not a token")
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
        # Output tokens per input token, measured on the pilot (#8, Gemma 4 31B): about 21-22 with a
        # lemma, 15 without (p99; a selected feature adds a few). Lower budgets truncated 30 % of the
        # lemmatization attempts, each a wasted full-length generation.
        per = 26 if tid == "morph.lemmatize" else 18
        return {"messages": [{"role": "system", "content": "You are a meticulous linguistic annotator of Czech. "
                              "Answer with a single JSON object and nothing else."},
                             {"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "max_output_tokens": self.budget(len(toks), per_word=per, floor=self.max_output_tokens),
                "temperature": self.temperature}

    def parse(self, inst, output):
        """Malformed answers (wrong types, unknown ids or values) are Rejects, never exceptions."""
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
            if not isinstance(r, dict) or type(r.get("id")) is not int:
                raise Reject(f"every token entry must be an object with an integer id: {r!r}"[:300])
            if r["id"] in by_id:
                raise Reject(f"token id {r['id']} is listed more than once")
            by_id[r["id"]] = r
        missing = [i for i in range(1, len(toks) + 1) if i not in by_id]
        extra = [i for i in by_id if not 1 <= i <= len(toks)]
        if missing or extra:
            raise Reject(f"answer for every token id 1-{len(toks)} exactly once (missing {missing[:10]}, "
                         f"unknown {extra[:10]})")
        upos_names = set(ud_names()["UPOS"]["values"])
        bad = []
        out = []
        for i, t in enumerate(toks, 1):
            r = by_id[i]
            up = r.get("upos")
            if not isinstance(up, str) or up not in upos_names:
                bad.append(f"token {i} {t['form']!r}: UPOS {up!r} is not a UD tag")
            x = {"start": t["start"], "end": t["end"], "form": t["form"], "upos": up}
            if tid == "morph.lemmatize":
                lem = r.get("lemma")
                if not isinstance(lem, str) or not lem.strip():
                    bad.append(f"token {i} {t['form']!r}: the lemma must be a non-empty string, not {lem!r}")
                x["lemma"] = lem.strip() if isinstance(lem, str) else lem
            out.append(x)
        if bad:
            raise Reject("; ".join(bad[:8]))
        target = {"tokens": out}
        if tid == "morph.feature_identify" or p.get("mode") == "selected":
            target["selected"] = self._selected(inst, toks)
        if tid == "morph.feature_identify":
            k = target["selected"][0]
            target["tokens"][k]["feats"] = self._features(d.get("features"), p["features"],
                                                          keys=(str(k + 1), toks[k]["form"]))
        return target

    @staticmethod
    def _features(got, req: list[str], keys: tuple[str, ...] = ()) -> dict:
        """{feature: UD value or None (not applicable)} of the requested features; for "all" the
        features the teacher gives a value. The features nested under the selected token's id or
        form alone ({"12": {"Number": "Sing"}}, #66) are the same answer."""
        if isinstance(got, dict) and len(got) == 1 and str(next(iter(got))) in keys and \
                isinstance(next(iter(got.values())), dict):
            got = next(iter(got.values()))
        if not isinstance(got, dict):
            raise Reject('"features" must be an object of the requested UD features')
        names = ud_names()
        unknown = [f for f in got if f not in CASE_FEATS]
        if unknown and req != ["all"]:
            got = {f: v for f, v in got.items() if f in CASE_FEATS}
        feats = [f for f in CASE_FEATS if f in got and got[f] not in NOT_APPLICABLE] if req == ["all"] else req
        if req == ["all"] and not feats:
            raise Skip("the word has none of the features (nothing to ask about)")
        missing = [f for f in feats if f not in got]
        if missing:
            raise Reject(f"answer every requested feature (null if it does not apply): missing {missing}")
        out, bad = {}, []
        for f in feats:
            v = got[f]
            if v in NOT_APPLICABLE:
                out[f] = None
            elif not isinstance(v, str) or v not in (names.get(f) or {}).get("values", {}):
                bad.append(f"{f}={v!r} is not a UD value of {f}")
            else:
                out[f] = v
        if bad:
            raise Reject("; ".join(bad))
        return out

    def validate(self, rec, target):
        """Structural checks of a stored target (the same ones parse applies to an answer)."""
        p = []
        text = rec["input"]["text"]
        upos_names = set(ud_names()["UPOS"]["values"])
        lemmatize = rec["task_id"] == "morph.lemmatize"
        toks = target.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(t, dict) for t in toks):
            return ["the target needs a list of tokens"]
        for t in toks:
            form, up = t.get("form"), t.get("upos")
            if not isinstance(form, str) or text[t.get("start", 0):t.get("end", 0)] != form:
                p.append(f"token {form!r} is not the input span")
                continue
            if not isinstance(up, str) or up not in upos_names:
                p.append(f"{form!r}: UPOS {up!r} not in the UD inventory")
            if lemmatize and (not isinstance(t.get("lemma"), str) or not t["lemma"].strip()):
                p.append(f"{form!r}: the lemma must be a non-empty string")
            for f, v in (t.get("feats") or {}).items():
                if v is not None and v not in (ud_names().get(f) or {}).get("values", {}):
                    p.append(f"{form!r}: {f}={v!r} is not a UD value")
        words = rec["input"].get("words") or ([rec["input"]["word"]] if "word" in rec["input"] else [])
        sel = target.get("selected") or []
        if not all(type(k) is int and 0 <= k < len(toks) for k in sel) or [toks[k]["form"] for k in sel] != words:
            p.append("the selected tokens are not the requested words")
        return p

    def generation(self):
        g = super().generation()
        g["label_quality"] = "silver"
        return g




# ----------------------------------------------------------------------------- prompt 3 (#52)

# The conventions behind the systematic differences of the pilot check (#8, PR #30) and of the
# tool comparison (#52), stated with examples taken from the UD Czech treebank (PDT-C, the
# gold of the check): determiners against pronouns, particles against adverbs, words of names,
# reflexive and vocalized lemmas, default Degree / Polarity / Aspect. An opt-in generator
# (morph_teacher_ud), so runs of morph_teacher keep their prompt.
UPOS_GUIDE_UD = UPOS_GUIDE + """

UD Czech conventions that differ from school grammar (follow them exactly):
- DET, not PRON: "ten" in every form and use, also standing alone ("to je pravda": to = DET,
  lemma "ten"); "který" (also relative), "každý", "všechen"/"vše"/"všechno", "sám" (lemma
  "samý"), possessives "můj", "svůj", "jeho", "její", "jejich", and "několik", "mnoho" when
  they quantify a noun. PRON: personal and reflexive pronouns ("já", "on", "se", "si"), "kdo",
  "co" (as a pronoun), "nic", "nikdo", "jenž", "což".
- PART, not ADV: "také", "jen", "asi", "prý", "ne" (standalone), "přece", "právě" as "exactly",
  "ještě"/"už" as focus particles ("ještě dnes", "už v roce 1990"). ADV: "tak", "pak", "tedy",
  "nejen", "už"/"ještě" in their temporal sense ("už odešel").
- Names: words of a multi-word name keep their own category: "Česká republika" = ADJ NOUN,
  "Karlova univerzita" = ADJ NOUN, a person's name and surname = PROPN PROPN. Uninflected
  foreign words of a name or title are X ("New York Times", "Wall Street", "Inc", "Corp").
- NUM: numbers in digits and cardinal numerals ("dva", "pět", "1848"); "milion", "miliarda"
  are NUM too; ordinals ("třetí", "28.") are ADJ.
- AUX: every form of "být" (also "není", "bychom", "budou").
"""
LEMMA_GUIDE_UD = LEMMA_GUIDE.replace('("nejlepší" -> "dobrý", "vyšší" -> "vysoký")',
                                     '("vyšší" -> "vysoký", "největší" -> "velký")') + """
- More UD Czech lemmas: "se" and "si" (reflexive) -> "se"; the vocalized prepositions "ve",
  "ke", "ze", "se" (with) -> "v", "k", "z", "s"; "to", "ta", "té" -> "ten"; "vše", "všechno" ->
  "všechen"; "sám" -> "samý"; "nás" -> "my", "vás" -> "vy" (also the polite plural).
- Exceptions to the rules above (UD Czech keeps these as lemmas): suppletive comparatives and
  superlatives of "dobrý", "špatný" and of the adverbs: "lepší", "nejlepší" -> "lepší"; "horší",
  "nejhorší" -> "horší"; "lépe", "nejlépe" -> "lépe"; "více"/"víc" -> "více"; "méně" -> "méně"
  (regular ones still go to the positive: "větší" -> "velký", "menší" -> "malý", "vyšší" ->
  "vysoký"). "lidé", "lidí", "lidmi" -> "lidé" (not "člověk"); "let" as a number of years ->
  "léta"."""
FEATURE_NOTE_UD = (
    ' UD Czech gives every adjective Degree (Pos for the basic form) and Polarity (Pos unless negated), '
    'every verb form (also "být") Aspect and Polarity, and nouns, pronouns and numerals no Polarity; '
    'for "all", list every feature the word has, including these default values.')


class MorphTeacherUd(MorphTeacher):
    """MorphTeacher with the UD Czech conventions stated (prompt morph-3, #52): the same tokens,
    checks and canonical target; only the guide and the feature note differ."""
    name = "morph_teacher_ud"
    version = "2"           # 2: features nested under the selected token accepted (#66)
    prompt_version = "morph-3"

    def prompt_template(self):
        return MORPH_PROMPT + UPOS_GUIDE_UD + LEMMA_GUIDE_UD + FEATURE_NOTE_UD + repr(CONVENTION) + \
            repr(TASK_TEXT) + repr(FEATURE_VALUES)

    def request(self, inst):
        req = super().request(inst)
        msg = req["messages"][-1]
        text = msg["content"].replace(UPOS_GUIDE, UPOS_GUIDE_UD, 1)
        if inst["task_id"] == "morph.lemmatize":
            conv = LEMMA_GUIDE.replace("{convention}", CONVENTION[inst["parameters"].get("lemma_convention", "dictionary")])
            text = text.replace(conv, LEMMA_GUIDE_UD.replace(
                "{convention}", CONVENTION[inst["parameters"].get("lemma_convention", "dictionary")]), 1)
        if inst["task_id"] == "morph.feature_identify":
            if inst["parameters"].get("features") == ["all"]:
                text = text.replace("give null for it.", "give null for it." + FEATURE_NOTE_UD, 1)
            # the longer guide made the teacher drop the features object (#52 smoke): say it twice
            text = text.replace("\nJSON: {\"tokens\"", "\nAnswer with both keys, \"tokens\" and \"features\". "
                                "JSON: {\"tokens\"", 1)
        msg["content"] = text
        return req


SAMPLERS = {s.name: s for s in (MorphPassage(),)}
GENERATORS = {g.name: g for g in (MorphTeacher, MorphTeacherUd)}
