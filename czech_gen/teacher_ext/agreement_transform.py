"""morph.agreement_transform, route teacher (#28/#34): the teacher rewrites, UDPipe checks.

Passages and chains come from czech_gen.det.agreement (see its docstring): the manual annotation
of the UD Czech treebanks for UD documents, the stored UDPipe annotation of #52 for other
general-corpus documents (spec `annotation`, as the tool_silver routes). Categories and
directions: gender of a first-person narrator (masc->fem, fem->masc; on UD documents only the
passages the deterministic route ud_gold cannot inflect, so the routes do not overlap), number of
a masculine animate subject noun (sg->pl, pl->sg, the noun named in the instruction as
`referent`), tense past->present (imperfective verbs only). The teacher gets the instruction's
semantics, the passage and, as a hint, the words of the chain; it returns the whole passage.

The answer is checked mechanically by parsing the input and the answer with UDPipe (the model of
the annotation store; spec `annotation`, its `model`):

* the same number of sentences, and the same words one to one in the same order (for tense the
  first- and second-person past auxiliary "jsem / jsi / jsme / jste" may disappear);
* a changed word keeps its lemma (personal, possessive and relative pronouns may change their
  lemma: mu -> jim, jeho -> jejich, jejichž -> jehož), keeps its negation (the prefix ne-) and
  differs only in the features the category may change (gender: Gender, Animacy; number: Number,
  Gender, Animacy, and the possessor's features of pronouns; tense: Tense, VerbForm, Mood, Person,
  Gender, Animacy, Voice), with the requested value where it has the feature; features the tool
  leaves out or lists with several values, and Aspect (lexical, compared through the lemma), do
  not count as different. When the tool's analysis of the new form fails this, any reading of the
  form in the UD treebanks that passes is accepted (the tool's lemma or features of one word can
  be wrong in a new context: provází, zaskočená);
* every chain word changes, unless its form is the same with the requested value (syncretism:
  aktivní, nesouhlasí in both numbers; by the tool's analysis of the answer or a UD reading);
* every other word is unchanged; for number and tense another word may change if it is another
  form of itself in the requested direction (a pronoun or an agreeing word the chain missed),
  never for gender (only the narrator's words), and never a noun.

No judge. The labels are silver: the chain and the checks are only as good as the annotation and
the tool, and a word the chain misses may stay unchanged (a pronoun referring to the subject is
allowed to change but not required to). A share of the instances (`unchanged_share`, default
0.07) asks for the form the passage already has (narrator of that gender, subject already in that
number, a passage in the present tense): the target is the input, without a teacher request.

Deferred: person changes (1->3 and back; the catalogue's held-out seed is the 3->1 wording),
present->past and to the future (the gender of a first-person narrator and the aspect are not
given by a present-tense text), number of feminine and neuter nouns (whether they denote persons
is not annotated), number of pronominal subjects and of "každý" -> "všichni", scope
named_subject.
"""

from __future__ import annotations

from ..answers import plain_text
from ..det import agreement as A
from ..det import ud
from ..det.morph_tool import _conf
from ..det.tool_annotation import harmonize, store_of
from ..interfaces import Reject, TeacherGenerator
from ..det.common import DetSampler, configured_values
from ..sample import SpecError
from ..teacher_tasks import SYSTEM, fill

VERSION = "1"
ALLOWED = {"gender": {"Gender", "Animacy"},
           "number": {"Number", "Gender", "Animacy"},
           "tense": {"Tense", "VerbForm", "Mood", "Person", "Gender", "Animacy", "Voice"}}
PRONOUN_LEMMAS = {"on", "ona", "ono", "oni", "jeho", "její", "jejich", "svůj"}


def _store(spec: dict):
    return store_of(_conf(spec)) if spec.get("annotation") else None


class AgreementTeacherPassages(DetSampler):
    """Passages with a gender, number or tense chain (czech_gen.det.agreement) for the teacher
    route: UD treebank documents (manual annotation; gender only where ud_gold cannot inflect)
    and, with spec `annotation`, other documents through the stored UDPipe annotation."""
    name = "agreement_teacher_passages"
    version = VERSION
    SUPPORTED = {"category": ("gender", "number", "tense"), "direction": tuple(A.DIRECTION), "scope": ("whole_text",)}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("route") != "teacher":
            raise SpecError(f"{task['id']}: sampler {self.name} is the teacher route (route: teacher)")

    def make(self, ctx, task, spec, doc, stratum):
        if doc.get("genre") == "spoken":
            return None
        gold = doc.get("source") == "ud"
        if gold:
            source = ud.sentences
        else:
            store = _store(spec)
            if store is None:
                return None
            source = store.ensure
        sents = source(doc)
        if not sents:
            return None
        rng = ctx.rng(task["id"], "agreement", doc["id"])
        allowed = configured_values(spec, "direction") or list(A.DIRECTION)
        conf_cats = configured_values(spec, "category") or ["gender", "number", "tense"]
        cats = [c for c in ("gender", "number", "tense") if c in conf_cats and any(A.CATEGORY_OF[d] == c for d in allowed)]
        weights = (spec.get("parameters") or {}).get("category")
        w = weights.get("choice") if isinstance(weights, dict) else None
        rng.shuffle(cats)
        if w:
            cats.sort(key=lambda c: -float(w.get(c, 0)) * rng.random())
            cats = [c for c in cats if float(w.get(c, 0)) > 0]
        unchanged = ctx.u(task["id"], "unchanged", doc["id"]) < float(spec.get("unchanged_share", 0.07))
        found = {}          # (category, construction) -> (span, toks, analysis), the first in the seeded order
        for span in A.runs(doc, sents, spec, rng)[:30]:
            toks = A.passage_tokens(doc, span, source)
            if toks is None:
                continue
            for cat in cats:
                a, _why = A.ANALYZE[cat](toks)
                if a is None:
                    continue
                if cat == "tense":
                    kind = "unchanged" if a["value"] == "Pres" else "change"
                    if kind == "change" and len(a["chain"]) < int(spec.get("min_chain", 2)):
                        continue
                    if kind == "unchanged":
                        a = {**a, "value": "Pres"}
                    found.setdefault((cat, kind), (span, toks, a))
                    continue
                if len(a["chain"]) < int(spec.get("min_chain", 2)):
                    continue
                if cat == "gender" and gold and A.gender_plan(toks, a) is not None:
                    continue                    # the deterministic route ud_gold makes this one
                found.setdefault((cat, "unchanged"), (span, toks, a))
                found.setdefault((cat, "change"), (span, toks, a))
        # the unchanged construction only for a document that also offers a change of the
        # category, so that its share among the instances stays the drawn share
        for cat in cats:
            if (cat, "change") not in found:
                continue
            kind = "unchanged" if unchanged and (cat, "unchanged") in found else "change"
            span, toks, a = found[(cat, kind)]
            if cat == "tense":
                direction = "past->present"
            else:
                direction = A._direction_for(a["value"], cat, kind == "unchanged")
            if direction not in allowed:
                continue
            params = self.params(ctx, task, spec, doc)
            if params is None:
                return None
            return A.instance(ctx, task, spec, doc, stratum, span, params, toks, cat, direction, a, kind, self,
                              "teacher", {"annotation": "ud_gold" if gold else "udpipe"})
        return None


TRANSFORM_EN = {
    "masc->fem": "The first-person narrator (the speaker, \"já\") becomes a woman instead of a man: change "
                 "the masculine forms that refer to the narrator (past-tense verbs, passive participles and "
                 "adjectives: \"byl jsem unavený\" -> \"byla jsem unavená\") into feminine forms.",
    "fem->masc": "The first-person narrator (the speaker, \"já\") becomes a man instead of a woman: change "
                 "the feminine forms that refer to the narrator (past-tense verbs, passive participles and "
                 "adjectives: \"byla jsem unavená\" -> \"byl jsem unavený\") into masculine forms.",
    "sg->pl": "The noun \"{referent}\" becomes plural (several of them instead of one): change every "
              "occurrence of that noun into the plural, together with every word that agrees with it: its "
              "adjectives and determiners, the verbs it is the subject of (also in later clauses and "
              "sentences where it is the unexpressed subject), and the pronouns referring to it.",
    "pl->sg": "The noun \"{referent}\" becomes singular (one of them instead of several): change every "
              "occurrence of that noun into the singular, together with every word that agrees with it: its "
              "adjectives and determiners, the verbs it is the subject of (also in later clauses and "
              "sentences where it is the unexpressed subject), and the pronouns referring to it.",
    "past->present": "Change the text from the past tense into the present tense: every past-tense verb "
                     "becomes the present tense of the same verb (\"šel jsem\" -> \"jdu\", \"byl\" -> \"je\", "
                     "\"byly prováděny\" -> \"jsou prováděny\").",
}
PROMPT = """Rewrite the Czech text below with exactly one grammatical change.

{transformation}

Requirements:
- Change only the words this requires: these words must change: {chain}; change other words only
  if they agree with them grammatically.
- Keep every other word exactly as it is, the word order, the punctuation, the capitalization and
  the line breaks. Do not paraphrase, do not add or remove words, do not correct anything else.
- Use correct standard Czech forms.
- Answer with the rewritten text only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


def parse_tokens(tool, text: str) -> tuple[list[dict], int]:
    """UDPipe tokens of a text ({form, lemma, upos, feats, deprel, start, end, sent}) and the
    number of sentences."""
    sents, dropped = tool(text)
    if dropped:
        raise Reject("the tool could not align the text")
    out = []
    for si, (_s, _e, rows, mwts) in enumerate(sents):
        if mwts:
            raise Reject("a contracted form (abych, kdyby, naň) the tool splits into two words")
        for r in rows:
            feats = dict(kv.split("=", 1) for kv in r[4].split("|") if "=" in kv) if r[4] != "_" else {}
            out.append({"form": r[0], "lemma": r[1], "upos": r[2], "feats": harmonize(r[2], feats),
                        "deprel": r[6], "start": r[7], "end": r[8], "sent": si})
    return out, len(sents)


def _dropped_aux(t: dict) -> bool:
    return t["upos"] == "AUX" and t["lemma"] == "být" and t["deprel"] == "aux" and \
        A.vals(t["feats"], "Person") & {"1", "2"} and t["feats"].get("Tense") == "Pres"


# features not compared: Aspect is lexical (the lemma is compared) and the tool often guesses it
# differently for two forms of one verb; Polarity is compared by the forms (the prefix ne-)
UNCOMPARED = {"Aspect", "Polarity"}
# word classes outside the chain that may change with it (never a noun: „sirotků“ -> „sirotka“)
AGREEING = {"number": {"ADJ", "DET", "VERB", "AUX"}, "tense": {"VERB", "AUX"}, "gender": set()}
PRONOUN_FEATS = {"PronType", "Poss", "Person", "Number[psor]", "Gender[psor]"}


def _differ(fa: dict, fb: dict) -> set[str]:
    """Features present in both with disjoint values (a missing or multi-valued feature of the
    tool does not count as a difference)."""
    return {k for k in set(fa) & set(fb) if k not in UNCOMPARED and not (A.vals(fa, k) & A.vals(fb, k))}


def _negated(t: dict) -> bool:
    f, lem = t["form"].lower(), t["lemma"].lower()
    return f.startswith("ne") and not lem.startswith("ne")


def _form_ok(ta: dict, tb: dict, allowed: set, feat: str, dv: str, pron: bool) -> str | None:
    """Why tb is not a form of ta's word differing only in `allowed` features with feat=dv, or
    None. The tool's analysis of tb first; if it disagrees, any reading of tb's form in the UD
    treebanks (the tool's lemma or features of one form can be wrong in a new context)."""
    if _negated(ta) != _negated(tb) and ta["upos"] in ("VERB", "AUX", "ADJ", "ADV"):
        return f"„{ta['form']}“ -> „{tb['form']}“ changes the negation"
    extra = PRONOUN_FEATS if pron else set()

    def fits(lemma, upos, feats) -> str | None:
        if lemma.lower() != ta["lemma"].lower() and not pron:
            return f"„{tb['form']}“ is not a form of the same word as „{ta['form']}“"
        bad = _differ(ta["feats"], feats) - allowed - extra
        if bad:
            return f"„{ta['form']}“ -> „{tb['form']}“ also changes {', '.join(sorted(bad))}"
        if feats.get(feat) and dv not in A.vals(feats, feat):
            return f"„{tb['form']}“ does not have {feat}={dv}"
        return None

    why = fits(tb["lemma"], tb["upos"], tb["feats"])
    if why is None:
        return None
    for lemma, upos, fk in A.readings(tb["form"]):
        if upos == ta["upos"] and fits(lemma, upos, dict(fk)) is None:
            return None
    return why


def check_transform(tool, src: str, out: str, direction: str, chain: list[list]) -> list[str]:
    """Problems of a rewrite `out` of `src` (see the module docstring); [] if none."""
    cat = A.CATEGORY_OF[direction]
    feat, _sv, dv = A.DIRECTION[direction]
    a, na = parse_tokens(tool, src)
    b, nb = parse_tokens(tool, out)
    problems = []
    if na != nb:
        problems.append(f"the text has {na} sentences; keep them all, the answer has {nb}")
    if cat == "tense":
        a = [t for t in a if not _dropped_aux(t)]
        b = [t for t in b if not _dropped_aux(t)]
    if len(a) != len(b):
        return problems + [f"words were added or removed ({len(a)} -> {len(b)} words): change only word forms, "
                           "keep all other words and their order"]
    want = {(s, e) for s, e, _f in chain}
    found = {(t["start"], t["end"]) for t in a} & want
    if found != want:
        raise Reject("the chain words are not tokens of the tool's parse of the input")
    allowed = ALLOWED[cat]
    for ta, tb in zip(a, b):
        in_chain = (ta["start"], ta["end"]) in want
        if ta["form"] == tb["form"]:
            # a syncretic form (aktivní, nesouhlasí: the same in both numbers) may stay
            if in_chain and dv not in A.vals(tb["feats"], feat) and \
                    not any(l == ta["lemma"] and dv in A.vals(dict(fk), feat) for l, _u, fk in A.readings(tb["form"])):
                problems.append(f"„{ta['form']}“ must change ({feat} {dv})")
            continue
        pron = ta["upos"] in ("PRON", "DET") and (ta["feats"].get("PronType") in ("Prs", "Rel") or
                                                   ta["lemma"] in PRONOUN_LEMMAS)
        why = _form_ok(ta, tb, allowed, feat, dv, pron)
        if not in_chain and cat == "gender":
            problems.append(f"„{ta['form']}“ was changed to „{tb['form']}“: change only the words that "
                            "refer to the narrator")
        elif not in_chain and (why is not None or not (pron or ta["upos"] in AGREEING[cat])):
            # number and tense: another agreeing word (a pronoun, an adjective the chain missed) may
            # change, but only as another form of itself in the requested direction
            problems.append(f"„{ta['form']}“ was changed to „{tb['form']}“: change only the words that "
                            "agree with the changed category")
        elif why is not None:
            problems.append(why)
    return problems


class AgreementTeacher(TeacherGenerator):
    """The rewritten passage (silver), checked by re-parsing with UDPipe; the unchanged
    instances need no request."""
    name = "agreement_teacher"
    version = VERSION
    prompt_version = "agreement-1"
    route = "teacher"
    max_output_tokens = 600
    SUPPORTED = {"scope": ("whole_text",)}
    checks = ("UDPipe parse of input and answer: same sentences and words one to one in order (tense: the 1st/2nd "
              "person past auxiliary may disappear)",
              "a changed word keeps its lemma and negation and differs only in the category's features (the "
              "tool's analysis or a UD treebank reading of the form); pronouns may change their lemma (number)",
              "every chain word changes (unless syncretic) to the requested value; other words unchanged, or for "
              "number and tense only other forms of themselves in the requested direction",
              "unchanged instances (the passage already has the requested form): the input, without a request")
    limitations = ("the chain and the checks are only as good as the annotation and UDPipe (silver)",
                   "a pronoun referring to the subject may change but is not required to",
                   "person, present->past, future, feminine/neuter number, named_subject: not generated")
    tool = None
    conf: dict | None = None

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        self.conf = dict(_conf(spec))
        self.tool = store_of(self.conf).tool

    def prompt_template(self):
        return PROMPT + repr(TRANSFORM_EN)

    def requests(self, inst):
        if inst["strata"].get("construction") == "unchanged":
            return {}
        return {"main": self.request(inst)}

    def request(self, inst):
        p = inst["parameters"]
        chain = ", ".join(f"„{f}“" for _s, _e, f in inst["strata"]["agreement"]["chain"])
        tr = fill(TRANSFORM_EN[p["direction"]], referent=p.get("referent") or "")
        prompt = fill(PROMPT, transformation=tr, chain=chain, text=inst["input"]["text"])
        n = len(inst["input"]["text"].split())
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(n), "temperature": self.temperature}

    def combine(self, inst, values):
        if not values:
            self.note("no teacher request: the passage already has the requested form")
            return {"text": inst["input"]["text"]}
        return values["main"]

    def _tool(self):
        if self.tool is None:
            raise Reject("no UDPipe model configured (spec annotation)")
        return self.tool()

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        text = text.strip()
        if text.startswith("<<<") or text.endswith(">>>"):
            text = text.strip("<>").strip()
        if not text:
            raise Reject("empty answer")
        if text == inst["input"]["text"].strip():
            raise Reject("the text is unchanged: apply the requested change")
        problems = check_transform(self._tool(), inst["input"]["text"], text, inst["parameters"]["direction"],
                                   inst["strata"]["agreement"]["chain"])
        if problems:
            raise Reject("; ".join(problems[:8]))
        return {"text": text}

    def validate(self, rec, target):
        text = target.get("text")
        if not isinstance(text, str) or not text.strip():
            return ["empty target"]
        p, st = rec["parameters"], rec["strata"]
        if A.CATEGORY_OF.get(p.get("direction")) != p.get("category"):
            return ["the direction does not belong to the category"]
        if st.get("construction") == "unchanged":
            return [] if text == rec["input"]["text"] else ["an unchanged instance whose target differs from the input"]
        try:
            return check_transform(self._tool(), rec["input"]["text"], text, p["direction"], st["agreement"]["chain"])
        except Reject as e:
            return [str(e)]

    def generation(self):
        g = {**super().generation(), "label_quality": "silver"}
        if self.conf:
            store = store_of(self.conf)
            g["tools"] = {"udpipe": {**store.identity(), "use": "check of the answer; annotation of non-UD passages",
                                     "store": str(self.conf["store"])}}
        return g


SAMPLERS = [AgreementTeacherPassages()]
GENERATORS = [AgreementTeacher]
