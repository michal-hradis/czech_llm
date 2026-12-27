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
  first- and second-person auxiliary "jsem / jsi / jsme / jste" of a chain verb may disappear);
* a changed word keeps its lemma and its negation (the prefix ne-) and differs only in the
  features the category may change (gender: Gender, Animacy; number: Number, Gender, Animacy;
  tense: Tense, VerbForm, Mood, Gender, Animacy, Voice), with the requested value where it has
  the feature; features the tool leaves out or lists with several values, and Aspect (lexical,
  compared through the lemma), do not count as different. When the tool's analysis of the new
  form fails this, any reading of the form in the UD treebanks that passes is accepted (the
  tool's lemma or features of one word can be wrong in a new context: provází, zaskočená);
* tense: each chain verb's present form has the person and number recorded at sampling from the
  original auxiliary, subject or first conjunct (jsem seděl a četl -> sedím a čtu, never sedí a
  čte); passages where it is not certain are not sampled;
* number: a pronoun of the chain (a 3rd person personal or possessive pronoun after the subject
  noun with no other possible antecedent before it) keeps its person and case and may change its
  lemma only within its class (mu -> jim, jeho -> jejich; never mu -> nám); for a possessive the
  possessor's number changes;
* every chain word changes, unless its form is the same with the requested value (syncretism:
  aktivní, nesouhlasí in both numbers; by the tool's analysis of the answer or a UD reading);
* every other word is unchanged, except (number, tense) an agreeing dependent of a chain word in
  the tool's parse (an adjective, determiner or auxiliary the chain missed) as another form of
  itself in the requested direction; never a noun or a pronoun outside the chain, never for
  gender (only the narrator's words).

No judge. The labels are silver: the chain and the checks are only as good as the annotation and
the tool. A share of the instances (`unchanged_share`, default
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

VERSION = "2"
ALLOWED = {"gender": {"Gender", "Animacy"},
           "number": {"Number", "Gender", "Animacy"},
           # Person: the l-participle has none; the present form's is checked against the recorded one
           "tense": {"Tense", "VerbForm", "Mood", "Gender", "Animacy", "Voice"}}
PRONOUN_LEMMAS = {"on", "ona", "ono", "oni", "jeho", "její", "jejich", "svůj"}


def _store(spec: dict):
    return store_of(_conf(spec)) if spec.get("annotation") else None


def teacher_categories(spec: dict, gold: bool, allowed: list[str]) -> list[str]:
    """The categories of the configured directions for a document; gender on a document without
    manual annotation only with spec `silver_gender: true` (see AgreementTeacherPassages)."""
    conf = configured_values(spec, "category") or ["gender", "number", "tense"]
    cats = [c for c in ("gender", "number", "tense") if c in conf and any(A.CATEGORY_OF[d] == c for d in allowed)]
    if not gold and not spec.get("silver_gender"):
        cats = [c for c in cats if c != "gender"]
    return cats


class AgreementTeacherPassages(DetSampler):
    """Passages with a gender, number or tense chain (czech_gen.det.agreement) for the teacher
    route: UD treebank documents (manual annotation; gender only where ud_gold cannot inflect)
    and, with spec `annotation`, other documents through the stored UDPipe annotation.

    Gender on the UDPipe annotation only with spec `silver_gender: true` (#66): in prod-export-v4
    about one in 25-33 accepted gender records changed a word that does not refer to the narrator
    (a coordinated or subjectless third-person predicate the parse attached to the narrator, e.g.
    "mě naskočil Míka" -> "naskočila"); the UDPipe re-parse check accepts these, because the chain
    itself is wrong. All the inspected errors were on UDPipe-annotated documents."""
    name = "agreement_teacher_passages"
    version = "3"           # 3: gender on silver annotation only with silver_gender (#66)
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
        cats = teacher_categories(spec, gold, allowed)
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
              "sentences where it is the unexpressed subject), and the pronouns referring to it (keep their "
              "person and case: \"mu\" -> \"jim\").",
    "pl->sg": "The noun \"{referent}\" becomes singular (one of them instead of several): change every "
              "occurrence of that noun into the singular, together with every word that agrees with it: its "
              "adjectives and determiners, the verbs it is the subject of (also in later clauses and "
              "sentences where it is the unexpressed subject), and the pronouns referring to it (keep their "
              "person and case: \"jim\" -> \"mu\").",
    "past->present": "Change the text from the past tense into the present tense: every past-tense verb "
                     "becomes the present tense of the same verb (\"šel jsem\" -> \"jdu\", \"byl\" -> \"je\", "
                     "\"byly prováděny\" -> \"jsou prováděny\"), in the same person and number (\"jsme měli\" -> "
                     "\"máme\", never \"mají\").",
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
    """UDPipe tokens of a text ({form, lemma, upos, feats, deprel, start, end, sent, h}; h the
    index of the head in the list, None for a root) and the number of sentences."""
    sents, dropped = tool(text)
    if dropped:
        raise Reject("the tool could not align the text")
    out = []
    for si, (_s, _e, rows, mwts) in enumerate(sents):
        if mwts:
            raise Reject("a contracted form (abych, kdyby, naň) the tool splits into two words")
        base = len(out)
        for r in rows:
            feats = dict(kv.split("=", 1) for kv in r[4].split("|") if "=" in kv) if r[4] != "_" else {}
            h = int(r[5]) if str(r[5]).isdigit() else 0
            out.append({"form": r[0], "lemma": r[1], "upos": r[2], "feats": harmonize(r[2], feats),
                        "deprel": r[6], "start": r[7], "end": r[8], "sent": si,
                        "h": base + h - 1 if 0 < h <= len(rows) else None})
    return out, len(sents)


def _dropped_aux(t: dict, toks: list[dict], chain: set) -> bool:
    """A 1st/2nd person present auxiliary of a chain verb (jsem seděl -> sedím) or of a predicate
    whose copula is in the chain (byl jsem unavený -> jsem unavený: the copula takes its place)."""
    if not (t["upos"] == "AUX" and t["lemma"] == "být" and t["deprel"] == "aux" and t["h"] is not None and
            bool(A.vals(t["feats"], "Person") & {"1", "2"}) and t["feats"].get("Tense") == "Pres"):
        return False
    h = t["h"]
    return (toks[h]["start"], toks[h]["end"]) in chain or \
        any(k["h"] == h and k["deprel"] == "cop" and (k["start"], k["end"]) in chain for k in toks)


# features not compared: Aspect is lexical (the lemma is compared) and the tool often guesses it
# differently for two forms of one verb; Polarity is compared by the forms (the prefix ne-)
UNCOMPARED = {"Aspect", "Polarity"}
# a word outside the chain may change only as an agreeing dependent of a chain word (an
# adjective or auxiliary the chain missed), never a noun or a pronoun (sirotků -> sirotka, mu -> nám)
AGREEING = {"number": {"ADJ", "DET", "VERB", "AUX"}, "tense": {"AUX"}, "gender": set()}
AGREEING_RELS = {"amod", "det", "aux", "aux:pass", "cop", "xcomp"}
# a pronoun of the chain may change its lemma only within its class (on -> oni, jeho -> jejich);
# its person and case are always kept
PRONOUN_CLASSES = ({"on", "ona", "ono", "oni"}, {"jeho", "její", "jejich"})
POSS_ALLOWED = {"Number[psor]", "Gender[psor]"}


def _differ(fa: dict, fb: dict) -> set[str]:
    """Features present in both with disjoint values (a missing or multi-valued feature of the
    tool does not count as a difference)."""
    return {k for k in set(fa) & set(fb) if k not in UNCOMPARED and not (A.vals(fa, k) & A.vals(fb, k))}


def _negated(t: dict) -> bool:
    f, lem = t["form"].lower(), t["lemma"].lower()
    return f.startswith("ne") and not lem.startswith("ne")


def _pronoun(t: dict) -> str | None:
    """'poss' for a possessive personal pronoun, 'prs' for another personal or relative one."""
    if t["upos"] not in ("PRON", "DET"):
        return None
    if t["feats"].get("PronType") not in ("Prs", "Rel") and t["lemma"] not in PRONOUN_LEMMAS:
        return None
    return "poss" if t["feats"].get("Poss") == "Yes" else "prs"


def _same_word(la: str, lb: str, pron: str | None) -> bool:
    la, lb = la.lower(), lb.lower()
    return la == lb or (pron is not None and any(la in c and lb in c for c in PRONOUN_CLASSES))


def _form_ok(ta: dict, tb: dict, allowed: set, feat: str, dv: str, pron: str | None,
             person: tuple[str, str] | None = None) -> str | None:
    """Why tb is not a form of ta's word differing only in `allowed` features with feat=dv (and,
    with `person`, of that person and number), or None. The tool's analysis of tb first; if it
    disagrees, any reading of tb's form in the UD treebanks (the tool's lemma or features of one
    form can be wrong in a new context)."""
    if _negated(ta) != _negated(tb) and ta["upos"] in ("VERB", "AUX", "ADJ", "ADV"):
        return f"„{ta['form']}“ -> „{tb['form']}“ changes the negation"

    def fits(lemma, upos, feats) -> str | None:
        if not _same_word(ta["lemma"], lemma, pron):
            return f"„{tb['form']}“ is not a form of the same word as „{ta['form']}“"
        bad = _differ(ta["feats"], feats) - allowed
        if bad:
            return f"„{ta['form']}“ -> „{tb['form']}“ also changes {', '.join(sorted(bad))}"
        if feats.get(feat) and dv not in A.vals(feats, feat):
            return f"„{tb['form']}“ does not have {feat}={dv}"
        if person is not None:
            p, n = person
            if p not in A.vals(feats, "Person") or n not in A.vals(feats, "Number"):
                return (f"„{tb['form']}“ must keep the person and number of „{ta['form']}“ "
                        f"({p}. person {'singular' if n == 'Sing' else 'plural'})")
        return None

    why = fits(tb["lemma"], tb["upos"], tb["feats"])
    if why is None:
        return None
    for lemma, upos, fk in A.readings(tb["form"]):
        if upos == ta["upos"] and fits(lemma, upos, dict(fk)) is None:
            return None
    return why


def check_transform(tool, src: str, out: str, direction: str, chain: list[list],
                    persons: list[list] | None = None) -> list[str]:
    """Problems of a rewrite `out` of `src` (see the module docstring); [] if none. `persons`
    (tense): [start, end, Person, Number] the present form of each chain verb must have."""
    cat = A.CATEGORY_OF[direction]
    feat, _sv, dv = A.DIRECTION[direction]
    a, na = parse_tokens(tool, src)
    b, nb = parse_tokens(tool, out)
    problems = []
    if na != nb:
        problems.append(f"the text has {na} sentences; keep them all, the answer has {nb}")
    want = {(s, e) for s, e, _f in chain}
    found = {(t["start"], t["end"]) for t in a} & want
    if found != want:
        raise Reject("the chain words are not tokens of the tool's parse of the input")
    person = {(s, e): (p, n) for s, e, p, n in (persons or [])}
    if cat == "tense":
        if not want <= set(person):
            raise Reject("the person of a chain verb is not recorded")
        a = [t for t in a if not _dropped_aux(t, a, want)]
    if len(a) != len(b):
        return problems + [f"words were added or removed ({len(a)} -> {len(b)} words): change only word forms, "
                           "keep all other words and their order"]
    for ta, tb in zip(a, b):
        key = (ta["start"], ta["end"])
        in_chain = key in want
        pron = _pronoun(ta)
        allowed, f = ALLOWED[cat], feat
        if pron == "poss":                  # jeho -> jejich: the possessor's number
            allowed, f = POSS_ALLOWED, f"{feat}[psor]"
        if ta["form"] == tb["form"]:
            # a syncretic form (aktivní, nesouhlasí: the same in both numbers) may stay
            if in_chain and dv not in A.vals(tb["feats"], f) and \
                    not any(l == ta["lemma"] and dv in A.vals(dict(fk), f) for l, _u, fk in A.readings(tb["form"])):
                problems.append(f"„{ta['form']}“ must change ({f} {dv})")
            elif in_chain and key in person and tb["feats"].get("Tense") != "Pres":
                problems.append(f"„{ta['form']}“ must change to the present tense")
            continue
        if not in_chain:
            head = a[ta["h"]] if ta["h"] is not None and ta["h"] < len(a) else None
            agreeing = pron is None and ta["upos"] in AGREEING[cat] and ta["deprel"] in AGREEING_RELS and \
                head is not None and (head["start"], head["end"]) in want
            why = _form_ok(ta, tb, allowed, f, dv, None) if agreeing else "not agreeing"
            if why is not None:
                problems.append(f"„{ta['form']}“ was changed to „{tb['form']}“: change only the words that "
                                + ("refer to the narrator" if cat == "gender" else "agree with the changed category"))
            continue
        why = _form_ok(ta, tb, allowed, f, dv, pron, person.get(key))
        if why is not None:
            problems.append(why)
    return problems


class AgreementTeacher(TeacherGenerator):
    """The rewritten passage (silver), checked by re-parsing with UDPipe; the unchanged
    instances need no request."""
    name = "agreement_teacher"
    version = VERSION
    prompt_version = "agreement-2"
    route = "teacher"
    max_output_tokens = 600
    SUPPORTED = {"scope": ("whole_text",)}
    checks = ("UDPipe parse of input and answer: same sentences and words one to one in order (tense: the 1st/2nd "
              "person past auxiliary may disappear)",
              "a changed word keeps its lemma and negation and differs only in the category's features (the "
              "tool's analysis or a UD treebank reading of the form); a pronoun of the chain keeps its person and "
              "case (on -> oni, jeho -> jejich); a tense change keeps each verb's recorded person and number",
              "every chain word changes (unless syncretic) to the requested value; other words unchanged, except "
              "an agreeing dependent of a chain word (adjective, determiner, auxiliary) in the requested direction",
              "unchanged instances (the passage already has the requested form): the input, without a request")
    limitations = ("the chain and the checks are only as good as the annotation and UDPipe (silver)",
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
                                   inst["strata"]["agreement"]["chain"], inst["strata"]["agreement"].get("persons"))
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
            return check_transform(self._tool(), rec["input"]["text"], text, p["direction"], st["agreement"]["chain"],
                                   st["agreement"].get("persons"))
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
