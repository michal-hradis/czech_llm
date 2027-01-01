"""Rewriting with a teacher (#34, priority 2): rw.paraphrase, rw.simplify, rw.register_transfer
(teacher registers) and rw.speech_perspective.

One sampler (`rewrite_passage`) takes a verbatim passage and sets the parameters that depend on
it: what a paraphrase must keep (the kinds of items the passage has, sometimes one verbatim
expression as the `keep` input), and which speech/perspective change the passage can undergo
(cheap surface cues: quotation marks, a verb of saying followed by "že", first-person verb forms,
second-person forms, a passive participle). A cue is a sampling intention: the teacher is told to
return the text unchanged when the construction is absent (the catalogue's edge case), and an
unchanged answer is accepted with a note.

The teacher's semantic decisions (meaning kept, register reached, audience fit) are trusted; the
gates are what can be checked mechanically (review of #26): digit groups kept and none added,
verbatim keep items and quotations, length ratios, a copy check (character n-gram F-score against
the input, chrF-like), the sentence count when it is requested, remaining second-person forms for
ty -> vy, the share of unchanged words for the minimal speech/perspective rewrites. Proxies a valid
rewrite can fail (names by a 4-letter stem, language id) are diagnostics.

standard_from_colloquial is deterministic (det/colloquial.py); rw.expand_notes is built from atomic
claims (notes.py).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from czech_bench.text import words

from ..answers import plain_text
from ..units import count_sentences, gate_sentences
from ..interfaces import GenericSampler, Reject, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import SYSTEM, _missing_numbers, _numbers, diagnose, fill
from .common import foreign_letters, garbled_tokens

QUOTE_CHARS = "„“”\"«»"
QUOTED = re.compile(r"[„\"«]([^„“”\"«»\n]{1,200})[“”\"»]")
SAYING = re.compile(r"\b(?:řekl|řekla|řekli|uvedl|uvedla|uvedli|prohlásil|prohlásila|dodal|dodala|tvrdí|tvrdil|"
                    r"tvrdila|uvádí|říká|říkal|říkala|sdělil|sdělila|oznámil|oznámila|napsal|napsala|vysvětlil|"
                    r"vysvětlila|upozornil|upozornila|připomněl|připomněla|odpověděl|odpověděla),?\s+že\b", re.I)
FIRST_PERSON = re.compile(r"\b(?:jsem|já|mě|mne|mně|mi|mnou|můj|moje|mého|mému|mém|mým)\b", re.I)
FIRST_MALE = re.compile(r"\b\w+l\s+jsem\b|\bjsem\s+\w+l\b|\bjsem\s+byl\b", re.I)
FIRST_FEMALE = re.compile(r"\b\w+la\s+jsem\b|\bjsem\s+\w+la\b|\bjsem\s+byla\b", re.I)
SECOND_SG = re.compile(r"\b(?:tebe|tobě|tebou|tvůj|tvoje|tvá|tvé|tvého|tvému|tvém|tvým|tvými|tvých|jsi)\b", re.I)
SECOND_PL = re.compile(r"\b(?:Vy|Vás|Vám|Vámi|Váš|Vaše|Vašeho|Vašemu|Vašem|Vaším|Vašimi|Vašich|jste)\b")
PASSIVE = re.compile(r"\b(?:byl|byla|bylo|byli|byly|je|jsou|bude|budou)\s+(?:\w+\s+)?\w+(?:en|en[aoyi]|án|án[aoyi]|"
                     r"it|it[aoyi]|ut|ut[aoyi])\b", re.I)
ACTIVE_HINT = re.compile(r"\b\w+(?:il|ila|ali|ala|al|ili)\b", re.I)
REFERENTS = {"male": ["Petr", "Tomáš", "Jakub", "Martin", "pan Novák", "vypravěč"],
             "female": ["Marie", "Eva", "Lucie", "Jana", "paní Dvořáková", "vypravěčka"]}


# ----------------------------------------------------------------------------- shared checks

def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF, n = 1..6, beta 2) of hyp against ref, 0-1, on text with
    whitespace removed: a copy detector (1.0 = same characters)."""
    h, r = "".join(hyp.split()), "".join(ref.split())
    precs, recs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        common = sum((hc & rc).values())
        precs.append(common / sum(hc.values()))
        recs.append(common / sum(rc.values()))
    if not precs:
        return 0.0
    p, rr = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + rr == 0:
        return 0.0
    return (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


def word_overlap(a: str, b: str) -> float:
    """Share of the words of a kept, in order, in b (difflib matching blocks over lower-cased words)."""
    wa, wb = [w.lower() for w in words(a)], [w.lower() for w in words(b)]
    if not wa:
        return 1.0
    sm = SequenceMatcher(None, wa, wb, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(wa)


def mean_sentence_length(text: str) -> float:
    sents = gate_sentences(text)
    return len(words(text)) / max(1, len(sents))


def _caps(text: str) -> list[str]:
    """Capitalized words that do not start a sentence (rough names; for diagnostics and keep)."""
    out = []
    for m in re.finditer(r"\w+", text):
        w = m.group()
        before = text[:m.start()].rstrip(" \t\"„“(«»")
        if w[:1].isupper() and before and before[-1] not in ".!?…\n:" and len(w) > 2:
            out.append(w)
    return list(dict.fromkeys(out))


def _without_kept(text: str, src: str, keep: str | None = None) -> str:
    """text without what a paraphrase must keep verbatim or nearly so (quotations, the keep
    expression, numbers, the source's capitalized names by their 4-letter stem): the copy check
    compares only the rephrasable wording."""
    out = QUOTED.sub(" ", text)
    if keep:
        out = out.replace(keep, " ")
    out = re.sub(r"\d+", " ", out)
    stems = {w[:4].lower() for w in _caps(src)}
    return " ".join(w for w in out.split() if w[:4].lower().strip("„“\"(),.;:") not in stems)


def common_problems(src: str, text: str, keep_numbers: bool = True) -> list[str]:
    problems = []
    if keep_numbers:
        miss = _missing_numbers(src, text)
        if miss:
            problems.append(f"numbers of the text missing: {', '.join(miss[:8])} (keep every number and date)")
    new = _missing_numbers(text, src)
    if new:
        problems.append(f"numbers not in the text: {', '.join(new[:8])} (add no new information)")
    alien = foreign_letters(text, src) + odd_letters(text, src)
    if alien:
        problems.append(f"letters that are not Czech: {''.join(alien[:10])} (write in Czech)")
    return problems


def case_problems(src: str, text: str) -> list[str]:
    bad = garbled_tokens(text, src)
    return [f"words with a letter-case error: {', '.join(bad[:5])} (write them correctly)"] if bad else []


CZECH_LETTERS = set("abcdefghijklmnopqrstuvwxyzáčďéěíňóřšťúůýž")


def odd_letters(text: str, source: str) -> list[str]:
    """Latin letters outside the Czech alphabet that the source does not have (a glitch such as
    Turkish "yarışit" in a Czech paraphrase)."""
    have = {c.lower() for c in source}
    return sorted({c for c in text if c.isalpha() and c.lower() not in CZECH_LETTERS and c.lower() not in have
                   and "LATIN" in unicodedata.name(c, "")})


def ratio_problem(src: str, text: str, lo: float, hi: float) -> list[str]:
    r = len(words(text)) / max(1, len(words(src)))
    if not lo <= r <= hi:
        return [f"the rewrite has {len(words(text))} words, the text {len(words(src))}: keep the length between "
                f"{lo:.2f} and {hi:.2f} times the original"]
    return []


def lost_names(src: str, text: str) -> list[str]:
    low = text.lower()
    return [w for w in _caps(src) if w[:4].lower() not in low]


# ----------------------------------------------------------------------------- sampler

PERSPECTIVE_CUES = {
    "direct_to_indirect": lambda t: len(QUOTED.findall(t)) >= 1,
    "indirect_to_direct": lambda t: bool(SAYING.search(t)) and not QUOTED.search(t),
    "first_to_third_person": lambda t: len(FIRST_PERSON.findall(t)) >= 2 and bool(FIRST_MALE.search(t) or
                                                                               FIRST_FEMALE.search(t)),
    "ty_to_vy": lambda t: len(SECOND_SG.findall(t)) >= 1,
    "vy_to_ty": lambda t: len(SECOND_PL.findall(t)) >= 1,
    "active_to_passive": lambda t: len(ACTIVE_HINT.findall(t)) >= 2 and not PASSIVE.search(t),
    "passive_to_active": lambda t: bool(PASSIVE.search(t)),
}


_SPEAKER = re.compile(r"(?m)^\W*(?:Místo)?(?:[Pp]ředsed|Poslan|Senátor|Ministr|Zpravodaj|Předsedající)[^\n:.]{3,70}:"
                      r"|^\(\d{1,2}[.:]\d{2} hodin\)|^\(pokračuje ")


class RewritePassage(GenericSampler):
    """generic_text plus the passage-dependent parameters of the four teacher rewriting tasks (see
    the module docstring). A configured value the passage cannot have gives no instance."""
    name = "rewrite_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        lines = [x for x in text.split("\n") if x.strip()]
        if sum(len(x.split()) < 5 for x in lines) > 0.3 * len(lines):
            return None                       # lists, references, headings: not running text
        if spec.get("skip_transcripts") and _SPEAKER.search(text):
            return None                       # "Poslanec X: ...": a transcript, not a text with a register of its own
        rng = ctx.rng(task["id"], "rewrite", doc["id"])
        params = dict(inst["parameters"])
        inp = dict(inst["input"])
        derived = []
        tid = task["id"]
        if tid == "rw.paraphrase":
            if len(words(text)) < 10:
                return None
            avail = []
            if _caps(text):
                avail.append("names")
            if _numbers(text):
                avail.append("numbers")
            if QUOTED.search(text):
                avail.append("quotations")
            params["preserve"] = avail or None
            if rng.random() < float(spec.get("keep_share", 0.25)):
                cands = [m.group() for m in re.finditer(r"(?:[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]\w+\s){1,3}[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]\w+", text)]
                cands += [m.group(1).strip() for m in QUOTED.finditer(text) if 1 <= len(m.group(1).split()) <= 5]
                cands = [c for c in dict.fromkeys(cands) if text.count(c) == 1 and len(c) >= 5]
                if cands:
                    inp["keep"] = rng.choice(cands)
                    params["preserve"] = sorted(set(params["preserve"] or []) | {"terms"},
                                                key=["names", "numbers", "terms", "quotations"].index)
                    derived.append({"field": "keep", "kind": "given",
                                    "rule": "an expression of the passage that occurs once (a multiword name or a "
                                            "short quotation), drawn by the sampler"})
            if params["preserve"] is None:
                params.pop("preserve")
        elif tid == "rw.speech_perspective":
            conf = (spec.get("parameters") or {}).get("transformation")
            if conf is not None:
                allowed = list(conf["choice"]) if isinstance(conf, dict) and "choice" in conf else [conf]
            else:
                allowed = list(PERSPECTIVE_CUES)
            fits = [t for t in allowed if t in PERSPECTIVE_CUES and PERSPECTIVE_CUES[t](text)]
            if not fits:
                if rng.random() >= float(spec.get("absent_share", 0.0)):
                    return None
                fits = [rng.choice([t for t in allowed if t in PERSPECTIVE_CUES])]   # absent: unchanged
            weights = (conf or {}).get("choice") if isinstance(conf, dict) else None
            params["transformation"] = rng.choices(fits, [float((weights or {}).get(t, 1)) for t in fits])[0]
            params.pop("referent", None)
            if params["transformation"] == "first_to_third_person":
                g = "female" if FIRST_FEMALE.search(text) and not FIRST_MALE.search(text) else \
                    "male" if FIRST_MALE.search(text) and not FIRST_FEMALE.search(text) else None
                if g is None:
                    return None
                params["referent"] = rng.choice(REFERENTS[g])
        params.pop("incompatible", None)
        if tid == "rw.speech_perspective" and "transformation" not in params:
            return None
        return make_instance(task_id=tid, parameters=params, input=inp, sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


# ----------------------------------------------------------------------------- rw.paraphrase

PRESERVE_EN = {"names": "all names of persons, places and institutions (inflected as the new sentence needs)",
               "numbers": "all numbers, amounts and dates with the same values",
               "terms": "the expression given below, verbatim",
               "quotations": "every quotation in quotation marks, verbatim"}
DEGREE_EN = {"light": "Change the wording moderately: replace words with synonyms and rephrase some clauses; "
                      "the sentence structure may stay similar.",
             "strong": "Change the wording substantially: different words and different sentence structure "
                       "(word order, clause order, active/passive, nominal/verbal constructions), so that the text "
                       "reads as written independently."}
PARAPHRASE_PROMPT = """Paraphrase the Czech text below.

{degree}

Requirements:
- Keep the meaning exactly: every fact, statement, negation, modality, evaluation and the
  relations between them. Add nothing, leave nothing out, do not summarize or explain.
- Keep {preserve}.{keep}
{sentences}- Natural, correct contemporary Czech in the same register as the text; about the same length.
- Use only common, existing Czech words in correct forms, and check the agreement of every changed
  word. If you are not sure about a word, a form or a synonym's exact meaning, keep the original
  wording of that part: a correct partial paraphrase is better than a wrong word. No words of
  another language. Names of institutions, titles and quotations stay as they are (only inflected).
- Answer with the paraphrase only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


class ParaphraseTeacher(TeacherGenerator):
    name = "paraphrase_teacher"
    version = "3"           # 2: sentence counts by units.gate_sentences (#66); 3: letter-case glitches rejected
    prompt_version = "paraphrase-2"     # 2: #142 pilot: existing words only, keep the original when unsure
    max_output_tokens = 700
    COPY_MAX = {"strong": 0.75, "light": 0.9}
    checks = ("non-empty text; digit groups of the input kept and none added; no letters of another script or outside the Czech alphabet (unless in the input)",
              "no word with a letter-case glitch the input does not have ('TřebízskéhoH', 'COURTy')",
              "length ratio 0.75-1.35 (words)",
              "the keep expression and quotations (preserve=quotations) occur verbatim",
              "keep_sentence_count: the same number of sentences",
              "wording changed: chrF against the input <= 0.75 (strong) / 0.9 (light), quotations, the keep "
              "expression, numbers and names left out of both")
    diagnostics = ("names of the input missing by a 4-letter stem; language id (notes)",)
    limitations = ("meaning equivalence is the teacher's (no judge here)",
                   "names are checked by a stem proxy only (inflection changes the form)")

    def prompt_template(self):
        return PARAPHRASE_PROMPT + repr(PRESERVE_EN) + repr(DEGREE_EN)

    def request(self, inst):
        p = inst["parameters"]
        pres = [x for x in (p.get("preserve") or []) if x != "terms"]
        keep_items = [PRESERVE_EN[x] for x in pres] or ["all names, numbers and dates"]
        keep = inst["input"].get("keep")
        prompt = fill(PARAPHRASE_PROMPT, degree=DEGREE_EN[p.get("degree", "strong")],
                      preserve=", ".join(keep_items[:-1]) + (" and " if len(keep_items) > 1 else "") + keep_items[-1],
                      keep=f"\n- Keep this expression exactly as written (same characters): {keep}" if keep else "",
                      sentences="- Keep the number of sentences: exactly as many sentences as the text has.\n"
                      if p.get("keep_sentence_count") else "",
                      text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(inst["input"]["text"]))), "temperature": self.temperature}

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        if not text.strip():
            raise Reject("empty answer")
        return {"text": text.strip()}

    def validate(self, rec, target):
        p = rec["parameters"]
        src, text = rec["input"]["text"], target["text"]
        problems = common_problems(src, text) + case_problems(src, text) + ratio_problem(src, text, 0.75, 1.35)
        keep = rec["input"].get("keep")
        if keep and keep not in text:
            problems.append(f"the expression „{keep}“ must occur exactly as written")
        if "quotations" in (p.get("preserve") or []):
            for m in QUOTED.finditer(src):
                if m.group(1).strip() not in text:
                    problems.append(f"the quotation „{m.group(1).strip()}“ must stay verbatim")
        if p.get("keep_sentence_count"):
            a, b = count_sentences(src), count_sentences(text)
            if a != b:
                problems.append(f"the paraphrase has {b} sentences; the text has {a}: keep the number of sentences")
        c = chrf(_without_kept(text, src, keep), _without_kept(src, src, keep))
        mx = self.COPY_MAX[p.get("degree", "strong")]
        if c > mx:
            problems.append(f"the wording is too close to the original (character overlap {c:.2f} > {mx}): "
                            "rephrase more")
        lost = lost_names(src, text)
        if lost:
            self.note(f"diagnostic: names of the text not found by stem: {', '.join(lost[:8])}")
        diagnose(self, text, src, "cs")
        return problems


# ----------------------------------------------------------------------------- rw.simplify

AUDIENCE_EN = {"general_public": "an adult reader without special knowledge of the field",
               "children_10_12": "children aged 10-12: everyday words, short sentences, concrete explanations",
               "non_native_b1": "a non-native speaker of Czech at level B1: common words, simple and regular "
                                "sentence structure, no idioms",
               "plain_language_official": "citizens reading an official text in plain language: direct address "
                                          "where natural, active voice, short sentences, no officialese"}
TERMS_EN = {"explain": "Explain each technical term briefly where it first occurs (a short clause or apposition).",
            "replace": "Replace technical terms with common words that mean the same.",
            "keep": "Keep technical terms as they are (do not explain or replace them)."}
SIMPLIFY_PROMPT = """Rewrite the Czech text below so that it is easy to understand for {audience}.

Requirements:
- Keep every fact: nothing lost, distorted or added (no new facts, examples or evaluations).
  Keep all names, numbers and dates with the same values; write numbers as the text writes them.
- {terms} An explanation must be general knowledge that is certainly correct and
  must add no fact about the subject of the text; if you are not sure, use a simpler word with the
  same meaning or keep the term rather than explain it inaccurately.
- {split}
- Correct contemporary Czech with common, existing words in correct forms; keep names exactly
  (only inflected); no words of another language. One or more paragraphs of running text, no list
  or headings.
- Answer with the simplified text only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


class SimplifyTeacher(TeacherGenerator):
    name = "simplify_teacher"
    version = "3"           # 2: sentence counts by units.gate_sentences (#66); 3: letter-case glitches rejected
    prompt_version = "simplify-2"       # 2: #142 pilot: only certain explanations, existing words, names kept
    max_output_tokens = 900
    checks = ("non-empty text; digit groups of the input kept and none added; no letters of another script or outside the Czech alphabet (unless in the input)",
              "no word with a letter-case glitch the input does not have ('TřebízskéhoH', 'COURTy')",
              "length ratio 0.6-1.8 (words)",
              "may_split_sentences: mean sentence length not above the input's; when false, the sentence count "
              "may differ by at most 1 (or under 20 %), a clearer change is rejected")
    diagnostics = ("chrF against the input above 0.9 (a near copy); names missing by stem; language id (notes)",)
    limitations = ("audience fit and faithfulness are the teacher's (no judge or readability model here)",
                   "terms=keep/replace are stated, not checked: the input has no list of terms")

    def prompt_template(self):
        return SIMPLIFY_PROMPT + repr(AUDIENCE_EN) + repr(TERMS_EN)

    def request(self, inst):
        p = inst["parameters"]
        split = ("Long sentences may be split into shorter ones." if p.get("may_split_sentences", True) else
                 "Keep the sentence boundaries of the text: simplify inside each sentence, do not split or join "
                 "sentences.")
        prompt = fill(SIMPLIFY_PROMPT, audience=AUDIENCE_EN[p["audience"]], terms=TERMS_EN[p.get("terms", "explain")],
                      split=split, text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(inst["input"]["text"])), per_word=4.0),
                "temperature": self.temperature}

    REQUIRED_PARAMS = ("audience",)

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        if not text.strip():
            raise Reject("empty answer")
        return {"text": text.strip()}

    def validate(self, rec, target):
        p = rec["parameters"]
        src, text = rec["input"]["text"], target["text"]
        problems = common_problems(src, text) + case_problems(src, text) + ratio_problem(src, text, 0.6, 1.8)
        if p.get("may_split_sentences", True):
            a, b = mean_sentence_length(src), mean_sentence_length(text)
            if b > a * 1.05 and b > 12:
                problems.append(f"sentences are on average {b:.0f} words long, the text's {a:.0f}: use shorter "
                                "sentences")
        else:
            n_src, n_out = count_sentences(src), count_sentences(text)
            if abs(n_out - n_src) >= max(2, 0.2 * n_src):      # clearly split or joined, not a splitter slip
                problems.append(f"{n_out} sentences for the text's {n_src}: keep the sentence boundaries, do not "
                                "split or join sentences")
            elif n_out != n_src:
                self.note("diagnostic: sentence count changed although may_split_sentences is false")
        if chrf(text, src) > 0.9:
            self.note("diagnostic: near copy of the input (chrF > 0.9)")
        lost = lost_names(src, text)
        if lost:
            self.note(f"diagnostic: names of the text not found by stem: {', '.join(lost[:8])}")
        diagnose(self, text, src, "cs")
        return problems


# ----------------------------------------------------------------------------- rw.register_transfer

REGISTER_EN = {
    "formal": "a formal, polite written register (e.g. formal correspondence): standard Czech, no colloquial "
              "words, complete sentences",
    "informal": "an informal, friendly register as in a personal message to an acquaintance: everyday words, "
                "simpler sentences; still written, understandable Czech (light colloquial forms are allowed, no "
                "vulgarisms, no emoji)",
    "journalistic": "the register of a news report: neutral, factual, the main information first, short paragraphs",
    "scientific": "the register of a scientific or technical text: precise terms, impersonal and nominal "
                  "constructions, no emotional expressions",
    "administrative": "the register of an official administrative document: impersonal, precise, standard "
                      "formulas of Czech officialese, no evaluation",
}
REGISTER_PROMPT = """Rewrite the Czech text below into {register}.

Requirements:
- Keep the content exactly: every fact, statement and its meaning; add nothing, leave nothing out.
  Keep all names, numbers and dates with the same values.
- Change what the register needs (vocabulary, sentence structure, forms of address); the whole text
  must be consistently in the new register.
- If the text is already in this register, return it unchanged.
- Answer with the rewritten text only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


class RegisterTeacher(TeacherGenerator):
    name = "register_teacher"
    version = "1"
    prompt_version = "register-1"
    max_output_tokens = 800
    SUPPORTED = {"target_register": tuple(REGISTER_EN), "keep_vocabulary": (False,)}
    REQUIRED_PARAMS = ("target_register",)
    checks = ("non-empty text; digit groups of the input kept and none added; no letters of another script or outside the Czech alphabet (unless in the input)",
              "length ratio 0.5-2.0 (words)")
    diagnostics = ("unchanged text (an input already in the register); names missing by stem; language id",)
    limitations = ("reaching the register is the teacher's (no judge here)",
                   "standard_from_colloquial is the deterministic route (colloquial_forms)")

    def prompt_template(self):
        return REGISTER_PROMPT + repr(REGISTER_EN)

    def request(self, inst):
        prompt = fill(REGISTER_PROMPT, register=REGISTER_EN[inst["parameters"]["target_register"]],
                      text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(inst["input"]["text"])), per_word=4.0),
                "temperature": self.temperature}

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        if not text.strip():
            raise Reject("empty answer")
        return {"text": text.strip()}

    def validate(self, rec, target):
        src, text = rec["input"]["text"], target["text"]
        problems = common_problems(src, text) + ratio_problem(src, text, 0.5, 2.0)
        if " ".join(text.split()) == " ".join(src.split()):
            self.note("unchanged")
        lost = lost_names(src, text)
        if lost:
            self.note(f"diagnostic: names of the text not found by stem: {', '.join(lost[:8])}")
        diagnose(self, text, src, "cs")
        return problems


# ----------------------------------------------------------------------------- rw.speech_perspective

TRANSFORM_EN = {
    "direct_to_indirect": "Change direct speech (quoted) into indirect (reported) speech: a dependent clause "
                          "with že / aby / zda, without quotation marks, with persons and deictic words shifted "
                          "as Czech requires.",
    "indirect_to_direct": "Change indirect (reported) speech into direct speech in Czech quotation marks („…“), "
                          "with persons and tenses as the speaker would say them.",
    "first_to_third_person": "Retell the text in the third person: the first-person narrator becomes "
                             "{referent} (use this name or description where needed; otherwise third-person "
                             "verb forms and pronouns).",
    "third_to_first_person": "Retell the text in the first person, from the point of view of {referent}.",
    "ty_to_vy": "Change the informal address of the addressee (tykání, 2nd person singular) into the polite "
                "address (vykání): 2nd person plural verb forms and the pronouns vy / váš (capitalized Vy, Vás, "
                "Vám, Váš in a letter or message to one person).",
    "vy_to_ty": "Change the polite address of the addressee (vykání) into the informal address (tykání, 2nd "
                "person singular verb forms and the pronouns ty / tvůj). Leave plural address of several "
                "people unchanged.",
    "active_to_passive": "Change clauses in the active voice into the passive voice (a passive participle with "
                         "být, or a reflexive passive where it is more natural), keeping their meaning.",
    "passive_to_active": "Change passive clauses into the active voice, with the agent as the subject where the "
                         "text names it (otherwise a general subject or a reflexive construction).",
}
PERSPECTIVE_PROMPT = """Change exactly one property of the Czech text below.

{transformation}

Requirements:
- Change only what this transformation requires, together with the grammatical agreement it
  causes. Keep all other words, the word order, the style, the punctuation and the paragraphs.
- Keep the meaning, all names, numbers and dates.
- If the text does not contain the construction to change, return it unchanged.
- Answer with the changed text only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


class PerspectiveTeacher(TeacherGenerator):
    name = "perspective_teacher"
    version = "1"
    prompt_version = "perspective-1"
    max_output_tokens = 700
    SUPPORTED = {"transformation": tuple(TRANSFORM_EN)}
    REQUIRED_PARAMS = ("transformation",)
    MIN_KEPT = {"first_to_third_person": 0.5, "third_to_first_person": 0.5}
    checks = ("non-empty text; digit groups of the input kept and none added; no letters of another script or outside the Czech alphabet (unless in the input)",
              "minimal rewrite: at least 60 % of the input words kept in order (50 % for narrator changes)",
              "direct_to_indirect: fewer quotation marks than the input (unless unchanged)",
              "ty_to_vy: no 2nd person singular forms left (tebe, tobě, tvůj, jsi, ...)")
    diagnostics = ("unchanged text (construction absent); language id (notes)",)
    limitations = ("the sampler's construction cues are surface patterns; the teacher decides what changes",
                   "agreement is the teacher's (no tagger check)")

    def prompt_template(self):
        return PERSPECTIVE_PROMPT + repr(TRANSFORM_EN)

    def request(self, inst):
        p = inst["parameters"]
        tr = fill(TRANSFORM_EN[p["transformation"]], referent=p.get("referent") or "the person named in the text")
        prompt = fill(PERSPECTIVE_PROMPT, transformation=tr, text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(inst["input"]["text"]))), "temperature": self.temperature}

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        if not text.strip():
            raise Reject("empty answer")
        return {"text": text.strip()}

    def validate(self, rec, target):
        tr = rec["parameters"]["transformation"]
        src, text = rec["input"]["text"], target["text"]
        problems = common_problems(src, text)
        if " ".join(text.split()) == " ".join(src.split()):
            self.note("unchanged")
            return problems
        kept = word_overlap(src, text)
        lo = self.MIN_KEPT.get(tr, 0.6)
        if kept < lo:
            problems.append(f"only {kept:.0%} of the words are kept: change only what the transformation needs")
        if tr == "direct_to_indirect" and sum(text.count(c) for c in QUOTE_CHARS) >= \
                sum(src.count(c) for c in QUOTE_CHARS):
            problems.append("the quoted direct speech is still in quotation marks: report it in a dependent clause")
        if tr == "ty_to_vy":
            left = SECOND_SG.findall(text)
            if left:
                problems.append(f"informal 2nd person singular forms remain: {', '.join(left[:6])}")
        diagnose(self, text, src, "cs")
        return problems


SAMPLERS = [RewritePassage()]
GENERATORS = [ParaphraseTeacher, SimplifyTeacher, RegisterTeacher, PerspectiveTeacher]
