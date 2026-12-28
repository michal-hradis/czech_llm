"""Paraphrase identification (#36): sem.paraphrase_identify, binary mode, from accepted teacher
records of the same run (or of `upstream_runs`), without new inference.

Pairs, text_a always a verbatim span of the source document:

* route `rewrite` (from rw.paraphrase): text_a is the paraphrased passage, or 1-3 of its
  sentences when the paraphrase kept the sentence count (keep_sentence_count; the sentences
  are paired by position and must keep the same digit groups); text_b is the teacher's
  paraphrase of it. The paraphrase is checked by rw.paraphrase's own gates (numbers kept, a
  changed wording, length); its meaning is the teacher's.
* route `claims` (from ext.atomic_claims): text_a is a sentence that states exactly one explicit
  claim and needs no other sentence as evidence (no resolved pronoun from elsewhere); text_b is
  that claim, rewritten by the claims teacher as a standalone sentence.

Labels are known by construction (the catalogue's minimal pairs):

* perturbation none: text_b is the paraphrase (the claim): parafráze.
* negation, quantity, date, modality: one explicit edit of the paraphrase (the checked edit
  primitives of evaluation/injected.py: a negation flipped in a short verb table, a number or
  date that occurs in neither text, a certainty word added to an affirmative verb), route
  rewrite; on route claims the claims teacher's contradicting edits of the claim, which also
  give name and temporal edits: není parafráze.
* topic_neighbour: text_b is a neighbouring passage of the same document (the sentences right
  after or before text_a, sharing a content word with it): není parafráze.

A construction does not guarantee the meaning: a teacher paraphrase may omit or change
something, a claim may not carry the whole sentence, a neighbouring passage may say the same. So
one blind verification call (`paraphrase_verifier`) sees only the displayed pair and judges
whether each text conveys everything the other does; the record is kept only when its verdict
(equivalent / non-equivalent) equals the constructed label. Disagreements and ambiguous answers
are skipped, never retried towards the expected label. Labels are silver
(`generation.label_quality`); `generation.upstream` names the upstream record.

The target keeps a reason (`explanation`) naming the changed property and quoting the changed
wording of text_b. The graded mode (STS 0-5) is not generated.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from czech_bench.text import words

from .. import units
from ..answers import parse_json
from ..interfaces import LocalGenerator, Reject, Sampler, Skip, TeacherGenerator
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .claims import _annotation, _generated
from .injected import WORD, _plain, apply, modality_edits, negation_edits, number_edits, overlap

VERSION = "3"           # 3: changed years stay possible years (#66)
YES, NO = "parafráze", "není parafráze"
LABEL_SET = [YES, NO]
ROUTES = {"rewrite": "rw.paraphrase", "claims": "ext.atomic_claims"}
EDIT_KIND = {"negation": "negation", "number": "quantity", "date": "date", "modality": "modality"}
PERTURBATIONS = ("negation", "quantity", "name", "date", "temporal", "modality", "topic_neighbour")
REASON = {"negation": "Druhý text tvrdí opak: „{b}“.",
          "quantity": "Texty se liší v čísle: druhý text uvádí „{b}“.",
          "date": "Texty se liší v datu: druhý text uvádí „{b}“.",
          "name": "Texty se liší ve jménu: druhý text uvádí „{b}“.",
          "temporal": "Texty se liší v časovém určení nebo pořadí událostí: druhý text uvádí „{b}“.",
          "modality": "Texty se liší mírou jistoty: druhý text uvádí „{b}“.",
          "topic_neighbour": "Texty se týkají stejné věci, ale sdělují něco jiného.",
          "none": "Oba texty sdělují totéž."}


def _digits(s: str) -> list[str]:
    return sorted(m.group() for m in WORD.finditer(s) if m.group().isdigit())


def _window(sents, rng, lo, hi, text) -> tuple[int, int] | None:
    """1-3 consecutive sentences (indices i..j) of lo-hi words."""
    cands = [(i, j) for i in range(len(sents)) for j in range(i, min(i + 3, len(sents)))
             if lo <= len(words(text[sents[i][0]:sents[j][1]])) <= hi]
    return rng.choice(cands) if cands else None


def _stems(t: str) -> set[str]:
    return {w.lower()[:5] for w in words(t) if len(w) >= 4}


def stem_overlap(a: str, b: str) -> float:
    """Share of a's content-word stems (5-letter prefixes of 4+ letter words) found in b."""
    sa = _stems(a)
    return len(sa & _stems(b)) / len(sa) if sa else 0.0


ADDED_SOURCE = {"autor", "podle", "dle"}


def new_names(a: str, b: str, initial: bool = True) -> list[str]:
    """Words of b that say more than a: capitalized words of 2+ letters whose stem is not in a
    (with initial False, not the first word of a sentence: a paraphrase may start a sentence with
    another word), and for claims an added source ("autor", "podle"). A claim that names its
    subject from the context ("Josef Duda působil ..." for "Působil ...") is no paraphrase."""
    sa = _stems(a) | {w.lower()[:5] for w in words(a)}
    out = []
    for m in re.finditer(r"\w+", b):
        w = m.group()
        first = not b[:m.start()].strip() or b[:m.start()].rstrip()[-1:] in ".!?»„\"–:"
        if len(w) < 2 or w.lower()[:5] in sa or (first and not initial):
            continue
        if w[:1].isupper() or (initial and w.lower() in ADDED_SOURCE):
            out.append(w)
    return out


def standalone(t: str) -> bool:
    """A text that starts like a sentence (a capital, possibly after quotes) and has no line break."""
    return "\n" not in t.strip() and t.lstrip("»„\"'(–- ")[:1].isupper() and not t.lstrip()[:1] == "("


def changed_wording(a: str, b: str) -> str:
    """The words of b that differ from a (the first differing region, whole words)."""
    wa, wb = a.split(), b.split()
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if tag != "equal":
            if j2 > j1:
                return " ".join(wb[j1:j2]).strip(",.;:")
            return " ".join(wb[max(0, j1 - 1):j1 + 1]).strip(",.;:")
    return ""


class ParaphrasePairs(Sampler):
    """sem.paraphrase_identify from an accepted rw.paraphrase or ext.atomic_claims record (spec
    `from_task`, one or both). Spec: `labels` (weights of parafráze / není parafráze, default 1:1),
    `perturbations` (weights of the negative constructions, default equal)."""
    name = "paraphrase_pairs"
    version = VERSION

    def check_spec(self, task, spec):
        conf = (spec.get("parameters") or {}).get("mode")
        if conf not in (None, "binary"):
            raise SpecError(f"{task['id']}: sampler {self.name} generates mode binary only")
        bad = set(spec.get("perturbations") or {}) - set(PERTURBATIONS)
        if bad:
            raise SpecError(f"{task['id']}: unknown perturbations {sorted(bad)}")

    def make_derived(self, ctx, task, spec, rec, stratum):
        route = next((r for r, t in ROUTES.items() if t == rec["task_id"]), None)
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if route is None or src is None or rec["validation"]["status"] != "accepted":
            return None
        doc = ctx.pool.get(src["doc_id"])
        rng = ctx.rng(task["id"], "pair", rec["record_id"])
        lo, hi = spec["length_words"]
        pair = (self._rewrite if route == "rewrite" else self._claims)(rec, src, doc, rng, lo, hi)
        if pair is None:
            return None
        text_a = doc["text"][pair["span_a"][0]:pair["span_a"][1]]
        if not standalone(text_a) or new_names(text_a, pair["text_b"], initial=route == "claims") or \
                len(_stems(pair["text_b"]) - _stems(text_a)) > (2 if route == "claims" else 99):
            return None                    # a fragment, or a pair whose text_b says more than text_a
        lw = spec.get("labels") or {YES: 1, NO: 1}
        label = rng.choices(list(lw), [float(v) for v in lw.values()])[0]
        if label not in LABEL_SET:
            raise SpecError(f"{task['id']}: labels are {LABEL_SET}")
        span_a, original = pair["span_a"], pair["text_b"]
        edits, perturbation, span_b = [], "none", None
        if label == NO:
            cands = self._negatives(pair, text_a, doc, rng, lo, hi)
            pw = spec.get("perturbations") or {}
            cands = [c for c in cands if float(pw.get(c[0], 1)) > 0]
            if not cands:
                return None
            kinds = sorted({c[0] for c in cands})
            perturbation = rng.choices(kinds, [float(pw.get(k, 1)) for k in kinds])[0]
            c = rng.choice([c for c in cands if c[0] == perturbation])
            if perturbation == "topic_neighbour":
                span_b = c[1]
                text_b = doc["text"][span_b[0]:span_b[1]]
            elif route == "rewrite":
                edits = [c[1]]
                text_b, _ = apply(original, edits)
            else:
                text_b = c[1]                # the claims teacher's contradicting edit of the claim
        else:
            text_b = original
        if text_b == text_a:
            return None
        params = ctx.parameters(task, spec, doc, mode="binary", perturbation=perturbation)
        sources = [source_ref(doc, span_a, "main", "text_a")]
        derived = []
        if span_b is not None:
            sources.append(source_ref(doc, span_b, "distractor", "text_b"))
        else:
            sources.append(source_ref(doc, (src["start"], src["end"]), "context", "text_b@context"))
            derived.append(_generated(rec, "text_b", ["text_b@context"], route=route, original=original,
                                      edits=[_plain(e) for e in edits], **pair["where"]))
        return make_instance(task_id=task["id"], parameters=params, input={"text_a": text_a, "text_b": text_b},
                             sources=sources, sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "route": route,
                                     "construction": label})

    # ------------------------------------------------------------------ the positive pair
    @staticmethod
    def _rewrite(rec, src, doc, rng, lo, hi):
        source, para = rec["input"]["text"], ((rec.get("target") or {}).get("text") or "")
        if not para or doc["text"][src["start"]:src["end"]] != source:
            return None
        if lo <= len(words(source)) <= hi and len(words(para)) <= hi * 1.4:
            return {"span_a": (src["start"], src["end"]), "text_b": para, "where": {"window": "whole"}}
        if str(rec["parameters"].get("keep_sentence_count")).lower() != "true":
            return None
        sa, sb = units.sentence_spans(source), units.sentence_spans(para)
        if len(sa) != len(sb) or len(sa) < 2:
            return None
        w = _window(sa, rng, lo, hi, source)
        if w is None:
            return None
        i, j = w
        a, b = source[sa[i][0]:sa[j][1]], para[sb[i][0]:sb[j][1]]
        if _digits(a) != _digits(b) or not 0.6 <= len(words(b)) / max(1, len(words(a))) <= 1.6:
            return None                    # the positions do not pair the same content
        for k in range(i, j + 1):          # every sentence pairs best with the one at its position
            own = stem_overlap(source[slice(*sa[k])], para[slice(*sb[k])])
            others = [stem_overlap(source[slice(*sa[k])], para[slice(*sb[m])]) for m in (k - 1, k + 1)
                      if 0 <= m < len(sb)]
            if own < 0.25 or any(o >= own for o in others):
                return None
        return {"span_a": (src["start"] + sa[i][0], src["start"] + sa[j][1]), "text_b": b,
                "where": {"window": [i, j]}}

    @staticmethod
    def _claims(rec, src, doc, rng, lo, hi):
        ann = _annotation(rec)
        if ann is None:
            return None
        text = rec["input"]["text"]
        per_sentence: dict[tuple[int, int], int] = {}
        for c in ann["claims"]:
            if c["explicit"]:
                per_sentence[(c["start"], c["end"])] = per_sentence.get((c["start"], c["end"]), 0) + 1
        cands = []
        for k, c in enumerate(ann["claims"]):
            sp = (c["start"], c["end"])
            if not c["explicit"] or per_sentence[sp] != 1 or (c.get("ev_start", sp[0]), c.get("ev_end", sp[1])) != sp:
                continue
            sent = text[sp[0]:sp[1]]
            if " ".join(sent.split()) == " ".join(c["claim"].split()) or not lo <= len(words(sent)) <= hi:
                continue
            cands.append(k)
        if not cands:
            return None
        k = rng.choice(cands)
        c = ann["claims"][k]
        return {"span_a": (src["start"] + c["start"], src["start"] + c["end"]), "text_b": c["claim"],
                "where": {"claim": k}, "claim": k, "ann": ann}

    # ------------------------------------------------------------------ the negatives
    @staticmethod
    def _negatives(pair, text_a, doc, rng, lo, hi) -> list[tuple]:
        out: list[tuple] = []
        para = pair["text_b"]
        if "claim" in pair:
            for e in pair["ann"]["contradictions"]:
                if e["claim"] == pair["claim"] and e["change"] in PERTURBATIONS and e["text"] != para:
                    out.append((e["change"], e["text"]))
        else:
            for e in number_edits(para, rng, text_a) + negation_edits(para) + modality_edits(para, rng):
                out.append((EDIT_KIND[e["kind"]], e))
        # a neighbouring passage of the same document: the sentences after (or before) text_a
        a, b = pair["span_a"]
        sents = units.sentence_spans(doc["text"])
        after = [s for s in sents if s[0] >= b]
        before = [s for s in sents if s[1] <= a][::-1]
        for side in (after, before):
            for n in (1, 2, 3):
                if len(side) < n:
                    break
                run = side[:n] if side is after else side[:n][::-1]
                span = (run[0][0], run[-1][1])
                t = doc["text"][span[0]:span[1]]
                if "\n\n" in doc["text"][min(a, span[0]):max(b, span[1])]:
                    break                   # another paragraph: not the same topic by construction
                if lo <= len(words(t)) <= hi and overlap(text_a, t) > 0 and overlap(t, text_a) < 0.5 \
                        and standalone(t):
                    out.append(("topic_neighbour", span))
                    break
        return out


class ParaphraseLabel(LocalGenerator):
    """The label of the pair by construction, and the reason from the construction: the changed
    property and text_b's changed wording. Recomputed from the recorded original and edit (route
    rewrite: the upstream paraphrase must contain the original; route claims: the original and the
    edit must be the upstream annotation's)."""
    name = "paraphrase_label"
    version = VERSION
    method = "hybrid"
    SUPPORTED = {"mode": ("binary",)}

    def generation_for(self, inst):
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "model": g.get("model"), "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def target(self, inst):
        p = inst["parameters"]["perturbation"]
        label = YES if p == "none" else NO
        if label != inst["strata"].get("construction"):
            raise Reject("the perturbation and the construction disagree")
        d = next((d for d in inst.get("derived") or [] if d["field"] == "text_b"), None)
        text_b = inst["input"]["text_b"]
        if p == "topic_neighbour":
            if d is not None:
                raise Reject("a neighbouring passage is extracted, not generated")
            reason = REASON[p]
        else:
            if d is None:
                raise Reject("no recorded derivation of text_b")
            self._check_upstream(inst, d)
            if d["route"] == "rewrite":
                changed, spans = apply(d["original"], d["edits"])
                if changed != text_b:
                    raise Reject("the recorded edit does not give text_b")
                if p != "none" and (len(d["edits"]) != 1 or EDIT_KIND.get(d["edits"][0]["kind"]) != p):
                    raise Reject("the recorded edit is not the perturbation")
                b = changed[slice(*spans[0])] if spans and spans[0] else ""
            else:
                if p == "none" and text_b != d["original"]:
                    raise Reject("text_b is not the claim")
                b = changed_wording(d["original"], text_b) if p != "none" else ""
            if p != "none" and not b:
                raise Reject("no changed wording")
            reason = REASON[p].format(b=b)
        return {"labels": [label], "label_set": list(LABEL_SET), "explanation": reason}

    def _check_upstream(self, inst, d):
        up = self.records.get(inst["strata"].get("from_record"))
        if up is None:
            return                          # validated without the run's records: the edit is still checked
        if d["route"] == "rewrite":
            if d["original"] not in ((up.get("target") or {}).get("text") or ""):
                raise Reject("the original is not part of the upstream paraphrase")
            return
        ann = _annotation(up) or {}
        k = d.get("claim")
        claims = ann.get("claims") or []
        if k is None or k >= len(claims) or claims[k]["claim"] != d["original"]:
            raise Reject("the original is not the upstream claim")
        if inst["parameters"]["perturbation"] != "none":
            ok = any(e["claim"] == k and e["text"] == inst["input"]["text_b"]
                     and e["change"] == inst["parameters"]["perturbation"] for e in ann.get("contradictions") or [])
            if not ok:
                raise Reject("text_b is not an upstream contradicting edit of the claim")

    def validate(self, rec, target):
        p = []
        if target["labels"] not in ([YES], [NO]):
            p.append("the label is not in the label set")
        if not target.get("explanation"):
            p.append("no reason")
        if rec["input"]["text_a"] == rec["input"]["text_b"]:
            p.append("the two texts are the same")
        return p


VERIFY_PROMPT = """Compare the meaning of two Czech texts (training data for Czech language models).

Judge both directions separately:
- "a_in_b": does text B convey everything text A says (every fact, number, date, name, negation
  and degree of certainty), so that B could replace A without losing or changing information?
- "b_in_a": does text A convey everything text B says, without B adding anything?
Answer "yes", "no", or "unclear" (the texts are too vague, garbled or context-dependent to decide).
Ignore spelling errors, typos, word order, style and register as long as the meaning is the same.

TEXT A:
<<<
{text_a}
>>>

TEXT B:
<<<
{text_b}
>>>

JSON: {"a_in_b": "yes|no|unclear", "b_in_a": "yes|no|unclear"}"""
ANSWERS = ("yes", "no", "unclear")


def verdict(a_in_b: str, b_in_a: str) -> str:
    """equivalent (both directions yes), non_equivalent (any no), ambiguous (otherwise)."""
    if a_in_b == b_in_a == "yes":
        return "equivalent"
    if "no" in (a_in_b, b_in_a):
        return "non_equivalent"
    return "ambiguous"


VERDICT_LABEL = {"equivalent": YES, "non_equivalent": NO}


class ParaphraseVerifier(TeacherGenerator):
    """The constructed label (ParaphraseLabel, recomputed from the recorded derivation) kept only
    when one blind teacher call on the displayed pair agrees: both directions judged, equivalent
    or non-equivalent. Disagreement and ambiguous answers skip the record."""
    name = "paraphrase_verifier"
    version = VERSION
    prompt_version = "paraphrase-verify-1"
    max_output_tokens = 100
    SUPPORTED = {"mode": ("binary",)}
    checks = ("the constructed label and reason are recomputed from the recorded derivation (paraphrase_label: "
              "the upstream paraphrase / claim / contradicting edit, the recorded edit gives text_b)",
              "valid JSON with yes / no / unclear for both directions",
              "the blind verdict on the displayed pair (both directions yes: equivalent; any no: non-equivalent) "
              "equals the constructed label, otherwise the record is skipped; ambiguous answers are skipped")
    limitations = ("one teacher's judgement of equivalence, no second annotator",
                   "typos and stylistic flaws of teacher paraphrases remain in positive pairs",
                   "binary mode only; no graded scores, no entity or role swaps")

    def __init__(self, pool=None):
        super().__init__(pool)
        self._label = ParaphraseLabel(pool)

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def generation_for(self, inst):
        self._label.records = self.records
        g = self._label.generation_for(inst)
        return {**self.generation(), "upstream": g["upstream"]}

    def prompt_template(self):
        return VERIFY_PROMPT

    def construction(self, inst):
        self._label.records = self.records
        return self._label.target(inst)

    def request(self, inst):
        prompt = fill(VERIFY_PROMPT, text_a=inst["input"]["text_a"], text_b=inst["input"]["text_b"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got = {k: str(d.get(k, "")).strip().lower() for k in ("a_in_b", "b_in_a")}
        if any(v not in ANSWERS for v in got.values()):
            raise Reject('"a_in_b" and "b_in_a" must each be "yes", "no" or "unclear"')
        return got

    def combine(self, inst, values):
        try:
            t = self.construction(inst)
        except Reject as e:                 # not the teacher's answer: no retry
            raise Skip(f"the construction does not recompute: {e}") from None
        got = values["main"]
        v = verdict(got["a_in_b"], got["b_in_a"])
        if v == "ambiguous":
            raise Skip("the verifier finds the pair ambiguous")
        if VERDICT_LABEL[v] != t["labels"][0]:
            raise Skip(f"the verifier's blind verdict ({v}) differs from the construction ({t['labels'][0]})")
        return {**t, "verifier": {**got, "verdict": v}}

    def validate(self, rec, target):
        p = []
        try:
            t = self.construction(rec)
        except Reject as e:
            return [f"the construction does not recompute: {e}"]
        if target.get("labels") != t["labels"] or target.get("explanation") != t["explanation"] or \
                target.get("label_set") != t["label_set"]:
            p.append("the target is not the recomputed construction")
        ver = target.get("verifier") or {}
        if any(ver.get(k) not in ANSWERS for k in ("a_in_b", "b_in_a")) or \
                ver.get("verdict") != verdict(ver.get("a_in_b"), ver.get("b_in_a")):
            p.append("no consistent verifier answer")
        elif VERDICT_LABEL.get(ver["verdict"]) != t["labels"][0]:
            p.append("the verifier's verdict is not the constructed label")
        if rec["input"]["text_a"] == rec["input"]["text_b"]:
            p.append("the two texts are the same")
        return p


SAMPLERS = [ParaphrasePairs()]
GENERATORS = [ParaphraseVerifier]
TASKS = {"sem.paraphrase_identify": ("paraphrase_pairs", "paraphrase_verifier")}
