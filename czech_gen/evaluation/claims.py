"""Atomic claims and their verification (#36): ext.atomic_claims, sem.claim_verify, sem.nli and
the ext.statements projection.

One teacher annotation per passage (`claims_teacher`) is the reusable intermediate record:

* claims: standalone minimal Czech claims, each with the number of the sentence that states it
  (offsets are the code's), its kind (fact / opinion / assumption), whether it is explicit or
  inferred, and optional subject / relation / object;
* contradictions: minimal edits of some explicit claims that the passage contradicts, with the
  changed property (negation, quantity, name, date, temporal, modality);
* unstated: plausible claims about entities of the passage that it neither states nor
  contradicts, with the sentence about that entity.

ext.atomic_claims renders the claims (filtered by the record's parameters). The derived tasks
take claims from accepted annotation records without asking the teacher for claims again:

* sem.claim_verify: a claim, a contradicting edit or an unstated claim, checked against the
  passage plus retrieved distractor passages from other split components;
* sem.nli: the same hypotheses against a premise of 1-3 sentences around the claim's sentence;
* ext.statements (statement_type fact / opinion, passages with both): the sentences that state
  opinion claims, or only fact claims (a deterministic projection).

The verdict or label of a claim_verify / NLI instance is known by construction. Semantic edits
are not mechanically verifiable, so a blind teacher verification (`claim_verifier`, the same
teacher, which never sees the construction label) must reach the same verdict; when it does not,
the record is skipped (never retried towards the expected answer). Evidence quotes are the
verifier's, anchored by code.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from czech_bench.silver import terms
from czech_bench.text import words

from .. import units
from ..anchor import IdMap, find
from ..answers import parse_json
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject, Sampler, Skip, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, _prepare_index, fill

KINDS = {"fact": "fakt", "opinion": "názor", "assumption": "předpoklad"}
CHANGES = ("negation", "quantity", "name", "date", "temporal", "modality")
MAX_CLAIMS = 12
MAX_CLAIM_WORDS = 45
MAX_EDIT_WORDS = 6
FOREIGN_SCRIPT = re.compile(r"[\u0370-\u03ff\u0400-\u052f\u0590-\u06ff\u3040-\u30ff\u4e00-\u9fff]")   # Greek, Cyrillic, ...

CLAIMS_PROMPT = """Decompose the Czech passage below into atomic claims (training data for Czech language models).

The passage is split into numbered sentences.

CLAIMS
- Write each claim as one standalone Czech sentence that is understandable without the passage:
  replace pronouns and vague references ("to", "tam", "on") with what they refer to, and keep the
  time, place, quantity and other qualifiers the claim needs.
- One piece of information per claim: split coordinated facts into separate claims.
- Keep negation, modality (může, musí, pravděpodobně, plánuje), conditions, uncertainty and
  attribution ("Podle ministerstva …", "Novák uvedl, že …") exactly as the passage presents them.
  Never turn a reported, conditional, planned or uncertain statement into a plain fact.
- Add nothing the passage does not say; do not use outside knowledge. Write in contemporary
  Czech even when the passage is historical, but keep its names and facts.
- "type": "fact" (presented as a checkable fact), "opinion" (an evaluation or opinion, of the
  author or of a named source), or "assumption" (a prediction, plan, hypothesis or assumption).
- "explicit": true if a sentence states the claim; false if it only follows necessarily from
  the passage. Inferred claims are optional: at most 2, only when clearly implied.
- "sentence": the number of the sentence that states the claim (for an inferred claim, the
  main sentence it follows from).
- "subject", "relation", "object": short Czech phrases when the claim is a simple relation
  between two things (e.g. "Karel Čapek" / "napsal" / "R.U.R."), otherwise null.
- Cover all informative content of the passage, at most {max_claims} claims. Skip headings,
  boilerplate and fragments without a claim.

CONTRADICTIONS (for checking claim verification)
- For up to 3 explicit claims, write a minimally edited version that the passage clearly
  CONTRADICTS (not merely does not mention). Change exactly one property and say which:
  "negation" (negate the claim), "quantity" (another number or amount), "name" (another person,
  place or organization than the passage gives for this fact), "date" (another date or year),
  "temporal" (another order of events, before/after), "modality" (certain vs. only possible or
  planned). Keep the rest of the claim word for word.

UNSTATED (for checking claim verification)
- 1 to 3 plausible claims about people, places or things of the passage that the passage
  neither states nor contradicts (a detail it does not mention), each with the number of the
  sentence about that entity.

SENTENCES:
{numbered}

JSON: {"claims": [{"claim": "...", "type": "fact|opinion|assumption", "explicit": true, "sentence": 1, "subject": null, "relation": null, "object": null}], "contradictions": [{"claim": 1, "text": "...", "change": "negation|quantity|name|date|temporal|modality"}], "unstated": [{"text": "...", "sentence": 1}]}
"claim" in "contradictions" is the position of the edited claim in your "claims" list (1 = first)."""


def _norm(s: str) -> str:
    return " ".join(str(s).split())


def edit_size(a: str, b: str) -> int:
    """Words changed between two claims (replaced, inserted or deleted, on word tokens)."""
    wa, wb = a.split(), b.split()
    n = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if tag != "equal":
            n += max(i2 - i1, j2 - j1)
    return n


def _digits(s: str) -> set[str]:
    return set(re.findall(r"\d+", s))


# ----------------------------------------------------------------------------- the annotation

class ClaimsTeacher(TeacherGenerator):
    """ext.atomic_claims: the claim annotation of a passage (see the module docstring). The
    prompt does not depend on the parameters, so one annotation serves every configuration and
    the derived tasks."""
    name = "claims_teacher"
    version = "2"
    prompt_version = "claims-1"
    max_output_tokens = 3000
    checks = ("valid JSON; 1-12 distinct claims, each with a kind, explicitness and a valid sentence number",
              "no claim contains a word in another script (Cyrillic, Greek, ...: a known Gemma slip)",
              f"claims at most {MAX_CLAIM_WORDS} words (atomic)",
              "contradicting edits: of an explicit claim, a known change type, a different text that differs "
              f"in at most {MAX_EDIT_WORDS} words; quantity/date edits change a number to one the claim's "
              "sentence does not contain (else the edit is dropped, with a note)",
              "unstated claims: a valid sentence number, not one of the claims (else dropped)")
    limitations = ("the decomposition is the teacher's: one of many valid ones, not exhaustive gold",
                   "kinds (fact/opinion/assumption) and explicitness are the teacher's judgement",
                   "contradictions and unstated claims are verified only where a derived task uses them "
                   "(claim_verifier)")

    def prompt_template(self):
        return CLAIMS_PROMPT

    def _sentences(self, inst):
        return units.sentence_spans(inst["input"]["text"])

    def request(self, inst):
        text = inst["input"]["text"]
        numbered = "\n".join(f"[{i}] {text[a:b]}" for i, (a, b) in enumerate(self._sentences(inst), 1))
        prompt = fill(CLAIMS_PROMPT, max_claims=MAX_CLAIMS, numbered=numbered)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        text = inst["input"]["text"]
        sents = self._sentences(inst)
        raw = d.get("claims")
        if not isinstance(raw, list) or not raw or not all(isinstance(c, dict) for c in raw):
            raise Reject('"claims" must be a non-empty list of objects')
        problems, claims = [], []
        for c in raw:
            claim = _norm(c.get("claim") or "")
            k = c.get("sentence")
            if not claim:
                problems.append("a claim is empty")
                continue
            if c.get("type") not in KINDS:
                problems.append(f'{claim!r}: "type" must be fact, opinion or assumption')
            if not isinstance(c.get("explicit"), bool):
                problems.append(f'{claim!r}: "explicit" must be true or false')
            if not isinstance(k, int) or not 1 <= k <= len(sents):
                problems.append(f'{claim!r}: "sentence" must be a sentence number 1-{len(sents)}')
                continue
            if FOREIGN_SCRIPT.search(claim):
                problems.append(f"{claim[:60]!r} contains a word in another script: write it in Czech")
            if len(claim.split()) > MAX_CLAIM_WORDS:
                problems.append(f"{claim[:60]!r}… is not atomic ({len(claim.split())} words): split it")
            triple = {x: (_norm(c[x]) if isinstance(c.get(x), str) and c[x].strip() else None)
                      for x in ("subject", "relation", "object")}
            if any(triple.values()) and not all(triple.values()):
                triple = dict.fromkeys(triple)          # a partial triple is no triple
            a, b = sents[k - 1]
            claims.append({"claim": claim, "type": c.get("type"), "explicit": c.get("explicit"),
                           "sentence": k, "start": a, "end": b, **triple})
        if len(claims) > MAX_CLAIMS:
            problems.append(f"{len(claims)} claims, at most {MAX_CLAIMS}")
        if len({c["claim"].casefold() for c in claims}) != len(claims):
            problems.append("a claim is listed twice")
        if problems:
            raise Reject("; ".join(problems[:8]))
        contra = []
        for e in d.get("contradictions") or []:
            if not isinstance(e, dict):
                continue
            i, new, change = e.get("claim"), _norm(e.get("text") or ""), e.get("change")
            if not isinstance(i, int) or not 1 <= i <= len(claims) or change not in CHANGES or not new:
                self.note("dropped a malformed contradiction")
                continue
            orig = claims[i - 1]
            if not orig["explicit"] or new.casefold() == orig["claim"].casefold():
                self.note("dropped a contradiction of an inferred claim or without a change")
                continue
            n = edit_size(orig["claim"], new)
            if n > MAX_EDIT_WORDS:
                self.note(f"dropped a contradiction changing {n} words")
                continue
            if change in ("quantity", "date"):
                new_digits = _digits(new) - _digits(orig["claim"])
                if new_digits & _digits(text[orig["start"]:orig["end"]]) or \
                        (not new_digits and _digits(orig["claim"]) <= _digits(new)):
                    self.note(f"dropped a {change} edit whose numbers the sentence supports")
                    continue
            contra.append({"claim": i - 1, "text": new, "change": change})
        unstated = []
        known = {c["claim"].casefold() for c in claims}
        for e in d.get("unstated") or []:
            if not isinstance(e, dict):
                continue
            t, k = _norm(e.get("text") or ""), e.get("sentence")
            if not t or t.casefold() in known or not isinstance(k, int) or not 1 <= k <= len(sents):
                self.note("dropped a malformed unstated claim")
                continue
            a, b = sents[k - 1]
            unstated.append({"text": t, "sentence": k, "start": a, "end": b})
        return {"claims": claims, "contradictions": contra, "unstated": unstated}

    def combine(self, inst, values):
        return claims_target(values["main"], inst["parameters"], inst["input"]["text"])

    def validate(self, rec, target):
        again = claims_target(target["annotation"], rec["parameters"], rec["input"]["text"])
        return [] if again["records"] == target["records"] else ["records differ from the annotation"]


def claim_fields(params: dict) -> dict:
    f = {"tvrzeni": {"type": "str", "required": True},
         "druh": {"type": "enum", "enum": list(KINDS.values()), "required": True}}
    if str(params.get("include_inferred", False)).lower() == "true":
        f["zpusob"] = {"type": "enum", "enum": ["výslovně", "odvozeně"], "required": True}
    f["doklad"] = {"type": "str", "verbatim": True, "in": "text"}
    if params.get("structure") == "with_triples":
        f.update({x: {"type": "str"} for x in ("subjekt", "vztah", "objekt")})
    return f


def claims_target(ann: dict, params: dict, text: str) -> dict:
    """The records of the annotation under the record's parameters."""
    fields = claim_fields(params)
    out = []
    for c in sorted(ann["claims"], key=lambda c: c["sentence"]):
        if "zpusob" not in fields and not c["explicit"]:
            continue
        if params.get("claim_types") == "facts_only" and c["type"] != "fact":
            continue
        r = {"tvrzeni": c["claim"], "druh": KINDS[c["type"]]}
        if "zpusob" in fields:
            r["zpusob"] = "výslovně" if c["explicit"] else "odvozeně"
        r["doklad"] = text[c["start"]:c["end"]]
        if "subjekt" in fields:
            r.update(subjekt=c["subject"], vztah=c["relation"], objekt=c["object"])
        out.append(r)
    return {"fields": fields, "records": out, "annotation": ann}


# ----------------------------------------------------------------------------- derived instances

def _annotation(rec: dict) -> dict | None:
    if rec["validation"]["status"] != "accepted":
        return None
    return (rec.get("target") or {}).get("annotation")


def _generated(rec: dict, field: str, contexts: list[str], **extra) -> dict:
    g = rec["generation"]
    return {"field": field, "kind": "generated", "generator": g["generator"],
            "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
            "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
            "record_id": rec["record_id"], "from": contexts, **extra}


def pick_hypothesis(ann: dict, kind: str, rng, explicit_only: bool = False) -> dict | None:
    """A claim of the construction kind: supported (a claim), refuted (a contradicting edit) or
    not_enough_info (an unstated claim); with its sentence and the edit's change type."""
    if kind == "supported":
        cs = [c for c in ann["claims"] if c["explicit"] or not explicit_only]
        if not cs:
            return None
        c = cs[rng.randrange(len(cs))]
        return {"text": c["claim"], "start": c["start"], "end": c["end"], "change": "none",
                "explicit": c["explicit"]}
    if kind == "refuted":
        if not ann["contradictions"]:
            return None
        e = ann["contradictions"][rng.randrange(len(ann["contradictions"]))]
        c = ann["claims"][e["claim"]]
        return {"text": e["text"], "start": c["start"], "end": c["end"], "change": e["change"], "original": c["claim"]}
    if not ann["unstated"]:
        return None
    u = ann["unstated"][rng.randrange(len(ann["unstated"]))]
    return {"text": u["text"], "start": u["start"], "end": u["end"], "change": "unstated_fact"}


class ClaimsToVerify(Sampler):
    """sem.claim_verify from an accepted ext.atomic_claims record: the claim of the configured
    kind (claim_kind), the annotated passage and n_passages - 1 retrieved distractor passages
    (BM25 on the claim) of other split components, in a seeded order."""
    name = "claims_to_verify"
    version = "1"

    def __init__(self):
        self._index = {}

    def prepare(self, ctx, task, spec):
        self._key = _prepare_index(self._index, ctx, task, spec)

    def make_derived(self, ctx, task, spec, rec, stratum):
        ann = _annotation(rec)
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if ann is None or src is None:
            return None
        doc = ctx.pool.get(src["doc_id"])
        span = (src["start"], src["end"])
        lo, hi = spec["length_words"]
        if not lo <= len(words(doc["text"][span[0]:span[1]])) <= hi:
            return None
        params = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "claim", rec["record_id"])
        hyp = pick_hypothesis(ann, params["claim_kind"], rng)
        if hyp is None:
            return None
        passages, index = self._index[self._key]
        n = int(params.get("n_passages", 2))
        ok = lambda i: passages[i]["doc"]["component"] != doc["component"]      # noqa: E731
        others = [passages[i] for i in index.top(terms(hyp["text"]), n - 1 + 3, ok)]
        seen, picked = {doc["id"]}, []
        for p in others:
            if p["doc"]["id"] not in seen and len(picked) < n - 1:
                picked.append(p)
                seen.add(p["doc"]["id"])
        if len(picked) != n - 1:
            return None
        cands = [{"doc": doc, "span": span, "role": "main"}] + [{**p, "role": "distractor"} for p in picked]
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        rng.shuffle(order)
        inp = {"claim": hyp["text"], "passages": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])]
                                                  for i in order}}
        sources = [source_ref(cands[i]["doc"], cands[i]["span"], cands[i]["role"], f"passages.{ids[i]}")
                   for i in order]
        main = f"passages.{ids[0]}"
        derived = [_generated(rec, "claim", [main], construction=params["claim_kind"], change=hyp["change"],
                              evidence={"source_id": ids[0], "start": hyp["start"] - span[0],
                                        "end": hyp["end"] - span[0]},
                              **({"original": hyp["original"]} if "original" in hyp else {}))]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


NLI_OF = {"supported": "vyplývá", "refuted": "je v rozporu", "not_enough_info": "nelze určit"}
CHANGE_TO_NLI = {"none": "none", "negation": "negation", "quantity": "quantity", "name": "name", "date": "date",
                 "temporal": "temporal", "modality": "modality", "unstated_fact": "unstated_fact"}


class ClaimsToNli(Sampler):
    """sem.nli from an accepted ext.atomic_claims record: a premise of 1-3 sentences of the
    annotated passage around the sentence of the hypothesis (an explicit claim, a contradicting
    edit or an unstated claim; `labels`: weights of entailment / contradiction / neutral)."""
    name = "claims_to_nli"
    version = "1"
    KIND = {"entailment": "supported", "contradiction": "refuted", "neutral": "not_enough_info"}

    def make_derived(self, ctx, task, spec, rec, stratum):
        ann = _annotation(rec)
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if ann is None or src is None:
            return None
        doc = ctx.pool.get(src["doc_id"])
        rng = ctx.rng(task["id"], "hyp", rec["record_id"])
        w = spec.get("labels") or {"entailment": 1, "contradiction": 1, "neutral": 1}
        label = rng.choices(list(w), list(w.values()))[0]
        hyp = pick_hypothesis(ann, self.KIND[label], rng, explicit_only=True)
        if hyp is None:
            return None
        text = rec["input"]["text"]
        sents = units.sentence_spans(text)
        k = next((i for i, (a, b) in enumerate(sents) if (a, b) == (hyp["start"], hyp["end"])), None)
        if k is None:
            return None
        lo, hi = spec["length_words"]
        for _ in range(4):                                   # 1-3 sentences containing it
            before, after = rng.randint(0, 1), rng.randint(0, 1)
            a, b = sents[max(0, k - before)][0], sents[min(len(sents) - 1, k + after)][1]
            if lo <= len(words(text[a:b])) <= hi:
                break
        else:
            return None
        span = (src["start"] + a, src["start"] + b)
        perturbation = CHANGE_TO_NLI[hyp["change"]]
        params = ctx.parameters(task, spec, doc, perturbation=perturbation)
        inp = {"premise": doc["text"][span[0]:span[1]], "hypothesis": hyp["text"]}
        derived = [_generated(rec, "hypothesis", ["premise"], construction=label, change=hyp["change"],
                              **({"original": hyp["original"]} if "original" in hyp else {}))]
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, span, "main", "premise")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


class StatementsFromClaims(Sampler):
    """ext.statements (statement_type fact or opinion, sentence granularity) on the annotated
    passage of an accepted ext.atomic_claims record whose sentences are mixed: at least one
    factual and one opinion sentence (the catalogue's requirement for these types)."""
    name = "statements_from_claims"
    version = "2"

    def make_derived(self, ctx, task, spec, rec, stratum):
        ann = _annotation(rec)
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if ann is None or src is None or not all(statement_sentences(ann, k) for k in STATEMENT_KIND):
            return None
        doc = ctx.pool.get(src["doc_id"])
        params = ctx.parameters(task, spec, doc, granularity="sentence")
        if params.get("statement_type") not in STATEMENT_KIND:
            return None
        return make_instance(task_id=task["id"], parameters=params, input={"text": rec["input"]["text"]},
                             sources=[dict(s) for s in rec["sources"]], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]})


STATEMENT_KIND = {"fact": "fakt", "opinion": "názor"}


def statement_sentences(ann: dict, kind: str) -> list[tuple[int, int]]:
    """The sentences of a kind: opinion = a sentence stating an explicit opinion claim; fact = a
    sentence stating explicit fact claims only (a sentence that also carries an opinion or an
    assumption is not a statement of fact)."""
    by: dict[tuple[int, int], set] = {}
    for c in ann["claims"]:
        if c["explicit"]:
            by.setdefault((c["start"], c["end"]), set()).add(c["type"])
    if kind == "opinion":
        return sorted(sp for sp, ks in by.items() if "opinion" in ks)
    return sorted(sp for sp, ks in by.items() if ks == {"fact"})


class StatementsProjection(LocalGenerator):
    """The sentences of the passage of the requested kind (statement_sentences), from the claim
    annotation: a deterministic projection, no teacher call (the labels are the teacher's: silver,
    named in `upstream`)."""
    name = "statements_projection"
    version = "2"
    method = "teacher"            # the labels are the teacher's: the record is a teacher record
    SUPPORTED = {"statement_type": ("fact", "opinion"), "granularity": ("sentence",)}

    def generation_for(self, inst):
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "model": g.get("model"), "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def target(self, inst):
        up = self.records.get(inst["strata"].get("from_record"))
        if up is None or _annotation(up) is None:
            raise Skip("the claim annotation it is projected from is not accepted")
        if up["input"]["text"] != inst["input"]["text"]:
            raise Reject("the annotation is of another text")
        kind = inst["parameters"]["statement_type"]
        label, text = STATEMENT_KIND[kind], inst["input"]["text"]
        spans = statement_sentences(up["target"]["annotation"], kind)
        return {"spans": [{"start": a, "end": b, "text": text[a:b], "label": label} for a, b in spans],
                "label_set": [label]}


# ----------------------------------------------------------------------------- blind verification

VERIFY_PROMPT = """Decide whether the claim is supported by the Czech passages, refuted by them, or
whether they do not give enough information. Judge ONLY from the passages, never from outside
knowledge.

- "supported": a passage states the claim (possibly in other words), including all its details.
- "refuted": a passage states something incompatible with the claim (another number, date, name,
  order of events, the negation, or certainty where the passage only reports a possibility or plan).
- "not_enough_info": no passage states the claim or anything incompatible with it, even if they
  are about the same subject.

For "supported" and "refuted" quote the shortest decisive part(s) of the passages exactly, with
the passage number. For "not_enough_info" give no quotes.

CLAIM: {claim}

PASSAGES:
{passages}

JSON: {"verdict": "supported|refuted|not_enough_info", "evidence": [{"passage": 1, "quote": "..."}]}"""

NLI_PROMPT = """Decide the relation between the Czech premise and the hypothesis. Judge ONLY from the
premise, never from outside knowledge.

- "entailment": the premise states the hypothesis or it follows necessarily from the premise.
- "contradiction": the premise states something incompatible with the hypothesis.
- "neutral": neither; the premise does not say whether the hypothesis is true.

PREMISE:
<<<
{premise}
>>>

HYPOTHESIS: {hypothesis}

JSON: {"label": "entailment|contradiction|neutral"}"""

VERDICTS = {"supported": "podporováno", "refuted": "vyvráceno", "not_enough_info": "nedostatek informací"}
NLI_LABELS = {"entailment": "vyplývá", "contradiction": "je v rozporu", "neutral": "nelze určit"}


def _construction(inst: dict, field: str) -> str:
    return next(d for d in inst["derived"] if d["field"] == field)["construction"]


class ClaimVerifier(TeacherGenerator):
    """sem.claim_verify: the teacher verifies the claim blind (it never sees the construction).
    The verdict is the construction's; the record is kept only when the teacher reaches it
    (otherwise skipped, not retried). Evidence: the teacher's quotes, anchored in their passage."""
    name = "claim_verifier"
    version = "1"
    prompt_version = "verify-1"
    max_output_tokens = 600
    checks = ("valid JSON with a known verdict",
              "supported/refuted: at least one quote, each found verbatim in the passage it names",
              "the verdict equals the construction (a teacher claim, its contradicting edit, an unstated claim); "
              "otherwise the record is skipped")
    limitations = ("the agreement filter removes items the teacher judges otherwise, including the hardest valid ones",
                   "distractor passages are BM25 neighbours: one may also bear on the claim; the teacher's "
                   "verdict and evidence then cover it")

    def prompt_template(self):
        return VERIFY_PROMPT

    def _ids(self, inst):
        return IdMap(list(inst["input"]["passages"]))

    def request(self, inst):
        ids = self._ids(inst)
        ps = "\n\n".join(f"[{ids.shown(k)}]\n{v}" for k, v in inst["input"]["passages"].items())
        prompt = fill(VERIFY_PROMPT, claim=inst["input"]["claim"], passages=ps)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        v = d.get("verdict")
        if v not in VERDICTS:
            raise Reject('"verdict" must be supported, refuted or not_enough_info')
        ev = []
        if v != "not_enough_info":
            ids = self._ids(inst)
            quotes = d.get("evidence")
            if not isinstance(quotes, list) or not quotes:
                raise Reject(f"a {v} verdict needs at least one quote")
            for q in quotes:
                if not isinstance(q, dict) or not isinstance(q.get("quote"), str):
                    raise Reject('each evidence item needs "passage" and "quote"')
                [cid] = ids.canonical([q.get("passage")], allow_empty=False)
                src = inst["input"]["passages"][cid]
                quote = q["quote"].strip().strip('„“"').strip()
                occ = find(src, quote)
                if not occ:
                    raise Reject(f"quote {quote[:60]!r} is not verbatim in passage {q.get('passage')}")
                a, b = occ[0]
                ev.append({"start": a, "end": b, "text": src[a:b], "source_id": cid})
        return {"verdict": v, "evidence": ev}

    def combine(self, inst, values):
        v = values["main"]
        want = inst["parameters"]["claim_kind"]
        if v["verdict"] != want:
            raise Skip(f"the teacher's blind verdict {v['verdict']} differs from the construction ({want})")
        ev = sorted({(e["source_id"], e["start"], e["end"]): e for e in v["evidence"]}.values(),
                    key=lambda e: (list(inst["input"]["passages"]).index(e["source_id"]), e["start"]))
        return {"verdict": VERDICTS[want], "label_set": list(VERDICTS.values()), "evidence": ev}

    def validate(self, rec, target):
        p = []
        if target["verdict"] != VERDICTS[_construction(rec, "claim")]:
            p.append("the verdict is not the construction's")
        if (target["verdict"] == VERDICTS["not_enough_info"]) != (not target["evidence"]):
            p.append("evidence must be given exactly for supported and refuted")
        return p


class NliVerifier(TeacherGenerator):
    """sem.nli: the label is the construction's (entailed claim / contradicting edit / unstated
    claim), kept only when the teacher's blind label agrees."""
    name = "nli_verifier"
    version = "1"
    prompt_version = "nli-1"
    max_output_tokens = 200
    checks = ("valid JSON with a known label", "the label equals the construction; otherwise the record is skipped")
    limitations = ("hypotheses are teacher-written claims and edits: stylistic artefacts are possible",
                   "the agreement filter removes items the teacher judges otherwise")

    def prompt_template(self):
        return NLI_PROMPT

    def request(self, inst):
        prompt = fill(NLI_PROMPT, premise=inst["input"]["premise"], hypothesis=inst["input"]["hypothesis"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        if d.get("label") not in NLI_LABELS:
            raise Reject('"label" must be entailment, contradiction or neutral')
        return d["label"]

    def combine(self, inst, values):
        want = _construction(inst, "hypothesis")
        if values["main"] != want:
            raise Skip(f"the teacher's blind label {values['main']} differs from the construction ({want})")
        return {"labels": [NLI_LABELS[want]], "label_set": list(NLI_LABELS.values())}

    def validate(self, rec, target):
        return [] if target["labels"] == [NLI_LABELS[_construction(rec, "hypothesis")]] else \
            ["the label is not the construction's"]


SAMPLERS = [ClaimsToVerify(), ClaimsToNli(), StatementsFromClaims()]
GENERATORS = [ClaimsTeacher, ClaimVerifier, NliVerifier, rechecked(StatementsProjection)]
TASKS = {"ext.atomic_claims": ("generic_text", "claims_teacher"),
         "sem.claim_verify": ("claims_to_verify", "claim_verifier"),
         "sem.nli": ("claims_to_nli", "nli_verifier"),
         "ext.statements": ("statements_from_claims", "statements_projection")}
