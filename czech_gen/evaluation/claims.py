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

The construction (a claim, a contradicting edit, an unstated claim) is a sampling intention, not
the truth: a premise cut to 1-3 sentences, a BM25 distractor or a modality edit can change what
the context supports. So a blind teacher verification (`claim_verifier` / `nli_verifier`, the same
teacher, which never sees the construction) labels the item for the context actually shown. The
spec's `label_from` chooses the target: `verifier` (default) takes the blind verdict as the
silver label, whatever the construction; `agreement` keeps only items whose blind verdict equals
the construction, an optional high-confidence subset. Both are recorded in the target (`construction`,
`verifier`); disagreement is a diagnostic. Never retried towards the construction. Evidence
quotes are the verifier's, anchored by code.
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
from ..teacher_ext.common import foreign_letters  # the shared script check (#39)
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, _prepare_index, fill

KINDS = {"fact": "fakt", "opinion": "názor", "assumption": "předpoklad"}
CHANGES = ("negation", "quantity", "name", "date", "temporal", "modality")
MAX_CLAIMS = 12                # the cap of a short passage; longer passages: max_claims() (#66, #142 pilot)
WORDS_PER_CLAIM = 10           # informative Czech prose has about one atomic claim per 8-12 words
MAX_CLAIMS_CAP = 24
LONG_CLAIM_WORDS = 45          # a diagnostic note only: length is no test of atomicity
MAX_EDIT_WORDS = 6             # selects small edits; it is no proof that an edit contradicts
LABEL_FROM = ("agreement", "verifier")
DEFAULT_LABEL_FROM = "verifier"     # the blind verdict for the shown context (#42 review decision)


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
- "also": the numbers of other sentences the claim needs as evidence, e.g. the sentence that
  names the person a pronoun refers to, or the other premises of an inferred claim; usually [].
- "subject", "relation", "object": short Czech phrases when the claim is a simple relation
  between two things (e.g. "Karel Čapek" / "napsal" / "R.U.R."), otherwise null.
- Cover all informative content of the passage: every sentence with information gets at least one
  claim. Use at most {max_claims} claims; if that is not enough to split everything, keep closely
  related details of one thing together in one claim rather than leave a sentence out. Skip
  headings, boilerplate and fragments without a claim.

CONTRADICTIONS (for checking claim verification)
- For up to 3 explicit claims, write a minimally edited version that the passage clearly
  CONTRADICTS (not merely does not mention). Change exactly one property and say which:
  "negation" (negate the claim), "quantity" (another number or amount), "name" (another person,
  place or organization than the passage gives for this fact), "date" (another date or year),
  "temporal" (another order of events, before/after), "modality" (certain vs. only possible or
  planned: only a certain claim where the passage presents the opposite as certain, e.g. "will
  not" for "will"; never a mere strengthening such as "will" for "may"). Keep the rest of the
  claim word for word.

UNSTATED (for checking claim verification)
- 1 to 3 plausible claims about people, places or things of the passage that the passage
  neither states nor contradicts (a detail it does not mention), each with the number of the
  sentence about that entity.

SENTENCES:
{numbered}

JSON: {"claims": [{"claim": "...", "type": "fact|opinion|assumption", "explicit": true, "sentence": 1, "also": [], "subject": null, "relation": null, "object": null}], "contradictions": [{"claim": 1, "text": "...", "change": "negation|quantity|name|date|temporal|modality"}], "unstated": [{"text": "...", "sentence": 1}]}
"claim" in "contradictions" is the position of the edited claim in your "claims" list (1 = first)."""


def max_claims(text: str) -> int:
    """The claim cap of a passage: 12, or one claim per 10 words of a longer passage (at most 24).
    A fixed 12 conflicted with "cover all informative content" on 120-180-word passages: the
    #142 pilot's first attempts listed 13-16 claims, and the retry then dropped content."""
    return max(MAX_CLAIMS, min(MAX_CLAIMS_CAP, -(-len(text.split()) // WORDS_PER_CLAIM)))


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
    version = "4"                   # 4: the claim cap scales with the passage length (max_claims, #66)
    prompt_version = "claims-3"     # 3: the scaled cap; coverage before splitting fine details
    max_output_tokens = 3000
    checks = ("valid JSON; 1-max_claims distinct claims (12, or one per 10 words of the passage, at most 24), each with a kind, explicitness and valid sentence numbers",
              "no claim introduces letters of a script the passage does not have (Cyrillic, Greek, ...: a "
              "known Gemma slip)",
              f"claims over {LONG_CLAIM_WORDS} words get a diagnostic note (not rejected)",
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
        prompt = fill(CLAIMS_PROMPT, max_claims=max_claims(text), numbered=numbered)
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
            if foreign_letters(claim, text):
                problems.append(f"{claim[:60]!r} contains letters of another script: write it in Czech")
            if len(claim.split()) > LONG_CLAIM_WORDS:
                self.note(f"a claim of {len(claim.split())} words")
            also = c.get("also") if isinstance(c.get("also"), list) else []
            also = sorted({x for x in also if isinstance(x, int) and 1 <= x <= len(sents) and x != k})
            triple = {x: (_norm(c[x]) if isinstance(c.get(x), str) and c[x].strip() else None)
                      for x in ("subject", "relation", "object")}
            if any(triple.values()) and not all(triple.values()):
                triple = dict.fromkeys(triple)          # a partial triple is no triple
            a, b = sents[k - 1]
            ev = [k] + also
            claims.append({"claim": claim, "type": c.get("type"), "explicit": c.get("explicit"),
                           "sentence": k, "start": a, "end": b, "also": also,
                           "ev_start": sents[min(ev) - 1][0], "ev_end": sents[max(ev) - 1][1], **triple})
        cap = max_claims(text)
        if len(claims) > cap:
            problems.append(f"{len(claims)} claims, at most {cap}: merge the least informative details, but keep "
                            "every sentence of the passage covered")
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
        r["doklad"] = text[c.get("ev_start", c["start"]):c.get("ev_end", c["end"])]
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


def _ev(c: dict) -> dict:
    """The evidence span of a claim: its sentence and the sentences it also needs."""
    return {"ev_start": c.get("ev_start", c["start"]), "ev_end": c.get("ev_end", c["end"])}


def pick_hypothesis(ann: dict, kind: str, rng, explicit_only: bool = False,
                    exclude_changes: tuple = ()) -> dict | None:
    """A claim of the construction kind: supported (a claim), refuted (a contradicting edit) or
    not_enough_info (an unstated claim); with its sentence, its evidence span and the edit's
    change type. `exclude_changes`: edit types not used for refuted (modality edits, when only
    agreeing items are kept: strengthening "may" to "will" is not a contradiction)."""
    if kind == "supported":
        cs = [c for c in ann["claims"] if c["explicit"] or not explicit_only]
        if not cs:
            return None
        c = cs[rng.randrange(len(cs))]
        return {"text": c["claim"], "start": c["start"], "end": c["end"], "change": "none",
                "explicit": c["explicit"], **_ev(c)}
    if kind == "refuted":
        es = [e for e in ann["contradictions"] if e["change"] not in exclude_changes]
        if not es:
            return None
        e = es[rng.randrange(len(es))]
        c = ann["claims"][e["claim"]]
        return {"text": e["text"], "start": c["start"], "end": c["end"], "change": e["change"], "original": c["claim"],
                **_ev(c)}
    if not ann["unstated"]:
        return None
    u = ann["unstated"][rng.randrange(len(ann["unstated"]))]
    return {"text": u["text"], "start": u["start"], "end": u["end"], "change": "unstated_fact",
            "ev_start": u["start"], "ev_end": u["end"]}


class ClaimsToVerify(Sampler):
    """sem.claim_verify from an accepted ext.atomic_claims record: the claim of the configured
    kind (claim_kind), the annotated passage and n_passages - 1 retrieved distractor passages
    (BM25 on the claim) of other split components, in a seeded order."""
    name = "claims_to_verify"
    version = "2"          # 2: construction evidence offsets relative to the passage (were shifted)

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
        hyp = pick_hypothesis(ann, params["claim_kind"], rng, exclude_changes=_excluded(spec))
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
                              label_from=spec.get("label_from", DEFAULT_LABEL_FROM),
                              evidence={"source_id": ids[0], "start": hyp["ev_start"],     # offsets in the
                                        "end": hyp["ev_end"]},                          # passage (ids[0])
                              **({"original": hyp["original"]} if "original" in hyp else {}))]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


def _excluded(spec: dict) -> tuple:
    """Edit types not used as contradictions: modality edits when only agreeing items are kept."""
    return ("modality",) if spec.get("label_from", DEFAULT_LABEL_FROM) == "agreement" else ()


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
        hyp = pick_hypothesis(ann, self.KIND[label], rng, explicit_only=True, exclude_changes=_excluded(spec))
        if hyp is None:
            return None
        text = rec["input"]["text"]
        sents = units.sentence_spans(text)
        first = next((i for i, (a, b) in enumerate(sents) if a == hyp["ev_start"]), None)
        last = next((i for i, (a, b) in enumerate(sents) if b == hyp["ev_end"]), None)
        if first is None or last is None or last - first > 2:
            return None
        lo, hi = spec["length_words"]
        for _ in range(4):                       # 1-3 sentences containing all its evidence sentences
            before, after = rng.randint(0, 1), rng.randint(0, 1)
            i, j = max(0, first - before), min(len(sents) - 1, last + after)
            if j - i > 2:
                continue
            a, b = sents[i][0], sents[j][1]
            if lo <= len(words(text[a:b])) <= hi:
                break
        else:
            return None
        span = (src["start"] + a, src["start"] + b)
        perturbation = CHANGE_TO_NLI[hyp["change"]]
        params = ctx.parameters(task, spec, doc, perturbation=perturbation)
        inp = {"premise": doc["text"][span[0]:span[1]], "hypothesis": hyp["text"]}
        # the hypothesis was written from the whole annotated passage (references resolved
        # there): that passage is its generation context, recorded but not shown
        derived = [_generated(rec, "hypothesis", ["premise", "hypothesis_context"], construction=label,
                              label_from=spec.get("label_from", DEFAULT_LABEL_FROM),
                              change=hyp["change"], **({"original": hyp["original"]} if "original" in hyp else {}))]
        sources = [source_ref(doc, span, "main", "premise"),
                   source_ref(doc, (src["start"], src["end"]), "context", "hypothesis_context")]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed,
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
  order of events, the negation).
- "not_enough_info": no passage states the claim or anything incompatible with it, even if they
  are about the same subject. Also when the claim is more certain than the passage: a passage
  that says something may or is planned to happen does not say that it will.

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
- "neutral": neither; the premise does not say whether the hypothesis is true. Also when the
  hypothesis is more certain than the premise ("will" where the premise says "may" or "plans").

PREMISE:
<<<
{premise}
>>>

HYPOTHESIS: {hypothesis}

JSON: {"label": "entailment|contradiction|neutral"}"""

VERDICTS = {"supported": "podporováno", "refuted": "vyvráceno", "not_enough_info": "nedostatek informací"}
NLI_LABELS = {"entailment": "vyplývá", "contradiction": "je v rozporu", "neutral": "nelze určit"}


def _construction(inst: dict, field: str) -> str:
    """The construction kind in the verdict vocabulary (supported / refuted / not_enough_info for
    claim_verify; entailment / contradiction / neutral for NLI)."""
    return next(d for d in inst["derived"] if d["field"] == field)["construction"]


def _label_from(inst: dict) -> str:
    """The instance's label rule, recorded in its derivation (so validation needs no spec)."""
    d = next(d for d in inst["derived"] if d["field"] in ("claim", "hypothesis"))
    return d.get("label_from", "agreement")      # instances from before label_from were agreement-only


def _check_label_from(task: dict, spec: dict) -> None:
    from ..sample import SpecError
    if spec.get("label_from", DEFAULT_LABEL_FROM) not in LABEL_FROM:
        raise SpecError(f"{task['id']}: label_from must be one of {', '.join(LABEL_FROM)}")


class ClaimVerifier(TeacherGenerator):
    """sem.claim_verify: the teacher verifies the claim blind (it never sees the construction).
    The spec's `label_from` decides the label: `verifier` (default) takes the blind verdict, with
    disagreement with the construction as a diagnostic; `agreement` keeps the record only when the
    verdict equals the construction (otherwise skipped, never retried towards it). Evidence: the
    teacher's quotes, anchored in their passage."""
    name = "claim_verifier"
    version = "2"
    prompt_version = "verify-2"
    max_output_tokens = 600
    checks = ("valid JSON with a known verdict",
              "supported/refuted: at least one quote, each found verbatim in the passage it names",
              "label_from verifier (default): the blind verdict is the label; disagreement with the construction "
              "(a teacher claim, its contradicting edit, an unstated claim) is a diagnostic",
              "label_from agreement: the verdict must equal the construction, otherwise the record is skipped")
    limitations = ("verifier labels are one teacher's verdicts, not checked against a second annotator",
                   "with label_from agreement, the filter removes items the teacher judges otherwise, including the "
                   "hardest valid ones",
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

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        _check_label_from(task, spec)

    def combine(self, inst, values):
        v = values["main"]
        want = _construction(inst, "claim")
        if v["verdict"] != want and _label_from(inst) == "agreement":
            raise Skip(f"the teacher's blind verdict {v['verdict']} differs from the construction ({want})")
        ev = sorted({(e["source_id"], e["start"], e["end"]): e for e in v["evidence"]}.values(),
                    key=lambda e: (list(inst["input"]["passages"]).index(e["source_id"]), e["start"]))
        return {"verdict": VERDICTS[v["verdict"]], "label_set": list(VERDICTS.values()), "evidence": ev,
                "construction": want, "verifier": v["verdict"]}

    def validate(self, rec, target):
        p = []
        if target["verdict"] != VERDICTS.get(target.get("verifier")):
            p.append("the verdict is not the blind verifier's")
        if target.get("construction") != _construction(rec, "claim"):
            p.append("the recorded construction is not the instance's")
        if _label_from(rec) == "agreement" and target.get("verifier") != target.get("construction"):
            p.append("label_from agreement: the verdict is not the construction's")
        if (target["verdict"] == VERDICTS["not_enough_info"]) != (not target["evidence"]):
            p.append("evidence must be given exactly for supported and refuted")
        return p


class NliVerifier(TeacherGenerator):
    """sem.nli: the teacher labels the pair blind. With `label_from: verifier` (default) its label is
    the target and disagreement with the construction (entailed claim / contradicting edit /
    unstated claim) is a diagnostic; with `agreement` the record is kept only when the labels agree."""
    name = "nli_verifier"
    version = "2"
    prompt_version = "nli-2"
    max_output_tokens = 200
    checks = ("valid JSON with a known label",
              "label_from verifier (default): the blind label is the target; disagreement with the construction "
              "is a diagnostic",
              "label_from agreement: the label must equal the construction, otherwise the record is skipped")
    limitations = ("hypotheses are teacher-written claims and edits: stylistic artefacts are possible",
                   "verifier labels are one teacher's judgements, not checked against a second annotator",
                   "with label_from agreement, the filter removes items the teacher judges otherwise")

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

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        _check_label_from(task, spec)

    def combine(self, inst, values):
        want, got = _construction(inst, "hypothesis"), values["main"]
        if got != want and _label_from(inst) == "agreement":
            raise Skip(f"the teacher's blind label {got} differs from the construction ({want})")
        return {"labels": [NLI_LABELS[got]], "label_set": list(NLI_LABELS.values()),
                "construction": want, "verifier": got}

    def validate(self, rec, target):
        p = []
        if target["labels"] != [NLI_LABELS.get(target.get("verifier"))]:
            p.append("the label is not the blind verifier's")
        if target.get("construction") != _construction(rec, "hypothesis"):
            p.append("the recorded construction is not the instance's")
        if _label_from(rec) == "agreement" and target.get("verifier") != target.get("construction"):
            p.append("label_from agreement: the label is not the construction's")
        return p


SAMPLERS = [ClaimsToVerify(), ClaimsToNli(), StatementsFromClaims()]
GENERATORS = [ClaimsTeacher, ClaimVerifier, NliVerifier, rechecked(StatementsProjection)]
TASKS = {"ext.atomic_claims": ("generic_text", "claims_teacher"),
         "sem.claim_verify": ("claims_to_verify", "claim_verifier"),
         "sem.nli": ("claims_to_nli", "nli_verifier"),
         "ext.statements": ("statements_from_claims", "statements_projection")}
