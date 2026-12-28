"""Claim alignment (#36): eval.claim_alignment, from accepted verbalized claim subsets.

An accepted gen.data_to_text record of the claims route (verbalized.py, a record of `from_runs`)
is a short text whose every sentence the teacher wrote from one known fact of a claim annotation
of a real passage: a kept explicit claim, an unstated claim (plausible, not in the passage) or a
contradicting edit of a claim. The plan also names the passage's explicit claims that were left
out. So, sentence by sentence, the relation of the text to the annotation's claims is known:

* reference claims (A1, A2, ... in passage order): the kept claims, the original of the edited
  claim and 0-3 left-out claims;
* statements (B1, B2, ... in text order): the sentences.

Relations (one record per statement, then one per uncovered claim):

* shoda: a kept claim's sentence; also two adjacent kept sentences joined into one statement,
  which states the two claims together (a many-to-one equivalence: claim decomposition is not
  unique);
* částečná shoda: a kept and an unstated sentence joined (the statement says more than the
  claim); or two kept claims joined into one reference statement while only the first one's
  sentence stays in the text (the statement says less; the second one's sentence must be the
  last sentence of the text, so that no later sentence refers to it);
* rozpor: the contradicting edit's sentence against its original claim;
* navíc: an unstated claim's sentence (information no claim has: absence is not contradiction);
* chybí: a reference claim no statement states, fully or in part (the left-out claims).

The relations are recomputed from the construction (which sentences form each statement, which
claims each reference statement joins, and the facts of the sentences), never stored alone.

A construction does not guarantee the meaning: the verbalization is checked for numbers only,
claims of one passage can overlap (a left-out claim may follow from a kept one), and a joined
sentence may lean on a dropped one. So one blind teacher call (`alignment_verifier`) aligns the
displayed lists without the construction, and the record is kept only when its alignment equals
the construction for every statement (relation and claim list). Disagreements and "unclear"
answers are skipped, never retried towards the construction. Silver (`label_quality`); the
upstream verbalization and annotation are named in `derived` and `generation.upstream`.
"""

from __future__ import annotations

from ..answers import parse_json
from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .second import upstream_by_doc
from .verbalized import _context, _generated, _verbalized

VERSION = "1"
SHODA, CAST, ROZPOR, NAVIC, CHYBI = "shoda", "částečná shoda", "rozpor", "navíc", "chybí"
RELATIONS = [SHODA, CAST, ROZPOR, NAVIC, CHYBI]
FIELDS = {"výrok": {"type": "str", "required": True},
          "vztah": {"type": "enum", "enum": RELATIONS, "required": True},
          "odpovídá": {"type": "list"}}
TEACHER_REL = {"same": SHODA, "partial": CAST, "conflict": ROZPOR, "new": NAVIC}
MAX_CLAIMS, MAX_STATEMENTS = 9, 8


# ----------------------------------------------------------------------------- construction

def relations(facts: list[dict], a_items: list[list[int]], b_items: list[list[int]]) -> list[dict]:
    """The target records from the construction: `facts` per verbalized sentence ({origin, claim}),
    `a_items` the claim indices each reference statement joins (in display order), `b_items` the
    sentence indices each statement joins (in display order)."""
    owner = {c: i for i, cs in enumerate(a_items) for c in cs}
    recs, used = [], set()
    for j, sents in enumerate(b_items):
        fs = [facts[s] for s in sents]
        kept = {f["claim"] for f in fs if f["origin"] == "kept"}
        contra = [f["claim"] for f in fs if f["origin"] == "contradiction"]
        unstated = sum(f["origin"] == "unstated" for f in fs)
        if contra:
            if len(fs) != 1 or contra[0] not in owner:
                raise Reject("a contradicting sentence must be a statement of its own, its claim shown")
            refs, rel = [owner[contra[0]]], ROZPOR
        elif kept:
            if not kept <= set(owner):
                raise Reject("a kept claim's sentence whose claim is not shown")
            refs = sorted({owner[c] for c in kept})
            covered = {c for i in refs for c in a_items[i]}
            rel = SHODA if not unstated and covered == kept else CAST
        else:
            refs, rel = [], NAVIC
        used.update(refs)
        recs.append({"výrok": f"B{j + 1}", "vztah": rel, "odpovídá": [f"A{i + 1}" for i in refs]})
    recs += [{"výrok": f"A{i + 1}", "vztah": CHYBI, "odpovídá": []} for i in range(len(a_items)) if i not in used]
    return recs


def construct(plan: dict, sents: list[tuple[str, dict]], rng, spec: dict) -> dict | None:
    """Reference statements (claim index lists) and statements (sentence index lists) with 0-2
    joins and 0-3 left-out claims; None when the result is out of range."""
    facts = [{"origin": f["origin"], "claim": f.get("claim")} for _, f in sents]
    claim_text = {f["claim"]: f["text"] if f["origin"] == "kept" else f["original"]
                  for _, f in sents if f["origin"] in ("kept", "contradiction")}
    start = {f["claim"]: f["start"] for _, f in sents if f["origin"] in ("kept", "contradiction")}
    b = [[i] for i in range(len(sents))]
    a = [[c] for c in claim_text]
    w = spec.get("merges") or {0: 2, 1: 2, 2: 1}
    n_merge = int(rng.choices(list(w), list(w.values()))[0])
    done, a_joined = 0, False
    for _ in range(n_merge * 4):
        if done >= n_merge:
            break
        kind = rng.choice(("b_join", "b_join", "a_join"))
        if kind == "b_join":
            opts = [j for j in range(len(b) - 1) if len(b[j]) == 1 and len(b[j + 1]) == 1
                    and {facts[b[j][0]]["origin"], facts[b[j + 1][0]]["origin"]} in ({"kept"}, {"kept", "unstated"})]
            if not opts or len(b) <= 2:
                continue
            j = rng.choice(opts)
            b[j:j + 2] = [b[j] + b[j + 1]]
        else:
            last = b[-1]
            if a_joined or len(b) <= 2 or len(last) != 1 or facts[last[0]]["origin"] != "kept":
                continue
            k2 = facts[last[0]]["claim"]
            firsts = [facts[x[0]]["claim"] for x in b[:-1] if len(x) == 1 and facts[x[0]]["origin"] == "kept"]
            if not firsts:
                continue
            k1 = rng.choice(firsts)
            a = [x for x in a if x not in ([k1], [k2])] + [sorted((k1, k2), key=lambda c: start[c])]
            b = b[:-1]
            a_joined = True
        done += 1
    w = spec.get("missing") or {0: 1, 1: 2, 2: 2, 3: 1}
    n_missing = min(int(rng.choices(list(w), list(w.values()))[0]), len(plan["left_out"]))
    left = rng.sample(plan["left_out"], n_missing)
    for x in left:
        claim_text[x["claim"]] = x["text"]
        start[x["claim"]] = x["start"]
        a.append([x["claim"]])
    a.sort(key=lambda cs: (start[cs[0]], cs[0]))
    if not 2 <= len(a) <= MAX_CLAIMS or not 2 <= len(b) <= MAX_STATEMENTS:
        return None
    return {"facts": facts, "claims": {str(k): v for k, v in claim_text.items()}, "a": a, "b": b,
            "sentences": [s for s, _ in sents], "n_merged": done}


def shown(cons: dict) -> tuple[dict, dict]:
    """The displayed claims and statements of a construction."""
    claims = {f"A{i + 1}": " ".join(cons["claims"][str(c)] for c in cs) for i, cs in enumerate(cons["a"])}
    stmts = {f"B{j + 1}": " ".join(cons["sentences"][s] for s in ss) for j, ss in enumerate(cons["b"])}
    return claims, stmts


class AlignmentFromVerbalized(Sampler):
    """eval.claim_alignment: the claims and sentences of an accepted verbalization (gen.data_to_text,
    route claims, a record of `from_runs`) of the sampled document's passage.

    Spec: from_runs (runs with accepted claim verbalizations), merges (weights of the number of
    joins, default {0: 2, 1: 2, 2: 1}), missing (weights of the number of left-out claims shown,
    default {0: 1, 1: 2, 2: 2, 3: 1})."""
    name = "alignment_from_verbalized"
    version = VERSION

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if not spec.get("from_runs"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_runs (runs with claim verbalizations)")

    def make(self, ctx, task, spec, doc, stratum):
        recs = [r for r in upstream_by_doc(spec["from_runs"], "gen.data_to_text", getattr(ctx, "mode", None))
                .get(doc["id"], []) if r["generation"].get("generator") == "facts_verbalizer"]
        if not recs:
            return None
        rng = ctx.rng(task["id"], "align", doc["id"])
        rec = recs[rng.randrange(len(recs))]
        v = _verbalized(rec)
        if v is None:
            return None
        plan, sents = v
        cons = construct(plan, sents, rng, spec)
        if cons is None:
            return None
        try:
            recs_t = relations(cons["facts"], cons["a"], cons["b"])
        except Reject:
            return None
        claims, stmts = shown(cons)
        count = lambda rel: sum(r["vztah"] == rel for r in recs_t)       # noqa: E731
        params = ctx.parameters(task, spec, doc, n_merged=cons["n_merged"], n_missing=count(CHYBI),
                                n_conflicts=count(ROZPOR), n_new=count(NAVIC))
        src = _context(rec)
        ann = next(d for d in rec["derived"] if d["field"] == "data")      # the claim annotation's generation
        derived = [_generated(rec, f"statements.{k}", ["claims_context"]) for k in stmts]
        derived += [{**ann, "field": f"claims.{k}", "from": ["claims_context"]} for k in claims]
        return make_instance(task_id=task["id"], parameters=params, input={"claims": claims, "statements": stmts},
                             sources=[source_ref(doc, (src["start"], src["end"]), "context", "claims_context")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"],
                                     "upstream": {k: rec["generation"].get(k) for k in
                                                  ("generator", "generator_version", "model", "prompt_sha256")},
                                     "construction": cons})


# ----------------------------------------------------------------------------- blind verification

VERIFY_PROMPT = """Align the statements of a Czech text with a list of reference claims (training data for Czech language models).

REFERENCE CLAIMS:
{claims}

STATEMENTS (consecutive sentences of one text, in order; a pronoun may refer to an earlier statement):
{statements}

For every statement give one relation to the claims and the ids of the claims it relates to:
- "same": the statement says the same as the listed claim(s) taken together, nothing more and nothing less. Wording, word order and a pronoun for something named earlier do not matter. A statement can be the same as two claims together.
- "partial": the statement shares content with the listed claim(s), but one of them says something the other does not (the statement adds a detail, or states only part of a claim), with no contradiction.
- "conflict": the statement cannot be true together with the listed claim (another number, date, name, place, time, or a negation).
- "new": no claim says anything the statement states; it is additional information, not a contradiction. List no claims.
- "unclear": you cannot decide (vague, garbled, or depends on missing context).
Keep negation, modality ("může", "plánuje"), attribution ("podle …") and qualifiers in mind: a claim that is less certain or narrower than the statement is not "same".

JSON: {"statements": [{"id": "B1", "relation": "same|partial|conflict|new|unclear", "claims": ["A1"]}]}
List every statement once, in order."""


def _numbered(d: dict) -> str:
    return "\n".join(f"[{k}] {v}" for k, v in d.items())


def teacher_records(answer: list[dict], n_claims: int) -> list[dict]:
    """The teacher's alignment as target records (uncovered claims appended as chybí)."""
    recs, used = [], set()
    for x in answer:
        refs = sorted(x["claims"], key=lambda k: int(k[1:]))
        used.update(refs)
        recs.append({"výrok": x["id"], "vztah": TEACHER_REL[x["relation"]], "odpovídá": refs})
    recs += [{"výrok": f"A{i}", "vztah": CHYBI, "odpovídá": []} for i in range(1, n_claims + 1) if f"A{i}" not in used]
    return recs


class AlignmentVerifier(TeacherGenerator):
    """eval.claim_alignment: the constructed alignment (recomputed from the construction in the
    instance) kept only when one blind teacher alignment of the displayed lists agrees on every
    statement's relation and claim list."""
    name = "alignment_verifier"
    version = VERSION
    prompt_version = "align-verify-1"
    method = "hybrid"
    max_output_tokens = 800
    checks = ("the relations are recomputed from the construction (which sentences form each statement, which "
              "claims each reference statement joins, the facts of the sentences); the shown texts are the "
              "construction's sentences and claims",
              "valid JSON: every statement once, in order, a relation, existing claim ids (none for new)",
              "the blind alignment equals the construction for every statement, otherwise the record is skipped; "
              "unclear answers are skipped")
    limitations = ("one teacher's blind alignment confirms the construction; errors both share are not caught",
                   "only the composition's own facts: equivalences are rewordings of one claim or two joined, partial "
                   "overlaps are made by joining; no real cross-document pairs",
                   "ambiguous alignments are skipped, not labelled uncertain")

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def generation_for(self, inst):
        return {**self.generation(), "upstream": {"record_id": inst["strata"].get("from_record"),
                                                  "task_id": "gen.data_to_text", **(inst["strata"].get("upstream") or {})}}

    def prompt_template(self):
        return VERIFY_PROMPT

    def construction(self, inst) -> list[dict]:
        cons = inst["strata"]["construction"]
        claims, stmts = shown(cons)
        if claims != inst["input"]["claims"] or stmts != inst["input"]["statements"]:
            raise Reject("the shown claims and statements are not the construction's")
        return relations(cons["facts"], cons["a"], cons["b"])

    def request(self, inst):
        prompt = fill(VERIFY_PROMPT, claims=_numbered(inst["input"]["claims"]),
                      statements=_numbered(inst["input"]["statements"]))
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        items = d.get("statements")
        ids = list(inst["input"]["statements"])
        if not isinstance(items, list) or [x.get("id") if isinstance(x, dict) else None for x in items] != ids:
            raise Reject(f'"statements" must list every statement once, in order: {", ".join(ids)}')
        out = []
        for x in items:
            rel = str(x.get("relation", "")).strip().lower()
            if rel not in (*TEACHER_REL, "unclear"):
                raise Reject(f'{x["id"]}: "relation" must be same, partial, conflict, new or unclear')
            cl = x.get("claims") or []
            if not isinstance(cl, list) or any(c not in inst["input"]["claims"] for c in cl) or len(set(cl)) != len(cl):
                raise Reject(f'{x["id"]}: "claims" must be a list of distinct claim ids')
            if rel == "new" and cl:
                raise Reject(f'{x["id"]}: a "new" statement relates to no claim')
            if rel in ("same", "partial", "conflict") and not cl:
                raise Reject(f'{x["id"]}: a "{rel}" statement needs the claims it relates to')
            out.append({"id": x["id"], "relation": rel, "claims": list(cl)})
        return out

    def combine(self, inst, values):
        try:
            recs = self.construction(inst)
        except Reject as e:
            raise Skip(f"the construction does not recompute: {e}") from None
        answer = values["main"]
        if any(x["relation"] == "unclear" for x in answer):
            raise Skip("the verifier finds a statement unclear")
        got = teacher_records(answer, len(inst["input"]["claims"]))
        if got != recs:
            want, have = ({r["výrok"]: (r["vztah"], r["odpovídá"]) for r in x} for x in (recs, got))
            diff = [f"{k}: {want.get(k, '-')} vs {have.get(k, '-')}" for k in dict.fromkeys([*want, *have])
                    if want.get(k) != have.get(k)]
            raise Skip("the blind alignment differs from the construction: " + "; ".join(diff[:3]))
        return {"fields": FIELDS, "records": recs, "as_list": True, "verifier": answer}

    def validate(self, rec, target):
        try:
            recs = self.construction(rec)
        except Reject as e:
            return [f"the construction does not recompute: {e}"]
        p = []
        if target.get("records") != recs or target.get("fields") != FIELDS:
            p.append("the target is not the recomputed construction")
        ver = target.get("verifier")
        if not isinstance(ver, list) or teacher_records(ver, len(rec["input"]["claims"])) != recs:
            p.append("the verifier's alignment is not the construction")
        par = rec["parameters"]
        count = lambda rel: sum(r["vztah"] == rel for r in recs)       # noqa: E731
        if (par.get("n_missing"), par.get("n_conflicts"), par.get("n_new")) != (count(CHYBI), count(ROZPOR), count(NAVIC)):
            p.append("the parameters do not count the relations")
        return p


SAMPLERS = [AlignmentFromVerbalized()]
GENERATORS = [AlignmentVerifier]
TASKS = {"eval.claim_alignment": ("alignment_from_verbalized", "alignment_verifier")}
