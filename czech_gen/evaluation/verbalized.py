"""Claim-level tasks from verbalized claim subsets (#36): gen.data_to_text (route claims),
eval.claim_coverage, eval.citation_check and sem.shared_unique.

A claim annotation of a real passage (ext.atomic_claims, an accepted record of `from_runs`) gives
known facts: the passage's explicit fact claims, plausible claims the passage does not state
(`unstated`) and minimal edits the passage contradicts (`contradictions`). A plan picks some of
them; the teacher writes a short text from the plan and says which fact each sentence states.
The derived tasks then know, sentence by sentence, what the text says relative to the passage:

* `claims_to_facts` (sampler, gen.data_to_text): 2-6 explicit fact claims (kept), 0-2 unstated
  claims and 0-1 contradicting edit of a claim that is not kept, shuffled into a fact list. The
  explicit fact claims that are not used are the plan's `left_out`;
* `facts_verbalizer` (teacher): one sentence per fact, every fact once; each sentence keeps
  exactly the numbers of its fact (no number dropped or added), no letters of a foreign script.
  The target is the text and the sentence-to-fact map;
* `coverage_from_verbalized` -> eval.claim_coverage: reference claims = the kept claims
  (obsaženo), the claims whose edit the text states (v rozporu) and 0-3 left-out claims (chybí);
* `citations_from_verbalized` -> eval.citation_check: the sentences, each citing the passage or,
  for a deliberately wrong citation, an unrelated passage of another document and component
  (doloženo / jiný zdroj / v rozporu / nepodloženo);
* `shared_from_verbalized` -> sem.shared_unique (mode shared or unique_to_b; plans without a
  contradicting edit): A = the passage, B = the text. Shared = the kept claims (in the order of
  the passage); unique to B = the unstated claims (in the order of B). unique_to_a and
  missing_in_b are not generated: the annotation is not exhaustive, so what A has beyond B is not
  known.

The projections ask the teacher nothing more; their labels follow from the plan. Silver: the
claims and the sentences are the teachers'.
"""

from __future__ import annotations

import re

from .. import units
from ..answers import parse_json
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject, Sampler, Skip, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_ext.common import foreign_letters
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .second import upstream_by_doc

VERSION = "1"
COVERAGE = {"kept": "obsaženo", "left_out": "chybí", "contradicted": "v rozporu"}
CITATION = ("doloženo", "jiný zdroj", "v rozporu", "nepodloženo")
STYLES = {"neutral": "a neutral informative style",
          "encyclopedic": "the style of an encyclopedia entry",
          "news": "the style of a short news report"}

PROMPT = """Write a short coherent Czech text from the facts below (training data for Czech language models).

- State every fact, each in its own sentence, and nothing else: add no information, no
  introduction and no conclusion.
- Reword each fact naturally (do not copy it word for word) without changing its meaning: keep
  negation, modality ("může", "plánuje"), attribution ("podle …") and qualifiers.
- Keep names, numbers and dates exactly as they are. A later sentence may refer to something
  named in an earlier one with a pronoun.
- Order the sentences so that the text reads naturally; write in {style}.

FACTS:
{facts}

JSON: {"sentences": [{"fact": 1, "text": "..."}]}
"fact" is the number of the fact the sentence states; list the sentences in the order of the text."""


def _digits(s: str) -> list[str]:
    return sorted(re.findall(r"\d+", s))


def _generated(rec: dict, field: str, contexts: list[str], **extra) -> dict:
    g = rec["generation"]
    return {"field": field, "kind": "generated", "generator": g["generator"],
            "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
            "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
            "record_id": rec["record_id"], "from": contexts, **extra}


# ----------------------------------------------------------------------------- the plan

# a claim about something only its passage identifies: "Osoba se narodila ...", "Text uvádí ..."
UNRESOLVED = re.compile(r"^(?i:tato |tento |toto |daná |uvedená )?(?i:osoba|autor(?:ka)?|text|článek|postava|"
                        r"vypravěč|mluvčí textu|subjekt|muž|žena)\b(?! [A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ])")


def resolved(ann: dict) -> bool:
    return not any(UNRESOLVED.search(t) for t in [c["claim"] for c in ann["claims"]]
                   + [u["text"] for u in ann["unstated"]] + [e["text"] for e in ann["contradictions"]])


def plan_of(ann: dict, rng, spec: dict) -> dict | None:
    """Facts to verbalize: kept explicit fact claims, unstated claims, a contradicting edit of a
    claim that is not kept; and the explicit fact claims left out."""
    facts = [i for i, c in enumerate(ann["claims"]) if c["explicit"] and c["type"] == "fact"]
    lo, hi = spec.get("keep", [2, 6])
    if len(facts) < lo + 1:
        return None
    w = spec.get("contradictions") or {0: 1, 1: 1}
    n_contra = int(rng.choices(list(w), list(w.values()))[0])
    edits = [e for e in ann["contradictions"] if e["claim"] in facts and e["change"] != "modality"]
    edit = edits[rng.randrange(len(edits))] if n_contra and edits else None
    pool = [i for i in facts if edit is None or i != edit["claim"]]
    k = rng.randint(lo, min(hi, len(pool) - (0 if edit else 1)))
    if k < lo:
        return None
    kept = sorted(rng.sample(pool, k))
    w = spec.get("unstated") or {0: 2, 1: 2, 2: 1}
    n_un = min(int(rng.choices(list(w), list(w.values()))[0]), len(ann["unstated"]))
    unstated = sorted(rng.sample(range(len(ann["unstated"])), n_un))
    items = [{"text": ann["claims"][i]["claim"], "origin": "kept", "claim": i, "start": ann["claims"][i]["start"]}
             for i in kept]
    items += [{"text": ann["unstated"][j]["text"], "origin": "unstated", "unstated": j} for j in unstated]
    if edit:
        c = ann["claims"][edit["claim"]]
        items.append({"text": edit["text"], "origin": "contradiction", "claim": edit["claim"],
                      "original": c["claim"], "start": c["start"], "change": edit["change"]})
    rng.shuffle(items)
    left_out = [{"text": ann["claims"][i]["claim"], "claim": i, "start": ann["claims"][i]["start"]}
                for i in facts if i not in kept and (edit is None or i != edit["claim"])]
    return {"facts": items, "left_out": left_out}


class ClaimsToFacts(Sampler):
    """gen.data_to_text (route claims): a fact list planned from the claim annotation of the
    sampled document's passage (an accepted ext.atomic_claims record of `from_runs`)."""
    name = "claims_to_facts"
    version = VERSION

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if not spec.get("from_runs"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_runs (runs with claim annotations)")

    def make(self, ctx, task, spec, doc, stratum):
        recs = upstream_by_doc(spec["from_runs"], "ext.atomic_claims", getattr(ctx, "mode", None)).get(doc["id"])
        if not recs:
            return None
        rng = ctx.rng(task["id"], "plan", doc["id"])
        rec = recs[rng.randrange(len(recs))]
        ann = (rec.get("target") or {}).get("annotation")
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if ann is None or src is None:
            return None
        if spec.get("resolved_only") and not resolved(ann):
            return None                 # facts about "the person" of the text are no facts on their own
        plan = plan_of(ann, rng, spec)
        if plan is None:
            return None
        params = ctx.parameters(task, spec, doc, input_format="fact_list")
        data = "\n".join(f"- {f['text']}" for f in plan["facts"])
        return make_instance(task_id=task["id"], parameters=params, input={"data": data},
                             sources=[source_ref(doc, (src["start"], src["end"]), "context", "data_context")],
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"], "plan": plan},
                             derived=[_generated(rec, "data", ["data_context"])])


class FactsVerbalizer(TeacherGenerator):
    """gen.data_to_text, route claims: one sentence per fact, with the fact it states."""
    name = "facts_verbalizer"
    version = VERSION
    prompt_version = "verbalize-1"
    route = "claims"
    max_output_tokens = 1500
    SUPPORTED = {"input_format": ("fact_list",), "length": ("short_paragraph",)}
    checks = ("valid JSON; one sentence per fact, every fact exactly once",
              "each sentence has exactly the numbers of its fact (none dropped or added)",
              "no letters of a script the facts do not have")
    limitations = ("meaning preservation beyond numbers is not checked (no judge): a reworded fact can drift",
                   "the facts are a teacher's claims; unstated claims and edits are not true of the passage")

    def prompt_template(self):
        return PROMPT

    def _facts(self, inst):
        return inst["strata"]["plan"]["facts"]

    def request(self, inst):
        facts = "\n".join(f"[{i}] {f['text']}" for i, f in enumerate(self._facts(inst), 1))
        prompt = fill(PROMPT, facts=facts, style=STYLES[inst["parameters"].get("style", "neutral")])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        facts = self._facts(inst)
        sents = d.get("sentences")
        if not isinstance(sents, list) or not sents:
            raise Reject('"sentences" must be a non-empty list')
        out, seen = [], set()
        for s in sents:
            if not isinstance(s, dict) or not isinstance(s.get("text"), str) or not s["text"].strip():
                raise Reject('each sentence needs "fact" and a non-empty "text"')
            k = s.get("fact")
            if not isinstance(k, int) or not 1 <= k <= len(facts) or k in seen:
                raise Reject(f"fact {k!r}: each sentence states one fact, a number 1-{len(facts)}, used once")
            seen.add(k)
            text = " ".join(s["text"].split())
            if _digits(text) != _digits(facts[k - 1]["text"]):
                raise Reject(f"sentence {text[:60]!r}: numbers {_digits(text)} differ from its fact's "
                             f"{_digits(facts[k - 1]['text'])}")
            bad = foreign_letters(text, " ".join(f["text"] for f in facts))
            if bad:
                raise Reject(f"letters of another script: {''.join(bad)}")
            if text.rstrip(".!?") == facts[k - 1]["text"].rstrip(".!?"):
                self.note("a fact copied word for word")
            out.append({"fact": k, "text": text})
        if len(seen) != len(facts):
            raise Reject(f"facts {sorted(set(range(1, len(facts) + 1)) - seen)} are not verbalized")
        return out

    def combine(self, inst, values):
        return text_target(values["main"])

    def validate(self, rec, target):
        sents = [{"fact": s["fact"], "text": target["text"][s["start"]:s["end"]]} for s in target["sentences"]]
        p = [] if text_target(sents) == target else ["the text is not its sentences"]
        if sorted(s["fact"] for s in sents) != list(range(1, len(self._facts(rec)) + 1)):
            p.append("not every fact verbalized exactly once")
        return p


def text_target(sents: list[dict]) -> dict:
    text, spans = "", []
    for s in sents:
        if text:
            text += " "
        spans.append({"start": len(text), "end": len(text) + len(s["text"]), "fact": s["fact"]})
        text += s["text"]
    return {"text": text, "sentences": spans}


# ----------------------------------------------------------------------------- derived

def _verbalized(rec: dict) -> tuple[dict, list[tuple[str, dict]]] | None:
    """The plan and the sentences of an accepted verbalization: [(sentence, fact)]."""
    if rec["validation"]["status"] != "accepted":
        return None
    plan = rec["strata"]["plan"]
    t = rec["target"]
    return plan, [(t["text"][s["start"]:s["end"]], plan["facts"][s["fact"] - 1]) for s in t["sentences"]]


def _context(rec: dict) -> dict:
    return next(s for s in rec["sources"] if s["field"] == "data_context")


class _FromVerbalized(Sampler):
    version = VERSION

    def base(self, ctx, rec):
        v = _verbalized(rec)
        if v is None:
            return None
        src = _context(rec)
        doc = ctx.pool.get(src["doc_id"])
        return v, doc, (src["start"], src["end"])


class CoverageFromVerbalized(_FromVerbalized):
    """eval.claim_coverage: the kept and contradicted claims and 0-3 left-out claims against the text."""
    name = "coverage_from_verbalized"

    def make_derived(self, ctx, task, spec, rec, stratum):
        b = self.base(ctx, rec)
        if b is None:
            return None
        (plan, sents), doc, span = b
        rng = ctx.rng(task["id"], "coverage", rec["record_id"])
        w = spec.get("missing") or {0: 1, 1: 2, 2: 2, 3: 1}
        n_missing = min(int(rng.choices(list(w), list(w.values()))[0]), len(plan["left_out"]))
        claims = [(f["text"], "kept") for f in plan["facts"] if f["origin"] == "kept"]
        claims += [(f["original"], "contradicted") for f in plan["facts"] if f["origin"] == "contradiction"]
        claims += [(f["text"], "left_out") for f in rng.sample(plan["left_out"], n_missing)]
        if not 2 <= len(claims) <= 9:
            return None
        rng.shuffle(claims)
        ids = [item_id(rec["record_id"], t) for t, _ in claims]
        params = ctx.parameters(task, spec, doc, n_missing=n_missing,
                                n_contradicted=sum(o == "contradicted" for _, o in claims))
        derived = [_generated(rec, "response", ["claims_context"])]
        ann = next(d for d in rec["derived"] if d["field"] == "data")       # the claim annotation's generation
        derived += [{**ann, "field": f"claims.{i}", "from": ["claims_context"]} for i in ids]
        return make_instance(task_id=task["id"], parameters=params,
                             input={"claims": {i: t for i, (t, _) in zip(ids, claims)}, "response": rec["target"]["text"]},
                             sources=[source_ref(doc, span, "context", "claims_context")], sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"],
                                     "labels": {i: COVERAGE[o] for i, (_, o) in zip(ids, claims)}})


class CitationsFromVerbalized(_FromVerbalized):
    """eval.citation_check: the sentences of the text, each citing the passage or (a wrong
    citation) an unrelated passage of another document and component."""
    name = "citations_from_verbalized"

    TRIES = 20

    def __init__(self):
        self._pools = {}        # (task id, selection) -> (pool, eligible documents, their components)

    def _candidates(self, ctx, task, spec) -> tuple[list[dict], set]:
        """The documents eligible as a wrong citation, built once per pool and task (not per record)."""
        key = (task["id"], repr(sorted(spec["select"].items())))
        hit = self._pools.get(key)
        if hit is None or hit[0] is not ctx.pool:
            docs = ctx.pool.eligible(spec["select"])
            hit = self._pools[key] = (ctx.pool, docs, {d["component"] for d in docs})
        return hit[1], hit[2]

    def _other(self, ctx, task, spec, doc, rng):
        """A passage of a random eligible document of another component; bounded rejection, None
        if there is no such document or no passage was found."""
        docs, components = self._candidates(ctx, task, spec)
        if not components - {doc["component"]}:
            return None
        for _ in range(self.TRIES):
            d = docs[rng.randrange(len(docs))]
            if d["component"] == doc["component"]:
                continue
            sp = units.take("passage", d["text"], rng.random(), tuple(spec["length_words"]))
            if sp is not None:
                return d, sp
        return None

    def make_derived(self, ctx, task, spec, rec, stratum):
        b = self.base(ctx, rec)
        if b is None:
            return None
        (plan, sents), doc, span = b
        if len(sents) < 2:
            return None
        rng = ctx.rng(task["id"], "cite", rec["record_id"])
        other = self._other(ctx, task, spec, doc, rng)
        if other is None:
            return None
        main_id, other_id = ("A", "B") if rng.random() < 0.5 else ("B", "A")
        kept = [i for i, (_, f) in enumerate(sents) if f["origin"] == "kept"]
        w = spec.get("wrong_citations") or {0: 2, 1: 2, 2: 1}
        n_wrong = min(int(rng.choices(list(w), list(w.values()))[0]), max(0, len(kept) - 1))
        wrong = set(rng.sample(kept, n_wrong))
        shown, labels = {}, {}
        for i, (s, f) in enumerate(sents, 1):
            if f["origin"] == "kept":
                cite, lab = (other_id, "jiný zdroj") if i - 1 in wrong else (main_id, "doloženo")
            elif f["origin"] == "contradiction":
                cite, lab = main_id, "v rozporu"
            else:
                cite, lab = (main_id if rng.random() < 0.7 else other_id), "nepodloženo"
            shown[str(i)] = f"{s} [{cite}]"
            labels[str(i)] = lab
        odoc, ospan = other
        passages = {main_id: doc["text"][span[0]:span[1]], other_id: odoc["text"][ospan[0]:ospan[1]]}
        passages = dict(sorted(passages.items()))
        n_errors = sum(v != "doloženo" for v in labels.values())
        if n_errors > 4:                     # the catalogue's range (0-4): another record fills the slot
            return None
        params = ctx.parameters(task, spec, doc, n_errors=n_errors)
        derived = [_generated(rec, f"sentences.{k}", [f"passages.{main_id}"]) for k in shown]
        sources = [source_ref(doc, span, "main", f"passages.{main_id}"),
                   source_ref(odoc, ospan, "distractor", f"passages.{other_id}")]
        return make_instance(task_id=task["id"], parameters=params, input={"sentences": shown, "passages": passages},     # the labelled items first
                             sources=sources, sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "labels": labels})


class SharedFromVerbalized(_FromVerbalized):
    """sem.shared_unique (mode shared / unique_to_b): A = the passage, B = the text (plans
    without a contradicting edit)."""
    name = "shared_from_verbalized"

    def make_derived(self, ctx, task, spec, rec, stratum):
        b = self.base(ctx, rec)
        if b is None:
            return None
        (plan, sents), doc, span = b
        if any(f["origin"] == "contradiction" for f in plan["facts"]):
            return None
        params = ctx.parameters(task, spec, doc, n_passages=2)
        if params.get("mode") == "shared":
            items = [f["text"] for f in sorted((f for f in plan["facts"] if f["origin"] == "kept"),
                                               key=lambda f: (f["start"], f["claim"]))]
        elif params.get("mode") == "unique_to_b":
            items = [f["text"] for _, f in sents if f["origin"] == "unstated"]
        else:
            return None
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text_a": doc["text"][span[0]:span[1]], "text_b": rec["target"]["text"]},
                             sources=[source_ref(doc, span, "main", "text_a")], sampler=self.info(), seed=ctx.seed,
                             derived=[_generated(rec, "text_b", ["text_a"])],
                             strata={**stratum, "from_record": rec["record_id"], "items": items})


class _Projection(LocalGenerator):
    """The target recorded by the sampler from the plan (labels or items); the text is the
    teacher's, so the record is a teacher record naming its upstream."""
    version = VERSION
    method = "teacher"

    def generation_for(self, inst):
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "model": g.get("model"), "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def upstream(self, inst):
        up = self.records.get(inst["strata"].get("from_record"))
        if up is None or up["validation"]["status"] != "accepted":
            raise Skip("the verbalization it is projected from is not accepted")
        return up


class CoverageProjection(_Projection):
    name = "coverage_projection"

    def target(self, inst):
        up = self.upstream(inst)
        if up["target"]["text"] != inst["input"]["response"]:
            raise Reject("the response is not the verbalization")
        return {"per_item": {k: [v] for k, v in inst["strata"]["labels"].items()},
                "label_set": list(COVERAGE.values())}


class CitationProjection(_Projection):
    name = "citation_projection"

    def target(self, inst):
        up = self.upstream(inst)
        sents = [up["target"]["text"][s["start"]:s["end"]] for s in up["target"]["sentences"]]
        shown = [re.sub(r" \[[AB]\]$", "", v) for v in inst["input"]["sentences"].values()]
        if shown != sents:
            raise Reject("the sentences are not the verbalization's")
        return {"per_item": {k: [v] for k, v in inst["strata"]["labels"].items()}, "label_set": list(CITATION)}


class SharedProjection(_Projection):
    name = "shared_projection"
    SUPPORTED = {"mode": ("shared", "unique_to_b"), "n_passages": (2,)}

    def target(self, inst):
        up = self.upstream(inst)
        if up["target"]["text"] != inst["input"]["text_b"]:
            raise Reject("text B is not the verbalization")
        return {"items": list(inst["strata"]["items"])}


SAMPLERS = [ClaimsToFacts(), CoverageFromVerbalized(), CitationsFromVerbalized(), SharedFromVerbalized()]
GENERATORS = [FactsVerbalizer, rechecked(CoverageProjection), rechecked(CitationProjection),
              rechecked(SharedProjection)]
TASKS = {"eval.claim_coverage": ("coverage_from_verbalized", "coverage_projection"),
         "eval.citation_check": ("citations_from_verbalized", "citation_projection"),
         "sem.shared_unique": ("shared_from_verbalized", "shared_projection")}
