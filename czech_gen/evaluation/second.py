"""A second, different verifier for the claim tasks (#36): sem.claim_verify and sem.nli.

The claim tasks are silver from one teacher: the annotation, the construction and the blind
verification are all Gemma's, so agreement between construction and verdict cannot remove errors
the two calls share. This route re-verifies accepted records of an earlier run with another
model (an open-licence one: Qwen3.5-397B-A17B through OpenRouter in the smoke run) and keeps a
record only when both verifiers reach the same verdict:

* `reverify` (sampler): an accepted sem.claim_verify / sem.nli record of `from_runs` whose
  primary document is the sampled one becomes an instance with the same input, sources and
  derivations; the first verdict, its evidence and its model are recorded in the instance's
  strata (`first_verifier`), never shown to the second verifier;
* `claim_reverifier` / `nli_reverifier`: the same blind prompts as `claim_verifier` /
  `nli_verifier`. Same verdict: the record keeps the first verifier's label and evidence (both
  anchored), with both verdicts recorded. Different verdict: the record is skipped, with both
  verdicts in the reason (a diagnostic, never retried).

The second verifier must be another model than the first (checked by validation). Run config:
`configs/generation/eval_claims_second_verifier.yaml`.
"""

from __future__ import annotations

from ..interfaces import Sampler, Skip
from ..schema import make_instance
from ..store import read_records
from .claims import NLI_LABELS, VERDICTS, ClaimVerifier, NliVerifier, _construction

VERSION = "1"
_UPSTREAM: dict = {}


def upstream_by_doc(runs: list[str], task_id: str, mode: str | None) -> dict[str, list[dict]]:
    """Accepted records of `task_id` in `runs` by primary document (a production run sees only
    production upstream records). Run paths may name environment variables
    ($CZECH_CORPUS_DATA/generation/...); a missing run directory is an error, not an empty run."""
    from .responses import run_path
    key = (tuple(runs), task_id, mode)
    if key not in _UPSTREAM:
        idx: dict[str, list[dict]] = {}
        for run in runs:
            for rec in read_records(run_path(run)).values():
                if rec["task_id"] != task_id or rec["validation"]["status"] != "accepted":
                    continue
                if mode == "production" and (rec.get("provenance") or {}).get("mode") != "production":
                    continue
                prim = next((s for r in ("main", "context") for s in rec["sources"] if s["role"] == r), None)
                if prim:
                    idx.setdefault(prim["doc_id"], []).append(rec)
        for v in idx.values():
            v.sort(key=lambda r: r["record_id"])
        _UPSTREAM[key] = idx
    return _UPSTREAM[key]


def first_verdict(rec: dict) -> dict:
    """The first verifier's verdict (raw label), evidence and model, from its record."""
    t = rec["target"]
    g = rec["generation"]
    return {"record_id": rec["record_id"], "verdict": t["verifier"], "evidence": t.get("evidence"),
            "model": g.get("model"), "generator": g.get("generator"), "prompt_version": g.get("prompt_version")}


class Reverify(Sampler):
    """An accepted record of the task in `from_runs`, as an instance for a second verifier."""
    name = "reverify"
    version = VERSION

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if not spec.get("from_runs"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_runs (runs with the first verdicts)")

    def make(self, ctx, task, spec, doc, stratum):
        recs = upstream_by_doc(spec["from_runs"], task["id"], getattr(ctx, "mode", None)).get(doc["id"])
        if not recs:
            return None
        rec = recs[ctx.rng(task["id"], "reverify", doc["id"]).randrange(len(recs))]
        if (rec.get("target") or {}).get("verifier") is None:
            return None
        return make_instance(task_id=task["id"], parameters=dict(rec["parameters"]), input=rec["input"],
                             sources=[dict(s) for s in rec["sources"]], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"], "first_verifier": first_verdict(rec)},
                             derived=[dict(d) for d in rec.get("derived") or []])


def _first(inst: dict) -> dict:
    return inst["strata"]["first_verifier"]


def _model_problems(rec: dict) -> list[str]:
    first = _first(rec).get("model")
    second = (rec.get("generation") or {}).get("model")
    return [f"the second verifier is the first verifier's model ({second})"] if first and first == second else []


class ClaimReverifier(ClaimVerifier):
    """sem.claim_verify: the blind verdict of a second model; kept only when it equals the first."""
    name = "claim_reverifier"
    version = VERSION
    checks = ("valid JSON with a known verdict; supported/refuted quotes found verbatim in the named passage",
              "the verdict equals the first verifier's (another model); otherwise the record is skipped",
              "the second verifier is another model than the first")
    limitations = ("two-model agreement removes items either model judges otherwise, including hard valid ones",
                   "errors both models share remain")

    def check_spec(self, task, spec):
        super(ClaimVerifier, self).check_spec(task, spec)

    def combine(self, inst, values):
        first, got = _first(inst), values["main"]["verdict"]
        if got != first["verdict"]:
            raise Skip(f"verifiers disagree: first {first['verdict']}, second {got}")
        return {"verdict": VERDICTS[got], "label_set": list(VERDICTS.values()), "evidence": first["evidence"],
                "construction": _construction(inst, "claim"), "verifier": first["verdict"],
                "second_verifier": got, "second_evidence": values["main"]["evidence"]}

    def validate(self, rec, target):
        p = _model_problems(rec)
        first = _first(rec)
        if not (target["verdict"] == VERDICTS.get(target.get("verifier")) == VERDICTS.get(target.get("second_verifier"))):
            p.append("the verdict is not the one both verifiers gave")
        if target.get("verifier") != first["verdict"] or target.get("evidence") != first["evidence"]:
            p.append("the first verdict or evidence is not the upstream record's")
        if target.get("construction") != _construction(rec, "claim"):
            p.append("the recorded construction is not the instance's")
        if (target["verdict"] == VERDICTS["not_enough_info"]) != (not target["evidence"]):
            p.append("evidence must be given exactly for supported and refuted")
        return p


class NliReverifier(NliVerifier):
    """sem.nli: the blind label of a second model; kept only when it equals the first."""
    name = "nli_reverifier"
    version = VERSION
    checks = ("valid JSON with a known label",
              "the label equals the first verifier's (another model); otherwise the record is skipped",
              "the second verifier is another model than the first")
    limitations = ClaimReverifier.limitations

    def check_spec(self, task, spec):
        super(NliVerifier, self).check_spec(task, spec)

    def combine(self, inst, values):
        first, got = _first(inst), values["main"]
        if got != first["verdict"]:
            raise Skip(f"verifiers disagree: first {first['verdict']}, second {got}")
        return {"labels": [NLI_LABELS[got]], "label_set": list(NLI_LABELS.values()),
                "construction": _construction(inst, "hypothesis"), "verifier": first["verdict"],
                "second_verifier": got}

    def validate(self, rec, target):
        p = _model_problems(rec)
        if not (target["labels"] == [NLI_LABELS.get(target.get("verifier"))]
                == [NLI_LABELS.get(target.get("second_verifier"))]):
            p.append("the label is not the one both verifiers gave")
        if target.get("verifier") != _first(rec)["verdict"]:
            p.append("the first label is not the upstream record's")
        if target.get("construction") != _construction(rec, "hypothesis"):
            p.append("the recorded construction is not the instance's")
        return p


SAMPLERS = [Reverify()]
GENERATORS = [ClaimReverifier, NliReverifier]
TASKS: dict = {}
