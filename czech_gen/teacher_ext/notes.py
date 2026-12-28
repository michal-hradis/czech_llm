"""rw.expand_notes by reverse construction (#34): notes from the atomic claims of a passage, the
passage itself as the target.

The notes are the explicit claims of an accepted ext.atomic_claims record (#36, `claims_teacher`):
the teacher has decomposed the passage into standalone claims covering all its informative
content, so the passage is a text written from exactly these facts. No new teacher call is made;
the target is the original passage (verbatim), so it is fluent human text, and the record is
silver only in that its notes are the teacher's.

A passage is used only when the claims plausibly cover it: 3-10 explicit claims (inferred claims
are left out: the passage does not state them), every sentence of the passage states at least one
explicit claim, every digit group of the passage occurs in the notes, and the passage is
contemporary (claims are written in contemporary Czech, a historical original would not match
them). `ordered` = false shuffles the notes (seeded); `max_sentences` is the passage's own sentence
count (2-8), the passage is one paragraph (no line break), `target_style` follows the source genre (news / periodical -> news, encyclopedic ->
encyclopedic, administrative -> report, else neutral).

The pairing is approximate: the checks make it likely, not certain, that every fact of the passage
is in the notes; a missed claim leaves a detail of the target that the notes do not state.
"""

from __future__ import annotations

import random

from czech_bench.text import split_sentences
from czech_corpus.utils import stable_hash

from .. import units
from ..interfaces import Reject, Sampler
from ..rag.common import FromRecord
from ..schema import make_instance, source_ref
from ..teacher_tasks import _numbers

STYLE_OF_GENRE = {"news": "news", "periodical": "news", "encyclopedic": "encyclopedic", "administrative": "report"}
MIN_NOTES, MAX_NOTES = 3, 10


def _passage(ctx, rec):
    src = next((s for s in rec["sources"] if s["role"] == "main"), None)
    if src is None:
        return None
    doc = ctx.pool.get(src["doc_id"])
    return doc, src


def notes_of(rec: dict, ordered: bool, rng=None) -> list[str] | None:
    """The explicit claims of the record in passage order (shuffled by rng unless ordered), or
    None when they do not plausibly cover the passage (see the module docstring)."""
    ann = (rec.get("target") or {}).get("annotation") or {}
    text = rec["input"]["text"]
    claims = [c for c in ann.get("claims") or [] if c.get("explicit")]
    if not MIN_NOTES <= len(claims) <= MAX_NOTES:
        return None
    n_sent = len(units.sentence_spans(text))
    if {c["sentence"] for c in claims} != set(range(1, n_sent + 1)):
        return None                               # a sentence without a claim: the notes miss content
    notes = [c["claim"] for c in sorted(claims, key=lambda c: (c["sentence"], ann["claims"].index(c)))]
    have = set(n for c in notes for n in _numbers(c))
    if any(n not in have for n in _numbers(text)):
        return None
    if not ordered:
        rng.shuffle(notes)
        if len(notes) > 1 and notes == [c["claim"] for c in sorted(claims, key=lambda c: c["sentence"])]:
            notes = notes[1:] + notes[:1]          # a shuffle that changes nothing is not unordered
    return notes


class NotesFromClaims(Sampler):
    """rw.expand_notes from an accepted ext.atomic_claims record (spec `from_task`)."""
    name = "notes_from_claims"
    version = "1"

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if spec.get("from_task") != "ext.atomic_claims":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: ext.atomic_claims")

    def make_derived(self, ctx, task, spec, rec, stratum):
        if rec["parameters"].get("claim_types", "all") != "all":
            return None                           # facts_only drops opinion claims the passage states
        got = _passage(ctx, rec)
        if got is None:
            return None
        doc, src = got
        if doc.get("period") not in ("1990-2009", "2010+"):
            return None
        text = rec["input"]["text"]
        n_sent = len(split_sentences(text))
        if not 2 <= n_sent <= 8 or not 30 <= len(text.split()) <= 150:
            return None
        if "\n" in text.strip():
            return None                           # one paragraph (no heading, dateline or list)
        params = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "notes", rec["record_id"])
        notes = notes_of(rec, bool(params.get("ordered", True)), rng)
        if notes is None:
            return None
        params["max_sentences"] = n_sent
        params["target_style"] = STYLE_OF_GENRE.get(doc.get("genre"), "neutral")
        g = rec["generation"]
        derived = [{"field": "notes", "kind": "generated", "generator": g["generator"],
                    "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
                    "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
                    "record_id": rec["record_id"], "from": ["notes@context"],
                    "transform": {"rule": "explicit claims as '- ' lines", "ordered": params.get("ordered", True)}}]
        return make_instance(task_id=task["id"], parameters=params, input={"notes": render_notes(notes)},
                             sources=[source_ref(doc, (src["start"], src["end"]), "context", "notes@context")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"]})


def render_notes(notes: list[str]) -> str:
    return "\n".join(f"- {n}" for n in notes)


class ExpandNotesOriginal(FromRecord):
    """The passage the notes were taken from (the upstream record's input), verbatim."""
    name = "expand_notes_original"
    version = "2"           # 2: sentence counts by units.gate_sentences (#66)
    checks = ("the notes recompute from the upstream claims record (same claims, order, shuffle seed)",
              "the target is the upstream passage verbatim")

    def target(self, inst):
        up = self.upstream(inst)
        return {"text": up["input"]["text"]}

    def expected_input(self, inst, up):
        rng = random.Random(stable_hash(inst["seed"], inst["task_id"], "notes", up["record_id"]))
        notes = notes_of(up, bool(inst["parameters"].get("ordered", True)), rng)
        if notes is None:
            raise Reject("the claims no longer cover the passage")
        return {"notes": render_notes(notes)}

    def validate(self, rec, target):
        problems = super().validate(rec, target)
        if problems:
            return problems
        n = units.count_sentences(target["text"])
        if n > int(rec["parameters"].get("max_sentences") or n):
            problems.append(f"{n} sentences, max_sentences {rec['parameters']['max_sentences']}")
        return problems


SAMPLERS = [NotesFromClaims()]
GENERATORS = [ExpandNotesOriginal]
