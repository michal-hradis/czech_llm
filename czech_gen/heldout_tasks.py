"""Held-out compositions (#107): evaluation routes only, never training data (czech_gen.heldout).

Both compositions are in variation.yaml#heldout.compositions. Their records come only from a run
with `purpose: heldout_evaluation` over the validation split; export, presentation and training
refuse them. Their components (ext.ner, corr.ocr_correct, tr.translate) are trained separately.

comp.ocr_extract_normalize, normalization ocr_only, synthetic input kind
    From an accepted ext.ner record (spans annotated by the teacher on the clean passage; silver):
    the passage is corrupted with the OCR noise model of corr.ocr_correct (transform `ocr_noise`,
    recomputed by validation), and every entity span is projected to the noisy text through a
    character alignment (rapidfuzz Levenshtein opcodes) of the clean and noisy passage. The target
    records are the noisy span (`text`, verbatim, anchored in the input), the clean span
    (`opraveno`) and the type. Projection rule: a boundary maps through the alignment, inserted
    characters at a boundary are left out, and a boundary that falls on a changed word is widened
    to the whole noisy word (letters and digits); the projection is accepted only if the noisy span
    maps back to exactly the clean span, else the instance is skipped (the catalogue's "skip
    ambiguous projections", e.g. a name merged with the next word). Constructions (strata
    `construction`): `corrupted` (at least one entity changed), `clean_names` (entities, none
    changed, the noise elsewhere; `clean_name_share`, default 0.3) and `no_entity` (an ext.ner
    record without entities). Several noise seeds are tried per record for the wanted construction.
    Repeated (text, opraveno, typ) records are listed once, at the first occurrence.
    Deferred: input kind aligned_real (real OCR aligned to a transcription: NER would have to be
    annotated on the transcription and projected through aligned_target), normalization base_form
    (could reuse the #52 tool lemmas for the lemma-agreement check) and label_set subset.
"""

from __future__ import annotations

from rapidfuzz.distance import Levenshtein

from czech_bench import corrupt
from czech_bench.text import looks_clean

from .det.common import changed_word_ratio, clean_kind, main_text, seed_of
from .det.correction import _clean_transcription
from .interfaces import LocalGenerator, Reject, Sampler
from .sample import SpecError
from .schema import make_instance
from .transforms import apply as apply_transform

VERSION = "1"
NOISE_LEVELS = {"light": 1, "medium": 2}
SEED_TRIES = 8
OCR_FIELDS = {"text": {"type": "str", "verbatim": True, "in": "text"}, "opraveno": {"type": "str"},
              "typ": {"type": "enum", "enum": ["osoba", "místo", "organizace", "událost", "datum", "dílo", "produkt"]}}


# ----------------------------------------------------------------------------- span projection

def _inverse(ops: list[tuple]) -> list[tuple]:
    swap = {"insert": "delete", "delete": "insert"}
    return [(swap.get(t, t), j1, j2, i1, i2) for t, i1, i2, j1, j2 in ops]


def _opcodes(a: str, b: str) -> list[tuple]:
    return [(o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end) for o in Levenshtein.opcodes(a, b)]


def _map_start(ops, p: int, n_src: int, n_dst: int) -> int:
    """The destination position of a span start: after any insertion at p."""
    if p >= n_src:
        return n_dst
    for t, i1, i2, j1, j2 in ops:
        if i1 <= p < i2:
            return j1 + (p - i1) if t == "equal" else j1
    return n_dst


def _map_end(ops, p: int) -> int:
    """The destination position of a span end: before any insertion at p."""
    if p <= 0:
        return 0
    for t, i1, i2, j1, j2 in ops:
        if i1 < p <= i2:
            return j1 + (p - i1) if t == "equal" else j2
    return 0


def _touched(ops, p: int) -> bool:
    """A changed character (or an insertion) right at or next to position p."""
    return any(t != "equal" and i1 - 1 <= p <= i2 for t, i1, i2, _, _ in ops)


def project(clean: str, noisy: str, a: int, b: int, ops: list[tuple] | None = None) -> tuple[int, int] | None:
    """The noisy span of the clean span [a, b), or None when the projection is ambiguous."""
    ops = ops if ops is not None else _opcodes(clean, noisy)
    s, e = _map_start(ops, a, len(clean), len(noisy)), _map_end(ops, b)
    if _touched(ops, a):
        while s > 0 and noisy[s - 1].isalnum():
            s -= 1
    if _touched(ops, b):
        while e < len(noisy) and noisy[e].isalnum():
            e += 1
    if not 0 <= s < e <= len(noisy) or noisy[s].isspace() or noisy[e - 1].isspace():
        return None
    inv = _inverse(ops)
    if (_map_start(inv, s, len(noisy), len(clean)), _map_end(inv, e)) != (a, b):
        return None
    return s, e


def project_all(clean: str, noisy: str, spans: list[dict]) -> list[dict] | None:
    """Every span projected ({start, end} noisy, clean_start/clean_end, label), None if any is
    ambiguous or two projections overlap."""
    ops = _opcodes(clean, noisy)
    out = []
    for sp in spans:
        pr = project(clean, noisy, sp["start"], sp["end"], ops)
        if pr is None:
            return None
        out.append({"start": pr[0], "end": pr[1], "clean_start": sp["start"], "clean_end": sp["end"],
                    "label": sp["label"]})
    out.sort(key=lambda x: x["start"])
    if any(x["end"] > y["start"] for x, y in zip(out, out[1:])):
        return None
    return out


def ocr_records(clean: str, noisy: str, spans: list[dict]) -> dict:
    """The comp.ocr_extract_normalize target of projected spans (repeated triples once)."""
    recs, kept, seen = [], [], set()
    for p in sorted(spans, key=lambda x: x["start"]):
        r = {"text": noisy[p["start"]:p["end"]], "opraveno": clean[p["clean_start"]:p["clean_end"]], "typ": p["label"]}
        key = (r["text"], r["opraveno"], r["typ"])
        if key in seen:
            continue
        seen.add(key)
        recs.append(r)
        kept.append({"start": p["start"], "end": p["end"]})
    return {"fields": OCR_FIELDS, "records": recs, "spans": kept}


# ----------------------------------------------------------------------------- comp.ocr_extract_normalize

def _clean_ner(rec: dict) -> list[dict] | None:
    """The entity spans of an accepted ext.ner record over an extracted (unchanged) passage, all
    seven types, outermost spans only; None if the record is unsuitable."""
    p, t = rec["parameters"], rec.get("target") or {}
    if rec["task_id"] != "ext.ner" or p.get("label_set", "all") != "all" or t.get("allow_nested"):
        return None
    if any(d.get("field") == "text" for d in rec.get("derived") or []):
        return None                        # the passage itself was transformed: not a clean text
    return [{"start": s["start"], "end": s["end"], "label": s["label"]} for s in t.get("spans") or []]


class OcrEntitiesFromNer(Sampler):
    """comp.ocr_extract_normalize from an accepted ext.ner record: its passage with synthetic OCR
    noise (spec `noise_levels`, default light 1 : medium 2), its entities projected to the noisy
    text. Only clean passages (edited text or a transcription, as the corr.ocr_correct synthetic
    route). Construction `clean_names` in `clean_name_share` (default 0.3) of the records with
    entities, else `corrupted`; `no_entity` for a record without entities."""
    name = "ocr_entities_from_ner"
    version = VERSION

    def check_spec(self, task, spec):
        if spec.get("from_task") != "ext.ner":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: ext.ner")
        bad = set(spec.get("noise_levels") or {}) - set(corrupt.NOISE_LEVELS)
        if bad:
            raise SpecError(f"{task['id']}: unknown noise levels {sorted(bad)} (known: {list(corrupt.NOISE_LEVELS)})")

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid, rid = task["id"], rec["record_id"]
        spans = _clean_ner(rec)
        if spans is None:
            return None
        main = next(s for s in rec["sources"] if s["role"] == "main")
        doc = ctx.pool.get(main["doc_id"])
        clean = rec["input"]["text"]
        if doc["text"][main["start"]:main["end"]] != clean:
            return None
        if (clean_kind(doc) is None and not _clean_transcription(doc)) or not looks_clean(clean):
            return None                    # synthetic noise only on clean text (as corr.ocr_correct)
        if not spans:
            construction = "no_entity"
        else:
            construction = "clean_names" if ctx.u(tid, "clean", rid) < float(spec.get("clean_name_share", 0.3)) \
                else "corrupted"
        weights = spec.get("noise_levels") or NOISE_LEVELS
        level = ctx.rng(tid, "noise", rid).choices(list(weights), list(weights.values()))[0]
        for k in range(SEED_TRIES):
            tp = {"cer": corrupt.NOISE_LEVELS[level], "seed": seed_of(ctx, tid, "ocr", rid, k)}
            noisy = apply_transform("ocr_noise", clean, tp)
            if noisy == clean or changed_word_ratio(noisy, clean) > 0.3:
                continue
            proj = project_all(clean, noisy, spans)
            if proj is None:
                continue
            changed = sum(noisy[p["start"]:p["end"]] != clean[p["clean_start"]:p["clean_end"]] for p in proj)
            if (construction == "corrupted") != (changed > 0) and construction != "no_entity":
                continue
            params = ctx.parameters(task, spec, doc, normalization="ocr_only", label_set="all")
            return make_instance(
                task_id=tid, parameters=params, input={"text": noisy}, sources=[main], sampler=self.info(),
                seed=ctx.seed,
                derived=[{"field": "text", "kind": "transform", "transform": "ocr_noise", "params": tp}],
                strata={**stratum, "from_record": rid, "construction": construction, "noise_level": level,
                        "input_kind": "synthetic", "entities": spans, "heldout_composition": True,
                        "upstream": {"task_id": "ext.ner", "record_id": rid,
                                     "generator": rec["generation"].get("generator"),
                                     "model": rec["generation"].get("model")}})
        return None


class OcrEntitiesProjection(LocalGenerator):
    """The records of the projected entities (deterministic given the ext.ner spans stored with
    the instance and the recorded noise). Silver: the entities are the NER teacher's."""
    name = "ocr_entities_projection"
    version = VERSION
    method = "deterministic"
    SUPPORTED = {"normalization": ("ocr_only",), "label_set": ("all",)}
    tools = {"align": "rapidfuzz Levenshtein.opcodes (character alignment of clean and noisy text)",
             "ocr_noise_model": "czech_bench.corrupt.ocr_noise (OCR_CONFUSIONS)"}

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def generation_for(self, inst):
        return {**self.generation(), "upstream": (inst.get("strata") or {}).get("upstream")}

    def target(self, inst):
        st = inst.get("strata") or {}
        if not st.get("heldout_composition") or "entities" not in st:
            raise Reject("not a held-out OCR composition instance (no stored entities)")
        clean, noisy = main_text(self.pool, inst), inst["input"]["text"]
        proj = project_all(clean, noisy, st["entities"])
        if proj is None:
            raise Reject("an entity span does not project unambiguously to the OCR text")
        return ocr_records(clean, noisy, proj)

    def validate(self, rec, target):
        p = []
        noisy, st = rec["input"]["text"], rec.get("strata") or {}
        recs, spans = target["records"], target.get("spans") or []
        if len(recs) != len(spans):
            p.append("one span per record")
        for r, s in zip(recs, spans):
            if noisy[s["start"]:s["end"]] != r["text"]:
                p.append(f"{r['text']!r} is not its span of the OCR input")
        changed = sum(r["text"] != r["opraveno"] for r in recs)
        want = st.get("construction")
        if want == "no_entity" and recs:
            p.append("construction no_entity, but entities")
        if want == "corrupted" and not changed:
            p.append("construction corrupted, but no entity is changed")
        if want == "clean_names" and (changed or not recs):
            p.append("construction clean_names, but an entity is changed (or none listed)")
        return p


SAMPLERS = {s.name: s for s in (OcrEntitiesFromNer(),)}
GENERATORS = {g.name: g for g in (OcrEntitiesProjection,)}
