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

comp.translate_extracted, route teacher_items, mode cs_to_foreign (en / de)
    From an accepted ext.ner record (item_type entities: 1-2 of its entity types, dates excluded,
    named in Czech in the `item_type` input) or ext.keyphrases record (item_type keyphrases): the
    items are the distinct verbatim spans of the record, anchored in the unchanged passage. The
    teacher translates each item in its base form with the passage as context (silver; open
    teacher only, never WMT or benchmark data). With `empty_share` (default 0.08) the requested
    type is one the record has no entity of: the target is [] without a teacher call. Deferred:
    foreign_to_cs (no foreign-language source passages for it), reference names from Wikipedia
    interlanguage links, a judge or back-translation.
"""

from __future__ import annotations

from rapidfuzz.distance import Levenshtein

from czech_bench import corrupt
from czech_bench.text import looks_clean

from .answers import parse_json
from .det.common import changed_word_ratio, clean_kind, main_text, seed_of
from .det.correction import _clean_transcription
from .interfaces import LocalGenerator, Reject, Sampler, TeacherGenerator
from .sample import SpecError
from .schema import make_instance
from .teacher_ext.common import foreign_letters
from .teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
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


# ----------------------------------------------------------------------------- comp.translate_extracted

# ext.ner types offered as items (dates are formats, not translations) and their Czech wording
ITEM_TYPES_CS = {"osoba": "osoby", "místo": "místa", "organizace": "organizace", "událost": "události",
                 "dílo": "názvy děl", "produkt": "produkty"}
KEYPHRASES_CS = "klíčová slova a slovní spojení"
LANG_EN = {"en": "English", "de": "German"}
MAX_ITEMS = 8


def _items_of(text: str, spans: list[dict]) -> list[dict]:
    """Distinct item strings, each at its first occurrence, in text order."""
    out, seen = [], set()
    for s in sorted(spans, key=lambda x: x["start"]):
        t = text[s["start"]:s["end"]]
        if t in seen:
            continue
        seen.add(t)
        out.append({"start": s["start"], "end": s["end"], "label": s.get("label")})
    return out


class TranslateItemsFromExtraction(Sampler):
    """comp.translate_extracted (mode cs_to_foreign) from an accepted ext.ner record (item_type
    entities: 1-2 of its entity types, named in the `item_type` input; with `empty_share`, default
    0.08, a type the record has no entity of, so the answer is empty) or ext.keyphrases record
    (item_type keyphrases: its keyphrases). Items are the distinct verbatim strings of the record's
    spans, at most `max_items` (default 8)."""
    name = "translate_items_from_extraction"
    version = VERSION

    def check_spec(self, task, spec):
        ups = spec.get("from_task")
        ups = [ups] if isinstance(ups, str) else list(ups or [])
        if not ups or set(ups) - {"ext.ner", "ext.keyphrases"}:
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task ext.ner and/or ext.keyphrases")

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid, rid = task["id"], rec["record_id"]
        if any(d.get("field") == "text" for d in rec.get("derived") or []):
            return None                    # only an unchanged source passage
        main = next(s for s in rec["sources"] if s["role"] == "main")
        doc = ctx.pool.get(main["doc_id"])
        text = rec["input"]["text"]
        if doc["text"][main["start"]:main["end"]] != text:
            return None
        rng = ctx.rng(tid, "items", rid)
        mx = int(spec.get("max_items", MAX_ITEMS))
        t = rec["target"]
        if rec["task_id"] == "ext.ner":
            if rec["parameters"].get("label_set", "all") != "all" or t.get("allow_nested"):
                return None
            spans = [s for s in t["spans"] if s["label"] in ITEM_TYPES_CS]
            present = sorted({s["label"] for s in spans}, key=list(ITEM_TYPES_CS).index)
            absent = [x for x in ITEM_TYPES_CS if x not in present]
            # the empty construction needs a type the record has no entity of; a record with all
            # six types always gives a nonempty one
            if absent and (not present or ctx.u(tid, "empty", rid) < float(spec.get("empty_share", 0.08))):
                types, construction = [rng.choice(absent)], "empty"
            else:
                types = sorted(rng.sample(present, min(len(present), rng.randint(1, 2))), key=list(ITEM_TYPES_CS).index)
                construction = "items"
            items = _items_of(text, [s for s in spans if s["label"] in types])
            item_type, kind = " a ".join(ITEM_TYPES_CS[x] for x in types), "entities"
        elif rec["task_id"] == "ext.keyphrases":
            items = _items_of(text, [{**s, "label": None} for s in t["spans"]])
            item_type, kind, types, construction = KEYPHRASES_CS, "keyphrases", [], "items"
        else:
            return None
        if len(items) > mx or (construction == "items" and not items):
            return None
        params = ctx.parameters(task, spec, doc, mode="cs_to_foreign", item_type=kind)
        if params.get("target_language") not in LANG_EN:
            return None
        return make_instance(
            task_id=tid, parameters=params, input={"text": text, "item_type": item_type}, sources=[main],
            sampler=self.info(), seed=ctx.seed,
            derived=[{"field": "item_type", "kind": "given", "rule": f"translate_items:{kind}"}],
            strata={**stratum, "from_record": rid, "construction": construction, "types": types, "items": items,
                    "heldout_composition": True,
                    "upstream": {"task_id": rec["task_id"], "record_id": rid,
                                 "generator": rec["generation"].get("generator"),
                                 "model": rec["generation"].get("model")}})


TRANSLATE_ITEMS_PROMPT = """Below is a Czech text and a numbered list of {what} copied from it (each in the form it
has in the text, often inflected). Translate every listed item into {lang}, as the item would be
written on its own in an {lang} text (a list entry or a heading), using the Czech text as context
for its meaning.

Requirements:
- The translation of the item alone, in its base form: not the inflected Czech form, and no words
  of the sentence around it. Czech personal names stay in Czech spelling but in the nominative
  ("Tomáše Hrubého" -> "Tomáš Hrubý").
- Use the established {lang} name of a place, institution, event or work when one exists ("Praha"
  -> "Prague" in English, "Prag" in German); otherwise translate a descriptive name word by word,
  or keep a proper name that is not translated, in its Czech nominative.
- One translation for each item, without explanations or alternatives.

TEXT:
<<<
{text}
>>>

ITEMS:
{items}

JSON: {"translations": [{"id": 1, "preklad": "..."}]}"""
WHAT_EN = {"entities": "names", "keyphrases": "keywords and key phrases"}


class TranslateItemsTeacher(TeacherGenerator):
    """The translations of the listed items (silver). No request for an empty item list: the
    target is the empty list. Checks: every item id exactly once, a non-empty single-line
    translation of at most 3x the item's words + 3, no letters of another script."""
    name = "translate_items_teacher"
    version = VERSION
    prompt_version = "translate-items-1"
    max_output_tokens = 800
    route = "teacher_items"
    SUPPORTED = {"mode": ("cs_to_foreign",), "target_language": ("en", "de")}
    checks = ("every listed item translated exactly once (by id), non-empty, one line, at most 3x the item's "
              "words + 3, no letters of another script",
              "items are the distinct verbatim spans of the upstream ext.ner / ext.keyphrases record (anchored in "
              "the input); an empty item list gives [] without a teacher call")
    diagnostics = ("a translation identical to the Czech item (an untranslated name, or a missed translation)",)
    limitations = ("the items are the extraction teacher's (silver)", "translations are the teacher's: no "
                   "Wikipedia interlanguage titles, no alignment, no back-translation or judge",
                   "mode foreign_to_cs is not generated (no foreign-language source passages for it)")

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def generation_for(self, inst):
        return {**self.generation(), "upstream": (inst.get("strata") or {}).get("upstream")}

    def prompt_template(self):
        return TRANSLATE_ITEMS_PROMPT + repr(WHAT_EN) + repr(LANG_EN)

    def requests(self, inst):
        if not inst["strata"]["items"]:
            return {}                      # nothing to translate: the empty answer (combine)
        return {"main": self.request(inst)}

    def request(self, inst):
        text = inst["input"]["text"]
        items = "\n".join(f"{k}. {text[i['start']:i['end']]}" for k, i in enumerate(inst["strata"]["items"], 1))
        prompt = fill(TRANSLATE_ITEMS_PROMPT, what=WHAT_EN[inst["parameters"]["item_type"]],
                      lang=LANG_EN[inst["parameters"]["target_language"]], text=text, items=items)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def combine(self, inst, values):
        if not values:
            self.note("no teacher request: no item of the requested type, the target is empty")
            return self._target(inst, [])
        return values["main"]

    def _target(self, inst, translations: list[str]) -> dict:
        text, st = inst["input"]["text"], inst["strata"]
        with_type = len(st.get("types") or []) > 1
        fields = {"puvodni": {"type": "str", "verbatim": True, "in": "text", "label": "původní název"},
                  **({"typ": {"type": "enum", "enum": list(ITEM_TYPES_CS)}} if with_type else {}),
                  "preklad": {"type": "str", "label": "překlad"}}
        recs = [{"puvodni": text[i["start"]:i["end"]], **({"typ": i["label"]} if with_type else {}), "preklad": tr}
                for i, tr in zip(st["items"], translations)]
        return {"fields": fields, "records": recs,
                "spans": [{"start": i["start"], "end": i["end"]} for i in st["items"]]}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        tr = d.get("translations")
        if not isinstance(tr, list) or not all(isinstance(x, dict) for x in tr):
            raise Reject('"translations" must be a list of {"id", "preklad"} objects')
        text, items = inst["input"]["text"], inst["strata"]["items"]
        got: dict[int, str] = {}
        problems = []
        for x in tr:
            k, raw = x.get("id"), x.get("preklad")
            v = " ".join(raw.split()) if isinstance(raw, str) else ""
            if not isinstance(k, int) or not 1 <= k <= len(items):
                problems.append(f"unknown item id {k!r} (ids 1-{len(items)})")
            elif k in got:
                problems.append(f"item {k} is translated twice")
            elif not isinstance(raw, str):
                problems.append(f"the translation of item {k} must be a string")
            elif not v:
                problems.append(f"item {k} has an empty translation")
            else:
                got[k] = v
        missing = [k for k in range(1, len(items) + 1) if k not in got and not any(f"item {k} " in p for p in problems)]
        if missing:
            problems.append(f"items {missing} are not translated")
        for k, v in got.items():
            src = text[items[k - 1]["start"]:items[k - 1]["end"]]
            if len(v.split()) > 3 * len(src.split()) + 3:
                problems.append(f"the translation of item {k} is too long (translate the item only)")
            bad = foreign_letters(v, text)
            if bad:
                problems.append(f"the translation of item {k} has letters of another script: {''.join(bad)}")
            if v == src:
                self.note(f"diagnostic: item {k} is not changed by the translation ({src!r})")
        if problems:
            raise Reject("; ".join(problems))
        return self._target(inst, [got[k] for k in range(1, len(items) + 1)])

    def validate(self, rec, target):
        text, st = rec["input"]["text"], rec.get("strata") or {}
        p = []
        if len(target["records"]) != len(st.get("items") or []):
            p.append("one record per item")
        for r, s in zip(target["records"], target.get("spans") or []):
            if text[s["start"]:s["end"]] != r["puvodni"]:
                p.append(f"{r['puvodni']!r} is not its source span")
            if not r["preklad"].strip():
                p.append(f"empty translation of {r['puvodni']!r}")
        if (st.get("construction") == "empty") != (not target["records"]):
            p.append("an empty construction has no records, and only it")
        return p


SAMPLERS = {s.name: s for s in (OcrEntitiesFromNer(), TranslateItemsFromExtraction())}
GENERATORS = {g.name: g for g in (OcrEntitiesProjection, TranslateItemsTeacher)}
