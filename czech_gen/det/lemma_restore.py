"""Inverse lemmatization (#59): restore the surface text from its lemmas (`morph.text_restore`).

Both directions come from one annotation. `morph.text_restore` is derived (`from_task:
morph.lemmatize`) from accepted lemmatization records of the same run: the forward record's token
annotation (form, offsets, lemma, UPOS) is reused as it is, nothing is annotated again, and the
inverse instance names the record it was made from (`strata.from_record`). The input is the
original passage with lemmas written over the token spans (transform `replace_spans`, recomputed
by validation from the source span); the target is the original passage, a `text_edit` whose
edits turn each written lemma back into its form.

Variants (parameters):
* mode all_words: every word is replaced by its lemma (punctuation, whitespace and order kept;
  the same text as the forward task's lemmatized_text rendering).
* mode selected: 1-6 words are replaced by `[lemma]`; the rest of the passage is unchanged and
  must stay so. A share of the selected words (spec `unchanged_share`, default 0.1) are words
  that are their own lemma, so the right answer for them is no change (beyond the brackets).
* features given: the replaced words carry the inflectional features of their form,
  `[lemma | 4. pád, množné číslo]` (in all_words mode only the words that have such features are
  bracketed). The features are read from the same annotation (the UD treebank of the forward
  record), never guessed.

Annotation routes (`ROUTES`): the generator of the forward record decides the route, its
quality and whether features are available.
* UD gold (`ud_annotation`, the default catalogue route): manual lemmas and features of the UD
  treebanks (contemporary text and CAC).
* Teacher silver (`morph_teacher`, catalogue route `teacher_silver`): the teacher lemmas of #23 on
  general corpus passages, including historical transcriptions (the only route with historical
  text: UD has none). The teacher annotation has no features, so only the variants without
  features are made; OCR passages are not used (their surface would teach reproducing OCR
  errors). Records are silver (`generation.label_quality`), with the forward record's model in
  `generation.upstream`.
* Tool silver (`tool_annotation`, catalogue route `tool_silver`, #52): the UDPipe lemmas of
  general-corpus passages, with features from the same stored annotation (morph_tool.py); OCR
  passages are not used. Records are silver and name the tool and model in `generation.upstream`.
The route of an instance is the spec's (`route`), and only forward records of that route are
used. Records of an unregistered route give no instance.

Ambiguity: lemmas lose number, tense, negation, degree and sentence-initial capitals, so the
original is one valid reconstruction, not the only one; exact match with it is a diagnostic,
not a correctness test. The selected and feature-conditioned variants are more recoverable.
"""

from __future__ import annotations

import re

from czech_tasks.render import ud_names

from ..interfaces import LocalGenerator, Reject, Sampler, Skip
from ..schema import make_instance, source_ref
from .common import check_text_edit, configured_values, main_text
from .morphology import _tokens_in

VERSION = "1"

# the inflectional features shown with a lemma (UD names), in this order; gender and animacy of
# nouns are lexical (given by the lemma) and not shown for NOUN / PROPN; the case a preposition
# governs is not a form of it (s, v, na do not inflect) and is not shown for ADP
FEATURES = ["Case", "Number", "Gender", "Animacy", "Person", "Tense", "Mood", "VerbForm", "Voice", "Degree",
            "Polarity"]
LEXICAL = {"NOUN": {"Gender", "Animacy"}, "PROPN": {"Gender", "Animacy"}, "ADP": {"Case"}}
VERBFORM = {"Inf": "infinitiv", "Part": "příčestí", "Conv": "přechodník"}


def feature_label(feats: dict, upos: str) -> str:
    """Czech labels of the inflectional features of a form: "7. pád, množné číslo". Default
    values that do not distinguish forms (active voice, positive degree and polarity, finite
    verb form) are left out; a UD multi-value (Gender=Masc,Neut) is "rod mužský nebo střední"."""
    names = ud_names()

    def val(f, v):
        parts = [names[f]["values"].get(x) for x in v.split(",")]
        return None if None in parts else " nebo ".join(x.split(" (")[0] for x in parts)

    out = []
    for f in FEATURES:
        v = feats.get(f)
        if v is None or f in LEXICAL.get(upos, ()):
            continue
        if f == "VerbForm":
            label = VERBFORM.get(v)
        elif f == "Voice":
            label = "trpný rod" if v == "Pass" else None
        elif f == "Degree":
            label = val(f, v) if v in ("Cmp", "Sup") else None
        elif f == "Polarity":
            label = "zápor" if v == "Neg" else None
        else:
            label = val(f, v)
            if label is not None:
                label = {"Number": f"{label} číslo", "Gender": f"rod {label}", "Tense": f"čas {label}",
                         "Mood": f"způsob {label}"}.get(f, label)
        if label:
            out.append(label)
    return ", ".join(out)


# ----------------------------------------------------------------------------- annotation routes

def _ud_features(pool, rec: dict) -> list[dict] | None:
    """The UD features of the forward record's tokens, from the same treebank annotation."""
    main = next(s for s in rec["sources"] if s["role"] == "main")
    toks = _tokens_in(pool.get(main["doc_id"]), (main["start"], main["end"]))
    if toks is None or [(t["start"], t["end"]) for t in toks] != \
            [(t["start"], t["end"]) for t in rec["target"]["tokens"]]:
        return None
    return [t.get("feats") or {} for t in toks]


# forward generator -> route: quality of the lemmas, and where the features come from (None: the
# route has no features, the features variant is not made from it)
ROUTES = {"ud_annotation": {"route": "ud_gold", "quality": "gold", "features": _ud_features, "spec_route": None},
          "morph_teacher": {"route": "teacher_silver", "quality": "silver", "features": None,
                            "spec_route": "teacher_silver"}}


def annotation(pool, rec: dict, spec_route: str | None = None) -> dict | None:
    """The shared annotation of a forward record of the catalogue route `spec_route`: tokens
    (form, start, end, lemma, upos, feats when the route has them) relative to its input text,
    and its provenance."""
    gen = rec.get("generation") or {}
    route = ROUTES.get(gen.get("generator"))
    tokens = (rec.get("target") or {}).get("tokens")
    if route is None or route["spec_route"] != spec_route or not tokens or any(not t.get("lemma") for t in tokens):
        return None
    feats = route["features"](pool, rec) if route["features"] else None
    toks = [{**{k: t[k] for k in ("form", "start", "end", "lemma", "upos")}, **({"feats": f} if feats else {})}
            for t, f in zip(tokens, feats or [None] * len(tokens))]
    return {"tokens": toks, "has_features": feats is not None,
            "provenance": {"route": route["route"], "quality": route["quality"],
                           "lemma_convention": rec["parameters"].get("lemma_convention", "ud"),
                           "from_record": rec["record_id"], "generator": rec["generation"]["generator"],
                           "generator_version": gen.get("generator_version"),
                           **({"model": gen["model"]} if gen.get("model") else {}),
                           **({"tool": _tool_of(gen)} if _tool_of(gen) else {})}}


def _tool_of(gen: dict) -> str | None:
    """The annotation tool and model of a tool-route forward record (#52)."""
    t = (gen.get("tools") or {}).get("udpipe")
    return f"{t.get('tool')}, {t.get('model')} sha256:{t.get('model_sha256')}" if isinstance(t, dict) else None


def _word(t: dict) -> bool:
    return t["upos"] != "PUNCT" and bool(re.search(r"\w", t["form"]))


def _changed(t: dict) -> bool:
    return t["lemma"] != t["form"]


# ----------------------------------------------------------------------------- sampler

class TextRestoreFromLemmas(Sampler):
    """morph.text_restore from an accepted morph.lemmatize record (spec `from_task`): its passage
    with lemmas written over the words (all, or 1-6 selected and bracketed), optionally with the
    words' features."""
    name = "text_restore_from_lemmas"
    version = VERSION

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if spec.get("from_task") != "morph.lemmatize":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: morph.lemmatize")

    def make_derived(self, ctx, task, spec, rec, stratum):
        ann = annotation(ctx.pool, rec, spec.get("route"))
        if ann is None:
            return None
        main = next(s for s in rec["sources"] if s["role"] == "main")
        doc = ctx.pool.get(main["doc_id"])
        text = rec["input"]["text"]
        if "[" in text or "]" in text or "|" in text:
            return None                    # the markers must be unambiguous
        rng = ctx.rng(task["id"], "restore", rec["record_id"])
        params = ctx.parameters(task, spec, doc)
        params["lemma_convention"] = ann["provenance"]["lemma_convention"]
        params["period"] = rec["parameters"].get("period", "contemporary")
        allowed = configured_values(spec, "period")
        if allowed is not None and params["period"] not in allowed:
            return None
        feats = params.get("features", "none") == "given"
        if feats and not ann["has_features"]:
            return None
        toks = ann["tokens"]
        words = [k for k, t in enumerate(toks) if _word(t)]
        if params.get("mode") == "selected":
            want = int(params.get("n_selected") or rng.randint(1, 4))
            changed = [k for k in words if _changed(toks[k])]
            same = [k for k in words if not _changed(toks[k])]
            n_same = sum(rng.random() < float(spec.get("unchanged_share", 0.1)) for _ in range(want))
            n_same = min(n_same, len(same))
            if len(changed) < want - n_same:
                return None
            chosen = sorted(rng.sample(changed, want - n_same) + rng.sample(same, n_same))
            params["n_selected"] = want
            edits = [[toks[k]["start"], toks[k]["end"], self._mark(toks[k], feats)] for k in chosen]
        else:
            params.pop("n_selected", None)
            edits = []
            for k in words:
                t = toks[k]
                label = feature_label(t.get("feats") or {}, t["upos"]) if feats else ""
                if label:
                    edits.append([t["start"], t["end"], f"[{t['lemma']} | {label}]"])
                elif _changed(t):
                    edits.append([t["start"], t["end"], t["lemma"]])
            if not edits:
                return None                # the passage is its own lemmatization: nothing to restore
        if feats and not any("|" in e[2] for e in edits):
            return None
        recipe = {"annotation": ann["provenance"], "mode": params.get("mode"), "features": params.get("features")}
        derived = [{"field": "text", "kind": "transform", "transform": "replace_spans",
                    "params": {"edits": edits, "recipe": recipe}}]
        from ..transforms import apply
        inp = apply("replace_spans", text, derived[0]["params"])
        return make_instance(task_id=task["id"], parameters=params, input={"text": inp},
                             sources=[source_ref(doc, (main["start"], main["end"]), "main", "text")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"]})

    @staticmethod
    def _mark(t: dict, feats: bool) -> str:
        label = feature_label(t.get("feats") or {}, t["upos"]) if feats else ""
        return f"[{t['lemma']} | {label}]" if label else f"[{t['lemma']}]"


# ----------------------------------------------------------------------------- generator

class RestoreFromLemmas(LocalGenerator):
    """The original passage; one edit per written lemma (its input span -> the original form).
    The record names the forward record and its annotation route (`upstream`)."""
    name = "restore_from_lemmas"
    version = VERSION
    method = "annotation"

    def generation_for(self, inst):
        d = next((d for d in inst.get("derived") or [] if d["field"] == "text"), None)
        ann = ((d or {}).get("params") or {}).get("recipe", {}).get("annotation") or {}
        up = {"task_id": "morph.lemmatize", "record_id": ann.get("from_record"), "route": ann.get("route"),
              "quality": ann.get("quality"), "generator": ann.get("generator"),
              "generator_version": ann.get("generator_version")}
        if ann.get("model"):
            up["model"] = ann["model"]
        if ann.get("tool"):
            up["tool"] = ann["tool"]
        return {**self.generation(), "upstream": up}

    @staticmethod
    def _edits(inst) -> list:
        d = next((d for d in inst.get("derived") or [] if d["field"] == "text"), None)
        if d is None or d.get("transform") != "replace_spans":
            raise Reject("the input is not a recorded lemma replacement")
        return sorted(d["params"]["edits"], key=lambda e: e[0])

    def target(self, inst):
        original = main_text(self.pool, inst)
        out, shift = [], 0
        for s, e, rep, *_ in self._edits(inst):
            a = s + shift
            out.append({"start": a, "end": a + len(rep), "original": rep, "replacement": original[s:e]})
            shift += len(rep) - (e - s)
        return {"text": original, "edits": out}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target)
        mode = rec["parameters"].get("mode")
        edits = target["edits"]
        if mode == "selected":
            if len(edits) != rec["parameters"].get("n_selected"):
                p.append("the number of bracketed words is not n_selected")
            if any(not (e["original"].startswith("[") and e["original"].endswith("]")) for e in edits):
                p.append("a selected word is not bracketed")
        # outside the edits the input and the original are the same text (partial invariance is
        # implied by check_text_edit); every edit replaces one word by one form
        if any(re.search(r"\s", e["replacement"]) for e in edits):
            p.append("an edit restores more than one word")
        if rec["parameters"].get("features") == "given" and not any(" | " in e["original"] for e in edits):
            p.append("features=given, but no word carries its features")
        return p


class RestoreFromTeacherLemmas(RestoreFromLemmas):
    """The same projection of a teacher-silver forward record (catalogue route
    `teacher_silver`): silver, like the lemmas it inverts; no features variant."""
    name = "restore_from_teacher_lemmas"
    route = "teacher_silver"
    SUPPORTED = {"features": ("none",)}

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if (rec.get("generation") or {}).get("upstream", {}).get("route") != "teacher_silver":
            p.append("a teacher_silver record must invert a teacher-silver forward record")
        return p


SAMPLERS = [TextRestoreFromLemmas()]
GENERATORS = [RestoreFromLemmas, RestoreFromTeacherLemmas]
TASKS = {"morph.text_restore": ("text_restore_from_lemmas", "restore_from_lemmas")}
