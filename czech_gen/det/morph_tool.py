"""Tool-silver morphology (#52): the routes `tool_silver` of morph.lemmatize, morph.pos_tag,
morph.feature_identify, morph.text_restore, morph.word_extract and ext.lexical_match.

A general-corpus document (contemporary, historical transcriptions, corrected and raw OCR; never
a UD treebank document, which has manual annotation) is annotated once by UDPipe 1 and stored
(tool_annotation.py: aligned tokens, offsets, lemma, UPOS, features, dependencies, provenance and
convention). Every task here projects that one annotation: the samplers and generators are the
UD-treebank ones of morphology.py and ud_extract.py reading the stored tool annotation instead
of the treebank, and the inverse task (morph.text_restore, lemma_restore.py) reads the forward
record and the same stored features. Nothing is annotated twice.

The spec names the store (`annotation: {store: PATH}`, optional model, parse, window_chars,
seed; tool_annotation.store_of). A document not yet in the store is annotated when the sampler
first reads it, so a run needs no separate step; `czech-gen annotate` fills the store in
advance with several processes.

Differences from the UD route, all because the text is not a treebank:
* passages are prose sentences as the tool segments them that also look like sentences (a
  capital at the start, sentence punctuation at the end), without a blank line, a word broken
  over a line or a low share of letters, in Czech; single line breaks are kept in OCR and
  transcriptions (layout) and not used in born-digital text (a heading or list item the tool
  joined with the next sentence). Words selected for the questions have at least two letters. Sentences with a multiword token (abych, naň) or with several words in one
  whitespace token are not used, as in the UD route.
* the period parameter follows the document (contemporary up to 1945-1989, historical before);
  the lemma convention is `dictionary` (UDPipe gives modern lemmas where it knows the form; the
  three period lemmas of morphology.PERIOD_LEMMAS are mapped as in the UD route).
* the form ambiguity used to prefer hard words for feature_identify is that of all UD treebanks
  (a stand-in for MorfFlex), not of the document's treebank file.
* features are harmonized with the newer UD release of the treebanks (tool_annotation.harmonize:
  Polarity only on ADJ/ADV/VERB/AUX, Aspect=Imp on AUX); the tool often gives no aspect
  of a full verb, and feature_identify "all" is not made for such a verb (rejected record).
* labels are silver (`generation.label_quality`), and the record names the tool, the model and
  its sha256, the window rule and the store (`generation.tools.udpipe`).

Not done: a MorfFlex check of historical lemmas (the catalogue's acceptance rule for historical
UDPipe lemmas; MorfFlex is not installed), and a second tool.
"""

from __future__ import annotations

from collections import defaultdict

from czech_bench.text import letter_ratio

from ..interfaces import Reject
from ..sample import SpecError
from . import lemma_restore, ud
from .lemma_restore import RestoreFromLemmas
from .morphology import UdAnnotation, UdSentences, _tokens_in
from .tool_annotation import store_of
from .ud_extract import UdLexicalPassages, UdLexicalSpans, UdWordPassages, UdWordSpans

ROUTE = "tool_silver"
_AMBIGUITY: dict = {}


def ud_form_ambiguity() -> dict[str, int]:
    """form (lower case) -> number of distinct (UPOS, features) with which it occurs in all UD
    Czech treebanks (empty if they are not installed)."""
    if "all" not in _AMBIGUITY:
        seen = defaultdict(set)
        for path in sorted(ud.UD_DIR.glob("UD_Czech-*/*.conllu")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line[:1].isdigit():
                        c = line.split("\t")
                        if len(c) == 10 and "-" not in c[0] and "." not in c[0]:
                            seen[c[1].lower()].add((c[3], c[5]))
        _AMBIGUITY["all"] = {f: len(v) for f, v in seen.items()}
    return _AMBIGUITY["all"]


def _conf(spec: dict) -> dict:
    conf = spec.get("annotation")
    if not isinstance(conf, dict) or not conf.get("store"):
        raise SpecError(f"{spec.get('task_id')}: the tool_silver route needs annotation: {{store: PATH}} in the spec")
    return conf


class _ToolSource:
    """The sampler side: tool annotation (annotated on demand), prose passages of general text."""
    single_line = False

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        _conf(spec)
        if spec.get("route") != ROUTE:
            raise SpecError(f"{task['id']}: sampler {self.name} is the {ROUTE} route (route: {ROUTE})")

    def source(self, spec):
        store = store_of(_conf(spec))
        return lambda doc: None if doc.get("source") == "ud" else store.ensure(doc)

    def passage_ok(self, ctx, spec, doc, span) -> bool:
        from ..morph_teacher import LINE_HYPHEN, SENTENCE_LIKE      # (morph_teacher imports det)
        text = doc["text"][span[0]:span[1]]
        # a line break inside a sentence is layout in OCR and transcriptions; in born-digital
        # text it ends a heading or a list item, which the tool joins with the next sentence
        if "\n" in text and doc.get("text_origin") not in ("ocr", "ocr_corrected", "transcription"):
            return False
        return "\n\n" not in text and not LINE_HYPHEN.search(text) and bool(SENTENCE_LIKE.match(text)) \
            and letter_ratio(text) >= spec.get("min_letter_ratio", 0.6) and ctx.text_ok(text, {**spec, "max_chars": 10**6})


class _ToolTarget:
    """The generator side: the stored annotation (never annotated here), silver, with the tool's
    identity in the record."""
    route = ROUTE
    store = None

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        self.conf = dict(_conf(spec))
        self.store = store_of(self.conf)

    def source(self):
        if self.store is None:
            raise SpecError(f"generator {self.name}: no annotation store (check_spec was not called)")
        return self.store.sentences

    def generation(self):
        g = super().generation()
        tools = {k: v for k, v in (g.get("tools") or {}).items() if k != "ud_czech"}
        if self.store is not None:
            tools["udpipe"] = {**self.store.identity(), "store": str(self.conf["store"]),
                               **({"model_path": str(self.conf["model"])} if self.conf.get("model") else {})}
        return {**g, "tools": tools or None, "label_quality": "silver"}


class ToolSentences(_ToolSource, UdSentences):
    """morph.lemmatize / pos_tag / feature_identify passages from the tool annotation."""
    name = "tool_sentences"
    version = "1"
    min_word_len = 2                   # not "k" of an abbreviation, not a one-letter OCR fragment
    SUPPORTED = {"n_words": (1,), "period": ("contemporary", "historical"), "lemma_convention": ("dictionary",)}

    def ambiguity(self, doc):
        return ud_form_ambiguity()

    def period(self, doc):
        from ..morph_teacher import _period
        return _period(doc)


class ToolAnnotation(_ToolTarget, UdAnnotation):
    """The token annotation target from the stored tool annotation (silver)."""
    name = "tool_annotation"
    version = "1"
    SUPPORTED = {"lemma_convention": ("dictionary",)}

    def target(self, instance):
        t = super().target(instance)
        if instance["parameters"].get("features") == ["all"] and \
                any(t["tokens"][k]["upos"] == "VERB" and "Aspect" not in t["tokens"][k]["feats"]
                    for k in t.get("selected") or []):
            # the tool often gives no aspect of a full verb, which "all" includes in the treebanks
            raise Reject("features 'all' of a full verb without aspect from the tool")
        return t


class ToolWordPassages(_ToolSource, UdWordPassages):
    """morph.word_extract passages and criterion plans over the tool annotation."""
    name = "tool_word_passages"
    version = "1"


class ToolWordSpans(_ToolTarget, UdWordSpans):
    """The words the plan selects, by the tool annotation (silver)."""
    name = "tool_word_spans"
    version = "1"


class ToolLexicalPassages(_ToolSource, UdLexicalPassages):
    """ext.lexical_match any_form passages and plans over the tool lemmas."""
    name = "tool_lexical_passages"
    version = "1"


class ToolLexicalSpans(_ToolTarget, UdLexicalSpans):
    """Every form of the lemma by the tool lemmas (silver)."""
    name = "tool_lexical_spans"
    version = "1"


# ----------------------------------------------------------------------------- the inverse task

def _tool_features(pool, rec: dict) -> list[dict] | None:
    """The features of a tool-route forward record's tokens, from the same stored annotation."""
    conf = (((rec.get("generation") or {}).get("tools") or {}).get("udpipe") or {})
    if not conf.get("store"):
        return None
    store = store_of({"store": conf["store"], **_store_settings(conf)})
    main = next(s for s in rec["sources"] if s["role"] == "main")
    toks = _tokens_in(pool.get(main["doc_id"]), (main["start"], main["end"]), store.sentences)
    if toks is None or [(t["start"], t["end"]) for t in toks] != \
            [(t["start"], t["end"]) for t in rec["target"]["tokens"]]:
        return None
    return [t.get("feats") or {} for t in toks]


def _store_settings(identity: dict) -> dict:
    """The store settings recorded in a record's tool identity (store_of arguments)."""
    out = {k: identity[k] for k in ("parse", "window_chars", "seed") if k in identity}
    if identity.get("model_path"):
        out["model"] = identity["model_path"]
    return out


lemma_restore.ROUTES["tool_annotation"] = {"route": ROUTE, "quality": "silver", "features": _tool_features,
                                           "spec_route": ROUTE}


class RestoreFromToolLemmas(RestoreFromLemmas):
    """morph.text_restore from a tool-route morph.lemmatize record: silver, like the lemmas it
    inverts; features (given) from the same stored annotation. OCR passages are not used (the
    catalogue route's selection): the target would be the OCR text with its errors."""
    name = "restore_from_tool_lemmas"
    route = ROUTE

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if (rec.get("generation") or {}).get("upstream", {}).get("route") != ROUTE:
            p.append("a tool_silver record must invert a tool-silver forward record")
        return p


SAMPLERS = [ToolSentences(), ToolWordPassages(), ToolLexicalPassages()]
GENERATORS = [ToolAnnotation, ToolWordSpans, ToolLexicalSpans, RestoreFromToolLemmas]
TASKS = {}


# ----------------------------------------------------------------------------- annotate in advance

def prefill_documents(run, factor: float = 3.0, max_docs: int | None = None) -> dict:
    """store config (frozen) -> the documents the run's tool-route samplers will read first: per
    task, its candidates in the sampler's own seeded order (one per split component, as
    sample_task takes them), up to `factor` times each mixture cell's quota. Derived tasks
    (from_task) read no new documents."""
    from ..sample import SampleCtx, quotas, stratum_of
    ctx = SampleCtx(run.pool, run.cat, run.seed, run.mode)
    out: dict = {}
    for tid, spec in run.specs.items():
        if spec.get("route") != ROUTE or spec.get("from_task") or not isinstance(spec.get("annotation"), dict):
            continue
        key = tuple(sorted((k, str(v)) for k, v in spec["annotation"].items()))
        conf, docs = out.setdefault(key, (dict(spec["annotation"]), {}))
        want = {c: max(1, int(q * factor)) for c, q in quotas(spec["n"], spec.get("mixture")).items()}
        got: dict = {}
        per_comp: dict = {}
        order = sorted(run.pool.eligible(spec["select"]), key=lambda d: ctx.u(tid, "order", d["id"]))
        for d in order:
            if d.get("source") == "ud":
                continue
            if per_comp.get(d["component"], 0) >= spec["max_per_component"]:
                continue
            per_comp[d["component"]] = per_comp.get(d["component"], 0) + 1
            cell = stratum_of(d, spec.get("mixture"))
            if cell is None or got.get(cell, 0) >= want.get(cell, 0):
                continue
            got[cell] = got.get(cell, 0) + 1
            docs[d["id"]] = d
            if all(got.get(c, 0) >= k for c, k in want.items()):
                break
    result = {}
    for conf, docs in out.values():
        ds = list(docs.values())
        if max_docs is not None:
            ds = ds[:max_docs]
        result[conf["store"]] = (conf, ds)
    return result
