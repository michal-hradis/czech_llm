"""Morphology from the UD Czech treebanks (#22): manual lemmas, UPOS and features.

The input is a verbatim span of 1-3 consecutive sentences of a UD document; the target tokens are
the treebank's annotation anchored to it. Selected words are verbatim token spans of the same
sentence (sources `words.k` / `word`). Only sentences without multiword tokens (abych, naň) whose
every whitespace token holds one UD word are used, so all renderings have the same units.

Not done here: historical text tagged by UDPipe and checked against MorfFlex (neither is
installed); form ambiguity therefore comes from the treebanks themselves (a form seen with
several feature sets), not from MorfFlex.
"""

from __future__ import annotations

import re
from collections import defaultdict

from czech_bench.cases import _one_word_per_token
from czech_tasks.render import anchor_tokens, ud_names

from ..interfaces import LocalGenerator, Reject
from ..sample import SpecError
from ..schema import make_instance, source_ref
from . import ud
from .common import DetSampler, configured_values

PERIOD_LEMMAS = {"býti": "být", "jest": "být", "kterýž": "který", "jenž": "jenž"}
# categorially ambiguous forms for pos_tag selected mode
AMBIGUOUS = {"že", "co", "jak", "to", "ten", "ta", "ty", "tu", "jsem", "jsi", "je", "jsou", "byl", "rád", "pak", "než",
             "jako", "což", "aby", "už", "ještě", "jen", "i", "a", "se", "si", "tak", "když", "kde", "kdy", "proto",
             "jeho", "její", "jejich", "který", "která", "které", "nic", "vše", "všechno", "jeden", "jedna"}
CASE_FEATS = ["Case", "Number", "Gender", "Animacy", "Person", "Tense", "Aspect", "Mood", "Voice", "Degree",
              "Polarity"]


def _usable(sent: dict) -> bool:
    return not sent["mwt"] and all(t["lemma"] and " " not in t["lemma"] and not t["lemma"].startswith("&")
                                   for t in sent["tokens"])


def _tokens_in(doc: dict, span: tuple[int, int], sentences=ud.sentences) -> list[dict] | None:
    """UD tokens of the sentences inside span, anchored to doc.text[span] (offsets relative to
    the span), or None if any sentence is unusable. `sentences`: the annotation (default the UD
    treebank of the document; the tool annotation of #52, tool_annotation.AnnotationStore)."""
    sents = [s for (a, b), s in (sentences(doc) or []) if a >= span[0] and b <= span[1]]
    if not sents or not all(_usable(s) for s in sents):
        return None
    text = doc["text"][span[0]:span[1]]
    try:
        toks = anchor_tokens([dict(t) for s in sents for t in s["tokens"]], text)
    except ValueError:
        return None
    if not _one_word_per_token(toks, text):
        return None
    return toks


_FORM_FEATS: dict = {}


def form_ambiguity(doc: dict) -> dict[str, int]:
    """form (lower case) -> number of distinct feature sets with which it occurs in the
    treebank file of the document (a stand-in for MorfFlex ambiguity)."""
    meta = doc["meta"]["ud"]
    key = (meta["treebank"], meta["file"])
    if key not in _FORM_FEATS:
        seen = defaultdict(set)
        for s in ud.read_conllu(ud.UD_DIR / meta["treebank"] / meta["file"]).values():
            for t in s["tokens"]:
                seen[t["form"].lower()].add((t["upos"], tuple(sorted(t["feats"].items()))))
        _FORM_FEATS[key] = {f: len(v) for f, v in seen.items()}
    return _FORM_FEATS[key]


class UdSentences(DetSampler):
    """1-3 consecutive usable UD sentences (spec `sentences`, default [1, 3]) within the length
    range, or with spec `length_bins` longer contiguous passages of one document (_passages),
    and for selected modes the words to ask about (each form unique in the input)."""
    name = "ud_sentences"
    version = "1"
    SUPPORTED = {"n_words": (1,), "period": ("contemporary",)}
    single_line = True                 # a passage of 1-3 sentences never crosses a line break
    min_word_len = 1                   # of a selected word

    # the annotation and its properties (the tool route, morph_tool.py, overrides them)
    def source(self, spec):
        return ud.sentences

    def ambiguity(self, doc: dict) -> dict[str, int]:
        return form_ambiguity(doc)

    def period(self, doc: dict) -> str:
        return "contemporary"

    def passage_ok(self, ctx, spec, doc, span) -> bool:
        return True

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        feats = configured_values(spec, "features")
        for v in feats or []:
            req = v if isinstance(v, list) else [v]
            if "all" in req and len(req) > 1:
                raise SpecError(f"{task['id']}: features 'all' cannot be combined with others: {req}")

    def make(self, ctx, task, spec, doc, stratum):
        sentences = self.source(spec)
        sents = sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        rng = ctx.rng(task["id"], "n", doc["id"])
        if spec.get("length_bins"):
            cands = self._passages(sents, spec, rng)
        else:
            n = rng.randint(*spec.get("sentences", [1, 3]))
            lo, hi = spec["length_words"]
            cands = []
            for k in range(len(sents) - n + 1):
                run = sents[k:k + n]
                if all(_usable(s) for _, s in run):
                    nw = sum(1 for _, s in run for t in s["tokens"] if t["upos"] != "PUNCT")
                    if lo <= nw <= hi and not (self.single_line and "\n" in doc["text"][run[0][0][0]:run[-1][0][1]]):
                        cands.append((run[0][0][0], run[-1][0][1]))
        rng.shuffle(cands)
        for span in [c for c in cands if self.passage_ok(ctx, spec, doc, c)][:5]:
            toks = _tokens_in(doc, span, sentences)
            if toks:
                inst = self._make(ctx, task, spec, doc, stratum, span, toks, rng)
                if inst:
                    return inst
        return None

    @staticmethod
    def _passages(sents, spec, rng) -> list[tuple[int, int]]:
        """Contiguous passages (spec `length_bins`, e.g. {"5-30": 2, "30-120": 2, "120-500": 1}):
        a length bin is drawn per document, then every run of consecutive usable sentences of
        the document whose word count (punctuation aside) is in the bin and in length_words; a
        run may cross paragraph breaks (kept as they are in the text). Sentences are never taken
        from different documents or out of order."""
        bins = spec["length_bins"]
        names = sorted(bins, key=lambda b: int(str(b).split("-")[0]))
        b = rng.choices(names, weights=[float(bins[x]) for x in names])[0]
        blo, bhi = (int(x) for x in str(b).split("-"))
        lo, hi = max(blo, spec["length_words"][0]), min(bhi, spec["length_words"][1])
        counts = [sum(1 for t in s["tokens"] if t["upos"] != "PUNCT") if _usable(s) else None for _, s in sents]
        cands = []
        for k in range(len(sents)):
            nw = 0
            for j in range(k, len(sents)):
                if counts[j] is None:
                    break
                nw += counts[j]
                if nw > hi:
                    break
                if nw >= lo:
                    cands.append((sents[k][0][0], sents[j][0][1]))
        return cands

    def _make(self, ctx, task, spec, doc, stratum, span, toks, rng):
        text = doc["text"][span[0]:span[1]]
        counts = defaultdict(int)
        for t in toks:
            counts[t["form"]] += 1
        unique = [k for k, t in enumerate(toks) if counts[t["form"]] == 1 and t["upos"] != "PUNCT"
                  and re.search(r"\w", t["form"]) and len(t["form"]) >= self.min_word_len]
        tid = task["id"]
        inp = {"text": text}
        sources = [source_ref(doc, span, "main", "text")]
        derived = []
        if tid == "morph.feature_identify":
            params = self.params(ctx, task, spec, doc)
            asked = params.get("features")     # configured (a list, or one feature), else drawn per word
            if asked is not None and not isinstance(asked, list):
                asked = [asked]
            amb = self.ambiguity(doc)
            if asked and asked != ["all"]:     # the word must carry every requested feature
                with_feats = [k for k in unique if set(asked) <= set(toks[k]["feats"])]
            else:
                with_feats = [k for k in unique if set(toks[k]["feats"]) & set(CASE_FEATS)]
            if not with_feats:
                return None
            hard = [k for k in with_feats if amb.get(toks[k]["form"].lower(), 0) >= 2]
            choose = hard if hard and rng.random() < 0.75 else with_feats
            k = choose[rng.randrange(len(choose))]
            feats = [f for f in CASE_FEATS if f in toks[k]["feats"]]
            if asked is not None:
                req = asked if asked == ["all"] else sorted(asked, key=CASE_FEATS.index)
            elif rng.random() < spec.get("all_share", 0.2):
                req = ["all"]
            else:
                req = sorted(rng.sample(feats, min(len(feats), rng.randint(1, 3))), key=CASE_FEATS.index)
            names = "všechny určitelné kategorie" if req == ["all"] else \
                ", ".join(ud_names()[f]["name"] for f in req)
            params["features"] = req
            t = toks[k]
            inp.update(word=t["form"], features=names)
            sources.append(source_ref(doc, (span[0] + t["start"], span[0] + t["end"]), "main", "word"))
            derived.append({"field": "features", "kind": "given", "rule": "ud_feature_names"})
        else:
            params = self.params(ctx, task, spec, doc, period=self.period(doc))
            if params is None:
                return None
            if params.get("mode") == "selected":
                if tid == "morph.lemmatize":
                    pref = [k for k in unique if toks[k]["lemma"].lower() != toks[k]["form"].lower()]
                else:
                    pref = [k for k in unique if toks[k]["form"].lower() in AMBIGUOUS or toks[k]["upos"] in ("DET", "AUX")]
                want = int(params.get("n_selected") or rng.randint(1, 4)) if tid == "morph.lemmatize" else 1
                pool_k = pref if len(pref) >= want else unique
                if len(pool_k) < want:
                    return None
                ks = sorted(rng.sample(pool_k, want))
                if tid == "morph.lemmatize":
                    params["n_selected"] = want
                inp["words"] = [toks[k]["form"] for k in ks]
                sources += [source_ref(doc, (span[0] + toks[k]["start"], span[0] + toks[k]["end"]), "main",
                                       f"words.{i}") for i, k in enumerate(ks)]
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)


class UdAnnotation(LocalGenerator):
    """Token annotation from the treebank: lemma + UPOS (lemmatize; dictionary convention maps
    period lemmas), UPOS (pos_tag), UPOS + the requested features of the selected word
    (feature_identify). `selected` = indices of the selected words."""
    name = "ud_annotation"
    version = "1"
    method = "annotation"
    tools = {"ud_czech": ud.version()}

    def source(self):
        return ud.sentences

    def target(self, instance):
        main = instance["sources"][0]
        doc = self.pool.get(main["doc_id"])
        toks = _tokens_in(doc, (main["start"], main["end"]), self.source())
        if toks is None:
            raise Reject("the UD annotation does not cover the input")
        tid, params = instance["task_id"], instance["parameters"]
        sel_spans = [(s["start"] - main["start"], s["end"] - main["start"]) for s in instance["sources"][1:]]
        by_span = {(t["start"], t["end"]): k for k, t in enumerate(toks)}
        selected = [by_span.get(sp) for sp in sel_spans]
        if None in selected:
            raise Reject("a selected word is not a UD token")
        out = []
        for k, t in enumerate(toks):
            x = {"start": t["start"], "end": t["end"], "form": t["form"], "upos": t["upos"]}
            if tid == "morph.lemmatize":
                lemma = t["lemma"]
                if params.get("lemma_convention") == "dictionary":
                    lemma = PERIOD_LEMMAS.get(lemma, lemma)
                x["lemma"] = lemma
            elif tid == "morph.feature_identify" and k in selected:
                req = params["features"]
                feats = [f for f in CASE_FEATS if f in t["feats"]] if req == ["all"] else req
                missing = [f for f in feats if f not in t["feats"]]
                if missing or not feats:
                    raise Reject(f"the word has no {missing or 'feature'} in UD")
                x["feats"] = {f: t["feats"][f] for f in feats}
            out.append(x)
        target = {"tokens": out}
        if selected:
            target["selected"] = selected
        return target

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        for t in target["tokens"]:
            if text[t["start"]:t["end"]] != t["form"]:
                p.append(f"token {t['form']!r} is not the input span")
                break
        if rec["task_id"] == "morph.lemmatize" and any(not t.get("lemma") for t in target["tokens"]):
            p.append("a token without a lemma")
        names = set(ud_names()["UPOS"]["values"])
        p += [f"UPOS {t['upos']} not in the UD inventory" for t in target["tokens"] if t["upos"] not in names]
        words = rec["input"].get("words") or ([rec["input"]["word"]] if "word" in rec["input"] else [])
        if [target["tokens"][k]["form"] for k in target.get("selected") or []] != words:
            p.append("the selected tokens are not the requested words")
        return p


SAMPLERS = [UdSentences()]
GENERATORS = [UdAnnotation]
TASKS = {"morph.lemmatize": ("ud_sentences", "ud_annotation"),
         "morph.pos_tag": ("ud_sentences", "ud_annotation"),
         "morph.feature_identify": ("ud_sentences", "ud_annotation")}
