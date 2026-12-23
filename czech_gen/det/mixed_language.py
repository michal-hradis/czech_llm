"""Mixed-language identification by synthetic insertion (#14): ext.language_spans.

A clean Czech passage (3-7 sentences of one paragraph) gets 0-2 runs of 1-2 sentences in another
language inserted at sentence boundaries. The foreign sentences come from accepted teacher
translations of other Czech passages (`from_task: tr.translate`, directions cs-en / cs-de /
cs-sk), so their language is known by construction: the teacher was asked to write that
language, and the run must also read as that language to a stop-word profile
(czech_corpus.utils.language_scores) rather than as Czech. The target is the inserted runs as
spans labelled with the language; Czech is the base and is not marked. With 0 runs the passage
is unchanged and the answer is empty.

The base passage comes from another document than the translated one (same split, period,
genre and text origin, another component), so the foreign sentences never translate their
neighbours. The record names the upstream translation (record, generator, model): the foreign
wording is the teacher's (silver), the spans and labels are exact.

Not covered: real mixed documents (semANT language tags are per document, not per span, and are
not used as gold), words or phrases switched inside a sentence, Latin and Polish (no reliable
check here), more than one foreign language per passage.
"""

from __future__ import annotations

from czech_bench.text import letter_ratio, looks_clean, split_sentences, words
from czech_corpus.utils import language_scores

from ..interfaces import LocalGenerator, Reject, Sampler
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import configured_values, words_ok
from .segmentation import TEXT_ORIGINS_WITH_SENTENCES, _distractor_index, sentence_runs

VERSION = "1"
LANGS = {"en": "angličtina", "de": "němčina", "sk": "slovenština"}
LABEL_SET = ["angličtina", "němčina", "slovenština"]
BASE_SENTENCES = (3, 7)
ITEM_WORDS = (4, 40)
MARGIN = 0.05                  # the run's own-language score must beat its Czech score by this much


def reads_as(text: str, lang: str) -> bool:
    """The stop-word profile of `text` names `lang` (best score, ahead of Czech by MARGIN)."""
    s = language_scores(text)
    if not s or lang not in s:
        return False
    best = max(s, key=s.get)
    return best == lang and s[lang] - s.get("cs", 0.0) >= MARGIN


def foreign_runs(text: str, lang: str, k: int, rng) -> list[str] | None:
    """k distinct runs of 1-2 consecutive sentences of a translation, each one line, mostly letters,
    reading as `lang`; None if there are not enough."""
    sents = [s.strip() for s in split_sentences(" ".join(text.split()))]
    good = [s for s in sents if ITEM_WORDS[0] <= len(words(s)) <= ITEM_WORDS[1] and letter_ratio(s) >= 0.75]
    cands = []
    for i, s in enumerate(good):
        cands.append(s)
        if i + 1 < len(good):
            cands.append(s + " " + good[i + 1])
    cands = [c for c in cands if reads_as(c, lang)]
    rng.shuffle(cands)
    out = []
    for c in cands:
        if all(c not in o and o not in c for o in out):
            out.append(c)
        if len(out) == k:
            return out
    return None if k else []


class MixedFromTranslations(Sampler):
    """ext.language_spans from accepted tr.translate records (spec `from_task: tr.translate`)."""
    name = "mixed_language_from_translations"
    version = VERSION

    def check_spec(self, task, spec):
        if spec.get("from_task") != "tr.translate":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: tr.translate")
        bad = [v for v in configured_values(spec, "n_runs") or [] if int(v) not in (0, 1, 2)]
        if bad:
            raise SpecError(f"{task['id']}: n_runs {bad} not in 0-2")

    def make_derived(self, ctx, task, spec, rec, stratum):
        src, _, lang = (rec.get("parameters") or {}).get("direction", "").partition("-")
        if src != "cs" or lang not in LANGS:
            return None
        up_main = next((s for s in rec["sources"] if s["role"] == "main"), None)
        up_doc = ctx.pool.get(up_main["doc_id"]) if up_main else None
        if up_doc is None:
            return None
        tid = task["id"]
        rng = ctx.rng(tid, "mix", rec["record_id"])
        # the base: a clean Czech passage of another component of the same kind
        cands = _distractor_index(ctx.pool).get((up_doc.get("period"), up_doc.get("genre"), up_doc["text_origin"]), [])
        base = span = None
        for _ in range(12):
            if not cands:
                return None
            d = cands[rng.randrange(len(cands))]
            if d["component"] == up_doc["component"] or d["text_origin"] not in TEXT_ORIGINS_WITH_SENTENCES:
                continue
            runs = sentence_runs(d["text"], rng.randint(*BASE_SENTENCES), ITEM_WORDS)
            if not runs:
                continue
            run = runs[rng.randrange(len(runs))]
            t = d["text"][run[0][0]:run[-1][1]]
            if ctx.text_ok(t, spec) and looks_clean(t):
                base, span = d, run
                break
        if base is None:
            return None
        params = ctx.parameters(task, spec, base)
        k = int(params.get("n_runs", 1))
        allowed = configured_values(spec, "language")
        if allowed is not None and lang not in allowed:
            return None
        params["language"] = lang
        ins = foreign_runs(rec["target"]["text"], lang, k, rng)
        if ins is None:
            return None
        a0 = span[0][0]
        text = base["text"][a0:span[-1][1]]
        # insertion points: before a sentence (0..n-1) or after the last one (n); distinct
        gaps = sorted(rng.sample(range(len(span) + 1), k))
        edits = []
        for g, run_text in zip(gaps, ins):
            if g < len(span):
                pos = span[g][0] - a0
                edits.append([pos, pos, run_text + " ", LANGS[lang]])
            else:
                pos = span[-1][1] - a0
                edits.append([pos, pos, " " + run_text, LANGS[lang]])
        recipe = {"from_record": rec["record_id"], "language": lang,
                  "generator": (rec.get("generation") or {}).get("generator"),
                  "generator_version": (rec.get("generation") or {}).get("generator_version"),
                  "model": (rec.get("generation") or {}).get("model")}
        derived = [{"field": "text", "kind": "transform", "transform": "replace_spans",
                    "params": {"edits": edits, "recipe": recipe}}]
        inp = apply_transform("replace_spans", text, derived[0]["params"])
        if not words_ok([inp], spec):
            return None
        sources = [source_ref(base, (a0, span[-1][1]), "main", "text"),
                   source_ref(up_doc, (up_main["start"], up_main["end"]), "reference", "translated")]
        return make_instance(task_id=tid, parameters=params, input={"text": inp}, sources=sources,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"]})


def inserted_spans(instance: dict) -> list[dict]:
    """The inserted runs as spans of the input (offsets after the insertions before them)."""
    d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
    if d is None or d.get("transform") != "replace_spans":
        raise Reject("the input is not a recorded insertion")
    out, shift = [], 0
    for s, e, rep, label in sorted(d["params"]["edits"], key=lambda x: x[0]):
        if s != e:
            raise Reject("an edit replaces text instead of inserting it")
        body = rep.strip()
        a = s + shift + (len(rep) - len(rep.lstrip()))
        out.append({"start": a, "end": a + len(body), "label": label})
        shift += len(rep)
    return out


class LanguageSpans(LocalGenerator):
    """The inserted foreign runs, labelled with their language; the record names the upstream
    translation (its wording is the teacher's)."""
    name = "language_spans"
    version = VERSION
    method = "deterministic"

    def generation_for(self, inst):
        d = next((d for d in inst.get("derived") or [] if d["field"] == "text"), None)
        r = ((d or {}).get("params") or {}).get("recipe") or {}
        return {**self.generation(), "upstream": {"task_id": "tr.translate", "record_id": r.get("from_record"),
                                                  "generator": r.get("generator"),
                                                  "generator_version": r.get("generator_version"),
                                                  "model": r.get("model"), "quality": "silver"}}

    def target(self, inst):
        text = inst["input"]["text"]
        spans = [{"text": text[s["start"]:s["end"]], **s} for s in inserted_spans(inst)]
        return {"spans": spans, "label_set": LABEL_SET}

    def validate(self, rec, target):
        p = []
        text, spans = rec["input"]["text"], target["spans"]
        lang = rec["parameters"].get("language")
        if len(spans) != int(rec["parameters"].get("n_runs", 1)):
            p.append("the number of foreign runs differs from n_runs")
        for s in spans:
            run = text[s["start"]:s["end"]]
            if s["label"] != LANGS.get(lang):
                p.append(f"label {s['label']!r} is not the language of the inserted text")
            if not reads_as(run, lang):
                p.append(f"an inserted run does not read as {lang}")
            if run != run.strip() or "\n" in run:
                p.append("an inserted run has surrounding whitespace or a line break")
        ends = sorted((s["start"], s["end"]) for s in spans)
        if any(b[0] <= a[1] for a, b in zip(ends, ends[1:])):
            p.append("two inserted runs touch or overlap")
        rest = "".join(text[a:b] for a, b in zip([0] + [e for _, e in ends], [s for s, _ in ends] + [len(text)]))
        s = language_scores(rest)
        if s and max(s, key=s.get) != "cs":
            p.append("the base passage does not read as Czech")
        return p


SAMPLERS = [MixedFromTranslations()]
GENERATORS = [LanguageSpans]
TASKS = {"ext.language_spans": ("mixed_language_from_translations", "language_spans")}
