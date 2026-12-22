"""OCR hypothesis selection and consolidation with known targets (#28).

Several synthetic OCR hypotheses of one clean historical passage, laid out as a printed column
(czech_gen.layout.column), are shown as items:

* corr.ocr_select       which hypothesis is the most accurate (lowest character error rate)
* corr.ocr_consolidate  the correct text, recoverable from the hypotheses

Each hypothesis is a recorded `ocr_variant` transform of the source span: explicit replacements in
column coordinates, chosen with the #4 OCR confusion model (czech_bench.corrupt.ocr_noise) applied
word by word. Hypotheses differ in severity; some errors are shared by several hypotheses (the same
engine confusion), some are concentrated in one damaged line, and a hypothesis may drop or repeat a
whole line. The display order is random. Synthetic hypotheses are told apart from real alternative
OCR outputs by input_kind (only `synthetic` is generated here).

Selection needs a unique best hypothesis by its error rate against the known source. The margin
is a difficulty parameter: `clear` (at least MARGIN_CHARS character edits and MARGIN_RATE of the
length) or `small` (any difference). The winner is defined by the known CER, which the student can
only estimate from the apparent quality of the text; ties are not generated.

Consolidation keeps a known coverage requirement: every character position of the correct column
(and every line boundary) is untouched in at least one hypothesis, checked on the recorded edits;
a dropped or repeated line always differs from its neighbours, so its position is known. Which
hypothesis is right at a given place is left to the student (majority, context).

`misreadings` sets the error forms: `any` (the confusion model's output, real words included,
as real OCR gives) or `nonwords` (an easy subset: no misreading is a word form of the pool
lexicon). A share of consolidation records (spec redundant_share) holds an already correct or a
repeated hypothesis, as real engines can agree.
"""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

from czech_bench import corrupt
from czech_bench.text import looks_clean, words

from ..interfaces import LocalGenerator, Reject
from ..layout import column
from ..schema import item_id, make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, blocks_window, clean_kind

TOKEN = re.compile(r"\S+")
WORDISH = re.compile(r"[^\W\d_]{2,}")
MARGIN_CHARS = 3
MARGIN_RATE = 0.01


def cer(hyp: str, ref: str) -> float:
    return Levenshtein.distance(hyp, ref) / max(1, len(ref))


def _core(tok: str) -> str:
    return re.sub(r"[^\w]", "", tok).lower()


def corrupt_token(tok: str, rng, lex: set[str] | None) -> str | None:
    """An OCR misreading of one token by the confusion model; never a known word form (a
    misreading that is a word would make the correct reading undecidable)."""
    for _ in range(8):
        out = corrupt.ocr_noise(tok, 0.25, rng)
        if out == tok or not out.strip() or "\n" in out:
            continue
        if lex is not None and any(_core(p) in lex for p in out.split() if _core(p) and _core(p) != _core(tok)):
            continue
        return out
    return None


def plan_hypotheses(base: str, k: int, rng, lex: set[str] | None, consolidate: bool) -> list[list] | None:
    """Replacement lists of k hypotheses (see below); lex: only non-word misreadings."""
    plans = _plan(base, k, rng, lex, consolidate)
    if plans is None or (consolidate and uncovered(base, plans)):
        return None
    return plans


def _plan(base: str, k: int, rng, lex: set[str] | None, consolidate: bool) -> list[list] | None:
    """Replacement lists [[start, end, replacement], ...] (column coordinates) of k hypotheses."""
    toks = [(m.start(), m.end(), m.group()) for m in TOKEN.finditer(base)]
    cand = [i for i, (_s, _e, t) in enumerate(toks) if WORDISH.search(t)]
    if len(cand) < 8:
        return None
    line_of = [base.count("\n", 0, s) for s, _e, _t in toks]
    lines = base.split("\n")
    readings: dict = {}        # shared tokens: one misreading for all hypotheses; others: per hypothesis

    def reading(i, h):
        key = i if i in shared_set else (i, h)
        if key not in readings:
            readings[key] = corrupt_token(toks[i][2], rng, lex)
        return readings[key]

    rates = sorted(rng.uniform(0.02, 0.2) for _ in range(k))
    rng.shuffle(rates)
    shared = rng.sample(cand, min(len(cand), max(1, len(cand) // 12)))
    shared_set = set(shared)
    wrong: list[set[int]] = []
    for h in range(k):
        n = max(1, round(rates[h] * len(cand)))
        chosen = {i for i in shared if rng.random() < 0.5}
        if rng.random() < 0.25:                         # a damaged line
            ln = rng.choice(sorted({line_of[i] for i in cand}))
            chosen |= {i for i in cand if line_of[i] == ln and rng.random() < 0.7}
        rest = [i for i in cand if i not in chosen]
        chosen |= set(rng.sample(rest, max(0, min(len(rest), n - len(chosen)))))
        wrong.append(chosen)
    dropped: dict[int, int] = {}                        # hypothesis -> dropped line
    repeated: dict[int, int] = {}
    # a dropped or repeated line differs from its neighbours, so where it was is known
    inner = [n for n in range(1, len(lines) - 1) if lines[n].strip() and lines[n] not in (lines[n - 1], lines[n + 1])]
    if inner and rng.random() < 0.25:
        dropped[rng.randrange(k)] = rng.choice(inner)
    if inner and rng.random() < 0.12:
        h = rng.randrange(k)
        if h not in dropped:
            repeated[h] = rng.choice(inner)
    if consolidate:                                     # every word correct in some hypothesis
        for i in cand:
            bad = [h for h in range(k) if i in wrong[h] or dropped.get(h) == line_of[i]]
            if len(bad) == k:
                fixable = [h for h in bad if i in wrong[h]]
                if not fixable:
                    return None
                wrong[rng.choice(fixable)].discard(i)
    plans = []
    for h in range(k):
        edits = []
        for i in sorted(wrong[h]):
            if dropped.get(h) == line_of[i]:
                continue
            r = reading(i, h)
            if r is None:
                continue
            s, e, _t = toks[i]
            edits.append([s, e, r])
        if h in dropped:
            ln = dropped[h]
            a = sum(len(x) + 1 for x in lines[:ln])
            edits = [x for x in edits if not a <= x[0] < a + len(lines[ln]) + 1]
            edits.append([a, a + len(lines[ln]) + 1, ""])
        if h in repeated:
            ln = repeated[h]
            a = sum(len(x) + 1 for x in lines[:ln])
            edits.append([a, a, lines[ln] + "\n"])
        plans.append(sorted(edits, key=lambda x: (x[0], x[1])))
    return plans


def uncovered(base: str, plans: list[list]) -> list[str]:
    """Parts of the correct column that no hypothesis keeps (empty when every part is kept by
    some hypothesis), from the recorded edits in column coordinates: a character position is kept
    by a hypothesis that does not replace or delete it, a line boundary by one that inserts nothing
    there. Whitespace, punctuation and dropped lines count like letters."""
    kept = [False] * len(base)
    clean_at = [False] * (len(base) + 1)
    for plan in plans:
        touched = [False] * len(base)
        inserted = set()
        for s, e, rep in plan:
            for i in range(s, e):
                touched[i] = True
            if s == e and rep:
                inserted.add(s)
        for i, t in enumerate(touched):
            kept[i] = kept[i] or not t
        for i in range(len(base) + 1):
            clean_at[i] = clean_at[i] or i not in inserted
    out, i = [], 0
    while i < len(base):
        if kept[i]:
            i += 1
            continue
        j = i
        while j < len(base) and not kept[j]:
            j += 1
        out.append(base[i:j])
        i = j
    out += [f"<insertion at {i}>" for i, c in enumerate(clean_at) if not c]
    return out


class OcrHypotheses(DetSampler):
    """corr.ocr_select and corr.ocr_consolidate: 2-5 synthetic OCR hypotheses (n_hypotheses, or
    drawn from spec n_hypotheses, default [2, 4]) of a clean historical passage of single-line
    paragraphs, laid out as one column of 40-72 characters shared by all hypotheses. The whole
    input (all hypotheses) is within length_words. misreadings (any / nonwords) and, for
    selection, margin (clear / small) are configured or drawn by the catalogue defaults; for
    consolidation, spec redundant_share (default 0.1) of the records has one hypothesis without
    errors or one repeated hypothesis."""
    name = "ocr_hypotheses"
    version = "2"
    SUPPORTED = {"input_kind": ("synthetic",)}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "historical":
            return None
        params = self.params(ctx, task, spec, doc)
        rng = ctx.rng(task["id"], "hyp", doc["id"])
        if "n_hypotheses" in params:
            k = int(params["n_hypotheses"])
        else:
            k = rng.randint(*spec.get("n_hypotheses", [2, 4]))
        lo, hi = spec["length_words"]
        span = blocks_window(doc["text"], ctx.u(task["id"], "pos", doc["id"]), (max(15, lo // k), hi // k),
                             single_line=True)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or not ctx.text_ok(raw, spec) or not lo <= k * len(words(raw)) <= hi:
            return None
        width = rng.randint(40, 72)
        base = "\n".join(column(raw, width))
        consolidate = task["id"] == "corr.ocr_consolidate"
        lex = None
        if params.get("misreadings", "any") == "nonwords":
            from .correction import lexicon
            lex = lexicon(ctx.pool)[0]
        redundant = consolidate and k >= 3 and rng.random() < spec.get("redundant_share", 0.1)
        plans = plan_hypotheses(base, k - 1 if redundant else k, rng, lex, consolidate)
        if plans is None:
            return None
        if redundant:          # real engines can agree: an already correct or a repeated hypothesis
            plans.append([] if rng.random() < 0.5 else list(plans[rng.randrange(len(plans))]))
        hyps = [apply_transform("ocr_variant", raw, {"width": width, "edits": p}) for p in plans]
        if not redundant and (len(set(hyps)) < k or (consolidate and base in hyps)):
            return None
        if not consolidate and best_of(hyps, base, params.get("margin", "clear")) is None:
            return None
        params["n_hypotheses"] = k
        params["input_kind"] = "synthetic"
        ids = [item_id(doc["id"], span[0], span[1], "hypothesis", h) for h in range(k)]
        order = list(range(k))
        rng.shuffle(order)
        items = {ids[h]: hyps[h] for h in order}
        return make_instance(
            task_id=task["id"], parameters=params, input={"items": items},
            sources=[source_ref(doc, span, "main", f"items.{ids[h]}") for h in order],
            sampler=self.info(), seed=ctx.seed, strata=stratum,
            derived=[{"field": f"items.{ids[h]}", "kind": "transform", "transform": "ocr_variant",
                      "params": {"width": width, "edits": plans[h]}} for h in order])


def best_of(hyps: list[str], base: str, margin: str = "clear") -> int | None:
    """Index of the hypothesis with the lowest error rate, if it is better than every other by
    the margin (clear: MARGIN_CHARS edits and MARGIN_RATE of the length; small: any difference);
    else None."""
    scores = [Levenshtein.distance(h, base) for h in hyps]
    order = sorted(range(len(hyps)), key=lambda i: scores[i])
    best, second = order[0], order[1]
    need = max(MARGIN_CHARS, MARGIN_RATE * len(base)) if margin == "clear" else 1
    if scores[second] - scores[best] < need:
        return None
    return best


def _column_of(gen, instance: dict) -> str:
    """The correct column of the instance (all hypotheses share the source span and the width)."""
    d = instance["derived"][0]
    s = instance["sources"][0]
    raw = gen.pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
    widths = {x["params"]["width"] for x in instance["derived"]}
    if len(widths) != 1 or {(x["start"], x["end"]) for x in instance["sources"]} != {(s["start"], s["end"])}:
        raise Reject("the hypotheses do not share one source span and column")
    return "\n".join(column(raw, d["params"]["width"]))


class BestHypothesis(LocalGenerator):
    """The id of the hypothesis with the lowest character error rate against the correct column
    (unique by the record's margin)."""
    name = "best_hypothesis"
    version = "2"
    method = "deterministic"
    tools = {"cer": "rapidfuzz Levenshtein distance to the correct column",
             "ocr_noise_model": "czech_bench.corrupt.ocr_noise (OCR_CONFUSIONS), word by word"}

    def target(self, instance):
        base = _column_of(self, instance)
        ids = list(instance["input"]["items"])
        b = best_of([instance["input"]["items"][i] for i in ids], base, instance["parameters"].get("margin", "clear"))
        if b is None:
            raise Reject("no hypothesis is better than the others by the margin")
        return {"selected": [ids[b]]}

    def validate(self, rec, target):
        p = []
        if len(target["selected"]) != 1 or target["selected"][0] not in rec["input"]["items"]:
            p.append("the target is not one of the hypotheses")
        if len(rec["input"]["items"]) != rec["parameters"].get("n_hypotheses"):
            p.append("n_hypotheses differs from the number of hypotheses")
        return p


class ConsolidatedText(LocalGenerator):
    """The correct column; every part of it is kept by some hypothesis."""
    name = "consolidated_text"
    version = "2"
    method = "deterministic"
    tools = {"ocr_noise_model": "czech_bench.corrupt.ocr_noise (OCR_CONFUSIONS), word by word",
             "coverage": "source positions kept by some hypothesis, from the recorded edits"}

    def target(self, instance):
        base = _column_of(self, instance)
        missing = uncovered(base, [d["params"]["edits"] for d in instance["derived"]])
        if missing:
            raise Reject(f"parts changed by every hypothesis: {missing[:5]}")
        return {"text": base}

    def validate(self, rec, target):
        p = []
        if len(rec["input"]["items"]) != rec["parameters"].get("n_hypotheses"):
            p.append("n_hypotheses differs from the number of hypotheses")
        return p


SAMPLERS = [OcrHypotheses()]
GENERATORS = [BestHypothesis, ConsolidatedText]
TASKS = {"corr.ocr_select": ("ocr_hypotheses", "best_hypothesis"),
         "corr.ocr_consolidate": ("ocr_hypotheses", "consolidated_text")}
