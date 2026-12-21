"""Reference-based metrics. Every per-case function returns {metric: (numerator, denominator)};
a task score is sum(numerators) / sum(denominators) over its cases (micro average). Macro
averages over cases use denominator 1 per case. This one convention makes aggregation,
slicing and bootstrap confidence intervals uniform.

Conventions (docs/benchmark.md, "Metrics"):
* Text is compared after NFC and stripping trailing whitespace of the whole output; nothing else
  is normalized (case, punctuation and line breaks count).
* CER = character Levenshtein distance / reference length; WER the same over whitespace tokens.
  Both are micro-averaged and can exceed 1 for long garbage outputs.
* Correction edits are whitespace-token edits of the source (corrupt.word_edits). A predicted
  edit is correct if it has the same source span and replacement as a reference edit (ERRANT-style
  exact match); detection only needs the same span. F0.5 weights precision.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

from .corrupt import word_edits
from .text import nfc, tokens

Score = dict[str, tuple[float, float]]


def ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def fbeta(p: float | None, r: float | None, beta: float = 1.0) -> float | None:
    if p is None or r is None:
        return None
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


# ----------------------------------------------------------------------------- text edit

def edit_counts(source: str, reference: str, prediction: str) -> dict[str, float]:
    ref = {(e["start"], e["end"], e["replacement"]) for e in word_edits(source, reference)}
    pred = {(e["start"], e["end"], e["replacement"]) for e in word_edits(source, prediction)}
    ref_spans = {(s, e) for s, e, _ in ref}
    pred_spans = {(s, e) for s, e, _ in pred}
    return {"tp": len(ref & pred), "n_pred": len(pred), "n_ref": len(ref),
            "det_tp_p": len(pred_spans & ref_spans), "det_tp_r": len(ref_spans & pred_spans)}


def text_edit_scores(source: str, reference: str, prediction: str) -> Score:
    source, reference, prediction = nfc(source), nfc(reference).rstrip(), nfc(prediction).rstrip()
    rt, pt, st = tokens(reference), tokens(prediction), tokens(source)
    c = edit_counts(source, reference, prediction)
    changed = prediction != source.rstrip()
    out: Score = {
        "cer": (Levenshtein.distance(reference, prediction), len(reference)),
        "wer": (Levenshtein.distance(rt, pt), len(rt)),
        "cer_input": (Levenshtein.distance(reference, source.rstrip()), len(reference)),
        "wer_input": (Levenshtein.distance(rt, st), len(rt)),
        "exact": (float(prediction == reference), 1),
        "edit_precision": (c["tp"], c["n_pred"]),
        "edit_recall": (c["tp"], c["n_ref"]),
        "detection_precision": (c["det_tp_p"], c["n_pred"]),
        "detection_recall": (c["det_tp_r"], c["n_ref"]),
    }
    if reference == source.rstrip():           # no-change control: any change is over-correction
        out["false_change"] = (float(changed), 1)
    return out


def word_accuracy(reference: str, prediction: str, only: set[int] | None = None) -> tuple[int, int]:
    """Reference tokens reproduced exactly at their aligned position. `only`: count only these
    reference token indices (e.g. words that need diacritics)."""
    rt, pt = tokens(nfc(reference)), tokens(nfc(prediction))
    ok = 0
    for op in Levenshtein.opcodes(rt, pt):
        if op.tag == "equal":
            ok += sum(1 for i in range(op.src_start, op.src_end) if only is None or i in only)
    return ok, (len(rt) if only is None else len(only))


# ----------------------------------------------------------------------------- ordering

def ordering_scores(gold: list[str], pred: list[str] | None) -> Score:
    """Exact permutation, pairwise order accuracy (= (Kendall tau + 1) / 2 for a full
    permutation), adjacent pairs kept, first and last item. An invalid or missing prediction
    scores 0 on all of them."""
    n = len(gold)
    pairs = n * (n - 1) / 2
    if not pred or sorted(pred) != sorted(gold):
        return {"exact": (0, 1), "pairwise": (0, 1), "adjacent": (0, 1), "first": (0, 1), "last": (0, 1)}
    pos = {x: i for i, x in enumerate(pred)}
    concordant = sum(1 for i in range(n) for j in range(i + 1, n) if pos[gold[i]] < pos[gold[j]])
    adj_gold = {(gold[i], gold[i + 1]) for i in range(n - 1)}
    adj_pred = {(pred[i], pred[i + 1]) for i in range(n - 1)}
    return {"exact": (float(pred == gold), 1), "pairwise": (concordant / pairs, 1),
            "adjacent": (len(adj_gold & adj_pred) / (n - 1), 1),
            "first": (float(pred[0] == gold[0]), 1), "last": (float(pred[-1] == gold[-1]), 1)}


def kendall_tau(gold: list[str], pred: list[str]) -> float:
    s = ordering_scores(gold, pred)["pairwise"][0]
    return 2 * s - 1


# ----------------------------------------------------------------------------- lemmas

# UD Czech lemma conventions a reader cannot guess from "základní tvar"; the listed lemmas are
# accepted as well (the possessive náš/váš is lemmatized as můj/tvůj in PDT).
LEMMA_ALTERNATIVES = {"můj": {"náš"}, "tvůj": {"váš"}, "léta": {"rok", "léto"}}
CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}


def _core(s: str) -> str:
    """A lemma without leading / trailing punctuation (a lemmatized text cannot show "a.s."
    apart from the sentence-final "a.s")."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", s).casefold() or s.casefold()


def lemma_ok(gold: str, pred: str) -> bool:
    g, p = _core(gold), _core(pred)
    return g == p or p in LEMMA_ALTERNATIVES.get(g, ())


def lemma_scores(tokens_gold: list[dict], lemmas_pred: list[str] | None, punct_aligned: bool = True) -> Score:
    """Accuracy over words (all non-punctuation tokens) and over content words. Lemmas are
    compared case-insensitively. Predictions are aligned to gold tokens by position when the
    counts agree, else by sequence alignment of the predicted lemmas to the gold lemmas."""
    words_ = [t for t in tokens_gold if t["upos"] != "PUNCT"]
    content = [i for i, t in enumerate(words_) if t["upos"] in CONTENT_UPOS]
    if not lemmas_pred:
        return {"lemma_acc": (0, len(words_)), "lemma_acc_content": (0, len(content)), "sentence_exact": (0, 1),
                "count_match": (0, 1)}
    gold = [t["lemma"] for t in words_]
    ok = [False] * len(gold)
    if len(lemmas_pred) == len(gold):
        ok = [lemma_ok(g, p) for g, p in zip(gold, lemmas_pred)]
    else:
        ga = [_core(g) for g in gold]
        pa = [_core(p) for p in lemmas_pred]
        for op in Levenshtein.opcodes(ga, pa):
            if op.tag == "equal":
                for i in range(op.src_start, op.src_end):
                    ok[i] = True
            elif op.tag == "replace" and op.src_end - op.src_start == op.dest_end - op.dest_start:
                for k in range(op.src_end - op.src_start):
                    ok[op.src_start + k] = lemma_ok(gold[op.src_start + k], lemmas_pred[op.dest_start + k])
    # exact only with the same number of lemmas (extra predicted lemmas are an error too)
    return {"lemma_acc": (sum(ok), len(gold)), "lemma_acc_content": (sum(ok[i] for i in content), len(content)),
            "sentence_exact": (float(all(ok) and len(lemmas_pred) == len(gold)), 1),
            "count_match": (float(len(lemmas_pred) == len(gold)), 1)}


# ----------------------------------------------------------------------------- labels

def label_scores(gold: str, pred: str | None, order: list[str] | None = None) -> Score:
    out: Score = {"accuracy": (float(pred == gold), 1)}
    if order:
        if pred in order:
            out["abs_distance"] = (abs(order.index(pred) - order.index(gold)), 1)
        else:                                   # invalid label: the largest possible distance
            out["abs_distance"] = (len(order) - 1, 1)
    return out


def macro_f1(golds: list[str], preds: list[str | None], labels: list[str]) -> float:
    f = []
    for lab in labels:
        tp = sum(1 for g, p in zip(golds, preds) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(golds, preds) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(golds, preds) if g == lab and p != lab)
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f) if f else 0.0


# ----------------------------------------------------------------------------- translation

def chrf(hyp: str, ref: str) -> float:
    """Sentence-level chrF2 (sacrebleu defaults: character 6-grams, beta 2), 0-100."""
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(hyp, [ref]).score


def corpus_chrf(hyps: list[str], refs: list[str]) -> float:
    from sacrebleu.metrics import CHRF
    return CHRF().corpus_score(hyps, [refs]).score


def lines_kept(source: str, output: str) -> bool:
    return source.strip().count("\n") == output.strip().count("\n")


# ----------------------------------------------------------------------------- aggregation

def aggregate(scores: list[Score]) -> dict[str, float | None]:
    num: Counter = Counter()
    den: Counter = Counter()
    for s in scores:
        for k, (n, d) in s.items():
            num[k] += n
            den[k] += d
    return {k: ratio(num[k], den[k]) for k in den}


def bootstrap_ci(scores: list[Score], metric: str, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float] | None:
    """Percentile bootstrap over cases of a micro-averaged metric."""
    import random
    pairs = [s[metric] for s in scores if metric in s]
    if len(pairs) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        d = sum(x[1] for x in sample)
        if d:
            vals.append(sum(x[0] for x in sample) / d)
    if not vals:
        return None
    vals.sort()
    lo = vals[int(math.floor(alpha / 2 * len(vals)))]
    hi = vals[min(len(vals) - 1, int(math.ceil((1 - alpha / 2) * len(vals))) - 1)]
    return lo, hi
