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
from .text import nfc, tokens, words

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


# ----------------------------------------------------------------------------- silver tasks
# Counts are stored as (count, 1) per case: the aggregate (sum / number of cases) keeps their
# ratios, so precision, recall and F1 are derived from the aggregated counts (score.derived).

def _nspan(s: str) -> str:
    return re.sub(r"\s+", " ", nfc(s)).strip().strip("„“\"'").strip().casefold()


def _contains(a: str, b: str) -> bool:
    """b occurs in a at word boundaries."""
    return bool(re.search(r"(?<!\w)" + re.escape(b) + r"(?!\w)", a))


def span_set_scores(gold: list[dict], pred: list[dict] | None, ignore: list[str] | None = None,
                    invalid: bool = False) -> Score:
    """Typed entity mentions as sets of (normalized text, label): exact typed, untyped, and
    overlap (a predicted mention containing, or contained in, a gold mention of the same type;
    one-to-one). Mentions marked `ignore` (unresolved in the silver annotation) are not scored."""
    ign = {_nspan(x) for x in ignore or []}
    lab = lambda s: s.get("label") if isinstance(s.get("label"), str) else None    # malformed: no type
    G = {(_nspan(s["text"]), lab(s)) for s in gold if _nspan(s["text"]) not in ign}
    P = {(_nspan(s["text"]), lab(s)) for s in pred or [] if isinstance(s, dict) and isinstance(s.get("text"), str)
         and _nspan(s["text"])}
    P = {x for x in P if x[0] not in ign}
    Gt, Pt = {t for t, _ in G}, {t for t, _ in P}
    used, ov = set(), 0
    for pt, pl in sorted(P - G):
        for g in sorted(G - P):
            if g not in used and g[1] == pl and (_contains(pt, g[0]) or _contains(g[0], pt)):
                used.add(g)
                ov += 1
                break
    tp = len(G & P)
    out: Score = {"ner_tp": (tp, 1), "ner_pred": (len(P), 1), "ner_gold": (len(G), 1),
                  "ner_tp_overlap": (tp + ov, 1),
                  "ner_tp_untyped": (len(Gt & Pt), 1), "ner_pred_untyped": (len(Pt), 1), "ner_gold_untyped": (len(Gt), 1)}
    if not G:
        out["empty_correct"] = (float(not P and not invalid), 1)
    return out


def _chars(spans: list[tuple[int, int]]) -> set[int]:
    return {i for a, b in spans for i in range(a, b)}


def _anchor_first(source: str, text: str) -> tuple[int, int] | None:
    t = text.strip()
    a = source.find(t) if t else -1
    return (a, a + len(t)) if a >= 0 else None


def char_span_scores(source: str, gold: list[dict], pred: list[dict] | None, ignore: list[dict] | None = None,
                     invalid: bool = False) -> Score:
    """Character overlap of predicted spans (located by their text) with the gold spans, per
    case; characters of `ignore` spans (disputed in the silver annotation) are not scored.
    With no gold span, the case scores `empty_correct` (nothing predicted) instead."""
    G = _chars([(s["start"], s["end"]) for s in gold])
    Ig = _chars([(s["start"], s["end"]) for s in ignore or []])
    P: set[int] = set()
    unlocated = 0
    for s in pred or []:
        sp = _anchor_first(source, s.get("text") or "")
        if sp:
            P |= _chars([sp])
        elif (s.get("text") or "").strip():
            unlocated += len(s["text"].strip())
    P -= Ig
    if not G:
        return {"empty_correct": (float(not P and not unlocated and not invalid), 1)}
    tp = len(P & G)
    npred = len(P) + unlocated
    p = tp / npred if npred else 0.0
    r = tp / len(G)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"span_f1": (f, 1), "span_precision": (p, 1), "span_recall": (r, 1),
            "span_iou": (tp / len(P | G) if P | G else 0.0, 1)}


def per_item_label_scores(gold: dict[str, list[str]], pred: dict | None, labels: list[str],
                          positive: str = "relevantní") -> Score:
    """Graded and binary (positive vs. the rest) accuracy over the items of a case, and
    per-label counts for macro-F1. A missing item counts as wrong."""
    pred = pred or {}
    out: Score = {}
    ok = bok = 0
    cnt = Counter()
    for k, gl in gold.items():
        g = gl[0]
        pl = pred.get(k)
        p = pl[0] if isinstance(pl, list) and len(pl) == 1 else None
        ok += p == g
        bok += p is not None and (p == positive) == (g == positive)     # a missing label is wrong
        for lab in labels:
            cnt[f"mf1_tp:{lab}"] += g == lab and p == lab
            cnt[f"mf1_fp:{lab}"] += g != lab and p == lab
            cnt[f"mf1_fn:{lab}"] += g == lab and p != lab
    out["item_accuracy"] = (ok, len(gold))
    out["binary_accuracy"] = (bok, len(gold))
    for k, v in cnt.items():
        out[k] = (v, 1)
    return out


def label_counts(gold: str, pred: str | None, labels: list[str]) -> Score:
    """Per-label counts of one single-label decision, for macro-F1."""
    out: Score = {}
    for lab in labels:
        out[f"mf1_tp:{lab}"] = (float(gold == lab and pred == lab), 1)
        out[f"mf1_fp:{lab}"] = (float(gold != lab and pred == lab), 1)
        out[f"mf1_fn:{lab}"] = (float(gold == lab and pred != lab), 1)
    return out


def macro_f1_from(agg: dict) -> float | None:
    labs = {k.split(":", 1)[1] for k in agg if k.startswith("mf1_tp:")}
    f = []
    for lab in sorted(labs):
        tp, fp, fn = (agg.get(f"mf1_{x}:{lab}") or 0 for x in ("tp", "fp", "fn"))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f) if f else None


def ranking_scores(grades: dict[str, int], ranked: list[str] | None) -> Score:
    """nDCG (gain 2^grade - 1, all candidates and top 3), pairwise accuracy over candidate pairs
    with different grades, and whether the first candidate has the top grade. A candidate
    missing from the prediction gains nothing and loses its pairs (an empty answer scores 0);
    unknown and repeated ids are ignored (the format check reports them)."""
    order = [i for i in dict.fromkeys(ranked or []) if i in grades]
    full = order                       # missing candidates gain nothing and lose every pair

    def dcg(seq, k):
        return sum((2 ** grades[i] - 1) / math.log2(r + 2) for r, i in enumerate(seq[:k]))
    ideal = sorted(grades, key=lambda i: -grades[i])
    out: Score = {}
    for name, k in (("ndcg", len(grades)), ("ndcg@3", 3)):
        idg = dcg(ideal, k)
        if idg:
            out[name] = (dcg(full, k) / idg, 1)
    pos = {i: r for r, i in enumerate(full)}
    pairs = [(a, b) for a in grades for b in grades if grades[a] > grades[b]]
    if pairs:
        out["pairwise"] = (sum(a in pos and b in pos and pos[a] < pos[b] for a, b in pairs), len(pairs))
    out["top1"] = (float(bool(full) and grades[full[0]] == max(grades.values())), 1)
    return out


def token_f1(pred: str, gold: str) -> float:
    """SQuAD-style token F1 on case-folded word tokens."""
    p = [w.casefold() for w in words(nfc(pred))]
    g = [w.casefold() for w in words(nfc(gold))]
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def evidence_f1(sources: dict[str, str], gold: list[dict], pred: list[dict]) -> float:
    """Character F1 of predicted quotations (located in their passage, or in the first passage
    containing them) against the gold evidence spans."""
    G = {(str(e["source_id"]), i) for e in gold for i in range(e["start"], e["end"])}
    P: set = set()
    unlocated = 0
    for e in pred:
        t = (e.get("text") or "").strip()
        if not t:
            continue
        sids = [str(e["source_id"])] if e.get("source_id") is not None and str(e["source_id"]) in sources else list(sources)
        for sid in sids:
            a = sources[sid].find(t)
            if a >= 0:
                P |= {(sid, i) for i in range(a, a + len(t))}
                break
        else:
            unlocated += len(t)
    tp = len(P & G)
    npred = len(P) + unlocated
    if not G or not npred or not tp:
        return 0.0
    p, r = tp / npred, tp / len(G)
    return 2 * p * r / (p + r)


def qa_scores(target: dict, pred: dict | None, sources: dict[str, str], with_evidence: bool) -> Score:
    """`qa_score` per case: the best token F1 against the accepted answers for an answerable
    question, 1 for a correct "not in the text" on an unanswerable one."""
    a = (pred or {}).get("answer")
    if target["answerable"]:
        f1 = max((token_f1(a, g) for g in target["answers"]), default=0.0) if a else 0.0
        ex = float(bool(a) and any(_nspan(a).rstrip(".") == _nspan(g) for g in target["answers"]))
        out: Score = {"qa_score": (f1, 1), "answer_f1": (f1, 1), "answer_exact": (ex, 1),
                      "abstain_on_answerable": (float(a is None), 1)}
        if with_evidence:
            out["evidence_f1"] = (evidence_f1(sources, target["evidence"], (pred or {}).get("evidence") or []), 1)
        return out
    ok = float(a is None)
    return {"qa_score": (ok, 1), "false_answer_on_unanswerable": (1 - ok, 1)}


def verdict_scores(target: dict, pred: dict | None, sources: dict[str, str], with_evidence: bool) -> Score:
    v = (pred or {}).get("verdict")
    out: Score = {"accuracy": (float(v == target["verdict"]), 1), **label_counts(target["verdict"], v, target["label_set"])}
    if with_evidence and target["evidence"]:
        out["evidence_f1"] = (evidence_f1(sources, target["evidence"], (pred or {}).get("evidence") or []), 1)
    return out
