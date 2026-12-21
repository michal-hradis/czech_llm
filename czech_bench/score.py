"""Score model outputs on benchmark cases and aggregate the results.

Predictions are JSONL records {"id": case_id, "output": str | null, ...}; optional fields
`usage` ({prompt_tokens, completion_tokens, reasoning_tokens}), `latency_s` and `error` are
summarized as inference cost. A case without a prediction counts as a missing output.

Scoring protocol (fixed before any comparison, docs/benchmark.md):

1. **Format compliance** is checked first and reported on its own: czech_tasks.checks.check_output
   for the case's rendering, with the case's input as context (valid JSON and keys, permutation of
   the given ids, labels from the set, unchanged source around markup, non-empty text ...).
2. **Strict score (primary).** An output that fails the format check, or cannot be parsed, is
   scored as an empty answer: CER/WER 1, accuracy 0, no edits found, no order. Format errors are
   never silently repaired or dropped from the denominator.
3. **Lenient score (diagnostic).** The output is parsed leniently (code fence, quotes and trailing
   period removed) and scored whatever the format check said. The gap between strict and lenient
   shows how much of a model's loss is formatting.
4. **Constraints** that the instruction states but the format check does not cover (line count of
   a translation, number of sentences of a summary, output language, preserved numbers) are
   reported as separate compliance rates.
5. Judge tasks (approach `judge`) get format and constraint results here; their quality metrics
   come from `czech-bench judge-score` (judge.py).
"""

from __future__ import annotations

import re
from collections import defaultdict

from czech_tasks.checks import check_output, quality_warnings

from . import metrics as M
from .cases import PERIOD_LABELS, PERIOD_ORDER
from .parse import _is_punct, parse
from .text import nfc, split_sentences, strip_diacritics, tokens

PERIOD_NAMES = [PERIOD_LABELS[k] for k in PERIOD_ORDER]

# task -> (primary metric, "higher" | "lower" is better). Derived metrics (F-scores) are
# computed from aggregated precision and recall.
PRIMARY = {
    "corr.ocr_correct": ("cer", "lower"),
    "corr.diacritics_restore": ("word_acc", "higher"),
    "corr.spelling_correct": ("edit_f05", "higher"),
    "corr.whitespace_hyphenation": ("wer", "lower"),
    "seg.reorder": ("pairwise", "higher"),
    "morph.lemmatize": ("lemma_acc", "higher"),
    "cls.period_estimate": ("accuracy", "higher"),
    "tr.translate": ("chrf", "higher"),
    "ext.ner": ("ner_f1", "higher"),
    "ret.relevance_classify": ("macro_f1", "higher"),
    "ret.rerank": ("ndcg", "higher"),
    "ret.relevant_span_highlight": ("span_f1", "higher"),
    "ret.grounded_answer": ("qa_score", "higher"),
    "sem.claim_verify": ("macro_f1", "higher"),
    "sum.abstractive": ("judge", "higher"),
    "hist.modernize": ("judge", "higher"),
}
SECONDARY = {
    "corr.ocr_correct": ["wer", "cer_input", "error_reduction", "edit_f05", "exact", "false_change"],
    "corr.diacritics_restore": ["word_acc_diacritized", "cer", "exact", "false_change"],
    "corr.spelling_correct": ["edit_precision", "edit_recall", "detection_f05", "cer", "false_change"],
    "corr.whitespace_hyphenation": ["cer", "wer_input", "exact", "false_change"],
    "seg.reorder": ["exact", "adjacent", "first", "last"],
    "morph.lemmatize": ["lemma_acc_content", "sentence_exact", "count_match"],
    "cls.period_estimate": ["abs_distance", "macro_f1"],
    "tr.translate": ["corpus_chrf", "lines_kept", "output_language"],
    "ext.ner": ["ner_precision", "ner_recall", "ner_f1_overlap", "ner_f1_untyped", "empty_correct"],
    "ret.relevance_classify": ["item_accuracy", "binary_accuracy"],
    "ret.rerank": ["ndcg@3", "pairwise", "top1"],
    "ret.relevant_span_highlight": ["span_precision", "span_recall", "span_iou", "empty_correct"],
    "ret.grounded_answer": ["answer_f1", "answer_exact", "abstain_on_answerable", "false_answer_on_unanswerable",
                            "evidence_f1"],
    "sem.claim_verify": ["accuracy", "evidence_f1"],
    "sum.abstractive": ["words"],
    "hist.modernize": ["copied_input", "changed_chars"],
}


def derived(agg: dict) -> dict:
    out = dict(agg)
    if "edit_precision" in agg:
        # ERRANT convention: precision is 1 when no edit was proposed (F is then 0 if any were due)
        for k in ("edit_precision", "detection_precision"):
            if out.get(k) is None and out.get(k.replace("precision", "recall")) is not None:
                out[k] = 1.0
        out["edit_f05"] = M.fbeta(out.get("edit_precision"), out.get("edit_recall"), 0.5)
        out["detection_f05"] = M.fbeta(out.get("detection_precision"), out.get("detection_recall"), 0.5)
    if "ner_tp" in agg:
        for suf, tpk in (("", "ner_tp"), ("_overlap", "ner_tp_overlap"), ("_untyped", "ner_tp_untyped")):
            npred = agg.get("ner_pred_untyped" if suf == "_untyped" else "ner_pred")
            ngold = agg.get("ner_gold_untyped" if suf == "_untyped" else "ner_gold")
            p = agg[tpk] / npred if npred else (1.0 if ngold else None)
            r = agg[tpk] / ngold if ngold else None
            if suf == "":
                out["ner_precision"], out["ner_recall"] = p, r
            out[f"ner_f1{suf}"] = M.fbeta(p, r) if r is not None else None
    if any(k.startswith("mf1_tp:") for k in agg):
        out["macro_f1"] = M.macro_f1_from(agg)
    if agg.get("cer_input"):
        out["error_reduction"] = 1 - agg["cer"] / agg["cer_input"] if agg.get("cer") is not None else None
    return out


# ----------------------------------------------------------------------------- per case

def empty_prediction(case: dict) -> dict:
    t = case["target_type"]
    if t == "labels" and case["target"].get("per_item") is not None:
        return {"per_item": {}}
    return {"text_edit": {"text": ""}, "text": {"text": ""}, "ordering": {"order": []},
            "token_annotation": {"lemmas": []}, "labels": {"labels": []}, "spans": {"spans": [], "invalid": True},
            "ranking": {"ranked": []}, "grounded_answer": {"answer": "", "evidence": []},
            "verdict": {"verdict": None, "evidence": []}}.get(t, {})


def _lemma_gold(case: dict) -> tuple[list[str], list[str]]:
    """Gold lemmas and UPOS: the UD words without punctuation. The cases are built so that each
    whitespace token of the source holds exactly one such word, so every rendering has the same
    evaluation units (cases._one_word_per_token)."""
    ws = [t for t in case["target"]["tokens"] if t["upos"] != "PUNCT" and not _is_punct(t["form"])]
    return [t["lemma"] for t in ws], [t["upos"] for t in ws]


def score_case(case: dict, pred: dict) -> M.Score:
    tid = case["task_id"]
    tgt = case["target"]
    if case["target_type"] == "text_edit":
        src = case["input"]["text"]
        s = M.text_edit_scores(src, tgt["text"], pred.get("text", ""))
        if tid == "corr.diacritics_restore":
            rt = tokens(nfc(tgt["text"]))
            need = {i for i, t in enumerate(rt) if strip_diacritics(t) != t}
            s["word_acc"] = M.word_accuracy(tgt["text"], pred.get("text", ""))
            if need:
                s["word_acc_diacritized"] = M.word_accuracy(tgt["text"], pred.get("text", ""), need)
        return s
    if tid == "seg.reorder":
        return M.ordering_scores(tgt["order"], pred.get("order"))
    if tid == "morph.lemmatize":
        gold, upos = _lemma_gold(case)
        return M.lemma_scores([{"lemma": g, "upos": u} for g, u in zip(gold, upos)], pred.get("lemmas"))
    if tid == "cls.period_estimate":
        labs = pred.get("labels") or [None]
        return M.label_scores(tgt["labels"][0], labs[0] if len(labs) == 1 else None, PERIOD_NAMES)
    if tid == "tr.translate":
        hyp = pred.get("text", "")
        return {"chrf": (M.chrf(hyp, tgt["text"]) if hyp else 0.0, 1)}
    if tid == "ext.ner":
        return M.span_set_scores(tgt["spans"], pred.get("spans"), tgt.get("ignore"), bool(pred.get("invalid")))
    if tid == "ret.relevant_span_highlight":
        return M.char_span_scores(case["input"]["text"], tgt["spans"], pred.get("spans"), tgt.get("ignore_spans"),
                                  bool(pred.get("invalid")))
    if tid == "ret.relevance_classify":
        return M.per_item_label_scores(tgt["per_item"], pred.get("per_item"), tgt["label_set"])
    if tid == "ret.rerank":
        return M.ranking_scores(tgt["grades"], pred.get("ranked"))
    with_ev = case["representation"] in ("json", "answer_with_quote", "verdict_with_evidence", "evidence_only")
    if tid == "ret.grounded_answer":                      # an invalid output ("" answer) is wrong either way
        return M.qa_scores(tgt, pred, case["input"]["items"], with_ev)
    if tid == "sem.claim_verify":
        return M.verdict_scores(tgt, pred, case["input"]["items"], with_ev)
    # judge tasks: automatic indicators shown next to the judge metrics, so that doing too
    # little is visible (a copied historical text keeps its meaning; a short summary is faithful)
    if tid == "hist.modernize":
        src, hyp = case["input"]["text"], pred.get("text", "")
        same = re.sub(r"\s+", " ", src).strip() == re.sub(r"\s+", " ", hyp).strip()
        return {"copied_input": (float(bool(hyp) and same), 1),
                "changed_chars": (M.Levenshtein.distance(src, hyp), len(src))}
    if tid == "sum.abstractive":
        return {"words": (len(pred.get("text", "").split()), 1)}
    return {}


def constraints(case: dict, output: str | None, pred: dict | None) -> dict[str, bool]:
    """Instruction constraints beyond the rendering's format."""
    from czech_corpus.utils import guess_language
    text = (pred or {}).get("text") if pred else None
    out: dict[str, bool] = {}
    if case["task_id"] == "tr.translate":
        want = case["parameters"]["direction"].split("-")[1]
        out["lines_kept"] = bool(text) and M.lines_kept(case["input"]["text"], text)
        out["output_language"] = bool(text) and guess_language(text) == want
    elif case["task_id"] == "sum.abstractive":
        c = case["scoring"]["constraints"]
        out["sentences"] = bool(text) and len(split_sentences(re.sub(r"\s+", " ", text.strip()))) == c["sentences"]
        out["output_language"] = bool(text) and guess_language(text) == "cs"
    elif case["task_id"] == "hist.modernize":
        lo, hi = case["scoring"]["constraints"]["length_ratio"]
        src = case["input"]["text"]
        out["length_ratio"] = bool(text) and lo <= len(text) / max(1, len(src)) <= hi
        out["numbers_kept"] = bool(text) and sorted(re.findall(r"\d+", src)) == sorted(re.findall(r"\d+", text))
    return out


def evaluate_case(case: dict, record: dict | None) -> dict:
    output = None if record is None else record.get("output")
    ttype, rep = case["target_type"], case["representation"]
    if output is None:
        fmt = ["missing output" if record is None or not record.get("error") else f"request failed: {record['error']}"]
    else:
        ctx = dict(case.get("check") or {})
        fmt = check_output(ttype, rep, output, **ctx)
    strict_pred, perrs = (None, []) if output is None else parse(case, output)
    if perrs:
        fmt = fmt + perrs
    valid = not fmt
    lenient_pred, _ = (None, []) if output is None else parse(case, output, lenient=True)
    strict = score_case(case, strict_pred if valid and strict_pred is not None else empty_prediction(case))
    lenient = score_case(case, lenient_pred if lenient_pred is not None else empty_prediction(case))
    return {
        "id": case["case_id"], "task_id": case["task_id"], "representation": rep, "variant": case["variant"],
        "base_case_id": case.get("base_case_id"),
        "format_valid": valid, "format_errors": fmt,
        "warnings": quality_warnings(ttype, rep, output) if output is not None else [],
        "constraints": constraints(case, output, strict_pred if valid else None),
        "strict": strict, "lenient": lenient,
        "usage": (record or {}).get("usage"), "latency_s": (record or {}).get("latency_s"),
        "output_chars": len(output) if output is not None else 0,
    }


# ----------------------------------------------------------------------------- aggregation

def group_key_fns(case: dict) -> dict[str, str]:
    st = case.get("strata") or {}
    keys = {"period_group": st.get("period_group", "unknown"), "input_kind": st.get("input_kind", "-")}
    if case["task_id"] == "tr.translate":
        keys["direction"] = case["parameters"]["direction"]
    if case["task_id"] == "corr.ocr_correct":
        keys["noise_level"] = case["parameters"]["noise_level"]
    keys["ocr"] = "ocr" if "ocr" in case["slices"] else "not_ocr"
    return keys


def _metric_block(results: list[dict], which: str) -> dict:
    return derived(M.aggregate([r[which] for r in results]))


def _primary_ci(results: list[dict], task_id: str, which: str = "strict") -> tuple[float, float] | None:
    metric = PRIMARY.get(task_id, (None,))[0]
    scores = [r[which] for r in results]
    if metric and scores and not any(metric in s for s in scores):     # derived from aggregated counts
        import random
        rng = random.Random(0)
        vals = []
        for _ in range(1000):
            sample = [scores[rng.randrange(len(scores))] for _ in scores]
            v = derived(M.aggregate(sample)).get(metric)
            if v is not None:
                vals.append(v)
        if not vals:
            return None
        vals.sort()
        return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    if not metric or not any(metric in s for s in scores):
        return None
    return M.bootstrap_ci(scores, metric)


def summarize(cases: list[dict], results: list[dict], predictions: dict[str, dict] | None = None) -> dict:
    """Per-task summary: format compliance, strict and lenient metrics, breakdowns, constraints,
    inference cost, and the paired format-robustness comparison."""
    by_id = {c["case_id"]: c for c in cases}
    tasks: dict[str, dict] = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[r["task_id"]].append(r)
    for tid, rs in groups.items():
        main = [r for r in rs if r["variant"] == "main"]
        cs = [by_id[r["id"]] for r in main]
        primary, direction = PRIMARY.get(tid, (None, None))
        t: dict = {"n": len(main), "primary": primary, "better": direction,
                   "format_valid": M.ratio(sum(r["format_valid"] for r in main), len(main)),
                   "strict": _metric_block(main, "strict"),
                   "lenient": _metric_block(main, "lenient"),
                   "primary_ci95": _primary_ci(main, tid)}
        if tid == "cls.period_estimate":
            golds = [c["target"]["labels"][0] for c in cs]
            for which in ("strict", "lenient"):
                preds = [_period_pred(predictions, c, r, which) for c, r in zip(cs, main)]
                t[which]["macro_f1"] = M.macro_f1(golds, preds, PERIOD_NAMES)
        if tid == "tr.translate" and predictions is not None:
            for which in ("strict", "lenient"):
                hyps, refs = [], []
                for c, r in zip(cs, main):
                    out = (predictions.get(c["case_id"]) or {}).get("output")
                    p, _ = parse(c, out, lenient=which == "lenient") if out is not None else (None, [])
                    ok = r["format_valid"] or which == "lenient"
                    hyps.append((p or {}).get("text", "") if ok and p else "")
                    refs.append(c["target"]["text"])
                t[which]["corpus_chrf"] = M.corpus_chrf(hyps, refs)
        cons = defaultdict(list)
        for r in main:
            for k, v in r["constraints"].items():
                cons[k].append(v)
        t["constraints"] = {k: sum(v) / len(v) for k, v in cons.items()}
        t["format_errors"] = _top_errors(main)
        t["warnings"] = sum(bool(r["warnings"]) for r in main)
        # breakdowns
        bd: dict = defaultdict(lambda: defaultdict(list))
        for c, r in zip(cs, main):
            for k, v in group_key_fns(c).items():
                bd[k][v].append(r)
        t["by"] = {k: {v: {"n": len(rr), primary or "-": derived(M.aggregate([x["strict"] for x in rr])).get(primary),
                           "format_valid": M.ratio(sum(x["format_valid"] for x in rr), len(rr))}
                       for v, rr in sorted(vals.items())}
                   for k, vals in bd.items() if len(vals) > 1}
        t["cost"] = _cost(rs)
        # paired format robustness: variant vs its own main case
        variants = [r for r in rs if r["variant"] == "format"]
        if variants:
            main_by = {r["id"]: r for r in main}
            fr: dict = {}
            for rep in sorted({r["representation"] for r in variants}):
                vr = [r for r in variants if r["representation"] == rep]
                base = [main_by[r["base_case_id"]] for r in vr if r["base_case_id"] in main_by]
                key = primary if primary and primary != "judge" else None
                fr[rep] = {
                    "n": len(vr),
                    "format_valid": M.ratio(sum(r["format_valid"] for r in vr), len(vr)),
                    "strict": derived(M.aggregate([r["strict"] for r in vr])).get(key) if key else None,
                    "lenient": derived(M.aggregate([r["lenient"] for r in vr])).get(key) if key else None,
                    "main_strict_same_cases": derived(M.aggregate([r["strict"] for r in base])).get(key) if key else None,
                    "main_rendering": cs[0]["representation"] if cs else None,
                }
            t["format_robustness"] = fr
        tasks[tid] = t
    return {"tasks": tasks, "overall": {
        "n_cases": len(results),
        "format_valid": M.ratio(sum(r["format_valid"] for r in results), len(results)),
        "missing": sum(1 for r in results if "missing output" in r["format_errors"]),
        "cost": _cost(results)}}


def _period_pred(predictions, case, result, which) -> str | None:
    if predictions is None:
        return None
    out = (predictions.get(case["case_id"]) or {}).get("output")
    if out is None or (which == "strict" and not result["format_valid"]):
        return None
    p, _ = parse(case, out, lenient=which == "lenient")
    labs = (p or {}).get("labels") or []
    return labs[0] if len(labs) == 1 else None


def _top_errors(results: list[dict], k: int = 5) -> list[tuple[str, int]]:
    from collections import Counter
    c = Counter(re.sub(r"'[^']*'|\"[^\"]*\"|\d+", "…", e) for r in results for e in r["format_errors"][:1])
    return c.most_common(k)


def _cost(results: list[dict]) -> dict:
    out = {"n": len(results), "output_chars_mean": M.ratio(sum(r["output_chars"] for r in results), len(results))}
    us = [r["usage"] for r in results if r.get("usage")]
    if us:
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            vals = [u.get(k) for u in us if u.get(k) is not None]
            if vals:
                out[k] = sum(vals)
                out[k + "_mean"] = sum(vals) / len(vals)
    lat = [r["latency_s"] for r in results if r.get("latency_s") is not None]
    if lat:
        out["latency_s_total"] = sum(lat)
        out["latency_s_mean"] = sum(lat) / len(lat)
    return out
