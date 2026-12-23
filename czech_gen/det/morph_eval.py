"""The tool route measured against UD gold (#52): UDPipe on the UD sentences of a morphology sample.

`tool_agreement(instances, pool, tool)` runs the tool on the input text of each sampled UD
instance (the same sample as the teacher check, pilot_morph_check.yaml: tokenization by the
tool itself, as on general text) and compares it with the treebank annotation of the same span:

* tokens are matched by offsets; `token_coverage` is the share of gold tokens the tool produced
  with the same offsets (tokenization and multiword-token differences lose the rest);
* UPOS and lemma accuracy over matched tokens (lemma also ignoring case);
* features over matched tokens, restricted to the inventory of morph.feature_identify
  (CASE_FEATS): per token the whole set (exact match) and micro precision / recall / F1 of
  (feature, value) pairs, so spurious features count as well as missing ones;
* the selected word of feature_identify (matched by its span, not by token index): the
  requested features (accuracy) and, for "all", exact set match and P/R/F1.

Results are grouped by tool training overlap (`group`): the UDPipe 1 model of UD 2.5 Czech-PDT
was trained on the PDT training data, which the PDT-C training files contain; PDT-C dev/test
files hold PDT's held-out data; the other treebanks (CAC, FicTree, CLTT, PUD) are not in its
training. The treebank here is a newer UD release than the model's (UD 2.5): a difference can
be a convention change, not a tool error.

`feature_scores(pred, gold)` is also used for the corrected scoring of the teacher check
(pilot.morph_agreement).
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .morphology import CASE_FEATS, _tokens_in
from .tool_annotation import harmonize


def group(doc: dict) -> str:
    meta = (doc.get("meta") or {}).get("ud") or {}
    tb, f = meta.get("treebank", ""), meta.get("file", "")
    if tb == "UD_Czech-PDT":
        return "pdt_train (in the tool's training data)" if "-train" in f else "pdt_dev_test"
    return "other_treebanks (" + tb.replace("UD_Czech-", "") + ")"


def feature_scores(pred: dict, gold: dict) -> dict:
    """(feature, value) pairs of a prediction against gold, CASE_FEATS only; None values (not
    applicable) are no feature."""
    p = {(f, v) for f, v in (pred or {}).items() if f in CASE_FEATS and v is not None}
    g = {(f, v) for f, v in (gold or {}).items() if f in CASE_FEATS and v is not None}
    return {"tp": len(p & g), "fp": len(p - g), "fn": len(g - p), "exact": p == g}


def _prf(tp, fp, fn) -> dict:
    pr = tp / (tp + fp) if tp + fp else None
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if pr is not None and rc is not None else None)
    return {"precision": _r(pr), "recall": _r(rc), "f1": _r(f1)}


def _r(x):
    return round(x, 4) if x is not None else None


def _tool_tokens(tool, text: str, harmonized: bool = True) -> list[dict]:
    sents, _ = tool(text, 0)
    out = []
    for a, b, toks, mwts in sents:
        inside = {i for m in mwts for i in range(m[0], m[1] + 1)}
        for i, t in enumerate(toks, 1):
            if i in inside:
                continue                     # a word of a multiword token has no span of its own
            feats = dict(kv.split("=", 1) for kv in t[4].split("|") if "=" in kv) if t[4] != "_" else {}
            out.append({"form": t[0], "lemma": t[1], "upos": t[2], "feats": harmonize(t[2], feats) if harmonized else feats,
                        "start": t[7], "end": t[8]})
    return out


def tool_agreement(instances: list[dict], pool, tool, max_examples: int = 12, harmonized: bool = True) -> dict:
    per = defaultdict(lambda: Counter())
    conf: dict = defaultdict(Counter)
    lemma_err: dict = defaultdict(list)
    feat_err: dict = defaultdict(Counter)
    for inst in instances:
        main = inst["sources"][0]
        doc = pool.get(main["doc_id"])
        if doc is None or doc.get("source") != "ud":
            continue
        gold = _tokens_in(doc, (main["start"], main["end"]))
        if gold is None:
            continue
        gkey = (inst["task_id"], group(doc))
        c = per[gkey]
        c["instances"] += 1
        pred = {(t["start"], t["end"]): t for t in _tool_tokens(tool, inst["input"]["text"], harmonized)}
        for g in gold:
            c["gold_tokens"] += 1
            t = pred.get((g["start"], g["end"]))
            if t is None:
                continue
            c["matched"] += 1
            c["upos_ok"] += t["upos"] == g["upos"]
            if t["upos"] != g["upos"]:
                conf[gkey][f"{g['upos']}→{t['upos']}"] += 1
            c["lemma_ok"] += t["lemma"] == g["lemma"]
            c["lemma_ok_ci"] += t["lemma"].lower() == g["lemma"].lower()
            if t["lemma"].lower() != g["lemma"].lower() and len(lemma_err[gkey]) < max_examples:
                lemma_err[gkey].append(f"{g['form']}: {g['lemma']} → {t['lemma']}")
            s = feature_scores(t["feats"], g["feats"])
            for k in ("tp", "fp", "fn"):
                c["feat_" + k] += s[k]
            c["feat_exact"] += s["exact"]
            for f in CASE_FEATS:
                if g["feats"].get(f) != t["feats"].get(f) and (f in g["feats"] or f in t["feats"]):
                    feat_err[gkey][f"{f}: {g['feats'].get(f)}→{t['feats'].get(f)}"] += 1
        if inst["task_id"] == "morph.feature_identify":
            w = next((s for s in inst["sources"] if s["field"] == "word"), None)
            if w is None:
                continue
            span = (w["start"] - main["start"], w["end"] - main["start"])
            g = next((x for x in gold if (x["start"], x["end"]) == span), None)
            t = pred.get(span)
            req = inst["parameters"]["features"]
            c["words"] += 1
            if g is None or t is None:
                c["words_not_matched"] += 1
                continue
            if req == ["all"]:
                s = feature_scores(t["feats"], g["feats"])
                c["all_words"] += 1
                c["all_exact"] += s["exact"]
                for k in ("tp", "fp", "fn"):
                    c["all_" + k] += s[k]
            else:
                for f in req:
                    c["req_n"] += 1
                    c["req_ok"] += t["feats"].get(f) == g["feats"].get(f)

    def rate(a, b):
        return _r(a / b) if b else None

    out = {}
    for (tid, grp), c in sorted(per.items()):
        row = {"instances": c["instances"], "gold_tokens": c["gold_tokens"],
               "token_coverage": rate(c["matched"], c["gold_tokens"]),
               "upos_accuracy": rate(c["upos_ok"], c["matched"]),
               "lemma_accuracy": rate(c["lemma_ok"], c["matched"]),
               "lemma_accuracy_ignoring_case": rate(c["lemma_ok_ci"], c["matched"]),
               "token_feature_set_exact": rate(c["feat_exact"], c["matched"]),
               "token_features_micro": _prf(c["feat_tp"], c["feat_fp"], c["feat_fn"]),
               "upos_confusions": conf[(tid, grp)].most_common(10),
               "feature_errors": feat_err[(tid, grp)].most_common(10),
               "lemma_error_examples": lemma_err[(tid, grp)]}
        if tid == "morph.feature_identify":
            row["selected_words"] = {
                "words": c["words"], "not_matched": c["words_not_matched"],
                "requested_feature_accuracy": rate(c["req_ok"], c["req_n"]), "requested_features": c["req_n"],
                "all_words": c["all_words"], "all_exact_set": rate(c["all_exact"], c["all_words"]),
                "all_micro": _prf(c["all_tp"], c["all_fp"], c["all_fn"])}
        out.setdefault(tid, {})[grp] = row
    return out
