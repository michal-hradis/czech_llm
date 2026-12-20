"""LLM-as-a-judge for the open-ended benchmark tasks (approach `judge`).

The judge does not give a 1-10 rating. It returns task-specific error annotations as JSON, with
quotations as evidence; the code checks the quotations and computes error counts and rates:

* `summary_faithfulness` (sum.abstractive): every claim of the summary labelled supported /
  unsupported / contradicted / not_assessable with a source quotation; omitted main points;
  language errors. Metrics: claim precision, hallucination rate (unsupported + contradicted
  claims), share of summaries without any unsupported or contradicted claim (primary),
  omissions per summary, language errors per 100 words.
* `modernization` (hist.modernize, degree light): meaning changes (changed, omitted, added),
  remaining archaic forms, unnecessary changes beyond the light degree, language errors.
  Primary: share of outputs without a meaning change.
* `translation_adequacy` (tr.translate, optional): mistranslations, omissions, additions,
  terminology / named-entity errors and fluency errors, with source and output quotations.

Validation of the judge (`validation_cases`): fixed outputs with known, deliberately injected
errors (a changed number, a negation, a swapped name, an added sentence from another document,
a dropped sentence) and unperturbed controls. A judge is accepted for the benchmark only if it
detects the injected errors and rarely flags the controls (docs/benchmark.md, "Judge"). The
judge model must not be one of the evaluated models.
"""

from __future__ import annotations

import json
import random
import re

from czech_corpus.utils import stable_hash

from .metrics import Score
from .parse import unfence
from .text import split_sentences, words

SYSTEM = ("You are a meticulous evaluator of Czech texts. You annotate errors; you do not rewrite "
          "the text. Quote exactly. Answer with a single JSON object and nothing else.")

SUMMARY_PROMPT = """Task given to the model: {instruction}

SOURCE TEXT:
<<<
{source}
>>>

SUMMARY TO EVALUATE:
<<<
{output}
>>>

Annotate the summary.
1. Split the summary into atomic claims (one fact each). For every claim give
   "label": "supported" (the source states or clearly implies it), "unsupported" (the source does
   not say it), "contradicted" (the source says otherwise) or "not_assessable" (e.g. a vague
   meta-statement such as "the text is about history"), and "evidence": an exact quotation from the
   SOURCE that supports or contradicts the claim (null for unsupported / not_assessable).
   OCR errors in the source are not the summary's fault; judge the meaning.
2. List the main points of the source that a three-sentence summary should contain but this
   summary omits (at most 5; only important ones), each with a source quotation.
3. List language errors of the summary (grammar, spelling, non-Czech words, unfinished
   sentences), each with an exact quotation from the SUMMARY.

JSON format:
{{"claims": [{{"claim": "...", "label": "supported|unsupported|contradicted|not_assessable", "evidence": "..." }}],
 "omissions": [{{"point": "...", "evidence": "..."}}],
 "language_errors": [{{"quote": "...", "type": "grammar|spelling|non_czech|unfinished|other"}}]}}"""

MODERNIZE_PROMPT = """Task given to the model: {instruction}
(The requested degree is LIGHT: replace archaic words, spellings and forms with their present-day
equivalents; keep the sentence structure, the content, names and numbers.)

HISTORICAL SOURCE:
<<<
{source}
>>>

MODERNIZED OUTPUT TO EVALUATE:
<<<
{output}
>>>

Annotate the output.
1. "meaning_errors": places where the output changes the meaning of the source: "type" is
   "changed" (different meaning, wrong word sense, changed name or number), "omitted" (content of
   the source is missing) or "added" (content not in the source). Give "source" (exact quotation
   from the SOURCE, null for added) and "output" (exact quotation from the OUTPUT, null for omitted).
2. "archaisms_left": archaic forms or words that remain in the output although a present-day
   equivalent exists, with an exact quotation from the OUTPUT.
3. "unnecessary_changes": rewrites beyond the light degree (restructured sentences, synonyms for
   words that are not archaic), with "source" and "output" quotations.
4. "language_errors": grammar or spelling errors of the output (exact OUTPUT quotation).

JSON format:
{{"meaning_errors": [{{"type": "changed|omitted|added", "source": "...", "output": "..."}}],
 "archaisms_left": [{{"output": "..."}}],
 "unnecessary_changes": [{{"source": "...", "output": "..."}}],
 "language_errors": [{{"output": "..."}}]}}"""

TRANSLATION_PROMPT = """Task given to the model: {instruction}

SOURCE ({src_lang}):
<<<
{source}
>>>

TRANSLATION ({tgt_lang}) TO EVALUATE:
<<<
{output}
>>>

List the errors of the translation. Legitimate alternative translations are not errors.
"errors": each with "type": "mistranslation" (meaning differs), "omission" (source content
missing), "addition" (content not in the source), "named_entity" (name, number, date or unit
wrong) or "fluency" (ungrammatical or unnatural {tgt_lang}); "severity": "major" (changes or loses
information) or "minor"; "source" (exact SOURCE quotation, null for additions and fluency) and
"output" (exact TRANSLATION quotation, null for omissions).

JSON format:
{{"errors": [{{"type": "...", "severity": "major|minor", "source": "...", "output": "..."}}]}}"""

JUDGES = {
    "summary_faithfulness": {"tasks": ["sum.abstractive"], "prompt": SUMMARY_PROMPT,
                             "lists": {"claims": ["claim", "label", "evidence"], "omissions": ["point", "evidence"],
                                       "language_errors": ["quote", "type"]},
                             "enums": {("claims", "label"): {"supported", "unsupported", "contradicted", "not_assessable"}},
                             "quotes": {("claims", "evidence"): "source", ("omissions", "evidence"): "source",
                                        ("language_errors", "quote"): "output"}},
    "modernization": {"tasks": ["hist.modernize"], "prompt": MODERNIZE_PROMPT,
                      "lists": {"meaning_errors": ["type", "source", "output"], "archaisms_left": ["output"],
                                "unnecessary_changes": ["source", "output"], "language_errors": ["output"]},
                      "enums": {("meaning_errors", "type"): {"changed", "omitted", "added"}},
                      "quotes": {("meaning_errors", "source"): "source", ("meaning_errors", "output"): "output",
                                 ("archaisms_left", "output"): "output", ("unnecessary_changes", "source"): "source",
                                 ("unnecessary_changes", "output"): "output", ("language_errors", "output"): "output"}},
    "translation_adequacy": {"tasks": ["tr.translate"], "prompt": TRANSLATION_PROMPT,
                             "lists": {"errors": ["type", "severity", "source", "output"]},
                             "enums": {("errors", "type"): {"mistranslation", "omission", "addition", "named_entity", "fluency"},
                                       ("errors", "severity"): {"major", "minor"}},
                             "quotes": {("errors", "source"): "source", ("errors", "output"): "output"}},
}
TASK_JUDGE = {"sum.abstractive": "summary_faithfulness", "hist.modernize": "modernization",
              "tr.translate": "translation_adequacy"}
LANG = {"cs": "Czech", "en": "English", "de": "German"}


def judge_messages(judge: str, case: dict, output: str) -> list[dict]:
    fill = {"instruction": case["instruction"]["core"], "source": case["input"]["text"], "output": output}
    if judge == "translation_adequacy":
        s, t = case["parameters"]["direction"].split("-")
        fill.update(src_lang=LANG[s], tgt_lang=LANG[t])
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": JUDGES[judge]["prompt"].format(**fill)}]


def judge_requests(cases: list[dict], predictions: dict[str, dict], tasks: set[str] | None = None,
                   model_label: str | None = None) -> list[dict]:
    """Judge requests for the valid outputs of judge-approach cases (plus tr.translate if asked).
    Invalid or missing outputs are not judged; they already count as failures."""
    from .score import evaluate_case
    reqs = []
    for c in cases:
        judge = TASK_JUDGE.get(c["task_id"])
        if not judge or (tasks is not None and c["task_id"] not in tasks) or c["variant"] != "main":
            continue
        rec = predictions.get(c["case_id"])
        ev = evaluate_case(c, rec)
        if not ev["format_valid"]:
            continue
        reqs.append({"id": f"{c['case_id']}#{judge}", "case_id": c["case_id"], "judge": judge,
                     "evaluated_model": model_label, "output": rec["output"],
                     "messages": judge_messages(judge, c, rec["output"]),
                     "response_format": {"type": "json_object"}, "temperature": 0.0, "max_output_tokens": 2048})
    return reqs


# ----------------------------------------------------------------------------- parsing

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def quote_found(quote: str | None, text: str) -> bool:
    """A quotation counts if it occurs in the text up to whitespace and case (judges reflow)."""
    if not quote:
        return False
    q = _norm(quote).strip("„“\"'…. ")
    return bool(q) and q in _norm(text)


def parse_judgement(judge: str, raw: str | None, source: str, output: str) -> tuple[dict | None, list[str]]:
    """Validate a judge answer. Returns (annotation with `_quote_ok` flags, problems). A
    judgement that is not valid JSON of the expected shape is rejected (re-run it)."""
    if raw is None:
        return None, ["missing judgement"]
    try:
        d = json.loads(unfence(raw).strip())
    except json.JSONDecodeError:
        return None, ["judgement is not valid JSON"]
    spec = JUDGES[judge]
    if not isinstance(d, dict):
        return None, ["judgement is not a JSON object"]
    problems = []
    texts = {"source": source, "output": output}
    for lst, fields in spec["lists"].items():
        items = d.get(lst, [])
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            return None, [f"{lst} must be a list of objects"]
        for x in items:
            for (l2, f), allowed in spec["enums"].items():
                if l2 == lst and x.get(f) not in allowed:
                    problems.append(f"{lst}.{f}={x.get(f)!r} not in {sorted(allowed)}")
            for (l2, f), where in spec["quotes"].items():
                if l2 == lst and x.get(f):
                    x.setdefault("_quote_ok", {})[f] = quote_found(x[f], texts[where])
        d[lst] = items
    return d, problems


def quote_rate(ann: dict) -> tuple[int, int]:
    ok = n = 0
    for v in ann.values():
        if isinstance(v, list):
            for x in v:
                for q in (x.get("_quote_ok") or {}).values():
                    n += 1
                    ok += q
    return ok, n


def judge_scores(judge: str, ann: dict, output: str) -> Score:
    nw = max(1, len(words(output)))
    s: Score = {}
    if judge == "summary_faithfulness":
        claims = ann["claims"]
        lab = [c.get("label") for c in claims]
        n = len(claims)
        bad = sum(x in ("unsupported", "contradicted") for x in lab)
        s["faithful"] = (float(bad == 0 and n > 0), 1)
        s["claim_precision"] = (sum(x == "supported" for x in lab), n)
        s["hallucination_rate"] = (bad, n)
        s["contradicted_rate"] = (sum(x == "contradicted" for x in lab), n)
        s["omissions"] = (len(ann["omissions"]), 1)
        s["language_errors_per_100w"] = (100 * len(ann["language_errors"]) / nw, 1)
        # a supported claim needs a quotation that is really in the source
        sup = [c for c in claims if c.get("label") == "supported"]
        s["supported_evidence_found"] = (sum((c.get("_quote_ok") or {}).get("evidence", False) for c in sup), len(sup))
    elif judge == "modernization":
        me = ann["meaning_errors"]
        s["meaning_preserved"] = (float(not me), 1)
        s["meaning_errors"] = (len(me), 1)
        s["archaisms_left_per_100w"] = (100 * len(ann["archaisms_left"]) / nw, 1)
        s["unnecessary_changes"] = (len(ann["unnecessary_changes"]), 1)
        s["language_errors_per_100w"] = (100 * len(ann["language_errors"]) / nw, 1)
    elif judge == "translation_adequacy":
        er = ann["errors"]
        major = sum(e.get("severity") == "major" for e in er)
        s["no_major_error"] = (float(major == 0), 1)
        s["major_errors_per_100w"] = (100 * major / nw, 1)
        s["errors_per_100w"] = (100 * len(er) / nw, 1)
    ok, n = quote_rate(ann)
    s["judge_quotes_found"] = (ok, n)
    return s


JUDGE_PRIMARY = {"summary_faithfulness": "faithful", "modernization": "meaning_preserved",
                 "translation_adequacy": "no_major_error"}


# ----------------------------------------------------------------------------- judge validation

PERTURBATIONS = ["none", "number", "negation", "name_swap", "added_sentence", "dropped_sentence"]
EXPECTED = {   # perturbation -> annotation lists in which the judge must report at least one item
    "summary_faithfulness": {"number": ["claims:contradicted", "claims:unsupported"],
                             "negation": ["claims:contradicted", "claims:unsupported"],
                             "name_swap": ["claims:contradicted", "claims:unsupported"],
                             "added_sentence": ["claims:unsupported", "claims:contradicted"]},
    "modernization": {"number": ["meaning_errors"], "negation": ["meaning_errors"], "name_swap": ["meaning_errors"],
                      "added_sentence": ["meaning_errors"], "dropped_sentence": ["meaning_errors"]},
    "translation_adequacy": {"number": ["errors:major"], "negation": ["errors:major"], "name_swap": ["errors:major"],
                             "added_sentence": ["errors:major"], "dropped_sentence": ["errors:major"]},
}
_NEG = [(r"\bje\b", "není"), (r"\bbyl\b", "nebyl"), (r"\bbyla\b", "nebyla"), (r"\bbylo\b", "nebylo"),
        (r"\bmá\b", "nemá"), (r"\bmohl\b", "nemohl"), (r"\bjsou\b", "nejsou"), (r"\bjest\b", "není"),
        (r"\bis\b", "is not"), (r"\bwas\b", "was not"), (r"\bhas\b", "has not")]


def perturb(text: str, kind: str, rng: random.Random, foreign: str) -> str | None:
    """Inject one known error into a correct text; None if the text offers no place for it."""
    if kind == "none":
        return text
    if kind == "number":
        nums = list(re.finditer(r"\d+", text))
        if not nums:
            return None
        m = rng.choice(nums)
        v = int(m.group())
        new = str(v + rng.choice([1, 2, 3, 10]) if v < 1000 else v + rng.choice([1, 2, 5]))
        return text[:m.start()] + new + text[m.end():]
    if kind == "negation":
        for pat, rep in rng.sample(_NEG, len(_NEG)):
            m = re.search(pat, text)
            if m:
                return text[:m.start()] + rep + text[m.end():]
        return None
    if kind == "name_swap":
        names = [m for m in re.finditer(r"(?<=[a-zá-ž,] )[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-zá-ž]{3,}", text)]
        distinct = sorted({m.group() for m in names})
        if len(distinct) < 2:
            return None
        m = rng.choice(names)
        other = rng.choice([x for x in distinct if x != m.group()])
        return text[:m.start()] + other + text[m.end():]
    if kind == "added_sentence":
        fs = [s for s in split_sentences(re.sub(r"\s+", " ", foreign)) if 6 <= len(words(s)) <= 30]
        return (text.rstrip() + " " + rng.choice(fs).strip()) if fs else None
    if kind == "dropped_sentence":
        ss = split_sentences(re.sub(r"\s+", " ", text))
        if len(ss) < 3:
            return None
        k = rng.randrange(len(ss))
        return " ".join(s.strip() for i, s in enumerate(ss) if i != k)
    raise ValueError(kind)


def _extractive_summary(text: str, n: int = 3) -> str | None:
    ss = [s.strip() for s in split_sentences(re.sub(r"\s+", " ", text)) if 6 <= len(words(s)) <= 40]
    return " ".join(ss[:n]) if len(ss) >= n else None


def validation_cases(cases: list[dict], seed: int = 0) -> list[dict]:
    """Fixed outputs with known errors for validating a judge before it is used.

    * sum.abstractive: the first three sentences of the source as a (faithful, extractive) summary,
      then perturbed.
    * hist.modernize: the source itself as the output (meaning unchanged, archaisms left), then
      perturbed.
    * tr.translate: the human reference translation, then perturbed.
    The added sentence comes from another case's source (same task), so it is unsupported."""
    out = []
    by_task: dict[str, list[dict]] = {}
    for c in cases:
        if c["variant"] == "main" and c["task_id"] in TASK_JUDGE:
            by_task.setdefault(c["task_id"], []).append(c)
    for tid, cs in by_task.items():
        judge = TASK_JUDGE[tid]
        for i, c in enumerate(cs):
            if tid == "sum.abstractive":
                base = _extractive_summary(c["input"]["text"])
            elif tid == "hist.modernize":
                base = c["input"]["text"]
            else:
                base = c["target"]["text"]
            if not base:
                continue
            foreign = cs[(i + 1) % len(cs)]["input"]["text"] if tid != "tr.translate" else \
                cs[(i + 1) % len(cs)]["target"]["text"]
            rng = random.Random(stable_hash(seed, "judge-validation", c["case_id"]))
            kinds = ["none"] + [k for k in PERTURBATIONS[1:] if k in EXPECTED[judge]]
            kind = kinds[i % len(kinds)]
            text = perturb(base, kind, rng, foreign)
            if text is None or (kind != "none" and text == base):
                kind, text = "none", base
            out.append({"id": f"{c['case_id']}#validation", "case_id": c["case_id"], "judge": judge,
                        "perturbation": kind, "output": text, "messages": judge_messages(judge, c, text),
                        "response_format": {"type": "json_object"}, "temperature": 0.0,
                        "max_output_tokens": 2048})
    return out


def flagged(judge: str, ann: dict, what: str) -> bool:
    lst, _, label = what.partition(":")
    items = ann.get(lst) or []
    return any(not label or label in (x.get("label"), x.get("type"), x.get("severity")) for x in items)


def validation_report(vcases: list[dict], judgements: dict[str, str], cases_by_id: dict[str, dict]) -> dict:
    """Detection rate of injected errors per perturbation and false-alarm rate on controls."""
    rows: dict[str, dict] = {}
    for v in vcases:
        judge, kind = v["judge"], v["perturbation"]
        case = cases_by_id[v["case_id"]]
        ann, probs = parse_judgement(judge, judgements.get(v["id"]), case["input"]["text"], v["output"])
        r = rows.setdefault(f"{judge}:{kind}", {"n": 0, "invalid": 0, "hit": 0})
        r["n"] += 1
        if ann is None:
            r["invalid"] += 1
            continue
        if kind == "none":
            meaning = {"summary_faithfulness": "claims:contradicted", "modernization": "meaning_errors",
                       "translation_adequacy": "errors:major"}[judge]
            hit = flagged(judge, ann, meaning) or (judge == "summary_faithfulness" and flagged(judge, ann, "claims:unsupported"))
        else:
            hit = any(flagged(judge, ann, w) for w in EXPECTED[judge][kind])
        r["hit"] += hit
    for k, r in rows.items():
        r["rate"] = r["hit"] / r["n"] if r["n"] else None
        r["meaning"] = "false_alarm_rate" if k.endswith(":none") else "detection_rate"
    return rows
