"""LLM-as-a-judge for the open-ended benchmark tasks (approach `judge`).

The judge does not give a 1-10 rating. It returns task-specific error annotations as JSON, with
quotations as evidence; the code checks the quotations and computes error counts and rates:

* `summary_faithfulness` (sum.abstractive): every claim of the summary labelled supported /
  unsupported / contradicted / not_assessable with a source quotation; omitted main points;
  language errors. Metrics: share of summaries without an unsupported or contradicted claim,
  share without an omitted main point, omissions per summary, claim precision, hallucination
  rate, language errors per 100 words.
* `modernization` (hist.modernize, degree light): meaning changes (changed, omitted, added),
  remaining archaic forms, unnecessary changes beyond the light degree, language errors.
  Metrics: share without a meaning change, share without a remaining archaism, archaisms and
  unnecessary changes, language errors.
No single judge metric ranks a model (KEY_METRICS): a short but true summary is faithful, a
copied historical text keeps its meaning.
* `translation_adequacy` (tr.translate, optional): mistranslations, omissions, additions,
  terminology / named-entity errors and fluency errors, with source and output quotations.

Validation of the judge (`validation_cases`): fixed outputs with known, deliberately injected
errors (a changed number, a negation, a swapped name, an added sentence from another document,
a dropped sentence) and unperturbed controls. A judge is accepted for the benchmark only if it
reports the injected errors at their place and rarely flags the controls (docs/benchmark.md, "Judge"). The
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

List the errors of the translation that a careful professional reviewer would correct. Not
errors: legitimate alternative translations, paraphrase, a changed sentence structure, translated
or adapted names of institutions, titles and works, a subject made explicit or left implicit, and
small losses of nuance that a reader would not notice.
"errors": each with "type": "mistranslation" (meaning differs), "omission" (source content
missing), "addition" (content not in the source), "named_entity" (name, number, date or unit
wrong) or "fluency" (ungrammatical or unnatural {tgt_lang}); "severity": "major" if a reader of
the translation would learn a different or incomplete fact (another action, actor, number, date,
place or name, a lost or added negation, a missing or added statement), otherwise "minor" (an
imprecise word, a lost nuance, register or style; the facts stay the same; if unsure, "minor");
"source" (exact SOURCE quotation, null for additions and fluency) and
"output" (exact TRANSLATION quotation, null for omissions).

JSON format:
{{"errors": [{{"type": "...", "severity": "major|minor", "source": "...", "output": "..."}}]}}"""

# The answer schema of each judge: list -> field -> rule. Every list must be present (it may be
# empty, except `claims`); every item must be an object with the listed fields.
#   enum:     the value must be one of the set
#   text:     a non-empty string (the judge's own words)
#   quote:    an exact quotation from the "source" or the "output"; a non-empty string unless
#             `optional_if` (field, values) holds for the item, then it may also be null
def _q(where, optional_if=None):
    return {"quote": where, "optional_if": optional_if}


JUDGES = {
    "summary_faithfulness": {
        "tasks": ["sum.abstractive"], "prompt": SUMMARY_PROMPT, "nonempty": {"claims"},
        "schema": {
            "claims": {"claim": {"text": True},
                       "label": {"enum": {"supported", "unsupported", "contradicted", "not_assessable"}},
                       "evidence": _q("source", ("label", {"unsupported", "not_assessable"}))},
            "omissions": {"point": {"text": True}, "evidence": _q("source")},
            "language_errors": {"quote": _q("output"),
                                "type": {"enum": {"grammar", "spelling", "non_czech", "unfinished", "other"}}}}},
    "modernization": {
        "tasks": ["hist.modernize"], "prompt": MODERNIZE_PROMPT, "nonempty": set(),
        "schema": {
            "meaning_errors": {"type": {"enum": {"changed", "omitted", "added"}},
                               "source": _q("source", ("type", {"added"})),
                               "output": _q("output", ("type", {"omitted"}))},
            "archaisms_left": {"output": _q("output")},
            "unnecessary_changes": {"source": _q("source"), "output": _q("output")},
            "language_errors": {"output": _q("output")}}},
    "translation_adequacy": {
        "tasks": ["tr.translate"], "prompt": TRANSLATION_PROMPT, "nonempty": set(),
        "schema": {
            "errors": {"type": {"enum": {"mistranslation", "omission", "addition", "named_entity", "fluency"}},
                       "severity": {"enum": {"major", "minor"}},
                       "source": _q("source", ("type", {"addition", "fluency"})),
                       "output": _q("output", ("type", {"omission"}))}}},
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
        reqs.append({**_request(c, judge, rec["output"]), "evaluated_model": model_label})
    return reqs


# ----------------------------------------------------------------------------- parsing

_QUOTE_STRIP = "„“\"'…. "
_OPENING = "„‚“\"'«("                 # what may open a sentence / close it (dropped_sentence)
_CLOSING = ".!?…“”‘’\"'»)"


def _norm_map(text: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed, case-folded text and, for each of its characters, the index of the
    character of `text` it comes from."""
    out, idx = [], []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
            prev_space = True
            continue
        prev_space = False
        for c in ch.casefold():
            out.append(c)
            idx.append(i)
    return "".join(out), idx


def _norm(s: str) -> str:
    return _norm_map(s)[0].strip()


def find_spans(quote: str | None, text: str) -> list[tuple[int, int]]:
    """Character spans of `text` where the quotation occurs, up to whitespace and case (judges
    reflow lines) and surrounding quotation marks or ellipses."""
    if not quote:
        return []
    q = _norm(quote)
    q = q.strip(_QUOTE_STRIP) or q.strip()     # a quotation of punctuation alone (".") stays as it is
    if not q:
        return []
    n, idx = _norm_map(text)
    spans, pos = [], n.find(q)
    while pos >= 0:
        spans.append((idx[pos], idx[pos + len(q) - 1] + 1))
        pos = n.find(q, pos + 1)
    return spans


def quote_found(quote: str | None, text: str) -> bool:
    return bool(find_spans(quote, text))


def parse_judgement(judge: str, raw: str | None, source: str, output: str) -> tuple[dict | None, list[str]]:
    """Validate a judge answer strictly against the judge's schema.

    Returns (annotation, problems). Any problem makes the judgement invalid (annotation None):
    not a JSON object, a missing list, an item that is not an object, a missing or mistyped
    field, a value outside its enum, a required quotation missing. Invalid judgements are re-run
    (`judge-score --retry-out`); they are never scored as "no errors found". A quotation that is
    present but cannot be found in the text does not invalidate the judgement; it is recorded in
    `_quote_ok` and reported as `judge_quotes_found`."""
    if raw is None:
        return None, ["missing judgement"]
    try:
        d = json.loads(unfence(raw).strip())
    except (json.JSONDecodeError, TypeError):
        return None, ["judgement is not valid JSON"]
    if not isinstance(d, dict):
        return None, ["judgement is not a JSON object"]
    spec = JUDGES[judge]
    texts = {"source": source, "output": output}
    problems: list[str] = []
    ann: dict = {}
    for lst, fields in spec["schema"].items():
        if lst not in d:
            problems.append(f"missing list {lst!r}")
            continue
        items = d[lst]
        if not isinstance(items, list):
            problems.append(f"{lst!r} is not a list")
            continue
        if lst in spec["nonempty"] and not items:
            problems.append(f"{lst!r} is empty")
        clean = []
        for k, x in enumerate(items):
            where = f"{lst}[{k}]"
            if not isinstance(x, dict):
                problems.append(f"{where} is not an object")
                continue
            item = {f: x.get(f) for f in fields}
            for f, rule in fields.items():
                v = x.get(f)
                if "enum" in rule:
                    if not isinstance(v, str) or v not in rule["enum"]:      # a list or object is invalid too
                        problems.append(f"{where}.{f}={v!r} not in {sorted(rule['enum'])}")
                elif "text" in rule:
                    if not isinstance(v, str) or not v.strip():
                        problems.append(f"{where}.{f} must be a non-empty string")
                else:
                    cond = rule["optional_if"]
                    key = x.get(cond[0]) if cond is not None else None
                    optional = isinstance(key, str) and key in cond[1]
                    if v is None and optional:
                        continue
                    if not isinstance(v, str) or not v.strip():     # "." is a quotation too
                        problems.append(f"{where}.{f} must be a quotation from the {rule['quote']}")
                        continue
                    item.setdefault("_quote_ok", {})[f] = quote_found(v, texts[rule["quote"]])
            clean.append(item)
        ann[lst] = clean
    if problems:
        return None, problems
    return ann, []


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
        lab = [c["label"] for c in claims]
        n = len(claims)
        bad = sum(x in ("unsupported", "contradicted") for x in lab)
        s["faithful"] = (float(bad == 0), 1)
        s["claim_precision"] = (sum(x == "supported" for x in lab), n)
        s["hallucination_rate"] = (bad, n)
        s["contradicted_rate"] = (sum(x == "contradicted" for x in lab), n)
        s["not_assessable_rate"] = (sum(x == "not_assessable" for x in lab), n)
        s["omissions"] = (len(ann["omissions"]), 1)
        s["no_omission"] = (float(not ann["omissions"]), 1)
        s["language_errors_per_100w"] = (100 * len(ann["language_errors"]) / nw, 1)
        # a supported claim needs a quotation that is really in the source
        sup = [c for c in claims if c["label"] == "supported"]
        s["supported_evidence_found"] = (sum((c.get("_quote_ok") or {}).get("evidence", False) for c in sup), len(sup))
    elif judge == "modernization":
        me = ann["meaning_errors"]
        s["meaning_preserved"] = (float(not me), 1)
        s["meaning_errors"] = (len(me), 1)
        s["archaisms_left_per_100w"] = (100 * len(ann["archaisms_left"]) / nw, 1)
        s["no_archaism_left"] = (float(not ann["archaisms_left"]), 1)
        s["unnecessary_changes"] = (len(ann["unnecessary_changes"]), 1)
        s["language_errors_per_100w"] = (100 * len(ann["language_errors"]) / nw, 1)
    elif judge == "translation_adequacy":
        er = ann["errors"]
        major = sum(e["severity"] == "major" for e in er)
        s["no_major_error"] = (float(major == 0), 1)
        s["major_errors_per_100w"] = (100 * major / nw, 1)
        s["errors_per_100w"] = (100 * len(er) / nw, 1)
    ok, n = quote_rate(ann)
    s["judge_quotes_found"] = (ok, n)
    return s


# Metrics reported side by side for each judge (none of them alone ranks a model: a trivial but
# true summary is faithful, a copied historical text preserves the meaning). The binary metrics
# marked `fail_invalid` count an invalid candidate output as a failure; the others are averaged
# over the judged outputs. Constraint compliance (score.constraints) and the automatic
# `copied_input` / `changed_chars` metrics are reported next to them.
KEY_METRICS = {
    "summary_faithfulness": [("faithful", "higher", True), ("no_omission", "higher", True),
                             ("omissions", "lower", False), ("hallucination_rate", "lower", False),
                             ("language_errors_per_100w", "lower", False)],
    "modernization": [("meaning_preserved", "higher", True), ("no_archaism_left", "higher", True),
                      ("archaisms_left_per_100w", "lower", False), ("unnecessary_changes", "lower", False),
                      ("language_errors_per_100w", "lower", False)],
    "translation_adequacy": [("no_major_error", "higher", True), ("major_errors_per_100w", "lower", False),
                             ("errors_per_100w", "lower", False)],
}


def judge_config(records: list[dict]) -> dict:
    """What identifies a judge run: the prompts (hashed) and the judge model settings that the
    runner recorded in each judgement record (`model`, `provider`, `settings`)."""
    import hashlib
    prompts = json.dumps([SYSTEM] + [JUDGES[j]["prompt"] for j in sorted(JUDGES)], ensure_ascii=False)
    cfgs = sorted({json.dumps({k: r.get(k) for k in ("model", "provider", "settings")}, sort_keys=True)
                   for r in records})
    return {"prompts_sha256": hashlib.sha256(prompts.encode()).hexdigest()[:16],
            "runs": [json.loads(c) for c in cfgs], "mixed": len(cfgs) > 1}


def judge_summary(cases: list[dict], predictions: dict[str, dict], judgements: dict[str, dict],
                  tasks: set[str] | None = None) -> tuple[dict, list[dict]]:
    """Judge metrics per task, and the requests to re-run (invalid or missing judgements).

    Every main case of a judge task is accounted for: `candidate_invalid` (format-invalid or
    missing output: not judged, a failure in the `fail_invalid` metrics), `judged`,
    `judge_invalid` and `judge_missing`. A task is `complete` only if every valid output has a
    valid judgement; reports and comparisons mark incomplete results and do not rank them."""
    from . import metrics as M
    from .score import evaluate_case
    per_task: dict[str, dict] = {}
    retry: list[dict] = []
    for c in cases:
        judge = TASK_JUDGE.get(c["task_id"])
        if not judge or c["variant"] != "main" or (tasks is not None and c["task_id"] not in tasks):
            continue
        t = per_task.setdefault(c["task_id"], {"judge": judge, "n": 0, "candidate_invalid": 0, "judged": 0,
                                               "judge_invalid": 0, "judge_missing": 0, "scores": [],
                                               "invalid_examples": []})
        t["n"] += 1
        rec = predictions.get(c["case_id"])
        if not evaluate_case(c, rec)["format_valid"]:
            t["candidate_invalid"] += 1
            t["scores"].append({m: (0.0, 1) for m, _, fail in KEY_METRICS[judge] if fail})
            continue
        rid = f"{c['case_id']}#{judge}"
        jr = judgements.get(rid)
        out = rec["output"]
        if jr is None:
            t["judge_missing"] += 1
            retry.append(_request(c, judge, out))
            continue
        ann, probs = parse_judgement(judge, jr.get("output"), c["input"]["text"], out)
        if ann is None:
            t["judge_invalid"] += 1
            if len(t["invalid_examples"]) < 5:
                t["invalid_examples"].append({"id": rid, "problems": probs[:3]})
            retry.append(_request(c, judge, out))
            continue
        t["judged"] += 1
        t["scores"].append(judge_scores(judge, ann, out))
    result = {}
    for tid, t in per_task.items():
        agg = M.aggregate(t.pop("scores"))
        result[tid] = {**t, "complete": t["judge_invalid"] == 0 and t["judge_missing"] == 0,
                       "key_metrics": [[m, better] for m, better, _ in KEY_METRICS[t["judge"]]],
                       "metrics": agg}
    return result, retry


def _request(c: dict, judge: str, output: str, rid: str | None = None) -> dict:
    return {"id": rid or f"{c['case_id']}#{judge}", "case_id": c["case_id"], "judge": judge, "output": output,
            "messages": judge_messages(judge, c, output), "response_format": {"type": "json_object"},
            "temperature": 0.0, "max_output_tokens": 2048}


# ----------------------------------------------------------------------------- judge validation

PERTURBATIONS = ["none", "number", "negation", "name_swap", "added_sentence", "dropped_sentence"]
# perturbation -> the annotation categories in which the judge must report the injected error
EXPECTED = {
    "summary_faithfulness": {"number": ["claims:contradicted", "claims:unsupported"],
                             "negation": ["claims:contradicted", "claims:unsupported"],
                             "name_swap": ["claims:contradicted", "claims:unsupported"],
                             "added_sentence": ["claims:unsupported", "claims:contradicted"]},
    "modernization": {"number": ["meaning_errors"], "negation": ["meaning_errors"], "name_swap": ["meaning_errors"],
                      "added_sentence": ["meaning_errors"], "dropped_sentence": ["meaning_errors"]},
    "translation_adequacy": {"number": ["errors:major"], "negation": ["errors:major"], "name_swap": ["errors:major"],
                             "added_sentence": ["errors:major"], "dropped_sentence": ["errors:major"]},
}
# what counts as a (false) alarm on an unperturbed control
CONTROL_ALARM = {"summary_faithfulness": ["claims:contradicted", "claims:unsupported"],
                 "modernization": ["meaning_errors"], "translation_adequacy": ["errors:major"]}
# initial acceptance thresholds (a sanity check; the sample is small)
THRESHOLDS = {"detection_rate": 0.8, "false_alarm_rate": 0.2, "invalid_rate": 0.02}

_NEG = [(r"\bje\b", "není"), (r"\bbyl\b", "nebyl"), (r"\bbyla\b", "nebyla"), (r"\bbylo\b", "nebylo"),
        (r"\bmá\b", "nemá"), (r"\bmohl\b", "nemohl"), (r"\bjsou\b", "nejsou"), (r"\bjest\b", "není"),
        (r"\bis\b", "is not"), (r"\bwas\b", "was not"), (r"\bhas\b", "has not")]


def _replace(text: str, start: int, end: int, new: str, old: str) -> dict:
    return {"text": text[:start] + new + text[end:], "output_spans": [(start, start + len(new))],
            "base_span": (start, end), "old": old, "new": new}


def perturb(text: str, kind: str, rng: random.Random, foreign: str, lines: bool = False) -> dict | None:
    """Inject one known error into a correct text. Returns {"text", "output_spans" (where the
    error is in the perturbed text), "base_span" (what was replaced or removed, in `text`), "old",
    "new"}, or None if the text offers no place for it. With `lines`, sentences are lines (added
    as a new line, a whole line dropped)."""
    if kind == "none":
        return {"text": text, "output_spans": [], "base_span": None, "old": None, "new": None}
    if kind == "number":
        nums = list(re.finditer(r"\d+", text))
        if not nums:
            return None
        m = rng.choice(nums)
        v = int(m.group())
        new = str(v + rng.choice([1, 2, 3, 10]) if v < 1000 else v + rng.choice([1, 2, 5]))
        return _replace(text, m.start(), m.end(), new, m.group())
    if kind == "negation":
        for pat, rep in rng.sample(_NEG, len(_NEG)):
            m = re.search(pat, text)
            if m:
                return _replace(text, m.start(), m.end(), rep, m.group())
        return None
    if kind == "name_swap":
        names = [m for m in re.finditer(r"(?<=[a-zá-ž,] )[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-zá-ž]{3,}", text)]
        distinct = sorted({m.group() for m in names})
        if len(distinct) < 2:
            return None
        m = rng.choice(names)
        other = rng.choice([x for x in distinct if x != m.group()])
        return _replace(text, m.start(), m.end(), other, m.group())
    if kind == "added_sentence":
        fs = [s.strip() for s in split_sentences(re.sub(r"\s+", " ", foreign)) if 6 <= len(words(s)) <= 30]
        if not fs:
            return None
        add = rng.choice(fs)
        head = text.rstrip() + ("\n" if lines else " ")
        return {"text": head + add, "output_spans": [(len(head), len(head) + len(add))], "base_span": None,
                "old": None, "new": add}
    if kind == "dropped_sentence":
        if lines:
            ls = text.split("\n")
            if len(ls) < 3:
                return None
            k = rng.randrange(len(ls))
            start = sum(len(x) + 1 for x in ls[:k])
            return {"text": "\n".join(x for i, x in enumerate(ls) if i != k), "output_spans": [],
                    "base_span": (start, start + len(ls[k])), "old": ls[k], "new": None, "line": k}
        ss = [s.strip() for s in split_sentences(re.sub(r"\s+", " ", text)) if s.strip()]
        if len(ss) < 3:
            return None
        k = rng.randrange(len(ss))
        sp = find_spans(ss[k], text)
        if not sp:
            return None
        a, b = sp[0]
        # find_spans leaves out the sentence's quotation marks and final punctuation: drop the
        # whole sentence with them, and the space after it (or before it, at the end of the text)
        while a > 0 and text[a - 1] in _OPENING:
            a -= 1
        while b < len(text) and text[b] in _CLOSING:
            b += 1
        while b < len(text) and text[b] in " \t":
            b += 1
        if b == len(text):
            while a > 0 and text[a - 1] in " \t":
                a -= 1
        return {"text": text[:a] + text[b:], "output_spans": [], "base_span": (a, b), "old": ss[k], "new": None}
    raise ValueError(kind)


def _extractive_summary(text: str, n: int = 3) -> str | None:
    ss = [s.strip() for s in split_sentences(re.sub(r"\s+", " ", text)) if 6 <= len(words(s)) <= 40]
    return " ".join(ss[:n]) if len(ss) >= n else None


def _sentence_at(text: str, span: tuple[int, int]) -> str:
    a = max(text.rfind(p, 0, span[0]) for p in ".!?\n") + 1
    ends = [i for i in (text.find(p, span[1]) for p in ".!?\n") if i >= 0]
    return text[a:(min(ends) + 1) if ends else len(text)].strip()


def validation_cases(cases: list[dict], seed: int = 0) -> list[dict]:
    """Fixed outputs with known errors for validating a judge before it is used.

    * sum.abstractive: the first three sentences of the source as a (faithful, extractive) summary,
      then perturbed.
    * hist.modernize: the source itself as the output (meaning unchanged, archaisms left), then
      perturbed.
    * tr.translate: the human reference translation, then perturbed (line-wise: the sources and
      references are line-aligned).
    Every case gives an unperturbed control and one output per perturbation kind that the text
    allows (a number needs a number, a name swap two names ...).
    The added sentence comes from another case of the same task, so it is unsupported.

    Each case records where the error is (`location`): spans in the judged output, spans in the
    source that correspond to it (the replaced token, the dropped sentence or line) and, for
    summaries whose claims are paraphrases, the perturbed sentence and the inserted token. A
    detection counts only if the judge reports an error in the expected category at that place."""
    out = []
    by_task: dict[str, list[dict]] = {}
    for c in cases:
        if c["variant"] == "main" and c["task_id"] in TASK_JUDGE:
            by_task.setdefault(c["task_id"], []).append(c)
    for tid, cs in by_task.items():
        judge = TASK_JUDGE[tid]
        for i, c in enumerate(cs):
            src = c["input"]["text"]
            if tid == "sum.abstractive":
                base = _extractive_summary(src)
            elif tid == "hist.modernize":
                base = src
            else:
                base = c["target"]["text"]
            if not base:
                continue
            foreign = cs[(i + 1) % len(cs)]["input"]["text"] if tid != "tr.translate" else \
                cs[(i + 1) % len(cs)]["target"]["text"]
            kinds = ["none"] + [k for k in PERTURBATIONS[1:] if k in EXPECTED[judge]]
            lines = tid == "tr.translate"
            for kind in kinds:
                rng = random.Random(stable_hash(seed, "judge-validation", c["case_id"], kind))
                p = perturb(base, kind, rng, foreign, lines=lines)
                if p is None or (kind != "none" and p["text"] == base):
                    continue                        # no place for this error in this text
                text = p["text"]
                # the corresponding place in the source
                src_spans: list[tuple[int, int]] = []
                if kind in ("number", "negation", "name_swap", "dropped_sentence"):
                    if tid == "hist.modernize":                 # the output was the source itself
                        src_spans = [p["base_span"]]
                    elif kind == "dropped_sentence" and lines:
                        k, src_lines = p["line"], src.split("\n")
                        if k < len(src_lines):
                            a = sum(len(x) + 1 for x in src_lines[:k])
                            src_spans = [(a, a + len(src_lines[k]))]
                    elif kind in ("number", "name_swap"):
                        src_spans = [m.span() for m in re.finditer(rf"(?<!\w){re.escape(p['old'])}(?!\w)", src)]
                loc = {"output_spans": p["output_spans"], "source_spans": src_spans,
                       "inserted": p["new"] if kind in ("number", "name_swap") else None,
                       "sentence": _sentence_at(text, p["output_spans"][0]) if p["output_spans"] else None}
                req = _request(c, judge, text, rid=f"{c['case_id']}#validation:{kind}")
                out.append({**req, "perturbation": kind, "location": loc})
    return out


def _in_category(x: dict, label: str) -> bool:
    return not label or label in (x.get("label"), x.get("type"), x.get("severity"))


def _overlaps(spans_a, spans_b) -> bool:
    return any(a0 < b1 and b0 < a1 for a0, a1 in spans_a for b0, b1 in spans_b)


def _content_words(s: str) -> set[str]:
    return {w.casefold() for w in words(s) if len(w) >= 3}


def located(item: dict, loc: dict, source: str, output: str) -> bool:
    """Does an annotation item point at the injected error? A quotation from the output that
    overlaps the error, a quotation from the source that overlaps its counterpart, or (summary
    claims, which are paraphrases) a claim containing the inserted number or name, or mostly
    made of the words of the perturbed sentence."""
    for f in ("output", "quote"):
        if isinstance(item.get(f), str) and _overlaps(find_spans(item[f], output), loc["output_spans"]):
            return True
    for f in ("source", "evidence"):
        if isinstance(item.get(f), str) and _overlaps(find_spans(item[f], source), loc["source_spans"]):
            return True
    claim = item.get("claim")
    if isinstance(claim, str):
        if loc.get("inserted"):
            return loc["inserted"].casefold() in claim.casefold()
        if loc.get("sentence"):
            cw = _content_words(claim)
            return bool(cw) and len(cw & _content_words(loc["sentence"])) >= 0.5 * len(cw)
    return False


LOCATED_KINDS = ("number", "negation", "name_swap")


def _located_false_alarms(vcases: list[dict], judgements: dict[str, dict], cases_by_id: dict[str, dict],
                          per_judge: dict[str, dict], seed: int = 0) -> None:
    """Diagnostic: does the judgement of the unperturbed control already report an alarm-category
    error at the places where a number, negation or name swap is injected? Unlike the whole-output
    false alarm, this does not depend on the rest of the known-good output being error-free (WMT
    references are not). Recomputes the perturbations of `validation_cases` (same seed)."""
    by_id = {v["id"]: v for v in vcases}
    for v in vcases:
        if v["perturbation"] not in LOCATED_KINDS:
            continue
        ctl = by_id.get(f"{v['case_id']}#validation:none")
        if ctl is None:
            continue
        case = cases_by_id[v["case_id"]]
        src, base = case["input"]["text"], ctl["output"]
        rng = random.Random(stable_hash(seed, "judge-validation", v["case_id"], v["perturbation"]))
        p = perturb(base, v["perturbation"], rng, "", lines=v["judge"] == "translation_adequacy")
        if p is None or p["text"] != v["output"] or not p.get("base_span"):
            continue
        ann, _ = parse_judgement(ctl["judge"], (judgements.get(ctl["id"]) or {}).get("output"), src, base)
        if ann is None:
            continue
        span = tuple(p["base_span"])
        loc = {"output_spans": [span], "source_spans": v["location"]["source_spans"], "inserted": None,
               "sentence": _sentence_at(base, span) if v["judge"] == "summary_faithfulness" else None}
        items = [x for w in CONTROL_ALARM[v["judge"]] for lst, _, lab in [w.partition(":")]
                 for x in ann.get(lst, []) if _in_category(x, lab)]
        lf = per_judge.setdefault(v["judge"], {"n": 0, "invalid": 0}).setdefault(
            "located_false_alarm", {"n": 0, "hit": 0})
        lf["n"] += 1
        lf["hit"] += any(located(x, loc, src, base) for x in items)
    for pj in per_judge.values():
        lf = pj.get("located_false_alarm")
        if lf:
            lf["rate"] = lf["hit"] / lf["n"]


def validation_report(vcases: list[dict], judgements: dict[str, dict], cases_by_id: dict[str, dict]) -> dict:
    """Detection of the injected errors per judge and perturbation (the judge must report an
    error of the expected category at the place of the error), false alarms on the controls,
    invalid judgements, and acceptance against THRESHOLDS. `category_hit_rate` (an error of the
    category anywhere) is a diagnostic only."""
    rows: dict[str, dict] = {}
    per_judge: dict[str, dict] = {}
    for v in vcases:
        judge, kind = v["judge"], v["perturbation"]
        case = cases_by_id[v["case_id"]]
        jr = judgements.get(v["id"])
        ann, probs = parse_judgement(judge, (jr or {}).get("output"), case["input"]["text"], v["output"])
        r = rows.setdefault(f"{judge}:{kind}", {"judge": judge, "task": case["task_id"], "perturbation": kind,
                                                "n": 0, "invalid": 0, "hit": 0, "category_hit": 0})
        pj = per_judge.setdefault(judge, {"n": 0, "invalid": 0})
        r["n"] += 1
        pj["n"] += 1
        if ann is None:
            r["invalid"] += 1
            pj["invalid"] += 1
            continue
        cats = CONTROL_ALARM[judge] if kind == "none" else EXPECTED[judge][kind]
        items = [x for w in cats for lst, _, lab in [w.partition(":")] for x in ann.get(lst, []) if _in_category(x, lab)]
        r["category_hit"] += bool(items)
        if kind == "none":
            r["hit"] += bool(items)
        else:
            r["hit"] += any(located(x, v["location"], case["input"]["text"], v["output"]) for x in items)
    _located_false_alarms(vcases, judgements, cases_by_id, per_judge)
    accepted = {}
    for k, r in rows.items():
        valid = r["n"] - r["invalid"]
        r["rate"] = r["hit"] / valid if valid else None
        r["category_hit_rate"] = r["category_hit"] / valid if valid else None
        if r["perturbation"] == "none":
            r["meaning"] = "false_alarm_rate"
            r["pass"] = r["rate"] is not None and r["rate"] <= THRESHOLDS["false_alarm_rate"]
        else:
            r["meaning"] = "detection_rate"
            r["pass"] = r["rate"] is not None and r["rate"] >= THRESHOLDS["detection_rate"]
        accepted.setdefault(r["judge"], []).append(r["pass"])
    for j, pj in per_judge.items():
        pj["invalid_rate"] = pj["invalid"] / pj["n"]
        pj["accepted"] = all(accepted.get(j, [False])) and pj["invalid_rate"] < THRESHOLDS["invalid_rate"]
    return {"thresholds": THRESHOLDS, "judge_config": judge_config([j for j in judgements.values() if j]),
            "rows": dict(sorted(rows.items())), "judges": per_judge}
