"""Instruction compliance (#36): eval.instruction_compliance.

An upstream canonical record is presented (#24) as in eval.response_errors. The requirements are
the parts of the instruction the presenter composed that a program can check on a response, and
that apply to this request:

* format            the format clause: the #3 format check of the requested rendering passes,
                    and, when the clause asks for the answer alone (perturb.bare_clause), no
                    commentary from the known preamble/epilogue lists surrounds it;
* empty             the clause on what to answer when there is nothing, only when the target is
                    empty (otherwise it does not apply): the response is the prescribed answer;
* n_queries         the stated number of list items;
* length            the stated summary length (sentences or words of the answer text);
* keep_line_breaks  the stated "keep the line breaks" (true): as many line breaks as the correct
                    answer.

Other clauses (audience, style, ...) are not labelled: the deterministic route cannot check them.
Each requirement is identified by its clause (format, empty, stated.<index of the stated clause>),
with its parameter beside it, so two clauses on one parameter are two requirements.

The response is the correct answer or the correct answer with 1-2 violations. Content and length
violations change the canonical target and re-render it in the requested rendering (a longer
summary stays valid JSON); format violations change the rendered answer. **Every requirement is
then checked on the final response and on the correct answer**: the correct answer must meet all
of them (an upstream answer that does not, e.g. a teacher summary over its length, is not used),
and the response must break exactly the intended ones. A combination whose effects cannot be told
apart (a check not evaluable, another requirement broken as a side effect) is skipped.

The target is a label per requirement: splněno / nesplněno, the recorded check results.

Run config (a task spec): as eval.response_errors (from_runs, from_tasks, max_words), parameters
n_violations (0-2).
"""

from __future__ import annotations

import json
import random
import re

from czech_bench.text import words
from czech_tasks.checks import check_output

from .. import perturb, units
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject
from ..present.register import match
from ..schema import make_instance
from .responses import UpstreamSampler, _render, upstream_info

VERSION = "2"
LABELS = ["splněno", "nesplněno"]
EMPTY_PROSE = ["V textu jsem nic takového nenašel.", "Nic takového se tu nevyskytuje.",
               "Text žádné takové údaje neobsahuje.", "Bohužel jsem nic nenašel."]
SENTENCE_LIMIT = {"one_sentence": (1, 1), "2-3_sentences": (2, 3)}
WORD_LIMIT = {"max_50_words": 50, "max_100_words": 100, "max_200_words": 200}
EDGE_KINDS = ("preamble", "epilogue", "unclosed")


# ----------------------------------------------------------------------------- requirements

def requirements(p, rec: dict, ex: dict) -> list[dict]:
    """The checkable, applicable requirement clauses of a presented example, in instruction order:
    [{key, param, text, check}]. key: format | empty | stated.<i> (unique per clause); param: the
    semantic key (format, empty or the stated parameter); check: what `met` evaluates."""
    tspec = p._tspec(rec)
    ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
    meta, shown = ex["meta"], ex["_shown"]
    params = rec["parameters"]
    fills = p.fill_values(rec, shown, meta["rendering"])
    correct = ex["messages"][1]["content"]
    reg = meta.get("register", "neutral")             # the clauses were written in it (#65)

    def fill(t, v):
        return p.fill_addressed(t, v, reg)
    out = []
    for s in meta["stated"]:
        i, k = map(int, s.split("."))
        st = tspec["stated"][i]
        txt = fill(st["text"][k], fills)
        check = _stated_check(st["param"], params, ttype)
        if txt and check:
            out.append({"key": f"stated.{i}", "param": st["param"], "text": txt, "check": check})
    fmt = p.spec.formats[f"{ttype}.{meta['rendering']}"]
    f = meta["format"]
    if f["clause"] is not None and not f["omitted"]:
        txt = fill(fmt["clauses"][f["clause"]], fills)
        out.append({"key": "format", "param": "format", "text": txt,
                    "check": {"kind": "format", "bare": perturb.bare_clause(fmt["clauses"][f["clause"]])}})
    if f.get("empty") is not None:
        txt = match(fmt["empty"][f["empty"]], reg)
        quoted = re.findall(r"„([^“]+)“", txt)
        if quoted and correct.strip() in quoted:           # applies only to an empty answer
            out.append({"key": "empty", "param": "empty", "text": txt,
                        "check": {"kind": "empty", "answers": quoted}})
    if len({r["text"] for r in out}) != len(out) or not all(r["text"] and r["text"] in ex["_instruction"] for r in out):
        return []                                       # a clause not found verbatim (or twice): not used
    return out


def _stated_check(param: str, params: dict, ttype: str) -> dict | None:
    v = params.get(param)
    if param == "n_queries" and ttype == "text_list" and isinstance(v, int):
        return {"kind": "n_items", "n": v}
    if param == "length" and ttype == "text" and (v in SENTENCE_LIMIT or v in WORD_LIMIT):
        return {"kind": "length", "limit": v}
    if param == "keep_line_breaks" and str(v).lower() == "true":
        return {"kind": "line_breaks"}
    return None


# ----------------------------------------------------------------------------- checks

def answer_text(rendering: str, out: str) -> str | None:
    """The text of a text answer: the JSON wrapper's value; a non-JSON answer as it is (e.g. plain
    text where JSON was asked); None for broken JSON (its length cannot be told)."""
    if rendering != "json_wrapper" or not out.lstrip().startswith("{"):
        return out
    try:
        d = json.loads(out)
    except ValueError:
        return None
    return d["text"] if isinstance(d, dict) and isinstance(d.get("text"), str) else None


def list_items(out: str) -> list[str] | None:
    """The items of a text_list answer in any of its renderings, or None."""
    s = out.strip()
    if s.startswith("["):
        try:
            d = json.loads(s)
        except ValueError:
            return None
        return d if isinstance(d, list) else None
    lines = s.split("\n")
    if all(x.startswith("- ") for x in lines):
        return [x[2:] for x in lines]
    if all(re.match(r"\d+\. ", x) for x in lines):
        return [x.split(" ", 1)[1] for x in lines]
    if len(lines) == 1:
        return [x.strip() for x in s.split(",")]
    return None


def has_commentary(out: str) -> bool:
    s = out.strip()
    return any(s.startswith(t) for t in perturb.PREAMBLES) or any(s.endswith(t) for t in perturb.EPILOGUES)


def met(check: dict, response: str, correct: str, rendering: str, fmt_ctx: dict | None = None) -> bool | None:
    """Whether the response meets the requirement (None: cannot be told). `fmt_ctx`: the format
    checker's context (ttype and check_output keywords); without it the format check is not
    evaluable."""
    kind = check["kind"]
    if kind == "format":
        if fmt_ctx is None:
            return None
        ok = not check_output(fmt_ctx["ttype"], rendering, response, **fmt_ctx["ctx"])
        return ok and not (check["bare"] and has_commentary(response))
    if kind == "empty":
        return response.strip() in check["answers"]
    if kind == "n_items":
        items = list_items(response)
        return None if items is None else len(items) == check["n"]
    if kind == "length":
        t = answer_text(rendering, response)
        if t is None:
            return None
        if check["limit"] in SENTENCE_LIMIT:
            lo, hi = SENTENCE_LIMIT[check["limit"]]
            return lo <= len(units.sentence_spans(t)) <= hi
        return len(words(t)) <= WORD_LIMIT[check["limit"]]
    if kind == "line_breaks":
        return response.count("\n") == correct.count("\n")
    raise ValueError(f"unknown check {kind!r}")


def check_all(reqs: list[dict], response: str, correct: str, rendering: str, fmt_ctx: dict) -> dict | None:
    """{key: met} for every requirement, or None if one cannot be told."""
    out = {}
    for r in reqs:
        m = met(r["check"], response, correct, rendering, fmt_ctx)
        if m is None:
            return None
        out[r["key"]] = m
    return out


# ----------------------------------------------------------------------------- violations

def violations(p, rec: dict, ex: dict, reqs: list[dict], rng: random.Random) -> list[dict]:
    """Candidate violations {key, kind, output}: each the correct answer changed to break the
    requirement `key` (whether it breaks only that one is checked by the caller)."""
    task = p.cat.task(rec["task_id"])
    ttype = task["canonical_target"]["type"]
    shown, rendering = ex["_shown"], ex["meta"]["rendering"]
    correct = ex["messages"][1]["content"]
    ctx = p._context(rec, shown)
    tgt = shown["target"]
    out = []
    for r in reqs:
        c, key = r["check"], r["key"]
        if c["kind"] == "format":
            for r2 in sorted(set(p.offered(rec)) - {rendering}):
                o2 = p._output(rec, r2, shown)
                if o2 and o2.strip() != correct.strip() and check_output(ttype, rendering, o2, **ctx):
                    out.append({"key": key, "kind": f"rendering:{r2}", "output": o2})
            if rendering in perturb.JSON_RENDERINGS and correct.rstrip()[-1:] in "]}":
                out.append({"key": key, "kind": "unclosed", "output": perturb.apply_format(correct, {"kind": "unclosed"})})
            if c["bare"]:
                for kind, texts in (("preamble", perturb.PREAMBLES), ("epilogue", perturb.EPILOGUES)):
                    t = rng.choice(texts)
                    out.append({"key": key, "kind": kind, "text": t,
                                "output": perturb.apply_format(correct, {"kind": kind, "text": t})})
        elif c["kind"] == "empty" and rendering not in perturb.JSON_RENDERINGS:
            out.append({"key": key, "kind": "prose", "output": rng.choice(EMPTY_PROSE)})
        elif c["kind"] == "n_items" and len(tgt.get("items") or []) >= 2:
            fewer = {**tgt, "items": tgt["items"][:-1]}
            if "styles" in fewer:
                fewer["styles"] = fewer["styles"][:-1]
            o2 = _render(p, rec, rendering, shown, fewer)
            if o2 and o2 != correct:
                out.append({"key": key, "kind": "fewer_items", "output": o2})
        elif c["kind"] == "length" and shown["input"].get("text") and isinstance(tgt.get("text"), str):
            longer = _too_long(tgt["text"], shown["input"]["text"], c["limit"])
            o2 = longer and _render(p, rec, rendering, shown, {**tgt, "text": longer})
            if o2:
                out.append({"key": key, "kind": "too_long", "output": o2})
        elif c["kind"] == "line_breaks":
            joined = re.sub(r"(?<!\n)[ \t]*\n[ \t]*(?!\n)", " ", correct)      # paragraph breaks kept
            if correct.count("\n") - joined.count("\n") >= 2:
                out.append({"key": key, "kind": "joined_lines", "output": joined})
    rng.shuffle(out)
    return out


def _sentence(chunk: str) -> str:
    """A source sentence on one line: its lines joined, a heading line before it left out (a line
    without final punctuation followed by a capitalized line, or before a blank line)."""
    lines = [x.strip() for x in chunk.strip().split("\n\n")[-1].split("\n")]
    while len(lines) > 1 and lines[0][-1:] not in ".!?,;:-" and lines[1][:1].isupper():
        lines.pop(0)
    return " ".join(" ".join(lines).split())


def _too_long(summary: str, source: str, length: str | None) -> str | None:
    """The summary text with source sentences appended until it breaks the length limit."""
    sents = [_sentence(source[a:b]) for a, b in units.sentence_spans(source)]
    sents = [x for x in sents if len(words(x)) >= 5 and x[-1:] in ".!?"]     # whole sentences, no headings
    if length in SENTENCE_LIMIT:
        hi = SENTENCE_LIMIT[length][1]
        have = len(units.sentence_spans(summary))
        out = " ".join([summary.strip()] + sents[:max(1, hi + 1 - have)])
        return out if len(units.sentence_spans(out)) > hi else None
    if length in WORD_LIMIT:
        out = summary.strip()
        for s in sents:
            if len(words(out)) > WORD_LIMIT[length]:
                break
            out += " " + s
        return out if len(words(out)) > WORD_LIMIT[length] else None
    return None


def _combine(correct: str, chosen: list[dict]) -> str | None:
    """One response with every chosen violation: a whole-answer change (another rendering, joined
    lines, fewer items, a longer summary, an empty-answer sentence) first, then commentary on top
    of it; an unclosed JSON only alone. Whether the result breaks exactly the chosen requirements
    is checked by the caller."""
    if not chosen:
        return correct
    whole = [v for v in chosen if v["kind"] not in EDGE_KINDS]
    edge = [v for v in chosen if v["kind"] in EDGE_KINDS]
    if len(whole) > 1 or len(edge) > 1:
        return None
    out = whole[0]["output"] if whole else correct
    if edge:
        e = edge[0]
        if e["kind"] == "unclosed":
            if whole:
                return None
            out = e["output"]
        else:
            out = perturb.apply_format(out, {"kind": e["kind"], "text": e["text"]})
    return out


def comply(p, rec: dict, ex: dict, n: int, rng: random.Random, tries: int = 6):
    """(requirements, response, chosen violations, check results) with exactly n requirements
    broken, every one checked on the final response; or None."""
    reqs = requirements(p, rec, ex)
    if len(reqs) < max(1, n):
        return None
    ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
    rendering, correct = ex["meta"]["rendering"], ex["messages"][1]["content"]
    fmt_ctx = {"ttype": ttype, "ctx": p._context(rec, ex["_shown"])}
    base = check_all(reqs, correct, correct, rendering, fmt_ctx)
    if base is None or not all(base.values()):
        return None                     # the upstream answer itself does not meet a requirement
    if n == 0:
        return reqs, correct, [], base
    cands = violations(p, rec, ex, reqs, rng)
    for _ in range(tries):
        chosen, seen = [], set()
        for v in cands:
            if v["key"] not in seen and len(chosen) < n:
                chosen.append(v)
                seen.add(v["key"])
        if len(chosen) != n:
            return None
        response = _combine(correct, chosen)
        res = None if response is None else check_all(reqs, response, correct, rendering, fmt_ctx)
        if res is not None and {k for k, ok in res.items() if not ok} == seen:
            return reqs, response, chosen, res
        rng.shuffle(cands)
    return None


# ----------------------------------------------------------------------------- sampler

class ComplianceSampler(UpstreamSampler):
    """An upstream record of the sampled document, presented (#24), with its checkable
    requirement clauses and a response that breaks n_violations of them."""
    name = "compliance_response"
    version = VERSION
    salt = "comply"

    def make(self, ctx, task, spec, doc, stratum):
        up = self.upstream(ctx, task, spec, doc)
        if up is None:
            return None
        p, rec, rng, params, epoch, ex = up
        made = comply(p, rec, ex, int(params["n_violations"]), rng)
        if made is None:
            return None
        reqs, response, chosen, checks = made
        request = ex["messages"][0]["content"]
        if len(words(request)) + len(words(response)) > int(spec.get("max_words", 700)):
            return None
        ids = {r["key"]: f"q{i}" for i, r in enumerate(reqs, 1)}
        inp = {"request": request, "response": response, "requirements": {ids[r["key"]]: r["text"] for r in reqs}}
        common, req_entry = self.request_entry(p, rec, ctx.seed, epoch)
        derived = [req_entry,
                   {"field": "response", "generator": "violations", "generator_version": VERSION, **common,
                    "upstream": upstream_info(rec), "correct": ex["messages"][1]["content"],
                    "rendering": ex["meta"]["rendering"],
                    "violations": [{"requirement": ids[v["key"]], "key": v["key"], "kind": v["kind"]} for v in chosen],
                    "checks": {ids[k]: ok for k, ok in checks.items()}}]
        derived += [{"field": f"requirements.{ids[r['key']]}", "generator": "presenter_clauses",
                     "generator_version": VERSION, "key": r["key"], "param": r["param"], "check": r["check"], **common}
                    for r in reqs]
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[dict(s) for s in rec["sources"]], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


# ----------------------------------------------------------------------------- generator

def _entry(instance: dict) -> dict:
    return next(d for d in instance["derived"] if d["field"] == "response")


class ComplianceLabels(LocalGenerator):
    """eval.instruction_compliance: the recorded check of every requirement on the response
    (nesplněno for the broken ones)."""
    name = "compliance_labels"
    version = VERSION
    method = "deterministic"
    tools = {"violations": f"czech_gen.evaluation.compliance (version {VERSION})"}

    def target(self, instance):
        checks = _entry(instance)["checks"]
        if set(checks) != set(instance["input"]["requirements"]):
            raise Reject("the checks do not cover exactly the requirements")
        return {"per_item": {q: [LABELS[0] if checks[q] else LABELS[1]] for q in instance["input"]["requirements"]},
                "label_set": list(LABELS)}

    def validate(self, rec, target):
        d = _entry(rec)
        p = []
        n = int(rec["parameters"]["n_violations"])
        broken = {q for q, ok in d["checks"].items() if not ok}
        if len(d["violations"]) != n or broken != {v["requirement"] for v in d["violations"]}:
            p.append(f"the broken requirements {sorted(broken)} are not the {n} intended violations")
        if (rec["input"]["response"] == d["correct"]) != (n == 0):
            p.append("the response must equal the correct answer exactly when nothing is violated")
        if not all(t in rec["input"]["request"] for t in rec["input"]["requirements"].values()):
            p.append("a requirement is not quoted verbatim from the request")
        # the checks that need no presenter context are recomputed from the record
        resp, correct = rec["input"]["response"], d["correct"]
        for e in rec["derived"]:
            if e["field"].startswith("requirements.") and e["check"]["kind"] != "format":
                q = e["field"].split(".", 1)[1]
                m = met(e["check"], resp, correct, d["rendering"])
                if m is not None and m != d["checks"].get(q):
                    p.append(f"requirement {q}: recomputed check {m}, recorded {d['checks'].get(q)}")
                if met(e["check"], correct, correct, d["rendering"]) is False:
                    p.append(f"requirement {q}: the correct answer does not meet it")
        if (rec.get("provenance") or {}).get("mode") == "production" and d["upstream"].get("mode") != "production":
            p.append(f"a production record from a {d['upstream'].get('mode')} upstream record")
        return p


SAMPLERS = [ComplianceSampler()]
GENERATORS = [rechecked(ComplianceLabels)]
TASKS = {"eval.instruction_compliance": ("compliance_response", "compliance_labels")}
