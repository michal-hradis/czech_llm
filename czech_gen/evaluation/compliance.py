"""Instruction compliance (#36): eval.instruction_compliance.

An upstream canonical record is presented (#24) as in eval.response_errors. The requirements are
the parts of the instruction the presenter composed from the record's parameters and the output
rendering: the stated clauses (number of queries, summary length, line breaks, ...; not those
that only describe the input, such as "Letopočty jsou v textu skryté"), the format clause and the
clause on what to answer when there is nothing. The core instruction (the task
itself) is not a requirement here: content correctness is eval.response_errors.

The response is the correct answer, or the correct answer with 1-2 deterministic violations,
each of exactly one requirement and checked mechanically:

* format     the answer in another offered rendering of the same target (the #3 format check of
             the requested rendering must fail on it; not with a layout requirement such as kept
             line breaks, which another rendering would break too); a JSON answer left unclosed; commentary
             around the answer when the format clause asks for the answer only;
* empty      for an empty target, a prose sentence instead of the prescribed empty answer;
* n_queries  one query fewer than asked;
* length     source sentences appended to a summary until it breaks its length limit (more
             sentences or words than asked);
* keep_line_breaks  the line breaks of the answer joined (paragraph breaks kept).

The target is a label per requirement: splněno / nesplněno. The correct answer is assumed to meet
every requirement (true by construction for deterministic records; silver for teacher records).

Run config (a task spec): as eval.response_errors (from_runs, from_tasks, max_words), parameters
n_violations (0-2).
"""

from __future__ import annotations

import random
import re

from czech_bench.text import words
from czech_tasks.checks import check_output

from .. import perturb, units
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject, Sampler
from ..schema import make_instance
from .responses import STRICT_RE, _render, present, upstream_index, upstream_info

VERSION = "1"
LABELS = ["splněno", "nesplněno"]
EMPTY_PROSE = ["V textu jsem nic takového nenašel.", "Nic takového se tu nevyskytuje.",
               "Text žádné takové údaje neobsahuje.", "Bohužel jsem nic nenašel."]
# stated clauses that describe the input or the procedure, not the response: not requirements
INFORMATIVE = {"years_masked", "words", "features", "anchor_first", "may_be_none", "feedback"}
# requirements on the layout of the answer: another rendering of the target would break them too
LAYOUT_PARAMS = {"keep_line_breaks", "keep_paragraphs", "output_scope", "preserve"}
SENTENCE_LIMIT = {"one_sentence": 1, "2-3_sentences": 3}
WORD_LIMIT = {"max_50_words": 50, "max_100_words": 100, "max_200_words": 200}


def requirements(p, rec: dict, ex: dict) -> list[dict]:
    """The composed requirement clauses of a presented example: [{key, text}] with key
    stated:<param> | format | empty, in instruction order (empty texts left out)."""
    tspec = p._tspec(rec)
    ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
    meta, shown = ex["meta"], ex["_shown"]
    fills = p.fill_values(rec, shown, meta["rendering"])
    out = []
    for s in meta["stated"]:
        i, k = map(int, s.split("."))
        st = tspec["stated"][i]
        txt = p.fill(st["text"][k], fills)
        if txt and st["param"] not in INFORMATIVE:
            out.append({"key": f"stated:{st['param']}", "text": txt})
    fmt = p.spec.formats[f"{ttype}.{meta['rendering']}"]
    f = meta["format"]
    if f["clause"] is not None and not f["omitted"]:
        out.append({"key": "format", "text": p.fill(fmt["clauses"][f["clause"]], fills)})
    if f.get("empty") is not None:
        out.append({"key": "empty", "text": fmt["empty"][f["empty"]]})
    if len({r["text"] for r in out}) != len(out) or not all(r["text"] and r["text"] in ex["_instruction"] for r in out):
        return []                                       # a clause not found verbatim: not used
    return out


def _is_empty(correct: str, reqs: list[dict]) -> bool:
    e = next((r["text"] for r in reqs if r["key"] == "empty"), None)
    c = correct.strip()
    return bool(e and c and len(c) <= 12 and c in e)


def violations(p, rec: dict, ex: dict, reqs: list[dict], rng: random.Random) -> list[dict]:
    """Candidate violations {key, kind, output}: each the correct answer changed so that it
    breaks exactly the requirement `key` (checked here)."""
    task = p.cat.task(rec["task_id"])
    ttype = task["canonical_target"]["type"]
    shown, rendering = ex["_shown"], ex["meta"]["rendering"]
    correct = ex["messages"][1]["content"]
    keys = {r["key"]: r["text"] for r in reqs}
    empty = _is_empty(correct, reqs)
    ctx = p._context(rec, shown)
    out = []
    if "format" in keys:
        if not empty and not any(k.split(":", 1)[-1] in LAYOUT_PARAMS for k in keys):
            for r2 in sorted(set(p.offered(rec)) - {rendering}):
                o2 = p._output(rec, r2, shown)
                if o2 and o2.strip() != correct.strip() and check_output(ttype, rendering, o2, **ctx):
                    out.append({"key": "format", "kind": f"rendering:{r2}", "output": o2})
        if rendering in perturb.JSON_RENDERINGS and correct.rstrip()[-1:] in "]}":
            o2 = perturb.apply_format(correct, {"kind": "unclosed"})
            if check_output(ttype, rendering, o2, **ctx):
                out.append({"key": "format", "kind": "unclosed", "output": o2})
        if STRICT_RE.search(keys["format"]):
            for kind, texts in (("preamble", perturb.PREAMBLES), ("epilogue", perturb.EPILOGUES)):
                t = rng.choice(texts)
                out.append({"key": "format", "kind": kind, "text": t,
                            "output": perturb.apply_format(correct, {"kind": kind, "text": t})})
    if "empty" in keys and empty and rendering not in perturb.JSON_RENDERINGS:
        out.append({"key": "empty", "kind": "prose", "output": rng.choice(EMPTY_PROSE)})
    tgt = shown["target"]
    params = rec["parameters"]
    if "stated:n_queries" in keys and ttype == "text_list" and len(tgt.get("items") or []) >= 2:
        fewer = {**tgt, "items": tgt["items"][:-1]}
        if "styles" in fewer:
            fewer["styles"] = fewer["styles"][:-1]
        o2 = _render(p, rec, rendering, shown, fewer)
        if o2 and o2 != correct:
            out.append({"key": "stated:n_queries", "kind": "fewer_items", "output": o2})
    if "stated:length" in keys and ttype == "text" and shown["input"].get("text"):
        o2 = _too_long(correct, shown["input"]["text"], params.get("length"))
        if o2:
            out.append({"key": "stated:length", "kind": "too_long", "output": o2})
    if "stated:keep_line_breaks" in keys and str(params.get("keep_line_breaks")).lower() == "true":
        joined = re.sub(r"(?<!\n)[ \t]*\n[ \t]*(?!\n)", " ", correct)      # paragraph breaks kept
        if correct.count("\n") - joined.count("\n") >= 2:
            out.append({"key": "stated:keep_line_breaks", "kind": "joined_lines", "output": joined})
    rng.shuffle(out)
    return out


def _too_long(summary: str, source: str, length: str | None) -> str | None:
    """The summary with source sentences appended until it breaks the length limit."""
    sents = [" ".join(source[a:b].strip().split("\n")[-1].split()) for a, b in units.sentence_spans(source)]
    sents = [x for x in sents if len(words(x)) >= 5 and x[-1:] in ".!?"]     # whole sentences, no headings
    if length in SENTENCE_LIMIT:
        need = SENTENCE_LIMIT[length] + 1
        have = len(units.sentence_spans(summary))
        add = sents[:max(1, need - have)]
        out = " ".join([summary.strip()] + add)
        return out if len(units.sentence_spans(out)) > SENTENCE_LIMIT[length] else None
    if length in WORD_LIMIT:
        out = summary.strip()
        for s in sents:
            if len(words(out)) > WORD_LIMIT[length]:
                break
            out += " " + s
        return out if len(words(out)) > WORD_LIMIT[length] else None
    return None


class ComplianceSampler(Sampler):
    """An upstream record of the sampled document, presented (#24), with its requirement clauses
    and a response that breaks n_violations of them."""
    name = "compliance_response"
    version = VERSION

    def __init__(self):
        self._presenter = None

    def presenter(self, cat):
        if self._presenter is None:
            from ..present import Presenter
            self._presenter = Presenter(cat)
        return self._presenter

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if not spec.get("from_runs"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_runs (runs of upstream records)")

    def make(self, ctx, task, spec, doc, stratum):
        p = self.presenter(ctx.cat)
        recs = upstream_index(spec["from_runs"], spec.get("from_tasks"), p).get(doc["id"])
        if not recs:
            return None
        rng = ctx.rng(task["id"], "comply", doc["id"])
        rec = recs[rng.randrange(len(recs))]
        params = ctx.parameters(task, spec, doc, source_task=rec["task_id"])
        n = int(params["n_violations"])
        epoch = rng.randrange(1000)
        ex = present(p, rec, ctx.seed, epoch)
        if ex is None:
            return None
        reqs = requirements(p, rec, ex)
        if len(reqs) < max(1, n):
            return None
        chosen, seen = [], set()
        for v in violations(p, rec, ex, reqs, rng):
            if v["key"] not in seen and len(chosen) < n:
                chosen.append(v)
                seen.add(v["key"])
        if len(chosen) != n:
            return None
        response = _combine(ex["messages"][1]["content"], chosen)
        if response is None:
            return None
        request = ex["messages"][0]["content"]
        if len(words(request)) + len(words(response)) > int(spec.get("max_words", 700)):
            return None
        ids = {r["key"]: f"q{i}" for i, r in enumerate(reqs, 1)}
        inp = {"request": request, "response": response, "requirements": {ids[r["key"]]: r["text"] for r in reqs}}
        fields = sorted({s["field"] for s in rec["sources"]})
        common = {"kind": "generated", "method": "deterministic", "from": fields}
        derived = [{"field": "request", "generator": "presenter", "generator_version": p.spec.version, **common,
                    "seed": ctx.seed, "epoch": epoch},
                   {"field": "response", "generator": "violations", "generator_version": VERSION, **common,
                    "upstream": upstream_info(rec), "correct": ex["messages"][1]["content"],
                    "rendering": ex["meta"]["rendering"],
                    "violations": [{"requirement": ids[v["key"]], "key": v["key"], "kind": v["kind"]} for v in chosen]}]
        derived += [{"field": f"requirements.{ids[r['key']]}", "generator": "presenter_clauses",
                     "generator_version": VERSION, "key": r["key"], **common} for r in reqs]
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[dict(s) for s in rec["sources"]], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


def _combine(correct: str, chosen: list[dict]) -> str | None:
    """One response breaking every chosen requirement: a whole-answer change (another rendering,
    joined lines, fewer items, a longer summary, an empty-answer sentence) first, then commentary
    or an unclosed JSON on top of it."""
    if not chosen:
        return correct
    whole = [v for v in chosen if v["kind"] not in ("preamble", "epilogue", "unclosed")]
    edge = [v for v in chosen if v["kind"] in ("preamble", "epilogue", "unclosed")]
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


def _entry(instance: dict) -> dict:
    return next(d for d in instance["derived"] if d["field"] == "response")


class ComplianceLabels(LocalGenerator):
    """eval.instruction_compliance: nesplněno for the violated requirements, splněno for the
    others."""
    name = "compliance_labels"
    version = VERSION
    method = "deterministic"
    tools = {"violations": f"czech_gen.evaluation.compliance (version {VERSION})"}

    def target(self, instance):
        broken = {v["requirement"] for v in _entry(instance)["violations"]}
        if not broken <= set(instance["input"]["requirements"]):
            raise Reject("a violation of an unknown requirement")
        return {"per_item": {q: [LABELS[1] if q in broken else LABELS[0]] for q in instance["input"]["requirements"]},
                "label_set": list(LABELS)}

    def validate(self, rec, target):
        d = _entry(rec)
        p = []
        n = int(rec["parameters"]["n_violations"])
        if len(d["violations"]) != n:
            p.append(f"{len(d['violations'])} violations, n_violations is {n}")
        if (rec["input"]["response"] == d["correct"]) != (n == 0):
            p.append("the response must equal the correct answer exactly when nothing is violated")
        if not all(t in rec["input"]["request"] for t in rec["input"]["requirements"].values()):
            p.append("a requirement is not quoted verbatim from the request")
        if (rec.get("provenance") or {}).get("mode") == "production" and d["upstream"].get("mode") != "production":
            p.append(f"a production record from a {d['upstream'].get('mode')} upstream record")
        return p


SAMPLERS = [ComplianceSampler()]
GENERATORS = [rechecked(ComplianceLabels)]
TASKS = {"eval.instruction_compliance": ("compliance_response", "compliance_labels")}
