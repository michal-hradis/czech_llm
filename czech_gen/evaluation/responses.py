"""Flawed responses with known errors (#36): eval.response_errors and eval.refine.

An upstream canonical record (a #22 deterministic or #23 teacher record of an earlier run) is
presented as a student example with the #24 presenter: the request (instruction and input) and
its correct answer. Controlled perturbations (czech_gen/perturb.py) then make 0-3 known errors:
content errors on the canonical target, re-rendered in the same output format, and format errors
on the rendered answer. The error records are the difference between the correct and the flawed
answer, so both targets are deterministic:

* eval.response_errors: the errors of the response (type, the erroneous text of the response,
  what the correct answer has), none for a correct response;
* eval.refine: the corrected response (the correct answer), optionally given feedback that
  names the errors.

The upstream record's correctness carries over: an answer from a teacher record is silver, so
these records are silver too (the response's `derived` entry records the upstream generation
and run mode). A production run accepts only production upstream records.

Run config (a task spec):

    eval.response_errors:
      n: 40
      sampler: flawed_response
      generator: response_errors
      from_runs: [data/generation/det-22]     # runs whose accepted records are presented
      from_tasks: [seg.reorder, ...]          # optional: only these upstream tasks
      parameters: {n_errors: {choice: {0: 1, 1: 2, 2: 1}}}
      format_share: 0.25                      # share of the errors that are format errors
      max_words: 700                          # request and response together
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from czech_bench.text import words
from czech_corpus.utils import stable_hash
from czech_tasks.render import NotDetermined, render

from .. import perturb
from ..det.common import rechecked
from ..interfaces import LocalGenerator, Reject, Sampler
from ..schema import make_instance
from ..store import read_records

VERSION = "2"           # 2: changed years stay possible years (#66)
FIELDS = {"typ": {"type": "enum", "enum": perturb.ERROR_TYPES, "required": True},
          "uryvek": {"type": "str", "verbatim": True, "in": "response"},
          "spravne": {"type": "str"}}
# renderings whose answers change as a whole when one item changes (renumbered or re-serialized
# items): a localized error record would quote most of the answer, so they are not used here
NOT_LOCALIZABLE = {("segmentation", "json_segments"), ("segmentation", "numbered_segments"),
                   ("ordering", "reordered_text"), ("ordering", "renumbered_items"),
                   ("ranking", "reordered_passages"), ("item_selection", "marked_items")}

# Content errors per upstream task (task -> policy). A perturbation proves a synthetic difference,
# not an error: only op kinds that are errors for *this* task are listed. Tasks not listed get
# format errors only. Policy keys besides `ops` are perturb.Ctx fields (ordinal_gap, grade_gap,
# unique_order, exhaustive). The rules, in short:
# * exact deterministic targets (corruption tasks with a known original, UD gold, synthetic
#   flags): a reverted/wrong correction, a changed correct word, a wrong tag or lemma, a merged
#   or split sentence, a flag missing or added;
# * known facts with a single answer: the intruder is a sentence of another document, so naming
#   an original sentence is wrong; a decade at least two decades off;
# * no swaps in seg.reorder (two sentences may read as well in either order) and no
#   neighbouring positions in seg.insertion_point;
# * silver (teacher) targets: only perturbations that are wrong whatever the teacher missed: a
#   number of the source changed into one the source does not contain; a NER span cut short or
#   given another type; passages swapped across two grades or more; a repeated list item. No
#   dropped or added NER spans, highlights or queries (the annotation is not exhaustive and
#   "at most N" lists may leave items out), no relabelled relevance.
_CORRECTION = {"ops": {"revert", "wrong", "spurious"}}
POLICY: dict[str, dict] = {
    "corr.diacritics_restore": _CORRECTION, "corr.ocr_correct": _CORRECTION,
    "corr.punctuation_restore": _CORRECTION, "corr.spelling_correct": _CORRECTION,
    "corr.whitespace_hyphenation": _CORRECTION, "corr.ocr_flag": {"ops": {"revert", "spurious"}},
    "morph.lemmatize": {"ops": {"lemma"}}, "morph.pos_tag": {"ops": {"upos"}},
    "morph.feature_identify": {"ops": {"feat"}},
    "seg.split": {"ops": {"merge", "split"}},
    "seg.reorder": {"ops": {"drop"}},
    "seg.intruder": {"ops": {"wrong_id", "spurious"}},
    "cls.period_estimate": {"ops": {"relabel"}, "ordinal_gap": 2},
    "ext.ner": {"ops": {"relabel", "truncate"}},
    "ret.rerank": {"ops": {"swap"}, "grade_gap": 2},
    "ret.query_generate": {"ops": {"duplicate"}},
    "hist.modernize": {"ops": {"number"}}, "sum.abstractive": {"ops": {"number"}},
    "tr.translate": {"ops": {"number"}},
}
# gold upstream methods (synthetic targets with a known original, treebank annotation); any other
# method (teacher, hybrid, tool) gives a silver target
GOLD_METHODS = {"deterministic", "annotation"}
# silver upstream records: never more than these, whatever the policy says
SILVER_OPS = {"number", "relabel", "truncate", "swap", "duplicate"}


def task_policy(task_id: str, silver: bool) -> tuple[set[str], dict]:
    """(allowed op kinds, perturb.Ctx settings) for an upstream task."""
    pol = dict(POLICY.get(task_id) or {})
    ops = set(pol.pop("ops", set()))
    if silver:
        ops &= SILVER_OPS                # e.g. no lemma/tag changes: a teacher's tag may be the error
    return ops, pol

# feedback for eval.refine: per error type, wording that names the place (and with_value: the fix)
FEEDBACK = {
    perturb.MISSING: ["V odpovědi chybí „{spravne}“.", "Odpověď vynechává „{spravne}“."],
    perturb.EXTRA: ["„{uryvek}“ do odpovědi nepatří.", "Odpověď obsahuje navíc „{uryvek}“."],
    perturb.VALUE: ["„{uryvek}“ je chybně, správně má být „{spravne}“.", "Místo „{uryvek}“ má být „{spravne}“."],
    perturb.ORDER: ["Pořadí „{uryvek}“ je špatné, správně je „{spravne}“.", "„{uryvek}“ jsou ve špatném pořadí."],
    perturb.IDENT: ["Identifikátor „{uryvek}“ je chybný, správný je „{spravne}“.", "„{uryvek}“ je nesprávný identifikátor."],
    perturb.FORMAT: ["Odpověď nedodržuje požadovaný formát: „{uryvek}“.", "Formát odpovědi není podle zadání („{uryvek}“)."],
    perturb.UNFIXED: ["„{uryvek}“ zůstalo neopravené, má být „{spravne}“.", "Chyba „{uryvek}“ není opravena."],
    perturb.CHANGED: ["„{uryvek}“ bylo zbytečně změněno, původně „{spravne}“.", "Slovo „{uryvek}“ se nemělo měnit."],
}
FEEDBACK_NULL = {"uryvek": {perturb.FORMAT: "Odpověď nedodržuje požadovaný formát (chybí „{spravne}“)."},
                 "spravne": {perturb.FORMAT: "Odpověď nedodržuje požadovaný formát: „{uryvek}“ tam nepatří.",
                             perturb.VALUE: "„{uryvek}“ je chybně."}}


def feedback_text(errors: list[dict], rng: random.Random) -> str:
    lines = []
    for e in errors:
        typ = e["typ"]
        if e["uryvek"] is None:
            cands = [FEEDBACK_NULL["uryvek"].get(typ, FEEDBACK[perturb.MISSING][0])]
        elif e["spravne"] is None:
            cands = [FEEDBACK_NULL["spravne"].get(typ, FEEDBACK[perturb.EXTRA][0])]
        else:
            cands = [c for c in FEEDBACK[typ] if "{" in c]
        lines.append("- " + rng.choice(cands).format(uryvek=e["uryvek"], spravne=e["spravne"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- upstream records

_UPSTREAM: dict[tuple, dict[str, list[dict]]] = {}


def run_path(run: str) -> Path:
    """A from_runs entry: a path, in which environment variables are expanded (e.g.
    $CZECH_CORPUS_DATA/generation/prod-local); an unset variable or a directory without records
    is an error (it would silently give no upstream records)."""
    expanded = os.path.expandvars(run)
    if "$" in expanded:
        raise ValueError(f"from_runs: {run!r} names an unset environment variable")
    if not (Path(expanded) / "records.jsonl").exists():
        raise ValueError(f"from_runs: {expanded} has no records.jsonl")
    return Path(expanded)


def upstream_index(runs: list[str], tasks: list[str] | None, presenter,
                   mode: str | None = None) -> dict[str, list[dict]]:
    """Accepted upstream records the presenter can show, by primary document. A production run
    (`mode`) sees only production upstream records, so it never samples one it must reject.
    Records a content rule keeps out of training (present/export.py) are never taken: their
    answer would be the correct one of a response-evaluation record."""
    from ..present.export import CONTENT_RULES, content_problem
    key = (tuple(runs), tuple(tasks or ()), id(presenter), mode)
    if key not in _UPSTREAM:
        idx: dict[str, list[dict]] = {}
        for run in runs:
            for rec in read_records(run_path(run)).values():
                if rec["validation"]["status"] != "accepted" or (tasks and rec["task_id"] not in tasks):
                    continue
                if content_problem(rec, list(CONTENT_RULES)):   # never shown as a correct answer
                    continue
                if not presenter.supported(rec):
                    continue
                if mode == "production" and (rec.get("provenance") or {}).get("mode") != "production":
                    continue
                prim = next((s for r in ("main", "context") for s in rec["sources"] if s["role"] == r), None)
                if prim:
                    idx.setdefault(prim["doc_id"], []).append(rec)
        for v in idx.values():
            v.sort(key=lambda r: r["record_id"])
        _UPSTREAM[key] = idx
    return _UPSTREAM[key]


def upstream_info(rec: dict) -> dict:
    g = rec["generation"]
    return {"record_id": rec["record_id"], "task_id": rec["task_id"], "method": g.get("method"),
            "generator": g.get("generator"), "model": g.get("model"),
            "mode": (rec.get("provenance") or {}).get("mode"),
            "run_fingerprint": (rec.get("provenance") or {}).get("run_fingerprint")}


# ----------------------------------------------------------------------------- flawed answers

def _render(presenter, rec, rendering, shown, target) -> str | None:
    ttype = presenter.cat.task(rec["task_id"])["canonical_target"]["type"]
    opts = presenter.render_options(rec, rendering)
    if shown["items_field"]:
        opts.setdefault("items", shown["input"][shown["items_field"]])
    try:
        return render(ttype, rendering, perturb.clean(target), shown["input"].get("text"), **opts)
    except (NotDetermined, KeyError, ValueError, IndexError, TypeError):
        return None


def _apply(ttype, tgt, ops, pctx) -> dict | None:
    """The perturbed target, or None when an op does not apply to it (never a crash)."""
    try:
        return perturb.apply_ops(ttype, tgt, ops, pctx)
    except (KeyError, ValueError, IndexError, TypeError, StopIteration):
        return None


def format_clause(presenter, ex: dict) -> str | None:
    """The format clause the example's instruction contains (None: omitted, or in the core)."""
    f = ex["meta"]["format"]
    if f.get("own") or f.get("omitted") or f.get("clause") is None:
        return None
    ttype = presenter.cat.task(ex["meta"]["task_id"])["canonical_target"]["type"]
    return presenter.spec.formats[f"{ttype}.{ex['meta']['rendering']}"]["clauses"][f["clause"]]


def flawed_answer(presenter, rec: dict, ex: dict, n_errors: int, rng: random.Random,
                  format_share: float = 0.25, tries: int = 8) -> tuple[str, list[dict], list[dict]] | None:
    """(flawed answer, error records, ops) with exactly n_errors localized errors, or None."""
    correct = ex["messages"][1]["content"]
    if n_errors == 0:
        return correct, [], []
    task = presenter.cat.task(rec["task_id"])
    ttype = task["canonical_target"]["type"]
    shown, rendering = ex["_shown"], ex["meta"]["rendering"]
    tgt = shown["target"]
    ls = tgt.get("label_set") if isinstance(tgt.get("label_set"), list) else task["canonical_target"].get("label_set")
    items_field = shown["items_field"]
    silver = rec["generation"].get("method") not in GOLD_METHODS
    allowed, settings = task_policy(rec["task_id"], silver)
    pctx = perturb.Ctx(source=shown["input"].get("text"), items=shown["input"].get(items_field) if items_field else None,
                       label_set=ls if isinstance(ls, list) else None, params=rec["parameters"], **settings)
    bare = perturb.bare_clause(format_clause(presenter, ex))
    for _ in range(tries):
        content = perturb.content_ops(ttype, tgt, pctx, rng, allowed)
        fmts = perturb.format_ops(rendering, correct, rng, bare)
        n_fmt = 1 if fmts and (rng.random() < format_share or not content) else 0
        chosen: list[dict] = []
        singles: list[tuple[str, str]] = []
        for op in content:
            if len(chosen) >= n_errors - n_fmt:
                break
            if not perturb.compatible(chosen + [op]):
                continue
            one = _apply(ttype, tgt, [op], pctx)
            single = None if one is None else _render(presenter, rec, rendering, shown, one)
            if single is None or single == correct:
                continue
            chosen.append(op)
            singles.append((op["typ"], single, op["kind"] in perturb.WHOLE_KINDS))
        if len(chosen) + n_fmt != n_errors:
            continue
        both = _apply(ttype, tgt, chosen, pctx) if chosen else None
        flawed = (None if both is None else _render(presenter, rec, rendering, shown, both)) if chosen else correct
        if flawed is None:
            continue
        ops = list(chosen)
        try:
            errs = perturb.localize(correct, flawed, singles) if chosen else []
            if n_fmt:
                flawed, errs = perturb.with_format_error(flawed, errs, fmts[0])
                ops.append(fmts[0])
            if perturb.undo(flawed, errs) != correct:
                continue
        except (perturb.Unlocalizable, ValueError):
            continue
        return flawed, errs, ops
    return None


def present(p, rec: dict, seed: int, epoch: int) -> dict | None:
    """The record presented (#24) in a rendering whose errors can be localized. The same rule
    holds for correct and flawed responses, so the rendering says nothing about the errors."""
    ttype = p.cat.task(rec["task_id"])["canonical_target"]["type"]
    ex = p.example(rec, seed=seed, epoch=epoch, private=True)
    if ex is None or (ttype, ex["meta"]["rendering"]) not in NOT_LOCALIZABLE:
        return ex
    for r in sorted(p.offered(rec)):
        if (ttype, r) not in NOT_LOCALIZABLE:
            ex = p.example(rec, seed=seed, epoch=epoch, rendering=r, private=True)
            if ex is not None:
                return ex
    return None


# ----------------------------------------------------------------------------- sampler

class UpstreamSampler(Sampler):
    """Shared by the samplers that present an upstream record (#36: flawed responses, instruction
    compliance): the presenter, the from_runs spec check, and the upstream record of the sampled
    document with its presented example."""
    salt = "upstream"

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

    def upstream(self, ctx, task, spec, doc):
        """(presenter, upstream record, rng, parameters, epoch, presented example) or None."""
        p = self.presenter(ctx.cat)
        recs = upstream_index(spec["from_runs"], spec.get("from_tasks"), p, getattr(ctx, "mode", None)).get(doc["id"])
        if not recs:
            return None
        rng = ctx.rng(task["id"], self.salt, doc["id"])
        rec = recs[rng.randrange(len(recs))]
        params = ctx.parameters(task, spec, doc, source_task=rec["task_id"])
        epoch = rng.randrange(1000)
        ex = present(p, rec, ctx.seed, epoch)
        if ex is None:
            return None
        return p, rec, rng, params, epoch, ex

    @staticmethod
    def request_entry(p, rec: dict, seed: int, epoch: int) -> tuple[dict, dict]:
        """The `derived` fields common to both (the upstream sources' fields) and the request's
        entry."""
        common = {"kind": "generated", "method": "deterministic", "from": sorted({s["field"] for s in rec["sources"]})}
        return common, {"field": "request", "generator": "presenter", "generator_version": p.spec.version,
                        **common, "seed": seed, "epoch": epoch}


class FlawedResponseSampler(UpstreamSampler):
    """An upstream record of the sampled document, presented (#24) and given 0-3 known errors."""
    name = "flawed_response"
    version = VERSION
    salt = "flaw"

    def make(self, ctx, task, spec, doc, stratum):
        up = self.upstream(ctx, task, spec, doc)
        if up is None:
            return None
        p, rec, rng, params, epoch, ex = up
        n = int(params["n_errors"])
        made = flawed_answer(p, rec, ex, n, rng, float(spec.get("format_share", 0.25)))
        if made is None:
            return None
        flawed, errs, ops = made
        request = ex["messages"][0]["content"]
        if len(words(request)) + len(words(flawed)) > int(spec.get("max_words", 700)):
            return None
        inp = {"request": request, "response": flawed}
        common, req_entry = self.request_entry(p, rec, ctx.seed, epoch)
        derived = [req_entry,
                   {"field": "response", "generator": "perturb", "generator_version": VERSION, **common,
                    "upstream": upstream_info(rec), "correct": ex["messages"][1]["content"],
                    "rendering": ex["meta"]["rendering"], "ops": ops, "errors": errs}]
        if params.get("feedback") == "given":
            if not errs:
                return None                    # feedback on a correct response: nothing to give
            inp["feedback"] = feedback_text(errs, random.Random(stable_hash(rec["record_id"], "feedback", epoch)))
            derived.append({"field": "feedback", "generator": "error_feedback", "generator_version": VERSION,
                            **common})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[dict(s) for s in rec["sources"]],
                             sampler=self.info(), seed=ctx.seed, strata={**stratum, "from_record": rec["record_id"]},
                             derived=derived)


# ----------------------------------------------------------------------------- generators

def _response_entry(instance: dict) -> dict:
    return next(d for d in instance["derived"] if d["field"] == "response")


def check_errors(instance: dict) -> list[str]:
    """The recorded errors explain the response exactly (undoing them gives the correct answer),
    their texts are verbatim, their count is n_errors; a production record has a production
    upstream record."""
    d = _response_entry(instance)
    resp, errs = instance["input"]["response"], d["errors"]
    p = []
    try:
        if perturb.undo(resp, errs) != d["correct"]:
            p.append("undoing the recorded errors does not give the correct answer")
    except ValueError as e:
        p.append(str(e))
    if len(errs) != int(instance["parameters"]["n_errors"]):
        p.append(f"{len(errs)} errors, n_errors is {instance['parameters']['n_errors']}")
    for e in errs:
        if e["typ"] not in perturb.ERROR_TYPES:
            p.append(f"unknown error type {e['typ']!r}")
        if e["uryvek"] is not None and e["uryvek"] not in resp[e["start"]:e["end"]]:
            p.append(f"uryvek {e['uryvek']!r} is not in its region of the response")
        if e["uryvek"] is None and e["spravne"] is None:
            p.append("an error with neither text")
    if (n := int(instance["parameters"]["n_errors"])) == 0 and resp != d["correct"]:
        p.append("a response without errors differs from the correct answer")
    if n and resp == d["correct"]:
        p.append("a response with errors equals the correct answer")
    return p


class _FromErrors(LocalGenerator):
    method = "deterministic"
    version = VERSION
    tools = {"perturb": f"czech_gen.perturb (version {VERSION})"}

    def validate(self, rec, target):
        p = check_errors(rec)
        prov_mode = (rec.get("provenance") or {}).get("mode")
        up = _response_entry(rec)["upstream"]
        if prov_mode == "production" and up.get("mode") != "production":
            p.append(f"a production record from a {up.get('mode')} upstream record")
        return p


class ResponseErrors(_FromErrors):
    """eval.response_errors: the recorded errors as records {typ, uryvek, spravne}."""
    name = "response_errors"

    def target(self, instance):
        errs = _response_entry(instance)["errors"]
        if any(e["typ"] not in perturb.ERROR_TYPES for e in errs):
            raise Reject("unknown error type")
        return {"fields": FIELDS, "records": [{"typ": e["typ"], "uryvek": e["uryvek"], "spravne": e["spravne"]}
                                              for e in errs]}


class RefinedResponse(_FromErrors):
    """eval.refine: the correct answer."""
    name = "refined_response"

    def target(self, instance):
        return {"text": _response_entry(instance)["correct"]}


SAMPLERS = [FlawedResponseSampler()]
GENERATORS = [rechecked(ResponseErrors), rechecked(RefinedResponse)]
TASKS = {"eval.response_errors": ("flawed_response", "response_errors"),
         "eval.refine": ("flawed_response", "refined_response")}
