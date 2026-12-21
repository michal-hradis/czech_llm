"""cls.period_estimate from metadata (#22): the label is the bucket of the document's year.

Only documents whose year dates the language of the text are used (the benchmark's rule,
czech_bench.cases._language_period_ok): first editions of periodicals, psp.cz sessions, dated
BUT-LCC news, Wikipedia; not reprints or editions of older texts. Years and full dates are masked
(transform mask_years) unless years_masked is false.
"""

from __future__ import annotations

from czech_bench.cases import PERIOD_LABELS, PERIOD_ORDER, _language_period_ok
from czech_bench.text import has_year, looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject, Sampler
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import blocks_window

COARSE = [("před rokem 1850", None, 1849), ("1850–1944", 1850, 1944), ("1945–1989", 1945, 1989),
          ("od roku 1990", 1990, None)]
DECADES = [(f"{y}–{y + 9}", y, y + 9) for y in range(1850, 1990, 10)]


def label_set(granularity: str) -> list[str]:
    if granularity == "period":
        return [PERIOD_LABELS[k] for k in PERIOD_ORDER]
    if granularity == "coarse":
        return [x[0] for x in COARSE]
    if granularity == "decade":
        return [x[0] for x in DECADES]
    raise ValueError(f"unknown granularity {granularity!r}")


def label_of(doc: dict, granularity: str) -> str | None:
    if granularity == "period":
        return PERIOD_LABELS.get(doc.get("period"))
    y = doc.get("year")
    if y is None:
        return None
    buckets = COARSE if granularity == "coarse" else DECADES
    for name, lo, hi in buckets:
        if (lo is None or y >= lo) and (hi is None or y <= hi):
            return name
    return None


class PeriodPassage(Sampler):
    name = "period_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        if not _language_period_ok(doc):
            return None
        params = ctx.parameters(task, spec, doc)
        if label_of(doc, params["granularity"]) is None:
            return None
        u = ctx.u(task["id"], "pos", doc["id"])
        span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=False) \
            if doc["text_origin"] != "ocr" else None
        span = span or units.passage(doc["text"], u, tuple(spec["length_words"]))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw, 0.7):
            return None
        derived = []
        text = raw
        if params["years_masked"]:
            text = apply_transform("mask_years", raw, {})
            if has_year(text):
                return None
            if text != raw:
                derived.append({"field": "text", "kind": "transform", "transform": "mask_years", "params": {}})
        derived.append({"field": "label_set", "kind": "given", "rule": f"period_labels/{params['granularity']}"})
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text, "label_set": ", ".join(label_set(params["granularity"]))},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata=stratum, derived=derived)


class MetadataPeriod(LocalGenerator):
    name = "metadata_period"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        doc = self.pool.get(instance["sources"][0]["doc_id"])
        g = instance["parameters"]["granularity"]
        label = label_of(doc, g)
        if label is None:
            raise Reject("the document has no year for this granularity")
        return {"labels": [label], "label_set": label_set(g)}

    def validate(self, rec, target):
        p = []
        g = rec["parameters"]["granularity"]
        if rec["input"]["label_set"] != ", ".join(label_set(g)):
            p.append("the label_set input is not the label set of the granularity")
        if target["labels"][0] not in target["label_set"]:
            p.append("the label is not in the label set")
        if rec["parameters"]["years_masked"] and has_year(rec["input"]["text"]):
            p.append("a year is left in the masked text")
        return p


SAMPLERS = [PeriodPassage()]
GENERATORS = [MetadataPeriod]
TASKS = {"cls.period_estimate": ("period_passage", "metadata_period")}
