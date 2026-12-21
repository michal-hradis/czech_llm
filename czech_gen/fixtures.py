"""Example samplers and generators, one of each kind, for the interfaces of #21.

They are working references for #22 (deterministic / annotation targets) and #23 (teacher
targets), and the source of the fixture records for #24 (tests/fixtures/gen). They are not the
final task implementations.

* corr.diacritics_restore: generic passage, input derived by stripping diacritics (a recorded
  transform), deterministic target = the original passage with word-level edits.
* seg.reorder: a run of sentences of one paragraph as items with opaque, stable canonical ids in
  a shuffled presentation order; deterministic target = the ids in document order.
* sum.abstractive: a teacher generator (request + parse), with a temporary prompt.
"""

from __future__ import annotations

import re

from czech_bench.cases import period_group
from czech_bench.text import split_sentences, words
from czech_corpus.utils import guess_language

from . import units
from .interfaces import GenericSampler, LocalGenerator, Reject, Sampler, Skip, TeacherGenerator
from .schema import item_id, make_instance, source_ref
from .transforms import apply as apply_transform

_WORD = re.compile(r"\w+")


# ----------------------------------------------------------------------------- diacritics

class DiacriticsSampler(GenericSampler):
    name = "diacritics_passage"
    version = "3"
    SHARE = {"full": 1.0, "partial": 0.5}

    def make(self, ctx, task, spec, doc, stratum):
        base = super().make(ctx, task, spec, doc, stratum)
        if base is None:
            return None
        params = ctx.parameters(task, spec, doc,
                                period="historical" if period_group(doc.get("period")) == "historical" else "contemporary")
        text = base["input"]["text"]
        derived = []
        if params["removal"] != "none":
            tparams = {"share": self.SHARE[params["removal"]], "seed": int(ctx.u(task["id"], "strip", doc["id"]) * 2**31)}
            derived = [{"field": "text", "kind": "transform", "transform": "strip_diacritics", "params": tparams}]
            text = apply_transform("strip_diacritics", text, tparams)
        return make_instance(task_id=task["id"], parameters=params, input={"text": text}, sources=base["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


class DiacriticsRestore(LocalGenerator):
    name = "diacritics_restore"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        src = instance["sources"][0]
        original = self.pool.get(src["doc_id"])["text"][src["start"]:src["end"]]
        inp = instance["input"]["text"]
        if len(original) != len(inp):
            raise Reject("the stripped text is not aligned with the original")
        edits = []
        for m in _WORD.finditer(inp):
            a, b = m.span()
            if original[a:b] != inp[a:b]:
                edits.append({"original": inp[a:b], "replacement": original[a:b], "start": a, "end": b})
        if not edits and instance["parameters"]["removal"] != "none":
            raise Skip("no word lost its diacritics")
        return {"text": original, "edits": edits}

    def validate(self, rec, target):
        out, cur = [], 0
        for e in target["edits"]:
            out.append(rec["input"]["text"][cur:e["start"]] + e["replacement"])
            cur = e["end"]
        out.append(rec["input"]["text"][cur:])
        return [] if "".join(out) == target["text"] else ["applying the edits does not give the target text"]


# ----------------------------------------------------------------------------- reorder

class ReorderSampler(Sampler):
    name = "sentence_items"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        rng = ctx.rng(task["id"], "n", doc["id"])
        lo, hi = spec.get("n_items", [3, 8])
        n = rng.randint(lo, hi)
        run = units.sentences_run(doc["text"], ctx.u(task["id"], "pos", doc["id"]), (n, n))
        if not run:
            return None
        texts = [doc["text"][a:b] for a, b in run]
        if any("\n" in t for t in texts) or not ctx.text_ok(" ".join(texts), spec):
            return None
        ids = [item_id(doc["id"], a, b) for a, b in run]
        shown = list(range(n))
        while shown == sorted(shown):          # never present the original order
            rng.shuffle(shown)
        items = {ids[i]: texts[i] for i in shown}
        sources = [source_ref(doc, run[i], "main", f"items.{ids[i]}") for i in shown]
        params = ctx.parameters(task, spec, doc, unit="sentence", n_items=n)
        return make_instance(task_id=task["id"], parameters=params, input={"items": items}, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum)


class ReorderTarget(LocalGenerator):
    name = "document_order"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        by_field = {s["field"]: s["start"] for s in instance["sources"]}
        return {"order": sorted(instance["input"]["items"], key=lambda k: by_field[f"items.{k}"])}

    def validate(self, rec, target):
        return [] if sorted(target["order"]) == sorted(rec["input"]["items"]) else ["order is not a permutation"]


# ----------------------------------------------------------------------------- summary (teacher)

LENGTH_CS = {"one_sentence": "jednou větou", "2-3_sentences": "dvěma až třemi větami",
             "max_50_words": "nejvýše 50 slovy", "max_100_words": "nejvýše 100 slovy",
             "max_200_words": "nejvýše 200 slovy"}
SUMMARY_PROMPT = """Shrň následující text {length}. Piš spisovnou současnou češtinou, i když je text \
starší nebo obsahuje chyby z OCR. Uveď jen to, co v textu stojí; nic nepřidávej. Odpověz pouze shrnutím.

Text:
<<<
{text}
>>>"""


class SummaryTeacher(TeacherGenerator):
    """Temporary teacher prompt for the fixtures (the final prompt and teacher are #23 / #6)."""
    name = "summary_teacher"
    version = "1"
    prompt_version = "fixture-1"

    def prompt_template(self) -> str:
        return SUMMARY_PROMPT

    def request(self, instance):
        p = instance["parameters"]
        content = SUMMARY_PROMPT.format(length=LENGTH_CS[p["length"]], text=instance["input"]["text"])
        return {"messages": [{"role": "user", "content": content}], "max_output_tokens": 400, "temperature": 0.0}

    def parse(self, instance, output):
        text = output.strip()
        if not text:
            raise Reject("empty summary")
        return {"text": text}

    def validate(self, rec, target):
        problems = []
        text, length = target["text"], rec["parameters"]["length"]
        n_sent, n_words = len(split_sentences(text)), len(words(text))
        if length == "one_sentence" and n_sent != 1:
            problems.append(f"{n_sent} sentences, one wanted")
        if length == "2-3_sentences" and not 2 <= n_sent <= 3:
            problems.append(f"{n_sent} sentences, 2-3 wanted")
        m = re.match(r"max_(\d+)_words", length)
        if m and n_words > int(m.group(1)):
            problems.append(f"{n_words} words, at most {m.group(1)} wanted")
        if n_words >= len(words(rec["input"]["text"])):
            problems.append("the summary is not shorter than the input")
        lang = guess_language(text)
        if lang not in ("cs", "und"):              # short texts are often undetermined
            problems.append(f"not Czech ({lang})")
        return problems


SAMPLERS = {s.name: s for s in (GenericSampler(), DiacriticsSampler(), ReorderSampler())}
GENERATORS = {"diacritics_restore": DiacriticsRestore, "document_order": ReorderTarget,
              "summary_teacher": SummaryTeacher}
