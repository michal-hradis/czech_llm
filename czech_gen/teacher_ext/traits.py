"""cls.text_traits (#172): one property of a passage (register, reliability signals, geographic
scope, ...) by a class inventory with definitions.

The 18 dimensions, their classes, English definitions and preference rules are the prompts of the
library annotation app (tasks/classification/library_app/*.md); tasks/classification/text_traits.yaml
adds the Czech question, two sets of Czech class names and Czech definitions.

* Sampler `trait_passage`: a passage of whole sentences or lines from any source, OCR included, with
  the text before it (context=given). A share (`raw_share`) starts and ends at any line, so that
  headers, lists and tables occur. label_names: czech / paraphrased / codes. Dimensions with an
  "other" class may lose some of their classes (`reduce_share`).
* Generator `text_traits_teacher`: the app's prompt for the offered classes and the same context, sent
  twice with the classes in opposite orders. A record is kept only when both answers have the same
  set of classes. The Czech reason of the first run is the explanation; a reason that names a class
  id is left out.

Agreement is consistency, not correctness: see docs/experiments/172/trial.md.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import yaml

from czech_bench.text import words

from .. import units
from ..answers import parse_json
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT

DIR = Path(__file__).resolve().parents[2] / "tasks" / "classification"
EMPTY = "no_subject"                  # the app's empty class list (subject_domain)
_CLASS = re.compile(r"^\s*-\s*`([^`]+)`")
_ID = re.compile(r"`([a-z0-9_]+)`")
_END = re.compile(r"[.!?…][“”\"»)]*$")
REASON = ('\n\nWrite the value of "reason" in Czech, as one short sentence about the text itself. '
          "Do not mention class names or these instructions in it.")


@cache
def inventory() -> dict:
    """{dimension: {question, multi, prompt, classes: {id: {czech, paraphrased, definition}}}}"""
    czech = yaml.safe_load((DIR / "text_traits.yaml").read_text(encoding="utf-8"))
    out = {}
    for dim, d in czech.items():
        prompt = (DIR / "library_app" / f"{dim}.md").read_text(encoding="utf-8")
        classes = {k: {"czech": v[0], "paraphrased": a, "definition": v[1]}
                   for (k, v), a in zip(d["classes"].items(), d["alt_names"], strict=True)}
        if d.get("empty"):
            name, other, definition = d["empty"]
            classes[EMPTY] = {"czech": name, "paraphrased": other, "definition": definition}
        out[dim] = {"question": d["question"], "multi": '"classes"' in prompt, "prompt": prompt, "classes": classes}
    return out


@cache
def english_inventory() -> dict:
    """{dimension: {question, classes: {id: definition}}}: the English wording of the dimensions for
    English instructions (text_traits_en.yaml; only records that show the class ids, label_names codes)."""
    return yaml.safe_load((DIR / "text_traits_en.yaml").read_text(encoding="utf-8"))


def english_input(rec: dict) -> dict | None:
    """The English question and class definitions of a cls.text_traits record, the definitions in the
    record's order of the classes; None unless the record shows the class ids (label_names codes)."""
    p = rec["parameters"]
    if p.get("label_names") != "codes":
        return None
    en = english_inventory()[p["dimension"]]
    out = {"question": en["question"], "classes": None}
    if rec["input"].get("classes") is not None:
        ids = rec["target"]["label_set"]
        out["classes"] = "\n".join(f"{c} – {en['classes'][c]}" for c in ids)
    return out


def class_name(dim: str, cid: str, names: str) -> str:
    return cid if names == "codes" else inventory()[dim]["classes"][cid][names]


def class_ids(dim: str, labels: list[str], names: str) -> list[str]:
    by = {class_name(dim, c, names): c for c in inventory()[dim]["classes"]}
    return [by[x] for x in labels]


def teacher_prompt(dim: str, offered: list[str], text: str, context: str | None) -> str:
    """The app's prompt with only the offered classes, in the given order. Preference rules that
    name a class that is not offered are left out."""
    all_ids, keep = set(inventory()[dim]["classes"]), [c for c in offered if c != EMPTY]
    out, inside, rows = [], False, {}
    for line in inventory()[dim]["prompt"].split("\n"):
        if line.startswith("# "):
            if inside:
                out += [rows[c] for c in keep] + [""]
            inside = bool(re.match(r"^#\s+(Possible\s+)?Classes\s*$", line, re.I))
        elif inside:
            m = _CLASS.match(line)
            if m:
                rows[m[1]] = line
            elif rows or not line.strip():
                continue                      # sub-headings between the classes do not fit another order
        elif {x for x in _ID.findall(line) if x in all_ids} - set(offered):
            continue
        if not (inside and _CLASS.match(line)):
            out.append(line)
    head, tail = "\n".join(out).split("{prefix_text}")
    return head.rstrip().replace("# Previous context", REASON.strip() + "\n\n# Previous context") \
        .replace("# Preceding context", REASON.strip() + "\n\n# Preceding context") + "\n" + \
        (context or "(none)") + tail.replace("{text}", text)


class TraitPassage(Sampler):
    name = "trait_passage"
    version = "1"

    def _span(self, text: str, rng, lo: int, hi: int, raw: bool):
        """Consecutive lines (raw) or sentences with lo-hi words."""
        parts = units.line_spans(text) if raw else units.sentence_spans(text)
        if not parts:
            return None
        want = rng.randint(lo, hi)
        for _ in range(8):
            i = j = rng.randrange(len(parts))
            n = 0
            while j < len(parts) and n < want:
                k = len(words(text[parts[j][0]:parts[j][1]]))
                if n + k > hi:
                    break
                n, j = n + k, j + 1
            if n >= lo and (raw or _END.search(text[parts[j - 1][0]:parts[j - 1][1]])):
                return parts[i][0], parts[j - 1][1]
        return None

    def make(self, ctx, task, spec, doc, stratum):
        p = ctx.parameters(task, spec, doc)
        dim, rng = p["dimension"], ctx.rng(task["id"], "trait", doc["id"])
        inv, text = inventory()[dim], doc["text"]
        raw = rng.random() < spec.get("raw_share", 0.2)
        span = self._span(text, rng, *spec["length_words"], raw)
        if span is None or not ctx.text_ok(text[span[0]:span[1]], spec):
            return None
        sources, context = [source_ref(doc, span, "main", "text")], None
        if p["context"] == "given":
            before = [m.start() for m in re.finditer(r"\S+", text[:span[0]])][-int(spec.get("context_words", 120)):]
            if not before:
                p["context"] = "none"
            else:
                a, b = before[0], len(text[:span[0]].rstrip())
                context = text[a:b]
                sources.append(source_ref(doc, (a, b), "context", "context"))
        offered = list(inv["classes"])
        other = [c for c in offered if c.startswith("other_")]
        if other and rng.random() < spec.get("reduce_share", 0.3):
            free = [c for c in offered if c not in (*other, "uncertain", "garbage")]
            drop = set(rng.sample(free, rng.randint(1, len(free) - 3)))
            offered = [c for c in offered if c not in drop]
        rng.shuffle(offered)
        names = [class_name(dim, c, p["label_names"]) for c in offered]
        p["max_labels"] = "two" if inv["multi"] else "one"
        inp = {"text": text[span[0]:span[1]], "context": context, "question": inv["question"],
               "label_set": ", ".join(names), "classes": None}
        if p["definitions"] == "with_definitions":
            inp["classes"] = "\n".join(f"{n} – {inv['classes'][c]['definition']}" for n, c in zip(names, offered))
        return make_instance(task_id=task["id"], parameters=p, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata={**stratum, "raw": raw},
                             derived=[{"field": f, "kind": "given", "rule": f"{dim} inventory"}
                                      for f in ("question", "label_set", "classes") if inp[f] is not None])


class TextTraitsTeacher(TeacherGenerator):
    name = "text_traits_teacher"
    version = "1"
    prompt_version = "text-traits-1"
    max_output_tokens = 400
    checks = ("two runs with opposite class orders give the same set of classes; classes from the offered set; at "
              "most two, or one for single-label dimensions",)
    limitations = ("agreement is not correctness: no human reference exists for these dimensions",
                   "a natural sample is dominated by the frequent classes (scripts/traits_balance.py)")

    def _ids(self, inst) -> list[str]:
        p = inst["parameters"]
        return class_ids(p["dimension"], inst["input"]["label_set"].split(", "), p["label_names"])

    def requests(self, inst):
        ids, inp, dim = self._ids(inst), inst["input"], inst["parameters"]["dimension"]
        return {k: {"messages": [{"role": "user", "content": teacher_prompt(dim, o, inp["text"], inp["context"])}],
                    "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature} for k, o in (("a", ids), ("b", ids[::-1]))}

    def prompt_template(self):
        return REASON + "".join(d["prompt"] for d in inventory().values())

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got, ids = d.get("classes", d.get("class")), self._ids(inst)
        got = [got] if isinstance(got, str) else got
        if not isinstance(got, list):
            raise Reject('the JSON object needs "class" or "classes"')
        got = list(dict.fromkeys(str(x).strip("` ") for x in got)) or [EMPTY]
        bad = [x for x in got if x not in ids]
        if bad:
            raise Reject(f"not in the class list: {', '.join(bad)}")
        if len(got) > (2 if inst["parameters"]["max_labels"] == "two" else 1):
            raise Reject("too many classes")
        return {"ids": sorted(got, key=ids.index), "reason": " ".join(str(d.get("reason") or "").split())}

    def combine(self, inst, values):
        a, b, p = values["a"], values["b"], inst["parameters"]
        if a["ids"] != b["ids"]:
            raise Reject(f"the two teacher runs disagree: {'+'.join(a['ids'])} / {'+'.join(b['ids'])}")
        reason = a["reason"]
        if not 4 <= len(reason.split()) <= 60 or "_" in reason or "`" in reason or \
                any(re.search(rf"\b{c}\b", reason) for c in inventory()[p["dimension"]]["classes"]):
            reason = None
        return {"labels": [class_name(p["dimension"], c, p["label_names"]) for c in a["ids"]],
                "label_set": inst["input"]["label_set"].split(", "), "multi_label": p["max_labels"] == "two",
                "per_item": None, "explanation": reason}

    def validate(self, rec, target):
        names, n = rec["input"]["label_set"].split(", "), len(target["labels"])
        p = []
        if target["label_set"] != names:
            p.append("the label set is not the given one")
        if not set(target["labels"]) <= set(names) or not 1 <= n <= (2 if target["multi_label"] else 1):
            p.append("labels outside the set, or too many")
        return p


SAMPLERS = [TraitPassage()]
GENERATORS = [TextTraitsTeacher]
