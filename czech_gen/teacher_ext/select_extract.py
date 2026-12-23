"""Composite select-then-extract tasks (#107): comp.classify_then_extract.

comp.classify_then_extract
    3-6 passages, a set of user categories and a target category; the answer is the named
    entities of the requested types in the passages of the target category. Both component
    targets are reused, nothing is annotated twice:
    * ext.ner: the passages are accepted ext.ner records of the same run with label_set=all
      (`from_task: ext.ner`). The upstream record is the primary passage; 2-5 partner passages
      are other accepted ext.ner records of other documents and components (from the same
      selection, so the same split). The requested types are projected from the all-type
      annotation: records annotated with nested entities (allow_nested) give any subset of 1-3
      types (outermost spans among the requested types, so "Praze" in "Univerzita Karlova v
      Praze" is a place when only places are asked for); records annotated with outermost spans
      only give the full type set only (a requested place inside an organization name of another
      type would be missing from them). An instance mixes the two only with the full type set.
    * cls.custom_categories: one teacher call labels all the passages under the categories, as
      the cls.custom_categories teacher does (multi-label, "jiné" when none fits, the same prompt
      and checks), without seeing the target category or the entities.
    Passages are running text (`prose_like`: no menus, category lists or tables).
    The categories are drawn as in cls.custom_categories: topics hinted by the passages (topic
    keyword stems) plus random ones, 2-4 named categories, with names only, definitions or
    definitions with exclusions. The target category is a topic hinted by the primary passage;
    in `empty_share` (default 0.12) of the instances it is a category hinted by none of the
    passages (mostly empty answers). A hinted target category can still give an empty answer
    (no passage labelled with it, or no entity of the requested types in its passages); only
    `hinted_empty_keep` (default 0.25) of those are kept, the others are skipped after the
    classification call, so that empty answers do not dominate. Filtering and projection are deterministic: the spans of the
    passages labelled with the target category, restricted to the requested types, with the
    passage id as source_id. The target keeps the component labels (`components`, never
    rendered). A passage outside the target category with entities of the requested types is a
    hard negative (counted in `strata.hard_negative_passages`, from the hints, and in
    `components.hard_negatives`, from the labels).

Silver: the labels are one teacher call (no second prompt or judge), and the entities are the
ext.ner teacher's (recall not checked). report_classification=true (the ids of the passages in
the category in the answer) is not generated.
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, words

from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..pool import matches
from ..sample import SpecError
from ..schema import item_id, make_instance
from ..teacher_tasks import NER_LABELS
from .classify import OTHER, TOPICS, CategoriesTeacher, describe, label_names, topic_hits


# the weight of an entity type drawn in addition to one present in the passages
TYPE_WEIGHTS = {"osoba": 3, "místo": 3, "organizace": 3, "událost": 1, "datum": 1, "dílo": 1, "produkt": 1}


SENTENCE_END = re.compile(r"[.!?…][\"“”'»)]*(?=\s|$)")


def _words(text: str) -> int:
    return len(words(text))


def prose_like(text: str) -> bool:
    """Running text rather than a navigation menu, a category list or a table: mostly letters
    and at least one sentence end per 40 words (two at least)."""
    return letter_ratio(text) >= 0.7 and len(SENTENCE_END.findall(text)) >= max(2, _words(text) // 40)


def _primary(rec: dict) -> dict | None:
    return next((s for s in rec["sources"] if s["role"] == "main" and s["field"] == "text"), None)


def _outermost(spans: list[dict]) -> list[dict]:
    """The spans not inside another span of the list (equal spans are one span)."""
    out = []
    for s in spans:
        inside = any(o is not s and o["start"] <= s["start"] and s["end"] <= o["end"]
                     and (o["start"], o["end"]) != (s["start"], s["end"]) for o in spans)
        if not inside:
            out.append(s)
    return out


def project_ner(rec: dict, types: list[str]) -> list[dict]:
    """The spans of an accepted label_set=all ext.ner record restricted to `types`: the outermost
    spans among the requested types (a record without nested annotation is used only for the
    full type set, see the module docstring)."""
    nested = bool(rec["target"].get("allow_nested"))
    if not nested and set(types) != set(NER_LABELS):
        raise Skip("a subset of types needs an annotation with nested entities")
    keep = [s for s in rec["target"]["spans"] if s.get("label") in types]
    return [{"text": s["text"], "label": s["label"], "start": s["start"], "end": s["end"]}
            for s in sorted(_outermost(keep), key=lambda s: (s["start"], -s["end"]))]


# ============================================================================ comp.classify_then_extract

class ClassifyExtractFromNer(Sampler):
    """comp.classify_then_extract from accepted label_set=all ext.ner records: the upstream
    record's passage and 2-5 partner passages (other ext.ner records), categories and a target
    category drawn from the topic hints, 1-3 requested entity types (or all of them)."""
    name = "classify_extract_from_ner"
    version = "4"
    needs_records = True
    records: dict = {}

    def check_spec(self, task, spec):
        lo, hi = spec.get("n_passages", [3, 6])
        if not 3 <= lo <= hi <= 6:
            raise SpecError(f"{task['id']}: n_passages {lo}-{hi} outside the catalogue's 3-6")
        if (spec.get("parameters") or {}).get("report_classification") not in (None, False):
            raise SpecError(f"{task['id']}: report_classification=true is not generated")

    def _eligible(self, ctx, task, spec) -> list[tuple[dict, dict]]:
        """Accepted label_set=all ext.ner records whose passage fits the item length, with their
        document (in the task's selection), in a seeded order; cached per record store."""
        key = (id(self.records), len(self.records), task["id"])
        if getattr(self, "_cache_key", None) != key:
            lo, hi = spec.get("item_words", [20, 150])
            out = []
            for r in self.records.values():
                if r["task_id"] != "ext.ner" or r["validation"]["status"] != "accepted" \
                        or r["parameters"].get("label_set") != "all":
                    continue
                src = _primary(r)
                if src is None or not lo <= _words(r["input"]["text"]) <= hi or not prose_like(r["input"]["text"]):
                    continue
                doc = ctx.pool.get(src["doc_id"])
                if doc is None or not matches(doc, spec["select"]):
                    continue
                out.append((r, doc))
            out.sort(key=lambda x: ctx.u(task["id"], "partner", x[0]["record_id"]))
            self._cache_key, self._cache = key, out
        return self._cache

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid = task["id"]
        if rec["task_id"] != "ext.ner" or rec["parameters"].get("label_set") != "all":
            return None
        lo_w, hi_w = spec.get("item_words", [20, 150])
        src = _primary(rec)
        if src is None or not lo_w <= _words(rec["input"]["text"]) <= hi_w or not prose_like(rec["input"]["text"]):
            return None
        rng = ctx.rng(tid, "make", rec["record_id"])
        lo, hi = spec.get("n_passages", [3, 6])
        n = rng.randint(lo, hi)
        nested = bool(rec["target"].get("allow_nested"))
        el = self._eligible(ctx, task, spec)
        if not el:
            return None
        start = int(ctx.u(tid, "partners", rec["record_id"]) * len(el))
        chosen, docs, comps = [rec], {src["doc_id"]}, {src["component"]}
        for k in range(min(len(el), 400)):
            r, doc = el[(start + k) % len(el)]
            s = _primary(r)
            if s["doc_id"] in docs or s["component"] in comps or (nested and not r["target"].get("allow_nested")):
                continue
            chosen.append(r)
            docs.add(s["doc_id"])
            comps.add(s["component"])
            if len(chosen) == n:
                break
        if len(chosen) < n:
            return None
        texts = [r["input"]["text"] for r in chosen]
        lo_t, hi_t = spec["length_words"]
        if not lo_t <= sum(map(_words, texts)) <= hi_t or len(set(texts)) != n:
            return None
        ids = [item_id(_primary(r)["doc_id"], _primary(r)["start"], _primary(r)["end"]) for r in chosen]
        # categories: topics hinted by the passages (two or more stem hits) plus random ones
        hints = [[t for t, v in sorted(topic_hits(t).items(), key=lambda x: (-x[1], x[0])) if v >= 2] for t in texts]
        hinted: list[str] = []
        for h in hints:
            for t in h[:2]:
                if t not in hinted:
                    hinted.append(t)
        k = rng.randint(2, 4)
        cats = hinted[:k - 1] if hinted else []
        rest = [t for t in TOPICS if t not in cats]
        rng.shuffle(rest)
        cats += rest[:k - len(cats)]
        rng.shuffle(cats)
        hinted_by = {c: [i for i, h in zip(ids, hints) if c in h] for c in cats}
        unhinted = [c for c in cats if not hinted_by[c]]
        own = [c for c in hints[0] if c in cats]
        if not own:
            return None                 # the upstream passage hints no category: no likely member
        if ctx.u(tid, "empty", rec["record_id"]) < spec.get("empty_share", 0.12) and unhinted:
            target, choice = rng.choice(unhinted), "unhinted"
        else:
            target, choice = own[0], "hinted"
        # requested types: all of them (outermost-only annotation), or 1-3 types, the first one
        # present in a passage hinted for the target category when there is one (common types
        # preferred for the others)
        if not nested:
            types = list(NER_LABELS)
        else:
            members = [r for i, r in zip(ids, chosen) if i in hinted_by[target]] or chosen[:1]
            present = [t for t in NER_LABELS if any(s["label"] == t for r in members for s in r["target"]["spans"])]
            types = [rng.choice(present)] if present else []
            k = rng.randint(1, 3)
            while len(types) < k:
                rest = [t for t in NER_LABELS if t not in types]
                types.append(rng.choices(rest, [TYPE_WEIGHTS[t] for t in rest])[0])
            types = sorted(types, key=NER_LABELS.index)
        hard = sum(1 for i, r in zip(ids, chosen) if i not in hinted_by[target]
                   and any(s["label"] in types for s in r["target"]["spans"]))
        mode = rng.choices(*zip(*(spec.get("definitions") or {"names_only": 1, "with_definitions": 2,
                                                             "with_exclusions": 1}).items()))[0]
        given = ", ".join(describe(c, mode, TOPICS) for c in cats)
        order = list(range(n))
        rng.shuffle(order)                      # the primary passage is not always the first
        passages = {ids[i]: texts[i] for i in order}
        sources = [{**_primary(r), "field": f"passages.{i}"} for i, r in zip(ids, chosen)]
        doc = ctx.pool.get(src["doc_id"])
        params = ctx.parameters(task, spec, doc, entity_types=types, n_passages=n, report_classification=False)
        return make_instance(
            task_id=tid, parameters=params,
            input={"passages": passages, "categories": given, "target_category": target},
            sources=sources, sampler=self.info(), seed=ctx.seed,
            derived=[{"field": "categories", "kind": "given", "rule": "topic_categories"},
                     {"field": "target_category", "kind": "given", "rule": "target_category_draw"}],
            strata={**stratum, "from_record": rec["record_id"],
                    "passage_records": {i: r["record_id"] for i, r in zip(ids, chosen)},
                    "target_choice": choice, "definitions": mode, "hard_negative_passages": hard,
                    "keep_if_empty": choice == "unhinted"
                    or ctx.u(tid, "keep_empty", rec["record_id"]) < spec.get("hinted_empty_keep", 0.25),
                    "type_set": "subset" if nested else "all"})


class ClassifyExtractTeacher(TeacherGenerator):
    """The cls.custom_categories labels of all passages (one teacher call, the categories
    teacher's prompt and checks, multi-label), then the ext.ner spans of the passages labelled
    with the target category, restricted to the requested types (deterministic)."""
    name = "classify_extract_teacher"
    version = "1"
    prompt_version = "classify-extract-1"
    max_output_tokens = 400
    SUPPORTED = {"report_classification": (False,)}
    checks = ("the categories teacher's checks: every passage labelled exactly once, labels from the set, jiné "
              "only alone",
              "the spans are recomputed from the accepted upstream ext.ner records of the passages (same text, "
              "requested types, outermost among them); a passage whose upstream record is missing or not accepted "
              "gives no record")
    diagnostics = ("passages labelled jiné (notes); hard negatives: passages outside the target category with "
                   "entities of the requested types (components.hard_negatives)",)
    limitations = ("one classification call (no second prompt or judge)",
                   "the entities are the ext.ner teacher's (silver, recall not checked)",
                   "report_classification=true is not generated")

    def prompt_template(self):
        return CategoriesTeacher(None).prompt_template()

    def _cls_inst(self, inst):
        return {"input": {"items": inst["input"]["passages"], "categories": inst["input"]["categories"]},
                "parameters": {"multi_label": True}}

    def request(self, inst):
        req = CategoriesTeacher(None).request(self._cls_inst(inst))
        req["temperature"] = self.temperature
        return req

    def parse(self, inst, output):
        ct = CategoriesTeacher(None)
        labels = ct.parse(self._cls_inst(inst), output)["per_item"]
        for n in ct.take_notes():
            self.note(n)
        target = self.compose(inst, labels)
        if not target["spans"] and not inst["strata"].get("keep_if_empty", True):
            raise Skip("an empty answer for a hinted target category beyond hinted_empty_keep (empty answers come "
                       "mainly from the unhinted target categories of empty_share)")
        return target

    def _upstream(self, inst, pid):
        r = self.records.get(inst["strata"]["passage_records"].get(pid))
        if r is None or r["validation"]["status"] != "accepted":
            raise Skip(f"the ext.ner record of passage {pid} is not accepted")
        if r["input"]["text"] != inst["input"]["passages"][pid]:
            raise Reject(f"passage {pid} differs from its ext.ner record")
        return r

    def compose(self, inst, labels: dict) -> dict:
        target = inst["input"]["target_category"]
        if target not in label_names(inst["input"]["categories"]):
            raise Reject(f"target category {target!r} is not one of the categories")
        types = list(inst["parameters"]["entity_types"])
        selected = [pid for pid in inst["input"]["passages"] if target in labels[pid]]
        spans, hard = [], []
        for pid in inst["input"]["passages"]:
            got = project_ner(self._upstream(inst, pid), types)
            if pid in selected:
                spans += [{**s, "source_id": pid} for s in got]
            elif got:
                hard.append(pid)
        return {"spans": spans, "label_set": types,
                "components": {"cls.custom_categories": labels, "selected": selected, "hard_negatives": hard,
                               "ext.ner": dict(inst["strata"]["passage_records"])}}

    def validate(self, rec, target):
        p = []
        comp = target.get("components") or {}
        labels = comp.get("cls.custom_categories") or {}
        names = label_names(rec["input"]["categories"]) + [OTHER]
        if set(labels) != set(rec["input"]["passages"]):
            p.append("not every passage labelled")
        if any(x not in names for v in labels.values() for x in v):
            p.append("labels outside the category set")
        try:
            again = self.compose(rec, labels)
        except (Reject, Skip, KeyError) as e:
            return p + [f"the composition cannot be recomputed: {e}"]
        if again["spans"] != target["spans"]:
            p.append("the spans differ from the composition of the component targets")
        for s in target["spans"]:
            if rec["input"]["passages"].get(s["source_id"], "")[s["start"]:s["end"]] != s["text"]:
                p.append(f"span {s['text']!r} is not at its offsets in passage {s['source_id']}")
        return p


SAMPLERS = [ClassifyExtractFromNer()]
GENERATORS = [ClassifyExtractTeacher]
