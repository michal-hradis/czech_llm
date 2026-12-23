"""Composite select-then-extract tasks (#107): comp.classify_then_extract, comp.filter_sort_extract.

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

comp.filter_sort_extract
    2-4 documents, a topic and a year condition; the answer is the events of the topic inside the
    condition, sorted by date, each with its date, description, exact quotation (and place or
    document id). Components:
    * ext.events: the documents are accepted ext.events records of the same run (event_filter
      none, with the datum and citace fields): the upstream passage and 1-3 partner passages,
      preferably of the same component (the same periodical volume or chronicle), else of the
      same source and period, else any. Their events, ISO dates (only dates whose year is written
      in the reporting sentence; relative dates are null), descriptions and citations are reused.
    * The condition is in whole years ("po roce 1935", "před rokem 1900", "v letech 1890 až
      1910"), drawn from the years of the dated events so that events fall on both sides. A date
      of month or year precision lies wholly inside one year, so the catalogue's whole-interval
      rule never meets a straddling date.
    * Topic (cls.custom_categories over the events): one teacher call decides for each dated
      event inside the condition whether it concerns the topic (shown with the event's
      description and citation, not the documents). Only instances where those events hint a
      topic (stem hits) are made; the topic is the most hinted one in `hint_share` (0.85) of
      them, else a random other one (mostly empty answers). A hinted topic that ends empty is
      kept in `hinted_empty_keep` (0.25) of the instances, otherwise skipped after the call.
    Filter, sort and projection are code. Undated events are left out (undated=skip, stated in
    the instruction as "the date with its year is not written in the sentence"). Ties: equal
    dates in one document keep the text order; instances with selected events of the same or
    overlapping dates in different documents (possibly one event reported twice: semantic
    deduplication is deferred) or of overlapping unequal dates (1938 and 1938-03) are skipped.
    Held-out reservation: the catalogue names "topic filter + reverse chronological + dokument
    field" as an example heldout_composition combination; bench-0.2 has no composite cases, but
    the combination is never generated (sort reverse_chronological drops the dokument field).

Both are silver. comp.classify_then_extract: the labels are one teacher call (no second prompt or
judge), and the entities are the ext.ner teacher's (recall not checked). report_classification=true (the ids of the passages in
the category in the answer) is not generated.
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, words

from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..pool import matches
from ..sample import SpecError
from ..schema import item_id, make_instance
from ..answers import parse_json
from ..teacher_tasks import JSON_FORMAT, NER_LABELS, SYSTEM_JSON, fill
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


# ============================================================================ comp.filter_sort_extract

# the date condition: kind -> (Czech wording, the years it admits)
DATE_TEXT = {"after": "po roce {a}", "before": "před rokem {a}", "between": "v letech {a} až {b}"}
FSE_FIELDS = {"datum": {"type": "date"}, "popis": {"type": "str"}, "citace": {"type": "str", "verbatim": True},
              "misto": {"type": "str", "verbatim": True, "label": "místo"}, "dokument": {"type": "id"}}
FSE_ORDER = ("datum", "popis", "citace", "misto", "dokument")
_ISO_FULL = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


def date_interval(iso: str) -> tuple[tuple, tuple]:
    """The first and last day of an ISO date of year, month or day precision, as (y, m, d)."""
    import calendar
    m = _ISO_FULL.match(iso)
    y, mo, d = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)
    if d:
        return (y, mo, d), (y, mo, d)
    if mo:
        return (y, mo, 1), (y, mo, calendar.monthrange(y, mo)[1])
    return (y, 1, 1), (y, 12, 31)


def in_years(iso: str, lo: int | None, hi: int | None) -> bool:
    """The whole interval of the date lies in the years lo..hi (None: open). Thresholds are whole
    years, so a partial date never straddles one."""
    y = int(iso[:4])
    return (lo is None or y >= lo) and (hi is None or y <= hi)


def fse_fields(p: dict) -> list[str]:
    f = p.get("fields") or ["datum", "popis", "citace"]
    if isinstance(f, str):
        f = [x.strip() for x in f.strip("[]").split(",") if x.strip()]
    if any(x not in FSE_FIELDS for x in f) or not {"datum", "citace"} <= set(f):
        raise Skip(f"fields {f!r}: a subset of {list(FSE_FIELDS)} with datum and citace")
    return [x for x in FSE_ORDER if x in f]


def _events_ok(rec: dict) -> bool:
    p, t = rec["parameters"], rec.get("target") or {}
    return (rec["task_id"] == "ext.events" and rec["validation"]["status"] == "accepted"
            and p.get("event_filter", "none") == "none" and p.get("n_documents", 1) == 1
            and {"udalost", "datum", "citace"} <= set(t.get("fields") or {}))


class FilterSortFromEvents(Sampler):
    """comp.filter_sort_extract from accepted ext.events records (event_filter none, with the
    datum and citace fields): the upstream passage and 1-3 partner passages, preferably of the
    same component (the same periodical or chronicle), else of the same source and period; a
    topic (hinted by the dated citations in `hint_share`, else random) and a year condition
    drawn from the dated events' years so that some events fall on each side."""
    name = "filter_sort_from_events"
    version = "1"
    needs_records = True
    records: dict = {}

    def check_spec(self, task, spec):
        lo, hi = spec.get("n_documents", [2, 4])
        if not 2 <= lo <= hi <= 4:
            raise SpecError(f"{task['id']}: n_documents {lo}-{hi} outside the catalogue's 2-4")
        conf = spec.get("parameters") or {}
        if conf.get("undated", "skip") != "skip":
            raise SpecError(f"{task['id']}: only undated=skip is generated")
        for s in spec.get("field_sets") or {}:
            fse_fields({"fields": s.split()})

    def _eligible(self, ctx, task, spec):
        key = (id(self.records), len(self.records), task["id"])
        if getattr(self, "_cache_key", None) != key:
            lo, hi = spec.get("doc_words", [30, 300])
            by_comp, by_src, allr = {}, {}, []
            for r in self.records.values():
                if not _events_ok(r):
                    continue
                src = _primary(r)
                text = r["input"]["text"]
                if src is None or not lo <= _words(text) <= hi or not prose_like(text):
                    continue
                doc = ctx.pool.get(src["doc_id"])
                if doc is None or not matches(doc, spec["select"]):
                    continue
                by_comp.setdefault(src["component"], []).append(r)
                by_src.setdefault((doc["source"], doc.get("period")), []).append(r)
                allr.append(r)
            order = lambda r: ctx.u(task["id"], "partner", r["record_id"])   # noqa: E731
            for d in (by_comp, by_src):
                for v in d.values():
                    v.sort(key=order)
            allr.sort(key=order)
            self._cache_key, self._cache = key, (by_comp, by_src, allr)
        return self._cache

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid = task["id"]
        if not _events_ok(rec) or not any(e.get("datum") for e in rec["target"]["records"]):
            return None
        src = _primary(rec)
        lo_w, hi_w = spec.get("doc_words", [30, 300])
        if src is None or not lo_w <= _words(rec["input"]["text"]) <= hi_w or not prose_like(rec["input"]["text"]):
            return None
        doc = ctx.pool.get(src["doc_id"])
        by_comp, by_src, allr = self._eligible(ctx, task, spec)
        rng = ctx.rng(tid, "make", rec["record_id"])
        lo, hi = spec.get("n_documents", [2, 4])
        n = rng.randint(lo, hi)
        chosen, spans = [rec], [(src["doc_id"], src["start"], src["end"])]
        grouping = None
        for name, cands in (("component", by_comp.get(src["component"], [])),
                            ("source_period", by_src.get((doc["source"], doc.get("period")), [])),
                            ("any", allr)):
            start = int(ctx.u(tid, "partners", name, rec["record_id"]) * max(1, len(cands)))
            for k in range(min(len(cands), 400)):
                r = cands[(start + k) % len(cands)]
                s = _primary(r)
                if any(s["doc_id"] == d and s["start"] < b and a < s["end"] for d, a, b in spans):
                    continue                           # the same or an overlapping passage
                chosen.append(r)
                spans.append((s["doc_id"], s["start"], s["end"]))
                grouping = grouping or name
                if len(chosen) == n:
                    break
            if len(chosen) == n:
                break
        if len(chosen) < n:
            return None
        texts = [r["input"]["text"] for r in chosen]
        lo_t, hi_t = spec["length_words"]
        if not lo_t <= sum(map(_words, texts)) <= hi_t or len(set(texts)) != n:
            return None
        dated = [e for r in chosen for e in r["target"]["records"] if e.get("datum")]
        years = sorted({int(e["datum"][:4]) for e in dated})
        if len(years) < 2:
            return None                                 # no condition with events on both sides
        p = ctx.parameters(task, spec, doc)
        kind = p.get("date_condition", "after")
        if kind == "between" and len(years) < 3:
            kind = "after"
        if kind == "after":
            a = rng.choice(years[:-1])
            rng_years, text = (a + 1, None), DATE_TEXT["after"].format(a=a)
        elif kind == "before":
            a = rng.choice(years[1:])
            rng_years, text = (None, a - 1), DATE_TEXT["before"].format(a=a)
        else:
            pairs = [(i, j) for i in range(len(years)) for j in range(i, len(years)) if (i, j) != (0, len(years) - 1)]
            i, j = rng.choice(pairs)
            if i == j:
                return None                             # one year: "v letech 1890 až 1890" is not a range
            rng_years, text = (years[i], years[j]), DATE_TEXT["between"].format(a=years[i], b=years[j])
        inside = [e for e in dated if in_years(e["datum"], *rng_years)]
        hits: dict[str, int] = {}
        for e in inside:
            for t, v in topic_hits(e["citace"] + " " + e["udalost"]).items():
                hits[t] = hits.get(t, 0) + v
        hinted = sorted(hits, key=lambda t: (-hits[t], t))
        if not hinted:
            return None                                 # no event inside the condition hints a topic
        if ctx.u(tid, "topic", rec["record_id"]) < spec.get("hint_share", 0.85):
            topic, choice = hinted[0], "hinted"
        else:
            rest = [t for t in TOPICS if t not in hinted]
            topic, choice = rng.choice(rest), "random"
        mode = rng.choices(*zip(*(spec.get("definitions") or {"names_only": 2, "with_definitions": 1}).items()))[0]
        topic_text = describe(topic, mode, TOPICS)
        if spec.get("field_sets"):
            sets, ws = zip(*spec["field_sets"].items())
            fields = fse_fields({"fields": rng.choices(sets, ws)[0].split()})
        else:
            fields = fse_fields(p)
        if "misto" in fields and not all("misto" in r["target"]["fields"] for r in chosen):
            fields.remove("misto")
        if p.get("sort") == "reverse_chronological" and "dokument" in fields:
            fields.remove("dokument")                   # reserved for heldout_composition (module docstring)
        ids = [item_id(_primary(r)["doc_id"], _primary(r)["start"], _primary(r)["end"]) for r in chosen]
        order = list(range(n))
        rng.shuffle(order)
        documents = {ids[i]: texts[i] for i in order}
        sources = [{**_primary(r), "field": f"documents.{i}"} for i, r in zip(ids, chosen)]
        p.update(topic=topic, date_condition=kind, fields=fields, undated="skip")
        return make_instance(
            task_id=tid, parameters=p, input={"documents": documents, "topic": topic_text, "date_condition": text},
            sources=sources, sampler=self.info(), seed=ctx.seed,
            derived=[{"field": "topic", "kind": "given", "rule": "event_topic_draw"},
                     {"field": "date_condition", "kind": "given", "rule": "year_condition_draw"}],
            strata={**stratum, "from_record": rec["record_id"],
                    "document_records": {i: r["record_id"] for i, r in zip(ids, chosen)},
                    "years": list(rng_years), "topic_choice": choice, "grouping": grouping,
                    "keep_if_empty": choice == "random"
                    or ctx.u(tid, "keep_empty", rec["record_id"]) < spec.get("hinted_empty_keep", 0.25),
                    "definitions": mode})


TOPIC_PROMPT = """Decide for each event below whether it concerns the topic a user asked about.

Topic: {topic}

The events were found in Czech documents (historical spelling and OCR errors are possible). Each
has a short description and the passage of the document that reports it. Judge by what the event
itself is about; an event that only mentions something of the topic in passing does not count.
Decide every event on its own.

EVENTS:
{events}

Answer for every event number.
JSON: {"events": {"1": true, "2": false}}"""


class FilterSortTeacher(TeacherGenerator):
    """The topic decision of every dated event of the documents inside the year condition (one
    teacher call); filter, sort and projection in code."""
    name = "filter_sort_teacher"
    version = "1"
    prompt_version = "filter-sort-1"
    max_output_tokens = 400
    SUPPORTED = {"undated": ("skip",)}
    checks = ("a boolean for every listed event, nothing else",
              "the records are recomputed from the accepted upstream ext.events records of the documents: dated "
              "events inside the year condition and on the topic, sorted by date (equal dates in text order)",
              "skipped: two selected events of different documents with the same or overlapping dates (possibly "
              "one event reported twice; no deduplication), or overlapping but unequal dates in one document "
              "(1938 and 1938-03: no defined order)")
    diagnostics = ("events judged on topic (strata of the answer: components.topic)",)
    limitations = ("one topic prompt, no second prompt or judge; the events, their dates and descriptions are the "
                   "ext.events teacher's (silver, recall not checked)",
                   "only dates with the year written in the reporting sentence; relative dates are undated",
                   "no semantic deduplication: instances where it could matter are skipped",
                   "undated=include_null is not generated")

    def prompt_template(self):
        return TOPIC_PROMPT

    def _events(self, inst):
        """(document id, index in its ext.events record, event) of the dated events inside the
        year condition, in document then text order."""
        lo, hi = inst["strata"]["years"]
        out = []
        for did in inst["input"]["documents"]:
            up = self._upstream(inst, did)
            for k, e in enumerate(up["target"]["records"]):
                if e.get("datum") and in_years(e["datum"], lo, hi):
                    out.append((did, k, e))
        return out

    def _upstream(self, inst, did):
        r = self.records.get(inst["strata"]["document_records"].get(did))
        if r is None or r["validation"]["status"] != "accepted":
            raise Skip(f"the ext.events record of document {did} is not accepted")
        if r["input"]["text"] != inst["input"]["documents"][did]:
            raise Reject(f"document {did} differs from its ext.events record")
        return r

    def requests(self, inst):
        if not self._events(inst):
            return {}
        return {"main": self.request(inst)}

    TOKENS_PER_EVENT = 12            # '"17": false, ' with some slack

    def request(self, inst):
        events = self._events(inst)
        evs = "\n\n".join(f"[{i}] description: {e['udalost']}\n    passage: {e['citace']}"
                          for i, (_, _, e) in enumerate(events, 1))
        prompt = fill(TOPIC_PROMPT, topic=inst["input"]["topic"], events=evs)
        budget = max(self.max_output_tokens, 100 + self.TOKENS_PER_EVENT * len(events))   # the answer, not the prompt
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": budget,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got = d.get("events")
        n = len(self._events(inst))
        if not isinstance(got, dict):
            raise Reject('"events" must be an object mapping each event number to true or false')
        dec = {str(k).strip("[] "): v for k, v in got.items()}
        want = {str(i) for i in range(1, n + 1)}
        if set(dec) != want:
            raise Reject(f"answer for events 1-{n}, each exactly once (missing: {sorted(want - set(dec), key=int)}, "
                         f"extra: {sorted(set(dec) - want)})")
        bad = [k for k, v in dec.items() if not isinstance(v, bool)]
        if bad:
            raise Reject(f"the answer for every event is true or false (not for {bad[:5]})")
        target = self.compose(inst, [dec[str(i)] for i in range(1, n + 1)])
        if not target["records"] and not inst["strata"].get("keep_if_empty", True):
            raise Skip("an empty answer for a hinted topic beyond hinted_empty_keep (empty answers come mainly from "
                       "the random topics of 1 - hint_share)")
        return target

    def combine(self, inst, values):
        return values["main"] if "main" in values else self.compose(inst, [])

    def compose(self, inst, decisions: list[bool]) -> dict:
        evs = self._events(inst)
        if len(decisions) != len(evs):
            raise Reject("one topic decision per event inside the year condition")
        docs = list(inst["input"]["documents"])
        sel = [(did, k, e) for (did, k, e), on in zip(evs, decisions) if on]
        for i, (d1, k1, e1) in enumerate(sel):
            for d2, k2, e2 in sel[i + 1:]:
                (a1, b1), (a2, b2) = date_interval(e1["datum"]), date_interval(e2["datum"])
                if a1 <= b2 and a2 <= b1 and (d1 != d2 or (a1, b1) != (a2, b2)):
                    raise Skip("selected events with overlapping dates in different documents or of different "
                               "precision: no defined order (and possibly one event reported twice)")
        rev = inst["parameters"].get("sort") == "reverse_chronological"

        def key(x):
            did, k, e = x
            a = date_interval(e["datum"])[0]
            a = tuple(-v for v in a) if rev else a
            return (a, docs.index(did), k)
        fields = fse_fields(inst["parameters"])
        rows = []
        for did, k, e in sorted(sel, key=key):
            full = {"datum": e["datum"], "popis": e["udalost"], "citace": e["citace"], "misto": e.get("misto"),
                    "dokument": did}
            rows.append({f: full[f] for f in fields})
        return {"fields": {f: dict(FSE_FIELDS[f]) for f in fields}, "records": rows, "as_list": True,
                "components": {"ext.events": dict(inst["strata"]["document_records"]),
                               "topic": [{"dokument": did, "event": k, "on_topic": on}
                                         for (did, k, _), on in zip(evs, decisions)]}}

    def validate(self, rec, target):
        comp = target.get("components") or {}
        try:
            again = self.compose(rec, [x["on_topic"] for x in comp.get("topic") or []])
        except (Reject, Skip, KeyError) as e:
            return [f"the composition cannot be recomputed: {e}"]
        p = []
        if again["records"] != target["records"]:
            p.append("the records differ from the composition of the component targets")
        if rec["parameters"].get("sort") == "reverse_chronological" and "dokument" in target["fields"]:
            p.append("reverse_chronological with the dokument field is reserved for heldout_composition")
        for r in target["records"]:
            if r["citace"] not in rec["input"]["documents"].get(r.get("dokument") or "", "") and \
                    not any(r["citace"] in t for t in rec["input"]["documents"].values()):
                p.append(f"citace {r['citace'][:40]!r} not in the documents")
        return p


SAMPLERS = [ClassifyExtractFromNer(), FilterSortFromEvents()]
GENERATORS = [ClassifyExtractTeacher, FilterSortTeacher]
