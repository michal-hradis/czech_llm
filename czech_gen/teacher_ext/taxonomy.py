"""Category proposals for a collection of passages with a teacher (cls.taxonomy_generate, #34).

The sampler collects 5-12 short passages (spec `item_words`) of different documents and split
components, so that the collection has 2-6 topic clusters by the keyword hints of cls.topic
(`topic_hits`: the passage's top topic with at least three hint words and twice as many as
any other topic). The number of clusters is
the requested number of categories (`n_categories`); the hints only build the collection and are
kept as a diagnostic in the strata, never in the target. In `stray_share` of the instances one
passage without any hint word is added (a candidate for "jiné").

One teacher call names exactly n categories (Czech name of at most four words, a one-line
description) and assigns every passage to one of them, or to "jiné" when it fits none. Checks
are mechanical: every passage exactly once, exactly n named categories, each with a passage,
distinct non-empty names of at most four words, a description, jiné for at most a quarter of the
passages. Records are ordered by the first passage they contain; assign_items false keeps only
the names and descriptions. Labels are silver (the teacher's taxonomy; no judge).

Not generated: two-level taxonomies (structure two_level), known groupings (Wikipedia
categories, rubrics: not in the v0.2 pool), ranges of n_categories.
"""

from __future__ import annotations

import json
import re

from czech_bench.text import letter_ratio, words

from .. import units
from ..answers import parse_json
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .classify import OTHER, topic_hits

GENRES = ("news", "periodical", "encyclopedic", "web", "administrative")
MAX_WORDS = 4
CATCH_ALL = {"ostatní", "různé", "další", "ostatní témata", "různá témata", "smíšené", "nezařazené"}
FIELDS = {"kategorie": {"type": "str", "label": "kategorie"},
          "popis": {"type": "str", "label": "popis"},
          "polozky": {"type": "ids", "label": "položky"}}


def top_topic(text: str) -> str | None:
    """The passage's hinted topic: the most frequent one with at least three hint words and at
    least twice as many as any other topic."""
    hits = sorted(topic_hits(text).items(), key=lambda kv: -kv[1])
    if not hits or hits[0][1] < 3 or (len(hits) > 1 and hits[0][1] < 2 * hits[1][1]):
        return None
    return hits[0][0]


class TaxonomyCollection(Sampler):
    """5-12 passages of different documents (different split components) in 2-6 hinted topic
    clusters of at least `min_cluster` passages; the anchor document gives the first cluster."""
    name = "taxonomy_collection"
    version = "2"
    TRIES = 400

    def __init__(self):
        self._pools = {}

    def _candidates(self, ctx, task, spec) -> list[dict]:
        key = (task["id"], repr(sorted(spec["select"].items())))
        hit = self._pools.get(key)
        if hit is None or hit[0] is not ctx.pool:
            docs = [d for d in ctx.pool.eligible(spec["select"]) if d.get("genre") in GENRES]
            hit = self._pools[key] = (ctx.pool, docs)
        return hit[1]

    def _passage(self, ctx, spec, doc, u: float):
        sp = units.take("passage", doc["text"], u, tuple(spec.get("item_words", [15, 80])))
        if sp is None:
            return None
        t = doc["text"][sp[0]:sp[1]]
        if letter_ratio(t) < 0.7 or not ctx.text_ok(t, spec) or "\n" in t.strip():
            return None
        return sp, t

    def make(self, ctx, task, spec, doc, stratum):
        if doc.get("genre") not in GENRES:
            return None
        p = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "collection", doc["id"])
        first = self._passage(ctx, spec, doc, ctx.u(task["id"], "pos", doc["id"]))
        if first is None or top_topic(first[1]) is None:
            return None
        k = p.get("n_categories")
        k = int(k) if k is not None else rng.randint(2, 6)
        lo, hi = spec.get("n_items", [5, 12])
        stray = rng.random() < float(spec.get("stray_share", 0.15))
        if max(lo, 2 * k) + stray > max(hi, 2 * k):    # with the stray passage, still at most n_items
            stray = False
        n = rng.randint(max(lo, 2 * k), max(hi, 2 * k) - stray)
        sizes = [2] * k
        for _ in range(n - 2 * k):
            sizes[rng.randrange(k)] += 1
        topics = [top_topic(first[1])]
        want = {topics[0]: sizes[0] - 1}
        chosen = [(doc, first[0], first[1], topics[0])]
        comps = {doc["component"]}
        docs = self._candidates(ctx, task, spec)
        for _ in range(self.TRIES):
            if sum(want.values()) == 0 and len(want) == k and not stray:
                break
            d = docs[rng.randrange(len(docs))]
            if d["component"] in comps:
                continue
            got = self._passage(ctx, spec, d, rng.random())
            if got is None:
                continue
            t = got[1]
            if stray and not topic_hits(t):
                chosen.append((d, got[0], t, None))
                comps.add(d["component"])
                stray = False
                continue
            top = top_topic(t)
            if top is None:
                continue
            if top not in want:
                if len(want) == k:
                    continue
                want[top] = sizes[len(want)]
            if want[top] == 0:
                continue
            want[top] -= 1
            chosen.append((d, got[0], t, top))
            comps.add(d["component"])
        if len(want) != k or sum(want.values()) or stray:
            return None
        if len({c[2] for c in chosen}) != len(chosen):
            return None
        lo_w, hi_w = spec["length_words"]
        if not lo_w <= sum(len(words(c[2])) for c in chosen) <= hi_w:
            return None
        rng.shuffle(chosen)
        ids = [item_id(d["id"], sp[0], sp[1]) for d, sp, _, _ in chosen]
        params = dict(p, n_categories=k)
        params.setdefault("structure", "flat")
        return make_instance(task_id=task["id"], parameters=params,
                             input={"items": dict(zip(ids, [c[2] for c in chosen])), "n_categories": str(k)},
                             # the sampled document's passage first: the primary source
                             sources=sorted((source_ref(d, sp, "main", f"items.{i}") for i, (d, sp, _, _) in zip(ids, chosen)),
                                            key=lambda s: s["doc_id"] != doc["id"]),
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "hints": {i: c[3] for i, c in zip(ids, chosen)}},
                             derived=[{"field": "n_categories", "kind": "given", "rule": "hinted_topic_clusters"}])


TAXONOMY_PROMPT = """Propose categories for the numbered Czech passages below and assign each passage to one.

- Give exactly {n} categories. Each category has a Czech name of at most {max_words} words (a noun phrase, \
not a sentence; no numbering) and a one-line Czech description ("popis", at most 15 words).
- Group the passages by what they are about. The categories must be distinct and must not overlap; \
do not join unrelated topics into one category ("sport a zvířata").
- Every passage belongs to exactly one category, by its number. Every category gets at least one passage.
- A passage that fits none of the {n} categories goes to an extra category "jiné" (use it only when \
necessary; it does not count among the {n}). It is written like the others: \
{"kategorie": "jiné", "popis": "...", "polozky": [...]}.
- Before answering, check that each of the numbers 1-{n_items} is in exactly one category.

PASSAGES:
{passages}

JSON: {"categories": [{"kategorie": "...", "popis": "...", "polozky": [1, 4]}]}"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


class TaxonomyTeacher(TeacherGenerator):
    name = "taxonomy_teacher"
    version = "2"
    prompt_version = "tax-3"
    max_output_tokens = 700
    route = "teacher"
    SUPPORTED = {"structure": ("flat",), "assign_items": (True, False)}
    checks = ("one call names the categories and assigns every passage (numbered as the student sees them); "
              "every passage exactly once; exactly n_categories named categories, each with a passage; names "
              "distinct, non-empty, at most four words; a one-line description; jiné only extra, for at most a "
              "quarter of the passages",)
    diagnostics = ("agreement of the teacher's grouping with the keyword-hint clusters (adjusted Rand index, "
                   "in a note)",)
    limitations = ("the taxonomy is the teacher's (silver), no judge of names and descriptions",
                   "flat taxonomies with an exact number of categories only",
                   "the hint clusters build the collection, they are not a reference grouping")

    def prompt_template(self):
        return TAXONOMY_PROMPT

    def request(self, inst):
        items = list(inst["input"]["items"].values())
        passages = "\n\n".join(f"[{i}]\n{t}" for i, t in enumerate(items, 1))
        prompt = fill(TAXONOMY_PROMPT, n=inst["input"]["n_categories"], max_words=str(MAX_WORDS),
                      n_items=str(len(items)), passages=passages)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for x in notes:
            self.note(x)
        cats = d.get("categories")
        if not isinstance(cats, list) or not all(isinstance(c, dict) for c in cats):
            raise Reject('"categories" must be a list of objects {"kategorie", "popis", "polozky"}')
        keys = list(inst["input"]["items"])
        records, problems = [], []
        for c in cats:
            name = str(c.get("kategorie") or "").strip()
            desc = str(c.get("popis") or "").strip()
            raw = c.get("polozky")
            if not isinstance(raw, list):
                problems.append(f'every category, jiné too, is an object {{"kategorie": ..., "popis": ..., "polozky": '
                                f'[passage numbers]}} (not {json.dumps(c, ensure_ascii=False)[:60]})')
                continue
            nums = []
            for x in raw:
                s = str(x).strip("[] ")
                if not s.isdigit() or not 1 <= int(s) <= len(keys):
                    problems.append(f'category "{name}": {x!r} is not a passage number 1-{len(keys)}')
                else:
                    nums.append(int(s))
            records.append({"kategorie": name, "popis": desc, "polozky": [keys[i - 1] for i in sorted(set(nums))]})
        if problems:
            raise Reject("; ".join(problems))
        target = self._target(inst, records)
        problems = self.problems(inst, target)
        if problems:
            raise Reject("; ".join(problems))
        self._diagnose(inst, target)
        if not inst["parameters"].get("assign_items", True):
            # names and descriptions only; the teacher's assignment checked the taxonomy above
            # (jiné, a group of leftovers, is not a category of the taxonomy)
            target = {"fields": {k: v for k, v in FIELDS.items() if k != "polozky"},
                      "records": [{k: v for k, v in r.items() if k != "polozky"} for r in target["records"]
                                  if _norm(r["kategorie"]) != OTHER]}
        return target

    @staticmethod
    def _target(inst, records):
        order = {k: i for i, k in enumerate(inst["input"]["items"])}
        for r in records:
            r["polozky"] = sorted(r["polozky"], key=lambda k: order[k])
        # named categories by their first passage, jiné last
        records.sort(key=lambda r: (_norm(r["kategorie"]) == OTHER,
                                    order[r["polozky"][0]] if r["polozky"] else len(order)))
        return {"fields": dict(FIELDS), "records": records}

    def problems(self, inst, target) -> list[str]:
        keys = list(inst["input"]["items"])
        num = {k: i for i, k in enumerate(keys, 1)}
        n = int(inst["input"]["n_categories"])
        recs = target["records"]
        assigned = all("polozky" in r for r in recs)
        p = []
        named = [r for r in recs if _norm(r["kategorie"]) != OTHER]
        if len(named) != n:
            p.append(f"give exactly {n} categories besides jiné, not {len(named)}")
        if len(recs) - len(named) > 1:
            p.append("one jiné category at most")
        seen = set()
        for r in recs:
            name = r["kategorie"]
            if not name:
                p.append("a category without a name")
                continue
            if len(words(name)) > MAX_WORDS:
                p.append(f'"{name}": a name of at most {MAX_WORDS} words')
            if _norm(name) in CATCH_ALL:
                p.append(f'"{name}": a catch-all category; name it "jiné" (it does not count among the categories)')
            if _norm(name) in seen:
                p.append(f'"{name}": two categories with the same name')
            seen.add(_norm(name))
            if not r["popis"] or "\n" in r["popis"]:
                p.append(f'"{name}": give a one-line description')
            elif len(words(r["popis"])) > 25:
                p.append(f'"{name}": the description must be one short line')
            if assigned and not r["polozky"]:
                p.append(f'"{name}": a category without passages')
        if not assigned:
            return p
        counts = {}
        for r in recs:
            for k in r["polozky"]:
                counts[k] = counts.get(k, 0) + 1
        missing = [num[k] for k in keys if k not in counts]
        twice = [num[k] for k in keys if counts.get(k, 0) > 1]
        if missing:
            p.append(f"passages {missing} are in no category")
        if twice:
            p.append(f"passages {twice} are in several categories; each passage belongs to exactly one")
        if any(k not in num for k in counts):
            p.append("unknown passages")
        other = sum(len(r["polozky"]) for r in recs if _norm(r["kategorie"]) == OTHER)
        if other * 4 > len(keys):
            p.append(f"{other} passages in jiné: use jiné only for a passage that fits none of the categories")
        return p

    def _diagnose(self, inst, target):
        hints = (inst.get("strata") or {}).get("hints") or {}
        if not hints:
            return
        lab = {k: i for i, r in enumerate(target["records"]) for k in r["polozky"]}
        keys = [k for k in hints if k in lab]
        self.note(f"diagnostic: adjusted Rand index vs hint clusters "
                  f"{ari([hints[k] or '-' for k in keys], [lab[k] for k in keys]):.2f}")

    def validate(self, rec, target):
        p = []
        want = list(FIELDS) if rec["parameters"].get("assign_items", True) else ["kategorie", "popis"]
        if list(target["fields"]) != want or any(list(r) != want for r in target["records"]):
            p.append(f"fields {want}")
            return p
        if "polozky" not in want and any(_norm(r["kategorie"]) == OTHER for r in target["records"]):
            p.append("names only: jiné is not a category of the taxonomy")
        if "polozky" in want:
            recs = target["records"]
            if recs != self._target(rec, [dict(r, polozky=list(r["polozky"])) for r in recs])["records"]:
                p.append("categories not ordered by their first passage")
        return p + self.problems(rec, target)


def ari(a: list, b: list) -> float:
    """The adjusted Rand index of two labelings of the same items."""
    from collections import Counter
    from math import comb
    n = len(a)
    if n < 2:
        return 1.0
    pairs = Counter(zip(a, b))
    s_ij = sum(comb(v, 2) for v in pairs.values())
    s_a = sum(comb(v, 2) for v in Counter(a).values())
    s_b = sum(comb(v, 2) for v in Counter(b).values())
    exp = s_a * s_b / comb(n, 2)
    mx = (s_a + s_b) / 2
    return 1.0 if mx == exp else (s_ij - exp) / (mx - exp)


SAMPLERS = [TaxonomyCollection()]
GENERATORS = [TaxonomyTeacher]
