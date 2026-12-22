"""Query-focused output over a passage (#35): sum.focused and ret.query_title (generate mode).

Both start from query bundles (ret.query_generate, generator query_bundle), whose queries come
with the offsets of their evidence in the passage. The passage is the student's input text, and
the bundle query (or its keyword form) is the focus. The query's evidence makes the focus check
mechanical:

* sum.focused: the teacher lists the points of the text about the focus, each with one or more
  exact supporting quotes (kept in the target as `support` offsets, for inspection and reuse).
  Checks: the number of points; one sentence per point; every quote is in the text.
  For a share of the instances (`foreign_share`, default 0.12) the focus is a query of another
  bundle, from another document. Whether the text says anything about the focus (an empty list)
  is the teacher's call for every focus: the query's recorded evidence is one span, not an
  exhaustive record of the relevant information, so own/foreign, the overlap with that evidence
  and the quote order are diagnostics.
* ret.query_title (generate_title): the teacher writes a short title of the part of the text that
  answers the query. Checks: max_words, one line, not a question, no final period (except after
  an abbreviation or ordinal), not the query. A stem overlap with the evidence, the pool lexicon
  and passage-reference cues are diagnostics: a good title may use a synonym, a higher-level
  description, a rare name or an acronym.
"""

from __future__ import annotations

import re

from czech_bench.text import split_sentences, words

from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import context_source, generated_input, n_words, one_line, unknown_words
from .queries import bundle_ok, refers_to_passage
from .search import stem_in


def _main(ctx, rec):
    src = next((s for s in rec["sources"] if s["role"] == "main"), None)
    if src is None:
        return None
    doc = ctx.pool.get(src["doc_id"])
    return doc, source_ref(doc, (src["start"], src["end"]), "main", "text")


def _questions(t: dict) -> list[int]:
    styles = t.get("styles") or ["question"] * len(t["items"])
    return [k for k in range(len(t["items"])) if styles[k] == "question"]


# ============================================================================ sum.focused

class FocusFromBundle(Sampler):
    """sum.focused from a bundle: its passage as the text and one query as the focus (focus_kind
    query), or the query's keyword form (focus_kind aspect). An exact n_points of 2 or more takes
    a broader focus: the bundle's broad form of the query (aspect), and a query focus is skipped,
    so that a narrow single-fact question never asks for several points. In `foreign_share` of
    the instances the focus comes from another accepted bundle of another document (construction
    `foreign`), drawn by seeded random sampling from an index of the eligible bundles built once
    per record set."""
    name = "focus_from_bundle"
    version = "2"
    needs_records = True
    records: dict = {}
    _index: tuple = (None, [])

    def check_spec(self, task, spec):
        def configured(name):
            v = (spec.get("parameters") or {}).get(name)
            if isinstance(v, dict) and "choice" in v:
                return list(v["choice"])
            return v if isinstance(v, list) else ([] if v is None else [v])
        exact = [n for n in configured("n_points") if str(n) != "up_to_5" and int(n) >= 2]
        if exact:
            if spec.get("foreign_share", 0.12):
                raise SpecError(f"{task['id']}: exact n_points {exact} need foreign_share: 0 (an unrelated focus "
                                "has no points to count); keep the foreign and empty controls in the up_to_5 route")
            if "query" in [str(k) for k in configured("focus_kind")] or not configured("focus_kind"):
                raise SpecError(f"{task['id']}: exact n_points {exact} take broad aspect focuses: focus_kind: aspect")

    def eligible(self, task_id: str) -> list[dict]:
        """The accepted bundles of the run (sorted by record id), indexed once per record set."""
        if self._index[0] is not self.records:
            rs = sorted((r for r in self.records.values() if r["task_id"] == task_id
                         and r["validation"]["status"] == "accepted" and bundle_ok(r)), key=lambda r: r["record_id"])
            self._index = (self.records, rs)
        return self._index[1]

    def foreign_bundle(self, ctx, tid: str, rec: dict) -> dict | None:
        rs = self.eligible(rec["task_id"])
        comp = rec["sources"][0]["component"]
        rng = ctx.rng(tid, "other", rec["record_id"])
        for _ in range(min(len(rs), 20)):
            r = rs[rng.randrange(len(rs))]
            if r["sources"][0]["component"] != comp:
                return r
        return None

    def make_derived(self, ctx, task, spec, rec, stratum):
        t, tid = rec.get("target") or {}, task["id"]
        main = _main(ctx, rec)
        if not bundle_ok(rec) or not t.get("evidence") or main is None:
            return None
        doc, src = main
        params = ctx.parameters(task, spec, doc, multi_document=False)
        kind = params.get("focus_kind", "query")
        foreign = ctx.u(tid, "foreign", rec["record_id"]) < spec.get("foreign_share", 0.12)
        sources, cons = [src], "own"
        frec = rec
        if foreign:
            frec = self.foreign_bundle(ctx, tid, rec)
            if frec is None:
                return None
            cs = context_source(ctx, frec, "focus@context")
            if cs is None:
                return None
            sources.append(cs[1])
            cons = "foreign"
        ft = frec["target"]
        n = params.get("n_points", "up_to_5")
        broad = n != "up_to_5" and int(n) >= 2
        if broad and kind == "query":
            return None
        if kind == "query":
            qs = _questions(ft)
        else:
            need = "broad" if broad else "keywords"
            qs = [k for k in range(len(ft["items"])) if need in ft["variants"][k]]
        if not qs:
            return None
        k = qs[int(ctx.u(tid, "query", rec["record_id"]) * len(qs))]
        variant = "query" if kind == "query" else ("broad" if broad else "keywords")
        focus = ft["items"][k] if kind == "query" else ft["variants"][k][variant]
        derived = [generated_input(frec, "focus", "focus@context" if foreign else "text", query=k, variant=variant)]
        return make_instance(task_id=tid, parameters=params, input={"text": rec["input"]["text"], "focus": focus},
                             sources=sources, sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "focus_record": frec["record_id"],
                                     "query": k, "construction": cons})


FOCUSED_PROMPT = """List what the Czech text says about the focus below: {n_rule} Each point is one
Czech sentence of your own, in the order of the text, with only information from the text that is
relevant to the focus (nothing about other topics, no outside knowledge, no repetition). For every
point give the exact quotes of the text that support it (copied character for character, each at
most one sentence; usually one). If the text says nothing about the focus, return an empty list.

FOCUS ({kind}): {focus}

TEXT:
<<<
{text}
>>>

JSON: {"points": [{"text": "...", "support": ["..."]}]}"""
N_RULE = {"up_to_5": "at most 5 points (as many as the text gives, fewer if it says little).",
          **{n: f"exactly {n} point{'s' if n > 1 else ''} if the text gives that many distinct relevant points; "
                f"if it gives fewer, list only those (never invent, split or repeat a point to reach {n})."
             for n in (1, 2, 3, 5)}}
KIND_EN = {"query": "a user's question", "aspect": "a topic"}


class FocusedTeacher(TeacherGenerator):
    """sum.focused: points with located supporting quotes (target `support`: per point the
    [start, end] offsets of its quotes in the text). Whether the text says anything about the
    focus is the teacher's call; own/foreign, the overlap with the query's evidence and the quote
    order are diagnostics."""
    name = "focused_teacher"
    version = "4"
    prompt_version = "focused-3"
    max_output_tokens = 900
    SUPPORTED = {"multi_document": (False,)}
    checks = ("the number of points matches n_points (exact, or at most 5 for up_to_5); for an exact count, fewer "
              "points skip the instance without a retry (never pushing the teacher to invent points)",
              "each point a single sentence of at most 40 words (abbreviations such as 'Jul.' do not end it), "
              "all different",
              "every point has one or more supporting quotes, each located in the text")
    diagnostics = ("own focus with no points; no quote overlapping the query's evidence (a paraphrased point "
                   "may use another valid quote); a foreign focus with points; points not in text order",)
    limitations = ("no judge: that each point follows from its quote is the teacher's",
                   "single passages only (multi_document not generated)")

    def prompt_template(self):
        return FOCUSED_PROMPT + repr(N_RULE) + repr(KIND_EN)

    def request(self, inst):
        p = inst["parameters"]
        n = p.get("n_points", "up_to_5")
        prompt = fill(FOCUSED_PROMPT, n_rule=N_RULE[n], kind=KIND_EN[p.get("focus_kind", "query")],
                      focus=inst["input"]["focus"], text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def evidence(self, inst) -> list[tuple[int, int]]:
        up = self.records.get(inst["strata"]["from_record"]) or {}
        ev = (up.get("target") or {}).get("evidence") or []
        k = inst["strata"]["query"]
        return [tuple(x) for x in ev[k]] if k < len(ev) else []

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        pts = d.get("points")
        if not isinstance(pts, list):
            raise Reject('"points" must be a list of {"text": "...", "support": "..."}')
        text = inst["input"]["text"]
        own = inst["strata"]["construction"] == "own"
        n = inst["parameters"].get("n_points", "up_to_5")
        problems, items, support = [], [], []
        for p in pts:
            if not isinstance(p, dict):
                problems.append('every point is {"text": "...", "support": ["..."]}')
                continue
            sup = p.get("support")
            sup = [sup] if isinstance(sup, str) else sup
            try:
                s = one_line(p.get("text"), "text")
                if not isinstance(sup, list) or not sup:
                    raise Reject('"support" must be a list of quotes')
                qs = [one_line(q, "support").strip('„“"') for q in sup]
            except Reject as e:
                problems.append(str(e))
                continue
            if n_words(s) > 40 or sum(n_words(x) >= 3 for x in split_sentences(s)) > 1:
                problems.append(f"{s[:40]!r}: a point is one sentence")
            spans = []
            for q in qs:
                hits = find(text, q)
                if not hits:
                    problems.append(f"the support {q[:50]!r} is not in the text: copy it exactly")
                    break
                spans.append(list(hits[0]))
            else:
                items.append(s)
                support.append(spans)
        if n == "up_to_5" and len(items) > 5:
            problems.append(f"{len(items)} points, at most 5")
        if n != "up_to_5" and len(items) > int(n):
            problems.append(f"{len(items)} points, exactly {n} required")
        if len({s.casefold() for s in items}) != len(items):
            problems.append("the points are not all different")
        if problems:
            raise Reject("; ".join(problems))
        if n != "up_to_5" and len(items) < int(n):
            # the text has fewer relevant points: no retry that would push the teacher to invent one
            raise Skip(f"the text gives {len(items)} relevant points, fewer than n_points={n}")
        firsts = [min(a for a, _ in sp) for sp in support]
        if any(b < a for a, b in zip(firsts, firsts[1:])):
            self.note("diagnostic: points not in text order")
        if own and not items:
            self.note("diagnostic: no points for the passage's own query")
        elif own:
            ev = self.evidence(inst)
            if ev and not any(a < e and s < b for sp in support for a, b in sp for s, e in ev):
                self.note("diagnostic: no quote overlaps the query's recorded evidence")
        if not own and items:
            self.note("diagnostic: points for a focus from another document")
        return {"items": items, "ordered": False, "support": support}


# ============================================================================ ret.query_title

class TitleFromBundle(Sampler):
    """ret.query_title (generate_title) from a bundle: one question and the passage."""
    name = "title_from_bundle"
    version = "1"

    def make_derived(self, ctx, task, spec, rec, stratum):
        t, tid = rec.get("target") or {}, task["id"]
        main = _main(ctx, rec)
        if not bundle_ok(rec) or not t.get("evidence") or main is None:
            return None
        qs = _questions(t)
        if not qs:
            return None
        k = qs[int(ctx.u(tid, "query", rec["record_id"]) * len(qs))]
        doc, src = main
        params = ctx.parameters(task, spec, doc, mode="generate_title")
        return make_instance(task_id=tid, parameters=params, input={"query": t["items"][k], "text": rec["input"]["text"]},
                             sources=[src], sampler=self.info(), seed=ctx.seed,
                             derived=[generated_input(rec, "query", "text", query=k, variant="query")],
                             strata={**stratum, "from_record": rec["record_id"], "query": k})


TITLE_PROMPT = """A user searched for the query below and found this Czech text. Write a short Czech
title (at most {max_words} words) for the part of the text that answers the query: describe that
part, not the main topic of the whole text. Use only information from the text. A title is a noun
phrase or a short headline, not a question and not a full sentence ending with a period.

QUERY: {query}

TEXT:
<<<
{text}
>>>

JSON: {"title": "..."}"""


# a final period that belongs to an abbreviation or an ordinal ("20. stol.", "Karel IV.", "č. 5.")
ABBREV_END = re.compile(r"(?:\b[IVXLCDM]+|\d+|\b\w{1,4})\.$")


class TitleTeacher(TeacherGenerator):
    name = "query_title_teacher"
    version = "2"
    prompt_version = "title-1"
    max_output_tokens = 200
    SUPPORTED = {"mode": ("generate_title",)}
    checks = ("a single line of at most max_words words, not a question, not the query",
              "no final period, except after an abbreviation or an ordinal")
    diagnostics = ("no word sharing a stem with the query's evidence (a synonym or higher-level description is "
                   "valid); words not in the pool lexicon (rare names, historical terms, acronyms are valid); a "
                   "lexical cue of a reference to the text",)
    limitations = ("no judge: relevance and faithfulness are the teacher's (sample review)",
                   "extract_heading mode is not generated (needs documents with section headings)")

    def prompt_template(self):
        return TITLE_PROMPT

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(TITLE_PROMPT, max_words=p.get("max_words", 8), query=inst["input"]["query"],
                      text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        title = one_line(d.get("title"), "title").strip('„“"')
        text, query = inst["input"]["text"], inst["input"]["query"]
        mx = int(inst["parameters"].get("max_words", 8))
        problems = []
        if n_words(title) > mx:
            problems.append(f"the title has {n_words(title)} words, at most {mx}")
        if title.endswith("?"):
            problems.append("a title is not a question")
        if title.endswith(".") and not ABBREV_END.search(title):
            problems.append("a title has no final period")
        if title.casefold() == query.casefold():
            problems.append("the title must not repeat the query")
        if problems:
            raise Reject("; ".join(problems))
        if refers_to_passage(title):
            self.note("diagnostic: the title may refer to the text")
        up = self.records.get(inst["strata"]["from_record"]) or {}
        ev = ((up.get("target") or {}).get("evidence") or [])
        k = inst["strata"]["query"]
        quotes = " ".join(text[a:b] for a, b in ev[k]) if k < len(ev) else ""
        if quotes and not any(len(w) > 3 and stem_in(w, quotes) for w in words(title)):
            self.note("diagnostic: no title word shares a stem with the query's evidence")
        unknown = [w for w in unknown_words(self.pool, title) if not stem_in(w, text)]
        if unknown:
            self.note(f"diagnostic: {', '.join(unknown)} not in the pool lexicon")
        return {"text": title}


SAMPLERS = {s.name: s for s in (FocusFromBundle(), TitleFromBundle())}
GENERATORS = {g.name: g for g in (FocusedTeacher, TitleTeacher)}
