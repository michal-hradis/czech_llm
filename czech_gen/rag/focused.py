"""Query-focused output over a passage (#35): sum.focused and ret.query_title (generate mode).

Both start from query bundles (ret.query_generate, generator query_bundle), whose queries come
with the offsets of their evidence in the passage. The passage is the student's input text, and
the bundle query (or its keyword form) is the focus. The query's evidence makes the focus check
mechanical:

* sum.focused: the teacher lists the points of the text about the focus, each with an exact
  supporting quote. Checks:
  - the number of points;
  - one sentence per point;
  - every quote is in the text, and the quotes are in text order;
  - at least one quote overlaps the query's evidence.

  For a share of the instances (`foreign_share`, default 0.12) the focus is a query of another
  bundle, from another document. Whether the text says anything about it (an empty list) is the
  teacher's call.
* ret.query_title (generate_title): the teacher writes a short title of the part of the text that
  answers the query. Checks:
  - the title fits max_words, is one line and is not a question or a sentence;
  - it differs from the query and does not refer to "the text";
  - it shares a word stem with the query's evidence;
  - its words are in the pool lexicon (or in the text).
"""

from __future__ import annotations

from czech_bench.text import split_sentences, words

from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, Sampler, TeacherGenerator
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
    query), or the query's keyword form (focus_kind aspect). In `foreign_share` of the instances
    the focus comes from another accepted bundle of another document (construction `foreign`)."""
    name = "focus_from_bundle"
    version = "1"
    needs_records = True
    records: dict = {}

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
            others = sorted(r["record_id"] for r in self.records.values()
                            if r["task_id"] == rec["task_id"] and r["validation"]["status"] == "accepted"
                            and bundle_ok(r) and r["sources"][0]["component"] != rec["sources"][0]["component"])
            if not others:
                return None
            frec = self.records[others[int(ctx.u(tid, "other", rec["record_id"]) * len(others))]]
            cs = context_source(ctx, frec, "focus@context")
            if cs is None:
                return None
            sources.append(cs[1])
            cons = "foreign"
        ft = frec["target"]
        qs = _questions(ft) if kind == "query" else list(range(len(ft["items"])))
        if not qs:
            return None
        k = qs[int(ctx.u(tid, "query", rec["record_id"]) * len(qs))]
        focus = ft["items"][k] if kind == "query" else ft["variants"][k]["keywords"]
        variant = "query" if kind == "query" else "keywords"
        derived = [generated_input(frec, "focus", "focus@context" if foreign else "text", query=k, variant=variant)]
        return make_instance(task_id=tid, parameters=params, input={"text": rec["input"]["text"], "focus": focus},
                             sources=sources, sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "focus_record": frec["record_id"],
                                     "query": k, "construction": cons})


FOCUSED_PROMPT = """List what the Czech text says about the focus below: {n_rule} Each point is one
Czech sentence of your own, in the order of the text, with only information from the text that is
relevant to the focus (nothing about other topics, no outside knowledge). For every point give the
exact quote of the text that supports it (copied character for character, at most one sentence).
If the text says nothing about the focus, return an empty list.

FOCUS ({kind}): {focus}

TEXT:
<<<
{text}
>>>

JSON: {"points": [{"text": "...", "support": "..."}]}"""
N_RULE = {"up_to_5": "at most 5 points (as many as the text gives, fewer if it says little).",
          1: "exactly 1 point.", 2: "exactly 2 points.", 3: "exactly 3 points.", 5: "exactly 5 points."}
KIND_EN = {"query": "a user's question", "aspect": "a topic"}


class FocusedTeacher(TeacherGenerator):
    """sum.focused: points with located supporting quotes. An own focus (the passage's query)
    must give points, one of whose quotes overlaps the query's evidence; a foreign focus may
    give none."""
    name = "focused_teacher"
    version = "2"
    prompt_version = "focused-1"
    max_output_tokens = 900
    SUPPORTED = {"multi_document": (False,)}
    checks = ("the number of points matches n_points (exact, or at most 5 for up_to_5)",
              "each point a single sentence of at most 40 words (abbreviations such as 'Jul.' do not end it), "
              "all different",
              "every supporting quote is located in the text; the quotes are in text order",
              "own focus: at least one point, one quote overlapping the query's evidence; foreign focus: the "
              "teacher's call (an empty list allowed)")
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
        problems, items, spans = [], [], []
        for p in pts:
            if not isinstance(p, dict):
                problems.append('every point is {"text": "...", "support": "..."}')
                continue
            try:
                s = one_line(p.get("text"), "text")
                q = one_line(p.get("support"), "support").strip('„“"')
            except Reject as e:
                problems.append(str(e))
                continue
            if n_words(s) > 40 or sum(n_words(x) >= 3 for x in split_sentences(s)) > 1:
                problems.append(f"{s[:40]!r}: a point is one sentence")
            hits = find(text, q)
            if not hits:
                problems.append(f"the support {q[:50]!r} is not in the text: copy it exactly")
                continue
            items.append(s)
            spans.append(hits[0])
        if n == "up_to_5" and len(items) > 5:
            problems.append(f"{len(items)} points, at most 5")
        if n != "up_to_5" and items and len(items) != int(n):
            problems.append(f"{len(items)} points, exactly {n} required")
        if len({s.casefold() for s in items}) != len(items):
            problems.append("the points are not all different")
        if any(b[0] < a[0] for a, b in zip(spans, spans[1:])):
            problems.append("give the points in the order of the text")
        if own:
            if not pts:
                problems.append("the text does say something about the focus: list it")
            elif spans:
                ev = self.evidence(inst)
                if ev and not any(a < e and s < b for a, b in spans for s, e in ev):
                    problems.append("the points miss the part of the text that answers the focus")
        if problems:
            raise Reject("; ".join(problems))
        if not own and items:
            self.note("diagnostic: points for a focus from another document")
        return {"items": items, "ordered": False}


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


class TitleTeacher(TeacherGenerator):
    name = "query_title_teacher"
    version = "1"
    prompt_version = "title-1"
    max_output_tokens = 200
    SUPPORTED = {"mode": ("generate_title",)}
    checks = ("a single line of at most max_words words, not a question, no final period, not the query",
              "shares a word stem with the query's evidence in the text (about the relevant part)",
              "no reference to the text; every lower-case word in the pool lexicon or sharing a stem with the text")
    limitations = ("no judge: faithfulness beyond the stem overlap is the teacher's",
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
        if title.endswith("?") or title.endswith("."):
            problems.append("a title is not a question and has no final period")
        if title.casefold() == query.casefold():
            problems.append("the title must not repeat the query")
        if refers_to_passage(title):
            problems.append("the title refers to the text")
        up = self.records.get(inst["strata"]["from_record"]) or {}
        ev = ((up.get("target") or {}).get("evidence") or [])
        k = inst["strata"]["query"]
        quotes = " ".join(text[a:b] for a, b in ev[k]) if k < len(ev) else ""
        if quotes and not any(len(w) > 3 and stem_in(w, quotes) for w in words(title)):
            problems.append("the title must describe the part of the text that answers the query")
        unknown = [w for w in unknown_words(self.pool, title) if not stem_in(w, text)]
        if unknown:
            problems.append(f"{', '.join(unknown)} is not a Czech word form (misspelled?)")
        if problems:
            raise Reject("; ".join(problems))
        return {"text": title}


SAMPLERS = {s.name: s for s in (FocusFromBundle(), TitleFromBundle())}
GENERATORS = {g.name: g for g in (FocusedTeacher, TitleTeacher)}
