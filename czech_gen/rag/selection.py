"""Relevance-based selection over retrieved candidates (#35): comp.retrieve_summarize and
ret.crosslingual_relevance.

* comp.retrieve_summarize: the query and candidates of an accepted ret.relevance_classify
  record (#23: a teacher query, its own passage and BM25 hard negatives, graded by the teacher
  one candidate at a time). The selection is the component target: the candidates graded
  relevantní. The teacher summarizes only the selected passages with the query as the focus,
  without seeing the others, so a distractor cannot leak into the summary by construction. When
  nothing is selected the target is the catalogue's fixed answer and no request is sent. In
  `empty_share` (default 0.1) of the instances the candidates graded relevantní or částečně
  relevantní are left out (construction `no_relevant`), so the remaining ones are all graded
  nerelevantní: the catalogue's empty items.
* ret.crosslingual_relevance: an accepted query bundle's English variant of a question as the
  query and Czech candidates: the bundle passage (the query's own) and BM25 hard negatives
  retrieved with the Czech query. WMT is benchmark-only, so this is the catalogue's training
  route ("Czech Wikipedia passages with teacher-translated queries"; here the passages of the
  v0.2 pool). The teacher grades every candidate against the Czech query it wrote the English one
  from (the same information need), one candidate at a time as for ret.relevance_classify; the
  student sees the English query. German queries are not generated (the bundles have an English
  variant only), nor Czech queries over foreign candidates (no foreign passages for training).

Both are silver: the labels are a teacher's, and the summary is not judged.
"""

from __future__ import annotations

import re

from ..answers import plain_text
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..sample import SpecError
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import SYSTEM, RelevanceGrades, fill
from .common import context_source, generated_input
from .evidence import RetrievedPassages, _quotes
from .queries import bundle_ok

EMPTY = "Žádná z pasáží se dotazu netýká."
SELECTED = ("relevantní",)
ON_TOPIC = ("relevantní", "částečně relevantní")


# ============================================================================ comp.retrieve_summarize

class RetrieveSummarizeFromRelevance(Sampler):
    """comp.retrieve_summarize from an accepted ret.relevance_classify record: its query and
    candidates (construction `all`), or (`empty_share`) only its candidates graded nerelevantní
    (`no_relevant`); at least `min_candidates` (default 3) either way, and at least one selected
    candidate for `all`."""
    name = "retrieve_summarize_from_relevance"
    version = "1"

    def check_spec(self, task, spec):
        lo = int(spec.get("min_candidates", 3))
        if lo < 3:
            raise SpecError(f"{task['id']}: the catalogue's n_candidates is 3-8 (min_candidates {lo})")

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid = task["id"]
        if rec["task_id"] != "ret.relevance_classify" or rec["parameters"].get("criteria", "none") != "none":
            return None
        labels = {c: v[0] for c, v in rec["target"]["per_item"].items()}
        empty = ctx.u(tid, "empty", rec["record_id"]) < spec.get("empty_share", 0.1)
        keep = [c for c in rec["input"]["candidates"] if not (empty and labels[c] in ON_TOPIC)]
        if not 3 <= len(keep) <= 8 or len(keep) < int(spec.get("min_candidates", 3)):
            return None
        selected = [c for c in keep if labels[c] in SELECTED]
        if not empty and not selected:
            return None
        ctx_src = next((s for s in rec["sources"] if s["role"] == "context"), None)
        if ctx_src is None:
            return None
        inp = {"query": rec["input"]["query"], "candidates": {c: rec["input"]["candidates"][c] for c in keep}}
        fields = {f"candidates.{c}" for c in keep}
        sources = [s for s in rec["sources"] if s["role"] != "candidate" or s["field"] in fields]
        doc = ctx.pool.get(ctx_src["doc_id"])
        params = ctx.parameters(task, spec, doc, n_candidates=len(keep), show_selection=False)
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=rec["derived"],
                             strata={**stratum, "from_record": rec["record_id"],
                                     "construction": "no_relevant" if empty else "all",
                                     "selected": selected, "labels": {c: labels[c] for c in keep}})


SUMMARY_PROMPT = """A user searched a collection of Czech documents for the query below. The
numbered Czech passages are the search results that answer it (OCR errors are possible).

Write a short Czech summary of what these passages say about the query: {length}. Use only
the passages: add no outside knowledge, and leave out what does not concern the query. Name
people, places, dates and numbers as the passages give them. Do not mention the passages or
their numbers, and do not start with a heading or a label.

QUERY: {query}

PASSAGES:
{passages}

Answer with the summary only."""
LENGTH_EN = {1: "one sentence", 2: "at most 2 sentences", 3: "at most 3 sentences", 4: "at most 4 sentences"}
SENTENCE_END = re.compile(r"(\S*?)[.!?…](?=\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ„\"]|\s*$)")
ORDINAL = re.compile(r"(\d{1,2}|[IVXLC]+)")       # "4. Května", "Karel IV. založil": not a sentence end
CAPS = re.compile(r"\b[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]{2,}")
NUMBER = re.compile(r"\d+")
PASSAGE_REF = re.compile(r"\b(pasáž\w*|úryv\w*|výsled\w* vyhledávání)\b", re.I)


def n_sentences(text: str) -> int:
    return sum(1 for m in SENTENCE_END.finditer(text.strip()) if not ORDINAL.fullmatch(m.group(1))) or 1


class RetrieveSummarizeTeacher(TeacherGenerator):
    """The summary of the selected passages (silver). No request when nothing is selected: the
    target is the fixed empty answer. Checks: one paragraph within max_sentences; no number or
    capitalized word that occurs only in a non-selected candidate (the catalogue's leakage
    test; the teacher never sees those candidates, so a hit is a copy from outside knowledge)."""
    name = "retrieve_summarize_teacher"
    version = "1"
    prompt_version = "retrieve-summarize-1"
    max_output_tokens = 500
    SUPPORTED = {"show_selection": (False,)}
    checks = ("at most max_sentences sentences, one paragraph, not the fixed empty answer",
              "no number and no capitalized word that occurs only in non-selected candidates (distractor leakage)",
              "no fixed empty answer request: nothing selected gives „Žádná z pasáží se dotazu netýká.“ without "
              "a teacher call")
    diagnostics = ("a capitalized word or number in none of the candidates (possibly outside knowledge or an "
                   "inflected form)", "a reference to the passages")
    limitations = ("the selection is the relevance teacher's (silver, one prompt; no second-prompt agreement)",
                   "no judge of faithfulness or coverage", "show_selection=true is not generated")

    def prompt_template(self):
        return SUMMARY_PROMPT + repr(LENGTH_EN)

    def requests(self, inst):
        if not inst["strata"]["selected"]:
            return {}                     # nothing selected: the fixed empty answer (combine)
        return {"main": self.request(inst)}

    def request(self, inst):
        sel = inst["strata"]["selected"]
        shown = "\n\n".join(f"[{i + 1}] {inst['input']['candidates'][c]}" for i, c in enumerate(sel))
        prompt = fill(SUMMARY_PROMPT, length=LENGTH_EN[int(inst["parameters"]["max_sentences"])],
                      query=inst["input"]["query"], passages=shown)
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def combine(self, inst, values):
        if not values:
            self.note("no teacher request: no candidate is graded relevantní, the target is the fixed answer")
            return {"text": EMPTY, "selected": []}
        return values["main"]

    def parse(self, inst, output):
        text, notes = plain_text(output)
        for n in notes:
            self.note(n)
        text = " ".join(text.split())
        problems = []
        mx = int(inst["parameters"]["max_sentences"])
        if not text or text == EMPTY:
            problems.append("write the summary of the passages (they answer the query)")
        elif n_sentences(text) > mx:
            problems.append(f"the summary has {n_sentences(text)} sentences; at most {mx} are allowed")
        sel = inst["strata"]["selected"]
        cands = inst["input"]["candidates"]
        chosen = " ".join(cands[c] for c in sel)
        others = " ".join(t for c, t in cands.items() if c not in sel)
        leaked = [w for w in sorted(set(CAPS.findall(text)) | set(NUMBER.findall(text)))
                  if w not in chosen and w in others and not text.startswith(w)]
        if leaked:
            problems.append(f"the summary uses {', '.join(leaked[:5])}, which only the other search results give: "
                            "summarize the given passages only")
        if problems:
            raise Reject("; ".join(problems))
        unseen = [w for w in set(CAPS.findall(text)) if w[:4] not in chosen and not text.startswith(w)]
        if unseen:
            self.note(f"diagnostic: capitalized words in no selected passage: {', '.join(sorted(unseen)[:5])}")
        if PASSAGE_REF.search(text):
            self.note("diagnostic: the summary may refer to the passages")
        return {"text": text, "selected": list(sel)}

    def validate(self, rec, target):
        sel = (rec.get("strata") or {}).get("selected") or []
        if target.get("selected") != sel:
            return ["the stored selection differs from the instance's"]
        if not sel and target["text"] != EMPTY:
            return ["nothing is selected, so the target is the fixed empty answer"]
        if sel and target["text"] == EMPTY:
            return ["candidates are selected, so the target is a summary"]
        return []


# ============================================================================ ret.crosslingual_relevance

class CrosslingualFromBundle(RetrievedPassages):
    """ret.crosslingual_relevance: one bundle question with an English variant as the query, its
    own passage (the positive by construction, not by label) and BM25 hard negatives retrieved
    with the Czech query (none containing the question's evidence quote), in a seeded order."""
    name = "crosslingual_from_bundle"
    version = "1"

    def check_spec(self, task, spec):
        langs = [v for v in _configured_values(spec, "query_language")]
        if any(v != "en" for v in langs):
            raise SpecError(f"{task['id']}: only query_language en is generated (bundles have an English variant)")

    def make_derived(self, ctx, task, spec, rec, stratum):
        t, tid = rec.get("target") or {}, task["id"]
        if not bundle_ok(rec) or not t.get("evidence") or context_source(ctx, rec) is None:
            return None
        ks = [k for k in range(len(t["items"])) if "english" in t["variants"][k]]
        if not ks:
            return None
        k = ks[int(ctx.u(tid, "query", rec["record_id"]) * len(ks))]
        doc, src = context_source(ctx, rec)
        params = ctx.parameters(task, spec, doc, query_language="en")
        n = int(params.get("n_candidates", 3))
        negs = self.negatives(ctx, tid, rec, t["items"][k], doc, n - 1, _quotes(rec, k))
        if negs is None:
            return None
        cands = [{"doc": doc, "span": (src["start"], src["end"]), "kind": "own"}] + negs
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        ctx.rng(tid, "order", rec["record_id"]).shuffle(order)
        inp = {"query": t["variants"][k]["english"],
               "candidates": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])] for i in order}}
        sources = [src] + [source_ref(cands[i]["doc"], cands[i]["span"], "candidate", f"candidates.{ids[i]}")
                           for i in order]
        params = ctx.parameters(task, spec, doc, query_language="en", n_candidates=len(cands))
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=[generated_input(rec, "query", query=k, variant="english")],
                             strata={**stratum, "from_record": rec["record_id"], "query": k,
                                     "query_cs": t["items"][k], "own": ids[0],
                                     "negative_kinds": {ids[i]: cands[i]["kind"] for i in range(1, len(cands))}})


def _configured_values(spec: dict, name: str) -> list:
    v = (spec.get("parameters") or {}).get(name)
    if v is None:
        return []
    if isinstance(v, dict) and "choice" in v:
        return list(v["choice"])
    return list(v) if isinstance(v, list) else [v]


class CrosslingualGrades(RelevanceGrades):
    """The relevance grades of ret.relevance_classify (one request per candidate), given for the
    Czech query the English one was written from: the same information need, so the teacher
    grades in one language and no translation of the query is involved in the labels. The own
    passage graded other than relevantní is a note."""
    name = "crosslingual_grades"
    route = "translated_query"
    version = "1"
    prompt_version = "grade-1"
    diagnostics = ("the query's own passage graded other than relevantní (a note)",)
    limitations = ("the labels are graded on the Czech query (the English query is the bundle teacher's "
                   "translation of it); no judge on the English query",
                   "English queries only; no German queries, no Czech queries over foreign passages")

    def requests(self, inst):
        q = inst["strata"]["query_cs"]
        return super().requests({**inst, "input": {**inst["input"], "query": q}})

    def combine(self, inst, values):
        per = {cid: [values[f"c:{cid}"]] for cid in inst["input"]["candidates"]}
        own = inst["strata"]["own"]
        if per[own] != ["relevantní"]:
            self.note(f"diagnostic: the passage the query was written from is graded {per[own][0]!r}")
        return {"per_item": per, "label_set": list(self._labels(inst))}


SAMPLERS = {s.name: s for s in (RetrieveSummarizeFromRelevance(), CrosslingualFromBundle())}
GENERATORS = {g.name: g for g in (RetrieveSummarizeTeacher, CrosslingualGrades)}
