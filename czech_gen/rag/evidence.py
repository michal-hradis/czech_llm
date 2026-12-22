"""Tasks over retrieved passages (#35): grounded answers, multi-passage questions and the
decision whether the evidence suffices.

All three start from query bundles (ret.query_generate, generator query_bundle), whose queries
come with verbatim evidence offsets in the passage they were written from.

* ret.grounded_answer: a bundle question with search results, which are the question's own
  passage plus BM25 hard negatives from other split components of the pool. For a share of the
  instances (`unanswerable_share`, default 0.15) the own passage is removed. The teacher answers
  only from the passages, with an exact quote per piece of evidence, or answers null.
  - **Mechanical checks:** quotes are located in the named passage; a span answer occurs in a
    quote; null answers have no evidence. When the own passage is present, the teacher must
    answer. When it is removed, answering or not is the teacher's call.
* sem.multi_passage_qa: a bundle's combined question (asking for every query's information) with
  the bundle passage cut at sentence boundaries between the queries' evidence, so each part
  holds one query's evidence, plus BM25 negatives.
  - **Complete:** the teacher's evidence must come from every part.
  - **One part removed** (`insufficient_share`, default 0.2), checked that its evidence is not in
    any other passage: the teacher must answer null.
* ret.evidence_sufficiency (new): the next step of a search assistant, as a projection of a
  grounded record with no new teacher call:
  - **answer** (odpovědět), when the teacher answered;
  - **search more** (hledat dál), when it found no answer. The follow-up query is the bundle's
    keyword form of the question;
  - **ask the user** (doptat se), for the bundle's underspecified form of an answered question,
    with the bundle's clarifying question.

The answers, the quotes and the follow-up and clarifying questions are teacher silver.
"""

from __future__ import annotations

from czech_bench.silver import terms
from czech_bench.text import words

from .. import units
from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, _prepare_index, fill
from .common import FromRecord, context_source, generated_input, n_words, one_line
from .queries import bundle_ok, refers_to_passage

# ============================================================================ passages


def _quotes(rec: dict, k: int) -> list[str]:
    """The texts of query k's evidence quotes in its bundle passage."""
    return [rec["input"]["text"][a:b] for a, b in rec["target"]["evidence"][k]]


class RetrievedPassages(Sampler):
    """Shared by the passage samplers: BM25 hard negatives for a query from other split
    components of the pool (random passages where BM25 finds too few)."""

    def __init__(self):
        self._index = {}

    def prepare(self, ctx, task, spec):
        self._key = _prepare_index(self._index, ctx, task, spec)

    def negatives(self, ctx, tid, rec, query: str, doc: dict, k: int, avoid: list[str]) -> list[dict] | None:
        if k <= 0:
            return []
        passages, index = self._index[self._key]
        ok = lambda i: passages[i]["doc"]["component"] != doc["component"]          # noqa: E731
        hard = [passages[i] for i in index.top(terms(query), k + 5, ok)]
        rest = [p for p in passages if p["doc"]["component"] != doc["component"]]
        ctx.rng(tid, "rand", rec["record_id"]).shuffle(rest)
        out, seen = [], set()
        for p in hard + rest:
            text = p["doc"]["text"][slice(*p["span"])]
            if p["doc"]["id"] in seen or any(q and q in text for q in avoid):
                continue                          # one passage per document; never a passage with the answer quote
            seen.add(p["doc"]["id"])
            out.append(p)
            if len(out) == k:
                return out
        return None

    def build(self, ctx, task, spec, rec, stratum, *, field, value, derived, parts, negs, extra, fixed):
        """The instance: `field` (the question) and `passages` {id: text} in a seeded order, the
        bundle passage as the question's generation context."""
        cs = context_source(ctx, rec)
        doc, ctx_src = cs
        cands = [{"doc": d, "span": sp} for d, sp in parts] + negs
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        ctx.rng(task["id"], "order", rec["record_id"]).shuffle(order)
        inp = {field: value, "passages": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])] for i in order}}
        sources = [ctx_src] + [source_ref(cands[i]["doc"], cands[i]["span"], "candidate", f"passages.{ids[i]}")
                               for i in order]
        params = ctx.parameters(task, spec, doc, n_passages=len(cands), **fixed)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], **extra(ids[:len(parts)])})


def _n_passages(ctx, task, spec, doc, lo: int) -> int:
    n = ctx.parameters(task, spec, doc).get("n_passages", 3)
    return max(int(n), lo)


class GroundedFromBundle(RetrievedPassages):
    """ret.grounded_answer: one question of a bundle (question-style queries only) with its own
    passage and BM25 negatives (construction `answerable`), or with BM25 negatives only
    (`removed_source`, share `unanswerable_share`), none of which contains its evidence quote."""
    name = "grounded_from_bundle"
    version = "1"

    def make_derived(self, ctx, task, spec, rec, stratum):
        t, tid = rec.get("target") or {}, task["id"]
        if not bundle_ok(rec) or not t.get("evidence") or context_source(ctx, rec) is None:
            return None
        qs = [k for k in range(len(t["items"])) if (t.get("styles") or ["question"] * len(t["items"]))[k] == "question"]
        if not qs:
            return None
        k = qs[int(ctx.u(tid, "query", rec["record_id"]) * len(qs))]
        query = t["items"][k]
        doc, src = context_source(ctx, rec)
        removed = ctx.u(tid, "construction", rec["record_id"]) < spec.get("unanswerable_share", 0.15)
        n = _n_passages(ctx, task, spec, doc, 1)
        own = [] if removed else [(doc, (src["start"], src["end"]))]
        negs = self.negatives(ctx, tid, rec, query, doc, n - len(own), _quotes(rec, k))
        if negs is None:
            return None
        cons = "removed_source" if removed else "answerable"
        return self.build(ctx, task, spec, rec, stratum, field="query", value=query,
                          derived=[generated_input(rec, "query", query=k, variant="query")], parts=own, negs=negs,
                          extra=lambda ids: {"query": k, "construction": cons, "source_ids": ids}, fixed={})


class MultiPassageFromBundle(RetrievedPassages):
    """sem.multi_passage_qa: a bundle's combined question with its passage cut into one part per
    query at sentence boundaries between the queries' evidence (construction `complete`), or
    with one part left out (`missing_part`, share `insufficient_share`), plus BM25 negatives that
    contain none of the queries' evidence quotes."""
    name = "multi_passage_from_bundle"
    version = "1"

    def make_derived(self, ctx, task, spec, rec, stratum):
        t, tid = rec.get("target") or {}, task["id"]
        if not bundle_ok(rec) or not t.get("evidence") or not t.get("combined") or len(t["items"]) < 2:
            return None
        if context_source(ctx, rec) is None or "keywords" in (t.get("styles") or []):
            return None
        doc, src = context_source(ctx, rec)
        text = rec["input"]["text"]
        parts = split_by_evidence(text, t["evidence"], spec.get("min_part_words", 12))
        if parts is None:
            return None
        missing = ctx.u(tid, "construction", rec["record_id"]) < spec.get("insufficient_share", 0.2)
        kept = list(range(len(parts)))
        if missing:
            kept.pop(int(ctx.u(tid, "drop", rec["record_id"]) * len(parts)))
        n = _n_passages(ctx, task, spec, doc, len(kept) + 1)
        quotes = [q for k in range(len(t["items"])) for q in _quotes(rec, k)]
        negs = self.negatives(ctx, tid, rec, t["combined"], doc, n - len(kept), quotes)
        if negs is None:
            return None
        spans = [(doc, (src["start"] + parts[i][0], src["start"] + parts[i][1])) for i in kept]
        cons = "missing_part" if missing else "complete"
        return self.build(ctx, task, spec, rec, stratum, field="question", value=t["combined"],
                          derived=[generated_input(rec, "question", variant="combined")], parts=spans, negs=negs,
                          extra=lambda ids: {"construction": cons, "part_ids": ids, "n_parts": len(parts)},
                          fixed={"reasoning": "aggregation"})


def split_by_evidence(text: str, evidence: list[list[list[int]]], min_words: int) -> list[tuple[int, int]] | None:
    """Parts of `text`, one per query, cut at the sentence boundary nearest the middle between
    consecutive queries' evidence (in text order); None when the evidence of two queries
    overlaps or no sentence boundary lies between them, or a part has fewer than `min_words`."""
    iv = sorted((min(a for a, _ in ev), max(b for _, b in ev)) for ev in evidence)
    starts = [a for a, _ in units.sentence_spans(text)]
    cuts = []
    for (_, end), (start, _) in zip(iv, iv[1:]):
        ok = [c for c in starts if end <= c <= start]
        if not ok:
            return None
        mid = (end + start) / 2
        cuts.append(min(ok, key=lambda c: abs(c - mid)))
    bounds = [0] + cuts + [len(text)]
    parts = []
    for a, b in zip(bounds, bounds[1:]):
        seg = text[a:b]
        a2 = a + len(seg) - len(seg.lstrip())
        b2 = b - (len(seg) - len(seg.rstrip()))
        if len(words(text[a2:b2])) < min_words:
            return None
        parts.append((a2, b2))
    return parts


# ============================================================================ the grounded answer teacher

GROUNDED_PROMPT = """Answer the user's question using only the numbered Czech passages below (search
results; OCR errors are possible). Do not use outside knowledge, even where a passage seems wrong.

{answer_rule}
- "evidence": for every piece of information in the answer, the number of the passage that states it
  and the shortest exact quote that supports it (copied character for character from that passage:
  a clause or at most one sentence).{multi_rule}
- If the passages do not answer the question, or give only part of what is asked, the answer is
  null and the evidence is an empty list: {"answer": null, "evidence": []}.

QUESTION: {question}

PASSAGES:
{passages}

JSON: {"answer": "...", "evidence": [{"passage": 1, "quote": "..."}]}"""
MULTI_ANSWER = ('- "answer": a short answer in Czech giving every piece of information asked for (a phrase or one '
                'sentence, at most 25 words); it may inflect or combine the words of the passages.')
ANSWER_RULE = {
    "span": '- "answer": the answer copied exactly from one of your quotes (a name, number, date, word or short '
            'phrase; not a whole sentence).',
    "short_free": '- "answer": a short answer in Czech (a phrase or one short sentence, at most 15 words); it may '
                  'inflect or combine the words of the passages.',
}
MULTI_RULE = (" The question asks for several pieces of information, which may be in different passages: quote "
              "the evidence for each of them.")
MAX_ANSWER_WORDS = {"span": 12, "short_free": 15, "multi": 25}
FEEDBACK_ANSWERABLE = "The passages do contain the answer to the question: read them again and quote it."
FEEDBACK_MISSING = ("Not everything the question asks for is in the passages: when the passages give only part of "
                    "what is asked, the answer is null.")


class GroundedAnswerTeacher(TeacherGenerator):
    """ret.grounded_answer and sem.multi_passage_qa: the teacher's answer with located quotes, or
    null. The construction of the instance (strata.construction) is checked where it decides the
    answer: answerable and complete instances must be answered, and complete ones with evidence
    from every part; missing_part instances must not be."""
    name = "grounded_answer_teacher"
    version = "1"
    prompt_version = "grounded-1"
    max_output_tokens = 700
    SUPPORTED = {"reasoning": ("aggregation",)}
    checks = ("every quote is located in the passage it names (exact or up to whitespace) and is at most one "
              "sentence of at most 60 words; the stored evidence is the passage's own text",
              "answer_type=span: the answer occurs in a quote (stored as the passage text); short_free: at most 15 words",
              "a null answer has no evidence; an answer has evidence",
              "construction answerable / complete: an answer is required (complete: with evidence from every part)",
              "construction missing_part: the answer must be null")
    diagnostics = ("removed_source answered from a negative passage (a note; the teacher's call)",
                   "answerable: the evidence does not cite the question's own passage")
    limitations = ("no judge: whether the answer follows from the quotes is the teacher's",
                   "multi-passage questions are aggregation only (a bundle's combined question); bridge, comparison "
                   "and temporal reasoning are not generated",
                   "negatives are BM25 and random passages; no dense retriever")

    def prompt_template(self):
        return GROUNDED_PROMPT + repr(ANSWER_RULE) + MULTI_RULE

    def _question(self, inst):
        return inst["input"].get("question") or inst["input"]["query"]

    def _answer_type(self, inst) -> str:
        """span | short_free (ret.grounded_answer's parameter) | multi (sem.multi_passage_qa)."""
        if inst["task_id"] == "sem.multi_passage_qa":
            return "multi"
        return inst["parameters"].get("answer_type", "span")

    def request(self, inst):
        ids = list(inst["input"]["passages"])
        shown = "\n\n".join(f"[{i + 1}] {inst['input']['passages'][c]}" for i, c in enumerate(ids))
        at = self._answer_type(inst)
        prompt = fill(GROUNDED_PROMPT, answer_rule=MULTI_ANSWER if at == "multi" else ANSWER_RULE[at],
                      multi_rule=MULTI_RULE if at == "multi" else "",
                      question=self._question(inst), passages=shown)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        ids = list(inst["input"]["passages"])
        cons = (inst.get("strata") or {}).get("construction")
        ans, ev = d.get("answer"), d.get("evidence")
        if isinstance(ans, str) and not ans.strip():
            ans = None
        if ev is None:
            ev = []
        if not isinstance(ev, list):
            raise Reject('"evidence" must be a list of {"passage": number, "quote": "..."}')
        if ans is None:
            if ev:
                raise Reject('a null answer has no evidence: {"answer": null, "evidence": []}')
            if cons in ("answerable", "complete"):
                raise Reject(FEEDBACK_ANSWERABLE)
            return {"answer": None, "answer_is_span": False, "answerable": False, "evidence": []}
        if cons == "missing_part":
            raise Reject(FEEDBACK_MISSING)
        ans = one_line(ans, "answer")
        problems, evidence = [], []
        for e in ev:
            if not isinstance(e, dict) or not isinstance(e.get("quote"), str) or not e["quote"].strip():
                problems.append('every evidence item needs "passage" and a non-empty "quote"')
                continue
            try:
                k = int(e.get("passage")) - 1
                assert 0 <= k < len(ids)
            except (TypeError, ValueError, AssertionError):
                problems.append(f"passage {e.get('passage')!r} is not one of 1-{len(ids)}")
                continue
            text = inst["input"]["passages"][ids[k]]
            q = e["quote"].strip().strip('„“"').strip()
            hits = find(text, q)
            if not hits:
                problems.append(f"the quote {q[:60]!r} is not in passage {k + 1}: copy it exactly")
                continue
            a, b = hits[0]
            if n_words(q) > 60:
                problems.append(f"the quote {q[:40]!r} is too long: quote one clause or sentence")
                continue
            item = {"source_id": ids[k], "text": text[a:b]}
            if item not in evidence:
                evidence.append(item)
        if not evidence and not problems:
            problems.append("an answer needs evidence quotes")
        at = self._answer_type(inst)
        if n_words(ans) > MAX_ANSWER_WORDS[at]:
            problems.append(f"the answer is too long (at most {MAX_ANSWER_WORDS[at]} words)")
        is_span = False
        for e in evidence:
            hits = find(e["text"], ans)
            if hits:
                ans, is_span = e["text"][hits[0][0]:hits[0][1]], True
                break
        if at == "span" and evidence and not is_span:
            problems.append("the answer must be copied exactly from one of the quotes")
        if refers_to_passage(ans):
            problems.append("the answer refers to the passages; give the information itself")
        if cons == "complete":
            cited = {e["source_id"] for e in evidence}
            if not set(inst["strata"]["part_ids"]) <= cited:
                problems.append("the question asks for several pieces of information that are in different passages: "
                                "quote the evidence for each of them")
        if problems:
            raise Reject("; ".join(problems))
        if cons == "removed_source":
            self.note("diagnostic: answered without the question's own passage")
        if cons == "answerable" and not set(inst["strata"]["source_ids"]) & {e["source_id"] for e in evidence}:
            self.note("diagnostic: the evidence does not cite the question's own passage")
        return {"answer": ans, "answer_is_span": is_span, "answerable": True, "evidence": evidence}


# ============================================================================ ret.evidence_sufficiency

DECISIONS = {"answer": "odpovědět", "search": "hledat dál", "clarify": "doptat se"}
SUFFICIENCY_FIELDS = {"rozhodnuti": {"type": "str", "required": True, "enum": list(DECISIONS.values())},
                      "dotaz": {"type": "str"}, "otazka": {"type": "str"}}


class SufficiencyFromGrounded(Sampler):
    """ret.evidence_sufficiency from an accepted ret.grounded_answer record: the same passages
    with the same question (case `answer` when the teacher answered, `search` when it did not)
    or, for a share of the answered ones (`clarify_share`, default 0.25, own passage present),
    the bundle's underspecified form of the question (case `clarify`)."""
    name = "sufficiency_from_grounded"
    version = "1"
    needs_records = True
    records: dict = {}

    def make_derived(self, ctx, task, spec, rec, stratum):
        st, tid = rec.get("strata") or {}, task["id"]
        bundle = self.records.get(st.get("from_record"))
        if bundle is None or rec["task_id"] != "ret.grounded_answer" or not bundle_ok(bundle):
            return None
        k = st["query"]
        if rec["target"]["answerable"]:
            clarify = st["construction"] == "answerable" and \
                ctx.u(tid, "clarify", rec["record_id"]) < spec.get("clarify_share", 0.25)
            case = "clarify" if clarify else "answer"
        else:
            case = "search"
        inp, derived = sufficiency_input(rec, bundle, case)
        cs = context_source(ctx, bundle)
        if cs is None:
            return None
        doc = cs[0]
        params = ctx.parameters(task, spec, doc, n_passages=len(rec["input"]["passages"]))
        return make_instance(task_id=tid, parameters=params, input=inp, sources=rec["sources"], sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "bundle": bundle["record_id"],
                                     "query": k, "case": case})


def sufficiency_input(rec: dict, bundle: dict, case: str) -> tuple[dict, list[dict]]:
    k = rec["strata"]["query"]
    if case == "clarify":
        q = bundle["target"]["variants"][k]["underspecified"]
        derived = [generated_input(bundle, "query", query=k, variant="underspecified")]
    else:
        q = rec["input"]["query"]
        derived = [generated_input(bundle, "query", query=k, variant="query")]
    return {"query": q, "passages": rec["input"]["passages"]}, derived


def follow_up_query(question: str, keywords: str) -> str | None:
    """The follow-up query of `search`: the words of the bundle's keyword form of the question
    whose stem is in the question (the keyword form was written from the passage and may name
    the answer, which the assistant does not know); None if fewer than two remain."""
    qwords = {w.casefold() for w in words(question)}

    def known(w: str) -> bool:
        w = w.strip(",.;:")
        if len(w) <= 3 or not w.isalpha():
            return w.casefold() in qwords
        k = max(3, min(5, len(w) - 3))
        return any(x.casefold().startswith(w[:k].casefold()) for x in qwords)
    kept = [w for w in keywords.split() if known(w)]
    return " ".join(kept) if len(kept) >= 2 else None


class SufficiencyGen(FromRecord):
    """The decision of the record's case; the follow-up query of `search` is the bundle's keyword
    form of the question without words that are not in the question, the question of `clarify`
    the bundle's clarifying question."""
    name = "sufficiency_from_grounded"
    version = "2"

    def _bundle(self, inst):
        b = self.records.get(inst["strata"].get("bundle"))
        if b is None or b["validation"]["status"] != "accepted":
            raise Skip("the bundle record is not accepted")
        return b

    def expected_input(self, inst, up):
        return sufficiency_input(up, self._bundle(inst), inst["strata"]["case"])[0]

    def target(self, inst):
        up = self.upstream(inst)
        case = inst["strata"]["case"]
        if (case == "search") == bool(up["target"]["answerable"]):
            raise Reject("the case does not match the grounded record")
        v = self._bundle(inst)["target"]["variants"][inst["strata"]["query"]]
        follow = follow_up_query(up["input"]["query"], v["keywords"]) if case == "search" else None
        if case == "search" and follow is None:
            raise Reject("the keyword form shares fewer than two words with the question")
        rec = {"rozhodnuti": DECISIONS[case], "dotaz": follow,
               "otazka": v["clarification"] if case == "clarify" else None}
        return {"fields": SUFFICIENCY_FIELDS, "records": [rec], "value_spans": None}


SAMPLERS = {s.name: s for s in (GroundedFromBundle(), MultiPassageFromBundle(), SufficiencyFromGrounded())}
GENERATORS = {g.name: g for g in (GroundedAnswerTeacher, SufficiencyGen)}
