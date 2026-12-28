"""Criterion-specific relevance (#35, #136 section 3a): ret.relevance_classify with
`criteria: user_defined` and ret.rerank by a stated criterion.

The instance shares the query, candidate and grade annotations of an accepted general
ret.relevance_classify record (a bundle question q, its own passage and BM25 hard negatives,
graded by the teacher one candidate at a time):

* the student's query is a broader request of the same bundle for that question (its `broad`
  variant, e.g. "Jaká byla role Jiřího Strejce při překladu Bible kralické?", or its `context`
  turn "Zajímám se o postavu Jiřího Strejce.");
* the criterion is the information need of q, turned into a relative clause deterministically
  ("které uvádějí, kdy se Jiří Strejc stal členem týmu překladatelů"): only questions with a
  leading question word (or a preposition and a question word) are used, yes/no questions get
  "zda". The criterion is stated in the instruction (presentation: input placeholder).
* the candidates are those of the general record, in its order.

So the criterion changes the target: a passage on the subject of the broad request that does not
give the requested information is relevant to the request but not under the criterion.

`criterion_grades` grades every candidate again, one request each, against the broad query and the
criterion, on the binary scale. The general grades of q are a second, independent annotation of
the same information need: a candidate graded relevantní for q must be relevant under the
criterion and one graded nerelevantní must not be (částečně relevantní may go either way).
Disagreements are skipped, never retried towards the expected label.

ret.rerank by a criterion (`rerank_from_relevance` with `criteria: user_defined` in the spec):
the same projection as for general grades (relevant first), from the accepted criterion records.
"""

from __future__ import annotations

import re

from ..interfaces import Reject, Sampler, Skip
from ..schema import make_instance
from ..teacher_tasks import BINARY, JSON_FORMAT, SYSTEM_JSON, RelevanceGrades, fill
from .common import generated_input
from .queries import bundle_ok

QUESTION_WORDS = frozenset("""kdo koho komu kom kým co čeho čemu čem čím kdy kde kam odkud kudy jak jaký jaká jaké
jakého jakému jakém jakým jakou jakých jakými jací proč kolik kolika který která které kterého kterému kterém
kterým kterou kterých kterými kteří čí čího čím čími nakolik odkdy dokdy""".split())
PREPOSITIONS = frozenset("""v ve na do od z ze za pro při po o u k ke s se mezi před nad pod přes kvůli podle
během""".split())
# a yes/no question starts with a finite verb; only these frequent ones are recognized (others skip)
YES_NO_START = re.compile(r"^(?:je|jsou|byl|byla|bylo|byli|byly|má|mají|měl|měla|mělo|měli|existuje|existoval\w*|"
                          r"lze|může|mohl\w*|patří|patřil\w*|leží|ležel\w*|vznikl\w*|získal\w*|hrál\w*|"
                          r"působil\w*|zemřel\w*|narodil\w*|bude|budou)\b", re.I)
MAX_CRITERION_WORDS = 25
# a demonstrative or "uvedený" points at a context the request does not have (wave-2 trial)
REFERENCE = re.compile(r"\b(?:tento|tato|toto|tyto|tohoto|této|tomto|tomuto|touto|těchto|těmto|tímto|tento|"
                       r"(?:uveden|zmíněn|daný|daná|dané|daného)\w*)\b", re.I)


def criterion_clause(question: str) -> str | None:
    """The information need of a question as a relative clause after "pasáže": "Kdo navrhl
    budovu?" -> "které uvádějí, kdo navrhl budovu"; "Byl X členem Y?" -> "které uvádějí, zda byl
    X členem Y". None for anything else (keyword queries, several sentences, an unrecognized
    start), so no criterion is guessed."""
    q = " ".join(question.split())
    if not q.endswith("?") or q.count("?") != 1 or len(q.split()) > MAX_CRITERION_WORDS:
        return None
    body = q[:-1].rstrip(" ,")
    ws = body.split()
    if len(ws) < 3:
        return None
    first = ws[0].casefold()
    if first in QUESTION_WORDS or (first in PREPOSITIONS and ws[1].casefold().strip(",") in QUESTION_WORDS):
        return "které uvádějí, " + ws[0].lower() + body[len(ws[0]):]
    if YES_NO_START.match(body):
        return "které uvádějí, zda " + ws[0].lower() + body[len(ws[0]):]
    return None


class CriterionFromRelevance(Sampler):
    """ret.relevance_classify (criteria user_defined) from an accepted general graded
    ret.relevance_classify record and the bundle its query comes from (see the module doc).
    `query_variants` weights the broad request (default broad 3, context 1); `plain_keep` (default
    1.0) is the share of general records without a candidate graded částečně relevantní that are
    used (those are the cases where the criterion and the broad request differ most visibly)."""
    name = "criterion_from_relevance"
    version = "2"
    needs_records = True

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid = task["id"]
        p = rec["parameters"]
        if rec["task_id"] != "ret.relevance_classify" or p.get("criteria", "none") != "none" \
                or p.get("label_set") == "binary":
            return None
        grades = {c: v[0] for c, v in rec["target"]["per_item"].items()}
        if "částečně relevantní" not in grades.values() and \
                ctx.u(tid, "plain", rec["record_id"]) >= float(spec.get("plain_keep", 1.0)):
            return None
        up = next((d for d in rec.get("derived") or [] if d.get("field") == "query"), None)
        bundle = self.records.get(up["record_id"]) if up else None
        if bundle is None or not bundle_ok(bundle):
            return None
        query = rec["input"]["query"]
        items = bundle["target"]["items"]
        if query not in items:
            return None
        k = items.index(query)
        crit = criterion_clause(query)
        if crit is None:
            return None
        weights = spec.get("query_variants") or {"broad": 3, "context": 1}
        have = [(v, w) for v, w in weights.items() if (bundle["target"]["variants"][k].get(v) or "").strip()]
        if not have:
            return None
        x, acc, variant = ctx.u(tid, "variant", rec["record_id"]) * sum(w for _, w in have), 0.0, have[-1][0]
        for v, w in have:
            acc += w
            if x < acc:
                variant = v
                break
        broad = " ".join(bundle["target"]["variants"][k][variant].split())
        if broad.casefold() == query.casefold() or REFERENCE.search(broad) or REFERENCE.search(crit):
            return None                            # "Jaký je vztah této rostliny k hmyzu?": unresolved
        ctx_src = next((s for s in rec["sources"] if s["role"] == "context"), None)
        if ctx_src is None:
            return None
        doc = ctx.pool.get(ctx_src["doc_id"])
        inp = {"query": broad, "criteria": crit, "candidates": dict(rec["input"]["candidates"])}
        params = ctx.parameters(task, spec, doc, n_candidates=len(inp["candidates"]), label_set="binary",
                                criteria="user_defined")
        params.pop("query_style", None)            # a request, neither keywords nor a question by rule
        derived = [generated_input(bundle, "query", query=k, variant=variant),
                   generated_input(bundle, "criteria", query=k, transform="criterion_clause")]
        return make_instance(task_id=tid, parameters=params, input=inp, sources=rec["sources"],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "criterion_kind": "query_need",
                                     "query_variant": variant, "need_query": query, "general_grades": grades})


CRITERION_PROMPT = """A user searches a collection of Czech documents. The user's request is given below, together
with a criterion: the user wants only passages that meet it. Decide whether the Czech passage is
relevant to the request UNDER THIS CRITERION.

- "relevantní": the passage is about the subject of the request AND meets the criterion: it
  states the information the criterion asks for (the answer itself, not just the topic).
- "nerelevantní": anything else. A passage about the subject of the request that does not state
  the information of the criterion is "nerelevantní", and so is a passage about another subject,
  even if it shares words with the request.

Judge only from the passage (OCR errors do not matter); do not use outside knowledge.

REQUEST: {query}

CRITERION (Czech): pasáže, {criteria}

PASSAGE:
<<<
{text}
>>>

JSON: {"label": "relevantní|nerelevantní", "reason": "one short sentence"}"""


class CriterionGrades(RelevanceGrades):
    """One request per candidate against the broad request and the criterion (binary). The
    general grades of the criterion's question must agree (relevantní -> relevantní, nerelevantní
    -> nerelevantní); a disagreement is a skip. At least one candidate must be relevant: the
    question's own passage answers it by construction, so none relevant means the two annotations
    disagree about it."""
    name = "criterion_grades"
    version = "1"
    prompt_version = "criterion-grade-1"
    SUPPORTED = {"criteria": ("user_defined",), "label_set": ("binary",)}
    checks = ("one independent request per candidate, binary label",
              "agreement with the general grades of the criterion's question (shared annotation): relevantní "
              "there must be relevantní here, nerelevantní there must be nerelevantní here; otherwise skipped",
              "at least one candidate relevant (the question's own passage answers it)")
    diagnostics = ("candidates graded částečně relevantní for the question: their criterion label (notes)",)
    limitations = ("the criterion is always the information need of one bundle question (criterion_kind "
                   "query_need); content-type criteria (a date, a number) and free aspects are not generated",
                   "no judge beyond the agreement with the general grades")

    def prompt_template(self):
        return CRITERION_PROMPT

    def _labels(self, inst):
        return BINARY

    def requests(self, inst):
        out = {}
        for cid, text in inst["input"]["candidates"].items():
            prompt = fill(CRITERION_PROMPT, query=inst["input"]["query"], criteria=inst["input"]["criteria"],
                          text=text)
            out[f"c:{cid}"] = {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                            {"role": "user", "content": prompt}],
                               "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                               "temperature": self.temperature}
        return out

    def combine(self, inst, values):
        per = {cid: [values[f"c:{cid}"]] for cid in inst["input"]["candidates"]}
        general = inst["strata"]["general_grades"]
        bad = [cid for cid, v in per.items()
               if (general.get(cid) == "relevantní" and v[0] != "relevantní")
               or (general.get(cid) == "nerelevantní" and v[0] != "nerelevantní")]
        if bad:
            raise Skip(f"the criterion grade of {len(bad)} candidate(s) disagrees with the question's grade "
                       f"({', '.join(f'{general[c]} -> {per[c][0]}' for c in bad[:3])})")
        partial = [f"{per[c][0]}" for c, g in general.items() if g == "částečně relevantní"]
        if partial:
            self.note(f"partially relevant to the question, under the criterion: {', '.join(partial)}")
        if not any(v == ["relevantní"] for v in per.values()):
            raise Skip("no candidate is relevant under the criterion")
        return {"per_item": per, "label_set": list(BINARY)}

    def validate(self, rec, target):
        p = []
        general = (rec.get("strata") or {}).get("general_grades") or {}
        for cid, v in (target.get("per_item") or {}).items():
            if v[0] not in BINARY:
                p.append(f"label {v[0]!r} not on the binary scale")
            elif (general.get(cid) == "relevantní") != (v[0] == "relevantní") and general.get(cid) != "částečně relevantní":
                p.append(f"candidate {cid}: {v[0]} disagrees with the question's grade {general.get(cid)}")
        if not (rec.get("input") or {}).get("criteria"):
            p.append("criteria=user_defined without a criterion")
        return p


SAMPLERS = {s.name: s for s in (CriterionFromRelevance(),)}
GENERATORS = {g.name: g for g in (CriterionGrades,)}

__all__ = ["criterion_clause", "CriterionFromRelevance", "CriterionGrades", "Reject"]
