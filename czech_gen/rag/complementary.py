"""Complementary evidence selection (#35): ret.evidence_select, the role of every retrieved passage
for a stated answer: `nezbytná` (the only passage that gives a fact the answer needs),
`zastupitelná` (gives a needed fact that another passage gives too: either one suffices) or
`nepodstatná` (gives nothing the answer needs). The passages labelled nezbytná plus one of every
group of zastupitelná ones are a smallest set supporting the answer.

Built from accepted linked-pair records of sem.multi_passage_qa (bridge, comparison, temporal;
multihop.py), whose support is known: both pair passages are needed (the single-passage ablation
failed without either of them, with the distractors shown) and the distractors do not replace
either pair passage.

* `evidence_select_from_multihop` (sampler): the question, the pair record's answer and the
  passages of a complete accepted record. In `redundant_share` (default 0.6) of the instances one
  more passage is added that states the same fact as one pair passage: a sentence window of
  another document of the pool that names the entity of that pair passage (the bridge entity, or
  the compared entity) and contains the fact's key values (the numbers of that passage's evidence
  quotes, or for a bridge answer without a number its capitalized words). Found by scanning the
  pool once for the needed names (no retriever score is a label).
* `evidence_select_teacher` (generator): no request for an instance without an added passage
  (the labels are the multi-hop record's verified support: a projection). With an added passage
  D for pair passage i, two grounded answers (the multi-hop grounded prompt, grounded-1):
  `swap`, all passages without pair passage i, must agree with the pair record's answer and cite
  D (D replaces i); `without_other`, all passages without the other pair passage j, must not agree
  (j stays necessary, D does not also replace it). Otherwise the instance is skipped. Labels: i
  and D zastupitelná, j nezbytná, the rest nepodstatná.

Conflicting evidence (a passage giving another value for a needed fact) is not generated: real
conflicts were not found reliably, and synthetic ones are not added.
"""

from __future__ import annotations

import re

from czech_bench.text import split_sentences, words

from ..interfaces import Reject, Sampler, Skip
from ..schema import item_id, make_instance, source_ref
from .common import generated_input
from .evidence import GroundedAnswerTeacher
from .multihop import CAP_WORD, agreement, head_word, inflects, name_words, pair_ok, stem

LABELS = ["nezbytná", "zastupitelná", "nepodstatná"]
NUM = re.compile(r"(?<![\d.,])\d{1,4}(?![\d,]|\.\d)")


def key_values(pair: dict, k: int) -> list[str]:
    """The values a passage replacing pair passage k must contain: the numbers of its evidence
    quotes; for a bridge answer without numbers (passage 2), the answer's capitalized words that
    are not in the question. Empty when nothing checkable is found."""
    t = pair["target"]
    quotes = [e["text"] for e in t["evidence"] if e["passage"] == k + 1]
    nums = sorted({n for q in quotes for n in NUM.findall(q)})
    if t["reasoning"] == "bridge":
        if k != 1:
            return []
        ans_nums = [n for n in NUM.findall(t["answer"]) if n in nums]
        if ans_nums:
            return ans_nums
        q = t["items"][0]
        caps = [m.group(0) for m in CAP_WORD.finditer(t["answer"]) if not q.count(m.group(0)[:4])]
        return caps if caps and all(any(c[:4] in x for x in quotes) for c in caps) else []
    return nums


def entity_for(pair: dict, k: int) -> str | None:
    st, t = pair["strata"], pair["target"]
    if t["reasoning"] == "bridge":
        return st.get("bridge_entity") if k == 1 else None
    ents = st.get("entities") or []
    return ents[k] if len(ents) == 2 else None


def _has_value(text: str, v: str) -> bool:
    if v.isdigit():
        return v in NUM.findall(text)
    return any(inflects(m.group(0), v) or m.group(0) == v for m in CAP_WORD.finditer(text))


def _names_entity(text: str, entity: str) -> bool:
    """Every main word of the entity's name (4+ letters, capitalized) in some inflected form."""
    toks = [m.group(0) for m in CAP_WORD.finditer(text)]
    return all(any(inflects(t, w) for t in toks) for w in name_words(entity))


class EvidenceSelectFromMultiHop(Sampler):
    """ret.evidence_select from an accepted complete sem.multi_passage_qa record (bridge,
    comparison, temporal) and its pair record; see the module doc."""
    name = "evidence_select_from_multihop"
    version = "1"
    needs_records = True

    def __init__(self):
        self._names = None

    def _name_index(self, ctx, spec) -> dict:
        """{head-word stem: [document ids]} for the head words of every pair entity in the
        records, from one scan of the eligible pool documents (`select`)."""
        if self._names is not None and self._names[0] == id(ctx.pool):
            return self._names[1]
        stems = set()
        for r in self.records.values():
            if r["task_id"] == "ret.query_generate" and pair_ok(r):
                st = r["strata"]
                for e in [st.get("bridge_entity")] + list(st.get("entities") or []):
                    if e:
                        stems.add(stem(head_word(e)))
        idx: dict[str, list[str]] = {s: [] for s in stems}
        lens = sorted({len(s) for s in stems})
        for d in ctx.pool.eligible(spec.get("select") or {}):
            seen = set()
            for m in CAP_WORD.finditer(d["text"]):
                w = m.group(0).casefold()
                for n in lens:
                    s = w[:n]
                    if s in idx and s not in seen:
                        seen.add(s)
                        idx[s].append(d["id"])
        self._names = (id(ctx.pool), idx)
        return idx

    def find_duplicate(self, ctx, spec, entity: str, values: list[str], exclude: set, rng) -> tuple | None:
        """(document, span) of a sentence window of another document naming the entity and
        containing every key value, within `pair_words` (default 30-120) words; None if none."""
        lo, hi = spec.get("pair_words", [30, 120])
        ids = list(self._name_index(ctx, spec).get(stem(head_word(entity)), []))
        rng.shuffle(ids)
        for did in ids[:400]:
            d = ctx.pool.get(did)
            if d["id"] in exclude or d["component"] in exclude or (d.get("title") or "") == entity:
                continue
            text = d["text"]
            sents = list(_sentence_spans(text))
            for i, (a, b) in enumerate(sents):
                s = text[a:b]
                if not (_names_entity(s, entity) or _names_entity(text[sents[max(0, i - 1)][0]:b], entity)):
                    continue
                if not all(_has_value(s, v) for v in values):
                    continue
                j, k = i, i
                while len(words(text[sents[j][0]:sents[k][1]])) < lo and (j > 0 or k < len(sents) - 1):
                    if k < len(sents) - 1:
                        k += 1
                    if len(words(text[sents[j][0]:sents[k][1]])) < lo and j > 0:
                        j -= 1
                span = (sents[j][0], sents[k][1])
                if lo <= len(words(text[span[0]:span[1]])) <= hi and _names_entity(text[span[0]:span[1]], entity):
                    return d, span
        return None

    def make_derived(self, ctx, task, spec, rec, stratum):
        tid = task["id"]
        st = rec.get("strata") or {}
        if rec["task_id"] != "sem.multi_passage_qa" or st.get("construction") != "complete" or \
                rec["parameters"].get("reasoning") not in ("bridge", "comparison", "temporal"):
            return None
        pair = self.records.get(st.get("from_record"))
        if pair is None or not pair_ok(pair):
            return None
        parts = list(st["part_ids"])
        passages = dict(rec["input"]["passages"])
        sources = [s for s in rec["sources"]]
        redundant = ctx.u(tid, "redundant", rec["record_id"]) < spec.get("redundant_share", 0.6)
        dup = None
        if redundant:
            r = pair["target"]["reasoning"]
            k = 1 if r == "bridge" else int(ctx.u(tid, "which", rec["record_id"]) * 2)
            entity, values = entity_for(pair, k), key_values(pair, k)
            if not entity or not values:
                return None
            exclude = {s["doc_id"] for s in rec["sources"]} | {s["component"] for s in rec["sources"]}
            found = self.find_duplicate(ctx, spec, entity, values, exclude, ctx.rng(tid, "dup", rec["record_id"]))
            if found is None:
                return None
            d, span = found
            did = item_id(d["id"], *span)
            order = list(passages)
            pos = int(ctx.u(tid, "pos", rec["record_id"]) * (len(order) + 1))
            order.insert(pos, did)
            text = d["text"][span[0]:span[1]]
            passages = {i: (text if i == did else passages[i]) for i in order}
            ref = source_ref(d, span, "candidate", f"passages.{did}")
            cands = {s["field"]: s for s in sources if s["role"] == "candidate"}
            cands[ref["field"]] = ref
            sources = [s for s in sources if s["role"] != "candidate"] + [cands[f"passages.{i}"] for i in order]
            dup = {"id": did, "replaces": parts[k], "entity": entity, "values": values}
        if len(passages) > 6:
            return None
        ctx_src = next(s for s in rec["sources"] if s["role"] == "context")
        doc = ctx.pool.get(ctx_src["doc_id"])
        inp = {"question": rec["input"]["question"], "answer": pair["target"]["answer"], "passages": passages}
        params = ctx.parameters(task, spec, doc, n_passages=len(passages))
        derived = [d for d in rec.get("derived") or [] if d.get("field") == "question"]
        derived.append(generated_input(pair, "answer", context_field="question@context", variant="multi_hop_answer"))
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "pair_record": pair["record_id"],
                                     "reasoning": pair["target"]["reasoning"], "part_ids": parts,
                                     "construction": "redundant" if dup else "complementary", "duplicate": dup})


def _sentence_spans(text: str):
    pos = 0
    for s in split_sentences(text):
        a = text.find(s, pos)
        if a < 0:
            continue
        pos = a + len(s)
        yield a, pos


class EvidenceSelectTeacher(GroundedAnswerTeacher):
    """The roles from the verified support of the multi-hop record; with an added passage, the
    two grounded answers that show it replaces one pair passage and not the other (module doc)."""
    name = "evidence_select_teacher"
    version = "1"
    prompt_version = "grounded-1"
    SUPPORTED = {}
    checks = ("complementary (no added passage): no request; the pair passages are nezbytná (the multi-hop "
              "record's single-passage ablation), the others nepodstatná",
              "redundant: `swap` (without the replaced pair passage) answers, cites the added passage and agrees "
              "with the pair record's answer (multihop.agreement); `without_other` (without the other pair passage) "
              "does not agree; otherwise skipped",
              "every passage labelled once from the label set")
    diagnostics = ()
    limitations = ("built only from linked-pair questions (two needed facts); aggregation parts and longer "
                   "chains are not used",
                   "conflicting evidence (rozporná) is not generated",
                   "a distractor is nepodstatná because the ablation shows it does not replace a pair passage; it "
                   "may still repeat a part of one")

    def _answer_type(self, inst):
        return "multi"

    def _question(self, inst):
        return inst["input"]["question"]

    def requests(self, inst):
        dup = inst["strata"].get("duplicate")
        if not dup:
            return {}
        ids = list(inst["input"]["passages"])
        other = next(p for p in inst["strata"]["part_ids"] if p != dup["replaces"])
        return {"swap": self.request(inst, [i for i in ids if i != dup["replaces"]]),
                "without_other": self.request(inst, [i for i in ids if i != other])}

    def parse_part(self, inst, part, output):
        dup = inst["strata"]["duplicate"]
        other = next(p for p in inst["strata"]["part_ids"] if p != dup["replaces"])
        drop = dup["replaces"] if part == "swap" else other
        return self._answer(inst, output, [i for i in inst["input"]["passages"] if i != drop])

    def combine(self, inst, values):
        st = inst["strata"]
        labels = {i: ["nepodstatná"] for i in inst["input"]["passages"]}
        dup = st.get("duplicate")
        if not dup:
            self.note("no request: the labels are the multi-hop record's verified support")
            for p in st["part_ids"]:
                labels[p] = ["nezbytná"]
            return {"per_item": labels, "label_set": list(LABELS)}
        pair = self.records.get(st["pair_record"])
        if pair is None:
            raise Skip("the pair record is not available")
        ctx = self._agreement_context(inst, pair)
        ctx["context"] += " " + inst["input"]["passages"][dup["id"]]
        want = pair["target"]["answer"]
        sw = values["swap"]
        if sw["answer"] is None:
            raise Skip("swap: not answered with the added passage instead of the pair passage")
        if dup["id"] not in {e["source_id"] for e in sw["evidence"]}:
            raise Skip("swap: the added passage is not cited")
        why = agreement(want, sw["answer"], **ctx)
        if why:
            raise Skip(f"swap: the answer disagrees with the pair record's ({why})")
        wo = values["without_other"]
        if wo["answer"] is not None and agreement(want, wo["answer"], **ctx) is None:
            raise Skip("without_other: answered without the other pair passage: it is not necessary")
        self.note(f"swap: {sw['answer']!r}; without_other: {wo['answer']!r}")
        other = next(p for p in st["part_ids"] if p != dup["replaces"])
        labels[other] = ["nezbytná"]
        labels[dup["replaces"]] = ["zastupitelná"]
        labels[dup["id"]] = ["zastupitelná"]
        return {"per_item": labels, "label_set": list(LABELS)}

    def validate(self, rec, target):
        st = rec.get("strata") or {}
        per = target.get("per_item") or {}
        p = []
        if set(per) != set(rec["input"]["passages"]):
            p.append("every passage needs exactly one label")
        if any(v[0] not in LABELS for v in per.values()):
            p.append("a label outside the label set")
        need = [i for i, v in per.items() if v[0] == "nezbytná"]
        alt = [i for i, v in per.items() if v[0] == "zastupitelná"]
        dup = st.get("duplicate")
        if dup and (sorted(alt) != sorted([dup["id"], dup["replaces"]]) or len(need) != 1):
            p.append("redundant: the added passage and the one it replaces are zastupitelná, the other pair "
                     "passage nezbytná")
        if not dup and (sorted(need) != sorted(st.get("part_ids") or []) or alt):
            p.append("complementary: the pair passages are nezbytná")
        return p


SAMPLERS = {s.name: s for s in (EvidenceSelectFromMultiHop(),)}
GENERATORS = {g.name: g for g in (EvidenceSelectTeacher,)}

__all__ = ["LABELS", "key_values", "EvidenceSelectFromMultiHop", "EvidenceSelectTeacher", "Reject"]
