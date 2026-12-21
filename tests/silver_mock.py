"""A deterministic stand-in for the two annotator models (tests of the silver pipeline only).

It reads the request prompts and answers in the expected JSON, so that every stage, the
agreement rules and the case builder can be exercised without a model. The secondary NER
annotation leaves out one entity, so that adjudication is exercised too."""

import json
import re

from czech_infer.store import request_sha256

CAP = re.compile(r"(?<=[a-zá-ž,] )([A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-zá-ž]{3,})")


def _block(prompt: str, head: str) -> str:
    m = re.search(head + r":?\n<<<\n(.*?)\n>>>", prompt, re.S)
    return m.group(1) if m else ""


def _numbered(prompt: str) -> dict[int, str]:
    return {int(n): t for n, t in re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)}


def answer(req: dict) -> str:
    p = req["messages"][-1]["content"]
    t, stage, role = req["task_id"], req["stage"], req["role"]
    if t == "ext.ner" and stage == "draft":
        names = list(dict.fromkeys(CAP.findall(_block(p, "TEXT"))))
        if role == "secondary":
            names = names[:-1]
        return json.dumps({"entities": [{"text": n, "typ": "osoba"} for n in names]}, ensure_ascii=False)
    if t == "ext.ner":
        n = len(re.findall(r"^\d+\. „", p, re.M))
        return json.dumps({"decisions": [{"id": i, "typ": "osoba"} for i in range(1, n + 1)]})
    if stage == "draft" and t in ("ret.relevance_classify", "ret.rerank"):
        first = re.split(r"(?<=[.!?]) ", _block(p, "PASSAGE"))[0]
        ws = first.split()
        q = next((" ".join(ws[i:i + 3]) for i, w in enumerate(ws) if w.isdigit()), " ".join(ws[:4]))
        return json.dumps({"query": q, "answer_sentence": first}, ensure_ascii=False)
    if stage == "check" and t in ("ret.relevance_classify", "ret.rerank"):
        q = re.search(r"^QUERY: (.*)$", p, re.M).group(1)
        rel = q in _block(p, "PASSAGE")
        return json.dumps({"label": "relevantní" if rel else "nerelevantní", "reason": "x"}, ensure_ascii=False)
    if t == "ret.relevant_span_highlight" and stage == "draft":
        k = int(re.search(r"sentence \[(\d+)\]", p).group(1))
        return json.dumps({"query": " ".join(_numbered(p)[k].split()[:5])}, ensure_ascii=False)
    if t == "ret.relevant_span_highlight":
        q = re.search(r"^QUERY: (.*)$", p, re.M).group(1)
        return json.dumps({"relevant": [n for n, s in _numbered(p).items() if q in s]})
    if t == "ret.grounded_answer" and stage == "draft":
        text = _block(p, "PASSAGE")
        if "does NOT state" in p:
            return json.dumps({"question": "Kolik stál vstup «»?", "about": "vstup"}, ensure_ascii=False)
        first = re.split(r"(?<=[.!?]) ", text)[0]
        span = max(first.split(), key=len).strip(".,;:!?\"„“()")
        return json.dumps({"question": f"Na co se ptá «{span}»?", "answer_span": span, "answers": [span],
                           "evidence": first}, ensure_ascii=False)
    if t == "ret.grounded_answer":
        span = re.search(r"«(.*?)»", re.search(r"^QUESTION: (.*)$", p, re.M).group(1)).group(1)
        if not span:
            return json.dumps({"answer": None, "evidence": []})
        pid, txt = next((k, v) for k, v in _numbered(p).items() if span in v)
        return json.dumps({"answer": span, "evidence": [{"passage": pid, "quote": span}]}, ensure_ascii=False)
    if t == "sem.claim_verify" and stage == "draft":
        text = _block(p, "PASSAGE")
        first = re.split(r"(?<=[.!?]) ", text)[0]
        kind = "nei" if "neither supports" in p else "refuted" if "contradicts" in p else "supported"
        return json.dumps({"claim": f"[{kind}] tvrzení.", "evidence": None if kind == "nei" else first},
                          ensure_ascii=False)
    if t == "sem.claim_verify":
        kind = re.search(r"CLAIM: \[(\w+)\]", p).group(1)
        v = {"supported": "podporováno", "refuted": "vyvráceno", "nei": "nedostatek informací"}[kind]
        pid, txt = next(iter(_numbered(p).items()))
        ev = [] if kind == "nei" else [{"passage": pid, "quote": re.split(r"(?<=[.!?]) ", txt)[0]}]
        return json.dumps({"verdict": v, "evidence": ev}, ensure_ascii=False)
    raise ValueError(req["id"])


def run(requests: list[dict]) -> list[dict]:
    """Records as `czech-infer export` writes them."""
    return [{"id": r["id"], "output": answer(r), "status": "ok", "error": None,
             "model": r["annotator"]["model"], "provider": r["annotator"].get("provider", "mock"),
             "response_model": r["annotator"]["model"], "upstream_provider": "Mock",
             "settings": {"model": r["annotator"]["model"]}, "config_fingerprint": "mock",
             "request_sha256": request_sha256(r), "usage": {"completion_tokens": 10, "cost": 0.001}}
            for r in requests]
