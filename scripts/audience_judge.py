"""Blind pairwise check of sum.abstractive audiences (#136): for passages summarized once with
audience general and once with audience expert (two runs of the same config and seed), the local
teacher sees the text and both summaries in a random order and says which one is written for a
specialist. Accuracy near 50 % means the two audiences are not distinguishable.

    uv run python scripts/audience_judge.py GENERAL_RUN EXPERT_RUN [--base-url URL] [--model M]

Also prints simple surface statistics (words, mean word length, words of 10+ letters, explanatory
markers such as "tzv.", "což je", "neboli", parentheses)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

import requests

SYSTEM = "You are a careful reader of Czech texts. Answer with a single JSON object and nothing else."
PROMPT = """Below is a Czech text and two summaries of it, A and B. One summary was written for a general
adult reader without specialist knowledge, the other for a specialist in the subject. Which one is
written for the specialist?

TEXT:
<<<
{text}
>>>

SUMMARY A:
{a}

SUMMARY B:
{b}

JSON: {{"specialist": "A" | "B"}}"""
MARKERS = re.compile(r"\btzv\.|\bcož je\b|\bneboli\b|\btedy\b|\(")


def accepted(run: str) -> dict:
    out = {}
    for x in open(Path(run) / "records.jsonl", encoding="utf-8"):
        r = json.loads(x)
        if r["task_id"] == "sum.abstractive" and r["validation"]["status"] == "accepted":
            s = r["sources"][0]
            out[(s["doc_id"], s["start"], s["end"], r["parameters"]["length"])] = r
    return out


def ask(url: str, model: str, prompt: str) -> str | None:
    r = requests.post(f"{url}/chat/completions", timeout=300, json={
        "model": model, "temperature": 0.0, "max_tokens": 30,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    m = re.search(r'"specialist"\s*:\s*"([AB])"', r.json()["choices"][0]["message"]["content"])
    return m.group(1) if m else None


def stats(texts: list[str]) -> str:
    ws = [w for t in texts for w in re.findall(r"\w+", t)]
    return (f"words/summary {len(ws) / len(texts):.1f}, mean word length {mean(map(len, ws)):.2f}, "
            f"10+ letters {sum(len(w) >= 10 for w in ws) / len(ws):.1%}, "
            f"explanatory markers {sum(len(MARKERS.findall(t)) for t in texts) / len(texts):.2f}/summary")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("general")
    ap.add_argument("expert")
    ap.add_argument("--base-url", default="http://127.0.0.1:8016/v1")
    ap.add_argument("--model", default="RedHatAI/gemma-4-31B-it-FP8-block")
    a = ap.parse_args()
    g, e = accepted(a.general), accepted(a.expert)
    keys = sorted(set(g) & set(e))
    print(f"pairs: {len(keys)}")
    print("general:", stats([g[k]["target"]["text"] for k in keys]))
    print("expert: ", stats([e[k]["target"]["text"] for k in keys]))

    def one(k):
        flip = hashlib.sha1(repr(k).encode()).digest()[0] % 2 == 1
        sa, sb = (e[k], g[k]) if flip else (g[k], e[k])
        got = ask(a.base_url, a.model, PROMPT.format(text=g[k]["input"]["text"], a=sa["target"]["text"],
                                                     b=sb["target"]["text"]))
        return got == ("A" if flip else "B")

    with cf.ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(one, keys))
    print(f"judge picks the expert summary: {sum(ok)}/{len(ok)} = {sum(ok) / max(1, len(ok)):.1%}")


if __name__ == "__main__":
    main()
