"""Local-teacher check of seg.intruder records (#136, hard intruders): two independent judgements
per record, sent to an OpenAI-compatible endpoint (the local teacher):

* identify: the numbered sentences, "which one was inserted from another text?" (a number, or 0
  when it cannot be told); correct = the record's target;
* plausible: the passage with the target sentence marked, "could the marked sentence belong to
  this passage?" (yes / no / unsure); "yes" means the intruder is not identifiable.

    uv run python scripts/intruder_judge.py RUN_DIR [--base-url URL] [--model M] [--out FILE]

Prints the rates per difficulty and source class and writes one line per record to --out
(default RUN_DIR/judge.jsonl; it stays in the run directory, with the data)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import requests

SYSTEM = "You are a careful reader of Czech texts. Answer with a single JSON object and nothing else."
IDENTIFY = """The numbered sentences below form one passage of a Czech text, except that exactly one
sentence (never the first) may have been inserted from a different text. Which sentence was
inserted? If you cannot tell with reasonable confidence, answer 0.

{numbered}

JSON: {{"number": N}}"""
PLAUSIBLE = """Below is a passage of a Czech text. One sentence is marked with >>> <<<. Could the marked
sentence belong to this passage at this place, written by the same author about the same subject
(yes), or is it clearly from a different text (no)? Answer unsure if you cannot decide.

{marked}

JSON: {{"belongs": "yes" | "no" | "unsure"}}"""


def ask(url: str, model: str, prompt: str) -> dict:
    r = requests.post(f"{url}/chat/completions", timeout=300, json={
        "model": model, "temperature": 0.0, "max_tokens": 50,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def judge(url: str, model: str, rec: dict) -> dict:
    ids = list(rec["input"]["items"])
    sents = list(rec["input"]["items"].values())
    gold = rec["target"]["selected"][0]
    pos = ids.index(gold) + 1
    a = ask(url, model, IDENTIFY.format(numbered="\n".join(f"[{i}] {s}" for i, s in enumerate(sents, 1))))
    marked = " ".join(f">>> {s} <<<" if i == pos else s for i, s in enumerate(sents, 1))
    b = ask(url, model, PLAUSIBLE.format(marked=marked))
    return {"record_id": rec["record_id"], "difficulty": rec["parameters"].get("difficulty"),
            "source": rec["sources"][0]["source"], "position": pos, "identified": a.get("number"),
            "correct": a.get("number") == pos, "belongs": b.get("belongs")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--base-url", default="http://127.0.0.1:8016/v1")
    ap.add_argument("--model", default="RedHatAI/gemma-4-31B-it-FP8-block")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    recs = [json.loads(x) for x in open(Path(a.run) / "records.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r["task_id"] == "seg.intruder" and r["validation"]["status"] == "accepted"
            and r["target"].get("selected")]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda r: judge(a.base_url, a.model, r), recs))
    out = Path(a.out or Path(a.run) / "judge.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    by = defaultdict(Counter)
    for r in rows:
        for key in (r["difficulty"], f"{r['difficulty']}/{r['source']}"):
            c = by[key]
            c["n"] += 1
            c["identified"] += r["correct"]
            c["cannot_tell"] += r["identified"] == 0
            c[f"belongs_{r['belongs']}"] += 1
            c["flagged"] += (not r["correct"]) or r["belongs"] == "yes"
    for k in sorted(by):
        c = by[k]
        print(f"{k:28s} n={c['n']:4d} identified={c['identified'] / c['n']:.1%} cannot_tell={c['cannot_tell']} "
              f"belongs yes/unsure/no={c['belongs_yes']}/{c['belongs_unsure']}/{c['belongs_no']} flagged={c['flagged']}")


if __name__ == "__main__":
    main()
