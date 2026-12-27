"""Open-ended behaviour check of chat models on benchmark/fluency-0.1 (#137).

Generates answers to the fluency prompts (greedy, optionally one sample) with vLLM and reports
automatic measures per model and prompt group. The measures are those of the #137 report
(docs/experiments/137/scripts/fluency_stats.py) plus `short`:

* loop: a word trigram repeated at least 5 times, or fewer than half of the trigrams distinct;
* empty: no word at all;
* echo: with a passage, at least half of the output's word 8-grams are in the prompt (a copy);
  without one, the output is >= 70 % similar to the request, or is contained in it and has at
  least 5 words and half the request's words (a short answer that names a word of the question,
  "Praha", is not an echo);
* other language: Cyrillic or CJK characters, or English function words above 15 % of the words;
* short: fewer words than the prompt's `min_words`; without one, 15 in a group that asks for a
  text, none in `short answer` (constraint prompts that ask for something brief set their own);
* not stopped: no end token within --max-tokens;
* ok: none of the above. These are behaviour measures, not task success: an `ok` answer can be
  wrong, ungrounded or clumsy, so read the outputs.

    python scripts/fluency_eval.py --prompts benchmark/fluency-0.1/prompts.jsonl \\
        --validation $CZECH_CORPUS_DATA/dataset/v0.3/validation.jsonl.gz --out DIR \\
        D=$CZECH_CORPUS_DATA/training/runs/qwen3-0.6b-prod-v3-lr5e-5-b128-s0/final

Writes DIR/outputs.jsonl and DIR/summary.md. Appends to existing outputs: only the (model,
decoding, prompt) triples not there yet are generated, so a greedy-only run can be followed by
--sample, and new prompts are filled in. Passages ({doc}) are the first paragraphs of a validation document, about 250
words, cut at a sentence end. Automatic measures find behaviour failures, not quality: an `ok`
answer can still be wrong or clumsy, so read the outputs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

DOC_WORDS = 250
EN = set("the a an and of to in is are for with on as that this it be by from at or was".split())
MIN_WORDS_TEXT = 15
TEXT_GROUPS = {"writing", "explanation", "advice", "continuation", "creative", "English instruction",
               "text processing", "constraints"}


def passage(text: str) -> str:
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        out.append(sent)
        if len(" ".join(out).split()) >= DOC_WORDS:
            break
    return " ".join(out)


def words(t: str) -> list[str]:
    return re.findall(r"\w+", t.lower())


def ngrams(w, n):
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def measures(r: dict) -> dict:
    out, prompt = r["output"], r["prompt"]
    w = words(out)
    g3 = ngrams(w, 3)
    loop = len(g3) >= 20 and (Counter(g3).most_common(1)[0][1] >= 5 or len(set(g3)) / len(g3) < 0.5)
    if r.get("doc"):
        pg = set(ngrams(words(prompt), 8))
        og = ngrams(w, 8)
        echo = bool(og) and sum(g in pg for g in og) / len(og) >= 0.5
    else:
        pw = words(prompt)
        contained = out.strip() in prompt and len(w) >= max(5, len(pw) / 2)
        echo = bool(w) and (contained or SequenceMatcher(None, prompt.lower(), out.lower()).ratio() >= 0.7)
    foreign = bool(re.search(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]", out)) or \
        (len(w) >= 10 and sum(x in EN for x in w) / len(w) > 0.15)
    floor = r.get("min_words", MIN_WORDS_TEXT if r["group"] in TEXT_GROUPS else 1)
    short = bool(w) and len(w) < floor
    m = {"empty": not w, "loop": loop, "echo": echo, "foreign": foreign, "short": short,
         "not_stopped": not r["stopped"]}
    m["ok"] = not any(m.values())
    m["tokens"] = r["new_tokens"]
    return m


def sampling(mode: str, args, stop: list[int]):
    from vllm import SamplingParams
    if mode == "greedy":
        return SamplingParams(max_tokens=args.max_tokens, temperature=0.0, stop_token_ids=stop)
    return SamplingParams(max_tokens=args.max_tokens, temperature=0.7, top_p=0.8, top_k=20, seed=0,
                          stop_token_ids=stop)


def generate(todo: dict[str, list[dict]], name: str, path: str, args) -> list[dict]:
    """Answers of one model: decoding mode -> the prompts still missing for it."""
    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(path)
    llm = LLM(model=path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=args.gpu_memory_utilization,
              seed=0)
    stop = [t for t in (tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>"))
            if isinstance(t, int)]
    rows = []
    for mode, prompts in todo.items():
        texts = [tok.apply_chat_template([{"role": "user", "content": p["text"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for p in prompts]
        ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        outs = llm.generate([{"prompt_token_ids": x} for x in ids], sampling(mode, args, stop), use_tqdm=False)
        for p, o in zip(prompts, outs):
            c = o.outputs[0]
            rows.append({"model": name, "mode": mode, "id": p["id"], "group": p["group"], "doc": p.get("doc"),
                         "prompt": p["text"], "output": c.text.strip(), "new_tokens": len(c.token_ids),
                         "stopped": c.finish_reason == "stop"})
    del llm
    return rows


def with_floors(rows: list[dict], prompts: list[dict]) -> list[dict]:
    """The current prompt file's min_words on the stored rows (a floor can change after generation)."""
    floors = {p["id"]: p["min_words"] for p in prompts if "min_words" in p}
    return [dict(r, min_words=floors[r["id"]]) if r["id"] in floors else r for r in rows]


def summary(rows: list[dict]) -> str:
    keys = ("ok", "empty", "echo", "loop", "short", "foreign", "not_stopped")
    lines = ["| model | decoding | n | " + " | ".join(keys) + " | median tokens |",
             "|---|---|---:|" + "---:|" * (len(keys) + 1)]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["mode"])].append(measures(r))
    for (m, mode), ms in agg.items():
        med = sorted(x["tokens"] for x in ms)[len(ms) // 2]
        lines.append(f"| {m} | {mode} | {len(ms)} | " + " | ".join(str(sum(x[k] for x in ms)) for k in keys) +
                     f" | {med} |")
    lines += ["", "`ok` per group (greedy):", ""]
    groups = sorted({r["group"] for r in rows})
    models = list(dict.fromkeys(r["model"] for r in rows))
    lines += ["| group | n | " + " | ".join(models) + " |", "|---|---:|" + "---:|" * len(models)]
    for g in groups:
        cells, n = [], 0
        for m in models:
            ms = [measures(r) for r in rows if r["model"] == m and r["mode"] == "greedy" and r["group"] == g]
            n = len(ms)
            cells.append(str(sum(x["ok"] for x in ms)))
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=Path("benchmark/fluency-0.1/prompts.jsonl"))
    ap.add_argument("--validation", type=Path, required=True, help="dataset validation.jsonl.gz (passages)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--sample", action="store_true", help="also one sample (T=0.7, top-p 0.8, top-k 20)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("models", nargs="*", help="name=path of a chat model")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "outputs.jsonl"
    rows = [json.loads(x) for x in open(out_path, encoding="utf-8")] if out_path.exists() else []
    prompts = [json.loads(x) for x in open(args.prompts, encoding="utf-8")]
    if not args.summary_only:
        need = {p["doc"] for p in prompts if p.get("doc")}
        docs = {}
        with gzip.open(args.validation, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in need:
                    docs[d["id"]] = passage(d["text"])
        missing = need - set(docs)
        if missing:
            raise SystemExit(f"passages not in the validation split: {sorted(missing)}")
        for p in prompts:
            p["text"] = p["prompt"].replace("{doc}", docs[p["doc"]]) if p.get("doc") else p["prompt"]
        done = {(r["model"], r["mode"], r["id"]) for r in rows}
        modes = ["greedy"] + (["sample"] if args.sample else [])
        with open(out_path, "a", encoding="utf-8") as fo:
            for spec in args.models:
                name, path = spec.split("=", 1)
                todo = {m: [p for p in prompts if (name, m, p["id"]) not in done] for m in modes}
                todo = {m: ps for m, ps in todo.items() if ps}
                if not todo:
                    print(f"{name}: all prompts already in {out_path}, skipped", file=sys.stderr)
                    continue
                new = generate(todo, name, path, args)
                for r in new:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                rows += new
    rows = with_floors(rows, prompts)
    (args.out / "summary.md").write_text(summary(rows), encoding="utf-8")
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
