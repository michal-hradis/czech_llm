"""Source copies in translation outputs (#120 report).

A translation output counts as a copy when difflib's similarity ratio between it and the source text
(whole texts, autojunk off) is at least 0.8.

  copies.py bench                          bench-0.2 tr.translate, per direction, baseline and the runs
  copies.py generate val.jsonl OUT MODEL   greedy outputs for the validation examples (vLLM environment)
  copies.py val val.jsonl OUT_DIR          copies and corpus chrF on the validation examples, per direction

`val.jsonl` comes from val_translate.py; OUT_DIR holds one `<run>.jsonl` per model from `generate`."""
import difflib, gzip, json, os, sys
from collections import Counter, defaultdict

RUNS = {"baseline": "baseline-qwen3-0.6b", "A": "qwen3-0.6b-prod-v3-lr2e-5-b64-s0", "B": "qwen3-0.6b-prod-v3-lr5e-5-b64-s0",
        "C": "qwen3-0.6b-prod-v3-lr2e-5-b128-s0", "D": "qwen3-0.6b-prod-v3-lr5e-5-b128-s0"}


def is_copy(output: str, source: str) -> bool:
    return difflib.SequenceMatcher(None, output, source, autojunk=False).ratio() >= 0.8


def bench():
    data = os.environ["CZECH_CORPUS_DATA"]
    cases = [json.loads(l) for l in gzip.open(f"{data}/benchmark/bench-0.2/cases.jsonl.gz", "rt")]
    cases = [c for c in cases if c["task_id"] == "tr.translate" and c["variant"] == "main"]
    for k, run in RUNS.items():
        preds = {}
        for l in open(f"{data}/runs/students/{run}/predictions.jsonl"):
            r = json.loads(l)
            preds[r["id"]] = r["output"] or ""
        c = Counter(); n = Counter()
        for cs in cases:
            d = cs["parameters"]["direction"]
            n[d] += 1
            c[d] += is_copy(preds[cs["case_id"]], cs["input"]["text"])
        print(k, {d: f"{c[d]}/{n[d]}" for d in sorted(n)})


def generate(val, out, model):
    from vllm import LLM, SamplingParams
    ex = [json.loads(l) for l in open(val)]
    llm = LLM(model=model, gpu_memory_utilization=0.3, max_model_len=8192, seed=0)
    tok = llm.get_tokenizer()
    params = [SamplingParams(temperature=0, max_tokens=min(2048, 2 * len(tok.encode(e["target"])) + 64)) for e in ex]
    res = llm.chat([e["prompt"] for e in ex], params, chat_template_kwargs={"enable_thinking": False})
    with open(out, "w") as f:
        for e, r in zip(ex, res):
            f.write(json.dumps({"row": e["row"], "output": r.outputs[0].text,
                                "finish": r.outputs[0].finish_reason}, ensure_ascii=False) + "\n")


def val(valf, out_dir):
    from sacrebleu.metrics import CHRF
    ex = {e["row"]: e for e in map(json.loads, open(valf))}
    refs = {row: {"output": e["target"], "finish": "stop"} for row, e in ex.items()}   # calibration: the references
    runs = [("reference", refs)] + [(f.removesuffix(".jsonl"), {r["row"]: r for r in map(json.loads, open(os.path.join(out_dir, f)))})
                                    for f in sorted(os.listdir(out_dir))]
    for name, outs in runs:
        by = defaultdict(list)
        for row, e in ex.items():
            by[e["direction"]].append((outs[row]["output"], e))
        line = []
        for d, xs in sorted(by.items()):
            cp = sum(is_copy(o, e["source"]) for o, e in xs)
            chrf = CHRF().corpus_score([o for o, _ in xs], [[e["target"] for _, e in xs]]).score
            line.append(f"{d}: copies {cp}/{len(xs)}, chrF {chrf:.1f}")
        cut = sum(r["finish"] == "length" for r in outs.values())
        print(name, "; ".join(line), f"; truncated {cut}")


if __name__ == "__main__":
    {"bench": lambda: bench(), "generate": lambda: generate(*sys.argv[2:5]), "val": lambda: val(*sys.argv[2:4])}[sys.argv[1]]()
