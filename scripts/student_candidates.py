"""Real student responses to presented training requests (#36).

Two steps, in two environments:

1. `prompts` (project environment): accepted upstream records of `--runs` (train split only,
   never held-out compositions), a stratified sample of at most `--per-task` records per task,
   each presented with the #24 presenter exactly as the response-evaluation samplers do
   (czech_gen.evaluation.responses.present: a localizable rendering, seed and epoch recorded).
   Writes OUT/prompts.jsonl: the request, the canonical correct answer, the rendering and the
   presentation provenance of every record.

       uv run --offline python scripts/student_candidates.py prompts \\
           --runs $G/fb36-upstream/prod3-topup-local ... --per-task 50 --out $G/fb36-candidates

2. `generate` (an environment with vLLM; no project imports): every model answers every prompt
   with the chat template it was trained with (apply_chat_template(tokenize=False,
   enable_thinking=False), then tokenized without special tokens, as scripts/fluency_eval.py).
   Appends OUT/candidates.jsonl: one row per (model, decoding, prompt) with the prompt fields,
   the output, the finish reason and the token counts. Rows already there are not generated again.

       VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 $E/bin/python scripts/student_candidates.py generate \\
           --out $G/fb36-candidates D=$CZECH_CORPUS_DATA/training/runs/.../final

The candidates are read by the `student_response` sampler (czech_gen/evaluation/student.py),
which re-presents the upstream record and refuses a candidate whose request no longer matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

NEVER_TASKS = {"comp.ocr_extract_normalize", "comp.translate_extracted"}


def _h(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


def cmd_prompts(args) -> int:
    from czech_gen.evaluation.responses import present, run_path
    from czech_gen.present import Presenter
    from czech_gen.present.export import CONTENT_RULES, content_problem
    from czech_gen.store import read_records

    p = Presenter()
    by_task: dict[str, list] = defaultdict(list)
    for run in args.runs:
        root = run_path(run)
        fp = json.loads((root / "run.json").read_text(encoding="utf-8"))["fingerprint_parts"]
        if fp.get("splits") != ["train"] or fp.get("purpose"):
            raise SystemExit(f"{root}: not a training run on the train split")
        for rec in read_records(root).values():
            if rec["validation"]["status"] != "accepted" or rec["task_id"] in NEVER_TASKS:
                continue
            if any(s.get("split") != "train" for s in rec["sources"]):
                continue
            if content_problem(rec, list(CONTENT_RULES)) or not p.supported(rec):
                continue
            by_task[rec["task_id"]].append((_h(args.seed, rec["record_id"]), str(root), rec))
    rows, counts = [], Counter()
    for tid in sorted(by_task):
        for _, root, rec in sorted(by_task[tid], key=lambda x: x[0]):
            if counts[tid] >= args.per_task:
                break
            epoch = int(_h(args.seed, "epoch", rec["record_id"]), 16) % 1000
            ex = present(p, rec, args.seed, epoch)
            if ex is None:
                continue
            request, correct = ex["messages"][0]["content"], ex["messages"][1]["content"]
            if len(request.split()) > args.max_request_words:
                continue
            counts[tid] += 1
            rows.append({"prompt_id": _h("prompt", rec["record_id"], args.seed, epoch), "record_id": rec["record_id"],
                         "task_id": tid, "run": root, "method": rec["generation"].get("method"),
                         "request": request, "correct": correct, "rendering": ex["meta"]["rendering"],
                         "seed": args.seed, "epoch": epoch, "presentation_version": p.spec.version,
                         "doc_id": next(s["doc_id"] for s in rec["sources"] if s["role"] in ("main", "context")),
                         "allowed": all(s.get("redistribution") == "allowed" for s in rec["sources"])})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts, {len(counts)} tasks", file=sys.stderr)
    for tid, k in sorted(counts.items()):
        print(f"  {tid}: {k}", file=sys.stderr)
    return 0


def _sampling(mode: str, args, stop):
    from vllm import SamplingParams
    if mode == "greedy":
        return {"temperature": 0.0, "max_tokens": args.max_tokens}, \
            SamplingParams(max_tokens=args.max_tokens, temperature=0.0, stop_token_ids=stop)
    s = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0, "max_tokens": args.max_tokens}
    return s, SamplingParams(stop_token_ids=stop, **s)


def cmd_generate(args) -> int:
    from transformers import AutoTokenizer
    from vllm import LLM

    prompts = [json.loads(x) for x in open(args.out / "prompts.jsonl", encoding="utf-8")]
    out_path = args.out / "candidates.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["model"], r["decoding"]["mode"], r["prompt_id"])
                for r in map(json.loads, open(out_path, encoding="utf-8"))}
    modes = ["greedy"] + (["sample"] if args.sample else [])
    for spec in args.models:
        name, path = spec.split("=", 1)
        todo = {m: [p for p in prompts if (name, m, p["prompt_id"]) not in done] for m in modes}
        if not any(todo.values()):
            print(f"{name}: done", file=sys.stderr)
            continue
        tok = AutoTokenizer.from_pretrained(path)
        llm = LLM(model=path, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=0)
        stop = [t for t in (tok.convert_tokens_to_ids("<|endoftext|>"), tok.convert_tokens_to_ids("<|im_end|>"))
                if isinstance(t, int)]
        with open(out_path, "a", encoding="utf-8") as fo:
            for mode, ps in todo.items():
                settings, sp = _sampling(mode, args, stop)
                texts = [tok.apply_chat_template([{"role": "user", "content": p["request"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False) for p in ps]
                ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
                keep = [(p, x) for p, x in zip(ps, ids) if len(x) + args.max_tokens <= args.max_model_len]
                outs = llm.generate([{"prompt_token_ids": x} for _, x in keep], sp, use_tqdm=False)
                for (p, x), o in zip(keep, outs):
                    c = o.outputs[0]
                    row = {**p, "candidate_id": _h("cand", name, mode, p["prompt_id"]), "model": name,
                           "model_path": path, "decoding": {"mode": mode, **settings},
                           "chat_template": "apply_chat_template(enable_thinking=False), add_special_tokens=False",
                           "output": c.text.strip(), "finish_reason": c.finish_reason,
                           "prompt_tokens": len(x), "new_tokens": len(c.token_ids)}
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{name} {mode}: {len(keep)} answered, {len(ps) - len(keep)} too long", file=sys.stderr)
        del llm
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--per-task", type=int, default=50)
    a.add_argument("--seed", type=int, default=36)
    a.add_argument("--max-request-words", type=int, default=900)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("generate")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-tokens", type=int, default=1024)
    b.add_argument("--max-model-len", type=int, default=4096)
    b.add_argument("--sample", action="store_true")
    b.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    b.add_argument("models", nargs="+", help="name=path of a chat model")
    args = ap.parse_args()
    return cmd_prompts(args) if args.cmd == "prompts" else cmd_generate(args)


if __name__ == "__main__":
    sys.exit(main())
