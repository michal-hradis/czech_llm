"""Real student responses to presented training requests (#36).

Two steps, in two environments:

1. `prompts` (project environment): accepted upstream records of `--runs` whose sources all lie
   in the student-train partition of `--train-split` (the split files of czech-train split, #135:
   train.jsonl and, next to it, validation.jsonl / validation_new.jsonl; see `read_split`), never
   a record the shared held-out guard refuses (czech_gen.heldout.training_problem); a stratified
   sample of at most `--per-task` records per task, each presented with the #24 presenter exactly
   as the response-evaluation samplers do (czech_gen.evaluation.responses.present: a localizable
   rendering, seed and epoch recorded).
   Writes OUT/prompts.jsonl: the request, the canonical correct answer, the rendering and the
   presentation provenance of every record.

       uv run --offline python scripts/student_candidates.py prompts \\
           --runs $G/fb36-upstream/prod3-topup-local ... --train-split $T/split --per-task 50 \\
           --out $G/fb36-candidates

2. `generate` (an environment with vLLM; no project imports): every model answers every prompt
   with the chat template it was trained with (apply_chat_template(tokenize=False,
   enable_thinking=False), then tokenized without special tokens, as scripts/fluency_eval.py).
   Appends OUT/candidates.jsonl: one row per (model, decoding, prompt) with the prompt fields,
   the output, the finish reason, the token counts and the identity of the candidate: the
   checkpoint fingerprint (`checkpoint_fingerprint`), the decoding settings and the chat template.
   A row already there is reused only when all of these match the current run and its request
   is still the prompt's request; a mismatch stops the run (write to a new OUT instead).

       VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 $E/bin/python scripts/student_candidates.py generate \\
           --out $G/fb36-candidates D=$CZECH_CORPUS_DATA/training/runs/.../final

The candidates are read by the `student_response` sampler (czech_gen/evaluation/student.py),
which re-presents the upstream record and refuses a candidate whose request no longer matches,
and in production mode one without the train-split and checkpoint provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE_PREFIX = "base:"
SPLIT_FILES = ("train", "validation", "validation_new")
CHAT_TEMPLATE = "apply_chat_template(enable_thinking=False), add_special_tokens=False"


def _h(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:16]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unit_key(source: dict) -> str | None:
    """The split key of a source, as czech_train.data.unit_key (#135): its connected document
    component (or the export's normalised `unit`, or the document), without the `base:` prefix
    of a component carried over from the previous dataset version."""
    k = source.get("unit") or source.get("component") or source.get("doc_id")
    return k.removeprefix(BASE_PREFIX) if k else None


def read_split(path: Path) -> dict:
    """The student-train partition of a split (czech_train make_split, #135): a split directory
    (split.json, train.jsonl, validation.jsonl, validation_new.jsonl) or its train.jsonl. Returns
    the allowed split keys and documents (the sources of train.jsonl), the blocked ones (the
    sources of the validation files next to it, whatever their audit says) and the provenance
    (paths and sha256 of the files read). A split whose split.json reports an unclean audit is
    refused."""
    path = Path(path)
    root, train = (path, path / "train.jsonl") if path.is_dir() else (path.parent, path)
    if not train.exists():
        raise SystemExit(f"{train}: no train split file")
    info = {"train": {"path": str(train), "sha256": _sha256(train)}}
    meta = root / "split.json"
    if meta.exists():
        sj = json.loads(meta.read_text(encoding="utf-8"))
        if not (sj.get("audit") or {}).get("disjoint", False):
            raise SystemExit(f"{meta}: the split audit is not clean (train shares sources with validation)")
        info["split_json"] = {"path": str(meta), "sha256": _sha256(meta)}
    sets = {"allowed_keys": set(), "allowed_docs": set(), "blocked_keys": set(), "blocked_docs": set()}
    for name in SPLIT_FILES:
        f = train if name == "train" else root / f"{name}.jsonl"
        if not f.exists():
            continue
        if name != "train":
            info[name] = {"path": str(f), "sha256": _sha256(f)}
        side = "allowed" if name == "train" else "blocked"
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                for s in (json.loads(line).get("meta") or {}).get("sources") or []:
                    if (k := unit_key(s)):
                        sets[f"{side}_keys"].add(k)
                    if s.get("doc_id"):
                        sets[f"{side}_docs"].add(s["doc_id"])
    if not sets["allowed_keys"]:
        raise SystemExit(f"{train}: no sources in the train split (meta.sources)")
    return {**sets, "provenance": info}


def split_problem(rec: dict, ex: dict | None, split: dict, records: dict | None = None) -> str | None:
    """Why the record (with every source: main, context, auxiliary inputs) and the
    demonstration of its presented example may not prompt a student candidate: a source outside
    the train partition, or in a validation file (by split key or by document)."""
    srcs = list(rec.get("sources") or [])
    demo = ((ex or {}).get("meta") or {}).get("demonstration")
    if demo:
        d = (records or {}).get(demo)
        if d is None:
            return f"demonstration {demo} not found"
        srcs += d.get("sources") or []
    if not srcs:
        return "no sources"
    for s in srcs:
        k = unit_key(s)
        if s.get("doc_id") in split["blocked_docs"] or k in split["blocked_keys"]:
            return "a source in validation"
        if k not in split["allowed_keys"]:
            return "a source outside the train partition"
    return None


def cmd_prompts(args) -> int:
    from czech_gen.evaluation.responses import present, run_path
    from czech_gen.heldout import training_problem
    from czech_gen.present import Presenter
    from czech_gen.present.export import CONTENT_RULES, content_problem
    from czech_gen.store import read_records

    p = Presenter()
    split = read_split(args.train_split)
    by_task: dict[str, list] = defaultdict(list)
    records: dict[str, dict] = {}
    skipped: Counter = Counter()
    for run in args.runs:
        root = run_path(run)
        fp = json.loads((root / "run.json").read_text(encoding="utf-8"))["fingerprint_parts"]
        if fp.get("splits") != ["train"] or fp.get("purpose"):
            raise SystemExit(f"{root}: not a training run on the train split")
        for rec in read_records(root).values():
            records[rec["record_id"]] = rec
            if rec["validation"]["status"] != "accepted":
                continue
            if training_problem(rec, p.cat):
                skipped["held-out"] += 1
                continue
            if any(s.get("split") != "train" for s in rec["sources"]):
                continue
            if (why := split_problem(rec, None, split)):
                skipped[why] += 1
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
            if (why := split_problem(rec, ex, split, records)):   # a demonstration (present() shows none)
                skipped[why] += 1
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
                         "allowed": all(s.get("redistribution") == "allowed" for s in rec["sources"]),
                         "train_split": split["provenance"]})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts, {len(counts)} tasks; skipped {dict(skipped)}", file=sys.stderr)
    for tid, k in sorted(counts.items()):
        print(f"  {tid}: {k}", file=sys.stderr)
    return 0


def checkpoint_fingerprint(path: str) -> str:
    """A cheap identity of a checkpoint directory: its config, tokenizer config and the names,
    sizes and first and last MiB of its weight files (a different checkpoint under the same name
    or path changes it)."""
    root = Path(path)
    h = hashlib.sha256()
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        f = root / name
        if f.exists():
            h.update(name.encode() + b"\0" + f.read_bytes())
    weights = sorted(root.glob("*.safetensors")) + sorted(root.glob("*.bin"))
    if not weights:
        raise SystemExit(f"{path}: no weight files")
    for f in weights:
        n = f.stat().st_size
        h.update(f"{f.name}\0{n}\0".encode())
        with open(f, "rb") as fh:
            h.update(fh.read(1 << 20))
            fh.seek(max(0, n - (1 << 20)))
            h.update(fh.read(1 << 20))
    return h.hexdigest()[:20]


def _sampling(mode: str, args, stop):
    from vllm import SamplingParams
    s = decoding_settings(mode, args)
    if mode == "greedy":
        return s, SamplingParams(max_tokens=args.max_tokens, temperature=0.0, stop_token_ids=stop)
    return s, SamplingParams(stop_token_ids=stop, **s)


def decoding_settings(mode: str, args) -> dict:
    if mode == "greedy":
        return {"temperature": 0.0, "max_tokens": args.max_tokens}
    return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": 0, "max_tokens": args.max_tokens}


def reusable(row: dict, prompt: dict, model_path: str, checkpoint: str, mode: str, settings: dict) -> str | None:
    """Why a cached candidate row may not stand for the current run (None: it may): another
    checkpoint, decoding settings or chat template, or a prompt whose request has changed."""
    if row.get("checkpoint") != checkpoint:
        return f"checkpoint {row.get('checkpoint')} (now {checkpoint}, {model_path})"
    if row.get("decoding") != {"mode": mode, **settings}:
        return f"decoding {row.get('decoding')} (now {settings})"
    if row.get("chat_template") != CHAT_TEMPLATE:
        return "another chat template"
    if row.get("request") != prompt["request"] or row.get("correct") != prompt["correct"]:
        return "the prompt's request changed"
    if row.get("train_split") != prompt.get("train_split"):
        return "another train split"
    return None


def cmd_generate(args) -> int:
    from transformers import AutoTokenizer
    from vllm import LLM

    prompts = [json.loads(x) for x in open(args.out / "prompts.jsonl", encoding="utf-8")]
    if any(not p.get("train_split") for p in prompts):
        raise SystemExit(f"{args.out}/prompts.jsonl: prompts without train_split provenance; "
                         "rerun prompts with --train-split")
    by_id = {p["prompt_id"]: p for p in prompts}
    out_path = args.out / "candidates.jsonl"
    cached: dict[tuple, dict] = {}
    if out_path.exists():
        cached = {(r["model"], r["decoding"]["mode"], r["prompt_id"]): r
                  for r in map(json.loads, open(out_path, encoding="utf-8"))}
    modes = ["greedy"] + (["sample"] if args.sample else [])
    for spec in args.models:
        name, path = spec.split("=", 1)
        ckpt = checkpoint_fingerprint(path)
        bad = []
        for (m_name, mode, pid), row in cached.items():
            if m_name == name and mode in modes and pid in by_id:
                why = reusable(row, by_id[pid], path, ckpt, mode, decoding_settings(mode, args))
                if why:
                    bad.append(f"{pid}: {why}")
        if bad:
            raise SystemExit(f"{name}: {len(bad)} cached candidates in {out_path} do not match this run "
                             f"(e.g. {bad[0]}); write to a new --out or use another model name")
        todo = {m: [p for p in prompts if (name, m, p["prompt_id"]) not in cached] for m in modes}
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
                           "model_path": path, "checkpoint": ckpt, "decoding": {"mode": mode, **settings},
                           "max_model_len": args.max_model_len, "chat_template": CHAT_TEMPLATE,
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
    a.add_argument("--train-split", type=Path, required=True,
                   help="the student-train partition: a split directory of czech-train split (#135) or its train.jsonl")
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
