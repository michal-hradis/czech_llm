"""czech-train: prepare (tokenise + batch plan), train, bench (throughput and memory), export.

Single GPU:  CUDA_VISIBLE_DEVICES=1 czech-train train configs/training/qwen3-0.6b-pilot.yaml
DDP:         CUDA_VISIBLE_DEVICES=1,3,5,6 torchrun --nproc_per_node 4 -m czech_train.cli train CONFIG
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _config(args):
    from .config import load_config

    return load_config(args.config, args.set or [])


def cmd_prepare(args) -> None:
    from .data import TRAIN, TokenizedDataset, build_cache
    from .train import plan

    cfg = _config(args)
    cache = build_cache(cfg, num_proc=args.num_proc)
    stats = json.loads((cache / "stats.json").read_text())
    lengths = TokenizedDataset(cache, TRAIN).lengths
    out = {"cache": str(cache), "input_examples": stats["input_examples"], "dropped": stats["dropped"],
           "splits": {s: {k: v for k, v in d.items() if k != "tasks"} for s, d in stats["splits"].items()},
           "plan": plan(cfg, lengths, args.world_size)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def cmd_train(args) -> None:
    from .train import train

    train(_config(args), resume=args.resume, allow_config_change=args.allow_config_change,
          memory_gib=args.memory_gib)


def cmd_bench(args) -> None:
    from .bench import bench

    bench(_config(args), steps=args.steps, warmup=args.warmup, memory_gib=args.memory_gib)


def cmd_export(args) -> None:
    from .train import export_checkpoint

    print(export_checkpoint(args.checkpoint, args.out))


def cmd_split(args) -> None:
    from .data import make_split

    info = make_split(args.exports, args.out, args.fraction, args.seed, args.fixed_validation)
    print(json.dumps({k: info[k] for k in ("counts", "fixed_validation_records", "fixed_validation_missing", "sha256")}, indent=1))
    print("disjoint:", info["audit"]["disjoint"])


def cmd_check_split(args) -> None:
    from .data import audit_split

    try:
        res = audit_split(dict(f.split("=", 1) if "=" in f else (Path(f).stem, f) for f in args.files))
    except ValueError as e:
        raise SystemExit(f"check-split: {e}")
    print(json.dumps(res, indent=1))
    if not res["disjoint"]:
        raise SystemExit(1)


def main(argv=None) -> None:
    # Micro-batch shapes vary; without this the allocator reserves far more than it uses.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ap = argparse.ArgumentParser(prog="czech-train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_config(p):
        p.add_argument("config")
        p.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="override a config value, e.g. training.learning_rate=1e-5 (repeatable)")

    p = sub.add_parser("prepare", help="tokenise the exports into the cache and show the batch plan")
    with_config(p)
    p.add_argument("--num-proc", type=int, default=None)
    p.add_argument("--world-size", type=int, default=1, help="plan batches for this many DDP ranks")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("train", help="train (launch with torchrun for DDP)")
    with_config(p)
    p.add_argument("--resume", action="store_true", help="continue the run from its last checkpoint")
    p.add_argument("--allow-config-change", action="store_true",
                   help="resume although the config or the batch layout (world size, samples per step) changed")
    p.add_argument("--memory-gib", type=float, default=None,
                   help="cap PyTorch's GPU memory per process (a GPU shared with other processes)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("bench", help="measure training throughput and memory (torchrun for DDP)")
    with_config(p)
    p.add_argument("--steps", type=int, default=60, help="measured optimizer steps")
    p.add_argument("--warmup", type=int, default=15, help="steps before measuring (compilation, allocator)")
    p.add_argument("--memory-gib", type=float, default=None, help="cap PyTorch's GPU memory per process (shared or emulated smaller card)")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("export", help="export a Trainer checkpoint as a BF16 HF model for inference")
    p.add_argument("checkpoint")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("split", help="explicit train/validation files from exports (split units across dataset versions)")
    p.add_argument("exports", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--fraction", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fixed-validation", action="append", default=None,
                   help="an established validation file; its record ids stay in validation (repeatable)")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("check-split", help="check that split files share no document, component or split unit")
    p.add_argument("files", nargs="+", metavar="[NAME=]PATH", help="the training file must be named train")
    p.set_defaults(func=cmd_check_split)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
