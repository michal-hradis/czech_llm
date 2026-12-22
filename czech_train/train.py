"""Full-parameter SFT with the transformers Trainer, and the HF inference export.

Precision: weights are loaded in FP32 (``model.dtype``) and ``training.bf16`` runs forward and backward
under BF16 autocast, so master weights, gradients and the fused AdamW state stay FP32.

Loss: the model's causal-LM loss is a sum over supervised (response) tokens divided by the number of
supervised tokens in the whole optimizer step: the Trainer counts them over all accumulated micro-batches
(``num_items_in_batch``) and, with ``average_tokens_across_devices`` (default), over all DDP ranks. Every
response token has the same weight whatever the batching.

Batching: ``train_sampling_strategy`` ``group_by_length`` (padded length-grouped batches of a fixed size)
or ``batch_rebalance`` (fixed samples per optimizer step, micro-batch sizes balanced by padded cost
across accumulation steps and ranks). Both are the Trainer's own samplers; ours only feeds them the
cached lengths and the run seed, re-seeded per epoch so a resumed run sees the same order.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import subprocess
from pathlib import Path

import yaml

from .config import config_hash
from .data import (
    TRAIN,
    VALIDATION,
    Collator,
    TokenizedDataset,
    build_cache,
    plan_statistics,
)

RUN_FILE = "run.json"
EXPORT_META = "czech_train.json"


def run_dir_for(cfg: dict) -> Path:
    return Path(cfg["output_root"]) / cfg["name"]


def _git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parent.parent
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------------------------------
# Samplers


def make_train_sampler(strategy: str, lengths: list[int], *, batch_size: int, grad_accum: int, world: int,
                       rank: int, seed: int, drop_last: bool = False):
    """A sampler with ``set_epoch``; for batch_rebalance it yields this rank's micro-batches."""
    from transformers.trainer_pt_utils import (
        BatchRebalanceSampler,
        LengthGroupedSampler,
        get_length_grouped_indices,
    )

    if strategy == "batch_rebalance":
        return BatchRebalanceSampler(lengths=lengths, effective_batch_size=batch_size * grad_accum * world,
                                     dp_size=world, grad_accum=grad_accum, seed=seed, rank=rank,
                                     drop_last=drop_last)
    if strategy != "group_by_length":
        raise ValueError(f"train_sampling_strategy {strategy!r}: use group_by_length or batch_rebalance")

    class EpochLengthGroupedSampler(LengthGroupedSampler):
        """LengthGroupedSampler whose order depends only on (seed, epoch), not on the global RNG."""

        epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __iter__(self):
            import torch

            g = torch.Generator().manual_seed(seed + self.epoch)
            return iter(get_length_grouped_indices(self.lengths, self.batch_size, generator=g))

    return EpochLengthGroupedSampler(batch_size * grad_accum, lengths=lengths)


def planned_micro_batches(sampler, strategy: str, batch_size: int):
    if strategy == "batch_rebalance":
        yield from sampler
        return
    order = list(sampler)
    for i in range(0, len(order), batch_size):
        yield order[i:i + batch_size]


def plan(cfg: dict, lengths: list[int], world: int = 1) -> dict:
    """Padding statistics and the largest micro-batch of epoch 0 over all ranks."""
    t = cfg["training"]
    strategy = t.get("train_sampling_strategy", "group_by_length")
    bs, ga = int(t["per_device_train_batch_size"]), int(t.get("gradient_accumulation_steps", 1))
    stats = []
    for rank in range(world if strategy == "batch_rebalance" else 1):
        s = make_train_sampler(strategy, lengths, batch_size=bs, grad_accum=ga, world=world, rank=rank,
                               seed=cfg["seed"])
        s.set_epoch(0)
        stats.append(plan_statistics(planned_micro_batches(s, strategy, bs), lengths))
    real = sum(s["real_tokens"] for s in stats)
    padded = sum(s["padded_tokens"] for s in stats)
    samples_per_step = bs * ga * world
    steps_per_epoch = math.ceil(len(lengths) / samples_per_step)
    return {
        "strategy": strategy,
        "world_size": world,
        "samples_per_step": samples_per_step,
        "steps_per_epoch": steps_per_epoch,
        "padding_efficiency": real / padded if padded else 1.0,
        "max_padded_tokens_per_micro_batch": max(s["max_padded_tokens"] for s in stats),
        "mean_tokens_per_step": sum(lengths) / steps_per_epoch,
    }


def make_trainer_class():
    from transformers import Trainer
    from transformers.trainer_pt_utils import LengthGroupedSampler

    class StudentTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            ds = train_dataset if train_dataset is not None else self.train_dataset
            a = self.args
            return make_train_sampler(
                a.train_sampling_strategy, ds.lengths, batch_size=a.per_device_train_batch_size,
                grad_accum=a.gradient_accumulation_steps, world=max(1, a.world_size),
                rank=a.process_index if a.world_size > 1 else 0,
                seed=a.data_seed if a.data_seed is not None else a.seed, drop_last=a.dataloader_drop_last)

        def _get_eval_sampler(self, eval_dataset):
            import torch

            return LengthGroupedSampler(self.args.eval_batch_size, lengths=eval_dataset.lengths,
                                        generator=torch.Generator().manual_seed(self.args.seed))

    return StudentTrainer


# ---------------------------------------------------------------------------------------------------
# Training


def _check_run_dir(cfg: dict, run_dir: Path, resume: bool, allow_change: bool) -> None:
    stored_path = run_dir / "config.yaml"
    if not stored_path.exists():
        if resume:
            raise SystemExit(f"--resume: no run in {run_dir}")
        return
    if not resume:
        raise SystemExit(f"run {run_dir} exists: pass --resume to continue it, or choose another name")
    stored = yaml.safe_load(stored_path.read_text())
    a = {k: v for k, v in stored.items() if k != "clearml"}
    b = {k: v for k, v in cfg.items() if k != "clearml"}
    if config_hash(a) != config_hash(b) and not allow_change:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise SystemExit(f"config differs from the stored run in {diff}; pass --allow-config-change to resume anyway")


def check_resume_identity(previous: dict, current: dict, allow_change: bool) -> list[str]:
    """Compare a resumed run with the stored ``run.json``; raise on a hard mismatch, return warnings.

    The data (tokenised cache key: export contents, tokenizer, split) and the resolved model commit
    must match: the config alone does not show a changed export or a moved branch. A changed world
    size or samples per step changes what the resumed steps mean (the remaining data order and the
    effective batch) and needs ``--allow-config-change``."""
    if not previous:
        return []
    hard = []
    if previous.get("cache", {}).get("key") != current["cache"]["key"]:
        hard.append(f"training data: cache {previous.get('cache', {}).get('key')} -> {current['cache']['key']} "
                    "(export contents, tokenizer, template or split changed)")
    if previous.get("model") != current["model"]:
        hard.append(f"model: {previous.get('model')} -> {current['model']}")
    if hard:
        raise SystemExit("cannot resume, the run's identity changed: " + "; ".join(hard)
                         + ". Start a new run instead.")
    soft = []
    p_plan, c_plan = previous.get("plan", {}), current["plan"]
    for key in ("world_size", "samples_per_step"):
        if p_plan.get(key) != c_plan.get(key):
            soft.append(f"{key} {p_plan.get(key)} -> {c_plan.get(key)}")
    if soft and not allow_change:
        raise SystemExit(f"resuming with a different batch layout ({', '.join(soft)}): the remaining data order "
                         "and the effective batch would differ; pass --allow-config-change to resume anyway")
    return [f"warning: resuming with {s}; the data order after the checkpoint is not the uninterrupted one"
            for s in soft]


def train(cfg: dict, *, resume: bool = False, allow_config_change: bool = False, log=print) -> Path:
    import torch
    from accelerate import PartialState
    from transformers import AutoModelForCausalLM, TrainingArguments

    from .data import detect_end_token, load_tokenizer, pinned, resolve_revision
    from .tracking import Tracker, memory_callback, trainer_callback

    state = PartialState()
    if not state.is_main_process:
        log = lambda *a, **k: None
    run_dir = run_dir_for(cfg)
    _check_run_dir(cfg, run_dir, resume, allow_config_change)
    previous = json.loads((run_dir / RUN_FILE).read_text()) if resume and (run_dir / RUN_FILE).exists() else {}
    state.wait_for_everyone()

    with state.main_process_first():
        cache_dir = build_cache(cfg, log=log)
    stats = json.loads((cache_dir / "stats.json").read_text())
    train_ds = TokenizedDataset(cache_dir, TRAIN)
    eval_ds = TokenizedDataset(cache_dir, VALIDATION)

    targs = dict(cfg["training"])
    if len(eval_ds) == 0:
        targs["eval_strategy"] = "no"
        targs["eval_on_start"] = False
        eval_ds = None
    args = TrainingArguments(output_dir=str(run_dir / "checkpoints"), run_name=cfg["name"], seed=cfg["seed"],
                             data_seed=cfg["seed"], push_to_hub=False, **targs)
    assert not args.push_to_hub

    model_cfg = cfg["model"]
    revision = resolve_revision(model_cfg["name"], model_cfg["revision"])
    tok = load_tokenizer(model_cfg["name"], pinned(revision))
    template_kwargs = dict(cfg["data"]["chat_template_kwargs"] or {})
    end_id = detect_end_token(tok, template_kwargs, cfg["data"]["end_token"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id

    world = max(1, args.world_size)
    batch_plan = plan(cfg, train_ds.lengths, world)
    limit = cfg["data"]["max_tokens_per_device"]
    if limit and batch_plan["max_padded_tokens_per_micro_batch"] > int(limit):
        raise SystemExit(f"a planned micro-batch has {batch_plan['max_padded_tokens_per_micro_batch']} padded "
                         f"tokens > data.max_tokens_per_device={limit}; lower per_device_train_batch_size")

    meta = {
        "name": cfg["name"],
        "config_hash": config_hash(cfg),
        "model": {"name": model_cfg["name"], "revision": revision},
        "chat_template_kwargs": template_kwargs,
        "end_token": tok.convert_ids_to_tokens(end_id),
        "end_token_id": end_id,
        "cache": {"key": stats["key"], "dir": str(cache_dir)},
        "data": {k: stats[k] for k in ("input_examples", "dropped", "sources")} | {
            s: {k: v for k, v in stats["splits"][s].items() if k != "tasks"} for s in stats["splits"]},
        "plan": batch_plan,
        "git_commit": _git_commit(),
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                     "python": platform.python_version()},
        "world_size": world,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    for warning in check_resume_identity(previous, meta, allow_config_change):
        log(warning)

    tracker = Tracker(None)
    if state.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        meta["started"] = previous.get("started") or dt.datetime.now().isoformat(timespec="seconds")
        meta["resumes"] = previous.get("resumes", -1) + 1
        (run_dir / RUN_FILE).write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        log(f"run {run_dir}: {stats['splits']['train']['examples']} train / "
            f"{stats['splits']['validation']['examples']} validation examples, "
            f"{stats['splits']['train']['tokens']} train tokens, {batch_plan['steps_per_epoch']} steps/epoch, "
            f"padding efficiency {batch_plan['padding_efficiency']:.3f}, "
            f"largest micro-batch {batch_plan['max_padded_tokens_per_micro_batch']} padded tokens")
        tracker = Tracker.start(cfg, run_dir, main_process=True, log=log)
        tracker.configuration("config", cfg)
        tracker.configuration("run", meta)
        tracker.configuration("data_tasks", {s: stats["splits"][s]["tasks"] for s in stats["splits"]})

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"], **({} if revision == "local" else {"revision": revision}),  # the resolved commit
        dtype=getattr(torch, model_cfg["dtype"]), attn_implementation=model_cfg["attn_implementation"],
        use_kernels=bool(model_cfg["use_kernels"]))

    trainer = make_trainer_class()(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=Collator(pad_id), processing_class=tok,
        callbacks=[memory_callback()] + ([trainer_callback(tracker)] if tracker.enabled else []))

    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(args.output_dir) if Path(args.output_dir).is_dir() else None
        log(f"resuming from {checkpoint}" if checkpoint else "no checkpoint yet: starting from the beginning")
    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_state()

    final = run_dir / "final"
    if trainer.is_world_process_zero():
        export_model(trainer.model, tok, final, run_meta=meta, step=trainer.state.global_step)
        meta.update(finished=dt.datetime.now().isoformat(timespec="seconds"),
                    final_step=trainer.state.global_step, train_metrics=result.metrics)
        (run_dir / RUN_FILE).write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        log(f"exported {final}")
    trainer.accelerator.wait_for_everyone()
    tracker.close()
    return final


# ---------------------------------------------------------------------------------------------------
# Export


def export_model(model, tok, out: str | Path, *, run_meta: dict, step: int | None) -> Path:
    """Save a BF16 HF model + tokenizer whose generation config stops at the end-of-response token."""
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = model.to(torch.bfloat16)
    model.config.use_cache = True
    gen = model.generation_config
    eos = gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id]
    gen.eos_token_id = list(dict.fromkeys([run_meta["end_token_id"]] + [e for e in eos if e is not None]))
    if gen.pad_token_id is None:
        gen.pad_token_id = tok.pad_token_id
    model.save_pretrained(out)
    tok.save_pretrained(out)
    info = {
        "run": run_meta["name"],
        "step": step,
        "base_model": run_meta["model"],
        "chat_template_kwargs": run_meta["chat_template_kwargs"],
        "end_token": run_meta["end_token"],
        "config_hash": run_meta["config_hash"],
        "cache_key": run_meta["cache"]["key"],
        "git_commit": run_meta.get("git_commit"),
    }
    (out / EXPORT_META).write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return out


def export_checkpoint(checkpoint: str | Path, out: str | Path) -> Path:
    """Export a Trainer checkpoint (``<run>/checkpoints/checkpoint-N``) for inference."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint = Path(checkpoint)
    run_meta = json.loads((checkpoint.parent.parent / RUN_FILE).read_text())
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(checkpoint)
    step = int(checkpoint.name.rsplit("-", 1)[-1]) if checkpoint.name.startswith("checkpoint-") else None
    return export_model(model, tok, out, run_meta=run_meta, step=step)
