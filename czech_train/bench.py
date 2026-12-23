"""Training throughput of a config (#62), measured through the real Trainer: same data, samplers, loss,
optimizer and DDP as ``train``, without evaluation, checkpoints or export.

Token counts come from the sampler's plan, so they are exact and cost nothing during the run. Time is
taken between synchronised step ends, after ``warmup`` steps (which include compilation). During the
warm-up the planned micro-batches with the most tokens and with the most supervised tokens are run once,
so the measured peak covers both extremes. It is the peak of training steps: evaluation, checkpoints and
export are not included."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import threading
import time
from itertools import islice
from pathlib import Path

from .data import TRAIN, TokenizedDataset, build_cache, make_collator, plan_statistics


def _version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


class _GpuMonitor:
    """Mean utilisation and power of this process's GPU, sampled with nvidia-smi."""

    def __init__(self):
        import torch

        self.uuid = f"GPU-{torch.cuda.get_device_properties(torch.cuda.current_device()).uuid}"
        self.samples: list[tuple[float, float]] = []
        self.active = threading.Event()
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self.stop.wait(1.0):
            if self.active.is_set():
                out = subprocess.run(["nvidia-smi", f"--id={self.uuid}", "--format=csv,noheader,nounits",
                                      "--query-gpu=utilization.gpu,power.draw"], capture_output=True, text=True)
                try:
                    self.samples.append(tuple(float(x) for x in out.stdout.split(",")))
                except ValueError:
                    return

    def means(self) -> tuple[float | None, float | None]:
        if not self.samples:
            return None, None
        return tuple(round(sum(s[k] for s in self.samples) / len(self.samples), 1) for k in (0, 1))


def measured_counts(cfg: dict, ds, world: int, warmup: int, steps: int) -> dict:
    """Exact example and token counts of the measured steps, over all ranks."""
    from .train import PACKED, make_train_sampler, planned_micro_batches, sampling_strategy

    t, strategy = cfg["training"], sampling_strategy(cfg)
    bs, ga = int(t["per_device_train_batch_size"]), int(t["gradient_accumulation_steps"])
    per_rank = strategy != "group_by_length"
    out = {"examples": 0, "tokens": 0, "response_tokens": 0, "padded_tokens": 0}
    for rank in range(world if per_rank else 1):
        s = make_train_sampler(strategy, ds.lengths, batch_size=bs, grad_accum=ga, world=world, rank=rank,
                               seed=cfg["seed"])
        s.set_epoch(0)
        # group_by_length: Accelerate deals consecutive micro-batches to the ranks.
        k = ga if per_rank else ga * world
        batches = list(islice(planned_micro_batches(s, strategy, bs), warmup * k, (warmup + steps) * k))
        stats = plan_statistics(batches, ds.lengths, strategy == PACKED)
        out["tokens"] += stats["real_tokens"]
        out["padded_tokens"] += stats["padded_tokens"]
        out["examples"] += sum(map(len, batches))
        out["response_tokens"] += sum(ds.lengths[i] - int(ds.index[i][2]) for b in batches for i in b)
    return out


def extreme_micro_batches(cfg: dict, ds, world: int, rank: int) -> list[list[int]]:
    """This rank's micro-batches with the most input tokens (padding included) and with the most supervised
    tokens (they size the logits), over all planned epochs."""
    from .train import PACKED, make_train_sampler, planned_micro_batches, sampling_strategy

    t, strategy = cfg["training"], sampling_strategy(cfg)
    bs = int(t["per_device_train_batch_size"])
    s = make_train_sampler(strategy, ds.lengths, batch_size=bs, grad_accum=int(t["gradient_accumulation_steps"]),
                           world=world, rank=rank, seed=cfg["seed"])
    targets = (ds.index[:, 1] - ds.index[:, 2]).tolist()
    best: list[tuple[int, list[int]]] = [(-1, []), (-1, [])]
    for epoch in range(max(1, math.ceil(float(t.get("num_train_epochs", 1))))):
        s.set_epoch(epoch)
        for batch in planned_micro_batches(s, strategy, bs):
            n = [ds.lengths[i] for i in batch]
            sizes = (sum(n) if strategy == PACKED else max(n) * len(n), sum(targets[i] for i in batch))
            best = [(size, batch) if size > b[0] else b for size, b in zip(sizes, best)]
    return [b for _, b in best]


def bench(cfg: dict, *, steps: int = 60, warmup: int = 15, memory_gib: float | None = None, log=print) -> dict:
    import torch
    from accelerate import PartialState
    from transformers import TrainerCallback, TrainingArguments

    from .data import load_tokenizer, pinned, resolve_revision
    from .tracking import Tracker
    from .train import _git_commit, cap_gpu_memory, check_packing_isolation, load_model, make_trainer_class, plan, sampling_strategy

    state = PartialState()
    if not state.is_main_process:
        log = lambda *a, **k: None
    cap_gpu_memory(memory_gib)  # a shared card, or emulating a smaller one

    out_dir = Path(cfg["output_root"]).parent / "bench" / cfg["name"]
    if (out_dir / "bench.json").exists():
        raise SystemExit(f"benchmark {out_dir} exists: choose another name (--set name=...)")
    state.wait_for_everyone()

    with state.main_process_first():
        cache = build_cache(cfg, log=log)
    ds = TokenizedDataset(cache, TRAIN)
    epoch_plan = plan(cfg, ds.lengths, state.num_processes)
    if warmup + steps > epoch_plan["steps_per_epoch"]:
        raise SystemExit(f"warm-up + measured steps ({warmup + steps}) exceed one epoch "
                         f"({epoch_plan['steps_per_epoch']} steps); token counts cover the first epoch only")
    targs = {**cfg["training"], "max_steps": warmup + steps, "eval_strategy": "no", "eval_on_start": False,
             "save_strategy": "no", "logging_steps": 10}
    args = TrainingArguments(output_dir=str(out_dir), seed=cfg["seed"], data_seed=cfg["seed"], **targs)
    revision = resolve_revision(cfg["model"]["name"], cfg["model"]["revision"])
    tok = load_tokenizer(cfg["model"]["name"], pinned(revision), cfg["data"]["chat_template"])
    model = load_model(cfg, revision)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != sum(p.numel() for p in model.parameters()):
        raise SystemExit("some parameters are frozen")

    monitor = _GpuMonitor()
    marks: dict = {}

    class Clock(TrainerCallback):
        def on_train_begin(self, *a, **k):
            marks["begin"] = time.perf_counter()

        def on_step_end(self, args, st, control, **k):
            if st.global_step == 1:  # the optimizer state exists by now
                for extreme in extremes:
                    batch = trainer._prepare_inputs(collator([ds[i] for i in extreme]))
                    with trainer.compute_loss_context_manager():
                        loss = trainer.model_wrapped(
                            **batch, num_items_in_batch=torch.ones((), device=args.device)).loss
                    trainer.accelerator.backward(loss)
                    trainer.model_wrapped.zero_grad()
            if st.global_step in (warmup, warmup + steps):
                torch.cuda.synchronize()
                marks[st.global_step] = time.perf_counter()
                (monitor.active.set if st.global_step == warmup else monitor.active.clear)()

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    collator = make_collator(cfg, pad_id)
    extremes = extreme_micro_batches(cfg, ds, max(1, args.world_size), args.process_index)
    trainer = make_trainer_class(sampling_strategy(cfg))(
        model=model, args=args, train_dataset=ds, data_collator=collator, processing_class=tok,
        callbacks=[Clock()])
    if cfg["data"]["packing"]:
        check_packing_isolation(trainer.model, collator, ds, args.bf16)
    trainer.train()
    monitor.stop.set()

    world = max(1, args.world_size)
    seconds = marks[warmup + steps] - marks[warmup]
    n = measured_counts(cfg, ds, world, warmup, steps)
    peak = torch.tensor(float(torch.cuda.max_memory_allocated()), device=args.device)
    reserved = torch.tensor(float(torch.cuda.max_memory_reserved()), device=args.device)
    peak, reserved = (float(trainer.accelerator.gather(x).max()) / 2**30 for x in (peak, reserved))
    util, power = monitor.means()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    result = {
        "name": cfg["name"], "gpu": torch.cuda.get_device_name(), "world_size": world,
        "steps": steps, "seconds": round(seconds, 2),
        "tokens_per_s": round(n["tokens"] / seconds), "response_tokens_per_s": round(n["response_tokens"] / seconds),
        "examples_per_s": round(n["examples"] / seconds, 1), "step_ms": round(1000 * seconds / steps, 1),
        "padding_efficiency": round(n["tokens"] / n["padded_tokens"], 3),
        "peak_allocated_gib": round(peak, 1), "peak_reserved_gib": round(reserved, 1),
        # Allocations that had to free cached blocks first (near the cap): each synchronises the GPU.
        "alloc_retries": int(torch.cuda.memory_stats().get("num_alloc_retries", 0)),
        "gpu_utilization": util, "power_w": power,
        "warmup_seconds": round(marks[warmup] - marks["begin"], 1),
        "epoch_hours": round(sum(ds.lengths) / (n["tokens"] / seconds) / 3600, 3),
        "loss": [round(float(x), 4) for x in losses],
        "max_tokens_per_micro_batch": epoch_plan["max_padded_tokens_per_micro_batch"],
        "samples_per_step": epoch_plan["samples_per_step"], "trainable_parameters": trainable,
        "memory_limit_gib": memory_gib, "git_commit": _git_commit(),
        "model": {"name": cfg["model"]["name"], "revision": revision},
        "cache_key": json.loads((cache / "stats.json").read_text())["key"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                     **{p: _version(p) for p in ("transformers", "accelerate", "kernels")}},
    }
    if state.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bench.json").write_text(json.dumps({"result": result, "config": cfg}, indent=1, default=str))
        tracker = Tracker.start(cfg, out_dir, main_process=True, task_type="testing", name=f"bench-{cfg['name']}",
                                log=log)
        tracker.configuration("config", cfg)
        tracker.configuration("result", result)
        for key, value in result.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                tracker.single(key, value)
        tracker.close(timeout=60, log=log)
        log(json.dumps(result))
    return result
