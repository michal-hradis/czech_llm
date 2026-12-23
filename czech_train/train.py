"""Full-parameter SFT with the transformers Trainer, and the HF inference export.

Precision: weights are loaded in FP32 (``model.dtype``) and ``training.bf16`` runs forward and backward
under BF16 autocast, so master weights, gradients and the fused AdamW state stay FP32.

Loss: the model's causal-LM loss is a sum over supervised (response) tokens divided by the number of
supervised tokens in the whole optimizer step: the Trainer counts them over all accumulated micro-batches
(``num_items_in_batch``) and, with ``average_tokens_across_devices`` (default), over all DDP ranks. Every
response token has the same weight whatever the batching.

Batching: ``data.packing`` concatenates whole examples without padding (``PACKED``); otherwise
``train_sampling_strategy`` ``group_by_length`` (padded length-grouped batches of a fixed size)
or ``batch_rebalance`` (fixed samples per optimizer step, micro-batch sizes balanced by padded cost
across accumulation steps and ranks), the Trainer's own samplers. All get the cached lengths and the
run seed, re-seeded per epoch so a resumed run sees the same order.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import platform
import subprocess
from pathlib import Path

import yaml

from .config import DEFAULTS, config_hash
from .data import (
    TRAIN,
    VALIDATION,
    TokenizedDataset,
    build_cache,
    load_tokenizer,
    make_collator,
    pinned,
    plan_statistics,
    save_tokenizer,
)

RUN_FILE = "run.json"
EXPORT_META = "czech_train.json"
PACKED = "packed"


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


def sampling_strategy(cfg: dict) -> str:
    return PACKED if cfg["data"]["packing"] else cfg["training"].get("train_sampling_strategy", "group_by_length")


def balance_tokens(indices: list[int], lengths: list[int], groups: int) -> list[list[int]]:
    """Split examples into ``groups`` non-empty groups of similar token counts, largest group first:
    longest example first, each into the group with the fewest tokens so far."""
    import heapq

    heap = [(0, g) for g in range(groups)]
    out: list[list[int]] = [[] for _ in range(groups)]
    for i in sorted(indices, key=lambda i: -lengths[i]):
        total, g = heap[0]
        out[g].append(i)
        heapq.heapreplace(heap, (total + lengths[i], g))
    return sorted(out, key=lambda g: -sum(lengths[i] for i in g))


def make_train_sampler(strategy: str, lengths: list[int], *, batch_size: int, grad_accum: int, world: int,
                       rank: int, seed: int, drop_last: bool = False):
    """A sampler with ``set_epoch``; for batch_rebalance it yields this rank's micro-batches."""
    from transformers.trainer_pt_utils import (
        BatchRebalanceSampler,
        LengthGroupedSampler,
        get_length_grouped_indices,
    )

    class PackedSampler(BatchRebalanceSampler):
        """The parent's steps (random examples, the same on all ranks), split by actual token counts.
        A subclass, because the Trainer recognises the parent as an already rank-aware batch sampler."""

        def _assign(self, indices, _lengths):
            groups = balance_tokens(indices, self.lengths, self.dp_size * self.grad_accum)
            # Ranks run micro-batches of neighbouring size at the same time.
            return [groups[r::self.dp_size] for r in range(self.dp_size)]

    if strategy in ("batch_rebalance", PACKED):
        cls = PackedSampler if strategy == PACKED else BatchRebalanceSampler
        return cls(lengths=lengths, effective_batch_size=batch_size * grad_accum * world, dp_size=world,
                   grad_accum=grad_accum, seed=seed, rank=rank, drop_last=drop_last)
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
    if strategy in ("batch_rebalance", PACKED):
        yield from sampler
        return
    order = list(sampler)
    for i in range(0, len(order), batch_size):
        yield order[i:i + batch_size]


def plan(cfg: dict, lengths: list[int], world: int = 1) -> dict:
    """Padding statistics and the largest micro-batch of epoch 0 over all ranks. Padded length-grouped
    batches have their largest one in every epoch; packed ones vary a little, so all epochs count."""
    t = cfg["training"]
    strategy = sampling_strategy(cfg)
    bs, ga = int(t["per_device_train_batch_size"]), int(t.get("gradient_accumulation_steps", 1))
    stats = []
    epochs = max(1, math.ceil(float(t.get("num_train_epochs", 1)))) if strategy == PACKED else 1
    for rank in range(world if strategy != "group_by_length" else 1):
        s = make_train_sampler(strategy, lengths, batch_size=bs, grad_accum=ga, world=world, rank=rank,
                               seed=cfg["seed"])
        for epoch in range(epochs):
            s.set_epoch(epoch)
            stats.append(plan_statistics(planned_micro_batches(s, strategy, bs), lengths, strategy == PACKED))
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


def make_trainer_class(strategy: str):
    from transformers import Trainer
    from transformers.trainer_pt_utils import LengthGroupedSampler
    from transformers.trainer_utils import EvalLoopOutput

    class StudentTrainer(Trainer):
        def _get_train_sampler(self, train_dataset=None):
            ds = train_dataset if train_dataset is not None else self.train_dataset
            a = self.args
            return make_train_sampler(
                strategy, ds.lengths, batch_size=a.per_device_train_batch_size,
                grad_accum=a.gradient_accumulation_steps, world=max(1, a.world_size),
                rank=a.process_index if a.world_size > 1 else 0,
                seed=a.data_seed if a.data_seed is not None else a.seed, drop_last=a.dataloader_drop_last)

        def get_eval_dataloader(self, eval_dataset=None):
            """Length-grouped batches dealt to the ranks, each example exactly once. Not prepared by
            Accelerate, which repeats examples to give all ranks equally many batches; ranks may differ here,
            because evaluation runs the unwrapped model and communicates only at the end."""
            import torch

            ds = eval_dataset if eval_dataset is not None else self.eval_dataset
            a = self.args
            order = list(LengthGroupedSampler(a.eval_batch_size, lengths=ds.lengths,
                                              generator=torch.Generator().manual_seed(a.seed)))
            batches = [order[i:i + a.eval_batch_size] for i in range(0, len(order), a.eval_batch_size)]
            return torch.utils.data.DataLoader(
                ds, batch_sampler=batches[a.process_index::max(1, a.world_size)], collate_fn=self.data_collator,
                num_workers=a.dataloader_num_workers, pin_memory=a.dataloader_pin_memory)

        def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None,
                            metric_key_prefix="eval"):
            """Mean loss per supervised token over all ranks, for ``get_eval_dataloader``. The Trainer's own loop averages batch means, which makes
            the value depend on the evaluation batch size and layout."""
            import torch

            model = self.model  # never the DDP wrapper: ranks can have different numbers of batches
            model.eval()
            total = torch.zeros(2, dtype=torch.float64, device=self.args.device)  # loss sum, targets
            for inputs in dataloader:
                inputs = self._prepare_inputs(inputs)
                with torch.no_grad(), self.compute_loss_context_manager():
                    loss = model(**inputs, num_items_in_batch=torch.ones((), device=self.args.device)).loss
                own = (inputs["shift_labels"] if "shift_labels" in inputs else inputs["labels"][:, 1:]).ne(-100).sum()
                total += torch.stack([loss.double(), own.double()])
                self.callback_handler.on_prediction_step(self.args, self.state, self.control)
            total = self.accelerator.reduce(total, reduction="sum")
            return EvalLoopOutput(predictions=None, label_ids=None, num_samples=len(dataloader.dataset),
                                  metrics={f"{metric_key_prefix}_loss": (total[0] / total[1]).item()})

    return StudentTrainer


def load_model(cfg: dict, revision: str):
    import inspect

    import torch
    from transformers import AutoModelForCausalLM

    m = cfg["model"]
    model = AutoModelForCausalLM.from_pretrained(
        m["name"], **({} if revision == "local" else {"revision": revision}),  # the resolved commit
        dtype=getattr(torch, m["dtype"]), attn_implementation=m["attn_implementation"],
        use_kernels=bool(m["use_kernels"]))
    if m["supervised_logits_only"]:
        if "logits_to_keep" not in inspect.signature(model.forward).parameters:
            raise SystemExit(f"{type(model).__name__} has no logits_to_keep: set model.supervised_logits_only=false")
        if m["loss_chunk_tokens"] is not None:
            chunked_loss(model, m["loss_chunk_tokens"])
        _return_loss_only(model)
    elif m["loss_chunk_tokens"] is not None:
        raise SystemExit("model.loss_chunk_tokens needs model.supervised_logits_only")
    if m["activation_memory_budget"] is not None:
        if not m["compile_layers"]:
            raise SystemExit("model.activation_memory_budget needs model.compile_layers")
        import torch._functorch.config

        torch._functorch.config.activation_memory_budget = float(m["activation_memory_budget"])
    if m["compile_layers"]:
        # In place, so parameter names and checkpoints do not change. Layers share one compiled graph.
        for layer in model.get_decoder().layers:
            layer.compile(dynamic=True)
    return model


def check_packing_isolation(model, collator, dataset, bf16: bool) -> None:
    """Refuse to train if packed examples influence each other: replacing the first of two packed
    examples by other tokens must leave the loss of the second one bit-identical. Fails for attention
    without the block mask and for recurrent layers that ignore the example boundaries."""
    import torch

    order = sorted(range(len(dataset)), key=lambda i: dataset.lengths[i])
    first, second = dataset[order[len(order) // 2]], dataset[order[len(order) // 4]]
    device = next(model.parameters()).device
    ids = first["input_ids"]
    losses = []
    training = model.training
    model.eval()
    for prompt in (ids, ids[::-1]):
        features = [{"input_ids": prompt, "labels": [-100] * len(ids)}, second]
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in collator(features).items()}
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16, enabled=bf16), \
                torch.compiler.set_stance("force_eager"):
            losses.append(model(**batch).loss.item())
    model.train(training)
    if losses[0] != losses[1]:
        raise SystemExit(f"data.packing is not safe for {type(model).__name__} with this configuration: a packed "
                         f"example changes the loss of the next one ({losses[0]:.6f} vs {losses[1]:.6f})")


# Architectures whose causal-LM forward is decoder -> lm_head -> ForCausalLMLoss, with nothing in between (no
# logit soft-capping or scaling, as in Gemma), so the chunked loss equals theirs; checked by the CPU tests.
CHUNKED_LOSS_MODEL_TYPES = {"qwen3"}


def chunked_loss(model, chunk: int) -> None:
    """Replace the loss of a training/evaluation forward (one with labels) by a chunked cross-entropy over
    the supervised positions: each chunk of ``chunk`` positions is projected onto the vocabulary and its
    summed loss computed under activation checkpointing, so only one chunk's logits exist at a time, in the
    forward and in the backward pass. Same reduction as transformers' ForCausalLMLoss (FP32 logits, sum
    divided by ``num_items_in_batch``, else the mean); costs one more projection of the supervised positions.
    Forwards without labels (generation) are unchanged, and so are parameter names."""
    import functools

    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.modeling_utils import slice_logits_to_keep

    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk <= 0:
        raise SystemExit(f"model.loss_chunk_tokens must be a positive integer or null, not {chunk!r}")
    model_type = getattr(model.config, "model_type", None)
    if model_type not in CHUNKED_LOSS_MODEL_TYPES:
        raise SystemExit(f"model.loss_chunk_tokens is verified only for {sorted(CHUNKED_LOSS_MODEL_TYPES)}, "
                         f"not {model_type!r}: its forward may change the logits before the loss (e.g. "
                         f"soft-capping); set it to null")
    forward, decoder, head = model.forward, model.get_decoder(), model.get_output_embeddings()

    def chunk_loss(h, y):
        return torch.nn.functional.cross_entropy(head(h).float(), y, ignore_index=-100, reduction="sum")

    @functools.wraps(forward)
    def chunked(*args, labels=None, shift_labels=None, logits_to_keep=0, num_items_in_batch=None, **kwargs):
        if labels is None:
            return forward(*args, logits_to_keep=logits_to_keep, **kwargs)
        hidden = slice_logits_to_keep(decoder(*args, **kwargs).last_hidden_state, logits_to_keep)
        if shift_labels is None:
            shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        hidden, targets = hidden.reshape(-1, hidden.shape[-1]), shift_labels.reshape(-1).to(hidden.device)
        if hidden.shape[0] != targets.shape[0]:
            raise ValueError(f"{hidden.shape[0]} kept positions but {targets.shape[0]} targets")
        loss = sum(checkpoint(chunk_loss, hidden[i:i + chunk], targets[i:i + chunk], use_reentrant=False)
                   for i in range(0, targets.shape[0], chunk))
        if not torch.is_tensor(loss):  # no position kept
            loss = hidden.sum() * 0.0
        if num_items_in_batch is not None:
            loss = loss / (num_items_in_batch.to(loss.device) if torch.is_tensor(num_items_in_batch)
                           else num_items_in_batch)
        else:
            loss = loss / targets.ne(-100).sum().clamp(min=1)
        return CausalLMOutputWithPast(loss=loss)

    model.forward = chunked


def _return_loss_only(model) -> None:
    """Drop the logits from the output when there is a loss: nothing reads them, and Accelerate would
    copy them to FP32."""
    import functools

    forward = model.forward

    @functools.wraps(forward)
    def loss_only(*args, **kwargs):
        out = forward(*args, **kwargs)
        return type(out)(loss=out.loss) if out.loss is not None else out

    model.forward = loss_only


# ---------------------------------------------------------------------------------------------------
# Training


# Config keys added after runs were started, whose defaults leave training unchanged.
ADDED_KEYS = (("model", "loss_chunk_tokens"), ("model", "activation_memory_budget"))


def _check_run_dir(cfg: dict, run_dir: Path, resume: bool, allow_change: bool) -> None:
    stored_path = run_dir / "config.yaml"
    if not stored_path.exists():
        if resume:
            raise SystemExit(f"--resume: no run in {run_dir}")
        return
    if not resume:
        raise SystemExit(f"run {run_dir} exists: pass --resume to continue it, or choose another name")
    stored = yaml.safe_load(stored_path.read_text())
    for section, key in ADDED_KEYS:  # older runs: a key added since then counts as its default
        if isinstance(stored.get(section), dict):
            stored[section].setdefault(key, DEFAULTS[section][key])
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


def cap_gpu_memory(memory_gib: float | None) -> None:
    """Caps what PyTorch's allocator may take on this process's GPU, e.g. on a card shared with other
    processes. An allocation beyond the cap raises an out-of-memory error instead of taking more. The CUDA
    context (about 0.5 GiB) comes on top."""
    import torch

    if memory_gib:
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        if memory_gib * 2**30 > total:
            raise SystemExit(f"--memory-gib {memory_gib} exceeds the GPU's {total / 2**30:.1f} GiB")
        torch.cuda.set_per_process_memory_fraction(memory_gib * 2**30 / total)


def train(cfg: dict, *, resume: bool = False, allow_config_change: bool = False, memory_gib: float | None = None,
          log=print) -> Path:
    import torch
    from accelerate import PartialState
    from transformers import TrainingArguments

    from .data import detect_end_token, resolve_revision
    from .tracking import Tracker, memory_callback, trainer_callback

    state = PartialState()
    if not state.is_main_process:
        log = lambda *a, **k: None
    cap_gpu_memory(memory_gib)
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
    tok = load_tokenizer(model_cfg["name"], pinned(revision), cfg["data"]["chat_template"])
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
        "memory_limit_gib": memory_gib,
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

    model = load_model(cfg, revision)
    trainer = make_trainer_class(sampling_strategy(cfg))(
        model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=make_collator(cfg, pad_id), processing_class=tok,
        callbacks=[memory_callback()] + ([trainer_callback(tracker)] if tracker.enabled else []))

    if cfg["data"]["packing"]:
        check_packing_isolation(trainer.model, trainer.data_collator, train_ds, args.bf16)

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
    save_tokenizer(tok, run_meta["model"], out)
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
    from transformers import AutoModelForCausalLM

    checkpoint = Path(checkpoint)
    run_meta = json.loads((checkpoint.parent.parent / RUN_FILE).read_text())
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    # The checkpoint's own tokenizer went through save_pretrained; only its chat template is needed.
    base = run_meta["model"]
    template = checkpoint / "chat_template.jinja"
    tok = load_tokenizer(base["name"], pinned(base["revision"]), str(template.resolve()) if template.exists() else None)
    step = int(checkpoint.name.rsplit("-", 1)[-1]) if checkpoint.name.startswith("checkpoint-") else None
    return export_model(model, tok, out, run_meta=run_meta, step=step)
