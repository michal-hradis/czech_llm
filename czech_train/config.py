"""Run configuration: YAML file + defaults + ``--set key.path=value`` overrides.

The ``training`` section is passed unchanged to ``transformers.TrainingArguments``, so every Trainer
option is available without being re-declared here; only the defaults below are ours.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "name": None,
    "seed": 0,
    # Run outputs and the tokenisation cache. Training data contains restricted texts, and so do
    # models trained on it: both stay on the data filesystem and are never committed or uploaded.
    "output_root": "${CZECH_CORPUS_DATA}/training/runs",
    "cache_root": "${CZECH_CORPUS_DATA}/training/cache",
    "model": {
        "name": None,
        "revision": "main",
        "attn_implementation": "sdpa",
        # Weights and optimizer state stay FP32; `training.bf16` makes the forward/backward BF16.
        "dtype": "float32",
        # transformers >= 5 swaps in Hub kernels (e.g. Liger RMSNorm via Triton) unless told not to.
        # Off for the reference path; kernels are an explicit option measured in #62.
        "use_kernels": False,
        # Project only the supervised positions onto the vocabulary (same loss, far fewer logits).
        "supervised_logits_only": True,
        # Cross-entropy over the supervised positions in chunks of this many tokens, each chunk's logits
        # recomputed in the backward pass: the logits never exist for a whole micro-batch (24 GB GPUs).
        # null = one projection per micro-batch. Needs supervised_logits_only.
        "loss_chunk_tokens": None,
        # torch.compile each decoder layer (dynamic shapes): fused element-wise ops, less memory.
        "compile_layers": False,
        # With compile_layers: the share of a layer's activations torch.compile may keep for the backward
        # pass (torch._functorch.config.activation_memory_budget); it recomputes cheap operations such as
        # the FP32 norms and element-wise products for the rest. null = keep all (PyTorch's default, 1.0).
        "activation_memory_budget": None,
    },
    "data": {
        # Export files (#24, `czech-gen export`): chat `messages`, the last one the assistant target.
        # Several files are concatenated (e.g. one rendering per epoch, `epoch` = 0..E-1).
        # A row with `text` instead of `messages` is plain text (#137 replay: no chat template, loss on
        # every token). An entry may be {path, weight}: weight 2 trains each example twice per epoch,
        # 0.5 a seeded half of them (validation examples drawn from it are not weighted).
        "train": [],
        # Explicit validation exports; if empty, `val_fraction` of the source documents of `train`
        # are held out (all examples touching a held-out document go to validation).
        "validation": [],
        "val_fraction": 0.01,
        "max_length": 4096,
        # Passed to `apply_chat_template` for training and must be used at inference as well
        # (recorded in the export). Qwen3: {enable_thinking: false} for direct answers.
        "chat_template_kwargs": {},
        # Jinja file for base models whose tokenizer has no chat template (relative paths: from the
        # repository root), e.g. configs/training/templates/chatml.jinja. Saved with the export.
        "chat_template": None,
        # Token that ends every answer: trained on, and the stop token of the export. "eos" = the
        # tokenizer's own EOS, which a base model already knows as the end of a text; null = the last
        # special token of the chat template (e.g. <|im_end|>, untrained in base models); or a token.
        "end_token": "eos",
        # Padding-free micro-batches: whole examples concatenated, attention kept within each example.
        # Every optimizer step is per_device_train_batch_size x accumulation x GPUs random examples,
        # split into micro-batches of nearly equal token counts; `training.train_sampling_strategy`
        # is not used. Needs `model.attn_implementation: flash_attention_2` to be fast.
        "packing": False,
        # Fail before training if a planned micro-batch would exceed this many padded tokens.
        "max_tokens_per_device": None,
    },
    "training": {
        "bf16": True,
        "optim": "adamw_torch_fused",
        "learning_rate": 2.0e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.03,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "activation_checkpointing": False,
        "num_train_epochs": 2,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 4,
        # group_by_length: padded, length-grouped batches of a fixed size (the reference);
        # batch_rebalance: fixed samples per step, micro-batch sizes balanced by padded cost.
        "train_sampling_strategy": "group_by_length",
        "logging_steps": 10,
        "logging_first_step": True,
        "eval_strategy": "steps",
        "eval_on_start": True,
        "eval_steps": 500,
        "save_strategy": "steps",
        "save_steps": 1000,
        "save_total_limit": 3,
        "dataloader_num_workers": 2,
        "remove_unused_columns": False,
        "report_to": "none",
        "include_num_input_tokens_seen": "non_padding",
    },
    "clearml": {
        "enabled": True,
        "project": "czech_llm/students",
        "tags": [],
        # null = online if ClearML credentials are configured, otherwise offline.
        "offline": None,
    },
}

# Keys owned by the runner; setting them in `training` would bypass run directories and tracking.
RESERVED_TRAINING_KEYS = {"output_dir", "seed", "run_name", "resume_from_checkpoint"}

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# YAML 1.1 reads `1e-5` (no dot) as a string; numbers like that are meant as floats.
_EXP_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def _coerce(value):
    if isinstance(value, str) and _EXP_FLOAT.fullmatch(value):
        return float(value)
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, dict):
        return {k: _coerce(v) for k, v in value.items()}
    return value


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: dict, assignment: str) -> None:
    """Apply ``a.b.c=value``; the value is parsed as YAML (numbers, booleans, lists, null)."""
    if "=" not in assignment:
        raise ValueError(f"override {assignment!r} is not key=value")
    key, raw = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = yaml.safe_load(raw)


def expand_env(value):
    """Expand ``${VAR}`` in strings; an unset variable is an error, not an empty string."""
    if isinstance(value, str):
        def sub(m):
            if m.group(1) not in os.environ:
                raise ValueError(f"environment variable {m.group(1)} is not set (needed by {value!r})")
            return os.environ[m.group(1)]

        return _ENV.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


def load_config(path: str | Path | None, overrides: list[str] = ()) -> dict:
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    cfg = _merge(DEFAULTS, raw or {})
    for assignment in overrides:
        apply_override(cfg, assignment)
    cfg = _coerce(expand_env(cfg))
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for section in ("model", "data", "clearml"):
        extra = set(cfg[section]) - set(DEFAULTS[section])
        if extra:
            raise ValueError(f"unknown keys in {section}: {sorted(extra)}")
    if not cfg["name"]:
        raise ValueError("config needs a run `name`")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(cfg["name"])):
        raise ValueError(f"run name {cfg['name']!r} may contain only letters, digits, '.', '_' and '-'")
    if not cfg["model"]["name"]:
        raise ValueError("config needs `model.name`")
    for key in ("train", "validation"):
        if isinstance(cfg["data"][key], str):
            cfg["data"][key] = [cfg["data"][key]]
    if not cfg["data"]["train"]:
        raise ValueError("config needs at least one `data.train` export")
    train_files(cfg["data"]["train"])      # entries: a path or {path, weight}
    if not 0 <= float(cfg["data"]["val_fraction"]) < 1:
        raise ValueError("data.val_fraction must be in [0, 1)")
    reserved = RESERVED_TRAINING_KEYS & set(cfg["training"])
    if reserved:
        raise ValueError(f"training.{sorted(reserved)} are set by the runner, not the config")
    if cfg["training"].get("report_to") not in ("none", None, [], ["none"]):
        raise ValueError("training.report_to must stay 'none': ClearML reporting is done by czech_train "
                         "with model uploads disabled")
    hub = sorted(k for k in cfg["training"] if k == "push_to_hub" or k.startswith("hub_"))
    if hub:
        raise ValueError(f"training.{hub}: checkpoints and models are never uploaded; push_to_hub is "
                         "forced off")


def train_files(items) -> list[tuple[str, float]]:
    """``data.train`` as (path, weight): an entry is a path (weight 1) or ``{path, weight}``.

    A weight repeats the file's training examples: 2 trains each twice per epoch, 0.5 keeps a seeded
    half of them (see ``multiplicity``). Validation examples drawn from the file (``val_fraction``)
    are not weighted."""
    out = []
    for item in items:
        if isinstance(item, dict):
            extra = set(item) - {"path", "weight"}
            if extra or "path" not in item:
                raise ValueError(f"data.train entry {item}: needs `path`, may have `weight`, nothing else")
            w = item.get("weight", 1.0)
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not w > 0:
                raise ValueError(f"data.train entry {item}: weight must be a positive number")
            out.append((str(item["path"]), float(w)))
        else:
            out.append((str(item), 1.0))
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
