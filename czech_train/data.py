"""Dataset adapter: training exports (#24) -> tokenised examples with response-only labels.

An example is the export's ``messages``; the last message is the assistant target. It is encoded the
way inference sees it: the prompt is the chat template applied to the earlier messages with the
generation prompt (``add_generation_prompt=True``), the response is what the template appends for the
assistant message, cut after the end-of-response token. Prompt and response are tokenised separately
and concatenated, so the training prompt is token-for-token the prompt the served model gets. Loss is
on the response tokens only, the end token included; anything the template adds after the end token
(a newline) is not part of the example.

Tokenisation runs once and is cached under ``cache_root/<key>``; the key covers the export contents,
the tokenizer (model revision, chat template, template kwargs, end token), ``max_length`` and the
validation split, so any change rebuilds it. The cache is disposable: it can always be rebuilt.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CACHE_VERSION = 1
TRAIN, VALIDATION = 0, 1
IGNORE = -100


class EncodeError(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


# ---------------------------------------------------------------------------------------------------
# Model and tokenizer identity


def resolve_revision(name: str, revision: str | None) -> str:
    """The commit hash of a Hub model, or ``local`` for a local directory."""
    if Path(name).is_dir():
        return "local"
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(name, "config.json", revision=revision))
    return path.parent.name  # .../snapshots/<commit>/config.json


def load_tokenizer(name: str, revision: str | None):
    from transformers import AutoTokenizer

    kwargs = {} if Path(name).is_dir() else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    if not tok.chat_template:
        raise ValueError(f"{name} has no chat template; set one in the tokenizer before training")
    return tok


def detect_end_token(tok, template_kwargs: dict, configured: str | None = None) -> int:
    """The end-of-response token id: configured, or the last special token after a probe response."""
    if configured:
        ids = tok.convert_tokens_to_ids([configured])
        if ids[0] is None or ids[0] == tok.unk_token_id:
            raise ValueError(f"end token {configured!r} is not in the vocabulary")
        return ids[0]
    probe = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    prompt = tok.apply_chat_template(probe[:1], tokenize=False, add_generation_prompt=True, **template_kwargs)
    full = tok.apply_chat_template(probe, tokenize=False, **template_kwargs)
    if not full.startswith(prompt):
        raise ValueError("the chat template does not render a conversation as prompt + response")
    ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids) | {i for i, t in tok.added_tokens_decoder.items() if t.special}
    found = [i for i in ids if i in special]
    if not found:
        raise ValueError("no special token after the response; set data.end_token")
    return found[-1]


def tokenizer_fingerprint(tok, template_kwargs: dict, end_id: int) -> dict:
    return {
        "class": type(tok).__name__,
        "vocab_size": len(tok),
        "chat_template_sha": hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:16],
        "chat_template_kwargs": template_kwargs,
        "end_token": tok.convert_ids_to_tokens(end_id),
        "end_token_id": end_id,
    }


# ---------------------------------------------------------------------------------------------------
# Encoding


def encode(messages: list[dict], tok, template_kwargs: dict, end_id: int) -> tuple[list[int], int]:
    """Return (input_ids, prompt_length) for one conversation; raise EncodeError if unusable."""
    if not messages or messages[-1].get("role") != "assistant":
        raise EncodeError("no_assistant_target")
    if not str(messages[-1].get("content") or "").strip():
        raise EncodeError("empty_target")
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **template_kwargs)
    full = tok.apply_chat_template(messages, tokenize=False, **template_kwargs)
    if not full.startswith(prompt):
        raise EncodeError("template_prefix", "the rendered conversation does not start with the prompt")
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    if end_id not in response_ids:
        raise EncodeError("no_end_token")
    response_ids = response_ids[: response_ids.index(end_id) + 1]
    if len(response_ids) < 2:
        raise EncodeError("empty_target")
    return prompt_ids + response_ids, len(prompt_ids)


def labels_for(input_ids, prompt_length: int) -> list[int]:
    return [IGNORE] * prompt_length + list(input_ids[prompt_length:])


# ---------------------------------------------------------------------------------------------------
# Validation split by source document


def _unit_hash(text: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()[:15], 16) / 16**15


def source_keys(row: dict) -> list[str]:
    meta = row.get("meta") or {}
    keys = [s.get("component") or s.get("doc_id") for s in meta.get("sources") or []]
    keys = [k for k in keys if k]
    if keys:
        return keys
    if meta.get("record_id"):
        return [f"record:{meta['record_id']}"]
    return ["messages:" + hashlib.sha256(json.dumps(row.get("messages"), sort_keys=True).encode()).hexdigest()]


def is_validation(row: dict, fraction: float, seed: int) -> bool:
    """Held out if any source document is held out, so held-out documents never reach training."""
    return fraction > 0 and any(_unit_hash(k, seed) < fraction for k in source_keys(row))


# ---------------------------------------------------------------------------------------------------
# Cache


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(cfg: dict, revision: str, tok_fp: dict) -> tuple[str, dict]:
    data = cfg["data"]
    spec = {
        "version": CACHE_VERSION,
        "model": cfg["model"]["name"],
        "revision": revision,
        "tokenizer": tok_fp,
        "max_length": data["max_length"],
        "train": [{"path": str(p), "sha256": file_digest(p)} for p in data["train"]],
        "validation": [{"path": str(p), "sha256": file_digest(p)} for p in data["validation"]],
        "val_fraction": 0.0 if data["validation"] else float(data["val_fraction"]),
        "seed": cfg["seed"],
    }
    # Paths are recorded but only contents identify the cache.
    ident = {**spec, "train": [x["sha256"] for x in spec["train"]],
             "validation": [x["sha256"] for x in spec["validation"]]}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20], spec


_WORKER: dict = {}


def _init_worker(name, revision, template_kwargs, end_id):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _WORKER.update(tok=load_tokenizer(name, revision), kw=template_kwargs, end=end_id)


def _encode_chunk(rows: list[dict]) -> list:
    out = []
    for messages in rows:
        try:
            out.append(encode(messages, _WORKER["tok"], _WORKER["kw"], _WORKER["end"]))
        except EncodeError as e:
            out.append(e.reason)
    return out


def _read_rows(paths: list, split: int | None, fraction: float, seed: int):
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                s = split if split is not None else (VALIDATION if is_validation(row, fraction, seed) else TRAIN)
                yield row["messages"], s, (row.get("meta") or {}).get("task_id", "?")


def build_cache(cfg: dict, *, num_proc: int | None = None, log=print) -> Path:
    """Tokenise the configured exports into the cache (if not already there); return its directory."""
    name, rev_req = cfg["model"]["name"], cfg["model"]["revision"]
    revision = resolve_revision(name, rev_req)
    tok = load_tokenizer(name, rev_req)
    kw = dict(cfg["data"]["chat_template_kwargs"] or {})
    end_id = detect_end_token(tok, kw, cfg["data"]["end_token"])
    tok_fp = tokenizer_fingerprint(tok, kw, end_id)
    key, spec = cache_key(cfg, revision, tok_fp)
    root = Path(cfg["cache_root"])
    final = root / key
    if (final / "stats.json").exists():
        log(f"tokenised cache: {final} (reused)")
        return final

    data = cfg["data"]
    fraction, seed = spec["val_fraction"], cfg["seed"]
    rows = list(_read_rows(data["train"], None if not data["validation"] else TRAIN, fraction, seed))
    rows += list(_read_rows(data["validation"], VALIDATION, 0.0, seed))
    log(f"tokenising {len(rows)} examples with {name}@{revision[:12]} ...")

    num_proc = num_proc or min(16, os.cpu_count() or 1)
    chunk = 512
    chunks = [[r[0] for r in rows[i:i + chunk]] for i in range(0, len(rows), chunk)]
    if num_proc > 1 and len(chunks) > 1:
        import multiprocessing as mp

        with ProcessPoolExecutor(num_proc, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(name, rev_req, kw, end_id)) as pool:
            encoded = [x for part in pool.map(_encode_chunk, chunks) for x in part]
    else:
        _WORKER.update(tok=tok, kw=kw, end=end_id)
        encoded = [x for part in map(_encode_chunk, chunks) for x in part]

    max_length = int(data["max_length"])
    tasks: list[str] = []
    task_index: dict[str, int] = {}
    tokens: list[np.ndarray] = []
    index = []
    dropped: Counter = Counter()
    offset = 0
    for (messages, split, task), result in zip(rows, encoded):
        if isinstance(result, str):
            dropped[result] += 1
            continue
        ids, prompt_len = result
        if len(ids) > max_length:
            dropped["too_long"] += 1
            continue
        if task not in task_index:
            task_index[task] = len(tasks)
            tasks.append(task)
        tokens.append(np.asarray(ids, dtype=np.int32))
        index.append((offset, len(ids), prompt_len, split, task_index[task]))
        offset += len(ids)
    if not index:
        raise ValueError(f"no usable examples (dropped: {dict(dropped)})")
    index_arr = np.asarray(index, dtype=np.int64)
    stats = summarise(index_arr, tasks)
    stats.update(input_examples=len(rows), dropped=dict(dropped), key=key, spec=spec)

    tmp = root / f".{key}.tmp{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "tokens.npy", np.concatenate(tokens))
    np.save(tmp / "index.npy", index_arr)
    (tmp / "tasks.json").write_text(json.dumps(tasks, ensure_ascii=False))
    (tmp / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    try:
        tmp.rename(final)
    except OSError:  # another process finished first
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"tokenised cache: {final} ({stats['splits']['train']['examples']} train, "
        f"{stats['splits']['validation']['examples']} validation, dropped {dict(dropped)})")
    return final


def summarise(index: np.ndarray, tasks: list[str]) -> dict:
    out: dict = {"splits": {}}
    for split, label in ((TRAIN, "train"), (VALIDATION, "validation")):
        rows = index[index[:, 3] == split]
        lengths = rows[:, 1]
        response = rows[:, 1] - rows[:, 2]
        per_task: dict = defaultdict(lambda: {"examples": 0, "tokens": 0, "response_tokens": 0})
        for (_, n, p, _, t) in rows.tolist():
            d = per_task[tasks[t]]
            d["examples"] += 1
            d["tokens"] += n
            d["response_tokens"] += n - p
        q = (lambda x, v=lengths: int(np.quantile(v, x))) if len(rows) else (lambda x: 0)
        out["splits"][label] = {
            "examples": len(rows),
            "tokens": int(lengths.sum()),
            "response_tokens": int(response.sum()),
            "length": {"mean": float(lengths.mean()) if len(rows) else 0.0, "p50": q(0.5), "p90": q(0.9),
                       "p99": q(0.99), "max": int(lengths.max()) if len(rows) else 0},
            "tasks": dict(sorted(per_task.items())),
        }
    return out


# ---------------------------------------------------------------------------------------------------
# Torch side


class TokenizedDataset:
    """One split of a cache directory; items are dicts with ``input_ids`` and ``labels``."""

    def __init__(self, cache_dir: str | Path, split: int):
        cache_dir = Path(cache_dir)
        self.tokens = np.load(cache_dir / "tokens.npy", mmap_mode="r")
        index = np.load(cache_dir / "index.npy")
        self.index = index[index[:, 3] == split]
        self.tasks = json.loads((cache_dir / "tasks.json").read_text())
        self.lengths = self.index[:, 1].tolist()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        offset, length, prompt_len, _, _ = self.index[i]
        ids = self.tokens[offset:offset + length].tolist()
        return {"input_ids": ids, "labels": labels_for(ids, int(prompt_len))}


class Collator:
    """Right-pads a micro-batch; padding gets attention 0 and label -100."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        width = max(len(f["input_ids"]) for f in features)
        ids = torch.full((len(features), width), self.pad_id, dtype=torch.long)
        labels = torch.full((len(features), width), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(features), width), dtype=torch.long)
        for row, f in enumerate(features):
            n = len(f["input_ids"])
            ids[row, :n] = torch.as_tensor(f["input_ids"])
            labels[row, :n] = torch.as_tensor(f["labels"])
            mask[row, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def plan_statistics(batches, lengths: list[int]) -> dict:
    """Padding statistics of a planned epoch: micro-batches as lists of example indices."""
    real = padded = worst = 0
    count = 0
    for batch in batches:
        n = [lengths[i] for i in batch]
        real += sum(n)
        padded += max(n) * len(n)
        worst = max(worst, max(n) * len(n))
        count += 1
    return {"micro_batches": count, "real_tokens": real, "padded_tokens": padded,
            "padding_efficiency": real / padded if padded else 1.0, "max_padded_tokens": worst}
