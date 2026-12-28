"""Dataset adapter: training exports (#24) -> tokenised examples with response-only labels.

An example is the export's ``messages``; the last message is the assistant target. Earlier messages
(a system message, earlier user and assistant turns of a multi-turn example, #138) are all prompt:
only the last assistant turn is supervised. It is encoded the
way inference sees it: the prompt is the chat template applied to the earlier messages with the
generation prompt (``add_generation_prompt=True``), the response is what the template appends for the
assistant message, cut at its end token and closed with the end-of-response token (the model's EOS). The prompt is tokenised
on its own and the response as its continuation, so the training prompt is token-for-token the prompt the served model gets. Loss is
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

from czech_gen.heldout import compositions as heldout_compositions

CACHE_VERSION = 4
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


def pinned(revision: str) -> str | None:
    """The revision to load with: the resolved commit hash, so a moving branch cannot change mid-run."""
    return None if revision == "local" else revision


def resolve_template(chat_template: str | Path) -> Path:
    """A relative `data.chat_template` (the presets: `configs/training/templates/...`) is looked up
    in the working directory, then in the checkout this package runs from. Only the template's
    content enters the cache key and the export."""
    path = Path(chat_template)
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, Path(__file__).resolve().parent.parent / path]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"chat template {chat_template} not found in {' or '.join(str(c.parent) for c in candidates)}")


def load_tokenizer(name: str, revision: str | None, chat_template: str | None = None):
    from transformers import AutoTokenizer

    kwargs = {} if Path(name).is_dir() else {"revision": revision}
    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    if chat_template:
        tok.chat_template = resolve_template(chat_template).read_text()
    if not tok.chat_template:
        raise ValueError(f"{name} has no chat template; set data.chat_template")
    return tok


def save_tokenizer(tok, model: dict, out: Path) -> None:
    """Save the tokenizer for inference with the original files of ``model`` ({name, revision}) and the
    chat template of ``tok``. ``save_pretrained`` alone can change the tokenisation (EuroLLM)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from transformers import AutoTokenizer

    tok.save_pretrained(out)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"):
        if model["revision"] == "local":
            source = Path(model["name"]) / name
        else:
            try:
                source = Path(hf_hub_download(model["name"], name, revision=model["revision"]))
            except EntryNotFoundError:
                continue
        if source.exists():
            shutil.copyfile(source, out / name)
    (out / "chat_template.jinja").write_text(tok.chat_template)
    probe = tok.apply_chat_template([{"role": "user", "content": "Příliš žluťoučký\nkůň, 1945."}], tokenize=False,
                                    add_generation_prompt=True)
    saved = AutoTokenizer.from_pretrained(out)
    if (saved.chat_template != tok.chat_template
            or saved(probe, add_special_tokens=False)["input_ids"] != tok(probe, add_special_tokens=False)["input_ids"]):
        raise RuntimeError(f"the tokenizer saved to {out} does not tokenise like the one used for training")


def detect_end_token(tok, template_kwargs: dict, configured: str | None = None) -> int:
    """The end-of-response token id: the tokenizer's EOS (``eos``), a given token, or (None) the last
    special token the template puts after a probe response."""
    if configured == "eos":
        if tok.eos_token_id is None:
            raise ValueError("the tokenizer has no EOS token; set data.end_token")
        return tok.eos_token_id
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


def control_strings(tok) -> tuple[str, ...]:
    """Strings the tokenizer turns into control tokens: special tokens and those of the chat template."""
    return tuple(sorted(t.content for t in tok.added_tokens_decoder.values()
                        if len(t.content) > 1 and (t.special or t.content in (tok.chat_template or ""))))


def encode(messages: list[dict], tok, template_kwargs: dict, end_id: int,
           template_end: int | None = None, control: tuple[str, ...] = ()) -> tuple[list[int], int]:
    """Return (input_ids, prompt_length) for one conversation; raise EncodeError if unusable.

    The response is cut at ``template_end``, the template's end token (default: ``end_id``), and ends
    with ``end_id`` instead. A text containing one of the ``control`` strings is refused: it would be read
    as chat structure or as the end of the answer."""
    template_end = end_id if template_end is None else template_end
    if not messages or messages[-1].get("role") != "assistant":
        raise EncodeError("no_assistant_target")
    # An empty string is a legitimate answer (nothing to extract, nothing to change: #24) and is
    # trained as the end token alone; a missing or non-string content is a broken example.
    if not isinstance(messages[-1].get("content"), str):
        raise EncodeError("invalid_target", "the assistant content is missing or not a string")
    if any(c in str(m.get("content")) for m in messages for c in control):
        raise EncodeError("control_token_in_text")
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, **template_kwargs)
    full = tok.apply_chat_template(messages, tokenize=False, **template_kwargs)
    if not full.startswith(prompt):
        raise EncodeError("template_prefix", "the rendered conversation does not start with the prompt")
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    # In context, as the model continues the prompt: SentencePiece-style tokenizers (EuroLLM) would start a
    # separately tokenised response with a spurious space. Separately only if a token spans the border.
    response_ids = tok(full, add_special_tokens=False)["input_ids"]
    if response_ids[:len(prompt_ids)] == prompt_ids:
        response_ids = response_ids[len(prompt_ids):]
    else:
        response_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    if template_end not in response_ids:
        raise EncodeError("no_end_token")
    response_ids = response_ids[: response_ids.index(template_end)] + [end_id]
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


STRADDLE = "split_straddle"


def assign_split(row: dict, fraction: float, seed: int) -> int | str:
    """TRAIN or VALIDATION by source: each source key (a connected document component when the export
    gives one) is assigned to a partition by a seeded hash; an example whose sources fall in both
    partitions belongs to neither and is dropped (``split_straddle``). So no source key is ever in both
    splits."""
    if fraction <= 0:
        return TRAIN
    held = {_unit_hash(k, seed) < fraction for k in source_keys(row)}
    if len(held) > 1:
        return STRADDLE
    return VALIDATION if held.pop() else TRAIN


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


def _init_worker(name, revision, chat_template, template_kwargs, end_id, template_end):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tok = load_tokenizer(name, revision, chat_template)
    _WORKER.update(tok=tok, kw=template_kwargs, end=end_id, template_end=template_end, control=control_strings(tok))


def _encode_chunk(rows: list[dict]) -> list:
    out = []
    for messages in rows:
        try:
            out.append(encode(messages, _WORKER["tok"], _WORKER["kw"], _WORKER["end"], _WORKER["template_end"],
                              _WORKER["control"]))
        except EncodeError as e:
            out.append(e.reason)
    return out


def _read_rows(paths: list, split: int | None, fraction: float, seed: int):
    """Yield (messages, split or drop reason, task id, source keys)."""
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                task = (row.get("meta") or {}).get("task_id", "?")
                # a combined request (#138) shows several records: every part's task counts
                parts = ((row.get("meta") or {}).get("structure") or {}).get("parts") or []
                for t in [task, *(x.get("task_id") for x in parts)]:
                    if t in heldout_compositions():
                        raise ValueError(f"{path}: an example of the held-out composition {t} "
                                         "(variation.yaml#heldout): never training data")
                s = split if split is not None else assign_split(row, fraction, seed)
                yield row["messages"], s, task, source_keys(row)


def split_rows(train_paths: list, validation_paths: list, fraction: float, seed: int) -> tuple[list, Counter]:
    """Usable input rows as (messages, split, task, source keys, row number), and drop counts.

    Splits are source-disjoint. With ``val_fraction`` see ``assign_split``; with explicit validation
    exports, training examples sharing a source key with any validation example are dropped
    (``validation_overlap``)."""
    if validation_paths:
        val = list(_read_rows(validation_paths, VALIDATION, 0.0, seed))
        held = {k for r in val for k in r[3]}
        train = [r if held.isdisjoint(r[3]) else (*r[:1], "validation_overlap", *r[2:])
                 for r in _read_rows(train_paths, TRAIN, 0.0, seed)]
        rows = train + val
    else:
        rows = list(_read_rows(train_paths, None, fraction, seed))
    dropped = Counter(r[1] for r in rows if isinstance(r[1], str))
    rows = [(*r, n) for n, r in enumerate(rows)]  # n: input row number (train exports, then validation)
    return [r for r in rows if not isinstance(r[1], str)], dropped


def source_overlap(rows: list) -> dict:
    """Distinct source keys per split and their intersection (must be empty)."""
    keys = {TRAIN: set(), VALIDATION: set()}
    for r in rows:
        keys[r[1]].update(r[3])
    both = keys[TRAIN] & keys[VALIDATION]
    return {"train_sources": len(keys[TRAIN]), "validation_sources": len(keys[VALIDATION]),
            "shared_sources": len(both)}


def tokenizer_setup(cfg: dict) -> dict:
    """The tokenizer and encoding settings of a training config, as training encodes: the chat
    template, its kwargs and the configured end-of-response token come from `data`; the response
    is cut at the template's own end token (`template_end`) and ended with `end_id`. Shared with
    scripts/token_stats.py so the statistics follow the adapter."""
    name = cfg["model"]["name"]
    revision = resolve_revision(name, cfg["model"].get("revision"))
    template = cfg["data"].get("chat_template")
    tok = load_tokenizer(name, pinned(revision), template)
    kw = dict(cfg["data"].get("chat_template_kwargs") or {})
    return {"name": name, "revision": revision, "template": template, "tok": tok, "kwargs": kw,
            "end_id": detect_end_token(tok, kw, cfg["data"].get("end_token")),
            "template_end": detect_end_token(tok, kw)}


def build_cache(cfg: dict, *, num_proc: int | None = None, log=print) -> Path:
    """Tokenise the configured exports into the cache (if not already there); return its directory."""
    s = tokenizer_setup(cfg)
    name, revision, template, tok, kw = s["name"], s["revision"], s["template"], s["tok"], s["kwargs"]
    end_id, template_end = s["end_id"], s["template_end"]
    tok_fp = tokenizer_fingerprint(tok, kw, end_id)
    key, spec = cache_key(cfg, revision, tok_fp)
    root = Path(cfg["cache_root"])
    final = root / key
    if (final / "stats.json").exists():
        log(f"tokenised cache: {final} (reused)")
        return final

    data = cfg["data"]
    fraction, seed = spec["val_fraction"], cfg["seed"]
    rows, dropped = split_rows(data["train"], data["validation"], fraction, seed)
    overlap = source_overlap(rows)
    if overlap["shared_sources"]:  # cannot happen by construction; refuse rather than leak
        raise ValueError(f"train and validation share {overlap['shared_sources']} source keys")
    input_examples = len(rows) + sum(dropped.values())
    log(f"tokenising {len(rows)} examples with {name}@{revision[:12]} ...")

    num_proc = num_proc or min(16, os.cpu_count() or 1)
    chunk = 512
    chunks = [[r[0] for r in rows[i:i + chunk]] for i in range(0, len(rows), chunk)]
    if num_proc > 1 and len(chunks) > 1:
        import multiprocessing as mp

        with ProcessPoolExecutor(num_proc, mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(name, pinned(revision), template, kw, end_id, template_end)) as pool:
            encoded = [x for part in pool.map(_encode_chunk, chunks) for x in part]
    else:
        _WORKER.update(tok=tok, kw=kw, end=end_id, template_end=template_end, control=control_strings(tok))
        encoded = [x for part in map(_encode_chunk, chunks) for x in part]

    max_length = int(data["max_length"])
    tasks: list[str] = []
    task_index: dict[str, int] = {}
    tokens: list[np.ndarray] = []
    index = []
    offset = 0
    for (messages, split, task, _, row_number), result in zip(rows, encoded):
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
        index.append((offset, len(ids), prompt_len, split, task_index[task], row_number))
        offset += len(ids)
    if not index:
        raise ValueError(f"no usable examples (dropped: {dict(dropped)})")
    index_arr = np.asarray(index, dtype=np.int64)
    stats = summarise(index_arr, tasks)
    stats.update(input_examples=input_examples, dropped=dict(dropped), sources=overlap, key=key, spec=spec)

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
        per_task: dict = defaultdict(lambda: {"examples": 0, "tokens": 0, "response_tokens": 0,
                                              "empty_targets": 0})
        for (_, n, p, _, t, _) in rows.tolist():
            d = per_task[tasks[t]]
            d["examples"] += 1
            d["tokens"] += n
            d["response_tokens"] += n - p
            d["empty_targets"] += n - p == 1
        q = (lambda x, v=lengths: int(np.quantile(v, x))) if len(rows) else (lambda x: 0)
        out["splits"][label] = {
            "examples": len(rows),
            "tokens": int(lengths.sum()),
            "response_tokens": int(response.sum()),
            "empty_targets": int((response == 1).sum()),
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
        offset, length, prompt_len = self.index[i][:3]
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


class PackedCollator:
    """Concatenates a micro-batch into one row without padding.

    ``position_ids`` restart at every example; FlashAttention gets the example boundaries directly
    (``cu_seq_lens_*``), other implementations derive a block mask from the positions. The first token
    of an example is never a target, so no example predicts the next one."""

    def __call__(self, features: list[dict]) -> dict:
        import torch

        lengths = [len(f["input_ids"]) for f in features]
        labels = [t for f in features for t in [IGNORE, *f["labels"][1:]]]
        bounds = torch.tensor([0, *np.cumsum(lengths).tolist()], dtype=torch.int32)
        return {
            "input_ids": torch.tensor([[t for f in features for t in f["input_ids"]]], dtype=torch.long),
            "labels": torch.tensor([labels], dtype=torch.long),
            "position_ids": torch.cat([torch.arange(n) for n in lengths])[None],
            "cu_seq_lens_q": bounds, "cu_seq_lens_k": bounds,
            "max_length_q": max(lengths), "max_length_k": max(lengths),
            # The same boundaries for the convolutions of hybrid models (Qwen3.5).
            "seq_idx": torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32),
                                               torch.tensor(lengths))[None],
            # With a cache (the models' default) transformers does not build the block mask, and SDPA
            # would silently attend across examples.
            "use_cache": False,
        }


class SupervisedLogits:
    """Wraps a collator: logits only where the next token is a target (``logits_to_keep`` mask), with
    the matching flat ``shift_labels``. The Trainer counts the step's targets from ``shift_labels``."""

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features: list[dict]) -> dict:
        import torch

        batch = self.collator(features)
        shifted = torch.nn.functional.pad(batch["labels"], (0, 1), value=IGNORE)[:, 1:]
        keep = shifted != IGNORE
        return {**batch, "logits_to_keep": keep, "shift_labels": shifted[keep]}


def make_collator(cfg: dict, pad_id: int):
    collator = PackedCollator() if cfg["data"]["packing"] else Collator(pad_id)
    return SupervisedLogits(collator) if cfg["model"]["supervised_logits_only"] else collator


def plan_statistics(batches, lengths: list[int], packed: bool = False) -> dict:
    """Padding statistics of a planned epoch: micro-batches as lists of example indices."""
    real = padded = worst = 0
    count = 0
    for batch in batches:
        n = [lengths[i] for i in batch]
        size = sum(n) if packed else max(n) * len(n)
        real += sum(n)
        padded += size
        worst = max(worst, size)
        count += 1
    return {"micro_batches": count, "real_tokens": real, "padded_tokens": padded,
            "padding_efficiency": real / padded if padded else 1.0, "max_padded_tokens": worst}
