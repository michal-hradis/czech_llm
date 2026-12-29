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

from .config import train_files

CACHE_VERSION = 5  # 5: split units joined across dataset versions (#135)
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


def encode_text(text, tok, end_id: int, control: tuple[str, ...] = ()) -> tuple[list[int], int]:
    """Return (input_ids, prompt_length) for a plain-text record (``{"text": ...}``, #137 language-model
    replay): no chat template, the loss on every token of the text and on ``end_id`` after it.

    The text follows a document separator as in pretraining: the tokenizer's BOS token if it has one,
    otherwise ``end_id`` (Qwen's ``<|endoftext|>``). The separator is the one-token prompt, so it is
    never a target. A text containing a ``control`` string is refused, as in ``encode``."""
    if not isinstance(text, str) or not text.strip():
        raise EncodeError("invalid_text", "the text is missing, empty or not a string")
    if any(c in text for c in control):
        raise EncodeError("control_token_in_text")
    start = tok.bos_token_id if tok.bos_token_id is not None else end_id
    return [start, *tok(text, add_special_tokens=False)["input_ids"], end_id], 1


def encode_row(payload, tok, template_kwargs: dict, end_id: int, template_end: int | None = None,
               control: tuple[str, ...] = ()) -> tuple[list[int], int]:
    """``encode`` for a chat example (a ``messages`` list), ``encode_text`` for a plain-text record
    (a ``{"text": ...}`` payload, see ``row_payload``)."""
    if isinstance(payload, dict):
        return encode_text(payload.get("text"), tok, end_id, control)
    return encode(payload, tok, template_kwargs, end_id, template_end, control)


def row_payload(row: dict, where: str | Path = ""):
    """What an export row trains on: its chat ``messages``, or ``{"text": ...}`` for a plain-text
    record. A row has exactly one of the two."""
    if ("messages" in row) == ("text" in row):
        raise ValueError(f"{where}: an example needs either `messages` (chat) or `text` (plain text), "
                         "not both or neither")
    return row["messages"] if "messages" in row else {"text": row["text"]}


def labels_for(input_ids, prompt_length: int) -> list[int]:
    return [IGNORE] * prompt_length + list(input_ids[prompt_length:])


# ---------------------------------------------------------------------------------------------------
# Validation split by source document


def _unit_hash(text: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()[:15], 16) / 16**15


BASE_PREFIX = "base:"


def unit_key(source: dict) -> str | None:
    """The split key of one source: its connected document component, without the ``base:`` prefix
    that a later dataset version puts on a component carried over from the previous version
    (v0.3 names a carried v0.2 component ``base:<component>``). An export may give the normalised
    key itself as ``unit``."""
    k = source.get("unit") or source.get("component") or source.get("doc_id")
    return k.removeprefix(BASE_PREFIX) if k else None


def source_keys(row: dict) -> list[str]:
    meta = row.get("meta") or {}
    keys = [unit_key(s) for s in meta.get("sources") or []]
    keys = [k for k in keys if k]
    if keys:
        return keys
    if meta.get("record_id"):
        return [f"record:{meta['record_id']}"]
    return ["messages:" + hashlib.sha256(json.dumps(row.get("messages"), sort_keys=True).encode()).hexdigest()]


def source_docs(row: dict) -> list[str]:
    return [s["doc_id"] for s in (row.get("meta") or {}).get("sources") or [] if s.get("doc_id")]


STRADDLE = "split_straddle"


def assign_split(row: dict, fraction: float, seed: int) -> int | str:
    """TRAIN or VALIDATION by source: each source key (a connected document component when the export
    gives one) is assigned to a partition by a seeded hash; an example whose sources fall in both
    partitions belongs to neither and is dropped (``split_straddle``). So no source key is ever in both
    splits. For a whole export use ``split_rows``: it also joins keys that share a document."""
    if fraction <= 0:
        return TRAIN
    held = {_unit_hash(k, seed) < fraction for k in source_keys(row)}
    if len(held) > 1:
        return STRADDLE
    return VALIDATION if held.pop() else TRAIN


class Units:
    """Source keys joined into split units: two keys are one unit when some document is a source
    under both. That happens when an export mixes dataset versions whose components differ (a
    v0.3 component can join several v0.2 ones), or when a document lies in two groups."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, k: str) -> str:
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    @classmethod
    def of(cls, rows) -> "Units":
        """From (keys, docs) pairs: each document joins the keys it appears under."""
        u, first = cls(), {}
        for keys, docs in rows:
            for k in keys:
                u.find(k)
            for k, d in zip(keys, docs):
                if d in first:
                    u.union(first[d], k)
                else:
                    first[d] = k
        return u

    def members(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for k in list(self.parent):
            out[self.find(k)].append(k)
        return out


def _paired(row: dict) -> tuple[list[str], list[str]]:
    """Keys and documents of the sources that name a document, position by position."""
    srcs = [s for s in (row.get("meta") or {}).get("sources") or [] if s.get("doc_id") and unit_key(s)]
    return [unit_key(s) for s in srcs], [s["doc_id"] for s in srcs]


def held_units(units: Units, fraction: float, seed: int) -> set[str]:
    """Unit roots in validation: a unit is held out when any of its keys hashes into the validation
    fraction, so every key that the per-key rule (``assign_split``) puts in validation stays there,
    and a key joined to one follows it."""
    held = set()
    for root, keys in units.members().items():
        if any(_unit_hash(k, seed) < fraction for k in keys):
            held.add(root)
    return held


# ---------------------------------------------------------------------------------------------------
# Cache


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def multiplicity(weight: float, file_index: int, line: int, seed: int) -> int:
    """How many times a training example of a file with ``weight`` is used per epoch: the whole part,
    plus one more for a seeded share of the examples equal to the fraction."""
    whole = int(weight)
    frac = weight - whole
    return whole + int(frac > 0 and _unit_hash(f"weight|{file_index}|{line}", seed) < frac)


def cache_key(cfg: dict, revision: str, tok_fp: dict) -> tuple[str, dict]:
    data = cfg["data"]
    files = train_files(data["train"])
    # Weight 1 everywhere: the same key as before weights existed, so existing caches stay valid.
    weighted = any(w != 1.0 for _, w in files)
    spec = {
        "version": CACHE_VERSION,
        "model": cfg["model"]["name"],
        "revision": revision,
        "tokenizer": tok_fp,
        "max_length": data["max_length"],
        "train": [{"path": p, "sha256": file_digest(p), **({"weight": w} if weighted else {})}
                  for p, w in files],
        "validation": [{"path": str(p), "sha256": file_digest(p)} for p in data["validation"]],
        "val_fraction": 0.0 if data["validation"] else float(data["val_fraction"]),
        "seed": cfg["seed"],
    }
    # Paths are recorded but only contents identify the cache.
    ident = {**spec, "train": [[x["sha256"], x["weight"]] if weighted else x["sha256"] for x in spec["train"]],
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
            out.append(encode_row(messages, _WORKER["tok"], _WORKER["kw"], _WORKER["end"], _WORKER["template_end"],
                                  _WORKER["control"]))
        except EncodeError as e:
            out.append(e.reason)
    return out


def _read_rows(paths: list, with_position: bool = False):
    """Yield (payload, task id, source keys, (keys, documents) for unit joining), and with
    ``with_position`` also (file index, line index). The payload is the chat ``messages`` or a
    ``{"text": ...}`` plain-text record (``row_payload``)."""
    for i, path in enumerate(paths):
        with open(path) as f:
            for n, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                task = (row.get("meta") or {}).get("task_id", "?")
                check_training_row(row, path)
                out = (row_payload(row, path), task, source_keys(row), _paired(row))
                yield (*out, (i, n)) if with_position else out


def row_tasks(row: dict) -> list[str]:
    """Every task an example shows: its own task and, for a combined request (#138), each part's."""
    meta = row.get("meta") or {}
    parts = (meta.get("structure") or {}).get("parts") or []
    return [t for t in [meta.get("task_id"), *(p.get("task_id") for p in parts)] if t]


def check_training_row(row: dict, where: str | Path = "") -> None:
    """Refuse an example that shows a held-out composition (variation.yaml#heldout), also as a part
    of a combined request: never training data, in either split path."""
    for t in row_tasks(row):
        if t in heldout_compositions():
            raise ValueError(f"{where}: an example of the held-out composition {t} "
                             "(variation.yaml#heldout): never training data")


def split_rows(train_paths: list, validation_paths: list, fraction: float, seed: int,
               with_multiplicity: bool = False) -> tuple[list, Counter]:
    """Usable input rows as (payload, split, task, source keys, row number), and drop counts. With
    ``with_multiplicity`` each row also has the number of times it is used per epoch: from the weight
    of its ``data.train`` file for training rows (``multiplicity``; rows weighted to 0 times are
    dropped and counted as ``weight_subsample``), 1 for validation rows. ``train_paths`` entries may
    be ``{path, weight}`` (``train_files``).

    Splits are source-disjoint, by split unit (source keys joined through shared documents, see
    ``Units``). With ``val_fraction`` a unit is in validation when any of its keys hashes into the
    fraction (``held_units``), and an example whose units fall in both partitions is in neither
    (``split_straddle``). With explicit validation exports, training examples that share a unit
    with any validation example are dropped (``validation_overlap``)."""
    files = train_files(train_paths)
    train_pos = list(_read_rows([p for p, _ in files], with_position=True))
    train = [r[:4] for r in train_pos]
    val = list(_read_rows(validation_paths)) if validation_paths else []
    units = Units.of(r[3] for r in train + val)
    root = lambda keys: {units.find(k) for k in keys}       # noqa: E731
    if validation_paths:
        held = {u for r in val for u in root(r[2])}
        rows = [(m, TRAIN if held.isdisjoint(root(k)) else "validation_overlap", t, k) for m, t, k, _ in train]
        rows += [(m, VALIDATION, t, k) for m, t, k, _ in val]
    elif fraction > 0:
        held = held_units(units, fraction, seed)
        def side(keys):
            s = {u in held for u in root(keys)}
            return STRADDLE if len(s) > 1 else VALIDATION if s.pop() else TRAIN
        rows = [(m, side(k), t, k) for m, t, k, _ in train]
    else:
        rows = [(m, TRAIN, t, k) for m, t, k, _ in train]
    dropped = Counter(r[1] for r in rows if isinstance(r[1], str))
    rows = [(*r, n) for n, r in enumerate(rows)]  # n: input row number (train exports, then validation)
    if with_multiplicity:
        times = [multiplicity(files[fi][1], fi, ln, seed) for *_, (fi, ln) in train_pos]
        times += [1] * (len(rows) - len(times))
        rows = [(*r, m if r[1] == TRAIN else 1) for r, m in zip(rows, times)]
        subsampled = sum(1 for r in rows if r[1] == TRAIN and r[5] == 0)
        if subsampled:
            dropped["weight_subsample"] += subsampled
        rows = [r for r in rows if not (r[1] == TRAIN and r[5] == 0)]
    return [r for r in rows if not isinstance(r[1], str)], dropped


def source_overlap(rows: list) -> dict:
    """Distinct source keys per split and their intersection (must be empty)."""
    keys = {TRAIN: set(), VALIDATION: set()}
    for r in rows:
        keys[r[1]].update(r[3])
    both = keys[TRAIN] & keys[VALIDATION]
    return {"train_sources": len(keys[TRAIN]), "validation_sources": len(keys[VALIDATION]),
            "shared_sources": len(both)}


def audit_split(files: dict[str, str | Path], train: str = "train") -> dict:
    """Disjointness of named split files (e.g. train, validation, validation_new): documents, raw
    components, split keys and split units (keys joined through shared documents across all the
    files) shared by two files. ``disjoint``: the ``train`` file shares nothing with any other one
    (held-out files may share sources with each other)."""
    if train not in files:
        raise ValueError(f"no training file named {train!r} among {sorted(files)}: nothing to check against")
    per: dict[str, dict[str, set]] = {}
    pairs = []
    for name, path in files.items():
        d = per[name] = {"documents": set(), "components": set(), "keys": set()}
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                d["documents"].update(source_docs(row))
                d["components"].update(s.get("component") for s in (row.get("meta") or {}).get("sources") or []
                                       if s.get("component"))
                d["keys"].update(source_keys(row))
                pairs.append(_paired(row))
    units = Units.of(pairs)
    for d in per.values():
        d["units"] = {units.find(k) for k in d["keys"]}
    out: dict = {"files": {n: {k: len(v) for k, v in d.items()} for n, d in per.items()}, "shared": {}}
    names = list(per)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["shared"][f"{a}|{b}"] = {k: len(per[a][k] & per[b][k]) for k in per[a]}
    out["disjoint"] = not any(v for pair, s in out["shared"].items() if train in pair.split("|")
                              for v in s.values())
    return out


def make_split(exports: list[str | Path], out: str | Path, fraction: float, seed: int,
               fixed_validation: list[str | Path] | None = None) -> dict:
    """Explicit split files of one or more exports, for training with ``data.validation``:

    * ``validation.jsonl``: the established validation file(s) ``fixed_validation``, copied byte for
      byte (so runs stay comparable even when a new export renders the same records differently,
      replaces them by variants or drops them); every split unit of every source of these examples
      is held out, whether or not the new export still has the example;
    * ``validation_new.jsonl``: export examples of held-out units (``held_units``, plus the fixed
      validation units), except new renderings of the fixed examples (same record id, dropped);
    * ``train.jsonl``: the rest, except examples whose units fall on both sides (dropped,
      counted as straddling).

    Units join source keys across dataset versions (``unit_key``, ``Units``), so a document
    carried from v0.2 to v0.3 cannot land on both sides. Refuses fixed validation examples without
    source provenance (their units could not be held out) and held-out compositions (also as a
    part of a combined request). Writes ``split.json`` with counts, file hashes and the
    disjointness audit; refuses to finish if the audit is not clean or the copied validation file
    does not hash like its inputs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fixed_ids, fixed_pairs, fixed_dup = set(), [], 0
    fixed_hash, fixed_rows = hashlib.sha256(), 0
    with open(out / "validation.jsonl", "wb") as dst:
        for p in fixed_validation or []:
            data = Path(p).read_bytes()
            if data and not data.endswith(b"\n"):
                data += b"\n"
            dst.write(data)
            fixed_hash.update(data)
            for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                check_training_row(row, f"{p}:{n}")
                if not (row.get("meta") or {}).get("sources"):
                    raise ValueError(f"{p}:{n}: a fixed validation example without meta.sources: its "
                                     "split units cannot be held out")
                rid = (row.get("meta") or {}).get("record_id")
                if rid in fixed_ids:
                    fixed_dup += 1
                elif rid is not None:
                    fixed_ids.add(rid)
                fixed_pairs.append(_paired(row))
                fixed_rows += 1

    def rows():
        for p in exports:
            with open(p) as f:
                for line in f:
                    if line.strip():
                        yield line, json.loads(line)

    units = Units.of([_paired(r) for _, r in rows()] + fixed_pairs)
    held = held_units(units, fraction, seed) | {units.find(k) for keys, _ in fixed_pairs for k in keys}
    names = ("train", "validation_new")
    files = {n: open(out / f"{n}.jsonl", "w", encoding="utf-8") for n in names}
    hashes = {n: hashlib.sha256() for n in names}
    counts: Counter = Counter()
    seen_fixed: set = set()
    try:
        for line, row in rows():
            meta = row.get("meta") or {}
            check_training_row(row, "export")
            side = {units.find(k) in held for k in source_keys(row)}
            if len(side) > 1:
                counts["straddle"] += 1
                continue
            if side.pop():
                if meta.get("record_id") in fixed_ids:
                    seen_fixed.add(meta["record_id"])
                    counts["fixed_rerendered"] += 1
                    continue
                name = "validation_new"
            else:
                name = "train"
            line = line if line.endswith("\n") else line + "\n"
            files[name].write(line)
            hashes[name].update(line.encode())
            counts[name] += 1
    finally:
        for f in files.values():
            f.close()
    counts["validation"] = fixed_rows
    digest = file_digest(out / "validation.jsonl")
    if digest != fixed_hash.hexdigest():
        raise RuntimeError("validation.jsonl does not hash like the fixed validation inputs")
    audit = audit_split({n: out / f"{n}.jsonl" for n in ("train", "validation", "validation_new")})
    info = {"exports": [{"path": str(p), "sha256": file_digest(p)} for p in exports],
            "fixed_validation": [{"path": str(p), "sha256": file_digest(p)} for p in fixed_validation or []],
            "rule": f"split units (components without the 'base:' prefix, joined through shared documents); "
                    f"a unit is held out when any key hashes below {fraction} (seed {seed}) or it contains a "
                    f"fixed validation example; fixed validation copied verbatim; straddling examples dropped",
            "fraction": fraction, "seed": seed, "counts": dict(counts),
            "fixed_validation_records": len(fixed_ids), "fixed_validation_duplicate_ids": fixed_dup,
            "fixed_validation_missing": len(fixed_ids - seen_fixed),
            "sha256": {"validation": digest, **{n: h.hexdigest() for n, h in hashes.items()}}, "audit": audit}
    (out / "split.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    if not audit["disjoint"]:
        raise RuntimeError(f"split files share sources: {audit['shared']}")
    return info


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
    rows, dropped = split_rows(data["train"], data["validation"], fraction, seed, with_multiplicity=True)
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
    for (messages, split, task, _, row_number, times), result in zip(rows, encoded):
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
        # A weighted example is stored once and indexed `times` times (data.train weights).
        index += [(offset, len(ids), prompt_len, split, task_index[task], row_number)] * times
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
