"""czech_train (#63): config, adapter, cache, samplers, ClearML settings and tiny CPU training runs."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch

from czech_train import config as C
from czech_train import data as D

TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def make_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["Ahoj světe, jak se máš? Dobře, děkuji. Přepiš text s diakritikou."] * 20, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    fast.chat_template = TEMPLATE
    return fast


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("tiny")
    tok = make_tokenizer()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    Qwen3ForCausalLM(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def row(user: str, answer: str, component: str, task: str = "corr.test") -> dict:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            "meta": {"task_id": task, "record_id": f"{task}/{component}/{user}",
                     "sources": [{"component": component, "doc_id": component + "/d"}]}}


def write_export(path: Path, n: int = 40) -> Path:
    rows = [row("Přepiš: " + "ahoj svete " * (1 + i % 5), "Ahoj světe " * (1 + i % 3), f"doc:{i % 13}",
                task=("corr.a", "cls.b")[i % 2]) for i in range(n)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def make_cfg(tmp_path: Path, model: Path, export: Path, **training) -> dict:
    raw = {
        "name": "tiny", "seed": 0,
        "output_root": str(tmp_path / "runs"), "cache_root": str(tmp_path / "cache"),
        "model": {"name": str(model)},
        "data": {"train": [str(export)], "val_fraction": 0.2, "max_length": 256},
        "training": {"bf16": False, "use_cpu": True, "optim": "adamw_torch", "dataloader_num_workers": 0,
                     "per_device_train_batch_size": 2, "gradient_accumulation_steps": 2,
                     "max_steps": 6, "save_steps": 3, "eval_steps": 3, "logging_steps": 1,
                     "warmup_steps": 0, "learning_rate": 1e-3, "lr_scheduler_type": "constant", **training},
        "clearml": {"enabled": False},
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "cfg.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump(raw))
    return C.load_config(cfg_path)


# ---------------------------------------------------------------------------------------------------
# Config


def test_config_overrides_env_and_reserved(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nmodel: {name: m}\ndata: {train: ['${DATA_ROOT}/a.jsonl']}\n")
    monkeypatch.setenv("DATA_ROOT", "/d")
    monkeypatch.setenv("CZECH_CORPUS_DATA", "/data")
    cfg = C.load_config(p, ["training.learning_rate=1e-5", "data.max_length=128", "clearml.tags=[a, b]"])
    assert cfg["data"]["train"] == ["/d/a.jsonl"]
    assert cfg["training"]["learning_rate"] == 1e-5 and cfg["data"]["max_length"] == 128
    assert cfg["clearml"]["tags"] == ["a", "b"]
    assert cfg["training"]["optim"] == "adamw_torch_fused" and cfg["training"]["bf16"] is True
    monkeypatch.delenv("DATA_ROOT")
    with pytest.raises(ValueError, match="DATA_ROOT"):
        C.load_config(p)
    monkeypatch.setenv("DATA_ROOT", "/d")
    with pytest.raises(ValueError, match="set by the runner"):
        C.load_config(p, ["training.output_dir=/x"])
    with pytest.raises(ValueError, match="report_to"):
        C.load_config(p, ["training.report_to=clearml"])
    with pytest.raises(ValueError, match="unknown keys in data"):
        C.load_config(p, ["data.trian=x"])


# ---------------------------------------------------------------------------------------------------
# Encoding


def test_encode_matches_inference_prompt_and_masks_prompt():
    tok = make_tokenizer()
    end = D.detect_end_token(tok, {})
    assert tok.convert_ids_to_tokens(end) == "<|im_end|>"
    msgs = [{"role": "user", "content": "Ahoj"}, {"role": "assistant", "content": "Dobře, děkuji."}]
    ids, plen = D.encode(msgs, tok, {}, end)
    served_prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
    assert ids[:plen] == tok(served_prompt, add_special_tokens=False)["input_ids"]
    assert ids[-1] == end  # trained to stop; the template's trailing newline is not part of the example
    assert tok.decode(ids[plen:]) == "Dobře, děkuji.<|im_end|>"
    labels = D.labels_for(ids, plen)
    assert labels[:plen] == [D.IGNORE] * plen and labels[plen:] == ids[plen:]


def test_encode_errors():
    tok = make_tokenizer()
    end = D.detect_end_token(tok, {})
    with pytest.raises(D.EncodeError, match="no_assistant_target"):
        D.encode([{"role": "user", "content": "a"}], tok, {}, end)
    with pytest.raises(D.EncodeError, match="empty_target"):
        D.encode([{"role": "user", "content": "a"}, {"role": "assistant", "content": " "}], tok, {}, end)
    tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}>>{% endif %}"
    with pytest.raises(D.EncodeError, match="template_prefix"):
        D.encode([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], tok, {}, end)


def test_validation_split_holds_out_whole_documents():
    rows = [row(f"u{i}", "a", f"doc:{i % 50}") for i in range(500)]
    val = {r["meta"]["sources"][0]["component"] for r in rows if D.is_validation(r, 0.2, 0)}
    train = {r["meta"]["sources"][0]["component"] for r in rows if not D.is_validation(r, 0.2, 0)}
    assert val and train and not (val & train)
    multi = row("u", "a", "doc:x")
    multi["meta"]["sources"].append({"component": min(val)})
    assert D.is_validation(multi, 0.2, 0)  # touching a held-out document is enough


# ---------------------------------------------------------------------------------------------------
# Cache, dataset, collator, samplers


def test_cache_build_reuse_and_invalidation(tmp_path, tiny_model):
    export = write_export(tmp_path / "train.jsonl")
    cfg = make_cfg(tmp_path, tiny_model, export)
    first = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    stats = json.loads((first / "stats.json").read_text())
    assert stats["input_examples"] == 40 and not stats["dropped"]
    s = stats["splits"]
    assert s["train"]["examples"] + s["validation"]["examples"] == 40 and s["validation"]["examples"] > 0
    assert set(s["train"]["tasks"]) == {"corr.a", "cls.b"}
    assert D.build_cache(cfg, num_proc=1, log=lambda *a: None) == first
    cfg["data"]["max_length"] = int(D.np.median(D.TokenizedDataset(first, D.TRAIN).lengths))
    short = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    assert short != first and json.loads((short / "stats.json").read_text())["dropped"]["too_long"] > 0
    with export.open("a") as f:
        f.write(json.dumps(row("nový", "Nový", "doc:new")) + "\n")
    cfg["data"]["max_length"] = 256
    assert D.build_cache(cfg, num_proc=1, log=lambda *a: None) not in (first, short)


def test_parallel_tokenisation_matches_serial(tmp_path, tiny_model):
    export = write_export(tmp_path / "train.jsonl", n=1100)
    cfg = make_cfg(tmp_path, tiny_model, export)
    serial = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    tokens, index = (D.np.load(serial / "tokens.npy"), D.np.load(serial / "index.npy"))
    import shutil

    shutil.rmtree(serial)
    parallel = D.build_cache(cfg, num_proc=2, log=lambda *a: None)
    assert (D.np.load(parallel / "tokens.npy") == tokens).all()
    assert (D.np.load(parallel / "index.npy") == index).all()


def test_dataset_and_collator(tmp_path, tiny_model):
    cache = D.build_cache(make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl")), num_proc=1,
                          log=lambda *a: None)
    ds = D.TokenizedDataset(cache, D.TRAIN)
    batch = D.Collator(pad_id=0)([ds[0], ds[1], ds[2]])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    for r in range(3):
        n = len(ds[r]["input_ids"])
        assert batch["attention_mask"][r].sum() == n
        assert (batch["labels"][r, n:] == D.IGNORE).all()
        assert batch["labels"][r, :n].tolist() == ds[r]["labels"]


def test_samplers_are_seeded_per_epoch_and_cover_everything():
    from czech_train.train import make_train_sampler

    lengths = [(i * 37) % 101 + 1 for i in range(203)]
    s = make_train_sampler("group_by_length", lengths, batch_size=4, grad_accum=2, world=1, rank=0, seed=3)
    s.set_epoch(0)
    e0 = list(s)
    s.set_epoch(1)
    e1 = list(s)
    s.set_epoch(0)
    assert list(s) == e0 and e0 != e1 and sorted(e0) == list(range(203))
    seen = []
    for rank in range(2):
        r = make_train_sampler("batch_rebalance", lengths, batch_size=4, grad_accum=2, world=2, rank=rank,
                               seed=3, drop_last=False)
        r.set_epoch(0)
        seen += [i for b in r for i in b]
    assert set(seen) == set(range(203))


# ---------------------------------------------------------------------------------------------------
# ClearML settings


def test_clearml_task_never_uploads(tmp_path, monkeypatch):
    calls = {}

    class FakeTask:
        TaskTypes = types.SimpleNamespace(training="training")
        id = "abc"

        @staticmethod
        def set_offline(v):
            calls["offline"] = v

        @classmethod
        def init(cls, **kw):
            calls["init"] = kw
            return cls()

        def get_logger(self):
            return None

    monkeypatch.setitem(sys.modules, "clearml", types.SimpleNamespace(Task=FakeTask))
    monkeypatch.delenv("CLEARML_API_ACCESS_KEY", raising=False)
    monkeypatch.setenv("CLEARML_CONFIG_FILE", str(tmp_path / "missing.conf"))
    from czech_train.tracking import Tracker

    cfg = {"name": "r", "clearml": {"enabled": True, "project": "p", "tags": []}}
    t = Tracker.start(cfg, tmp_path, main_process=True, log=lambda *a: None)
    assert t.enabled and calls["offline"] is True
    kw = calls["init"]
    assert kw["output_uri"] is False and kw["auto_connect_frameworks"] is False
    assert (tmp_path / "clearml_task_id").read_text() == "abc"
    assert not Tracker.start(cfg, tmp_path, main_process=False).enabled


# ---------------------------------------------------------------------------------------------------
# Training on CPU


def _weights(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


def test_train_resume_and_export(tmp_path, tiny_model):
    import shutil

    from czech_train.train import export_checkpoint, train

    export = write_export(tmp_path / "train.jsonl")
    cfg = make_cfg(tmp_path, tiny_model, export)
    final = train(cfg, log=lambda *a: None)
    run = final.parent
    meta = json.loads((run / "run.json").read_text())
    assert meta["final_step"] == 6 and meta["end_token"] == "<|im_end|>"
    assert meta["data"]["train"]["examples"] > 0
    info = json.loads((final / "czech_train.json").read_text())
    assert info["step"] == 6 and info["chat_template_kwargs"] == {}
    gen = json.loads((final / "generation_config.json").read_text())
    end_id = meta["end_token_id"]
    assert gen["eos_token_id"][0] == end_id
    assert json.loads((final / "config.json").read_text())["dtype"] == "bfloat16"
    assert (final / "chat_template.jinja").exists() or "chat_template" in (final / "tokenizer_config.json").read_text()

    with pytest.raises(SystemExit, match="exists"):
        train(cfg, log=lambda *a: None)

    # Resume: drop the end of the run and continue from checkpoint-3; the result must be identical.
    reference = _weights(run / "checkpoints" / "checkpoint-6")
    shutil.rmtree(run / "checkpoints" / "checkpoint-6")
    shutil.rmtree(final)
    train(cfg, resume=True, log=lambda *a: None)
    resumed = _weights(run / "checkpoints" / "checkpoint-6")
    for k in reference:
        torch.testing.assert_close(resumed[k], reference[k], rtol=0, atol=0)

    out = export_checkpoint(run / "checkpoints" / "checkpoint-3", tmp_path / "exp3")
    assert json.loads((out / "czech_train.json").read_text())["step"] == 3
    assert json.loads((out / "generation_config.json").read_text())["eos_token_id"][0] == end_id

    changed = make_cfg(tmp_path, tiny_model, export, learning_rate=5e-4)
    with pytest.raises(SystemExit, match="config differs"):
        train(changed, resume=True, log=lambda *a: None)


def test_loss_is_normalised_per_token_across_accumulation(tmp_path, tiny_model):
    """One SGD step on the same two examples: one micro-batch of 2 == two accumulated micro-batches of 1."""
    from czech_train.train import train

    export = tmp_path / "two.jsonl"
    rows = [row("Přepiš: ahoj", "Ahoj světe, jak se máš? Dobře, děkuji.", "doc:1"),
            row("Přepiš: ahoj svete jak se mas", "Ahoj", "doc:2")]
    export.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    results = []
    for bs, ga in ((2, 1), (1, 2)):
        cfg = make_cfg(tmp_path / f"{bs}x{ga}", tiny_model, export, optim="sgd", max_steps=1, save_steps=1,
                       per_device_train_batch_size=bs, gradient_accumulation_steps=ga, max_grad_norm=0.0,
                       learning_rate=1.0)
        cfg["data"]["val_fraction"] = 0.0
        results.append(_weights(train(cfg, log=lambda *a: None).parent / "checkpoints" / "checkpoint-1"))
    base = _weights(tiny_model)
    moved = 0
    for k in results[0]:
        torch.testing.assert_close(results[0][k], results[1][k], rtol=1e-4, atol=1e-6)
        moved += int(not torch.equal(results[0][k], base[k].to(results[0][k].dtype)))
    assert moved > 0
