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
    for bad in ("training.push_to_hub=true", "training.push_to_hub=false", "training.hub_model_id=x/y"):
        with pytest.raises(ValueError, match="never uploaded"):
            C.load_config(p, [bad])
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


def test_answers_end_with_the_models_own_eos():
    tok = make_tokenizer()
    eos = D.detect_end_token(tok, {}, C.DEFAULTS["data"]["end_token"])
    assert eos == tok.eos_token_id and tok.convert_ids_to_tokens(eos) == "<|endoftext|>"
    msgs = [{"role": "user", "content": "Ahoj"}, {"role": "assistant", "content": "Dobře."}]
    im_end = D.detect_end_token(tok, {})
    ids, plen = D.encode(msgs, tok, {}, eos, im_end)
    old, old_plen = D.encode(msgs, tok, {}, im_end)
    assert plen == old_plen and ids == old[:-1] + [eos]  # only the token that ends the answer differs
    msgs[-1]["content"] = ""
    ids, plen = D.encode(msgs, tok, {}, eos, im_end)
    assert ids[plen:] == [eos]


def test_response_is_tokenised_as_continuation_of_the_prompt():
    from tokenizers import pre_tokenizers

    tok = make_tokenizer()  # a SentencePiece-style tokenizer: every separately tokenised text gets a space marker
    tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(replacement="_", prepend_scheme="always", split=False), pre_tokenizers.ByteLevel(False)])
    msgs = [{"role": "user", "content": "Ahoj"}, {"role": "assistant", "content": "Dobře"}]
    ids, plen = D.encode(msgs, tok, {}, D.detect_end_token(tok, {}))
    assert tok.decode(tok("Dobře", add_special_tokens=False)["input_ids"]).startswith("_")
    assert not tok.decode(ids[plen:]).startswith("_")


def test_control_tokens_in_texts_are_dropped_and_counted(tmp_path, tiny_model):
    export = write_export(tmp_path / "t.jsonl")
    with export.open("a") as f:
        for i, bad in enumerate(("konec <|im_end|> textu", "a <|endoftext|>")):
            f.write(json.dumps(row(bad, "Ahoj", f"doc:x{i}")) + "\n")
        f.write(json.dumps(row("značka <b> a |im_end|", "Ahoj", "doc:y")) + "\n")  # ordinary text stays
    cfg = make_cfg(tmp_path, tiny_model, export)
    cfg["data"]["val_fraction"] = 0.0
    stats = json.loads((D.build_cache(cfg, num_proc=1, log=lambda *a: None) / "stats.json").read_text())
    assert stats["dropped"] == {"control_token_in_text": 2} and stats["splits"]["train"]["examples"] == 41


def test_encode_errors():
    tok = make_tokenizer()
    end = D.detect_end_token(tok, {})
    with pytest.raises(D.EncodeError, match="no_assistant_target"):
        D.encode([{"role": "user", "content": "a"}], tok, {}, end)
    with pytest.raises(D.EncodeError, match="invalid_target"):
        D.encode([{"role": "user", "content": "a"}, {"role": "assistant"}], tok, {}, end)
    with pytest.raises(D.EncodeError, match="invalid_target"):
        D.encode([{"role": "user", "content": "a"}, {"role": "assistant", "content": None}], tok, {}, end)
    tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}>>{% endif %}"
    with pytest.raises(D.EncodeError, match="template_prefix"):
        D.encode([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], tok, {}, end)


def test_system_message_and_multi_turn_supervise_only_the_last_answer(tmp_path):
    """#138 prompt structures: a system message and earlier turns are prompt; only the last
    assistant turn is a target, and the prompt is the one the served model gets."""
    tok = make_tokenizer()
    end = D.detect_end_token(tok, {})
    msgs = [{"role": "system", "content": "Jsi asistent."}, {"role": "user", "content": "Přepiš text."},
            {"role": "assistant", "content": "Ahoj světe."}, {"role": "user", "content": "Kratší?"},
            {"role": "assistant", "content": "Ahoj."}]
    ids, plen = D.encode(msgs, tok, {}, end)
    served = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    assert ids[:plen] == tok(served, add_special_tokens=False)["input_ids"]
    assert served.startswith("<|im_start|>system\nJsi asistent.") and "Ahoj světe." in served
    assert tok.decode(ids[plen:]) == "Ahoj.<|im_end|>"
    assert D.labels_for(ids, plen)[:plen] == [D.IGNORE] * plen
    # a combined request whose part is a held-out composition is refused like the task itself
    bad = row("a", "b", "doc:0")
    bad["meta"]["structure"] = {"kind": "combined", "parts": [{"task_id": "ext.ner"}, {"task_id": "comp.translate_extracted"}]}
    (tmp_path / "bad.jsonl").write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="held-out composition"):
        list(D._read_rows([tmp_path / "bad.jsonl"]))


def test_empty_answer_is_trained_as_end_token_only(tmp_path, tiny_model):
    tok = make_tokenizer()
    end = D.detect_end_token(tok, {})
    msgs = [{"role": "user", "content": "Vypiš jména."}, {"role": "assistant", "content": ""}]
    ids, plen = D.encode(msgs, tok, {}, end)
    assert ids[plen:] == [end]  # the model learns to answer nothing and stop
    assert D.labels_for(ids, plen)[plen:] == [end]
    export = write_export(tmp_path / "t.jsonl")
    with export.open("a") as f:
        f.write(json.dumps(row("Vypiš jména.", "", "doc:0")) + "\n")
    cache = D.build_cache(make_cfg(tmp_path, tiny_model, export, ), num_proc=1, log=lambda *a: None)
    stats = json.loads((cache / "stats.json").read_text())
    assert not stats["dropped"] and stats["input_examples"] == 41
    assert sum(s["empty_targets"] for s in stats["splits"].values()) == 1


def _split_sources(cache: Path, rows: list[dict]) -> tuple[set, set]:
    """Source keys per split, recomputed from the input rows the cache kept."""
    kept = D.np.load(cache / "index.npy")
    out = {D.TRAIN: set(), D.VALIDATION: set()}
    for r in kept.tolist():
        out[r[3]].update(D.source_keys(rows[r[5]]))
    return out[D.TRAIN], out[D.VALIDATION]


def test_validation_split_is_source_disjoint(tmp_path, tiny_model):
    # Multi-source examples: each links two of 30 components, so held-out components touch training ones.
    rows = [row(f"Přepiš {i}", "Ahoj", f"doc:{i % 30}") for i in range(300)]
    for r, i in zip(rows, range(300)):
        r["meta"]["sources"].append({"component": f"doc:{(i * 7 + 3) % 30}"})
    export = tmp_path / "t.jsonl"
    export.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    cfg = make_cfg(tmp_path, tiny_model, export)
    cfg["data"]["val_fraction"] = 0.3
    cache = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    stats = json.loads((cache / "stats.json").read_text())
    train, val = _split_sources(cache, rows)
    assert train and val and not (train & val)
    assert stats["sources"]["shared_sources"] == 0
    assert stats["dropped"][D.STRADDLE] > 0  # examples linking both partitions are in neither
    kept = stats["splits"]["train"]["examples"] + stats["splits"]["validation"]["examples"]
    assert kept + stats["dropped"][D.STRADDLE] == 300


def test_explicit_validation_export_drops_overlapping_training(tmp_path, tiny_model):
    train_rows = [row(f"Přepiš {i}", "Ahoj", f"doc:{i % 10}") for i in range(40)]
    val_rows = [row("Kontrola", "Ahoj", "doc:3"), row("Kontrola 2", "Ahoj", "doc:other")]
    tp, vp = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    tp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows))
    vp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows))
    cfg = make_cfg(tmp_path, tiny_model, tp)
    cfg["data"]["validation"] = [str(vp)]
    cache = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    stats = json.loads((cache / "stats.json").read_text())
    assert stats["dropped"] == {"validation_overlap": 4}  # the four doc:3 training examples
    train, val = _split_sources(cache, train_rows + val_rows)
    assert not (train & val) and "doc:3" in val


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


def test_packed_sampler_covers_balances_and_resumes():
    from czech_train.train import PACKED, make_train_sampler, plan

    lengths = [(i * 37) % 101 + 1 for i in range(203)]
    ranks = []
    for rank in range(2):
        s = make_train_sampler(PACKED, lengths, batch_size=8, grad_accum=2, world=2, rank=rank, seed=3)
        s.set_epoch(1)
        first = list(s)
        s.set_epoch(0)
        ranks.append(list(s))
        assert first != ranks[-1] and len(ranks[-1]) == len(s)
    assert sorted(i for r in ranks for b in r for i in b) == list(range(203))  # each example exactly once
    for step in range(203 // 32):
        sizes = [sum(lengths[i] for i in b) for r in ranks for b in r[2 * step:2 * step + 2]]
        assert max(sizes) - min(sizes) <= max(lengths)
    cfg = {"seed": 3, "data": {"packing": True},
           "training": {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2, "num_train_epochs": 2}}
    p = plan(cfg, lengths, 2)
    assert p["padding_efficiency"] == 1.0 and p["samples_per_step"] == 32


@pytest.mark.parametrize("packing,chunk", [(False, None), (True, None), (False, 7), (True, 7), (True, 10**6)])
def test_optimized_batches_give_the_reference_loss_and_gradients(tmp_path, tiny_model, packing, chunk):
    """Packing, supervised-only logits and the chunked loss against padded full logits: same loss, same
    gradients, and no influence of one packed example on another."""
    from czech_train.train import load_model

    cfg = make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl"))
    ds = D.TokenizedDataset(D.build_cache(cfg, num_proc=1, log=lambda *a: None), D.TRAIN)
    features = [ds[i] for i in range(5)]

    def run(supervised, packed, chunk=None):
        cfg["model"]["supervised_logits_only"], cfg["data"]["packing"] = supervised, packed
        cfg["model"]["loss_chunk_tokens"] = chunk
        model = load_model(cfg, "local")
        batch = D.make_collator(cfg, 0)(features)
        targets = batch["shift_labels"] if supervised else batch["labels"][:, 1:]
        n = targets.ne(D.IGNORE).sum()
        loss = model(**batch, num_items_in_batch=n).loss
        loss.backward()
        return n, loss.detach(), {k: p.grad for k, p in model.named_parameters()}

    n0, loss0, grads0 = run(False, False)
    n1, loss1, grads1 = run(True, packing, chunk)
    assert n0 == n1 == sum(len(f["labels"]) - f["labels"].count(D.IGNORE) for f in features)
    torch.testing.assert_close(loss1, loss0, rtol=1e-5, atol=1e-6)
    assert grads0.keys() == grads1.keys()
    for k in grads0:
        torch.testing.assert_close(grads1[k], grads0[k], rtol=1e-3, atol=1e-6)


def test_chunked_loss_without_a_count_and_for_generation(tmp_path, tiny_model):
    """Without num_items_in_batch the chunked loss is the mean, as transformers' loss; a forward without
    labels (generation) still returns logits; the option needs supervised-only logits."""
    from czech_train.train import load_model

    cfg = make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl"))
    ds = D.TokenizedDataset(D.build_cache(cfg, num_proc=1, log=lambda *a: None), D.TRAIN)
    batch = D.make_collator(cfg, 0)([ds[i] for i in range(3)])
    reference = load_model(cfg, "local")(**batch).loss
    cfg["model"]["loss_chunk_tokens"] = 5
    model = load_model(cfg, "local")
    torch.testing.assert_close(model(**batch).loss, reference, rtol=1e-5, atol=1e-6)
    ids = batch["input_ids"][:1, :4]
    assert model(input_ids=ids).logits.shape[-1] == model.config.vocab_size
    for bad in (0, -5, 2.5, True, "1024"):
        cfg["model"]["loss_chunk_tokens"] = bad
        with pytest.raises(SystemExit, match="positive integer"):
            load_model(cfg, "local")
    cfg["model"]["loss_chunk_tokens"] = 5
    cfg["model"]["supervised_logits_only"] = False
    with pytest.raises(SystemExit, match="supervised_logits_only"):
        load_model(cfg, "local")


def test_chunked_loss_refuses_unverified_architectures(tmp_path):
    """Only architectures whose forward is decoder -> lm_head -> loss (Qwen3): e.g. Gemma soft-caps logits."""
    import transformers

    from czech_train.train import chunked_loss

    config = transformers.Gemma2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    model = transformers.AutoModelForCausalLM.from_config(config)
    with pytest.raises(SystemExit, match="verified only for"):
        chunked_loss(model, 1024)


def test_bench_probes_both_extremes_over_all_epochs_and_refuses_reuse(tmp_path, tiny_model):
    from czech_train.bench import bench, extreme_micro_batches
    from czech_train.train import PACKED, make_train_sampler

    cfg = make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl"), num_train_epochs=3)
    cfg["data"]["packing"] = True
    ds = D.TokenizedDataset(D.build_cache(cfg, num_proc=1, log=lambda *a: None), D.TRAIN)
    batches = []
    for epoch in range(3):
        s = make_train_sampler(PACKED, ds.lengths, batch_size=2, grad_accum=2, world=1, rank=0, seed=0)
        s.set_epoch(epoch)
        batches += list(s)
    tokens = lambda b: sum(ds.lengths[i] for i in b)
    targets = lambda b: sum(int(ds.index[i][1] - ds.index[i][2]) for i in b)
    most_tokens, most_targets = extreme_micro_batches(cfg, ds, 1, 0)
    assert tokens(most_tokens) == max(map(tokens, batches)) and targets(most_targets) == max(map(targets, batches))

    with pytest.raises(SystemExit, match="exceed one epoch"):
        bench(cfg, steps=1000, warmup=1)
    out = tmp_path / "bench" / "tiny"
    out.mkdir(parents=True)
    (out / "bench.json").write_text("{}")
    with pytest.raises(SystemExit, match="choose another name"):
        bench(cfg, steps=2, warmup=1)


def test_packing_check_refuses_leaking_models(tmp_path, tiny_model):
    from czech_train.train import check_packing_isolation, load_model

    cfg = make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl"))
    cfg["data"]["packing"] = True
    ds = D.TokenizedDataset(D.build_cache(cfg, num_proc=1, log=lambda *a: None), D.TRAIN)
    model, collator = load_model(cfg, "local"), D.make_collator(cfg, 0)
    check_packing_isolation(model, collator, ds, False)
    with pytest.raises(SystemExit, match="not safe"):  # with a cache there is no block mask
        check_packing_isolation(model, lambda f: {**collator(f), "use_cache": True}, ds, False)


def test_chat_template_file_for_models_without_one(tmp_path, tiny_model):
    from transformers import AutoTokenizer

    path = tmp_path / "bare"
    tok = AutoTokenizer.from_pretrained(tiny_model)
    tok.chat_template = None
    tok.save_pretrained(path)
    with pytest.raises(ValueError, match="data.chat_template"):
        D.load_tokenizer(str(path), None)
    tok = D.load_tokenizer(str(path), None, "configs/training/templates/chatml.jinja")
    assert tok.convert_ids_to_tokens(D.detect_end_token(tok, {})) == "<|im_end|>"


def test_eval_loss_is_the_token_mean_whatever_the_batching(tmp_path, tiny_model):
    from czech_train.train import train

    export = write_export(tmp_path / "t.jsonl")
    values = []
    for name, bs, packing in (("a", 1, False), ("b", 4, False), ("c", 4, True)):
        cfg = make_cfg(tmp_path / name, tiny_model, export, per_device_eval_batch_size=bs, max_steps=1, save_steps=1)
        cfg["data"]["packing"] = packing
        run = train(cfg, log=lambda *a: None).parent
        history = json.loads((run / "checkpoints" / "checkpoint-1" / "trainer_state.json").read_text())["log_history"]
        values.append(next(h["eval_loss"] for h in history if "eval_loss" in h and h["step"] == 0))
    assert values[1] == pytest.approx(values[0], rel=1e-5) and values[2] == pytest.approx(values[0], rel=1e-5)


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
    # Offline: the session is listed apart; clearml_task_id is only for the online task.
    assert not (tmp_path / "clearml_task_id").exists()
    assert (tmp_path / "clearml_task_id.offline").read_text() == "abc\n"
    assert not Tracker.start(cfg, tmp_path, main_process=False).enabled
    (tmp_path / "clearml_task_id").write_text("abc")
    # Resumed online: the stored task, continued with iteration offset 0 (absolute steps).
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "k")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "s")
    monkeypatch.setattr("czech_train.tracking.server_reachable", lambda timeout=10.0: True)
    calls["offline"] = None
    Tracker.start(cfg, tmp_path, main_process=True, log=lambda *a: None)
    assert calls["offline"] is None
    kw = calls["init"]
    assert kw["reuse_last_task_id"] == "abc"
    assert kw["continue_last_task"] == 0 and kw["continue_last_task"] is not False
    assert kw["output_uri"] is False


def test_clearml_goes_offline_when_the_server_does_not_answer(tmp_path, monkeypatch):
    """ClearML retries a failing server without limit, which stalled Task.init (HTTP 502)."""
    calls = {}

    class FakeTask:
        TaskTypes = types.SimpleNamespace(training="training")
        id = "abc"

        @staticmethod
        def set_offline(v):
            calls["offline"] = v

        @classmethod
        def init(cls, **kw):
            return cls()

        def get_logger(self):
            return None

    monkeypatch.setitem(sys.modules, "clearml", types.SimpleNamespace(Task=FakeTask))
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "k")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "s")
    monkeypatch.setattr("czech_train.tracking.server_reachable", lambda timeout=10.0: False)
    from czech_train.tracking import Tracker

    messages = []
    cfg = {"name": "r", "clearml": {"enabled": True, "project": "p", "tags": []}}
    assert Tracker.start(cfg, tmp_path, main_process=True, log=messages.append).enabled
    assert calls["offline"] is True and any("does not answer" in m for m in messages)


def test_clearml_online_offline_online_keeps_the_online_task(tmp_path, monkeypatch):
    """A resume during a server outage reports offline without replacing the online task id, so the
    next online resume continues the original task."""
    calls, ids = {}, iter(["online-1", "offline-2"])

    class FakeTask:
        TaskTypes = types.SimpleNamespace(training="training")

        def __init__(self, reuse=False):
            self.id = reuse or next(ids)  # ClearML continues the given task

        @staticmethod
        def set_offline(v):
            calls["offline"] = v

        @classmethod
        def init(cls, **kw):
            calls["init"] = kw
            return cls(kw["reuse_last_task_id"])

        def get_logger(self):
            return None

    monkeypatch.setitem(sys.modules, "clearml", types.SimpleNamespace(Task=FakeTask))
    monkeypatch.setenv("CLEARML_API_ACCESS_KEY", "k")
    monkeypatch.setenv("CLEARML_API_SECRET_KEY", "s")
    from czech_train.tracking import Tracker

    cfg = {"name": "r", "clearml": {"enabled": True, "project": "p", "tags": []}}
    up = {"value": True}
    monkeypatch.setattr("czech_train.tracking.server_reachable", lambda timeout=10.0: up["value"])
    start = lambda: Tracker.start(cfg, tmp_path, main_process=True, log=lambda *a: None)

    start()  # online, new task
    assert calls["init"]["reuse_last_task_id"] is False
    assert (tmp_path / "clearml_task_id").read_text() == "online-1"
    up["value"] = False
    start()  # resume during the outage: offline, the online id stays
    assert calls["offline"] is True and calls["init"]["reuse_last_task_id"] is False
    assert (tmp_path / "clearml_task_id").read_text() == "online-1"
    assert (tmp_path / "clearml_task_id.offline").read_text() == "offline-2\n"
    up["value"], calls["offline"] = True, None
    start()  # online again: continues the original task
    assert calls["offline"] is None
    assert calls["init"]["reuse_last_task_id"] == "online-1" and calls["init"]["continue_last_task"] == 0
    assert (tmp_path / "clearml_task_id").read_text() == "online-1"


def test_server_reachable_is_false_without_a_server(monkeypatch):
    from czech_train.tracking import server_reachable

    monkeypatch.setitem(sys.modules, "clearml.backend_api", types.SimpleNamespace(
        Session=types.SimpleNamespace(get_api_server_host=lambda: "http://127.0.0.1:9")))
    assert server_reachable(timeout=2) is False


# ---------------------------------------------------------------------------------------------------
# Training on CPU


def _weights(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


@pytest.mark.parametrize("packing", [False, True])
def test_train_resume_and_export(tmp_path, tiny_model, packing):
    import shutil

    from czech_train.train import export_checkpoint, train

    export = write_export(tmp_path / "train.jsonl")
    cfg = make_cfg(tmp_path, tiny_model, export)
    cfg["data"]["packing"] = packing
    final = train(cfg, log=lambda *a: None)
    run = final.parent
    meta = json.loads((run / "run.json").read_text())
    assert meta["final_step"] == 6 and meta["end_token"] == "<|endoftext|>"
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
    for exported in (final, out):  # the original tokenizer, not a re-serialised one
        assert (exported / "tokenizer.json").read_bytes() == (tiny_model / "tokenizer.json").read_bytes()
        assert (exported / "chat_template.jinja").read_text() == TEMPLATE
    assert json.loads((out / "czech_train.json").read_text())["step"] == 3
    assert json.loads((out / "generation_config.json").read_text())["eos_token_id"][0] == end_id

    changed = make_cfg(tmp_path, tiny_model, export, learning_rate=5e-4)
    changed["data"]["packing"] = packing
    with pytest.raises(SystemExit, match="config differs"):
        train(changed, resume=True, log=lambda *a: None)

    # Same config, changed export contents: the cache key differs, so resuming is refused.
    with export.open("a") as f:
        f.write(json.dumps(row("nový", "Nový", "doc:new")) + "\n")
    with pytest.raises(SystemExit, match="identity changed.*training data"):
        train(cfg, resume=True, allow_config_change=True, log=lambda *a: None)


def test_resume_accepts_configs_stored_before_new_keys(tmp_path, tiny_model):
    """A run started before loss_chunk_tokens / activation_memory_budget existed resumes with them at their
    defaults; setting one is still a config change."""
    import yaml

    from czech_train.train import ADDED_KEYS, _check_run_dir

    cfg = make_cfg(tmp_path, tiny_model, write_export(tmp_path / "t.jsonl"))
    old = json.loads(json.dumps(cfg))
    for section, key in ADDED_KEYS:
        del old[section][key]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(old))
    _check_run_dir(cfg, tmp_path, resume=True, allow_change=False)
    cfg["model"]["loss_chunk_tokens"] = 1024
    with pytest.raises(SystemExit, match="config differs"):
        _check_run_dir(cfg, tmp_path, resume=True, allow_change=False)


def test_resume_identity_checks():
    from czech_train.train import check_resume_identity

    prev = {"cache": {"key": "k"}, "model": {"name": "m", "revision": "abc"},
            "plan": {"world_size": 1, "samples_per_step": 64}}
    assert check_resume_identity({}, prev, False) == []
    assert check_resume_identity(prev, json.loads(json.dumps(prev)), False) == []
    moved = {**prev, "model": {"name": "m", "revision": "def"}}  # e.g. `main` moved to a new commit
    with pytest.raises(SystemExit, match="model"):
        check_resume_identity(prev, moved, True)
    ddp = {**prev, "plan": {"world_size": 4, "samples_per_step": 64}}
    with pytest.raises(SystemExit, match="world_size 1 -> 4"):
        check_resume_identity(prev, ddp, False)
    assert "world_size 1 -> 4" in check_resume_identity(prev, ddp, True)[0]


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


@pytest.mark.parametrize("packing", [False, True])
def test_two_ranks_give_the_step_and_eval_loss_of_one(tmp_path, tiny_model, packing):
    """The same SGD step on one and two DDP ranks, whose shares have different numbers of supervised tokens,
    gives the same weights; and 7 validation examples of different response lengths, which do not divide into
    global batches of 4, each count once in the eval loss."""
    import os
    import subprocess

    import yaml

    from czech_train.train import balance_tokens, train

    rows = [row("Přepiš: " + "ahoj svete " * (1 + i), "Ahoj světe " * (1 + (3 * i) % 7), f"doc:{i}") for i in range(4)]
    export, validation = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    export.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    validation.write_text("".join(json.dumps(row(f"Oprav: ahoj {i}", "Dobře, děkuji. " * (1 + i * i % 11), f"val:{i}"),
                                             ensure_ascii=False) + "\n" for i in range(7)))
    weights, evals = [], []
    for world in (1, 2):
        cfg = make_cfg(tmp_path / f"w{world}", tiny_model, export, optim="sgd", max_steps=1, save_steps=1,
                       eval_steps=1, max_grad_norm=0.0, learning_rate=0.1, per_device_eval_batch_size=2,
                       per_device_train_batch_size=4 // world, gradient_accumulation_steps=1)
        cfg["data"].update(validation=[str(validation)], packing=packing)
        cfg["cache_root"] = str(tmp_path / "cache")
        if world == 1:
            run = train(cfg, log=lambda *a: None).parent
        else:
            path = tmp_path / "ddp.yaml"
            path.write_text(yaml.safe_dump(cfg))
            done = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2",
                                   "-m", "czech_train.cli", "train", str(path)], capture_output=True, text=True,
                                  timeout=120, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"},
                                  cwd=Path(__file__).resolve().parent.parent)
            assert done.returncode == 0, done.stderr[-3000:]
            run = tmp_path / "w2" / "runs" / "tiny"
        checkpoint = run / "checkpoints" / "checkpoint-1"
        weights.append(_weights(checkpoint))
        history = json.loads((checkpoint / "trainer_state.json").read_text())["log_history"]
        evals.append([h["eval_loss"] for h in history if "eval_loss" in h])
    ds = D.TokenizedDataset(next((tmp_path / "cache").glob("*/tokens.npy")).parent, D.TRAIN)
    targets = [sum(t != D.IGNORE for i in g for t in ds[i]["labels"]) for g in balance_tokens(list(range(4)), ds.lengths, 2)]
    assert targets[0] != targets[1]
    base = _weights(tiny_model)
    assert any(not torch.equal(weights[0][k], base[k]) for k in base)
    for k in base:
        torch.testing.assert_close(weights[1][k], weights[0][k], rtol=1e-4, atol=1e-6)
    assert len(evals[0]) >= 1 and evals[1] == pytest.approx(evals[0], rel=1e-5)


def test_chat_template_resolves_from_the_working_directory(tmp_path, monkeypatch):
    """Outside an editable install the package is not in the checkout: a relative template path is
    found in the working directory first, then next to the package; absolute paths stay."""
    from czech_train.data import resolve_template
    rel = "configs/training/templates/chatml.jinja"
    assert resolve_template(rel).read_text() == (Path(__file__).parent.parent / rel).read_text()
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "x.jinja").write_text("{{ messages }}")
    monkeypatch.chdir(tmp_path)
    assert resolve_template("t/x.jinja") == tmp_path / "t" / "x.jinja"
    assert resolve_template(tmp_path / "t" / "x.jinja") == tmp_path / "t" / "x.jinja"
    with pytest.raises(FileNotFoundError, match="missing.jinja"):
        resolve_template("missing.jinja")


# ---------------------------------------------------------------------------------------------------
# Plain-text records and per-file weights (#137 language-model replay)


def text_row(text: str, component: str) -> dict:
    return {"text": text, "meta": {"task_id": "lm.text", "record_id": f"lm.text/{component}",
                                   "sources": [{"component": component, "doc_id": component + "/d"}]}}


def test_plain_text_is_trained_on_every_token_after_a_separator():
    tok = make_tokenizer()
    eos = D.detect_end_token(tok, {}, "eos")
    ids, plen = D.encode_text("Ahoj světe, jak se máš?", tok, eos, D.control_strings(tok))
    assert plen == 1 and ids[0] == eos and ids[-1] == eos     # no BOS: <|endoftext|> separates documents
    assert tok.decode(ids[1:-1]) == "Ahoj světe, jak se máš?"
    assert "<|im_start|>" not in tok.decode(ids)              # no chat template
    labels = D.labels_for(ids, plen)
    assert labels[0] == D.IGNORE and labels[1:] == ids[1:]
    assert D.encode_row({"text": "Ahoj"}, tok, {}, eos) == D.encode_text("Ahoj", tok, eos)
    with pytest.raises(D.EncodeError, match="control_token_in_text"):
        D.encode_text("a <|im_end|> b", tok, eos, D.control_strings(tok))
    with pytest.raises(D.EncodeError, match="invalid_text"):
        D.encode_text("  ", tok, eos)


def test_row_payload_needs_exactly_one_of_messages_and_text():
    assert D.row_payload(text_row("Ahoj", "c")) == {"text": "Ahoj"}
    assert D.row_payload(row("a", "b", "c"))[-1]["content"] == "b"
    with pytest.raises(ValueError, match="either `messages`"):
        D.row_payload({**row("a", "b", "c"), "text": "x"})
    with pytest.raises(ValueError, match="either `messages`"):
        D.row_payload({"meta": {}})


def test_mixed_chat_and_plain_text_cache(tmp_path, tiny_model):
    export = write_export(tmp_path / "t.jsonl")
    plain = tmp_path / "lm.jsonl"
    plain.write_text("".join(json.dumps(text_row("Dobře, děkuji. " * (1 + i % 4), f"lm:{i}"), ensure_ascii=False)
                             + "\n" for i in range(10)))
    cfg = make_cfg(tmp_path, tiny_model, export)
    cfg["data"]["train"] = [str(export), str(plain)]
    cfg["data"]["val_fraction"] = 0.0
    cache = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
    stats = json.loads((cache / "stats.json").read_text())
    lm = stats["splits"]["train"]["tasks"]["lm.text"]
    assert lm["examples"] == 10 and lm["response_tokens"] == lm["tokens"] - 10   # all but the separator
    ds = D.TokenizedDataset(cache, D.TRAIN)
    tasks = ds.tasks
    item = next(ds[i] for i in range(len(ds)) if tasks[ds.index[i][4]] == "lm.text")
    assert item["labels"][0] == D.IGNORE and item["labels"][1:] == item["input_ids"][1:]


def test_train_file_weights_repeat_or_subsample_examples(tmp_path, tiny_model):
    export = write_export(tmp_path / "t.jsonl")
    plain = tmp_path / "lm.jsonl"
    plain.write_text("".join(json.dumps(text_row(f"Text číslo {i}.", f"lm:{i}"), ensure_ascii=False) + "\n"
                             for i in range(200)))

    def build(weight, fraction=0.0):
        cfg = make_cfg(tmp_path / f"w{weight}-{fraction}", tiny_model, export)
        cfg["data"]["train"] = [str(export), {"path": str(plain), "weight": weight}]
        cfg["data"]["val_fraction"] = fraction
        cache = D.build_cache(cfg, num_proc=1, log=lambda *a: None)
        return cache, json.loads((cache / "stats.json").read_text())

    c1, s1 = build(1)
    c2, s2 = build(2)
    _, s05 = build(0.5)
    _, s25 = build(2.5)
    t = lambda s: s["splits"]["train"]["tasks"]                 # noqa: E731
    assert t(s1)["lm.text"]["examples"] == 200 and t(s2)["lm.text"]["examples"] == 400
    assert 70 <= t(s05)["lm.text"]["examples"] <= 130
    assert s05["dropped"]["weight_subsample"] == 200 - t(s05)["lm.text"]["examples"]
    assert 470 <= t(s25)["lm.text"]["examples"] <= 530
    assert t(s2)["corr.a"] == t(s1)["corr.a"]                   # other files unchanged
    # a weighted example is stored once and indexed twice
    assert D.np.load(c2 / "tokens.npy").shape == D.np.load(c1 / "tokens.npy").shape
    # weight 1 written as a dict gives the cache key of a plain path (existing caches stay valid)
    cfg = make_cfg(tmp_path / "plain", tiny_model, export)
    cfg["data"]["train"] = [str(export), str(plain)]
    cfg["data"]["val_fraction"] = 0.0
    assert D.build_cache(cfg, num_proc=1, log=lambda *a: None).name == c1.name
    # validation examples drawn from a weighted file are not repeated
    _, sv = build(3, 0.2)
    val = sv["splits"]["validation"]["tasks"].get("lm.text", {"examples": 0})["examples"]
    assert val > 0 and sv["splits"]["train"]["tasks"]["lm.text"]["examples"] == 3 * (200 - val)


def test_train_file_weight_config_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("CZECH_CORPUS_DATA", "/data")
    p = tmp_path / "c.yaml"
    for bad in ("{path: a.jsonl, weight: 0}", "{path: a.jsonl, weight: -1}", "{weight: 2}",
                "{path: a.jsonl, wieght: 2}", "{path: a.jsonl, weight: true}"):
        p.write_text(f"name: x\nmodel: {{name: m}}\ndata: {{train: [{bad}]}}\n")
        with pytest.raises(ValueError, match="data.train entry"):
            C.load_config(p)
    p.write_text("name: x\nmodel: {name: m}\ndata: {train: [a.jsonl, {path: b.jsonl, weight: 0.5}]}\n")
    assert C.train_files(C.load_config(p)["data"]["train"]) == [("a.jsonl", 1.0), ("b.jsonl", 0.5)]
