"""Tokenizer-independent perplexity (#135): cutting, batching, encoding, aggregation."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

spec = importlib.util.spec_from_file_location(
    "text_perplexity", Path(__file__).resolve().parent.parent / "scripts/text_perplexity.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def test_cut_keeps_whole_words():
    assert tp.cut("  ahoj světe ", 100) == "ahoj světe"
    assert tp.cut("ahoj světe dnes", 12) == "ahoj světe"
    assert tp.cut("ahoj světe dnes", 10) == "ahoj světe"
    assert tp.cut("a" * 20, 10) == "a" * 10


def _model():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()


def test_batched_nll_equals_single_sequences_and_the_library_loss():
    model = _model()
    g = torch.Generator().manual_seed(1)
    seqs = [(torch.randint(1, 50, (n,), generator=g).tolist(), s) for n, s in ((30, 1), (7, 3), (19, 18), (12, 5))]
    batched = tp.nll(model, seqs, max_tokens=90)
    assert batched == pytest.approx([tp.nll(model, [s], 1)[0] for s in seqs], rel=1e-4)
    for (ids, start), v in zip(seqs, batched):
        x = torch.tensor([ids])
        labels = x.clone()
        labels[0, :start] = -100
        assert v == pytest.approx(float(model(input_ids=x, labels=labels).loss) * (len(ids) - start), rel=1e-4)


def _row(model, i, nll, tokens, words=10, chars=50, sha="x", cluster=None, group="clean: a"):
    return {"model": model, "set": "raw", "id": str(i), "cluster": cluster or str(i), "group": group, "sha": sha,
            "words": words, "chars": chars, "tokens": tokens, "nll": nll}


def test_summary_does_not_depend_on_the_number_of_tokens():
    rows = [_row("a", i, 20.0 + i, 10) for i in range(6)] + [_row("b", i, 20.0 + i, 25) for i in range(6)]
    a, b = (next(o for o in tp.summarise(rows, "a") if o["model"] == m and o["group"] == "all") for m in "ab")
    assert a["word_ppl"] == b["word_ppl"] == pytest.approx(math.exp(135 / 60))
    assert a["bpc"] == b["bpc"] == pytest.approx(135 / 300 / math.log(2))
    assert b["bpc_diff"] == 0 and b["bpc_diff_ci"] == [0, 0]
    assert a["token_ppl"] > b["token_ppl"]
    assert a["word_ppl_ci"][0] < a["word_ppl"] < a["word_ppl_ci"][1]


def test_summary_uses_common_texts_and_resamples_sources():
    rows = [_row(m, i, 10.0 * (1 + i % 2), 10, cluster=f"s{i % 2}") for m in "ab" for i in range(8)]
    rows.append(_row("a", 99, 1e6, 10))  # scored by one model only
    o = next(o for o in tp.summarise(rows) if o["group"] == "all" and o["model"] == "a")
    assert (o["texts"], o["sources"], o["dropped"]) == (8, 2, 1)
    assert o["word_ppl"] == pytest.approx(math.exp(1.5))
    assert o["word_ppl_ci"] == pytest.approx([math.exp(1.0), math.exp(2.0)], rel=1e-5)


def test_summary_refuses_different_texts():
    with pytest.raises(SystemExit, match="different texts"):
        tp.summarise([_row("a", 1, 1.0, 5), _row("b", 1, 1.0, 5, sha="y")])


def test_score_and_report_end_to_end(tmp_path, capsys, monkeypatch):
    """Answers are scored exactly as the trainer's validation loss: same tokens, end token included."""
    import gzip

    from test_train import make_cfg, make_tokenizer, row
    from transformers import AutoModelForCausalLM

    from czech_train import data as D

    tok = make_tokenizer()
    final = tmp_path / "final"
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, head_dim=8)).save_pretrained(final)
    tok.save_pretrained(final)
    answers = tmp_path / "val.jsonl"
    answers.write_text("".join(json.dumps(row(f"Oprav: ahoj {i}", "Dobře, děkuji. " * (i % 3 + 1), f"d:{i}"),
                                          ensure_ascii=False) + "\n" for i in range(5)))
    cfg = make_cfg(tmp_path, final, answers)
    cfg["data"].update(train=[str(answers)], val_fraction=0.0)
    (final / "czech_train.json").write_text(json.dumps({
        "run": "tiny", "base_model": {"name": "org/base", "revision": "x"},
        "chat_template_kwargs": cfg["data"]["chat_template_kwargs"], "end_token": tok.eos_token}))
    docs = tmp_path / "docs.jsonl.gz"
    with gzip.open(docs, "wt", encoding="utf-8") as f:
        for i in range(4):
            f.write(json.dumps({"id": f"doc{i}", "source": "wmt" if i == 3 else "wiki", "text_origin": "born_digital",
                                "text": "ahoj světe " * 40}) + "\n")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "score", str(final), "--out", str(out), "--docs", str(docs),
                                     "--answers", str(answers), "--device", "cpu"])
    tp.main()
    rows = [json.loads(x) for x in open(out / "tiny.jsonl")]
    assert {k: sum(r["set"] == k for r in rows) for k in tp.SETS} == {"raw": 3, "chat": 3, "answers": 5}
    assert all("ahoj" not in json.dumps(r) for r in rows)
    ds = D.TokenizedDataset(D.build_cache(cfg, num_proc=1, log=lambda *a: None), D.TRAIN)
    model = AutoModelForCausalLM.from_pretrained(final, dtype=torch.bfloat16)
    expected = {}
    for i in range(len(ds)):
        labels = torch.tensor([list(ds[i]["labels"])])
        n = int((labels != D.IGNORE).sum())
        logits = model(input_ids=torch.tensor([list(ds[i]["input_ids"])])).logits.float()
        expected[i] = (n, float(torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=D.IGNORE,
                                                                   reduction="sum")))
    got = sorted((r["tokens"], r["nll"]) for r in rows if r["set"] == "answers")
    assert [g[0] for g in got] == [e[0] for e in sorted(expected.values())]
    assert sum(g[1] for g in got) == pytest.approx(sum(e[1] for e in expected.values()), rel=5e-3)
    monkeypatch.setattr("sys.argv", ["x", "report", str(out)])
    tp.main()
    assert "word perplexity" in capsys.readouterr().out and (out / "report.md").exists()
