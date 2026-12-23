"""scripts/token_stats.py follows the training adapter (#65 review): template and end tokens as
czech_train.data.build_cache takes them (from `data`, with the template's own end token detected)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from czech_train import data as D


def _fake(monkeypatch):
    calls = {}
    monkeypatch.setattr(D, "resolve_revision", lambda name, rev: "abc123")
    monkeypatch.setattr(D, "pinned", lambda rev: rev)

    def load(name, revision, template=None):
        calls["load"] = (name, revision, template)
        return object()

    def detect(tok, kw, configured=None):
        calls.setdefault("detect", []).append((dict(kw), configured))
        return {None: 2, "eos": 1}[configured]

    monkeypatch.setattr(D, "load_tokenizer", load)
    monkeypatch.setattr(D, "detect_end_token", detect)
    return calls


def test_tokenizer_setup_reads_template_and_end_token_from_data(monkeypatch):
    calls = _fake(monkeypatch)
    cfg = {"model": {"name": "m", "revision": "main", "chat_template": "WRONG", "end_token": "WRONG"},
           "data": {"chat_template": "t.jinja", "chat_template_kwargs": {"enable_thinking": False},
                    "end_token": "eos"}}
    s = D.tokenizer_setup(cfg)
    assert calls["load"] == ("m", "abc123", "t.jinja")
    assert calls["detect"] == [({"enable_thinking": False}, "eos"), ({"enable_thinking": False}, None)]
    assert (s["end_id"], s["template_end"]) == (1, 2)       # configured end token vs the template's own


def test_token_stats_uses_the_adapter_setup():
    path = Path(__file__).resolve().parents[1] / "scripts" / "token_stats.py"
    spec = importlib.util.spec_from_file_location("token_stats", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = path.read_text(encoding="utf-8")
    assert "D.tokenizer_setup(cfg)" in src and "load_config(" in src
    assert 'm.get("chat_template")' not in src and 'm.get("end_token")' not in src
    assert mod.D is D
