"""scripts/fluency_eval.py: behaviour measures and per-prompt resume (#137)."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def fe():
    spec = importlib.util.spec_from_file_location("fluency_eval", ROOT / "scripts" / "fluency_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(output, prompt="Jaké je hlavní město Slovenska?", group="short answer", **kw):
    return {"output": output, "prompt": prompt, "group": group, "stopped": True, "new_tokens": 3, **kw}


def test_short_answers(fe):
    assert fe.measures(row("Bratislava."))["ok"]
    empty = fe.measures(row(""))
    assert empty["empty"] and not empty["ok"]                               # empty is never ok
    # naming a word of the question is an answer, not an echo
    assert fe.measures(row("Praha", prompt="Je hlavním městem Česka Praha, nebo Brno?"))["ok"]
    m = fe.measures(row("Jaké je hlavní město Slovenska?"))
    assert m["echo"] and not m["ok"]


def test_echo_of_the_request_and_copy_of_a_passage(fe):
    req = "Za týden mám pracovní pohovor. Jak se na něj mám připravit?"
    assert fe.measures(row("Jak se na něj mám připravit?", prompt=req, group="advice"))["echo"]
    passage = " ".join(f"slovo{i}" for i in range(60))
    assert fe.measures(row(passage, prompt="Shrň text.\n\n" + passage, group="text processing", doc="d"))["echo"]


def test_length_floor_per_prompt(fe):
    text = "Kompas ukazuje sever. Pomáhá s orientací v terénu i na moři."
    assert fe.measures(row(text, group="constraints"))["short"]               # default floor 15 words
    assert fe.measures(row(text, group="constraints", min_words=8))["ok"]     # the prompt's own floor
    assert not fe.measures(row("Ano.", group="short answer"))["short"]


def test_resume_per_prompt_model_and_mode(fe, tmp_path, monkeypatch):
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join(json.dumps({"id": f"p{i}", "group": "short answer", "prompt": f"Otázka {i}?"},
                                          ensure_ascii=False) + "\n" for i in range(3)), encoding="utf-8")
    val = tmp_path / "v.jsonl.gz"
    with gzip.open(val, "wt") as f:
        f.write("")
    calls = []

    def fake(todo, name, path, args):
        calls.append({m: [p["id"] for p in ps] for m, ps in todo.items()})
        return [{"model": name, "mode": m, "id": p["id"], "group": p["group"], "doc": None, "prompt": p["text"],
                 "output": "Odpověď.", "new_tokens": 2, "stopped": True} for m, ps in todo.items() for p in ps]

    monkeypatch.setattr(fe, "generate", fake)
    out = tmp_path / "out"

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["x", "--prompts", str(prompts), "--validation", str(val),
                                          "--out", str(out), *extra, "M=/m"])
        assert fe.main() == 0

    run()
    assert calls[-1] == {"greedy": ["p0", "p1", "p2"]}
    run("--sample")                                   # greedy done: only the samples are generated
    assert calls[-1] == {"sample": ["p0", "p1", "p2"]}
    n = len(calls)
    run("--sample")
    assert len(calls) == n                            # nothing left
    lines = [json.loads(x) for x in open(out / "outputs.jsonl", encoding="utf-8")]
    assert len(lines) == 6
