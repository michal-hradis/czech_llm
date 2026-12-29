"""scripts/lm_replay.py: plain Czech text for language-model replay (#137)."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

from czech_bench.text import words
from czech_gen.det import writing
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_train import data as D
from test_gen_writing import SCORER, _news, _score_file, _wiki

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lm_replay", ROOT / "scripts/lm_replay.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def make_pool(docs):
    return SourcePool(docs, Exclusions.fixture("vtest"), ["train"], "vtest", "b" * 64)


def scores(tmp_path, docs, bad=()):
    """Every document scored inside the band, except those in `bad` (far above it)."""
    recs = []
    for d in docs:
        n = len(d["text"])
        nll = 9.0 if d["id"] in bad else 2.5
        recs.append({"id": d["id"], "source": d["source"], "text_sha1": writing.text_sha1(d["text"]),
                     "windows": [[0, n, 200, 200 * nll]]})
    recs += [{"id": f"x{k}", "source": s, "windows": [[0, 10, 100, 100 * (2 + k / 20)]]}
             for k in range(20) for s in ("wikipedia", "butlcc")]
    return {"file": str(_score_file(tmp_path, recs)), "quantiles": [0.0, 0.95], "scorer": SCORER}


def args(tmp_path, *extra):
    return R.parser().parse_args(["--out", str(tmp_path / "o.jsonl"), "--source-rules", "--words", "100000",
                                  "--mixture", "wikipedia=1,butlcc=1", "--passage-words", "30", "90", *extra])


def test_passages_are_whole_paragraphs_within_the_length_range():
    doc = _wiki(1)
    spans = R.passages(doc, 30, 90, random.Random(0))
    assert spans
    for a, b in spans:
        assert 30 <= len(words(doc["text"][a:b])) <= 90
        assert a == 0 or doc["text"][a - 1] == "\n"                    # starts at a paragraph
        assert b == len(doc["text"]) or doc["text"][b] == "\n"           # ends at one
    assert all(b1 <= a2 for (_, b1), (a2, _) in zip(spans, spans[1:]))  # no overlap


def test_build_writes_plain_text_rows_with_sources(tmp_path):
    docs = [_wiki(i) for i in range(6)] + [_news(i) for i in range(6)]
    q = scores(tmp_path, docs, bad={docs[0]["id"]})
    res = R.build(args(tmp_path), make_pool(docs), q)
    rows, man = res["rows"], res["manifest"]
    assert rows and man["examples"] == len(rows) and set(man["words"]) == {"wikipedia", "butlcc"}
    for r in rows:
        assert set(r) == {"text", "meta"} and r["meta"]["task_id"] == "lm.text"
        src = r["meta"]["sources"][0]
        doc = next(d for d in docs if d["id"] == src["doc_id"])
        assert doc["text"][src["start"]:src["end"]].strip() == r["text"]
        assert src["component"] == doc["component"]                       # the trainer's split unit
        assert D.row_payload(r) == {"text": r["text"]}
    assert docs[0]["id"] not in {r["meta"]["sources"][0]["doc_id"] for r in rows}   # outside the band
    assert man["skipped"]["outside_quality_band"] >= 1
    assert max(sum(r["meta"]["sources"][0]["doc_id"] == d["id"] for r in rows) for d in docs) <= 2


def test_chat_format_and_budget(tmp_path):
    docs = [_wiki(i) for i in range(6)] + [_news(i) for i in range(6)]
    q = scores(tmp_path, docs)
    res = R.build(args(tmp_path, "--format", "chat", "--words", "200"), make_pool(docs), q)
    rows = res["rows"]
    assert rows and all(r["meta"]["task_id"] == "lm.text_chat" for r in rows)
    assert all(r["messages"][0]["content"] in R.CHAT_REQUESTS for r in rows)
    assert res["manifest"]["words_total"] < 200 + 2 * 90                  # stops once each source's budget is met


def test_main_refuses_to_overwrite(tmp_path):
    out = tmp_path / "o.jsonl"
    out.write_text("")
    try:
        R.main(["--out", str(out)])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("expected an error")
