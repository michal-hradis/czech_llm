"""gen.continue and gen.text_from_brief: human-written targets from real documents (#137,
czech_gen/det/writing.py)."""

from __future__ import annotations

import gzip
import json

import pytest

import gen_corpus
from czech_bench.text import words
from czech_gen.det import writing
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401

SENTS = ["Obec leží v malebném údolí nad řekou a žije v ní přibližně osm set obyvatel.",
         "První písemná zmínka o ní pochází ze čtrnáctého století, kdy patřila klášteru.",
         "V devatenáctém století se zde rozvinulo tkalcovství a později i sklářství.",
         "Dnes je obec vyhledávaným cílem turistů, kteří obdivují zdejší roubené domy.",
         "Místní spolky každoročně pořádají pouť, hasičské slavnosti a vánoční jarmark.",
         "Nedaleko obce se nachází přírodní rezervace s chráněnými druhy orchidejí."]


def para(k: int, n: int = 4) -> str:
    return " ".join(SENTS[(k + j) % len(SENTS)] for j in range(n))


def _wiki(i):
    text = (f"{para(i)}\n\n{para(i + 1)}\n\nHistorie\n\n{para(i + 2, 5)}\n\n{para(i + 3, 5)}\n\n"
            f"Kultura\n{para(i + 4, 6)}\n\n{para(i + 5, 6)}")
    text = text.replace("Obec leží", f"Lhota {i} leží", 1)
    return gen_corpus._doc(300 + i, "train", source="wikipedia", genre="encyclopedic", text_origin="born_digital",
                           period="2010+", year=2020, title=f"Lhota {i}", group_id=f"wikipedia:{i}", text=text)


def _news(i):
    head = f"V obci Lhota {i} otevřeli novou knihovnu pro děti"
    text = f"{head}\n{para(i, 2)}\n{para(i + 1, 4)}\n{para(i + 2, 5)}\n{para(i + 3, 5)}"
    return gen_corpus._doc(400 + i, "train", source="butlcc", genre="news", text_origin="born_digital",
                           period="2010+", year=2021, title=f"{head} - Deník.cz", collection="cs_media",
                           group_id=f"butlcc:n{i}", text=text, meta={"year_semantics": "approximate (Czech news media)",
                                                                     "prose_fraction": 1.0})


def _web(i):
    title = f"Jak pečovat o roubené domy v obci Lhota {i}"
    text = f"Domů\nO nás\n{title}\n{para(i, 4).replace('Obec', 'Roubené domy v obci', 1)}\n{para(i + 1, 5)}\n{para(i + 2, 5)}"
    return gen_corpus._doc(500 + i, "train", source="butlcc", genre="web", text_origin="born_digital",
                           period="2010+", year=2022, title=f"{title} | Chalupář.cz", collection="hplt",
                           group_id=f"butlcc:w{i}", text=text, meta={"year_semantics": "approximate (HPLT)",
                                                                     "prose_fraction": 0.95})


@pytest.fixture
def pool():
    docs = [_wiki(i) for i in range(8)] + [_news(i) for i in range(8)] + [_web(i) for i in range(6)]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_prose_heading_and_titles():
    assert writing.is_prose(SENTS[0]) and not writing.is_prose("Historie")
    assert not writing.is_prose("Krátká věta.")                              # fewer than 6 words
    assert not writing.is_prose("Seznam položek: | a | b | c | d | e | f.")    # markup
    assert writing.is_heading("Historie") and not writing.is_heading(SENTS[0])
    assert writing.web_title("Skladování kávy v domácích podmínkách - Roast Different") == \
        "Skladování kávy v domácích podmínkách"
    assert writing.web_title("Produkty | Firma") is None                      # too short to name a text
    assert writing.balanced("Řekl: „Ano.“") and not writing.balanced("Napsala: „Neboť pokud")
    assert writing.repeats_title("Jak pečovat o roubené domy. Domy jsou...", "Jak pečovat o roubené domy")
    assert writing.length_class(100) == "short" and writing.length_class(300) == "long"
    assert writing.length_class(500) is None


def test_continuation_records(pool, tmp_path):
    spec = task("gen.continue", 12, length_words=[30, 120],
                parameters={"length": {"choice": {"sentence": 1, "paragraph": 1, "long": 1}},
                            "cut": {"choice": {"sentence_end": 1, "mid_sentence": 1}}})
    run, _, _, recs = run_tasks(pool, tmp_path, spec)
    acc = accepted(recs, "gen.continue")
    assert len(acc) >= 8
    pres = Presenter(CAT)
    for r in acc:
        src = {s["field"]: s for s in r["sources"]}
        text = pool.get(src["text"]["doc_id"])["text"]
        assert not text[src["text"]["end"]:src["continuation"]["start"]].strip()     # right after the input
        assert r["target"]["text"] == text[src["continuation"]["start"]:src["continuation"]["end"]]
        if r["parameters"]["length"] == "long":
            assert 150 <= len(words(r["target"]["text"])) <= 450 and r["parameters"]["cut"] == "sentence_end"
        if r["parameters"]["cut"] == "mid_sentence":
            assert r["input"]["text"][-1] not in ".!?"
        assert check_record(r, pool, CAT, run.generators["gen.continue"], run.expected_provenance()) == []
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and ex["messages"][1]["content"] == r["target"]["text"]


def test_brief_records(pool, tmp_path):
    spec = task("gen.text_from_brief", 22, length_words=[1, 80],
                parameters={"given": {"choice": {"title": 1, "title_lead": 1}}})
    run, _, _, recs = run_tasks(pool, tmp_path, spec)
    acc = accepted(recs, "gen.text_from_brief")
    kinds = {r["parameters"]["text_type"] for r in acc}
    assert len(acc) >= 10 and {"news_article", "web_article"} <= kinds and kinds & {"encyclopedia_lead",
                                                                                    "encyclopedia_section"}
    pres = Presenter(CAT)
    for r in acc:
        p, inp = r["parameters"], r["input"]
        assert writing.length_class(len(words(r["target"]["text"]))) == p["length"]
        assert ("lead" in inp) == (p["given"] == "title_lead")
        assert ("section" in inp) == (p["text_type"] == "encyclopedia_section")
        if p["text_type"] == "web_article":
            assert inp["title"].startswith("Jak pečovat") and "Chalupář" not in inp["title"]
            assert r["derived"][0]["kind"] == "generated"
        assert check_record(r, pool, CAT, run.generators["gen.text_from_brief"], run.expected_provenance()) == []
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and inp["title"] in ex["messages"][0]["content"]
        assert ex["messages"][1]["content"] == r["target"]["text"]


def test_quality_band(tmp_path):
    doc = _wiki(0)
    q = tmp_path / "q.jsonl.gz"
    n = len(doc["text"])
    with gzip.open(q, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"id": doc["id"], "source": "wikipedia", "collection": None, "text_origin": "born_digital",
                            "windows": [[0, n // 2, 100, 100 * 2.3], [n // 2, n, 100, 100 * 5.0], [n, n + 5, 20, 20 * 9.0]]}) + "\n")
        for k in range(20):                                    # the rest of the group, perplexity e^2..e^3
            f.write(json.dumps({"id": f"x{k}", "source": "wikipedia", "collection": None,
                                "text_origin": "born_digital", "windows": [[0, 10, 100, 100 * (2 + k / 20)]]}) + "\n")
    spec = {"quality": {"file": str(q), "quantiles": [0.0, 0.9]}}         # the top window is out
    assert writing.quality_ok(spec, doc, [(0, 10)])                # first window inside the band
    assert not writing.quality_ok(spec, doc, [(0, n)])             # the second one is far above it
    assert not writing.quality_ok(spec, dict(doc, id="other"), [(0, 10)])     # not scored
    assert writing.quality_ok({}, doc, [(0, n)])                   # no quality file configured
