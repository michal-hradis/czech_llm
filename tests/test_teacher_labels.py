"""Metadata genre labels and the two-run teacher label tasks (#34): cls.genre_register,
cls.sentiment_stance, cls.text_type."""

from __future__ import annotations

import json
import re

import pytest

from czech_gen.det.classification import CONFUSABLE, GENRE_LABELS, MENUS, genre_answer, genre_menu, genre_of
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.run import Run
from czech_gen.teacher_ext.agreement import TextTypeTeacher, quoted_share

import gen_corpus
from test_teacher_ext import CAT, _check_and_present, run_tasks
from test_teacher_gen import config

_BASE = gen_corpus.documents


def _documents():
    docs = _BASE()
    extra = [(100, "psp", "administrative", "born_digital", {}), (101, "butlcc", "spoken", "born_digital", {}),
             (102, "butlcc", "news", "born_digital", {}), (103, "ud", "web", "born_digital", {"collection": "Faust"}),
             (104, "butlcc", "other", "born_digital", {}), (105, "semant", "periodical", "ocr", {})]
    for i, src, genre, origin, more in extra:
        docs.append(gen_corpus._doc(i, "train", source=src, genre=genre, text_origin=origin, period="2010+",
                                    year=2015, **more))
    return docs


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_corpus, "documents", _documents)
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def test_reliable_genres_only():
    assert genre_of({"source": "psp", "genre": "administrative"}) == "administrative"
    assert genre_of({"source": "butlcc", "genre": "other"}) is None
    assert genre_of({"source": "semant", "genre": "periodical"}) is None          # guessed from the title
    assert genre_of({"source": "ud", "genre": "web", "collection": "Faust (user requests to MT)"}) is None
    assert genre_of({"source": "ud", "genre": "fiction", "collection": "FicTree (Czech fiction)"}) == "fiction"
    names = [n for d, alts in GENRE_LABELS.values() for n in (d, *alts)]
    assert len(names) == len(set(names))                                           # every wording maps back


GENRE = {"cls.genre_register": {"n": 6, "sampler": "genre_passage", "generator": "metadata_genre",
                                "length_words": [30, 200],
                                "parameters": {"dimension": "genre", "label_source": "metadata",
                                               "label_names": {"choice": {"czech_default": 1, "paraphrased": 1}}}}}


def test_metadata_genre(pool, tmp_path):
    run = Run(config(GENRE, mode="production"), pool, CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs)
    by_name = {n: g for g, (d, alts) in GENRE_LABELS.items() for n in (d, *alts)}
    for r in recs:
        doc = pool.get(r["sources"][0]["doc_id"])
        assert doc["source"] not in ("semant",) and doc["genre"] != "other"
        names = r["input"]["label_set"].split(", ")
        assert names[-1] == "jiné" and 4 <= len(names) <= 5
        offered = [by_name[n] for n in names[:-1]]
        assert any(set(offered) <= set(m) for m in MENUS)
        label = r["target"]["labels"][0]
        if label == "jiné":
            assert doc["genre"] not in offered
        else:
            assert by_name[label] == doc["genre"]
    _check_and_present(run, pool, recs)


def test_genre_menu_does_not_depend_on_the_gold_genre():
    """The label set is drawn from the rng alone (no gold argument); the gold only decides whether
    the passage is used. No menu offers two confusable genres, and every genre is in some menu."""
    import inspect
    import random
    assert list(inspect.signature(genre_menu).parameters) == ["rng"]
    seen = set()
    for i in range(300):
        menu = genre_menu(random.Random(i))
        assert menu == genre_menu(random.Random(i))
        assert not any(frozenset((a, b)) in CONFUSABLE for a in menu for b in menu if a != b)
        seen.update(menu)
    assert seen == set(GENRE_LABELS) == {g for m in MENUS for g in m}
    # the answer: the gold if offered, jiné if left out and not confusable, else unusable
    assert genre_answer("news", ["news", "fiction"]) == "news"
    assert genre_answer("fiction", ["news", "spoken"]) == "jiné"
    assert genre_answer("web", ["news", "fiction"]) is None


def _labels_of(content: str) -> list[str]:
    block = re.search(r"(?:Labels:|Possible answers[^\n]*:)\n((?:- [^\n]*\n?)+)", content).group(1)
    return re.findall(r"^- ([^\n—]+?)(?: — .*)?$", block, re.M)


def agree(req, attempt):
    """Picks the first label of run A's order and the last of run B's (B lists them reversed):
    the same label, except when it is jiné (kept last in both)."""
    c = req["messages"][1]["content"]
    labels = _labels_of(c)
    if "PARAGRAPHS:" in c:
        n = len(re.findall(r"^\[\d+\]$", c, re.M))
        first = sorted(x for x in labels if x not in ("jiné", "citace"))[0]
        return json.dumps({"paragraphs": {str(i): [first] for i in range(1, n + 1)}}, ensure_ascii=False)
    pick = sorted(labels)[0]
    return json.dumps({"label": pick}, ensure_ascii=False)


def disagree(req, attempt):
    labels = _labels_of(req["messages"][1]["content"])
    return json.dumps({"label": labels[0]}, ensure_ascii=False)         # A: first, B: first of reversed


LABELS = {
    "cls.genre_register": {"n": 4, "sampler": "label_passage", "generator": "genre_register_teacher",
                           "length_words": [30, 200],
                           "parameters": {"dimension": {"choice": {"register": 1, "document_type": 1}},
                                          "label_source": "teacher", "label_names": "czech_default"}},
    "cls.sentiment_stance": {"n": 3, "sampler": "label_passage", "generator": "sentiment_teacher",
                             "length_words": [30, 200],
                             "parameters": {"dimension": {"choice": {"sentiment": 1, "emotion": 1}},
                                            "granularity": "with_mixed"},
                             "select": {"genre": ["news", "spoken", "administrative"]}},
    "cls.text_type": {"n": 3, "sampler": "text_type_items", "generator": "text_type_teacher",
                      "length_words": [10, 400], "item_words": [10, 150],
                      "parameters": {"n_items": {"choice": {1: 1, 2: 1}}, "multi_label": False}},
}


def test_two_agreeing_runs(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, LABELS, agree)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert {r["task_id"] for r in acc} == set(LABELS)
    for r in acc:
        if r["task_id"] == "cls.text_type":
            assert set(r["target"]["per_item"]) == set(r["input"]["items"])
        else:
            assert r["target"]["labels"][0] in r["input"]["label_set"].split(", ")
    _check_and_present(run, pool, recs)


def test_disagreeing_runs_are_rejected(pool, tmp_path):
    tasks = {k: v for k, v in LABELS.items() if k == "cls.sentiment_stance"}
    run, rep, recs = run_tasks(pool, tmp_path, tasks, disagree)
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs)
    assert all("disagree" in " ".join(r["validation"]["problems"]) for r in recs)


def test_citation_needs_quotation_marks():
    assert quoted_share("„Nikdy jsem s ničím takovým nesouhlasil,“ prohlásil starosta.") >= 0.6
    assert quoted_share("Starosta řekl, že nesouhlasí.") == 0
    g = TextTypeTeacher(None)
    inst = {"input": {"items": {"a": "Starosta řekl, že s tím nesouhlasí a že zastupitelstvo rozhodne jinak.",
                                "b": "„Nikdy jsem s ničím takovým nesouhlasil, a nikdy nebudu,“ prohlásil starosta."},
                      "label_set": "zpráva, názor, reklama, citace, jiné"},
            "parameters": {"multi_label": False}}
    with pytest.raises(Reject, match="citace"):
        g.parse_part(inst, "a", json.dumps({"paragraphs": {"1": ["citace"], "2": ["citace"]}}))
    assert g.parse_part(inst, "a", json.dumps({"paragraphs": {"1": ["zpráva"], "2": ["citace"]}})) == \
        {"a": ["zpráva"], "b": ["citace"]}
    with pytest.raises(Reject, match="disagree"):
        g.combine(inst, {"a": {"a": ["zpráva"], "b": ["citace"]}, "b": {"a": ["názor"], "b": ["citace"]}})


def test_two_requests_list_the_labels_in_two_orders():
    g = TextTypeTeacher(None)
    inst = {"input": {"items": {"a": "Text jedna.", "b": "Text dva."},
                      "label_set": "zpráva, názor, reklama, citace, oznámení, jiné"},
            "parameters": {"multi_label": True}}
    reqs = g.requests(inst)
    a, b = (_labels_of(reqs[k]["messages"][1]["content"]) for k in ("a", "b"))
    assert a[-1] == b[-1] == "jiné" and a[:-1] == list(reversed(b[:-1]))
