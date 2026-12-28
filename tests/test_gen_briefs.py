"""Teacher-written briefs for human texts (#141, czech_gen/teacher_ext/briefs.py):
gen.brief_for_text (stub teacher) -> gen.text_from_brief_teacher (the human text verbatim)."""

from __future__ import annotations

import json
import re

import pytest

import gen_corpus
from czech_bench.text import words
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.teacher_ext import briefs
from czech_gen.validate import check_record
from test_gen_writing import SENTS, _news, _web, _wiki, para
from test_teacher_gen import CAT, Mock, config

STORY = ("Bylo jednou jedno malé město pod horami, kde žil chudý švec se svou ženou a třemi dětmi v nízké chalupě. "
         "Každého rána vstával před svítáním, rozdělal oheň a pracoval až do noci, aby rodina neměla hlad. ")


def _story(i):
    text = "\n".join([STORY + SENTS[(i + k) % len(SENTS)] + " " + SENTS[(i + k + 1) % len(SENTS)] for k in range(4)])
    return gen_corpus._doc(600 + i, "train", source="wikisource", genre="fiction", text_origin="transcription",
                           period="1850-1899", year=1880, title=f"Sbírka/O ševci {i}", group_id=f"ws:{i}", text=text)


@pytest.fixture
def pool():
    docs = [_wiki(i) for i in range(8)] + [_news(i) for i in range(6)] + [_web(i) for i in range(4)] + \
        [_story(i) for i in range(6)]
    for d in docs[8:18]:                         # BUT-LCC: restricted in the real dataset
        d["license"] = {"id": "butlcc", "redistribution": "restricted"}
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _title(prompt: str) -> str:
    m = re.search(r"„([^“]+)“", prompt)
    return m.group(1) if m else "obec"


def good_brief(req, attempt):
    """A stub teacher: a brief that passes the gates for the fixture texts."""
    c = req["messages"][1]["content"]
    style = re.search(r"Brief style: (\w+)", c).group(1)
    detail = re.search(r"Level of detail: (\w+)", c).group(1)
    t = _title(c)
    if style == "key_points":
        body = ["poloha a velikost obce", "dějiny od středověku po dnešek", "řemesla dávné minulosti", "dnešní cestovní ruch a slavnosti"]
        return json.dumps({"body": body[:3] if detail == "low" else body})
    if style == "outline":
        return json.dumps({"body": ["Poloha obce a její okolí", "Dějiny od středověku po dnešek", "Současný život a cestovní ruch"]})
    if style == "summary":
        return json.dumps({"zadani": "Obec s bohatou historií sahající do středověku dnes láká návštěvníky hlavně na tradiční dřevěné stavby a slavnosti."})
    if style == "constraints":
        return json.dumps({"zadani": f"Napiš text o tématu {t} pro běžné čtenáře, kteří o něm zatím nic nevědí. Piš věcně, srozumitelně a souvisle, bez seznamů a nadpisů."})
    return json.dumps({"zadani": f"Napiš pro zvídavé čtenáře krátký a srozumitelný text na téma {t}, ať vědí to hlavní."})


def copying_first(req, attempt):
    """Copies a sentence of the text first; corrected after the feedback."""
    if attempt == 1:
        c = req["messages"][1]["content"]
        text = re.search(r"<<<\n(.*?)\n>>>", c, re.S).group(1)
        first = re.split(r"(?<=\.)\s", text)[0]
        style = re.search(r"Brief style: (\w+)", c).group(1)
        if style in briefs.LIST_STYLES:
            return json.dumps({"body": [first, "další body", "závěr"]})
        return json.dumps({"zadani": "Napiš text: " + first})
    return good_brief(req, attempt)


TASKS = {
    "gen.brief_for_text": {
        "n": 16, "sampler": "brief_source", "generator": "brief_teacher", "length_words": [40, 450],
        "parameters": {"brief_style": {"choice": {s: 1 for s in briefs.STYLES}}, "detail": "medium"}},
    "gen.text_from_brief_teacher": {
        "n": 16, "from_task": "gen.brief_for_text", "sampler": "brief_from_record", "generator": "brief_original"},
}


def _run(pool, tmp_path, tasks, teacher):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    return run, recs, mock


def test_gates():
    text = " ".join(SENTS)
    p = {"brief_style": "instruction", "detail": "medium"}
    ok = "Napiš pro turisty krátký článek o obci v údolí, její minulosti a dnešních slavnostech."
    assert briefs.brief_problems(p, ok, text) == []
    copied = "Napiš text, kde zazní: první písemná zmínka o ní pochází ze čtrnáctého století."
    assert any("copied" in x for x in briefs.brief_problems(p, copied, text))
    assert any("refers to the text" in x for x in briefs.brief_problems(
        p, "Napiš podle výše uvedeného textu článek o obci, jejích řemeslech a turistech.", text))
    assert any("states a length" in x for x in briefs.brief_problems(
        p, "Napiš o obci v údolí článek o 200 slovech pro turisty a místní spolky.", text))
    assert any("not in the text" in x for x in briefs.brief_problems(
        p, "Napiš článek o obci, kterou v roce 1350 založil Karel Veliký, pro turisty.", text))
    assert any("request" in x for x in briefs.brief_problems(
        p, "Obec v údolí s dlouhou historií a turistickým ruchem a spoustou slavností.", text))
    assert any("English" in x for x in briefs.brief_problems(
        p, "Napiš article about the village and its history pro turisty v údolí.", text))
    assert any("words" in x for x in briefs.brief_problems(p, "Napiš o obci.", text))
    s = {"brief_style": "summary", "detail": "low"}
    assert briefs.brief_problems(s, "Obec v údolí láká turisty na dřevěné stavby a slavnosti.", text) == []
    assert any("summary" in x for x in briefs.brief_problems(s, "Napiš o obci v údolí pro turisty a návštěvníky.", text))
    k = {"brief_style": "key_points", "detail": "medium"}
    items = briefs.render_brief("key_points", ["poloha obce v malebném údolí", "dějiny obce od středověku", "tradiční řemesla minulosti", "turisté a místní slavnosti"])
    assert briefs.brief_items("key_points", items)[0] == "poloha obce v malebném údolí"
    assert briefs.brief_problems(k, items, text) == []
    assert any("items" in x for x in briefs.brief_problems(k, briefs.render_brief("key_points", ["obec", "údolí"]), text))
    # a name in the title is grounded although the text does not repeat it
    assert briefs.ungrounded("instruction", "Napiš o obci Lhota.", text, "Lhota 3") == []
    assert briefs.ungrounded("instruction", "Napiš o obci Lhota.", text, "") == ["name Lhota"]
    assert briefs.shared_ngram("a b c d e f g h", "x a b c d e f g h y") == "a b c d e f g h"
    assert briefs.content4_share("dlouhé slovo navíc každé", "dlouhé slovo navíc každé") == 1.0


def test_prose_work_span():
    d = _story(0)
    cls, (a, b) = briefs.prose_work_span(d, "long")
    assert cls in ("medium", "long") and a == 0 and d["text"][b - 1] == "."
    verse = dict(d, text="Jdu říší strnulou, a všechno přísně mlčí.\nAž v dálné obzory je všude bílý sníh.")
    assert briefs.prose_work_span(verse, "short") is None
    assert briefs.work_title({"title": "Sbírka/O ševci (Němcová)"}) == "O ševci"


def test_brief_records(pool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, TASKS, good_brief)
    up = {r["record_id"]: r for r in recs if r["task_id"] == "gen.brief_for_text"}
    acc_up = [r for r in up.values() if r["validation"]["status"] == "accepted"]
    down = [r for r in recs if r["task_id"] == "gen.text_from_brief_teacher"]
    assert len(acc_up) >= 8 and len(down) == len(acc_up)
    styles = {r["parameters"]["brief_style"] for r in acc_up}
    assert {"key_points", "summary", "outline"} <= styles
    pres = Presenter(CAT)
    for r in down:
        u = up[r["strata"]["from_record"]]
        assert r["validation"]["status"] == "accepted", r["validation"]
        assert r["target"]["text"] == u["input"]["text"]
        field = briefs.FIELD_OF_STYLE[r["parameters"]["brief_style"]]
        assert r["input"] == {field: u["target"]["text"]}
        if u["parameters"]["text_type"] == "prose_work":
            assert u["parameters"]["brief_style"] in ("instruction", "constraints")
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        for epoch in range(3):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][1]["content"] == r["target"]["text"]
            msg = ex["messages"][0]["content"]
            if field == "brief":
                assert u["target"]["text"] in msg
            else:
                assert u["target"]["text"].split("\n")[0] in msg
            assert re.search(r"\d+ slov", msg)                        # the length clause, from the target
    for r in acc_up:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
    # tampering is detected
    t = json.loads(json.dumps(down[0]))
    t["input"] = {k: v + " Navíc." for k, v in t["input"].items()}
    assert run.generators["gen.text_from_brief_teacher"].validate(t, t["target"])


def test_restricted_sources_never_reach_the_teacher(pool, tmp_path):
    tasks = {"gen.brief_for_text": {**TASKS["gen.brief_for_text"], "n": 30}}
    run = Run(config(tasks, redistribution=["allowed"]), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(good_brief))
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    docs = {s["doc_id"] for r in recs for s in r["sources"]}
    assert docs and all(pool.get(d)["license"]["redistribution"] == "allowed" for d in docs)
    assert not any(d.startswith("butlcc") for d in docs)
    with pytest.raises(SpecError, match="run setting"):   # one policy: no per-task source filter
        Run(config({"gen.brief_for_text": {**TASKS["gen.brief_for_text"], "redistribution": ["allowed"]}}), pool, CAT)


def test_copying_is_retried(pool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, TASKS, copying_first)
    acc = [r for r in recs if r["task_id"] == "gen.brief_for_text" and r["validation"]["status"] == "accepted"]
    assert acc and any("~a2" in c["id"] for c in mock.calls)
    fb = [c for c in mock.calls if "~a2" in c["id"]][0]["messages"][-1]["content"]
    assert "copied" in fb


def test_request_mentions_style_detail_and_title(pool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, TASKS, good_brief)
    c = mock.calls[0]["messages"][1]["content"]
    assert "Brief style:" in c and "Level of detail: medium" in c and "Do not state any length" in c
    assert len(words(c)) < 1200
