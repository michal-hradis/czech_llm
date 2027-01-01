"""Real texts from detailed instructions (#185, czech_gen/teacher_ext/instructed.py)."""

from __future__ import annotations

import json
import re

import pytest

import gen_corpus
from czech_bench.text import words
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.teacher_ext import instructed as ins
from czech_gen.validate import check_record
from test_gen_briefs import _run, _story
from test_gen_writing import _news, _web, _wiki, para
from test_teacher_gen import CAT

TEXT = ("Ve středu otevřeli v Brně novou knihovnu. Stavba stála 40 milionů korun a navrhl ji architekt Jan Novák. "
        "Slavnostně ji předal primátor Petr Dvořák, podle něhož ji ročně navštíví 20 tisíc čtenářů.\n"
        "Uvnitř je dětské oddělení, studovna i kavárna. Otevřeno bude každý den kromě pondělí, vstup zůstává zdarma. "
        "Knihovna nahradila starou budovu, která po povodni zůstala dlouhá léta prázdná a chátrala.")
P = {"text_type": "news", "aspects": "facts", "detail": "normal", "voice": "ty", "layout": "paragraph",
     "instruction_language": "cs", "grounding": "grounded"}
GOOD = ("Napiš zprávu o tom, že Brno má novou knihovnu za 40 milionů podle návrhu Jana Nováka. Přidej, co o ní řekl primátor "
        "Dvořák a co v ní lidé najdou.")


def _debate(i):
    text = (f"(17.20 hodin)\n\n(pokračuje Bublan)\n\n{para(i, 3)}\n\nMístopředseda PSP Lubomír Zaorálek: {para(i, 5)}\n\n"
            f"{para(i + 1, 5)}\n\nPoslankyně Ivana Řápková: {para(i + 2, 6)}\n\nPředseda PSP Jan Novák: Děkuji. {para(i, 3)}")
    return gen_corpus._doc(700 + i, "train", source="psp", genre="administrative", text_origin="transcription", period="2010+",
                           year=2012, title=f"Stenozáznam {i}", group_id=f"psp:{i}", text=text)


@pytest.fixture
def pool():
    docs = [_wiki(i) for i in range(6)] + [_news(i) for i in range(6)] + [_web(i) for i in range(4)] + \
        [_story(i) for i in range(6)] + [_debate(i) for i in range(4)]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def teacher(req, attempt):
    """A stub that follows the prompt: the stated extent, the facts of the text, layout and language."""
    c = req["messages"][1]["content"]
    text = re.search(r"<<<\n(.*?)\n>>>", c, re.S).group(1)
    lo, hi = map(int, re.search(r"Length: (\d+) to (\d+) words", c).groups())
    names = " a ".join(dict.fromkeys(ins.text_facts(text)))
    m = re.search(r"- its extent: (.*)", c)
    ext = ""
    if m:
        w = re.search(r"about (\d+) words", m.group(1))
        s = re.search(r"(\d+) (sentence|paragraph)", m.group(1))
        ext = f" Stačí {w.group(1)} slov." if w else f" Stačí {s.group(1)} {'vět' if s.group(2) == 'sentence' else 'odstavců'}."
    if "- Language: English" in c:
        out = f"Please write a Czech text about {names or 'life'} for people who like such things."
        out += (f" Use {w.group(1)} words." if w else f" Use {s.group(1)} {s.group(2)}s.") if m else ""
    else:
        out = f"Potřebuji text, kde bude řeč i o {names or 'životě'}, hezky česky a srozumitelně pro každého.{ext}"
    pad = ["klidně", "trochu", "volněji", "podle", "tvého", "uvážení", "hlavně", "ale", "živě", "poutavě"]
    if "one or two sentences of request" in c:
        out += "\n- srozumitelnost\n- " + " ".join(pad)
        pad = pad[::-1]
    while len(words(out)) < lo:
        out += " " + " ".join(pad)
    return json.dumps({"zadani": out})


TASKS = {
    "gen.instruction_for_text": {
        "n": 24, "sampler": "instruction_source", "generator": "instruction_teacher", "length_words": [40, 700],
        "parameters": {"detail": {"choice": {"brief": 1, "normal": 2, "detailed": 1}},
                       "voice": {"choice": {v: 1 for v in ins.VOICES}}, "layout": {"choice": {"paragraph": 2, "list": 1}},
                       "instruction_language": {"choice": {"cs": 4, "en": 1}}}},
    "gen.text_from_instruction": {"n": 24, "from_task": "gen.instruction_for_text", "sampler": "instruction_from_record",
                                  "generator": "instruction_original"},
}


def test_records(pool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, TASKS, teacher)
    up = {r["record_id"]: r for r in recs if r["task_id"] == "gen.instruction_for_text"}
    acc = [r for r in up.values() if r["validation"]["status"] == "accepted"]
    down = [r for r in recs if r["task_id"] == "gen.text_from_instruction"]
    assert len(acc) >= 8 and len(down) == len(acc), [r["validation"] for r in up.values()]
    assert len({r["parameters"]["text_type"] for r in up.values()}) >= 5
    assert len({r["parameters"]["aspects"] for r in up.values()}) > 5
    pres = Presenter(CAT)
    for r in down:
        u = up[r["strata"]["from_record"]]
        assert r["validation"]["status"] == "accepted" and r["target"]["text"] == u["input"]["text"]
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        for epoch in range(3):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex["messages"][-1]["content"] == r["target"]["text"]
            assert r["input"]["instruction"] in ex["messages"][-2]["content"]
    t = json.loads(json.dumps(down[0]))
    t["input"]["instruction"] += " Navíc."
    assert run.generators["gen.text_from_instruction"].validate(t, t["target"])


def test_speech_is_one_speaker(pool):
    text = _debate(0)["text"]
    runs = ins.speech_runs(text)
    assert len(runs) == 2                                   # the first turn has no name, the last may be cut
    assert text[runs[0][0][0]:runs[0][-1][1]].count("\n\n") == 1
    assert not any("Řápková" in text[a:b] or "Zaorálek" in text[a:b] for r in runs for a, b in r)


def test_speaker_with_a_long_title():
    for x in ("Místopředseda vlády a ministr práce a sociálních věcí ČR Vladimír Špidla: Vážený pane", "Poslankyně Ivana Řápková: Dobrý"):
        assert ins.SPEAKER.match(x)
    for x in ("Navrhuji toto: Jan Novák půjde domů.", "Vážené dámy a pánové, dovolte mi krátkou poznámku."):
        assert not ins.SPEAKER.match(x)


def test_extent():
    assert ins.extent_of(TEXT) == {"words": len(words(TEXT)), "sentences": 6, "paragraphs": 2}
    for s in ("Napiš zhruba 60 slov.", "Stačí dva odstavce.", "Napiš šest vět.", "Rozsah 50 až 70 slov.", "Use two short paragraphs.",
              "Napiš nejvýše 70 slov."):
        assert ins.extent_problems(s, TEXT, True) == [], s
    for s in ("Napiš zhruba 150 slov.", "Stačí tři odstavce.", "Napiš jednu větu.", "Napiš krátký text."):
        assert ins.extent_problems(s, TEXT, True), s
    assert ins.extent_problems("Napiš zhruba 50 slov.", TEXT, False)
    assert ins.extent_problems("Napiš o knihovně za 40 milionů.", TEXT, False) == []


def test_gates():
    bad = lambda p, s: "; ".join(ins.instruction_problems({**P, **p}, s, TEXT))         # noqa: E731
    assert bad({}, GOOD) == ""
    assert "not in the text: name Ostravě" in bad({}, GOOD.replace("Brno", "v Ostravě město"))
    assert "number 45" in bad({}, GOOD.replace("40", "45"))
    assert "refers to the text" in bad({}, GOOD + " Drž se toho, co je v textu.")
    assert "one form of address" in bad({}, GOOD + " Zmiňte i kavárnu.")
    assert "English words: person, third" in bad({}, GOOD + " Piš v third person.")
    assert "insult" in bad({}, GOOD + " Primátora přitom urážej.")
    assert "empty requirement" in bad({}, GOOD + " Piš moderní spisovnou češtinou.")
    assert "stated form" in bad({}, GOOD + " Piš v první osobě.")
    assert "copied" in bad({}, GOOD + " Uvnitř je dětské oddělení, studovna i kavárna. Otevřeno bude každý den.")
    assert "does not ask" in bad({}, GOOD.replace("Napiš zprávu", "Zpráva").replace("Přidej, co", "Co"))
    assert "one paragraph" in bad({}, GOOD + "\n- stručně")
    assert "at least 2 lines" in bad({"layout": "list"}, GOOD)
    assert "in Czech" in bad({"instruction_language": "en"}, "Please write a news report about the new library in Brno designed by "
                             "Jan Novák for 40 million crowns, with what mayor Petr Dvořák said about its readers.")
    assert "specific facts" in bad({}, "Napiš zprávu o nové knihovně, co v ní lidé najdou, kdy má otevřeno, kolik se platí a proč "
                                   "by tam měli zajít i s dětmi.")
