"""gen.data_to_text and gen.question_for_answer with a teacher (#34)."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.teacher_ext.generate import (QuestionTeacher, answer_candidates, extra_facts, non_czech_letters,
                                            value_expressed)

import gen_corpus
from test_teacher_ext import _check_and_present, run_tasks

_BASE = gen_corpus.documents


def _documents():
    docs = _BASE()
    docs.append(gen_corpus._doc(110, "train", genre="fiction", title="Zimní večery na vsi", year=1885,
                                meta={"author": "Karel Novotný"}))
    docs.append(gen_corpus._doc(111, "train", genre="nonfiction", title="Paměti obecního písaře", year=1902,
                                meta={"author": "Jan Veselý", "translator": None}))
    docs.append(gen_corpus._doc(112, "train", source="semant", genre="periodical", text_origin="ocr",
                                title="Obecní věstník. 4", year=1911,
                                meta={"record_type": "periodicalitem", "place": "Kolín", "publisher": None}))
    for i, text in ((113, QA_TEXT), (114, QA_TEXT.replace("Josef Novák", "Karel Dvořák"))):
        d = gen_corpus._doc(i, "train", source="wikipedia", genre="encyclopedic", period="2010+", year=2015,
                            text_origin="born_digital")
        d.update(text=text, n_chars=len(text), text_sha1=hashlib.sha1(text.encode()).hexdigest())
        docs.append(d)
    return docs


QA_TEXT = ("Škola v obci byla otevřena v roce 1908 a postavil ji stavitel Josef Novák z Kolína. "
           "Stavba stála 12 000 korun a obec na ni vybrala sbírkou.\n\n"
           "Při škole vznikla knihovna, kterou spravoval řídící učitel. Knihy darovali hlavně místní hospodáři.")


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_corpus, "documents", _documents)
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def test_value_matching():
    assert value_expressed("Božena Němcová", "Text napsala Božena Němcová.")
    assert value_expressed("Božena Němcová", "Dílo Boženy Němcové vyšlo.")
    assert value_expressed("1885", "vyšlo roku 1885")
    assert not value_expressed("1885", "vyšlo roku 18851")
    assert not value_expressed("beletrie", "Román vyšel.")
    rec = {"autor": "Karel Novotný", "rok": "1885"}
    assert extra_facts(rec, "Karel Novotný napsal knihu v roce 1885.") == []
    assert extra_facts(rec, "Karla Novotného kniha vyšla v Praze roku 1885 v 500 výtiscích.") == \
        ["number 500", "name Praze"]
    assert non_czech_letters("Do sprzedaży vstoupila kniha.", "název: Kniha") == ["ż"]
    assert non_czech_letters("Napsal ji Müller.", "autor: Müller") == []


def test_answer_candidates():
    t = "Škola byla otevřena 1. září 1908. Navrhl ji stavitel Josef Kraus z Kolína. Stála 12 000 korun."
    got = [(k, t[a:b]) for k, a, b in answer_candidates(t)]
    assert got == [("date", "1. září 1908"), ("number", "12 000 korun"), ("name", "Josef Kraus"), ("name", "Kolína")]
    assert answer_candidates("Navrhl to Národního výboru a Vám.") == []          # adjectives, pronouns
    # #66: a number of a name is not a count ("Praha 10", "Apollo 11"); a count after a sentence-initial word is
    assert [k for k, _, _ in answer_candidates("Úřad v Praze 10 bylo nutné opravit.")] == ["name"]
    assert [k for k, _, _ in answer_candidates("Mise Apollo 11 přistála na Měsíci.")] == ["name"]
    assert [(k, a) for k, a, _ in answer_candidates("Celkem 25 lidí odešlo.")] == [("number", 7)]
    assert [k for k, _, _ in answer_candidates("Byl tam. Celkem 25 lidí odešlo.")] == ["number"]
    assert [k for k, _, _ in answer_candidates("Přišlo tam 25 lidí.")] == ["number"]


def write_text(req, attempt):
    c = req["messages"][1]["content"]
    data = c.split("DATA (")[1].split("Requirements:")[0]
    vals = {}
    if '{"' in data:
        vals = {k: v for k, v in json.loads(data[data.index("{"):data.rindex("}") + 1]).items() if v}
    elif "| ---" in data:
        rows = [r.strip().strip("|").split("|") for r in data.strip().splitlines() if r.startswith("|")]
        vals = {h.strip(): v.strip() for h, v in zip(rows[0], rows[2]) if v.strip() != "–"}
    else:
        for line in data.splitlines():
            m = re.match(r"(?:- )?([^:]+): (.+)$", line.strip())
            if m and m.group(2) != "–":
                vals[m.group(1)] = m.group(2)
    sent = [f"Údaj {k} je {v}." for k, v in vals.items()]
    text = " ".join(sent[:1] if "Exactly one sentence" in c else sent[:4])
    if "Exactly one sentence" in c:
        text = "Jde o " + ", ".join(f"{k} {v}" for k, v in vals.items()) + "."
    return json.dumps({"text": text}, ensure_ascii=False)


D2T = {"gen.data_to_text": {"n": 4, "sampler": "data_record", "generator": "data_to_text_teacher",
                            "min_fields": 3, "null_share": 1.0,
                            "parameters": {"input_format": {"choice": {"key_value_lines": 1, "json": 1,
                                                                        "table_row": 1, "fact_list": 1}},
                                           "length": "one_sentence", "style": "neutral"}}}


def test_data_to_text(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, D2T, write_text)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc, [r["validation"] for r in recs]
    for r in acc:
        assert "–" not in r["target"]["text"] and "null" not in r["target"]["text"]
    _check_and_present(run, pool, recs)


def test_data_to_text_rejects_additions_and_omissions(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, D2T,
                               lambda req, a: json.dumps({"text": "Kniha vyšla v Praze v roce 1999."}))
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs)
    probs = " ".join(p for r in recs for p in r["validation"]["problems"])
    assert "not expressed" in probs and "not in the data" in probs


def ask(req, attempt):
    c = req["messages"][1]["content"]
    ans = re.search(r'correct answer is exactly "([^"]+)"', c).group(1)
    q = {"1908": "Kdy začala obec vyučovat v nové budově?", "12 000 korun": "Kolik peněz obec za budovu zaplatila?"
         }.get(ans, "Kdo nebo odkud byl muž, který budovu postavil?")
    out = {"otazka": q}
    if "wrong options" in c:
        n = int(re.search(r"Also write (\d+) wrong", c).group(1))
        out["distraktory"] = (["1899", "1912", "1921", "1930"] if ans == "1908" else
                              ["9 000 korun", "15 000 korun", "20 000 korun", "8 000 korun"] if ans[0].isdigit() else
                              ["Petr Malý", "Jan Horák", "Pavel Kos", "Ivan Sýkora"])[:n]
    return json.dumps(out, ensure_ascii=False)


QFA = {"gen.question_for_answer": {"n": 4, "sampler": "answer_passage", "generator": "question_teacher",
                                   "length_words": [20, 70], "name_only_skip": 0,
                                   "select": {"source": ["wikipedia"]},
                                   "parameters": {"mode": {"choice": {"question": 1, "multiple_choice": 1}},
                                                  "n_distractors": 3, "paraphrased": False}}}


def test_question_for_answer(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, QFA, ask)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc, [(r["input"]["answer"], r["validation"]) for r in recs]
    for r in acc:
        rec = r["target"]["records"][0]
        assert rec["odpoved"] == r["input"]["answer"] and r["input"]["text"].count(rec["odpoved"]) == 1
        assert (rec["distraktory"] is None) == (r["parameters"]["mode"] == "question")
    _check_and_present(run, pool, recs)


def test_question_checks():
    g = QuestionTeacher(None)
    text = "V roce 1908 byla otevřena škola. Navrhl ji stavitel Josef Kraus."
    inst = {"input": {"text": text, "answer": "1908"},
            "parameters": {"mode": "multiple_choice", "n_distractors": 2, "question_type": "kdy", "paraphrased": True},
            "derived": [{"field": "answer", "kind": "given", "rule": "answer_year", "start": 7, "end": 11}]}
    ok = {"otazka": "Kdy začala fungovat škola?", "distraktory": ["1910", "1899"]}
    assert g.parse(inst, json.dumps(ok))["records"][0]["odpoved"] == "1908"
    for bad, msg in [({**ok, "otazka": "Byla škola otevřena v roce 1908?"}, "contains the answer"),
                     ({**ok, "otazka": "Kdo školu navrhl?"}, "does not ask kdy"),
                     ({**ok, "otazka": "Kdy byla otevřena škola?"}, "copies the wording"),
                     ({**ok, "distraktory": ["1910", "Josef Kraus"]}, "occurs in the text"),
                     ({**ok, "distraktory": ["1910", "1910"]}, "distinct"),
                     ({**ok, "otazka": "Kdy byla škola otevřena jako v?"}, "preposition")]:
        with pytest.raises(Reject, match=msg):
            g.parse(inst, json.dumps(bad, ensure_ascii=False))


def test_number_question_may_use_inflected_kolik():
    """A number answer in the locative or another case is asked with kolika (after a preposition)."""
    g = QuestionTeacher(None)
    text = "O 33 miliardách se v obci dlouho mluvilo. Škola stála 12 000 korun."
    a = text.index("33 miliardách")
    inst = {"input": {"text": text, "answer": "33 miliardách"},
            "parameters": {"mode": "question", "question_type": "kolik", "paraphrased": False},
            "derived": [{"field": "answer", "kind": "given", "rule": "answer_number", "start": a, "end": a + 13}]}
    for q in ("O kolika miliardách se v obci nemluvilo?", "V kolika miliardách byl rozpočet?",
              "Kolik miliard bylo zmíněno?", "Kolika miliardami se obec chlubila?"):
        assert g.parse(inst, json.dumps({"otazka": q}, ensure_ascii=False))["records"][0]["otazka"] == q
    with pytest.raises(Reject, match="does not ask kolik"):
        g.parse(inst, json.dumps({"otazka": "Jaký rozpočet měla obec?"}, ensure_ascii=False))
    with pytest.raises(Reject, match="does not ask kolik"):
        g.parse(inst, json.dumps({"otazka": "Kolikrát se zvýšil rozpočet obce?"}, ensure_ascii=False))



def test_question_words_and_answer_candidates_after_the_pilot():
    """#66 wave 2 (#142 pilot): "Kterého dne", "Ve kterém roce", "Jaký počet" are question words of
    their kinds; a number before an adjective/adverb or a year inside a name is no answer; the prompt
    asks for a question word in the answer's case."""
    from czech_gen.teacher_ext.generate import asks_kind
    assert asks_kind("Kterého dne byla otevřena škola?", "date") and asks_kind("Ke kterému dni platí?", "date")
    assert asks_kind("Ve kterém roce zemřel?", "year") and asks_kind("Kterého roku zemřel?", "year")
    assert asks_kind("Jaký počet obyvatel měla obec?", "number") and asks_kind("V jaké vzdálenosti stojí kostel?", "number")
    assert asks_kind("Jak vysoké jsou stěny?", "number")
    assert not asks_kind("Kdo školu navrhl?", "year") and not asks_kind("Jaký rozpočet měla obec?", "number")
    text = "Přeložil 25 dramatických her. Rychlost byla 20 mnohem vyšší. Oblast Natura 2000 vznikla. Měla 12 domů."
    got = [(k, text[a:b]) for k, a, b in answer_candidates(text)]
    assert ("number", "12 domů") in got
    assert not any(v.startswith(("25", "20 ")) or v == "2000" for _, v in got), got
    g = QuestionTeacher(None)
    t = "Soud obžaloval Warrena Hastingse."
    a = t.index("Warrena")
    inst = {"input": {"text": t, "answer": "Warrena Hastingse"}, "parameters": {"mode": "question"},
            "derived": [{"field": "answer", "kind": "given", "rule": "answer_name", "start": a, "end": len(t) - 1}]}
    assert "Koho" in g.request(inst)["messages"][1]["content"]


def test_catalogue_route_presentation_regression():
    """The catalogue-record route of gen.data_to_text (every input format, one sentence or a short
    paragraph) stays presentable next to the claims route (#99): the record data shown verbatim,
    the target text as the answer, its own length clause (2-4 sentences), never the other route's."""
    import json
    from pathlib import Path
    from czech_gen.present.compose import Presenter
    from czech_tasks import catalogue as catmod
    fix = Path(__file__).parent / "fixtures" / "present" / "records.jsonl"
    recs = [r for r in map(json.loads, fix.read_text(encoding="utf-8").splitlines())
            if r["task_id"] == "gen.data_to_text" and r["generation"]["generator"] == "data_to_text_teacher"]
    assert recs and {r["parameters"]["input_format"] for r in recs} - {"fact_list"}
    p = Presenter(catmod.load())
    for r in recs:
        for epoch in range(8):
            ex = p.example(r, seed=0, epoch=epoch)
            assert ex is not None, (r["record_id"], epoch)
            user, answer = ex["messages"][0]["content"], ex["messages"][-1]["content"]
            assert answer in (r["target"]["text"], json.dumps({"text": r["target"]["text"]}, ensure_ascii=False))
            assert r["input"]["data"] in user
            if r["parameters"]["length"] == "one_sentence":
                assert "dvou až čtyřech" not in user and "dvě až čtyři" not in user
