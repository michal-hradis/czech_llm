"""corr.asr_cleanup (#28, czech_gen/det/asr.py): ASR-like noise on clean spoken transcriptions,
with a synthetic lexicon in MorfFlex's analyze format."""

from __future__ import annotations

import hashlib

import pytest

import gen_corpus
from czech_gen import transforms
from czech_gen.det import asr
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.sample import SpecError
from czech_gen.speech import asr_view_t
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401

V = "VpMP----R-AAI--"
LEX = {"byli": [("být", V)], "bili": [("bít", V)], "byly": [("být", "VpTP----R-AAI--")],
       "led": [("led", "NNIS1-----A----")], "let": [("let", "NNIS1-----A----")],
       "mě": [("já", "PH-S4--1-------")], "mně": [("já", "PP-S3--1-------")],
       "výr": [("výr", "NNMS1-----A----")], "vír": [("vír", "NNIS1-----A----")],
       "filosof": [("filosof", "NNMS1-----A----")], "filosov": [("filosof", "NNMS1-----A----")],
       "dům": [("dům", "NNIS1-----A----")], "důch": [("důch", "NNIS1-----A---b")]}


class FakeLex:
    def analyze(self, form):
        return list(LEX.get(form.lower(), []))


@pytest.fixture(autouse=True)
def fake_lexicon(monkeypatch):
    monkeypatch.setattr(asr, "_LEX", FakeLex())


SPEECH = ("Děkuji vám za slovo. Kolegové byli včera na výboru a mluvili tam o tom, jak se vede "
          "našim obcím. Pět starostů přišlo a řekli mně, že na silnicích je led a nikdo ho neodklízí. "
          "Prosím proto pana ministra, aby nám řekl, kdy se to změní a kdo za to odpovídá.")


def _psp(i: int) -> dict:
    text = f"Předseda PSP Jan Novák: Prosím, pane poslanče.\n\nPoslanec Petr Dvořák {i}: {SPEECH}\n\n" \
           f"Předseda PSP Jan Novák: Děkuji."
    d = gen_corpus._doc(600 + i, "train", source="psp", genre="administrative", text_origin="born_digital",
                        period="2010+", year=2015, text=text, collection="2013ps")
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def test_views_of_one_plan():
    text = "Kolegové byli na výboru, kde je led."
    w = {m.group(): m for m in asr.WORD.finditer(text)}
    subs = [[w["byli"].start(), w["byli"].end(), "bili", "recognition"]]
    ins = [[w["na"].start(), "ehm", "hesitation"], [w["výboru"].start(), "vý", "fragment"],
           [w["led"].start(), "je", "repetition"]]
    noisy = asr_view_t(text, subs, ins)
    assert noisy == "kolegové bili ehm na vý výboru kde je je led"
    assert asr_view_t(text, subs, ins, words="original", disfluencies=False, punctuation=True) == text
    assert asr_view_t(text, subs, ins, words="original", disfluencies=True, punctuation=True) == \
        "Kolegové byli ehm na vý- výboru, kde je je led."
    assert asr_view_t(text, subs, ins, words="substituted", disfluencies=False, punctuation=False) == \
        "kolegové bili na výboru kde je led"
    assert transforms.apply("asr_view", text, {"subs": subs, "inserts": ins}) == noisy
    with pytest.raises(ValueError):                    # a substitution must replace one whole word
        asr_view_t(text, [[0, 3, "x", "recognition"]], [])


def test_confusions_are_homophone_words():
    assert asr.confusions("byli", None, subject=False) == ["bili"]        # another lemma
    assert "byly" not in asr.confusions("byli", None, subject=False)      # agreement: needs a subject
    assert "byly" in asr.confusions("byli", None, subject=True)
    assert asr.confusions("led", None, False) == ["let"]
    assert asr.confusions("mně", None, False) == ["mě"]
    assert asr.confusions("výr", None, False) == ["vír"]
    assert asr.confusions("filosof", None, False) == []                   # a spelling variant
    assert asr.confusions("dům", None, False) == []                       # abbreviation tags are not words
    assert asr.confusions("Led", None, False) == []                       # capitalized words stay
    assert asr.confusions("se", None, False) == []                        # se/ze only on UD ADP
    assert asr.fragment("výboru") == "vý" and asr.fragment("led") is None
    assert asr.usable_text(SPEECH) and not asr.usable_text("Bylo nás 5.")
    assert not asr.usable_text("Podle zák. č. o obcích.") and not asr.usable_text("Jednal výbor ČNR.")
    assert asr.speeches(_psp(0)["text"])[1][0] > 0


def test_records_validate_and_present(tmp_path):
    pool = SourcePool([_psp(i) for i in range(30)], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    spec = task("corr.asr_cleanup", 24, length_words=[20, 80], unchanged_share=0.1,
                substitution_rate=[0.1, 0.2], disfluency_rate=[0.05, 0.1],
                parameters={"correct_words": {"choice": {True: 1, False: 1}},
                            "restore_punctuation": {"choice": {True: 1, False: 1}},
                            "remove_disfluencies": {"choice": {True: 1, False: 1}}})
    run, _, _, recs = run_tasks(pool, tmp_path, spec)
    acc = accepted(recs, "corr.asr_cleanup")
    assert len(acc) >= 18
    g = run.generators["corr.asr_cleanup"]
    pres = Presenter(CAT)
    seen = set()
    for r in acc:
        p, plan = r["parameters"], r["derived"][0]["params"]
        assert any(p.values())
        assert check_record(r, pool, CAT, g, run.expected_provenance()) == []
        out = r["target"]["text"]
        assert "Předseda" not in r["input"]["text"] and "Dvořák" not in r["input"]["text"]
        if plan["punctuation"]:                     # the unchanged edge case
            assert r["input"]["text"] == out and p["restore_punctuation"]
            continue
        assert r["input"]["text"] == r["input"]["text"].lower()
        for s, e, rep, kind in plan["subs"]:
            assert kind in ("recognition", "number")
            assert (rep.lower() in out.lower().split()) != p["correct_words"] or rep.lower() in SPEECH.lower()
        if p["remove_disfluencies"]:
            assert not any(h in out.split() for h in asr.HESITATIONS)
        assert (out[-1] == "." and out != out.lower()) == p["restore_punctuation"]
        seen.add(tuple(sorted(p.items())))
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and ex["messages"][1]["content"].strip()
    assert len(seen) >= 4
    assert any(s[3] == "number" for r in acc for s in r["derived"][0]["params"]["subs"])   # Pět -> 5
    r = next(r for r in acc if r["derived"][0]["params"]["subs"])
    assert g.validate(r, dict(r["target"], text=r["target"]["text"] + " navíc"))


def test_all_false_is_refused(tmp_path):
    pool = SourcePool([_psp(0)], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    spec = task("corr.asr_cleanup", 1, parameters={"correct_words": False, "restore_punctuation": False,
                                                   "remove_disfluencies": False})
    with pytest.raises(SpecError):
        run_tasks(pool, tmp_path, spec)
