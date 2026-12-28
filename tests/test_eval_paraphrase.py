"""Paraphrase identification (#36): sem.paraphrase_identify pairs from accepted rw.paraphrase and
ext.atomic_claims records (czech_gen/evaluation/paraphrase.py). Mock teachers only."""

from __future__ import annotations

import json
import random
import re

import pytest

from czech_gen.evaluation import paraphrase as para
from czech_gen.evaluation.injected import apply
from czech_gen.interfaces import Reject
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record

from test_teacher_gen import CAT, Mock, _text_of, config, numbered_sentences, pool  # noqa: F401

SPECS = {
    "rw.paraphrase": {"n": 8, "sampler": "rewrite_passage", "generator": "paraphrase_teacher", "length_words": [15, 150],
                      "parameters": {"degree": "light", "keep_sentence_count": {"choice": {True: 1, False: 1}}}},
    "ext.atomic_claims": {"n": 6, "sampler": "generic_text", "generator": "claims_teacher",
                          "length_words": [40, 200]},
    "sem.paraphrase_identify": {"n": 12, "from_task": ["rw.paraphrase", "ext.atomic_claims"],
                                "sampler": "paraphrase_pairs", "generator": "paraphrase_verifier",
                                "length_words": [6, 80], "labels": {"parafráze": 1, "není parafráze": 2},
                                "max_per_component": 4},
}


def _reworded(s: str) -> str:
    """A claim that is not the sentence verbatim (and adds nothing to it)."""
    return s.replace(" a ", " i ", 1) if " a " in s else s.rstrip(".")


def _same(a: str, b: str) -> bool:
    norm = lambda t: " ".join(t.lower().replace(" i ", " a ").rstrip(".").split())  # noqa: E731
    return norm(a) == norm(b)


def verifier(flip=None, unclear=False):
    """Blind verifier: equivalent iff the texts are the same up to the mock rewordings; `flip`
    ("yes" / "no") reverses verdicts that would be that answer; `unclear` answers unclear."""
    def answer(a, b):
        if unclear:
            return "unclear", "yes"
        yes = _same(a, b)
        if flip == ("yes" if yes else "no"):
            yes = not yes
        return ("yes", "yes") if yes else ("yes", "no")
    return answer


def make_teacher(verify=verifier()):
    def teacher(req, attempt):
        c = req["messages"][-1]["content"]
        if c.startswith("Compare the meaning of two Czech texts"):
            blocks = re.findall(r"<<<\n(.*?)\n>>>", c, re.S)
            ab, ba = verify(blocks[0], blocks[1])
            return json.dumps({"a_in_b": ab, "b_in_a": ba})
        return _upstream(req, c)
    return teacher


def _upstream(req, c):
    if c.startswith("Paraphrase the Czech text"):
        return _text_of(req).upper()                  # every character n-gram changes; digits and length kept
    if "Decompose the Czech passage" in c:
        sents = numbered_sentences(c.split("SENTENCES:\n", 1)[1].split("\n\nJSON:", 1)[0])
        claims = [{"claim": _reworded(s), "type": "fact", "explicit": True, "sentence": k, "subject": None,
                   "relation": None, "object": None} for k, s in enumerate(sents[:8], 1)]
        contra = [{"claim": k, "text": "Není pravda, že " + cl["claim"][:1].lower() + cl["claim"][1:],
                   "change": "negation"}
                  for k, cl in enumerate(claims[:3], 1)]
        return json.dumps({"claims": claims, "contradictions": contra,
                           "unstated": [{"text": "Obec vlastní modrý automobil.", "sentence": 1}]}, ensure_ascii=False)
    raise AssertionError(c[:60])


def _run(pool, tmp_path, specs=SPECS, teacher=None):  # noqa: F811
    run = Run(config(specs), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher or make_teacher())
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    return run, recs, mock


def test_pairs_chain(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path)
    pairs = [r for r in recs if r["task_id"] == "sem.paraphrase_identify"]
    assert pairs and {r["validation"]["status"] for r in pairs} == {"accepted"}, [r["validation"] for r in pairs]
    routes = {r["strata"]["route"] for r in pairs}
    assert routes == {"rewrite", "claims"}, routes
    perts = {r["parameters"]["perturbation"] for r in pairs}
    assert "none" in perts and perts - {"none"}, perts
    p = Presenter(CAT)
    for r in pairs:
        assert check_record(r, pool, CAT, run.generators["sem.paraphrase_identify"], run.expected_provenance()) == []
        t = r["target"]
        assert t["labels"] == (["parafráze"] if r["parameters"]["perturbation"] == "none" else ["není parafráze"])
        assert r["input"]["text_a"] != r["input"]["text_b"]
        doc = pool.get(r["sources"][0]["doc_id"])
        assert doc["text"][r["sources"][0]["start"]:r["sources"][0]["end"]] == r["input"]["text_a"]
        if r["parameters"]["perturbation"] not in ("none", "topic_neighbour"):
            b = re.search(r"„(.*)“", t["explanation"]).group(1)
            assert b and b in r["input"]["text_b"], (t["explanation"], r["input"]["text_b"])
        assert r["generation"]["upstream"]["task_id"] in ("rw.paraphrase", "ext.atomic_claims")
        assert r["generation"]["upstream"]["record_id"] == r["strata"]["from_record"]
        assert r["generation"]["label_quality"] == "silver" and r["generation"]["model"]
        assert t["verifier"]["verdict"] == ("equivalent" if t["labels"] == ["parafráze"] else "non_equivalent")
        ex = p.example(r, seed=0, epoch=0, rendering="label_only")    # other renderings since the #136 pool
        assert ex is not None
        assert ex["messages"][-1]["content"].split("\n")[0] in ("parafráze", "není parafráze"), ex["messages"][-1]


def test_the_verifier_is_blind(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path)
    asks = [c["messages"][-1]["content"] for c in mock.calls if "Compare the meaning" in c["messages"][-1]["content"]]
    assert asks
    for c in asks:                       # only the displayed pair: no label, perturbation or reason
        assert c.split("TEXT A:", 1)[0] == para.VERIFY_PROMPT.split("TEXT A:", 1)[0]
        assert not re.search(r"parafráze|negation|topic_neighbour|perturbation|Druhý text", c.split("TEXT A:", 1)[1])


@pytest.mark.parametrize("flip", ["yes", "no"])
def test_disagreeing_verdicts_are_skipped_not_retried(pool, tmp_path, flip):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path, teacher=make_teacher(verifier(flip=flip)))
    pairs = [r for r in recs if r["task_id"] == "sem.paraphrase_identify"]
    flipped = [r for r in pairs if r["validation"]["status"] == "skipped"]
    kept = [r for r in pairs if r["validation"]["status"] == "accepted"]
    gone = "parafráze" if flip == "yes" else "není parafráze"    # the constructions the verifier contradicts
    assert flipped and all("differs from the construction" in " ".join(r["validation"]["problems"]) for r in flipped)
    assert kept and all(r["target"]["labels"] != [gone] for r in kept)
    assert not any("~a2" in c["id"] for c in mock.calls if "Compare the meaning" in c["messages"][-1]["content"])


def test_ambiguous_verdicts_are_skipped(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path, teacher=make_teacher(verifier(unclear=True)))
    pairs = [r for r in recs if r["task_id"] == "sem.paraphrase_identify"]
    assert pairs and {r["validation"]["status"] for r in pairs} == {"skipped"}
    assert all("ambiguous" in " ".join(r["validation"]["problems"]) for r in pairs)


def test_validation_catches_a_label_the_verifier_did_not_give(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path)
    gen = run.generators["sem.paraphrase_identify"]
    for label in ("parafráze", "není parafráze"):
        r = next(r for r in recs if r["task_id"] == "sem.paraphrase_identify" and r["target"]["labels"] == [label])
        assert gen.validate(r, r["target"]) == []
        wrong = json.loads(json.dumps(r["target"]))
        wrong["labels"] = ["není parafráze" if label == "parafráze" else "parafráze"]
        assert gen.validate(r, wrong)
        wrong = json.loads(json.dumps(r["target"]))
        wrong["verifier"] = {"a_in_b": "yes", "b_in_a": "no" if label == "parafráze" else "yes"}
        wrong["verifier"]["verdict"] = "non_equivalent" if label == "parafráze" else "equivalent"
        assert any("verdict is not the constructed label" in x for x in gen.validate(r, wrong))


def test_label_recomputation_catches_a_wrong_edit(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path)
    gen = run.generators["sem.paraphrase_identify"]
    edited = next(r for r in recs if r["task_id"] == "sem.paraphrase_identify" and r["strata"]["route"] == "rewrite"
                  and r["parameters"]["perturbation"] not in ("none", "topic_neighbour"))
    bad = json.loads(json.dumps(edited))
    bad["input"]["text_b"] = bad["input"]["text_b"] + " Navíc."
    try:
        gen.construction(bad)
        raise AssertionError("an input that the recorded edit does not give must be refused")
    except Reject:
        pass
    swapped = json.loads(json.dumps(edited))
    swapped["parameters"]["perturbation"] = "none"
    try:
        gen.construction(swapped)
        raise AssertionError("a perturbation that disagrees with the construction must be refused")
    except Reject:
        pass


def test_edit_reasons_and_changed_wording():
    rng = random.Random(0)
    b = "Starosta byl zvolen v roce 1868 jednomyslně."
    negs = para.negation_edits(b)
    changed, spans = apply(b, negs[:1])
    assert changed == "Starosta nebyl zvolen v roce 1868 jednomyslně." and changed[slice(*spans[0])] == "nebyl zvolen"
    nums = para.number_edits(b, rng, "Starosta byl zvolen roku 1868.")
    assert nums and nums[0]["kind"] == "date" and nums[0]["new"] != "1868"
    assert para.changed_wording("Obec koupila 3 koně.", "Obec koupila 5 koní.") == "5 koní"
    assert para.REASON["topic_neighbour"] and "{b}" in para.REASON["negation"]


def test_neighbouring_passage_shares_a_content_word_in_the_same_paragraph():
    doc = {"text": "Obecní rada schválila opravu školy. Oprava školy začne v květnu.\n\nV neděli pršelo."}
    text = doc["text"]
    pair = {"span_a": (0, text.index(".") + 1), "text_b": "OBECNÍ RADA SCHVÁLILA OPRAVU ŠKOLY."}
    out = para.ParaphrasePairs._negatives(pair, text[slice(*pair["span_a"])], doc, random.Random(0), 3, 80)
    nb = [c for c in out if c[0] == "topic_neighbour"]
    assert [text[slice(*c[1])] for c in nb] == ["Oprava školy začne v květnu."]


def test_pairs_that_say_more_or_misalign_are_not_used():
    assert para.new_names("Působil jako velitel letců.", "Josef Duda působil jako velitel letců.") == ["Josef", "Duda"]
    assert para.new_names("V reakcích označili návrh za krok.", "Unionisté v reakcích označili návrh za krok.")
    assert para.new_names("Doporučuje prevenci neodkládat.", "Autor doporučuje prevenci neodkládat.") == ["Autor"]
    assert para.new_names("Pozůstatky nalezl národní podnik Vodní stavby.",
                          "Národní podnik Vodní stavby našel pozůstatky.") == []
    assert not para.standalone("(1880), řím.-kat. far. chrámem.") and not para.standalone("Správa povodí\nNa území")
    assert para.standalone("»Ano. To se tiše zavřely dveře.«")
    # sentences paired by position must pair best with each other
    src = {"start": 0, "end": 0}
    text = "Obec koupila nový hasičský vůz. Starosta poděkoval všem dárcům za pomoc."
    rec = {"input": {"text": text}, "parameters": {"keep_sentence_count": True},
           "target": {"text": "Starosta všem dárcům poděkoval za pomoc. Obec pořídila nový hasičský vůz."}}
    src["end"] = len(text)
    assert para.ParaphrasePairs._rewrite(rec, src, {"text": text}, random.Random(0), 3, 8) is None
    rec["target"]["text"] = "Obec pořídila nový hasičský vůz. Starosta všem dárcům poděkoval za pomoc."
    got = para.ParaphrasePairs._rewrite(rec, src, {"text": text}, random.Random(0), 3, 8)
    assert got and got["where"]["window"] != "whole"
