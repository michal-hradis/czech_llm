"""Minimal pairs (gen.minimal_pairs, route ud_gold, #28/#33) on a small hand-made treebank."""

from __future__ import annotations

import hashlib

import pytest

import gen_corpus
from czech_gen.det import agreement, minimal_pairs as M, morphology, ud
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks

POS = "Animacy=Anim|Gender=Masc|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
NEG = POS.replace("Polarity=Pos", "Polarity=Neg")
FEM = "Gender=Fem|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
SENTS = {
    "n1": ("Ministr návrh nového zákona podpořil.", [
        ("Ministr", "ministr", "NOUN", "_", 5, "nsubj"), ("návrh", "návrh", "NOUN", "_", 5, "obj"),
        ("nového", "nový", "ADJ", "_", 4, "amod"), ("zákona", "zákon", "NOUN", "_", 2, "nmod"),
        ("podpořil", "podpořit", "VERB", POS, 0, "root"), (".", ".", "PUNCT", "_", 5, "punct")]),
    "n2": ("Senát návrh nepodpořil.", [
        ("Senát", "senát", "NOUN", "_", 3, "nsubj"), ("návrh", "návrh", "NOUN", "_", 3, "obj"),
        ("nepodpořil", "podpořit", "VERB", NEG, 0, "root"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "n3": ("Výbor zprávu nepodpořil.", [
        ("Výbor", "výbor", "NOUN", "_", 3, "nsubj"), ("zprávu", "zpráva", "NOUN", "_", 3, "obj"),
        ("nepodpořil", "podpořit", "VERB", NEG, 0, "root"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "d1": ("Schůze se konala 12. května 1920 v sále radnice.", [
        ("Schůze", "schůze", "NOUN", "_", 3, "nsubj"), ("se", "se", "PRON", "_", 3, "expl:pv"),
        ("konala", "konat", "VERB", FEM, 0, "root"), ("12", "12", "NUM", "_", 6, "nummod"),
        (".", ".", "PUNCT", "_", 4, "punct"), ("května", "květen", "NOUN", "_", 3, "obl"),
        ("1920", "1920", "NUM", "_", 6, "nummod"), ("v", "v", "ADP", "_", 9, "case"),
        ("sále", "sál", "NOUN", "_", 3, "obl"), ("radnice", "radnice", "NOUN", "_", 9, "nmod"),
        (".", ".", "PUNCT", "_", 3, "punct")]),
    "q1": ("Spolek měl tehdy 25 členů.", [
        ("Spolek", "spolek", "NOUN", "_", 2, "nsubj"), ("měl", "mít", "VERB", POS.replace("Anim", "Inan"), 0, "root"),
        ("tehdy", "tehdy", "ADV", "_", 2, "advmod"), ("25", "25", "NUM", "_", 5, "nummod:gov"),
        ("členů", "člen", "NOUN", "_", 2, "obj"), (".", ".", "PUNCT", "_", 2, "punct")]),
    "a1": ("Na schůzi přišlo jen několik členů spolku.", [
        ("Na", "na", "ADP", "_", 2, "case"), ("schůzi", "schůze", "NOUN", "_", 3, "obl"),
        ("přišlo", "přijít", "VERB", "Gender=Neut|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part", 0, "root"),
        ("jen", "jen", "ADV", "_", 5, "advmod:emph"), ("několik", "několik", "DET", "_", 6, "det:numgov"),
        ("členů", "člen", "NOUN", "_", 3, "nsubj"), ("spolku", "spolek", "NOUN", "_", 6, "nmod"),
        (".", ".", "PUNCT", "_", 3, "punct")]),
    "c1": ("Muž, který přišel, odešel.", [
        ("Muž", "muž", "NOUN", "_", 6, "nsubj"), (",", ",", "PUNCT", "_", 4, "punct"),
        ("který", "který", "DET", "PronType=Rel", 4, "nsubj"), ("přišel", "přijít", "VERB", POS, 1, "acl:relcl"),
        (",", ",", "PUNCT", "_", 4, "punct"), ("odešel", "odejít", "VERB", POS, 0, "root"),
        (".", ".", "PUNCT", "_", 6, "punct")]),
    "x1": ("Výbor zasedal 12. 5. 1920.", [
        ("Výbor", "výbor", "NOUN", "_", 2, "nsubj"), ("zasedal", "zasedat", "VERB", POS.replace("Anim", "Inan"), 0, "root"),
        ("12", "12", "NUM", "_", 2, "obl"), (".", ".", "PUNCT", "_", 3, "punct"), ("5", "5", "NUM", "_", 3, "nmod"),
        (".", ".", "PUNCT", "_", 5, "punct"), ("1920", "1920", "NUM", "_", 3, "nmod"),
        (".", ".", "PUNCT", "_", 2, "punct")]),
}
FILE = "cs_mp-ud-train.conllu"


def _conllu() -> str:
    out = ["# newdoc id = m01", "# newpar"]
    for sid, (text, toks) in SENTS.items():
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


@pytest.fixture
def mp(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Mp"
    tb.mkdir(parents=True)
    (tb / FILE).write_text(_conllu(), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")

    def clear():
        ud._MEMO.clear()
        ud.read_conllu.cache_clear()
        morphology._FORM_FEATS.clear()
        agreement._LEX.clear()
    clear()
    yield
    clear()


def _udoc(i: int, sids: list[str]) -> dict:
    text = " ".join(SENTS[s][0] for s in sids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Mp", "file": FILE, "sent_ids": sids}})
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def _toks(sids):
    doc = _udoc(1, sids)
    return doc, agreement.passage_tokens(doc, (0, len(doc["text"])))


def test_negation_uses_the_attested_negative_form(mp):
    doc, toks = _toks(["n1"])
    ana, why = M.analyse(toks, "negation")
    assert ana and ana[0]["found"][0]["new"] == "nepodpořil"
    recs = M.apply_change(doc["text"], ana, {"kind": "negate"})
    assert recs == [{"puvodni": SENTS["n1"][0], "zmenena": "Ministr návrh nového zákona nepodpořil."}]
    # another clause, an existing negation, a word whose meaning changes under negation: not used
    assert M.analyse(_toks(["c1"])[1], "negation")[0] is None
    assert "already negative" in M.analyse(_toks(["n2"])[1], "negation")[1]
    assert "sensitive" in M.analyse(_toks(["a1"])[1], "negation")[1]
    # a lemma without an attested negative form (konat) is not negated
    assert "no attested negative form" in M.analyse(_toks(["d1"])[1], "negation")[1]


def test_dates_and_quantities(mp):
    doc, toks = _toks(["d1", "a1"])
    ana, _ = M.analyse(toks, "date")
    assert [bool(s["found"]) for s in ana] == [True, False]
    recs = M.apply_change(doc["text"], ana, {"kind": "set_date", "day": 14, "month": 4})
    assert recs == [{"puvodni": SENTS["d1"][0], "zmenena": "Schůze se konala 14. května 1920 v sále radnice."}]
    recs = M.apply_change(doc["text"], ana, {"kind": "shift_years", "by": -3})
    assert recs[0]["zmenena"] == "Schůze se konala 12. května 1917 v sále radnice."
    assert M.analyse(_toks(["x1"])[1], "date")[0] is None          # a numeric date
    doc, toks = _toks(["q1"])
    ana, _ = M.analyse(toks, "quantity")
    assert M.apply_change(doc["text"], ana, {"kind": "set_number", "value": 40})[0]["zmenena"] == \
        "Spolek měl tehdy 40 členů."
    assert M.apply_change(doc["text"], ana, {"kind": "times_ten"})[0]["zmenena"] == "Spolek měl tehdy 250 členů."
    # the quantity of d1 is a date, not a count: no quantity there
    assert not any(s["found"] for s in M.analyse(_toks(["d1"])[1], "quantity")[0])
    # a new number keeps the agreement class
    assert all(M.many(x) for x in M.nearby(25)) and not M.many(22) and M.few(3)


def test_recheck_with_udpipe_analysis():
    def tool(text):
        rows = []
        for i, w in enumerate(text.rstrip(".").split() + ["."]):
            neg = w.startswith("nepodp")
            rows.append([w, "podpořit" if "podpoř" in w else w.lower(), "VERB", "_",
                         "Polarity=Neg" if neg else "_", 0, "root", 0, 0])
        return [[0, len(text), rows, []]], 0
    old = "Ministr návrh zákona podpořil."
    assert M.recheck(tool, old, "Ministr návrh zákona nepodpořil.", "negation") == []
    assert M.recheck(tool, old, "Ministr návrh zákona odmítl.", "negation")
    assert M.recheck(tool, old, "Ministr ten návrh zákona nepodpořil.", "negation")   # word count
    assert M.recheck(tool, "Bylo 25 lidí.", "Bylo 40 lidí.", "quantity") == []
    assert M.recheck(tool, "Bylo 25 lidí.", "Bylo mnoho lidí.", "quantity")


def test_records_validate_and_present(mp, tmp_path):
    groups = [["n1"], ["d1", "a1"], ["q1"], ["a1"], ["n1", "q1"], ["d1"], ["q1", "a1"], ["n1", "d1"]]
    docs = [_udoc(300 + k, g) for k, g in enumerate(groups * 4)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tid = "gen.minimal_pairs"
    tasks = {tid: {"n": 24, "route": "ud_gold", "sampler": "minimal_pair_passages", "generator": "minimal_pair_rules",
                   "length_words": [5, 40], "edge_share": 0.6, "no_recheck": True,
                   "parameters": {"property": {"choice": {"negation": 1, "date": 1, "quantity": 1}}}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert len(acc) >= 8 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    assert {r["parameters"]["property"] for r in acc} == {"negation", "date", "quantity"}
    assert any(not r["target"]["records"] for r in acc) and any(r["target"]["records"] for r in acc)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    g = run.generators[tid]
    for r in acc:
        assert check_record(r, pool, CAT, g, run.expected_provenance()) == []
        for x in r["target"]["records"]:
            assert x["puvodni"] in r["input"]["text"] and x["puvodni"] != x["zmenena"]
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None, r["parameters"]
        if r["parameters"]["property"] != "negation":
            assert r["input"]["property"] in ex["messages"][0]["content"]
    r = next(r for r in acc if r["target"]["records"])
    bad = dict(r["target"], records=[dict(r["target"]["records"][0], zmenena="Něco jiného.")])
    assert g.validate(r, bad)


def test_year_shifts_keep_calendar_dates():
    """Review of #125: 29. února shifts only to leap years; day and month never change."""
    import random
    leap = {"kind": "daymonth", "day": [0, 2, "29"], "month": [4, 9, "února"], "year": [10, 14, "2020"]}
    assert M._valid_shift(leap, 4) and M._valid_shift(leap, -8)          # 2024, 2012
    assert not M._valid_shift(leap, 1) and not M._valid_shift(leap, -1)   # 2021, 2019
    assert M._valid_shift(dict(leap, day=[0, 2, "28"]), 1)
    assert M._valid_shift({"kind": "year", "year": [0, 4, "2020"]}, 1)
    sents = [{"start": 0, "end": 40, "found": [leap]}, {"start": 41, "end": 60, "found": []}]
    for seed in range(60):                       # two sentences: always a shift of every year
        change, shown = M.draw_change("date", sents, random.Random(seed))
        assert change["kind"] == "shift_years" and change["by"] % 4 == 0, change
    text = "Dne 29. února 2020 se konala schůze."
    rec = M.apply_change(text, [{"start": 0, "end": len(text), "found": [
        {"kind": "daymonth", "day": [4, 6, "29"], "month": [8, 13, "února"], "year": [14, 18, "2020"]}]}],
        {"kind": "shift_years", "by": 4})
    assert rec[0]["zmenena"] == "Dne 29. února 2024 se konala schůze."
    assert "shift_years" in M.draw_change("date", sents, random.Random(0))[0]["kind"]
