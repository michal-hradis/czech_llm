"""seg.discourse_relation and sem.temporal_causal, route explicit_connective (#28,
czech_gen/det/discourse.py), on a hand-made treebank with PDT-C functors in MISC."""

from __future__ import annotations

import hashlib

import pytest

import gen_corpus
from czech_gen.det import agreement, discourse as D, morphology, ud
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks

P = "PUNCT"
SENTS = {
    "caus": ("Sklizeň byla letos slabá, protože celé jaro nepršelo.", [
        ("Sklizeň", "sklizeň", "NOUN", 4, "nsubj", "Functor=4:ACT"), ("byla", "být", "AUX", 4, "cop", "_"),
        ("letos", "letos", "ADV", 4, "advmod", "Functor=4:TWHEN"), ("slabá", "slabý", "ADJ", 0, "root", "Functor=0:PRED"),
        (",", ",", P, 9, "punct", "_"), ("protože", "protože", "SCONJ", 9, "mark", "_"),
        ("celé", "celý", "ADJ", 8, "amod", "Functor=8:RSTR"), ("jaro", "jaro", "NOUN", 9, "obl", "Functor=9:THL"),
        ("nepršelo", "pršet", "VERB", 4, "advcl", "Functor=4:CAUS"), (".", ".", P, 4, "punct", "_")]),
    "pote": ("Poté, co starý dům vyhořel, začala obec stavět novou radnici.", [
        ("Poté", "poté", "ADV", 8, "advmod", "Functor=8:TWHEN"), (",", ",", P, 6, "punct", "_"),
        ("co", "co", "SCONJ", 6, "mark", "_"), ("starý", "starý", "ADJ", 5, "amod", "Functor=5:RSTR"),
        ("dům", "dům", "NOUN", 6, "nsubj", "Functor=6:PAT"), ("vyhořel", "vyhořet", "VERB", 1, "advcl", "Functor=1:TWHEN"),
        (",", ",", P, 6, "punct", "_"), ("začala", "začít", "VERB", 0, "root", "Functor=0:PRED"),
        ("obec", "obec", "NOUN", 8, "nsubj", "Functor=8:ACT"), ("stavět", "stavět", "VERB", 8, "xcomp", "Functor=8:PAT"),
        ("novou", "nový", "ADJ", 12, "amod", "Functor=12:RSTR"),
        ("radnici", "radnice", "NOUN", 10, "obj", "Functor=10:PAT"), (".", ".", P, 8, "punct", "_")]),
    "csq": ("Celé jaro hodně pršelo, takže úroda na polích úplně zhnila.", [
        ("Celé", "celý", "ADJ", 2, "amod", "Functor=2:RSTR"), ("jaro", "jaro", "NOUN", 4, "obl", "Functor=4:THL"),
        ("hodně", "hodně", "ADV", 4, "advmod", "Functor=4:EXT"), ("pršelo", "pršet", "VERB", 0, "root", "Functor=0:PRED"),
        (",", ",", P, 11, "punct", "_"), ("takže", "takže", "CCONJ", 11, "cc", "Functor=0:CSQ"),
        ("úroda", "úroda", "NOUN", 11, "nsubj", "Functor=11:ACT"), ("na", "na", "ADP", 9, "case", "_"),
        ("polích", "pole", "NOUN", 11, "obl", "Functor=11:LOC"), ("úplně", "úplně", "ADV", 11, "advmod", "Functor=11:EXT"),
        ("zhnila", "zhnít", "VERB", 4, "conj", "Functor=6:PRED"), (".", ".", P, 4, "punct", "_")]),
    "cond": ("Pokud bude zítra pršet, zůstaneme celý den doma.", [
        ("Pokud", "pokud", "SCONJ", 4, "mark", "_"), ("bude", "být", "AUX", 4, "aux", "_"),
        ("zítra", "zítra", "ADV", 4, "advmod", "Functor=4:TWHEN"), ("pršet", "pršet", "VERB", 6, "advcl", "Functor=6:COND"),
        (",", ",", P, 4, "punct", "_"), ("zůstaneme", "zůstat", "VERB", 0, "root", "Functor=0:PRED"),
        ("celý", "celý", "ADJ", 8, "amod", "Functor=8:RSTR"), ("den", "den", "NOUN", 6, "obl", "Functor=6:THL"),
        ("doma", "doma", "ADV", 6, "advmod", "Functor=6:LOC"), (".", ".", P, 6, "punct", "_")]),
    "s1": ("Letošní úroda obilí byla velmi slabá.", [
        ("Letošní", "letošní", "ADJ", 2, "amod", "Functor=2:RSTR"), ("úroda", "úroda", "NOUN", 6, "nsubj", "Functor=6:ACT"),
        ("obilí", "obilí", "NOUN", 2, "nmod", "Functor=2:PAT"), ("byla", "být", "AUX", 6, "cop", "_"),
        ("velmi", "velmi", "ADV", 6, "advmod", "Functor=6:EXT"), ("slabá", "slabý", "ADJ", 0, "root", "Functor=0:PRED"),
        (".", ".", P, 6, "punct", "_")]),
    "s2": ("Proto ceny chleba na podzim vzrostly.", [
        ("Proto", "proto", "ADV", 6, "advmod", "Functor=6:PREC"), ("ceny", "cena", "NOUN", 6, "nsubj", "Functor=6:ACT"),
        ("chleba", "chléb", "NOUN", 2, "nmod", "Functor=2:PAT"), ("na", "na", "ADP", 5, "case", "_"),
        ("podzim", "podzim", "NOUN", 6, "obl", "Functor=6:TWHEN"), ("vzrostly", "vzrůst", "VERB", 0, "root", "Functor=0:PRED"),
        (".", ".", P, 6, "punct", "_")]),
    # když + TWHEN (time, order not fixed) and protože + PAT (functor disagrees): no relation
    "kdyz": ("Když jsme přišli domů, bylo už pozdě večer.", [
        ("Když", "když", "SCONJ", 3, "mark", "_"), ("jsme", "být", "AUX", 3, "aux", "_"),
        ("přišli", "přijít", "VERB", 6, "advcl", "Functor=6:TWHEN"), ("domů", "domů", "ADV", 3, "advmod", "Functor=3:DIR3"),
        (",", ",", P, 3, "punct", "_"), ("bylo", "být", "VERB", 0, "root", "Functor=0:PRED"),
        ("už", "už", "ADV", 6, "advmod", "Functor=6:TWHEN"), ("pozdě", "pozdě", "ADV", 6, "advmod", "Functor=6:TWHEN"),
        ("večer", "večer", "ADV", 6, "advmod", "Functor=6:TWHEN"), (".", ".", P, 6, "punct", "_")]),
    "pat": ("Ptal se nás, protože to nikdo jiný nevěděl.", [
        ("Ptal", "ptát", "VERB", 0, "root", "Functor=0:PRED"), ("se", "se", "PRON", 1, "expl:pv", "_"),
        ("nás", "my", "PRON", 1, "obj", "Functor=1:ADDR"), (",", ",", P, 9, "punct", "_"),
        ("protože", "protože", "SCONJ", 9, "mark", "_"), ("to", "ten", "DET", 9, "obj", "Functor=9:PAT"),
        ("nikdo", "nikdo", "PRON", 9, "nsubj", "Functor=9:ACT"), ("jiný", "jiný", "ADJ", 7, "amod", "Functor=7:RSTR"),
        ("nevěděl", "vědět", "VERB", 1, "advcl", "Functor=1:PAT"), (".", ".", P, 1, "punct", "_")]),
    # an unrelated sentence (a constructed negative's second segment)
    "muz": ("Muzeum otevřelo v sobotu výstavu obrazů.", [
        ("Muzeum", "muzeum", "NOUN", 2, "nsubj", "Functor=2:ACT"), ("otevřelo", "otevřít", "VERB", 0, "root", "Functor=0:PRED"),
        ("v", "v", "ADP", 4, "case", "_"), ("sobotu", "sobota", "NOUN", 2, "obl", "Functor=2:TWHEN"),
        ("výstavu", "výstava", "NOUN", 2, "obj", "Functor=2:PAT"), ("obrazů", "obraz", "NOUN", 5, "nmod", "Functor=5:PAT"),
        (".", ".", P, 2, "punct", "_")]),
}
FILE = "cs_pdtc-ud-train-xt.conllu"
TB = "UD_Czech-Disc"


def _conllu() -> str:
    out = ["# newdoc id = d01", "# newpar"]
    for sid, (text, toks) in SENTS.items():
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t_\t{h}\t{rel}\t_\t{misc}" for i, (f, lem, u, h, rel, misc) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


@pytest.fixture
def tb(tmp_path, monkeypatch):
    d = tmp_path / "ud" / TB
    d.mkdir(parents=True)
    (d / FILE).write_text(_conllu(), encoding="utf-8")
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
    d = gen_corpus._doc(i, "train", source="ud", period="1990-2009", year=1994, genre="news",
                        text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": TB, "file": FILE, "sent_ids": sids}})
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def test_negative_filter(tb):
    """A cross-document pair is a negative only when nothing invites a relation (#28)."""
    toks = {sid: D._sent_tokens(_udoc(1, [sid]), (0, len(SENTS[sid][0]))) for sid in SENTS}
    assert D.negative_problems(toks["cond"], toks["muz"]) == []
    assert any("opens" in p for p in D.negative_problems(toks["cond"], toks["s2"]))        # Proto ...
    assert any("shared" in p for p in D.negative_problems(toks["caus"], toks["s1"]))       # slabý
    assert D.negative_problems(toks["cond"], None) == ["no UD annotation"]


def _rels(sid):
    doc = _udoc(1, [sid])
    return [r for k, sp, toks, r in D._candidates(doc) if k == "intra"]


def test_connective_and_functor_must_agree(tb):
    assert ud.read_conllu(ud.UD_DIR / TB / FILE)["caus"]["tokens"][8]["functor"] == "CAUS"
    assert [(r["relation"], r["position"]) for r in _rels("caus")] == [("cause", "suffix")]
    assert [(r["relation"], r["position"], r["lemma"]) for r in _rels("pote")] == [("before", "prefix", "poté co")]
    assert [(r["relation"], r["kind"]) for r in _rels("csq")] == [("consequence", "coord")]
    assert [r["relation"] for r in _rels("cond")] == ["condition"]
    assert _rels("kdyz") == [] and _rels("pat") == []
    inter = [r for k, sp, toks, r in D._candidates(_udoc(2, ["s1", "s2"])) if k == "inter"]
    assert [r["relation"] for r in inter] == ["consequence"]


def test_labels_and_events(tb):
    doc = _udoc(3, ["caus"])
    cand = D._candidates(doc)[0]
    a, b, label = D.segments(doc, cand)
    assert doc["text"][a[0]:a[1]] == "Sklizeň byla letos slabá," and label == "příčina"
    assert doc["text"][b[0]:b[1]] == "protože celé jaro nepršelo."
    u, o = D.events(doc, cand)
    assert doc["text"][u[0]:u[1]] == "celé jaro nepršelo" and doc["text"][o[0]:o[1]] == "Sklizeň byla letos slabá"
    assert D.event_label("cause", True) == ("causal_conditional", "A je příčinou B")
    assert D.event_label("cause", False) == ("causal_conditional", "B je příčinou A")
    doc = _udoc(4, ["pote"])
    cand = D._candidates(doc)[0]
    u, o = D.events(doc, cand)
    assert doc["text"][u[0]:u[1]] == "starý dům vyhořel" and doc["text"][o[0]:o[1]] == "začala obec stavět novou radnici"
    assert D.segments(doc, cand)[2] == "časová následnost"
    assert D.event_label("before", True) == ("temporal", "A před B")
    assert D.event_label("before", False) == ("temporal", "A po B")
    # "X, poté co Y": the second segment is the earlier event, not a sequence label
    assert D.discourse_label("before", True) is None and D.discourse_label("after", True) == "časová následnost"
    assert D.discourse_label("consequence", True) == "důsledek"


def test_records_validate_and_present(tb, tmp_path):
    groups = [["caus", "s1", "s2"], ["pote", "cond"], ["csq", "kdyz"], ["s1", "s2", "pat", "muz"], ["cond", "caus", "muz"]]
    docs = [_udoc(100 + k, g) for k, g in enumerate(groups * 5)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tasks = {"seg.discourse_relation": {"n": 20, "route": "explicit_connective", "sampler": "connective_segments",
                                        "generator": "connective_relation", "length_words": [6, 80],
                                        "none_share": 0.2, "parameters": {"connective": "kept", "multi_label": False}},
             "sem.temporal_causal": {"n": 20, "route": "explicit_connective", "sampler": "connective_events",
                                     "generator": "connective_event_relation", "length_words": [15, 100],
                                     "parameters": {"relation_type": {"choice": {"temporal": 1,
                                                                                 "causal_conditional": 1}}}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    pres = Presenter(CAT)
    for tid in tasks:
        acc = accepted(recs, tid)
        assert len(acc) >= 12 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen[tid])
        for r in acc:
            assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ex = pres.example(r, seed=0, epoch=0)
            assert ex is not None, r["parameters"]
            assert r["target"]["labels"][0] in ex["messages"][1]["content"] or "{" in ex["messages"][1]["content"]
    seg = accepted(recs, "seg.discourse_relation")
    assert {"příčina", "důsledek", "podmínka", "časová následnost"} <= {r["target"]["labels"][0] for r in seg}
    assert any(r["target"]["labels"] == ["bez vztahu"] for r in seg)
    # constructed negatives are labelled as such and pass the conservative filter
    for r in seg:
        neg = r["target"]["labels"] == ["bez vztahu"]
        assert (r["strata"]["construction"] == "constructed_negative") == neg
        if neg:
            src = {x["field"]: x for x in r["sources"]}
            ta, tb_ = (D._sent_tokens(pool.get(src[f]["doc_id"]), (src[f]["start"], src[f]["end"]))
                       for f in ("segment_a", "segment_b"))
            assert D.negative_problems(ta, tb_) == [] and src["segment_b"]["role"] == "context"
    bad = next(r for r in seg if r["target"]["labels"] == ["bez vztahu"])
    bad = dict(bad, strata={**bad["strata"], "construction": "explicit_connective"})
    with pytest.raises(Exception):
        run.generators["seg.discourse_relation"].target(bad)
    ev = accepted(recs, "sem.temporal_causal")
    assert {r["parameters"]["relation_type"] for r in ev} == {"temporal", "causal_conditional"}
    for r in ev:
        assert r["input"]["event_a"] in r["input"]["text"] and r["input"]["event_b"] in r["input"]["text"]
    r = next(r for r in seg if r["target"]["labels"] != ["bez vztahu"])
    g = run.generators["seg.discourse_relation"]
    assert g.validate(r, dict(r["target"], labels=["kontrast" if r["target"]["labels"] != ["kontrast"] else "příčina"]))
