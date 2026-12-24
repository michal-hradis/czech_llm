"""School sentence constituents and clauses from UD dependencies (morph.syntax_constituents, #28),
on a small hand-made treebank."""

from __future__ import annotations

import hashlib
import json

import pytest

import gen_corpus
from czech_gen.det import morphology, syntax, ud
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from czech_tasks.render import anchor_tokens
from test_gen_det import CAT, accepted, run_tasks

PART = "VerbForm=Part|Voice=Act|Tense=Past"
SG_PART = "Animacy=Anim|Gender=Masc|Number=Sing|Tense=Past|VerbForm=Part|Voice=Act"
SENTS = {
    "s1": ("Starý mlynář prodal svůj mlýn sousední obci.", [
        ("Starý", "starý", "ADJ", "_", 2, "amod"), ("mlynář", "mlynář", "NOUN", "_", 3, "nsubj"),
        ("prodal", "prodat", "VERB", PART, 0, "root"), ("svůj", "svůj", "DET", "_", 5, "det"),
        ("mlýn", "mlýn", "NOUN", "_", 3, "obj"), ("sousední", "sousední", "ADJ", "_", 7, "amod"),
        ("obci", "obec", "NOUN", "_", 3, "obl:arg"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "s2": ("Když jsme přišli domů, zjistili jsme, že někdo vypil všechno mléko.", [
        ("Když", "když", "SCONJ", "_", 3, "mark"), ("jsme", "být", "AUX", "_", 3, "aux"),
        ("přišli", "přijít", "VERB", PART, 6, "advcl"), ("domů", "domů", "ADV", "_", 3, "advmod"),
        (",", ",", "PUNCT", "_", 3, "punct"), ("zjistili", "zjistit", "VERB", PART, 0, "root"),
        ("jsme", "být", "AUX", "_", 6, "aux"), (",", ",", "PUNCT", "_", 11, "punct"),
        ("že", "že", "SCONJ", "_", 11, "mark"), ("někdo", "někdo", "PRON", "_", 11, "nsubj"),
        ("vypil", "vypít", "VERB", PART, 6, "ccomp"), ("všechno", "všechen", "DET", "_", 13, "det"),
        ("mléko", "mléko", "NOUN", "_", 11, "obj"), (".", ".", "PUNCT", "_", 6, "punct")]),
    "s3": ("Včera večer přišel domů pozdě.", [
        ("Včera", "včera", "ADV", "_", 3, "advmod"), ("večer", "večer", "ADV", "_", 3, "advmod"),
        ("přišel", "přijít", "VERB", PART, 0, "root"), ("domů", "domů", "ADV", "_", 3, "advmod"),
        ("pozdě", "pozdě", "ADV", "_", 3, "advmod"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "s4": ("Obecní rada nechtěla mlýn koupit.", [
        ("Obecní", "obecní", "ADJ", "_", 2, "amod"), ("rada", "rada", "NOUN", "_", 3, "nsubj"),
        ("nechtěla", "chtít", "VERB", PART, 0, "root"), ("mlýn", "mlýn", "NOUN", "_", 5, "obj"),
        ("koupit", "koupit", "VERB", "VerbForm=Inf", 3, "xcomp"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "s5": ("Mlýn byl prodán obci.", [
        ("Mlýn", "mlýn", "NOUN", "_", 3, "nsubj:pass"), ("byl", "být", "AUX", "_", 3, "aux:pass"),
        ("prodán", "prodat", "VERB", "VerbForm=Part|Voice=Pass", 0, "root"),
        ("obci", "obec", "NOUN", "_", 3, "obl:arg"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "s6": ("Novák je učitelem v Brně.", [
        ("Novák", "Novák", "PROPN", "_", 3, "nsubj"), ("je", "být", "AUX", "VerbForm=Fin", 3, "cop"),
        ("učitelem", "učitel", "NOUN", "_", 0, "root"), ("v", "v", "ADP", "_", 5, "case"),
        ("Brně", "Brno", "PROPN", "_", 3, "nmod"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "s7": ("Muž, který přišel, odešel.", [
        ("Muž", "muž", "NOUN", "_", 6, "nsubj"), (",", ",", "PUNCT", "_", 4, "punct"),
        ("který", "který", "DET", "PronType=Rel", 4, "nsubj"), ("přišel", "přijít", "VERB", PART, 1, "acl:relcl"),
        (",", ",", "PUNCT", "_", 4, "punct"), ("odešel", "odejít", "VERB", PART, 0, "root"),
        (".", ".", "PUNCT", "_", 6, "punct")]),
    "s8": ("Řekl: přijdu.", [
        ("Řekl", "říci", "VERB", PART, 0, "root"), (":", ":", "PUNCT", "_", 3, "punct"),
        ("přijdu", "přijít", "VERB", "VerbForm=Fin", 1, "ccomp"), (".", ".", "PUNCT", "_", 1, "punct")]),
    "s9": ("Petr a Pavel přišli.", [
        ("Petr", "Petr", "PROPN", "_", 4, "nsubj"), ("a", "a", "CCONJ", "_", 3, "cc"),
        ("Pavel", "Pavel", "PROPN", "_", 1, "conj"), ("přišli", "přijít", "VERB", PART, 0, "root"),
        (".", ".", "PUNCT", "_", 4, "punct")]),
    "s10": ("Dům mého otce stojí na kopci.", [
        ("Dům", "dům", "NOUN", "_", 4, "nsubj"), ("mého", "můj", "DET", "_", 3, "det"),
        ("otce", "otec", "NOUN", "_", 1, "nmod"), ("stojí", "stát", "VERB", "VerbForm=Fin", 0, "root"),
        ("na", "na", "ADP", "_", 6, "case"), ("kopci", "kopec", "NOUN", "_", 4, "obl"),
        (".", ".", "PUNCT", "_", 4, "punct")]),
    "s11": ("Čekal také na syna.", [
        ("Čekal", "čekat", "VERB", PART, 0, "root"), ("také", "také", "ADV", "_", 4, "advmod:emph"),
        ("na", "na", "ADP", "_", 4, "case"), ("syna", "syn", "NOUN", "_", 1, "obl:arg"),
        (".", ".", "PUNCT", "_", 1, "punct")]),
    "s12": ("Když prší, Petr zůstává doma a večer mu zavolám.", [
        ("Když", "když", "SCONJ", "_", 2, "mark"), ("prší", "pršet", "VERB", "VerbForm=Fin|Person=3|Number=Sing", 5, "advcl"),
        (",", ",", "PUNCT", "_", 2, "punct"), ("Petr", "Petr", "PROPN", "_", 5, "nsubj"),
        ("zůstává", "zůstávat", "VERB", "VerbForm=Fin|Person=3|Number=Sing", 0, "root"),
        ("doma", "doma", "ADV", "_", 5, "advmod"), ("a", "a", "CCONJ", "_", 10, "cc"),
        ("večer", "večer", "ADV", "_", 10, "advmod"), ("mu", "on", "PRON", "_", 10, "obl:arg"),
        ("zavolám", "zavolat", "VERB", "VerbForm=Fin|Person=1|Number=Sing", 5, "conj"),
        (".", ".", "PUNCT", "_", 5, "punct")]),
    "s13": ("Petr přišel domů a lehl si.", [
        ("Petr", "Petr", "PROPN", "_", 2, "nsubj"), ("přišel", "přijít", "VERB", SG_PART, 0, "root"),
        ("domů", "domů", "ADV", "_", 2, "advmod"), ("a", "a", "CCONJ", "_", 5, "cc"),
        ("lehl", "lehnout", "VERB", SG_PART, 2, "conj"), ("si", "se", "PRON", "_", 5, "expl:pv"),
        (".", ".", "PUNCT", "_", 2, "punct")]),
}
FILE = "cs_sx-ud-train.conllu"


def _conllu() -> str:
    out = ["# newdoc id = x01", "# newpar"]
    for sid, (text, toks) in SENTS.items():
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


@pytest.fixture
def sx(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Sx"
    tb.mkdir(parents=True)
    (tb / FILE).write_text(_conllu(), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    morphology._FORM_FEATS.clear()
    yield
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()


def toks(sid: str) -> list[dict]:
    s = ud.read_conllu(ud.UD_DIR / "UD_Czech-Sx" / FILE)[sid]
    return anchor_tokens([dict(t) for t in s["tokens"]], s["text"])


def texts(sid: str, res: dict) -> dict:
    t = SENTS[sid][0]
    return {lab: [t[a:b] for a, b in v] for lab, v in res.items()}


def test_members_full_phrase(sx):
    assert texts("s1", syntax.members(toks("s1"), "full_phrase")) == {
        "podmět": ["Starý mlynář"], "přísudek": ["prodal"], "předmět": ["svůj mlýn", "sousední obci"],
        "příslovečné určení": [], "přívlastek": ["Starý", "svůj", "sousední"]}
    r = texts("s3", syntax.members(toks("s3"), "full_phrase"))
    assert r["podmět"] == [] and r["příslovečné určení"] == ["Včera", "večer", "domů", "pozdě"]
    # a modal verb and its infinitive are the predicate, in two pieces
    r = texts("s4", syntax.members(toks("s4"), "full_phrase"))
    assert r["přísudek"] == ["nechtěla", "koupit"] and r["předmět"] == ["mlýn"]
    r = texts("s5", syntax.members(toks("s5"), "full_phrase"))
    assert r["podmět"] == ["Mlýn"] and r["přísudek"] == ["byl prodán"] and r["předmět"] == ["obci"]
    assert texts("s9", syntax.members(toks("s9"), "full_phrase"))["podmět"] == ["Petr a Pavel"]
    # a přívlastek inside another one is not listed with full phrases
    r = texts("s10", syntax.members(toks("s10"), "full_phrase"))
    assert r["přívlastek"] == ["mého otce"] and r["příslovečné určení"] == ["na kopci"]
    # an emphasizing word at the edge of a phrase is not part of it
    assert texts("s11", syntax.members(toks("s11"), "full_phrase"))["předmět"] == ["na syna"]


def test_members_head_word(sx):
    r = texts("s1", syntax.members(toks("s1"), "head_word"))
    assert r["podmět"] == ["mlynář"] and r["předmět"] == ["mlýn", "obci"]
    assert texts("s9", syntax.members(toks("s9"), "head_word"))["podmět"] == ["Petr", "Pavel"]
    r = texts("s10", syntax.members(toks("s10"), "head_word"))
    assert r["přívlastek"] == ["mého", "otce"] and r["příslovečné určení"] == ["kopci"]


def test_unusable_sentences_have_a_reason(sx):
    for sid in ("s2", "s7"):                     # clauses are not analysed for members
        assert isinstance(syntax.members(toks(sid), "full_phrase"), str)
    assert "nominal predicate" in syntax.members(toks("s6"), "full_phrase")
    assert "direct speech" in syntax.analyse(toks("s8"), {"constituents": ["vedlejší věta"], "extent": "full_phrase"})
    # a clause without a conjunction or a relative word is reported speech, not a subordinate clause
    t = toks("s2")
    t[8] = dict(t[8], deprel="discourse")          # "že" no longer a mark
    assert "reported speech" in syntax.clauses(t)
    assert "members and clauses" in syntax.analyse(toks("s1"), {"constituents": ["podmět", "hlavní věta"],
                                                                "extent": "full_phrase"})


def test_clauses(sx):
    assert texts("s2", syntax.clauses(toks("s2"))) == {
        "hlavní věta": ["zjistili jsme"], "vedlejší věta": ["Když jsme přišli domů", "že někdo vypil všechno mléko"]}
    assert texts("s1", syntax.clauses(toks("s1"))) == {"hlavní věta": [SENTS["s1"][0][:-1]], "vedlejší věta": []}
    assert syntax.n_clauses(toks("s2")) == 3 and syntax.n_clauses(toks("s1")) == 1
    # a coordinated predicate with another, unexpressed subject (1st person) is a clause of its own
    assert texts("s12", syntax.clauses(toks("s12"))) == {
        "hlavní věta": ["Petr zůstává doma", "a večer mu zavolám"], "vedlejší věta": ["Když prší"]}
    # a genuinely shared subject: one clause with a multiple predicate
    assert texts("s13", syntax.clauses(toks("s13"))) == {"hlavní věta": ["Petr přišel domů a lehl si"],
                                                         "vedlejší věta": []}
    # the subject features of a coordinated predicate cannot be read: not used
    t = toks("s13")
    t[4] = dict(t[4], feats={"VerbForm": "Inf"})
    assert "cannot be determined" in syntax.clauses(t)
    # the main clause of s7 is interrupted by the relative clause: usable only for vedlejší věta
    assert texts("s7", syntax.clauses(toks("s7"), ["vedlejší věta"]))["vedlejší věta"] == ["který přišel"]
    assert "not contiguous" in syntax.clauses(toks("s7"), ["hlavní věta"])


def test_requests_are_worded():
    plans = [{"constituents": list(c), "extent": e, "v": v}
             for c in syntax.MEMBER_SETS for e in syntax.EXTENTS for v in (0, 1)
             if c != ("přísudek",) or e == "full_phrase"]      # the predicate has no extent
    plans += [{"constituents": list(c), "extent": "full_phrase", "v": v} for c in syntax.CLAUSE_SETS for v in (0, 1)]
    texts_ = [syntax.describe(p) for p in plans]
    assert all(t and "{" not in t for t in texts_) and len(set(texts_)) == len(texts_)
    d = syntax.describe({"constituents": ["podmět", "přísudek"], "extent": "head_word", "v": 0})
    assert "podměty a přísudky" in d and "řídící slovo" in d and "Nevyjádřený podmět" in d and "zvlášť" in d
    d = syntax.describe({"constituents": ["vedlejší věta"], "extent": "full_phrase", "v": 1})
    assert "Spojovací výraz" in d and "čárky" in d and "Souřadicí" not in d
    # clause requests never presuppose a complex sentence (the empty request is a simple one)
    assert not any("souvětí" in syntax.describe({"constituents": list(c), "extent": "full_phrase", "v": v})
                   for c in syntax.CLAUSE_SETS for v in (0, 1))
    assert "nevyjádřeným podmětem" in d


def _udoc(i: int, sids: list[str]) -> dict:
    text = " ".join(SENTS[s][0] for s in sids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Sx", "file": FILE, "sent_ids": sids}})
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def test_records_validate_and_present(sx, tmp_path):
    groups = [["s1", "s2", "s3"], ["s4", "s5", "s7"], ["s9", "s10", "s11"], ["s2", "s7"], ["s1", "s4"],
              ["s3", "s9"], ["s5", "s10"], ["s2"], ["s7", "s11"], ["s6", "s8", "s1"]]
    docs = [_udoc(210 + k, g) for k, g in enumerate(groups * 3)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tid = "morph.syntax_constituents"
    tasks = {tid: {"n": 24, "sampler": "ud_syntax_sentences", "generator": "ud_syntax_spans", "length_words": [4, 40],
                   "kinds": {"members": 2, "clauses": 1}, "empty_share": 0.2,
                   "parameters": {"extent": {"choice": {"full_phrase": 1, "head_word": 1}}}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    acc = accepted(recs, tid)
    assert len(acc) >= 10 and gen[tid].get("rejected", 0) == 0, (sample[tid], gen.get(tid))
    kinds = {r["parameters"]["constituents"][0] in syntax.CLAUSES for r in acc}
    assert kinds == {True, False}
    assert any(not r["target"]["spans"] for r in acc) and any(r["target"]["spans"] for r in acc)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
        plan = json.loads(r["input"]["plan"])
        assert plan["constituents"] == r["parameters"]["constituents"] == r["target"]["label_set"]
        if plan["constituents"][0] in syntax.CLAUSES and r["target"]["spans"]:
            assert r["input"]["text"] in (SENTS["s2"][0], SENTS["s7"][0])     # at least two clauses
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and r["input"]["command"] in ex["messages"][0]["content"]
        assert r["input"]["plan"] not in ex["messages"][0]["content"]
    r = next(r for r in acc if r["target"]["spans"])
    g = run.generators[tid]
    assert g.validate(r, dict(r["target"], spans=[dict(r["target"]["spans"][0], start=0, end=1)]))
    assert g.validate(dict(r, input=dict(r["input"], command=r["input"]["command"] + " Navíc.")), r["target"])
