"""morph.inflect (route morfflex) and lex.derivation (route derinet), #127, on a hand-made treebank,
a synthetic mini-lexicon in MorfFlex's tag format and a synthetic DeriNet file (no MorfFlex or
DeriNet data: both are CC BY-NC-SA)."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

import gen_corpus
from czech_gen import lexres
from czech_gen.det import agreement, derivation as DV, inflect as IF, morphology, ud
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks

# ----------------------------------------------------------------------------- the mini-lexicon

CASES = "1234567"


def _noun(lemma, gender, sg, pl, extra=()):
    out = [(f, f"NN{gender}S{c}-----A---{v}") for c, f, v in zip(CASES, sg, "-" * 7)] if sg else []
    out += [(f, f"NN{gender}P{c}-----A---{v}") for c, f, v in zip(CASES, pl, "-" * 7)] if pl else []
    out += [(f, f"NN{gender}{n}{c}-----A---{v}") for f, n, c, v in extra]
    return lemma, out


def _adj(lemma, table):
    return lemma, [(f, f"AA{g}{n}{c}----1A---{'-'}") for (g, n), forms in table.items() for c, f in zip(CASES, forms)]


NOVY = {("I", "S"): "nový nového novému nový nový novém novým".split(),
        ("M", "S"): "nový nového novému nového nový novém novým".split(),
        ("F", "S"): "nová nové nové novou nová nové novou".split(),
        ("I", "P"): "nové nových novým nové nové nových novými".split(),
        ("M", "P"): "noví nových novým nové noví nových novými".split(),
        ("F", "P"): "nové nových novým nové nové nových novými".split()}
PRESENT = [("S", "1", "nesu"), ("S", "2", "neseš"), ("S", "3", "nese"), ("P", "1", "neseme"), ("P", "2", "nesete"),
           ("P", "3", "nesou")]
LEXICON = dict([
    _noun("zákon", "I", "zákon zákona zákonu zákon zákone zákonu zákonem".split(),
          "zákony zákonů zákonům zákony zákony zákonech zákony".split(), [("zákoně", "S", "6", "1"), ("zákonu", "S", "2", "1")]),
    _noun("dveře", "F", None, "dveře dveří dveřím dveře dveře dveřích dveřmi".split()),
    _noun("Praha_;G", "F", "Praha Prahy Praze Prahu Praho Praze Prahou".split(), None),
    _noun("dům", "I", "dům domu domu dům dome domě domem".split(), None),
    _noun("domek", "I", ["domek"], None), _noun("domeček", "I", ["domeček"], None),
    _noun("učitel", "M", ["učitel"], None), _noun("učitelka", "F", ["učitelka"], None),
    _noun("pes_^(zvíře)", "M", "pes psa psovi psa pse psovi psem".split(), None),
    _noun("existence", "F", ["existence"], None), _noun("pojišťovna", "F", ["pojišťovna"], None),
    _noun("Veritas", "I", ["Veritas", "Veritas"], None), _noun("certifikace", "F", ["certifikace"] * 7, None),
    _adj("český", {("F", "S"): "česká české české českou česká české českou".split()}), _noun("část", "F", ["část"], None),
    _noun("částka", "F", ["částka"], None), _noun("stát-1", "I", ["stát"], None),
    ("stát-2", [("stát", "Vf--------A-I--")]),
    ("moci", [("můžu", "VB-S---1P-AAI--"), ("mohu", "VB-S---1P-AAI-1"), ("může", "VB-S---3P-AAI--")]),
    _adj("nový", NOVY), _adj("učitelův", {("M", "S"): ["učitelův"] * 7}), _adj("psí", {("M", "S"): ["psí"] * 7}),
    ("nést", [(f, f"VB-{n}---{p}P-AAI--") for n, p, f in PRESENT]
     + [("nes", "Vi-S---2--A-I--"), ("nesme", "Vi-P---1--A-I--"), ("neste", "Vi-P---2--A-I--"),
        ("nést", "Vf--------A-I--"), ("nésti", "Vf--------A-I-2")]),
    ("učit", [("učit", "Vf--------A-I--")]),
])


class FakeMorfFlex:
    """lexres.MorfFlex's interface over LEXICON."""

    def __init__(self, table):
        self.table = table
        self.forms = {}
        for lem, rows in table.items():
            for f, t in rows:
                self.forms.setdefault(f.lower(), []).append((lem, t))

    def analyze(self, form):
        return list(self.forms.get(form.lower(), []))

    def generate(self, lemma, pattern):
        return [(f, t) for f, t in self.table.get(lemma, []) if all(p in ("?", c) for p, c in zip(pattern, t))]

    @staticmethod
    def raw(lemma):
        return re.split(r"_|-(?=\d)", lemma)[0]


# ----------------------------------------------------------------------------- the treebank

ACC_SG_I = "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"
SENTS = {
    "i1": ("Poslanci včera schválili nový zákon.", [
        ("Poslanci", "poslanec", "NOUN", "Case=Nom|Number=Plur", 3, "nsubj"), ("včera", "včera", "ADV", "_", 3, "advmod"),
        ("schválili", "schválit", "VERB", "_", 0, "root"), ("nový", "nový", "ADJ", ACC_SG_I + "|Degree=Pos|Polarity=Pos", 5, "amod"),
        ("zákon", "zákon", "NOUN", ACC_SG_I, 3, "obj"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "i2": ("Otevřel jsem dveře.", [
        ("Otevřel", "otevřít", "VERB", "_", 0, "root"), ("jsem", "být", "AUX", "_", 1, "aux"),
        ("dveře", "dveře", "NOUN", "Case=Acc|Gender=Fem|Number=Plur", 1, "obj"), (".", ".", "PUNCT", "_", 1, "punct")]),
    "i3": ("Muži nesou kufry.", [
        ("Muži", "muž", "NOUN", "Case=Nom|Number=Plur", 2, "nsubj"), ("nesou", "nést", "VERB", "Number=Plur|Person=3", 0, "root"),
        ("kufry", "kufr", "NOUN", "Case=Acc|Number=Plur", 2, "obj"), (".", ".", "PUNCT", "_", 2, "punct")]),
    "i5": ("Firma prošla certifikací Det Norske Veritas a Česká pojišťovna také.", [
        ("Firma", "firma", "NOUN", "Case=Nom|Number=Sing", 2, "nsubj"), ("prošla", "projít", "VERB", "_", 0, "root"),
        ("certifikací", "certifikace", "NOUN", "Case=Ins|Number=Sing", 2, "obl"),
        ("Det", "Det", "PROPN", "Foreign=Yes", 3, "nmod"), ("Norske", "Norske", "PROPN", "Foreign=Yes", 4, "flat"),
        ("Veritas", "Veritas", "PROPN", "Case=Gen|NameType=Oth|Number=Sing", 4, "flat"), ("a", "a", "CCONJ", "_", 9, "cc"),
        ("Česká", "český", "ADJ", "Case=Nom|Gender=Fem|Number=Sing|Degree=Pos|Polarity=Pos", 9, "amod"),
        ("pojišťovna", "pojišťovna", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", 2, "conj"),
        ("také", "také", "ADV", "_", 9, "advmod"), (".", ".", "PUNCT", "_", 2, "punct")]),
    "i4": ("Bydlíme v Praze.", [
        ("Bydlíme", "bydlet", "VERB", "_", 0, "root"), ("v", "v", "ADP", "_", 3, "case"),
        ("Praze", "Praha", "PROPN", "Case=Loc|Gender=Fem|NameType=Geo|Number=Sing", 1, "obl"), (".", ".", "PUNCT", "_", 1, "punct")]),
    "d1": ("Učitel má dům a psa.", [
        ("Učitel", "učitel", "NOUN", "Case=Nom|Number=Sing", 2, "nsubj"), ("má", "mít", "VERB", "_", 0, "root"),
        ("dům", "dům", "NOUN", ACC_SG_I, 2, "obj"), ("a", "a", "CCONJ", "_", 5, "cc"),
        ("psa", "pes", "NOUN", "Animacy=Anim|Case=Acc|Gender=Masc|Number=Sing", 3, "conj"), (".", ".", "PUNCT", "_", 2, "punct")]),
    "d2": ("Část existence státu.", [
        ("Část", "část", "NOUN", "Case=Nom|Number=Sing", 0, "root"),
        ("existence", "existence", "NOUN", "Case=Gen|Number=Sing", 1, "nmod"),
        ("státu", "stát", "NOUN", "Case=Gen|Number=Sing", 2, "nmod"), (".", ".", "PUNCT", "_", 1, "punct")]),
}
FILE = "cs_lx-ud-train.conllu"

DERINET = [  # id, lemma, pos, feats, parent, rel, count
    ("1.0", "dům", "NOUN", "Gender=Masc&Animacy=Inan", "", "", 900000),
    ("1.1", "domek", "NOUN", "Gender=Masc&Animacy=Inan", "1.0", "SemanticLabel=Diminutive&Type=Derivation", 200000),
    ("1.2", "domeček", "NOUN", "Gender=Masc&Animacy=Inan", "1.1", "SemanticLabel=Diminutive&Type=Derivation", 50000),
    ("1.3", "přídomek", "NOUN", "Gender=Masc&Animacy=Inan", "1.0", "Type=Derivation", 7000),
    ("2.0", "učit", "VERB", "", "", "", 800000),
    ("2.1", "učitel", "NOUN", "Gender=Masc&Animacy=Anim", "2.0", "Type=Derivation", 500000),
    ("2.2", "učitelka", "NOUN", "Gender=Fem", "2.1", "SemanticLabel=Female&Type=Derivation", 200000),
    ("2.3", "učitelův", "ADJ", "Poss=Yes", "2.1", "SemanticLabel=Possessive&Type=Derivation", 2000),
    ("2.4", "učitelová", "NOUN", "Gender=Fem", "2.1", "SemanticLabel=Female&Type=Derivation", 90),
    ("3.0", "pes", "NOUN", "Gender=Masc&Animacy=Anim", "", "", 500000),
    ("3.1", "psí", "ADJ", "", "3.0", "Type=Derivation", 90000),
    ("4.0", "existence", "NOUN", "Gender=Fem", "", "", 250000),
    ("4.1", "existenční", "ADJ", "", "4.0", "Type=Derivation", 30000),
    ("5.0", "část", "NOUN", "Gender=Fem", "", "", 900000),
    ("5.1", "částka", "NOUN", "Gender=Fem", "5.0", "SemanticLabel=Diminutive&Type=Derivation", 400000),
    ("6.0", "stát", "NOUN", "Gender=Masc&Animacy=Inan", "", "", 900000),
    ("7.0", "stát", "VERB", "", "", "", 800000),
]


def _conllu(sents) -> str:
    out = ["# newdoc id = l01", "# newpar"]
    for sid, (text, toks) in sents.items():
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def _derinet_tsv() -> str:
    rows, last = [], None
    for i, lem, pos, feats, parent, rel, n in DERINET:
        tree = i.split(".")[0]
        if last is not None and tree != last:
            rows.append("")
        last = tree
        misc = json.dumps({"corpus_stats": {"absolute_count": n}, "techlemma": lem})
        rows.append("\t".join([i, f"{lem}#X", lem, pos, feats, "[]", parent, rel, "", misc]))
    return "\n".join(rows) + "\n"


@pytest.fixture
def lx(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Lx"
    tb.mkdir(parents=True)
    (tb / FILE).write_text(_conllu(SENTS), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    tsv = tmp_path / "derinet.tsv"
    tsv.write_text(_derinet_tsv(), encoding="utf-8")
    monkeypatch.setattr(IF, "_LEX", FakeMorfFlex(LEXICON))
    monkeypatch.setattr(DV, "_INDEX", lexres.build_derinet_index(tsv))

    def clear():
        ud._MEMO.clear()
        ud.read_conllu.cache_clear()
        morphology._FORM_FEATS.clear()
        agreement._LEX.clear()
        IF._PARADIGMS.clear()
    clear()
    yield
    clear()


def _udoc(i: int, sids: list[str]) -> dict:
    text = " ".join(SENTS[s][0] for s in sids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Lx", "file": FILE, "sent_ids": sids}})
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def _toks(sid):
    doc = _udoc(1, [sid])
    return agreement.passage_tokens(doc, (0, len(doc["text"])))


# ----------------------------------------------------------------------------- morph.inflect

def test_phrase_cells_and_variants(lx):
    c = next(c for c in IF.noun_phrases(_toks("i1")) if c["pos"] == "noun_phrase")
    assert c["words"] == [["A", ["nový"]], ["N", ["zákon"]]]
    w = c["words"]
    assert IF.phrase_base(w) == "nový zákon"
    assert IF.phrase_cell(w, "P", "7", ("-",)) == ["novými zákony"]
    # two standard locatives (a trusted alternation): not a single answer, both listed alphabetically
    assert IF.phrase_cell(w, "S", "6", ("-",)) is None
    assert IF.phrase_cell(w, "S", "6", ("-", "1")) == ["novém zákoně", "novém zákonu"]
    # a "1" variant outside the trusted alternations (genitive zákonu) makes the cell uncertain
    assert IF.phrase_cell(w, "S", "2", ("-",)) is None and IF.phrase_cell(w, "S", "2", ("-", "1")) is None
    # MorfFlex marks the neutral mohu as a variant of můžu: never one "basic" answer
    assert IF.verb_cell(["moci"], "present", "1", "S", ("-",)) is None
    assert IF.verb_cell(["moci"], "present", "1", "S", ("-", "1")) == ["mohu", "můžu"]
    assert IF.verb_cell(["moci"], "present", "3", "S", ("-",)) == ["může"]
    assert IF.nominal_label("P", "7") == "7. pád množného čísla"
    assert IF.adjective_cell(["nový"], "M", "P", "1", ("-",)) == ["noví"]


def test_name_parts_are_not_inflected_as_common_phrases(lx):
    cs = IF.noun_phrases(_toks("i5"))
    # Veritas: part of a flat foreign name; Česká pojišťovna: the capitalised adjective is not used
    assert not any(c["pos"] == "proper_name" for c in cs)
    assert all(len(c["toks"]) == 1 for c in cs)


def test_in_context_is_the_single_attested_form(lx):
    w = [["A", ["nový"]], ["N", ["zákon"]]]
    for variants in ("standard_only", "all_standard_variants"):
        p = {"mode": "in_context", "pos": "noun_phrase", "variants": variants}
        t = IF.plan_target({"words": w, "cell": ["P", "7"], "original": "novými zákony"}, p)
        assert t["records"] == [{"tvar": "novými zákony"}]
        # several valid dictionary forms (zákoně / zákonu): no exact single answer, not used
        with pytest.raises(IF.Reject):
            IF.plan_target({"words": w, "cell": ["S", "6"], "original": "novém zákonu"}, p)


def test_plurale_tantum_is_empty_and_verbs(lx):
    toks = _toks("i2")
    c = next(c for c in IF.noun_phrases(toks))
    assert IF.phrase_cell(c["words"], "S", "1", ("-",)) == [] and IF.plurale_tantum(c, toks)
    assert IF.phrase_base(c["words"]) == "dveře"
    v = next(c for c in IF.verbs(_toks("i3")))
    plan, p = {"words": v["words"]}, {"mode": "paradigm", "pos": "verb", "paradigm_scope": "present",
                                       "variants": "standard_only"}
    t = IF.plan_target(plan, p)
    assert [r["tvar"] for r in t["records"]] == ["nesu", "neseš", "nese", "neseme", "nesete", "nesou"]
    assert IF.verb_base(v["words"][0][1]) == "nést"            # nésti is a variant
    p["paradigm_scope"] = "imperative"
    assert [r["tvar"] for r in IF.plan_target(plan, p)["records"]] == ["nes", "nesme", "neste"]
    # proper names: the lemma's technical suffix is dropped for the match with the UD lemma
    pn = next(c for c in IF.noun_phrases(_toks("i4")))
    assert pn["pos"] == "proper_name" and IF.phrase_base(pn["words"]) == "Praha"


def _inflect_tasks(n, mode, pos, **extra):
    return {"morph.inflect": {"n": n, "route": "morfflex", "sampler": "inflect_ud_phrases",
                              "generator": "inflect_morfflex", "length_words": [1, 4], **extra,
                              "parameters": {"mode": mode, "pos": pos,
                                             "variants": {"choice": {"standard_only": 1, "all_standard_variants": 1}}}}}


def test_inflect_records_validate_and_present(lx, tmp_path):
    docs = [_udoc(400 + k, g) for k, g in enumerate([["i1"], ["i1", "i2"], ["i3"], ["i4"], ["i2"]] * 6)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    tid = "morph.inflect"
    seen = []
    for k, (mode, pos, extra) in enumerate([
            ({"choice": {"single_form": 1, "paradigm": 1}}, "noun_phrase", {"empty_share": 0.3}),
            ("in_context", "noun_phrase", {}), ({"choice": {"single_form": 1, "paradigm": 1}}, "verb", {}),
            ("single_form", "proper_name", {}), ("single_form", "adjective", {})]):
        run, sample, gen, recs = run_tasks(pool, tmp_path, _inflect_tasks(6, mode, pos, **extra), seed=k, name=f"r{k}")
        acc = accepted(recs, tid)
        assert acc and gen[tid].get("rejected", 0) == 0, (mode, pos, sample[tid], gen.get(tid))
        g = run.generators[tid]
        for r in acc:
            assert check_record(r, pool, CAT, g, run.expected_provenance()) == [], r
            assert pres.example(r, seed=0, epoch=0) is not None, r["parameters"]
        seen += acc
    by = {(r["parameters"]["mode"], r["parameters"]["pos"]) for r in seen}
    assert {("single_form", "noun_phrase"), ("paradigm", "noun_phrase"), ("in_context", "noun_phrase"),
            ("paradigm", "verb"), ("single_form", "proper_name"), ("single_form", "adjective")} <= by
    ctx = next(r for r in seen if r["parameters"]["mode"] == "in_context")
    assert "___ (nový zákon)" in ctx["input"]["sentence"] and ctx["target"]["records"] == [{"tvar": "nový zákon"}]
    assert any(r["strata"]["construction"] == "empty" and r["target"]["records"] == [] for r in seen)
    r = next(r for r in seen if r["parameters"]["mode"] == "single_form" and r["target"]["records"])
    assert run.generators[tid].validate(r, {**r["target"], "records": [{"tvar": "nic"}]})


# ----------------------------------------------------------------------------- lex.derivation

def _node(lemma):
    return DV.index()["by_lemma"][lemma][0]


def test_derinet_index_and_relations(lx):
    idx = DV.index()
    assert len(idx["nodes"]) == len(DERINET)
    dum, uc = _node("dům"), _node("učitel")
    assert DV.items(dum, "diminutive", "direct", 3, 1000) == ["domek"]          # přídomek: unlabelled
    assert DV.items(dum, "diminutive", "all", 3, 1000) == ["domek", "domeček"]
    assert DV.items(uc, "female", "direct", 3, 1000) == ["učitelka"]            # učitelová: below min_count
    assert DV.items(uc, "base_word", "direct", 1, 1000) == ["učit"]
    # DeriNet is the authority: disabled relations (no label, or etymological roots)
    assert not {"root", "abstract_noun", "agent_noun"} & set(DV.RELATIONS)
    assert DV.items(uc, "possessive", "direct", 3, 1000) == ["učitelův"]
    # adjective (#28): ADJ children of a noun by DeriNet's part of speech, possessives excluded
    assert DV.items(_node("pes"), "adjective", "direct", 3, 1000) == ["psí"]
    assert "učitelův" not in DV.items(uc, "adjective", "direct", 3, 1000)
    assert DV.items(_node("učit"), "adjective", "direct", 3, 1000) == []           # not a noun
    assert DV.items(_node("pes"), "female", "direct", 3, 1000) == []
    assert not DV.DerivationUdWords._empty_ok(_node("pes"), "female")        # absence is not evidence
    assert not DV.DerivationUdWords._empty_ok(dum, "diminutive")
    assert DV.DerivationUdWords._empty_ok(_node("existence"), "diminutive")   # an abstract noun
    assert DV.items(_node("část"), "diminutive", "direct", 3, 1000) == ["částka"]  # DeriNet's label as it is
    assert DV.items(_node("pes"), "all_derivatives", "direct", 3, 1000) == ["psí"]
    toks = _toks("d2")
    assert DV.node_of(toks[2], 1000) is None                                   # stát: noun and verb


def test_derivation_records_validate_and_present(lx, tmp_path):
    docs = [_udoc(500 + k, ["d1"] if k % 2 else ["d2"]) for k in range(12)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    tid = "lex.derivation"
    seen = []
    for k, rel in enumerate(["base_word", "diminutive", "female", "possessive"]):
        tasks = {tid: {"n": 4, "route": "derinet", "sampler": "derivation_ud_words", "generator": "derivation_derinet",
                       "length_words": [1, 1], "min_count": 1000, "empty_share": 0.5,
                       "parameters": {"relation": rel, "depth": {"choice": {"direct": 1, "all": 1}}, "max_items": 3}}}
        run, sample, gen, recs = run_tasks(pool, tmp_path, tasks, seed=k, name=f"d{k}")
        acc = accepted(recs, tid)
        assert acc and gen[tid].get("rejected", 0) == 0, (rel, sample[tid], gen.get(tid))
        g = run.generators[tid]
        for r in acc:
            assert check_record(r, pool, CAT, g, run.expected_provenance()) == [], r
            assert pres.example(r, seed=0, epoch=0) is not None, r["parameters"]
        seen += acc
    got = {(r["parameters"]["relation"], r["input"]["word"], tuple(r["target"]["items"])) for r in seen}
    assert ("base_word", "učitel", ("učit",)) in got
    assert ("female", "učitel", ("učitelka",)) in got and ("diminutive", "existence", ()) in got
    assert not any(not items and rel != "diminutive" for rel, _w, items in got)
    assert any(rel == "diminutive" and w == "dům" for rel, w, _ in got)
    r = next(r for r in seen if r["target"]["items"])
    assert g.validate(r, {"items": ["x", "x"]})


def test_derivation_gives_each_word_and_relation_once(lx, tmp_path):
    docs = [_udoc(600 + k, ["d1"]) for k in range(10)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tid = "lex.derivation"
    tasks = {tid: {"n": 10, "route": "derinet", "sampler": "derivation_ud_words", "generator": "derivation_derinet",
                   "length_words": [1, 1], "min_count": 1000, "empty_share": 0.0,
                   "parameters": {"relation": "diminutive", "depth": "direct", "max_items": 3}}}
    _run, _sample, _gen, recs = run_tasks(pool, tmp_path, tasks, seed=3, name="dd")
    words = [(r["input"]["word"], r["parameters"]["relation"]) for r in accepted(recs, tid)]
    assert words == [("dům", "diminutive")]          # ten documents with the same sentence: one instance

