"""Correction and history generators of #34 priority 2: corr.grammar_correct (synthetic
morphological corruption of UD sentences), corr.abbreviation_expand (reverse abbreviation of
contemporary text) and hist.archaism_explain (teacher, find_and_explain). Synthetic corpus and a
mock teacher only; every accepted record passes the common validation and is presented."""

import hashlib
import json

import pytest

import gen_corpus
from czech_gen.det import abbreviations, grammar, ud
from czech_gen.det.abbreviations import abbreviation_edits, has_abbreviations
from czech_gen.det.common import apply_edits, clean_kind
from czech_gen.det.grammar import _alternatives, _heads, forms_index, grammar_candidates
from czech_gen.det.morphology import _tokens_in
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present.compose import Presenter
from czech_gen.teacher_ext.archaism import ArchaismTeacher
from czech_gen.validate import check_record

from test_gen_det import run_tasks
from test_teacher_gen import CAT, Mock, _text_of, config, pool  # noqa: F401  (fixture)
from test_teacher_rewriting import _check_and_present, _run

# A small treebank with dependency relations: two sentences of the document, and sentences that
# attest the other forms (each at least twice) the errors are drawn from.
G1 = ("g1", "Nová škola stojí u řeky.", [
    ("Nová", "nový", "ADJ", "Case=Nom|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos", 2, "amod"),
    ("škola", "škola", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", 3, "nsubj"),
    ("stojí", "stát", "VERB", "Aspect=Imp|Mood=Ind|Number=Sing|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin|Voice=Act",
     0, "root"),
    ("u", "u", "ADP", "_", 5, "case"),
    ("řeky", "řeka", "NOUN", "Case=Gen|Gender=Fem|Number=Sing", 3, "obl"),
    (".", ".", "PUNCT", "_", 3, "punct")])
G2 = ("g2", "Děti přišly k mlýnu.", [
    ("Děti", "dítě", "NOUN", "Case=Nom|Gender=Fem|Number=Plur", 2, "nsubj"),
    ("přišly", "přijít", "VERB", "Aspect=Perf|Gender=Fem|Number=Plur|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act",
     0, "root"),
    ("k", "k", "ADP", "_", 4, "case"),
    ("mlýnu", "mlýn", "NOUN", "Animacy=Inan|Case=Dat|Gender=Masc|Number=Sing", 2, "obl"),
    (".", ".", "PUNCT", "_", 2, "punct")])
ATTEST = [
    ("novou", "nový", "ADJ", "Case=Acc|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos"),
    ("řekou", "řeka", "NOUN", "Case=Ins|Gender=Fem|Number=Sing"),
    ("řeky", "řeka", "NOUN", "Case=Nom|Gender=Fem|Number=Plur"),      # syncretic with the original: never used
    ("mlýn", "mlýn", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"),
    ("přišla", "přijít", "VERB", "Aspect=Perf|Gender=Fem|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"),
    ("stojí", "stát", "VERB", "Aspect=Imp|Mood=Ind|Number=Plur|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin|Voice=Act"),
]


def _conllu() -> str:
    out = ["# newdoc id = g", "# newpar"]
    for sid, text, toks in (G1, G2):
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(toks, 1)]
        out.append("")
    for k in range(2):
        out += [f"# sent_id = a{k}", "# text = " + " ".join(f for f, *_ in ATTEST)]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t0\tdep\t_\t_" for i, (f, lem, u, feats) in enumerate(ATTEST, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def _sha(d):
    d["text_sha1"] = hashlib.sha1(d["text"].encode()).hexdigest()
    d["n_chars"] = len(d["text"])
    return d


def gram_doc():
    d = gen_corpus._doc(81, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=f"{G1[1]} {G2[1]}", meta={"ud": {"treebank": "UD_Czech-Gram", "file": "cs_gram-ud-train.conllu",
                                                   "sent_ids": ["g1", "g2"]}})
    return _sha(d)


ABBR_TEXT = ("Obec byla poprvé zmíněna v roce 1352. Kostel svatého Václava stojí na náměstí Míru a "
             "například v létě je otevřen. Vstupné činí 50 korun, prohlídka trvá 40 minut a tak dále.")


def abbr_doc():
    d = gen_corpus._doc(91, "train", source="wikipedia", period="2010+", year=2015, genre="encyclopedic",
                        text_origin="born_digital")
    d["text"] = ABBR_TEXT
    return _sha(d)


@pytest.fixture
def gram_pool(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Gram"
    tb.mkdir(parents=True)
    (tb / "cs_gram-ud-train.conllu").write_text(_conllu(), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    grammar._FORMS.clear()
    return SourcePool([gram_doc(), abbr_doc()], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


# ----------------------------------------------------------------------------- grammar

def test_grammar_candidates_follow_the_dependencies(gram_pool):
    doc = gram_pool.get("ud:synthetic-081")
    span = (0, len(doc["text"]))
    toks = _tokens_in(doc, span)
    heads = _heads(doc, span)
    assert heads[:6] == [1, 2, None, 4, 2, 2]
    got = {toks[k]["form"]: (kind, alts) for k, kind, alts in grammar_candidates(toks, heads, forms_index(doc))}
    assert got == {"Nová": ("agreement", ["novou"]),       # amod of škola
                   "řeky": ("case", ["řekou"]),           # after u; "řeky" Nom Plur is the same form
                   "mlýnu": ("case", ["mlýn"]),           # after k
                   "přišly": ("verb_form", ["přišla"])}   # subject děti is plural; gender kept
    # "stojí" has no other form (the plural is the same); a case the preposition governs is never used
    t = toks[[x["form"] for x in toks].index("mlýnu")]
    assert _alternatives(t, forms_index(doc), ("Number",), ("Case",), banned={"Acc"}) == []


def test_grammar_route(gram_pool, tmp_path):
    spec = {"corr.grammar_correct": {"n": 1, "sampler": "grammar_corruption", "generator": "grammar_inverse",
                                     "length_words": [5, 40], "sentences": [2, 2], "unchanged_share": 0.0,
                                     "parameters": {"error_source": "synthetic", "also_spelling": False}}}
    run, _, gen, recs = run_tasks(gram_pool, tmp_path, spec)
    acc = [r for r in recs.values() if r["validation"]["status"] == "accepted"]
    assert len(acc) == 1, gen
    r = acc[0]
    assert r["target"]["text"] == gram_doc()["text"]
    (e,) = r["target"]["edits"]
    assert e["type"] == "MORPH" and (e["original"], e["replacement"]) in {
        ("Novou", "Nová"), ("řekou", "řeky"), ("mlýn", "mlýnu"), ("přišla", "přišly")}
    assert apply_edits(r["input"]["text"], r["target"]["edits"]) == r["target"]["text"]
    kind = r["derived"][0]["params"]["edits"][0][3]
    assert kind in grammar.GRAMMAR_KINDS
    pres = Presenter(CAT)
    assert all(pres.example(r, seed=0, epoch=k) for k in range(3))
    bad = json.loads(json.dumps(r["target"]))
    bad["edits"][0]["type"] = "SPELL"
    assert run.generators["corr.grammar_correct"].validate(r, bad)


# ----------------------------------------------------------------------------- abbreviations

def test_abbreviation_rules():
    t = "V roce 2020 a tak dále. V roce se nic nestalo. Například 15 minut, 300 korun, takzvané hody."
    got = [(t[a:b], x) for a, b, x, _ in abbreviation_edits(t)]
    assert got == [("roce", "r."), ("a tak dále.", "atd."), ("Například", "Např."), ("minut", "min."),
                   ("korun", "Kč"), ("takzvané", "tzv.")]       # "V roce se": no number, kept
    assert has_abbreviations("v r. 1920") and has_abbreviations("je to tzv. věc") and has_abbreviations("50 Kč")
    assert not has_abbreviations(ABBR_TEXT)


def test_abbreviation_route(gram_pool, tmp_path):
    assert clean_kind(abbr_doc()) == "contemporary"
    spec = {"corr.abbreviation_expand": {"n": 1, "sampler": "abbreviate_full_forms",
                                         "generator": "expand_abbreviations", "length_words": [10, 60],
                                         "max_abbreviations": 6, "select": {"period": ["2010+"]},
                                         "parameters": {"scope": "all", "inflect": True}}}
    run, _, gen, recs = run_tasks(gram_pool, tmp_path, spec)
    acc = [r for r in recs.values() if r["validation"]["status"] == "accepted"]
    assert len(acc) == 1, gen
    r = acc[0]
    assert r["target"]["text"] == ABBR_TEXT
    pairs = {(e["original"], e["replacement"]) for e in r["target"]["edits"]}
    assert pairs <= {("r.", "roce"), ("sv.", "svatého"), ("nám.", "náměstí"), ("např.", "například"),
                     ("Kč", "korun"), ("min.", "minut"), ("atd.", "a tak dále.")} and len(pairs) == 6
    assert "atd.." not in r["input"]["text"] and r["input"]["text"].endswith("min. atd.")
    assert all(r["input"]["text"][e["start"]:e["end"]] == e["original"] for e in r["target"]["edits"])
    assert Presenter(CAT).example(r, seed=0, epoch=0) is not None
    bad = json.loads(json.dumps(r["target"]))
    bad["edits"][0]["original"] = "xy."
    assert run.generators["corr.abbreviation_expand"].validate(r, bad)


# ----------------------------------------------------------------------------- archaisms

def arch_teacher(req, attempt):
    text = _text_of(req)
    w = [x.strip(".,;:") for x in text.split() if len(x.strip(".,;:")) > 4][:2]
    return json.dumps({"items": [{"vyraz": x, "vyznam": f"dnes řečeno {x.lower()}em"} for x in w]},
                      ensure_ascii=False)


def test_archaisms(pool, tmp_path):  # noqa: F811
    tasks = {"hist.archaism_explain": {"n": 3, "sampler": "generic_text", "generator": "archaism_teacher",
                                       "length_words": [20, 80], "parameters": {"mode": "find_and_explain",
                                                                                "max_items": 3}}}
    run, recs, mock = _run(pool, tmp_path, tasks, arch_teacher)
    assert len(recs) == 3 and all(r["validation"]["status"] == "accepted" for r in recs)
    assert "first half of the 19th century" in json.dumps(mock.calls[0], ensure_ascii=False) or \
        "second half of the 19th century" in json.dumps(mock.calls[0], ensure_ascii=False)
    for r in recs:
        for rec, s in zip(r["target"]["records"], r["target"]["spans"]):
            assert r["input"]["text"][s["start"]:s["end"]] == rec["vyraz"]
    assert _check_and_present(run, pool, recs) == 3


def test_archaism_gates():
    g = ArchaismTeacher(None)
    inst = {"input": {"text": "Dal sobě zhotoviti nový kabát a zaplatil zaň dva zlaté rýnské."},
            "parameters": {"max_items": 2}}
    ok = g.parse(inst, json.dumps({"items": [{"vyraz": "zlaté rýnské", "vyznam": "zlatky, rakouská měna"},
                                             {"vyraz": "zaň", "vyznam": "za něj"}]}, ensure_ascii=False))
    assert [r["vyraz"] for r in ok["records"]] == ["zaň", "zlaté rýnské"]      # text order
    assert g.parse(inst, '{"items": []}')["records"] == []                     # no archaisms
    from czech_gen.interfaces import Reject
    for items, why in [([{"vyraz": "zlatý rýnský", "vyznam": "zlatka"}], "not written like this"),
                       ([{"vyraz": "zaň", "vyznam": " ".join(["slovo"] * 13)}], "13 words"),
                       ([{"vyraz": "zaň", "vyznam": "zaň"}], "repeats"),
                       ([{"vyraz": "zaň", "vyznam": "za něj"}] * 3, "at most 2"),
                       ([{"vyraz": "zlaté rýnské", "vyznam": "zlatky"}, {"vyraz": "rýnské", "vyznam": "x y"}],
                        "overlap"),
                       ([{"vyraz": "zaň", "vyznam": "за него"}], "not Czech")]:
        with pytest.raises(Reject, match=why):
            g.parse(inst, json.dumps({"items": items}, ensure_ascii=False))


def test_records_validate(gram_pool, tmp_path):
    """check_record on both deterministic routes (the common validation, provenance included)."""
    spec = {"corr.abbreviation_expand": {"n": 1, "sampler": "abbreviate_full_forms",
                                         "generator": "expand_abbreviations", "length_words": [10, 60],
                                         "select": {"period": ["2010+"]},
                                         "parameters": {"scope": "all", "inflect": True}},
            "corr.grammar_correct": {"n": 1, "sampler": "grammar_corruption", "generator": "grammar_inverse",
                                     "length_words": [5, 40], "sentences": [2, 2], "unchanged_share": 0.0,
                                     "parameters": {"error_source": "synthetic", "also_spelling": False}}}
    run, _, _, recs = run_tasks(gram_pool, tmp_path, spec)
    assert len(recs) == 2
    for r in recs.values():
        assert check_record(r, gram_pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []


def test_koruna_only_for_todays_czech_crown():
    kc = lambda t: [x for _, _, x, _ in abbreviation_edits(t) if x == "Kč"]
    assert kc("Lístek stojí 300 korun a platí den.") == ["Kč"]
    assert kc("Lístek stál 300 korun švédských.") == []
    assert kc("V roce 1950 stál lístek 300 korun.") == []
    assert kc("Kurz byl 20 Kčs, lístek stál 300 korun.") == []
    assert kc("V roce 2004 stál lístek 300 korun.") == ["Kč"]


def test_archaism_explain_is_opt_in():
    """The find_and_explain route of hist.archaism_explain (archaism_teacher) is in no production
    config; only the Wiktionary-grounded given_expressions route (#34, archaism_gloss_teacher) is."""
    import yaml
    from pathlib import Path
    for f in sorted((Path(__file__).resolve().parents[1] / "configs/generation").glob("*.yaml")):
        cfg = yaml.safe_load(f.read_text())
        if isinstance(cfg, dict) and cfg.get("mode") == "production":
            spec = (cfg.get("tasks") or {}).get("hist.archaism_explain")
            if spec is not None:
                assert spec["generator"] == "archaism_gloss_teacher", f.name
                assert (spec.get("parameters") or {}).get("mode") == "given_expressions", f.name
