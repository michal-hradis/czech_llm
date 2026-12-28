"""Entity normalization, linking and cross-document consolidation (#14, section 1):
czech_gen/det/entity_normalize.py, entity_link.py, consolidate.py and the teacher check of
czech_gen/teacher_ext/entity_link.py."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

import gen_corpus
from czech_gen.det import consolidate as cons
from czech_gen.det import entity_link as el
from czech_gen.det import entity_normalize as en
from czech_gen.det import morphology, ud
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject, Skip
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.render import applicable_renderings, render_target
from czech_gen.teacher_ext import entity_link as tel
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks, task  # noqa: F401


def _with_sha(d: dict) -> dict:
    d["text_sha1"] = hashlib.sha1(d["text"].encode()).hexdigest()
    d["n_chars"] = len(d["text"])
    return d


# ============================================================================ A: normalization

def toks(text: str, spec: list[tuple]) -> list[dict]:
    out, cur = [], 0
    for form, lemma, upos, feats in spec:
        k = text.index(form, cur)
        out.append({"form": form, "lemma": lemma, "upos": upos, "feats": feats, "start": k, "end": k + len(form)})
        cur = k + len(form)
    return out


def f(nt, case, gender="Masc", number="Sing", **kw):
    return {"NameType": nt, "Case": case, "Gender": gender, "Number": number, **kw}


TEXT_A = "Koncert v Karlových Varech zahájila Jana Nováková z Plzně, Millova kniha vyšla v Ústí nad Labem."
TOKS_A = toks(TEXT_A, [
    ("Koncert", "koncert", "NOUN", {}), ("v", "v", "ADP", {}),
    ("Karlových", "Karlův", "ADJ", f("Geo", "Loc", number="Plur", Poss="Yes")),
    ("Varech", "Vary", "PROPN", f("Geo", "Loc", number="Plur")),
    ("zahájila", "zahájit", "VERB", {}), ("Jana", "Jana", "PROPN", f("Giv", "Nom", "Fem")),
    ("Nováková", "Novák", "PROPN", f("Sur", "Nom", "Fem")), ("z", "z", "ADP", {}),
    ("Plzně", "Plzeň", "PROPN", f("Geo", "Gen", "Fem")), (",", ",", "PUNCT", {}),
    ("Millova", "Millův", "ADJ", f("Sur", "Nom", "Fem", Poss="Yes")), ("kniha", "kniha", "NOUN", {}),
    ("vyšla", "vyjít", "VERB", {}), ("v", "v", "ADP", {}), ("Ústí", "Ústí", "PROPN", f("Geo", "Loc", "Neut")),
    ("nad", "nad", "ADP", {}), ("Labem", "Labe", "PROPN", f("Geo", "Ins", "Neut")), (".", ".", "PUNCT", {})])
LEX_A = {"runs": {(("Karlův", "Vary"), ("ADJ", "PROPN"), "Masc", "Plur"): {"Karlovy Vary": ["d", 0, 12]},
                  (("Plzeň",), ("PROPN",), "Fem", "Sing"): {"Plzeň": ["d", 20, 25], "PLZEŇ": ["d", 30, 35]}},
         "tokens": {}}


def test_runs_types_and_attested_nominatives():
    a = en.analyze_passage(TOKS_A, TEXT_A, LEX_A)
    by = {m["text"]: m for m in a["mentions"]}
    assert by["Karlových Varech"]["normalized"] == "Karlovy Vary"        # not the lemmas "Karlův Vary"
    assert by["Karlových Varech"]["how"] == "attested" and by["Karlových Varech"]["refs"] == [["d", 0, 12]]
    assert by["Jana Nováková"]["normalized"] == "Jana Nováková" and by["Jana Nováková"]["how"] == "nominative"
    assert by["Plzně"]["normalized"] == "Plzeň"                          # the capitals variant is ignored
    assert by["Millova"]["type"] == "possessive"                         # an adjective derived from a name
    assert by["Ústí"]["problem"] == "part of a longer name" and by["Labem"]["problem"] == "part of a longer name"
    assert a["complete"]
    # all_mentions cannot use the passage: a requested place mention is part of a longer name
    assert en.records_of(a["mentions"], {"place"}) is None
    assert [m["text"] for m in en.records_of(a["mentions"], {"person"})] == ["Jana Nováková"]


def test_person_from_token_nominatives_and_ambiguity():
    text = "Ocenění převzala od Jany Novákové."
    t = toks(text, [("Ocenění", "ocenění", "NOUN", {}), ("převzala", "převzít", "VERB", {}), ("od", "od", "ADP", {}),
                    ("Jany", "Jana", "PROPN", f("Giv", "Gen", "Fem")), ("Novákové", "Novák", "PROPN", f("Sur", "Gen", "Fem")),
                    (".", ".", "PUNCT", {})])
    lex = {"runs": {}, "tokens": {("Jana", "PROPN", "Giv", "Fem", "Sing"): {"Jana": ["d", 0, 4]},
                                  ("Novák", "PROPN", "Sur", "Fem", "Sing"): {"Nováková": ["d", 5, 13]}}}
    m = en.analyze_passage(t, text, lex)["mentions"][0]
    assert (m["normalized"], m["how"]) == ("Jana Nováková", "attested_tokens")       # never the lemma "Novák"
    lex["tokens"][("Novák", "PROPN", "Sur", "Fem", "Sing")]["Novakova"] = ["d", 20, 28]
    m = en.analyze_passage(t, text, lex)["mentions"][0]
    assert m["normalized"] is None and "single attested" in m["problem"]
    # no attestation at all: unresolved, never a lemma concatenation
    m = en.analyze_passage(t, text, {"runs": {}, "tokens": {}})["mentions"][0]
    assert m["normalized"] is None


# a small treebank: two documents; the first attests the nominatives
UD_NE = [
    ("n1", "Karlovy Vary jsou lázeňské město.", [
        ("Karlovy", "Karlův", "ADJ", "Case=Nom|Gender=Masc|NameType=Geo|Number=Plur|Poss=Yes"),
        ("Vary", "Vary", "PROPN", "Case=Nom|Gender=Masc|NameType=Geo|Number=Plur"),
        ("jsou", "být", "AUX", "_"), ("lázeňské", "lázeňský", "ADJ", "Case=Nom|Gender=Neut|Number=Sing"),
        ("město", "město", "NOUN", "Case=Nom|Gender=Neut|Number=Sing"), (".", ".", "PUNCT", "_")]),
    ("n2", "Brno leží na Moravě a žije tam Petr Svoboda.", [
        ("Brno", "Brno", "PROPN", "Case=Nom|Gender=Neut|NameType=Geo|Number=Sing"),
        ("leží", "ležet", "VERB", "_"), ("na", "na", "ADP", "_"),
        ("Moravě", "Morava", "PROPN", "Case=Loc|Gender=Fem|NameType=Geo|Number=Sing"),
        ("a", "a", "CCONJ", "_"), ("žije", "žít", "VERB", "_"), ("tam", "tam", "ADV", "_"),
        ("Petr", "Petr", "PROPN", "Case=Nom|Gender=Masc|NameType=Giv|Number=Sing"),
        ("Svoboda", "Svoboda", "PROPN", "Case=Nom|Gender=Masc|NameType=Sur|Number=Sing"), (".", ".", "PUNCT", "_")]),
    ("n3", "Koncert v Karlových Varech zahájil Petr Svoboda z Brna.", [
        ("Koncert", "koncert", "NOUN", "Case=Nom|Gender=Masc|Number=Sing"), ("v", "v", "ADP", "_"),
        ("Karlových", "Karlův", "ADJ", "Case=Loc|Gender=Masc|NameType=Geo|Number=Plur|Poss=Yes"),
        ("Varech", "Vary", "PROPN", "Case=Loc|Gender=Masc|NameType=Geo|Number=Plur"),
        ("zahájil", "zahájit", "VERB", "_"),
        ("Petr", "Petr", "PROPN", "Case=Nom|Gender=Masc|NameType=Giv|Number=Sing"),
        ("Svoboda", "Svoboda", "PROPN", "Case=Nom|Gender=Masc|NameType=Sur|Number=Sing"),
        ("z", "z", "ADP", "_"), ("Brna", "Brno", "PROPN", "Case=Gen|Gender=Neut|NameType=Geo|Number=Sing"),
        (".", ".", "PUNCT", "_")]),
    ("n4", "Petru Svobodovi poděkovali pořadatelé.", [
        ("Petru", "Petr", "PROPN", "Case=Dat|Gender=Masc|NameType=Giv|Number=Sing"),
        ("Svobodovi", "Svoboda", "PROPN", "Case=Dat|Gender=Masc|NameType=Sur|Number=Sing"),
        ("poděkovali", "poděkovat", "VERB", "_"), ("pořadatelé", "pořadatel", "NOUN", "Case=Nom|Gender=Masc|Number=Plur"),
        (".", ".", "PUNCT", "_")]),
]


def _conllu(sents) -> str:
    out = ["# newdoc id = n", "# newpar"]
    for sid, text, tk in sents:
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{fm}\t{lem}\t{u}\t_\t{ft}\t0\t_\t_\t_" for i, (fm, lem, u, ft) in enumerate(tk, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def _ud_doc(i: int, sids: list[str]) -> dict:
    text = " ".join(t for s, t, _ in UD_NE if s in sids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Test", "file": "cs_test-ud-train.conllu", "sent_ids": sids}})
    return _with_sha(d)


@pytest.fixture
def ne_pool(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Test"
    tb.mkdir(parents=True)
    (tb / "cs_test-ud-train.conllu").write_text(_conllu(UD_NE), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    morphology._FORM_FEATS.clear()
    en._LEXICON.clear()
    docs = [_ud_doc(81, ["n1", "n2"]), _ud_doc(82, ["n3", "n4"])]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_ud_route_records(ne_pool, tmp_path):
    spec = task("ext.entity_normalize", 8, length_words=[10, 60], max_per_component=4, passages_per_document=4,
                parameters={"mode": "all_mentions", "entity_type": "all"})
    run, sample, gen, recs = run_tasks(ne_pool, tmp_path, spec)
    acc = accepted(recs, "ext.entity_normalize")
    assert acc and all(r["validation"]["status"] == "accepted" for r in recs.values())
    got = {}
    for r in acc:
        assert check_record(r, ne_pool, CAT, run.generators["ext.entity_normalize"], run.expected_provenance()) == []
        for x in r["target"]["records"]:
            got[x["text"]] = x["normalizovano"]
        refs = [s for s in r["sources"] if s["role"] == "reference"]
        assert all(ne_pool.get(s["doc_id"])["text"][s["start"]:s["end"]] in {"Karlovy Vary", "Brno", "Petr", "Svoboda",
                                                                              "Petr Svoboda"} for s in refs)
    assert got.get("Karlových Varech") == "Karlovy Vary"
    assert got.get("Brna", "Brno") == "Brno"
    assert got.get("Petru Svobodovi", "Petr Svoboda") == "Petr Svoboda"
    pres = Presenter(CAT)
    ex = pres.example(acc[0], seed=0, epoch=0)
    assert ex is not None


def test_ud_route_rejects_a_wrong_target(ne_pool, tmp_path):
    spec = task("ext.entity_normalize", 4, length_words=[10, 60], max_per_component=4, passages_per_document=4)
    run, _, _, recs = run_tasks(ne_pool, tmp_path, spec)
    r = accepted(recs, "ext.entity_normalize")[0]
    gen = run.generators["ext.entity_normalize"]
    bad = copy.deepcopy(r["target"])
    bad["records"][0]["normalizovano"] = "Karlův Vary"
    assert gen.validate(r, bad)
    r2 = copy.deepcopy(r)
    r2["sources"] = [s for s in r2["sources"] if s["role"] != "reference"]
    if any(x["normalizovano"] != x["text"] for x in r["target"]["records"]):
        assert "the reference sources are not the attested nominatives" in gen.validate(r2, r["target"])


def test_synthetic_route(tmp_path):
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] == "wikipedia"]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    spec = {"ext.entity_normalize": {"n": 10, "route": "synthetic", "sampler": "synthetic_entity_mentions",
                                     "generator": "synthetic_entity_normalize", "length_words": [10, 250]}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, spec)
    acc = accepted(recs, "ext.entity_normalize")
    assert len(acc) >= 6 and {r["parameters"]["mode"] for r in acc} == {"all_mentions", "given_mention"}
    for r in acc:
        assert check_record(r, pool, CAT, run.generators["ext.entity_normalize"], run.expected_provenance()) == []
        for x in r["target"]["records"]:
            assert x["typ"] == "osoba" and x["text"] in r["input"]["text"]
        if r["parameters"]["mode"] == "given_mention":
            assert [x["text"] for x in r["target"]["records"]] == [r["input"]["mention"]]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert render_target(r, k, CAT).strip()


# ============================================================================ B: linking

def _wiki(i, title, lead, body):
    text = lead + "\n\n" + "\n\n".join(body)
    return _with_sha(gen_corpus._doc(200 + i, "train", source="wikipedia", genre="encyclopedic",
                                     text_origin="born_digital", period="2010+", year=2023, title=title, text=text))


FILL = "Tento odstavec popisuje další okolnosti, které s tématem článku souvisejí jen volně a nic neříkají."


@pytest.fixture
def wiki_pool():
    el._INDEX.clear()
    docs = [
        _wiki(1, "Jan Mráček (houslista)", "Jan Mráček (1878–1949) byl český houslista a hudební pedagog z Brna.",
              [FILL, "Po maturitě studoval Mráček hru na housle na konzervatoři a později působil jako koncertní "
                     "mistr orchestru v Brně, kde také vyučoval."]),
        _wiki(2, "Jan Mráček (rytec)", "Jan Mráček (* 1950) je český rytec a grafik, autor poštovních známek.",
              [FILL, "Jan Mráček vystudoval grafiku na akademii a od roku 1980 navrhuje a ryje poštovní známky pro "
                     "českou poštu."]),
        _wiki(3, "Petr Mráček", "Petr Mráček (* 1972) je český hokejový brankář, odchovanec klubu v Kladně.",
              [FILL, "S hokejem začínal Mráček v Kladně, kde chytal za mládežnické týmy, než přestoupil do zahraničí."]),
        _wiki(4, "Lhota (okres Kolín)", "Lhota je obec v okrese Kolín ve Středočeském kraji.",
              [FILL, "První písemná zmínka o obci Lhota pochází z roku 1352, kdy patřila klášteru v Sedlci."]),
        _wiki(5, "Lhota (okres Tábor)", "Lhota je vesnice, část obce Malšice v okrese Tábor.",
              [FILL, "Na návsi obce Lhota stojí kaple z devatenáctého století a pomník padlým."]),
        _wiki(6, "Karel Dvořák", "Karel Dvořák (1893–1950) byl český sochař a medailér.",
              [FILL, "Sochař Dvořák vytvořil řadu pomníků a medailí, které jsou dnes v Národní galerii."]),
    ]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_index_and_mentions(wiki_pool):
    idx = el.index(wiki_pool)
    assert ("same_title", "Jan Mráček") in idx["groups"] and ("same_surname", "Mráček") in idx["groups"]
    assert ("same_title", "Lhota") in idx["groups"]
    assert idx["articles"]["wikipedia:synthetic-206"]["person"]
    assert not idx["articles"]["wikipedia:synthetic-204"]["person"] and idx["articles"]["wikipedia:synthetic-204"]["place"]
    art = {"person": True, "base": "Václav Laurin"}
    text = "Firma Laurin & Klement rostla. Laurin konstruoval motory. Josef Laurin byl jeho bratr."
    ms = el.find_mentions(text, 0, len(text), art)
    assert [text[a:b] for a, b in ms] == ["Laurin"]          # not the firm, not another Laurin
    assert el.surname_stem("Holeček") == "Holeč" and el.surname_stem("Smetana") == "Smetan"
    # a territorial surname: the land is not the person; plural forms are the family
    art = {"person": True, "base": "Karel Španělský"}
    text = "Vládl ve Španělsku. Karel Španělský zemřel mladý. Španělského infanta pohřbili v Madridu."
    assert [text[a:b] for a, b in el.find_mentions(text, 0, len(text), art)] == ["Karel Španělský", "Španělského"]
    art = {"person": True, "base": "Josef Kinský"}
    text = "Panství Kinských rostlo. Kinský pak odjel."
    assert [text[a:b] for a, b in el.find_mentions(text, 0, len(text), art)] == ["Kinský"]
    art = {"person": True, "base": "Jan Novák"}
    text = "Novákové se odstěhovali. Novák zůstal."
    assert [text[a:b] for a, b in el.find_mentions(text, 0, len(text), art)] == ["Novák"]


def test_link_records(wiki_pool, tmp_path):
    spec = task("ext.entity_link", 12, length_words=[15, 60], max_per_component=1, none_share=0.3)
    run, sample, gen, recs = run_tasks(wiki_pool, tmp_path, spec)
    acc = accepted(recs, "ext.entity_link")
    assert acc and all(r["validation"]["status"] == "accepted" for r in recs.values())
    pres = Presenter(CAT)
    for r in acc:
        assert check_record(r, wiki_pool, CAT, run.generators["ext.entity_link"], run.expected_provenance()) == []
        main = next(s for s in r["sources"] if s["role"] == "main")
        own = [k for k in r["input"]["candidates"]
               if any(s["field"] == f"candidates.{k}" and s["doc_id"] == main["doc_id"] for s in r["sources"])]
        assert r["target"]["selected"] == (own if r["parameters"]["match"] == "present" else [])
        assert r["input"]["mention"] in r["input"]["text"]
        assert pres.example(r, seed=0, epoch=0) is not None
        bad = {"selected": [k for k in r["input"]["candidates"] if k not in own][:1], "position": None}
        assert run.generators["ext.entity_link"].validate(r, bad)


def test_teacher_check(wiki_pool, tmp_path):
    spec = task("ext.entity_link", 6, length_words=[15, 60], none_share=0.0)
    run, _, _, recs = run_tasks(wiki_pool, tmp_path, spec)
    inst = accepted(recs, "ext.entity_link")[0]
    g = tel.EntityLinkChecked(wiki_pool)
    req = g.request(inst)
    assert inst["input"]["mention"] in req["messages"][1]["content"] and "{" not in req["messages"][1]["content"][:20]
    gold = inst["target"]["selected"][0]
    assert g.parse(inst, json.dumps({"answer": gold, "reason": "x"}))["selected"] == [gold]
    other = next(k for k in inst["input"]["candidates"] if k != gold)
    with pytest.raises(Skip):
        g.parse(inst, json.dumps({"answer": other}))
    with pytest.raises(Skip):
        g.parse(inst, json.dumps({"answer": "unclear"}))
    with pytest.raises(Reject):
        g.parse(inst, json.dumps({"answer": "k000000"}))
    assert g.validate(inst, {"selected": [gold], "position": None}) == []


# ============================================================================ C: consolidation

@pytest.fixture
def anchor_pool():
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] == "wikipedia"]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_consolidation_records(anchor_pool, tmp_path):
    spec = task("sem.consolidate", 14, length_words=[15, 300])
    run, sample, gen, recs = run_tasks(anchor_pool, tmp_path, spec)
    acc = accepted(recs, "sem.consolidate")
    assert len(acc) >= 10
    pres = Presenter(CAT)
    seen = set()
    for r in acc:
        assert check_record(r, anchor_pool, CAT, run.generators["sem.consolidate"], run.expected_provenance()) == []
        rec = cons._recipe(r)
        dist = {s["id"] for s in rec["sources"] if s["about"] == "distractor"}
        for x in r["target"]["records"]:
            seen.add(x["stav"])
            assert not set(x["zdroje"]) & dist
            if x["stav"] == "rozpor":
                assert x["údaj"] in cons.CONFLICTABLE
        ex = pres.example(r, seed=0, epoch=0)
        assert ex is not None and r["input"]["entity"] in ex["messages"][0]["content"]
    assert {"shoda", "jeden zdroj", "neuvedeno"} <= seen
    # a tampered source or target is caught
    r = acc[0]
    g = run.generators["sem.consolidate"]
    r2 = copy.deepcopy(r)
    k = next(iter(r2["input"]["sources"]))
    r2["input"]["sources"][k] += " Navíc byl starostou."
    assert "the sources are not the rendering of the recipe's facts" in g.validate(r2, r["target"])
    bad = copy.deepcopy(r["target"])
    if bad["records"]:
        bad["records"][0]["hodnota"] = "1111-11-11"
        assert g.validate(r, bad)


def test_consolidate_rules():
    ent = {"kind": "person", "first": "Jan", "last": "Novák", "female": False}
    recipe = {"entity": ent, "distractor": None, "fields": cons.SCHEMAS["person"], "sources": [
        {"id": "Z1", "about": "target", "format": "record", "facts": [["datum narození", [1874, 3, 12], 0],
                                                                    ["povolání", 0, 0]]},
        {"id": "Z2", "about": "target", "format": "passage", "facts": [["datum narození", [1874, 3, 12], 1],
                                                                     ["místo narození", 0, 0], ["bydliště", 2, 1]]},
        {"id": "Z3", "about": "target", "format": "record", "facts": [["místo narození", 1, 0]]}]}
    texts = cons.render_sources(recipe)
    assert texts["Z1"] == "jméno: Jan Novák\ndatum narození: 12. 3. 1874\npovolání: učitel"
    assert texts["Z2"] == "Jan Novák se narodil 12. března 1874 v Kolíně. Novák žil v Plzni."
    out = cons.consolidate(recipe)
    assert out == [
        {"údaj": "datum narození", "hodnota": "1874-03-12", "zdroje": ["Z1", "Z2"], "stav": "shoda"},
        {"údaj": "místo narození", "hodnota": "Kolín", "zdroje": ["Z2"], "stav": "rozpor"},
        {"údaj": "místo narození", "hodnota": "Tábor", "zdroje": ["Z3"], "stav": "rozpor"},
        {"údaj": "povolání", "hodnota": "učitel", "zdroje": ["Z1"], "stav": "jeden zdroj"},
        {"údaj": "bydliště", "hodnota": "Plzeň", "zdroje": ["Z2"], "stav": "jeden zdroj"},
        {"údaj": "datum úmrtí", "hodnota": None, "zdroje": [], "stav": "neuvedeno"}]
    recipe["sources"] = [dict(s, about="distractor") for s in recipe["sources"]]
    assert cons.consolidate(recipe) == []


# ============================================================================ C: consolidation, route retrieved

@pytest.fixture
def bundle_pool():
    from czech_gen.teacher_ext import consolidate as tcons
    el._INDEX.clear()
    tcons._INDEX.clear()
    docs = [
        _wiki(11, "Karel Dvořák", "Karel Dvořák (* 3. února 1893 Praha – † 15. dubna 1950 Praha) byl český sochař a "
                                  "medailér. Studoval na pražské akademii u Josefa Václava Myslbeka.", [FILL]),
        _wiki(12, "Petr Dvořák", "Petr Dvořák (* 1972 Kladno) je český hokejový brankář, odchovanec klubu v Kladně, "
                                 "který později chytal v zahraničních soutěžích.", [FILL]),
        _wiki(13, "Národní galerie", "Národní galerie je největší sbírka výtvarného umění v Česku a sídlí v Praze.",
              ["Ve sbírce jsou také medaile, jejichž autorem je Karel Dvořák, který se narodil v Praze roku 1893. "
               "Galerie je pravidelně vystavuje ve stálé expozici."]),
        _wiki(14, "Vyšehrad", "Vyšehrad je historické hradiště na skalnatém ostrohu nad Vltavou v Praze.",
              ["Sousoší v parku vytvořil Karel Dvořák podle vzoru starých pověstí. V parku se konají koncerty a "
               "procházky s průvodcem."]),
    ]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _bundle_insts(pool, tmp_path, **over):
    from czech_gen.run import Run
    from test_gen_det import config
    spec = {"sem.consolidate": {"n": 4, "route": "retrieved", "sampler": "wiki_entity_bundle",
                                "generator": "consolidate_teacher", "length_words": [40, 400], **over}}
    run = Run(config(spec), pool, CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
    return [json.loads(x) for x in (tmp_path / "run" / "instances.jsonl").read_text().splitlines()]


def _ids(inst):
    roles = {s["field"].split(".", 1)[1]: s for s in inst["sources"]}
    main = next(k for k, s in roles.items() if s["role"] == "main")
    win = [k for k, s in roles.items() if s["role"] == "candidate"]
    dist = [k for k, s in roles.items() if s["role"] == "distractor"]
    return main, win, dist


def test_retrieved_bundle_and_teacher(bundle_pool, tmp_path):
    from czech_gen.teacher_ext import consolidate as tcons
    insts = _bundle_insts(bundle_pool, tmp_path, distractor_share=1.0)
    assert len(insts) == 1                       # one bundle per person; Petr Dvořák is named nowhere else
    inst = insts[0]
    assert inst["input"]["entity"] == "Karel Dvořák" and inst["parameters"]["distractor"] is True
    assert check_record({**inst, "record_id": None}, bundle_pool, CAT)[:0] == []
    main, win, dist = _ids(inst)
    assert len(win) >= 1 and len(dist) == 1 and "Petr Dvořák" in inst["input"]["sources"][dist[0]]
    g = tcons.ConsolidateTeacher(bundle_pool)
    req = g.request(inst)["messages"][1]["content"]
    assert "Karel Dvořák" in req and all(f"[{k}]" in req for k in inst["input"]["sources"])
    gal = next(k for k in win if "medaile" in inst["input"]["sources"][k])
    good = {"records": [
        {"údaj": "datum narození", "hodnota": "1893-02-03", "stav": "shoda",
         "zdroje": [{"zdroj": main, "citace": "3. února 1893 Praha"}, {"zdroj": gal, "citace": "narodil v Praze roku 1893"}]},
        {"údaj": "místo narození", "hodnota": "Praha", "stav": "shoda",
         "zdroje": [{"zdroj": main, "citace": "3. února 1893 Praha"}, {"zdroj": gal, "citace": "narodil v Praze roku 1893"}]},
        {"údaj": "datum úmrtí", "hodnota": "1950-04-15", "stav": "jeden zdroj",
         "zdroje": [{"zdroj": main, "citace": "15. dubna 1950 Praha"}]},
        {"údaj": "místo úmrtí", "hodnota": "Praha", "stav": "jeden zdroj",
         "zdroje": [{"zdroj": main, "citace": "15. dubna 1950 Praha"}]},
        {"údaj": "povolání", "hodnota": "sochař a medailér", "stav": "jeden zdroj",
         "zdroje": [{"zdroj": main, "citace": "byl český sochař a medailér"}]}]}
    t = g.parse(inst, json.dumps(good, ensure_ascii=False))
    assert [x["údaj"] for x in t["records"]] == tcons.FIELDS
    assert t["records"][0]["zdroje"] == sorted([main, gal], key=list(inst["input"]["sources"]).index)
    assert {e["source_id"] for e in t["evidence"]} == {main, gal}
    assert g.validate(inst, t) == []
    assert render_target({**inst, "target": t}, None, CAT).strip()

    def variant(i, **kw):
        bad = copy.deepcopy(good)
        bad["records"][i].update(kw)
        return json.dumps(bad, ensure_ascii=False)
    with pytest.raises(Reject, match="not in source"):
        g.parse(inst, variant(2, zdroje=[{"zdroj": main, "citace": "zemřel roku 1950"}]))
    with pytest.raises(Reject, match="year 1951"):
        g.parse(inst, variant(2, hodnota="1951-04-15"))
    assert g.parse(inst, variant(2, stav="shoda"))["records"][2]["stav"] == "jeden zdroj"     # set from the count
    with pytest.raises(Reject, match="not in every quote"):
        g.parse(inst, variant(3, hodnota="Brno"))
    with pytest.raises(Reject, match="field datum úmrtí is missing"):
        g.parse(inst, json.dumps({"records": [r for k, r in enumerate(good["records"]) if k != 2]}, ensure_ascii=False))
    # compatible dates are no conflict
    conf = copy.deepcopy(good)
    conf["records"][0:1] = [
        {"údaj": "datum narození", "hodnota": "1893-02-03", "stav": "rozpor",
         "zdroje": [{"zdroj": main, "citace": "3. února 1893 Praha"}]},
        {"údaj": "datum narození", "hodnota": "1893", "stav": "rozpor",
         "zdroje": [{"zdroj": gal, "citace": "narodil v Praze roku 1893"}]}]
    with pytest.raises(Reject, match="compatible dates"):
        g.parse(inst, json.dumps(conf, ensure_ascii=False))
    # a conflict with the person's own entry is skipped (often another person of the same name)
    inst2 = copy.deepcopy(inst)
    inst2["input"]["sources"][gal] = inst2["input"]["sources"][gal].replace("1893", "1894")
    conf["records"][1]["hodnota"] = "1894"
    conf["records"][1]["zdroje"] = [{"zdroj": gal, "citace": "narodil v Praze roku 1894"}]
    conf["records"][2]["zdroje"] = conf["records"][2]["zdroje"][:1]       # místo narození: the lead only
    conf["records"][2]["stav"] = "jeden zdroj"
    with pytest.raises(Skip, match="own entry"):
        g.parse(inst2, json.dumps(conf, ensure_ascii=False))
    # skips: the other person cited; the lead's death year left out
    with pytest.raises(Skip, match="distractor"):
        g.parse(inst, variant(4, stav="shoda", zdroje=good["records"][4]["zdroje"] +
                              [{"zdroj": dist[0], "citace": "je český hokejový brankář"}], hodnota="sochař a brankář"))
    with pytest.raises(Skip, match="1950"):
        g.parse(inst, variant(2, hodnota=None, stav="neuvedeno", zdroje=[]))
    # a tampered target is caught
    bad = copy.deepcopy(t)
    bad["evidence"][0]["text"] = "jiný text"
    assert g.validate(inst, bad)


def test_lead_years():
    from czech_gen.teacher_ext import consolidate as tcons
    assert tcons.lead_years("Karel X (* 3. února 1893 Praha – † 15. dubna 1950 Praha) byl sochař.") == ("1893", "1950")
    assert tcons.lead_years("Karel X (1878–1949) byl sochař.") == ("1878", "1949")
    assert tcons.lead_years("Petr X (* 1972) je brankář.") == ("1972", None)
    assert tcons.lead_years("Petr X (asi 1450 – 1500) byl kupec.") == (None, None)
    assert tcons.compatible("1874", "1874-03-12") and not tcons.compatible("1874-03-12", "1874-03-13")
