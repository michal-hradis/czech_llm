"""Czech Wiktionary as a lexical resource and the lexical tasks grounded in it (#34):
the dump parser and resource documents (czech_gen/wiktionary.py, pool resource documents), the
gold routes from usage examples (czech_gen/det/wiktionary_lex.py), the trial teacher routes and
hist.archaism_explain given_expressions (czech_gen/teacher_ext/lexical.py, mock teachers), and the
strict orthography route. The Wiktionary pages here are written for the tests (not from the dump)."""

from __future__ import annotations

import json
import re

import pytest

import gen_corpus
from czech_gen import wiktionary as W
from czech_gen.exclusions import ExclusionError, Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import ExcludedDocument, SourcePool
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.teacher_ext import lexical
from czech_gen.teacher_ext.orthography import StrictOrthographyTeacher, left_old, strict_edit_type
from czech_gen.validate import check_record, check_sources
from czech_tasks import catalogue as catmod
from test_teacher_gen import Mock, config

CAT = catmod.load()

PAGES = {
    "kolej": """{{Viz|Kolej}}
== čeština ==
=== výslovnost ===
* {{IPA|kɔlɛj}}
=== podstatné jméno (1) ===
* ''rod ženský''
==== skloňování ====
{{Substantivum (cs)
  | snom = kolej
  | sgen = [[koleje]]
  | sloc = [[koleji]]
  | pins = [[kolejemi]]
}}
==== význam ====
# [[stopa]] [[po]] [[kolo|kolech]] [[vůz|vozu]]
#* {{Příklad|cs|Na polní cestě zůstaly hluboké '''koleje''' od traktoru.}}
# [[dvojice]] [[kolejnice|kolejnic]]
#* {{Příklad|cs|Vlak přijel na třetí '''kolej''' hlavního nádraží.}}
#* {{Příklad|cs|Rychlík vykolejil a vyjel z '''kolejí'''.}}&lt;ref&gt;Někdo: Kniha&lt;/ref&gt;
# {{Příznaky|cs|přen.}} [[předem]] [[daný]] [[způsob]] [[život]]a
#* {{Příklad|cs|Po nemoci se jeho život vrátil do starých '''kolejí'''.}}
==== synonyma ====
# [[rýha]], [[stopa]]
# [[trať]], {{Příznak2|hovor.}} [[koleje]]
# —
=== podstatné jméno (2) ===
==== význam ====
# [[studentský|studentská]] [[ubytovna]]
#* {{Příklad|cs|Studenti se po prázdninách vrátili na '''kolej''' v Brně.}}
# [[vysokoškolský]] [[ústav]] [[pro]] [[výuka|výuku]] [[duchovní]]ch
==== synonyma ====
# [[internát]], [[ubytovna]]
# —
==== antonyma ====
# —
== angličtina ==
=== podstatné jméno ===
==== význam ====
# [[ignored]]
""",
    "zámek": """== čeština ==
=== podstatné jméno ===
==== skloňování ====
{{Substantivum (cs)
  | snom = zámek
  | sgen = [[zámku]]
  | sins = [[zámkem]]
}}
==== význam ====
# [[zařízení]] [[k]] [[zamykání]] [[dveře|dveří]]
#* {{Příklad|cs|Klíč nepasuje do zámku a dveře zůstaly zavřené.}}
# [[výstavný|výstavné]] [[šlechtický|šlechtické]] [[sídlo]]
#* {{Příklad|cs|Kníže strávil léto na svém zámku u řeky.}}
# {{Doplnit}} [[neznámé]]
==== antonyma ====
# —
# [[chalupa]]
# —
==== fráze a idiomy ====
* [[stavět vzdušné zámky]]
""",
    "stavět vzdušné zámky": """== čeština ==
=== fráze ===
==== význam ====
# [[snít]] [[o]] [[nereálný|nereálných]] [[plán]]ech
#* {{Příklad|cs|Celý život jen '''stavěl vzdušné zámky''' a nic nedokončil.}}
""",
    "mostu": """== čeština ==
=== podstatné jméno ===
==== význam ====
# ''genitiv jednotného čísla podstatného jména [[most]]''
# ''dativ jednotného čísla podstatného jména [[most]]''
""",
    "rychtář": """== čeština ==
=== podstatné jméno ===
==== skloňování ====
{{Substantivum (cs)
  | snom = rychtář
  | sgen = [[rychtáře]]
  | sdat = [[rychtáři]]
}}
==== význam ====
# {{Příznaky|cs|zast.}} [[představený]] [[obec|obce]]
""",
    "ouřada": """== čeština ==
=== podstatné jméno ===
==== význam ====
# {{Příznaky|cs|zast.|hanl.}} [[úředník]]
""",
}

WIKT_SHA = "f" * 64


def _xml(pages: dict) -> str:
    out = ['<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">']
    for t, x in pages.items():
        x = x.replace("&lt;", "<").replace("&gt;", ">")
        esc = x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out.append(f"<page><title>{t}</title><ns>0</ns><revision><text>{esc}</text></revision></page>")
    out.append("</mediawiki>")
    return "\n".join(out)


@pytest.fixture(scope="module")
def entries(tmp_path_factory):
    p = tmp_path_factory.mktemp("wikt") / "dump.xml"
    p.write_text(_xml(PAGES), encoding="utf-8")
    return W.entries(p)


def _entry(entries, title, block=0):
    return next(e for e in entries if e["title"] == title and e["block"] == block)


# ----------------------------------------------------------------------------- parsing

def test_parse_senses_examples_relations(entries):
    k1, k2 = _entry(entries, "kolej", 1), _entry(entries, "kolej", 2)
    assert [s["definition"] for s in k1["senses"]] == ["stopa po kolech vozu", "dvojice kolejnic",
                                                       "předem daný způsob života"]
    assert k1["senses"][2]["labels"] == ["přen."] and k1["pos"] == "podstatné jméno"
    ex = k1["senses"][1]["examples"][1]
    assert ex["text"] == "Rychlík vykolejil a vyjel z kolejí." and ex["text"][slice(*ex["targets"][0])] == "kolejí"
    assert k1["senses"][0]["synonyms"] == ["rýha", "stopa"]
    assert k1["senses"][1]["synonyms"] == ["trať"] and k1["senses"][1]["labelled"] == {"synonyms": ["koleje"]}
    assert k1["senses"][2]["synonyms"] == []                    # "—": nothing listed
    assert k2["senses"][0]["synonyms"] == ["internát", "ubytovna"] and k1["forms"][:2] == ["kolej", "koleje"]
    assert not any(e["title"] == "kolej" and "ignored" in str(e) for e in entries)   # Czech section only
    z = _entry(entries, "zámek")
    assert z["phrases"] == ["stavět vzdušné zámky"] and z["senses"][1]["antonyms"] == ["chalupa"]
    ex0 = z["senses"][0]["examples"][0]                         # no bold: the one occurrence of a table form
    assert ex0["text"][slice(*ex0["targets"][0])] == "zámku"
    assert not z["senses"][2]["clean"]                          # an unknown template
    m = _entry(entries, "mostu")
    assert all(s["form"] and not W.usable(s) for s in m["senses"])     # grammatical-form pages
    assert _entry(entries, "rychtář")["senses"][0]["labels"] == ["zast."]


def test_documents_and_splits(entries):
    docs = {d["id"]: d for d in W.documents(entries, WIKT_SHA)}
    d = docs["wiktionary:kolej#podstatné jméno/1"]
    meta = d["wiktionary"]
    assert d["text"][slice(*meta["senses"][2]["definition"])] == "(přeneseně) předem daný způsob života"
    a, b, targets = meta["senses"][1]["examples"][0]
    assert d["text"][a:b] == "Vlak přijel na třetí kolej hlavního nádraží." and d["text"][slice(*targets[0])] == "kolej"
    assert d["component"] == "wiktionary:kolej" and d["license"]["redistribution"] == "allowed"
    assert docs["wiktionary:ouřada#podstatné jméno"]["split"] == "test" == W.split_of("ouřada")
    assert "wiktionary:mostu#podstatné jméno" not in docs or not any(
        W.usable(s) for s in docs["wiktionary:mostu#podstatné jméno"]["wiktionary"]["senses"])


# ----------------------------------------------------------------------------- the pool

def _corpus_docs():
    texts = {
        0: "Po prázdninách se studenti vrátili na kolej a začali se připravovat na zkoušky z matematiky.",
        1: ("Starý rychtář svolal sousedy do hospody, aby s nimi probral, jak opravit cestu ke mlýnu. "
            "Sousedé přišli všichni a dlouho se radili."),
        2: "Ministr celý rok jen stavěl vzdušné zámky a žádný z jeho slibů se nakonec nesplnil.",
        3: "Na nádraží stál vlak na první koleji a cestující nastupovali do vagonů s kufry v rukou.",
    }
    docs = []
    for i, t in texts.items():
        d = gen_corpus._doc(200 + i, "train", source="wikipedia" if i != 1 else "wikisource",
                            period="2010+" if i != 1 else "1850-1899", genre="encyclopedic",
                            text_origin="born_digital" if i != 1 else "transcription")
        d["text"] = t
        d["text_sha1"] = __import__("hashlib").sha1(t.encode()).hexdigest()
        docs.append(d)
    r = gen_corpus._doc(210, "train", source="butlcc", period="2010+", genre="news", text_origin="born_digital",
                        license={"id": "x", "redistribution": "restricted"})
    r["text"] = "Restricted: studenti bydlí na koleji v Praze a každý den jezdí tramvají do školy v centru."
    r["text_sha1"] = __import__("hashlib").sha1(r["text"].encode()).hexdigest()
    return docs + [r]


@pytest.fixture
def pool(entries):
    p = SourcePool(_corpus_docs(), Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    p.add_resource_documents(W.documents(entries, WIKT_SHA), "wiktionary", WIKT_SHA)
    return p


def test_resource_documents_only_when_named(pool):
    assert pool.resources["wiktionary"]["excluded"] == {"split:test": 1}          # ouřada
    assert all(d["source"] != "wiktionary" for d in pool.docs())
    assert all(d["source"] != "wiktionary" for d in pool.eligible({}))
    assert {d["source"] for d in pool.eligible({"source": ["wiktionary"]})} == {"wiktionary"}
    assert pool.get("wiktionary:zámek#podstatné jméno")["title"] == "zámek"


def test_resource_membership_matches_get(pool):
    zid = "wiktionary:zámek#podstatné jméno"
    assert zid in pool and pool.get(zid)["title"] == "zámek"
    assert "wiktionary:ouřada#podstatné jméno" not in pool                    # test split
    with pytest.raises(ExcludedDocument):
        pool.get("wiktionary:ouřada#podstatné jméno")
    assert len(pool) == len(pool.docs())                                       # dataset documents only
    assert {d["id"] for d in pool.resource_docs("wiktionary")} == \
        {d["id"] for d in pool.eligible({"source": ["wiktionary"]})}
    lic = pool.provenance()["resource_documents"]["wiktionary"]["licences"]
    assert lic == [{"id": "CC BY-SA 4.0", "redistribution": "allowed", "documents": len(pool.resource_docs())}]
    d = pool.get(zid)
    assert d["resource"]["sha256"] == WIKT_SHA and d["url"].startswith("https://cs.wiktionary.org/wiki/")
    assert d["license"]["url"].startswith("https://creativecommons.org/licenses/by-sa/")


def test_excluded_resource_title_group(entries, tmp_path):
    """A title group listed in the exclusions (component wiktionary:<title>) is dropped with all
    its blocks: never selected, looked up or accepted in a record."""
    excl = Exclusions.fixture("vtest", splits=["test"], sources=["wmt"], components=["wiktionary:kolej"])
    p = SourcePool(_corpus_docs(), excl)
    p.add_resource_documents(W.documents(entries, WIKT_SHA), "wiktionary", WIKT_SHA)
    assert p.resources["wiktionary"]["excluded"] == {"component": 2, "split:test": 1}
    kid = "wiktionary:kolej#podstatné jméno/1"
    assert kid not in p and not any(d["component"] == "wiktionary:kolej" for d in p.eligible({"source": ["wiktionary"]}))
    with pytest.raises(ExcludedDocument):
        p.get(kid)
    cfg = {"name": "g", "mode": "smoke", "dataset_version": "vtest", "seed": 2, "tasks": GOLD}
    run = Run(cfg, p, CAT)
    with run.open(tmp_path / "run", "t") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "run").values())
    assert recs and not any(s["component"] == "wiktionary:kolej" for r in recs for s in r["sources"])
    # a record made with the full pool, checked against the pool without kolej: rejected
    full = SourcePool(_corpus_docs(), Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    full.add_resource_documents(W.documents(entries, WIKT_SHA), "wiktionary", WIKT_SHA)
    run2 = Run({**cfg, "tasks": {"lex.word_sense": GOLD["lex.word_sense"]}}, full, CAT)
    with run2.open(tmp_path / "run2", "t") as st:
        run2.sample(st)
        run2.generate(st)
    kol = [r for r in read_records(tmp_path / "run2").values()
           if any(s["component"] == "wiktionary:kolej" for s in r["sources"])]
    assert kol
    assert any("not in the pool" in x for x in check_sources(kol[0], p))


def test_resource_documents_need_provenance(entries):
    docs = W.documents(entries, WIKT_SHA)
    z = next(d for d in docs if d["title"] == "zámek")
    o = next(d for d in docs if d["title"] == "ouřada")

    def add(doc, sha=WIKT_SHA):
        p = SourcePool([], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
        p.add_resource_documents([doc], "wiktionary", sha)
        return p

    assert "wiktionary:zámek#podstatné jméno" in add(z)
    bad = [({**o, "split": "train"}, "split"),                                 # a held-out title relabelled
           ({**z, "component": "wiktionary:jiný"}, "component"),
           ({**z, "license": {"id": "CC BY-SA 4.0"}}, "redistribution"),
           ({**z, "license": {**z["license"], "redistribution": "restricted"}}, "licence"),
           ({**z, "resource": {**z["resource"], "sha256": "0" * 64}}, "sha256"),
           ({**z, "text": z["text"] + " x"}, "text_sha1"),
           ({k: v for k, v in z.items() if k != "resource"}, "resource")]
    for doc, why in bad:
        with pytest.raises(ExclusionError, match=why):
            add(doc)
    p = add(z)
    with pytest.raises(ValueError, match="already"):
        p.add_resource_documents([z], "wiktionary", WIKT_SHA)
    with pytest.raises(ExclusionError, match="no document check"):
        SourcePool([], Exclusions.fixture("vtest", splits=["test"])).add_resource_documents(
            [{**z, "resource": {**z["resource"], "name": "other"}}], "other", WIKT_SHA)


# ----------------------------------------------------------------------------- gold routes

GOLD = {
    "lex.word_sense": {"n": 6, "route": "wiktionary", "sampler": "wiktionary_sense_example",
                       "generator": "wiktionary_sense_label", "length_words": [3, 60], "none_share": 0.3},
    "lex.lexical_relations": {"n": 4, "route": "wiktionary", "sampler": "wiktionary_relation_example",
                              "generator": "wiktionary_relation_items", "length_words": [3, 40],
                              "parameters": {"relation": "synonym", "n_items": 3}},
    "lex.expression_explain": {"n": 2, "route": "wiktionary", "sampler": "wiktionary_phrase_example",
                               "generator": "wiktionary_phrase_gloss", "length_words": [3, 60],
                               "parameters": {"mode": "explain", "given": True}},
}


def _present(run, pool, recs):
    pres = Presenter(CAT)
    for r in recs:
        if r["validation"]["status"] != "accepted":
            continue
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], \
            (r["record_id"], check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()))
        for epoch in range(3):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][0]["content"], r["record_id"]


def test_gold_routes(pool, tmp_path):
    cfg = {"name": "g", "mode": "smoke", "dataset_version": "vtest", "seed": 2, "tasks": GOLD}
    run = Run(cfg, pool, CAT)
    with run.open(tmp_path / "run", "t") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "run").values())
    assert run.fingerprint_parts()["resource_documents"] == {"wiktionary": WIKT_SHA}
    by = {}
    for r in recs:
        assert r["validation"]["status"] == "accepted", r["validation"]
        by.setdefault(r["task_id"], []).append(r)
    for r in by["lex.word_sense"]:
        senses, sel = r["input"]["senses"], r["target"]["selected"]
        assert 2 <= len(senses) <= 5 and r["input"]["word"] in r["input"]["text"]
        if r["parameters"]["include_correct"]:
            gold = {"Vlak": "dvojice kolejnic", "Rychlík": "dvojice kolejnic", "Na polní": "stopa po kolech vozu",
                    "Po nemoci": "(přeneseně) předem daný způsob života", "Studenti": "studentská ubytovna",
                    "Klíč": "zařízení k zamykání dveří", "Kníže": "výstavné šlechtické sídlo"}
            want = next(v for k, v in gold.items() if r["input"]["text"].startswith(k))
            assert [senses[i] for i in sel] == [want]
        else:
            assert sel == []
    for r in by["lex.lexical_relations"]:
        assert r["target"]["items"] and "koleje" not in r["target"]["items"]       # labelled items never
    ex = by["lex.expression_explain"][0]
    assert ex["input"]["expressions"] == ["stavěl vzdušné zámky"]
    assert ex["target"]["records"] == [{"vyraz": "stavěl vzdušné zámky", "vyznam": "snít o nereálných plánech"}]
    _present(run, pool, recs)


def test_gold_sense_without_the_correct_one(pool, tmp_path):
    """"None" only with senses of another homonym block that share no content stem with the
    example's entry; an example without two such senses keeps its sense."""
    spec = {**GOLD["lex.word_sense"], "none_share": 1.0}
    cfg = {"name": "g", "mode": "smoke", "dataset_version": "vtest", "seed": 2, "tasks": {"lex.word_sense": spec}}
    run = Run(cfg, pool, CAT)
    with run.open(tmp_path / "run", "t") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "run").values())
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs)
    none = [r for r in recs if not r["parameters"]["include_correct"]]
    assert none and all(r["target"]["selected"] == [] for r in none)
    for r in none:          # kolej (1) examples; the candidates are the two senses of kolej (2)
        main = next(s["doc_id"] for s in r["sources"] if s["field"] == "text")
        assert main == "wiktionary:kolej#podstatné jméno/1"
        assert {s["doc_id"] for s in r["sources"] if s["role"] == "candidate"} == {"wiktionary:kolej#podstatné jméno/2"}
    for r in recs:          # zámek has one block and kolej (2) no clear negatives: they keep their sense
        if r["parameters"]["include_correct"]:
            assert len(r["target"]["selected"]) == 1
    _present(run, pool, recs)


def test_near_duplicate_senses():
    from czech_gen.det.wiktionary_lex import _distinct, near_duplicate
    assert near_duplicate("dvojice kolejnic", "dvojice kolejnic na trati")          # one contains the other
    assert near_duplicate("budova sloužící k bydlení", "stavba sloužící k bydlení lidí")   # half the stems
    assert not near_duplicate("dvojice kolejnic", "studentská ubytovna")
    assert not near_duplicate("stopa po kolech vozu", "dvojice kolejnic")         # one shared 4-letter stem
    doc = {"text": "a b", "wiktionary": {"senses": [{"definition": [0, 1]}, {"definition": [2, 3]}]}}
    assert _distinct([(doc, 0), (doc, 1)], ["a"], 2) == [(doc, 1)]


# ----------------------------------------------------------------------------- teacher routes

def _block(content: str, head: str) -> list[str]:
    part = content.split(head, 1)[1].strip().split("\n\n", 1)[0]
    return [re.sub(r"^(\d+\.|-)\s*", "", x.strip()) for x in part.split("\n") if x.strip()]


def teacher(req, attempt):
    c = req["messages"][1]["content"]
    if '"sense": <number> | "none"' in c:                      # word sense, both wordings
        senses = _block(c, "SENSES:\n") if "SENSES:" in c else _block(c, "defines them:\n")
        word = re.search(r"„([^“]+)“", c).group(1)
        want = "studentská ubytovna" if "studenti" in c.lower() else "dvojice kolejnic"
        return json.dumps({"sense": senses.index(want) + 1 if want in senses else "none"})
    if '"items": ["..."]' in c and "Wiktionary lists" in c or "Candidate synonyms" in c:
        return json.dumps({"items": ["internát", "trať"] if "studenti" in c.lower() else ["trať"]})
    if '"use": "defined"' in c:
        return json.dumps({"use": "defined", "sense": 1, "vyznam": "snil o nereálných plánech"})
    if "marks as archaic" in c:
        return json.dumps({"items": [{"vyraz": "rychtář", "sense": 1, "vyznam": "představený obce"}]})
    raise AssertionError(c[:200])


TEACH = {
    "lex.word_sense": {"n": 3, "route": "teacher", "sampler": "corpus_sense_context", "generator": "sense_teacher",
                       "length_words": [5, 40]},
    "lex.lexical_relations": {"n": 2, "route": "teacher", "sampler": "corpus_relation_context",
                              "generator": "relation_fit_teacher", "length_words": [5, 40],
                              "parameters": {"relation": "synonym", "n_items": 3}},
    "lex.expression_explain": {"n": 2, "route": "teacher", "sampler": "corpus_phrase_context",
                               "generator": "phrase_explain_teacher", "length_words": [5, 60],
                               "parameters": {"mode": "explain", "given": True}},
    "hist.archaism_explain": {"n": 2, "sampler": "archaism_candidates", "generator": "archaism_gloss_teacher",
                              "length_words": [20, 60], "select": {"period": ["1850-1899"]},
                              "parameters": {"mode": "given_expressions", "max_items": 3}},
}


def test_teacher_routes(pool, tmp_path):
    run = Run(config(TEACH, redistribution=["allowed"]), pool, CAT)     # the run-level policy of a hosted teacher
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", send=Mock(teacher))
        recs = list(st.records().values())
    assert all(s["redistribution"] == "allowed" for r in recs for s in r["sources"])     # restricted text left out
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    ws = by["lex.word_sense"]
    assert ws and {r["input"]["word"] for r in ws} <= {"kolej", "koleji"}, rep   # one instance per word a run
    for r in ws:
        assert r["validation"]["status"] == "accepted", r["validation"]
        want = "studentská ubytovna" if "studenti" in r["input"]["text"] else "dvojice kolejnic"
        assert [r["input"]["senses"][i] for i in r["target"]["selected"]] == [want]
    rel = by["lex.lexical_relations"][0]
    assert rel["validation"]["status"] == "accepted" and rel["target"]["items"] and set(rel["target"]["items"]) <= {"internát", "trať"}
    ph = by["lex.expression_explain"][0]
    assert ph["target"]["records"][0] == {"vyraz": "stavěl vzdušné zámky", "vyznam": "snil o nereálných plánech"}
    ar = by["hist.archaism_explain"][0]
    assert ar["input"]["expressions"] == ["rychtář"] and ar["target"]["records"][0]["vyznam"] == "představený obce"
    _present(run, pool, recs)


def test_teacher_routes_local_policy(entries, tmp_path):
    """Without a run-level restriction (a local teacher) the samplers take restricted documents too
    (here a PDT-C-like UD treebank): the source policy is the run's (czech_gen.policy), not the
    sampler's. Wiktionary entries are never main inputs."""
    docs = _corpus_docs()
    docs[-1]["source"] = "ud"
    p = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    p.add_resource_documents(W.documents(entries, WIKT_SHA), "wiktionary", WIKT_SHA)
    run = Run(config({"lex.word_sense": {**TEACH["lex.word_sense"], "select": {"source": ["ud"]}}}), p, CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        recs = list(st.instances())
    assert recs and all(r["sources"][0]["redistribution"] == "restricted" for r in recs)
    assert not any(s["doc_id"].startswith("wiktionary:") and s["role"] == "main" for r in recs for s in r["sources"])


def test_gloss_consistency():
    assert lexical.consistency("vzdal se snahy", "vzdát něco") == (1, 0.5)
    assert lexical.gloss_problems("přestal se snažit", "vzdát něco", "Hodil flintu do žita.", "hodil flintu do žita", 0.5)
    assert not lexical.gloss_problems("snil o nereálných plánech", "snít o nereálných plánech", "", "x", 0.5)
    pat = lexical.phrase_pattern("hodit flintu do žita")
    assert pat.search("Pak hodil flintu do žita.") and not pat.search("hodil flintu do pole")


def test_archaic_index_skips_words_with_current_senses(pool):
    arch = lexical.lexicon(pool).archaic()
    assert "rychtář" in arch and "rychtáře" in arch          # a table form
    assert "zámek" not in arch and "ouřada" not in arch      # current senses; test split


# ----------------------------------------------------------------------------- strict orthography

def test_strict_orthography_rules():
    t = strict_edit_type
    assert t("Holomauci", "Holomouci", "bratrsky") == "digraph"
    assert t("wssecko", "všecko", "bratrsky") == "digraph"
    assert t("magj", "mají", "bratrsky") == "graph"
    assert t("kóň", "kůň", "bratrsky") == "quantity"
    assert t("Ne gen", "Nejen", "bratrsky") == "word_separation"
    assert t("these", "teze", "19th_century") is not None
    for o, r in [("jest", "je"), ("býti", "bíti"), ("máje", "maje"), ("dobrý", "dobrej"), ("byl", "bil")]:
        assert t(o, r, "bratrsky") is None, (o, r)              # forms, length and i/y are not spelling here
    assert t("w", "v", "19th_century") is None                  # w only in the older orthography
    assert left_old("Pan Wagner přišel s kterau") == ["kterau"]
    assert t("oučel", "účel", "bratrsky") and t("radosť", "radost", "bratrsky") and t("předkuw", "předkův", "bratrsky")
    assert t("pokusyla", "pokusila", "bratrsky") and t("y", "i", "bratrsky") and t("my", "mi", "bratrsky") is None
    assert t("kouř", "kúř", "bratrsky") is None and t("chuť", "chut", "bratrsky") is None   # positional rules only


class _Lex:
    """A synthetic MorfFlex: standard forms -> one analysis with variant '-'."""
    def __init__(self, forms):
        self.forms = set(forms)

    def analyze(self, w):
        return [(w, "NNIS1-----A----")] if w in self.forms else []


def test_left_unnormalized(monkeypatch):
    from czech_gen.teacher_ext import orthography as O
    monkeypatch.setattr(O, "_LEX", _Lex({"jeho", "není", "dům", "pán", "jest", "pak"}))
    assert O.left_unnormalized("Geho dům geho pán nenj, jest pak xqz.") == ["Geho", "geho", "nenj"]
    assert O.left_unnormalized("Dům gest Pán.") == ["gest"]                  # a bratrský homograph
    gen = StrictOrthographyTeacher(None)
    rec = {"input": {"text": "Pán geho dům."}, "parameters": {"orthography": "bratrsky"}, "sources": []}
    with pytest.raises(Reject, match="old spelling: geho"):
        gen.parse(rec, "Pán geho dům.")
    assert gen.parse(rec, "Pán jeho dům.")["text"] == "Pán jeho dům."


def test_strict_orthography_parse():
    gen = StrictOrthographyTeacher(None)
    src = "W Holomauci geho wlast dne 3. máje."
    rec = {"input": {"text": src}, "parameters": {"orthography": "bratrsky"}, "sources": []}
    t = gen.parse(rec, "V Holomouci jeho vlast dne 3. máje.")
    assert t["text"] == "V Holomouci jeho vlast dne 3. máje." and gen.validate(rec, t) == []
    with pytest.raises(Reject, match="old spelling: wlast"):
        gen.parse(rec, "V Holomouci jeho wlast dne 3. máje.")
    with pytest.raises(Reject, match="'máje.' -> 'května.'"):
        gen.parse(rec, "V Holomouci jeho vlast dne 3. května.")
