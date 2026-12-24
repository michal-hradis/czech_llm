"""Category proposals for a collection of passages (cls.taxonomy_generate, #34): the collection
sampler, the mechanical checks of the teacher's taxonomy, and an end-to-end run with a mock
teacher whose records are validated and presented. Synthetic text only."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

import gen_corpus
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present.compose import Presenter
from czech_gen.present.ids import IdView, remap_target
from czech_gen.run import Run
from czech_gen.teacher_ext.taxonomy import TaxonomyTeacher, ari, top_topic
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod
from test_teacher_gen import Mock, config

CAT = catmod.load()

TOPIC_TEXTS = {
    "sport": ["Fotbalový zápas skončil remízou, hráči i trenér byli s výsledkem v lize spokojeni a fanoušci slavili.",
              "Hokejový turnaj vyhrál domácí klub, jehož hráči v závěru zápasu vstřelili rozhodující gól.",
              "Na mistrovství v tenisu postoupila mladá hráčka do semifinále, trenér ocenil její výkon v zápase."],
    "školství": ["Obecní škola dostane novou třídu, protože počet žáků stále roste a učitelé už nemají kde učit.",
                 "Gymnázium otevře pro studenty kurz programování, výuka začne v září pod vedením dvou učitelů.",
                 "Ředitel školy pochválil žáky za výsledky ve vědomostní soutěži, učitelé jim připravili výlet."],
    "zdravotnictví": ["Nemocnice otevřela nové oddělení, kde lékaři budou léčit pacienty s chorobami srdce.",
                      "Epidemie chřipky zaplnila čekárny, lékaři doporučují očkování a pacientům radí zůstat doma.",
                      "Zdravotní pojišťovna zaplatí pacientům léčbu v lázních, rozhodli o tom lékaři komise."],
}
NEUTRAL = "Odpoledne bylo slunečno a na náměstí se procházeli lidé, kteří si užívali příjemného dne venku."


def _doc(i: int, text: str) -> dict:
    d = gen_corpus._doc(i, "train", source="wikipedia", period="2010+", year=2015, genre="news",
                        text_origin="born_digital")
    text = "\n\n".join(f"{text} Zpráva číslo {i}{k}." for k in range(6))    # long enough for the route
    d["text"] = text
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


def _pool():
    docs, i = [], 400
    for _ in range(4):
        for texts in TOPIC_TEXTS.values():
            for t in texts:
                docs.append(_doc(i, t))
                i += 1
    for _ in range(4):
        docs.append(_doc(i, NEUTRAL))
        i += 1
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _topic_of(text: str) -> str:
    return top_topic(text) or "jiné"


def taxonomy_teacher(req, attempt):
    c = req["messages"][1]["content"]
    n = int(re.search(r"Give exactly (\d+) categories", c).group(1))
    passages = re.findall(r"^\[(\d+)\]\n(.+)$", c, re.M)
    groups: dict[str, list[int]] = {}
    for num, text in passages:
        groups.setdefault(_topic_of(text), []).append(int(num))
    cats = [{"kategorie": t.capitalize() if t != "jiné" else "jiné", "popis": f"zprávy o tématu {t}", "polozky": nums}
            for t, nums in groups.items()]
    assert len([x for x in cats if x["kategorie"] != "jiné"]) == n
    return json.dumps({"categories": cats}, ensure_ascii=False)


TASKS = {"cls.taxonomy_generate": {"n": 6, "route": "teacher", "sampler": "taxonomy_collection",
                                   "generator": "taxonomy_teacher", "item_words": [8, 80], "n_items": [5, 8],
                                   "stray_share": 0.5,
                                   "parameters": {"structure": "flat", "n_categories": {"choice": {2: 1, 3: 1}},
                                                  "assign_items": {"choice": {True: 2, False: 1}}}}}


def test_end_to_end_with_a_mock_teacher(tmp_path):
    pool = _pool()
    run = Run(config(TASKS), pool, CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, tmp_path / "run" / "teacher", send=Mock(taxonomy_teacher))
        recs = list(st.records().values())
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert len(acc) >= 4, rep
    assert {r["parameters"]["assign_items"] for r in acc} == {True, False}
    pres = Presenter(CAT)
    g = run.generators["cls.taxonomy_generate"]
    for r in acc:
        assert check_record(r, pool, CAT, g, run.expected_provenance()) == [], r["record_id"]
        comps = [s["component"] for s in r["sources"]]
        assert len(set(comps)) == len(comps) == len(r["input"]["items"])     # different documents
        n = int(r["input"]["n_categories"])
        named = [x for x in r["target"]["records"] if x["kategorie"] != "jiné"]
        assert len(named) == n
        if r["parameters"]["assign_items"]:
            ids = [k for x in r["target"]["records"] for k in x["polozky"]]
            assert sorted(ids) == sorted(r["input"]["items"])
        else:
            assert all("polozky" not in x for x in r["target"]["records"])
        assert pres.supported(r)
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][0]["content"]


def _inst(n=2, assign=True):
    items = {"k1": TOPIC_TEXTS["sport"][0], "k2": TOPIC_TEXTS["školství"][0], "k3": TOPIC_TEXTS["sport"][1],
             "k4": TOPIC_TEXTS["školství"][1], "k5": NEUTRAL}
    return {"input": {"items": items, "n_categories": str(n)},
            "parameters": {"structure": "flat", "n_categories": n, "assign_items": assign}, "strata": {}}


def _ans(cats):
    return json.dumps({"categories": [{"kategorie": a, "popis": b, "polozky": c} for a, b, c in cats]},
                      ensure_ascii=False)


def test_taxonomy_checks():
    t = TaxonomyTeacher(None)
    inst = _inst()
    prompt = t.request(inst)["messages"][1]["content"]
    assert "exactly 2 categories" in prompt and "[1]\n" + inst["input"]["items"]["k1"] in prompt and "{n}" not in prompt
    # categories ordered by their first passage, jiné last; item ids in input order
    tgt = t.parse(inst, _ans([("jiné", "ostatní", [5]), ("Školství", "školy a žáci", [4, 2]),
                              ("Sport", "zápasy a turnaje", [3, 1])]))
    assert [r["kategorie"] for r in tgt["records"]] == ["Sport", "Školství", "jiné"]
    assert tgt["records"][1]["polozky"] == ["k2", "k4"] and list(tgt["fields"]) == ["kategorie", "popis", "polozky"]
    assert t.validate(inst, tgt) == []
    assert t.validate(inst, dict(tgt, records=tgt["records"][::-1]))          # order
    for bad, msg in [
        ([("Sport", "a", [1, 3]), ("Školství", "b", [2, 4])], r"passages \[5\] are in no category"),
        ([("Sport", "a", [1, 3, 5]), ("Školství", "b", [2, 4, 5])], "several categories"),
        ([("Sport", "a", [1, 3, 5]), ("Sport", "b", [2, 4])], "same name"),
        ([("Sport a tělesná výchova mládeže", "a", [1, 3, 5]), ("Školy", "b", [2, 4])], "at most 4 words"),
        ([("Sport", "", [1, 3, 5]), ("Školy", "b", [2, 4])], "one-line description"),
        ([("Sport", "a", [1, 3, 5, 2, 4])], "exactly 2 categories"),
        ([("Sport", "a", [1]), ("Školy", "b", [2]), ("jiné", "c", [3, 4, 5])], "passages in jiné"),
        ([("Sport", "a", [1, 3]), ("Ostatní", "b", [2, 4, 5])], "catch-all"),
        ([("Sport", "a", [1, 3, 9]), ("Školy", "b", [2, 4, 5])], "not a passage number"),
    ]:
        with pytest.raises(Reject, match=msg):
            t.parse(inst, _ans(bad))
    # assign_items false: names and descriptions only, the assignment still checked
    inst2 = _inst(assign=False)
    tgt2 = t.parse(inst2, _ans([("Sport", "zápasy", [1, 3, 5]), ("Školství", "školy", [2, 4])]))
    assert tgt2["records"] == [{"kategorie": "Sport", "popis": "zápasy"}, {"kategorie": "Školství", "popis": "školy"}]
    assert t.validate(inst2, tgt2) == []
    with pytest.raises(Reject):
        t.parse(inst2, _ans([("Sport", "zápasy", [1, 3])]))


def test_ids_are_remapped_and_records_follow_the_presentation_order():
    import random
    tgt = {"fields": {"kategorie": {"type": "str"}, "popis": {"type": "str"}, "polozky": {"type": "ids"}},
           "records": [{"kategorie": "A", "popis": "a", "polozky": ["k1", "k3"]},
                       {"kategorie": "jiné", "popis": "c", "polozky": ["k4"]},
                       {"kategorie": "B", "popis": "b", "polozky": ["k2"]}]}
    view = IdView(["k2", "k4", "k3", "k1"], "num1", random.Random(0))
    out = remap_target("records", tgt, view)
    assert [r["kategorie"] for r in out["records"]] == ["B", "A", "jiné"]
    a = out["records"][1]["polozky"]
    assert [view.to_canonical[x] for x in a] == ["k3", "k1"]


def test_ari():
    assert ari(["a", "a", "b", "b"], [1, 1, 2, 2]) == 1.0
    assert ari(["a", "a", "b", "b"], [1, 2, 1, 2]) < 0


def test_presented_order_with_shuffled_items(tmp_path):
    """Review of #126: with assignments, the answer lists categories by the first displayed text
    (jiné last) and the instruction says so; names only, no order is asked for."""
    pool = _pool()
    run = Run(config(TASKS), pool, CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.teacher_run(st, tmp_path / "run" / "teacher", send=Mock(taxonomy_teacher))
        recs = [r for r in st.records().values() if r["validation"]["status"] == "accepted"]
    order_clauses = ["v jakém se v textech objevují poprvé", "podle prvního textu", "objevují poprvé"]
    pres = Presenter(CAT)
    seen = {True: 0, False: 0}
    for r in recs:
        assign = r["parameters"]["assign_items"]
        for epoch in range(12):
            ex = pres.example(r, seed=0, epoch=epoch)
            if ex is None:
                continue
            user, answer = ex["messages"][0]["content"], ex["messages"][1]["content"]
            if not assign:
                assert not any(c in user for c in order_clauses), user
                assert "jiné" not in answer
                seen[False] += 1
                continue
            pos = {k: user.index(t) for k, t in r["input"]["items"].items()}
            cats = r["target"]["records"]
            want = sorted(cats, key=lambda c: (c["kategorie"] == "jiné", min(pos[k] for k in c["polozky"])))
            got = sorted(cats, key=lambda c: answer.index(c["kategorie"]))
            assert [c["kategorie"] for c in got] == [c["kategorie"] for c in want], (user, answer)
            if "objevují poprvé" in user or "podle prvního textu" in user:
                assert "jiné" in user.split("poprvé")[-1] or "jen „jiné“ patří na konec" in user
            seen[True] += 1
    assert seen[True] and seen[False]


def test_names_only_rejects_jine_and_stray_respects_the_item_limit(tmp_path):
    t = TaxonomyTeacher(None)
    inst = _inst(assign=False)
    good = {"fields": {"kategorie": {"type": "str"}, "popis": {"type": "str"}},
            "records": [{"kategorie": "Sport", "popis": "zápasy"}, {"kategorie": "Školství", "popis": "školy"}]}
    assert t.validate(inst, good) == []
    bad = dict(good, records=good["records"] + [{"kategorie": "jiné", "popis": "ostatní"}])
    assert any("jiné" in p for p in t.validate(inst, bad))
    # every collection, the stray passage included, within n_items
    tasks = {"cls.taxonomy_generate": dict(TASKS["cls.taxonomy_generate"], n=8, n_items=[4, 5], stray_share=1.0,
                                           parameters={"structure": "flat", "n_categories": 2, "assign_items": True})}
    run = Run(config(tasks), _pool(), CAT)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
    insts = [json.loads(x) for x in (tmp_path / "run" / "instances.jsonl").read_text().splitlines()]
    assert insts and all(len(i["input"]["items"]) <= 5 for i in insts)
    assert any(None in i["strata"]["hints"].values() for i in insts)          # stray passages were added
