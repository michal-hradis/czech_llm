"""cls.text_traits (#172): the class inventory, the two-run generator and the sampler."""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest

from czech_gen.interfaces import Reject
from czech_gen.present.register import markers
from czech_gen.teacher_ext.traits import EMPTY, TextTraitsTeacher, class_ids, class_name, inventory, teacher_prompt
from czech_tasks.render import _labels
from scripts.traits_balance import keep_records

from test_teacher_ext import _check_and_present, run_tasks
from test_teacher_labels import pool  # noqa: F401  (fixture)

DIMS = sorted(inventory())
SPEC = {"cls.text_traits": {"n": 12, "sampler": "trait_passage", "generator": "text_traits_teacher",
                            "length_words": [40, 200], "raw_share": 0.3, "reduce_share": 0.5,
                            "parameters": {"dimension": {"choice": {d: 1 for d in DIMS}},
                                           "label_names": {"choice": {"czech": 1, "paraphrased": 1, "codes": 1}},
                                           "definitions": {"choice": {"names_only": 1, "with_definitions": 1}},
                                           "context": {"choice": {"none": 1, "given": 1}}}}}


def test_inventory():
    assert len(DIMS) == 18
    for dim, d in inventory().items():
        ids = set(re.findall(r"^\s*-\s*`([^`]+)`", re.split(r"(?im)^#\s+(?:possible\s+)?classes\s*$", d["prompt"])[1]
                             .split("\n# ")[0], re.M))
        assert ids == set(d["classes"]) - {EMPTY}, dim
        for names in ("czech", "paraphrased", "codes"):
            shown = [class_name(dim, c, names) for c in d["classes"]]
            assert len(set(shown)) == len(shown) and not any("," in x for x in shown)
            assert class_ids(dim, shown, names) == list(d["classes"])
            assert not any(any(markers(x)) for x in shown), dim          # no name reads as a form of address
        # the two Czech sets never use one name for different classes
        for c, v in d["classes"].items():
            assert all(o["czech"] != v["paraphrased"] for k, o in d["classes"].items() if k != c), (dim, c)


@pytest.mark.parametrize("dim", DIMS)
def test_prompt_offers_only_the_given_classes(dim):
    ids = list(inventory()[dim]["classes"])
    offered = ids[::-1][:-1]                                   # reversed, without the first class
    p = teacher_prompt(dim, offered, "TEXT {x}", "BEFORE")
    assert "TEXT {x}" in p and "BEFORE" in p and "{prefix_text}" not in p and "reason\" in Czech" in p
    listed = [m for m in re.findall(r"^\s*-\s*`([^`]+)`", p, re.M) if m in ids]
    assert listed == [c for c in offered if c != EMPTY]
    rules = p.split("# Output")[0]
    assert f"`{ids[0]}`" not in rules


def _first(req, attempt, agree=True):
    p = req["messages"][0]["content"]
    ids = re.findall(r"^\s*-\s*`([a-z0-9_]+)`", p, re.M)
    pick = sorted(ids)[0] if agree else ids[0]
    key = "classes" if '"classes"' in p else "class"
    return json.dumps({"reason": "Text to říká zcela jasně a výslovně.", key: [pick] if key == "classes" else pick},
                      ensure_ascii=False)


def test_agreeing_runs(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, SPEC, _first)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert len(acc) >= 8 and len(acc) == len(recs)
    for r in acc:
        p, inp = r["parameters"], r["input"]
        assert (inp["classes"] is None) == (p["definitions"] == "names_only")
        assert (inp["context"] is None) == (p["context"] == "none")
        assert r["target"]["labels"][0] in inp["label_set"].split(", ")
        assert r["target"]["explanation"].startswith("Text to říká")
    _check_and_present(run, pool, recs)


def test_disagreeing_runs(pool, tmp_path):  # noqa: F811
    run, rep, recs = run_tasks(pool, tmp_path, SPEC, lambda q, a: _first(q, a, False))
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs)
    assert all("disagree" in " ".join(r["validation"]["problems"]) for r in recs)


def _inst(dim, max_labels):
    return {"input": {"text": "x", "context": None, "label_set": ", ".join(inventory()[dim]["classes"])},
            "parameters": {"dimension": dim, "label_names": "codes", "max_labels": max_labels}}


def test_parsing():
    g, one, two = TextTraitsTeacher(None), _inst("complexity", "one"), _inst("subject_domain", "two")
    ids = list(inventory()["complexity"]["classes"])
    assert g.parse_part(one, "a", json.dumps({"reason": "r", "class": ids[0]}))["ids"] == [ids[0]]
    with pytest.raises(Reject, match="not in the class list"):
        g.parse_part(one, "a", '{"reason": "r", "class": "nonsense"}')
    with pytest.raises(Reject, match="too many"):
        g.parse_part(one, "a", json.dumps({"class": ids[:2]}))
    assert g.parse_part(two, "a", '{"reason": "r", "classes": []}')["ids"] == [EMPTY]
    s = list(inventory()["subject_domain"]["classes"])
    x = g.parse_part(two, "a", json.dumps({"reason": "Text pojednává o " + s[1] + " a dalším.", "classes": [s[1], s[0]]}))
    y = g.parse_part(two, "b", json.dumps({"reason": "", "classes": [s[0], s[1]]}))
    t = g.combine(two, {"a": x, "b": y})
    assert t["labels"] == s[:2] and t["explanation"] is None     # the reason names a class id


def _kept(rows):
    """Class counts and number of the kept records, for {classes: number of records}."""
    recs = [(f"{'+'.join(ids)}/{i}", list(ids)) for ids, n in rows.items() for i in range(n)]
    keep = keep_records(recs, 0.4, 2)
    return Counter(c for rid, ids in recs if rid in keep for c in ids), len(keep)


def test_balance():
    assert _kept({("a",): 90, ("b",): 30, ("c",): 30})[0] == {"a": 40, "b": 30, "c": 30}
    assert _kept({("a",): 95, ("b",): 5})[0] == {"a": 10, "b": 5}
    assert _kept({("a",): 900, ("b",): 400, ("c",): 1})[0] == {"a": 800, "b": 400, "c": 1}


def test_balance_counts_both_classes_of_a_record():
    rows = {("a",): 900, ("a", "b"): 200, ("a", "c"): 200, ("b",): 150, ("c",): 150, ("d",): 150}
    n, total = _kept(rows)
    assert 0 < n["a"] <= 0.4 * total
    assert sum(n.values()) - total < n["a"]                 # "a" also stays as the only class
    assert n["d"] == 150                                    # a rare class loses nothing


def test_json_of_the_annotation_app():
    one = {"labels": ["easy"], "label_set": ["easy", "expert"], "multi_label": False, "per_item": None,
           "explanation": "Věty jsou krátké."}
    two = {**one, "labels": ["easy", "expert"], "multi_label": True}
    assert json.loads(_labels("json_app", one, None, {})) == {"reason": "Věty jsou krátké.", "class": "easy"}
    assert json.loads(_labels("json_app", two, None, {})) == {"reason": "Věty jsou krátké.", "classes": ["easy", "expert"]}
