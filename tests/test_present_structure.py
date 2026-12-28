"""Prompt structure variants (#138): position, system messages, English instructions, combined
requests and follow-up turns (czech_gen/present/structure.py), on the presentation fixture."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from czech_gen.present.compose import source_meta

from czech_gen.present import Presenter
from czech_gen.present import export as exp
from czech_gen.present import pools
from czech_gen.present.structure import CZECH_LETTERS_RE, Structurer, count_keys, heldout_combination, structure_problems
from czech_tasks import catalogue as catmod

FIX = Path(__file__).parent / "fixtures" / "present"
FULL = {"position": {"before": 0.4, "after": 0.3, "split": 0.3},
        "system": {"none": 0.4, "generic": 0.2, "task": 0.2, "instruction": 0.2},
        "english": {"share": 0.5},
        "combined": {"share": 1.0, "tasks": ["ext.ner", "sum.abstractive", "sum.title", "cls.topic"]},
        "followup": {"subset": 0.5, "correction": 0.5, "reformat": 0.5,
                     "reformat_types": ["text_list", "spans", "records", "labels"]}}


@pytest.fixture(scope="module")
def cat():
    return catmod.load()


@pytest.fixture(scope="module")
def presenter(cat):
    return Presenter(cat)


@pytest.fixture(scope="module")
def records():
    with open(FIX / "records.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def roles(ex):
    return [m["role"] for m in ex["messages"]]


def nested_ner(records):
    return next(r for r in records if r["task_id"] == "ext.ner" and r["parameters"]["label_set"] == "all"
                and r["target"].get("allow_nested") and r["target"]["spans"])


def same_text_pair(records, task_a, task_b):
    """A record of task_a and a copy of a task_b record moved onto the same text and source."""
    a = next(r for r in records if r["task_id"] == task_a and r["parameters"].get("label_set", "all") == "all")
    b = copy.deepcopy(next(r for r in records if r["task_id"] == task_b))
    b["input"]["text"] = a["input"]["text"]
    b["sources"] = copy.deepcopy(a["sources"])
    return a, b


# ----------------------------------------------------------------------------- specification

def test_structure_and_english_specs_are_consistent(cat, presenter):
    assert structure_problems(cat, presenter) == []


def test_heldout_compositions_and_related_tasks_are_never_combined(cat):
    rel = {"ext.ner": ["ext.keyphrases"], "corr.ocr_correct": ["corr.ocr_flag"]}
    assert heldout_combination(["ext.ner", "tr.translate"], cat, rel) == "comp.translate_extracted"
    assert heldout_combination(["ext.keyphrases", "tr.translate"], cat, rel) == "comp.translate_extracted"
    assert heldout_combination(["corr.ocr_flag", "ext.ner"], cat, rel) == "comp.ocr_extract_normalize"
    assert heldout_combination(["comp.ocr_extract_normalize"], cat, rel) == "comp.ocr_extract_normalize"
    assert heldout_combination(["ext.ner", "sum.abstractive"], cat, rel) is None


# ----------------------------------------------------------------------------- single examples

def test_rendering_is_deterministic_by_seed(presenter, records):
    a, b, c = (Structurer(presenter, FULL, s) for s in (0, 0, 1))
    one = [a.example(r, 2) for r in records]
    assert one == [b.example(r, 2) for r in records]
    assert one != [c.example(r, 2) for r in records]
    assert a.extra(records, 0) == b.extra(records, 0)


def test_without_structure_shares_the_example_is_the_presenters(presenter, records):
    st = Structurer(presenter, {}, 0)
    for r in records[:80]:
        ex, ref = st.example(r, 1), presenter.example(r, seed=0, epoch=1)
        if ref is None:
            assert ex is None
            continue
        assert ex["messages"] == ref["messages"] or ref["meta"]["layout"]["position"] == "after"
        assert ex["meta"]["structure"]["system"] == "none" and ex["meta"]["structure"]["language"] == "cs"


def test_shares_are_followed_and_recorded(presenter, records):
    st = Structurer(presenter, FULL, 0)
    c = Counter()
    n = 0
    for e in range(4):
        for r in records:
            ex = st.example(r, e)
            if ex is None:
                continue
            n += 1
            c.update(count_keys(ex["meta"]))
            s = ex["meta"]["structure"]
            assert roles(ex)[-2:] == ["user", "assistant"] and roles(ex)[0] in ("system", "user")
            assert (roles(ex)[0] == "system") == (s["system"] != "none")
    assert abs(c["system:none"] / n - 0.4) < 0.07
    assert abs(c["system:instruction"] / n - 0.2) < 0.06
    assert c["position:split"] > 0.1 * n and c["position:after"] > 0.1 * n
    assert c["language:en"] > 0


def test_positions(presenter, records):
    st = Structurer(presenter, {"position": {"split": 1.0}}, 0)
    split = 0
    for r in records:
        priv = presenter.example(r, seed=0, epoch=0, private=True)
        ex = st.example(r, 0)
        if ex is None or not priv["_block"].strip():
            continue
        content = ex["messages"][0]["content"]
        if ex["meta"]["structure"]["position"] == "split":
            split += 1
            assert content == f"{priv['_task']}\n\n{priv['_block']}\n\n{priv['_constraints']}"
        else:          # nothing to put after the input, or a direction word
            assert not priv["_constraints"] or st.forward.search(priv["_constraints"]) or st.backward.search(priv["_task"])
    assert split > len(records) / 2
    after = Structurer(presenter, {"position": {"after": 1.0}}, 0)
    for r in records:
        ex = after.example(r, 0)
        if ex is not None and ex["meta"]["structure"]["position"] == "after":
            instr = ex["messages"][0]["content"].rsplit("\n\n", 1)[-1]
            assert not after.forward.search(instr)


def test_instruction_as_system_message(presenter, records):
    st = Structurer(presenter, {"system": {"instruction": 1.0}}, 0)
    seen = 0
    for r in records:
        priv = presenter.example(r, seed=0, epoch=0, private=True)
        ex = st.example(r, 0)
        if ex is None or ex["meta"]["structure"]["system"] != "instruction":
            continue
        seen += 1
        assert ex["messages"][0] == {"role": "system", "content": priv["_instruction"]}
        assert ex["messages"][1] == {"role": "user", "content": priv["_block"]}
        assert ex["messages"][2] == priv["messages"][-1]
    assert seen > len(records) / 2


def test_task_system_message_names_the_task(presenter, records, cat):
    st = Structurer(presenter, {"system": {"task": 1.0}}, 0)
    ex = st.example(records[0], 0)
    assert ex["messages"][0]["role"] == "system" and cat.task(records[0]["task_id"])["name"] in ex["messages"][0]["content"]


def test_english_instructions_keep_the_czech_answer(presenter, records):
    st = Structurer(presenter, {"english": {"share": 1.0}}, 0)
    en_tasks = set(st.en["tasks"])
    seen = Counter()
    for e in range(3):
        for r in records:
            if r["task_id"] not in en_tasks:
                continue
            ref = presenter.example(r, seed=0, epoch=e)
            ex = st.example(r, e)
            if ex is None:
                continue
            assert ex["messages"][-1] == ref["messages"][-1]          # the answer does not change
            if ex["meta"]["rendering"] not in st.en["tasks"][r["task_id"]]["renderings"]:
                assert ex["meta"]["structure"]["language"] == "cs"
                continue
            assert ex["meta"]["structure"]["language"] == "en" and ex["meta"]["core"]["language"] == "en"
            seen[r["task_id"]] += 1
            prompt = ex["messages"][0]["content"]
            instruction = prompt.replace(r["input"]["text"], "")
            # quoted literals: the answer strings („BEZ ZMĚN“, „Žádné“) and given expressions („{keep}“)
            assert not CZECH_LETTERS_RE.search(re.sub(r"„[^“]*“", "", instruction))
            if st.en["tasks"][r["task_id"]].get("answer_language"):
                assert any(x in prompt for x in st.en["answer_language"])
    assert len(seen) >= 10


def test_english_heldout_cores_only_for_evaluation(presenter, records):
    train = Structurer(presenter, {"english": {"share": 1.0}}, 0)
    held = Structurer(presenter, {"english": {"share": 1.0, "cores": "heldout"}}, 0)
    heldout_ids = {c["id"] for t in train.en_pools.values() for c in t["cores"] if c.get("heldout")}
    used = Counter()
    for e in range(4):
        for r in records:
            for st, name in ((train, "train"), (held, "held")):
                ex = st.example(r, e)
                if ex is not None and ex["meta"]["structure"]["language"] == "en":
                    used[(name, ex["meta"]["core"]["id"] in heldout_ids)] += 1
    assert used[("train", True)] == 0 and used[("train", False)] > 0
    assert used[("held", False)] == 0 and used[("held", True)] > 0


def test_english_pool_checks():
    cfg = pools.load_config("configs/presentation/pools_en.yaml")
    assert pools.cheap_problems(cfg, "sum.abstractive", "Summarize the text.") == []
    assert "not_english" in pools.cheap_problems(cfg, "sum.abstractive", "Shrň text do několika vět.")
    assert "format_wording" in pools.cheap_problems(cfg, "sum.abstractive", "Summarize the text in Czech.")
    assert pools.cheap_problems(cfg, "sum.abstractive", "Use only information from the text.") == []
    reqs = pools.generation_requests(cfg)
    assert reqs and all("English instructions" in r["messages"][0]["content"] for r in reqs)


# ----------------------------------------------------------------------------- combined requests

def test_two_requests_about_one_text(presenter, records):
    a, b = same_text_pair(records, "ext.ner", "sum.abstractive")
    st = Structurer(presenter, FULL, 0)
    out = st.combined([a, b], 0)
    assert len(out) == 1
    ex = out[0]
    s = ex["meta"]["structure"]
    assert s["kind"] == "combined" and {p["task_id"] for p in s["parts"]} == {"ext.ner", "sum.abstractive"}
    assert roles(ex) == ["user", "assistant"]
    var = st.spec["combined"]["variants"][s["variant"]]
    ans = ex["messages"][1]["content"]
    assert ans.startswith(var["heading"].format(n=1) + "\n") and "\n\n" + var["heading"].format(n=2) + "\n" in ans
    assert ex["messages"][0]["content"].count(a["input"]["text"]) == 1
    assert ex["meta"]["sources"] == source_meta(a["sources"])


def test_combined_cap_per_task_pair(presenter, records):
    a, b = same_text_pair(records, "ext.ner", "sum.abstractive")
    c, d = copy.deepcopy(a), copy.deepcopy(b)
    for x in (c, d):
        x["record_id"] += "-2"
        x["input"]["text"] += " Konec."
    cfg = {"combined": {"share": 1.0, "tasks": ["ext.ner", "sum.abstractive"]}}
    capped = {"combined": {**cfg["combined"], "max_per_pair": 1}}
    both = [e for e in range(10) if len(Structurer(presenter, cfg, 0).combined([a, b, c, d], e)) == 2]
    assert both
    assert all(len(Structurer(presenter, capped, 0).combined([a, b, c, d], e)) == 1 for e in both)


def test_combined_needs_the_same_text_source_and_no_heldout_pair(presenter, records):
    st = Structurer(presenter, {**FULL, "combined": {"share": 1.0, "tasks": ["ext.ner", "sum.abstractive", "corr.ocr_correct"]}}, 0)
    a, b = same_text_pair(records, "ext.ner", "sum.abstractive")
    other = copy.deepcopy(b)
    other["sources"] = [dict(x, component="elsewhere", doc_id="elsewhere") for x in other["sources"]]
    assert st.combined([a, other], 0) == []                          # another source unit: maybe another split
    a, c = same_text_pair(records, "ext.ner", "corr.ocr_correct")
    assert st.combined([a, c], 0) == []                              # comp.ocr_extract_normalize is held out
    a, b = same_text_pair(records, "ext.ner", "sum.abstractive")
    assert st.combined([a, b], 0)
    assert Structurer(presenter, {"combined": {"share": 0.0, "tasks": FULL["combined"]["tasks"]}}, 0).extra([a, b], 0) == []


# ----------------------------------------------------------------------------- follow-up turns

def test_followup_subset_and_correction_are_exact_projections(presenter, records):
    rec = nested_ner(records)
    st = Structurer(presenter, FULL, 0)
    for kind in ("subset", "correction"):
        ex = None
        for e in range(12):
            ex = getattr(st, f"_{kind}")(rec, e)
            if ex is not None:
                break
        assert ex is not None, kind
        assert roles(ex) == ["user", "assistant", "user", "assistant"]
        s = ex["meta"]["structure"]
        last = s["answers"][-1]
        labels = last["label_set"]
        assert st._types_pl(labels) in ex["messages"][2]["content"]            # the turn asks for its answer
        proj = copy.deepcopy(rec)
        proj["target"]["label_set"] = labels
        proj["target"]["spans"] = [x for x in rec["target"]["spans"] if x["label"] in labels]
        assert ex["messages"][3]["content"] == presenter._output(
            proj, last["rendering"], {"input": proj["input"], "target": proj["target"], "view": None, "items_field": None})
        assert ex["messages"][3]["content"] != ex["messages"][1]["content"]
        if kind == "correction":
            assert s["answers"][0]["label_set"] != labels


def test_followup_reformat_states_the_new_format(presenter, records, cat):
    st = Structurer(presenter, FULL, 0)
    n = 0
    for rec in records:
        if cat.task(rec["task_id"])["canonical_target"]["type"] not in st.reformat_types:
            continue
        ex = st._reformat(rec, 0)
        if ex is None:
            continue
        n += 1
        a1, a2 = ex["meta"]["structure"]["answers"]
        assert a1["rendering"] != a2["rendering"] and ex["messages"][1]["content"] != ex["messages"][3]["content"]
        ttype = cat.task(rec["task_id"])["canonical_target"]["type"]
        assert presenter._output(rec, a2["rendering"], presenter.example(rec, seed=0, epoch=0, private=True)["_shown"]) \
            is not None
        assert len(ex["messages"][2]["content"].split()) > 5
        assert ex["messages"][3]["content"] is not None and ttype
        # the second request asks for its target: a clause of the record's own (parameter-dependent)
        # format of the second rendering, not of the plain formats.yaml entry
        import re as _re
        from czech_gen.present.register import match as _match
        clauses = [c for c in presenter.format_spec(rec, a2["rendering"])["clauses"] if c]
        frags = [max(_re.split(r"\{[^}]*\}", _match(c, reg)), key=len).strip(" .,:")
                 for c in clauses for reg in ("informal", "formal", "neutral")]
        assert any(f and f in ex["messages"][2]["content"] for f in frags), ex["messages"][2]["content"]
    assert n >= 10


def test_export_with_structure_records_and_counts_it(tmp_path, presenter, records):
    run = tmp_path / "run"
    run.mkdir()
    a, b = same_text_pair(records, "ext.ner", "sum.abstractive")
    b["record_id"] += "-moved"
    with open(run / "records.jsonl", "w", encoding="utf-8") as f:
        for r in records + [b]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cfg = {**exp.load_config(), "projections": {}, "structure": FULL}
    info = exp.export([run], tmp_path / "out", cfg, presenter, allow_smoke=True)
    again = exp.export([run], tmp_path / "out2", cfg, presenter, allow_smoke=True)
    assert info["sha256"] == again["sha256"]
    rows = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert all("structure" in r["meta"] for r in rows)
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    st = man["counts"]["structure"]
    assert st["kind:combined"] >= 1 and st.get("kind:followup:reformat", 0) >= 1 and st["language:en"] >= 1
    assert sum(v for k, v in st.items() if k.startswith("kind:")) == man["examples"]
    for r in rows:
        if r["meta"]["structure"]["kind"] != "single":
            assert r["messages"][-1]["role"] == "assistant" and r["meta"]["sources"]


def test_heldout_english_cores_never_in_a_training_export(tmp_path):
    """#138 review: the held-out English cores are evaluation-only."""
    cfg = exp.load_config()
    cfg["structure"] = {**cfg["structure"], "english": {"share": 0.5, "cores": "heldout"}}
    with pytest.raises(ValueError, match="held-out English"):
        exp.export([Path(__file__).parent / "fixtures" / "present"], tmp_path / "x", config=cfg)


def test_plain_presenter_never_puts_a_forward_pointing_instruction_after_the_input(presenter, records):
    """#138 review: the directional guard also holds without structure variants (layouts.yaml
    'after' position)."""
    from czech_gen.present.compose import direction_res
    fwd, back = direction_res()
    seen = 0
    for rec in records:
        for e in range(6):
            ex = presenter.example(rec, epoch=e)
            if ex is None or ex["meta"].get("demonstration"):
                continue
            content = ex["messages"][0]["content"]
            pos = ex["meta"]["layout"]["position"]
            first, _, rest = content.partition("\n\n")
            if pos == "after":
                assert not fwd.search(rest.rsplit("\n\n", 1)[-1])
            elif fwd.search(first):
                seen += 1
    assert seen
