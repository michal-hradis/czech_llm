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
            if ex["meta"]["rendering"] not in st.en["tasks"][r["task_id"]]["renderings"] or \
                    r["parameters"].get("label_names", "codes") != "codes":       # cls.text_traits: ids only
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


# ----------------------------------------------------------------------------- #138 wave 2

def test_english_stated_placeholders_are_filled(presenter, records):
    """rw.shorten states its limit, sum.keywords_generate its count, ret.query_generate the
    number of queries in English words."""
    st = Structurer(presenter, {"english": {"share": 1.0}}, 0)
    found = Counter()
    for r in records:
        if r["task_id"] not in ("rw.shorten", "sum.keywords_generate", "ret.query_generate"):
            continue
        for e in range(4):
            ex = st.example(r, e)
            if ex is None or ex["meta"]["structure"]["language"] != "en":
                continue
            prompt = ex["messages"][0]["content"]
            assert "{" not in prompt.replace(r["input"]["text"], "").replace('{"text"', "")
            p = r["parameters"]
            if r["task_id"] == "rw.shorten":
                assert str(p["max_words"]) in prompt
            elif r["task_id"] == "sum.keywords_generate":
                assert str(p["n"]) in prompt
            else:
                from czech_gen.present.structure import EN_NUMBERS
                assert EN_NUMBERS[p["n_queries"]] in prompt
            found[r["task_id"]] += 1
    assert len(found) == 3


def summary_record(records):
    return next(r for r in records if r["task_id"] == "sum.abstractive" and r["target"]["text"].count(". ") >= 1)


def test_followup_bullets_are_the_same_sentences(presenter, records):
    rec = summary_record(records)
    st = Structurer(presenter, {"followup": {"bullets": 1.0}}, 0)
    ex = next(x for e in range(12) if (x := st._bullets(rec, e)) is not None)
    assert roles(ex) == ["user", "assistant", "user", "assistant"]
    first, last = ex["messages"][1]["content"], ex["messages"][3]["content"]
    lines = last.split("\n")
    assert len(lines) >= 2 and all(x.startswith("- ") for x in lines)
    assert " ".join(x[2:] for x in lines) == " ".join(first.split())
    assert ex["meta"]["structure"]["followup"] == "bullets"
    assert any(Structurer(presenter, {"followup": {"bullets": 1.0}}, 0).extra([rec], e) for e in range(12))


def shorter_child(rec, text, max_words=30):
    child = copy.deepcopy(rec)
    child.update(task_id="rw.shorten", record_id=rec["record_id"] + "-shorter",
                 parameters={"max_words": max_words, "keep": ["main_message"], "no_new_information": True},
                 input={"text": rec["target"]["text"]}, target={"text": text},
                 derived=[{"field": "text", "kind": "generated", "record_id": rec["record_id"], "from": ["text@context"]}])
    child["sources"] = [{**s, "role": "context", "field": "text@context"} for s in rec["sources"]]
    child["generation"] = {**rec["generation"], "generator": "shorter_followup_teacher"}
    return child


def test_followup_shorter_answers_with_the_shortened_summary(presenter, records):
    rec = summary_record(records)
    short = " ".join(rec["target"]["text"].split()[:20]).rstrip(",") + "."
    child = shorter_child(rec, short)
    assert Structurer.shorter_children([rec, child]) == {rec["record_id"]: child}
    st = Structurer(presenter, {"followup": {"shorter": 1.0}}, 0)
    exs = [x for e in range(8) for x in st.extra([rec, child], e)]
    assert exs
    for ex in exs:
        assert ex["meta"]["structure"]["followup"] == "shorter"
        assert " ".join(ex["messages"][1]["content"].split()) == " ".join(rec["target"]["text"].split()) or \
            ex["meta"]["structure"]["answers"][0]["rendering"] == "json_wrapper"
        assert short in ex["messages"][3]["content"]
        phrase = ex["messages"][2]["content"]
        assert "30" in phrase or "{" not in phrase
        assert {s["doc_id"] for s in ex["meta"]["sources"]} == {s["doc_id"] for s in rec["sources"]}


def test_heldout_structure_parts_are_evaluation_only(tmp_path, presenter, records):
    """#138 wave 2: held-out positions, system messages, combined pairs and wording, follow-up
    wording: never in training (the export and epoch_examples refuse them), and a training
    config may not draw a held-out position."""
    with pytest.raises(ValueError, match="held-out positions"):
        Structurer(presenter, {"position": {"split_reversed": 1.0}}, 0)
    with pytest.raises(ValueError, match="unknown parts"):
        Structurer(presenter, {"heldout": ["everything"]}, 0)
    for part in ("system", "followup", "combined_pairs"):
        cfg = {**exp.load_config(), "structure": {**FULL, "heldout": [part]}}
        with pytest.raises(ValueError, match="never in a training export"):
            exp.export([FIX], tmp_path / part, config=cfg)
        with pytest.raises(ValueError, match="evaluation only"):
            list(exp.epoch_examples(presenter, records[:3], structure=cfg["structure"]))


def test_heldout_wording_and_positions(presenter, records):
    held = Structurer(presenter, {"position": {"split_reversed": 1.0}, "system": {"generic": 0.5, "task": 0.5},
                                  "heldout": ["position", "system"]}, 0)
    train = Structurer(presenter, {"system": {"generic": 0.5, "task": 0.5}}, 0)
    spec = held.spec
    train_sys = set(spec["system"]["generic"]) | {t.split("{")[0] for t in spec["system"]["task"]}
    rev = 0
    for r in records:
        ex = held.example(r, 0)
        if ex is None or ex["meta"].get("demonstration"):
            continue
        s = ex["meta"]["structure"]
        assert s["heldout"] == ["position", "system"]
        sysmsg = ex["messages"][0]["content"]
        assert ex["messages"][0]["role"] == "system" and not any(sysmsg.startswith(t) for t in train_sys if t)
        if s["position"] == "split_reversed":
            rev += 1
            user = ex["messages"][1]["content"]
            assert ex["meta"]["core"]["id"] and user.rstrip().endswith(user.rsplit("\n\n", 1)[-1])
        tr = train.example(r, 0)
        assert tr is None or "heldout" not in tr["meta"]["structure"]
    assert rev >= 20


def test_heldout_pairs_only_in_the_evaluation_of_held_out_combinations(presenter, records, cat):
    st = Structurer(presenter, {"combined": {"share": 1.0, "tasks": ["ext.ner", "cls.topic", "sum.abstractive"]}}, 0)
    assert ("cls.topic", "ext.ner") in st.heldout_pairs
    a, b = same_text_pair(records, "ext.ner", "cls.topic")
    assert st.combined([a, b], 0) == []                       # reserved: never in training
    held = Structurer(presenter, {"combined": {"share": 1.0, "tasks": ["ext.ner", "cls.topic"]},
                                  "heldout": ["combined_pairs", "combined_wording"]}, 0)
    exs = [x for e in range(6) for x in held.combined([a, b], e)]
    assert exs and all(sorted(p["task_id"] for p in x["meta"]["structure"]["parts"]) == ["cls.topic", "ext.ner"]
                       for x in exs)
    heads = {v["heading"].format(n=1) for v in held.spec["heldout"]["combined"]["variants"]}
    assert all(x["messages"][1]["content"].split("\n", 1)[0] in heads for x in exs)
    c, d = same_text_pair(records, "ext.ner", "sum.abstractive")
    assert held.combined([c, d], 0) == []                     # an unreserved pair is not a held-out pair


def test_structure_eval_script_on_the_fixture(tmp_path, records):
    """scripts/make_structure_eval.py: validation-split records only, every condition next to
    its control, requests without the answer; score pairs conditions with their controls."""
    import importlib.util
    import subprocess
    import sys
    run = tmp_path / "run"
    run.mkdir()
    (run / "records.jsonl").write_text((FIX / "records.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = {**exp.load_config("configs/presentation/export_v5_example.yaml")}
    for k in ("drop_records", "balance"):
        cfg.pop(k, None)
    exp.export([run], tmp_path / "exp", cfg, allow_smoke=True)
    subprocess.run([sys.executable, "-m", "czech_train.cli", "split", str(tmp_path / "exp" / "train.jsonl"),
                    "--out", str(tmp_path / "split"), "--fraction", "0.3", "--seed", "0"], check=True,
                   capture_output=True)
    spec = importlib.util.spec_from_file_location("mse", Path(__file__).parents[1] / "scripts" / "make_structure_eval.py")
    mse = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mse)
    out = tmp_path / "eval"
    mse.main(["build", "--runs", str(run), "--split", str(tmp_path / "split"), "--allow-smoke", "--out", str(out)])
    man = json.loads((out / "manifest.json").read_text())
    rows = [json.loads(x) for x in (out / "structure_eval.jsonl").read_text().splitlines()]
    reqs = [json.loads(x) for x in (out / "requests.jsonl").read_text().splitlines()]
    assert len(rows) == len(reqs) == man["examples"] > 0
    split = mse.read_split(tmp_path / "split")
    for r in rows:
        assert not any(s["doc_id"] in split["train_docs"] for s in r["meta"]["sources"])
    conds = Counter(r["meta"]["structure_eval"]["condition"] for r in rows)
    for c in ("seen", "english_heldout", "position_heldout", "system_heldout"):
        assert conds[c] > 0, conds
    assert all(q["messages"][-1]["role"] != "assistant" for q in reqs)
    # perfect predictions: every condition scores 1, every delta 0
    pred = tmp_path / "pred.jsonl"
    with open(pred, "w", encoding="utf-8") as f:
        for r, q in zip(rows, reqs):
            f.write(json.dumps({"id": q["id"], "output": r["messages"][-1]["content"]}, ensure_ascii=False) + "\n")
    res = mse.score(type("A", (), {"out": str(out), "predictions": str(pred)})())
    assert all(v["exact"] == 1.0 for v in res.values())
    assert res["position_heldout"]["paired_n"] > 0 and res["position_heldout"]["delta_exact"] == 0


# ----------------------------------------------------------------------------- #185 English text traits

def _traits_variants(records):
    """The fixture's cls.text_traits records that show class ids, with every combination of
    definitions and context (definitions and a context added to copies)."""
    from czech_gen.teacher_ext.traits import class_ids, inventory
    out = []
    for r in records:
        if r["task_id"] != "cls.text_traits":
            continue
        for defs in ("names_only", "with_definitions"):
            for ctx in ("none", "given"):
                x = copy.deepcopy(r)
                x["record_id"] = f"{r['record_id']}/{defs}/{ctx}"
                x["parameters"].update(definitions=defs, context=ctx)
                inv = inventory()[r["parameters"]["dimension"]]["classes"]
                names = x["input"]["label_set"].split(", ")
                x["input"]["classes"] = None if defs == "names_only" else "\n".join(
                    f"{n} – {inv[c]['definition']}"
                    for n, c in zip(names, class_ids(r["parameters"]["dimension"], names, r["parameters"]["label_names"])))
                x["input"]["context"] = "Předchozí věta dokumentu." if ctx == "given" else None
                out.append(x)
    return out


def test_english_text_traits_only_with_codes(presenter, records):
    """English instructions for cls.text_traits: only records that show the class ids; the question,
    the class definitions and every clause are English, the text and the context stay Czech, the
    answer does not change."""
    from czech_gen.teacher_ext.traits import english_inventory
    st = Structurer(presenter, {"english": {"share": 1.0}}, 0)
    seen = Counter()
    for r in _traits_variants(records):
        assert ", ".join(r["target"]["label_set"]) == r["input"]["label_set"]
        for e in range(6):
            ex = st.example(r, e)
            if ex is None:
                continue
            assert ex["messages"][-1] == presenter.example(r, seed=0, epoch=e)["messages"][-1]
            lang = ex["meta"]["structure"]["language"]
            if r["parameters"]["label_names"] != "codes":
                assert lang == "cs"
                continue
            if ex["meta"]["rendering"] not in ("label_only", "label_list"):
                continue
            assert lang == "en"
            p = r["parameters"]
            prompt = "\n".join(m["content"] for m in ex["messages"][:-1])
            en = english_inventory()[p["dimension"]]
            assert en["question"] in prompt and r["input"]["question"] not in prompt
            assert r["input"]["text"] in prompt
            if p["context"] == "given":
                assert "Předchozí věta dokumentu." in prompt
            if p["definitions"] == "with_definitions":
                assert all(f"{c} – {en['classes'][c]}" in prompt for c in r["target"]["label_set"])
            else:
                assert r["input"]["label_set"] in prompt
            rest = prompt.replace(r["input"]["text"], "").replace("Předchozí věta dokumentu.", "")
            assert "{" not in rest and not CZECH_LETTERS_RE.search(rest)
            seen[(p["definitions"], p["context"])] += 1
    assert len(seen) == 4
