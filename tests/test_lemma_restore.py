"""Inverse lemmatization (#59, UD gold route): morph.text_restore derived from morph.lemmatize
records, sharing their passage and annotation; longer contiguous forward passages."""

from __future__ import annotations

import copy
import re

from czech_gen.det import lemma_restore
from czech_gen.render import render_target
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.validate import check_record
from test_gen_det import CAT, UD_SENTS, accepted, config, det_pool, task, ud_doc  # noqa: F401  (fixture)

DOC = ud_doc()


def forward(**params) -> dict:
    """morph.lemmatize over a contiguous passage of 20-40 words: in the fixture document that is
    three or four sentences, across the paragraph break."""
    return task("morph.lemmatize", 1, length_words=[5, 60], length_bins={"20-40": 1},
                parameters={"mode": "all_words", "lemma_convention": "ud", **params})


def inverse(**params) -> dict:
    t = task("morph.text_restore", 1, from_task="morph.lemmatize", unchanged_share=0.0, parameters=params)
    return t


def run_two_pass(pool, path, tasks, seed=0):
    """sample, generate (forward records), sample again (derived inverse instances), generate."""
    run = Run(config(tasks, seed), pool, CAT)
    with run.open(path, "test") as st:
        for _ in range(2):
            run.sample(st)
            run.generate(st)
    return run, read_records(path)


def pair(recs):
    fw = accepted(recs, "morph.lemmatize")
    inv = accepted(recs, "morph.text_restore")
    assert len(fw) == 1 and len(inv) == 1, (len(fw), len(inv))
    return fw[0], inv[0]


def test_feature_labels():
    assert lemma_restore.feature_label({"Case": "Ins", "Number": "Plur", "Gender": "Fem"}, "ADJ") == \
        "7. pád, množné číslo, rod ženský"
    # nouns: gender and animacy are lexical; default values are not shown
    assert lemma_restore.feature_label({"Case": "Nom", "Number": "Sing", "Gender": "Masc", "Animacy": "Anim"},
                                       "NOUN") == "1. pád, jednotné číslo"
    assert lemma_restore.feature_label({"Degree": "Pos", "Polarity": "Pos", "Voice": "Act", "VerbForm": "Fin"},
                                       "VERB") == ""
    assert lemma_restore.feature_label({"Gender": "Masc,Neut", "Polarity": "Neg", "Degree": "Sup"}, "ADJ") == \
        "rod mužský nebo střední, 3. stupeň, zápor"
    assert lemma_restore.feature_label({"Gender": "Bogus"}, "ADJ") == ""
    # prepositions do not inflect: the case they govern is not shown
    assert lemma_restore.feature_label({"Case": "Ins", "AdpType": "Prep"}, "ADP") == ""


def test_annotation_aware_length_check_is_scoped_to_text_restore():
    from czech_tasks.checks import check_output
    src = "[malý | 1. pád, množné číslo, rod ženský, rod střední] [dítě | 1. pád, množné číslo] si hrát."
    out = "Malé děti si hrály."
    assert check_output("text_edit", "corrected_text", out, source=src, annotated_source=True) == []
    # without the flag (any other task) the plain length ratio applies
    assert check_output("text_edit", "corrected_text", out, source=src)


def test_edit_list_only_in_selected_mode():
    import json
    from czech_gen.present import Presenter
    from test_present import FIX
    p = Presenter(CAT)
    recs = [json.loads(x) for x in open(FIX / "records.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r["task_id"] == "morph.text_restore"]
    by_mode = {(r["parameters"]["mode"], r["parameters"]["features"]): p.offered(r) for r in recs}
    assert by_mode[("all_words", "none")] == by_mode[("all_words", "given")] == ["corrected_text"]
    assert "edit_list" in by_mode[("selected", "none")] and "edit_list" in by_mode[("selected", "given")]


def test_long_forward_passages_are_contiguous(det_pool, tmp_path):
    _, recs = run_two_pass(det_pool, tmp_path / "r", forward())
    (fw,) = accepted(recs, "morph.lemmatize")
    main = fw["sources"][0]
    text = fw["input"]["text"]
    assert text == DOC["text"][main["start"]:main["end"]]
    assert "\n\n" in text                                   # across the paragraph break, as in the source
    sents = [s[1] for s in UD_SENTS]
    in_order = [s for s in sents if s in text]
    assert len(in_order) >= 3 and text.startswith(in_order[0]) and text.endswith(in_order[-1])
    assert [sents.index(s) for s in in_order] == list(range(sents.index(in_order[0]),
                                                           sents.index(in_order[0]) + len(in_order)))


def test_full_inverse_is_the_forward_record_reversed(det_pool, tmp_path):
    run, recs = run_two_pass(det_pool, tmp_path / "r", {**forward(), **inverse(mode="all_words", features="none")})
    fw, inv = pair(recs)
    # the same passage, the same annotation: no second annotation
    assert inv["strata"]["from_record"] == fw["record_id"]
    assert [(s["doc_id"], s["start"], s["end"]) for s in inv["sources"]] == \
        [(s["doc_id"], s["start"], s["end"]) for s in fw["sources"] if s["role"] == "main"]
    assert inv["target"]["text"] == fw["input"]["text"]
    assert inv["input"]["text"] == render_target(fw, "lemmatized_text", CAT)
    up = inv["generation"]["upstream"]
    assert up["record_id"] == fw["record_id"] and up["route"] == "ud_gold" and up["quality"] == "gold"
    assert inv["parameters"]["lemma_convention"] == "ud"
    # every edit turns one written lemma back into its form
    forms = {(t["lemma"], t["form"]) for t in fw["target"]["tokens"]}
    assert all((e["original"], e["replacement"]) in forms for e in inv["target"]["edits"])
    assert check_record(inv, det_pool, CAT, run.generators["morph.text_restore"], run.expected_provenance()) == []
    assert render_target(inv, "corrected_text", CAT) == fw["input"]["text"]


def _outside(text: str, spans: list[tuple[int, int]]) -> str:
    out, cur = [], 0
    for a, b in spans:
        out.append(text[cur:a])
        out.append("\0")
        cur = b
    return "".join(out + [text[cur:]])


def test_partial_inverse_changes_only_the_bracketed_words(det_pool, tmp_path):
    _, recs = run_two_pass(det_pool, tmp_path / "r",
                           {**forward(), **inverse(mode="selected", n_selected=3, features="none")})
    fw, inv = pair(recs)
    edits = inv["target"]["edits"]
    assert len(edits) == 3 and len(re.findall(r"\[[^\]]+\]", inv["input"]["text"])) == 3
    assert all(re.fullmatch(r"\[[^\]|]+\]", e["original"]) for e in edits)
    # outside the bracketed words, the input is the original text
    tgt = inv["target"]["text"]
    out_spans, shift = [], 0
    for e in edits:
        a = e["start"] - shift
        out_spans.append((a, a + len(e["replacement"])))
        shift += len(e["original"]) - len(e["replacement"])
    assert _outside(inv["input"]["text"], [(e["start"], e["end"]) for e in edits]) == _outside(tgt, out_spans)
    # the bracketed lemma is the forward annotation's lemma of that word
    lemma_of = {t["form"]: t["lemma"] for t in fw["target"]["tokens"]}
    assert all(e["original"] == f"[{lemma_of[e['replacement']]}]" for e in edits)


def test_feature_conditioned_inverse_uses_the_treebank_features(det_pool, tmp_path):
    _, recs = run_two_pass(det_pool, tmp_path / "r",
                           {**forward(), **inverse(mode="all_words", features="given")})
    fw, inv = pair(recs)
    # the treebank tokens of the passage in order (a form may occur with other features elsewhere)
    seq = [x for _, text, toks in UD_SENTS if text in fw["input"]["text"] for x in toks]
    assert [x[0] for x in seq] == [t["form"] for t in fw["target"]["tokens"]]
    gold = {t["start"]: x for t, x in zip(fw["target"]["tokens"], seq)}
    shift = 0
    for e in inv["target"]["edits"]:
        _, lem, upos, feats = gold[e["start"] - shift]
        shift += len(e["original"]) - len(e["replacement"])
        fd = dict(kv.split("=") for kv in feats.split("|")) if feats != "_" else {}
        label = lemma_restore.feature_label(fd, upos)
        assert e["original"] == (f"[{lem} | {label}]" if label else lem)
    assert "[vyhláška | 4. pád, množné číslo]" in inv["input"]["text"] or \
        "[vyhláška | 1. pád, množné číslo]" in inv["input"]["text"]
    # the format check compares the restored text with the input without its annotations
    assert render_target(inv, "corrected_text", CAT) == fw["input"]["text"]


def test_inverse_records_are_reproducible_and_rechecked(det_pool, tmp_path):
    tasks = {**forward(), **inverse(mode={"choice": {"all_words": 1, "selected": 1}},
                                    features={"choice": {"none": 1, "given": 1}})}
    run, a = run_two_pass(det_pool, tmp_path / "a", tasks)
    _, b = run_two_pass(det_pool, tmp_path / "b", tasks)
    assert a.keys() == b.keys() and [r["target"] for r in a.values()] == [r["target"] for r in b.values()]
    _, inv = pair(a)
    bad = copy.deepcopy(inv)
    bad["target"]["edits"][0]["replacement"] = "jinak"
    bad["target"]["text"] = bad["target"]["text"].replace(inv["target"]["edits"][0]["replacement"], "jinak", 1)
    assert check_record(bad, det_pool, CAT, run.generators["morph.text_restore"], run.expected_provenance())


def test_unregistered_routes_give_no_instance(det_pool, tmp_path):
    _, recs = run_two_pass(det_pool, tmp_path / "r", forward())
    (fw,) = accepted(recs, "morph.lemmatize")
    assert lemma_restore.annotation(det_pool, fw)["provenance"]["route"] == "ud_gold"
    tool = copy.deepcopy(fw)
    tool["generation"]["generator"] = "udpipe_tool"           # a route not registered (yet, #52)
    assert lemma_restore.annotation(det_pool, tool) is None
    # a forward record is only used by the spec route it belongs to
    assert lemma_restore.annotation(det_pool, fw, "teacher_silver") is None


def _as_teacher_record(fw: dict) -> dict:
    """The UD forward record presented as a teacher-route record (same tokens and lemmas)."""
    t = copy.deepcopy(fw)
    t["generation"] = {"method": "teacher", "generator": "morph_teacher", "generator_version": "2",
                       "route": "teacher", "label_quality": "silver", "model": "test/teacher"}
    for tok in t["target"]["tokens"]:
        tok.pop("feats", None)
    return t


def test_teacher_silver_annotation_has_no_features(det_pool, tmp_path):
    _, recs = run_two_pass(det_pool, tmp_path / "r", forward())
    (fw,) = accepted(recs, "morph.lemmatize")
    t = _as_teacher_record(fw)
    assert lemma_restore.annotation(det_pool, t) is None      # not a default-route (gold) record
    ann = lemma_restore.annotation(det_pool, t, "teacher_silver")
    assert ann["has_features"] is False and all("feats" not in x for x in ann["tokens"])
    assert ann["provenance"] | {} == {**ann["provenance"], "route": "teacher_silver", "quality": "silver",
                                      "model": "test/teacher"}


def test_teacher_silver_records_are_silver_and_name_the_teacher(det_pool, tmp_path):
    spec = task("morph.text_restore", 1, from_task="morph.lemmatize", unchanged_share=0.0,
                route="teacher_silver", generator="restore_from_teacher_lemmas",
                parameters={"mode": "selected", "features": "none"})
    run = Run(config({**forward(), **spec}, 0), det_pool, CAT)
    with run.open(tmp_path / "r", "test") as st:
        run.sample(st)
        run.generate(st)
        assert not accepted(st.records(), "morph.text_restore")       # no teacher record yet
        (fw,) = accepted(st.records(), "morph.lemmatize")
        st.add_record(_as_teacher_record(fw), replace=True)
        run.sample(st)
        gen = run.generators["morph.text_restore"]           # the inverse task only (the forward
        gen.records = st.records()                           # record now stands for a teacher one)
        with st.bulk():
            run._generate_task(st, "morph.text_restore", gen, run.provenance(st))
        recs = st.records()
    (inv,) = accepted(recs, "morph.text_restore")
    g = inv["generation"]
    assert g["route"] == "teacher_silver" and g["label_quality"] == "silver"
    assert g["upstream"] == {**g["upstream"], "route": "teacher_silver", "quality": "silver",
                             "generator": "morph_teacher", "model": "test/teacher", "record_id": fw["record_id"]}
    assert "|" not in inv["input"]["text"]
    assert check_record(inv, det_pool, CAT, run.generators["morph.text_restore"], run.expected_provenance()) == []
    # the record's quality cannot be passed off: a teacher_silver record of a gold forward record fails
    bad = copy.deepcopy(inv)
    bad["generation"]["upstream"]["route"] = "ud_gold"
    assert any("teacher-silver" in p for p in run.generators["morph.text_restore"].validate(bad, bad["target"]))


def test_teacher_silver_route_refuses_features(det_pool):
    import pytest
    from czech_gen.sample import SpecError
    gen = lemma_restore.RestoreFromTeacherLemmas(det_pool)
    spec = {"route": "teacher_silver", "parameters": {"features": "given"}}
    with pytest.raises(SpecError):
        gen.check_spec(CAT.task("morph.text_restore"), spec)
    with pytest.raises(SpecError):                            # the gold generator is not this route
        lemma_restore.RestoreFromLemmas(det_pool).check_spec(CAT.task("morph.text_restore"), spec)
