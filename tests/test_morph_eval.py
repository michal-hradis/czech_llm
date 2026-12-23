"""Morphology evaluation (#52): the corrected feature scoring and the tool against UD gold."""

from __future__ import annotations

from czech_gen.det.morph_eval import feature_scores, group, tool_agreement
from czech_gen.det.morphology import UdAnnotation
from czech_gen.run import Run
from czech_gen.store import read_instances
from test_gen_det import CAT, config, det_pool  # noqa: F401  (fixture)
from test_morph_tool import FakeUdpipe


def test_feature_scores_count_spurious_and_missing_features():
    gold = {"Case": "Nom", "Number": "Sing", "Gender": "Fem", "PronType": "Prs"}
    s = feature_scores({"Case": "Nom", "Number": "Plur", "Degree": "Pos", "Polarity": None}, gold)
    # Case right; Number wrong (fp + fn); Degree spurious (fp); Gender missing (fn); PronType and
    # null values are outside the inventory
    assert s == {"tp": 1, "fp": 2, "fn": 2, "exact": False}
    assert feature_scores({"Case": "Nom", "Number": "Sing", "Gender": "Fem"}, gold)["exact"]


def _ud_instances(pool, tmp_path):
    tasks = {"morph.lemmatize": {"n": 2, "sampler": "ud_sentences", "generator": "ud_annotation",
                                 "length_words": [5, 60], "parameters": {"mode": "all_words", "lemma_convention": "ud"}},
             "morph.feature_identify": {"n": 2, "sampler": "ud_sentences", "generator": "ud_annotation",
                                        "length_words": [4, 40], "sentences": [1, 1], "parameters": {"features": ["all"]}}}
    run = Run(config(tasks), pool, CAT)
    with run.open(tmp_path / "r", "s") as st:
        run.sample(st)
    return list(read_instances(tmp_path / "r"))


def test_tool_agreement_against_the_treebank(det_pool, tmp_path):   # noqa: F811
    insts = _ud_instances(det_pool, tmp_path)
    assert insts
    rep = tool_agreement(insts, det_pool, FakeUdpipe(None))
    assert set(rep) == {"morph.lemmatize", "morph.feature_identify"}
    for by_group in rep.values():
        for grp, row in by_group.items():
            assert grp.startswith("other_treebanks")         # the fixture treebank is not PDT
            assert row["token_coverage"] == 1.0              # the stand-in tokenizes like the treebank
            assert 0 <= row["upos_accuracy"] <= 1 and row["token_features_micro"]["precision"] is not None
    sel = next(iter(rep["morph.feature_identify"].values()))["selected_words"]
    assert sel["all_words"] == sel["words"] and sel["not_matched"] == 0
    # gold against itself is perfect
    gold = UdAnnotation(det_pool).target(insts[0])
    assert all(feature_scores(t.get("feats"), t.get("feats"))["exact"] for t in gold["tokens"])
    assert group({"meta": {"ud": {"treebank": "UD_Czech-PDT", "file": "cs_pdtc-ud-train-ca.conllu"}}}).startswith("pdt_train")
    assert group({"meta": {"ud": {"treebank": "UD_Czech-PDT", "file": "cs_pdtc-ud-test.conllu"}}}) == "pdt_dev_test"
