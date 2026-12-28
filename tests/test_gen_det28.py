"""Deterministic coverage additions of #28 (wave 2) and the exact #136 variants: layout
operations, clause and OCR-column splits, phrase gaps, paragraph intruders and insertion points,
selected abbreviations at export, whitespace-tolerant segment checks."""

from __future__ import annotations

import random

import pytest

from czech_gen.det import correction, segmentation
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.present.export import VARIANTS, redistribution_class, variants
from czech_gen.transforms import apply as apply_transform
from czech_gen.validate import check_record
from czech_tasks.checks import _segments_reproduce
from test_gen_det import CAT, accepted, det_pool, run_tasks, task  # noqa: F401 (fixture)
from czech_gen.det import agreement, morphology, ud
from test_gen_discourse import FILE, SENTS, TB, _udoc

TEXT = ("Obecní zastupitelstvo se usneslo, že česko-německá škola bude zrušena a že nově postavená budova "
        "bude sloužit obecnímu úřadu.\n\nDruhý odstavec obsahuje nějaká delší slova jako nejneobhospodařovávatelnějšími.")


def test_dehyphenated_keeps_lines_and_real_hyphens():
    x = apply_transform("reflow", TEXT, {"width": 22, "seed": 1})
    assert "-\n" in x
    y = correction.dehyphenated(x)
    assert not correction._HYPHEN_BREAK.search(y) and "česko-německá" in y
    assert y.count("\n\n") == 1 and y.count("\n") > 4                  # the layout lines stay
    assert y.replace("\n", " ").split() == TEXT.replace("\n", " ").split()
    # a dash after a space at a line end is not a hyphenation
    assert correction.dehyphenated("WASHINGTON -\nÚtočník") == "WASHINGTON -\nÚtočník"
    # no hyphenation: the column has no hyphens at line ends
    z = apply_transform("reflow", TEXT, {"width": 22, "seed": 1, "hyphenate": False})
    assert not correction._HYPHEN_BREAK.search(z) and z.replace("\n", " ").split() == TEXT.split()


def _check(pool, run, recs, tid, n_min=1):
    acc = accepted(recs, tid)
    assert len(acc) >= n_min, tid
    pres = Presenter(CAT)
    for r in acc:
        assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == [], r["parameters"]
        assert pres.example(r, seed=0, epoch=0) is not None, r["parameters"]
    return acc


@pytest.mark.parametrize("op,keep", [("dehyphenate", True), ("join_lines", True), ("join_lines", False),
                                     ("all", True)])
def test_layout_operations(det_pool, tmp_path, op, keep):
    tid = "corr.whitespace_hyphenation"
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, task(tid, 6, unchanged_share=0.0, length_words=[20, 300],
                                                                parameters={"operations": op, "keep_paragraphs": keep}))
    assert gen[tid].get("rejected", 0) == 0, gen[tid]
    for r in _check(det_pool, run, recs, tid):
        inp, out = r["input"]["text"], r["target"]["text"]
        if op == "dehyphenate":
            assert out.count("\n") >= 1 and not correction._HYPHEN_BREAK.search(out)
        else:
            assert "\n" not in out.replace("\n\n", "")
            assert ("\n\n" in out) == (keep and "\n\n" in inp)


def test_split_ocr_lines(det_pool, tmp_path):
    tid = "seg.split"
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, task(tid, 6, length_words=[20, 200], parameters={
        "unit": "paragraph", "input_layout": "ocr_lines"}))
    assert gen[tid].get("rejected", 0) == 0, gen[tid]
    for r in _check(det_pool, run, recs, tid):
        assert "\n" in r["input"]["text"] and all("\n" not in s for s in r["target"]["segments"])


def test_segments_reproduce_up_to_whitespace():
    errs: list[str] = []
    _segments_reproduce(["Jedna věta.", "Druhá věta tady."], "Jedna\nvěta. Druhá\nvěta tady.", errs)
    assert errs == []
    _segments_reproduce(["Jedna věta.", "Druhá věta jinde."], "Jedna\nvěta. Druhá\nvěta tady.", errs)
    assert errs


# features of the predicates (the discourse fixture has none): finiteness decides clauses
FEATS = {"byla": "VerbForm=Part|Voice=Act", "nepršelo": "Polarity=Neg|VerbForm=Part|Voice=Act",
         "pršelo": "VerbForm=Part|Voice=Act", "zhnila": "VerbForm=Part|Voice=Act", "bude": "VerbForm=Fin",
         "pršet": "VerbForm=Inf", "zůstaneme": "VerbForm=Fin", "otevřelo": "VerbForm=Part|Voice=Act"}


@pytest.fixture
def tbf(tmp_path, monkeypatch):
    d = tmp_path / "ud" / TB
    d.mkdir(parents=True)
    out = ["# newdoc id = d01", "# newpar"]
    for sid, (text, toks) in SENTS.items():
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{FEATS.get(f, '_')}\t{h}\t{rel}\t_\t{misc}"
                for i, (f, lem, u, h, rel, misc) in enumerate(toks, 1)]
        out.append("")
    (d / FILE).write_text("\n".join(out) + "\n", encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")

    def clear():
        ud._MEMO.clear()
        ud.read_conllu.cache_clear()
        morphology._FORM_FEATS.clear()
        agreement._LEX.clear()
    clear()
    yield
    clear()


def test_clause_segments(tbf):
    doc = _udoc(1, ["caus", "cond", "s1"])
    sents = [(0, len(SENTS["caus"][0]))]
    segs = segmentation.clause_segments(doc, sents[0])
    assert [doc["text"][a:b] for a, b in segs] == ["Sklizeň byla letos slabá,", "protože celé jaro nepršelo."]
    k = doc["text"].index(SENTS["s1"][0])
    assert segmentation.clause_segments(doc, (k, k + len(SENTS["s1"][0]))) is None      # one clause


def test_split_clause_and_infill_phrase_records(tbf, tmp_path):
    docs = [_udoc(300 + k, ["caus", "csq", "cond"]) for k in range(6)]
    pool = SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tasks = {**task("seg.split", 4, length_words=[8, 60], parameters={"unit": "clause", "input_layout": "single_line"}),
             **task("gen.infill", 4, length_words=[20, 60], parameters={"gap_unit": "phrase", "n_gaps": 1,
                                                                         "output_scope": "gap_only"})}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    for tid in tasks:
        assert gen[tid].get("rejected", 0) == 0, gen[tid]
    for r in _check(pool, run, recs, "seg.split"):
        assert len(r["target"]["segments"]) >= 2
    for r in _check(pool, run, recs, "gen.infill"):
        assert r["target"]["text"] in ("celé jaro",) or len(r["target"]["text"].split()) >= 2


@pytest.mark.parametrize("tid", ["seg.intruder", "seg.insertion_point"])
def test_paragraph_units(det_pool, tmp_path, tid):
    spec = {"length_words": [40, 500 if tid == "seg.intruder" else 300],
            "n_paragraphs": [2, 3], "parameters": {"unit": "paragraph", "may_be_none": False}}
    if tid == "seg.intruder":
        spec["parameters"]["difficulty"] = "easy"
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, task(tid, 6, **spec))
    assert gen[tid].get("rejected", 0) == 0, gen[tid]
    for r in _check(det_pool, run, recs, tid):
        if tid == "seg.intruder":
            assert len(r["target"]["selected"]) == 1 and all("\n" not in v for v in r["input"]["items"].values())
        else:
            assert "\n\n[2]\n\n" in r["input"]["text"]


def _abbrev_record():
    text = "Stalo se to r. 1920, tzv. reforma začala např. v Brně a skončila r. 1925."
    edits = []
    for orig, rep in (("r.", "roku"), ("tzv.", "takzvaná"), ("např.", "například"), ("r.", "roku")):
        k = text.index(orig, edits[-1]["end"] if edits else 0)
        edits.append({"original": orig, "replacement": rep, "start": k, "end": k + len(orig)})
    tgt = text
    for e in reversed(edits):
        tgt = tgt[:e["start"]] + e["replacement"] + tgt[e["end"]:]
    return {"record_id": "corr.abbreviation_expand/x", "task_id": "corr.abbreviation_expand",
            "parameters": {"scope": "all", "inflect": True}, "input": {"text": text},
            "target": {"text": tgt, "edits": edits}, "generation": {}}


def test_selected_abbreviations_variant():
    rec = _abbrev_record()
    for seed in range(10):
        out = VARIANTS["corr.abbreviation_expand"]["selected"](rec, random.Random(seed))
        chosen = out["input"]["abbreviations"].split(", ")
        assert out["parameters"]["scope"] == "selected" and 0 < len(chosen) < 3
        assert all(e["original"] in chosen for e in out["target"]["edits"])
        assert sum(e["original"] in chosen for e in rec["target"]["edits"]) == len(out["target"]["edits"])
        for e in rec["target"]["edits"]:          # the others stay abbreviated
            if e["original"] not in chosen:
                assert e["original"] in out["target"]["text"]
    one = dict(rec, target={"text": rec["target"]["text"], "edits": rec["target"]["edits"][:1]})
    assert VARIANTS["corr.abbreviation_expand"]["selected"](one, random.Random(0)) is None
    got = variants([rec], {"variants": {"corr.abbreviation_expand": {"selected": 1.0}}}, 0)
    assert got[0]["record_id"].endswith("~selected")


def test_redistribution_class():
    assert redistribution_class([{"redistribution": "allowed"}, {"redistribution": "noncommercial"}]) == "noncommercial"
    assert redistribution_class([{"redistribution": "allowed"}]) == "allowed"
    assert redistribution_class([{}]) == "unknown"
