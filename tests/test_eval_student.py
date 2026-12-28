"""Real student responses (#36, czech_gen/evaluation/student.py): exact errors against the one
correct answer, the teacher assessment of free-text responses (mock teacher) and its eval.refine
projection, end to end on the synthetic corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from czech_gen import perturb
from czech_gen.evaluation import responses, student
from czech_gen.evaluation.student import assessment, student_errors
from czech_gen.interfaces import Reject
from czech_gen.present import Presenter
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.validate import check_record

from test_teacher_gen import CAT, Mock, config, pool  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import student_candidates  # noqa: E402

U, X, V, IDENT, F = perturb.UNFIXED, perturb.CHANGED, perturb.VALUE, perturb.IDENT, perturb.FORMAT


def _errs(correct, resp, **kw):
    opts = {"kind": "generic", "rendering": "plain", "ttype": "text", "source": None, "bare": False, "max_errors": 5,
            "task_id": None}
    errs, why = student_errors(correct, resp, **{**opts, **kw})
    if errs is not None:
        assert perturb.undo(resp, errs) == correct
        for e in errs:
            assert e["uryvek"] is None or resp.count(e["uryvek"]) >= 1
    return errs, why


# ----------------------------------------------------------------------------- exact errors

def test_correction_errors_are_typed_against_the_input():
    source = "Byl to dum na namesti a kocka spala."
    correct = "Byl to dům na náměstí a kočka spala."
    resp = "Byl to dum na náměstí a kočka spálá."       # dům left, a correct word changed
    errs, _ = _errs(correct, resp, kind="edit", rendering="corrected_text", ttype="text_edit", source=source)
    assert [(e["typ"], e["uryvek"], e["spravne"]) for e in errs] == [(U, "dum", "dům"), (X, "spálá", "spala")]
    resp = "Byl to dúm na náměstí a kočka spala."       # a wrong correction
    errs, _ = _errs(correct, resp, kind="edit", rendering="corrected_text", ttype="text_edit", source=source)
    assert [(e["typ"], e["uryvek"]) for e in errs] == [(V, "dúm")]
    assert _errs(correct, correct, kind="edit", rendering="corrected_text", source=source) == ([], "correct")


def test_one_label_is_one_error_and_lines_are_compared_whole():
    errs, _ = _errs('{"kategorie": "1850–1899"}', '{"kategorie": "1900–1944"}', rendering="json", ttype="labels")
    assert [(e["uryvek"], e["spravne"]) for e in errs] == [("1900–1944", "1850–1899")]
    correct = "odstraněno: starý dům\nvloženo: nové okno\nnahrazeno: kočka → pes"
    resp = "odstraněno: starý dům\nnahrazeno: kočka → myš"
    errs, _ = _errs(correct, resp, rendering="change_list", ttype="records")
    assert [(e["typ"], e["uryvek"], e["spravne"]) for e in errs] == \
        [(V, "nahrazeno: kočka → myš", "vloženo: nové okno\nnahrazeno: kočka → pes")] or \
        [(e["typ"], e["uryvek"], e["spravne"]) for e in errs] == \
        [(V, "nahrazeno: kočka → myš", "nahrazeno: kočka → pes"), (perturb.MISSING, None, "vloženo: nové okno")]
    correct = '[{"a": "x", "b": 1}, {"a": "y", "b": 2}]'
    resp = '[{"a": "x", "b": 1}, {"a": "z", "b": 2}, {"a": "w", "b": 3}]'
    errs, _ = _errs(correct, resp, rendering="json_records", ttype="records")
    assert errs and all(e["uryvek"] is None or e["uryvek"].lstrip(", ").startswith("{") for e in errs)
    errs, _ = _errs("B", "D", rendering="ids", ttype="item_selection")
    assert [e["typ"] for e in errs] == [IDENT]


def test_commentary_only_counts_when_the_answer_must_stand_alone():
    assert _errs("Praha", "Odpověď zní: Praha", rendering="plain", bare=False) == (None, "commentary the request allows")
    errs, _ = _errs("Praha", "Odpověď zní: Praha", rendering="plain", bare=True)
    assert [(e["typ"], e["spravne"]) for e in errs] == [(F, None)]


def test_unassessable_answers_are_refused():
    correct = " ".join(f"slovo{i}" for i in range(20))
    resp = " ".join(f"slovo{i}" if i % 3 else f"jiné{i}" for i in range(20))
    assert _errs(correct, resp, max_errors=3) == (None, "too many errors")
    assert _errs("a", "", max_errors=3) == (None, "empty response")


EQ = (None, "an equivalent rendering of the correct answer")


@pytest.mark.parametrize("correct,resp,kw", [
    ('{"vydavatel": "Klub", "datum": "1938"}', '{"datum": "1938", "vydavatel": "Klub"}', {"rendering": "json_object"}),
    ('{"vydavatel": "Klub", "datum": "1938"}', '{\n  "vydavatel": "Klub",\n  "datum": "1938"\n}',
     {"rendering": "json_object"}),
    ('[{"a": "x", "b": 1}]', '[{"b": 1, "a": "x"}]', {"rendering": "json", "ttype": "records"}),
    ('["1", "3"]', '["3", "1"]', {"rendering": "json_ids", "ttype": "item_selection"}),
    ("1, 3", "3, 1", {"rendering": "ids", "ttype": "item_selection"}),
    ('[["1", "C"], ["2", null]]', '[["2", null], ["1", "C"]]', {"rendering": "json_pairs", "ttype": "alignment",
                                                               "task_id": "seg.unit_align"}),
    ("1 = B\n2 = C", "2 = C\n1 = B", {"rendering": "pair_lines", "ttype": "alignment", "task_id": "seg.unit_align"}),
    ("| a | b |\n| --- | --- |\n| x | y |", "|a|b|\n|---|---|\n|x|y|", {"rendering": "markdown_table",
                                                                          "ttype": "records"}),
    ("k\u00a0inhibitorům a  dalším", "k inhibitorům a dalším", {"rendering": "corrected_text"}),
    ("Byl to dům.", "Byl to dům.\n", {"rendering": "corrected_text"}),
])
def test_equivalent_renderings_are_not_errors(correct, resp, kw):
    assert _errs(correct, resp, **kw) == EQ


def test_whitespace_counts_where_it_is_the_answer():
    errs, _ = _errs("postavené v obci", "postavenév obci", rendering="corrected_text", kind="edit", ttype="text_edit",
                    source="postavenév obci", task_id="corr.whitespace_hyphenation")
    assert errs and errs[0]["typ"] == U


def test_reorderings_mixed_with_real_differences_are_refused():
    # another key order and another value: a token diff would report the reordering as errors
    assert _errs('{"a": "1", "b": "2"}', '{"b": "2", "a": "3"}', rendering="json_object")[0] is None
    assert _errs("1, 3", "3, 1, 4", rendering="ids", ttype="item_selection") == \
        (None, "a valid reordering mixed with other differences")
    # the same order: the differences are real
    errs, _ = _errs('["1", "3"]', '["1", "4"]', rendering="json_ids", ttype="item_selection")
    assert [(e["uryvek"], e["spravne"]) for e in errs] == [("4", "3")]
    errs, _ = _errs('{"a": "1", "b": "2"}', '{"a": "1", "b": "5"}', rendering="json_object")
    assert [(e["uryvek"], e["spravne"]) for e in errs] == [("5", "2")]


def test_alternative_corrections_are_not_errors():
    source = "Mnoho lidi prislo na namesti a kocka spala."
    correct = "Mnoho lidí přišlo na náměstí a kočka spala."
    # spelling: correcting a word the gold keeps may be a valid alternative correction -> not used
    src = "Mnoho lidý přišlo na namňstí a kocka spala."
    gold = "Mnoho lidí přišlo na náměstí a kocka spala."
    alt = "Mnoho lidí přišlo na náměstí a kočka spala."
    kw = {"kind": "edit", "rendering": "corrected_text", "ttype": "text_edit", "source": src}
    assert _errs(gold, alt, task_id="corr.spelling_correct", **kw)[0] is None
    # ... but a missed correction is still an error
    errs, _ = _errs(gold, "Mnoho lidý přišlo na náměstí a kocka spala.", task_id="corr.spelling_correct", **kw)
    assert [(e["typ"], e["uryvek"]) for e in errs] == [(U, "lidý")]
    # free correction tasks are not assessed where an extra correction cannot be told from an error
    assert _errs("lidý → lidí", "lidý → lidí\nkocka → kočka", rendering="edit_list", kind="edit", ttype="text_edit",
                 source=src, task_id="corr.spelling_correct")[0] is None
    # diacritics restoration: every other change is wrong (the input is the original without accents)
    errs, _ = _errs(correct, "Mnoho lidí přišlo na náměstí a kočka spála.", kind="edit", rendering="corrected_text",
                    ttype="text_edit", source=source, task_id="corr.diacritics_restore")
    assert [(e["typ"], e["uryvek"]) for e in errs] == [(X, "spála")]


def test_tasks_with_alternatives_are_not_exact():
    alternatives = {"morph.agreement_transform", "ext.text_diff", "corr.grammar_correct", "seg.reorder"}
    assert not alternatives & set(student.EXACT)
    assert "morph.agreement_transform" in student.SEMANTIC


# ----------------------------------------------------------------------------- candidates: split, identity

def _row(sources, rid="r"):
    return {"messages": [], "meta": {"record_id": rid, "sources": sources}}


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_split_allowlist(tmp_path):
    d = tmp_path / "split"
    _write(d / "train.jsonl", [_row([{"doc_id": "a", "component": "base:ca"}]),
                               _row([{"doc_id": "b", "component": "cb"}, {"doc_id": "c", "component": "cc"}])])
    _write(d / "validation.jsonl", [_row([{"doc_id": "v", "component": "cv"}])])
    _write(d / "validation_new.jsonl", [_row([{"doc_id": "w", "component": "cw"},
                                              {"doc_id": "c2", "component": "cc"}])])
    (d / "split.json").write_text(json.dumps({"audit": {"disjoint": True}}))
    sp = student_candidates.read_split(d)
    assert sp == student_candidates.read_split(d / "train.jsonl")
    assert set(sp["provenance"]) == {"train", "validation", "validation_new", "split_json"}
    prob = lambda srcs, ex=None, recs=None: student_candidates.split_problem({"sources": srcs}, ex, sp, recs)  # noqa
    assert prob([{"doc_id": "a", "component": "ca"}]) is None                     # base: prefix stripped
    assert prob([{"doc_id": "a2", "component": "base:ca"}]) is None
    assert prob([{"doc_id": "x", "component": "cx"}]) == "a source outside the train partition"
    assert prob([{"doc_id": "a", "component": "ca"}, {"doc_id": "v", "component": "cv", "role": "auxiliary"}]) == \
        "a source in validation"                                                    # every source counts
    assert prob([{"doc_id": "b", "component": "cc"}]) == "a source in validation"   # a key shared with validation_new
    assert prob([{"doc_id": "a", "component": "ca"}], {"meta": {"demonstration": "d"}},
                {"d": {"sources": [{"doc_id": "w", "component": "cw"}]}}) == "a source in validation"
    (d / "split.json").write_text(json.dumps({"audit": {"disjoint": False}}))
    with pytest.raises(SystemExit):
        student_candidates.read_split(d)


def test_cached_candidates_must_match_the_run():
    args = argparse.Namespace(max_tokens=64)
    settings = student_candidates.decoding_settings("greedy", args)
    prompt = {"request": "q", "correct": "a", "train_split": {"train": {"sha256": "s"}}}
    row = {**prompt, "checkpoint": "ck", "decoding": {"mode": "greedy", **settings},
           "chat_template": student_candidates.CHAT_TEMPLATE}
    ok = lambda r, ck="ck", p=prompt, st=settings: student_candidates.reusable(r, p, "/m", ck, "greedy", st)  # noqa
    assert ok(row) is None
    assert ok(row, ck="other").startswith("checkpoint")
    assert ok(row, st={**settings, "max_tokens": 128}).startswith("decoding")
    assert ok({**row, "chat_template": "x"}) == "another chat template"
    assert ok(row, p={**prompt, "request": "q2"}) == "the prompt's request changed"
    assert ok(row, p={**prompt, "train_split": {"train": {"sha256": "t"}}}) == "another train split"


def test_production_needs_candidate_provenance():
    c = {"decoding": {"mode": "greedy"}}
    assert student.candidate_problem(c, "smoke") is None
    assert student.candidate_problem(c, "production") == "no train-split provenance"
    c["train_split"] = {"train": {"sha256": "s"}}
    assert student.candidate_problem(c, "production") == "no checkpoint or decoding provenance"
    assert student.candidate_problem({**c, "checkpoint": "ck"}, "production") is None


# ----------------------------------------------------------------------------- teacher assessment

RESP = "Obec má 500 obyvatel a leží u řeky Jizery. Kostel byl postaven v roce 1750."


def _a(verdict, errors, improved=None):
    return json.dumps({"verdict": verdict, "errors": errors, "improved": improved}, ensure_ascii=False)


def test_assessment_builds_the_correction_from_the_fixes():
    out = _a("flawed", [{"type": "contradiction", "quote": "500", "fix": "800", "feedback": "Text uvádí 800 obyvatel."}],
             improved="něco jiného")
    a, notes = assessment(out, RESP)
    assert a["improved"] == RESP.replace("500", "800") and notes          # the fixes win over the teacher's text
    assert student.records_of(a) == [{"typ": "rozpor se zdrojem", "uryvek": "500", "spravne": "800"}]
    # an omission: the insertion comes from the teacher's text, nothing else may change
    om = [{"type": "omission", "quote": None, "fix": "Má školu.", "feedback": "Chybí škola."}]
    a, _ = assessment(_a("flawed", om, RESP + " Má školu."), RESP)
    assert a["improved"] == RESP + " Má školu." and student.records_of(a)[0]["uryvek"] is None
    with pytest.raises(Reject):
        assessment(_a("flawed", om, RESP.replace("1750", "1760") + " Má školu."), RESP)
    a, _ = assessment(_a("correct", []), RESP)
    assert a == {"verdict": "correct", "errors": [], "improved": None}


@pytest.mark.parametrize("out", [
    _a("flawed", [{"type": "contradiction", "quote": "600", "fix": "800", "feedback": "x"}]),          # not verbatim
    _a("flawed", [{"type": "language", "quote": "a", "fix": "i", "feedback": "x"}]),                   # not unique
    _a("flawed", [{"type": "nonsense", "quote": "500", "fix": "800", "feedback": "x"}]),               # unknown type
    _a("flawed", [{"type": "contradiction", "quote": "500", "fix": "800", "feedback": ""}]),           # no feedback
    _a("correct", [{"type": "contradiction", "quote": "500", "fix": "800", "feedback": "x"}]),         # inconsistent
    _a("flawed", []),
    _a("flawed", [{"type": "unsupported", "quote": "postaven v roce 1750", "fix": "byl postaven v roce 1760", "feedback": "x"}]),  # seam
    _a("flawed", [{"type": "contradiction", "quote": "500 obyvatel", "fix": "800", "feedback": "x"},
                  {"type": "language", "quote": "obyvatel a", "fix": "obyvatel, a", "feedback": "y"}]),  # overlap
])
def test_assessment_rejects_what_the_teacher_can_fix(out):
    with pytest.raises(Reject):
        assessment(out, RESP)


# ----------------------------------------------------------------------------- end to end

UPSTREAM = {"corr.diacritics_restore": {"n": 8, "sampler": "strip_diacritics", "generator": "restore_diacritics",
                                        "length_words": [20, 120], "parameters": {"removal": "full"}}}


def _train_split(up: Path, out: Path) -> Path:
    """A split directory whose train partition holds every upstream source (a held-out file empty)."""
    rows = [_row(r["sources"], r["record_id"]) for r in read_records(up).values()]
    _write(out / "train.jsonl", rows)
    _write(out / "validation_new.jsonl", [])
    return out


def _candidates(up: Path, out: Path, answer, split: Path | None = None) -> Path:
    split = split or _train_split(up, out.parent / (out.name + "-split"))
    student_candidates.cmd_prompts(argparse.Namespace(runs=[str(up)], per_task=50, seed=36, max_request_words=900,
                                                      train_split=split, out=out))
    rows = []
    for k, p in enumerate(map(json.loads, open(out / "prompts.jsonl", encoding="utf-8"))):
        for m in ("D", "A"):
            rows.append({**p, "candidate_id": f"c{k}{m}", "model": m, "model_path": f"/models/{m}", "checkpoint": m,
                         "decoding": {"mode": "greedy", "temperature": 0.0, "max_tokens": 64}, "chat_template": "t",
                         "output": answer(p, m), "finish_reason": "stop", "prompt_tokens": 10, "new_tokens": 5})
    with open(out / "candidates.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out / "candidates.jsonl"


def _flawed(p, m):
    """D answers correctly; A leaves the first corrected word without diacritics."""
    if m == "D":
        return p["correct"]
    for w in p["correct"].split():
        plain = w.translate(str.maketrans("áéíóúůýčďěňřšťž", "aeiouuycdenrstz"))
        if plain != w and p["correct"].count(w) == 1:
            return p["correct"].replace(w, plain, 1)
    return p["correct"]


def test_exact_student_route_end_to_end(pool, tmp_path):  # noqa: F811
    responses._UPSTREAM.clear()
    student._CANDIDATES.clear()
    run = Run(config(UPSTREAM), pool, CAT)
    with run.open(tmp_path / "up", "s") as st:
        run.sample(st)
        run.generate(st)
    cands = _candidates(tmp_path / "up", tmp_path / "cands", _flawed)
    spec = {"sampler": "student_response", "assess": "exact", "from_runs": [str(tmp_path / "up")],
            "candidates": [str(cands)], "max_per_component": 5}
    tasks = {"eval.response_errors": {"n": 6, "generator": "response_errors", "prefer_flawed": True, **spec},
             "eval.refine": {"n": 6, "generator": "refined_response",
                             "parameters": {"feedback": {"choice": {"given": 1, "none": 1}}}, **spec}}
    run = Run(config(tasks), pool, CAT)
    with run.open(tmp_path / "eval", "s") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "eval").values())
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs), [r["validation"] for r in recs]
    p = Presenter()
    errs = [r for r in recs if r["task_id"] == "eval.response_errors"]
    assert any(r["parameters"]["n_errors"] for r in errs)                  # prefer_flawed picks A's answers
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert r["parameters"]["candidate"] == "student" and r["parameters"]["error_scheme"] == "exact"
        d = next(x for x in r["derived"] if x["field"] == "response")
        assert d["generator"] == "student" and d["student"]["model"] in ("A", "D") and d["student"]["decoding"]
        if r["parameters"]["n_errors"]:
            assert {e["typ"] for e in d["errors"]} <= {U, V}
        assert p.example(r, seed=0, epoch=0) is not None
    # a candidate whose request no longer matches the presentation is not used
    student._CANDIDATES.clear()
    rows = [json.loads(x) for x in open(cands, encoding="utf-8")]
    with open(cands, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps({**x, "request": x["request"] + " "}, ensure_ascii=False) + "\n")
    run = Run(config(tasks), pool, CAT)
    with run.open(tmp_path / "eval2", "s") as st:
        assert run.sample(st)["eval.response_errors"]["new"] == 0


def test_prompts_only_from_the_train_partition(pool, tmp_path):  # noqa: F811
    responses._UPSTREAM.clear()
    run = Run(config(UPSTREAM), pool, CAT)
    with run.open(tmp_path / "up", "s") as st:
        run.sample(st)
        run.generate(st)
    recs = list(read_records(tmp_path / "up").values())
    held = recs[0]["sources"][0]
    split = tmp_path / "split"
    _write(split / "train.jsonl", [_row(r["sources"], r["record_id"]) for r in recs[1:]])
    _write(split / "validation_new.jsonl", [_row([held])])
    student_candidates.cmd_prompts(argparse.Namespace(runs=[str(tmp_path / "up")], per_task=50, seed=36,
                                                      max_request_words=900, train_split=split, out=tmp_path / "c"))
    prompts = [json.loads(x) for x in open(tmp_path / "c" / "prompts.jsonl", encoding="utf-8")]
    assert prompts and recs[0]["record_id"] not in {p["record_id"] for p in prompts}
    assert all(p["doc_id"] != held["doc_id"] for p in prompts)
    assert all(p["train_split"]["train"]["sha256"] for p in prompts)


def assess_teacher(verdicts):
    def teacher(req, attempt):
        c = req["messages"][-1]["content"]
        assert c.startswith("Assess a response that a small Czech language model wrote")
        resp = c.split("RESPONSE TO ASSESS:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        ref = c.split("REFERENCE ANSWER", 1)[1].split("<<<\n", 1)[1].split("\n>>>", 1)[0]
        v = verdicts(resp, ref)
        if v == "correct":
            return _a("correct", [])
        if v == "unusable":
            return _a("unusable", [{"type": "scope", "quote": None, "fix": "", "feedback": "Odpověď neplní zadání."}])
        a, b = next((x, y) for x, y in zip(resp.split(), ref.split()) if x != y)
        return _a("flawed", [{"type": "language", "quote": a, "fix": b, "feedback": f"Správně je „{b}“."}])
    return teacher


def test_teacher_route_and_refine_projection(pool, tmp_path, monkeypatch):  # noqa: F811
    responses._UPSTREAM.clear()
    student._CANDIDATES.clear()
    monkeypatch.setattr(student, "SEMANTIC", student.SEMANTIC + ("corr.diacritics_restore",))
    run = Run(config(UPSTREAM), pool, CAT)
    with run.open(tmp_path / "up", "s") as st:
        run.sample(st)
        run.generate(st)
    cands = _candidates(tmp_path / "up", tmp_path / "cands", _flawed)
    tasks = {"eval.response_errors": {"n": 8, "sampler": "student_response", "generator": "student_assessment",
                                      "route": "student_teacher", "assess": "semantic",
                                      "from_runs": [str(tmp_path / "up")], "candidates": [str(cands)],
                                      "max_per_component": 5},
             "eval.refine": {"n": 8, "from_task": "eval.response_errors", "sampler": "refine_from_assessment",
                             "generator": "assessed_refinement", "route": "student_teacher", "max_per_component": 5,
                             "parameters": {"feedback": {"choice": {"given": 1, "none": 1}}}}}
    verdict = lambda resp, ref: "correct" if resp == ref else ("unusable" if len(resp) % 2 else "flawed")  # noqa
    run = Run(config(tasks), pool, CAT)
    mock = Mock(assess_teacher(verdict))
    with run.open(tmp_path / "eval", "s") as st:
        run.sample(st)
        run.teacher_run(st, tmp_path / "eval" / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    assess = [r for r in recs if r["task_id"] == "eval.response_errors"]
    refine = [r for r in recs if r["task_id"] == "eval.refine"]
    assert assess and refine
    assert all(r["validation"]["status"] == "accepted" for r in recs), [r["validation"] for r in recs]
    p = Presenter()
    for r in assess:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        a = r["target"]["assessment"]
        assert r["generation"]["route"] == "student_teacher" and r["parameters"]["error_scheme"] == "semantic"
        assert "n_errors" not in r["parameters"]
        assert a["verdict"] in ("correct", "flawed", "unusable")
        ex = p.example(r, seed=0, epoch=0)
        assert ex is not None and "nepodložené tvrzení" in ex["messages"][0]["content"]
    by_id = {r["record_id"]: r for r in assess}
    for r in refine:
        up = by_id[r["strata"]["from_record"]]
        a = up["target"]["assessment"]
        correct = next(x for x in r["derived"] if x["field"] == "response")["correct"]
        want = {"flawed": a["improved"], "correct": r["input"]["response"], "unusable": correct}[a["verdict"]]
        assert r["target"]["text"] == want and r["parameters"]["n_errors"] == len(a["errors"])
        if r["parameters"]["feedback"] == "given":
            assert r["input"]["feedback"] == student.feedback_lines(a)
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert p.example(r, seed=0, epoch=0) is not None
    assert {r["strata"]["verdict"] for r in refine} >= {"flawed", "unusable"}
    # a teacher's "correct" verdict is uncertain and not projected to eval.refine by default
    assert any(r["target"]["assessment"]["verdict"] == "correct" for r in assess)
    assert all(r["target"]["assessment"]["uncertain"] == (r["target"]["assessment"]["verdict"] == "correct")
               for r in assess)
    assert "correct" not in {r["strata"]["verdict"] for r in refine}
    # the route is smoke-only: a production record is refused
    gen = run.generators["eval.response_errors"]
    r = assess[0]
    assert any("smoke-only" in x for x in gen.validate({**r, "provenance": {**r["provenance"], "mode": "production"}},
                                                       r["target"]))
