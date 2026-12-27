"""Known factual errors injected into teacher outputs (#36): sum.faithfulness_check,
sem.version_diff, tr.error_detect (czech_gen/evaluation/injected.py)."""

from __future__ import annotations

import random
import re

import pytest

from czech_gen.det.common import apply_edits
from czech_gen.evaluation import injected as inj
from czech_gen.interfaces import Reject
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks.checks import check_output

from test_teacher_gen import CAT, Mock, _text_of, config, pool  # noqa: F401

SRC = ("Obecní rada v Kolíně schválila 3. května 2019 stavbu nové školy. Náklady odhadla na 25 milionů korun. "
       "Starosta byl zvolen jednomyslně. Škola bude mít 12 tříd.")
SUMMARY = ("Rada v Kolíně schválila 3. května 2019 stavbu školy za 25 milionů korun. Starosta byl zvolen "
           "jednomyslně. Škola bude mít 12 tříd.")


def test_candidates_and_wordings():
    rng = random.Random(0)
    nums = {SUMMARY[e["ps"]:e["pe"]]: e for e in inj.number_edits(SUMMARY, rng, SRC)}
    assert set(nums) == {"3. května", "května 2019", "25 milionů", "12 tříd"}
    assert nums["3. května"]["kind"] == "date" and nums["května 2019"]["kind"] == "date"
    assert 1 <= int(nums["3. května"]["new"]) <= 28                   # a day stays a day
    for e in nums.values():                                            # a changed number is in neither text
        assert not re.search(rf"(?<!\d){e['new']}(?!\d)", SRC + SUMMARY)
    negs = {SUMMARY[e["ps"]:e["pe"]]: e["new"] for e in inj.negation_edits(SUMMARY)}
    assert negs == {"byl zvolen": "nebyl", "bude mít": "nebude"}
    # never "je"/"má" (also pronouns), never in a sentence with a negative pronoun or "ani"
    assert inj.negation_edits("Vidím je tam. Má kniha je stará.") == []
    assert inj.negation_edits("Nikdo nebyl doma.") == []
    assert [e["new"] for e in inj.negation_edits("Není to pravda.")] == ["Je"]
    mods = inj.modality_edits("Starosta byl zvolen. Nebyl tam nikdo. Asi byl zvolen.", random.Random(1))
    assert [m["start"] for m in mods] == [9]                           # not with a negation or a certainty word
    assert inj.number_edits("Verze 2.5 vyšla v 10:30, kód A12.", rng, "") == []


def test_faithfulness_records():
    rng = random.Random(3)
    cands = (inj.number_edits(SUMMARY, rng, SRC) + inj.negation_edits(SUMMARY) +
             inj.omission_edits(SUMMARY, "omitted") + inj.addition_edits(SUMMARY, "Stavbu povede firma z Brna.", "added"))
    by = {(e["kind"], SUMMARY[e["ps"]:e["pe"]]): e for e in cands if e["kind"] != "added"}
    after_first = next(e for e in cands if e["kind"] == "added" and e["ps"] == SUMMARY.index("korun.") + 6)
    edits = [by[("negation", "byl zvolen")], after_first, by[("omitted", "Škola bude mít 12 tříd.")]]
    changed, recs = inj.faithfulness_records(SRC, SUMMARY, edits)
    assert changed == ("Rada v Kolíně schválila 3. května 2019 stavbu školy za 25 milionů korun. Stavbu povede firma "
                       "z Brna. Starosta nebyl zvolen jednomyslně.")
    assert recs == [{"typ": "přidáno", "uryvek": "Stavbu povede firma z Brna.", "v_textu": None},
                    {"typ": "zkresleno", "uryvek": "nebyl zvolen", "v_textu": "byl zvolen"},
                    {"typ": "vynecháno", "uryvek": None, "v_textu": "Škola bude mít 12 tříd."}]
    # a wording the source does not have verbatim is no error record
    with pytest.raises(Reject):
        inj.faithfulness_records("Starostu zvolili jednomyslně.", "Starosta byl zvolen.", inj.negation_edits("Starosta byl zvolen."))


def test_version_records_pair_by_unique_wording_and_sentence_index():
    a = "Starosta byl zvolen r. 1868. Obec měla 14 členů rady. Škola byla postavena."
    b = "Starosta byl zvolen roku 1868. Obec měla 14 členů rady. Škola byla postavena."
    rng = random.Random(0)
    cands = (inj.number_edits(b, rng, a) + inj.negation_edits(b) + inj.modality_edits(b, rng) +
             inj.omission_edits(b, "omitted_fact"))
    by = {(e["kind"], b[e["ps"]:e["pe"]]): e for e in cands}
    changed, recs = inj.version_records(a, b, [by[("number", "14 členů")], by[("omitted_fact", "Škola byla postavena.")]])
    new = by[("number", "14 členů")]["new"]
    assert recs == [{"A": "14 členů", "B": f"{new} členů"}, {"A": "Škola byla postavena.", "B": None}]
    assert "Škola" not in changed
    with pytest.raises(Reject):            # "roku 1868" is not in A
        inj.version_records(a, b, [by[("date", "roku 1868")]])


def test_changed_years_stay_possible_and_omissions_are_bounded():
    """#66: a multiplied year (1648 -> 2472 or 824) was trivially detectable; an omission in
    tr.error_detect could remove most of the text."""
    from czech_gen.perturb import LATEST_YEAR, change_number
    for value in ("1648", "1500", "2024", "1020", "2026"):
        for seed in range(40):
            new = change_number(value, random.Random(seed))
            assert new and 1000 <= int(new) <= max(int(value), LATEST_YEAR) and abs(int(new) - int(value)) <= 10
    assert change_number("1648", random.Random(0), avoid=" ".join(str(y) for y in range(1600, 1700))) == ""
    long = "Dlouhá " + " ".join(["slovo"] * 40) + "."
    text = f"Krátká věta je tady. {long} Další krátká věta."
    omitted = [text[e["ps"]:e["pe"]] for e in inj.translation_edits(text, "x", random.Random(0), {"omission"})]
    assert omitted == ["Krátká věta je tady.", "Další krátká věta."]


def test_translation_corrections_restore_the_reference():
    tr = "The council approved the school on 3 May 2019. Costs: 25 million crowns. The mayor was elected. 12 classes."
    for seed in range(8):
        rng = random.Random(seed)
        cands = inj.translation_edits(SRC, tr, rng, {"number", "negation", "omission"})
        edits = inj.choose(cands, 3, rng, lambda es: True)
        changed, out = inj.corrections(SRC, edits)
        assert apply_edits(changed, out) == SRC
        assert {e["type"] for e in out} <= {"number", "negation", "omission"}
        for e in out:
            assert changed[e["start"]:e["end"]] == e["original"]
    # a number the translation does not state is never changed
    assert all(SRC[e["start"]:e["end"]] != "12" for e in inj.translation_edits(SRC, "No numbers.", rng, {"number"}))


# ----------------------------------------------------------------------------- the run chain

SPECS = {
    "sum.abstractive": {"n": 6, "sampler": "generic_text", "generator": "summary", "length_words": [80, 400],
                        "parameters": {"length": "2-3_sentences"}},
    "hist.modernize": {"n": 6, "sampler": "generic_text", "generator": "modernize", "length_words": [30, 250]},
    "tr.translate": {"n": 6, "sampler": "generic_text", "generator": "translate", "length_words": [20, 200],
                     "parameters": {"direction": "cs-en"}},
    "sum.faithfulness_check": {"n": 6, "from_task": "sum.abstractive", "sampler": "summary_with_errors",
                               "generator": "faithfulness_errors",
                               "parameters": {"n_errors": {"choice": {0: 1, 1: 2, 2: 1}},
                                              "check_omissions": {"choice": {False: 1, True: 1}}}},
    "sem.version_diff": {"n": 6, "from_task": "hist.modernize", "sampler": "version_with_edits",
                         "generator": "version_differences",
                         "parameters": {"n_differences": {"choice": {0: 1, 1: 2, 2: 1}}}},
    "tr.error_detect": {"n": 6, "from_task": "tr.translate", "sampler": "translation_with_errors",
                        "generator": "translation_corrections",
                        "parameters": {"n_errors": {"choice": {0: 1, 1: 2, 2: 1}}}},
}


def _teacher(req, attempt):
    """Summary: the first two sentences; modernization: "byl" -> "byl" kept, one word changed
    (the passage otherwise kept); translation: the text itself."""
    c = req["messages"][-1]["content"]
    text = _text_of(req)
    if "Translate the Czech text" in c:
        return text
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    if "ummar" in c:
        return " ".join(sents[:2])
    return text.replace(" a ", " i ", 1) if " a " in text else text + " Konec."


def test_injected_chain(pool, tmp_path):  # noqa: F811
    run = Run(config(SPECS), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(_teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    derived = [t for t in ("sum.faithfulness_check", "sem.version_diff", "tr.error_detect") if t in by]
    assert derived == ["sum.faithfulness_check", "sem.version_diff", "tr.error_detect"], {t: len(v) for t, v in by.items()}
    assert sum(len(r["target"].get("records") or r["target"].get("edits") or []) for t in derived for r in by[t]) > 0
    p = Presenter(CAT)
    for tid in derived:
        for r in by[tid]:
            assert r["validation"]["status"] == "accepted", (tid, r["validation"])
            assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == [], tid
            assert r["generation"]["upstream"]["task_id"] in ("sum.abstractive", "hist.modernize", "tr.translate")
            ex = p.example(r, seed=0, epoch=0)
            assert ex is not None, tid
            if tid != "tr.error_detect" and ex["meta"]["rendering"] == "json":
                srcs = {k: v for k, v in r["input"].items()}
                assert check_output("records", "json", ex["messages"][-1]["content"], fields=r["target"]["fields"],
                                    sources=srcs) == []
    for r in by.get("tr.error_detect", []):
        assert apply_edits(r["input"]["text"], r["target"]["edits"]) == r["target"]["text"]
        assert len(r["target"]["edits"]) == r["parameters"]["n_errors"]
    for r in by.get("sum.faithfulness_check", []):
        assert len(r["target"]["records"]) == r["parameters"]["n_errors"]
        if not r["parameters"]["check_omissions"]:
            assert all(x["typ"] != "vynecháno" for x in r["target"]["records"])


def _upstream(rid, comp, text, task="sum.abstractive", status="accepted"):
    return {"record_id": rid, "task_id": task, "validation": {"status": status},
            "sources": [{"role": "main", "component": comp}], "target": {"text": text}}


def test_added_pool_built_once_per_snapshot_and_bounded():
    import random
    s = inj.SummaryWithErrors()
    sent = "Obecní rada schválila nový rozpočet na opravu silnic a chodníků ve městě."
    s.records = {f"r{i}": _upstream(f"r{i}", "c%d" % (i % 3), sent) for i in range(30)}
    s.records["x"] = _upstream("x", "c1", sent, status="rejected")
    calls = []
    orig = inj._upstream_pool
    inj._upstream_pool = lambda *a: calls.append(1) or orig(*a)
    try:
        field = lambda r: r["target"]["text"]
        p1 = s._pool(field)
        p2 = s._pool(field)
        assert p1 is p2 and len(calls) == 1 and len(p1) == 30
        got = inj._added_sentence(random.Random(1), p1, "c0", "Úplně jiný text o počasí.")
        assert got is not None and got[0]["sources"][0]["component"] != "c0"
        assert got == inj._added_sentence(random.Random(1), p1, "c0", "Úplně jiný text o počasí.")
        # only the own component: bounded draws, no candidate
        assert inj._added_sentence(random.Random(1), [x for x in p1 if x[1] == "c0"], "c0", "jiný") is None
        s.records = dict(s.records)          # a new snapshot rebuilds the pool
        s._pool(field)
        assert len(calls) == 2
    finally:
        inj._upstream_pool = orig


def test_no_pool_work_without_errors():
    s = inj.SummaryWithErrors()
    s._pool = lambda *a: (_ for _ in ()).throw(AssertionError("pool touched with n=0"))

    class Ctx:
        seed = 1
        pool = None

        def rng(self, *a):
            import random
            return random.Random(str(a))

        def parameters(self, task, spec, doc):
            return {"n_errors": 0, "check_omissions": False}

    class Pool:
        def get(self, _):
            return {"doc_id": "d", "text": "Starosta byl zvolen v roce 2019. Rada souhlasila."}

    ctx = Ctx()
    ctx.pool = Pool()
    rec = {"record_id": "u1", "parameters": {}, "target": {"text": "Starosta byl zvolen v roce 2019."},
           "sources": [{"role": "main", "component": "c0", "doc_id": "d", "start": 0, "end": 47}]}
    try:
        s.make_derived(ctx, {"id": "sum.faithfulness_check"}, {}, rec, {})
    except AssertionError:
        raise
    except Exception:
        pass                                 # building the instance is not under test here
