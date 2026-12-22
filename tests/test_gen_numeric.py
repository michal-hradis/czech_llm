"""Dates, times and numbers of known value (#28): the grammar, both generators and presentation."""

from __future__ import annotations

import datetime as dt
import json
import random

import pytest

from czech_gen.det import numeric as N
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from czech_gen.pool import SourcePool
from czech_gen.schema import text_sha1
from test_gen_det import CAT, accepted, config, det_pool, run_tasks, task  # noqa: F401

NUM, TMP = "corr.numeric_normalize", "ext.temporal_expressions"
# backgrounds without any number, date or time word (the synthetic fixture corpus is full of them)
BACKGROUNDS = [
    "Starosta přivítal hosty a poděkoval jim za pomoc při přípravě slavnosti. Pak se slova ujal farář, "
    "který připomněl zásluhy zakladatelů spolku. Hosté se potom rozešli do svých domovů.\n\n"
    "Výbor rozhodl, že se oprava silnice svěří místní firmě. Občané s tím vyslovili souhlas a "
    "slíbili, že pomohou s úklidem. Na závěr zazněla píseň.",
    "Obec leží na levém břehu řeky v mírně zvlněné krajině. V obci se nachází kostel, škola a "
    "hasičská zbrojnice. Okolní lesy jsou oblíbeným cílem výletníků.\n\nKostel byl postaven v "
    "barokním slohu a uvnitř se dochovala cenná výzdoba. Fara stojí naproti kostelu. Hřbitov se "
    "rozkládá za vesnicí na mírném svahu.",
]


@pytest.fixture
def num_pool(det_pool):
    docs = det_pool.docs()
    extra = []
    for k, base in enumerate(d for d in docs if d["source"] in ("wikipedia", "wikisource")):
        if k >= 6:
            break
        text = BACKGROUNDS[k % 2]
        extra.append({**base, "id": f"{base['source']}:numbg-{k}", "source_id": f"numbg-{k}", "text": text,
                      "n_chars": len(text), "text_sha1": text_sha1(text)})
    return SourcePool(docs + extra, det_pool.exclusions)


KINDS = ["date", "month", "year", "period", "set", "relative", "time", "duration", "count", "currency", "unit"]


def test_every_drawn_expression_scans_back_to_its_value():
    rng = random.Random(3)
    for _ in range(40):
        for k in KINDS:
            e = N.draw(k, rng, dt.date(1885, 1, 11))
            s, off = N.sentence(k, e, rng)
            found = N.scan(s)
            assert [(x["start"], x["text"], x["kind"], x["value"]) for x in found] == \
                [(off, e["text"], e["kind"], e["value"])], s
            assert not s.endswith("..")


def test_numbers_in_words():
    assert N.cardinal(1, "f") == "jednu" and N.cardinal(2, "n") == "dvě" and N.cardinal(2, "m") == "dva"
    assert N.cardinal(345, "m") == "tři sta čtyřicet pět" and N.cardinal(2500, "f") == "dva tisíce pět set"
    for n in range(1, 10000):
        if N.words_ok(n):
            assert N.parse_cardinal(N.cardinal(n, "m")) == n
    assert not N.words_ok(21) and not N.words_ok(102) and N.words_ok(112) and not N.words_ok(10000)
    assert N.noun_form("rok", 1) == "rok" and N.noun_form("rok", 3) == "roky" and N.noun_form("rok", 5) == "let"


def test_scan_reads_the_forms_and_rejects_bad_agreement():
    vals = {x["text"]: x["value"] for x in N.scan(
        "Dne 12. března 1868 a 3. IV. 1921, pak 1. 2. 1900 a 1900-02-01, dne dvacátého prvního května 1910. "
        "V březnu 1868 a roku 1620 a v letech 1880–1889 ve 14:30 a v devět hodin večer každou středu.")}
    assert vals == {"12. března 1868": "1868-03-12", "3. IV. 1921": "1921-04-03", "1. 2. 1900": "1900-02-01",
                    "1900-02-01": "1900-02-01", "dvacátého prvního května 1910": "1910-05-21",
                    "březnu 1868": "1868-03", "1620": "1620", "1880–1889": "1880/1889", "14:30": "T14:30",
                    "devět hodin večer": "T21:00", "každou středu": "XXXX-WXX-3"}
    assert [x["kind"] for x in N.scan("Komise projednala pět návrh.")] == ["invalid"]
    assert [x["kind"] for x in N.scan("Dne 31. února 1900.")] == ["invalid"]
    assert N.resolve({"kind": "relative", "text": "předevčírem"}, "1885-01-11") == "1885-01-09"
    assert N.resolve({"kind": "relative", "text": "loni"}, "1885-01-11") == "1884"
    assert N.resolve({"kind": "relative", "text": "včera"}, None) is None


def test_background_screen():
    assert N.background_ok("Starosta přivítal hosty a poděkoval jim za pomoc.")
    assert N.prose("Odstavec o čtyřech slovech.\n\nA další věta tady.") and not N.prose("Externí odkazy\n\nText věty je zde.")
    for bad in ("Přišel v roce plném změn.", "Bylo jich pět.", "Karel IV. založil univerzitu.", "Viz kapitola 3.",
                "Konalo se v pondělí.", "Druhý den odjel.", "Zaplatil korunu.", "V oné době tu žil.",
                "Tenkráte tomu naslouchali.", "Z počátku našeho letopočtu."):
        assert not N.background_ok(bad), bad


@pytest.mark.parametrize("form,types", [("iso_date", "dates"), ("digits", "numbers"), ("digits", "all"),
                                        ("digits", "dates"), ("words", "currency"), ("words", "units")])
def test_numeric_normalize_records(num_pool, tmp_path, form, types):
    tasks = task(NUM, 6, length_words=[10, 200], parameters={"target_form": form, "expression_types": types})
    run, sample, gen, recs = run_tasks(num_pool, tmp_path, tasks)
    acc = accepted(recs, NUM)
    assert acc, (sample[NUM], gen.get(NUM))
    for r in acc:
        assert check_record(r, num_pool, CAT, run.generators[NUM], run.expected_provenance()) == []
        t = r["target"]
        for e in t["edits"]:
            if form == "iso_date":
                assert e["replacement"] == e["attrs"]["date"]
            elif form == "digits":
                assert e["replacement"].rstrip(".").isdigit()
            else:
                assert N.parse_cardinal(e["replacement"]) == int(e["attrs"]["value"])
        ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
        assert "corrected_text" in ok
        for k in ok:
            assert render_target(r, k, CAT).strip()


def test_temporal_records(num_pool, tmp_path):
    tasks = task(TMP, 12, length_words=[10, 200], parameters={"resolve_relative": {"choice": {True: 1, False: 1}}})
    run, sample, gen, recs = run_tasks(num_pool, tmp_path, tasks)
    acc = accepted(recs, TMP)
    assert acc, (sample[TMP], gen.get(TMP))
    for r in acc:
        assert check_record(r, num_pool, CAT, run.generators[TMP], run.expected_provenance()) == []
        types = r["parameters"]["types"]
        assert r["target"]["label_set"] == types
        assert ("reference_date" in r["input"]) == r["parameters"]["resolve_relative"]
        for s in r["target"]["spans"]:
            assert s["label"] in types and r["input"]["text"][s["start"]:s["end"]] == s["text"]
            if s["text"].lower() in N.RELATIVE:
                assert (s["attrs"]["hodnota"] is None) == (not r["parameters"]["resolve_relative"])
        out = json.loads(render_target(r, "json_records", CAT))
        assert all("hodnota" in x for x in out)
    assert len({tuple(r["parameters"]["types"]) for r in acc}) > 1


def test_records_are_reproducible_and_presented(num_pool, tmp_path):
    tasks = {**task(NUM, 10, length_words=[10, 200],
                    parameters={"target_form": {"choice": {"iso_date": 1, "digits": 1, "words": 1}},
                                "expression_types": {"choice": {"dates": 1, "numbers": 1, "units": 1}}}),
             **task(TMP, 10, length_words=[10, 200])}
    *_, a = run_tasks(num_pool, tmp_path, tasks, name="a")
    *_, b = run_tasks(num_pool, tmp_path, tasks, name="b")
    assert {k: (r["input"], r["target"]) for k, r in a.items()} == {k: (r["input"], r["target"]) for k, r in b.items()}
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for tid in (NUM, TMP):
        acc = accepted(a, tid)
        assert acc
        for r in acc:
            for epoch in range(4):
                ex = pres.example(r, seed=0, epoch=epoch)
                assert ex is not None, r["parameters"]
                if tid == TMP and r["input"].get("reference_date"):
                    assert r["input"]["reference_date"] in ex["messages"][0]["content"] or \
                        r["input"]["reference_date"] in json.dumps(ex, ensure_ascii=False)


def test_a_tampered_record_is_rejected(num_pool, tmp_path):
    run, _, _, recs = run_tasks(num_pool, tmp_path, task(TMP, 4, length_words=[10, 200]))
    r = accepted(recs, TMP)[0]
    g = run.generators[TMP]
    d = N.recorded(r)[0]
    bad = json.loads(json.dumps(r))
    N.recorded(bad)[0]["value"] = "1111" if d["value"] != "1111" else "1112"
    assert g.validate(bad, r["target"])


def test_fillers_are_backgrounds():
    assert all(N.background_ok(f) for f in N.FILLERS)
    assert len(set(N.FILLERS)) == len(N.FILLERS)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_synthetic_and_real_backgrounds(num_pool, tmp_path, share):
    tasks = {**task(NUM, 10, length_words=[10, 200], synthetic_share=share,
                    parameters={"target_form": "digits", "expression_types": "all"}),
             **task(TMP, 10, length_words=[10, 200], synthetic_share=share)}
    run, sample, gen, recs = run_tasks(num_pool, tmp_path, tasks)
    for tid in (NUM, TMP):
        acc = accepted(recs, tid)
        assert acc, (sample[tid], gen.get(tid))
        for r in acc:
            assert check_record(r, num_pool, CAT, run.generators[tid], run.expected_provenance()) == []
            d = r["derived"][0]
            synthetic = d.get("background") == "synthetic"
            assert synthetic == (share == 1.0) or not synthetic
            if synthetic:
                assert [s["role"] for s in r["sources"]] == ["context"]
                assert r["sources"][0]["field"] == "anchor"
                # complete annotation: every sentence is a filler or a template sentence
                assert N.mismatch(r["input"]["text"], N.recorded(r)) is None
            # the target comes from the recipe and agrees with what the grammar reads
            assert [(e["start"], e["value"]) for e in N.recorded(r)] == \
                [(x["start"], x["value"]) for x in N.scan(r["input"]["text"])]
    if share == 1.0:
        assert any(r["derived"][0].get("background") == "synthetic" for r in recs.values())


def test_incompatible_draws_stay_inside_the_configured_mixture():
    """form words with types dates (or iso_date with currency) is drawn again from the configured
    compatible pairs: never an unconfigured value, both compatible pairs occur."""
    spec = {"parameters": {"target_form": {"choice": {"words": 1, "iso_date": 1}},
                           "expression_types": {"choice": {"currency": 1, "dates": 1}}}}
    s = N.NumericNormalizeSampler()
    rng = random.Random(5)
    seen = set()
    for f in ("words", "iso_date"):
        for t in ("currency", "dates"):
            for _ in range(30):
                out = s.plan({"id": NUM}, spec, {"target_form": f, "expression_types": t}, rng)
                p = out["params"]
                assert (p["target_form"], p["expression_types"]) in {("words", "currency"), ("iso_date", "dates")}
                kinds = {k for k, _ in out["kinds"]}
                assert kinds <= {"date", "count", "currency", "unit"}
                if p["expression_types"] == "currency":
                    assert "date" not in kinds        # words: no date distractors either
                seen.add((p["target_form"], p["expression_types"]))
    assert seen == {("words", "currency"), ("iso_date", "dates")}


def test_unsupported_settings_are_refused(det_pool):
    Run(config(task(NUM, 1, length_words=[10, 200], parameters={"target_form": "digits"})), det_pool, CAT)
    for p in ({"target_form": "written_out_for_speech"}, {"target_form": "words", "expression_types": "dates"},
              {"target_form": "iso_date", "expression_types": "numbers"}):
        with pytest.raises(SpecError):
            Run(config(task(NUM, 1, length_words=[10, 200], parameters=p)), det_pool, CAT)
    with pytest.raises(SpecError):
        Run(config(task(TMP, 1, length_words=[10, 200], parameters={"types": ["datum", "rok"]})), det_pool, CAT)
