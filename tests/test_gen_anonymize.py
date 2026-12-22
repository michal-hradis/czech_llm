"""Anonymization of requested identifier types (#28): synthetic identifiers, targets, presentation."""

from __future__ import annotations

import random

import pytest

from czech_gen.det import anonymize as A
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, config, det_pool, run_tasks, task  # noqa: F401

TID = "rw.anonymize"


def test_synthetic_identifiers_have_their_form():
    rng = random.Random(3)
    who = A.person(rng, set())
    for _ in range(200):
        for kind in A.TYPES + A.DISTRACTOR_ONLY:
            v = A.value_of(kind, who, rng)
            assert A.PATTERNS[kind].fullmatch(v), (kind, v)
        # deliberately invalid: never a real rodné číslo or bank account; e-mails on reserved domains
        rc = A.birth_number(*who["birth"], who["female"], rng)
        assert int(rc.replace("/", "")) % 11 != 0
        num = A.account_number(rng).split("/")[0].split("-")[-1]
        assert A._mod11(num, A.ACCOUNT_WEIGHTS) != 0
        domain = A.value_of("emails", who if rng.random() < 0.5 else None, rng).split("@")[1]
        assert domain in ("example.com", "example.org", "example.net") or domain.endswith(".example")


def test_suspect_passages_are_recognized():
    for s in ("Volejte 777 123 456.", "Pište na a@b.cz.", "Narodil se 1. 1. 1950.", "(* 3. května 1900)",
              "Bytem v Praze.", "PSČ 110 00", "účet 123456789/0800"):
        assert A.suspect(s), s
    assert not A.suspect("V roce 1918 vzniklo Československo. Měl 2 500 obyvatel.")


def test_synthetic_backgrounds_hold_no_identifier():
    for kind, b in A.BACKGROUNDS.items():
        for x in b["sentences"] + b["heads"]:
            assert not A.suspect(x) and not any(c.isdigit() for c in x), (kind, x)
    for seed in range(50):
        head, body = A.synthetic_background(random.Random(seed))
        assert head and body and "\n\n\n" not in body


def test_edits_number_placeholders_per_type_and_value():
    text = "a 777 123 456 b x@y.cz c 777 123 456 d 602 111 222 e 1. 2. 1990"
    ids = [["phone_numbers", 2, 13], ["emails", 16, 22], ["phone_numbers", 25, 36], ["phone_numbers", 39, 50],
           ["other_date", 53, 63]]
    for k, a, b in ids:
        assert A.PATTERNS[k].fullmatch(text[a:b])
    e = A.anonymize_edits(text, ids, ["phone_numbers"], "placeholder")
    assert [x["replacement"] for x in e] == ["[TELEFON 1]", "[TELEFON 1]", "[TELEFON 2]"]
    e = A.anonymize_edits(text, ids, ["phone_numbers", "emails"], "mask")
    assert [x["replacement"] for x in e] == ["XXX XXX XXX", "X@X.XX", "XXX XXX XXX", "XXX XXX XXX"]
    assert {x["replacement"] for x in A.anonymize_edits(text, ids, ["emails"], "marker")} == {A.MARKER}


def test_carriers_hold_exactly_the_requested_mentions():
    text = "První věta je tady. Druhá věta končí.\n\nDalší odstavec má větu."
    for seed in range(60):
        rng = random.Random(seed)
        req = rng.sample(list(A.TYPES), rng.randint(1, 3))
        n = rng.randint(0, 6)
        car = A.build_carriers(rng, req, n, rng.randint(1 if n == 0 else 0, 3), A.TYPES, {})
        edits, ids = A.insert_carriers(text, car, rng)
        out = A.apply_transform("replace_spans", text, {"edits": edits})
        assert sum(1 for k, *_ in ids if k in req) == n
        for k, a, b in ids:
            assert A.PATTERNS[k].fullmatch(out[a:b]), (k, out[a:b])
        assert "  " not in out and "\n\n\n" not in out
        values = {out[a:b] for _k, a, b in ids}
        for line in out.split("\n"):        # a contact-block line holds its label and value only
            label, sep, rest = line.partition(": ")
            if sep and label in A.BLOCK_LABEL.values():
                assert rest in values, line


@pytest.mark.parametrize("mode", list(A.MODES))
def test_every_mode_gives_valid_records(det_pool, tmp_path, mode):
    tasks = task(TID, 6, length_words=[10, 200], parameters={"mode": mode})
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    for r in acc:
        assert check_record(r, det_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        t, p = r["target"], r["parameters"]
        assert len(t["edits"]) == p["n_targets"]
        assert {e["type"] for e in t["edits"]} <= set(p["types"])
        ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
        assert "corrected_text" in ok
        for k in ok:
            assert render_target(r, k, CAT).strip() or not t["edits"]


def test_records_are_reproducible_and_presented(det_pool, tmp_path):
    tasks = task(TID, 12, length_words=[10, 200],
                 parameters={"mode": {"choice": {m: 1 for m in A.MODES}}})
    *_, a = run_tasks(det_pool, tmp_path, tasks, name="a")
    *_, b = run_tasks(det_pool, tmp_path, tasks, name="b")
    assert {k: (r["input"], r["target"]) for k, r in a.items()} == {k: (r["input"], r["target"]) for k, r in b.items()}
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    acc = accepted(a, TID)
    assert acc
    for r in acc:
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None, r["parameters"]
            instr = ex["messages"][0]["content"]
            assert r["input"]["what"] in instr
            if r["parameters"]["mode"] == "placeholder":
                assert any(f"[{A.LABELS[t]} 1]" in instr for t in r["parameters"]["types"])


def test_a_tampered_record_is_rejected(det_pool, tmp_path):
    run, _, _, recs = run_tasks(det_pool, tmp_path, task(TID, 4, length_words=[10, 200],
                                                       parameters={"mode": "placeholder"}))
    r = next(x for x in accepted(recs, TID) if x["target"]["edits"])
    g = run.generators[TID]
    bad = {**r, "input": {**r["input"], "text": r["input"]["text"].replace(" ", "  ", 1)}}
    assert check_record(bad, det_pool, CAT, g, run.expected_provenance())
    e = r["target"]["edits"][0]
    leaky = {**r["target"], "text": r["target"]["text"].replace(e["replacement"], e["original"], 1), "edits": r["target"]["edits"][1:]}
    assert g.validate(r, leaky)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_both_routes_give_valid_records(det_pool, tmp_path, share):
    tasks = task(TID, 8, length_words=[10, 200], parameters={"mode": "placeholder"},
                 synthetic_share=share, n_targets={0: 1, 2: 1}, empty_share=0.5)
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    route = "synthetic" if share else "insertion"
    for r in acc:
        assert check_record(r, det_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        d = next(x for x in r["derived"] if x["field"] == "text")
        assert d["params"]["recipe"]["route"] == route
        assert len(r["target"]["edits"]) == r["parameters"]["n_targets"]
        if share:
            assert [s["role"] for s in r["sources"]] == ["context"]
            assert d["kind"] == "generated" and r["input"]["text"].split("\n\n")[0] in \
                {h for b in A.BACKGROUNDS.values() for h in b["heads"]}
            bad = {**d, "params": {**d["params"], "background": d["params"]["background"] + " Tel. 777 123 456."}}
            tampered = {**r, "derived": [bad if x is d else x for x in r["derived"]]}
            assert run.generators[TID].validate(tampered, r["target"])


def test_unsupported_settings_are_refused(det_pool):
    Run(config(task(TID, 1, length_words=[10, 200], parameters={"mode": "mask"})), det_pool, CAT)
    with pytest.raises(SpecError):
        Run(config(task(TID, 1, length_words=[10, 200], parameters={"mode": "pseudonym"})), det_pool, CAT)
