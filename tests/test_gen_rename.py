"""Renaming a specified person with Czech inflection (#58): declension table, mentions, targets."""

from __future__ import annotations

import random
import re

import pytest

from czech_gen.det import rename as R
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, config, det_pool, run_tasks, task  # noqa: F401

TID = "rw.entity_replace"


def P(first, last, female=False, idx=0):
    return {"first": first, "last": last, "female": female, "idx": idx}


@pytest.mark.parametrize("person, forms", [
    (P("Jan", "Novák"), ["Jan Novák", "Jana Nováka", "Janu Novákovi", "Jana Nováka", "Jane Nováku",
                         "Janu Novákovi", "Janem Novákem"]),
    (P("Petr", "Svoboda"), ["Petr Svoboda", "Petra Svobody", "Petru Svobodovi", "Petra Svobodu", "Petře Svobodo",
                            "Petru Svobodovi", "Petrem Svobodou"]),
    (P("Jiří", "Černý"), ["Jiří Černý", "Jiřího Černého", "Jiřímu Černému", "Jiřího Černého", "Jiří Černý",
                          "Jiřím Černém", "Jiřím Černým"]),
    (P("Pavel", "Němec"), ["Pavel Němec", "Pavla Němce", "Pavlu Němcovi", "Pavla Němce", "Pavle Němče",
                           "Pavlu Němcovi", "Pavlem Němcem"]),
    (P("Eva", "Nováková", True), ["Eva Nováková", "Evy Novákové", "Evě Novákové", "Evu Novákovou", "Evo Nováková",
                                  "Evě Novákové", "Evou Novákovou"]),
    (P("Marie", "Černá", True), ["Marie Černá", "Marie Černé", "Marii Černé", "Marii Černou", "Marie Černá",
                                 "Marii Černé", "Marií Černou"]),
    (P("Lenka", "Marková", True), ["Lenka Marková", "Lenky Markové", "Lence Markové", "Lenku Markovou",
                                   "Lenko Marková", "Lence Markové", "Lenkou Markovou"]),
])
def test_declension_table(person, forms):
    assert [R.full(person, c) for c in R.CASES] == forms


def test_every_family_has_both_genders_and_valid_forms():
    for male, female in R.FEMALE_OF.items():
        assert male in R.MALE_SURNAMES and female in R.FEMALE_SURNAMES
        assert R.family_of(female) == male and R.family_of(male) == male
    for t in (R.MALE_FIRST, R.FEMALE_FIRST, R.MALE_SURNAMES, R.FEMALE_SURNAMES):
        for forms in t.values():
            assert all(f and f[0].isupper() and " " not in f for f in forms.values())


def test_templates_realize_every_case_with_agreement():
    cases = {c for t in R.TEMPLATES for _s, c in R.template_slots(t)}
    assert cases == set(R.CASES)
    jan, eva = P("Jan", "Novák"), P("Eva", "Dvořáková", True, 1)
    s = R.realize("{1:nom} [1:přišel/přišla] na schůzi.", {"1": eva}, {"1": "full"})
    assert R.mentions_of(s, 0)[0] == "Eva Dvořáková přišla na schůzi."
    s = R.realize("S {1:ins} se setkal starosta.", {"1": jan}, {"1": "title"})
    text, ms = R.mentions_of(s, 0)
    assert text == "S panem Novákem se setkal starosta." and text[ms[0][3]:ms[0][4]] == "Novákem"
    s = R.realize("{1:nom} [1:přišel/přišla] dříve.", {"1": eva}, {"1": "title"})
    assert R.mentions_of(s, 0)[0] == "Paní Dvořáková přišla dříve."
    s = R.realize("„[1:Pane/Paní] {1:voc}, máte chvíli?“ zeptala se.", {"1": jan}, {"1": "title"})
    assert R.mentions_of(s, 0)[0] == "„Pane Nováku, máte chvíli?“ zeptala se."


def test_repeated_mentions_all_cases_and_distractors():
    for seed in range(80):
        rng = random.Random(seed)
        female = bool(seed % 2)
        t = R.draw_person(rng, female, set())
        new = R.draw_person(rng, female, {R.family_of(t["last"])}, {t["first"]})
        people = [t] + [d for d in (R.distractor(k, t, rng, {R.family_of(t["last"])}) for k in R.DISTRACTOR_KINDS) if d]
        n = seed % 6
        sents = R.build_sentences(rng, people, n, R.STYLES[seed % 2], {})
        text, ms = R.compose(sents, rng, fillers=True)
        assert sum(1 for m in ms if m[0] == 0) == n
        same_surname = any(p["last"] == t["last"] and p["female"] == t["female"] for p in people[1:])
        for i, case, form, a, b in ms:
            assert text[a:b] == R.mention_text(people[i], case, form)
            if form == "surname":
                assert R.STYLES[seed % 2] == "full_and_surname"
                assert not (i == 0 and same_surname)
        edits = R.rename_edits(text, {"people": people, "new": new, "mentions": ms})
        out = R.apply_edits(text, edits)
        for c in R.CASES:
            assert not re.search(r"(?<!\w)" + re.escape(R.full(t, c)) + r"(?!\w)", out), (c, out)
        spans = {(e["start"], e["end"]) for e in edits}
        assert spans == {(a, b) for i, _c, _f, a, b in ms if i == 0}
        for i, case, form, a, b in ms:          # distractors stay
            if i:
                assert not any(s < b and a < e for s, e in spans)


def test_no_mention_leaves_text_unchanged():
    rng = random.Random(5)
    t = P("Jan", "Novák")
    people = [t, R.distractor("family", t, rng, set()), R.distractor("similar_surname", t, rng, set())]
    sents = R.build_sentences(rng, people, 0, "full_and_surname", {})
    text, ms = R.compose(sents, rng, fillers=False)
    assert R.rename_edits(text, {"people": people, "new": P("Petr", "Svoboda"), "mentions": ms}) == []
    assert "Novákov" in text or "Nováč" in text


def test_surname_screen():
    assert R.has_table_surname("Starosta Dvořákem nebyl.")
    assert R.has_table_surname("Paní Novákovou")
    assert not R.has_table_surname("Novákovice leží u řeky. Černobyl.")


@pytest.mark.parametrize("share", [0.0, 1.0])
@pytest.mark.parametrize("style", list(R.STYLES))
def test_records_are_valid(det_pool, tmp_path, share, style):
    tasks = task(TID, 8, length_words=[10, 200], parameters={"mention_style": style},
                 synthetic_share=share, n_mentions={0: 1, 2: 1, 4: 1})
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, tasks)
    acc = accepted(recs, TID)
    assert acc, (sample[TID], gen.get(TID))
    route = "synthetic" if share else "insertion"
    for r in acc:
        assert check_record(r, det_pool, CAT, run.generators[TID], run.expected_provenance()) == []
        d = next(x for x in r["derived"] if x["field"] == "text")
        assert d["params"]["recipe"]["route"] == route
        assert len(r["target"]["edits"]) == r["parameters"]["n_mentions"]
        ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
        assert "corrected_text" in ok
        for k in ok:
            assert render_target(r, k, CAT).strip()


def test_records_are_reproducible_and_presented(det_pool, tmp_path):
    tasks = task(TID, 12, length_words=[10, 200],
                 parameters={"gender": {"choice": {"male": 1, "female": 1}},
                             "mention_style": {"choice": {s: 1 for s in R.STYLES}}})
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
            assert r["input"]["old"] in instr or r["input"]["old_acc"] in instr


def test_a_tampered_record_is_rejected(det_pool, tmp_path):
    run, _, _, recs = run_tasks(det_pool, tmp_path, task(TID, 6, length_words=[10, 200], n_mentions={2: 1}))
    r = accepted(recs, TID)[0]
    g = run.generators[TID]
    e = r["target"]["edits"][0]
    leaky = {**r["target"], "text": r["target"]["text"].replace(e["replacement"], e["original"], 1),
             "edits": r["target"]["edits"][1:]}
    assert g.validate(r, leaky)
    d = next(x for x in r["derived"] if x["field"] == "text")
    rec = d["params"]["recipe"]
    bad = {**rec, "mentions": [m for m in rec["mentions"] if m[0] != 0]}
    tampered = {**r, "derived": [{**d, "params": {**d["params"], "recipe": bad}} if x is d else x
                                 for x in r["derived"]]}
    assert g.validate(tampered, r["target"])


def test_unsupported_settings_are_refused(det_pool):
    Run(config(task(TID, 1, length_words=[10, 200], parameters={"gender": "female"})), det_pool, CAT)
    with pytest.raises(SpecError):
        Run(config(task(TID, 1, length_words=[10, 200], parameters={"gender": "neuter"})), det_pool, CAT)


def test_preposition_s_is_vocalized_and_kept_by_renaming():
    eva = {"first": "Eva", "last": "Nováková", "female": True, "idx": 0}
    zuzana = {"first": "Zuzana", "last": "Nováková", "female": True, "idx": 0}
    t = "Rozhovor s {1:ins} trval téměř hodinu."
    text, _ = R.mentions_of(R.realize(t, {"1": zuzana}, {"1": "full"}), 0)
    assert text.startswith("Rozhovor se Zuzanou Novákovou")
    sv = {"first": "Petr", "last": "Svoboda", "female": False, "idx": 0}
    text, _ = R.mentions_of(R.realize("S {1:ins} se pak setkal starosta.", {"1": sv}, {"1": "title"}), 0)
    assert text.startswith("S panem Svobodou")          # the title, not the surname, follows s
    text, _ = R.mentions_of(R.realize("S {1:ins} se pak setkal starosta.", {"1": sv}, {"1": "full"}), 0)
    assert text.startswith("S Petrem Svobodou")
    sents = [R.realize(t, {"1": eva}, {"1": "full"})]
    assert R.same_preposition(sents, {"first": "Jana", "last": "Černá", "female": True})
    assert not R.same_preposition(sents, {"first": "Zuzana", "last": "Černá", "female": True})
    zs = [R.realize(t, {"1": zuzana}, {"1": "full"})]
    assert not R.same_preposition(zs, {"first": "Eva", "last": "Černá", "female": True})
