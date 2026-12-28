"""Rewriting generators of #34 priority 2 (czech_gen/teacher_ext/rewrite.py, notes.py,
det/colloquial.py): paraphrase, simplification, register transfer (teacher and deterministic
colloquial injection), speech/perspective changes and notes expansion from atomic claims. Mock
teachers only; every accepted record passes the common validation and is presented."""

import json
import re

from czech_gen.det.colloquial import colloquial_form
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.teacher_ext.rewrite import (PERSPECTIVE_CUES, ParaphraseTeacher, PerspectiveTeacher, RegisterTeacher,
                                           SimplifyTeacher, chrf, odd_letters, word_overlap)
from czech_gen.validate import check_record

from test_eval_claims import ClaimsMock
from test_gen_det import accepted, det_pool, run_tasks as det_run  # noqa: F401  (fixture)
from test_teacher_gen import CAT, Mock, _text_of, config, pool  # noqa: F401  (fixture)

SYN = {"Starosta": "Představený obce", "sešlo": "shromáždilo", "obecní": "místní", "Obecní": "Místní",
       "nový": "čerstvý", "novou": "čerstvou", "nové": "čerstvé", "koupil": "zakoupil", "byla": "se stala",
       "zastupitelstvo": "zastupitelstvo", "velmi": "nesmírně", "přijeli": "dorazili", "konala": "proběhla"}


def _paraphrase(text: str) -> str:
    out = text
    for a, b in SYN.items():
        out = re.sub(rf"\b{a}\b", b, out)
    # reorder each sentence's clauses a little: move the first word after the second
    sents = re.split(r"(?<=\.)\s+", out)
    sents = [" ".join([s.split()[1].capitalize(), s.split()[0].lower(), *s.split()[2:]]) if len(s.split()) > 3 else s
             for s in sents]
    return " ".join(sents)


def rewrite_teacher(req, attempt):
    c = req["messages"][1]["content"]
    text = _text_of(req)
    if c.startswith("Paraphrase"):
        return _paraphrase(text)
    if c.startswith("Rewrite the Czech text below so that it is easy"):
        return " ".join(s for s in re.split(r"(?<=\.)\s+", text.replace(", že", ". Řekl, že")))
    if c.startswith("Change exactly one property"):
        return text.replace("„", "").replace("“", "")
    raise AssertionError(c[:60])


def _run(pool, tmp_path, tasks, teacher):  # noqa: F811
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.generate(st)
        recs = list(st.records().values())
    return run, recs, mock


def _check_and_present(run, pool, recs):  # noqa: F811
    pres = Presenter(CAT)
    n = 0
    for r in recs:
        if r["validation"]["status"] != "accepted":
            continue
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["record_id"]
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][0]["content"], (r["task_id"], epoch)
        n += 1
    return n


TEACHER_TASKS = {
    "rw.paraphrase": {"n": 3, "sampler": "rewrite_passage", "generator": "paraphrase_teacher",
                      "length_words": [15, 80], "keep_share": 0.5, "parameters": {"degree": "light"}},
    "rw.simplify": {"n": 2, "sampler": "rewrite_passage", "generator": "simplify_teacher", "length_words": [30, 150],
                    "parameters": {"audience": {"choice": {"general_public": 1, "children_10_12": 1}}}},
}


def test_teacher_rewrites(pool, tmp_path):  # noqa: F811
    run, recs, _ = _run(pool, tmp_path, TEACHER_TASKS, rewrite_teacher)
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert {t: len(v) for t, v in by.items()} == {"rw.paraphrase": 3, "rw.simplify": 2}
    assert _check_and_present(run, pool, recs) == 5
    for r in by["rw.paraphrase"]:
        if "keep" in r["input"]:
            assert "terms" in r["parameters"]["preserve"] and r["input"]["keep"] in r["input"]["text"]


def _rec(text, **params):
    return {"input": {"text": text}, "parameters": params}


def test_paraphrase_checks():
    g = ParaphraseTeacher(None)
    src = "V roce 1920 měla obec 312 obyvatel. Starosta Novák řekl: „Postavíme školu.“ Obec pak školu postavila."
    good = "Obec čítala roku 1920 celkem 312 lidí. Představený Novák prohlásil: „Postavíme školu.“ Škola pak vznikla."
    assert g.validate(_rec(src, degree="strong", preserve=["numbers", "quotations"]), {"text": good}) == []
    probs = g.validate(_rec(src, degree="strong"), {"text": src})
    assert any("too close" in p for p in probs)                      # a copy is never a paraphrase
    probs = g.validate(_rec(src, degree="light", preserve=["quotations"]),
                       {"text": good.replace("„Postavíme školu.“", "že postaví školu.").replace("1920", "1921")})
    assert any("quotation" in p for p in probs) and any("1921" in p for p in probs)
    probs = g.validate(_rec(src, degree="light", keep_sentence_count=True), {"text": good.replace("lidí. Představený", "lidí a představený")})
    assert any("sentences" in p for p in probs)
    keep = {"input": {"text": src, "keep": "Starosta Novák"}, "parameters": {"degree": "light"}}
    assert any("Starosta Novák" in p for p in g.validate(keep, {"text": good}))
    # a letter-case glitch the source does not have (#142 pilot: "TřebízskéhoH", "COURTy")
    probs = g.validate(_rec(src, degree="strong"), {"text": good.replace("Představený", "PředstavenýH")})
    assert any("letter-case" in p for p in probs)
    assert not any("letter-case" in p for p in g.validate(_rec(src + " Vyhrála ODS.", degree="strong"),
                                                          {"text": good + " Vyhrálo ODSko."}))
    assert any("not Czech" in p for p in g.validate(_rec(src, degree="strong"), {"text": good + " yarışit"}))


def test_register_checks():
    g = RegisterTeacher(None)
    src = "Ahoj, v pátek dorazíme ve 3 odpoledne, vezmeme 2 dorty."
    assert g.validate(_rec(src, target_register="formal"),
                      {"text": "Dobrý den, v pátek přijedeme ve 3 hodiny odpoledne a přivezeme 2 dorty."}) == []
    assert any("not in the text: 4" in p for p in g.validate(_rec(src, target_register="formal"),
                                                            {"text": "Dobrý den, přijedeme ve 4 a přivezeme 2 dorty."}))


def test_simplify_and_perspective_checks():
    s = SimplifyTeacher(None)
    long = ("Zastupitelstvo, které se sešlo v pondělí, rozhodlo, že obec, jež má dluhy, prodá pozemek, který leží u "
            "řeky, a výnos použije na opravu školy, kterou navštěvuje 120 dětí.")
    short = ("Zastupitelstvo se sešlo v pondělí. Rozhodlo, že obec prodá pozemek u řeky. Obec má dluhy. Peníze "
             "použije na opravu školy. Do školy chodí 120 dětí.")
    assert s.validate(_rec(long, audience="children_10_12", may_split_sentences=True), {"text": short}) == []
    assert any("shorter sentences" in p for p in
               s.validate(_rec(short, audience="children_10_12", may_split_sentences=True), {"text": long}))
    # may_split_sentences=false: a clear split is rejected, a one-sentence difference is only noted
    assert any("keep the sentence boundaries" in x for x in
               s.validate(_rec(long, audience="children_10_12", may_split_sentences=False), {"text": short}))
    two = long + " Oprava začne v létě."
    two_out = ("Zastupitelstvo v pondělí rozhodlo, že obec prodá pozemek u řeky a peníze dá na opravu školy, do "
               "které chodí 120 dětí. Oprava začne v létě.")
    assert not any("sentence boundaries" in x for x in
                   s.validate(_rec(two, audience="children_10_12", may_split_sentences=False),
                              {"text": two_out.replace(". Oprava", ", oprava")}))
    p = PerspectiveTeacher(None)
    src = "Starosta řekl: „Most opravíme do zimy.“ Potom odešel domů a večer psal dopis sestře."
    ok = "Starosta řekl, že most opraví do zimy. Potom odešel domů a večer psal dopis sestře."
    assert p.validate(_rec(src, transformation="direct_to_indirect"), {"text": ok}) == []
    assert any("quotation marks" in x for x in p.validate(_rec(src, transformation="direct_to_indirect"),
                                                          {"text": src.replace("Potom", "Pak")}))
    assert any("words are kept" in x for x in p.validate(_rec(src, transformation="direct_to_indirect"),
                                                         {"text": "Představený obce oznámil plán opravy mostu."}))
    tyvy = "Přijď zítra, Petře, tvůj dopis jsi poslal pozdě."
    assert any("2nd person" in x for x in p.validate(_rec(tyvy, transformation="ty_to_vy"),
                                                     {"text": "Přijďte zítra, Petře, tvůj dopis jste poslal pozdě."}))
    assert p.validate(_rec(tyvy, transformation="ty_to_vy"), {"text": tyvy}) == []        # absent / unchanged
    assert PERSPECTIVE_CUES["direct_to_indirect"](src) and not PERSPECTIVE_CUES["indirect_to_direct"](src)
    assert PERSPECTIVE_CUES["indirect_to_direct"](ok)


def test_similarity_measures():
    a = "Obecní zastupitelstvo se sešlo k mimořádné schůzi."
    assert chrf(a, a) == 1.0 and chrf("Rada obce jednala výjimečně.", a) < 0.5
    assert word_overlap(a, a) == 1.0 and word_overlap(a, "Nic společného.") == 0.0
    assert odd_letters("yarışit", "text") == ["ı", "ş"] and odd_letters("Müller", "Müller") == []


def test_colloquial_forms():
    def t(form, lemma, upos, feats=""):
        return {"form": form, "lemma": lemma, "upos": upos,
                "feats": dict(x.split("=") for x in feats.split("|") if x)}
    assert colloquial_form(t("dobrý", "dobrý", "ADJ")) == "dobrej"
    assert colloquial_form(t("Nového", "nový", "ADJ")) == "Novýho"
    assert colloquial_form(t("malými", "malý", "ADJ")) == "malejma"
    assert colloquial_form(t("ženami", "žena", "NOUN", "Case=Ins|Number=Plur")) == "ženama"
    assert colloquial_form(t("jsem", "být", "AUX")) == "sem"
    assert colloquial_form(t("okno", "okno", "NOUN", "Case=Nom|Number=Sing")) == "vokno"
    assert colloquial_form(t("On", "on", "PRON")) == "Von"
    assert colloquial_form(t("Novák", "Novák", "PROPN")) is None
    assert colloquial_form(t("dobré", "dobrý", "ADJ", "NameType=Geo")) is None
    assert colloquial_form(t("je", "být", "AUX")) is None


def test_colloquial_injection_route(det_pool, tmp_path):  # noqa: F811
    spec = {"rw.register_transfer": {"n": 1, "route": "colloquial_injection", "sampler": "colloquial_forms",
                                     "generator": "standard_original", "length_words": [5, 40], "sentences": [1, 2],
                                     "unchanged_share": 0.0,
                                     "parameters": {"target_register": "standard_from_colloquial",
                                                    "keep_vocabulary": True}}}
    run, _, gen, recs = det_run(det_pool, tmp_path, spec)
    acc = accepted(recs, "rw.register_transfer")
    assert len(acc) == 1, gen
    r = acc[0]
    assert r["input"]["text"] != r["target"]["text"] and "nový" in r["input"]["text"].lower()
    assert r["parameters"] == {"target_register": "standard_from_colloquial", "keep_vocabulary": True}
    assert Presenter(CAT).example(r, seed=0, epoch=0) is not None


NOTES = {
    "ext.atomic_claims": {"n": 6, "sampler": "generic_text", "generator": "claims_teacher", "length_words": [40, 60],
                          "parameters": {"include_inferred": False, "structure": "claims", "claim_types": "all"}},
    "rw.expand_notes": {"n": 4, "from_task": "ext.atomic_claims", "sampler": "notes_from_claims",
                        "generator": "expand_notes_original",
                        "parameters": {"ordered": {"choice": {True: 1, False: 1}}}},
}


def test_notes_from_claims(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path, NOTES, ClaimsMock())
    notes = [r for r in recs if r["task_id"] == "rw.expand_notes"]
    assert notes and all(r["validation"]["status"] == "accepted" for r in notes)
    claims = {r["record_id"]: r for r in recs if r["task_id"] == "ext.atomic_claims"}
    for r in notes:
        up = claims[r["strata"]["from_record"]]
        assert r["target"]["text"] == up["input"]["text"] and "\n" not in r["target"]["text"]
        lines = r["input"]["notes"].split("\n")
        want = [f"- {c['claim']}" for c in up["target"]["annotation"]["claims"]]
        assert sorted(lines) == sorted(want)
        assert (lines == want) == r["parameters"]["ordered"]
        assert r["parameters"]["max_sentences"] == len(re.split(r"(?<=\.)\s+", up["input"]["text"].strip()))
        assert r["generation"]["upstream"]["record_id"] == up["record_id"]
    assert _check_and_present(run, pool, [r for r in recs if r["task_id"] == "rw.expand_notes"]) == len(notes)
    tampered = json.loads(json.dumps(notes[0]))
    tampered["input"]["notes"] = tampered["input"]["notes"] + "\n- Něco navíc."
    assert run.generators["rw.expand_notes"].validate(tampered, tampered["target"])
