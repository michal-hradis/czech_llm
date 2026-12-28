"""Translation tasks of #34 (czech_gen/teacher_ext/translation.py): constrained translation and the
Czech-original pivot for tr.align and tr.crosslingual_summary. Invented text, mock teacher."""

from __future__ import annotations

import json
import re

import pytest

import gen_corpus
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings
from czech_gen.run import Run
from czech_gen.teacher_ext import translation as T
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha
from test_teacher_gen import Mock, config

QUOTED = ["Starosta na schůzi řekl: „Most opravíme ještě letos.“ Zastupitelé s jeho návrhem souhlasili a "
          "schválili peníze na opravu. Práce začnou v květnu a skončí na podzim.",
          "Ředitelka školy napsala rodičům, že „výuka bude pokračovat podle rozvrhu“. Děti se vrátí do tříd "
          "v pondělí ráno a odpoledne budou mít volno."]
LINES = "Otevírací doba\nPondělí až pátek od devíti do pěti hodin odpoledne.\nSobota od devíti do dvanácti hodin.\n\n" \
        "Kontakt\nDotazy posílejte poštou na adresu obecního úřadu, odpovíme do týdne."


def _docs() -> list[dict]:
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    for i, t in enumerate(QUOTED * 6):
        d = gen_corpus._doc(700 + i, "train", source="wikipedia", period="2010+", year=2015, genre="encyclopedic",
                            text_origin="born_digital")
        d["text"] = t + "\n\n" + gen_corpus._text(i, n_pars=1, per_par=4)
        docs.append(_with_sha(d))
    for i in range(12):
        d = gen_corpus._doc(720 + i, "train", source="wikipedia", period="2010+", year=2015, genre="encyclopedic",
                            text_origin="born_digital")
        d["text"] = LINES.replace("pěti", ["pěti", "šesti", "čtyř", "sedmi"][i % 4]).replace("týdne", f"{i + 2} dnů")
        docs.append(_with_sha(d))
    return docs


@pytest.fixture
def pool():
    return SourcePool(_docs(), Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _block(req) -> str:
    content = req["messages"][-1]["content"]
    m = re.search(r"<<<\n(.*?)\n>>>", content, re.S)
    return m.group(1) if m else ""


def teacher(req, attempt):
    content = req["messages"][-1]["content"]
    text = _block(req)
    if content.startswith("Summarize the Czech text below in Czech"):
        if "exactly one sentence" in content:
            return "Obec opravila most a starosta svolal schůzi zastupitelstva."
        return "Obec opravila most. Starosta svolal schůzi zastupitelstva."
    if "Translate only the sentence between" in content:
        return json.dumps({"translation": "The mayor spoke about the new bridge."})
    if "[[Q1]]" in text:
        phs = re.findall(r"\[\[Q\d+\]\]", text)
        return "The mayor said " + " and ".join(phs) + ", and the council agreed."
    if "<b>" in text or "<i>" in text:
        out = "The council met on Monday"
        for t in T.tag_sequence(text):
            out += f" {t}" if t.startswith("</") else f" {t}word"
        return out.replace(" </", "</") + "."
    lines = text.split("\n")
    return "\n".join("" if not x.strip() else f"Line {k} of the text, which the council approved today." for k, x
                     in enumerate(lines, 1))


def _run(pool, tmp_path, tasks):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)                       # the derived tasks, from the accepted translations
        run.generate(st)
        run.teacher_run(st, out / "teacher2", send=mock)
        recs = list(st.records().values())
    return run, recs, mock


def _check(run, pool, recs, tid):
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    acc = [r for r in recs if r["task_id"] == tid and r["validation"]["status"] == "accepted"]
    for r in acc:
        gen = run.generators[tid]
        gen.records = {x["record_id"]: x for x in recs}
        assert check_record(r, pool, CAT, gen, run.expected_provenance()) == [], r["record_id"]
        assert any(why is None for why in applicable_renderings(r, CAT).values())
        for epoch in range(3):
            assert pres.example(r, seed=0, epoch=epoch) is not None, r["record_id"]
    return acc


PIVOT = {"tr.translate": {"n": 8, "sampler": "sentence_lines", "generator": "translate", "length_words": [30, 300],
                          "n_sentences": [3, 12], "parameters": {"direction": {"choice": {"cs-en": 1, "cs-de": 1}}}},
         "tr.align": {"n": 8, "from_task": "tr.translate", "sampler": "pivot_align", "generator": "pivot_alignment",
                      "parameters": {"allow_unaligned": {"choice": {True: 2, False: 1}}}},
         "tr.crosslingual_summary": {"n": 8, "from_task": "tr.translate", "sampler": "pivot_summary",
                                     "generator": "crosslingual_summary_teacher", "length_words": [50, 800],
                                     "parameters": {"length": {"choice": {"one_sentence": 1, "2-3_sentences": 1}}}}}


def test_pivot_tasks(pool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, PIVOT)
    tr = _check(run, pool, recs, "tr.translate")
    assert tr
    for r in tr:
        assert r["parameters"]["preserve"] == ["structure"]
        assert len(T.pivot_parts(r)[0]) == len([x for x in r["input"]["text"].split("\n") if x.strip()])
    al = _check(run, pool, recs, "tr.align")
    assert al
    for r in al:
        pairs = r["target"]["pairs"]
        assert {a for a, _ in pairs if a} == set(r["input"]["left"])
        assert {b for _, b in pairs if b} == set(r["input"]["right"])
        if not r["parameters"]["allow_unaligned"]:
            assert all(a and b for a, b in pairs)
        assert r["parameters"]["language_pair"] in ("en-cs", "de-cs")
    r = al[0]
    gen = run.generators["tr.align"]
    gen.records = {x["record_id"]: x for x in recs}
    assert gen.validate(r, {"pairs": r["target"]["pairs"][1:]})
    tampered = dict(r, input=dict(r["input"], right=dict(r["input"]["right"], A="Something else.")))
    assert gen.validate(tampered, r["target"])
    xs = _check(run, pool, recs, "tr.crosslingual_summary")
    assert xs
    for r in xs:
        assert r["parameters"]["mode"] == "summary" and r["parameters"]["source_language"] in ("en", "de")
        assert "Line 1 of the text" in r["input"]["text"] and "\n" not in r["input"]["text"].split("\n\n")[0]
    # the summary teacher sees the Czech original, never the translation
    sums = [c for c in mock.calls if c["messages"][-1]["content"].startswith("Summarize the Czech")]
    assert sums and all("Line 1 of the text" not in c["messages"][-1]["content"] for c in sums)


def test_reversed_translation(pool, tmp_path):
    """X -> cs from the cs -> X records of an earlier run: the translation is the input, the Czech
    original the target."""
    run, recs, _ = _run(pool, tmp_path, {"tr.translate": PIVOT["tr.translate"]})
    ups = {r["record_id"]: r for r in recs if r["validation"]["status"] == "accepted"}
    cfg = config({"tr.translate": {"n": 50, "from_task": "tr.translate", "sampler": "reverse_translation",
                                   "generator": "czech_original", "length_words": [10, 400]}})
    cfg["upstream_runs"] = ["run"]
    rev = Run(cfg, pool, CAT)
    with rev.open(tmp_path / "rev", "s") as st:
        rev.sample(st)
        rev.generate(st)
        out = [r for r in st.records().values()]
    assert len(out) == len(ups) > 0
    pres, gen = Presenter(CAT, load_spec(), {"default_share": 0.4}), rev.generators["tr.translate"]
    gen.records = ups
    for r in out:
        up = ups[r["strata"]["from_record"]]
        assert r["validation"]["status"] == "accepted", r["validation"]
        assert r["target"]["text"] == up["input"]["text"] and r["input"]["text"] == up["target"]["text"]
        assert r["parameters"]["direction"] in ("en-cs", "de-cs")
        assert check_record(r, pool, CAT, gen, rev.expected_provenance()) == []
        assert "češtin" in json.dumps(pres.example(r, seed=0, epoch=0), ensure_ascii=False) or \
            "česk" in json.dumps(pres.example(r, seed=0, epoch=0), ensure_ascii=False)
        assert gen.validate(r, {"text": "Něco jiného."})
        assert gen.validate(dict(r, input={"text": "Something else."}), r["target"])


def test_translation_left_in_czech_is_not_reversed():
    """#66: the copy check of ReverseTranslation was exact equality and had no Slovak check."""
    from czech_gen.teacher_ext.translation import left_in_czech
    cz = "Most byl dokončen roku 1402 a stavbu vedl Petr Parléř, který řídil i práce na katedrále."
    assert left_in_czech(cz, cz, "en") and left_in_czech(cz + " ", cz, "sk")
    assert "near copy" in left_in_czech(cz.replace("dokončen", "dokončený"), cz, "en")
    assert left_in_czech("The bridge was completed in 1402 and its construction was led by Petr Parléř, who "
                         "also directed the work on the cathedral.", cz, "en") is None
    sk = "Most bol dokončený v roku 1402 a stavbu viedol Peter Parler, ktorý riadil aj práce na katedrále."
    assert left_in_czech(sk, cz, "sk") is None
    assert "Czech words" in left_in_czech(sk.replace("riadil", "řídil").replace("práce", "práce, nicméně"), cz, "sk")
    assert "near copy" in left_in_czech(cz.replace("byl", "bol"), cz, "sk")
    assert left_in_czech(sk.replace("Peter Parler", "Petr Parléř z Dvořiště"), cz, "sk") is None   # names may keep ř


CONSTRAINED = {"tr.constrained_translate": {
    "n": 24, "sampler": "constrained_passage", "generator": "constrained_translate_teacher", "length_words": [8, 300],
    "parameters": {"constraint": {"choice": {"markup": 1, "layout_lines": 1, "translate_only_marked": 1,
                                             "keep_quotations_original": 1}},
                   "direction": {"choice": {"cs-en": 1, "cs-de": 1}}}}}


def test_constrained_translation(pool, tmp_path):
    run, recs, _ = _run(pool, tmp_path, CONSTRAINED)
    acc = _check(run, pool, recs, "tr.constrained_translate")
    kinds = {r["parameters"]["constraint"] for r in acc}
    assert kinds == {"markup", "layout_lines", "translate_only_marked", "keep_quotations_original"}, kinds
    for r in acc:
        src, out = r["input"]["text"], r["target"]["text"]
        c = r["parameters"]["constraint"]
        if c == "markup":
            assert T.tag_sequence(out) == T.tag_sequence(src) and T.tag_sequence(src)
        elif c == "layout_lines":
            assert out.count("\n") == src.count("\n")
        elif c == "translate_only_marked":
            pre, _, post = T.marked_part(src)
            assert out.startswith(pre) and out.endswith(post) and "The mayor spoke" in out
        else:
            assert all(q in out for q in re.findall(r"„[^“]+“", src))


def test_constraint_checks():
    assert T.tag_problems("a <b>b</b> c", "x <b>y</b> z") == []
    assert T.tag_problems("a <b>b</b> c", "x <i>y</i> z")
    assert T.tag_problems("a <b>b</b> c", "x <b> </b> z")
    assert T.layout_problems("a\nb\n\nc", "x\ny\n\nz") == []
    assert T.layout_problems("a\nb\n\nc", "x y\n\nz")
    text, quotes = T._placeholders("On řekl: „Ano.“ a ona „Ne.“")
    assert text == "On řekl: [[Q1]] a ona [[Q2]]" and quotes == ["„Ano.“", "„Ne.“"]
    assert T.marked_part("Ahoj. „Jak se máš?“ Dobře.") == ("Ahoj. „", "Jak se máš?", "“ Dobře.")
    with pytest.raises(Reject):
        T.marked_part("bez značek")


def test_pivot_pairs_and_units():
    lines = ["The mayor spoke, and the council listened carefully to him.", "It rained.", "They left."]
    cut = T._split_line(lines[0])
    assert lines[0][:cut] == "The mayor spoke," or cut is None
    units = [{"lines": [1], "part": None}, {"lines": [0], "part": 0, "cut": 16}, {"lines": [0], "part": 1, "cut": 16},
             {"lines": [2], "part": None}]
    assert T.unit_text(lines, units[1]) == "The mayor spoke,"
    assert T.unit_text(lines, units[2]) == "and the council listened carefully to him."
    # sentence 2 (index 1) left out on the Czech side: its unit A has no counterpart
    assert T.pivot_pairs([0, 2], units) == [["1", "B"], ["1", "C"], ["2", "D"], [None, "A"]]
    assert T.pivot_pairs([0, 1, 2], [{"lines": [0, 1], "part": None}]) == [["1", "A"], ["2", "A"], ["3", None]]
