"""Teacher generators of #34 (czech_gen/teacher_ext): real-OCR correction and flagging,
orthography normalization and shortening. Mock teachers only; every accepted record passes the
common validation and is presented by the #24 presenter."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.teacher_ext.ocr import numbered_lines, ocr_edits
from czech_gen.teacher_ext.orthography import OrthographyTeacher, edit_type, orthographic_edits
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_teacher_gen import Mock, _text_of, config

CAT = catmod.load()

OCR_ERRORS = {"zastupitelstvo": "zastnpitelstvo", "Starosta": "Staro sta", "rozpravě": "rozpravč",
              "knihovna": "kuihovna"}


def _ocr_text(k: int) -> str:
    text = gen_corpus._text(k)
    for good, bad in OCR_ERRORS.items():
        text = text.replace(good, bad)
    out = []
    for par in text.split("\n\n"):              # printed lines of about eight words
        ws = par.split(" ")
        out.append("\n".join(" ".join(ws[i:i + 8]) for i in range(0, len(ws), 8)))
    return "\n\n".join(out)


def _bratrsky(text: str) -> str:
    text = re.sub(r"\bv", "w", text)
    text = re.sub(r"\bV", "W", text)
    return re.sub(r"ou\b", "au", text)


_BASE_DOCUMENTS = gen_corpus.documents


def _documents():
    docs = _BASE_DOCUMENTS()
    for i in range(80, 86):                     # real OCR pages without a transcription
        d = gen_corpus._doc(i, "train", source="semant", period="1850-1899", year=1880, genre="periodical",
                            text_origin="ocr")
        d["text"] = _ocr_text(i)
        docs.append(d)
    for i in range(90, 94):                     # transcriptions in the older orthography
        d = gen_corpus._doc(i, "train", source="wikisource", period="1800-1849", year=1840, genre="periodical",
                            text_origin="transcription")
        d["text"] = _bratrsky(d["text"])
        docs.append(d)
    return docs


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_corpus, "documents", _documents)
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def _lines(req) -> list[str]:
    block = req["messages"][1]["content"].split("TEXT:\n", 1)[1].rsplit("\n\nJSON:", 1)[0]
    return [re.sub(r"^\[\d+\] ", "", x) for x in block.split("\n")]


def ocr_teacher(req, attempt):
    corr = []
    for n, line in enumerate(_lines(req), 1):
        for good, bad in OCR_ERRORS.items():
            if bad in line:
                corr.append({"line": n, "original": bad, "replacement": good})
    return json.dumps({"corrections": corr}, ensure_ascii=False)


def run_tasks(pool, tmp_path, tasks, respond, **over):
    run = Run(config(tasks, **over), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", send=Mock(respond))
        recs = list(st.records().values())
    return run, rep, recs


def _check_and_present(run, pool, recs):
    pres = Presenter(CAT)
    for r in recs:
        if r["validation"]["status"] != "accepted":
            continue
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["record_id"]
        assert pres.supported(r)
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and ex["messages"][0]["content"]


OCR_TASKS = {"corr.ocr_correct": {"n": 3, "route": "teacher", "sampler": "real_ocr_passage", "generator": "ocr_teacher",
                                  "length_words": [30, 120]},
             "corr.ocr_flag": {"n": 2, "route": "teacher", "sampler": "real_ocr_passage", "generator": "ocr_teacher",
                               "length_words": [30, 120]}}


def test_real_ocr_teacher_route(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, OCR_TASKS, ocr_teacher)
    assert rep["progress"] == {"corr.ocr_correct": {"accepted": 3}, "corr.ocr_flag": {"accepted": 2}}, rep
    for r in recs:
        g = r["generation"]
        assert g["method"] == "teacher" and g["route"] == "teacher"
        if r["task_id"] == "corr.ocr_correct":
            assert r["parameters"]["input_kind"] == "teacher" and "noise_level" not in r["parameters"]
        text, tgt = r["input"]["text"], r["target"]
        assert tgt["text"].count("\n") == text.count("\n")                      # layout kept
        for bad in OCR_ERRORS.values():
            assert bad not in tgt["text"]
        assert all(text[e["start"]:e["end"]] == e["original"] for e in tgt["edits"])
    _check_and_present(run, pool, recs)


def test_ocr_corrections_are_anchored_and_checked():
    text = "Obecní rada se usnesla, že nová škola bnde\notevřena bnde v září a škola bnde nová."
    lines, block = numbered_lines(text)
    assert block.startswith("[1] Obecní") and len(lines) == 2
    e, flags = ocr_edits(text, [{"line": 1, "original": "bnde", "replacement": "bude"}], None)
    assert not flags and e == [{"original": "bnde", "replacement": "bude", "start": 38, "end": 42}]
    with pytest.raises(Reject, match="occurs 2 times"):          # repeated in its line, no occurrence
        ocr_edits(text, [{"line": 2, "original": "bnde", "replacement": "bude"}], None)
    e, _ = ocr_edits(text, [{"line": 2, "original": "bnde", "replacement": "bude", "occurrence": 1}], None)
    assert e[0]["start"] == text.index("bnde v září")
    # heuristic doubts are diagnostics by default and reject only in the conservative route
    e, flags = ocr_edits(text, [{"line": 1, "original": "nová", "replacement": "nové"}], {"nová"})
    assert len(e) == 1 and any("word form of the lexicon" in f for f in flags)   # a real-word error is kept
    e, flags = ocr_edits(text, [{"line": 1, "original": "usnesla", "replacement": "rozhodla"}], None)
    assert len(e) == 1 and any("not a typical recognition error" in f for f in flags)
    with pytest.raises(Reject, match="not a typical recognition error"):
        ocr_edits(text, [{"line": 1, "original": "usnesla", "replacement": "rozhodla"}], None, strict=True)
    with pytest.raises(Reject, match="word form of the lexicon"):
        ocr_edits(text, [{"line": 1, "original": "nová", "replacement": "nové"}], {"nová"}, strict=True)
    with pytest.raises(Reject, match="not a word of line 1"):
        ocr_edits(text, [{"line": 1, "original": "otevřena", "replacement": "otevřena"}], None)
    with pytest.raises(Reject, match="one word"):
        ocr_edits(text, [{"line": 1, "original": "se usnesla že", "replacement": "se usnesla, že"}], None)
    # a wrongly split word is joined
    e, _ = ocr_edits("Staro sta oznámil", [{"line": 1, "original": "Staro sta", "replacement": "Starosta"}], None)
    assert e[0]["original"] == "Staro sta" and e[0]["replacement"] == "Starosta"


def _lexical_first(req, attempt):
    if attempt == 1:                            # a lexical change, which the heuristics doubt
        return json.dumps({"corrections": [{"line": 1, "original": _lines(req)[0].split()[0],
                                            "replacement": "Předseda"}]}, ensure_ascii=False)
    return ocr_teacher(req, attempt)


def test_ocr_doubted_corrections_are_diagnostics(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, {"corr.ocr_correct": OCR_TASKS["corr.ocr_correct"]}, _lexical_first)
    assert rep["progress"] == {"corr.ocr_correct": {"accepted": 3}}, rep
    assert all(r["generation"]["attempts"] == 1 for r in recs)
    assert all(any(n.startswith("diagnostic: ") for n in r["generation"]["notes"]) for r in recs)


def test_ocr_conservative_route_retries_doubted_corrections(pool, tmp_path):
    spec = {**OCR_TASKS["corr.ocr_correct"], "generator": "ocr_teacher_conservative"}
    run, rep, recs = run_tasks(pool, tmp_path, {"corr.ocr_correct": spec}, _lexical_first)
    assert rep["progress"] == {"corr.ocr_correct": {"accepted": 3}}, rep
    assert all(r["generation"]["attempts"] == 2 for r in recs)


# ----------------------------------------------------------------------------- orthography

def test_orthographic_classes():
    assert edit_type("Holomauci", "Holomouci") == "digraph"
    assert edit_type("gj", "j") is None                         # a letter lost, not spelling
    assert edit_type("wssecko", "všecko") == "digraph"
    assert edit_type("cjrkew", "církev") == "graph"
    assert edit_type("smi=", "smi-") == "graph"
    assert edit_type("Práwě", "Právě") == "graph"
    assert edit_type("kterau", "kterou") == "digraph"
    assert edit_type("gá", "já") == "graph"
    assert edit_type("bjti", "býti") == "graph"
    assert edit_type("wlast", "Vlast") == "graph"
    assert edit_type("praha", "Praha") == "capitalization"
    assert edit_type("analysa", "analýza") == "graph"
    assert edit_type("nejen", "ne jen") == "word_separation"
    assert edit_type("jest", "je") is None                      # a word form, not spelling
    assert edit_type("starosta", "předseda") is None
    edits, other, changed = orthographic_edits("W Holomauci jest „wlast“.", "V Holomouci je \"vlast\".")
    assert [(e["original"], e["replacement"], e["type"]) for e in edits] == \
        [("W", "V", "graph"), ("Holomauci", "Holomouci", "digraph"), ("jest", "je", "other"),
         ("„wlast“.", "„vlast“.", "graph")]
    assert other == [("jest", "je")] and changed == 4      # kept as the teacher gave it, typed other
    with pytest.raises(Reject, match="removed"):
        orthographic_edits("W Holomauci jest wlast.", "V Holomouci vlast.")


def test_orthography_split_and_merge():
    edits, other, _ = orthographic_edits("Ne gen on, ale wssecko ne=\nwěděli nic", "Nejen on, ale všecko ne-\nvěděli nic")
    assert [(e["original"], e["replacement"], e["type"]) for e in edits] == [
        ("Ne gen", "Nejen", "word_separation"), ("wssecko", "všecko", "digraph"), ("wěděli", "věděli", "graph")]
    assert not other
    edits, other, _ = orthographic_edits("nač to", "na č to")
    assert edits[0]["type"] == "word_separation"
    with pytest.raises(Reject, match="line break"):
        orthographic_edits("ne\ngen", "nejen")


def test_orthography_keeps_unchanged_names():
    src = "Pan Wagner přigel do Brussel s Johannem Strauss a widěl Hauptmanna."
    out = "Pan Wagner přijel do Brussel s Johannem Strauss a viděl Hauptmanna."
    edits, other, _ = orthographic_edits(src, out)
    assert [(e["original"], e["replacement"]) for e in edits] == [("přigel", "přijel"), ("widěl", "viděl")]
    assert not other
    rec = {"input": {"text": src}, "parameters": {"orthography": "bratrsky"}}
    gen = OrthographyTeacher(None)
    target = gen.parse(rec, out)
    assert target["text"] == out and gen.validate(rec, target) == []
    assert any("old spellings left: Wagner" in n for n in gen.take_notes())   # a diagnostic, not a gate


ORTHO = {"hist.orthography_normalize": {"n": 3, "sampler": "orthography_passage", "generator": "orthography_teacher",
                                        "length_words": [20, 200], "select": {"period": ["1800-1849"]}}}


def _normalize(text: str) -> str:
    return re.sub(r"au\b", "ou", re.sub(r"\bW", "V", re.sub(r"\bw", "v", text)))


def test_orthography_normalization(pool, tmp_path):
    def respond(req, attempt):
        return _normalize(_text_of(req))
    run, rep, recs = run_tasks(pool, tmp_path, ORTHO, respond)
    assert rep["progress"] == {"hist.orthography_normalize": {"accepted": 3}}, rep
    for r in recs:
        assert r["parameters"]["orthography"] == "bratrsky"
        assert r["target"]["text"] == _normalize(r["input"]["text"])
        assert {e["type"] for e in r["target"]["edits"]} <= {"graph", "digraph"}
    _check_and_present(run, pool, recs)


def test_orthography_word_changes_are_retried_then_excluded(pool, tmp_path):
    feedback = []

    def respond(req, attempt):              # the last word replaced by another word, also after the feedback
        if attempt > 1:
            feedback.append(req["messages"][-1]["content"])
        out = _normalize(_text_of(req)).rsplit(" ", 1)
        return out[0] + " slovíčko"
    spec = {**ORTHO["hist.orthography_normalize"], "generator": "orthography_teacher_conservative",
            "teacher": {"max_attempts": 2}}
    run, rep, recs = run_tasks(pool, tmp_path, {"hist.orthography_normalize": spec}, respond)
    assert rep["progress"] == {"hist.orthography_normalize": {"rejected": 3}}, rep
    for r in recs:                          # still changed after one retry: excluded, never a dropped edit
        assert r["generation"]["attempts"] == 2 and r["target"] is None
        assert "-> 'slovíčko" in " ".join(r["validation"]["problems"])
    assert len(feedback) == 3 and all("suspected changes of the word or its form" in f for f in feedback)


def test_orthography_general_route_keeps_unclassified_edits(pool, tmp_path):
    def respond(req, attempt):              # the last word replaced: kept, typed other, with a note
        out = _normalize(_text_of(req)).rsplit(" ", 1)
        return out[0] + " slovíčko"
    run, rep, recs = run_tasks(pool, tmp_path, ORTHO, respond)
    assert rep["progress"] == {"hist.orthography_normalize": {"accepted": 3}}, rep
    for r in recs:
        assert r["generation"]["attempts"] == 1 and r["target"]["text"].rstrip(".").endswith("slovíčko")
        assert r["target"]["edits"][-1]["type"] == "other"
        assert any(n.startswith("diagnostic: suspected lexical change") for n in r["generation"]["notes"])
    _check_and_present(run, pool, recs)


def test_orthography_retry_can_fix_the_word():
    from czech_gen.teacher_ext.orthography import ConservativeOrthographyTeacher
    gen = ConservativeOrthographyTeacher(None)
    src = "Starosta přigel do obce."
    rec = {"input": {"text": src}, "parameters": {"orthography": "bratrsky"}}
    with pytest.raises(Reject, match="'Starosta' -> 'Předseda'"):
        gen.parse(rec, "Předseda přijel do obce.")
    t = gen.parse(rec, "Starosta přijel do obce.")
    assert t["text"] == "Starosta přijel do obce." and gen.validate(rec, t) == []
    bad = {"text": "Předseda přigel do obce.", "edits": [{"original": "Starosta", "replacement": "Předseda",
                                                          "start": 0, "end": 8, "type": "other"}]}
    assert any("changes the word" in p for p in gen.validate(rec, bad))
    general = OrthographyTeacher(None)                       # the general route keeps it, with a note
    assert general.parse(rec, "Předseda přijel do obce.")["text"] == "Předseda přijel do obce."
    assert general.validate(rec, bad) == []


def test_orthography_rewrites_are_rejected(pool, tmp_path):
    def respond(req, attempt):              # mostly lexical changes
        return " ".join("slovo" for _ in _text_of(req).split())
    spec = {**ORTHO["hist.orthography_normalize"], "generator": "orthography_teacher_conservative"}
    run, rep, recs = run_tasks(pool, tmp_path, {"hist.orthography_normalize": spec}, respond,
                               teacher={"profile": "mock", "max_attempts": 1})
    assert rep["progress"] == {"hist.orthography_normalize": {"rejected": 3}}, rep
    assert "suspected changes of the word or its form" in " ".join(recs[0]["validation"]["problems"])


# ----------------------------------------------------------------------------- shortening

SHORTEN = {"rw.shorten": {"n": 3, "sampler": "shorten_passage", "generator": "shorten_teacher",
                          "length_words": [60, 300], "select": {"genre": ["encyclopedic"]}}}


def shorten_teacher(req, attempt):
    c = req["messages"][1]["content"]
    mx = int(re.search(r"at most (\d+) words", c).group(1))
    text = _text_of(req)
    if len(text.split()) <= mx:
        return text
    out = []
    for s in re.split(r"(?<=\.)\s+", text):
        if len(" ".join(out + [s]).split()) > mx:
            break
        out.append(s)
    return " ".join(out)


def test_shortening(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, SHORTEN, shorten_teacher)
    assert rep["progress"] == {"rw.shorten": {"accepted": 3}}, rep
    for r in recs:
        p = r["parameters"]
        assert "main_message" in p["keep"] and p["max_words"] in (30, 50, 80, 100, 150, 200)
        assert (p["max_words"] + 1) // 2 <= len(r["target"]["text"].split()) <= p["max_words"]
    _check_and_present(run, pool, recs)
    ex = Presenter(CAT).example(recs[0], seed=0, epoch=0)
    assert str(recs[0]["parameters"]["max_words"]) in ex["messages"][0]["content"]


def test_shortening_constraints(pool, tmp_path):
    gen = Run(config(SHORTEN), pool, CAT).generators["rw.shorten"]
    src = "V roce 1920 bylo v obci 312 obyvatel a 40 domů. " * 6
    rec = {"input": {"text": src}, "parameters": {"max_words": 30, "keep": ["main_message", "numbers"]}}
    assert gen.validate(rec, {"text": "V roce 1920 měla obec 312 obyvatel a 40 domů, jak text "
                                       "několikrát opakuje a znovu zdůrazňuje."}) == []
    probs = gen.validate(rec, {"text": "V roce 1921 měla obec 312 obyvatel."})
    assert any("missing: 1920, 40" in p for p in probs) and any("not in the text: 1921" in p for p in probs)
    assert any("at most 30" in p for p in gen.validate(rec, {"text": src}))
    short = {"input": {"text": "Knihovna bude v létě zavřená."}, "parameters": {"max_words": 30, "keep": ["main_message"]}}
    assert gen.validate(short, {"text": "Knihovna bude zavřená."})        # within the limit: unchanged
    assert gen.validate(short, {"text": "Knihovna bude v létě  zavřená."}) == []



def test_ocr_older_orthography_changes_are_flagged():
    text = "báby sypaly mauku za okna, aby\nsi pro nj přišla, gak se wěřilo, že gest."
    e, flags = ocr_edits(text, [{"line": 1, "original": "mauku", "replacement": "muku"}], None)
    assert len(e) == 1 and any("period spelling" in f for f in flags)
    with pytest.raises(Reject, match="period spelling"):
        ocr_edits(text, [{"line": 1, "original": "mauku", "replacement": "muku"}], None, strict=True)
    with pytest.raises(Reject, match="period spelling"):
        ocr_edits(text, [{"line": 2, "original": "nj", "replacement": "ni"}], None, strict=True)


def test_consonant_hacek_is_not_spelling():
    assert edit_type("Auřadu", "Ouradu") is None
    assert edit_type("byľo", "bylo") == "graph"
    assert edit_type("Přebýwáṡ", "Přebýváš") == "graph"
    assert edit_type("njžssým", "nižším") == "digraph"
    assert edit_type("Cžase", "Čase") == "digraph"
    assert edit_type("swýho", "svého") is None                 # another word form
    edits, dropped, _ = orthographic_edits("ta=\nkowau wěc", "ta-\nkovou věc")
    assert [(e["original"], e["replacement"]) for e in edits] == [("kowau", "kovou"), ("wěc", "věc")] and not dropped


def test_shortening_within_limit_needs_no_request(pool, tmp_path):
    calls = []

    def respond(req, attempt):
        calls.append(req)
        return shorten_teacher(req, attempt)
    spec = {**SHORTEN["rw.shorten"], "within_limit_share": 1.0}
    run, rep, recs = run_tasks(pool, tmp_path, {"rw.shorten": spec}, respond)
    assert recs and all(r["validation"]["status"] == "accepted" for r in recs), [r["validation"] for r in recs]
    for r in recs:
        assert len(r["input"]["text"].split()) <= r["parameters"]["max_words"]
        assert r["target"]["text"] == r["input"]["text"] and r["generation"]["attempts"] == 0
    assert not calls
    _check_and_present(run, pool, recs)
