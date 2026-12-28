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


# ----------------------------------------------------------------------------- keyphrases, keywords

KEYWORDS = {"ext.keyphrases": {"n": 3, "sampler": "generic_text", "generator": "keyphrase_teacher",
                               "length_words": [60, 300], "parameters": {"k": 3, "phrase_length": "both"}},
            "sum.keywords_generate": {"n": 3, "sampler": "generic_text", "generator": "keywords_teacher",
                                      "length_words": [60, 300], "parameters": {"n": 3, "kind": "keywords"}}}


def keyword_teacher(req, attempt):
    c = req["messages"][1]["content"]
    text = _text_of(req)
    if c.startswith("Select the"):
        got, seen = [], set()
        for w in re.findall(r"\w{8,}", text):                  # long words, distinct stems
            if w.lower()[:5] not in seen:
                seen.add(w.lower()[:5])
                got.append(w)
        return json.dumps({"keyphrases": got[:3]}, ensure_ascii=False)
    return json.dumps({"items": ["obecní samospráva", "venkov", "spolkový život"]}, ensure_ascii=False)


def test_keyphrases_and_keywords(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, KEYWORDS, keyword_teacher)
    assert rep["progress"] == {"ext.keyphrases": {"accepted": 3}, "sum.keywords_generate": {"accepted": 3}}, rep
    for r in recs:
        if r["task_id"] == "ext.keyphrases":
            t = r["target"]
            assert t["ranked"] and len(t["spans"]) == 3
            assert all(r["input"]["text"][s["start"]:s["end"]] == s["text"] for s in t["spans"])
    _check_and_present(run, pool, recs)


def test_keyphrase_and_keyword_checks():
    from czech_gen.teacher_ext.keywords import KeyphraseTeacher, KeywordsTeacher
    text = "Obecní zastupitelstvo schválilo opravu mostu. Most přes potok bude kamenný a obecní zastupitelstvo ho zaplatí."
    inst = {"input": {"text": text}, "parameters": {"k": 2, "phrase_length": "both"}}
    kp = KeyphraseTeacher(None)
    t = kp.parse(inst, json.dumps({"keyphrases": ["oprava mostu.", "Obecní zastupitelstvo"]}, ensure_ascii=False)
                 .replace("oprava mostu.", "opravu mostu."))
    assert [s["text"] for s in t["spans"]] == ["opravu mostu", "Obecní zastupitelstvo"] and t["ranked"]
    assert t["spans"][1]["start"] == 0                                         # first occurrence
    with pytest.raises(Reject, match="not written like this"):
        kp.parse(inst, json.dumps({"keyphrases": ["oprava mostu", "obecní zastupitelstvo"]}, ensure_ascii=False))
    with pytest.raises(Reject, match="exactly 2"):
        kp.parse(inst, json.dumps({"keyphrases": ["most"]}, ensure_ascii=False))
    with pytest.raises(Reject, match="listed twice"):
        kp.parse(inst, json.dumps({"keyphrases": ["Obecní zastupitelstvo", "obecní  zastupitelstvo"]}, ensure_ascii=False))
    kp.take_notes()
    kw = KeywordsTeacher(None)
    inst = {"input": {"text": text}, "parameters": {"n": 3, "kind": "topic_labels"}}
    with pytest.raises(Reject) as e:
        kw.parse(inst, json.dumps({"items": ["oprava mostu", "most, potok", "Oprava  mostu", "stavba"]}, ensure_ascii=False))
    msg = str(e.value)
    assert "exactly 3" in msg and "comma" in msg and "duplicate items: Oprava mostu" in msg
    # near-duplicates by prefix and generic words are diagnostics: different words can share a prefix
    kw.take_notes()
    t = kw.parse({"input": {"text": "Rada obce měla radost z informace."}, "parameters": {"n": 3, "kind": "keywords"}},
                 json.dumps({"items": ["rada obce", "radost", "informace"]}, ensure_ascii=False))
    notes = " ".join(kw.take_notes())
    assert t["items"] == ["rada obce", "radost", "informace"] and "generic item 'informace'" in notes


def test_keyphrase_across_a_line_break():
    from czech_gen.teacher_ext.keywords import KeyphraseTeacher
    text = "Obecní zastupitelstvo schválilo stavbu nového\nobecního vodovodu a opra-\nvu silnice."
    kp = KeyphraseTeacher(None)
    inst = {"input": {"text": text}, "parameters": {"k": 1, "phrase_length": "phrases"}}
    t = kp.parse(inst, json.dumps({"keyphrases": ["nového obecního vodovodu"]}, ensure_ascii=False))
    assert t["spans"][0]["text"] == "nového\nobecního vodovodu"      # wrapped text: the span keeps the break
    with pytest.raises(Reject, match="hyphenated"):
        kp.parse(inst, json.dumps({"keyphrases": ["opravu silnice"]}, ensure_ascii=False))
    from czech_tasks.render import NotDetermined, render
    with pytest.raises(NotDetermined):                                # one span per line cannot show it
        render("spans", "span_list", t, text)
    assert "nového\\nobecního" in render("spans", "json_records", t, text)


# ----------------------------------------------------------------------------- topic, custom categories

CLASSIFY = {"cls.topic": {"n": 3, "sampler": "topic_passage", "generator": "topic_teacher", "length_words": [40, 300],
                          "parameters": {"label_mode": "single", "label_source": "teacher",
                                         "definitions": "with_definitions", "label_set_size": 5}},
            "cls.custom_categories": {"n": 2, "sampler": "category_items", "generator": "categories_teacher",
                                      "length_words": [60, 900], "item_words": [5, 150],
                                      "parameters": {"multi_label": True, "definitions": "names_only",
                                                     "uncertain_label": "none", "n_items": 2}}}


def classify_teacher(req, attempt):
    c = req["messages"][1]["content"]
    labels = [x[2:].split(" (")[0] for x in c.split("\n") if x.startswith("- ") and not x.startswith("- Use")
              and not x.startswith("- Judge") and not x.startswith("- Decide") and not x.startswith('- "')]
    if c.startswith("Classify"):
        return json.dumps({"labels": [sorted(labels)[0]]}, ensure_ascii=False)
    n = len(re.findall(r"^\[\d+\]$", c, re.M))
    return json.dumps({"passages": {str(i): [sorted(labels)[0]] for i in range(1, n + 1)}}, ensure_ascii=False)


def test_topic_and_categories(pool, tmp_path, monkeypatch):
    from czech_gen.teacher_ext import classify
    monkeypatch.setattr(classify.CategoryItems, "GENRES", classify.CategoryItems.GENRES + ("fiction",))
    run, rep, recs = run_tasks(pool, tmp_path, CLASSIFY, classify_teacher)
    acc = {t: v.get("accepted", 0) for t, v in rep["progress"].items()}
    assert acc["cls.topic"] >= 1 and acc["cls.custom_categories"] >= 1, rep
    for r in recs:
        t = r.get("target")
        if r["task_id"] == "cls.topic" and t:
            assert t["label_set"][-1] == "jiné" and len(t["labels"]) == 1
            assert r["derived"] == [{"field": "label_set", "kind": "given", "rule": "topic_label_set"}]
        if r["task_id"] == "cls.custom_categories" and t:
            assert set(t["per_item"]) == set(r["input"]["items"]) and "jiné" in t["label_set"]
    _check_and_present(run, pool, recs)


def test_classify_checks():
    from czech_gen.teacher_ext.classify import CategoriesTeacher, TopicTeacher, label_names, topic_hits
    assert label_names("sport (zápasy, kluby), místní samospráva, jiné") == ["sport", "místní samospráva", "jiné"]
    assert topic_hits("Fotbalový zápas skončil, hráči a trenér slavili.")["sport"] == 4
    inst = {"input": {"text": "x", "label_set": "sport (zápasy, kluby), kultura, jiné"},
            "parameters": {"label_mode": "multi"}, "strata": {}}
    tt = TopicTeacher(None)
    assert list(tt.requests(inst)) == ["main"]                       # one call, no order agreement
    assert tt.parse(inst, '{"labels": ["Kultura", "sport (zápasy, kluby)"]}')["labels"] == ["sport", "kultura"]
    with pytest.raises(Reject, match="not in the label set"):
        tt.parse(inst, '{"labels": ["politika"]}')
    with pytest.raises(Reject, match="only alone"):
        tt.parse(inst, '{"labels": ["jiné", "sport"]}')
    single = {**inst, "parameters": {"label_mode": "single"}}
    with pytest.raises(Reject, match="exactly one"):
        tt.parse(single, '{"labels": ["sport", "kultura"]}')
    ct = CategoriesTeacher(None)
    ci = {"input": {"items": {"k1": "Zápas skončil.", "k2": "Přišel dopis."}, "categories": "sport, kultura"},
          "parameters": {"multi_label": False, "uncertain_label": "nelze rozhodnout"}, "sources": [{"genre": "news"}]}
    reqs = ct.requests(ci)
    prompt = reqs["main"]["messages"][1]["content"]
    assert list(reqs) == ["main"] and "[1]\nZápas skončil." in prompt and "[2]\nPřišel dopis." in prompt
    assert "news" not in prompt                                         # no hidden source genre
    t = ct.parse(ci, '{"passages": {"1": ["sport"], "2": ["nelze rozhodnout"]}}')
    assert t["per_item"] == {"k1": ["sport"], "k2": ["nelze rozhodnout"]} and t["label_set"][-2:] == ["jiné", "nelze rozhodnout"]
    with pytest.raises(Reject, match="missing: \\['2'\\]"):
        ct.parse(ci, '{"passages": {"1": ["sport"]}}')
    with pytest.raises(Reject, match="passage 2: exactly one"):
        ct.parse(ci, '{"passages": {"1": ["sport"], "2": ["sport", "kultura"]}}')


def test_categories_instructions_get_no_cross_record_demo():
    """The given category set fills {categories} through the generic input_placeholders, so such
    an instruction is input-dependent and never gets a demonstration from another record."""
    from pathlib import Path
    recs = [json.loads(x) for x in Path(__file__).with_name("fixtures").joinpath("present", "records.jsonl").open()]
    cats = [r for r in recs if r["task_id"] == "cls.custom_categories"]
    assert len(cats) >= 2
    demos = [{**cats[1], "record_id": "other", "sources": [{**cats[1]["sources"][0], "component": "elsewhere"}]}]
    pres = Presenter(CAT, config={"demo_share": 1.0})
    named = 0
    for epoch in range(12):
        ex = pres.example(cats[0], seed=0, epoch=epoch, demos=demos)
        if ex is None:
            continue
        if cats[0]["input"]["categories"] in ex["messages"][0]["content"].split("\n\n")[0]:
            named += 1
            assert len(ex["messages"]) == 2, "a demonstration with another record's categories"
    assert named
# ----------------------------------------------------------------------------- summaries

SUMMARIES = {"sum.extractive": {"n": 2, "sampler": "sentence_run", "generator": "extractive_teacher",
                                "length_words": [100, 800], "n_sentences": [6, 12], "parameters": {"k": 1}},
             "sum.title": {"n": 2, "sampler": "title_passage", "generator": "title_teacher",
                           "length_words": [40, 300], "parameters": {"kind": "title", "style": "neutral"}}}


def summary_teacher(req, attempt):
    c = req["messages"][-1]["content"]
    text = c.split("<<<\n", 1)[1].split("\n>>>", 1)[0]
    if c.startswith("Summarize"):
        return json.dumps({"summary": " ".join(text.split()[:12])}, ensure_ascii=False)
    return "Zpráva z obce"


def test_extractive_and_title(pool, tmp_path):
    run, rep, recs = run_tasks(pool, tmp_path, SUMMARIES, summary_teacher)
    acc = {t: v.get("accepted", 0) for t, v in rep["progress"].items()}
    assert acc.get("sum.extractive", 0) >= 1 and acc.get("sum.title", 0) >= 1, rep
    for r in recs:
        if r["task_id"] == "sum.extractive" and r.get("target"):
            assert r["target"]["selected"] == [next(iter(r["input"]["sentences"]))]   # the first sentence
            assert r["target"]["reference"] and r["target"]["oracle_score"] is not None
            from czech_gen import units
            doc = pool.get(r["sources"][0]["doc_id"])
            spans = [(x["start"], x["end"]) for x in r["sources"]]
            allspans = units.sentence_spans(doc["text"])
            i = allspans.index(spans[0])
            assert allspans[i:i + len(spans)] == spans                         # a contiguous run, none left out
    _check_and_present(run, pool, recs)


def test_summary_checks():
    from czech_gen.teacher_ext.summaries import StructuredTeacher, oracle, title_diagnostics, title_problems
    sents = {"a": "Vltava je nejdelší řeka v Česku.", "b": "Její jméno je germánského původu.",
             "c": "Pramení na Šumavě a u Mělníka se vlévá do Labe.", "d": "Vltava je nejdelší česká řeka."}
    sel, _ = oracle(sents, "Vltava je nejdelší řeka v Česku a vlévá se do Labe u Mělníka.", 2)
    assert sel == ["a", "c"]                                    # d overlaps a: a soft penalty
    assert oracle(sents, "Vltava.", 9)[0] == list(sents)        # never fewer than min(k, n)
    text = "Spolek obnovil činnost v roce 1919. Založen byl roku 1868. Dne 14. května 1885 otevřel knihovnu."
    assert title_problems("Dějiny spolku.", text, "title") == ["no final period in a title"]
    # capitalization, digits and a copied sentence are diagnostics, not gates
    assert title_problems("Spolek otevřel Knihovnu", text, "title") == []
    assert "capitalized, lower case in the text" in title_diagnostics("Spolek otevřel Knihovnu", text, "title")[0]
    assert title_problems("Spolek v roce 1920", text, "title") == []
    assert any("digit groups not in the text: 1920" in d for d in title_diagnostics("Spolek v roce 1920", text, "title"))
    assert title_problems("Spolek obnovil činnost v roce 1919", text, "title") == []
    # a label before the answer, unless the text is about such labels
    assert "no label" in title_problems("Nadpis: Dějiny spolku", text, "title")[0]
    about = "Nadpis článku má být krátký. Redakce proto zkracuje nadpisy."
    assert title_problems("Nadpis: jak ho psát", about, "title") == []
    st = StructuredTeacher(None)
    inst = {"input": {"text": text}, "parameters": {"mode": "timeline", "max_items": 5}}
    ev = [{"date_text": "v roce 1919", "date": "1919", "event": "obnovení činnosti"},
          {"date_text": "roku 1868", "date": "1868", "event": "založení spolku"},
          {"date_text": "14. května 1885", "date": "14. 5. 1885", "event": "otevření knihovny"}]
    t = st.parse(inst, json.dumps({"events": ev}, ensure_ascii=False))
    assert t["items"] == ["1868 – založení spolku", "14. 5. 1885 – otevření knihovny", "1919 – obnovení činnosti"]
    assert t["events"][1] == {"date_text": "14. května 1885", "start": text.index("14. května"),
                              "end": text.index("14. května") + 15, "date": "14. 5. 1885", "event": "otevření knihovny"}
    assert st.validate({"parameters": inst["parameters"]}, t) == []
    with pytest.raises(Reject, match="text writes 14. 5"):
        st.parse(inst, json.dumps({"events": [{**ev[2], "date": "14. 6. 1885"}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="use the year only"):                # no invented day and month
        st.parse(inst, json.dumps({"events": [{**ev[1], "date": "1. 1. 1868"}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="use D. M. YYYY"):                   # the written precision is kept
        st.parse(inst, json.dumps({"events": [{**ev[2], "date": "1885"}]}, ensure_ascii=False))
    with pytest.raises(Reject, match="not written like this"):
        st.parse(inst, json.dumps({"events": [{**ev[0], "date_text": "1920"}]}, ensure_ascii=False))
    assert st.parse(inst, '{"events": []}')["items"] == []
    # numeric dates by position, and calendar validity
    num = {"input": {"text": "Schůze se konala 3. 4. 1920 a další 30. 4. 1920."}, "parameters": inst["parameters"]}
    e1 = {"date_text": "3. 4. 1920", "date": "3. 4. 1920", "event": "schůze"}
    assert st.parse(num, json.dumps({"events": [e1]}, ensure_ascii=False))["items"] == ["3. 4. 1920 – schůze"]
    with pytest.raises(Reject, match="day 4 and month 3"):                # swapped day and month
        st.parse(num, json.dumps({"events": [{**e1, "date": "4. 3. 1920"}]}, ensure_ascii=False))
    rom = {"input": {"text": "Přednáška dne 16. XI. 1939 se nekonala."}, "parameters": inst["parameters"]}
    with pytest.raises(Reject, match="text writes 16. 11"):
        st.parse(rom, json.dumps({"events": [{"date_text": "16. XI. 1939", "date": "16. 9. 1939",
                                              "event": "přednáška"}]}, ensure_ascii=False))
    feb = {"input": {"text": "Výnos z 31. 2. 1920 platil."}, "parameters": inst["parameters"]}
    with pytest.raises(Reject, match="not a calendar date"):
        st.parse(feb, json.dumps({"events": [{"date_text": "31. 2. 1920", "date": "31. 2. 1920",
                                              "event": "výnos"}]}, ensure_ascii=False))
    # a feast-day date stays the teacher's normalization, with a diagnostic
    feast = {"input": {"text": "Na sv. Václava roku 1850 vyhořela fara."}, "parameters": inst["parameters"]}
    st.take_notes()
    t = st.parse(feast, json.dumps({"events": [{"date_text": "Na sv. Václava roku 1850", "date": "28. 9. 1850",
                                                "event": "požár fary"}]}, ensure_ascii=False))
    assert t["items"] == ["28. 9. 1850 – požár fary"] and any("normalized by the teacher" in n for n in st.take_notes())
    thesis = {"input": {"text": text}, "parameters": {"mode": "thesis", "max_items": 1}}
    with pytest.raises(Reject, match="exactly one"):
        st.parse(thesis, '{"items": ["a", "b"]}')
    assert st.parse(thesis, '{"items": []}')["items"] == []                # no thesis in a narrative text


def test_extractive_select_all_needs_no_request(pool, tmp_path):
    calls = []

    def respond(req, attempt):
        calls.append(req)
        return summary_teacher(req, attempt)
    spec = {**SUMMARIES["sum.extractive"], "parameters": {"k": 2}, "select_all_share": 1.0}
    run, rep, recs = run_tasks(pool, tmp_path, {"sum.extractive": spec}, respond)
    acc = [r for r in recs if r["validation"]["status"] == "accepted"]
    assert acc and not calls, rep
    for r in acc:
        assert r["target"]["selected"] == list(r["input"]["sentences"]) and len(r["input"]["sentences"]) == 2
    _check_and_present(run, pool, acc)


# ----------------------------------------------------------------------------- shorter follow-up (#138)

def _summary_record(pool, summary: str) -> dict:
    from czech_gen.schema import source_ref
    doc = next(d for d in pool._docs.values() if d["genre"] == "encyclopedic")
    span = (0, min(len(doc["text"]), 400))
    return {"record_id": "inst-sum@gen", "task_id": "sum.abstractive", "validation": {"status": "accepted"},
            "parameters": {"length": "2-3_sentences"}, "input": {"text": doc["text"][span[0]:span[1]]},
            "target": {"text": summary}, "sources": [source_ref(doc, span, "main", "text")],
            "generation": {"method": "teacher", "generator": "summary", "generator_version": "3", "model": "m",
                           "prompt_sha256": "p", "request_sha256": "r"}}


def test_followup_shorter_instance_is_the_summary_with_a_real_limit(pool):
    """#138: rw.shorten of an accepted summary, sourced by the summarized passage (role context),
    with a catalogue limit of 30-70 % of the summary; a summary too short for any limit is skipped."""
    from czech_gen.sample import SampleCtx
    from czech_gen.teacher_ext.shorten import FollowupShorter
    from czech_gen.validate import check_instance
    summary = " ".join(["Obecní zastupitelstvo schválilo rozpočet na příští rok a rozhodlo o opravě knihovny."] * 5)
    rec = _summary_record(pool, summary)
    ctx = SampleCtx(pool, CAT, 0, "smoke")
    task = CAT.task("rw.shorten")
    inst = FollowupShorter().make_derived(ctx, task, {"length_words": [60, 600]}, rec, {"cell": "all"})
    assert inst is not None and inst["input"]["text"] == summary
    n, p = len(summary.split()), inst["parameters"]
    assert 0.3 * n <= p["max_words"] <= 0.7 * n and p["keep"] == ["main_message"] and p["no_new_information"] is True
    assert inst["sources"][0]["role"] == "context" and inst["derived"][0]["record_id"] == rec["record_id"]
    assert check_instance(inst, pool, CAT) == []
    short = _summary_record(pool, "Zastupitelstvo schválilo rozpočet.")
    assert FollowupShorter().make_derived(ctx, task, {"length_words": [60, 600]}, short, {"cell": "all"}) is None


def test_shorter_followup_teacher_checks_containment():
    from czech_gen.teacher_ext.shorten import ShorterFollowupTeacher
    gen = ShorterFollowupTeacher.__new__(ShorterFollowupTeacher)
    gen._notes = []
    gen.note = lambda m: gen._notes.append(m)
    src = ("Obecní zastupitelstvo v Lipnici schválilo rozpočet na příští rok. Rozhodlo také o opravě knihovny "
           "a o nákupu nového hasičského vozu. Starosta Novák ocenil práci všech zastupitelů a poděkoval jim. "
           "Příští zasedání se uskuteční v březnu v sále místní sokolovny.")
    rec = {"input": {"text": src}, "parameters": {"max_words": 30, "keep": ["main_message"]}}
    ok = "Zastupitelstvo v Lipnici schválilo rozpočet na příští rok, opravu knihovny a nákup nového hasičského vozu."
    assert gen.validate(rec, {"text": ok}) == []
    bad = "Zastupitelstvo v Brně schválilo rozpočet na příští rok a výstavbu nového koupaliště pro děti."
    probs = gen.validate(rec, {"text": bad})
    assert any("not in the text" in p for p in probs), probs
