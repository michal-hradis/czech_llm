"""Deterministic and annotation-based generators (#22): known targets, no-change cases,
reproducible corruption, validation of malformed targets, rendering."""

from __future__ import annotations

import hashlib
import json
import random
import re

import pytest

import gen_corpus
from czech_bench import corrupt
from czech_bench.text import has_year, words
from czech_gen import registry, transforms
from czech_gen.det import TASKS, correction, morphology, ud
from czech_gen.det.common import apply_edits, char_edits, check_text_edit
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.schema import make_instance
from czech_gen.store import read_records
from czech_gen.validate import check_instance, check_record
from czech_tasks import catalogue as catmod

CAT = catmod.load()

# ----------------------------------------------------------------------------- a small UD treebank

UD_SENTS = [
    ("s1", "Zastupitelé včera schválili nové obecní vyhlášky.", [
        ("Zastupitelé", "zastupitel", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur"),
        ("včera", "včera", "ADV", "_"),
        ("schválili", "schválit", "VERB", "Aspect=Perf|Gender=Masc|Number=Plur|Tense=Past|VerbForm=Part|Voice=Act"),
        ("nové", "nový", "ADJ", "Case=Acc|Degree=Pos|Gender=Fem|Number=Plur|Polarity=Pos"),
        ("obecní", "obecní", "ADJ", "Case=Acc|Degree=Pos|Gender=Fem|Number=Plur|Polarity=Pos"),
        ("vyhlášky", "vyhláška", "NOUN", "Case=Acc|Gender=Fem|Number=Plur"),
        (".", ".", "PUNCT", "_")]),
    ("s2", "Starosta je podepsal v pondělí ráno.", [
        ("Starosta", "starosta", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Sing"),
        ("je", "on", "PRON", "Case=Acc|Number=Plur|Person=3|PronType=Prs"),
        ("podepsal", "podepsat", "VERB", "Aspect=Perf|Gender=Masc|Number=Sing|Tense=Past|VerbForm=Part|Voice=Act"),
        ("v", "v", "ADP", "_"),
        ("pondělí", "pondělí", "NOUN", "Case=Acc|Gender=Neut|Number=Sing"),
        ("ráno", "ráno", "ADV", "_"),
        (".", ".", "PUNCT", "_")]),
    ("s3", "Nové vyhlášky budou platit od ledna.", [
        ("Nové", "nový", "ADJ", "Case=Nom|Degree=Pos|Gender=Fem|Number=Plur|Polarity=Pos"),
        ("vyhlášky", "vyhláška", "NOUN", "Case=Nom|Gender=Fem|Number=Plur"),
        ("budou", "být", "AUX", "Mood=Ind|Number=Plur|Person=3|Tense=Fut|VerbForm=Fin|Voice=Act"),
        ("platit", "platit", "VERB", "Aspect=Imp|VerbForm=Inf|Voice=Act"),
        ("od", "od", "ADP", "_"),
        ("ledna", "leden", "NOUN", "Animacy=Inan|Case=Gen|Gender=Masc|Number=Sing"),
        (".", ".", "PUNCT", "_")]),
    ("s4", "Obecní rada zároveň požádala okresní úřad o příspěvek na opravu silnice.", [
        ("Obecní", "obecní", "ADJ", "Case=Nom|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos"),
        ("rada", "rada", "NOUN", "Case=Nom|Gender=Fem|Number=Sing"),
        ("zároveň", "zároveň", "ADV", "_"),
        ("požádala", "požádat", "VERB", "Aspect=Perf|Gender=Fem|Number=Sing|Tense=Past|VerbForm=Part|Voice=Act"),
        ("okresní", "okresní", "ADJ", "Animacy=Inan|Case=Acc|Degree=Pos|Gender=Masc|Number=Sing|Polarity=Pos"),
        ("úřad", "úřad", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"),
        ("o", "o", "ADP", "_"),
        ("příspěvek", "příspěvek", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"),
        ("na", "na", "ADP", "_"),
        ("opravu", "oprava", "NOUN", "Case=Acc|Gender=Fem|Number=Sing"),
        ("silnice", "silnice", "NOUN", "Case=Gen|Gender=Fem|Number=Sing"),
        (".", ".", "PUNCT", "_")]),
]


def _conllu() -> str:
    out = ["# newdoc id = t01", "# newpar"]
    for k, (sid, text, toks) in enumerate(UD_SENTS):
        if k == 2:
            out.append("# newpar")
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t0\t_\t_\t_" for i, (f, lem, u, feats) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def _with_sha(d: dict) -> dict:
    d["text_sha1"] = hashlib.sha1(d["text"].encode()).hexdigest()
    d["n_chars"] = len(d["text"])
    return d


def ud_doc() -> dict:
    text = f"{UD_SENTS[0][1]} {UD_SENTS[1][1]}\n\n{UD_SENTS[2][1]} {UD_SENTS[3][1]}"
    d = gen_corpus._doc(80, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Test", "file": "cs_test-ud-train.conllu",
                                     "sent_ids": ["s1", "s2", "s3", "s4"]}})
    return _with_sha(d)


# ----------------------------------------------------------------------------- a real OCR page and its transcription

CLEAN = [
    "Obecní zastupitelstvo se usneslo, že nová škola bude postavena na návsi vedle kostela.",
    "Náklad na stavbu uhradí obec z obecní pokladny a z příspěvku okresního výboru.",
    "Stavbu provede zednický mistr Josef Říha z Chrudimě podle schválených plánů.",
    "Starosta oznámil, že stavba začne na jaře a bude dokončena do konce roku.",
]


def ocr_pair() -> tuple[dict, dict]:
    transcription = " ".join(CLEAN)
    ocr = ("Obecní zastupitelstyo se usneslo, že nová škola bude posta-\n"
           "vena na návsi vedle kostela. Náklad na stavbu uhradí obec\n"
           "z obecní pokladny a z příspěvku okresního výboru. Stavbu pro-\n"
           "vede zednický mistr Josef Říha z Chrudimě podle schválenyeh\n"
           "plánů. Starosta oznámil, že stavba začne na jaře a bude do-\n"
           "končena do konce roku.")
    t = gen_corpus._doc(90, "train", period="1900-1944", year=1905, genre="periodical", text_origin="transcription")
    t["text"] = transcription
    o = gen_corpus._doc(91, "train", source="semant", period="1900-1944", year=1905, genre="periodical",
                        text_origin="ocr", dedup={"near_duplicates": [], "overlaps": [t["id"]]})
    o["text"] = ocr
    return _with_sha(o), _with_sha(t)


@pytest.fixture
def det_pool(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Test"
    tb.mkdir(parents=True)
    (tb / "cs_test-ud-train.conllu").write_text(_conllu(), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    morphology._FORM_FEATS.clear()
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    docs += [ud_doc(), *ocr_pair()]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def config(tasks: dict, seed: int = 0) -> dict:
    return {"name": "det-test", "mode": "smoke", "dataset_version": "vtest", "seed": seed, "tasks": tasks}


def task(tid: str, n: int, **over) -> dict:
    s, g = TASKS[tid]
    return {tid: {"n": n, "sampler": s, "generator": g, **over}}


def run_tasks(pool, tmp_path, tasks: dict, seed: int = 0, name: str = "run"):
    run = Run(config(tasks, seed), pool, CAT)
    with run.open(tmp_path / name, "test") as st:
        sample = run.sample(st)
        gen = run.generate(st)
    return run, sample, gen, read_records(tmp_path / name)


def accepted(recs: dict, tid: str) -> list[dict]:
    return [r for r in recs.values() if r["task_id"] == tid and r["validation"]["status"] == "accepted"]


# ----------------------------------------------------------------------------- transforms and edits

def test_transforms_are_deterministic_and_keep_tokens():
    text = "Podle iDNES.cz měl 3,5 milionu, tj. více než loni. Řekl: „Ano, přijdu.“"
    assert transforms.apply("remove_punctuation", text, {"scope": "commas_only"}) == \
        "Podle iDNES.cz měl 3,5 milionu tj. více než loni. Řekl: „Ano přijdu.“"
    assert transforms.apply("remove_punctuation", text, {"scope": "punctuation_and_case"}) == \
        "podle idnes.cz měl 3,5 milionu tj více než loni řekl ano přijdu"
    p = {"cer": 0.05, "seed": 7}
    assert transforms.apply("ocr_noise", text, p) == transforms.apply("ocr_noise", text, p)
    assert transforms.apply("replace_spans", "abc def ghi", {"edits": [[4, 7, "DEF", "typo"]]}) == "abc DEF ghi"
    assert transforms.apply("mask_gaps", "a b c d", {"gaps": [[2, 3], [6, 7]], "numbered": True}) == \
        "a [DOPLŇ 1] c [DOPLŇ 2]"
    assert transforms.apply("gap_markers", "A. B. C.", {"units": [[0, 2], [3, 5], [6, 8]], "removed": 1}) == \
        "[1] A. [2] C. [3]"
    with pytest.raises(ValueError):
        transforms.apply("replace_spans", "abc", {"edits": [[0, 2, "x"], [1, 3, "y"]]})


def test_char_edits_reproduce_any_layout_change():
    pars = [" ".join(s for s in gen_corpus.SENTENCES[k:k + 4]) for k in (0, 5, 10)]
    clean = "\n\n".join(pars)
    for seed in range(60):
        rng = random.Random(seed)
        noisy = corrupt.reflow(pars, rng.randint(18, 60), rng, rng.randint(0, 3))
        for src, tgt in ((noisy, clean), (clean, noisy), (corrupt.ocr_noise(clean, 0.08, rng), clean)):
            edits = char_edits(src, tgt)
            assert apply_edits(src, edits) == tgt
            assert check_text_edit(src, {"text": tgt, "edits": edits}) == []
    assert char_edits(clean, clean) == []


def test_restore_edits_keep_known_targets_exact_over_whitespace():
    """#66 (pilot finding 10): word-level edits dropped whitespace differences between unchanged
    words, so the edits did not give the target; restore_edits falls back to the character
    alignment, and punctuation targets collapse spaces as the removal does."""
    from czech_gen.det.common import restore_edits
    from czech_gen.det.correction import punctuation_target
    from czech_gen.transforms import remove_punctuation_t
    for src, tgt in (("píseň poslední a\nstranou kladu", "píseň poslední\na stranou kladu"),
                     ("jsou hekatomby koz a turů", "jsou hekatomby\nkoz a turů"),
                     ("ste nevykřikl?“ „Proč", "ste nevykřikl?“\n\n„Proč"),
                     ("jsem mluvil a ona", "jsem mluvil a ona")):
        edits = restore_edits(src, tgt)
        assert apply_edits(src, edits) == tgt and check_text_edit(src, {"text": tgt, "edits": edits}) == []
    assert restore_edits("kos byl kos", "kos byl pes") == corrupt.word_edits("kos byl kos", "kos byl pes")
    for original in ("Žije v ní  obyvatel. Název je starý, jak víme.", "Děj opery,    \nRoberto je zde. Pak odejde."):
        for scope in ("all_punctuation", "punctuation_and_case"):
            inp = remove_punctuation_t(original, scope)
            tgt = punctuation_target(original, inp, scope)
            assert "  " not in tgt and remove_punctuation_t(tgt, scope) == inp
            edits = restore_edits(inp, tgt)
            assert apply_edits(inp, edits) == tgt
            assert all(e["original"].strip() and e["replacement"].strip() for e in edits)   # no whitespace-only edit
    assert punctuation_target("a  b.", "a  b.", "all_punctuation") == "a  b."     # unchanged record: the source
    assert punctuation_target("a  b, c.", "a  b c.", "commas_only") == "a  b, c."


def test_punctuation_removal_that_glues_words_is_not_sampled(det_pool, tmp_path):
    from czech_gen.det.correction import _word_projection
    from czech_gen.transforms import remove_punctuation_t
    for text in ("Složitost je O(n) v nejhorším případě.", "Výkon 95 kW(129 k) stačí."):
        assert _word_projection(remove_punctuation_t(text, "all_punctuation")) != _word_projection(text)
    _, _, _, recs = run_tasks(det_pool, tmp_path, task("corr.punctuation_restore", 6, length_words=[20, 150],
                                                         unchanged_share=0.0))
    assert accepted(recs, "corr.punctuation_restore")
    for r in accepted(recs, "corr.punctuation_restore"):
        assert _word_projection(r["input"]["text"]) == _word_projection(r["target"]["text"])


def test_aligned_ocr_target_explains_only_ocr_errors():
    o, t = ocr_pair()
    lex = {w.lower() for w in t["text"].replace(",", " ").replace(".", " ").split()}
    target, st = correction.aligned_target(o["text"], t["text"], lex)
    assert [(e["original"], e["replacement"]) for e in target["edits"]] == \
        [("zastupitelstyo", "zastupitelstvo"), ("schválenyeh", "schválených")]
    assert "posta-\nvena" in target["text"] and st["noise_level"] == "light"   # layout kept
    # an edition spelling, a known word and missing words are not OCR errors
    with pytest.raises(Reject, match="not an explainable"):
        correction.aligned_target("Wše bude dobré.", "Vše bude dobré.")
    with pytest.raises(Reject, match="known word"):
        correction.aligned_target("Bude ve Vídni.", "Bude ve Vídní.", {"bude", "ve", "vídni", "vídní"})
    with pytest.raises(Reject, match="whole words"):
        correction.aligned_target("Bude to dobré.", "Bude to velmi dobré a krásné.")
    # free ends: a passage starting inside a word
    target, _ = correction.aligned_target("me domů.", "Pak jedeme domů.")
    assert target["edits"] == []


# ----------------------------------------------------------------------------- every task end to end

ALL = {**task("corr.diacritics_restore", 4, length_words=[20, 120],
              parameters={"removal": {"choice": {"full": 1, "partial": 1}}}),
       **task("corr.whitespace_hyphenation", 4, length_words=[30, 200], unchanged_share=0.0),
       **task("corr.spelling_correct", 3, length_words=[20, 150],
              parameters={"n_errors": {"choice": {2: 1, 3: 1}}}),
       **task("corr.punctuation_restore", 3, length_words=[20, 150], unchanged_share=0.0),
       **task("corr.ocr_correct", 4, length_words=[30, 200],
              parameters={"noise_level": {"choice": {"light": 1, "medium": 1}}},
              mixture={"by": "text_origin", "weights": {"ocr": 1, "transcription": 3}}),
       **task("corr.ocr_flag", 2, length_words=[30, 200], noise_levels={"light": 1}),
       **task("seg.reorder", 4, parameters={"unit": {"choice": {"sentence": 1, "paragraph": 1}},
                                             "n_items": {"choice": {3: 1, 4: 1}}}),
       **task("seg.split", 4, length_words=[20, 200], n_segments=[2, 3],
              parameters={"unit": {"choice": {"paragraph": 1}}}),
       **task("seg.intruder", 4, n_items=[3, 4], parameters={"may_be_none": False}),
       **task("seg.insertion_point", 4, n_sentences=[3, 4]),
       **task("gen.infill", 4, length_words=[30, 250],
              parameters={"gap_unit": {"choice": {"word": 1, "sentence": 1}}, "n_gaps": {"choice": {1: 1, 2: 1}}}),
       **task("cls.period_estimate", 4, length_words=[30, 200],
              parameters={"granularity": {"choice": {"period": 1, "coarse": 1}}}),
       **task("morph.lemmatize", 1, length_words=[5, 60]),
       **task("morph.pos_tag", 1, length_words=[5, 60], parameters={"mode": "selected"}),
       **task("morph.feature_identify", 1, length_words=[4, 40], sentences=[1, 1])}


def test_every_task_gives_valid_records(det_pool, tmp_path):
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, ALL)
    for tid in ALL:
        assert sample[tid]["invalid"] == 0, (tid, sample[tid])
        acc = accepted(recs, tid)
        assert acc, (tid, sample[tid], gen.get(tid))
        assert gen[tid].get("rejected", 0) == 0, (tid, [r["validation"] for r in recs.values()
                                                       if r["task_id"] == tid and r["validation"]["status"] != "accepted"])
        for r in acc:
            assert check_record(r, det_pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
            assert CAT.task(tid)["representations"]["default"] in ok
            for k in ok:
                assert render_target(r, k, CAT).strip() or k in ("lemmatized_text",), (tid, k)
    # the record carries its generator and tools (algorithm / annotation version)
    r = accepted(recs, "morph.lemmatize")[0]
    assert r["generation"]["method"] == "annotation" and r["generation"]["tools"]["ud_czech"]


def test_records_are_reproducible(det_pool, tmp_path):
    *_, a = run_tasks(det_pool, tmp_path, ALL, name="a")
    *_, b = run_tasks(det_pool, tmp_path, ALL, name="b")
    key = lambda recs: {k: (r["input"], r["target"]) for k, r in recs.items()}     # noqa: E731
    assert key(a) == key(b)
    *_, c = run_tasks(det_pool, tmp_path, ALL, seed=5, name="c")
    assert key(c) != key(a)


# ----------------------------------------------------------------------------- known targets

def test_known_targets(det_pool, tmp_path):
    _, _, _, recs = run_tasks(det_pool, tmp_path, ALL)
    docs = {d["id"]: d for d in det_pool.docs()}

    def original(r, field="text"):
        s = next(s for s in r["sources"] if s["field"] == field)
        return docs[s["doc_id"]]["text"][s["start"]:s["end"]]

    for tid in ("corr.diacritics_restore", "corr.whitespace_hyphenation", "corr.spelling_correct",
                "corr.punctuation_restore"):
        for r in accepted(recs, tid):
            assert r["target"]["text"] == original(r)
            assert apply_edits(r["input"]["text"], r["target"]["edits"]) == original(r)
    for r in accepted(recs, "corr.spelling_correct"):
        assert len(r["target"]["edits"]) == r["parameters"]["n_errors"]
        assert all(e["type"] in correction.EDIT_TYPES for e in r["target"]["edits"])
    aligned = [r for r in accepted(recs, "corr.ocr_correct") if r["parameters"]["input_kind"] == "aligned_real"]
    assert aligned and aligned[0]["sources"][1]["role"] == "reference"
    for r in accepted(recs, "seg.reorder"):
        starts = {s["field"].split(".")[1]: s["start"] for s in r["sources"]}
        assert r["target"]["order"] == sorted(starts, key=starts.get) != list(r["input"]["items"])
    for r in accepted(recs, "seg.intruder"):
        dis = [s["field"].split(".")[1] for s in r["sources"] if s["role"] == "distractor"]
        assert r["target"]["selected"] == dis and dis[0] != list(r["input"]["items"])[0]
        host = next(s for s in r["sources"] if s["role"] == "main")
        intr = next(s for s in r["sources"] if s["role"] == "distractor")
        assert intr["component"] != host["component"] and intr["period"] == host["period"]
    for r in accepted(recs, "seg.insertion_point"):
        k = r["target"]["position"]
        assert f"[{k}]" in r["input"]["text"] and r["input"]["sentence"] == original(r, "sentence")
        assert r["input"]["sentence"] not in r["input"]["text"]
    for r in accepted(recs, "seg.split"):
        assert " ".join(r["target"]["segments"]) == r["input"]["text"]
    for r in accepted(recs, "gen.infill"):
        if r["parameters"]["n_gaps"] == 1 and r["parameters"]["output_scope"] == "gap_only":
            assert r["input"]["text"].replace("[DOPLŇ]", r["target"]["text"]) == original(r)
    for r in accepted(recs, "cls.period_estimate"):
        doc = docs[r["sources"][0]["doc_id"]]
        exp = {"period": {"1850-1899": "1850–1899", "2010+": "od roku 2010"}.get(doc["period"]),
               "coarse": "1850–1944" if doc["year"] < 1945 else "od roku 1990"}[r["parameters"]["granularity"]]
        assert r["target"]["labels"] == [exp]
        if r["parameters"]["years_masked"]:
            assert not has_year(r["input"]["text"])


def test_ud_targets_are_the_treebank_annotation(det_pool, tmp_path):
    tasks = {**task("morph.lemmatize", 1, length_words=[5, 60], sentences=[2, 2],
                    parameters={"mode": "all_words", "lemma_convention": "ud"}),
             **task("morph.feature_identify", 1, length_words=[4, 40], sentences=[1, 1], all_share=0.0),
             **task("seg.split", 1, length_words=[20, 60], n_segments=[3, 3], single_share=0.0,
                    parameters={"unit": "sentence"})}
    _, _, _, recs = run_tasks(det_pool, tmp_path, tasks)
    lem = accepted(recs, "morph.lemmatize")[0]
    gold = {f: lemma for _, _, toks in UD_SENTS for f, lemma, _, _ in toks}
    assert all(t["lemma"] == gold[t["form"]] for t in lem["target"]["tokens"])
    assert render_target(lem).startswith("zastupitel včera schválit nový obecní vyhláška.")
    fi = accepted(recs, "morph.feature_identify")[0]
    sel = fi["target"]["tokens"][fi["target"]["selected"][0]]
    assert sel["form"] == fi["input"]["word"] and list(sel["feats"]) == fi["parameters"]["features"]
    sp = accepted(recs, "seg.split")[0]
    assert sp["target"]["segments"] == [x[1] for x in UD_SENTS[1:4]]          # s1-s3 has 18 words only


# ----------------------------------------------------------------------------- no-change / empty cases

def test_no_change_and_empty_cases(det_pool, tmp_path):
    tasks = {**task("corr.diacritics_restore", 2, length_words=[20, 120], parameters={"removal": "none"}),
             **task("corr.spelling_correct", 2, length_words=[20, 150], parameters={"n_errors": 0}),
             **task("corr.ocr_correct", 2, length_words=[30, 200], parameters={"noise_level": "clean"},
                    select={"text_origin": ["transcription"]}),
             **task("corr.whitespace_hyphenation", 2, length_words=[30, 200], unchanged_share=1.0),
             **task("seg.intruder", 2, n_items=[3, 4], parameters={"may_be_none": True}, none_share=1.0),
             **task("seg.insertion_point", 2, n_sentences=[3, 4], parameters={"may_be_none": True}, none_share=1.0)}
    _, _, _, recs = run_tasks(det_pool, tmp_path, tasks)
    for tid in ("corr.diacritics_restore", "corr.spelling_correct", "corr.ocr_correct", "corr.whitespace_hyphenation"):
        rs = accepted(recs, tid)
        assert rs and all(r["target"]["edits"] == [] and r["target"]["text"] == r["input"]["text"] for r in rs), tid
        assert all(not r["derived"] for r in rs)
    for r in accepted(recs, "corr.diacritics_restore"):
        assert render_target(r, "unchanged_marker", CAT) == "BEZ ZMĚN"
    for tid in ("seg.intruder", "seg.insertion_point"):
        rs = accepted(recs, tid)
        assert rs and all(r["target"]["selected"] == [] for r in rs), tid
        assert render_target(rs[0], "ids", CAT) == "Žádný"
    ins = accepted(recs, "seg.insertion_point")[0]
    assert next(s for s in ins["sources"] if s["field"] == "sentence")["role"] == "distractor"


# ----------------------------------------------------------------------------- malformed targets and inputs

def test_malformed_targets_and_inputs_are_rejected(det_pool, tmp_path):
    run, _, _, recs = run_tasks(det_pool, tmp_path, ALL)
    prov = run.expected_provenance()

    def problems(r, tid):
        return check_record(r, det_pool, CAT, run.generators[tid], prov)

    r = accepted(recs, "corr.spelling_correct")[0]
    bad = json.loads(json.dumps(r))
    bad["target"]["edits"][0]["replacement"] += "x"
    assert any("edits" in p for p in problems(bad, "corr.spelling_correct"))
    bad = json.loads(json.dumps(r))
    bad["target"]["edits"][0]["type"] = "grammar"
    assert any("inventory" in p for p in problems(bad, "corr.spelling_correct"))
    r = accepted(recs, "seg.reorder")[0]
    bad = json.loads(json.dumps(r))
    bad["target"]["order"] = bad["target"]["order"][:-1]
    assert problems(bad, "seg.reorder")
    r = accepted(recs, "corr.diacritics_restore")[0]
    bad = json.loads(json.dumps(r))
    bad["target"]["text"] = bad["target"]["text"].replace("a", "o", 1)
    assert problems(bad, "corr.diacritics_restore")
    # an edited input no longer matches its recorded transform
    bad = json.loads(json.dumps(r))
    bad["input"]["text"] = bad["input"]["text"][:-1]
    assert any("transform" in p or "instance_id" in p for p in check_instance(bad, det_pool, CAT))
    r = accepted(recs, "cls.period_estimate")[0]
    bad = json.loads(json.dumps(r))
    bad["input"]["label_set"] = "staré, nové"
    assert problems(bad, "cls.period_estimate")
    # an input text set by the configuration must say so
    fields = ("task_id", "parameters", "input", "sources", "sampler", "seed", "strata")
    bad = make_instance(**{k: r[k] for k in fields}, derived=[d for d in r["derived"] if d["kind"] != "given"])
    assert any("label_set: no source span" in p for p in check_instance(bad, det_pool, CAT))


# ----------------------------------------------------------------------------- configured parameters

@pytest.mark.parametrize("tid,spec,why", [
    ("seg.section_type", {"parameters": {"multi_label": True}}, "multi_label"),
    ("seg.reorder", {"parameters": {"unit": "section"}}, "unit"),
    ("corr.ocr_correct", {"parameters": {"keep_line_breaks": False}}, "keep_line_breaks"),
    ("corr.ocr_flag", {"parameters": {"granularity": "character_span"}}, "granularity"),
    ("gen.infill", {"parameters": {"gap_unit": "paragraph", "n_gaps": 3}}, "gap_unit paragraph"),
    ("gen.infill", {"parameters": {"gap_unit": "continuation"}}, "gap_unit"),
    ("morph.feature_identify", {"parameters": {"n_words": 2}}, "n_words"),
    ("morph.lemmatize", {"parameters": {"period": "historical"}}, "period"),
])
def test_unsupported_configured_settings_are_refused(det_pool, tid, spec, why):
    """A configured value the sampler cannot generate stops the run before sampling; it is never
    replaced by another value."""
    with pytest.raises(SpecError, match=why):
        Run(config(task(tid, 2, **spec)), det_pool, CAT)


def test_configured_settings_are_respected(det_pool, tmp_path):
    tasks = {**task("seg.reorder", 4, parameters={"unit": "sentence", "n_items": 4}),
             **task("morph.feature_identify", 2, length_words=[4, 40], sentences=[1, 1],
                    parameters={"features": ["Case"]}),
             **task("corr.ocr_correct", 4, length_words=[30, 200], parameters={"input_kind": "synthetic"},
                    mixture={"by": "text_origin", "weights": {"ocr": 1, "transcription": 1}}),
             **task("gen.infill", 6, length_words=[30, 250],
                    parameters={"gap_unit": {"choice": {"word": 1, "sentence": 1}}, "n_gaps": 2}),
             # unconfigured: easy, although the catalogue default is hard (hard must be configured, #136)
             **task("seg.intruder", 2, n_items=[3, 4])}
    _, _, _, recs = run_tasks(det_pool, tmp_path, tasks)
    reorder = accepted(recs, "seg.reorder")
    assert reorder and all(r["parameters"]["n_items"] == 4 == len(r["input"]["items"]) for r in reorder)
    feats = accepted(recs, "morph.feature_identify")
    assert feats and all(r["parameters"]["features"] == ["Case"] and r["input"]["features"] == "pád" for r in feats)
    ocr = accepted(recs, "corr.ocr_correct")
    assert ocr and all(r["parameters"]["input_kind"] == "synthetic" for r in ocr)
    assert not any(s["role"] == "reference" for r in ocr for s in r["sources"])
    infill = accepted(recs, "gen.infill")
    assert infill and all(r["parameters"]["n_gaps"] == 2 for r in infill)
    for r in infill:
        gaps = next(d for d in r["derived"] if d["field"] == "text")["params"]["gaps"]
        assert len(gaps) == 2
    assert all(r["parameters"]["difficulty"] == "easy" for r in accepted(recs, "seg.intruder"))


def test_measured_ocr_level_must_be_configured(det_pool, tmp_path):
    """A real OCR passage whose measured noise level is not among the configured levels gives no
    instance rather than a mislabelled one."""
    t = task("corr.ocr_correct", 4, length_words=[30, 200], parameters={"input_kind": "aligned_real"},
             mixture={"by": "text_origin", "weights": {"ocr": 1}})
    *_, recs = run_tasks(det_pool, tmp_path, t, name="all")
    levels = {r["parameters"]["noise_level"] for r in accepted(recs, "corr.ocr_correct")}
    assert levels
    other = sorted({"clean", "light", "medium", "heavy"} - levels)
    t["corr.ocr_correct"]["parameters"]["noise_level"] = {"choice": {k: 1 for k in other}}
    *_, recs = run_tasks(det_pool, tmp_path, t, name="other")
    assert not accepted(recs, "corr.ocr_correct")


def test_whole_input_respects_the_word_budget(det_pool, tmp_path):
    """The complete input (all items, the intruder, the sentence to insert) is within
    length_words, which resolve_spec keeps inside the catalogue's limits."""
    hi = 90
    tasks = {**task("seg.reorder", 4, length_words=[40, hi],
                    parameters={"unit": {"choice": {"sentence": 1, "paragraph": 1}}}),
             **task("seg.intruder", 4, length_words=[40, hi], n_items=[3, 6], parameters={"may_be_none": False}),
             **task("seg.insertion_point", 4, length_words=[40, hi], n_sentences=[3, 6],
                    parameters={"may_be_none": True})}
    _, sample, _, recs = run_tasks(det_pool, tmp_path, tasks)
    for tid in tasks:
        acc = accepted(recs, tid)
        assert acc, (tid, sample[tid])
        for r in acc:
            texts = list(r["input"]["items"].values()) if "items" in r["input"] else \
                [r["input"]["text"], r["input"]["sentence"]]
            n = sum(len(words(t)) for t in texts) - (len(re.findall(r"\[\d+\]", r["input"].get("text", ""))))
            assert n <= hi, (tid, n)


def test_validation_recomputes_the_known_answer(det_pool, tmp_path):
    """A target that is consistent with its inventory but is not the known answer is caught."""
    run, _, _, recs = run_tasks(det_pool, tmp_path, ALL)
    prov = run.expected_provenance()

    def problems(r, tid):
        return check_record(r, det_pool, CAT, run.generators[tid], prov)

    r = accepted(recs, "cls.period_estimate")[0]
    bad = json.loads(json.dumps(r))
    bad["target"]["labels"] = [next(x for x in bad["target"]["label_set"] if x != r["target"]["labels"][0])]
    assert any("recomputed" in p for p in problems(bad, "cls.period_estimate"))
    r = accepted(recs, "seg.reorder")[0]
    bad = json.loads(json.dumps(r))
    o = bad["target"]["order"]
    bad["target"]["order"] = o[1:] + o[:1]          # still a permutation, not the source order
    if bad["target"]["order"] != list(bad["input"]["items"]):
        assert any("recomputed" in p for p in problems(bad, "seg.reorder"))
    r = next(r for r in accepted(recs, "seg.insertion_point") if r["target"]["position"])
    bad = json.loads(json.dumps(r))
    k = bad["target"]["position"]
    k2 = k + 1 if f"[{k + 1}]" in bad["input"]["text"] else k - 1
    bad["target"].update(position=k2, selected=[str(k2)])
    assert any("recomputed" in p for p in problems(bad, "seg.insertion_point"))


def test_registry_covers_the_task_table():
    for tid, (s, g) in TASKS.items():
        assert s in registry.SAMPLERS and g in registry.GENERATORS
        method = CAT.task(tid)["generation"]["method"]
        assert method in ("deterministic", "annotation", "hybrid"), tid


def test_synthetic_ocr_from_any_transcription(det_pool, tmp_path):
    """`synthetic_from: transcription` (#9) widens the synthetic OCR pool to every Wikisource
    transcription the task selects, e.g. 1945-1989; without it only historical ones are used."""
    src = next(d for d in det_pool.docs() if d["source"] == "wikisource" and d["text_origin"] == "transcription")
    late = {**src, "id": "ws-late", "component": "comp:ws-late", "period": "1945-1989", "year": 1960}
    pool = SourcePool([*det_pool.docs(), late], det_pool.exclusions)
    spec = dict(length_words=[30, 200], parameters={"input_kind": "synthetic"},
                select={"period": ["1945-1989"]})
    _, _, _, recs = run_tasks(pool, tmp_path, task("corr.ocr_correct", 2, **spec), name="hist")
    assert not accepted(recs, "corr.ocr_correct")
    _, _, _, recs = run_tasks(pool, tmp_path, task("corr.ocr_correct", 2, synthetic_from="transcription", **spec),
                              name="any")
    got = accepted(recs, "corr.ocr_correct")
    assert got and all(r["sources"][0]["doc_id"] == "ws-late" for r in got)


# ----------------------------------------------------------------------------- hard intruders (#136)

def test_intruder_problems():
    from czech_gen.det.segmentation import intruder_problems
    host = ["Obecní zastupitelstvo v Lhotě schválilo stavbu nové školy na návsi.",
            "Stavbu školy provede zednický mistr z Chrudimě podle schválených plánů.",
            "Náklad na školu uhradí obec z obecní pokladny a z příspěvku okresu."]
    assert intruder_problems(host, "V Kostelci se ve staré škole vyučovalo ve třech třídách a stavba nové se odkládala.") == []
    assert "off the topic" in intruder_problems(host, "Včera večer hrála v sále dechová hudba až do půlnoci.")
    assert "repeats four words of the host" in intruder_problems(
        host, "V Kostelci provede zednický mistr z Chrudimě opravu fary.")
    assert "a near-copy of a host sentence" in intruder_problems(
        host, "Obecní zastupitelstvo v Lhotce schválilo stavbu nové školy na návsi.")


TOPICS = [   # invented reports of one kind (school building), one paragraph each, for topical neighbours
    ["Obecní zastupitelstvo v Lhotě schválilo stavbu nové školy na návsi.",
     "Stavbu školy provede zednický mistr z Chrudimě podle schválených plánů.",
     "Náklad na školu uhradí obec z obecní pokladny a z příspěvku okresu.",
     "Vyučování v nové budově má začít příštího podzimu.",
     "Starý dům, kde se dosud učilo, bude prodán v dražbě."],
    ["V Kostelci se ve staré škole vyučovalo ve třech třídách a stavba nové se odkládala.",
     "Řídící učitel si stěžoval, že děti sedí v tmavých a vlhkých místnostech.",
     "Okresní školní rada proto nařídila obci, aby do roka opatřila stavební místo.",
     "Obecní výbor slíbil, že o věci rozhodne na nejbližší schůzi.",
     "Mnozí rolníci se však obávali vysokých přirážek k daním."],
    ["Ve Skalici byla slavnostně otevřena nová obecná škola se čtyřmi třídami.",
     "Budovu vysvětil děkan za účasti okresního hejtmana a mnoha hostů.",
     "Žáci zazpívali několik písní a starosta poděkoval všem dárcům.",
     "Stavba stála přes dvacet tisíc zlatých a byla dokončena za jediný rok.",
     "Odpoledne se konala zahradní slavnost ve prospěch školní knihovny."],
    ["Obec Lipnice dlouho jednala o stavbě nové školy pro své děti.",
     "Učitel Hruška upozornil obecní výbor, že stará škola je přeplněná.",
     "Stavbu nakonec převzal stavitel z Pardubic za nejnižší nabídku.",
     "Nová škola má dvě světlé třídy a byt pro učitele.",
     "Děti se do ní nastěhovaly hned po vánočních prázdninách."],
    ["V Dubé se letos začalo stavět novou školní budovu u kostela.",
     "Obecní zastupitelé se přeli, zda má mít škola dvě, nebo tři třídy.",
     "Okresní rada nakonec doporučila stavbu se třemi třídami.",
     "Na náklady stavby přispěla i místní spořitelna.",
     "Učitelé doufají, že stavba bude hotová do podzimu."],
]


def test_hard_intruders(det_pool, tmp_path):
    from czech_gen.det.segmentation import intruder_problems
    topical = [_with_sha(dict(gen_corpus._doc(120 + i, "train", period="1850-1899", year=1880, genre="periodical",
                                              text_origin="transcription"), text=" ".join(t[:4])))
               for i, t in enumerate(TOPICS)]
    pool = SourcePool([*det_pool.docs(), *topical], Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    tasks = task("seg.intruder", 30, n_items=[4, 4], length_words=[40, 200],
                 parameters={"may_be_none": False, "difficulty": "hard"})
    _, _, _, recs = run_tasks(pool, tmp_path, tasks)
    hard = accepted(recs, "seg.intruder")
    assert hard
    for r in hard:
        assert r["parameters"]["difficulty"] == "hard"
        host = next(s for s in r["sources"] if s["role"] == "main")
        intr = next(s for s in r["sources"] if s["role"] == "distractor")
        assert intr["component"] != host["component"] and intr["source"] == host["source"]
        x = r["target"]["selected"][0]
        items = r["input"]["items"]
        assert intruder_problems([v for k, v in items.items() if k != x], items[x]) == []
    # the validator recomputes the checks: a record whose intruder fits in is rejected
    r = hard[0]
    x = r["target"]["selected"][0]
    other = next(k for k in r["input"]["items"] if k != x)
    bad = json.loads(json.dumps(r))
    bad["input"]["items"][x] = bad["input"]["items"][other]
    from czech_gen.det.segmentation import InsertedItem
    assert any("hard intruder" in p for p in InsertedItem.validate(None, bad, r["target"]))


def test_spelling_correct_only_one_kind(det_pool, tmp_path):
    """#136: correct_only keeps the errors of the other kinds in the target."""
    tasks = task("corr.spelling_correct", 4, length_words=[20, 150],
                 parameters={"n_errors": 4, "error_types": "all",
                             "correct_only": {"choice": {"orthography": 1, "typos": 1, "capitalization": 1}}})
    run, sample, gen, recs = run_tasks(det_pool, tmp_path, tasks)
    acc = accepted(recs, "corr.spelling_correct")
    assert acc, (sample, gen)
    for r in acc:
        only = correction.ERROR_GROUPS[r["parameters"]["correct_only"]]
        assert all(e["type"] in only for e in r["target"]["edits"])
        assert len(r["target"]["edits"]) < r["parameters"]["n_errors"]          # some error stays
        assert apply_edits(r["input"]["text"], r["target"]["edits"]) == r["target"]["text"]
        assert check_record(r, det_pool, CAT, run.generators["corr.spelling_correct"], run.expected_provenance()) == []
    from czech_gen.present import Presenter
    pres = Presenter(CAT)
    for r in acc:
        user = pres.example(r, epoch=0)["messages"][0]["content"]
        assert " jen " in user or "pouze" in user, user
    with pytest.raises(SpecError, match="error_types all"):
        Run(config(task("corr.spelling_correct", 1, parameters={"error_types": "typos", "correct_only": "orthography"})),
            det_pool, CAT)
