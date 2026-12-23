"""Words by UD annotation (morph.word_extract, #28) and every form of a lemma (ext.lexical_match,
route ud_gold, #35), from a small treebank with dependencies."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

import gen_corpus
from czech_gen.det import lexical as L
from czech_gen.det import morphology, ud
from czech_gen.det import ud_extract as U
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter, load_spec
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, run_tasks

NOM_M = "Animacy=Anim|Case=Nom|Gender=Masc|Number=Sing"
SENTS = [
    ("u1", "Starý mlynář prodal mlýn sousední obci.", [
        ("Starý", "starý", "ADJ", "Animacy=Anim|Case=Nom|Degree=Pos|Gender=Masc|Number=Sing|Polarity=Pos", 2, "amod"),
        ("mlynář", "mlynář", "NOUN", NOM_M, 3, "nsubj"),
        ("prodal", "prodat", "VERB", "Aspect=Perf|Gender=Masc|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act",
         0, "root"),
        ("mlýn", "mlýn", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing", 3, "obj"),
        ("sousední", "sousední", "ADJ", "Case=Dat|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos", 6, "amod"),
        ("obci", "obec", "NOUN", "Case=Dat|Gender=Fem|Number=Sing", 3, "obl:arg"),
        (".", ".", "PUNCT", "_", 3, "punct")]),
    ("u2", "Obec a mlynář se pak usmířili.", [
        ("Obec", "obec", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", 6, "nsubj"),
        ("a", "a", "CCONJ", "_", 3, "cc"),
        ("mlynář", "mlynář", "NOUN", NOM_M, 1, "conj"),
        ("se", "se", "PRON", "Case=Acc|PronType=Prs|Reflex=Yes|Variant=Short", 6, "expl:pv"),
        ("pak", "pak", "ADV", "_", 6, "advmod"),
        ("usmířili", "usmířit", "VERB", "Aspect=Perf|Number=Plur|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act",
         0, "root"),
        (".", ".", "PUNCT", "_", 6, "punct")]),
    ("u3", "Obecní rada nechtěla mlýn koupit.", [
        ("Obecní", "obecní", "ADJ", "Case=Nom|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos", 2, "amod"),
        ("rada", "rada", "NOUN", "Case=Nom|Gender=Fem|Number=Sing", 3, "nsubj"),
        ("nechtěla", "chtít", "VERB", "Aspect=Imp|Gender=Fem|Number=Sing|Polarity=Neg|Tense=Past|VerbForm=Part|Voice=Act",
         0, "root"),
        ("mlýn", "mlýn", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing", 5, "obj"),
        ("koupit", "koupit", "VERB", "Aspect=Perf|Polarity=Pos|VerbForm=Inf", 3, "xcomp"),
        (".", ".", "PUNCT", "_", 3, "punct")]),
    ("u4", "Mlynáře John Smith nepoznal.", [
        ("Mlynáře", "mlynář", "NOUN", "Animacy=Anim|Case=Acc|Gender=Masc|Number=Sing", 4, "obj"),
        ("John", "John", "PROPN", NOM_M, 4, "nsubj"),
        ("Smith", "Smith", "PROPN", NOM_M, 2, "flat"),
        ("nepoznal", "poznat", "VERB", "Aspect=Perf|Gender=Masc|Number=Sing|Polarity=Neg|Tense=Past|VerbForm=Part|Voice=Act",
         0, "root"),
        (".", ".", "PUNCT", "_", 4, "punct")]),
]
FILE = "cs_wx-ud-train.conllu"


def _conllu() -> str:
    out = ["# newdoc id = w01", "# newpar"]
    for sid, text, toks in SENTS:
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(toks, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def _udoc(i: int, sids: list[str]) -> dict:
    text = " ".join(t for sid, t, _ in SENTS if sid in sids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, meta={"ud": {"treebank": "UD_Czech-Wx", "file": FILE, "sent_ids": sids}})
    d["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()
    d["n_chars"] = len(text)
    return d


@pytest.fixture
def wx(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Wx"
    tb.mkdir(parents=True)
    (tb / FILE).write_text(_conllu(), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    morphology._FORM_FEATS.clear()
    yield
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()


def toks_of(doc):
    return U._passage_tokens(doc, (0, len(doc["text"])))


def forms(toks, ks):
    return [toks[k]["form"] for k in ks]


def test_word_criteria(wx):
    doc = _udoc(100, ["u1", "u2", "u3"])
    t = toks_of(doc)
    assert forms(t, U.word_matches(t, {"by": "upos", "upos": "NOUN"})) == \
        ["mlynář", "mlýn", "obci", "Obec", "mlynář", "rada", "mlýn"]
    assert forms(t, U.word_matches(t, {"by": "feature", "upos": "NOUN", "feature": "Case", "value": "Dat"})) == ["obci"]
    assert forms(t, U.word_matches(t, {"by": "feature", "upos": "NOUN", "feature": "Gender", "value": "Masc_Anim"})) == \
        ["mlynář", "mlynář"]
    assert forms(t, U.word_matches(t, {"by": "feature", "upos": "VERB", "feature": "Polarity", "value": "Neg"})) == \
        ["nechtěla"]
    assert forms(t, U.word_matches(t, {"by": "feature", "upos": "VERB", "feature": "VerbForm", "value": "Inf"})) == \
        ["koupit"]
    # head words of a relation; a coordinated member (conj) counts, sentence by sentence
    assert forms(t, U.word_matches(t, {"by": "deprel", "deprel": "nsubj"})) == ["mlynář", "Obec", "mlynář", "rada"]
    assert forms(t, U.word_matches(t, {"by": "deprel", "deprel": "obj"})) == ["mlýn", "mlýn"]
    assert forms(t, U.word_matches(t, {"by": "deprel", "deprel": "amod"})) == ["Starý", "sousední", "Obecní"]
    assert forms(t, U.word_matches(t, {"by": "deprel", "deprel": "advmod"})) == ["pak"]


def test_ambiguous_passages_are_refused(wx):
    t = toks_of(_udoc(101, ["u4"]))
    # "John Smith": the UD head of the subject is "John" alone, so the request is not asked here
    assert U.ambiguous(t, {"by": "deprel", "deprel": "nsubj"})
    assert U.ambiguous(t, {"by": "deprel", "deprel": "obj"}) is None
    plural = [dict(x, feats=dict(x["feats"], Gender="Masc,Neut")) if x["upos"] == "NOUN" else x for x in t]
    assert U.ambiguous(plural, {"by": "feature", "upos": "NOUN", "feature": "Gender", "value": "Fem"})
    foreign = [dict(x, upos="X") if x["form"] == "Smith" else x for x in t]
    assert U.ambiguous(foreign, {"by": "upos", "upos": "PROPN"})


def test_any_form_by_lemma(wx):
    doc = _udoc(102, ["u1", "u2", "u3"])
    t, text = toks_of(doc), doc["text"]
    plan = {"op": "occurrences", "term": "obec", "matching": "any_form", "occurrence": "all"}
    assert [text[a:b] for a, b in U.any_form_spans(text, t, plan)] == ["obci", "Obec"]     # not "Obecní"
    assert [text[a:b] for a, b in U.any_form_spans(text, t, dict(plan, term="mlýn", occurrence="last"))] == ["mlýn"]
    ctx = {"op": "context", "term": "mlynář", "matching": "any_form", "occurrence": "all", "unit": "sentence"}
    assert [text[a:b] for a, b in U.any_form_spans(text, t, ctx)] == [SENTS[0][1], SENTS[1][1]]
    # "nechtěla" (lemma chtít) is a negative form: the lemma is not asked about
    assert U.lemma_problem(t, "chtít") and U.lemma_problem(t, "obec") is None
    participle = [dict(x, upos="ADJ", lemma="prodaný", feats={"VerbForm": "Part"}) if x["form"] == "prodal" else x for x in t]
    assert U.lemma_problem(participle, "prodaný")
    # UD lemmas do not separate homonyms: a lemma with tokens of two parts of speech is not asked
    homonym = [dict(x, upos="VERB") if x["form"] == "Obec" else x for x in t]
    assert U.lemma_problem(homonym, "obec") and "parts of speech" in U.lemma_problem(homonym, "obec")


def test_coordinated_verb_is_ambiguous(wx):
    t = toks_of(_udoc(103, ["u2"]))
    assert U.ambiguous(t, {"by": "deprel", "deprel": "nsubj"}) is None
    verb = [dict(x, upos="VERB") if x["form"] == "mlynář" else x for x in t]
    assert U.ambiguous(verb, {"by": "deprel", "deprel": "nsubj"})


def test_occurrences_and_context_contract(wx, tmp_path):
    """Regression: occurrences answer with the word forms themselves, marked in the text (a list
    would only repeat the term, so span_list is not offered); context answers with the whole
    sentences that contain them, listed one per line."""
    pool = _pool()
    tasks = {"ext.lexical_match": {"n": 16, "route": "ud_gold", "sampler": "ud_lexical_passages",
                                   "generator": "ud_lexical_spans", "length_words": [5, 60], "sentences": [2, 3],
                                   "parameters": {"operation": {"choice": {"occurrences": 1, "context": 1}},
                                                  "matching": "any_form", "occurrence": "all",
                                                  "unit": "sentence", "result": "nonempty"}}}
    _, _, _, recs = run_tasks(pool, tmp_path, tasks)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    sentences = {text for _, text, _ in SENTS}
    lemma = {f: lem for _, _, toks in SENTS for f, lem, *_ in toks}
    seen = set()
    for r in accepted(recs, "ext.lexical_match"):
        plan, spans = json.loads(r["input"]["plan"]), [s["text"] for s in r["target"]["spans"]]
        assert spans
        if plan["op"] == "occurrences":
            assert all(lemma[s] == plan["term"] for s in spans)          # single words of the lemma
            assert "výskyt" in r["input"]["command"]
        else:
            assert all(s in sentences for s in spans)                     # whole sentences
            assert all(any(lemma.get(w.strip(".,")) == plan["term"] for w in s.split()) for s in spans)
            assert "vět" in r["input"]["command"]
        listed = pres.example(r, seed=0, epoch=0, rendering="span_list")
        if plan["op"] == "occurrences":
            assert listed is None
            ex = pres.example(r, seed=0, epoch=0, rendering="inline_tags")
            out = ex["messages"][-1]["content"]
            assert re.findall(r"<shoda>(.*?)</shoda>", out) == spans
            assert re.sub(r"</?shoda>", "", out) == r["input"]["text"]
        else:
            assert listed is not None and listed["messages"][-1]["content"].splitlines() == spans
        seen.add(plan["op"])
    assert seen == {"occurrences", "context"}


def test_requests_are_worded():
    plans = ([{"by": "upos", "upos": u, "v": v} for u in U.UPOS for v in (0, 1)]
             + [{"by": "feature", "upos": u, "feature": f, "value": x, "v": v}
                for (u, f), vals in U.FEATURES.items() for x in vals for v in (0, 1)]
             + [{"by": "deprel", "deprel": d, "v": v} for d in U.DEPRELS for v in (0, 1)])
    texts = [U.describe_words(p) for p in plans]
    assert all(t and "{" not in t and "Universal Dependencies" in t for t in texts)
    assert len(set(texts)) == len(texts)
    assert "všechna příslovce" in U.describe_words({"by": "upos", "upos": "ADV", "v": 0})
    assert "všechny předložky" in U.describe_words({"by": "upos", "upos": "ADP", "v": 0})
    verb = U.describe_words({"by": "upos", "upos": "VERB", "v": 0})
    assert "(AUX) se nepočítá" in verb and "modální" in verb and "„zvolen“" in verb
    # relations are named as UD relations, never as the school category itself
    for d in U.DEPRELS:
        for v in (0, 1):
            w = U.describe_words({"by": "deprel", "deprel": d, "v": v})
            assert f"ve vztahu {d}" in w and "školní" in w
    assert "„pět lidí“" not in U.describe_words({"by": "deprel", "deprel": "amod", "v": 0})
    lex = [L.describe({"op": op, "term": "obec", "matching": "any_form", "occurrence": o, "unit": "sentence", "v": v})
           for op, o in (("occurrences", "all"), ("occurrences", "second"), ("context", "all"), ("context", "last"))
           for v in (0, 1)]
    assert all("slov" in t and "základn" in t for t in lex) and len(set(lex)) == len(lex)
    # an operational rule (the UD lemma): no promise to tell homonyms apart
    assert not any("stejným tvarem" in t or "jen vypadají" in t for t in lex)
    assert all("význam" in t for t in lex)
    assert "výskyty slova „obec“" in lex[0] and "obsahují slovo „obec“" in lex[5]


def _pool():
    docs = [_udoc(110 + k, s) for k, s in enumerate(
        [["u1", "u2", "u3"], ["u1", "u2"], ["u2", "u3"], ["u1", "u3"], ["u1"], ["u2"], ["u3"], ["u3", "u1"]])]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_records_validate_and_present(wx, tmp_path):
    pool = _pool()
    tasks = {
        "morph.word_extract": {"n": 8, "sampler": "ud_word_passages", "generator": "ud_word_spans",
                               "length_words": [5, 60], "sentences": [1, 2],
                               "parameters": {"criterion": {"choice": {"upos": 1, "feature": 1, "deprel": 1}},
                                              "result": {"choice": {"nonempty": 3, "empty": 1}}}},
        "ext.lexical_match": {"n": 8, "route": "ud_gold", "sampler": "ud_lexical_passages",
                              "generator": "ud_lexical_spans", "length_words": [5, 60], "sentences": [1, 3],
                              "parameters": {"operation": {"choice": {"occurrences": 2, "context": 1}},
                                             "matching": "any_form", "occurrence": {"choice": {"all": 2, "first": 1}},
                                             "unit": "sentence", "result": "nonempty"}}}
    run, sample, gen, recs = run_tasks(pool, tmp_path, tasks)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    for tid in tasks:
        acc = accepted(recs, tid)
        assert len(acc) >= 3 and gen[tid].get("rejected", 0) == 0, (tid, sample[tid], gen.get(tid))
        for r in acc:
            assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ex = pres.example(r, seed=0, epoch=0)
            assert ex is not None and r["input"]["command"] in ex["messages"][0]["content"]
            assert r["input"]["plan"] not in ex["messages"][0]["content"]
        r = next(r for r in acc if r["target"]["spans"])
        assert run.generators[tid].validate(r, dict(r["target"], spans=r["target"]["spans"][1:]))
        bad = dict(r, input=dict(r["input"], command=r["input"]["command"] + " Navíc."))
        assert run.generators[tid].validate(bad, r["target"])
    lex = accepted(recs, "ext.lexical_match")
    assert all(r["generation"]["route"] == "ud_gold" and json.loads(r["input"]["plan"])["matching"] == "any_form"
               for r in lex)


def test_conllu_reader_keeps_both_relation_fields(tmp_path):
    """The reader serves ud_extract (full deprel with subtype, id) and grammar (#91: udeprel)."""
    from czech_gen.det.ud import read_conllu
    p = tmp_path / "x.conllu"
    p.write_text("# sent_id = s1\n# text = Byl zvolen.\n"
                 "1\tByl\tbýt\tAUX\t_\t_\t2\taux:pass\t_\t_\n"
                 "2\tzvolen\tzvolit\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No\n"
                 "3\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_\n\n", encoding="utf-8")
    toks = read_conllu(p)["s1"]["tokens"]
    assert [(t["id"], t["head"], t["deprel"], t["udeprel"]) for t in toks] == \
        [(1, 2, "aux:pass", "aux"), (2, 0, "root", "root"), (3, 2, "punct", "punct")]
