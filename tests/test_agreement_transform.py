"""morph.agreement_transform: agreement chains of UD-annotated passages, the deterministic gender
route ud_gold (czech_gen/det/agreement.py) and the teacher route checked by re-parsing
(czech_gen/teacher_ext/agreement_transform.py). A small treebank with dependencies, a rule-based
stand-in for UDPipe and mock teachers."""

from __future__ import annotations

import hashlib
import re

import pytest

from czech_gen.det import agreement as A
from czech_gen.det import tool_annotation as T
from czech_gen.det import ud
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.run import Run
from czech_gen.teacher_ext import agreement_transform as AT
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_teacher_gen import Mock, _text_of, config

CAT = catmod.load()

PART_M = "Aspect=Imp|Gender=Masc|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
PART_F = "Aspect=Imp|Gender=Fem|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
PERF_M = "Aspect=Perf|Gender=Masc|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
BYL_M = "Aspect=Imp|Gender=Masc|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
BYL_F = "Aspect=Imp|Gender=Fem|Number=Sing|Polarity=Pos|Tense=Past|VerbForm=Part|Voice=Act"
JSEM = "Aspect=Imp|Mood=Ind|Number=Sing|Person=1|Polarity=Pos|Tense=Pres|VerbForm=Fin|Voice=Act"
ADJ_M = "Animacy=Anim|Case=Nom|Degree=Pos|Gender=Masc|Number=Sing|Polarity=Pos"
ADJ_F = "Case=Nom|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos"
NOUN_M = "Animacy=Anim|Case=Nom|Gender=Masc|Number=Sing"
MU = "Case=Dat|Gender=Masc,Neut|Number=Sing|Person=3|PronType=Prs|Variant=Short"
INAN_ACC = "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing"

# sent_id -> (text, [(form, lemma, upos, feats, head, deprel)])
SENTS = {
    "g1": ("Celý den jsem pracoval na zahradě.",
           [("Celý", "celý", "ADJ", "Animacy=Inan|Case=Acc|Degree=Pos|Gender=Masc|Number=Sing|Polarity=Pos", 2, "amod"),
            ("den", "den", "NOUN", INAN_ACC, 4, "obl"), ("jsem", "být", "AUX", JSEM, 4, "aux"),
            ("pracoval", "pracovat", "VERB", PART_M, 0, "root"), ("na", "na", "ADP", "AdpType=Prep|Case=Loc", 6, "case"),
            ("zahradě", "zahrada", "NOUN", "Case=Loc|Gender=Fem|Number=Sing", 4, "obl"), (".", ".", "PUNCT", "_", 4, "punct")]),
    "g2": ("Byl jsem unavený a šel jsem spát.",
           [("Byl", "být", "AUX", BYL_M, 3, "cop"), ("jsem", "být", "AUX", JSEM, 3, "aux"),
            ("unavený", "unavený", "ADJ", ADJ_M, 0, "root"), ("a", "a", "CCONJ", "_", 5, "cc"),
            ("šel", "jít", "VERB", PART_M, 3, "conj"), ("jsem", "být", "AUX", JSEM, 5, "aux"),
            ("spát", "spát", "VERB", "Aspect=Imp|VerbForm=Inf", 5, "xcomp"), (".", ".", "PUNCT", "_", 3, "punct")]),
    "n1": ("Starý soused přišel pozdě.",
           [("Starý", "starý", "ADJ", ADJ_M, 2, "amod"), ("soused", "soused", "NOUN", NOUN_M, 3, "nsubj"),
            ("přišel", "přijít", "VERB", PERF_M, 0, "root"), ("pozdě", "pozdě", "ADV", "Degree=Pos", 3, "advmod"),
            (".", ".", "PUNCT", "_", 3, "punct")]),
    "n2": ("Omluvil se a sedl si ke stolu.",
           [("Omluvil", "omluvit", "VERB", PERF_M, 0, "root"), ("se", "se", "PRON", "Case=Acc|PronType=Prs|Reflex=Yes", 1, "expl:pv"),
            ("a", "a", "CCONJ", "_", 4, "cc"), ("sedl", "sednout", "VERB", PERF_M, 1, "conj"),
            ("si", "se", "PRON", "Case=Dat|PronType=Prs|Reflex=Yes", 4, "expl:pv"),
            ("ke", "k", "ADP", "AdpType=Voc|Case=Dat", 7, "case"), ("stolu", "stůl", "NOUN", "Animacy=Inan|Case=Dat|Gender=Masc|Number=Sing", 4, "obl"),
            (".", ".", "PUNCT", "_", 1, "punct")]),
    "t1": ("Celý den jsem seděl doma a četl knihu.",
           [("Celý", "celý", "ADJ", "Animacy=Inan|Case=Acc|Degree=Pos|Gender=Masc|Number=Sing|Polarity=Pos", 2, "amod"),
            ("den", "den", "NOUN", INAN_ACC, 4, "obl"), ("jsem", "být", "AUX", JSEM, 4, "aux"),
            ("seděl", "sedět", "VERB", PART_M, 0, "root"), ("doma", "doma", "ADV", "_", 4, "advmod"),
            ("a", "a", "CCONJ", "_", 7, "cc"), ("četl", "číst", "VERB", PART_M, 4, "conj"),
            ("knihu", "kniha", "NOUN", "Case=Acc|Gender=Fem|Number=Sing", 7, "obj"), (".", ".", "PUNCT", "_", 4, "punct")]),
    "c1": ("Mladí nadaní studenti a učitelé přišli.",
           [("Mladí", "mladý", "ADJ", "Animacy=Anim|Case=Nom|Degree=Pos|Gender=Masc|Number=Plur|Polarity=Pos", 3, "amod"),
            ("nadaní", "nadaný", "ADJ", "Animacy=Anim|Case=Nom|Degree=Pos|Gender=Masc|Number=Plur|Polarity=Pos", 3, "amod"),
            ("studenti", "student", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur", 6, "nsubj"),
            ("a", "a", "CCONJ", "_", 5, "cc"), ("učitelé", "učitel", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur", 3, "conj"),
            ("přišli", "přijít", "VERB", PERF_M.replace("Sing", "Plur"), 0, "root"), (".", ".", "PUNCT", "_", 6, "punct")]),
    "p1": ("Starý student čekal, až mu přinesou oběd.",
           [("Starý", "starý", "ADJ", ADJ_M, 2, "amod"), ("student", "student", "NOUN", NOUN_M, 3, "nsubj"),
            ("čekal", "čekat", "VERB", PART_M, 0, "root"), (",", ",", "PUNCT", "_", 7, "punct"),
            ("až", "až", "SCONJ", "_", 7, "mark"), ("mu", "on", "PRON", MU, 7, "iobj"),
            ("přinesou", "přinést", "VERB", "Aspect=Perf|Mood=Ind|Number=Plur|Person=3|Polarity=Pos|Tense=Pres|VerbForm=Fin|Voice=Act", 3, "advcl"),
            ("oběd", "oběd", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing", 7, "obj"), (".", ".", "PUNCT", "_", 3, "punct")]),
    # the other gender's forms, twice each (the lexicon of the deterministic route); not in the pool
    "x1": ("Pracovala jsem, byla jsem unavená a šla jsem.",
           [("Pracovala", "pracovat", "VERB", PART_F, 0, "root"), ("jsem", "být", "AUX", JSEM, 1, "aux"),
            (",", ",", "PUNCT", "_", 1, "punct"), ("byla", "být", "AUX", BYL_F, 5, "cop"), ("jsem", "být", "AUX", JSEM, 5, "aux"),
            ("unavená", "unavený", "ADJ", ADJ_F, 1, "conj"), ("a", "a", "CCONJ", "_", 8, "cc"),
            ("šla", "jít", "VERB", PART_F, 1, "conj"), ("jsem", "být", "AUX", JSEM, 8, "aux"), (".", ".", "PUNCT", "_", 1, "punct")]),
}
SENTS["x2"] = SENTS["x1"]


def conllu(ids) -> str:
    out = ["# newdoc id = t", "# newpar"]
    for sid in ids:
        text, rows = SENTS[sid]
        out += [f"# sent_id = {sid}", f"# text = {text}"]
        out += [f"{i}\t{f}\t{lem}\t{u}\t_\t{feats}\t{h}\t{rel}\t_\t_" for i, (f, lem, u, feats, h, rel) in enumerate(rows, 1)]
        out.append("")
    return "\n".join(out) + "\n"


def ud_doc(i: int, ids: list[str]) -> dict:
    text = " ".join(SENTS[s][0] for s in ids)
    d = gen_corpus._doc(i, "train", source="ud", period="2010+", year=2000, genre="news", text_origin="born_digital")
    d.update(text=text, n_chars=len(text), text_sha1=hashlib.sha1(text.encode()).hexdigest(),
             meta={"ud": {"treebank": "UD_Czech-Agr", "file": "cs_agr-ud-train.conllu", "sent_ids": ids}})
    return d


@pytest.fixture
def treebank(tmp_path, monkeypatch):
    tb = tmp_path / "ud" / "UD_Czech-Agr"
    tb.mkdir(parents=True)
    (tb / "cs_agr-ud-train.conllu").write_text(conllu(["g1", "g2", "n1", "n2", "t1", "c1", "p1"]), encoding="utf-8")
    (tb / "cs_agr-ud-dev.conllu").write_text(conllu(["x1", "x2"]), encoding="utf-8")
    monkeypatch.setattr(ud, "UD_DIR", tmp_path / "ud")
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()
    A._LEX.clear()
    yield
    A._LEX.clear()
    ud._MEMO.clear()
    ud.read_conllu.cache_clear()


def tokens_of(doc):
    return A.passage_tokens(doc, (0, len(doc["text"])))


# ----------------------------------------------------------------------------- chains

def test_narrator_chain_and_the_deterministic_forms(treebank):
    doc = ud_doc(1, ["g1", "g2"])
    toks = tokens_of(doc)
    a, why = A.narrator_chain(toks)
    assert why == "" and a["value"] == "Masc"
    assert [toks[i]["form"] for i in a["chain"]] == ["pracoval", "Byl", "unavený", "šel"]
    edits = A.gender_plan(toks, a)
    assert A.apply(doc["text"], edits) == "Celý den jsem pracovala na zahradě. Byla jsem unavená a šla jsem spát."
    # the subject is not "já": no narrator
    assert A.narrator_chain(tokens_of(ud_doc(2, ["n1", "n2"])))[0] is None


def test_gender_form_needs_an_unambiguous_attested_form(treebank):
    tok = {"form": "Zpíval", "lemma": "zpívat", "upos": "VERB", "feats": dict(kv.split("=") for kv in PART_M.split("|"))}
    assert A.gender_form(tok, "Fem") is None                     # not attested
    tok = {**tok, "form": "Pracoval", "lemma": "pracovat"}
    assert A.gender_form(tok, "Fem") == "Pracovala"              # capital kept


def test_narrator_exclusions(treebank):
    doc = ud_doc(1, ["g1", "g2"])
    toks = tokens_of(doc)
    # a nominal predicate of the narrator (jsem učitel) is a lexical change
    t = [dict(x) for x in toks]
    k = next(i for i, x in enumerate(t) if x["form"] == "unavený")
    t[k].update(upos="NOUN", lemma="učitel")
    assert A.narrator_chain(t) == (None, "a nominal predicate of the narrator")
    # a verb of saying with another subject: unmarked direct speech of a named speaker
    t = [dict(x) for x in toks]
    k = next(i for i, x in enumerate(t) if x["form"] == "pracoval")
    t.append({**t[0], "form": "říká", "lemma": "říkat", "upos": "VERB", "udeprel": "parataxis",
              "deprel": "parataxis", "h": k, "i": len(t), "feats": {"Person": "3"}})
    t.append({**t[0], "form": "Ivanov", "lemma": "Ivanov", "upos": "PROPN", "udeprel": "nsubj", "deprel": "nsubj",
              "h": len(t) - 1, "i": len(t), "feats": {"Case": "Nom"}})
    assert A.narrator_chain(t)[1].startswith("a speaker named")


def test_subject_chain(treebank):
    doc = ud_doc(2, ["n1", "n2"])
    toks = tokens_of(doc)
    a, why = A.subject_chain(toks)
    assert why == "" and a["value"] == "Sing" and a["lemma"] == "soused"
    assert [toks[i]["form"] for i in a["chain"]] == ["Starý", "soused", "přišel", "Omluvil", "sedl"]
    t = [dict(x) for x in toks]
    t[0] = {**t[0], "lemma": "každý"}
    assert A.subject_chain(t) == (None, "a quantifying word")
    # soused Novák: one named person
    t = [dict(x) for x in toks]
    t[3] = {**t[3], "form": "Novák", "lemma": "Novák", "upos": "PROPN"}
    assert A.subject_chain(t) == (None, "a subject noun with a name (a named person)")


def test_past_chain_imperfective_only(treebank):
    toks = tokens_of(ud_doc(3, ["t1"]))
    a, why = A.past_chain(toks)
    assert why == "" and [toks[i]["form"] for i in a["chain"]] == ["seděl", "četl"]
    # the person of "jsem seděl", and of the conjunct "četl" sharing its subject
    assert sorted(a["persons"].values()) == [("1", "Sing"), ("1", "Sing")]
    assert A.past_chain(tokens_of(ud_doc(2, ["n1", "n2"])))[1].startswith("a perfective")
    t = [dict(x) for x in toks]
    t[4] = {**t[4], "lemma": "včera"}
    assert A.past_chain(t)[1].startswith("a time adverb")


# ----------------------------------------------------------------------------- route ud_gold, end to end

@pytest.fixture
def pool(treebank):
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    docs += [ud_doc(1, ["g1", "g2"]), ud_doc(2, ["n1", "n2"]), ud_doc(3, ["t1"])]
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def _run(pool, tmp_path, tasks, teacher=None, rounds=2):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher) if teacher else None
    with run.open(out, "t") as st:
        for _ in range(rounds):
            run.sample(st)
            if teacher:
                run.teacher_run(st, out / "teacher", send=mock)
            else:
                run.generate(st)
        recs = list(st.records().values())
    return run, recs, mock


UD_GOLD = {"morph.agreement_transform": {"n": 3, "route": "ud_gold", "sampler": "agreement_ud_passages",
                                         "generator": "agreement_rules", "length_words": [8, 120],
                                         "unchanged_share": 0.0, "parameters": {"category": "gender"}}}


def test_ud_gold_route_end_to_end(pool, tmp_path):
    run, recs, _ = _run(pool, tmp_path, UD_GOLD)
    assert len(recs) == 1
    r = recs[0]
    assert r["validation"]["status"] == "accepted", r["validation"]
    assert r["parameters"]["direction"] == "masc->fem" and r["parameters"]["category"] == "gender"
    assert r["target"]["text"] == "Celý den jsem pracovala na zahradě. Byla jsem unavená a šla jsem spát."
    assert check_record(r, pool, CAT, run.generators["morph.agreement_transform"], run.expected_provenance()) == []
    # a tampered target is caught by validation
    bad = {**r, "target": {"text": r["input"]["text"]}}
    assert check_record(bad, pool, CAT, run.generators["morph.agreement_transform"], run.expected_provenance())
    ex = Presenter(CAT).example(r, seed=0, epoch=0)
    assert ex is not None
    user = ex["messages"][0]["content"]
    assert "žen" in user and ex["messages"][1]["content"].endswith(r["target"]["text"]) or \
        r["target"]["text"] in ex["messages"][1]["content"]


def test_ud_gold_unchanged_instances(pool, tmp_path):
    spec = {k: {**v, "unchanged_share": 1.0} for k, v in UD_GOLD.items()}
    _run_, recs, _ = _run(pool, tmp_path, spec)
    r = recs[0]
    assert r["parameters"]["direction"] == "fem->masc" and r["strata"]["construction"] == "unchanged"
    assert r["target"]["text"] == r["input"]["text"] and r["validation"]["status"] == "accepted"


# ----------------------------------------------------------------------------- the teacher route

ANALYSES = {   # form -> (lemma, upos, feats, deprel) for the stand-in tool
    "Starý": ("starý", "ADJ", ADJ_M, "amod"), "Staří": ("starý", "ADJ", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur", "amod"),
    "soused": ("soused", "NOUN", NOUN_M, "nsubj"), "sousedé": ("soused", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur", "nsubj"),
    "přišel": ("přijít", "VERB", PERF_M, "root"), "přišli": ("přijít", "VERB", PERF_M.replace("Sing", "Plur"), "root"),
    "Omluvil": ("omluvit", "VERB", PERF_M, "root"), "Omluvili": ("omluvit", "VERB", PERF_M.replace("Sing", "Plur"), "root"),
    "sedl": ("sednout", "VERB", PERF_M, "conj"), "sedli": ("sednout", "VERB", PERF_M.replace("Sing", "Plur"), "conj"),
    "pozdě": ("pozdě", "ADV", "_", "advmod"), "brzy": ("brzy", "ADV", "_", "advmod"),
    "jsem": ("být", "AUX", JSEM, "aux"), "seděl": ("sedět", "VERB", PART_M, "root"), "četl": ("číst", "VERB", PART_M, "conj"),
    "sedím": ("sedět", "VERB", JSEM, "root"), "čtu": ("číst", "VERB", JSEM, "conj"),
    "pracoval": ("pracovat", "VERB", PART_M, "root"), "pracuji": ("pracovat", "VERB", JSEM, "root"),
    "Byl": ("být", "AUX", BYL_M, "cop"), "Jsem": ("být", "AUX", JSEM, "cop"), "unavený": ("unavený", "ADJ", ADJ_M, "root"),
    "šel": ("jít", "VERB", PART_M, "conj"), "jdu": ("jít", "VERB", JSEM, "conj"),
    "sedí": ("sedět", "VERB", JSEM.replace("Person=1", "Person=3"), "root"),
    "čte": ("číst", "VERB", JSEM.replace("Person=1", "Person=3"), "conj"),
    "student": ("student", "NOUN", NOUN_M, "nsubj"),
    "studenti": ("student", "NOUN", "Animacy=Anim|Case=Nom|Gender=Masc|Number=Plur", "nsubj"),
    "čekal": ("čekat", "VERB", PART_M, "root"), "čekali": ("čekat", "VERB", PART_M.replace("Sing", "Plur"), "root"),
    "mu": ("on", "PRON", MU, "iobj"), "jim": ("on", "PRON", "Case=Dat|Number=Plur|Person=3|PronType=Prs", "iobj"),
    "nám": ("my", "PRON", "Case=Dat|Number=Plur|Person=1|PronType=Prs", "iobj"),
    "až": ("až", "SCONJ", "_", "mark"), "oběd": ("oběd", "NOUN", "Animacy=Inan|Case=Acc|Gender=Masc|Number=Sing", "obj"),
    "přinesou": ("přinést", "VERB", "Aspect=Perf|Mood=Ind|Number=Plur|Person=3|Tense=Pres|VerbForm=Fin", "advcl"),
}


class FakeUdpipe:
    def __init__(self, model, parse=True):
        pass

    def __call__(self, text, offset=0):
        lines, i, prev = [], 0, None
        for m in re.finditer(r"\w+|[^\w\s]", text):
            i += 1
            lemma, upos, feats, rel = ANALYSES.get(m.group(), (m.group().lower(), "X" if m.group().isalpha() else "PUNCT", "_", "dep"))
            # an auxiliary: the preceding participle (šel jsem) or the next word (jsem seděl, Byl jsem
            # unavený); a copula: the adjective after the auxiliary
            head = 0
            if m.group() == "jsem":
                head = i - 1 if prev and prev[0] == "VERB" and "Tense=Past" in prev[1] else i + 1
            elif rel == "cop":
                head = i + 2
            prev = (upos, feats)
            lines.append(f"{i}\t{m.group()}\t{lemma}\t{upos}\t_\t{feats}\t{head}\t{rel}\t_\tTokenRange={m.start()}:{m.end()}")
            if m.group() == ".":
                lines.append("")
                i = 0
        return T.parse_conllu("\n".join(lines) + "\n\n", text, offset)


@pytest.fixture
def tool(tmp_path, monkeypatch):
    model = tmp_path / "fake.udpipe"
    model.write_bytes(b"fake")
    monkeypatch.setattr(T, "Udpipe", FakeUdpipe)
    T._STORES.clear()
    yield {"store": str(tmp_path / "store"), "model": str(model)}
    T._STORES.clear()


def teacher_spec(tool, **over):
    return {"morph.agreement_transform": {
        "n": 4, "route": "teacher", "sampler": "agreement_teacher_passages", "generator": "agreement_teacher",
        "annotation": tool, "length_words": [8, 120], "unchanged_share": 0.0, "select": {"requires": ["ud_annotation"]},
        "parameters": {"category": {"choice": {"number": 1, "tense": 1}}}, **over}}


SG_PL = {"Starý": "Staří", "soused": "sousedé", "přišel": "přišli", "Omluvil": "Omluvili", "sedl": "sedli"}


def rewrite(req, attempt):
    text = _text_of(req)
    if "present tense" in req["messages"][-1]["content"] or "present tense" in req["messages"][1]["content"]:
        return text.replace("jsem seděl", "sedím").replace("četl", "čtu").replace("jsem pracoval", "pracuji") \
            .replace("Byl jsem unavený a šel jsem spát", "Jsem unavený a jdu spát")
    out = text
    for a, b in SG_PL.items():
        out = re.sub(rf"\b{a}\b", b, out)
    if attempt == 1:
        return out.replace("pozdě", "brzy")            # a word outside the chain: rejected, then corrected
    return out


def test_teacher_route_end_to_end(pool, tool, tmp_path):
    run, recs, mock = _run(pool, tmp_path, teacher_spec(tool), teacher=rewrite)
    by = {r["parameters"]["direction"]: r for r in recs}
    assert set(by) == {"sg->pl", "past->present"}, [r["validation"] for r in recs]
    for r in recs:
        assert r["validation"]["status"] == "accepted", r["validation"]
        assert r["generation"]["label_quality"] == "silver"
        assert check_record(r, pool, CAT, run.generators["morph.agreement_transform"], run.expected_provenance()) == []
    assert by["sg->pl"]["target"]["text"] == "Staří sousedé přišli pozdě. Omluvili se a sedli si ke stolu."
    assert by["sg->pl"]["parameters"]["referent"] == "soused"
    assert {r["target"]["text"] for r in recs if r["parameters"]["direction"] == "past->present"} <= {
        "Celý den sedím doma a čtu knihu.", "Celý den pracuji na zahradě. Jsem unavený a jdu spát."}
    # the first sg->pl answer changed "pozdě" and was sent back with the reason
    retry = [c for c in mock.calls if "~a2" in c["id"]]
    assert retry and "pozdě" in retry[0]["messages"][-1]["content"]
    ex = Presenter(CAT).example(by["sg->pl"], seed=1, epoch=0)
    assert ex and "„soused“" in ex["messages"][0]["content"]


def test_teacher_route_unchanged_needs_no_request(pool, tool, tmp_path):
    spec = teacher_spec(tool, unchanged_share=1.0, parameters={"category": "number"})
    _r, recs, mock = _run(pool, tmp_path, spec, teacher=rewrite)
    assert recs and all(r["strata"]["construction"] == "unchanged" for r in recs)
    assert {r["parameters"]["direction"] for r in recs} == {"pl->sg"}
    assert all(r["target"]["text"] == r["input"]["text"] and r["validation"]["status"] == "accepted" for r in recs)
    assert not mock.calls


def test_check_transform_problems(tool):
    tl = FakeUdpipe(None)
    src = "Starý soused přišel pozdě."
    chain = [[0, 5, "Starý"], [6, 12, "soused"], [13, 19, "přišel"]]
    assert AT.check_transform(tl, src, "Staří sousedé přišli pozdě.", "sg->pl", chain) == []
    p = AT.check_transform(tl, src, "Staří sousedé přišel pozdě.", "sg->pl", chain)
    assert p == ["„přišel“ must change (Number Plur)"]
    p = AT.check_transform(tl, src, "Staří sousedé přišli brzy.", "sg->pl", chain)
    assert "„pozdě“ was changed" in p[0]
    p = AT.check_transform(tl, src, "Staří sousedé přišli velmi pozdě.", "sg->pl", chain)
    assert "words were added or removed" in p[0]
    p = AT.check_transform(tl, src, "Staří sousedé přišli pozdě. Konec.", "sg->pl", chain)
    assert "sentences" in p[0]
    with pytest.raises(Reject):
        AT.check_transform(tl, src, "Staří sousedé přišli pozdě.", "sg->pl", [[0, 3, "Sta"]])


# ----------------------------------------------------------------------------- review regressions

def _chain(text, words):
    out, cur = [], 0
    for w in words:
        k = text.index(w, cur)
        out.append([k, k + len(w), w])
        cur = k + len(w)
    return out


def test_tense_keeps_the_person(tool):
    tl = FakeUdpipe(None)
    src = "Celý den jsem seděl doma a četl knihu."
    chain = _chain(src, ["seděl", "četl"])
    persons = [[s, e, "1", "Sing"] for s, e, _f in chain]
    assert AT.check_transform(tl, src, "Celý den sedím doma a čtu knihu.", "past->present", chain, persons) == []
    p = AT.check_transform(tl, src, "Celý den sedí doma a čte knihu.", "past->present", chain, persons)
    assert len(p) == 2 and all("person" in x for x in p), p


def test_number_excludes_coordinated_subjects(treebank):
    assert A.subject_chain(tokens_of(ud_doc(5, ["c1"]))) == (None, "a coordinated subject")


def test_number_pronouns_keep_person_and_case(treebank, tool):
    toks = tokens_of(ud_doc(6, ["p1"]))
    a, why = A.subject_chain(toks)
    assert why == "" and [toks[i]["form"] for i in a["chain"]] == ["Starý", "student", "čekal", "mu"]
    tl = FakeUdpipe(None)
    src = "Starý student čekal, až mu přinesou oběd."
    chain = _chain(src, ["Starý", "student", "čekal", "mu"])
    assert AT.check_transform(tl, src, "Staří studenti čekali, až jim přinesou oběd.", "sg->pl", chain) == []
    p = AT.check_transform(tl, src, "Staří studenti čekali, až nám přinesou oběd.", "sg->pl", chain)
    assert p and "„nám“ is not a form of the same word as „mu“" in p[0]
    # outside the chain a pronoun never changes
    p = AT.check_transform(tl, src, "Staří studenti čekali, až jim přinesou oběd.", "sg->pl", chain[:3])
    assert p and "„mu“ was changed" in p[0]
    # a pronoun with another possible antecedent before it
    t = [dict(x) for x in toks]
    t[4] = {**t[4], "upos": "NOUN", "lemma": "soused", "form": "soused", "feats": {"Number": "Sing"}}
    assert A.subject_chain(t)[1].startswith("a pronoun with another possible antecedent")


def test_teacher_gender_on_silver_annotation_needs_opt_in():
    """#66: narrator chains from the UDPipe annotation gave wrong gender targets in about 1 of 25-33
    accepted records; gender on silver documents is drawn only with silver_gender: true."""
    from czech_gen.det import agreement as A
    from czech_gen.teacher_ext.agreement_transform import teacher_categories
    allowed = list(A.DIRECTION)
    assert teacher_categories({}, True, allowed) == ["gender", "number", "tense"]
    assert teacher_categories({}, False, allowed) == ["number", "tense"]
    assert teacher_categories({"silver_gender": True}, False, allowed) == ["gender", "number", "tense"]
    assert teacher_categories({"parameters": {"category": "gender"}}, False, allowed) == []
