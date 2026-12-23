"""Tool-silver morphology (#52): one stored tool annotation of general-corpus documents, reused by
the tool_silver routes of six tasks. A rule-based stand-in for UDPipe (FakeUdpipe) writes real
CoNLL-U with TokenRange offsets; the real UDPipe model is tested only when it is installed."""

from __future__ import annotations

import json
import re

import pytest

from czech_gen.det import morph_tool as M
from czech_gen.det import tool_annotation as T
from czech_gen.run import Run
from czech_gen.store import read_records
from czech_gen.validate import check_record
from test_gen_det import CAT, accepted, config, det_pool  # noqa: F401  (fixture)

ADP = {"k", "z", "v", "na", "po", "při", "do", "pro", "přes", "s", "ze", "u", "ve", "o", "podél"}
CONJ = {"a": "CCONJ", "nebo": "CCONJ", "že": "SCONJ", "aby": "SCONJ", "kromě": "ADP"}
CALLS: list[str] = []


def _tag(form: str) -> tuple[str, str, str]:
    """(lemma, upos, feats) by simple rules: enough structure for every projection."""
    low = form.lower()
    if not re.match(r"\w", form):
        return form, "PUNCT", "_"
    if form.isdigit():
        return form, "NUM", "NumForm=Digit|NumType=Card"
    if low in ADP:
        return low, "ADP", "AdpType=Prep|Case=Loc"
    if low in CONJ:
        return low, CONJ[low], "_"
    if low == "se":
        return "se", "PRON", "Case=Acc|PronType=Prs|Reflex=Yes|Variant=Short"
    if re.search(r"(l|la|lo|li|ly)$", low) and len(low) > 3:
        neg = low.startswith("ne")
        lemma = (low[2:] if neg else low).rstrip("aoiy").rstrip("l") + "t"
        return lemma, "VERB", f"Gender=Masc|Number=Sing|Polarity={'Neg' if neg else 'Pos'}|Tense=Past|VerbForm=Part|Voice=Act"
    if re.search(r"(ní|ný|ná|né|ské|ský|ská|ého|ou)$", low):
        return low[:-2] + "ý" if low.endswith(("ná", "né", "ská", "ské")) else low, "ADJ", \
            "Case=Nom|Degree=Pos|Gender=Fem|Number=Sing|Polarity=Pos"
    if form[0].isupper() and low not in ("na", "po"):
        return form, "PROPN", "Case=Nom|Gender=Masc|Animacy=Anim|Number=Sing"
    lemma = low[:-1] + "a" if low.endswith(("y", "u")) and len(low) > 4 else low
    return lemma, "NOUN", f"Case={'Acc' if low.endswith('u') else 'Nom'}|Gender=Fem|Number=Sing"


class FakeUdpipe:
    """CoNLL-U as UDPipe writes it (tokenizer=ranges): words, punctuation, sentence ends at . ! ?"""

    def __init__(self, model, parse=True):
        self.parse = parse

    def __call__(self, text, offset=0):
        CALLS.append(text[:20])
        lines, i = [], 0
        for m in re.finditer(r"\w+|[^\w\s]", text):
            i += 1
            lemma, upos, feats = _tag(m.group())
            head, rel = (0, "root") if i == 1 else (1, {"NOUN": "obj", "ADJ": "amod", "PUNCT": "punct",
                                                        "PROPN": "nsubj", "VERB": "conj"}.get(upos, "advmod"))
            lines.append(f"{i}\t{m.group()}\t{lemma}\t{upos}\t_\t{feats}\t{head}\t{rel}\t_\tTokenRange={m.start()}:{m.end()}")
            if m.group() in ".!?":
                lines.append("")
                i = 0
        return T.parse_conllu("\n".join(lines) + "\n\n", text, offset)


@pytest.fixture
def tool_env(tmp_path, monkeypatch):
    model = tmp_path / "fake.udpipe"
    model.write_bytes(b"fake model")
    monkeypatch.setattr(T, "Udpipe", FakeUdpipe)
    T._STORES.clear()
    CALLS.clear()
    yield {"store": str(tmp_path / "store"), "model": str(model)}
    T._STORES.clear()


def tool(tid: str, n: int, sampler: str, generator: str, conf: dict, **over) -> dict:
    return {tid: {"n": n, "route": "tool_silver", "sampler": sampler, "generator": generator, "annotation": conf,
                  **over}}


def all_tasks(conf: dict) -> dict:
    return {
        **tool("morph.lemmatize", 4, "tool_sentences", "tool_annotation", conf, length_words=[5, 40],
               parameters={"mode": {"choice": {"all_words": 1, "selected": 1}}}),
        **tool("morph.pos_tag", 3, "tool_sentences", "tool_annotation", conf, length_words=[5, 40]),
        **tool("morph.feature_identify", 3, "tool_sentences", "tool_annotation", conf, length_words=[4, 40]),
        **tool("morph.text_restore", 4, "text_restore_from_lemmas", "restore_from_tool_lemmas", {},
               from_task="morph.lemmatize", unchanged_share=0.0,
               parameters={"mode": {"choice": {"all_words": 1, "selected": 1}},
                           "features": {"choice": {"none": 1, "given": 1}}}),
        **tool("morph.word_extract", 3, "tool_word_passages", "tool_word_spans", conf, length_words=[5, 40],
               parameters={"criterion": {"choice": {"upos": 1, "feature": 1}}, "result": "nonempty"}),
        **tool("ext.lexical_match", 2, "tool_lexical_passages", "tool_lexical_spans", conf, length_words=[5, 40],
               parameters={"operation": "occurrences", "matching": "any_form", "occurrence": "all",
                           "result": "nonempty"}),
    }


def run_all(pool, path, tasks):
    for spec in tasks.values():
        if not spec["annotation"]:
            del spec["annotation"]
    run = Run(config(tasks, 0), pool, CAT)
    with run.open(path, "test") as st:
        for _ in range(2):
            run.sample(st)
            run.generate(st)
    return run, read_records(path)


# ----------------------------------------------------------------------------- the store

CONLLU_MWT = """# text = Abychom šli.
1-2\tAbychom\t_\t_\t_\t_\t_\t_\t_\tTokenRange=0:7
1\tAby\taby\tSCONJ\tJ,\t_\t3\tmark\t_\t_
2\tbychom\tbýt\tAUX\tVc\tMood=Cnd|Number=Plur|Person=1\t3\taux\t_\t_
3\tšli\tjít\tVERB\tVp\tPolarity=Pos\t0\troot\t_\tSpaceAfter=No|TokenRange=8:11
4\t.\t.\tPUNCT\tZ:\t_\t3\tpunct\t_\tTokenRange=11:12

1\tŠpatně\tšpatně\tADV\tDg\t_\t0\troot\t_\tTokenRange=13:19

"""


def test_conllu_with_ranges_and_multiword_tokens():
    text = "Abychom šli. Spatne."
    sents, dropped = T.parse_conllu(CONLLU_MWT, text, offset=100)
    assert dropped == 1                     # "Špatně" is not the text at 13:19: dropped, not repaired
    ((a, b, toks, mwts),) = sents
    assert (a, b) == (100, 112)
    assert [t[0] for t in toks] == ["Aby", "bychom", "šli", "."]
    assert toks[0][7:] == [100, 107] and toks[1][7:] == [100, 107]     # words of the multiword token
    assert mwts == [[1, 2, "Abychom", 100, 107]]
    assert toks[2][:3] == ["šli", "jít", "VERB"] and toks[2][5:7] == [0, "root"] and toks[0][5:7] == [3, "mark"]


def test_multiword_token_ending_a_sentence_does_not_leak_into_the_next():
    text = "Šel jsem, abychom. Ano."
    conllu = ("1\tŠel\tjít\tVERB\t_\t_\t0\troot\t_\tTokenRange=0:3\n"
              "2\tjsem\tbýt\tAUX\t_\t_\t1\taux\t_\tTokenRange=4:8\n"
              "3\t,\t,\tPUNCT\t_\t_\t1\tpunct\t_\tTokenRange=8:9\n"
              "4-5\tabychom\t_\t_\t_\t_\t_\t_\t_\tTokenRange=10:17\n"
              "4\taby\taby\tSCONJ\t_\t_\t1\tmark\t_\t_\n"
              "5\tbychom\tbýt\tAUX\t_\t_\t1\taux\t_\tSpaceAfter=No\n"
              "\n"
              "1\tAno\tano\tPART\t_\t_\t0\troot\t_\tTokenRange=19:22\n"
              "2\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\tTokenRange=22:23\n\n")
    sents, dropped = T.parse_conllu(conllu, text)
    assert dropped == 0 and len(sents) == 2
    (a1, b1, t1, m1), (a2, b2, t2, m2) = sents
    assert m1 == [[4, 5, "abychom", 10, 17]] and t1[-1][7:] == [10, 17]
    # the next sentence's ids start at 1 again: its words are not inside the previous multiword token
    assert m2 == [] and [t[0] for t in t2] == ["Ano", "."] and [t[7:] for t in t2] == [[19, 22], [22, 23]]
    assert (a2, b2) == (19, 23)


def test_workers_keep_one_tool_per_model_and_parser_setting(tool_env, det_pool, tmp_path, monkeypatch):   # noqa: F811
    """One process filling two stores of different configurations (cmd_annotate, --workers 1)
    annotates each with its own tool."""
    made = []

    class Tagged(FakeUdpipe):
        def __init__(self, model, parse=True):
            super().__init__(model, parse)
            self.model = str(model)
            made.append((self.model, parse))

        def __call__(self, text, offset=0):
            sents, dropped = super().__call__(text, offset)
            for s in sents:
                for t in s[2]:
                    t[6] = f"{t[6]}|{'parse' if self.parse else 'tag'}|{self.model[-8:]}"
            return sents, dropped

    monkeypatch.setattr(T, "Udpipe", Tagged)
    monkeypatch.setattr(T, "_WORKER", {})
    other = tmp_path / "other.udpipe"
    other.write_bytes(b"another model")
    docs = [d for d in det_pool.docs() if d["source"] == "wikipedia"][:2]
    a = T.AnnotationStore(tmp_path / "a", tool_env["model"], parse=True)
    b = T.AnnotationStore(tmp_path / "b", other, parse=False)
    T.annotate_docs(a, docs)
    T.annotate_docs(b, docs)
    assert len(made) == 2 and {p for _, p in made} == {True, False}
    for st, want in ((a, f"parse|{str(tool_env['model'])[-8:]}"), (b, f"tag|{str(other)[-8:]}")):
        rels = {t["deprel"].split("|", 1)[1] for d in docs for _, s in st.sentences(d) for t in s["tokens"]}
        assert rels == {want}


def test_windows_are_paragraph_runs_and_depend_only_on_the_document():
    pars = [" ".join(["Věta číslo jedna je tady."] * 8) for _ in range(6)]
    doc = {"id": "x:1", "text": "\n\n".join(pars)}
    assert T.window(doc, 10**6) == (0, len(doc["text"]))
    w = T.window(doc, 500)
    assert w == T.window(dict(doc), 500) and w[1] - w[0] <= 500
    assert doc["text"][w[0]:w[1]] in doc["text"].split("\n\n") or "\n\n" in doc["text"][w[0]:w[1]]
    assert doc["text"][w[0]:w[1]].startswith("Věta") and doc["text"][w[0]:w[1]].endswith(".")


def test_store_annotates_once_and_resumes(tool_env, det_pool):   # noqa: F811
    doc = next(d for d in det_pool.docs() if d["source"] == "wikipedia")
    st = T.AnnotationStore(tool_env["store"], tool_env["model"])
    sents = st.ensure(doc)
    assert sents and len(CALLS) == 1
    st.ensure(doc)
    assert len(CALLS) == 1
    st.close()
    again = T.AnnotationStore(tool_env["store"], tool_env["model"])
    assert doc["id"] in again and len(CALLS) == 1
    for (a, b), s in again.sentences(doc):
        assert doc["text"][a:b] == s["text"] and s["tokens"][0]["id"] == 1
        assert all(t["form"] in s["text"] for t in s["tokens"])
    # a changed document text is an error that says what to do, never silently unusable
    changed = {**doc, "text_sha1": "0" * 40}
    with pytest.raises(T.StoreError, match="--refresh"):
        again.sentences(changed)
    with pytest.raises(T.StoreError, match="--refresh"):
        again.ensure(changed)
    with pytest.raises(T.StoreError, match="--refresh"):
        T.annotate_docs(again, [changed])
    rep = T.annotate_docs(again, [changed], refresh=True)
    assert rep["refreshed"] == 1 and again.sentences(changed) and not again.changed(changed)
    reopened = T.AnnotationStore(tool_env["store"], tool_env["model"])
    assert reopened.entry(doc["id"])["text_sha1"] == "0" * 40          # the refreshed entry wins
    # another configuration in the same directory is refused
    with pytest.raises(T.StoreError):
        T.AnnotationStore(tool_env["store"], tool_env["model"], parse=False)


def test_annotate_in_advance_gives_the_same_entries(tool_env, det_pool, tmp_path):   # noqa: F811
    docs = [d for d in det_pool.docs() if d["source"] in ("wikipedia", "wikisource")][:4]
    a = T.AnnotationStore(tmp_path / "a", tool_env["model"])
    rep = T.annotate_docs(a, docs, workers=1)
    assert rep["documents"] == 4 and rep["tokens"] > 0 and rep["dropped_sentences"] == 0
    assert T.annotate_docs(a, docs, workers=1)["documents"] == 0          # resumed: nothing left
    b = T.AnnotationStore(tmp_path / "b", tool_env["model"])
    for d in docs:
        b.ensure(d)
        assert a.sentences(d) == b.sentences(d)


# ----------------------------------------------------------------------------- the routes

def test_every_tool_route_gives_silver_records(tool_env, det_pool, tmp_path):   # noqa: F811
    run, recs = run_all(det_pool, tmp_path / "r", all_tasks(tool_env))
    for tid in run.specs:
        acc = accepted(recs, tid)
        assert acc, (tid, [r["validation"] for r in recs.values() if r["task_id"] == tid][:2])
        for r in acc:
            g = r["generation"]
            assert g["route"] == "tool_silver" and g["label_quality"] == "silver"
            assert not check_record(r, det_pool, CAT, run.generators[tid], run.expected_provenance())
            assert r["sources"][0]["source"] != "ud"
            if tid == "morph.text_restore":
                assert g["upstream"]["route"] == "tool_silver" and "fake.udpipe" in g["upstream"]["tool"]
                assert r["sources"][0]["text_origin"] != "ocr"
            else:
                assert g["tools"]["udpipe"]["model"] == "fake.udpipe"
    # one annotation per document, whatever the number of tasks reading it
    st = T.store_of(tool_env)
    assert len(CALLS) == len(st)


def test_targets_are_the_stored_annotation(tool_env, det_pool, tmp_path):   # noqa: F811
    run, recs = run_all(det_pool, tmp_path / "r", all_tasks(tool_env))
    st = T.store_of(tool_env)
    for r in accepted(recs, "morph.lemmatize"):
        main = r["sources"][0]
        doc = det_pool.get(main["doc_id"])
        stored = [t for (a, b), s in st.sentences(doc) if a >= main["start"] and b <= main["end"] for t in s["tokens"]]
        assert [(t["form"], t["lemma"], t["upos"]) for t in r["target"]["tokens"]] == \
            [(t["form"], t["lemma"], t["upos"]) for t in stored]
    given = [r for r in accepted(recs, "morph.text_restore") if r["parameters"]["features"] == "given"]
    assert given and all(" | " in e["original"] for r in given for e in r["target"]["edits"][:1])


def test_tool_records_are_reproducible(tool_env, det_pool, tmp_path):   # noqa: F811
    _, a = run_all(det_pool, tmp_path / "a", all_tasks(tool_env))
    _, b = run_all(det_pool, tmp_path / "b", all_tasks(tool_env))
    key = lambda recs: {k: (r["input"], r["target"]) for k, r in recs.items()}     # noqa: E731
    assert key(a) == key(b)


def test_tool_routes_need_a_store_and_the_route(tool_env, det_pool):   # noqa: F811
    from czech_gen.sample import SpecError
    t = tool("morph.pos_tag", 1, "tool_sentences", "tool_annotation", tool_env)
    del t["morph.pos_tag"]["annotation"]
    with pytest.raises(SpecError):
        Run(config(t, 0), det_pool, CAT)
    t = tool("morph.pos_tag", 1, "tool_sentences", "ud_annotation", tool_env)
    with pytest.raises(SpecError):
        Run(config(t, 0), det_pool, CAT)


def test_a_changed_annotation_fails_validation(tool_env, det_pool, tmp_path):   # noqa: F811
    run, recs = run_all(det_pool, tmp_path / "r", all_tasks(tool_env))
    r = json.loads(json.dumps(accepted(recs, "morph.pos_tag")[0]))
    r["target"]["tokens"][0]["upos"] = "X" if r["target"]["tokens"][0]["upos"] != "X" else "NOUN"
    assert check_record(r, det_pool, CAT, run.generators["morph.pos_tag"], run.expected_provenance())


# ----------------------------------------------------------------------------- the real tool

def test_real_udpipe_alignment():
    pytest.importorskip("ufal.udpipe")
    model = T.data_path(T.DEFAULT_MODEL)
    if not model.exists():
        pytest.skip("UDPipe model not installed")
    text = "Dne 1. září zahájila provoz nová škola, abychom se učili.\nNa­vrh přijat."
    sents, dropped = T.Udpipe(model)(text, 10)
    assert dropped == 0 and sents
    for a, b, toks, mwts in sents:
        assert all(text[t[7] - 10:t[8] - 10] == t[0] for t in toks if not any(m[0] <= 0 for m in mwts)) or mwts
        assert all(text[m[3] - 10:m[4] - 10] == m[2] for m in mwts)
    words = [t for s in sents for t in s[2]]
    assert ("abychom" in {m[2] for s in sents for m in s[3]}) and any(t[1] == "zahájit" for t in words)


def test_features_are_harmonized_with_the_treebank_release():
    assert T.harmonize("NOUN", {"Case": "Nom", "Polarity": "Pos"}) == {"Case": "Nom"}
    assert T.harmonize("ADJ", {"Polarity": "Neg"}) == {"Polarity": "Neg"}
    assert T.harmonize("AUX", {"Mood": "Ind"}) == {"Mood": "Ind", "Aspect": "Imp"}
