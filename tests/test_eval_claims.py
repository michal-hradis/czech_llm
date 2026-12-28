"""Atomic claims and their verification (#36): the claim annotation (ext.atomic_claims), the
derived sem.claim_verify / sem.nli instances with blind teacher verification, the ext.statements
projection, and presentation of the records. Mock teachers only."""

import copy
import json
import re

import pytest

from czech_gen.evaluation.claims import ClaimsTeacher, claims_target, edit_size
from czech_gen.interfaces import Reject
from czech_gen.present.compose import Presenter
from czech_gen.run import Run
from czech_gen.validate import check_record
from czech_tasks.checks import check_output

from test_teacher_gen import CAT, Mock, config, numbered_sentences, pool  # noqa: F401

CLAIMS = {
    "ext.atomic_claims": {"n": 6, "sampler": "generic_text", "generator": "claims_teacher", "length_words": [40, 200],
                          "parameters": {"include_inferred": {"choice": {True: 1, False: 1}},
                                         "structure": {"choice": {"claims": 1, "with_triples": 1}}}},
    "sem.claim_verify": {"n": 6, "from_task": "ext.atomic_claims", "sampler": "claims_to_verify",
                         "generator": "claim_verifier", "length_words": [20, 200], "retrieval_docs": 200,
                         "parameters": {"claim_kind": {"choice": {"supported": 1, "refuted": 1, "not_enough_info": 1}},
                                        "n_passages": {"choice": {1: 1, 2: 2}}}},
    "sem.nli": {"n": 6, "from_task": "ext.atomic_claims", "sampler": "claims_to_nli", "generator": "nli_verifier",
                "length_words": [10, 120]},
    "ext.statements": {"n": 4, "from_task": "ext.atomic_claims", "sampler": "statements_from_claims",
                       "generator": "statements_projection",
                       "parameters": {"statement_type": {"choice": {"fact": 1, "opinion": 1}}}},
}


def _claim(sent: str) -> str:
    return " ".join(sent.split()[:20])


class ClaimsMock:
    """Claims = the sentences (first 20 words); odd sentences are opinions. A contradiction negates
    the first claim; the unstated claim is about the first word of the first sentence. The verifier
    answers from what it wrote (`wrong` flips the verdict of one kind)."""

    def __init__(self, wrong: str | None = None):
        self.truth = {}                                     # claim -> (verdict, its sentence)
        self.wrong = wrong

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Decompose the Czech passage" in c:
            sents = numbered_sentences(c.split("SENTENCES:\n", 1)[1].split("\n\nJSON:", 1)[0])
            claims = []
            for k, s in enumerate(sents[:8], 1):
                claims.append({"claim": _claim(s), "type": "opinion" if k % 2 == 0 else "fact", "explicit": True,
                               "sentence": k, "subject": "X" if k == 1 else None, "relation": "je" if k == 1 else None,
                               "object": "Y" if k == 1 else None})
                self.truth[_claim(s)] = ("supported", " ".join(s.split()[:20]))
            neg = "Není pravda, že " + claims[0]["claim"]
            uns = f"{sents[0].split()[0]} vlastní modrý automobil."
            self.truth[neg] = ("refuted", " ".join(sents[0].split()[:20]))
            self.truth[uns] = ("not_enough_info", None)
            return json.dumps({"claims": claims, "contradictions": [{"claim": 1, "text": neg, "change": "negation"}],
                               "unstated": [{"text": uns, "sentence": 1}]}, ensure_ascii=False)
        if c.startswith("Decide whether the claim"):
            claim = re.search(r"CLAIM: (.*)", c).group(1)
            v, quote = self.truth[claim]
            if v == self.wrong:
                return json.dumps({"verdict": "not_enough_info", "evidence": []})
            ev = []
            if quote:
                blocks = re.split(r"(?m)^\[(\w+)\]\n", c.split("PASSAGES:\n", 1)[1])
                num = next(blocks[i] for i in range(1, len(blocks), 2) if quote in " ".join(blocks[i + 1].split()))
                ev = [{"passage": int(num), "quote": quote}]
            return json.dumps({"verdict": v, "evidence": ev}, ensure_ascii=False)
        if c.startswith("Decide the relation"):
            hyp = re.search(r"HYPOTHESIS: (.*)", c).group(1)
            v = self.truth[hyp][0]
            label = {"supported": "entailment", "refuted": "contradiction", "not_enough_info": "neutral"}[v]
            return json.dumps({"label": label})
        raise AssertionError(c[:60])


def _run(pool, tmp_path, teacher, spec=None):  # noqa: F811
    run = Run(config(spec or CLAIMS), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)                                     # the derived tasks from the annotations
        run.teacher_run(st, out / "teacher", send=mock)
        run.generate(st)
        recs = list(st.records().values())
    return run, recs, mock


def test_claims_chain(pool, tmp_path):  # noqa: F811
    run, recs, mock = _run(pool, tmp_path, ClaimsMock())
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == set(CLAIMS)
    for tid, rs in by.items():
        assert {r["validation"]["status"] for r in rs} == {"accepted"}, (tid, [r["validation"] for r in rs])
    ann_calls = [c for c in mock.calls if "Decompose the Czech passage" in c["messages"][1]["content"]]
    assert len(ann_calls) == len(by["ext.atomic_claims"])        # derived tasks ask no claims again
    p = Presenter(CAT)
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        ex = p.example(r, seed=0, epoch=0)
        assert ex is not None, r["task_id"]
    for r in by["sem.claim_verify"]:
        kind = r["parameters"]["claim_kind"]
        assert r["target"]["verdict"] == {"supported": "podporováno", "refuted": "vyvráceno",
                                          "not_enough_info": "nedostatek informací"}[kind]
        assert bool(r["target"]["evidence"]) == (kind != "not_enough_info")
        for e in r["target"]["evidence"]:
            assert r["input"]["passages"][e["source_id"]][e["start"]:e["end"]] == e["text"]
    for r in by["ext.atomic_claims"]:
        t = r["target"]
        assert ("zpusob" in t["fields"]) == (r["parameters"]["include_inferred"] is True)
        assert ("subjekt" in t["fields"]) == (r["parameters"]["structure"] == "with_triples")
        assert all(x["doklad"] in r["input"]["text"] for x in t["records"])
        ex = p.example(r, seed=0, epoch=0)
        fmt = ex["meta"]["rendering"]
        assert check_output("records", fmt, ex["messages"][-1]["content"], fields=t["fields"],
                            sources={"text": r["input"]["text"]}) == [] or fmt != "json"
    for r in by["sem.nli"]:
        # the hypothesis was written from the whole passage: recorded as an unshown context
        ctx = [x for x in r["sources"] if x["field"] == "hypothesis_context"]
        assert len(ctx) == 1 and ctx[0]["role"] == "context" and "hypothesis_context" not in r["input"]
        d = next(x for x in r["derived"] if x["field"] == "hypothesis")
        assert d["from"] == ["premise", "hypothesis_context"] and d["label_from"] == "verifier"          # the default
        assert r["target"]["construction"] == r["target"]["verifier"]
    for r in by["ext.statements"]:
        lab = {"fact": "fakt", "opinion": "názor"}[r["parameters"]["statement_type"]]
        assert all(s["label"] == lab for s in r["target"]["spans"])


def test_blind_disagreement_is_skipped_in_the_agreement_subset(pool, tmp_path):  # noqa: F811
    spec = copy.deepcopy(CLAIMS)
    spec["sem.claim_verify"]["label_from"] = "agreement"
    _, recs, _ = _run(pool, tmp_path, ClaimsMock(wrong="refuted"), spec)
    ver = [r for r in recs if r["task_id"] == "sem.claim_verify"]
    refuted = [r for r in ver if r["parameters"]["claim_kind"] == "refuted"]
    assert refuted and all(r["validation"]["status"] == "skipped" for r in refuted)
    assert all("differs from the construction" in r["validation"]["problems"][0] for r in refuted)
    assert all(r["validation"]["status"] == "accepted" for r in ver if r not in refuted)


def test_verifier_labels_keep_disagreements(pool, tmp_path):  # noqa: F811
    """label_from: verifier (the default) takes the blind verdict for the context shown, the
    construction is kept as a diagnostic; nothing is skipped."""
    spec = copy.deepcopy(CLAIMS)
    spec["sem.claim_verify"]["parameters"]["claim_kind"] = {"choice": {"refuted": 1}}
    run = Run(config(spec), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(ClaimsMock(wrong="refuted"))
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.generate(st)
        recs = list(st.records().values())
    ver = [r for r in recs if r["task_id"] == "sem.claim_verify"]
    assert ver and all(r["validation"]["status"] == "accepted" for r in ver)
    for r in ver:
        assert r["target"]["construction"] == "refuted" and r["target"]["verifier"] == "not_enough_info"
        assert r["target"]["verdict"] == "nedostatek informací" and r["target"]["evidence"] == []
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
    with pytest.raises(Exception, match="label_from"):
        bad = copy.deepcopy(CLAIMS)
        bad["sem.nli"]["label_from"] = "construction"
        Run(config(bad), pool, CAT)


def test_modality_edits_are_not_contradictions_when_only_agreement_is_kept():
    import random

    from czech_gen.evaluation.claims import pick_hypothesis
    ann = {"claims": [{"claim": "Může pršet.", "explicit": True, "start": 0, "end": 11}],
           "contradictions": [{"claim": 0, "text": "Bude pršet.", "change": "modality"}], "unstated": []}
    assert pick_hypothesis(ann, "refuted", random.Random(0), exclude_changes=("modality",)) is None
    assert pick_hypothesis(ann, "refuted", random.Random(0))["change"] == "modality"


def _inst(text, params=None):
    return {"task_id": "ext.atomic_claims", "parameters": params or {}, "input": {"text": text}}


def test_annotation_checks():
    t = ClaimsTeacher()
    text = "Most stál 180 milionů korun. Starosta ho považuje za krásný."
    ok = {"claims": [{"claim": "Most stál 180 milionů korun.", "type": "fact", "explicit": True, "sentence": 1},
                     {"claim": "Starosta považuje most za krásný.", "type": "opinion", "explicit": True, "sentence": 2},
                     {"claim": "Most existuje.", "type": "fact", "explicit": False, "sentence": 1}],
          "contradictions": [{"claim": 1, "text": "Most stál 250 milionů korun.", "change": "quantity"},
                             {"claim": 1, "text": "Most stál 180 milionů korun a byl postaven v roce 1990 firmou "
                                                  "Novák a synové z Brna.", "change": "date"},
                             {"claim": 3, "text": "Most neexistuje.", "change": "negation"}],
          "unstated": [{"text": "Most má modré zábradlí.", "sentence": 1}]}
    v = t.parse(_inst(text), json.dumps(ok, ensure_ascii=False))
    notes = t.take_notes()
    assert [c["text"] for c in v["contradictions"]] == ["Most stál 250 milionů korun."]
    assert any("changing" in n for n in notes) and any("inferred" in n for n in notes)
    tg = claims_target(v, {"include_inferred": False, "claim_types": "all"}, text)
    assert [r["druh"] for r in tg["records"]] == ["fakt", "názor"]
    assert tg["records"][0]["doklad"] == "Most stál 180 milionů korun."
    tg = claims_target(v, {"include_inferred": True, "claim_types": "facts_only", "structure": "with_triples"}, text)
    assert [r["zpusob"] for r in tg["records"]] == ["výslovně", "odvozeně"] and "subjekt" in tg["fields"]
    # a quantity edit to a number the sentence states supports the claim: dropped
    same = dict(ok, contradictions=[{"claim": 1, "text": "Most stál 180 korun.", "change": "quantity"}])
    assert t.parse(_inst(text), json.dumps(same, ensure_ascii=False))["contradictions"] == []
    for bad in ({"claims": []},
                {"claims": [{"claim": "x", "type": "fact", "explicit": True, "sentence": 7}]},
                {"claims": [{"claim": "x", "type": "fakt", "explicit": True, "sentence": 1}]},
                {"claims": [{"claim": "x", "type": "fact", "explicit": True, "sentence": 1}] * 2}):
        with pytest.raises(Reject):
            t.parse(_inst(text), json.dumps(bad, ensure_ascii=False))
    assert edit_size("a b c d", "a x c d") == 1 and edit_size("a b", "a b c d") == 2


def test_evidence_sentences_scripts_and_length():
    t = ClaimsTeacher()
    text = "Jan Novák přijel do Kyjeva (Київ). On tam otevřel školu. Škola má sto žáků."
    ann = {"claims": [
        # the referent is in sentence 1: the evidence spans sentences 1-2
        {"claim": "Jan Novák otevřel školu v Kyjevě.", "type": "fact", "explicit": True, "sentence": 2, "also": [1]},
        # a name in the script of the source is fine
        {"claim": "Novák přijel do města Київ.", "type": "fact", "explicit": True, "sentence": 1, "also": []},
        {"claim": "Škola Jana Nováka v Kyjevě, kterou otevřel poté, co přijel do Kyjeva, má podle textu "
                  "celkem sto žáků, kteří do ní chodí každý den od pondělí do pátku a učí se tam číst, psát a "
                  "počítat a také zpívat, kreslit, malovat, tančit a hrát na housle a na klavír.", "type": "fact", "explicit": True, "sentence": 3, "also": [7, "x"]}],
        "contradictions": [], "unstated": []}
    v = t.parse(_inst(text), json.dumps(ann, ensure_ascii=False))
    notes = t.take_notes()
    assert any("a claim of" in n for n in notes)                   # long: a note, not a rejection
    assert v["claims"][2]["also"] == []                             # invalid numbers dropped
    tg = claims_target(v, {"include_inferred": False}, text)
    doklad = {r["tvrzeni"]: r["doklad"] for r in tg["records"]}
    assert doklad["Jan Novák otevřel školu v Kyjevě."] == "Jan Novák přijel do Kyjeva (Київ). On tam otevřel školu."
    assert doklad["Novák přijel do města Київ."] == "Jan Novák přijel do Kyjeva (Київ)."
    # letters of a script the source does not have: rejected
    greek = {"claims": [{"claim": "Škola má sto žáků (εκατό).", "type": "fact", "explicit": True, "sentence": 3}]}
    with pytest.raises(Reject):
        t.parse(_inst(text), json.dumps(greek, ensure_ascii=False))


def test_statement_sentences_are_unmixed():
    from czech_gen.evaluation.claims import statement_sentences
    ann = {"claims": [{"type": "fact", "explicit": True, "start": 0, "end": 10},
                      {"type": "opinion", "explicit": True, "start": 0, "end": 10},     # a mixed sentence
                      {"type": "fact", "explicit": True, "start": 11, "end": 20},
                      {"type": "opinion", "explicit": False, "start": 11, "end": 20},   # inferred: ignored
                      {"type": "assumption", "explicit": True, "start": 21, "end": 30}]}
    assert statement_sentences(ann, "fact") == [(11, 20)]
    assert statement_sentences(ann, "opinion") == [(0, 10)]


def test_verifier_descriptions_follow_label_from_and_keep_provenance():
    """The coverage text describes the default label_from (verifier labels), not agreement only;
    the descriptions are not part of the generator identity, so versions stay unchanged."""
    from czech_gen.evaluation import claims
    assert claims.DEFAULT_LABEL_FROM == "verifier"
    for g, version, prompt in ((claims.ClaimVerifier, "2", "verify-2"), (claims.NliVerifier, "2", "nli-2")):
        text = " ".join(g.checks)
        assert "label_from verifier (default)" in text and "label_from agreement" in text
        assert (g.version, g.prompt_version) == (version, prompt)


def test_claim_cap_scales_with_the_passage():
    """#66 wave 2 (#142 pilot): 12 claims, or one per 10 words of a longer passage (at most 24)."""
    from czech_gen.evaluation.claims import max_claims
    assert max_claims("slovo " * 60) == 12 and max_claims("slovo " * 150) == 15 and max_claims("slovo " * 400) == 24
    t = ClaimsTeacher()
    text = " ".join(f"Obec číslo {i} má školu a kostel a hřbitov a rybník u lesa." for i in range(1, 11))   # 130 words
    claims = [{"claim": f"Obec číslo {i} má školu.", "type": "fact", "explicit": True, "sentence": i} for i in range(1, 11)]
    claims += [{"claim": f"Obec číslo {i} má kostel.", "type": "fact", "explicit": True, "sentence": i} for i in range(1, 4)]
    assert len(t.parse(_inst(text), json.dumps({"claims": claims}, ensure_ascii=False))["claims"]) == 13
    assert "at most 13 claims" in t.request(_inst(text))["messages"][1]["content"]
    more = claims + [{"claim": f"Obec číslo {i} má rybník.", "type": "fact", "explicit": True, "sentence": i}
                     for i in range(1, 3)]
    with pytest.raises(Reject, match="15 claims, at most 13"):
        t.parse(_inst(text), json.dumps({"claims": more}, ensure_ascii=False))
