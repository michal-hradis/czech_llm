"""Benchmark (#4): corruptions, metrics, parsers, scoring protocol, case building, judge protocol."""

import json
import random

import pytest

from czech_bench import cases as C
from czech_bench import corrupt, judge, metrics as M
from czech_bench.parse import parse
from czech_bench.score import derived, evaluate_case, summarize
from czech_bench.text import mask_years, split_sentences, strip_diacritics

# ----------------------------------------------------------------------------- fixtures

SENTS = [
    "Ve městě se konal velký trh, na který přijeli kupci z celé země.",
    "Starosta města otevřel slavnost krátkou řečí o historii obce.",
    "Potom se lidé rozešli k jednotlivým stánkům a začali nakupovat.",
    "Večer hrála na náměstí hudba a mladí lidé tančili až do noci.",
    "Druhý den ráno bylo náměstí prázdné a uklízeči sbírali odpadky.",
    "Kupci odjeli domů a město se vrátilo ke svému obvyklému životu.",
    "O rok později se trh konal znovu a byl ještě větší než předtím.",
    "Kronikář zapsal do knihy, že takový trh město dosud nezažilo.",
]
OLD = ["Wšickni lidé w té krajině gsau pracowití a žiwí se rolnictwjm a řemesly.",
       "Když přissel král do města, uwjtali geg měssťané s welkau slawau a radostj.",
       "Potom se wssichni sessli w kostele a modlili se za zdrawj panowníka.",
       "Na to odgel král do swého hradu, kde zůstal přes celau zimu."]


def doc(i, text, source="wikipedia", period="2010+", origin="born_digital", genre="encyclopedic", **kw):
    d = {"id": f"{source}:{i}", "source": source, "text": text, "period": period, "text_origin": origin,
         "genre": genre, "split": "test", "component": f"doc:{source}:{i}", "meta": {}, "variants": {}}
    d.update(kw)
    return d


def para(k, n=4, pool=SENTS):
    return " ".join(pool[(k + j) % len(pool)] for j in range(n))


@pytest.fixture()
def docs(tmp_path, monkeypatch):
    out = []
    for i in range(12):
        out.append(doc(i, "\n\n".join(para(i + j, 4) for j in range(3))))
        out.append(doc(i, "\n\n".join(para(i + j, 5) for j in range(3)), source="wikisource", period="1850-1899",
                       origin="transcription", genre="fiction"))
        out.append(doc(i, "\n".join(OLD * 3), source="semant", period="1800-1849", origin="ocr", genre="periodical",
                       meta={"record_type": "periodicalitem", "year_semantics": "publication year from catalogue"}))
        cs = "\n".join(SENTS[:6])
        en = "\n".join(f"English sentence number {k} about the market in the town and its people." for k in range(6))
        out.append(doc(i, cs, source="wmt", origin="born_digital", genre="news", variants={"en": en},
                       meta={"original_language": "en" if i % 2 else "cs"}, split="train" if i % 3 else "test"))
    # one UD document with its CoNLL-U file
    ud_dir = tmp_path / "ud" / "UD_Czech-PDT"
    ud_dir.mkdir(parents=True)
    conllu = []
    sent_ids = []
    for k in range(4):
        sid = f"d1-s{k}"
        sent_ids.append(sid)
        conllu += [f"# sent_id = {sid}", "# text = Malí psi běželi rychle domů.",
                   "1\tMalí\tmalý\tADJ\t_\t_\t_\t_\t_\t_", "2\tpsi\tpes\tNOUN\t_\t_\t_\t_\t_\t_",
                   "3\tběželi\tběžet\tVERB\t_\t_\t_\t_\t_\t_", "4\trychle\trychle\tADV\t_\t_\t_\t_\t_\t_",
                   "5\tdomů\tdomů\tADV\t_\t_\t_\t_\t_SpaceAfter=No", "6\t.\t.\tPUNCT\t_\t_\t_\t_\t_\t_", ""]
    (ud_dir / "cs_pdt-ud-test.conllu").write_text("\n".join(conllu), encoding="utf-8")
    monkeypatch.setattr(C, "RAW_DIR", tmp_path)
    out.append(doc("PDT/d1", "Malí psi běželi rychle domů. " * 4, source="ud", period="1990-2009", genre="news",
                   meta={"ud": {"treebank": "UD_Czech-PDT", "file": "cs_pdt-ud-test.conllu", "sent_ids": sent_ids}}))
    return out


SPEC = {
    "version": "test-0", "dataset_version": "vX", "seed": 0, "max_per_component": 1,
    "tasks": {
        "corr.ocr_correct": {"builder": "ocr_correct", "n": 3, "quotas": {"1850-1899": 3},
                             "instruction": {"seed": 2}, "representation": "corrected_text",
                             "params": {"words": [20, 80], "noise_shares": {"clean": 0.2, "medium": 0.8}}},
        "corr.diacritics_restore": {"builder": "diacritics_restore", "n": 4, "quotas": {"contemporary": 2, "historical": 2},
                                    "instruction": {"seed": 2}, "representation": "corrected_text",
                                    "params": {"words": [20, 80], "unchanged_share": 0.0},
                                    "format_variants": {"n": 2, "representations": ["inline_corrections"]}},
        "corr.spelling_correct": {"builder": "spelling_correct", "n": 3, "quotas": {"contemporary": 3},
                                  "instruction": {"seed": 2}, "representation": "corrected_text",
                                  "params": {"words": [20, 80], "errors": [1, 3], "clean_share": 0.0, "vocab_min_count": 2}},
        "corr.whitespace_hyphenation": {"builder": "whitespace_hyphenation", "n": 2, "quotas": {"contemporary": 2},
                                        "instruction": {"seed": 2}, "representation": "corrected_text",
                                        "params": {"words": [20, 80], "width": [20, 30], "boundary_errors": [0, 1],
                                                   "unchanged_share": 0.0}},
        "seg.reorder": {"builder": "reorder", "n": 3, "quotas": {"contemporary": 2, "historical": 1},
                        "instruction": {"seed": 1}, "representation": "id_sequence",
                        "params": {"sentences": [4, 6], "sentence_words": [4, 30]},
                        "format_variants": {"n": 2, "representations": ["json_ids", "reordered_text", "tagged_items"]}},
        "morph.lemmatize": {"builder": "lemmatize", "n": 1, "quotas": {"contemporary": 1},
                            "instruction": {"seed": 2}, "representation": "lemmatized_text",
                            "params": {"words": [5, 20], "sentences": [1, 2]},
                            "format_variants": {"n": 1, "representations": ["json_tokens", "word_slash"]}},
        "cls.period_estimate": {"builder": "period_estimate", "n": 3, "quotas": {"1800-1849": 3},
                                "instruction": {"seed": 2}, "representation": "label_only", "params": {"words": [20, 80]},
                                "format_variants": {"n": 1, "representations": ["json"]}},
        "tr.translate": {"builder": "translate", "n": 4, "quotas": {"en-cs": 2, "cs-en": 2},
                         "instruction": {"en-cs": {"seed": 3}, "cs-en": {"text": "Přelož text do angličtiny."}},
                         "representation": "plain", "params": {"lines": [3, 4]},
                         "format_variants": {"n": 1, "representations": ["json_wrapper"]}},
        "sum.abstractive": {"builder": "summarize", "n": 2, "quotas": {"contemporary": 2}, "instruction": {"seed": 3},
                            "representation": "plain", "params": {"words": [60, 200], "sentences": 3}},
        "hist.modernize": {"builder": "modernize", "n": 2, "quotas": {"1850-1899": 2}, "instruction": {"seed": 2},
                           "representation": "plain", "params": {"words": [20, 80]}},
    },
}


@pytest.fixture()
def built(docs):
    return C.build_cases(json.loads(json.dumps(SPEC)), docs, vocab_fn=lambda m: set())


# ----------------------------------------------------------------------------- text and corruption

def test_sentence_splitter_and_masking():
    s = split_sentences("Narodil se 28. října 1918 v Praze. Studoval např. práva atd. Potom odešel. Konec!")
    assert s == ["Narodil se 28. října 1918 v Praze.", "Studoval např. práva atd. Potom odešel.", "Konec!"]
    assert mask_years("Roku 1848 a dne 12. 3. 1920, léta MDCCCLX.") == "Roku [rok] a dne [datum], léta [rok]."


def test_ocr_noise_is_deterministic_and_keeps_lines():
    text = "\n".join(SENTS[:4])
    a = corrupt.ocr_noise(text, 0.05, random.Random(1))
    b = corrupt.ocr_noise(text, 0.05, random.Random(1))
    assert a == b and a != text and a.count("\n") == text.count("\n")


def test_spelling_errors_avoid_known_words_and_invert():
    text = SENTS[0]
    vocab = {w.lower() for w in text.split()}
    noisy, edits = corrupt.spelling_errors(text, 3, random.Random(3), vocab)
    assert noisy != text and len(edits) == 3
    for e in edits:
        assert noisy[e["start"]:e["end"]] == e["original"] and e["original"].lower() not in vocab


def test_reflow_hyphenates_but_keeps_letters():
    pars = [para(0, 4), "Česko-slovenský vztah byl dlouho velmi složitý a proměnlivý."]
    out = corrupt.reflow(pars, 25, random.Random(0))
    assert "-\n" in out and "\n\n" in out
    proj = lambda s: "".join(c for c in s if c.isalpha())
    assert proj(out) == proj("".join(pars))
    assert all(len(line) <= 26 for line in out.split("\n"))
    assert "Česko-slovenský" in out.replace("-\n", "")         # real hyphen never split


@pytest.mark.parametrize("src,tgt", [("a b c", "a x c"), ("a b c", "a bc"), ("a bc d", "a b c d"),
                                     ("muze byt", "může být")])
def test_word_edits_rebuild_target(src, tgt):
    edits = corrupt.word_edits(src, tgt)
    out, cur = [], 0
    for e in edits:
        out.append(src[cur:e["start"]])
        out.append(e["replacement"])
        cur = e["end"]
    out.append(src[cur:])
    assert " ".join("".join(out).split()) == tgt
    assert all(src[e["start"]:e["end"]] == e["original"] and e["original"] for e in edits)


# ----------------------------------------------------------------------------- metrics

def test_text_edit_scores():
    src, ref = "Byl tu velky dum a stara zahrada.", "Byl tu velký dům a stará zahrada."
    s = M.text_edit_scores(src, ref, "Byl tu velký dům a stara zahrada.")
    agg = derived(M.aggregate([s]))
    assert agg["edit_precision"] == 1.0 and agg["edit_recall"] == pytest.approx(2 / 3)
    assert agg["cer"] == pytest.approx(1 / len(ref)) and 0 < agg["error_reduction"] < 1
    wrong = M.text_edit_scores(src, ref, "Byl tu velky dům, a stará zahrada.")      # one right, one wrong
    assert derived(M.aggregate([wrong]))["edit_precision"] == 0.5
    clean = M.text_edit_scores(ref, ref, "Byl tu velký dům a stará Zahrada.")
    assert clean["false_change"] == (1.0, 1)
    copy = derived(M.aggregate([M.text_edit_scores(src, ref, src)]))
    assert copy["edit_precision"] == 1.0 and copy["edit_f05"] == 0.0           # no edits proposed


def test_ordering_and_label_scores():
    assert M.ordering_scores(["A", "B", "C"], ["A", "B", "C"])["exact"] == (1.0, 1)
    rev = M.ordering_scores(["A", "B", "C"], ["C", "B", "A"])
    assert rev["pairwise"] == (0.0, 1) and M.kendall_tau(["A", "B", "C"], ["C", "B", "A"]) == -1
    assert M.ordering_scores(["A", "B", "C"], ["A", "B"])["pairwise"] == (0, 1)         # not a permutation
    order = ["a", "b", "c", "d"]
    assert M.label_scores("b", "d", order)["abs_distance"] == (2, 1)
    assert M.label_scores("b", "xyz", order)["abs_distance"] == (3, 1)


def test_lemma_scores_alignment_and_alternatives():
    gold = [{"lemma": "náš", "upos": "DET"}, {"lemma": "pes", "upos": "NOUN"}, {"lemma": "běžet", "upos": "VERB"}]
    gold[0]["lemma"] = "můj"
    s = M.lemma_scores(gold, ["náš", "Pes", "běžet"])
    assert s["lemma_acc"] == (3, 3)
    s = M.lemma_scores(gold, ["pes", "běžet"])                           # a missing word is aligned around
    assert s["lemma_acc"] == (2, 3) and s["lemma_acc_content"] == (2, 2)


def test_bootstrap_ci_brackets_the_mean():
    scores = [{"acc": (float(i % 2), 1)} for i in range(40)]
    lo, hi = M.bootstrap_ci(scores, "acc")
    assert lo < 0.5 < hi


# ----------------------------------------------------------------------------- building

def test_build_is_deterministic_and_respects_quotas(built, docs):
    again = C.build_cases(json.loads(json.dumps(SPEC)), docs, vocab_fn=lambda m: set())
    assert json.dumps(built, sort_keys=True) == json.dumps(again, sort_keys=True)
    main = [c for c in built if c["variant"] == "main"]
    for tid, t in SPEC["tasks"].items():
        assert sum(c["task_id"] == tid for c in main) == t["n"], tid
    comps = [(c["task_id"], c["documents"][0]["component"]) for c in main]
    assert len(comps) == len(set(comps))                                 # one case per component and task
    ids = [c["case_id"] for c in built]
    assert len(ids) == len(set(ids))


def test_cases_use_test_split_or_wmt_and_hide_the_target(built):
    for c in built:
        for d in c["documents"]:
            assert d["split"] == "test" or d["source"] == "wmt"
        prompt = c["messages"][0]["content"]
        if c["task_id"].startswith("corr.") and c["target"]["text"] != c["input"]["text"]:
            assert c["target"]["text"] not in prompt
        if c["task_id"] == "cls.period_estimate":
            assert not any(ch.isdigit() and len(w) == 4 for w in c["input"]["text"].split() for ch in w[:1])


def test_reorder_ids_carry_no_information(built):
    for c in built:
        if c["task_id"] == "seg.reorder" and c["variant"] == "main":
            assert c["target"]["order"] != sorted(c["target"]["order"])
            assert list(c["input"]["items"]) == sorted(c["input"]["items"])     # ids in presentation order


def test_diacritics_input_is_stripped_target(built):
    for c in built:
        if c["task_id"] == "corr.diacritics_restore":
            assert strip_diacritics(c["target"]["text"]) == c["input"]["text"]


def test_format_variants_pair_with_main_cases(built):
    main = {c["case_id"]: c for c in built if c["variant"] == "main"}
    variants = [c for c in built if c["variant"] == "format"]
    assert variants
    for v in variants:
        b = main[v["base_case_id"]]
        assert v["input"] == b["input"] and v["target"] == b["target"]
        assert v["instruction"]["core"] == b["instruction"]["core"]
        assert v["instruction"]["format_clause"] != b["instruction"]["format_clause"]
    assert any("heldout_format" in v["slices"] for v in variants if v["representation"] == "tagged_items")


# ----------------------------------------------------------------------------- scoring protocol

def _preds(built, kind):
    from czech_bench.cli import baseline_output
    return {c["case_id"]: {"id": c["case_id"], "output": baseline_output(c, kind)} for c in built}


def test_oracle_is_valid_and_perfect(built):
    preds = _preds(built, "oracle")
    results = [evaluate_case(c, preds[c["case_id"]]) for c in built]
    assert all(r["format_valid"] for r in results), [r["format_errors"] for r in results if not r["format_valid"]]
    summ = summarize(built, results, preds)["tasks"]
    best = {"higher": 1.0, "lower": 0.0}
    for tid, t in summ.items():
        if t["primary"] in (None, "judge"):
            continue
        v = t["strict"][t["primary"]]
        assert v == pytest.approx(100.0 if tid == "tr.translate" else best[t["better"]]), tid
        for rep, fr in (t.get("format_robustness") or {}).items():
            assert fr["format_valid"] == 1.0, (tid, rep)


def test_copy_baseline_scores_below_oracle(built):
    preds = _preds(built, "copy")
    results = [evaluate_case(c, preds[c["case_id"]]) for c in built]
    summ = summarize(built, results, preds)["tasks"]
    assert summ["seg.reorder"]["strict"]["exact"] == 0.0
    assert summ["corr.diacritics_restore"]["strict"]["word_acc"] < 1.0
    assert summ["tr.translate"]["constraints"]["output_language"] < 1.0


def test_invalid_format_scores_as_empty_but_lenient_recovers(built):
    c = next(c for c in built if c["task_id"] == "seg.reorder" and c["variant"] == "main")
    gold = ", ".join(c["target"]["order"])
    fenced = evaluate_case(c, {"output": f"```\n{gold}\n```"})
    assert not fenced["format_valid"]
    assert fenced["strict"]["exact"] == (0, 1) and fenced["lenient"]["exact"] == (1.0, 1)
    missing = evaluate_case(c, None)
    assert missing["format_errors"] == ["missing output"] and missing["strict"]["pairwise"] == (0, 1)
    lab = next(c for c in built if c["task_id"] == "cls.period_estimate" and c["variant"] == "main")
    r = evaluate_case(lab, {"output": lab["target"]["labels"][0] + "."})
    assert not r["format_valid"] and r["strict"]["accuracy"] == (0.0, 1) and r["lenient"]["accuracy"] == (1.0, 1)


def test_parsers_map_renderings_to_one_prediction(built):
    from czech_bench.cases import reference_output
    by_base: dict = {}
    for c in built:
        if c["task_id"] in ("seg.reorder", "morph.lemmatize"):
            p, errs = parse(c, reference_output(c))
            assert not errs
            by_base.setdefault(c["base_case_id"] or c["case_id"], []).append((c["representation"], p))
    for preds in by_base.values():
        orders = [json.dumps(p.get("order")) for _, p in preds if "order" in p]
        assert len(set(orders)) <= 1


def test_translation_constraints(built):
    c = next(c for c in built if c["task_id"] == "tr.translate" and c["parameters"]["direction"] == "cs-en")
    ok = evaluate_case(c, {"output": c["target"]["text"]})
    assert ok["constraints"] == {"lines_kept": True, "output_language": True}
    one_line = evaluate_case(c, {"output": c["target"]["text"].replace("\n", " ")})
    assert one_line["constraints"]["lines_kept"] is False


# ----------------------------------------------------------------------------- judge

def _summary_answer(src, claims_bad=False):
    return json.dumps({"claims": [
        {"claim": "Ve městě byl trh.", "label": "supported", "evidence": src[:30].strip()},
        {"claim": "Hrála hudba.", "label": "supported", "evidence": "  ".join(src.split()[3:9]).upper()},
        {"claim": "Všichni odjeli na Měsíc.", "label": "unsupported", "evidence": None}],
        "omissions": [], "language_errors": []})


def test_judge_parse_and_scores(built):
    c = next(c for c in built if c["task_id"] == "sum.abstractive")
    src = c["input"]["text"]
    out = "Ve městě byl trh. Hrála hudba. Všichni odjeli na Měsíc."
    ann, probs = judge.parse_judgement("summary_faithfulness", f"```json\n{_summary_answer(src)}\n```", src, out)
    assert ann is not None and not probs
    s = judge.judge_scores("summary_faithfulness", ann, out)
    assert s["faithful"] == (0.0, 1) and s["hallucination_rate"] == (1, 3)
    assert s["supported_evidence_found"] == (2, 2) and s["no_omission"] == (1.0, 1)
    assert judge.parse_judgement("summary_faithfulness", "not json", src, out)[0] is None


@pytest.mark.parametrize("judge_name,answer,problem", [
    ("modernization", "{}", "missing list"),                                     # not "no errors"
    ("modernization", '{"meaning_errors": [], "archaisms_left": [], "unnecessary_changes": []}', "language_errors"),
    ("modernization", '{"meaning_errors": [{"type": "wrong", "source": "a", "output": "b"}], "archaisms_left": [],'
                      ' "unnecessary_changes": [], "language_errors": []}', "not in"),
    ("modernization", '{"meaning_errors": [{"type": "changed", "source": null, "output": "b"}], "archaisms_left": [],'
                      ' "unnecessary_changes": [], "language_errors": []}', "quotation from the source"),
    ("modernization", '{"meaning_errors": "none", "archaisms_left": [], "unnecessary_changes": [],'
                      ' "language_errors": []}', "not a list"),
    ("summary_faithfulness", '{"claims": [], "omissions": [], "language_errors": []}', "empty"),
    ("summary_faithfulness", '{"claims": [{"claim": "x", "label": "supported", "evidence": null}],'
                             ' "omissions": [], "language_errors": []}', "quotation from the source"),
    ("summary_faithfulness", '{"claims": [{"claim": "x", "label": "great", "evidence": "y"}],'
                             ' "omissions": [], "language_errors": []}', "not in"),
    ("translation_adequacy", '{"errors": [{"type": "omission", "severity": "big", "source": "a", "output": null}]}',
     "not in"),
    ("translation_adequacy", '{"errors": [{"type": "mistranslation", "severity": "major", "source": "a",'
                             ' "output": null}]}', "quotation from the output"),
])
def test_judge_answers_are_validated_strictly(judge_name, answer, problem):
    ann, probs = judge.parse_judgement(judge_name, answer, "a b c", "b c d")
    assert ann is None and any(problem in p for p in probs), probs


@pytest.mark.parametrize("answer", [
    '{"claims": [{"claim": "x", "label": ["supported"], "evidence": "a"}], "omissions": [], "language_errors": []}',
    '{"claims": [{"claim": "x", "label": {"v": "supported"}, "evidence": "a"}], "omissions": [], "language_errors": []}',
    '{"claims": [{"claim": "x", "label": ["unsupported"], "evidence": null}], "omissions": [], "language_errors": []}',
    '{"claims": [{"claim": ["x"], "label": "supported", "evidence": ["a"]}], "omissions": [], "language_errors": []}',
])
def test_judge_unhashable_values_are_invalid_not_a_crash(answer):
    ann, probs = judge.parse_judgement("summary_faithfulness", answer, "a b c", "b c d")
    assert ann is None and probs


def test_judge_unhashable_condition_field():
    ans = '{"meaning_errors": [{"type": ["added"], "source": null, "output": "d"}], "archaisms_left": [],' \
          ' "unnecessary_changes": [], "language_errors": []}'
    ann, probs = judge.parse_judgement("modernization", ans, "a b c", "b c d")
    assert ann is None and any("not in" in p for p in probs) and any("quotation from the source" in p for p in probs)


def test_judge_answer_optional_quotes():
    ok = '{"meaning_errors": [{"type": "added", "source": null, "output": "d"}], "archaisms_left": [],' \
         ' "unnecessary_changes": [], "language_errors": []}'
    ann, probs = judge.parse_judgement("modernization", ok, "a b c", "b c d")
    assert ann and not probs and ann["meaning_errors"][0]["_quote_ok"] == {"output": True}


def test_judge_punctuation_quote_counts_where_it_occurs():
    def ans(q):
        return json.dumps({"meaning_errors": [], "archaisms_left": [], "unnecessary_changes": [],
                           "language_errors": [{"output": q}]})
    out = "Věta první.\n\n."                                      # a stray period in the output
    ann, probs = judge.parse_judgement("modernization", ans("."), "Věta první.", out)
    assert ann and not probs and ann["language_errors"][0]["_quote_ok"] == {"output": True}
    assert judge.parse_judgement("modernization", ans("  "), "Věta první.", out)[0] is None   # blank: no quotation
    for q in ("…", '"'):                                           # a placeholder: a quotation that is not found
        ann, _ = judge.parse_judgement("modernization", ans(q), "Věta první.", out)
        assert ann["language_errors"][0]["_quote_ok"] == {"output": False}
    ann, _ = judge.parse_judgement("modernization", ans("."), "Věta první", "Věta první")    # no "." there
    assert ann["language_errors"][0]["_quote_ok"] == {"output": False}


def test_dropped_sentence_leaves_no_stray_period():
    t = "První věta je zde. Druhá věta je tady. Třetí věta končí."
    for seed in range(6):
        d = judge.perturb(t, "dropped_sentence", random.Random(seed), "")
        assert d["old"] not in d["text"] and ". ." not in d["text"] and not d["text"].startswith(".")
        assert t[slice(*d["base_span"])].strip() == d["old"]


def test_judge_summary_counts_every_case_and_marks_incomplete(built):
    cs = [c for c in built if c["task_id"] == "sum.abstractive" and c["variant"] == "main"]
    assert len(cs) >= 2
    out = "Ve městě byl trh. Hrála hudba. Všichni odjeli na Měsíc."
    preds = {c["case_id"]: {"output": out} for c in cs}
    preds[cs[0]["case_id"]] = {"output": ""}                       # invalid candidate output
    judgements = {f"{c['case_id']}#summary_faithfulness": {"output": _summary_answer(c["input"]["text"])}
                  for c in cs[1:]}
    res, retry = judge.judge_summary(built, preds, judgements, {"sum.abstractive"})
    t = res["sum.abstractive"]
    assert t["complete"] and not retry and t["candidate_invalid"] == 1 and t["judged"] == len(cs) - 1
    assert t["metrics"]["faithful"] == 0.0                         # the invalid output counts as a failure
    judgements[f"{cs[1]['case_id']}#summary_faithfulness"] = {"output": "{}"}
    res, retry = judge.judge_summary(built, preds, judgements, {"sum.abstractive"})
    t = res["sum.abstractive"]
    assert not t["complete"] and t["judge_invalid"] == 1 and [r["case_id"] for r in retry] == [cs[1]["case_id"]]
    assert t["judged"] == len(cs) - 2                              # not silently scored as "no errors"


def test_perturbations_inject_known_errors():
    rng = random.Random(0)
    t = "V roce 1920 byl Karel starostou a pan Václav byl radním. Město mělo 500 obyvatel. Pak přišla válka."
    p = judge.perturb(t, "number", rng, "")
    (a, b), = p["output_spans"]
    assert p["text"] != t and p["text"][a:b] == p["new"] and t[slice(*p["base_span"])] == p["old"]
    assert "nebyl" in judge.perturb(t, "negation", random.Random(1), "")["text"]
    swapped = judge.perturb(t, "name_swap", rng, "")["text"]
    assert swapped != t and (swapped.count("Karel"), swapped.count("Václav")) in ((2, 0), (0, 2))
    d = judge.perturb(t, "dropped_sentence", rng, "")
    assert len(split_sentences(d["text"])) == 2 and d["old"] not in d["text"]
    for k in range(3):                     # no stray punctuation of the dropped sentence is left
        d = judge.perturb(t, "dropped_sentence", random.Random(k), "")
        assert ". ." not in d["text"] and not d["text"].startswith(".") and d["text"].strip()[-1] == "."
    assert judge.find_spans(".", "Ano. Ne") == [(3, 4)] and judge.find_spans("„Ne.“", "Ano. Ne") == [(5, 7)]
    # a quoted sentence goes with its quotation marks, wherever it is
    q = "První věta. „Druhá věta.“ Třetí věta."
    left = {judge.perturb(q, "dropped_sentence", random.Random(k), "")["text"] for k in range(20)}
    assert left == {"„Druhá věta.“ Třetí věta.", "První věta. Třetí věta.", "První věta. „Druhá věta.“"}, left
    add = judge.perturb(t, "added_sentence", rng, SENTS[0])
    assert add["text"].endswith(SENTS[0]) and add["text"][slice(*add["output_spans"][0])] == SENTS[0]
    lines = judge.perturb("a b.\nc d.\ne f.", "dropped_sentence", random.Random(0), "", lines=True)
    assert lines["text"].count("\n") == 1 and "line" in lines


def test_punctuation_only_quotation_is_valid():
    """A judge that quotes a stray period: the judgement is valid and the quotation is found."""
    src, out = "Byl tu dům. Stál dlouho.", "Byl tu dům. . Stál dlouho."
    ans = json.dumps({"meaning_errors": [], "archaisms_left": [], "unnecessary_changes": [],
                      "language_errors": [{"output": "."}]})
    ann, problems = judge.parse_judgement("modernization", ans, src, out)
    assert problems == [] and ann["language_errors"][0]["_quote_ok"] == {"output": True}
    for empty in ("", "  "):
        bad = json.dumps({"meaning_errors": [], "archaisms_left": [], "unnecessary_changes": [],
                          "language_errors": [{"output": empty}]})
        assert judge.parse_judgement("modernization", bad, src, out)[0] is None


def _validation_answer(x, located: bool):
    """A judgement that reports an error of the expected category, at the injected error or not."""
    flag = x["perturbation"] != "none"
    loc = x["location"]
    out = x["output"]
    span = loc["output_spans"][0] if loc["output_spans"] else None
    if span and located:
        oq = out[span[0]:span[1]]
    else:                                   # a quotation elsewhere in the output
        ws = out.split()
        oq = next((q for q in (" ".join(ws[i:i + 3]) for i in range(len(ws)))
                   if not span or not judge._overlaps(judge.find_spans(q, out), [span])), ws[0])
    if x["judge"] == "summary_faithfulness":
        claim = (loc.get("inserted") or loc.get("sentence") or "nic") if located else "Úplně jiné tvrzení zde."
        return json.dumps({"claims": [{"claim": claim, "label": "contradicted" if flag else "supported",
                                       "evidence": out.split()[0]}], "omissions": [], "language_errors": []})
    if x["judge"] == "modernization":
        if x["perturbation"] == "dropped_sentence":
            item = {"type": "omitted", "source": x["_source_quote"] if located else "zzz", "output": None}
        else:
            item = {"type": "changed", "source": "x", "output": oq}
        return json.dumps({"meaning_errors": [item] if flag else [], "archaisms_left": [],
                           "unnecessary_changes": [], "language_errors": []})
    if x["perturbation"] == "dropped_sentence":
        item = {"type": "omission", "severity": "major", "source": x["_source_quote"] if located else "zzz", "output": None}
    else:
        item = {"type": "mistranslation", "severity": "major", "source": "x", "output": oq}
    return json.dumps({"errors": [item] if flag else []})


def test_validation_report_requires_the_injected_error(built):
    # replicate the few fixture cases so that every perturbation kind is drawn
    many = [{**c, "case_id": f"{c['case_id']}-{k}"} for k in range(6) for c in built
            if c["task_id"] in judge.TASK_JUDGE and c["variant"] == "main"]
    v = judge.validation_cases(many)
    kinds = {(x["judge"], x["perturbation"]) for x in v}
    assert {k for _, k in kinds} >= set(judge.PERTURBATIONS) - {"name_swap"}, kinds   # fixture: few names
    cases = {c["case_id"]: c for c in many}
    for x in v:
        if x["perturbation"] == "dropped_sentence":
            a, b = x["location"]["source_spans"][0]
            x["_source_quote"] = cases[x["case_id"]]["input"]["text"][a:b]
    for located in (True, False):
        answers = {x["id"]: {"output": _validation_answer(x, located), "model": "judge-x"} for x in v}
        rep = judge.validation_report(v, answers, cases)
        for k, r in rep["rows"].items():
            if r["perturbation"] == "none":
                assert r["rate"] == 0.0, k
            else:
                assert r["category_hit_rate"] == 1.0, k
                assert r["rate"] == (1.0 if located else 0.0), (k, located)
        assert all(j["accepted"] == located for j in rep["judges"].values())
        # the controls report nothing, so nothing is reported at the injection places either
        assert all(j["located_false_alarm"]["hit"] == 0 for j in rep["judges"].values()
                   if "located_false_alarm" in j)
        assert rep["judge_config"]["runs"] == [{"model": "judge-x", "provider": None, "settings": None}]
    answers = {x["id"]: {"output": "{}"} for x in v}
    rep = judge.validation_report(v, answers, cases)
    assert all(j["invalid_rate"] == 1.0 and not j["accepted"] for j in rep["judges"].values())


# ----------------------------------------------------------------------------- parsing and units

def test_reordered_text_consumes_whole_items():
    from czech_bench.parse import parse
    items = {"A": "Je to tak.", "B": "Řekl: Je to tak.", "C": "Odešel."}
    case = {"target_type": "ordering", "representation": "reordered_text", "input": {"items": items}}
    assert parse(case, "Řekl: Je to tak. Odešel. Je to tak.")[0] == {"order": ["B", "C", "A"]}
    assert parse(case, "Řekl: Je to tak. Odešel. Je to tak. Navíc.")[0] is None
    assert parse(case, "Řekl: Je to tak. Odešel.")[0] is None
    assert parse(case, "1. Řekl: Je to tak.\n2. Odešel.\n3. Je to tak.")[0] is None
    assert parse(case, "1. Řekl: Je to tak.\n2. Odešel.\n3. Je to tak.", lenient=True)[0] == {"order": ["B", "C", "A"]}
    assert parse(case, "Tady je pořadí: Řekl: Je to tak. Odešel. Je to tak.", lenient=True)[0] is None


def test_sentence_exact_needs_the_same_number_of_lemmas():
    gold = [{"lemma": "pes", "upos": "NOUN"}, {"lemma": "běžet", "upos": "VERB"}]
    s = M.lemma_scores(gold, ["pes", "a", "běžet"])
    assert s["lemma_acc"] == (2, 2) and s["sentence_exact"] == (0.0, 1) and s["count_match"] == (0.0, 1)
    assert M.lemma_scores(gold, ["pes", "běžet"])["sentence_exact"] == (1.0, 1)


def test_lemma_renderings_share_units(built):
    from czech_tasks.render import anchor_tokens
    for c in built:
        if c["task_id"] == "morph.lemmatize":
            assert C._one_word_per_token(anchor_tokens(c["target"]["tokens"], c["input"]["text"]), c["input"]["text"])
    assert not C._one_word_per_token(anchor_tokens(
        [{"form": "1990", "lemma": "1990", "upos": "NUM"}, {"form": "–", "lemma": "–", "upos": "PUNCT"},
         {"form": "2000", "lemma": "2000", "upos": "NUM"}], "1990–2000"), "1990–2000")


def test_output_budgets_fit_every_rendering(built):
    for c in built:
        ref = C.reference_output(c)
        size = len(ref) if ref is not None else len(c["input"]["text"])
        # >= 1.5x headroom at 2 characters per token (the worst measured for Czech references)
        assert c["max_output_tokens"] >= 1.5 * size / 2, c["case_id"]


def test_compare_only_identical_case_sets():
    from czech_bench.report import compare, comparable_tasks

    def res(model, val, sets, version="v"):
        t = {"primary": "accuracy", "better": "higher", "strict": {"accuracy": val}, "lenient": {"accuracy": val}}
        return {"model": model, "benchmark_version": version, "case_sets": sets,
                "summary": {"tasks": {k: t for k in sets}, "overall": {"format_valid": 1.0, "cost": {}}}}
    a = res("a", 0.9, {"x": "1", "y": "2", "z": "3"})
    b = res("b", 0.5, {"x": "1", "y": "other"})
    ok, excluded = comparable_tasks([a, b])
    assert ok == ["x"] and set(excluded) == {"y", "z"}
    assert "mean rank** (1 tasks)" in compare([a, b])
    with pytest.raises(ValueError):
        compare([a, res("b", 0.5, {"x": "1"}, version="w")])


# ----------------------------------------------------------------------------- committed manifest

def test_committed_manifest_matches_spec():
    from czech_corpus.utils import REPO_ROOT
    spec = C.load_spec()
    m = json.loads((REPO_ROOT / "benchmark" / spec["version"] / "manifest.json").read_text(encoding="utf-8"))
    assert m["benchmark_version"] == spec["version"] and m["dataset_version"] == spec["dataset_version"]
    assert m["counts"]["by_task"] == {t: s["n"] for t, s in spec["tasks"].items()}
    assert len(m["cases"]) == m["counts"]["cases"]
    ex = json.loads((REPO_ROOT / "benchmark" / spec["version"] / "exclusions.json").read_text(encoding="utf-8"))
    assert ex["splits"] == ["test"] and "wmt" in ex["sources"]
    assert {d for c in m["cases"] for d in c["documents"]} == set(ex["documents"])


def test_committed_splits_match_the_dataset():
    import gzip as gz
    from czech_corpus.utils import DATASET_DIR, REPO_ROOT
    data = DATASET_DIR / "v0.2" / "splits"
    if not data.exists():
        pytest.skip("dataset v0.2 not available")
    for s in ("train", "validation", "test"):
        with gz.open(REPO_ROOT / "splits" / "v0.2" / f"{s}.ids.txt.gz", "rt", encoding="utf-8") as f:
            assert f.read() == (data / f"{s}.ids.txt").read_text(encoding="utf-8"), s
