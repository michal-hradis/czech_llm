"""bench-0.2 silver references (#4): selection, annotation stages, agreement rules, freezing,
case building, parsers and metrics of the silver tasks."""

import gzip
import json

import pytest

import silver_mock
from czech_bench import cases as C
from czech_bench import metrics as M
from czech_bench import silver as S
from czech_bench.parse import parse
from czech_bench.score import evaluate_case, summarize

NAMES = ["Novák", "Dvořák", "Svoboda", "Černý", "Procházka", "Kučera", "Veselý", "Horák", "Němec", "Pokorný"]
TOWNS = ["Kolín", "Tábor", "Písek", "Beroun", "Jičín", "Louny", "Kladno", "Most", "Cheb", "Třebíč"]
THINGS = ["pivovar", "školu", "mlýn", "nemocnici", "knihovnu", "divadlo", "továrnu", "muzeum"]


def _sentences(i: int) -> list[str]:
    n, t = NAMES[i % len(NAMES)], TOWNS[(i * 3) % len(TOWNS)]
    out = []
    for k in range(15):
        th = THINGS[(i + k) % len(THINGS)]
        out.append(f"Podle kroniky přijel pan {n} v roce {1850 + i + k} do města {t} a založil tam novou {th} "
                   f"pro místní obyvatele.")
    return out


def _doc(i, stratum):
    src, period, origin, genre = {
        "contemporary": ("wikipedia", "2010+", "born_digital", "encyclopedic"),
        "historical": ("wikisource", "1850-1899", "transcription", "nonfiction"),
        "ocr": ("semant", "1900-1944", "ocr", "periodical")}[stratum]
    ss = _sentences(i)
    text = "\n\n".join(" ".join(ss[j:j + 5]) for j in (0, 5, 10))
    return {"id": f"{src}:{i}", "source": src, "text": text, "period": period, "text_origin": origin, "genre": genre,
            "split": "test", "component": f"doc:{src}:{i}", "meta": {}, "variants": {}}


@pytest.fixture()
def sdocs():
    return [_doc(i, st) for i in range(12) for st in ("contemporary", "historical", "ocr")]


DRAFT = {"contemporary": 3, "historical": 3, "ocr": 3}
SPEC = {
    "version": "test-silver", "dataset_version": "vX", "seed": 0, "max_per_component": 1,
    "silver": {
        "annotators": {"primary": {"model": "mock/primary"}, "secondary": {"model": "mock/secondary"}},
        "tasks": {
            "ext.ner": {"draft": DRAFT, "words": [40, 150]},
            "ret.relevance_classify": {"draft": DRAFT, "candidates": 4, "min_candidates": 3, "no_relevant_share": 0.0},
            "ret.rerank": {"draft": DRAFT, "candidates": 4, "min_candidates": 3},
            "ret.relevant_span_highlight": {"draft": DRAFT, "words": [40, 200], "empty_share": 0.3},
            "ret.grounded_answer": {"draft": DRAFT, "distractors": 1, "unanswerable_share": 0.3},
            "sem.claim_verify": {"draft": DRAFT, "distractors": 1},
        }},
    "tasks": {
        "ext.ner": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                    "instruction": {"seed": 0}, "representation": "span_list",
                    "format_variants": {"n": 2, "representations": ["json_records", "inline_tags"]}},
        "ret.relevance_classify": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                                   "instruction": {"seed": 3}, "representation": "per_item_lines"},
        "ret.rerank": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                       "instruction": {"seed": 0}, "representation": "id_list",
                       "format_variants": {"n": 2, "representations": ["json_ids"]}},
        "ret.relevant_span_highlight": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                                        "instruction": {"seed": 1}, "representation": "span_list"},
        "ret.grounded_answer": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                                "instruction": {"text": "Odpověz na otázku pouze na základě uvedených pasáží."},
                                "representation": "answer_only", "format_variants": {"n": 2, "representations": ["json"]}},
        "sem.claim_verify": {"builder": "silver", "n": 3, "quotas": {"contemporary": 1, "historical": 1, "ocr": 1},
                             "instruction": {"seed": 0}, "representation": "verdict_with_evidence",
                             "format_variants": {"n": 2, "representations": ["json"]}},
    },
}


def _mock(reqs):
    return {r["id"]: r for r in silver_mock.run(reqs)}


@pytest.fixture()
def pipeline(sdocs):
    spec = json.loads(json.dumps(SPEC))
    pool = S.Pool(sdocs)
    items = S.select(spec, sdocs, pool)
    results = _mock(S.draft_requests(items, spec))
    check, assembled, log = S.check_requests(items, results, pool, spec)
    assert not S.bad_ids(log)
    results.update(_mock(check))
    return spec, pool, items, results, assembled


def test_selection_is_deterministic_and_fills_drafts(sdocs):
    spec = json.loads(json.dumps(SPEC))
    a = S.select(spec, sdocs, S.Pool(sdocs))
    b = S.select(spec, sdocs, S.Pool(sdocs))
    assert a == b
    for t in SPEC["silver"]["tasks"]:
        assert sum(i["task_id"] == t for i in a) == 9, t
    reqs = S.draft_requests(a, spec)
    assert len({r["id"] for r in reqs}) == len(reqs)
    assert {r["role"] for r in reqs if r["task_id"] == "ext.ner"} == {"primary", "secondary"}
    assert all(r["annotator"]["model"].startswith("mock/") for r in reqs)


def test_freeze_keeps_agreeing_items_and_builds_valid_cases(pipeline, tmp_path, monkeypatch):
    spec, pool, items, results, assembled = pipeline
    frozen, stats, log = S.freeze(items, results, assembled, spec)
    assert not S.bad_ids(log)
    for t in SPEC["silver"]["tasks"]:
        assert stats["tasks"][t]["kept"] >= 3, (t, stats["tasks"][t])
    ner = [f for f in frozen if f["task_id"] == "ext.ner"]
    assert any(f["annotation"]["disputed"] for f in ner)              # the mock disagrees on one entity
    for f in ner:
        for s in f["target"]["spans"]:
            assert f["input"]["text"][s["start"]:s["end"]] == s["text"]
    rr = next(f for f in frozen if f["task_id"] == "ret.rerank")
    assert set(rr["target"]["ranked"]) == set(rr["input"]["items"]) and len(set(rr["target"]["grades"].values())) > 1
    monkeypatch.setattr(S, "silver_dir", lambda v: tmp_path)
    with gzip.open(tmp_path / "frozen.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(f, ensure_ascii=False) for f in frozen))
    cases = C.build_cases(spec, [], vocab_fn=lambda m: set())
    assert sum(c["variant"] == "main" for c in cases) == 18
    preds = {c["case_id"]: {"output": C.reference_output(c)} for c in cases}
    res = [evaluate_case(c, preds[c["case_id"]]) for c in cases]
    bad = [(r["id"], r["format_errors"]) for r in res if not r["format_valid"]]
    assert not bad
    summ = summarize(cases, res, preds)["tasks"]
    for t, v in summ.items():
        assert v["strict"][v["primary"]] == 1.0, (t, v["strict"])
        for rep, fr in (v.get("format_robustness") or {}).items():
            assert fr["strict"] == 1.0, (t, rep)
    # prompts: query and passages are in the message
    c = next(c for c in cases if c["task_id"] == "sem.claim_verify")
    assert c["messages"][0]["content"].count("Tvrzení:") == 1 and "[1]" in c["messages"][0]["content"]


def test_disagreements_drop_items(pipeline):
    spec, pool, items, results, assembled = pipeline
    claim = next(i for i in items if i["task_id"] == "sem.claim_verify" and i["kind"] == "supported")
    rid = f"silver/{claim['item_id']}#check:secondary"
    results[rid] = {**results[rid], "output": json.dumps({"verdict": "vyvráceno", "evidence": []})}
    hl = next(i for i in items if i["task_id"] == "ret.relevant_span_highlight" and i["kind"] == "positive")
    for role in ("primary", "secondary"):
        results[f"silver/{hl['item_id']}#check:{role}"] = {**results[f"silver/{hl['item_id']}#check:{role}"],
                                                         "output": json.dumps({"relevant": []})}
    frozen, stats, log = S.freeze(items, results, assembled, spec)
    ids = {f["item_id"] for f in frozen}
    assert claim["item_id"] not in ids and hl["item_id"] not in ids
    assert stats["tasks"]["sem.claim_verify"]["dropped"] == {"blind_verdict_differs": 1}
    assert stats["tasks"]["ret.relevant_span_highlight"]["dropped"] == {"target_not_marked_by_both": 1}


def test_invalid_and_missing_answers_are_listed_for_rerun(pipeline):
    spec, pool, items, results, assembled = pipeline
    ner = next(i for i in items if i["task_id"] == "ext.ner")
    rid = f"silver/{ner['item_id']}#draft:secondary"
    results[rid] = {**results[rid], "output": "{}"}                        # not "no entities"
    qa = next(i for i in items if i["task_id"] == "ret.grounded_answer")
    del results[f"silver/{qa['item_id']}#check:secondary"]
    frozen, stats, log = S.freeze(items, results, assembled, spec)
    assert S.bad_ids(log) == {rid, f"silver/{qa['item_id']}#check:secondary"}
    assert ner["item_id"] not in {f["item_id"] for f in frozen}


def test_answers_from_the_wrong_model_are_refused(pipeline):
    spec, pool, items, results, assembled = pipeline
    rid = next(k for k in results if k.endswith("#draft:primary"))
    results[rid] = {**results[rid], "model": "some/teacher"}
    with pytest.raises(ValueError, match="annotator"):
        S.freeze(items, results, assembled, spec)


@pytest.mark.parametrize("kind,answer,ok", [
    ("ner", '{"entities": [{"text": "Karel", "typ": "osoba"}]}', True),
    ("ner", '{"entities": [{"text": "Karel", "typ": "person"}]}', False),
    ("ner", '{"entities": [{"text": "Josef", "typ": "osoba"}]}', False),           # not in the text
    ("ner", '{}', False),
    ("grade", '{"label": "relevantní", "reason": "x"}', True),
    ("grade", '{"label": ["relevantní"], "reason": "x"}', False),
    ("mark", '{"relevant": [1, 2]}', True),
    ("mark", '{"relevant": [0]}', False),
    ("claim", '{"claim": "x", "evidence": "Karel přišel."}', True),
    ("claim", '{"claim": "x", "evidence": "Josef přišel."}', False),
])
def test_annotator_answers_are_validated(kind, answer, ok):
    ctx = {"text": "Karel přišel. Pak odešel.", "n": 2, "kind": "supported"}
    assert (S.validate(kind, answer, ctx)[0] is not None) == ok


# ----------------------------------------------------------------------------- metrics

def test_span_set_scores_typed_overlap_and_ignore():
    gold = [{"text": "Karel Čapek", "label": "osoba"}, {"text": "Praha", "label": "místo"},
            {"text": "1920", "label": "datum"}]
    s = M.span_set_scores(gold, [{"text": "Čapek", "label": "osoba"}, {"text": "Praha", "label": "místo"},
                                 {"text": "Vltava", "label": "místo"}], ignore=["1920", "Vltava"])
    assert s["ner_tp"] == (1, 1) and s["ner_pred"] == (2, 1) and s["ner_gold"] == (2, 1)
    assert s["ner_tp_overlap"] == (2, 1)
    assert M.span_set_scores([], [], invalid=True)["empty_correct"] == (0.0, 1)
    assert M.span_set_scores([], [])["empty_correct"] == (1.0, 1)


def test_char_span_scores():
    src = "První věta. Druhá věta. Třetí věta."
    gold = [{"start": 12, "end": 23}]
    s = M.char_span_scores(src, gold, [{"text": "Druhá věta."}, {"text": "Třetí věta."}], ignore=[{"start": 24, "end": 35}])
    assert s["span_f1"] == (1.0, 1)
    s = M.char_span_scores(src, gold, [{"text": "První věta."}])
    assert s["span_f1"] == (0.0, 1)
    assert M.char_span_scores(src, [], [])["empty_correct"] == (1.0, 1)


def test_ranking_scores():
    g = {"A": 2, "B": 0, "C": 1}
    assert M.ranking_scores(g, ["A", "C", "B"])["ndcg"] == (1.0, 1)
    s = M.ranking_scores(g, ["B", "C", "A"])
    assert s["pairwise"] == (0, 3) and s["top1"] == (0.0, 1) and 0 < s["ndcg"][0] < 1
    e = M.ranking_scores(g, [])
    assert e["ndcg"] == (0.0, 1) and e["pairwise"] == (0, 3)


def test_per_item_and_macro_f1():
    gold = {"A": ["relevantní"], "B": ["nerelevantní"]}
    s = M.per_item_label_scores(gold, {"A": ["relevantní"]}, S.REL_LABELS)
    assert s["item_accuracy"] == (1, 2) and s["binary_accuracy"] == (1, 2)         # B missing: wrong
    agg = M.aggregate([s])
    assert M.macro_f1_from(agg) == pytest.approx((1.0 + 0.0) / 2)


def test_qa_and_verdict_scores():
    src = {"1": "Trh se konal 5. května 1920 v Kolíně."}
    tgt = {"answerable": True, "answers": ["5. května 1920", "5. květen 1920"],
           "evidence": [{"source_id": "1", "start": 0, "end": 36, "text": src["1"][:36]}]}
    s = M.qa_scores(tgt, {"answer": "5. květen 1920", "evidence": [{"text": src["1"]}]}, src, True)
    assert s["qa_score"] == (1.0, 1) and s["evidence_f1"][0] > 0.9
    assert M.qa_scores(tgt, {"answer": None}, src, False)["abstain_on_answerable"] == (1.0, 1)
    un = {"answerable": False, "answers": [], "evidence": []}
    assert M.qa_scores(un, {"answer": None}, src, False)["qa_score"] == (1.0, 1)
    assert M.qa_scores(un, {"answer": ""}, src, False)["qa_score"] == (0.0, 1)    # invalid output
    v = {"verdict": "vyvráceno", "label_set": S.VERDICTS, "evidence": tgt["evidence"]}
    s = M.verdict_scores(v, {"verdict": "vyvráceno", "evidence": [{"source_id": "1", "text": "v Kolíně"}]}, src, True)
    assert s["accuracy"] == (1.0, 1) and 0 < s["evidence_f1"][0] < 1


def test_parsers_of_silver_renderings():
    ner = {"target_type": "spans", "representation": "span_list", "input": {"text": "Karel jel do Prahy."},
           "target": {"label_set": S.NER_LABELS}}
    assert parse(ner, "osoba: Karel\nmísto: Prahy")[0] == {"spans": [{"text": "Karel", "label": "osoba"},
                                                                     {"text": "Prahy", "label": "místo"}]}
    assert parse(ner, "Žádné")[0] == {"spans": []}
    assert parse({**ner, "representation": "inline_tags"}, "<osoba>Karel</osoba> jel do <místo>Prahy</místo>.")[0] == \
        {"spans": [{"text": "Karel", "label": "osoba"}, {"text": "Prahy", "label": "místo"}]}
    hl = {"target_type": "spans", "representation": "span_list", "input": {"text": "1. května přijel. Pak odjel."},
          "target": {"label_set": ["relevantní"]}}
    assert parse(hl, "1. května přijel.", lenient=True)[0]["spans"][0]["text"] == "1. května přijel."
    rel = {"target_type": "labels", "representation": "per_item_lines", "input": {},
           "target": {"per_item": {"A": ["relevantní"]}}}
    assert parse(rel, "A: relevantní\nB: nerelevantní")[0] == {"per_item": {"A": ["relevantní"], "B": ["nerelevantní"]}}
    qa = {"target_type": "grounded_answer", "representation": "answer_only", "input": {}, "target": {}}
    assert parse(qa, "V textu není uvedeno.")[0]["answer"] is None
    assert parse(qa, "Odpověď v textu není uvedena.")[0]["answer"] is not None
    assert parse(qa, "Odpověď v textu není uvedena.", lenient=True)[0]["answer"] is None
    ver = {"target_type": "verdict", "representation": "verdict_with_evidence", "input": {}, "target": {}}
    assert parse(ver, "vyvráceno\n[2] „Trh se konal v Kolíně.“")[0] == \
        {"verdict": "vyvráceno", "evidence": [{"source_id": "2", "text": "Trh se konal v Kolíně."}]}


def test_rerank_check_requires_every_candidate():
    from czech_tasks.checks import check_output
    items = {"A": "a", "B": "b", "C": "c"}
    assert check_output("ranking", "id_list", "A, B", items=items, n_selected=3)
    assert not check_output("ranking", "id_list", "A, B, C", items=items, n_selected=3)
    assert not check_output("ranking", "id_list", "A, B", items=items)               # cut-off allowed
