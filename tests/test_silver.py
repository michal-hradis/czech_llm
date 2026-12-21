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
    return {r["id"]: [{**r, "_order": (1, 0, j)}] for j, r in enumerate(silver_mock.run(reqs))}


def _round(items, spec, pool, records, rnd):
    """One round: evaluate, run the mock on the next round's requests, add its records."""
    ans = S.Answers(records, spec)
    S.freeze(items, ans, pool, spec)
    todo = ans.todo()
    for j, r in enumerate(silver_mock.run(todo)):
        records.setdefault(r["id"], []).append({**r, "_order": (rnd, 0, j)})
    return todo


@pytest.fixture()
def pipeline(sdocs):
    spec = json.loads(json.dumps(SPEC))
    pool = S.Pool(sdocs)
    items = S.select(spec, sdocs, pool)
    records: dict = {}
    n1 = _round(items, spec, pool, records, 1)          # drafts
    n2 = _round(items, spec, pool, records, 2)          # checks
    assert n1 and n2 and all("#draft:" in r["id"] for r in n1) and all("#check:" in r["id"] for r in n2)
    ans = S.Answers(records, spec)
    S.freeze(items, ans, pool, spec)
    assert not ans.todo()
    return spec, pool, items, records


def _freeze(items, records, pool, spec):
    ans = S.Answers(records, spec)
    frozen, stats, log = S.freeze(items, ans, pool, spec)
    return frozen, stats, ans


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
    empty = [i for i in a if i.get("kind") == "empty"]
    assert empty and all(i["donor"] for i in empty)
    pilot = {i["item_id"] for i in a if i.get("pilot")}
    assert all(i["donor"] in pilot for i in empty if i["item_id"] in pilot)
    assert {(i["task_id"], i.get("kind")) for i in a} == {(i["task_id"], i.get("kind")) for i in a if i.get("pilot")}


def test_freeze_keeps_agreeing_items_and_builds_valid_cases(pipeline, tmp_path, monkeypatch):
    spec, pool, items, records = pipeline
    frozen, stats, ans = _freeze(items, records, pool, spec)
    for t in SPEC["silver"]["tasks"]:
        assert stats["tasks"][t]["kept"] >= 3, (t, stats["tasks"][t])
        assert not stats["tasks"][t]["short_of_quota"], t
    ner = [f for f in frozen if f["task_id"] == "ext.ner"]
    assert any(f["annotation"]["disputed"] for f in ner)              # the mock disagrees on one entity
    for f in ner:
        for s in f["target"]["spans"]:
            assert f["input"]["text"][s["start"]:s["end"]] == s["text"]
    assert all(p["response_model"] == "mock/primary" or p["response_model"] == "mock/secondary"
               for f in frozen for p in f["provenance"]) and all(f["provenance"] for f in frozen)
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
        assert v["lenient"][v["primary"]] == 1.0, (t, v["lenient"])
        for rep, fr in (v.get("format_robustness") or {}).items():
            assert fr["strict"] == 1.0, (t, rep)
    c = next(c for c in cases if c["task_id"] == "sem.claim_verify")
    assert c["messages"][0]["content"].count("Tvrzení:") == 1 and "[1]" in c["messages"][0]["content"]
    # a rejected item is replaced by the next frozen one
    first = next(c for c in cases if c["task_id"] == "ext.ner" and c["variant"] == "main")["scoring"]["silver_item"]
    spec["silver"]["rejected"] = {first: "wrong type"}
    cases2 = C.build_cases(spec, [], vocab_fn=lambda m: set())
    ids2 = {c["scoring"]["silver_item"] for c in cases2 if c["task_id"] == "ext.ner"}
    assert first not in ids2 and len(ids2) == 3
    assert first not in S.review_sample(frozen, spec)


def _set(records, rid, rnd=1, **kw):
    r = records[rid][-1]
    records[rid].append({**r, **kw, "_order": (rnd, 9, 0)})


def test_disagreements_drop_items(pipeline):
    spec, pool, items, records = pipeline
    claim = next(i for i in items if i["task_id"] == "sem.claim_verify" and i["kind"] == "supported")
    _set(records, f"silver/{claim['item_id']}#check:secondary", 3,
         output=json.dumps({"verdict": "nedostatek informací", "evidence": []}))
    hl = next(i for i in items if i["task_id"] == "ret.relevant_span_highlight" and i["kind"] == "positive")
    for role in ("primary", "secondary"):
        _set(records, f"silver/{hl['item_id']}#check:{role}", 3, output=json.dumps({"relevant": []}))
    frozen, stats, ans = _freeze(items, records, pool, spec)
    ids = {f["item_id"] for f in frozen}
    assert claim["item_id"] not in ids and hl["item_id"] not in ids
    assert stats["tasks"]["sem.claim_verify"]["dropped"] == {"blind_verdict_differs": 1}
    assert stats["tasks"]["ret.relevant_span_highlight"]["dropped"].get("target_not_marked_by_both") == 1


def test_qa_agreement_is_exact_up_to_inflection(pipeline):
    spec, pool, items, records = pipeline
    qa = next(i for i in items if i["task_id"] == "ret.grounded_answer" and i["kind"] == "answerable")
    rid = f"silver/{qa['item_id']}#check:secondary"
    ok = json.loads(records[rid][-1]["output"])
    _set(records, rid, 3, output=json.dumps({"answer": ok["answer"] + " 1921", "evidence": ok["evidence"]},
                                            ensure_ascii=False))
    frozen, stats, ans = _freeze(items, records, pool, spec)
    assert qa["item_id"] not in {f["item_id"] for f in frozen}
    assert stats["tasks"]["ret.grounded_answer"]["dropped"] == {"blind_answer_differs": 1}


@pytest.mark.parametrize("a,b,same", [
    ("Praha", "Prahy", True), ("v Praze", "Praha", True), ("Brno", "Brod", False), ("Novák", "Nováka", True), ("Karla Čapka", "Karel Čapek", True),
    ("Karel Čapek", "Josef Čapek", False), ("15. května 1920", "15. května 1921", False),
    ("roku 1920", "1920", True), ("v roce 1848", "1848", True), ("Jan", "Jana", False), ("tři", "čtyři", False),
])
def test_answers_match(a, b, same):
    assert S.answers_match(a, b) == same


def test_retry_precedence_status_and_staleness(pipeline):
    """A later valid retry wins over an earlier invalid answer whatever the file order; an
    earlier valid answer is not replaced by a later invalid one; truncated and failed answers
    are never used, even if they parse; an answer to other request contents is stale."""
    spec, pool, items, records = pipeline
    ner = next(i for i in items if i["task_id"] == "ext.ner")
    rid = f"silver/{ner['item_id']}#draft:secondary"
    good = records[rid][-1]
    records[rid] = [{**good, "output": "{}", "_order": (1, 5, 0)}, {**good, "_order": (2, 0, 0)}]   # retry valid
    assert _freeze(items, records, pool, spec)[2].status[rid] == "ok"
    records[rid] = [{**good, "_order": (1, 0, 0)}, {**good, "output": "{}", "_order": (2, 0, 0)}]   # later invalid
    a = _freeze(items, records, pool, spec)[2]
    assert a.status[rid] == "ok" and a.accepted[rid]["_order"] == (1, 0, 0)
    for status in ("truncated", "failed"):
        records[rid] = [{**good, "status": status}]
        a = _freeze(items, records, pool, spec)[2]
        assert a.status[rid] == status and rid in {r["id"] for r in a.todo()}
    records[rid] = [{**good, "request_sha256": "0" * 16}]
    a = _freeze(items, records, pool, spec)[2]
    assert a.status[rid] == "stale" and ner["item_id"] not in {f["item_id"] for f in _freeze(items, records, pool, spec)[0]}


def test_changed_draft_makes_its_check_answers_stale(pipeline):
    """A regenerated draft (other query) changes the check requests built from it under the same
    ids: the old check answers are not used and the checks go into the next round."""
    spec, pool, items, records = pipeline
    it = next(i for i in items if i["task_id"] == "ret.rerank")
    rid = f"silver/{it['item_id']}#draft:primary"
    d = json.loads(records[rid][-1]["output"])
    _set(records, rid, 3, output=json.dumps({**d, "query": d["query"] + " jinak"}, ensure_ascii=False))
    frozen, stats, ans = _freeze(items, records, pool, spec)
    todo = {r["id"] for r in ans.todo()}
    assert todo and all(x.startswith(f"silver/{it['item_id']}#check:") for x in todo)
    assert {ans.status[x] for x in todo} == {"stale"}
    assert it["item_id"] not in {f["item_id"] for f in frozen}


def test_missing_and_invalid_answers_go_to_the_next_round(pipeline):
    spec, pool, items, records = pipeline
    ner = next(i for i in items if i["task_id"] == "ext.ner")
    rid = f"silver/{ner['item_id']}#draft:secondary"
    records[rid] = [{**records[rid][-1], "output": "{}"}]                  # not "no entities"
    qa = next(i for i in items if i["task_id"] == "ret.grounded_answer")
    del records[f"silver/{qa['item_id']}#check:secondary"]
    frozen, stats, ans = _freeze(items, records, pool, spec)
    assert {r["id"] for r in ans.todo()} == {rid, f"silver/{qa['item_id']}#check:secondary"}
    assert ans.status[rid] == "invalid" and ans.status[f"silver/{qa['item_id']}#check:secondary"] == "missing"
    assert ner["item_id"] not in {f["item_id"] for f in frozen}


def test_answers_from_another_annotator_are_not_used(pipeline):
    spec, pool, items, records = pipeline
    rid = next(k for k in records if k.endswith("#draft:primary"))
    good = records[rid][-1]
    records[rid] = [{**good, "model": "some/teacher"}]
    assert _freeze(items, records, pool, spec)[2].status[rid] == "wrong_annotator"
    records[rid] = [{**good, "response_model": "other/model"}]
    assert _freeze(items, records, pool, spec)[2].status[rid] == "model_substituted"
    records[rid] = [{**good, "response_model": good["model"] + "-20261201"}]          # a dated alias
    assert _freeze(items, records, pool, spec)[2].status[rid] == "ok"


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
    ("qa_check", '{"answer": "Karel", "evidence": [{"passage": 1, "quote": "Karel přišel."}]}', True),
    ("qa_check", '{"answer": "Karel", "evidence": [{"passage": 2, "quote": "Karel přišel."}]}', False),  # other passage
    ("qa_check", '{"answer": "Karel", "evidence": []}', False),                     # unsubstantiated
    ("qa_check", '{"evidence": []}', False),                                        # answer field missing
    ("qa_check", '{"answer": null, "evidence": []}', True),
    ("qa_check", '{"answer": null, "evidence": [{"passage": 1, "quote": "Karel přišel."}]}', False),
    ("claim_check", '{"verdict": "podporováno", "evidence": []}', False),
    ("claim_check", '{"verdict": "vyvráceno", "evidence": [{"passage": "2", "quote": "Pak odešel."}]}', True),
    ("claim_check", '{"verdict": "nedostatek informací", "evidence": [{"passage": 1, "quote": "Karel přišel."}]}', False),
    ("claim_check", '{"verdict": "nedostatek informací", "evidence": []}', True),
])
def test_annotator_answers_are_validated(kind, answer, ok):
    ctx = {"text": "Karel přišel. Pak odešel.", "n": 2, "kind": "supported",
           "passages": {"1": "Karel přišel do města.", "2": "Pak odešel."}}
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
    assert M.ranking_scores(g, ["A"])["pairwise"] == (0, 3)                         # missing candidates lose their pairs


def test_malformed_ner_records_do_not_crash_scoring():
    case = {"task_id": "ext.ner", "target_type": "spans", "representation": "json_records",
            "input": {"text": "Karel jel do Prahy."}, "target": {"label_set": S.NER_LABELS, "spans": []}}
    out = '[{"text": "Prahy", "typ": ["místo"]}]'
    assert parse(case, out)[0] is None
    lp = parse(case, out, lenient=True)[0]
    s = M.span_set_scores([{"text": "Prahy", "label": "místo"}], (lp or {}).get("spans") or
                          [{"text": "Prahy", "label": ["místo"]}])
    assert s["ner_tp"] == (0, 1)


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


# ----------------------------------------------------------------------------- with the #5 runner

def test_round_trip_through_the_inference_runner(sdocs, tmp_path, monkeypatch):
    """silver requests -> czech-infer run -> export -> Answers, in rounds: a truncated answer is
    re-run in the next round, and a draft regenerated later (another query under the same id)
    makes its check answers stale, so they are re-run too and the frozen item uses the new query."""
    import httpx

    from czech_bench.cli import write_jsonl
    from czech_infer import cli as ICLI
    from czech_infer import client as CL

    async def no_check(c):
        return {"id": c.model}, None
    monkeypatch.setattr(ICLI, "fetch_model_info", no_check)
    spec = json.loads(json.dumps(SPEC))
    for role in ("primary", "secondary"):
        spec["silver"]["annotators"][role]["provider"] = "openrouter"
    pool = S.Pool(sdocs)
    items = S.select(spec, sdocs, pool)
    results = tmp_path / "results"
    results.mkdir()
    truncate = {next(i["item_id"] for i in items if i["task_id"] == "sem.claim_verify") + "#draft:primary"}
    rerank = next(i["item_id"] for i in items if i["task_id"] == "ret.rerank")

    def answer(r, rnd):
        out = silver_mock.answer(r)
        if r["id"].split("/", 1)[1] in truncate and rnd == 1:
            return out[:20], "length"
        if rnd == 3 and r["id"] == f"silver/{rerank}#draft:primary":
            d = json.loads(out)
            return json.dumps({**d, "query": d["query"] + " znovu"}, ensure_ascii=False), "stop"
        return out, "stop"

    def run_round(rnd, reqs):
        for role in ("primary", "secondary"):
            rr = [r for r in reqs if r["role"] == role]
            if not rr:
                continue
            model = spec["silver"]["annotators"][role]["model"]
            rpath = tmp_path / f"round{rnd}.{role}.jsonl.gz"
            write_jsonl(rpath, rr)
            by_content = {r["messages"][-1]["content"]: r for r in rr}

            def h(request, by_content=by_content, model=model):
                body = json.loads(request.content)
                out, finish = answer(by_content[body["messages"][-1]["content"]], rnd)
                return httpx.Response(200, json={
                    "id": "x", "model": model + "-20261201",
                    "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": out}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
            monkeypatch.setattr(CL, "make_client", lambda c, h=h: httpx.AsyncClient(transport=httpx.MockTransport(h)))
            cfg = {"provider": "openrouter", "base_url": "http://mock/v1", "api_key_env": None, "model": model,
                   "generation": {"max_tokens": "request", "extra_max_tokens": 1024},
                   "client": {"concurrency": 4, "max_retries": 1, "backoff_initial_s": 0.001, "backoff_max_s": 0.002}}
            (tmp_path / f"{role}.yaml").write_text(json.dumps(cfg))
            run_dir = tmp_path / "runs" / f"round{rnd}.{role}"
            ICLI.main(["run", "--config", str(tmp_path / f"{role}.yaml"), "--requests", str(rpath),
                       "--out", str(run_dir), "--progress-s", "0"])
            ICLI.main(["export", str(run_dir), "--requests", str(rpath),
                       "--out", str(results / f"round{rnd}.{role}.jsonl")])

    def evaluate():
        ans = S.Answers(S.read_results(sorted(results.glob("*.jsonl*"))), spec)
        frozen, stats, log = S.freeze(items, ans, pool, spec)
        return ans, frozen

    ans, _ = evaluate()
    run_round(1, ans.todo())                                     # drafts (one truncated)
    ans, _ = evaluate()
    todo = ans.todo()
    assert {ans.status[r["id"]] for r in todo if "#draft:" in r["id"]} == {"truncated"}
    run_round(2, todo)                                           # checks + the truncated draft again
    ans, _ = evaluate()
    todo = ans.todo()
    assert todo and all("#check:" in r["id"] for r in todo)     # the checks of the retried draft
    run_round(2 + 1, todo + [ans.requests[f"silver/{rerank}#draft:primary"]])   # + a regenerated draft
    ans, _ = evaluate()
    stale = {r["id"] for r in ans.todo()}
    assert stale and all(x.startswith(f"silver/{rerank}#check:") for x in stale)
    assert {ans.status[x] for x in stale} == {"stale"}
    assert all("znovu" in ans.requests[x]["messages"][-1]["content"] for x in stale)    # the new query
    run_round(4, ans.todo())
    ans, frozen = evaluate()
    assert not ans.todo()
    assert any(f["item_id"].startswith("sem.claim_verify") for f in frozen)
    p = frozen[0]["provenance"][0]
    assert p["response_model"].endswith("-20261201") and p["config_fingerprint"]
    assert {a["role"] for a in ans.annotators()} == {"primary", "secondary"}


def test_ner_mention_across_a_line_break_drops_the_item(pipeline):
    spec, pool, items, records = pipeline
    it = next(i for i in items if i["task_id"] == "ext.ner")
    ws = it["text"].split(" ")
    it["text"] = " ".join(ws[:3]) + "\n" + " ".join(ws[3:])          # a line break inside the passage
    ent = ws[2] + "\n" + ws[3]
    out = json.dumps({"entities": [{"text": ent, "typ": "místo"}]}, ensure_ascii=False)
    for r in silver_mock.run(S.draft_requests([it], spec)):
        records[r["id"]] = [{**r, "output": out, "_order": (3, 0, 0)}]
    frozen, stats, ans = _freeze(items, records, pool, spec)
    assert it["item_id"] not in {f["item_id"] for f in frozen}
    assert stats["tasks"]["ext.ner"]["dropped"].get("mention_across_line_break") == 1
