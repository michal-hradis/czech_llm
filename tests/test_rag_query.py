"""Query understanding (#35): query bundles, the rewrite / decomposition / clarification
projections, expansion and classification, their checks and presentation. Mock teachers only."""

import json
import re

import pytest

from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject
from czech_gen.pool import SourcePool
from czech_gen.present import Presenter
from czech_gen.rag.queries import (CLEAR, DIMENSIONS, TAXONOMIES, ClassifyTeacher, ExpansionTeacher,
                                   QueryBundleTeacher, project_annotation, project_labels,
                                   query_noise)
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from test_teacher_gen import Mock, _text_of, config

CAT = catmod.load()

TASKS = {
    "ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "query_bundle", "length_words": [50, 150],
                           "parameters": {"n_queries": 2, "style": "question"}},
    "ret.query_rewrite": {"n": 6, "from_task": "ret.query_generate", "sampler": "rewrite_from_bundle",
                          "generator": "rewrite_from_bundle",
                          "parameters": {"goal": {"choice": {"spelling": 1, "retrieval_keywords": 1, "clarity": 1,
                                                             "resolve_context": 1, "to_czech": 1}}}},
    "ret.query_decompose": {"n": 6, "from_task": "ret.query_generate", "sampler": "decompose_from_bundle",
                            "generator": "decompose_from_bundle", "simple_share": 0.3},
    "ret.query_clarify": {"n": 6, "from_task": "ret.query_generate", "sampler": "clarify_from_bundle",
                          "generator": "clarify_from_bundle"},
    "ret.query_expansion": {"n": 6, "from_task": "ret.query_generate", "sampler": "expansion_from_bundle",
                            "generator": "expansion_teacher",
                            "parameters": {"expansion_type": {"choice": {"synonyms": 1, "mixed": 1}}, "max_items": 5}},
    "ret.query_classify": {"n": 6, "from_task": "ret.query_generate", "sampler": "classify_from_bundle",
                           "generator": "classify_teacher",
                           "parameters": {"dimension": {"choice": {"intent": 1, "answer_type": 1, "complexity": 1}},
                                          "multi_label": {"choice": {True: 1, False: 1}},
                                          "taxonomy": {"choice": {"default": 1, "user_defined": 1}}}},
}


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def _sentences(text):
    return [s for s in re.split(r"(?<=\.)\s+", text.strip()) if s]


def bundle_answer(text: str, n: int, broken: str | None = None) -> str:
    sents = _sentences(text)
    qs = []
    for k in range(n):
        s = sents[k % len(sents)]
        w = s.rstrip(".").split()
        q = f"Co se stalo, když {' '.join(w[:6]).lower()}?"
        qs.append({"query": q, "evidence": [s], "keywords": " ".join(w[1:4]).lower(),
                   "verbose": f"Dobrý den, chtěl bych se prosím zeptat na jednu věc, {q[0].lower()}{q[1:]} Moc děkuji za odpověď.",
                   "english": "What happened when the council met?", "context": f"Zajímá mě, že {' '.join(w[:5]).lower()}.",
                   "followup": "A co se stalo potom?", "underspecified": "Co se stalo?",
                   "clarification": "Kterou událost máte na mysli?", "broad": "Dějiny obce"})
    if broken:
        qs[0][broken] = "" if broken != "clarification" else "Kterou událost máte na mysli."
    d = {"queries": qs}
    if n > 1:
        d["combined"] = "Co všechno se tehdy v obci stalo a proč?"
    return json.dumps(d, ensure_ascii=False)


class QueryTeacherMock:
    def __init__(self, broken=None):
        self.broken = broken

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "Then write, for each query" in c:
            n = int(re.search(r"Write (\d+) different", c).group(1))
            return bundle_answer(_text_of(req), n, self.broken if attempt == 1 else None)
        if "Suggest at most" in c:
            return json.dumps({"expressions": ["obecní úřad", "zastupitelstvo obce"]}, ensure_ascii=False)
        if "Classify the search query" in c:
            ann = {d: [next(iter(s["labels"]))] for d, s in DIMENSIONS.items()}
            ann["intent"] = ["faktografický", "srovnání"]
            return json.dumps(ann, ensure_ascii=False)
        raise AssertionError(c[:80])


def run_chain(pool, tmp_path, tasks=TASKS, teacher=None):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(teacher or QueryTeacherMock())
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    return run, recs, mock


def test_query_chain_records_are_valid_and_presentable(pool, tmp_path):
    run, recs, mock = run_chain(pool, tmp_path)
    by = {}
    for r in recs:
        by.setdefault(r["task_id"], []).append(r)
    assert set(by) == set(TASKS)
    for t, rs in by.items():
        assert {r["validation"]["status"] for r in rs} == {"accepted"}, [r["validation"] for r in rs]
    presenter = Presenter(CAT)
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == [], (r["task_id"], k)
        # the passage the queries were written from is never in a query-only input
        passage = next(s for s in r["sources"])
        text = pool.get(passage["doc_id"])["text"][passage["start"]:passage["end"]]
        if r["task_id"] != "ret.query_generate":
            assert all(text not in v for v in r["input"].values())
            assert {s["role"] for s in r["sources"]} == {"context"}
            for e in range(4):
                ex = presenter.example(r, epoch=e)
                assert ex is not None, (r["task_id"], r["parameters"])
                assert ex["messages"][1]["content"]
    # the projections make no teacher call
    for t in ("ret.query_rewrite", "ret.query_decompose", "ret.query_clarify"):
        assert not [c for c in mock.calls if f"{t}/" in c["id"]]
        assert all(r["generation"]["method"] == "deterministic" and r["generation"]["upstream"]["model"] == "mock-teacher"
                   for r in by[t])


def test_rewrite_targets_are_the_known_inverse(pool, tmp_path):
    run, recs, _ = run_chain(pool, tmp_path)
    ups = {r["record_id"]: r for r in recs}
    rew = [r for r in recs if r["task_id"] == "ret.query_rewrite"]
    assert rew
    for r in rew:
        up = ups[r["strata"]["from_record"]]
        k = r["strata"]["query"]
        q, v = up["target"]["items"][k], up["target"]["variants"][k]
        goal = r["parameters"]["goal"]
        if goal == "retrieval_keywords":
            assert r["target"]["text"] == v["keywords"]
        else:
            assert r["target"]["text"] == q
        if goal == "spelling" and not r["strata"]["unchanged"]:
            n = r["strata"]["noise"]
            assert r["input"]["query"] == query_noise(q, n["ops"], n["seed"]) != q
            assert r["derived"][0]["transform"]["name"] == "query_noise"
        if goal == "to_czech":
            assert r["parameters"]["query_language"] == "en" and r["input"]["query"] == v["english"]
        if goal == "resolve_context":
            assert r["input"]["context"] == v["context"]
    # a tampered target or input is caught by recomputation
    gen = run.generators["ret.query_rewrite"]
    gen.records = ups
    bad = dict(rew[0], target={"text": "jiný dotaz"})
    assert gen.validate(bad, bad["target"])
    bad = dict(rew[0], input={**rew[0]["input"], "query": "jiný vstup"})
    assert gen.validate(bad, rew[0]["target"])


def test_decompose_clarify_and_classification_targets(pool, tmp_path):
    _, recs, _ = run_chain(pool, tmp_path)
    ups = {r["record_id"]: r for r in recs}
    for r in recs:
        up = ups.get(r["strata"].get("from_record"))
        if r["task_id"] == "ret.query_decompose":
            if r["strata"]["simple"]:
                assert r["target"]["items"] == [r["input"]["query"]]
            else:
                assert r["input"]["query"] == up["target"]["combined"] and r["target"]["items"] == up["target"]["items"]
        if r["task_id"] == "ret.query_clarify":
            assert (r["target"]["text"] == CLEAR) == (not r["parameters"]["ambiguous"])
        if r["task_id"] == "ret.query_classify":
            dim = r["parameters"]["dimension"]
            assert set(r["target"]["labels"]) <= set(r["target"]["label_set"])
            assert r["target"]["label_set"] == r["strata"]["labels"]
            assert set(r["target"]["annotation"]) == set(DIMENSIONS)
            if r["parameters"]["taxonomy"] == "user_defined":
                assert r["input"]["label_set"].startswith(next(iter(TAXONOMIES[dim][r["strata"]["taxonomy"]])))
            if not r["parameters"]["multi_label"]:
                assert len(r["target"]["labels"]) == 1


def test_a_broken_variant_is_left_out_without_a_retry(pool, tmp_path):
    tasks = {k: TASKS[k] for k in ("ret.query_generate", "ret.query_rewrite", "ret.query_clarify")}
    for broken in ("followup", "clarification"):
        run, recs, mock = run_chain(pool, tmp_path / broken, tasks, QueryTeacherMock(broken))
        assert {r["validation"]["status"] for r in recs} == {"accepted"}
        bundles = [r for r in recs if r["task_id"] == "ret.query_generate"]
        assert all(r["generation"]["attempts"] == 1 for r in bundles)
        pair = {"followup": ("context", "followup"), "clarification": ("underspecified", "clarification")}[broken]
        for r in bundles:
            v0 = r["target"]["variants"][0]
            assert not set(pair) & set(v0) and "keywords" in v0     # the pair is left out, the rest kept
            assert set(pair) <= set(r["target"]["variants"][1])
        ups = {r["record_id"]: r for r in bundles}
        for r in recs:                                               # no projection uses the missing pair
            if r["task_id"] == "ret.query_rewrite" and r["parameters"]["goal"] == "resolve_context" \
                    and not r["strata"]["unchanged"]:
                assert "followup" in ups[r["strata"]["from_record"]]["target"]["variants"][r["strata"]["query"]]
            if r["task_id"] == "ret.query_clarify" and r["parameters"]["ambiguous"]:
                assert "clarification" in ups[r["strata"]["from_record"]]["target"]["variants"][r["strata"]["query"]]
    inst = {"parameters": {"n_queries": 1, "style": "question"}, "input": {"text": "Obec opravila most."}}
    gen = QueryBundleTeacher(None)
    ans = json.loads(bundle_answer("Obec opravila most.", 1))
    ans["queries"][0]["keywords"] = "kdy obec opravila most přes potok u mlýna?"
    ans["queries"][0]["followup"] = ans["queries"][0]["query"]
    t = gen.parse(inst, json.dumps(ans, ensure_ascii=False))
    assert {"keywords", "followup", "context"}.isdisjoint(t["variants"][0]) and "verbose" in t["variants"][0]
    notes = gen.take_notes()
    assert any("keywords left out" in n for n in notes) and any("followup left out" in n for n in notes)
    # a lexical cue of a reference to the passage is a diagnostic: "Text státní hymny" is a real request
    ans = json.loads(bundle_answer("Obec opravila most.", 1))
    ans["queries"][0]["keywords"] = "text státní hymny"
    t = gen.parse(inst, json.dumps(ans, ensure_ascii=False))
    assert t["variants"][0]["keywords"] == "text státní hymny"
    # an underspecified variant need not be shorter
    ans["queries"][0]["underspecified"] = "Kdy byla postavena ta katedrála, o které se mluví?"
    assert "underspecified" in gen.parse(inst, json.dumps(ans, ensure_ascii=False))["variants"][0]


def test_expansion_and_classification_checks():
    inst = {"parameters": {"expansion_type": "synonyms", "max_items": 2}, "input": {"query": "obecní rada"}}
    gen = ExpansionTeacher(None)
    assert gen.parse(inst, '{"expressions": []}') == {"items": [], "ordered": False}
    # whole words only: "rad" or "radnice" are not in "obecní rada"
    assert gen.parse(inst, '{"expressions": ["radnice", "rad"]}')["items"] == ["radnice", "rad"]
    with pytest.raises(Reject, match="at most 2"):
        gen.parse(inst, json.dumps({"expressions": ["a", "b", "c"]}))
    gen.take_notes()
    # a bad expression is left out with a note; the rest of the answer is kept, no retry
    for bad, why in ((["obecní rada", "zastupitelstvo"], "already in the query"), (["Rada", "zastupitelstvo"], "already in the query"),
                     (["zastupitelstvo", "Zastupitelstvo"], "a repeat"), (["jedna dva tři čtyři pět", "zastupitelstvo"], "more than 4"),
                     (["радa", "zastupitelstvo"], "Latin script")):
        assert gen.parse(inst, json.dumps({"expressions": bad}, ensure_ascii=False))["items"] == ["zastupitelstvo"], bad
        assert any(why in n for n in gen.take_notes()), why
    cls = ClassifyTeacher(None)
    inst = {"parameters": {"dimension": "intent", "multi_label": False, "taxonomy": "user_defined"},
            "strata": {"taxonomy": 0, "labels": list(TAXONOMIES["intent"][0]), "input_variant": "combined"},
            "input": {"query": "x"}}
    ann = {d: [next(iter(s["labels"]))] for d, s in DIMENSIONS.items()}
    ann["intent"] = ["srovnání", "faktografický"]
    t = cls.parse(inst, json.dumps(ann, ensure_ascii=False))
    assert t["labels"] == ["průzkum tématu"] and t["annotation"]["intent"] == ["srovnání", "faktografický"]
    assert any("combined" in n for n in cls.take_notes())        # a diagnostic, not a rejection
    assert project_labels("intent", 0, ["srovnání", "faktografický"]) == ["průzkum tématu", "vyhledání faktu"]
    with pytest.raises(Reject, match="exactly one"):
        cls.parse(inst, json.dumps({**ann, "form": ["otázka", "fráze"]}, ensure_ascii=False))
    with pytest.raises(Reject, match="unknown labels"):
        cls.parse(inst, json.dumps({**ann, "intent": ["fakt"]}, ensure_ascii=False))


def test_query_noise_is_reproducible():
    q = "Kdy vyhořelo Národní divadlo v Praze?"
    assert query_noise(q, ["lower", "diacritics"], 1) == "kdy vyhorelo narodni divadlo v praze?"
    assert query_noise(q, ["typo"], 7) == query_noise(q, ["typo"], 7) != q


def test_unsupported_configurations_are_refused(pool):
    bad = {"ret.query_generate": TASKS["ret.query_generate"],
           "ret.query_rewrite": {**TASKS["ret.query_rewrite"], "parameters": {"query_language": "de"}}}
    with pytest.raises(SpecError):
        Run(config(bad), pool, CAT)
    bad = {"ret.query_generate": TASKS["ret.query_generate"],
           "ret.query_expansion": {**TASKS["ret.query_expansion"], "parameters": {"expansion_type": "inflected_forms"}}}
    with pytest.raises(SpecError):
        Run(config(bad), pool, CAT)


def test_unknown_expansion_words_are_a_diagnostic(pool):
    gen = ExpansionTeacher(pool)
    inst = {"parameters": {"expansion_type": "historical_vocabulary", "max_items": 5}, "input": {"query": "obecní les"}}
    assert gen.parse(inst, '{"expressions": ["obecní pokladny", "Josef Novák"]}')["items"]
    gen.take_notes()
    # a rare historical form absent from the pool lexicon is kept, with a note
    assert gen.parse(inst, '{"expressions": ["obecní pokladnyy"]}')["items"] == ["obecní pokladnyy"]
    assert any("not in the pool lexicon" in n for n in gen.take_notes())


def test_one_annotation_projects_to_every_dimension_and_taxonomy():
    ann = {d: list(s["labels"])[:2 if s["multi"] else 1] for d, s in DIMENSIONS.items()}
    for dim in DIMENSIONS:
        assert project_annotation(ann, dim, None, True) == ann[dim]
        assert project_annotation(ann, dim, None, False) == ann[dim][:1]
        for tax in range(len(TAXONOMIES.get(dim, []))):
            got = project_annotation(ann, dim, tax, True)
            assert got and set(got) <= set(TAXONOMIES[dim][tax])
    # an explicit date is a time restriction, not necessarily the past (a query about 2030)
    assert project_labels("temporal_scope", 0, ["konkrétní datum nebo rozmezí"]) == ["vymezené období"]


def test_bundle_forms_that_point_at_the_passage_or_lose_the_subject():
    """#66 wave 2 (#142 pilot): a query pointing at the passage is a reject; a form doing so, a
    follow-up that names the context's subject again, a context without the query's names and an
    underspecified form equal to the follow-up are left out."""
    text = "Karlův most postavil Petr Parléř."
    inst = {"parameters": {"n_queries": 1, "style": "question"}, "input": {"text": text}}
    gen = QueryBundleTeacher(None)
    base = json.loads(bundle_answer(text, 1))
    q = base["queries"][0]
    q.update(query="Kdo postavil Karlův most?", context="Zajímám se o Karlův most v Praze.",
             followup="Kdo ho postavil?", underspecified="Kdo postavil ten most?")
    t = gen.parse(inst, json.dumps(base, ensure_ascii=False))
    assert {"context", "followup", "underspecified", "clarification"} <= set(t["variants"][0])
    with pytest.raises(Reject, match="refer to the text"):
        gen.parse(inst, json.dumps({"queries": [{**q, "query": "Kdo je v textu stavitelem mostu?"}]},
                                   ensure_ascii=False))
    for change, gone in (({"broad": "Mosty v tomto článku"}, {"broad"}),
                         ({"english": "Who built the bridge in the text?"}, {"english"}),
                         ({"followup": "Kdo postavil Karlův most?"}, {"context", "followup"}),
                         ({"context": "Zajímám se o Karlův most."}, set()),
                         ({"context": "Zajímám se o mosty."}, {"context", "followup"}),
                         ({"underspecified": "Kdo ho postavil?"}, {"underspecified", "clarification"})):
        v = gen.parse(inst, json.dumps({"queries": [{**q, **change}]}, ensure_ascii=False))["variants"][0]
        assert gone.isdisjoint(v) and "keywords" in v, change
    # a context that starts with its subject; a follow-up naming another entity of the same kind
    v = gen.parse(inst, json.dumps({"queries": [{**q, "context": "Karlův most mě zajímá.",
                                                 "followup": "Postavil ho Parléř podle plánů z Karlova Týna?"}]},
                                   ensure_ascii=False))["variants"][0]
    assert {"context", "followup"} <= set(v)
