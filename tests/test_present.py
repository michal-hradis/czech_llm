"""Presentation of canonical records (#24): identifier schemes, composition, export, pools.

The fixture tests/fixtures/present/records.jsonl holds actual accepted records of the #22
deterministic run and of #23 teacher runs (redistributable sources only;
scripts/make_present_fixtures.py)."""

from __future__ import annotations

import copy
import json
import random
import types
from collections import Counter
from pathlib import Path

import pytest

from czech_gen.present.compose import source_meta
from czech_gen.present import Presenter
from czech_gen.present import export as exp
from czech_gen.present import pools
from czech_gen.present.compose import matches, spec_problems
from czech_gen.present.ids import IdView, SCHEMES, canonical_answer, display_ids, remap_target
from czech_tasks import catalogue as catmod
from czech_tasks.checks import check_output
from czech_tasks.render import render

FIX = Path(__file__).parent / "fixtures" / "present"
EPOCHS = 8


@pytest.fixture(scope="module")
def cat():
    return catmod.load()


@pytest.fixture(scope="module")
def presenter(cat):
    return Presenter(cat)


@pytest.fixture(scope="module")
def records():
    with open(FIX / "records.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def by_task(records, task_id, **params):
    return [r for r in records if r["task_id"] == task_id and all(r["parameters"].get(k) == v for k, v in params.items())]


def ttype(cat, rec):
    return cat.task(rec["task_id"])["canonical_target"]["type"]


# ----------------------------------------------------------------------------- specification

def test_presentation_spec_is_consistent_with_the_catalogue(cat):
    assert spec_problems(cat) == []


def test_fixture_covers_every_presented_task(presenter, records):
    assert set(presenter.spec.tasks) == {r["task_id"] for r in records}


def test_conditions():
    assert matches({"mode": ["selected"]}, {"mode": "selected"})
    assert not matches({"mode": ["selected"]}, {"mode": "all_words"})
    assert not matches({"mode": ["selected"]}, {})
    assert matches({"features": [["all"]]}, {"features": ["all"]})
    assert matches({"preserve": {"contains": "structure"}}, {"preserve": ["names", "structure"]})
    assert not matches({"preserve": {"contains": "structure"}}, {"preserve": ["names"]})
    assert matches({"_single": [True]}, {"_single": True})


# ----------------------------------------------------------------------------- identifiers

@pytest.mark.parametrize("scheme", SCHEMES)
def test_display_id_schemes(scheme):
    ids = display_ids(7, scheme, random.Random(1))
    assert len(set(ids)) == 7
    if scheme == "num0":
        assert ids[0] == "0"
    if scheme == "num1":
        assert ids[0] == "1"
    if scheme == "upper":
        assert ids == list("ABCDEFG")


def test_ranking_ties_follow_the_presentation_order():
    target = {"ranked": ["k1", "k2", "k3", "k4"], "grades": {"k1": 2, "k2": 1, "k3": 1, "k4": 0}}
    view = IdView(["k4", "k3", "k1", "k2"], "upper", random.Random(0))       # A=k4 B=k3 C=k1 D=k2
    t = remap_target("ranking", target, view)
    assert t["ranked"] == ["C", "B", "D", "A"]          # k3 is shown before k2: the tie follows
    assert t["grades"] == {"A": 0, "B": 1, "C": 2, "D": 1}
    back = canonical_answer("ranking", "id_list", ", ".join(t["ranked"]), view)
    assert back == ["k1", "k3", "k2", "k4"]
    assert [target["grades"][c] for c in back] == [2, 1, 1, 0]


def test_ordering_round_trip_in_every_scheme(cat, records):
    rec = by_task(records, "seg.reorder")[0]
    canon = list(rec["input"]["items"])
    for scheme in SCHEMES:
        for k in range(5):
            order = canon[:]
            random.Random(k).shuffle(order)
            view = IdView(order, scheme, random.Random(k))
            t = remap_target("ordering", rec["target"], view)
            items = view.items(rec["input"]["items"])
            assert list(items) == [view.shown(c) for c in order]
            for r in ("id_sequence", "json_ids"):
                out = render("ordering", r, t, None, items=items)
                assert check_output("ordering", r, out, items=items) == []
                assert canonical_answer("ordering", r, out, view) == [str(x) for x in rec["target"]["order"]]
            # reordered text and renumbered lines carry no ids: the same for every scheme
            assert render("ordering", "reordered_text", t, None, items=items) == \
                render("ordering", "reordered_text", rec["target"], None, items=rec["input"]["items"])


# ----------------------------------------------------------------------------- presentations

def examples(presenter, rec, n=EPOCHS):
    return [presenter.example(rec, seed=0, epoch=e) for e in range(n)]


def semantic_answer(cat, rec, ex):
    """The answer of an example in canonical terms: canonical ids for id-based renderings, else
    the rendered output itself (which carries no identifiers)."""
    m = ex["meta"]
    out = ex["messages"][1]["content"]
    if m["ids"]:
        view = IdView.__new__(IdView)
        view.to_shown = m["ids"]["shown"]
        view.to_canonical = {v: k for k, v in m["ids"]["shown"].items()}
        view.order = list(m["ids"]["shown"])
        got = canonical_answer(ttype(cat, rec), m["rendering"], out, view,
                               empty=("Žádný", "Žádná", "Žádné", "[]"))
        if got is not None:
            return got
        if m["rendering"] in ("quoted_items", "marked_items"):       # selected items by their text
            texts = {v: k for k, v in rec["input"][presenter_items_field(rec)].items()}
            lines = [x[1:] for x in out.splitlines() if x.startswith("*")] if m["rendering"] == "marked_items" \
                else ([] if out in ("Žádný", "Žádná") else out.split("\n"))
            return sorted(str(texts[x]) for x in lines)
    return out


def presenter_items_field(rec):
    """The input field of the items: candidates, items, or another dict of texts (sentences)."""
    for k in ("candidates", "items"):
        if k in rec["input"]:
            return k
    return next(k for k, v in rec["input"].items() if isinstance(v, dict))


ID_FREE = {"reordered_text", "renumbered_items", "reordered_passages"}   # renderings of items without ids


def canonical_semantics(cat, rec, rendering):
    t = rec["target"]
    tt = ttype(cat, rec)
    if tt == "ordering":
        return [str(x) for x in t["order"]]
    if tt == "ranking":
        if rendering == "graded_lines":
            return {str(k): v for k, v in t["grades"].items()}
        return None                    # ties may be shown in another order: checked separately
    if tt == "item_selection" and rec["task_id"] != "seg.insertion_point":
        return sorted(str(x) for x in t["selected"])
    if tt == "labels" and t.get("per_item") is not None:
        return {str(k): (v if isinstance(v, list) else [v]) for k, v in t["per_item"].items()}
    return None


def test_every_fixture_record_is_presented_validly(cat, presenter, records):
    """Several presentations of every record: each is valid in its displayed context (checked by
    the presenter), and its answer means the same canonical target."""
    for rec in records:
        exs = examples(presenter, rec)
        assert all(exs), rec["record_id"]
        for ex in exs:
            m = ex["meta"]
            assert ex["messages"][0]["role"] == "user" and ex["messages"][1]["role"] == "assistant"
            assert m["record_id"] == rec["record_id"] and m["presentation_version"]
            out = ex["messages"][1]["content"]
            opts = presenter.render_options(rec, m["rendering"])
            if m["rendering"] in ID_FREE:          # no identifiers: exactly the canonical rendering
                field = presenter_items_field(rec)
                canon = render(ttype(cat, rec), m["rendering"], rec["target"], rec["input"].get("text"),
                               **opts, items=rec["input"][field])
                if ttype(cat, rec) == "ranking":      # ties may follow the presentation order
                    assert sorted(out.split("\n")) == sorted(canon.split("\n")), rec["record_id"]
                else:
                    assert out == canon, (rec["record_id"], m["rendering"])
                continue
            want = canonical_semantics(cat, rec, m["rendering"])
            if want is not None and m["ids"]:
                got = semantic_answer(cat, rec, ex)
                got = sorted(got) if isinstance(want, list) and isinstance(got, list) and \
                    ttype(cat, rec) == "item_selection" else got
                assert got == want, (rec["record_id"], m["rendering"])
            if not m["ids"]:
                assert out == render(ttype(cat, rec), m["rendering"], rec["target"], rec["input"].get("text"), **opts)
            if m["rendering"].startswith("json") or m["rendering"] == "json_wrapper" or m["rendering"] == "json":
                json.loads(ex["messages"][1]["content"])
        assert len({e["messages"][0]["content"] for e in exs}) >= 2, rec["record_id"]


def test_presentation_is_reproducible(presenter, records, cat):
    other = Presenter(cat)
    for rec in records[::5]:
        for e in range(3):
            assert presenter.example(rec, seed=3, epoch=e) == other.example(rec, seed=3, epoch=e)


def test_ordering_presentations_vary_ids_order_and_rendering(cat, presenter, records):
    rec = by_task(records, "seg.reorder")[0]
    exs = examples(presenter, rec, 40)
    schemes = Counter(e["meta"]["ids"]["scheme"] for e in exs if e["meta"]["ids"])
    renderings = Counter(e["meta"]["rendering"] for e in exs)
    assert len(schemes) >= 3 and len(renderings) >= 3
    first_shown = Counter(e["meta"]["ids"]["shown"][str(rec["target"]["order"][0])] for e in exs
                          if e["meta"]["ids"] and e["meta"]["ids"]["scheme"] == "upper")
    assert len(first_shown) >= 2          # the first item is not always shown as A
    # the answer does not follow the presentation order
    identity = [e for e in exs if e["meta"]["rendering"] == "id_sequence" and e["messages"][1]["content"] ==
                ", ".join(list(e["meta"]["ids"]["shown"].values()))]
    assert len(identity) < len(exs) / 2


def test_rerank_presentations_keep_the_grades(cat, presenter, records):
    for rec in by_task(records, "ret.rerank"):
        grades = {str(k): v for k, v in rec["target"]["grades"].items()}
        for ex in examples(presenter, rec, 12):
            m = ex["meta"]
            view = IdView.__new__(IdView)
            view.to_canonical = {v: k for k, v in m["ids"]["shown"].items()}
            got = canonical_answer("ranking", m["rendering"], ex["messages"][1]["content"], view)
            if m["rendering"] in ("id_list", "json_ids"):
                assert sorted(got) == sorted(grades)
                assert [grades[c] for c in got] == sorted(grades.values(), reverse=True)
                shown_pos = {c: i for i, c in enumerate(m["ids"]["shown"])}
                for a, b in zip(got, got[1:]):          # ties in presentation order
                    if grades[a] == grades[b]:
                        assert shown_pos[a] < shown_pos[b]


def test_format_clause_example_ids_do_not_depend_on_the_answer(presenter, records):
    rec = by_task(records, "seg.reorder")[0]
    ex = presenter.example(rec, seed=0, epoch=0, rendering="id_sequence")
    shown = ex["_shown"] if "_shown" in ex else presenter._shown(
        rec, presenter._layout(lambda *a: 0.5), lambda *a: random.Random(0))
    fills = presenter.fill_values(rec, shown, "id_sequence")
    other = copy.deepcopy(rec)
    other["target"]["order"] = list(reversed(other["target"]["order"]))
    assert presenter.fill_values(other, shown, "id_sequence")["example"] == fills["example"]


def test_heldout_cores_and_representations_are_never_used(cat, presenter, records):
    held = set(cat.variation["heldout"]["representations"])
    heldout_cores = {(t, c["id"]) for t in presenter.spec.tasks for c in
                     (presenter.spec.pools.get(t) or {}).get("cores", []) if c.get("heldout")}
    for t in presenter.spec.tasks:
        for i, s in enumerate(cat.task(t)["instructions"]):
            if s.get("heldout"):
                heldout_cores.add((t, f"seed{i}"))
    for rec in records:
        for ex in examples(presenter, rec, 4):
            m = ex["meta"]
            assert (rec["task_id"], m["core"]["id"]) not in heldout_cores
            assert f"{ttype(cat, rec)}.{m['rendering']}" not in held


# ----------------------------------------------------------------------------- parameters

def test_pos_tagging_honours_tag_names_and_punctuation(cat, presenter, records):
    rec = by_task(records, "morph.pos_tag", mode="all_words")[0]
    nouns = [t for t in rec["target"]["tokens"] if t.get("upos") == "NOUN"]
    assert nouns
    for names, expect in (("czech", "podstatné jméno"), ("upos_codes", "NOUN")):
        r = copy.deepcopy(rec)
        r["parameters"]["tag_names"] = names
        r["record_id"] += names
        ex = presenter.example(r, rendering="tsv")
        out = ex["messages"][1]["content"]
        assert f"{nouns[0]['form']}\t{expect}" in out.splitlines()
        # word_slash cannot carry multi-word Czech names: it is offered with UD codes only
        assert (presenter.example(r, rendering="word_slash") is None) == (names == "czech")
        if names == "upos_codes":
            assert "UD" in ex["messages"][0]["content"] or "Universal" in ex["messages"][0]["content"] \
                or ex["meta"]["core"]["id"] == "seed1"
    punct = [t["form"] for t in rec["target"]["tokens"] if t.get("upos") == "PUNCT"]
    for inc in (False, True):
        r = copy.deepcopy(rec)
        r["parameters"]["tag_names"] = "upos_codes"
        r["parameters"]["include_punctuation"] = inc
        r["record_id"] += str(inc)
        ex = presenter.example(r, rendering="word_slash")
        n = len(ex["messages"][1]["content"].split(" "))
        words = len(r["target"]["tokens"]) - len(punct)
        assert n == (words + len(punct) if inc else words)


def test_unsupported_values_are_never_presented(presenter, records):
    rec = copy.deepcopy(by_task(records, "morph.pos_tag")[0])
    rec["parameters"]["tagset_scope"] = "school_10"
    assert presenter.example(rec) is None


def test_selected_lemmatization_returns_only_the_selected_words(presenter, records):
    rec = by_task(records, "morph.lemmatize", mode="all_words")[0]
    proj = exp.project_selected(rec, 2, random.Random(0))
    assert proj["input"]["words"] == [rec["target"]["tokens"][i]["form"] for i in proj["target"]["selected"]]
    assert proj["target"]["tokens"] == rec["target"]["tokens"]
    for e in range(EPOCHS):
        ex = presenter.example(proj, epoch=e)
        m = ex["meta"]
        out = ex["messages"][1]["content"]
        assert m["rendering"] != "lemmatized_text"
        if m["rendering"] == "word_slash":
            assert [w.split("/")[0] for w in out.split(" ")] == proj["input"]["words"]
        for w in proj["input"]["words"]:
            assert f"„{w}“" in ex["messages"][0]["content"] or m["core"]["id"].startswith("seed")


def test_ner_subset_projection(cat, presenter, records):
    rec = [r for r in by_task(records, "ext.ner", label_set="all") if r["target"]["spans"]][0]
    seen = set()
    for k in range(20):
        p = exp.project_subset(rec, random.Random(k))
        sub = p["target"]["label_set"]
        assert set(sub) < set(rec["target"]["label_set"])
        assert p["input"]["label_set"] == ", ".join(sub)
        assert p["target"]["spans"] == [s for s in rec["target"]["spans"] if s["label"] in sub]
        seen.add(bool(p["target"]["spans"]))
        p["record_id"] += str(k)
        ex = presenter.example(p)
        assert ex is not None
        for x in sub:
            assert x in ex["messages"][0]["content"]
    assert True in seen


def test_relevance_single_and_pairwise_rerank_projections(cat, presenter, records):
    """#65: single-passage relevance and pairwise reranking (cores of those cells were never
    eligible) as exact projections of graded multi-passage records."""
    rel = by_task(records, "ret.relevance_classify")[0]
    for k in range(10):
        p = exp.project_single(rel, random.Random(k))
        (pick, labels), = p["target"]["per_item"].items()
        assert labels == rel["target"]["per_item"][pick] and list(p["input"]["candidates"]) == [pick]
        assert p["parameters"]["n_candidates"] == 1
        assert {s["field"] for s in p["sources"] if s["role"] == "candidate"} == {f"candidates.{pick}"}
        assert presenter.values(p)["_single"] is True
        assert presenter.example(p) is not None
    rr = copy.deepcopy(by_task(records, "ret.rerank", mode="listwise")[0])
    ids = list(rr["input"]["candidates"])
    rr["target"]["grades"] = {i: g for i, g in zip(ids, [2, 1] + [0] * (len(ids) - 2))}
    rr["target"]["ranked"] = ids
    for k in range(10):
        p = exp.project_pairwise(rr, random.Random(k))
        a, b = p["target"]["ranked"]
        assert rr["target"]["grades"][a] > rr["target"]["grades"][b] and rr["target"]["grades"][a] > 0
        assert set(p["input"]["candidates"]) == {a, b} and p["parameters"]["mode"] == "pairwise"
        ex = presenter.example(p)
        assert ex is not None and ex["meta"]["core"]["id"] in {c["id"] for c in presenter.eligible_cores(p, ex["meta"]["rendering"])}
    rr["target"]["grades"] = {i: 0 for i in ids}
    assert exp.project_pairwise(rr, random.Random(0)) is None


def test_multi_label_json_shape_shows_a_list(presenter, records):
    """#65: with label_mode multi the JSON clause shows a list, as the answer is one."""
    for rec in by_task(records, "cls.topic"):
        for epoch in range(30):
            ex = presenter.example(rec, epoch=epoch, rendering="json")
            if ex is None:
                continue
            user, answer = ex["messages"][0]["content"], json.loads(ex["messages"][1]["content"])
            if rec["target"]["multi_label"]:
                assert '{"kategorie": ["…"]}' in user and isinstance(answer["kategorie"], list)
            else:
                assert '{"kategorie": "…"}' in user and isinstance(answer["kategorie"], str)


def test_verbalized_contradictions_stay_out_of_training():
    rec = {"task_id": "gen.data_to_text", "strata": {"plan": {"facts": [{"origin": "kept"}, {"origin": "contradiction"}]}}}
    assert exp.content_problem(rec, ["contradicted_facts"]) == "contradicted_facts"
    assert exp.content_problem(rec, []) is None
    rec["strata"]["plan"]["facts"].pop()
    assert exp.content_problem(rec, ["contradicted_facts"]) is None
    assert exp.content_problem({"task_id": "eval.claim_coverage", "strata": {}}, ["contradicted_facts"]) is None


def test_stated_typ_matches_the_json_span_output(presenter, records):
    """#7 / #31 regression: a JSON span rendering that states the value of "typ" (records and
    offsets) gives exactly that value in every non-empty output (ret.relevant_span_highlight:
    "relevantní", not null)."""
    import re
    seen = Counter()
    for rec in records:
        if rec["task_id"] not in ("ret.relevant_span_highlight", "ext.keyphrases"):
            continue
        for rend in ("json_records", "json_offsets"):
            if rend not in presenter.offered(rec):
                continue
            for epoch in range(4):
                ex = presenter.example(rec, seed=1, epoch=epoch, rendering=rend, private=True)
                if ex is None:
                    continue
                items = json.loads(ex["messages"][-1]["content"])
                m = re.search(r'"typ" je vždy (null|"[^"]+")', ex["_instruction"])
                if not items or not m:
                    continue
                assert {json.dumps(i["typ"], ensure_ascii=False) for i in items} == {m.group(1)}, (rec["task_id"], rend)
                seen[(rec["task_id"], rend)] += 1
    assert {k for k in seen if k[0] == "ret.relevant_span_highlight"} == {
        ("ret.relevant_span_highlight", "json_records"), ("ret.relevant_span_highlight", "json_offsets")}


def _rec(rid, task, sampler="s", **strata):
    return {"record_id": rid, "task_id": task, "sampler": {"name": sampler}, "strata": strata, "target": {"x": 1},
            "validation": {"status": "accepted"}, "generation": {}, "provenance": {}, "sources": []}


def test_response_evaluation_never_takes_a_contradicted_answer_as_correct(monkeypatch):
    """Review of #119: a contradicted data-to-text record is excluded, and so is every
    response-evaluation record built on its answer (refinement, compliance); the claim-coverage
    record made from it on purpose stays."""
    contra = {"plan": {"facts": [{"origin": "contradiction"}]}}
    runs = {"derived": [_rec("X", "gen.data_to_text", **contra), _rec("Y", "gen.data_to_text", plan={"facts": []}),
                        _rec("C", "eval.claim_coverage", from_record="X")],
            "eval": [_rec("R1", "eval.refine", "flawed_response", from_record="X"),
                     _rec("R2", "eval.instruction_compliance", "compliance_response", from_record="Y"),
                     _rec("R3", "eval.instruction_compliance", "compliance_response", from_record="X")]}
    monkeypatch.setattr(exp, "read_records", lambda d: {r["record_id"]: r for r in runs[str(d)]})
    monkeypatch.setattr(exp, "training_problem", lambda r: None)
    why = Counter()
    for order in (["derived", "eval"], ["eval", "derived"]):          # run order does not matter
        why.clear()
        got = exp.accepted(order, None, why, ["contradicted_facts"])
        assert [r["record_id"] for r in got] == ["C", "R2", "Y"]
        assert why == {"contradicted_facts": 1, "upstream_excluded": 2}


def test_response_samplers_skip_contradicted_upstream_records(monkeypatch):
    from czech_gen.evaluation import responses as R
    src = [{"role": "main", "doc_id": "d"}]
    recs = {r["record_id"]: {**r, "sources": src} for r in (
        _rec("X", "gen.data_to_text", plan={"facts": [{"origin": "contradiction"}]}),
        _rec("Y", "gen.data_to_text", plan={"facts": []}))}
    monkeypatch.setattr(R, "read_records", lambda path: recs)
    monkeypatch.setattr(R, "run_path", lambda run: run)
    R._UPSTREAM.clear()
    idx = R.upstream_index(["derived"], None, types.SimpleNamespace(supported=lambda r: True))
    assert [r["record_id"] for r in idx["d"]] == ["Y"]


def test_one_form_of_address_per_instruction(presenter, records):
    """#65: the clauses follow the core's register (formal core, formal clauses and vice versa);
    no example mixes them."""
    from czech_gen.present.register import register
    seen = Counter()
    for rec in records:
        for epoch in range(6):
            ex = presenter.example(rec, seed=3, epoch=epoch, private=True)
            if ex is None:
                continue
            core = next(c for c in presenter.cores(rec["task_id"]) if c["id"] == ex["meta"]["core"]["id"])
            instr = ex["_instruction"]
            r = register(instr)
            assert r != "mixed", (rec["task_id"], instr)
            if register(core["text"]) != "neutral":
                assert r == register(core["text"]) == ex["meta"]["register"]
            seen[r] += 1
    assert seen["formal"] and seen["informal"] and seen["neutral"]


def test_every_clause_converts_to_both_registers():
    """The clause templates are converted with a closed table: every one converts completely
    (no informal word left in the formal form) and back to its original."""
    import yaml
    from czech_gen.present.compose import PRESENTATION_DIR
    from czech_gen.present.register import markers, match, register
    fm = yaml.safe_load((PRESENTATION_DIR / "formats.yaml").read_text(encoding="utf-8"))["renderings"]
    ts = yaml.safe_load((PRESENTATION_DIR / "tasks.yaml").read_text(encoding="utf-8"))["tasks"]
    clauses = [c for v in fm.values() for c in (v.get("clauses") or []) + (v.get("empty") or [])]
    clauses += [c for v in ts.values() for st in v.get("stated") or [] for c in st["text"]]
    assert len(clauses) > 500
    for c in clauses:
        assert register(c) != "mixed", c
        f = match(c, "formal")
        assert not markers(f)[1], f
        assert match(f, "informal") == c
    assert match("Bez oprav odpověz „Žádné“.", "formal") == "Bez oprav odpovězte „Žádné“."
    assert match("Pokud text nepotřebuje opravu, napiš „BEZ ZMĚN“.", "formal").endswith("napište „BEZ ZMĚN“.")


def test_empty_answers_are_explicit(cat, presenter, records):
    rec = copy.deepcopy(by_task(records, "ext.ner")[0])
    rec["target"]["spans"] = []
    rec["record_id"] += "-empty"
    ex = presenter.example(rec, rendering="span_list")
    assert ex["messages"][1]["content"] == "Žádné"
    assert "Žádné" in ex["messages"][0]["content"]
    rec = copy.deepcopy(by_task(records, "corr.spelling_correct")[0])
    rec["input"]["text"] = rec["target"]["text"] if "text" in rec["target"] else rec["input"]["text"]
    rec["target"]["edits"] = []
    rec["record_id"] += "-clean"
    ex = presenter.example(rec, rendering="unchanged_marker")
    assert ex["messages"][1]["content"] == "BEZ ZMĚN"
    assert "BEZ ZMĚN" in ex["messages"][0]["content"]


def test_intruder_none_and_insertion_ids(cat, presenter, records):
    for rec in by_task(records, "seg.intruder") + by_task(records, "seg.insertion_point"):
        for ex in examples(presenter, rec, 4):
            m = ex["meta"]
            if rec["task_id"] == "seg.insertion_point":
                assert m["ids"] is None             # the markers are part of the text
            elif not rec["target"]["selected"] and m["rendering"] == "ids":
                assert ex["messages"][1]["content"] == "Žádný"


def test_demonstrations_come_from_other_records(presenter, records):
    seen = 0
    for rec, e in ((r, e) for r in records for e in range(12)):
        ex = presenter.example(rec, epoch=e, demos=records)
        d = ex["meta"].get("demonstration")
        if d:
            seen += 1
            demo = next(r for r in records if r["record_id"] == d)
            assert d != rec["record_id"] and demo["task_id"] == rec["task_id"]
            assert demo["sources"][0]["component"] != rec["sources"][0]["component"]
            assert "Příklad:" in ex["messages"][0]["content"]
    assert seen >= 1


def test_demonstration_sources_are_in_export_provenance(tmp_path, records):
    """A demonstration shows another record's input and answer: its sources are in the example's
    meta.sources (role demonstration), so the split and its audit see every text of the prompt
    (#135). A split then never puts a training prompt on a held-out document."""
    from czech_train.data import make_split, source_docs

    base = exp.load_config()
    cfg = {**base, "demonstrations": True, "presenter": {**(base.get("presenter") or {}), "demo_share": 1.0}}
    exp.export([FIX], tmp_path / "e", config=cfg, allow_smoke=True)
    rows = [json.loads(x) for x in (tmp_path / "e" / "train.jsonl").open()]
    by_id = {r["record_id"]: r for r in records}
    demo = [r for r in rows if r["meta"].get("demonstration")]
    assert demo
    for r in demo:
        m = r["meta"]
        assert "demonstration_sources" not in m
        d = by_id[m["demonstration"]]
        assert [s for s in m["sources"] if s.get("role") == "demonstration"] == \
            [{**s, "role": "demonstration"} for s in source_meta(d["sources"])]
    # hold out plain examples of the demonstrated documents: no training prompt shows those
    # documents, neither as its input nor as a demonstration
    demo_docs = {s["doc_id"] for r in demo for s in r["meta"]["sources"] if s.get("role") == "demonstration"}
    fixed_rows = [r for r in rows if not r["meta"].get("demonstration") and set(source_docs(r)) & demo_docs]
    assert fixed_rows
    fixed = tmp_path / "fixed.jsonl"
    fixed.write_text("".join(json.dumps(r) + "\n" for r in fixed_rows))
    held = {d for r in fixed_rows for d in source_docs(r)}
    make_split([tmp_path / "e" / "train.jsonl"], tmp_path / "s", 0.0, 0, [fixed])
    train = [json.loads(x) for x in (tmp_path / "s" / "train.jsonl").open()]
    assert train and not any(set(source_docs(r)) & held for r in train)
    # independent of meta.sources: the demonstrated record's own documents
    shown = [{s["doc_id"] for s in by_id[r["meta"]["demonstration"]]["sources"]}
             for r in train if r["meta"].get("demonstration")]
    assert not any(d & held for d in shown)


# ----------------------------------------------------------------------------- export

def test_export_is_reproducible(tmp_path, records):
    cfg = exp.load_config()
    a = exp.export([FIX], tmp_path / "a", config=cfg, allow_smoke=True)
    b = exp.export([FIX], tmp_path / "b", config=cfg, allow_smoke=True)
    assert a["sha256"] == b["sha256"] and a["examples"] > len(records)
    assert (tmp_path / "a" / "train.jsonl").read_bytes() == (tmp_path / "b" / "train.jsonl").read_bytes()
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert man["counts"]["projection"]
    for line in (tmp_path / "a" / "train.jsonl").open():
        ex = json.loads(line)
        assert set(ex) == {"messages", "meta"}
        assert {"core", "rendering", "layout", "presentation_version", "pool_version", "sources"} <= set(ex["meta"])


# ----------------------------------------------------------------------------- pools

def test_pool_cheap_checks():
    cfg = pools.load_config("configs/presentation/pools.yaml")
    assert pools.cheap_problems(cfg, "corr.spelling_correct", "Oprav v textu pravopisné chyby.") == []
    assert "format_wording" in pools.cheap_problems(cfg, "corr.spelling_correct", "Oprav chyby a odpověz pouze textem.")
    assert "format_wording" in pools.cheap_problems(cfg, "ext.ner", "Najdi jména a vrať je jako JSON.")
    assert "digits" in pools.cheap_problems(cfg, "sum.abstractive", "Shrň text do 3 vět.")
    assert "placeholders" in pools.cheap_problems(cfg, "tr.translate", "Přelož text do angličtiny.")
    assert pools.cheap_problems(cfg, "tr.translate", "Přelož text {to_lang}.") == []
    assert "not_czech" in pools.cheap_problems(cfg, "corr.spelling_correct", "Please fix the spelling of this text.")
    assert pools.cheap_problems(cfg, "corr.diacritics_restore", "V žádném případě neměň nic jiného než diakritiku.") == []


def test_pool_candidates_are_deduplicated():
    cfg = pools.load_config("configs/presentation/pools.yaml")
    out = json.dumps({"instructions": ["Oprav v textu pravopisné chyby.", "Oprav v textu pravopisné chyby!",
                                       "Najdi a oprav překlepy, nic jiného neměň.", "Use JSON."]})
    gen = {"gen|corr.spelling_correct|-|terse|0": {"status": "ok", "output": out}}
    cands, stats = pools.candidates(cfg, gen)
    texts = [c["text"] for c in cands]
    assert "Oprav v textu pravopisné chyby." in texts or "Oprav v textu pravopisné chyby!" in texts
    assert len([t for t in texts if t.startswith("Oprav v textu")]) == 1
    assert stats[("corr.spelling_correct", "near_duplicate")] >= 1


def test_pool_lexicon_check(monkeypatch):
    """#136: a generated core with a word MorfFlex does not know is dropped at build (allow list and
    prefixes for valid technical words); no check without `checks.lexicon`."""
    import czech_gen.lexres as lexres
    known = {"urči", "lemma", "slov", "v", "textu", "vyjmi", "ze", "slova"}
    monkeypatch.setattr(lexres, "morfflex", lambda: types.SimpleNamespace(
        analyze=lambda w: [("x", "y")] if w.lower() in known else []))
    assert pools.lexicon_check({"checks": {}}) is None
    unknown = pools.lexicon_check({"checks": {"lexicon": {"allow_prefixes": ["lemat"], "allow": ["koreference"]}}})
    assert unknown("Urči lemma slov v textu.") == []
    assert unknown("Urč lemata slov v {text}.") == ["Urč"]          # placeholders are not words
    assert unknown("Vyjmij ze textu slova, koreference.") == ["Vyjmij"]


def test_pool_input_description_without_inputs():
    assert pools._input_desc({"input": []}).startswith("none")
    assert pools._input_desc({"input": [{"field": "a", "kind": "premise"}, {"field": "b", "kind": "hypothesis"}]}) \
        == "a text, a statement about it"


def test_pool_judge_verdicts_parse():
    reqs = [{"id": "j", "ids": ["g1", "g2", "g3"]}]
    res = {"j": {"status": "ok", "output": json.dumps({"verdicts": [
        {"id": "g1", "ok": True, "problems": []}, {"id": "g2", "ok": False, "problems": ["unnatural"]},
        {"id": "g3", "ok": True, "problems": ["hint"]}]})}}
    v = pools.verdicts(res, reqs)
    assert v["g1"]["ok"] and not v["g2"]["ok"] and not v["g3"]["ok"]


def test_committed_pools_meet_their_targets(cat, presenter):
    rep = json.loads((Path("tasks/presentation/pools/report.json")).read_text())
    for t, r in rep["tasks"].items():
        assert r["training_cores"] >= 0.8 * r["target"], t
        assert min(r["by_cell"].values()) >= 5, t
    for t in presenter.spec.tasks:
        cores = presenter.cores(t)
        texts = [c["text"] for c in cores]
        assert len(texts) == len(set(texts)), t


def test_export_takes_production_records_only_by_default(tmp_path, records):
    smoke = [r for r in records if r["provenance"]["mode"] != "production"]
    assert smoke                                   # the fixture holds #23 smoke records
    rep = exp.export([FIX], tmp_path / "x")
    versions = exp.load_config()["require"]["dataset_version"]
    other = [r for r in records if r["provenance"]["mode"] == "production"
             and r["provenance"]["dataset_version"] not in ([versions] if isinstance(versions, str) else versions)]
    expected = {"mode 'smoke'": len(smoke)}
    for r in other:                                # v0.3 records (#34 Wiktionary) under an older export config
        key = f"dataset {r['provenance']['dataset_version']!r}"
        expected[key] = expected.get(key, 0) + 1
    assert rep["not_exported"] == expected
    for line in (tmp_path / "x" / "train.jsonl").open():
        rid = json.loads(line)["meta"]["record_id"].split("~")[0]
        assert next(r for r in records if r["record_id"] == rid)["provenance"]["mode"] == "production"
    r = copy.deepcopy(records[0])
    r["provenance"]["exclusions"]["benchmark_version"] = "bench-0.1"
    assert exp.provenance_problem(r, exp.load_config()["require"])
    assert exp.provenance_problem(r, None) is None
    assert not exp.load_config()["demonstrations"]


def test_ner_subsets_of_flat_annotations_leave_out_only_atomic_spans(records):
    """Without nested annotation a left-out wider span could hide an entity (#136: only one-word
    spans and dates may be left out)."""
    rec = copy.deepcopy([r for r in by_task(records, "ext.ner", label_set="all") if r["target"]["spans"]][0])
    rec["target"].pop("allow_nested", None)
    rec["parameters"]["allow_nested"] = False
    rec["target"]["spans"] = [{"start": 0, "end": 3, "text": "Ala", "label": "osoba"},
                              {"start": 4, "end": 20, "text": "Univerzita Karlova", "label": "organizace"}]
    got = [exp.project_subset(rec, random.Random(k)) for k in range(30)]
    assert all(p is None or "organizace" in p["target"]["label_set"] for p in got)
    assert any(p is not None for p in got)


def test_ner_titles_contrast(cat, presenter, records):
    """#136: names with vs without academic titles on the same input, distinct targets, each
    instruction stating its choice."""
    text = "Přednášel prof. MUDr. Jan Novák, CSc. z Brna a po něm Ing. Petr Malý."
    def sp(t, label):
        i = text.index(t)
        return {"start": i, "end": i + len(t), "text": t, "label": label}
    rec = copy.deepcopy([r for r in by_task(records, "ext.ner", label_set="all") if r["target"]["spans"]][0])
    rec["input"]["text"] = text
    rec["target"]["spans"] = [sp("Jan Novák", "osoba"), sp("Brna", "místo"), sp("Petr Malý", "osoba")]
    rec["parameters"]["titles"] = "excluded"
    t = exp.project_titles(rec)
    assert [s["text"] for s in t["target"]["spans"]] == ["prof. MUDr. Jan Novák, CSc.", "Brna", "Ing. Petr Malý"]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in t["target"]["spans"])
    assert presenter.values(rec)["_titled"] and presenter.values(t)["_titled"]
    a, b = presenter.example(rec, epoch=1), presenter.example(t, epoch=1)
    assert a["messages"][1]["content"] != b["messages"][1]["content"]
    assert "bez" in a["messages"][0]["content"] and "titul" in b["messages"][0]["content"]
    # an annotation that already put a title into a person span gives no variant
    bad = copy.deepcopy(rec)
    bad["target"]["spans"][0] = sp("MUDr. Jan Novák", "osoba")
    assert exp.project_titles(bad) is None


def test_input_specific_instructions_get_no_demonstration(presenter, records):
    """A demonstration shares the instruction: never when it names input-specific words,
    categories, label subsets or items."""
    proj = [exp.project_selected(r, 1, random.Random(0)) for r in by_task(records, "morph.lemmatize", mode="all_words")]
    pool = records + [p for p in proj if p]
    for rec in pool:
        for e in range(12):
            ex = presenter.example(rec, epoch=e, demos=pool)
            if ex["meta"].get("demonstration"):
                assert rec["task_id"] not in ("morph.feature_identify", "cls.period_estimate")
                assert rec["parameters"].get("mode") != "selected" and rec["parameters"].get("label_set") != "subset"
                assert not rec["parameters"].get("anchor_first")


def test_composed_ranking_and_correction_prompts_are_consistent(cat, presenter, records):
    """Representative composed prompts: what the instruction asks for is what the answer is."""
    for rec in records:
        for ex in examples(presenter, rec, 12):
            m, user = ex["meta"], ex["messages"][0]["content"]
            if rec["task_id"] == "ret.rerank":
                assert m["rendering"] != "graded_lines"
                if m["rendering"] == "reordered_passages":
                    assert "všechny pasáže" in user
                elif not m["format"]["own"]:
                    assert "všech" in user
            if rec["task_id"] in ("corr.spelling_correct", "corr.ocr_correct"):
                assert m["rendering"] != "flagged_spans"
            if rec["task_id"] in ("seg.insertion_point", "seg.intruder"):
                assert "odpověz, že" not in user
            if rec["task_id"] == "ret.relevant_span_highlight" and m["rendering"].startswith("json"):
                # the answer's label (#7), not null, whichever way the format states it
                assert ('"typ" je vždy "relevantní"' in user or '"typ": "relevantní"' in user) and "null" not in user


# Parameters that decide whether the target is empty (the number of things to find or change,
# or the drawn result itself). An empty-answer clause conditioned on them would be shown only
# when the answer is empty, giving the label away; condition it on the operation or design instead.
_OUTCOME_KEYS = {"result", "n_targets", "n_matches", "n_edits", "n_mentions", "n_errors", "n_claims"}


def test_empty_clause_does_not_depend_on_the_outcome():
    import yaml
    spec = yaml.safe_load((Path(__file__).resolve().parents[1] / "tasks/presentation/tasks.yaml").read_text())
    tasks = spec.get("tasks", spec)
    leaks = {tid: sorted(set(t["empty"]) & _OUTCOME_KEYS) for tid, t in tasks.items()
             if isinstance(t, dict) and isinstance(t.get("empty"), dict) and set(t["empty"]) & _OUTCOME_KEYS}
    assert not leaks, leaks


def test_coreference_type_note_follows_the_mode(presenter, records):
    """given_entity labels every mention "zmínka"; only cluster mode uses E1, E2, … (#90 review)."""
    rec = by_task(records, "ext.coreference", mode="given_entity")[0]
    clusters = copy.deepcopy(rec)
    clusters["parameters"]["mode"] = "clusters"
    clusters["input"].pop("entity", None)
    for s in clusters["target"]["spans"]:
        s["label"] = "E1"
    clusters["target"]["label_set"] = ["E1"]
    for r, want, other in ((rec, '"zmínka"', "E1, E2"), (clusters, "E1, E2", '"zmínka"')):
        seen = 0
        for seed in range(40):
            for rendering in ("json_records", "json_offsets"):
                ex = presenter.example(r, seed=seed, epoch=0, rendering=rendering)
                if ex is None:
                    continue
                prompt = ex["messages"][0]["content"]
                assert other not in prompt, (rendering, prompt)
                seen += want in prompt
        assert seen, r["parameters"]["mode"]


def test_conflicting_sufficiency_drops_the_teacher_side_only(monkeypatch):
    """#120: identical task / input / parameters with different decisions keep the original
    (#9 projection) and drop the teacher record; agreeing pairs stay; eval records built on a
    dropped one go too."""
    def suff(rid, method, decision, q="q"):
        r = _rec(rid, "ret.evidence_sufficiency")
        r.update(input={"q": q}, parameters={"p": 1}, generation={"method": method},
                 target={"records": [{"rozhodnuti": decision}]})
        return r
    runs = {"a": [suff("O1", "deterministic", "odpovědět"), suff("O2", "deterministic", "hledat dál", q="z")],
            "b": [suff("T1", "teacher", "doptat se"), suff("T2", "teacher", "hledat dál", q="z"),
                  _rec("E1", "eval.refine", "flawed_response", from_record="T1")]}
    monkeypatch.setattr(exp, "read_records", lambda d: {r["record_id"]: r for r in runs[str(d)]})
    monkeypatch.setattr(exp, "training_problem", lambda r: None)
    why = Counter()
    got = exp.accepted(["a", "b"], None, why, ["conflicting_sufficiency"])
    assert [r["record_id"] for r in got] == ["O1", "O2", "T2"]
    assert why == {"conflicting_sufficiency": 1, "upstream_excluded": 1}


def test_stale_highlight_instruction_rule():
    old = _rec("E", "eval.refine", "flawed_response", from_record="ret.relevant_span_highlight/x@y")
    old["input"] = {"request": 'Odpověz polem JSON objektů s klíči "text" a "typ"; "typ" je vždy null.'}
    rule = ["stale_highlight_instruction"]
    assert exp.content_problem(old, rule) == "stale_highlight_instruction"
    assert exp.content_problem(old, []) is None
    fixed = copy.deepcopy(old)
    fixed["input"]["request"] = fixed["input"]["request"].replace("null", '"relevantní"')
    assert exp.content_problem(fixed, rule) is None
    other = copy.deepcopy(old)
    other["strata"]["from_record"] = "ext.keyphrases/x@y"
    assert exp.content_problem(other, rule) is None


def test_export_of_two_dataset_versions_and_dropped_records(tmp_path, monkeypatch):
    """#133: `require.dataset_version` may list versions, and `drop_records` leaves single records
    out after a check of the runs, counted by reason."""
    from collections import Counter
    def rec(i, version):
        return {"record_id": f"t/{i}", "task_id": "corr.diacritics_restore", "input": {"text": "a"},
                "target": {"text": "a"}, "parameters": {}, "validation": {"status": "accepted"},
                "provenance": {"mode": "production", "dataset_version": version, "exclusions_fixture": False,
                               "exclusions": {"benchmark_version": "bench-0.2"}}}
    recs = {r["record_id"]: r for r in (rec(1, "v0.2"), rec(2, "v0.3"), rec(3, "v0.3"), rec(4, "v0.9"))}
    monkeypatch.setattr(exp, "read_records", lambda d: recs)
    cfg = exp.load_config(exp.REPO_ROOT / "configs/presentation/export_prod3.yaml")
    (tmp_path / "generation/prod3-logs").mkdir(parents=True)
    (tmp_path / "generation/prod3-logs/drop_records.json").write_text('{"t/3": "lost_formulas"}', encoding="utf-8")
    monkeypatch.setenv("CZECH_CORPUS_DATA", str(tmp_path))
    out = Counter()
    got = exp.accepted(["x"], cfg["require"], out, cfg["exclude"], exp._dropped(cfg["drop_records"]))
    assert [r["record_id"] for r in got] == ["t/1", "t/2"]
    assert out == {"lost_formulas": 1, "dataset 'v0.9'": 1}
    assert exp._dropped(None) == {}


# ----------------------------------------------------------------------------- variants and balance (#136)

def _graded_rerank(records, grades):
    rr = copy.deepcopy(by_task(records, "ret.rerank", mode="listwise")[0])
    ids = list(rr["input"]["candidates"])
    rr["target"]["grades"] = {i: g for i, g in zip(ids, grades)}
    rr["target"]["ranked"] = sorted(ids, key=lambda c: -rr["target"]["grades"][c])
    return rr


def test_rerank_cutoff_variants(cat, presenter, records):
    rr = _graded_rerank(records, [2, 1, 0])
    rel = exp.variant_cutoff(rr, "relevant_only", random.Random(0))
    ids = list(rr["input"]["candidates"])
    assert rel["target"]["ranked"] == ids[:2] and rel["parameters"]["cutoff"] == "relevant_only"
    seen_k = set()
    for k in range(10):
        top = exp.variant_cutoff(rr, "top_k", random.Random(k))
        seen_k.add(top["parameters"]["k"])
        assert top["target"]["ranked"] == ids[:top["parameters"]["k"]] == ids[:top["target"]["cutoff"]]
    assert seen_k == {1, 2}
    # no grade boundary: no top_k; nothing relevant: an empty relevant_only answer
    assert exp.variant_cutoff(_graded_rerank(records, [0, 0, 0]), "top_k", random.Random(0)) is None
    none = exp.variant_cutoff(_graded_rerank(records, [0, 0, 0]), "relevant_only", random.Random(0))
    assert none["target"]["ranked"] == []
    for rec, empty in ((rel, False), (top, False), (none, True)):
        for e in range(EPOCHS):
            ex = presenter.example(rec, epoch=e)
            assert ex is not None, rec["parameters"]
            core = next(c for c in presenter.cores("ret.rerank") if c["id"] == ex["meta"]["core"]["id"])
            assert (core.get("when") or {}).get("cutoff") == [rec["parameters"]["cutoff"]]
            user, answer = ex["messages"][0]["content"], ex["messages"][1]["content"]
            f = ex["meta"]["format"]
            if f["clause"] is not None and not f["omitted"]:        # the cutoff wording of the format clause
                clause = presenter.format_spec(rec, ex["meta"]["rendering"])["clauses"][f["clause"]]
                assert "vybran" in clause and "všech" not in clause
            if rec["parameters"]["cutoff"] == "top_k":
                assert exp.top_k_values(rec["target"]["grades"]) and "nejrelevantněj" in user
            if empty:
                assert answer in ("Žádná", "[]")
    # a cutoff-none record never gets a cutoff core
    for e in range(EPOCHS):
        ex = presenter.example(rr, epoch=e)
        core = next(c for c in presenter.cores("ret.rerank") if c["id"] == ex["meta"]["core"]["id"])
        assert "cutoff" not in (core.get("when") or {})


def test_rerank_cutoff_generation_rule():
    from czech_gen.teacher_tasks import cut_ranking, rerank_problems, top_k_values
    g = {"a": 2, "b": 2, "c": 1, "d": 0}
    assert top_k_values(g) == [2, 3] and top_k_values({"a": 1, "b": 1}) == []
    assert cut_ranking(["a", "b", "c", "d"], g, "relevant_only") == ["a", "b", "c"]
    assert cut_ranking(["a", "b", "c", "d"], g, "top_k", 2) == ["a", "b"]
    with pytest.raises(ValueError):
        cut_ranking(["a", "b", "c", "d"], g, "top_k", 1)          # inside a grade: ambiguous
    rec = {"input": {"candidates": dict.fromkeys(g, "x")}, "parameters": {"cutoff": "top_k", "k": 2}}
    assert rerank_problems(rec, {"ranked": ["a", "b"], "grades": g, "cutoff": 2}) == []
    assert rerank_problems(rec, {"ranked": ["a", "c"], "grades": g, "cutoff": 2})
    rec["parameters"] = {"cutoff": "relevant_only"}
    assert rerank_problems(rec, {"ranked": ["a", "b"], "grades": g, "cutoff": None})


def test_anchor_pos_and_binary_variants(cat, presenter, records):
    ro = by_task(records, "seg.reorder")[0]
    v = exp.variant_anchor_first(ro)
    assert v["parameters"]["anchor_first"] is True and v["target"] == ro["target"]
    for e in range(EPOCHS):
        ex = presenter.example(v, epoch=e)
        first = ex["meta"]["ids"]["shown"][v["target"]["order"][0]]
        assert first in ex["messages"][0]["content"].split("\n\n")[0] or first in ex["messages"][0]["content"]
        assert ex["meta"]["demonstration"] if "demonstration" in ex["meta"] else True
    pos = by_task(records, "morph.pos_tag", mode="all_words")[0]
    up = exp.variant_pos(pos, "upos_codes+include_punctuation")
    assert up["parameters"]["tag_names"] == "upos_codes" and up["parameters"]["include_punctuation"] is True
    outs = {presenter.example(up, epoch=e)["messages"][1]["content"] for e in range(EPOCHS)}
    assert any("PUNCT" in o for o in outs) and not any("podstatné jméno" in o for o in outs)
    rel = [r for r in by_task(records, "ret.relevance_classify", label_set="graded")
           if all(v in (["relevantní"], ["nerelevantní"]) for v in r["target"]["per_item"].values())][0]
    b = exp.variant_binary(rel)
    assert b["parameters"]["label_set"] == "binary" and b["target"]["label_set"] == ["relevantní", "nerelevantní"]
    for e in range(EPOCHS):
        ex = presenter.example(b, epoch=e)
        assert "částečně" not in ex["messages"][0]["content"]
    part = copy.deepcopy(rel)
    next(iter(part["target"]["per_item"].values()))[0] = "částečně relevantní"
    assert exp.variant_binary(part) is None


def test_variants_replace_records_and_are_counted(records):
    cfg = {"variants": {"seg.reorder": {"anchor_first": 1.0}, "morph.pos_tag": {"upos_codes": 0.5}}}
    counts = Counter()
    out = exp.variants(records, cfg, 0, counts)
    assert len(out) == len(records)
    ro = [r for r in out if r["task_id"] == "seg.reorder"]
    assert ro and all(r["parameters"]["anchor_first"] and r["record_id"].endswith("~anchor_first")
                      and r["generation"]["variant"]["rule"] == "anchor_first" for r in ro)
    assert counts["seg.reorder:anchor_first"] == len(ro)
    with pytest.raises(ValueError):
        exp.variants(records, {"variants": {"seg.reorder": {"nonsense": 1}}}, 0)


def test_balance_caps_a_label_and_reports_it(records):
    def rec(i, label):
        return {"record_id": f"cls.text_type/{i:04d}", "task_id": "cls.text_type",
                "target": {"per_item": {"k1": [label]}, "labels": None}}
    recs = [rec(i, "zpráva") for i in range(80)] + [rec(100 + i, "názor") for i in range(20)]
    kept, rep = exp.balance(recs, {"balance": {"cls.text_type": {"max_share": {"zpráva": 0.5}}}}, 0)
    n = Counter(exp.balance_key(r) for r in kept)
    assert n["názor"] == 20 and n["zpráva"] == 20
    assert rep["cls.text_type"]["values"]["zpráva"] == {"before": 80, "after": 20, "share": 0.5}
    assert rep["cls.text_type"]["total"] == {"before": 100, "after": 40}
    assert exp.balance(recs, {}, 0) == (recs, {})
    # keys: empty answers, a field of record rows, mixed labels
    assert exp.balance_key({"target": {"records": [], "fields": {}}}) == "empty"
    assert exp.balance_key({"target": {"spans": []}}) == "empty"
    assert exp.balance_key({"target": {"records": [{"rozhodnuti": "odpovědět"}]}}, "field:rozhodnuti") == "odpovědět"
    assert exp.balance_key({"target": {"labels": ["a", "b"]}}) == "mixed"


def test_balance_simultaneous_and_infeasible_caps():
    """#136 review: several caps of one task are applied with the total of the moment until
    nothing changes, the result keeps every cap, and caps only an empty task meets are an error."""
    def rec(i, label):
        return {"record_id": f"cls.topic/{i:04d}", "task_id": "cls.topic", "target": {"labels": [label]}}
    recs = [rec(i, "a") for i in range(60)] + [rec(100 + i, "b") for i in range(30)] + [rec(200 + i, "c") for i in range(10)]
    cfg = {"balance": {"cls.topic": {"max_share": {"a": 0.4, "b": 0.4}}}}
    kept, rep = exp.balance(recs, cfg, 0)
    n = Counter(exp.balance_key(r) for r in kept)
    assert n == {"a": 20, "b": 20, "c": 10}                          # the largest counts within both caps
    assert rep["cls.topic"]["total"] == {"before": 100, "after": 50}
    assert {k: v["after"] for k, v in rep["cls.topic"]["values"].items()} == dict(n)
    # three caps whose order matters for a single pass with a stale total
    assert exp.balance_counts({"a": 50, "b": 45, "c": 5}, {"b": 0.3, "a": 0.3, "c": 0.5}) == {"a": 3, "b": 3, "c": 5}
    for n0, caps in [({"a": 9, "b": 7, "c": 3, "d": 1}, {"a": 0.25, "b": 0.25, "c": 0.25}),
                     ({"x": 1000, "y": 1}, {"x": 0.999}), ({"x": 5, "y": 5}, {"x": 0.0})]:
        keep = exp.balance_counts(n0, caps)
        t = sum(keep.values())
        assert all(keep[k] <= c * t + 1e-9 for k, c in caps.items() if k in keep), (n0, caps, keep)
        assert all(keep[k] == n0[k] for k in n0 if k not in caps)
    # every value capped, caps summing to less than 1: only an empty task would comply
    with pytest.raises(ValueError, match="infeasible"):
        exp.balance([r for r in recs if exp.balance_key(r) != "c"], cfg, 0)
    with pytest.raises(ValueError, match="max_share"):
        exp.balance(recs, {"balance": {"cls.topic": {"max_share": {"a": 1.5}}}}, 0)
    with pytest.raises(ValueError, match="unknown key"):
        exp.balance(recs, {"balance": {"cls.topic": {"key": "nonsense", "max_share": {"a": 0.5}}}}, 0)


def test_overlap_gate_relabels_or_leaves_out_old_avoid_records():
    """#136 review: ret.query_generate records stating lexical_overlap=avoid, accepted before the
    gate, are checked at export: compliant ones stay, ones sharing a word with the passage become
    lexical_overlap=allowed, ones pointing at the passage are left out."""
    text = "Rudolf Welser zemřel roku 1873 v Praze. Jeho život byl spojen s armádou."

    def rec(i, items, overlap="avoid"):
        return {"record_id": f"ret.query_generate/{i}", "task_id": "ret.query_generate",
                "parameters": {"n_queries": len(items), "style": "question", "lexical_overlap": overlap},
                "input": {"text": text}, "target": {"items": items, "ordered": False}, "generation": {}}
    ok = rec(1, ["V kterém roce skonal Welser?", "Kde Welser naposledy vydechl?"])
    shared = rec(2, ["Kdy zemřela Welserova choť?", "Kde Welser naposledy vydechl?"])
    deictic = rec(3, ["Kdy skonal tento šlechtic?", "Kde Welser naposledy vydechl?"])
    allowed = rec(4, ["Kdy zemřel Rudolf Welser?"], "allowed")
    assert exp.overlap_gate(ok) == (ok, None) and exp.overlap_gate(allowed) == (allowed, None)
    new, why = exp.overlap_gate(shared)
    assert why == "avoid->allowed" and new["parameters"]["lexical_overlap"] == "allowed"
    assert new["generation"]["relabel"] == {"rule": "avoid->allowed", "shared": ["zemrela"]}
    assert shared["parameters"]["lexical_overlap"] == "avoid"            # the stored record is not changed
    assert exp.overlap_gate(deictic) == (None, "lexical_overlap_deictic")
    ne, counts = Counter(), Counter()
    out = exp.overlap_gated([ok, shared, deictic, allowed], ne, counts)
    assert [r["record_id"] for r in out] == [ok["record_id"], shared["record_id"], allowed["record_id"]]
    assert ne == {"lexical_overlap_deictic": 1} and counts == {"ret.query_generate:avoid->allowed": 1}


def test_export_reports_variants_and_balance(tmp_path, records):
    cfg = exp.load_config()
    cfg = {**cfg, "variants": {"seg.reorder": {"anchor_first": 1.0}},
           "balance": {"ret.relevance_classify": {"max_share": {"nerelevantní": 0.3}}}}
    exp.export([FIX], tmp_path / "a", config=cfg, allow_smoke=True)
    man = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert man["counts"]["variant"].get("seg.reorder:anchor_first")
    b = man["balance"]["ret.relevance_classify"]
    dropped = sum(v["before"] - v["after"] for v in b["values"].values())
    assert dropped == sum(v for k, v in man["not_exported"].items() if k.startswith("balance:ret.relevance_classify:"))
