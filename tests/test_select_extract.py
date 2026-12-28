"""Composite select-then-extract tasks (#107): comp.classify_then_extract over accepted ext.ner
records, comp.filter_sort_extract over accepted ext.events records. Mock teachers only."""

import hashlib
import json
import re

import pytest

from czech_gen.interfaces import Skip
from czech_gen.present import Presenter
from czech_gen.render import check_rendered, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.teacher_ext.classify import label_names
from czech_gen.teacher_ext.select_extract import ClassifyExtractTeacher, project_ner
from czech_gen.teacher_tasks import NER_LABELS
from czech_gen.validate import check_record
from czech_tasks import catalogue as catmod

import gen_corpus
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from test_teacher_gen import Mock, _text_of, config, ner_answer, pool  # noqa: F401 (pytest fixture)

CAT = catmod.load()

CLASSIFY = {
    "ext.ner": {"n": 24, "sampler": "generic_text", "generator": "ner_teacher", "length_words": [20, 120],
                "passages_per_document": 2,
                "parameters": {"label_set": "all", "allow_nested": {"choice": {True: 3, False: 1}}}},
    "comp.classify_then_extract": {"n": 10, "from_task": "ext.ner", "sampler": "classify_extract_from_ner",
                                   "generator": "classify_extract_teacher", "length_words": [80, 700],
                                   "item_words": [20, 120], "n_passages": [3, 4], "empty_share": 0.3,
                                   "hinted_empty_keep": 1.0},
}


def classify_teacher(req, attempt):
    """NER as test_teacher_gen.ner_answer; a passage belongs to every category whose name shares
    a stem with it (školství: škol, místní samospráva: obec), else jiné."""
    c = req["messages"][-1]["content"]
    if c.startswith("Assign each Czech passage"):
        cats = [re.sub(r"\s*\(.*$", "", x[2:]).strip() for x in c.split("PASSAGES:")[0].splitlines()
                if x.startswith("- ") and not x.startswith('- "') and not x.startswith("- Use") and not x.startswith("- Decide")]
        blocks = re.split(r"(?m)^\[(\d+)\]\n", c.split("PASSAGES:\n", 1)[1].rsplit("\n\nGive the categories", 1)[0])
        out = {}
        for k in range(1, len(blocks), 2):
            text = blocks[k + 1].lower()
            labs = [x for x in cats if (x == "školství" and "škol" in text) or (x == "místní samospráva" and "obec" in text)]
            out[blocks[k]] = labs or ["jiné"]
        return json.dumps({"passages": out}, ensure_ascii=False)
    block = c.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]
    return ner_answer(block)


def _run(pool, tmp_path, tasks, teacher, rounds=2):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        for _ in range(rounds):
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=Mock(teacher))
        recs = list(st.records().values())
    return run, recs


def test_classify_then_extract_chain(pool, tmp_path):
    run, recs = _run(pool, tmp_path, CLASSIFY, classify_teacher)
    ner = {r["record_id"]: r for r in recs if r["task_id"] == "ext.ner"}
    comp = [r for r in recs if r["task_id"] == "comp.classify_then_extract"]
    assert comp and {r["validation"]["status"] for r in comp} == {"accepted"}, [r["validation"] for r in comp]
    pres = Presenter(CAT)
    gen = run.generators["comp.classify_then_extract"]
    seen_empty = seen_spans = False
    for r in comp:
        assert check_record(r, pool, CAT, gen, run.expected_provenance()) == [], r["record_id"]
        t, inp, st = r["target"], r["input"], r["strata"]
        assert 3 <= len(inp["passages"]) <= 4 and inp["target_category"] in label_names(inp["categories"])
        assert t["label_set"] == r["parameters"]["entity_types"]
        if st["type_set"] == "all":
            assert t["label_set"] == NER_LABELS
        selected = t["components"]["selected"]
        assert selected == [p for p, labs in t["components"]["cls.custom_categories"].items()
                            if inp["target_category"] in labs]
        for s in t["spans"]:                      # only the target category's passages, verbatim
            assert s["source_id"] in selected and s["label"] in t["label_set"]
            assert inp["passages"][s["source_id"]][s["start"]:s["end"]] == s["text"]
        # every passage is an upstream ext.ner record's passage
        for pid, rid in st["passage_records"].items():
            assert ner[rid]["input"]["text"] == inp["passages"][pid]
        seen_empty |= not t["spans"]
        seen_spans |= bool(t["spans"])
        out = render_target(r, "span_list", CAT)
        assert check_rendered(r, out, "span_list", CAT) == []
        assert out == "Žádné" or all(line.split(": ", 1)[-1] in "".join(inp["passages"].values())
                                     for line in out.splitlines())
        assert pres.supported(r)
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None
            user = ex["messages"][0]["content"]
            assert inp["target_category"] in user
    assert seen_empty and seen_spans


def test_empty_answers_of_hinted_categories_are_thinned(pool, tmp_path):
    tasks = {**CLASSIFY, "comp.classify_then_extract": {**CLASSIFY["comp.classify_then_extract"],
                                                       "hinted_empty_keep": 0.0, "empty_share": 0.0}}
    run, recs = _run(pool, tmp_path, tasks, classify_teacher)
    comp = [r for r in recs if r["task_id"] == "comp.classify_then_extract"]
    skipped = [r for r in comp if r["validation"]["status"] == "skipped"]
    assert skipped and all("hinted_empty_keep" in r["validation"]["problems"][0] for r in skipped)
    assert all(r["target"]["spans"] for r in comp if r["validation"]["status"] == "accepted")


def test_classification_does_not_see_the_target_or_the_entities(pool, tmp_path):
    run, recs = _run(pool, tmp_path, CLASSIFY, classify_teacher)
    comp = [r for r in recs if r["task_id"] == "comp.classify_then_extract"]
    gen = run.generators["comp.classify_then_extract"]
    for r in comp:
        prompt = gen.request(r)["messages"][-1]["content"]
        assert r["input"]["target_category"] not in prompt.split("PASSAGES:")[1]
        assert "entit" not in prompt.lower()


def test_projection_of_the_ner_annotation():
    text = "Univerzita Karlova v Praze přijala Josefa Nováka."
    spans = [{"start": 0, "end": 26, "text": "Univerzita Karlova v Praze", "label": "organizace"},
             {"start": 21, "end": 26, "text": "Praze", "label": "místo"},
             {"start": 35, "end": 48, "text": "Josefa Nováka", "label": "osoba"}]
    nested = {"input": {"text": text}, "target": {"spans": spans, "allow_nested": True}}
    assert [s["text"] for s in project_ner(nested, ["místo"])] == ["Praze"]                 # nested place
    assert [s["text"] for s in project_ner(nested, ["místo", "organizace"])] == ["Univerzita Karlova v Praze"]
    assert [s["text"] for s in project_ner(nested, NER_LABELS)] == ["Univerzita Karlova v Praze", "Josefa Nováka"]
    flat = {"input": {"text": text}, "target": {"spans": [spans[0], spans[2]]}}
    with pytest.raises(Skip):
        project_ner(flat, ["místo"])               # the place may be hidden inside the organization
    assert len(project_ner(flat, NER_LABELS)) == 2


def test_validation_recomputes_the_composition(pool, tmp_path):
    run, recs = _run(pool, tmp_path, CLASSIFY, classify_teacher)
    gen = run.generators["comp.classify_then_extract"]
    r = next(r for r in recs if r["task_id"] == "comp.classify_then_extract" and r["target"]["spans"])
    bad = json.loads(json.dumps(r))
    bad["target"]["spans"] = bad["target"]["spans"][1:]
    assert any("differ from the composition" in p for p in gen.validate(bad, bad["target"]))
    sel = r["target"]["spans"][0]["source_id"]       # a selected passage relabelled: its spans must go
    bad = json.loads(json.dumps(r))
    bad["target"]["components"]["cls.custom_categories"][sel] = ["jiné"]
    assert any("differ from the composition" in p for p in gen.validate(bad, bad["target"]))
    bad = json.loads(json.dumps(r))
    bad["target"]["components"]["cls.custom_categories"][sel] = ["neznámá"]
    assert "labels outside the category set" in gen.validate(bad, bad["target"])


def test_spec_refusals(pool):
    with pytest.raises(SpecError, match="n_passages"):
        Run(config({**CLASSIFY, "comp.classify_then_extract": {**CLASSIFY["comp.classify_then_extract"],
                                                              "n_passages": [2, 4]}}), pool, CAT)
    with pytest.raises(SpecError, match="report_classification"):
        Run(config({**CLASSIFY, "comp.classify_then_extract": {**CLASSIFY["comp.classify_then_extract"],
                                                              "parameters": {"report_classification": True}}}),
            pool, CAT)
    assert ClassifyExtractTeacher(None).SUPPORTED == {"report_classification": (False,)}


# ============================================================================ comp.filter_sort_extract

CHRONICLE = [
    "Roku 1932 byla obecná škola rozšířena o čtvrtou třídu.",
    "Roku 1934 postavena byla nová hasičská zbrojnice.",
    "Dne 1. září 1936 zahájila provoz nová měšťanská škola.",
    "V březnu 1938 byla při škole zřízena žákovská knihovna.",
    "Téhož roku byl opraven most přes potok.",
    "Později byl při škole založen pěvecký sbor.",
    "Roku 1947 byla v obci otevřena mateřská škola.",
    "V květnu 1949 byla vydlážděna hlavní silnice.",
    "Roku 1951 byl učitel Josef Novák jmenován řídícím učitelem školy.",
    "Roku 1953 vyhořela stodola na kraji obce.",
]


_BASE = gen_corpus.documents


def _chronicle_docs():
    docs = _BASE()
    for i in range(12):
        ss = [CHRONICLE[(i * 3 + k) % len(CHRONICLE)] for k in range(7)]
        text = " ".join(ss[:3]) + "\n\n" + " ".join(ss[3:])
        d = gen_corpus._doc(200 + i, "train", component="comp:kronika" if i < 6 else None)
        d.update(text=text, n_chars=len(text), text_sha1=hashlib.sha1(text.encode()).hexdigest())
        docs.append(d)
    return docs


@pytest.fixture
def chron_pool(tmp_path, monkeypatch):
    monkeypatch.setattr(gen_corpus, "documents", _chronicle_docs)
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


FILTER = {
    "ext.events": {"n": 16, "sampler": "events_passage", "select": {"source": ["wikisource"]}, "generator": "events_teacher", "length_words": [40, 160],
                   "plain_share": 1.0, "field_sets": {"udalost datum misto citace": 1},
                   "parameters": {"event_filter": "none", "n_documents": 1}},
    "comp.filter_sort_extract": {"n": 12, "from_task": "ext.events", "sampler": "filter_sort_from_events",
                                 "generator": "filter_sort_teacher", "length_words": [100, 800],
                                 "doc_words": [40, 160], "n_documents": [2, 3], "hint_share": 1.0,
                                 "field_sets": {"datum popis citace": 1, "datum popis citace dokument": 1,
                                                "datum citace misto": 1},
                                 "parameters": {"sort": {"choice": {"chronological": 1, "reverse_chronological": 1}},
                                                "date_condition": {"choice": {"after": 1, "before": 1, "between": 1}}}},
}
YEAR = re.compile(r"(?:(\d{1,2})\. září |v (březnu|květnu) )?(?:roku )?(1\d{3})", re.I)
MONTHS = {"březnu": 3, "květnu": 5}


def events_teacher(req, attempt):
    """Every sentence with a year is an event dated by it; the topic is školství for a sentence
    about a school."""
    c = req["messages"][-1]["content"]
    if c.startswith("Decide for each event"):
        evs = re.findall(r"(?m)^\[(\d+)\] description: .*\n    passage: (.*)$", c)
        return json.dumps({"events": {k: "škol" in p for k, p in evs}}, ensure_ascii=False)
    text = _text_of(req)
    out = []
    for sent in re.split(r"(?<=\.)\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ])", text):
        sent = sent.strip()
        m = YEAR.search(sent)
        iso = dt = None
        if m:
            dt = m.group(0)
            iso = m.group(3) + (f"-{MONTHS[m.group(2)]:02d}" if m.group(2) else "") + \
                (f"-09-{int(m.group(1)):02d}" if m.group(1) else "")
        out.append({"udalost": " ".join(sent.split()[2:6]), "citace": sent, "datum_text": dt, "datum": iso,
                    "misto": None, "ucastnici": [], "vysledek": None})
    return json.dumps({"events": out}, ensure_ascii=False)


def test_filter_sort_extract_chain(chron_pool, tmp_path):
    run, recs = _run(chron_pool, tmp_path, FILTER, events_teacher)
    ev = {r["record_id"]: r for r in recs if r["task_id"] == "ext.events"}
    comp = [r for r in recs if r["task_id"] == "comp.filter_sort_extract"]
    acc = [r for r in comp if r["validation"]["status"] == "accepted"]
    assert acc and {r["validation"]["status"] for r in comp} <= {"accepted", "skipped"}, [r["validation"] for r in comp]
    gen = run.generators["comp.filter_sort_extract"]
    pres = Presenter(CAT)
    sorts = set()
    for r in acc:
        assert check_record(r, chron_pool, CAT, gen, run.expected_provenance()) == [], r["record_id"]
        t, p, st = r["target"], r["parameters"], r["strata"]
        lo, hi = st["years"]
        dates = [x["datum"] for x in t["records"]]
        for x in t["records"]:
            y = int(x["datum"][:4])
            assert (lo is None or y >= lo) and (hi is None or y <= hi)
            assert "škol" in x["citace"] and any(x["citace"] in d for d in r["input"]["documents"].values())
        assert dates == sorted(dates, reverse=p["sort"] == "reverse_chronological")
        assert not (p["sort"] == "reverse_chronological" and "dokument" in t["fields"])
        if "dokument" in t["fields"]:
            assert all(x["citace"] in r["input"]["documents"][x["dokument"]] for x in t["records"])
        for did, rid in st["document_records"].items():
            assert ev[rid]["input"]["text"] == r["input"]["documents"][did]
        sorts.add(p["sort"])
        assert pres.supported(r)
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None and r["input"]["topic"] in ex["messages"][0]["content"]
            if "dokument" in t["fields"] and t["records"] and ex["meta"].get("rendering") == "json":
                shown = {x["dokument"] for x in json.loads(ex["messages"][1]["content"])}
                assert not shown & set(r["input"]["documents"])          # displayed ids, not canonical
    # both orders are drawn; which drawn combinations are accepted depends on the record ids (the
    # request hashes), so the accepted ones need not cover both
    assert sorts <= {r["parameters"]["sort"] for r in comp} == {"chronological", "reverse_chronological"}


def test_filter_sort_ties_and_overlaps():
    from czech_gen.teacher_ext.select_extract import FilterSortTeacher, date_interval, in_years
    assert date_interval("1938") == ((1938, 1, 1), (1938, 12, 31))
    assert date_interval("1940-02") == ((1940, 2, 1), (1940, 2, 29))
    assert in_years("1938-03", 1936, None) and not in_years("1935-12-31", 1936, None)
    ev = {"r1": {"validation": {"status": "accepted"}, "input": {"text": "A"}, "target": {"records": [
        {"udalost": "a", "datum": "1938", "citace": "x"}, {"udalost": "b", "datum": "1938", "citace": "y"},
        {"udalost": "c", "datum": "1938-03", "citace": "z"}]}},
        "r2": {"validation": {"status": "accepted"}, "input": {"text": "B"}, "target": {"records": [
            {"udalost": "d", "datum": "1938", "citace": "w"}]}}}
    g = FilterSortTeacher(None)
    g.records = ev
    inst = {"input": {"documents": {"D1": "A", "D2": "B"}, "topic": "t"}, "strata": {
        "years": [None, None], "document_records": {"D1": "r1", "D2": "r2"}},
        "parameters": {"sort": "chronological", "fields": ["datum", "popis", "citace"]}}
    t = g.compose(inst, [True, True, False, False])                    # equal dates, one document: text order
    assert [x["popis"] for x in t["records"]] == ["a", "b"]
    inst["parameters"]["sort"] = "reverse_chronological"
    assert [x["popis"] for x in g.compose(inst, [True, True, False, False])["records"]] == ["a", "b"]
    with pytest.raises(Skip):
        g.compose(inst, [True, False, True, False])                    # 1938 and 1938-03: no order
    with pytest.raises(Skip):
        g.compose(inst, [True, False, False, True])                    # same date in two documents
    assert g.compose(inst, [False] * 4)["records"] == []


def test_filter_sort_spec_refusals(chron_pool):
    with pytest.raises(SpecError, match="undated"):
        Run(config({**FILTER, "comp.filter_sort_extract": {**FILTER["comp.filter_sort_extract"],
                                                           "parameters": {"undated": "include_null"}}}), chron_pool, CAT)
    with pytest.raises(SpecError, match="n_documents"):
        Run(config({**FILTER, "comp.filter_sort_extract": {**FILTER["comp.filter_sort_extract"],
                                                           "n_documents": [1, 3]}}), chron_pool, CAT)


def test_filter_sort_output_budget_counts_events_not_characters():
    from czech_gen.teacher_ext.select_extract import FilterSortTeacher
    long = "Roku 1932 " + "velmi dlouhá věta o škole " * 200 + "."
    g = FilterSortTeacher(None)
    g.records = {"r1": {"validation": {"status": "accepted"}, "input": {"text": "A"}, "target": {"records": [
        {"udalost": "a", "datum": "1932", "citace": long}, {"udalost": "b", "datum": "1933", "citace": long}]}}}
    inst = {"input": {"documents": {"D1": "A"}, "topic": "školství"},
            "strata": {"years": [None, None], "document_records": {"D1": "r1"}},
            "parameters": {"sort": "chronological", "fields": ["datum", "citace"]}}
    req = g.request(inst)
    assert len(req["messages"][-1]["content"]) > 10000
    assert req["max_output_tokens"] == g.max_output_tokens        # two events: the floor
    g.records["r1"]["target"]["records"] *= 40                     # 80 events
    assert g.request(inst)["max_output_tokens"] == 100 + g.TOKENS_PER_EVENT * 80
