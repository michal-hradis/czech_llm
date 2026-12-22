"""Document and OCR-layout generators (#28): page furniture, duplicates, line discontinuities."""

from __future__ import annotations

import pytest

import gen_corpus
from czech_gen.det import documents
from czech_gen.exclusions import Exclusions
from czech_gen.pool import SourcePool
from czech_gen.layout import column, furnish, line_defects
from czech_gen.present import Presenter, load_spec
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.validate import check_record
from test_gen_det import CAT, _with_sha, accepted, config, run_tasks, task

TEXT = ("Obecní zastupitelstvo se usneslo, že nová škola bude postavena na návsi vedle kostela a že "
        "náklad uhradí obec z obecní pokladny a z příspěvku okresního výboru.\n\n"
        "Stavbu provede zednický mistr Josef Říha z Chrudimě podle schválených plánů. Starosta oznámil, "
        "že stavba začne na jaře a bude dokončena do konce roku, pokud to počasí dovolí.")

TASKS3 = {**task("corr.artifact_cleanup", 6, length_words=[150, 400]),
          **task("seg.discontinuity", 6, length_words=[60, 400]),
          **task("corr.duplicate_remove", 6, length_words=[60, 400])}


@pytest.fixture
def doc_pool():
    """The synthetic train documents plus longer clean documents (historical transcriptions and
    contemporary Wikipedia text) with a title and an author for running heads."""
    docs = [d for d in gen_corpus.documents() if d["split"] == "train" and d["source"] != "wmt"
            and d["component"] != "comp:benchmark-linked"]
    for i in range(12):
        hist = i % 2 == 0
        d = gen_corpus._doc(200 + i, "train", source="wikisource" if hist else "wikipedia",
                            period="1850-1899" if hist else "2010+", year=1870 if hist else 2023,
                            genre="nonfiction" if hist else "encyclopedic",
                            text_origin="transcription" if hist else "born_digital",
                            title=f"Kronika obce Lhota/Kapitola {i}" if hist else "Lhota (okres Kolín)",
                            meta={"author": "Josef Novák"} if hist else {})
        d["text"] = gen_corpus._text(i, n_pars=4, per_par=6)
        docs.append(_with_sha(d))
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


def test_furniture_is_removed_exactly():
    lines = column(TEXT, 40)
    breaks = [[2, [["catchword", "škola"], ["page_number", "— 24 —"], ["running_head", "DĚJINY OBCE"]]]]
    out, spans = furnish(TEXT, 40, breaks, [[0, 1, "*)"]])
    assert "— 24 —\nDĚJINY OBCE\n" in out and "zastupitelstvo*)" in out.replace("Obecní ", "")[:40] or "*)" in out
    clean = out
    for s, e, _ in sorted(spans, reverse=True):
        clean = clean[:s] + clean[e:]
    assert clean == "\n".join(lines)
    assert [t for *_, t in spans] == ["footnote_marker", "catchword", "page_number", "running_head"]
    with pytest.raises(ValueError):
        furnish(TEXT, 40, [[len(lines) - 1, [["page_number", "3"]]]], [])     # never after the last line


def test_line_defects_mark_the_defective_lines():
    lines = column(TEXT, 40)
    out, spans = line_defects(TEXT, 40, [["duplicate", 1, 1]])
    assert out.split("\n")[1] == out.split("\n")[2] == lines[1]
    (s, e, k), = spans
    assert k == "duplicate" and out[s:e] == lines[1] and s == len(lines[0]) + len(lines[1]) + 2   # the copy
    out, spans = line_defects(TEXT, 40, [["gap", 1, 1]])
    assert lines[1] not in out.split("\n") and [out[s:e] for s, e, _ in spans] == [lines[2]]
    out, spans = line_defects(TEXT, 40, [["swap", 1, 2]])
    assert out.split("\n")[1:3] == [lines[2], lines[1]] and len(spans) == 2
    with pytest.raises(ValueError):
        line_defects(TEXT, 40, [["gap", 1, 1], ["swap", 1, 2]])


def test_document_tasks_give_valid_records(doc_pool, tmp_path):
    run, sample, gen, recs = run_tasks(doc_pool, tmp_path, TASKS3)
    for tid in TASKS3:
        acc = accepted(recs, tid)
        assert acc, (tid, sample[tid], gen.get(tid))
        assert gen[tid].get("rejected", 0) == 0
        for r in acc:
            assert check_record(r, doc_pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
            assert ok, (tid, applicable_renderings(r, CAT))
            for k in ok:
                assert render_target(r, k, CAT).strip()


def test_document_records_are_presented(doc_pool, tmp_path):
    *_, recs = run_tasks(doc_pool, tmp_path, TASKS3)
    pres = Presenter(CAT, load_spec(), {"default_share": 0.4})
    seen = set()
    for r in recs.values():
        if r["validation"]["status"] != "accepted":
            continue
        for epoch in range(4):
            ex = pres.example(r, seed=0, epoch=epoch)
            assert ex is not None, (r["task_id"], r["parameters"])
            seen.add((r["task_id"], ex["meta"]["rendering"]))
    assert {t for t, _ in seen} == set(TASKS3)


def test_targets_are_known_and_reproducible(doc_pool, tmp_path):
    *_, a = run_tasks(doc_pool, tmp_path, TASKS3, name="a")
    *_, b = run_tasks(doc_pool, tmp_path, TASKS3, name="b")
    assert {k: r["target"] for k, r in a.items()} == {k: r["target"] for k, r in b.items()}
    for r in a.values():
        tid, t, src = r["task_id"], r["target"], r["input"]["text"]
        if tid == "corr.artifact_cleanup":
            assert all(e["replacement"] == "" for e in t["edits"])
            lines = [e["original"].strip() for e in t["edits"] if e["type"] != "footnote_marker"]
            assert all(x not in t["text"].split("\n") or x.isalpha() for x in lines)  # catchwords repeat a word
        elif tid == "corr.duplicate_remove":
            assert len(t["text"]) < len(src) or r["parameters"]["n_duplicates"] == 0
        elif tid == "seg.discontinuity":
            assert all(src[s_["start"]:s_["end"]] in src.split("\n") for s_ in t["spans"])
            assert (not t["spans"]) == (r["parameters"]["n_defects"] == 0)


def test_restricted_types_and_labels(doc_pool, tmp_path):
    tasks = {**task("corr.artifact_cleanup", 6, length_words=[150, 400], unchanged_share=0,
                    parameters={"artifact_types": "page_number"}),
             **task("seg.discontinuity", 6, length_words=[60, 400], parameters={"defect_types": "gap", "n_defects": 1})}
    *_, recs = run_tasks(doc_pool, tmp_path, tasks)
    arts = accepted(recs, "corr.artifact_cleanup")
    assert arts and all({e["type"] for e in r["target"]["edits"]} == {"page_number"} for r in arts)
    gaps = accepted(recs, "seg.discontinuity")
    assert gaps and all(r["target"]["label_set"] == ["výpadek"] and len(r["target"]["spans"]) == 1 for r in gaps)


@pytest.mark.parametrize("tid,spec", [
    ("seg.discontinuity", {"parameters": {"unit": "line"}, "length_words": [60, 400]}),
])
def test_supported_settings_are_accepted(doc_pool, tid, spec):
    Run(config(task(tid, 1, **spec)), doc_pool, CAT)


def test_unsupported_settings_are_refused(doc_pool):
    bad = task("corr.artifact_cleanup", 1, length_words=[100, 400])           # below the catalogue's 150
    with pytest.raises(SpecError):
        Run(config(bad), doc_pool, CAT)


def test_running_heads_come_only_from_titles_and_authors():
    ws = {"source": "wikisource", "title": "Babička/Kapitola 3", "meta": {"author": "Božena Němcová"}}
    assert documents.running_heads(ws) == ["Božena Němcová", "Babička"]
    assert documents.running_heads({"source": "wikisource", "title": "1886", "meta": {}}) == []
    assert documents.running_heads({"source": "butlcc", "title": "Novinky", "collection": "bubing-crawl"}) == []


def test_removed_list_rendering():
    from czech_tasks.render import NotDetermined, render
    src = "a\n— 24 —\nb"
    t = {"text": "a\nb", "edits": [{"start": 2, "end": 9, "original": "— 24 —\n", "replacement": ""}]}
    assert render("text_edit", "removed_list", t, src) == "— 24 —"
    assert render("text_edit", "removed_list", {"text": src, "edits": []}, src) == "Žádné"
    with pytest.raises(NotDetermined):
        render("text_edit", "removed_list", {"text": "x", "edits": [{"start": 0, "end": 1, "original": "a",
                                                                       "replacement": "x"}]}, src)


def test_gap_reserves_the_line_it_marks():
    """A gap consumes and marks the line after it: an operation starting there is an overlap."""
    with pytest.raises(ValueError, match="overlap"):
        line_defects(TEXT, 40, [["gap", 1, 1], ["duplicate", 2, 1]])
    with pytest.raises(ValueError, match="following line"):
        n = len(column(TEXT, 40))
        line_defects(TEXT, 40, [["gap", n - 1, 1]])
    out, spans = line_defects(TEXT, 40, [["gap", 1, 1], ["duplicate", 3, 1]])
    assert [k for *_, k in spans] == ["gap", "duplicate"]


def test_gaps_and_swaps_break_a_hyphenated_word():
    lines = ["Obecní zastupitelstvo se usneslo, že no-", "vá škola bude postavena na návsi vedle",
             "kostela a že náklad uhradí obec z obec-", "ní pokladny a z příspěvku okresního",
             "výboru. Stavbu provede zednický mistr", "Josef Říha z Chrudimě podle plánů."]
    assert documents._hyphen_cue(lines, "gap", 1, 1)          # 'no-' would meet 'kostela'
    assert documents._hyphen_cue(lines, "gap", 2, 1)          # the left-out line ends with 'obec-'
    assert not documents._hyphen_cue(lines, "gap", 4, 1)      # 'okresního' + 'Josef': no visible cue
    assert documents._hyphen_cue(lines, "swap", 3, 2)         # 'obec-' would meet 'výboru.'
    assert not documents._hyphen_cue(lines, "swap", 4, 2)     # no hyphenated line end around it
    import random
    for seed in range(20):
        ops = documents._defect_ops(random.Random(seed), lines, ["gap"], cue=True)
        assert ops is None or documents._hyphen_cue(lines, "gap", ops[0][1], ops[0][2])


def test_a_repeated_block_of_lines_is_one_edit(doc_pool, tmp_path):
    tasks = task("corr.duplicate_remove", 8, length_words=[60, 400], unchanged_share=0,
                 parameters={"unit": "line", "n_duplicates": 1})
    *_, recs = run_tasks(doc_pool, tmp_path, tasks)
    acc = accepted(recs, "corr.duplicate_remove")
    assert acc
    for r in acc:
        ops = next(d for d in r["derived"] if d["field"] == "text")["params"]["ops"]
        assert len(r["target"]["edits"]) == len(ops) == 1
        (e,) = r["target"]["edits"]
        assert e["original"].count("\n") == ops[0][2]          # each copied line with its break


def test_line_instructions_only_for_whole_line_artifacts():
    """Seeds that ask for 'řádky' are tied to artifact types that are whole lines."""
    import yaml
    cat = yaml.safe_load(open("tasks/families/correction.yaml"))
    seeds = next(t for t in cat["tasks"] if t["id"] == "corr.artifact_cleanup")["instructions"]
    when = yaml.safe_load(open("tasks/presentation/seeds.yaml"))["seeds"]["corr.artifact_cleanup"]
    for i, s in enumerate(seeds):
        if "řádk" in s["text"]:
            types = set(when[i]["when"].get("artifact_types", ["all"]))
            assert types <= {"running_head", "page_number", "catchword"}, (i, s["text"])
