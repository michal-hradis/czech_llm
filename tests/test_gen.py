"""czech_gen (#21): exclusions, pool, deterministic sampling, schema and ids, validation, store
(round trip, resume, fingerprint, duplicates), both generator paths and rendering of records."""

import json
import os
import sys
from pathlib import Path

import pytest

from czech_gen import fixtures
from czech_gen.exclusions import ExclusionError, Exclusions
from czech_gen.pool import ExcludedDocument, SourcePool
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.run import Run
from czech_gen.sample import SampleCtx, SpecError, resolve_spec, sample_task
from czech_gen.interfaces import GenericSampler
from czech_gen.schema import make_instance, primary_source, source_ref
from czech_gen.store import RunStore, StoreError, read_records
from czech_gen.validate import check_instance, check_record
from czech_infer.store import request_sha256
from czech_tasks import catalogue as catmod

import gen_corpus

CAT = catmod.load()
FIXTURES = Path(__file__).parent / "fixtures" / "gen"


def config(**over) -> dict:
    cfg = {"name": "test", "mode": "production", "dataset_version": "vtest", "splits": ["train"], "seed": 0, "tasks": {
        "corr.diacritics_restore": {"n": 6, "sampler": "diacritics_passage", "generator": "diacritics_restore",
                                    "length_words": [20, 60], "parameters": {"removal": {"choice": {"full": 2, "partial": 1}}},
                                    "mixture": {"by": "period_group", "weights": {"historical": 1, "contemporary": 1}}},
        "seg.reorder": {"n": 4, "sampler": "sentence_items", "generator": "document_order", "n_items": [3, 5]},
        "sum.abstractive": {"n": 3, "sampler": "generic_text", "generator": "summary_teacher",
                            "length_words": [80, 200], "parameters": {"length": "one_sentence"}},
    }}
    cfg.update(over)
    return cfg


@pytest.fixture
def data(tmp_path):
    excl_path = gen_corpus.write_dataset(tmp_path / "data")
    return tmp_path / "data", excl_path


@pytest.fixture
def pool(data):
    root, excl = data
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=root / "dataset")


def make_run(pool, **over) -> Run:
    return Run(config(**over), pool, CAT)


# ----------------------------------------------------------------------------- exclusions, pool

def test_exclusions_reasons_and_fail_closed(data, tmp_path):
    _, path = data
    ex = Exclusions.load(path)
    docs = {d["id"]: d for d in gen_corpus.documents()}
    assert ex.reason(docs["wikisource:synthetic-050"]) == "split:test"
    assert ex.reason(docs["wmt:synthetic-060"]) == "source:wmt"
    assert ex.reason(docs["wikisource:synthetic-070"]) == "component"
    assert ex.reason(docs["wikisource:synthetic-000"]) is None
    assert ex.reason({**docs["wikisource:synthetic-000"], "component": None}) == "no_split_or_component"
    with pytest.raises(ExclusionError, match="not found"):
        Exclusions.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**gen_corpus.exclusions_dict(), "splits": []}))
    with pytest.raises(ExclusionError, match="test split"):
        Exclusions.load(bad)


def test_pool_keeps_only_permitted_documents(pool, data):
    assert len(pool) == 30                                   # train only, minus wmt and the listed component
    assert pool.excluded == {"source:wmt": 1, "component": 1}  # test and validation files are not even read
    for did in ("wikisource:synthetic-050", "wmt:synthetic-060", "wikisource:synthetic-070", "wikisource:synthetic-040"):
        with pytest.raises(ExcludedDocument):
            pool.get(did)
    root, excl = data
    with pytest.raises(ExclusionError, match="may not be used"):
        SourcePool.from_dataset("vtest", Exclusions.load(excl), splits=["test"], dataset_dir=root / "dataset")
    with_val = SourcePool.from_dataset("vtest", Exclusions.load(excl), splits=["train", "validation"],
                                       dataset_dir=root / "dataset")
    assert "wikisource:synthetic-040" in with_val


def test_redistribution_restricts_the_pool_and_is_in_the_fingerprint(pool):
    """`redistribution: [allowed]` (#142): only documents of those classes stay in the pool, so no
    other document can be an input or an auxiliary text; it is part of the run fingerprint."""
    docs = pool.docs()
    restricted = {**docs[0], "license": {"id": "x", "redistribution": "restricted"}}
    p = SourcePool([restricted, *docs[1:]], pool.exclusions)
    base = Run(config(), SourcePool([restricted, *docs[1:]], pool.exclusions), CAT).fingerprint_parts()
    run = Run(config(redistribution=["allowed"]), p, CAT)
    assert restricted["id"] not in p and docs[1]["id"] in p
    assert p.excluded["redistribution:restricted"] == 1 and run.redistribution_removed == {"restricted": 1}
    assert run.fingerprint_parts()["redistribution"] == ["allowed"] and "redistribution" not in base
    assert p.provenance()["redistribution"] == ["allowed"]
    with pytest.raises(ValueError, match="redistribution must list"):
        SourcePool(docs, pool.exclusions).restrict_redistribution(["public"])


def test_pool_refuses_another_dataset_build(data):
    root, excl = data
    (root / "dataset" / "vtest" / "build.json").write_text('{"rebuilt": true}')
    with pytest.raises(ExclusionError, match="differs"):
        SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=root / "dataset")
    # a smoke fixture is not tied to a build, and is marked as such
    fx = Exclusions.fixture("vtest", splits=["test"], sources=["wmt"])
    assert SourcePool.from_dataset("vtest", fx, dataset_dir=root / "dataset").exclusions.fixture_only


def test_production_config_needs_the_manifest(pool):
    from czech_gen.run import load_exclusions
    with pytest.raises(ExclusionError, match="no exclusion manifest"):
        load_exclusions(config())
    with pytest.raises(ExclusionError, match="only allowed with mode: smoke"):
        load_exclusions(config(exclusions_fixture={"splits": ["test"]}))
    assert load_exclusions(config(mode="smoke", exclusions_fixture={"splits": ["test"]})).fixture_only
    with pytest.raises(ValueError, match="must state mode"):
        load_exclusions({k: v for k, v in config().items() if k != "mode"})
    # a production run cannot use a fixture; a smoke run may use the definitive manifest
    fx_pool = SourcePool(pool.docs(), Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))
    with pytest.raises(ExclusionError, match="production run"):
        Run(config(), fx_pool, CAT)
    smoke = Run(config(mode="smoke"), pool, CAT)
    assert smoke.fingerprint_parts()["mode"] == "smoke" != Run(config(), pool, CAT).fingerprint_parts()["mode"]


# ----------------------------------------------------------------------------- sampling

def _sample(pool, tid="corr.diacritics_restore", seed=0, **over):
    cfg = config()
    spec = resolve_spec(CAT, tid, {**cfg["tasks"][tid], **over})
    return sample_task(SampleCtx(pool, CAT, seed), spec, fixtures.SAMPLERS[spec["sampler"]])


def test_sampling_is_deterministic_and_incremental(pool):
    a, stats = _sample(pool)
    b, _ = _sample(pool)
    assert [x["instance_id"] for x in a] == [x["instance_id"] for x in b] and len(a) == 6
    assert stats["sampled"] == {"historical": 3, "contemporary": 3} and not stats["short"]
    c, _ = _sample(pool, seed=1)
    assert [x["instance_id"] for x in c] != [x["instance_id"] for x in a]
    more, _ = _sample(pool, n=10)
    ids = [x["instance_id"] for x in more]
    assert all(x["instance_id"] in ids for x in a)        # a larger n only adds instances
    comps = [pool.get(s["doc_id"])["component"] for x in more for s in x["sources"]]
    assert len(comps) == len(set(comps))                  # max_per_component 1


def test_short_cells_are_reported(pool):
    _, stats = _sample(pool, n=60)
    assert stats["short"] and sum(stats["sampled"].values()) == 30


def test_spec_eligibility_against_the_catalogue():
    base = config()["tasks"]["corr.diacritics_restore"]
    with pytest.raises(SpecError, match="outside the catalogue"):
        resolve_spec(CAT, "corr.diacritics_restore", {**base, "select": {"text_origin": ["ocr"]}})
    with pytest.raises(SpecError, match="unknown parameter"):
        resolve_spec(CAT, "corr.diacritics_restore", {**base, "parameters": {"colour": "red"}})
    with pytest.raises(SpecError, match="not allowed"):
        resolve_spec(CAT, "corr.diacritics_restore", {**base, "parameters": {"removal": "most"}})
    with pytest.raises(SpecError, match="length_words"):
        resolve_spec(CAT, "corr.diacritics_restore", {**base, "length_words": [1, 400]})
    with pytest.raises(SpecError, match="not in the catalogue"):
        resolve_spec(CAT, "corr.nonexistent", base)
    with pytest.raises(SpecError, match="unknown document flags"):
        resolve_spec(CAT, "corr.diacritics_restore", {**base, "select": {"requires": ["magic"]}})


def test_inputs_are_verbatim_spans_or_recorded_transforms(pool):
    insts, _ = _sample(pool)
    for inst in insts:
        assert check_instance(inst, pool, CAT) == []
        s = inst["sources"][0]
        raw = pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        assert inst["derived"] and inst["input"]["text"] != raw   # stripped
    reorder, _ = _sample(pool, "seg.reorder")
    for inst in reorder:
        assert check_instance(inst, pool, CAT) == []
        for s in inst["sources"]:
            key = s["field"].split(".", 1)[1]
            assert inst["input"]["items"][key] == pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        starts = [s["start"] for s in inst["sources"]]
        assert starts != sorted(starts)                       # presented out of order
        assert all(k.startswith("k") and len(k) == 7 for k in inst["input"]["items"])   # opaque ids


def test_validation_catches_tampering_and_excluded_auxiliary_sources(pool):
    inst = _sample(pool)[0][0]
    edited = {**inst, "input": {"text": inst["input"]["text"] + " navíc"}}
    assert any("instance_id" in p for p in check_instance(edited, pool, CAT))
    # a re-hashed edit is still caught: the input no longer matches its source span
    redone = make_instance(**{k: edited[k] for k in ("task_id", "parameters", "input", "sources", "sampler", "seed",
                                                     "strata", "derived")})
    assert any("differs from its source span" in p for p in check_instance(redone, pool, CAT))
    # an auxiliary (distractor) span from a benchmark document is caught whatever its role
    test_doc = next(d for d in gen_corpus.documents() if d["split"] == "test")
    aux = make_instance(task_id=inst["task_id"], parameters=inst["parameters"], input=inst["input"],
                        sources=inst["sources"] + [source_ref(test_doc, (0, 20), "distractor", "distractor")],
                        sampler=inst["sampler"], seed=0, derived=inst["derived"])
    assert any("not in the pool" in p for p in check_instance(aux, pool, CAT))
    # an input text without a source
    loose = make_instance(task_id="sum.abstractive", parameters={"length": "one_sentence"}, input={"text": "Ahoj."},
                          sources=[], sampler={"name": "x", "version": "1"}, seed=0)
    assert any("no source span" in p for p in check_instance(loose, pool, CAT))


# ----------------------------------------------------------------------------- store

def test_store_round_trip_resume_and_fingerprint(pool, tmp_path):
    run = make_run(pool)
    out = tmp_path / "run"
    with run.open(out, "sample") as st:
        rep = run.sample(st)
        gen = run.generate(st)
    assert rep["corr.diacritics_restore"]["new"] == 6
    assert gen["corr.diacritics_restore"] == {"accepted": 6} and gen["seg.reorder"] == {"accepted": 4}
    before = (out / "records.jsonl").read_text()
    with run.open(out, "again") as st:                     # resume: nothing new
        assert run.sample(st)["corr.diacritics_restore"]["new"] == 0
        assert run.generate(st)["corr.diacritics_restore"] == {}
    assert (out / "records.jsonl").read_text() == before
    bigger = make_run(pool, tasks={**config()["tasks"],
                                   "seg.reorder": {**config()["tasks"]["seg.reorder"], "n": 6}})
    with bigger.open(out, "more") as st:                   # raising n extends the same run
        assert bigger.sample(st)["seg.reorder"]["new"] == 2
        assert bigger.generate(st)["seg.reorder"] == {"accepted": 2}
    other = make_run(pool, seed=1)
    with pytest.raises(StoreError, match="changed: \\['seed'\\]"):
        other.open(out, "x")
    recs = read_records(out)
    assert len(recs) == 12 and all(r["provenance"]["mode"] == "production" for r in recs.values())
    r = next(iter(recs.values()))
    assert r["provenance"]["exclusions"]["sha256"] and r["provenance"]["dataset_build_sha256"]


def test_store_refuses_duplicates_and_repairs_a_cut_line(pool, tmp_path):
    run = make_run(pool)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.generate(st)
        inst = st.instances()[0]
        assert st.add_instance(inst) is False
        with pytest.raises(StoreError, match="other content"):
            st.add_instance({**inst, "seed": 99})
        rec = next(iter(st.records().values()))
        with pytest.raises(StoreError, match="already stored"):
            st.add_record(rec)
        st.add_record(rec, replace=True)
        assert st.records()[rec["record_id"]]["attempt"] == 2
        with pytest.raises(StoreError, match="in use"):
            RunStore(out).open(run.fingerprint_parts())
    n = len(read_records(out))
    with open(out / "records.jsonl", "a") as f:
        f.write('{"record_id": "cut')                      # an interrupted write
    assert len(read_records(out)) == n
    with run.open(out, "resume") as st:
        assert len(st.records()) == n
    assert (out / "records.jsonl").read_text().endswith("\n")


# ----------------------------------------------------------------------------- generators, rendering

def test_deterministic_records_render_in_several_formats(pool, tmp_path):
    run = make_run(pool)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.generate(st)
        recs = list(st.records().values())
    dia = [r for r in recs if r["task_id"] == "corr.diacritics_restore"]
    for r in dia:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]]) == []
        outs = {rend: render_target(r, rend, CAT) for rend in ("corrected_text", "edit_list", "inline_corrections")}
        for rend, out in outs.items():
            assert check_rendered(r, out, rend, CAT) == [], rend
        assert outs["corrected_text"] == pool.get(r["sources"][0]["doc_id"])["text"][r["sources"][0]["start"]:r["sources"][0]["end"]]
    reo = [r for r in recs if r["task_id"] == "seg.reorder"]
    for r in reo:
        outs = {rend: render_target(r, rend, CAT) for rend in ("id_sequence", "json_ids", "reordered_text")}
        for rend, out in outs.items():
            assert check_rendered(r, out, rend, CAT) == [], rend
        doc = pool.get(r["sources"][0]["doc_id"])["text"]
        assert outs["reordered_text"] in doc                 # the original sentence run, in order
        assert applicable_renderings(r, CAT)["id_sequence"] is None


def test_record_validation_rejects_a_wrong_target(pool, tmp_path):
    run = make_run(pool)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.generate(st)
        rec = next(r for r in st.records().values() if r["task_id"] == "seg.reorder")
    bad = {**rec, "target": {"order": rec["target"]["order"][:-1]}}
    assert check_record(bad, pool, CAT, run.generators["seg.reorder"])
    wrong_method = {**rec, "generation": {**rec["generation"], "method": "teacher"}}
    assert any("not allowed" in p for p in check_record(wrong_method, pool, CAT))


def _answer(req: dict, output: str | None, status: str = "ok") -> dict:
    return {"id": req["id"], "status": status, "output": output, "model": "teacher-x", "provider": "mock",
            "config_fingerprint": "f0", "settings": {"temperature": 0}, "response_model": "teacher-x-2026",
            "request_sha256": request_sha256(req)}


def test_teacher_path(pool, tmp_path):
    run = make_run(pool)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_requests(st, out / "teacher" / "requests")
    path = Path(rep["sum.abstractive"]["file"])
    reqs = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(reqs) == 3 and all(r["id"].startswith("sum.abstractive/") for r in reqs)
    good = "Zastupitelstvo schválilo opravu silnice a zřízení knihovny."
    answers = {reqs[0]["id"]: _answer(reqs[0], good),
               reqs[1]["id"]: _answer(reqs[1], "První věta. Druhá věta. Třetí věta."),     # not one sentence
               reqs[2]["id"]: _answer(reqs[2], None, "truncated")}
    stale = dict(reqs[0], max_output_tokens=10)
    with run.open(out, "collect") as st:
        r = run.teacher_collect(st, {**answers, "x": _answer(stale, good)})
        # one accepted; the rejected and the truncated answer wait for a retry (#23)
        assert r["sum.abstractive"] == {"answer:ok": 1, "answer:rejected": 1, "answer:truncated": 1, "accepted": 1}
        recs = {x["instance_id"]: x for x in st.records().values()}
        acc = recs[reqs[0]["id"]]
        assert acc["target"] == {"text": good} and acc["generation"]["model"] == "teacher-x"
        assert acc["generation"]["request_sha256"] == request_sha256(reqs[0])
        assert set(recs) == {reqs[0]["id"]}
        again = run.teacher_requests(st, out / "teacher" / "requests2")
        assert again["sum.abstractive"]["requests"] == 2
        retry = {json.loads(x)["id"]: json.loads(x) for x in Path(again["sum.abstractive"]["file"]).read_text().splitlines()}
        fb = retry[reqs[1]["id"] + "~a2"]
        assert fb["messages"][-2] == {"role": "assistant", "content": "První věta. Druhá věta. Třetí věta."}
        assert "sentences" in fb["messages"][-1]["content"]
        assert retry[reqs[2]["id"] + "~a2"]["max_output_tokens"] == 2 * reqs[2]["max_output_tokens"]
        # a stale answer (another request under the same id) is ignored
        third = retry[reqs[2]["id"] + "~a2"]
        r = run.teacher_collect(st, {third["id"]: _answer(dict(third, temperature=1.0), good)})
        assert r["sum.abstractive"] == {"stale": 1, "no_answer_yet": 1}


# ----------------------------------------------------------------------------- fixtures for #22-#24

def test_committed_fixtures_are_reproducible(pool, tmp_path):
    """tests/fixtures/gen is what scripts/make_gen_fixtures.py writes: stable ids and content."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", Path(__file__).parent.parent / "scripts" / "make_gen_fixtures.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    mk.write(pool, tmp_path / "fx")
    for f in sorted(FIXTURES.glob("*.jsonl")):
        assert (tmp_path / "fx" / f.name).read_text() == f.read_text(), f.name


def test_cli_end_to_end(data, tmp_path, monkeypatch, capsys):
    import yaml
    from czech_gen import cli, pool as poolmod
    root, excl = data
    monkeypatch.setattr(poolmod, "DATASET_DIR", root / "dataset")
    cfg_path = tmp_path / "gen.yaml"
    cfg_path.write_text(yaml.safe_dump(config(exclusions=str(excl))))
    out = tmp_path / "run"
    for cmd in ("sample", "generate", "teacher-requests", "validate"):
        cli.main([cmd, "--config", str(cfg_path), "--out", str(out)])
    capsys.readouterr()
    cli.main(["status", str(out)])
    st = json.loads(capsys.readouterr().out)
    assert st == {"corr.diacritics_restore": {"instances": 6, "accepted": 6}, "seg.reorder": {"instances": 4, "accepted": 4},
                  "sum.abstractive": {"instances": 3, "unfinished": 3}}
    validate = ["validate", "--config", str(cfg_path), "--out", str(out), "--complete"]
    # the records are valid, but the open teacher jobs make the run incomplete (#106 review)
    with pytest.raises(SystemExit):
        cli.main(validate)
    assert json.loads(capsys.readouterr().out)["unfinished"] == {"sum.abstractive": 3}
    reqs = [json.loads(x) for x in (out / "teacher" / "requests" / "sum.abstractive.summary_teacher.batch-001.jsonl").read_text().splitlines()]
    ans = tmp_path / "answers.jsonl"
    good = "".join(json.dumps(_answer(q, "Obec schválila opravu silnice.")) + "\n" for q in reqs)
    ans.write_text(good.splitlines(keepends=True)[0])          # one answer arrives: still incomplete
    cli.main(["teacher-collect", "--config", str(cfg_path), "--out", str(out), str(ans)])
    with pytest.raises(SystemExit):
        cli.main(validate)
    ans.write_text(good)
    cli.main(["teacher-collect", "--config", str(cfg_path), "--out", str(out), str(ans)])
    capsys.readouterr()
    cli.main(["status", str(out)])
    assert json.loads(capsys.readouterr().out)["sum.abstractive"] == {"instances": 3, "accepted": 3}
    cli.main(validate)
    assert json.loads(capsys.readouterr().out)["unfinished"] == {}


def _chain(data, tmp_path, cfg: dict):
    """scripts/gen_chain.sh with the real czech-gen, except teacher-run, which ends normally without
    answering anything (as at max_rounds or when no new answers arrive)."""
    import subprocess
    import yaml
    root, excl = data
    cfg_path = tmp_path / "chain.yaml"
    cfg_path.write_text(yaml.safe_dump(dict(cfg, exclusions=str(excl))))
    stub = tmp_path / "czech-gen"
    stub.write_text(f'''#!/usr/bin/env bash
[[ $1 == teacher-run ]] && {{ echo "teacher-run: no new answers" >&2; exit 0; }}
exec {sys.executable} -c "import sys; from czech_gen.cli import main; main(sys.argv[1:])" "$@"
''')
    stub.chmod(0o755)
    env = dict(os.environ, CZECH_CORPUS_DATA=str(root), CZECH_GEN=str(stub))
    script = Path(__file__).parent.parent / "scripts" / "gen_chain.sh"
    return subprocess.run(["bash", str(script), str(cfg_path), str(tmp_path / "run"), "", "2"],
                          env=env, capture_output=True, text=True, timeout=600)


def test_chain_fails_on_unfinished_instances(data, tmp_path):
    """A normally terminated teacher loop with open jobs must not end in CHAIN DONE (#106 review)."""
    r = _chain(data, tmp_path, config())
    assert r.returncode != 0
    assert "CHAIN DONE" not in r.stderr
    assert "incomplete run" in r.stderr and "sum.abstractive" in r.stderr


def test_chain_succeeds_when_complete_even_if_cells_are_short(data, tmp_path):
    """Exhausting the pool (cells left short) is legitimate: every sampled instance has a record."""
    cfg = config()
    del cfg["tasks"]["sum.abstractive"]
    cfg["tasks"]["seg.reorder"]["n"] = 100000                # far more than the test pool holds
    r = _chain(data, tmp_path, cfg)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "cells left short" in r.stderr and "CHAIN DONE" in r.stderr


def test_line_passages_prefer_sentence_boundaries():
    from czech_gen import units
    text = ("zbytek věty z minulé strany a pak\nkonec věty. Nová věta začíná zde\na pokračuje "
            "dále až do konce.\nTřetí věta je celá na řádku.\nčtvrtá začíná malým písmenem a\nnekončí")
    for k in range(10):
        a, b = units.passage(text, k / 10, (5, 12))
        assert a == 0 or text[a - 2] in ".!?", text[a:b]
        assert text[b - 1] in ".!?", text[a:b]


# ----------------------------------------------------------------------------- review of #25

@pytest.mark.parametrize("change, match", [
    (lambda e, m: e.update(sources=[]), "benchmark-only sources"),
    (lambda e, m: e.update(documents=["wikisource:synthetic-050"]), "not excluded"),
    (lambda e, m: m["counts"].update(components=5), "manifest counts"),
    (lambda e, m: m.update(benchmark_version="bench-other"), "benchmark_version"),
    (lambda e, m: m.update(cases=[]), "no case documents"),
    (lambda e, m: e.update(sources="wmt"), "list of non-empty strings"),
    (lambda e, m: e.update(splits="test"), "list of non-empty strings"),
    (lambda e, m: e.update(documents=[1]), "list of non-empty strings"),
])
def test_exclusions_must_agree_with_the_benchmark_manifest(data, change, match):
    _, path = data
    e = json.loads(path.read_text())
    m = json.loads((path.parent / "manifest.json").read_text())
    change(e, m)
    path.write_text(json.dumps(e))
    (path.parent / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ExclusionError, match=match):
        Exclusions.load(path)


def test_exclusions_need_the_manifest(data):
    _, path = data
    (path.parent / "manifest.json").unlink()
    with pytest.raises(ExclusionError, match="manifest.json not found"):
        Exclusions.load(path)


def _shared_component_pool() -> SourcePool:
    """Documents of two sources (the mixture cells) whose components span both cells."""
    docs = []
    for i, d in enumerate(gen_corpus.documents()[:30]):
        docs.append({**d, "id": f"x:{i}", "source": "wikisource" if i % 2 else "wikipedia",
                     "component": f"comp:{i // 3}"})
    return SourcePool(docs, Exclusions.fixture("vtest", splits=["test"], sources=["wmt"]))


@pytest.mark.parametrize("seed", range(5))
def test_growing_n_keeps_instances_and_the_component_cap(seed):
    pool = _shared_component_pool()
    spec = resolve_spec(CAT, "corr.diacritics_restore", {**config()["tasks"]["corr.diacritics_restore"],
                        "mixture": {"by": "source", "weights": {"wikisource": 1, "wikipedia": 1}}})
    prev: set = set()
    for n in range(2, 22, 2):
        insts, _ = sample_task(SampleCtx(pool, CAT, seed), {**spec, "n": n}, fixtures.SAMPLERS["diacritics_passage"])
        ids = {i["instance_id"] for i in insts}
        assert prev <= ids, n
        comps = [i["sources"][0]["component"] for i in insts]
        assert len(comps) == len(set(comps)), n
        prev = ids


def test_extending_a_run_checks_the_cap_over_stored_instances(pool, tmp_path):
    run = make_run(pool)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        inst = next(i for i in st.instances() if i["task_id"] == "corr.diacritics_restore")
        other_span = [{**inst["sources"][0], "start": inst["sources"][0]["start"] + 1}]   # same component
        twin = make_instance(**{**{k: inst[k] for k in ("task_id", "parameters", "input", "sources", "sampler", "seed",
                                                        "strata", "derived")}, "sources": other_span})
        with pytest.raises(StoreError, match="max_per_component"):
            run._check_cap(st, "corr.diacritics_restore", run.specs["corr.diacritics_restore"], [twin])


def _rerank_with_generated_query(pool, ctx_doc=None, **gen_over):
    docs = pool.docs()[:3]
    spans = [(0, 60), (0, 60), (0, 60)]
    ids = [f"k{i}" for i in range(3)]
    cands = {k: d["text"][a:b] for k, d, (a, b) in zip(ids, docs, spans)}
    sources = [source_ref(d, sp, "candidate", f"candidates.{k}") for k, d, sp in zip(ids, docs, spans)]
    sources.append(source_ref(ctx_doc or docs[0], (0, 120), "context", "query@context"))
    gen = {"field": "query", "kind": "generated", "generator": "query_teacher", "generator_version": "1",
           "method": "teacher", "model": "teacher-x", "prompt_sha256": "p1", "request_sha256": "r1",
           "from": ["query@context"], **gen_over}
    return make_instance(task_id="ret.rerank", parameters={}, input={"query": "Kdy se sešlo zastupitelstvo?",
                         "candidates": cands}, sources=sources, sampler={"name": "fixture", "version": "1"},
                         seed=0, derived=[gen])


def test_generated_inputs_and_candidates(pool):
    inst = _rerank_with_generated_query(pool)
    assert check_instance(inst, pool, CAT) == []
    assert any("without model" in p for p in check_instance(_rerank_with_generated_query(pool, model=None), pool, CAT))
    assert any("not a source" in p for p in check_instance(_rerank_with_generated_query(pool, **{"from": ["nowhere"]}),
                                                           pool, CAT))
    test_doc = next(d for d in gen_corpus.documents() if d["split"] == "test")
    excluded_ctx = _rerank_with_generated_query(pool, ctx_doc=test_doc)
    assert any("not in the pool" in p for p in check_instance(excluded_ctx, pool, CAT))


def test_nested_input_texts_are_checked(pool):
    inst = _rerank_with_generated_query(pool)
    nested = make_instance(**{**{k: inst[k] for k in ("task_id", "parameters", "sources", "sampler", "seed", "derived")},
                              "input": {**inst["input"], "candidates": {k: {"text": v} for k, v in inst["input"]["candidates"].items()}}})
    problems = check_instance(nested, pool, CAT)
    assert any("candidates.k0.text: no source span" in p for p in problems)
    assert any("neither an input text" in p for p in problems)


def test_record_level_provenance_checks(pool, tmp_path):
    run = make_run(pool)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        run.generate(st)
        rec = next(r for r in st.records().values() if r["task_id"] == "seg.reorder")
    prov = run.expected_provenance()
    assert check_record(rec, pool, CAT, run.generators["seg.reorder"], prov) == []
    assert any("record_id" in p for p in check_record({**rec, "record_id": rec["record_id"][:-1] + "0"}, pool, CAT))
    meta = {**rec, "sources": [{**rec["sources"][0], "period": "2010+"}] + rec["sources"][1:]}
    assert any("period" in p for p in check_record(meta, pool, CAT))
    assert any("run_fingerprint" in p for p in check_record(rec, pool, CAT, provenance=make_run(pool, seed=3).expected_provenance()))


def test_teacher_request_batches_are_immutable(pool, tmp_path):
    run = make_run(pool)
    with run.open(tmp_path / "run", "s") as st:
        run.sample(st)
        a = Path(run.teacher_requests(st, tmp_path / "req")["sum.abstractive"]["file"])
        first = a.read_text()
        b = Path(run.teacher_requests(st, tmp_path / "req")["sum.abstractive"]["file"])
    assert a.name.endswith("batch-001.jsonl") and b.name.endswith("batch-002.jsonl") and a.read_text() == first


def test_fixture_exclusions_reject_a_bare_string():
    with pytest.raises(ExclusionError, match="list of non-empty strings"):
        Exclusions.fixture("vtest", sources="wmt")


class _RerankSampler(GenericSampler):
    """A retrieval-shaped sampler: a generated query from the sampled document (role context) and
    candidate passages, one from it and two from other documents; no main source."""
    name = "rerank_fixture"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        others = [d for d in ctx.pool.docs() if d["component"] != doc["component"]][:2]
        docs = [doc, *others]
        ids = [f"k{i}" for i in range(3)]
        sources = [source_ref(doc, (0, 120), "context", "query@context")]
        sources += [source_ref(d, (0, 60), "candidate", f"candidates.{k}") for k, d in zip(ids, docs)]
        gen = {"field": "query", "kind": "generated", "generator": "query_teacher", "generator_version": "1",
               "method": "teacher", "model": "teacher-x", "prompt_sha256": "p1", "request_sha256": "r1",
               "from": ["query@context"]}
        return make_instance(task_id=task["id"], parameters={}, sampler=self.info(), seed=ctx.seed,
                             input={"query": f"Otázka k {doc['id']}?",
                                    "candidates": {k: d["text"][:60] for k, d in zip(ids, docs)}},
                             sources=sources, derived=[gen], strata=stratum)


def test_retrieval_instances_go_through_run_sample(pool, tmp_path):
    cfg = config(tasks={"ret.rerank": {"n": 4, "sampler": "rerank_fixture"}})
    run = Run(cfg, pool, CAT, samplers={**fixtures.SAMPLERS, "rerank_fixture": _RerankSampler()})
    with run.open(tmp_path / "run", "s") as st:
        report = run.sample(st)["ret.rerank"]
        insts = list(st.instances())
        assert report["invalid"] == 0 and report["new"] == 4 == len(insts)
        assert len({primary_source(i)["component"] for i in insts}) == 4
        run.sample(st)                                     # extending: the cap check over stored ones
        no_primary = {**insts[0], "sources": [s for s in insts[0]["sources"] if s["role"] != "context"]}
        with pytest.raises(StoreError, match="primary"):
            run._check_cap(st, "ret.rerank", run.specs["ret.rerank"], [no_primary])
    assert any("no primary source" in p for p in check_instance(make_instance(
        **{**{k: no_primary[k] for k in ("task_id", "parameters", "input", "sources", "sampler", "seed",
                                         "strata", "derived")}}), pool, CAT))
