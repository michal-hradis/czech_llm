"""Write the czech_gen fixture records (tests/fixtures/gen) from the synthetic test corpus.

    uv run python scripts/make_gen_fixtures.py [OUT_DIR]

Files (JSON lines; invented text only):
    instances.jsonl          sampled instances of three tasks
    records.jsonl            canonical records: two deterministic tasks, one teacher task (mock answers)
    teacher_requests.jsonl   the runner requests of the teacher task (#5 format)
    renders.jsonl            {record_id, rendering, output | not_applicable} for every supported rendering

The fixtures are the starting point for #22 (deterministic targets), #23 (teacher targets) and
#24 (rendering, identifier variants, export). `tests/test_gen.py` checks that they are reproducible.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from czech_infer.store import request_sha256  # noqa: E402
from czech_tasks import catalogue as catmod  # noqa: E402
from czech_tasks.render import NotDetermined  # noqa: E402

from czech_bench.text import split_sentences  # noqa: E402
from czech_gen.exclusions import Exclusions  # noqa: E402
from czech_gen.pool import SourcePool  # noqa: E402
from czech_gen.render import render_target  # noqa: E402
from czech_gen.run import Run  # noqa: E402

CONFIG = {"name": "fixtures", "mode": "smoke", "dataset_version": "vtest", "splits": ["train"], "seed": 0, "tasks": {
    "corr.diacritics_restore": {"n": 4, "sampler": "diacritics_passage", "generator": "diacritics_restore",
                                "length_words": [20, 60],
                                "parameters": {"removal": {"choice": {"full": 1, "partial": 1}}},
                                "mixture": {"by": "period_group", "weights": {"historical": 1, "contemporary": 1}}},
    "seg.reorder": {"n": 4, "sampler": "sentence_items", "generator": "document_order", "n_items": [3, 5]},
    "sum.abstractive": {"n": 2, "sampler": "generic_text", "generator": "summary_teacher",
                        "length_words": [80, 200], "parameters": {"length": "one_sentence"}},
}}


def _normalize(rec: dict) -> dict:
    """Drop what depends on the machine or commit (paths, git commit)."""
    prov = dict(rec.get("provenance") or {})
    prov["git_commit"] = None
    if "exclusions" in prov:
        prov["exclusions"] = {**prov["exclusions"], "origin": Path(prov["exclusions"]["origin"]).name}
    return {**rec, "provenance": prov}


def _dump(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def write(pool: SourcePool, out: Path) -> None:
    cat = catmod.load()
    run = Run(CONFIG, pool, cat)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        with run.open(Path(tmp) / "run", "fixtures") as st:
            run.sample(st)
            run.generate(st)
            rep = run.teacher_requests(st, Path(tmp) / "req")
            reqs = [json.loads(x) for x in Path(rep["sum.abstractive"]["file"]).read_text().splitlines()]
            by_id = {i["instance_id"]: i for i in st.instances()}
            answers = {}
            for q in reqs:                       # mock teacher: the first sentence of the passage
                first = split_sentences(by_id[q["id"]]["input"]["text"].split("\n\n")[0])[0].strip()
                answers[q["id"]] = {"id": q["id"], "status": "ok", "output": first, "model": "mock-teacher",
                                    "provider": "mock", "config_fingerprint": "mock", "settings": {},
                                    "response_model": "mock-teacher", "request_sha256": request_sha256(q)}
            run.teacher_collect(st, answers)
            instances = st.instances()
            records = [_normalize(r) for r in st.records().values()]
    renders = []
    for r in records:
        if r["validation"]["status"] != "accepted":
            continue
        for rend in cat.task(r["task_id"])["representations"]["supported"]:
            try:
                renders.append({"record_id": r["record_id"], "rendering": rend, "output": render_target(r, rend, cat)})
            except NotDetermined as e:
                renders.append({"record_id": r["record_id"], "rendering": rend, "not_applicable": str(e)})
    _dump(out / "instances.jsonl", instances)
    _dump(out / "records.jsonl", records)
    _dump(out / "teacher_requests.jsonl", reqs)
    _dump(out / "renders.jsonl", renders)


def main() -> None:
    import gen_corpus
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "fixtures" / "gen"
    with tempfile.TemporaryDirectory() as tmp:
        excl = gen_corpus.write_dataset(Path(tmp))
        pool = SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=Path(tmp) / "dataset")
        write(pool, out)
    print(f"wrote fixtures to {out}")


if __name__ == "__main__":
    main()
