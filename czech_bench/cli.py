"""czech-bench: build the benchmark, export requests, score predictions, run the judge protocol.

    czech-bench build                       cases + manifest + exclusions from configs/benchmark.yaml
    czech-bench requests --out R.jsonl      chat requests for a model run (main cases, or --all)
    czech-bench baseline --kind oracle      reference / copy-input / empty predictions (scorer checks)
    czech-bench score P.jsonl --out S.json  format compliance, strict and lenient metrics, costs
    czech-bench report S.json [S2.json ...] Markdown tables; several result files = model comparison
    czech-bench judge-requests P.jsonl      judge requests for the valid outputs of judge tasks
    czech-bench judge-score P.jsonl J.jsonl judge metrics from judge answers
    czech-bench judge-validation            fixed outputs with injected errors (judge acceptance test)
    czech-bench judge-validation-report J.jsonl
    czech-bench ocr-stats                   OCR confusions in aligned semANT/Wikisource train pairs
    czech-bench teacher-report --run-dir R  teacher selection report (#6, docs/teachers.md)
    czech-bench teacher-inspect --run-dir R --out F.md   disagreements to read (#6)
    czech-bench teacher-manifest --run-dir R --out F.json   text-free record of the runs (#6)
    czech-bench judge-subset --out IDS      fixed subset of judge cases for a second judge (#6)
    czech-bench judge-agreement --run-dir R --a A --b B   agreement and bias of two judges (#6)

Requests are OpenAI-style chat records {id, messages, max_output_tokens, ...} for the runner of
#5; predictions are {id, output, usage?, latency_s?, error?}; judge answers are {id, output}.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from czech_corpus.utils import DATA_ROOT, DATASET_DIR, REPO_ROOT

from . import cases as C
from .text import split_sentences

MANIFEST_DIR = REPO_ROOT / "benchmark"
DATA_DIR = DATA_ROOT / "benchmark"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _catalogue_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((REPO_ROOT / "tasks").rglob("*.yaml")):
        h.update(p.relative_to(REPO_ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def read_jsonl(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path: Path, recs) -> int:
    """JSONL (gzip if .gz, with a fixed header timestamp so that equal content has an equal hash)."""
    import io
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "wb") as raw:
        z = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) if str(path).endswith(".gz") else None
        f = io.TextIOWrapper(z or raw, encoding="utf-8")
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        f.detach()
        if z:
            z.close()
    return n


def cases_path(version: str) -> Path:
    return DATA_DIR / version / "cases.jsonl.gz"


def load_cases(version: str | None = None, path: Path | None = None) -> list[dict]:
    if path is None:
        version = version or C.load_spec()["version"]
        path = cases_path(version)
    return read_jsonl(path)


def case_digest(c: dict) -> str:
    return hashlib.sha1(json.dumps(c, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- build

def cmd_build(args) -> None:
    spec = C.load_spec(Path(args.spec))
    version, dv = spec["version"], spec["dataset_version"]
    out_cases = cases_path(version)
    if out_cases.exists() and not args.force:
        sys.exit(f"{out_cases} exists; benchmark versions are frozen (use --force only before freezing)")
    docs = C.load_documents(dv)
    vocab_cache = DATA_DIR / "cache" / f"vocab_{dv}_min{{}}.txt.gz"
    cases = C.build_cases(spec, docs, vocab_fn=lambda m: C.dataset_vocab(dv, m, Path(str(vocab_cache).format(m))))
    write_jsonl(out_cases, cases)
    build_json = DATASET_DIR / dv / "build.json"
    docs_by_id = {d["id"]: d for d in docs}
    doc_ids = sorted({d["id"] for c in cases for d in c["documents"]})
    comps = sorted({d["component"] for c in cases for d in c["documents"] if d.get("component")})
    manifest = {
        "benchmark_version": version,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_version": dv,
        "dataset_build_sha256": _sha256(build_json) if build_json.exists() else None,
        "spec": str(Path(args.spec).resolve().relative_to(REPO_ROOT)) if Path(args.spec).resolve().is_relative_to(REPO_ROOT) else args.spec,
        "spec_sha256": _sha256(Path(args.spec)),
        "included_spec_sha256": spec.get("included_spec_sha256"),
        "silver_frozen_sha256": _silver_sha(spec),
        "catalogue_sha256": _catalogue_digest(),
        "git_commit": _git_commit(),
        "cases_file": str(out_cases.relative_to(DATA_ROOT)) if out_cases.is_relative_to(DATA_ROOT) else str(out_cases),
        "cases_sha256": _sha256(out_cases),
        "counts": {
            "cases": len(cases),
            "main": sum(c["variant"] == "main" for c in cases),
            "format_variants": sum(c["variant"] == "format" for c in cases),
            "by_task": dict(Counter(c["task_id"] for c in cases if c["variant"] == "main")),
            "by_approach": dict(Counter(c["scoring"]["approach"] for c in cases if c["variant"] == "main")),
            "by_period_group": dict(Counter(c["strata"]["period_group"] for c in cases if c["variant"] == "main")),
            "ocr_slice": sum("ocr" in c["slices"] for c in cases if c["variant"] == "main"),
            "documents": len(doc_ids), "components": len(comps),
        },
        "cases": [{"id": c["case_id"], "task": c["task_id"], "rendering": c["representation"],
                   "variant": c["variant"], "slices": c["slices"], "period": c["strata"].get("period"),
                   "input_kind": c["strata"].get("input_kind"),
                   "documents": [d["id"] for d in c["documents"]], "sha1": case_digest(c)} for c in cases],
    }
    exclusions = {
        "benchmark_version": version, "dataset_version": dv,
        "rule": ("Training generation (#7-#9) must not use, as main input, candidate, distractor or "
                 "demonstration: any document of the `test` split, any document of the listed sources "
                 "(any split), or any document whose `component` is listed here."),
        "splits": ["test"],
        "sources": ["wmt"],
        "components": comps,
        "documents": doc_ids,
        "non_test_documents": sorted(i for i in doc_ids if docs_by_id[i].get("split") != "test"),
    }
    mdir = MANIFEST_DIR / version
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (mdir / "exclusions.json").write_text(json.dumps(exclusions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=1))
    print(f"wrote {out_cases} and {mdir}/manifest.json, exclusions.json")


def _silver_sha(spec: dict) -> str | None:
    if "silver" not in spec:
        return None
    from .silver import silver_dir
    p = silver_dir(spec["version"]) / "frozen.jsonl.gz"
    return _sha256(p) if p.exists() else None


# ----------------------------------------------------------------------------- requests / baselines

def _select(cases: list[dict], args) -> list[dict]:
    out = cases if getattr(args, "all", False) else [c for c in cases if c["variant"] == "main"]
    if getattr(args, "tasks", None):
        want = set(args.tasks.split(","))
        out = [c for c in out if c["task_id"] in want]
    return out


def cmd_requests(args) -> None:
    cases = _select(load_cases(args.version, Path(args.cases) if args.cases else None), args)
    n = write_jsonl(Path(args.out), ({"id": c["case_id"], "messages": c["messages"],
                                      "max_output_tokens": c["max_output_tokens"],
                                      "benchmark_version": c["benchmark_version"], "task_id": c["task_id"],
                                      "representation": c["representation"]} for c in cases))
    print(f"wrote {n} requests to {args.out}")


def baseline_output(case: dict, kind: str) -> str | None:
    if kind == "oracle":
        return C.reference_output(case) if case["scoring"]["approach"] != "judge" else case["input"]["text"]
    if kind == "empty":
        return ""
    # copy: the least-effort answer in the rendering
    t, r = case["target_type"], case["representation"]
    if t in ("text_edit", "text"):
        return case["input"]["text"] if r != "json_wrapper" else json.dumps({"text": case["input"]["text"]}, ensure_ascii=False)
    if t == "ordering":
        ids = list(case["input"]["items"])
        return {"id_sequence": ", ".join(ids), "json_ids": json.dumps(ids),
                "reordered_text": " ".join(case["input"]["items"].values()),
                "tagged_items": "\n".join(f"[{k}] {v}" for k, v in case["input"]["items"].items())}.get(r)
    if t == "token_annotation":
        src = case["input"]["text"]
        if r == "lemmatized_text":
            return src
        ws = src.split()
        if r == "word_slash":
            return " ".join(f"{w}/{w}" for w in ws)
        return json.dumps([{"slovo": w, "lemma": w} for w in ws], ensure_ascii=False)
    if t == "spans":                                # nothing found / every sentence of the text
        if len(case["target"]["label_set"]) > 1:
            return "Žádné" if r == "span_list" else "[]" if r.startswith("json") else case["input"]["text"]
        return "\n".join(s.strip() for s in split_sentences(case["input"]["text"]))
    if t == "labels" and case["target"].get("per_item") is not None:     # every candidate relevant
        return "\n".join(f"{k}: relevantní" for k in case["input"]["items"])
    if t == "ranking":                              # the presented order
        ids = list(case["input"]["items"])
        return ", ".join(ids) if r == "id_list" else json.dumps(ids)
    if t == "grounded_answer":                      # always "not in the text"
        return "V textu není uvedeno." if r != "json" else '{"odpoved": null, "dukaz": []}'
    if t == "verdict":                              # always "not enough information"
        return "nedostatek informací" if r != "json" else '{"vyrok": "nedostatek informací", "dukazy": []}'
    if t == "labels":
        lab = case["target"]["label_set"][-1]       # always the most recent period
        return lab if r == "label_only" else json.dumps({"kategorie": lab}, ensure_ascii=False)
    return None


def cmd_baseline(args) -> None:
    cases = _select(load_cases(args.version, Path(args.cases) if args.cases else None), args)
    n = write_jsonl(Path(args.out), ({"id": c["case_id"], "output": baseline_output(c, args.kind),
                                      "model": f"baseline:{args.kind}"} for c in cases))
    print(f"wrote {n} {args.kind} predictions to {args.out}")


# ----------------------------------------------------------------------------- scoring

def cmd_score(args) -> None:
    from .score import evaluate_case, summarize
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    preds = {r["id"]: r for r in read_jsonl(Path(args.predictions))}
    if not args.all:
        cases = [c for c in cases if c["variant"] == "main" or c["case_id"] in preds]
    if args.tasks:
        cases = [c for c in cases if c["task_id"] in set(args.tasks.split(","))]
    unknown = set(preds) - {c["case_id"] for c in cases}
    results = [evaluate_case(c, preds.get(c["case_id"])) for c in cases]
    summary = summarize(cases, results, preds)
    model = args.model or next((p.get("model") for p in preds.values() if p.get("model")), Path(args.predictions).stem)
    out = {"model": model, "benchmark_version": cases[0]["benchmark_version"] if cases else None,
           "predictions": str(args.predictions), "unknown_prediction_ids": len(unknown),
           "predictions_sha256": file_sha256(Path(args.predictions)),
           "case_sets": case_sets(cases), "summary": summary}
    if args.per_case:
        write_jsonl(Path(args.per_case), results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=list) + "\n", encoding="utf-8")
    from .report import report
    print(report([out]))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_sets(cases: list[dict]) -> dict[str, str]:
    """Per task, a hash of the scored case ids and their content (main cases and variants
    separately): two results are compared on a task only if these agree."""
    out: dict[str, list[str]] = {}
    for c in cases:
        key = c["task_id"] + ("" if c["variant"] == "main" else "@format")
        out.setdefault(key, []).append(hashlib.sha256(json.dumps(c, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    return {k: hashlib.sha256("".join(sorted(v)).encode()).hexdigest()[:16] for k, v in sorted(out.items())}


def cmd_report(args) -> None:
    from .report import report
    res = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results]
    text = report(res)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


# ----------------------------------------------------------------------------- judge

def cmd_judge_requests(args) -> None:
    from .judge import judge_requests
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    preds = {r["id"]: r for r in read_jsonl(Path(args.predictions))}
    tasks = set(args.tasks.split(",")) if args.tasks else {"sum.abstractive", "hist.modernize"}
    reqs = judge_requests(cases, preds, tasks, args.model)
    n = write_jsonl(Path(args.out), reqs)
    print(f"wrote {n} judge requests to {args.out}")


def cmd_judge_score(args) -> None:
    from .judge import judge_config, judge_summary
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    preds = {r["id"]: r for r in read_jsonl(Path(args.predictions))}
    judgements = {r["id"]: r for r in read_jsonl(Path(args.judgements))}
    tasks = set(args.tasks.split(",")) if args.tasks else {"sum.abstractive", "hist.modernize"}
    tasks_res, retry = judge_summary(cases, preds, judgements, tasks)
    result = {"judge_config": judge_config(list(judgements.values())), "tasks": tasks_res}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.retry_out:
        write_jsonl(Path(args.retry_out), retry)
        print(f"wrote {len(retry)} judge requests to re-run to {args.retry_out}", file=sys.stderr)
    elif retry:
        print(f"WARNING: {len(retry)} judgements are invalid or missing; re-run them (--retry-out) "
              "before comparing models", file=sys.stderr)
    if args.inspect:
        _write_inspection(Path(args.inspect), cases, preds, judgements, args.inspect_n)
    if args.results:                         # merge into the score output for `report`
        res = json.loads(Path(args.results).read_text(encoding="utf-8"))
        # the judge metrics must concern the same predictions and the same benchmark cases
        if res.get("predictions_sha256") != file_sha256(Path(args.predictions)):
            sys.exit(f"{args.results} was scored from other predictions than {args.predictions}")
        mine = case_sets(cases)
        theirs = res.get("case_sets") or {}
        for tid in tasks_res:
            if theirs.get(tid) != mine.get(tid):
                sys.exit(f"{args.results}: the cases of {tid} differ from the ones judged")
        res["judge"] = result
        Path(args.results).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


def _write_inspection(path: Path, cases: list[dict], preds: dict, judgements: dict, n: int) -> None:
    """A random sample of real judgements (source, output, annotation) for reading by a person."""
    import random
    from .judge import TASK_JUDGE
    by_id = {c["case_id"]: c for c in cases}
    ids = sorted(k for k in judgements if k.split("#")[0] in by_id and TASK_JUDGE.get(by_id[k.split("#")[0]]["task_id"]))
    rng = random.Random(0)
    lines = ["# Sample of judgements for inspection", ""]
    for rid in sorted(rng.sample(ids, min(n, len(ids)))):
        c = by_id[rid.split("#")[0]]
        out = (preds.get(c["case_id"]) or {}).get("output")
        lines += [f"## {rid}", "", "**Source**", "", "```", c["input"]["text"], "```", "", "**Output**", "",
                  "```", str(out), "```", "", "**Judgement**", "", "```json", str(judgements[rid].get("output")),
                  "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {min(n, len(ids))} judgements for inspection to {path}", file=sys.stderr)


def cmd_judge_validation(args) -> None:
    from .judge import validation_cases
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    v = validation_cases(cases)
    n = write_jsonl(Path(args.out), v)
    print(f"wrote {n} judge validation requests to {args.out}: {dict(Counter((x['judge'], x['perturbation']) for x in v))}")


def cmd_judge_validation_report(args) -> None:
    from .judge import validation_report
    cases = {c["case_id"]: c for c in load_cases(args.version, Path(args.cases) if args.cases else None)}
    vcases = read_jsonl(Path(args.requests))
    answers = {r["id"]: r for r in read_jsonl(Path(args.judgements))}
    rep = validation_report(vcases, answers, cases)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    for j, v in rep["judges"].items():
        print(f"{j}: {'ACCEPTED' if v['accepted'] else 'NOT ACCEPTED'} (invalid {v['invalid_rate']:.1%})", file=sys.stderr)


def cmd_check_budgets(args) -> None:
    """Token counts of the reference outputs (oracle answers) against max_output_tokens, with a
    Hugging Face tokenizer.json (needs the `tokenizers` package: uv run --with tokenizers ...)."""
    from tokenizers import Tokenizer
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    rows: dict[tuple, list] = {}
    for path in args.tokenizer:
        tok = Tokenizer.from_file(path)
        for c in cases:
            ref = C.reference_output(c)
            if ref is None:                    # judge tasks: no reference output
                continue
            n = len(tok.encode(ref, add_special_tokens=False).ids)
            name = next((q.name.removeprefix("models--") for q in Path(path).parents if q.name.startswith("models--")),
                        Path(path).parent.name)
            rows.setdefault((name, c["task_id"], c["representation"]), []).append(
                (n, c["max_output_tokens"]))
    bad = 0
    print("| tokenizer | task | rendering | n | max ref tokens | max ratio ref/budget | over budget |")
    print("|---|---|---|---:|---:|---:|---:|")
    for (t, tid, rep), v in sorted(rows.items()):
        over = sum(n > b for n, b in v)
        bad += over
        print(f"| {t} | {tid} | {rep} | {len(v)} | {max(n for n, _ in v)} | {max(n / b for n, b in v):.2f} | {over} |")
    if bad:
        sys.exit(f"{bad} reference outputs exceed their budget")


# ----------------------------------------------------------------------------- silver references

def _silver_ctx(args):
    from . import silver as S
    spec = C.load_spec(Path(args.spec))
    if "silver" not in spec:
        sys.exit(f"{args.spec} has no silver section")
    sdir = S.silver_dir(spec["version"])
    docs = C.load_documents(spec["dataset_version"])
    return S, spec, sdir, docs, S.Pool(docs)


def _answers(S, spec, sdir: Path, extra: list[str] | None):
    paths = sorted((sdir / "results").glob("*.jsonl*")) + [Path(p) for p in extra or []]
    return S.Answers(S.read_results(paths), spec), paths


def _next_round(sdir: Path, paths: list[Path]) -> int:
    from .silver import ROUND
    done = [int(m.group(1)) for p in paths if (m := ROUND.search(p.name))]
    return max(done, default=0) + 1


def _print_status(answers) -> None:
    print(f"{'request kind:role':<28} {'requests':>8} {'accepted':>8} {'compl.tok':>10} {'reas.tok':>9} {'cost $':>8}  problems")
    tot = Counter()
    for k, d in answers.summary().items():
        print(f"{k:<28} {d['requests']:>8} {d['accepted']:>8} {d['completion_tokens']:>10} {d['reasoning_tokens']:>9} "
              f"{d['cost']:>8.3f}  {d['problems'] or ''}")
        tot.update({"requests": d["requests"], "accepted": d["accepted"]})
        tot.update(d["problems"])
    for rid, probs in list(answers.problems.items())[:10]:
        print(f"  invalid {rid}: {'; '.join(probs)[:160]}")
    bad = {k: v for k, v in tot.items() if k in ("wrong_annotator", "model_substituted", "stale")}
    if bad:
        print(f"WARNING: {bad}: answers from another annotator or for other request contents are never used")


def _write_round(sdir: Path, n: int, reqs: list[dict]) -> None:
    for role in ("primary", "secondary"):
        path = sdir / "requests" / f"round{n}.{role}.jsonl.gz"
        rr = [r for r in reqs if r["role"] == role]
        if path.exists():
            path.unlink()
        if rr:
            write_jsonl(path, rr)
            print(f"round {n}: {len(rr)} requests for the {role} annotator ({rr[0]['annotator']['model']}): {path}")


def cmd_silver_select(args) -> None:
    S, spec, sdir, docs, pool = _silver_ctx(args)
    if (sdir / "items.jsonl.gz").exists() and not args.force:
        sys.exit(f"{sdir / 'items.jsonl.gz'} exists (use --force before any annotation was run)")
    items = S.select(spec, docs, pool)
    write_jsonl(sdir / "items.jsonl.gz", items)
    print(f"selected {len(items)} items: {dict(Counter(i['task_id'] for i in items))}, "
          f"{sum(bool(i.get('pilot')) for i in items)} of them pilot items; next: czech-bench silver-next [--pilot]")


def cmd_silver_next(args) -> None:
    """Evaluate every result against the current requests; write the requests of the next round
    (all current requests without an accepted answer)."""
    S, spec, sdir, docs, pool = _silver_ctx(args)
    items = read_jsonl(sdir / "items.jsonl.gz")
    answers, paths = _answers(S, spec, sdir, args.results)
    frozen, stats, log = S.freeze(items, answers, pool, spec)
    _print_status(answers)
    print("kept so far: " + json.dumps({t: d["kept"] for t, d in stats["tasks"].items()}))
    todo = answers.todo()
    if args.pilot:
        pilot = {i["item_id"] for i in items if i.get("pilot")}
        todo = [r for r in todo if r["item_id"] in pilot]
    n = _next_round(sdir, paths)
    _write_round(sdir, n, todo)
    if not todo:
        print("nothing to run" + ("" if args.pilot else "; next: czech-bench silver-freeze"))
    else:
        print(f"run them and export the results to {sdir / 'results'}/round{n}.<role>.jsonl (see docs/benchmark.md)")


def cmd_silver_freeze(args) -> None:
    S, spec, sdir, docs, pool = _silver_ctx(args)
    items = read_jsonl(sdir / "items.jsonl.gz")
    answers, paths = _answers(S, spec, sdir, args.results)
    refs = {d["id"]: C.doc_ref(d) for d in docs}
    frozen, stats, log = S.freeze(items, answers, pool, spec, refs)
    todo = answers.todo()
    _print_status(answers)
    if todo and not args.final:
        sys.exit(f"{len(todo)} requests have no accepted answer: run czech-bench silver-next and the next round, "
                 "or freeze with --final (their items are dropped)")
    stats["requests"] = answers.summary()
    stats["annotators"] = {"configured": spec["silver"]["annotators"], "answered": answers.annotators()}
    stats["result_files"] = [{"file": p.name, "sha256": _sha256(p)} for p in paths]
    write_jsonl(sdir / "frozen.jsonl.gz", frozen)
    (sdir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (sdir / "review.md").write_text(S.review_sample(frozen, spec, args.review_n), encoding="utf-8")
    mdir = MANIFEST_DIR / spec["version"]
    mdir.mkdir(parents=True, exist_ok=True)
    summary = {"stats": stats, "frozen_sha256": _sha256(sdir / "frozen.jsonl.gz"),
               "rejected_in_review": spec["silver"].get("rejected") or {},
               "items": [{"id": f["item_id"], "task": f["task_id"], "stratum": f["stratum"], "kind": f.get("kind"),
                          "documents": [d["id"] for d in f["documents"]], "sha1": case_digest(f)} for f in frozen]}
    (mdir / "silver.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({t: {k: d[k] for k in ("drafted", "kept", "dropped", "short_of_quota")} for t, d in stats["tasks"].items()},
                     ensure_ascii=False, indent=1))
    print(f"froze {len(frozen)} items to {sdir / 'frozen.jsonl.gz'}; review sample {sdir / 'review.md'}; "
          f"summary {mdir / 'silver.json'}")


def cmd_ocr_stats(args) -> None:
    """Most frequent character differences between semANT OCR and the Wikisource transcription of
    the same text, in the train split (the evidence for corrupt.OCR_CONFUSIONS)."""
    import re
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein
    docs = {}
    with gzip.open(DATASET_DIR / args.dataset / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source"] in ("semant", "wikisource", "butlcc"):
                docs[d["id"]] = d
    sub: Counter = Counter()
    nchar = nerr = npairs = 0
    for d in docs.values():
        if d["source"] != "semant":
            continue
        for o in d["dedup"]["overlaps"] + d["dedup"]["near_duplicates"]:
            if o not in docs or docs[o]["text_origin"] == "ocr":
                continue
            npairs += 1
            A = re.sub(r"\s+", " ", d["text"])
            B = re.sub(r"\s+", " ", docs[o]["text"])
            for i in range(0, max(0, len(A) - 200), 200):
                al = fuzz.partial_ratio_alignment(A[i:i + 200], B, score_cutoff=80)
                if not al:
                    continue
                ref, ocr = B[al.dest_start:al.dest_end], A[i:i + 200]
                for op in Levenshtein.opcodes(ref, ocr):
                    if op.tag != "equal":
                        r, o_ = ref[op.src_start:op.src_end], ocr[op.dest_start:op.dest_end]
                        if len(r) <= 3 and len(o_) <= 3:
                            sub[(r, o_)] += 1
                nchar += len(ref)
                nerr += Levenshtein.distance(ref, ocr)
    print(f"{npairs} pairs, {nchar} aligned characters, character difference rate {nerr / max(1, nchar):.3f}")
    for (r, o_), v in sub.most_common(args.top):
        print(f"{r!r:>8} -> {o_!r:<8} {v}")


def _configs(run_dir: Path, arg: str | None) -> list[str]:
    if arg:
        return arg.split(",")
    return sorted(p.name[:-len(".json")] for p in (run_dir / "results").glob("*.json")
                  if not p.name.endswith(".cases.json"))


def cmd_teacher_report(args) -> None:
    from .selection import load_entry, teacher_report
    run_dir = Path(args.run_dir)
    entries = [load_entry(run_dir, c) for c in _configs(run_dir, args.configs)]
    sj = MANIFEST_DIR / str(entries[0]["results"].get("benchmark_version")) / "silver.json"
    silver = list(json.loads(sj.read_text(encoding="utf-8"))["stats"]["tasks"]) if sj.exists() else None
    text, summary = teacher_report(entries, silver_tasks=silver)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(text)


def cmd_teacher_manifest(args) -> None:
    from .selection import teacher_manifest
    run_dir = Path(args.run_dir)
    acc = None
    if args.acceptance:
        rep = json.loads(Path(args.acceptance).read_text(encoding="utf-8"))
        acc = {"validation_requests": {"file": Path(args.acceptance_requests).name,
                                       "sha256": file_sha256(Path(args.acceptance_requests))},
               "judgements_sha256": file_sha256(Path(args.acceptance_judgements)),
               "judges": {j: {k: v[k] for k in v if k != "rows"} for j, v in rep["judges"].items()},
               "rows": rep.get("rows"), "judge_config": rep.get("judge_config")}
    man = teacher_manifest(run_dir, _configs(run_dir, args.configs), Path(args.config_dir),
                           Path(args.report) if args.report else None, acc)
    man["date"] = args.date
    Path(args.out).write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(man['configs'])} configurations")


def cmd_teacher_inspect(args) -> None:
    from .selection import inspection
    run_dir = Path(args.run_dir)
    cases = load_cases(args.version, Path(args.cases) if args.cases else None)
    text = inspection(run_dir, _configs(run_dir, args.configs), cases, args.per_task)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


def cmd_judge_subset(args) -> None:
    from .selection import judge_subset
    ids = judge_subset(load_cases(args.version, Path(args.cases) if args.cases else None), args.per_task)
    Path(args.out).write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    print(f"wrote {len(ids)} case ids to {args.out}")


def cmd_judge_agreement(args) -> None:
    from .selection import judge_agreement
    run_dir = Path(args.run_dir)
    cases = {c["case_id"]: c for c in load_cases(args.version, Path(args.cases) if args.cases else None)}
    cfgs = _configs(run_dir, args.configs)

    def judgements(label, cfg):
        p = run_dir / "judge" / label / f"{cfg}.jsonl"
        return {r["id"]: r for r in read_jsonl(p)} if p.exists() else {}
    preds = {c: {r["id"]: r for r in read_jsonl(run_dir / "predictions" / f"{c}.jsonl")} for c in cfgs}
    res = judge_agreement(cases, preds, {c: judgements(args.a, c) for c in cfgs},
                          {c: judgements(args.b, c) for c in cfgs})
    text = json.dumps(res, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="czech-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, preds=False):
        p.add_argument("--version", help="benchmark version (default: the spec's)")
        p.add_argument("--cases", help="cases file (default: data/benchmark/<version>/cases.jsonl.gz)")
        if preds:
            p.add_argument("predictions")

    p = sub.add_parser("build")
    p.add_argument("--spec", default=str(C.SPEC_PATH))
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("requests")
    common(p)
    p.add_argument("--out", required=True)
    p.add_argument("--all", action="store_true", help="include the format variants")
    p.add_argument("--tasks")
    p.set_defaults(fn=cmd_requests)
    p = sub.add_parser("baseline")
    common(p)
    p.add_argument("--kind", choices=["oracle", "copy", "empty"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--all", action="store_true")
    p.add_argument("--tasks")
    p.set_defaults(fn=cmd_baseline)
    p = sub.add_parser("score")
    common(p, preds=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-case")
    p.add_argument("--model")
    p.add_argument("--all", action="store_true", help="score every case, also variants without a prediction")
    p.add_argument("--tasks")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("report")
    p.add_argument("results", nargs="+")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("judge-requests")
    common(p, preds=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", help="default: sum.abstractive,hist.modernize (add tr.translate if wanted)")
    p.add_argument("--model", help="label of the evaluated model")
    p.set_defaults(fn=cmd_judge_requests)
    p = sub.add_parser("judge-score")
    common(p, preds=True)
    p.add_argument("judgements")
    p.add_argument("--out")
    p.add_argument("--results", help="score output (czech-bench score --out) to add the judge metrics to")
    p.add_argument("--tasks", help="default: sum.abstractive,hist.modernize")
    p.add_argument("--retry-out", help="write the requests of invalid or missing judgements here")
    p.add_argument("--inspect", help="write a sample of judgements (Markdown) for reading")
    p.add_argument("--inspect-n", type=int, default=10)
    p.set_defaults(fn=cmd_judge_score)
    p = sub.add_parser("judge-validation")
    common(p)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_judge_validation)
    p = sub.add_parser("judge-validation-report")
    common(p)
    p.add_argument("requests")
    p.add_argument("judgements")
    p.set_defaults(fn=cmd_judge_validation_report)
    for name, fn, help_ in (("silver-select", cmd_silver_select, "select the items to annotate"),
                            ("silver-next", cmd_silver_next, "check the results, write the requests of the next round"),
                            ("silver-freeze", cmd_silver_freeze, "freeze the silver references")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--spec", default=str(C.SPEC_PATH.parent / "benchmark-0.2.yaml"))
        if name == "silver-select":
            p.add_argument("--force", action="store_true")
        else:
            p.add_argument("--results", nargs="*", help="result files besides <silver dir>/results/*.jsonl*")
        if name == "silver-next":
            p.add_argument("--pilot", action="store_true", help="only the requests of the pilot items")
        if name == "silver-freeze":
            p.add_argument("--final", action="store_true", help="freeze although some answers are missing (items dropped)")
            p.add_argument("--review-n", type=int, default=8)
        p.set_defaults(fn=fn)
    p = sub.add_parser("check-budgets")
    common(p)
    p.add_argument("--tokenizer", action="append", required=True, help="tokenizer.json (repeatable)")
    p.set_defaults(fn=cmd_check_budgets)
    p = sub.add_parser("teacher-report", help="teacher selection report (#6)")
    p.add_argument("--run-dir", required=True, help="scripts/run_teachers.sh output (results/, predictions/, runs/, servers/)")
    p.add_argument("--configs", help="comma-separated configuration names (default: every results/*.json)")
    p.add_argument("--out", help="Markdown report")
    p.add_argument("--json", help="summary (ranks, throughput, validity) as JSON")
    p.set_defaults(fn=cmd_teacher_report)
    p = sub.add_parser("teacher-manifest", help="text-free record of the teacher runs: hashes, settings, costs (#6)")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--configs")
    p.add_argument("--config-dir", default="configs/teachers")
    p.add_argument("--report", help="the committed report (its hash is recorded)")
    p.add_argument("--acceptance", help="judge-validation-report output of the primary judge")
    p.add_argument("--acceptance-requests", help="the validation requests it was run on")
    p.add_argument("--acceptance-judgements", help="the judgements it was computed from")
    p.add_argument("--date", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_teacher_manifest)
    p = sub.add_parser("teacher-inspect", help="cases on which configurations disagree, for reading (#6)")
    common(p)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--configs")
    p.add_argument("--per-task", type=int, default=3)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_teacher_inspect)
    p = sub.add_parser("judge-subset", help="fixed subset of judge cases for the second judge (#6)")
    common(p)
    p.add_argument("--per-task", type=int, default=10)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_judge_subset)
    p = sub.add_parser("judge-agreement", help="agreement and per-configuration bias of two judges (#6)")
    common(p)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--a", required=True, help="label of the first judge: <run-dir>/judge/<label>/<config>.jsonl")
    p.add_argument("--b", required=True, help="label of the second judge")
    p.add_argument("--configs")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_judge_agreement)
    p = sub.add_parser("ocr-stats")
    p.add_argument("--dataset", default="v0.2")
    p.add_argument("--top", type=int, default=60)
    p.set_defaults(fn=cmd_ocr_stats)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
