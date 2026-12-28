"""czech-gen: sample task instances and generate canonical records (docs/generation.md).

    czech-gen sample           --config C --out DIR [--n-scale F]   sampled instances (resumable, incremental)
    czech-gen generate         --config C --out DIR     targets of the local generators
    czech-gen teacher-requests --config C --out DIR     runner requests for the teacher generators
    czech-gen teacher-collect  --config C --out DIR A.jsonl ...   records from runner answers
    czech-gen teacher-run      --config C --out DIR     issue, send (#5 runner), collect and retry until done
    czech-gen teacher-status   --config C --out DIR     open / accepted / rejected / skipped teacher jobs
    czech-gen validate         --config C --out DIR [--complete]    re-validate every stored record;
                                                        --complete: also fail on unfinished instances
    czech-gen status DIR
    czech-gen coverage                                  supported generators, their checks and limitations
    czech-gen report DIR ... [--comparison DIR ...] [--export D] --out REPORT   analysis, exclusion check, inspection samples
    czech-gen morph-agreement --config C --out DIR     teacher-route morphology on UD sentences vs. the gold
    czech-gen tool-agreement  --config C --out DIR     UDPipe on the sampled UD sentences vs. the gold (#52)
    czech-gen annotate        --config C [--workers N] [--refresh]  fill the tool annotation store of the tool_silver
                                                        routes in advance (#52; sampling annotates on demand)
    czech-gen resources fetch|verify [NAME ...] [--rebaseline]   lexical resources (MorfFlex, DeriNet, Wiktionary; #127)
                                                        under $CZECH_CORPUS_DATA/resources, with sha256 manifests
    czech-gen pools generate|judge|build --config C --out DIR    instruction core pools (#24)
    czech-gen export          --runs DIR ... --out D   training messages of accepted records (#24)
    czech-gen render          --runs DIR ... --record ID [--epochs N]   one record's presentations

DIR is a run directory (store.py); every step can be repeated and continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from czech_infer.store import read_results

from .run import Run, status, unfinished
from .store import read_records
from .validate import check_record


def _run(args) -> Run:
    return Run.from_config(args.config)


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def cmd_sample(args) -> None:
    run = Run.from_config(args.config, n_scale=args.n_scale)
    print(json.dumps(run.pool.provenance(), ensure_ascii=False), file=sys.stderr)
    store = run.open(args.out, "sample")
    rep = run.sample(store)
    store.close(rep)
    _print(rep)
    short = {t: r["short"] for t, r in rep.items() if r["short"]}
    if short:
        print(f"WARNING: cells left short (not enough eligible documents): {short}", file=sys.stderr)


def cmd_generate(args) -> None:
    run = _run(args)
    store = run.open(args.out, "generate")
    rep = run.generate(store)
    store.close(rep)
    _print(rep)


def cmd_teacher_requests(args) -> None:
    run = _run(args)
    store = run.open(args.out, "teacher-requests")
    rep = run.teacher_requests(store, Path(args.out) / "teacher" / "requests")
    store.close(rep)
    _print(rep)


def _answers(paths: list[str]) -> dict[str, dict]:
    """Runner answers: export files (czech-infer export) or run directories (results.jsonl)."""
    out: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out.update(read_results(p / "results.jsonl"))
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
    return out


def cmd_teacher_collect(args) -> None:
    run = _run(args)
    store = run.open(args.out, "teacher-collect")
    rep = run.teacher_collect(store, _answers(args.answers))
    store.close(rep)
    _print(rep)


def cmd_teacher_run(args) -> None:
    run = _run(args)
    store = run.open(args.out, "teacher-run")
    overrides = {k: v for k, v in (("base_url", args.base_url), ("concurrency", args.concurrency)) if v}
    rep = None
    try:
        rep = run.teacher_run(store, Path(args.out) / "teacher", set(args.tasks or []) or None,
                              max_rounds=args.max_rounds, overrides=overrides)
    finally:
        store.close(rep or {"interrupted": True})
    _print(rep)
    left = unfinished(args.out)
    if left:     # a normal end (max_rounds, no new answers) can leave open jobs: say so, validate --complete fails
        print(f"WARNING: instances without a record (unfinished): {left}", file=sys.stderr)


def cmd_teacher_status(args) -> None:
    run = _run(args)
    store = run.open(args.out, "teacher-status")
    try:
        _print(run.teacher_progress(store))
    finally:
        store.close()


def cmd_coverage(args) -> None:
    from .registry import coverage
    _print(coverage())


def cmd_validate(args) -> None:
    run = _run(args)
    bad: Counter = Counter()
    n = 0
    records = read_records(args.out)
    visible = {**run.external_records(Path(args.out)), **records}   # with upstream_runs
    for gen in run.generators.values():
        gen.records = visible                   # projections recompute from their upstream record
    for rec in records.values():
        n += 1
        problems = check_record(rec, run.pool, run.cat, run.generators.get(rec["task_id"]),
                                run.expected_provenance())
        if problems:
            bad[rec["task_id"]] += 1
            print(f"{rec['record_id']}: {problems}", file=sys.stderr)
    left = unfinished(args.out) if args.complete else {}
    _print({"records": n, "with_problems": dict(bad)} | ({"unfinished": left} if args.complete else {}))
    if left:
        print(f"incomplete run: sampled instances without a terminal record: {left}", file=sys.stderr)
    if bad or left:
        sys.exit(1)


def cmd_report(args) -> None:
    """Exits 1 if a run violates the exclusions, or a production run's exclusion check cannot be
    completed (dataset missing, unknown documents, inconsistent build or manifest hashes)."""
    from .pilot import write_report
    gpus = {}
    for g in args.gpus or []:
        name, _, n = g.partition("=")
        gpus[name] = float(n)
    rep = write_report(args.dirs, args.out, gpus, args.per_cell, comparison_dirs=args.comparison,
                       export_dir=args.export)
    ex = rep["exclusions"]
    _print({"totals": rep["totals"], "comparison_totals": (rep.get("comparison") or {}).get("totals"),
            "size": rep["size"], "out": args.out,
            "exclusions": {k: {"complete": v["complete"], "violations": len(v["violations"]),
                               "unknown": len(v["unknown"]), "problems": v["problems"]} for k, v in ex.items()}})
    if any(v["fatal"] for v in ex.values()):
        sys.exit(1)


def cmd_morph_agreement(args) -> None:
    from .pilot import morph_agreement
    run = _run(args)
    rep = morph_agreement(list(read_records(args.out).values()), run.pool)
    Path(args.out, "morph_agreement.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    _print(rep)


def cmd_annotate(args) -> None:
    from .det.morph_tool import prefill_documents
    from .det.tool_annotation import annotate_docs, store_of
    run = _run(args)
    plan = prefill_documents(run, args.factor, args.max_docs)
    if not plan:
        print("no task of the config uses a tool_silver route with an annotation store", file=sys.stderr)
        sys.exit(1)

    def progress(k, n, st):
        print(f"{k}/{n} documents, {st.get('tokens', 0)} tokens", file=sys.stderr)

    rep = {}
    for store_path, (conf, docs) in plan.items():
        store = store_of(conf)
        if args.refresh:      # also every stored document of the pool whose text changed since
            planned = {d["id"] for d in docs}
            docs = docs + [d for i in store.doc_ids() if i not in planned and i in run.pool
                           for d in [run.pool.get(i)] if store.changed(d)]
        rep[str(store_path)] = {"store": str(store.root), "identity": store.identity(), "planned_documents": len(docs),
                                **annotate_docs(store, docs, args.workers, progress, refresh=args.refresh)}
        rep[str(store_path)]["documents_in_store"] = len(store)
    _print(rep)


def cmd_resources(args) -> None:
    from . import lexres
    names = args.names or list(lexres.RESOURCES)
    unknown = [n for n in names if n not in lexres.RESOURCES]
    if unknown:
        sys.exit(f"unknown resource(s): {', '.join(unknown)} (known: {', '.join(lexres.RESOURCES)})")
    if args.rebaseline and (args.action != "fetch" or not args.names):
        sys.exit("--rebaseline needs `fetch` and the resource names to replace")
    if args.action == "fetch":
        try:
            lexres.fetch(names, log=lambda m: print(m, file=sys.stderr), rebaseline=args.rebaseline)
        except lexres.ResourceError as e:
            sys.exit(str(e))
    rep = lexres.verify(names)
    _print({n: {"ok": not p, "problems": p, "manifest": str(lexres.res_dir(n) / "manifest.json")} for n, p in rep.items()})
    if any(rep.values()):
        sys.exit(1)


def cmd_tool_agreement(args) -> None:
    from .det.morph_eval import tool_agreement
    from .det.tool_annotation import DEFAULT_MODEL, Udpipe
    from .store import read_instances
    run = _run(args)
    tool = Udpipe(args.model or DEFAULT_MODEL, parse=False)
    rep = tool_agreement(list(read_instances(args.out)), run.pool, tool, harmonized=not args.raw)
    name = "tool_agreement_raw.json" if args.raw else "tool_agreement.json"
    Path(args.out, name).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    _print(rep)


def cmd_pools(args) -> None:
    from .present import pools
    cfg = pools.load_config(args.config)
    out = Path(args.out)
    if args.stage == "generate":
        _print(pools.stage_generate(cfg, out, args.tasks))
    elif args.stage == "judge":
        _print(pools.stage_judge(cfg, out, args.tasks))
    else:
        _print(pools.stage_build(cfg, out, Path(args.pools_dir) if args.pools_dir else None))


def cmd_export(args) -> None:
    from .present import export
    _print(export.export(args.runs, Path(args.out), config=export.load_config(args.config),
                         allow_smoke=args.allow_smoke))


def cmd_render(args) -> None:
    from .present import Presenter
    recs = {}
    for d in args.runs:
        recs.update(read_records(d))
    rec = recs[args.record]
    p = Presenter()
    for epoch in range(args.epochs):
        ex = p.example(rec, seed=args.seed, epoch=epoch)
        print(json.dumps(ex, ensure_ascii=False, indent=1) if ex else f"epoch {epoch}: no presentation")


def cmd_status(args) -> None:
    _print(status(args.dir))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="czech-gen", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("sample", cmd_sample), ("generate", cmd_generate), ("teacher-requests", cmd_teacher_requests),
                     ("validate", cmd_validate)):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--out", required=True, help="run directory")
        if name == "validate":
            p.add_argument("--complete", action="store_true",
                           help="also fail if a sampled instance has no terminal record (accepted, rejected, "
                                "skipped); cells the sampler left short do not count")
        if name == "sample":
            p.add_argument("--n-scale", type=float, default=None,
                           help="sample a batch: every task's n times this factor (0-1, rounded up); "
                                "a later larger factor or the full config extends the same run")
        p.set_defaults(fn=fn)
    p = sub.add_parser("teacher-collect")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("answers", nargs="+", help="czech-infer export files or run directories")
    p.set_defaults(fn=cmd_teacher_collect)
    p = sub.add_parser("status")
    p.add_argument("dir")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("teacher-run")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="*", help="only these tasks")
    p.add_argument("--max-rounds", type=int, default=10)
    p.add_argument("--base-url", help="override the endpoint of every teacher profile (e.g. a local vLLM port)")
    p.add_argument("--concurrency", type=int)
    p.set_defaults(fn=cmd_teacher_run)
    p = sub.add_parser("teacher-status")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_teacher_status)
    p = sub.add_parser("report")
    p.add_argument("dirs", nargs="+", help="run directories of the pilot dataset (primary)")
    p.add_argument("--comparison", nargs="*", default=[],
                   help="run directories of alternative teachers on primary instances (reported apart)")
    p.add_argument("--export", help="a training export of the primary runs (czech-gen export): rendered examples")
    p.add_argument("--out", required=True, help="report directory (keep it with the data: inspect.md has source text)")
    p.add_argument("--gpus", nargs="*", help="GPUs per teacher profile: PROFILE=N for every run, RUN:PROFILE=N "
                                              "for one run (wins), e.g. gemma-31b-fp8=4 pilot-teacher-2:gemma-31b-fp8=1")
    p.add_argument("--per-cell", type=int, default=1, help="multiplier of the inspection records per stratum")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("morph-agreement")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="run directory of pilot_morph_check.yaml")
    p.set_defaults(fn=cmd_morph_agreement)
    p = sub.add_parser("tool-agreement", help="UDPipe on the sampled UD instances vs. the gold (#52)")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="run directory with sampled UD instances (pilot_morph_check.yaml)")
    p.add_argument("--model", help="UDPipe model (default: the tool route's)")
    p.add_argument("--raw", action="store_true", help="the tool's features as given (UD 2.5), not harmonized")
    p.set_defaults(fn=cmd_tool_agreement)
    p = sub.add_parser("annotate", help="fill the tool annotation store of the tool_silver routes (#52)")
    p.add_argument("--config", required=True)
    p.add_argument("--workers", type=int, default=1, help="annotation processes (each loads the model, ~0.3 GB)")
    p.add_argument("--factor", type=float, default=3.0,
                   help="per task, documents to annotate per wanted instance of a mixture cell (in sampling order)")
    p.add_argument("--max-docs", type=int, default=None, help="at most this many documents per store")
    p.add_argument("--refresh", action="store_true",
                   help="annotate again the stored documents whose text changed (otherwise an error)")
    p.set_defaults(fn=cmd_annotate)
    p = sub.add_parser("resources", help="lexical resources: download with manifests, or verify sha256 (#127)")
    p.add_argument("action", choices=["fetch", "verify"])
    p.add_argument("names", nargs="*", help="morfflex, derinet, wiktionary (default: all)")
    p.add_argument("--rebaseline", action="store_true",
                   help="fetch: an intentional replacement; rewrite the manifests of the named resources from their files")
    p.set_defaults(fn=cmd_resources)
    p = sub.add_parser("coverage")
    p.set_defaults(fn=cmd_coverage)
    p = sub.add_parser("pools", help="instruction core pools (#24)")
    p.add_argument("stage", choices=["generate", "judge", "build"])
    p.add_argument("--config", default="configs/presentation/pools.yaml")
    p.add_argument("--out", required=True, help="working directory of the generator and judge runs")
    p.add_argument("--tasks", nargs="*", help="generate, judge: only these tasks")
    p.add_argument("--pools-dir", help="build: write the pools here instead of tasks/presentation/pools")
    p.set_defaults(fn=cmd_pools)
    p = sub.add_parser("export", help="training messages of accepted records (#24)")
    p.add_argument("--runs", nargs="+", required=True, help="run directories")
    p.add_argument("--out", required=True)
    p.add_argument("--config", default="configs/presentation/export.yaml")
    p.add_argument("--allow-smoke", action="store_true",
                   help="also export smoke and fixture records (training-infrastructure tests only)")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("render", help="presentations of one record (#24)")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--record", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_render)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
