"""czech-infer: run dataset requests against an OpenAI-compatible endpoint (local vLLM, OpenRouter).

    czech-infer run --config C.yaml --requests R.jsonl --out RUN/   run or resume (only missing/failed)
    czech-infer status RUN/ [RUN2/ ...]                             progress, failures, throughput
    czech-infer export RUN/ [RUN2/ ...] --out P.jsonl               predictions / judgements for czech-bench
    czech-infer models --config C.yaml                              check the endpoint and the model
    czech-infer sweep --config C.yaml --requests R.jsonl --out DIR  client-concurrency throughput sweep

Requests are JSONL records {id, messages, max_output_tokens?, temperature?, response_format?, ...};
other fields are kept as metadata. See docs/inference.md.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import httpx

from . import client as CL
from .config import ConfigError, load_config
from .runner import RequestError, execute, iter_requests, select, throughput
from .store import DONE, RESUME_FIELDS, RunStore, StoreError, read_results, request_sha256


def _shard(s: str | None):
    if not s:
        return None
    k, n = (int(x) for x in s.split("/"))
    if not 0 <= k < n:
        raise SystemExit("--shard must be K/N with 0 <= K < N")
    return k, n


def _overrides(args) -> dict:
    return {"model": getattr(args, "model", None), "base_url": getattr(args, "base_url", None),
            "concurrency": getattr(args, "concurrency", None)}


def _selection(args):
    ids = None
    if getattr(args, "ids", None):
        ids = {x.strip() for x in Path(args.ids).read_text(encoding="utf-8").split() if x.strip()}
    tasks = set(args.tasks.split(",")) if getattr(args, "tasks", None) else None
    return dict(shard=_shard(getattr(args, "shard", None)), tasks=tasks, ids=ids, limit=getattr(args, "limit", None))


async def fetch_model_info(cfg) -> tuple[dict | None, str | None]:
    """The endpoint's entry for the configured model from GET /models (vLLM: root path and
    max_model_len; OpenRouter: canonical slug, context length, pricing). Returns (entry, problem)."""
    try:
        async with httpx.AsyncClient(timeout=60) as http:
            r = await http.get(f"{cfg.base_url}/models", headers=CL.auth_headers(cfg))
    except httpx.HTTPError as e:
        return None, f"GET /models failed: {type(e).__name__}: {e}"
    if r.status_code != 200:
        return None, f"GET /models: HTTP {r.status_code}: {r.text[:300]}"
    data = (r.json() or {}).get("data") or []
    for m in data:
        if m.get("id") == cfg.model:
            keep = ("id", "root", "max_model_len", "owned_by", "canonical_slug", "context_length", "pricing",
                    "hugging_face_id", "created", "supported_parameters")
            return {k: m[k] for k in keep if k in m}, None
    return None, f"model {cfg.model!r} is not served by {cfg.base_url} (available: {[m.get('id') for m in data][:10]})"


# ----------------------------------------------------------------------------- run

def cmd_run(args) -> None:
    cfg = load_config(args.config, _overrides(args))
    sel = _selection(args)
    if args.dry_run:
        for r in select(iter_requests(args.requests), **sel):
            body = cfg.build_body(r)
            body["messages"] = f"<{len(body['messages'])} messages>"
            print(json.dumps({"fingerprint": cfg.fingerprint(), "settings": cfg.settings(), "first_body": body},
                             ensure_ascii=False, indent=1))
            return
        print("no requests selected")
        return
    info, problem = asyncio.run(fetch_model_info(cfg))
    if problem:
        if args.no_check_model or "is not served" not in problem:
            print(f"warning: {problem}", file=sys.stderr)
        else:
            raise SystemExit(f"{problem}\n(--no-check-model to run anyway)")
    total = 0
    sent: set[str] = set()
    for r in select(iter_requests(args.requests), **sel):
        total += 1
        sent |= cfg.sent_params(cfg.build_body(r))
    supported = (info or {}).get("supported_parameters")
    if supported is not None:
        bad = sorted(sent - set(supported))
        if bad:
            raise SystemExit(f"{cfg.model} does not support {bad} (supported: {sorted(supported)}).\n"
                             f"Remove them from the config, or list them in drop_params to drop them "
                             f"explicitly (also when requests set them, e.g. the judge's temperature).")
    store = RunStore(args.out)
    session = {"requests": str(args.requests), "endpoint": cfg.base_url, "label": cfg.label,
               "model_info": info, "concurrency": cfg.client["concurrency"], "selection": {
                   "shard": args.shard, "tasks": args.tasks, "ids": args.ids, "limit": args.limit}}
    done = store.open(cfg.settings(), cfg.fingerprint(), session)
    pending = total - sum(1 for r in select(iter_requests(args.requests), **sel)
                          if (done.get(r["id"]) or {}).get("status") in DONE)
    print(f"{cfg.label} @ {cfg.base_url}: {total} requests selected, {pending} to run "
          f"(concurrency {cfg.client['concurrency']}, fingerprint {cfg.fingerprint()})", file=sys.stderr)
    summary = None
    try:
        summary = asyncio.run(execute(cfg, select(iter_requests(args.requests), **sel), store.write, done,
                                      progress_s=args.progress_s, total=pending))
    finally:
        store.close(summary or {"interrupted": True})
    latest = read_results(store.results_path, RESUME_FIELDS)
    left = [r["id"] for r in select(iter_requests(args.requests), **sel)
            if (latest.get(r["id"]) or {}).get("status") not in DONE]
    print(json.dumps(summary), file=sys.stderr)
    if left:
        print(f"{len(left)} requests failed or are missing; rerun the same command to retry them "
              f"(czech-infer status {args.out} shows the errors)", file=sys.stderr)
        sys.exit(3)


# ----------------------------------------------------------------------------- status / export

def _load_runs(dirs: list[str], later_wins: bool = False) -> tuple[dict, dict[str, dict]]:
    """Run metadata (one shared fingerprint) and the merged latest record per id.

    Default (shards of one run): an overlapping id prefers a done record, and two done records
    with different outputs are an error. With `later_wins` (retries, e.g. of judgements that
    judge-score found invalid, run into a new directory): a done record of a later directory
    replaces the earlier one. Records of one id must answer the same request (request_sha256)."""
    metas = []
    merged: dict[str, dict] = {}
    for d in dirs:
        st = RunStore(d)
        meta = st.read_meta()
        if meta is None:
            raise SystemExit(f"{d}: not a run directory (no run.json)")
        metas.append(meta)
        for rid, rec in read_results(st.results_path).items():
            prev = merged.get(rid)
            if prev is not None and prev.get("request_sha256") != rec.get("request_sha256"):
                raise SystemExit(f"request {rid} was answered for different request contents in {dirs}; "
                                 "not merging")
            if prev is None or (prev["status"] not in DONE and rec["status"] in DONE):
                merged[rid] = rec
            elif prev["status"] in DONE and rec["status"] in DONE and prev.get("output") != rec.get("output"):
                if not later_wins:
                    raise SystemExit(f"request {rid} has a result in more than one of {dirs} (overlapping "
                                     "shards); for retries of the same requests use --later-wins")
                merged[rid] = rec
    fps = {m["fingerprint"] for m in metas}
    if len(fps) > 1:
        raise SystemExit(f"the run directories have different settings (fingerprints {sorted(fps)}); not merging")
    return metas[0], merged


def cmd_status(args) -> None:
    meta, recs = _load_runs(args.runs, later_wins=args.later_wins)
    vals = list(recs.values())
    c = Counter(r["status"] for r in vals)
    print(f"model {meta['settings']['model']} ({meta['settings']['provider']}), fingerprint {meta['fingerprint']}")
    print(f"results: {len(vals)} ({dict(c)})")
    if args.requests:
        want = [r["id"] for r in select(iter_requests(args.requests), **_selection(args))]
        missing = [i for i in want if i not in recs]
        print(f"requests: {len(want)}, missing {len(missing)}, failed "
              f"{sum(1 for i in want if (recs.get(i) or {}).get('status') == 'failed')}")
    errs = Counter((r.get("error") or "")[:120] for r in vals if r["status"] != "ok" and r.get("error"))
    for e, n in errs.most_common(10):
        print(f"  {n:5d}  {e}")
    mism = Counter(r.get("response_model") for r in vals if r.get("model_mismatch"))
    if mism:
        print(f"WARNING: answered by another model id than requested: {dict(mism)}")
    for i, s in enumerate(meta["sessions"]):
        if s.get("wall_s"):
            print(f"session {i}: {s.get('started_at')} {s.get('endpoint')} conc {s.get('concurrency')}: "
                  f"sent {s.get('sent')}, ok {s.get('ok')}, truncated {s.get('truncated')}, failed {s.get('failed')}, "
                  f"{s['wall_s']:.0f} s")
    # throughput of the last session (records it wrote)
    last = meta["sessions"][-1]
    if last.get("wall_s"):
        sess = [r for r in vals if r.get("started_at", "") >= last["started_at"]]
        if sess:
            print("last session: " + json.dumps(throughput(sess, last["wall_s"])))


REPARSED = ("output", "reasoning", "finish_reason", "status", "error", "model_mismatch", "refusal")


def cmd_reparse(args) -> None:
    """Apply the current response parser to the raw responses stored in run directories (after a
    parser fix), without sending any request. Records without a raw response (HTTP errors) are
    kept as they are."""
    from .client import RetryableError, parse_response
    cfg = load_config(args.config)
    for d in args.runs:
        store = RunStore(d)
        meta = store.read_meta()
        if meta is None or meta["fingerprint"] != cfg.fingerprint():
            raise SystemExit(f"{d}: not a run of {args.config} (fingerprint "
                             f"{(meta or {}).get('fingerprint')} vs {cfg.fingerprint()})")

        def fn(rec):
            if not rec.get("raw"):
                return rec
            try:
                res = parse_response(rec["raw"], cfg)
            except RetryableError:
                return rec
            new = {**rec, **{k: res.get(k) for k in REPARSED if k in res or k in rec}}
            return {k: v for k, v in new.items() if not (k == "refusal" and v is None)}
        info = store.reparse(fn, note=args.note)
        print(f"{d}: {info['changed']} of {info['records']} records changed (previous file: {info['backup']})")


def export_record(rec: dict, meta: dict, with_reasoning: bool, with_meta: bool, kind: str = "predictions") -> dict:
    """A prediction (czech-bench score) or judgement (czech-bench judge-score) record:
    {id, output, error, usage, latency_s, model, provider, settings, request_sha256, ...}.

    Only a done request has an output: a failed one exports `output: null` with its error (the
    rejected response stays in the run's raw log), whatever an older record contains. A
    truncated prediction is exported as produced and scored as it is; a truncated judgement
    (`kind="judgements"`) is exported as null, so judge-score counts it as invalid and writes it
    to the retry file instead of accepting JSON that happens to parse."""
    output, error = rec.get("output"), rec.get("error")
    if rec["status"] not in DONE:
        output = None
    elif kind == "judgements" and rec["status"] == "truncated":
        output, error = None, error or "truncated judgement (finish_reason=length)"
    out = {"id": rec["id"], "output": output, "status": rec["status"], "error": error,
           "finish_reason": rec.get("finish_reason"), "usage": rec.get("usage"), "latency_s": rec.get("latency_s"),
           "model": meta["settings"]["model"], "provider": meta["settings"]["provider"],
           "settings": meta["settings"], "config_fingerprint": meta["fingerprint"],
           "request_sha256": rec.get("request_sha256"),
           "response_model": rec.get("response_model"), "upstream_provider": rec.get("upstream_provider")}
    if with_reasoning:
        out["reasoning"] = rec.get("reasoning")
    if with_meta:
        out["meta"] = rec.get("meta")
    return out


def cmd_export(args) -> None:
    meta, recs = _load_runs(args.runs, later_wins=args.later_wins)
    if args.requests:
        order = []
        stale = []
        for r in select(iter_requests(args.requests), **_selection(args)):
            order.append(r["id"])
            rec = recs.get(r["id"])
            if rec is not None and rec.get("request_sha256") != request_sha256(r):
                stale.append(r["id"])
        if stale:
            raise SystemExit(f"{len(stale)} results answer other request contents than {args.requests} "
                             f"(e.g. {stale[:3]}); rerun them into a new output directory")
    else:
        order = sorted(recs)
    missing = [i for i in order if i not in recs]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if str(out_path).endswith(".gz") else open
    n = 0
    with op(out_path, "wt", encoding="utf-8") as f:
        for rid in order:
            if rid in recs:
                f.write(json.dumps(export_record(recs[rid], meta, args.with_reasoning, args.with_meta, args.kind),
                                   ensure_ascii=False) + "\n")
                n += 1
    c = Counter(recs[i]["status"] for i in order if i in recs)
    print(f"wrote {n} records to {out_path} ({dict(c)}; missing {len(missing)})", file=sys.stderr)
    nulled = c.get("failed", 0) + (c.get("truncated", 0) if args.kind == "judgements" else 0)
    if missing or nulled:
        print("WARNING: the export is incomplete: failed requests (and, for judgements, truncated ones) have "
              "output null and an error, missing requests have no record; rerun `czech-infer run` to "
              "complete it", file=sys.stderr)
        if args.strict:
            sys.exit(3)


def cmd_models(args) -> None:
    cfg = load_config(args.config, _overrides(args))
    info, problem = asyncio.run(fetch_model_info(cfg))
    if problem:
        raise SystemExit(problem)
    print(json.dumps(info, ensure_ascii=False, indent=1))


def cmd_sweep(args) -> None:
    from .sweep import run_sweep
    cfg = load_config(args.config, {"model": args.model, "base_url": args.base_url})
    reqs = list(select(iter_requests(args.requests), tasks=set(args.tasks.split(",")) if args.tasks else None))
    if args.shuffle_seed is not None:
        import random
        random.Random(args.shuffle_seed).shuffle(reqs)
    measured = reqs[:args.limit]
    warm = reqs[args.limit:args.limit + args.warmup]
    if len(warm) < args.warmup:
        print(f"note: only {len(warm)} requests left for the warm-up beyond the measured ones", file=sys.stderr)
    concs = [int(x) for x in args.concurrency.split(",")]
    asyncio.run(run_sweep(cfg, measured, warm, concs, Path(args.out), metrics=not args.no_metrics,
                          reset_cache=not args.no_reset_cache, gpu_index=args.gpu_index))
    print((Path(args.out) / "sweep.md").read_text(encoding="utf-8"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="czech-infer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def endpoint(p, concurrency=True):
        p.add_argument("--config", required=True, help="endpoint config (configs/inference/*.yaml)")
        p.add_argument("--model", help="override the config's model")
        p.add_argument("--base-url", help="override the config's base_url (e.g. another replica)")
        if concurrency:
            p.add_argument("--concurrency", type=int, help="override client.concurrency")

    def selection(p):
        p.add_argument("--shard", help="K/N: run only shard K of N (stable hash of the id; one per replica)")
        p.add_argument("--tasks", help="comma-separated task_id values")
        p.add_argument("--ids", help="file with request ids to run")
        p.add_argument("--limit", type=int, help="only the first N selected requests")

    p = sub.add_parser("run", help="run or resume requests")
    endpoint(p)
    selection(p)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True, help="output directory (one per configuration and replica)")
    p.add_argument("--progress-s", type=float, default=30.0)
    p.add_argument("--dry-run", action="store_true", help="print the settings and the first request body")
    p.add_argument("--no-check-model", action="store_true", help="run even if GET /models does not list the model")

    p = sub.add_parser("status")
    p.add_argument("runs", nargs="+")
    p.add_argument("--requests", help="the request file, to count missing requests")
    p.add_argument("--later-wins", action="store_true", help="as in export")
    selection(p)

    p = sub.add_parser("export")
    p.add_argument("runs", nargs="+", help="run directories (several: shards of one configuration)")
    p.add_argument("--out", required=True)
    p.add_argument("--requests", help="write records in request order and report missing ones")
    selection(p)
    p.add_argument("--with-reasoning", action="store_true")
    p.add_argument("--with-meta", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit with status 3 if any request failed or is missing")
    p.add_argument("--kind", choices=["predictions", "judgements"], default="predictions",
                   help="judgements: truncated answers are exported as null (re-run), not accepted")
    p.add_argument("--later-wins", action="store_true",
                   help="a done result of a later run directory replaces an earlier one (retries)")

    p = sub.add_parser("reparse", help="re-derive answers from the stored raw responses with the current parser")
    p.add_argument("runs", nargs="+")
    p.add_argument("--config", required=True, help="the config of the runs (fingerprint must match)")
    p.add_argument("--note", default="reparse", help="recorded in run.json")

    p = sub.add_parser("models")
    endpoint(p)

    p = sub.add_parser("sweep")
    endpoint(p, concurrency=False)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks")
    p.add_argument("--concurrency", default="1,16,32,64,128", help="comma-separated client concurrencies")
    p.add_argument("--limit", type=int, default=400, help="measured requests per concurrency")
    p.add_argument("--warmup", type=int, default=32, help="warm-up requests (disjoint from the measured ones)")
    p.add_argument("--shuffle-seed", type=int, default=0, help="shuffle before selecting (mixes tasks); -1 keeps file order")
    p.add_argument("--gpu-index", type=int, help="the GPU the server runs on (for the utilization column)")
    p.add_argument("--no-metrics", action="store_true")
    p.add_argument("--no-reset-cache", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "sweep" and args.shuffle_seed == -1:
        args.shuffle_seed = None
    try:
        {"run": cmd_run, "status": cmd_status, "export": cmd_export, "models": cmd_models,
         "sweep": cmd_sweep, "reparse": cmd_reparse}[args.cmd](args)
    except (ConfigError, StoreError, RequestError) as e:
        raise SystemExit(f"error: {e}")


if __name__ == "__main__":
    main()
