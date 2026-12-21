"""Asynchronous execution of a request stream against one endpoint.

Requests are read lazily and fed through a bounded queue (twice the concurrency) to a fixed pool
of workers sharing one HTTP client, so exactly `concurrency` requests are in flight while work
remains: a finished request is replaced at once (no fixed groups), and the dataset is never
loaded into an unbounded queue. vLLM batches the in-flight requests continuously on the GPU.
Each result is appended to the store as soon as it completes, in completion order, keyed by the
stable request id.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

from . import client as CL
from .config import ConfigError, EndpointConfig
from .store import DONE, StoreError, now_iso, request_sha256


class RequestError(ValueError):
    pass


def iter_requests(path: str | Path) -> Iterator[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise RequestError(f"{path}:{i}: invalid JSON ({e})")
            if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
                raise RequestError(f"{path}:{i}: a request needs a non-empty string 'id'")
            if not isinstance(r.get("messages"), list) or not r["messages"]:
                raise RequestError(f"{path}:{i}: request {r['id']} needs a non-empty 'messages' list")
            yield r


def in_shard(rid: str, shard: tuple[int, int] | None) -> bool:
    """Stable, disjoint assignment of request ids to shards (k of n) for independent replicas."""
    if shard is None:
        return True
    k, n = shard
    return int(hashlib.sha1(rid.encode()).hexdigest(), 16) % n == k


def select(reqs: Iterable[dict], *, shard=None, tasks: set[str] | None = None, ids: set[str] | None = None,
           limit: int | None = None) -> Iterator[dict]:
    """Requests of a shard, of some tasks (the `task_id` field) or ids, at most `limit` of them,
    in file order (so a subset is reproducible)."""
    n = 0
    for r in reqs:
        if limit is not None and n >= limit:
            return
        if tasks and r.get("task_id") not in tasks:
            continue
        if ids is not None and r["id"] not in ids:
            continue
        if not in_shard(r["id"], shard):
            continue
        n += 1
        yield r


def make_record(cfg: EndpointConfig, req: dict, body: dict | None, res: dict, started: str) -> dict:
    meta = {k: v for k, v in req.items() if k not in ("id", "messages")}
    params = {k: v for k, v in (body or {}).items() if k not in ("messages",)}
    rec = {"id": req["id"], "status": res["status"], "output": res.get("output"),
           "reasoning": res.get("reasoning"), "finish_reason": res.get("finish_reason"),
           "error": res.get("error"), "usage": res.get("usage"),
           "latency_s": res.get("latency_s"), "elapsed_s": res.get("elapsed_s"), "attempts": res.get("attempts"),
           "started_at": started, "finished_at": now_iso(),
           "model": cfg.model, "provider": cfg.provider, "endpoint": cfg.base_url,
           "response_model": res.get("response_model"), "model_mismatch": res.get("model_mismatch"),
           "upstream_provider": res.get("upstream_provider"), "response_id": res.get("response_id"),
           "system_fingerprint": res.get("system_fingerprint"),
           "config_fingerprint": cfg.fingerprint(), "request_sha256": request_sha256(req),
           "params": params, "meta": meta, "retry_errors": res.get("retry_errors") or [],
           "raw": res.get("raw")}
    for k in ("http_status", "refusal"):
        if res.get(k) is not None:
            rec[k] = res[k]
    return rec


class Progress:
    def __init__(self, total: int | None, every_s: float, stream=sys.stderr):
        self.total, self.every, self.stream = total, every_s, stream
        self.t0 = time.monotonic()
        self.n = self.ok = self.trunc = self.failed = 0
        self.prompt_toks = self.gen_toks = 0
        self.skipped = 0
        self._last = self.t0

    def add(self, rec: dict) -> None:
        self.n += 1
        st = rec["status"]
        self.ok += st == "ok"
        self.trunc += st == "truncated"
        self.failed += st == "failed"
        u = rec.get("usage") or {}
        self.prompt_toks += u.get("prompt_tokens") or 0
        self.gen_toks += u.get("completion_tokens") or 0
        if self.every and time.monotonic() - self._last >= self.every:
            self.print()

    def print(self) -> None:
        self._last = time.monotonic()
        dt = max(1e-9, self._last - self.t0)
        tot = f"/{self.total}" if self.total is not None else ""
        print(f"[{dt:7.0f}s] {self.n}{tot} done (ok {self.ok}, truncated {self.trunc}, failed {self.failed}); "
              f"{self.n / dt:.2f} req/s, {self.gen_toks / dt:.0f} gen tok/s, {self.prompt_toks / dt:.0f} in tok/s",
              file=self.stream, flush=True)


async def execute(cfg: EndpointConfig, requests: Iterable[dict], sink: Callable[[dict], None],
                  done: dict[str, dict] | None = None, *, progress_s: float = 30.0, total: int | None = None,
                  http_client=None) -> dict:
    """Run every request that is not done; `sink` receives each result record. Returns counts
    and the wall-clock time of the session.

    Requests whose latest record is ok/truncated are skipped, but only if the request is
    unchanged (same content hash); a changed request under a done id, or a duplicate id, aborts
    the run (StoreError / RequestError)."""
    done = done or {}
    conc = int(cfg.client["concurrency"])
    headers = CL.auth_headers(cfg)
    queue: asyncio.Queue = asyncio.Queue(maxsize=2 * conc)
    prog = Progress(total, progress_s)
    seen: set[str] = set()
    own_client = http_client is None
    http = http_client or CL.make_client(cfg)

    async def produce():
        for r in requests:
            rid = r["id"]
            if rid in seen:
                raise RequestError(f"duplicate request id {rid!r}")
            seen.add(rid)
            prev = done.get(rid)
            if prev is not None and prev.get("status") in DONE:
                if prev.get("request_sha256") != request_sha256(r):
                    raise StoreError(f"request {rid!r} differs from the one already answered in this output "
                                     "directory; use a new output directory for a changed request set")
                prog.skipped += 1
                continue
            await queue.put(r)
        for _ in range(conc):
            await queue.put(None)

    async def work():
        while True:
            r = await queue.get()
            if r is None:
                return
            started = now_iso()
            body = None
            try:
                body = cfg.build_body(r)
                res = await CL.complete(http, cfg, body, headers)
            except ConfigError as e:
                res = {"status": "failed", "output": None, "error": f"invalid request: {e}"}
            except asyncio.CancelledError:
                raise
            except Exception as e:      # never lose a request silently: record the failure
                res = {"status": "failed", "output": None, "error": f"{type(e).__name__}: {e}"}
            rec = make_record(cfg, r, body, res, started)
            sink(rec)
            prog.add(rec)

    t0 = time.monotonic()
    tasks = [asyncio.ensure_future(produce())] + [asyncio.ensure_future(work()) for _ in range(conc)]
    try:
        pending = set(tasks)
        while pending:
            finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
            for t in finished:
                if t.exception() is not None:
                    raise t.exception()
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if own_client:
            await http.aclose()
    wall = time.monotonic() - t0
    if progress_s:
        prog.print()
    return {"sent": prog.n, "ok": prog.ok, "truncated": prog.trunc, "failed": prog.failed,
            "skipped_done": prog.skipped, "wall_s": round(wall, 3)}


# ----------------------------------------------------------------------------- statistics

def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))
    return xs[i]


def throughput(records: list[dict], wall_s: float) -> dict:
    """Throughput of records finished within `wall_s` seconds of elapsed wall-clock time (not
    the sum of request durations)."""
    ok = [r for r in records if r["status"] in DONE]
    us = [r.get("usage") or {} for r in records]
    gen = sum(u.get("completion_tokens") or 0 for u in us)
    inp = sum(u.get("prompt_tokens") or 0 for u in us)
    lat = [r["latency_s"] for r in ok if r.get("latency_s") is not None]
    reas = [u.get("reasoning_tokens") for u in us if u.get("reasoning_tokens") is not None]
    out = {"requests": len(records), "ok": sum(r["status"] == "ok" for r in records),
           "truncated": sum(r["status"] == "truncated" for r in records),
           "failed": sum(r["status"] == "failed" for r in records),
           "timeouts": sum("Timeout" in (r.get("error") or "") for r in records),
           "retried": sum((r.get("attempts") or 1) > 1 for r in records),
           "wall_s": round(wall_s, 3),
           # completed = ok + truncated; ok = finished without hitting the output limit
           "completed_per_s": round(len(ok) / wall_s, 3) if wall_s else None,
           "ok_per_s": round(sum(r["status"] == "ok" for r in records) / wall_s, 3) if wall_s else None,
           "gen_tokens_per_s": round(gen / wall_s, 1) if wall_s else None,
           "input_tokens_per_s": round(inp / wall_s, 1) if wall_s else None,
           "input_tokens": inp, "gen_tokens": gen,
           "input_tokens_mean": round(inp / len(records), 1) if records else None,
           "gen_tokens_mean": round(gen / len(records), 1) if records else None,
           "latency_s_median": round(statistics.median(lat), 3) if lat else None,
           "latency_s_p95": round(_pct(lat, 0.95), 3) if lat else None}
    if reas:
        out["reasoning_tokens"] = sum(reas)
    cost = [u.get("cost") for u in us if u.get("cost") is not None]
    if cost:
        out["cost"] = round(sum(cost), 6)
    return out
