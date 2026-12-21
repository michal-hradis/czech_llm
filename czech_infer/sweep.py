"""Client-concurrency sweep against a running vLLM server (throughput evaluation of #5).

For each concurrency the same measured requests are run with the same config, after a warm-up
on a disjoint set of requests, and (if the server allows it) a prefix-cache reset, so that cache
conditions are comparable. Throughput is measured over elapsed wall-clock time. While a run is
in progress the server's Prometheus metrics (running / waiting requests, KV-cache usage,
preemptions, token counters) and `nvidia-smi` are sampled every second.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import httpx

from . import client as CL
from .config import EndpointConfig
from .runner import execute, throughput

GAUGES = {"running": ("vllm:num_requests_running",), "waiting": ("vllm:num_requests_waiting",),
          "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")}
COUNTERS = {"preemptions": ("vllm:num_preemptions_total",),
            "prompt_tokens": ("vllm:prompt_tokens_total",),
            "generation_tokens": ("vllm:generation_tokens_total",),
            "prefix_cache_queries": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
            "prefix_cache_hits": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")}
LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+eE0-9.naNinf]+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum of every metric over its label sets."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = LINE.match(line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def _pick(metrics: dict[str, float], names: tuple[str, ...]) -> float | None:
    for n in names:
        if n in metrics:
            return metrics[n]
    return None


def server_root(cfg: EndpointConfig) -> str:
    return re.sub(r"/v1/?$", "", cfg.base_url)


def gpu_snapshot() -> list[dict] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            try:
                rows.append({"index": int(parts[0]), "util": float(parts[1]), "mem_used_mib": float(parts[2]),
                             "mem_total_mib": float(parts[3])})
            except ValueError:
                pass
    return rows


class Sampler:
    def __init__(self, http: httpx.AsyncClient, metrics_url: str | None, every_s: float = 1.0):
        self.http, self.url, self.every = http, metrics_url, every_s
        self.samples: list[dict] = []
        self.gpu: list[list[dict]] = []

    async def snapshot(self) -> dict | None:
        if not self.url:
            return None
        try:
            r = await self.http.get(self.url, timeout=5)
            return parse_prometheus(r.text) if r.status_code == 200 else None
        except httpx.HTTPError:
            return None

    async def loop(self):
        while True:
            m = await self.snapshot()
            if m is not None:
                self.samples.append(m)
            g = await asyncio.to_thread(gpu_snapshot)
            if g:
                self.gpu.append(g)
            await asyncio.sleep(self.every)

    def summary(self, before: dict | None, after: dict | None, gpu_index: int | None) -> dict:
        out: dict = {}
        for k, names in GAUGES.items():
            vals = [v for v in (_pick(s, names) for s in self.samples) if v is not None]
            if vals:
                out[f"{k}_mean"] = round(statistics.fmean(vals), 3)
                out[f"{k}_max"] = round(max(vals), 3)
        if before and after:
            for k, names in COUNTERS.items():
                a, b = _pick(before, names), _pick(after, names)
                if a is not None and b is not None:
                    out[f"{k}_delta"] = b - a
        if self.gpu:
            by: dict[int, list[float]] = {}
            for snap in self.gpu:
                for g in snap:
                    by.setdefault(g["index"], []).append(g["util"])
            out["gpu_util_mean"] = {i: round(statistics.fmean(v), 1) for i, v in sorted(by.items())}
            if gpu_index is not None and gpu_index in by:
                out["assigned_gpu_util_mean"] = round(statistics.fmean(by[gpu_index]), 1)
        return out


async def _reset_prefix_cache(http: httpx.AsyncClient, root: str, headers: dict) -> bool:
    try:
        r = await http.post(f"{root}/reset_prefix_cache", headers=headers, timeout=30)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


async def run_sweep(cfg: EndpointConfig, measured: list[dict], warmup: list[dict], concurrencies: list[int],
                    out_dir: Path, *, metrics: bool = True, reset_cache: bool = True,
                    gpu_index: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    root = server_root(cfg)
    headers = CL.auth_headers(cfg)
    runs = []
    async with httpx.AsyncClient() as aux:
        for c in concurrencies:
            ccfg = copy.deepcopy(cfg)
            ccfg.client["concurrency"] = c
            if warmup:
                await execute(ccfg, warmup, lambda r: None, progress_s=0)
            reset = await _reset_prefix_cache(aux, root, headers) if reset_cache else None
            sampler = Sampler(aux, f"{root}/metrics" if metrics else None)
            before = await sampler.snapshot()
            recs: list[dict] = []
            stask = asyncio.ensure_future(sampler.loop())
            t0 = time.monotonic()
            try:
                info = await execute(ccfg, measured, recs.append, progress_s=0)
            finally:
                wall = time.monotonic() - t0
                stask.cancel()
                await asyncio.gather(stask, return_exceptions=True)
            after = await sampler.snapshot()
            with open(out_dir / f"c{c}.jsonl", "w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps({k: v for k, v in r.items() if k != "raw"}, ensure_ascii=False) + "\n")
            row = {"concurrency": c, **throughput(recs, wall), "prefix_cache_reset": reset,
                   "server": sampler.summary(before, after, gpu_index)}
            runs.append(row)
            print(f"concurrency {c}: {row['completed_per_s']} completed/s ({row['ok_per_s']} ok/s), {row['gen_tokens_per_s']} gen tok/s, "
                  f"p50 {row['latency_s_median']} s, failed {row['failed']}, truncated {row['truncated']}, "
                  f"preemptions {row['server'].get('preemptions_delta')}", flush=True)
    result = {"model": cfg.model, "endpoint": cfg.base_url, "settings": cfg.settings(),
              "measured_requests": len(measured), "warmup_requests": len(warmup), "runs": runs}
    (out_dir / "sweep.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out_dir / "sweep.md").write_text(sweep_table(result), encoding="utf-8")
    return result


def sweep_table(result: dict) -> str:
    head = ["concurrency", "wall s", "completed/s", "ok/s", "gen tok/s", "in tok/s", "p50 s", "p95 s", "failed",
            "truncated", "running mean", "waiting mean", "KV max", "preempt.", "GPU util"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in result["runs"]:
        s = r["server"]
        cells = [r["concurrency"], r["wall_s"], r["completed_per_s"], r["ok_per_s"], r["gen_tokens_per_s"], r["input_tokens_per_s"],
                 r["latency_s_median"], r["latency_s_p95"], r["failed"], r["truncated"], s.get("running_mean"),
                 s.get("waiting_mean"), s.get("kv_cache_usage_max"), s.get("preemptions_delta"),
                 s.get("assigned_gpu_util_mean")]
        lines.append("| " + " | ".join("" if c is None else str(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"
