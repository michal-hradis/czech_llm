"""One chat-completions call with retries, and parsing of the response.

`parse_response` is pure: it separates the final answer from reasoning (vLLM `reasoning_content`
or `reasoning`, OpenRouter `reasoning`, or `<think>` tags left in the content), normalizes token
usage and cost, and classifies the outcome:

* `ok`: the model finished (`stop`, ...);
* `truncated`: the output limit was hit (`finish_reason: length`). The partial answer is kept as
  the output, flagged, and scored as it is; if the limit was reached before any final answer
  (e.g. during reasoning), the output is null with an error;
* `failed`: an HTTP or transport error, an error object in the response, a response without a
  choice, a refusal finish reason, or another model than requested (with require_model_match).

Transient failures (timeouts, connection errors, 408/409/425/429/5xx, errors reported inside a
200 response) are retried with exponential backoff and jitter, honouring Retry-After. Other
client errors (400, 401, 403, 404, 422: e.g. an option the endpoint does not support) fail at
once with the endpoint's message, so they are visible instead of silently ignored.
"""

from __future__ import annotations

import asyncio
import random
import re
import time
from typing import Any

import httpx

from .config import EndpointConfig

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
FINISHED = {"stop", "eos", "end_turn", "tool_calls", "function_call", None}
THINK_RE = re.compile(r"^\s*(?:<think>)?(.*?)</think>\s*(.*)$", re.S)


class RetryableError(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


def _text(content: Any) -> str | None:
    """Message content as text: a string, or the text parts of a list of content parts."""
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return str(content)


def split_think(content: str | None) -> tuple[str | None, str | None]:
    """(answer, reasoning) from content that may contain a <think>...</think> block (a model
    served without a reasoning parser). An unterminated <think> means that no answer was given."""
    if content is None:
        return None, None
    m = THINK_RE.match(content)
    if m and ("</think>" in content):
        return m.group(2), m.group(1).strip()
    if content.lstrip().startswith("<think>"):
        return None, content.lstrip()[len("<think>"):].strip()
    return content, None


def normalize_usage(u: dict | None) -> dict | None:
    if not u:
        return None
    out = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
           "total_tokens": u.get("total_tokens")}
    det = u.get("completion_tokens_details") or {}
    rt = det.get("reasoning_tokens", u.get("reasoning_tokens"))
    if rt is not None:
        out["reasoning_tokens"] = rt
    pdet = u.get("prompt_tokens_details") or {}
    if pdet.get("cached_tokens") is not None:
        out["cached_tokens"] = pdet["cached_tokens"]
    if u.get("cost") is not None:             # OpenRouter: actual cost in credits (USD)
        out["cost"] = u["cost"]
    return out


def parse_response(resp: dict, cfg: EndpointConfig) -> dict:
    """The result fields of one response (without timing). Raises RetryableError for an error
    reported inside the response or a response without choices."""
    if resp.get("error"):
        err = resp["error"]
        raise RetryableError(f"error in response: {err.get('message', err) if isinstance(err, dict) else err}")
    choices = resp.get("choices") or []
    if not choices:
        raise RetryableError("response has no choices")
    ch = choices[0]
    if ch.get("error"):
        raise RetryableError(f"error in choice: {ch['error']}")
    msg = ch.get("message") or {}
    content = _text(msg.get("content"))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if cfg.strip_think and content is not None:
        content, think = split_think(content)
        if think:
            reasoning = (reasoning + "\n" + think) if reasoning else think
    if reasoning and content:
        # the line breaks after </think> separate the reasoning from the answer in the chat format
        # (Qwen: "</think>\n\n"); a server's reasoning parser leaves them at the start of the answer
        content = content.lstrip("\r\n")
    finish = ch.get("finish_reason")
    out: dict[str, Any] = {"output": content, "reasoning": reasoning or None, "finish_reason": finish,
                           "usage": normalize_usage(resp.get("usage")), "response_model": resp.get("model"),
                           "upstream_provider": resp.get("provider"), "response_id": resp.get("id"),
                           "system_fingerprint": resp.get("system_fingerprint"),
                           "status": "ok", "error": None}
    if msg.get("refusal"):
        out["refusal"] = msg["refusal"]
    if finish == "length":
        out["status"] = "truncated"
        if not content:
            out["output"] = None
            out["error"] = "output limit reached before a final answer (finish_reason=length)"
    elif finish not in FINISHED:
        out["status"] = "failed"
        out["error"] = f"finish_reason={finish}"
    if out["status"] != "failed" and out["output"] is None and finish != "length":
        out["status"] = "failed"
        out["error"] = "no content in the response"
    out["model_mismatch"] = bool(out["response_model"]) and out["response_model"] != cfg.model
    if out["model_mismatch"] and cfg.require_model_match:
        out["status"] = "failed"
        out["error"] = f"answered by {out['response_model']!r}, not the requested {cfg.model!r}"
    if out["status"] == "failed":
        out["output"] = None                # a failed request has no answer; `raw` keeps the response
    return out


def _retry_after(r: httpx.Response) -> float | None:
    v = r.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


async def complete(client: httpx.AsyncClient, cfg: EndpointConfig, body: dict, headers: dict) -> dict:
    """Send one request with retries. Returns the parsed result fields plus `raw`, `attempts`,
    `latency_s` (the successful attempt) and `elapsed_s` (all attempts and backoff)."""
    cl = cfg.client
    t_start = time.monotonic()
    attempts = 0
    errors: list[str] = []
    while True:
        attempts += 1
        t0 = time.monotonic()
        try:
            r = await client.post(f"{cfg.base_url}/chat/completions", json=body, headers=headers)
            latency = time.monotonic() - t0
            if r.status_code in RETRY_STATUS or r.status_code >= 520:
                raise RetryableError(f"HTTP {r.status_code}: {r.text[:500]}", _retry_after(r))
            if r.status_code >= 400:
                return {"status": "failed", "output": None, "error": f"HTTP {r.status_code}: {r.text[:2000]}",
                        "http_status": r.status_code, "attempts": attempts, "latency_s": latency,
                        "elapsed_s": time.monotonic() - t_start, "raw": None, "retry_errors": errors}
            try:
                raw = r.json()
            except ValueError:
                raise RetryableError(f"invalid JSON response: {r.text[:300]}")
            res = parse_response(raw, cfg)
            res.update({"raw": raw, "attempts": attempts, "latency_s": latency,
                        "elapsed_s": time.monotonic() - t_start, "retry_errors": errors})
            return res
        except (RetryableError, httpx.TimeoutException, httpx.TransportError) as e:
            msg = f"{type(e).__name__}: {e}" if not isinstance(e, RetryableError) else str(e)
            errors.append(msg[:300])
            if attempts > int(cl["max_retries"]):
                return {"status": "failed", "output": None, "error": f"after {attempts} attempts: {msg}",
                        "attempts": attempts, "latency_s": time.monotonic() - t0,
                        "elapsed_s": time.monotonic() - t_start, "raw": None, "retry_errors": errors}
            delay = min(float(cl["backoff_max_s"]), float(cl["backoff_initial_s"]) * 2 ** (attempts - 1))
            delay *= 0.5 + random.random()
            ra = getattr(e, "retry_after", None)
            if ra is not None:
                delay = max(delay, ra)
            await asyncio.sleep(delay)


def make_client(cfg: EndpointConfig) -> httpx.AsyncClient:
    """One shared client per endpoint, with a connection pool as large as the concurrency."""
    n = int(cfg.client["concurrency"])
    return httpx.AsyncClient(
        timeout=httpx.Timeout(float(cfg.client["timeout_s"]), connect=float(cfg.client["connect_timeout_s"])),
        limits=httpx.Limits(max_connections=n, max_keepalive_connections=n))


def auth_headers(cfg: EndpointConfig) -> dict:
    key = cfg.api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}
