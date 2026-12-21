"""Endpoint configuration: loading, strict validation, fingerprint, and the request body.

A config names one model on one OpenAI-compatible endpoint (local vLLM, OpenRouter, or another
OpenAI-compatible API) with its generation settings. See docs/inference.md and
configs/inference/*.yaml. Unknown keys and options that the chosen provider does not support are
errors: the runner never drops or changes a requested setting silently.

What changes the outputs (model, decoding, reasoning, template options, provider routing ...) is
hashed into the *fingerprint*. Results of one output directory must share a fingerprint, so a run
can be resumed or sharded across replicas (other base URLs, concurrency, timeouts) but never mixed
with a run of other settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROVIDERS = ("vllm", "openrouter", "openai")

# generation settings: name -> providers that accept it as a top-level chat-completions parameter
GENERATION_KEYS: dict[str, tuple[str, ...]] = {
    "temperature": PROVIDERS,
    "top_p": PROVIDERS,
    "seed": PROVIDERS,
    "stop": PROVIDERS,
    "presence_penalty": PROVIDERS,
    "frequency_penalty": PROVIDERS,
    "top_k": ("vllm", "openrouter"),
    "min_p": ("vllm", "openrouter"),
    "repetition_penalty": ("vllm", "openrouter"),
}
# how the output limit is chosen: "request" (the request's max_output_tokens), or a fixed int
MAX_TOKENS_KEYS = ("max_tokens", "extra_max_tokens")

# request fields that are generation parameters; all other fields except id/messages are metadata
REQUEST_PARAM_KEYS = ("temperature", "top_p", "seed", "stop", "response_format")

TOP_KEYS = {"name", "provider", "base_url", "api_key_env", "model", "model_revision", "generation",
            "reasoning", "chat_template_kwargs", "response_format", "extra_body", "request_params",
            "strip_think", "require_model_match", "client", "drop_params"}
CLIENT_DEFAULTS = {"concurrency": 32, "timeout_s": 600.0, "connect_timeout_s": 30.0, "max_retries": 6,
                   "backoff_initial_s": 2.0, "backoff_max_s": 120.0}
DEFAULT_KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY", "vllm": None}
OPENROUTER_REASONING_KEYS = {"effort", "max_tokens", "exclude", "enabled"}


# parameters checked against a model's `supported_parameters` (OpenRouter GET /models)
CHECKED_PARAMS = set(GENERATION_KEYS) | {"response_format", "reasoning", "reasoning_effort", "max_tokens",
                                         "max_completion_tokens"}


class ConfigError(ValueError):
    pass


@dataclass
class EndpointConfig:
    provider: str
    base_url: str
    model: str
    name: str | None = None
    api_key_env: str | None = None
    model_revision: str | None = None
    generation: dict[str, Any] = field(default_factory=dict)
    reasoning: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    request_params: str = "allow"           # allow | error: may requests set temperature, ...?
    strip_think: bool = False               # split <think>...</think> out of the content
    require_model_match: bool = False       # fail requests answered by another model id
    drop_params: list[str] = field(default_factory=list)   # parameters never sent (unsupported by the model)
    client: dict[str, Any] = field(default_factory=lambda: dict(CLIENT_DEFAULTS))

    # ------------------------------------------------------------------ identity

    def settings(self) -> dict:
        """Everything that can change an output. Recorded in every result (`settings`) and hashed
        into the fingerprint; the judge protocol of #4 compares judge runs by it."""
        return {"provider": self.provider, "model": self.model, "model_revision": self.model_revision,
                "generation": self.generation, "reasoning": self.reasoning,
                "chat_template_kwargs": self.chat_template_kwargs, "response_format": self.response_format,
                "extra_body": self.extra_body, "request_params": self.request_params,
                "strip_think": self.strip_think, "drop_params": self.drop_params,
                "require_model_match": self.require_model_match}

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.settings(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

    @property
    def label(self) -> str:
        return self.name or self.model

    def api_key(self) -> str | None:
        """The key is read from the environment at call time; it is never stored in configs,
        results or logs."""
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ConfigError(f"environment variable {self.api_key_env} (api_key_env) is not set")
        return key

    # ------------------------------------------------------------------ request body

    def build_body(self, request: dict) -> dict:
        """The chat-completions body for one request. Request-level parameters (`temperature`,
        `response_format`, ... e.g. of judge requests) take precedence over the config defaults
        when `request_params: allow`; with `error`, a request that sets a different value is
        rejected. `max_output_tokens` of the request is the output budget unless
        generation.max_tokens fixes one; generation.extra_max_tokens is added (e.g. room for
        reasoning)."""
        body: dict[str, Any] = {"model": self.model, "messages": request["messages"]}
        for k in GENERATION_KEYS:
            if self.generation.get(k) is not None:
                body[k] = self.generation[k]
        if self.response_format is not None:
            body["response_format"] = self.response_format
        for k in REQUEST_PARAM_KEYS:
            if request.get(k) is None:
                continue
            if k in body and body[k] != request[k] and self.request_params == "error":
                raise ConfigError(f"request {request['id']}: {k}={request[k]!r} differs from the config "
                                  f"({body[k]!r}) and request_params is 'error'")
            if k != "response_format" and self.provider not in GENERATION_KEYS[k]:
                raise ConfigError(f"request {request['id']}: {k} is not supported by provider {self.provider}")
            body[k] = request[k]
        mt = self.generation.get("max_tokens", "request")
        limit = request.get("max_output_tokens") if mt == "request" else mt
        if limit is not None:
            limit = int(limit) + int(self.generation.get("extra_max_tokens") or 0)
            body["max_completion_tokens" if self.provider == "openai" else "max_tokens"] = limit
        if self.reasoning:
            if self.provider == "openrouter":
                body["reasoning"] = self.reasoning
            else:
                body["reasoning_effort"] = self.reasoning["effort"]
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        for k, v in self.extra_body.items():
            body[k] = v
        for k in self.drop_params:          # explicit and recorded in the settings, never silent
            body.pop(k, None)
        return body

    def sent_params(self, body: dict) -> set[str]:
        """The generation parameters of a body, by the names OpenRouter lists in a model's
        `supported_parameters`."""
        return {k for k in body if k in CHECKED_PARAMS}


def _check_keys(d: dict, allowed, where: str) -> None:
    bad = sorted(set(d) - set(allowed))
    if bad:
        raise ConfigError(f"{where}: unknown key(s) {bad}; allowed: {sorted(allowed)}")


def from_dict(d: dict, overrides: dict | None = None) -> EndpointConfig:
    d = copy.deepcopy(d)
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        if k in CLIENT_DEFAULTS:
            d.setdefault("client", {})[k] = v
        else:
            d[k] = v
    _check_keys(d, TOP_KEYS, "config")
    for req in ("provider", "base_url", "model"):
        if not d.get(req):
            raise ConfigError(f"config: {req!r} is required")
    prov = d["provider"]
    if prov not in PROVIDERS:
        raise ConfigError(f"config: provider must be one of {PROVIDERS} (got {prov!r})")
    gen = d.get("generation") or {}
    _check_keys(gen, set(GENERATION_KEYS) | set(MAX_TOKENS_KEYS), "generation")
    for k in GENERATION_KEYS:
        if gen.get(k) is not None and prov not in GENERATION_KEYS[k]:
            raise ConfigError(f"generation.{k} is not supported by provider {prov}; remove it "
                              f"(or pass it explicitly in extra_body if the endpoint accepts it)")
    mt = gen.get("max_tokens", "request")
    if mt != "request" and not (isinstance(mt, int) and mt > 0):
        raise ConfigError("generation.max_tokens must be 'request' or a positive integer")
    reasoning = d.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            raise ConfigError("reasoning must be a mapping")
        if prov == "openrouter":
            _check_keys(reasoning, OPENROUTER_REASONING_KEYS, "reasoning (openrouter)")
        else:
            # vLLM and OpenAI take only a reasoning effort (vLLM: for models whose template uses it,
            # e.g. gpt-oss; Qwen-style thinking is switched with chat_template_kwargs instead)
            _check_keys(reasoning, {"effort"}, f"reasoning ({prov})")
            if "effort" not in reasoning:
                raise ConfigError(f"reasoning ({prov}) needs 'effort'")
    if d.get("chat_template_kwargs") and prov != "vllm":
        raise ConfigError(f"chat_template_kwargs is a vLLM option; provider {prov} does not support it")
    if d.get("request_params", "allow") not in ("allow", "error"):
        raise ConfigError("request_params must be 'allow' or 'error'")
    client = dict(CLIENT_DEFAULTS)
    cl = d.get("client") or {}
    _check_keys(cl, CLIENT_DEFAULTS, "client")
    client.update(cl)
    if int(client["concurrency"]) < 1:
        raise ConfigError("client.concurrency must be >= 1")
    drop = d.get("drop_params") or []
    if not isinstance(drop, list) or not all(isinstance(x, str) for x in drop):
        raise ConfigError("drop_params must be a list of parameter names")
    if {"model", "messages"} & set(drop):
        raise ConfigError("drop_params cannot remove model or messages")
    extra = d.get("extra_body") or {}
    reserved = {"model", "messages", "max_tokens", "max_completion_tokens", "stream", "n",
                "reasoning", "reasoning_effort", "chat_template_kwargs", "response_format"} | set(GENERATION_KEYS)
    clash = sorted(set(extra) & reserved)
    if clash:
        raise ConfigError(f"extra_body must not set {clash}: use the dedicated config keys")
    return EndpointConfig(
        provider=prov, base_url=d["base_url"].rstrip("/"), model=d["model"], name=d.get("name"),
        api_key_env=d.get("api_key_env", DEFAULT_KEY_ENV[prov]), model_revision=d.get("model_revision"),
        generation=gen, reasoning=reasoning, chat_template_kwargs=d.get("chat_template_kwargs"),
        response_format=d.get("response_format"), extra_body=extra,
        request_params=d.get("request_params", "allow"), strip_think=bool(d.get("strip_think", False)),
        require_model_match=bool(d.get("require_model_match", False)), drop_params=drop, client=client)


def load_config(path: str | Path, overrides: dict | None = None) -> EndpointConfig:
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    if not isinstance(d, dict):
        raise ConfigError(f"{path}: not a mapping")
    if any(k.lower() in ("api_key", "key", "token") for k in d):
        raise ConfigError(f"{path}: never put credentials in a config; name an environment variable in api_key_env")
    return from_dict(d, overrides)
