"""Inference runner (#5): config, response parsing, retries, resume, and the benchmark round trip.

Every endpoint is mocked with httpx.MockTransport: no GPU, server or paid API is needed.
"""

import asyncio
import json

import httpx
import pytest

from czech_infer import cli as ICLI
from czech_infer import client as CL
from czech_infer.config import ConfigError, from_dict
from czech_infer.runner import RequestError, execute, in_shard, select, throughput
from czech_infer.store import RunStore, StoreError, read_results

from test_bench import SPEC, _summary_answer, built, docs  # noqa: F401  (fixtures)

VLLM = {"provider": "vllm", "base_url": "http://127.0.0.1:8015/v1", "model": "test/model",
        "generation": {"temperature": 0.0, "seed": 0},
        "client": {"concurrency": 4, "max_retries": 3, "backoff_initial_s": 0.001, "backoff_max_s": 0.002}}


def cfg(**kw):
    d = json.loads(json.dumps(VLLM))
    d.update(kw)
    return from_dict(d)


def chat(content, finish="stop", model="test/model", usage=None, **msg):
    return {"id": "cmpl-1", "model": model, "choices": [{"index": 0, "finish_reason": finish,
                                                         "message": {"role": "assistant", "content": content, **msg}}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def req(i, text="Ahoj", **kw):
    return {"id": f"r{i}", "messages": [{"role": "user", "content": f"{text} {i}"}], "max_output_tokens": 64, **kw}


def mock_client(handler, conc=4):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler),
                             limits=httpx.Limits(max_connections=conc))


def run(c, reqs, handler, done=None, sink=None):
    out = []

    async def go():
        async with mock_client(handler, int(c.client["concurrency"])) as http:
            return await execute(c, reqs, sink or out.append, done, progress_s=0, http_client=http)
    info = asyncio.run(go())
    return info, out


# ----------------------------------------------------------------------------- config

def test_config_validation_rejects_unsupported_options():
    with pytest.raises(ConfigError, match="unknown key"):
        cfg(temprature=0)
    with pytest.raises(ConfigError, match="not supported by provider openai"):
        from_dict({**VLLM, "provider": "openai", "generation": {"top_k": 20}})
    with pytest.raises(ConfigError, match="vLLM option"):
        from_dict({**VLLM, "provider": "openrouter", "chat_template_kwargs": {"enable_thinking": False}})
    with pytest.raises(ConfigError, match="needs 'effort'|unknown key"):
        cfg(reasoning={"max_tokens": 100})
    with pytest.raises(ConfigError, match="extra_body must not set"):
        cfg(extra_body={"temperature": 1.0})
    with pytest.raises(ConfigError, match="max_tokens"):
        cfg(generation={"max_tokens": "lots"})


def test_credentials_never_in_config(tmp_path, monkeypatch):
    from czech_infer.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("provider: openrouter\nbase_url: https://openrouter.ai/api/v1\nmodel: x/y\napi_key: sk-123\n")
    with pytest.raises(ConfigError, match="credentials"):
        load_config(p)
    c = from_dict({"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "model": "x/y"})
    assert c.api_key_env == "OPENROUTER_API_KEY"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="not set"):
        c.api_key()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret")
    assert "sk-secret" not in json.dumps(c.settings())


def test_fingerprint_covers_outputs_not_transport():
    a = cfg()
    assert a.fingerprint() == cfg(base_url="http://127.0.0.1:9999/v1", client={"concurrency": 64}).fingerprint()
    assert a.fingerprint() != cfg(generation={"temperature": 0.7}).fingerprint()
    assert a.fingerprint() != cfg(model="other").fingerprint()
    assert a.fingerprint() != cfg(chat_template_kwargs={"enable_thinking": True}).fingerprint()


def test_request_body_precedence_and_budget():
    c = cfg(generation={"temperature": 0.7, "extra_max_tokens": 100}, chat_template_kwargs={"enable_thinking": False})
    b = c.build_body(req(1, temperature=0.0, response_format={"type": "json_object"}))
    assert b["temperature"] == 0.0 and b["response_format"] == {"type": "json_object"}
    assert b["max_tokens"] == 164 and b["chat_template_kwargs"] == {"enable_thinking": False}
    strict = cfg(generation={"temperature": 0.7}, request_params="error")
    with pytest.raises(ConfigError, match="differs from the config"):
        strict.build_body(req(1, temperature=0.0))
    fixed = cfg(generation={"max_tokens": 1000})
    assert fixed.build_body(req(1))["max_tokens"] == 1000
    oa = from_dict({**VLLM, "provider": "openai", "reasoning": {"effort": "low"}})
    b = oa.build_body(req(1))
    assert b["max_completion_tokens"] == 64 and "max_tokens" not in b and b["reasoning_effort"] == "low"
    orr = from_dict({**VLLM, "provider": "openrouter", "reasoning": {"effort": "high", "exclude": False},
                     "extra_body": {"provider": {"require_parameters": True, "allow_fallbacks": False}}})
    b = orr.build_body(req(1))
    assert b["reasoning"] == {"effort": "high", "exclude": False} and b["provider"]["require_parameters"]


# ----------------------------------------------------------------------------- response parsing

def test_parse_plain_and_vllm_reasoning():
    c = cfg()
    r = CL.parse_response(chat("Odpověď", reasoning_content="nejdřív přemýšlím"), c)
    assert r["status"] == "ok" and r["output"] == "Odpověď" and r["reasoning"] == "nejdřív přemýšlím"
    r = CL.parse_response(chat("", usage=None), c)
    assert r["status"] == "ok" and r["output"] == ""


def test_separator_after_reasoning_is_not_part_of_the_answer():
    c = cfg()
    r = CL.parse_response(chat("\n\nosoba: Karel\n  odsazený řádek", reasoning_content="úvaha"), c)
    assert r["output"] == "osoba: Karel\n  odsazený řádek"
    assert CL.parse_response(chat("\nbez úvahy"), c)["output"] == "\nbez úvahy"   # no reasoning: verbatim


def test_reparse_applies_the_current_parser_to_stored_responses(tmp_path, monkeypatch):
    c = cfg()
    store = RunStore(tmp_path / "run")
    done = store.open(c.settings(), c.fingerprint(), {})
    old = {"id": "r1", "status": "ok", "output": "\n\nA", "reasoning": "úvaha", "raw": chat("\n\nA", reasoning_content="úvaha")}
    store.write(old)
    store.write({"id": "r2", "status": "failed", "output": None, "error": "HTTP 400", "raw": None})
    store.close({})
    p = tmp_path / "c.yaml"
    p.write_text(json.dumps(VLLM))
    ICLI.main(["reparse", str(tmp_path / "run"), "--config", str(p), "--note", "test"])
    latest = read_results(tmp_path / "run" / "results.jsonl")
    assert latest["r1"]["output"] == "A" and latest["r1"]["reasoning"] == "úvaha"
    assert latest["r2"] == {"id": "r2", "status": "failed", "output": None, "error": "HTTP 400", "raw": None}
    meta = json.loads((tmp_path / "run" / "run.json").read_text())
    assert meta["reparses"][0]["changed"] == 1 and (tmp_path / "run" / meta["reparses"][0]["backup"]).exists()
    other = tmp_path / "o.yaml"
    other.write_text(json.dumps({**VLLM, "model": "other/model"}))
    with pytest.raises(SystemExit, match="not a run of"):
        ICLI.main(["reparse", str(tmp_path / "run"), "--config", str(other)])


def test_parse_openrouter_reasoning_usage_and_cost():
    usage = {"prompt_tokens": 100, "completion_tokens": 300, "total_tokens": 400, "cost": 0.0123,
             "completion_tokens_details": {"reasoning_tokens": 250}, "prompt_tokens_details": {"cached_tokens": 64}}
    resp = chat([{"type": "text", "text": "{\"a\": "}, {"type": "text", "text": "1}"}], usage=usage,
                reasoning="thinking...", model="x/y")
    resp["provider"] = "SomeHost"
    r = CL.parse_response(resp, from_dict({**VLLM, "provider": "openrouter", "model": "x/y"}))
    assert r["output"] == '{"a": 1}' and r["reasoning"] == "thinking..."
    assert r["usage"] == {"prompt_tokens": 100, "completion_tokens": 300, "total_tokens": 400,
                          "reasoning_tokens": 250, "cached_tokens": 64, "cost": 0.0123}
    assert r["upstream_provider"] == "SomeHost" and not r["model_mismatch"]


def test_parse_truncated_outputs():
    c = cfg()
    r = CL.parse_response(chat("Částečná odpo", finish="length"), c)
    assert r["status"] == "truncated" and r["output"] == "Částečná odpo" and r["error"] is None
    r = CL.parse_response(chat(None, finish="length", reasoning_content="dlouhé přemýšlení"), c)
    assert r["status"] == "truncated" and r["output"] is None and "before a final answer" in r["error"]
    r = CL.parse_response(chat(None, finish="content_filter"), c)
    assert r["status"] == "failed" and "content_filter" in r["error"]


@pytest.mark.parametrize("content,answer,reasoning", [
    ("<think>úvaha</think>\n\nVýsledek", "Výsledek", "úvaha"),
    ("úvaha bez otevírací značky</think>Výsledek", "Výsledek", "úvaha bez otevírací značky"),
    ("<think>nedokončená úvaha", None, "nedokončená úvaha"),
    ("Jen odpověď", "Jen odpověď", None),
])
def test_think_tags_are_split_from_the_answer(content, answer, reasoning):
    assert CL.split_think(content) == (answer, reasoning)
    r = CL.parse_response(chat(content, finish="length" if answer is None else "stop"), cfg(strip_think=True))
    assert r["output"] == answer and r["reasoning"] == reasoning
    # without strip_think the content is kept verbatim
    assert CL.parse_response(chat(content), cfg())["output"] == content


def test_model_mismatch_is_recorded_or_fails():
    r = CL.parse_response(chat("x", model="other/model"), cfg())
    assert r["status"] == "ok" and r["model_mismatch"]
    r = CL.parse_response(chat("x", model="other/model"), cfg(require_model_match=True))
    assert r["status"] == "failed" and "other/model" in r["error"]


def test_error_inside_200_response_is_retryable():
    with pytest.raises(CL.RetryableError):
        CL.parse_response({"error": {"message": "upstream overloaded", "code": 502}}, cfg())
    with pytest.raises(CL.RetryableError):
        CL.parse_response({"choices": []}, cfg())


# ----------------------------------------------------------------------------- retries

def test_retries_transient_errors_then_succeeds():
    calls = []

    def h(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, text="rate limited")
        if len(calls) == 2:
            raise httpx.ReadTimeout("slow")
        if len(calls) == 3:
            return httpx.Response(200, json={"error": {"message": "provider error"}})
        return httpx.Response(200, json=chat("OK"))
    info, recs = run(cfg(), [req(1)], h)
    assert recs[0]["status"] == "ok" and recs[0]["attempts"] == 4 and len(recs[0]["retry_errors"]) == 3


def test_client_errors_fail_at_once_and_retries_are_bounded():
    def bad(request):
        return httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}})
    _, recs = run(cfg(), [req(1)], bad)
    assert recs[0]["status"] == "failed" and recs[0]["attempts"] == 1 and "not supported" in recs[0]["error"]
    assert recs[0]["http_status"] == 400

    def down(request):
        return httpx.Response(503, text="unavailable")
    _, recs = run(cfg(), [req(1)], down)
    assert recs[0]["status"] == "failed" and recs[0]["attempts"] == 4 and "after 4 attempts" in recs[0]["error"]


def test_authorization_header_from_environment(monkeypatch):
    seen = {}

    def h(request):
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=chat("OK", model="x/y"))
    monkeypatch.setenv("TEST_KEY", "sk-abc")
    c = from_dict({**VLLM, "provider": "openrouter", "model": "x/y", "api_key_env": "TEST_KEY"})
    _, recs = run(c, [req(1)], h)
    assert seen["auth"] == "Bearer sk-abc" and seen["body"]["model"] == "x/y"
    assert "sk-abc" not in json.dumps(recs)


# ----------------------------------------------------------------------------- concurrency, resume

def test_bounded_concurrency_keeps_the_pool_full():
    state = {"now": 0, "max": 0}

    async def h(request):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return httpx.Response(200, json=chat("OK"))
    info, recs = run(cfg(client={"concurrency": 5}), [req(i) for i in range(40)], h)
    assert state["max"] == 5 and info["ok"] == 40
    assert sorted(r["id"] for r in recs) == sorted(f"r{i}" for i in range(40))


def test_resume_reruns_only_failed_and_missing(tmp_path):
    c = cfg()
    reqs = [req(i) for i in range(10)]
    sent = []

    def flaky(request):
        rid = json.loads(request.content)["messages"][0]["content"].split()[-1]
        sent.append(rid)
        if int(rid) % 3 == 0:
            return httpx.Response(400, text="bad")
        return httpx.Response(200, json=chat(f"out {rid}"))

    store = RunStore(tmp_path / "run")
    done = store.open(c.settings(), c.fingerprint(), {})
    info, _ = run(c, reqs[:8], flaky, done, sink=store.write)          # r8, r9 not started (interrupted)
    store.close(info)
    assert info == {**info, "ok": 5, "failed": 3}
    sent.clear()

    def good(request):
        rid = json.loads(request.content)["messages"][0]["content"].split()[-1]
        sent.append(rid)
        return httpx.Response(200, json=chat(f"out {rid}"))
    store = RunStore(tmp_path / "run")
    done = store.open(c.settings(), c.fingerprint(), {})
    info, _ = run(c, reqs, good, done, sink=store.write)
    store.close(info)
    assert sorted(sent, key=int) == ["0", "3", "6", "8", "9"] and info["skipped_done"] == 5
    latest = read_results(tmp_path / "run" / "results.jsonl")
    assert len(latest) == 10 and all(r["status"] == "ok" for r in latest.values())
    assert latest["r4"]["output"] == "out 4"
    lines = (tmp_path / "run" / "results.jsonl").read_text().splitlines()
    assert len(lines) == 13                     # 8 first-session records + 5 reruns; no duplicate successes


def test_store_refuses_other_settings_and_changed_requests(tmp_path):
    c = cfg()
    store = RunStore(tmp_path / "run")
    done = store.open(c.settings(), c.fingerprint(), {})
    info, _ = run(c, [req(1)], lambda r: httpx.Response(200, json=chat("A")), done, sink=store.write)
    store.close(info)
    other = cfg(generation={"temperature": 1.0})
    with pytest.raises(StoreError, match="other settings"):
        RunStore(tmp_path / "run").open(other.settings(), other.fingerprint(), {})
    store = RunStore(tmp_path / "run")
    done = store.open(c.settings(), c.fingerprint(), {})
    with pytest.raises(StoreError, match="differs"):
        run(c, [req(1, text="Jiný text")], lambda r: httpx.Response(200, json=chat("B")), done, sink=store.write)
    store.close()
    with pytest.raises(RequestError, match="duplicate"):
        run(c, [req(2), req(2)], lambda r: httpx.Response(200, json=chat("B")))


def test_store_lock_and_damaged_last_line(tmp_path):
    c = cfg()
    s1 = RunStore(tmp_path / "run")
    s1.open(c.settings(), c.fingerprint(), {})
    with pytest.raises(StoreError, match="in use"):
        RunStore(tmp_path / "run").open(c.settings(), c.fingerprint(), {})
    s1.write({"id": "r1", "status": "ok", "output": "x"})
    s1.close()
    with open(tmp_path / "run" / "results.jsonl", "a") as f:
        f.write('{"id": "r2", "status": "o')                         # interrupted write
    s2 = RunStore(tmp_path / "run")
    latest = s2.open(c.settings(), c.fingerprint(), {})
    assert set(latest) == {"r1"}
    s2.write({"id": "r2", "status": "ok", "output": "y"})
    s2.close()
    assert set(read_results(tmp_path / "run" / "results.jsonl")) == {"r1", "r2"}


def test_shards_are_disjoint_and_complete():
    ids = [f"case-{i}" for i in range(200)]
    parts = [{i for i in ids if in_shard(i, (k, 3))} for k in range(3)]
    assert set().union(*parts) == set(ids) and sum(map(len, parts)) == len(ids)
    reqs = [{"id": i, "task_id": "a" if n % 2 else "b"} for n, i in enumerate(ids)]
    assert [r["id"] for r in select(reqs, tasks={"a"}, limit=3)] == ["case-1", "case-3", "case-5"]


def test_throughput_uses_wall_clock():
    recs = [{"status": "ok", "latency_s": 2.0, "usage": {"prompt_tokens": 100, "completion_tokens": 50}}] * 4
    t = throughput(recs + [{"status": "failed", "error": "ReadTimeout: x", "latency_s": 9}], 4.0)
    assert t["completed_per_s"] == 1.0 and t["ok_per_s"] == 1.0 and t["gen_tokens_per_s"] == 50.0 and t["failed"] == 1 and t["timeouts"] == 1
    assert t["latency_s_median"] == 2.0


def test_prometheus_parsing():
    from czech_infer.sweep import parse_prometheus
    text = ('# HELP x\nvllm:num_requests_running{engine="0",model_name="m"} 3.0\n'
            'vllm:num_requests_running{engine="1",model_name="m"} 2.0\nvllm:num_preemptions_total{a="b"} 7\n')
    m = parse_prometheus(text)
    assert m["vllm:num_requests_running"] == 5.0 and m["vllm:num_preemptions_total"] == 7.0


# ----------------------------------------------------------------------------- benchmark round trip

def _bench_handler(answers: dict[str, str], seen: list):
    def h(request):
        body = json.loads(request.content)
        seen.append(body)
        content = body["messages"][-1]["content"]
        return httpx.Response(200, json=chat(answers[content], usage={"prompt_tokens": 50, "completion_tokens": 20,
                                                                    "total_tokens": 70}))
    return h


def test_benchmark_requests_predictions_and_judge_round_trip(built, tmp_path, monkeypatch):
    """czech-bench requests -> runner -> export -> czech-bench score / judge-score, with a mock
    model that gives the oracle answer and a mock judge."""
    from czech_bench import judge
    from czech_bench.cli import baseline_output, write_jsonl
    from czech_bench.score import evaluate_case, summarize

    cases = [c for c in built if c["variant"] == "main"]
    reqs = [{"id": c["case_id"], "messages": c["messages"], "max_output_tokens": c["max_output_tokens"],
             "benchmark_version": c["benchmark_version"], "task_id": c["task_id"],
             "representation": c["representation"]} for c in cases]
    write_jsonl(tmp_path / "requests.jsonl", reqs)
    answers = {c["messages"][-1]["content"]: baseline_output(c, "oracle") for c in cases}
    seen = []
    handler = _bench_handler(answers, seen)
    monkeypatch.setattr(CL, "make_client", lambda c: mock_client(handler))

    async def no_check(c):
        return {"id": c.model}, None
    monkeypatch.setattr(ICLI, "fetch_model_info", no_check)
    (tmp_path / "vllm.yaml").write_text(json.dumps(VLLM))           # JSON is valid YAML
    ICLI.main(["run", "--config", str(tmp_path / "vllm.yaml"), "--requests", str(tmp_path / "requests.jsonl"),
               "--out", str(tmp_path / "run"), "--progress-s", "0"])
    assert {b["max_tokens"] for b in seen} == {c["max_output_tokens"] for c in cases}
    # resuming a complete run sends nothing
    seen.clear()
    ICLI.main(["run", "--config", str(tmp_path / "vllm.yaml"), "--requests", str(tmp_path / "requests.jsonl"),
               "--out", str(tmp_path / "run"), "--progress-s", "0"])
    assert seen == []
    ICLI.main(["export", str(tmp_path / "run"), "--out", str(tmp_path / "pred.jsonl"),
               "--requests", str(tmp_path / "requests.jsonl"), "--strict"])
    preds = {r["id"]: r for r in map(json.loads, (tmp_path / "pred.jsonl").read_text().splitlines())}
    assert list(preds) == [c["case_id"] for c in cases]              # request order
    results = [evaluate_case(c, preds[c["case_id"]]) for c in cases]
    assert all(r["format_valid"] for r in results)
    summ = summarize(cases, results, preds)
    cost = next(iter(summ["tasks"].values()))["cost"]
    assert cost["prompt_tokens_mean"] == 50 and cost["completion_tokens_mean"] == 20 and "latency_s_mean" in cost

    # judge requests through the same runner, with another (judge) config
    jreqs = judge.judge_requests(built, preds, {"sum.abstractive"}, "test/model")
    assert jreqs and all(r["response_format"] == {"type": "json_object"} for r in jreqs)
    write_jsonl(tmp_path / "jreq.jsonl", jreqs)
    by_case = {c["case_id"]: c for c in built}
    janswers = {r["messages"][-1]["content"]: _summary_answer(by_case[r["case_id"]]["input"]["text"]) for r in jreqs}
    jseen = []
    jhandler = _bench_handler(janswers, jseen)
    monkeypatch.setattr(CL, "make_client", lambda c: mock_client(jhandler))
    jcfg = {**VLLM, "provider": "openrouter", "model": "judge/model", "api_key_env": None,
            "reasoning": {"effort": "low"}, "generation": {"temperature": 0.7}}
    (tmp_path / "judge.yaml").write_text(json.dumps(jcfg))
    ICLI.main(["run", "--config", str(tmp_path / "judge.yaml"), "--requests", str(tmp_path / "jreq.jsonl"),
               "--out", str(tmp_path / "jrun"), "--progress-s", "0"])
    assert all(b["temperature"] == 0.0 and b["response_format"] == {"type": "json_object"}
               and b["max_tokens"] == 2048 and b["reasoning"] == {"effort": "low"} for b in jseen)
    ICLI.main(["export", str(tmp_path / "jrun"), "--out", str(tmp_path / "judgements.jsonl")])
    jrecs = {r["id"]: r for r in map(json.loads, (tmp_path / "judgements.jsonl").read_text().splitlines())}
    res, retry = judge.judge_summary(built, preds, jrecs, {"sum.abstractive"})
    assert res["sum.abstractive"]["complete"] and not retry
    jc = judge.judge_config(list(jrecs.values()))
    assert not jc["mixed"] and jc["runs"][0]["model"] == "judge/model"
    assert jc["runs"][0]["settings"]["reasoning"] == {"effort": "low"}


def test_export_merges_disjoint_shards_and_refuses_mixed_settings(tmp_path):
    c = cfg()
    reqs = [req(i) for i in range(12)]
    for k in range(2):
        store = RunStore(tmp_path / f"s{k}")
        done = store.open(c.settings(), c.fingerprint(), {})
        info, _ = run(c, [r for r in reqs if in_shard(r["id"], (k, 2))],
                      lambda r: httpx.Response(200, json=chat("OK")), done, sink=store.write)
        store.close(info)
    meta, merged = ICLI._load_runs([str(tmp_path / "s0"), str(tmp_path / "s1")])
    assert len(merged) == 12 and meta["fingerprint"] == c.fingerprint()
    o = cfg(generation={"temperature": 0.5})
    store = RunStore(tmp_path / "o")
    store.open(o.settings(), o.fingerprint(), {})
    store.close()
    with pytest.raises(SystemExit, match="different settings"):
        ICLI._load_runs([str(tmp_path / "s0"), str(tmp_path / "o")])


def test_drop_params_is_explicit_and_recorded():
    c = from_dict({**VLLM, "provider": "openrouter", "drop_params": ["temperature"]})
    b = c.build_body(req(1, temperature=0.0))
    assert "temperature" not in b and c.settings()["drop_params"] == ["temperature"]
    assert c.fingerprint() != from_dict({**VLLM, "provider": "openrouter"}).fingerprint()
    with pytest.raises(ConfigError):
        cfg(drop_params=["messages"])


def test_run_refuses_parameters_the_model_does_not_support(tmp_path, monkeypatch):
    from czech_bench.cli import write_jsonl
    write_jsonl(tmp_path / "r.jsonl", [req(1, temperature=0.0)])

    async def info(c):
        return {"id": c.model, "supported_parameters": ["max_tokens", "seed", "response_format"]}, None
    monkeypatch.setattr(ICLI, "fetch_model_info", info)
    sent = []
    monkeypatch.setattr(CL, "make_client", lambda c: mock_client(lambda r: sent.append(1) or
                                                                 httpx.Response(200, json=chat("OK"))))
    conf = {**VLLM, "provider": "openrouter", "api_key_env": None, "generation": {"seed": 0}}
    (tmp_path / "c.yaml").write_text(json.dumps(conf))
    with pytest.raises(SystemExit, match=r"does not support \['temperature'\]"):
        ICLI.main(["run", "--config", str(tmp_path / "c.yaml"), "--requests", str(tmp_path / "r.jsonl"),
                   "--out", str(tmp_path / "run"), "--progress-s", "0"])
    assert sent == []
    (tmp_path / "c.yaml").write_text(json.dumps({**conf, "drop_params": ["temperature"]}))
    ICLI.main(["run", "--config", str(tmp_path / "c.yaml"), "--requests", str(tmp_path / "r.jsonl"),
               "--out", str(tmp_path / "run"), "--progress-s", "0"])
    assert sent == [1]


# ----------------------------------------------------------------------------- review fixes (#17)

def _run_into(tmp_path, name, c, reqs, handler):
    store = RunStore(tmp_path / name)
    done = store.open(c.settings(), c.fingerprint(), {})
    info, _ = run(c, reqs, handler, done, sink=store.write)
    store.close(info)
    return tmp_path / name


def _export(tmp_path, runs, reqs=None, *extra):
    from czech_bench.cli import write_jsonl
    args = ["export", *map(str, runs), "--out", str(tmp_path / "out.jsonl"), *extra]
    if reqs is not None:
        write_jsonl(tmp_path / "req.jsonl", reqs)
        args += ["--requests", str(tmp_path / "req.jsonl")]
    ICLI.main(args)
    return {r["id"]: r for r in map(json.loads, (tmp_path / "out.jsonl").read_text().splitlines())}


def test_export_refuses_answers_to_changed_requests(tmp_path):
    c = cfg()
    d = _run_into(tmp_path, "run", c, [req(1), req(2)], lambda r: httpx.Response(200, json=chat("old")))
    out = _export(tmp_path, [d], [req(1), req(2)], "--strict")
    assert out["r1"]["request_sha256"] == read_results(d / "results.jsonl")["r1"]["request_sha256"]
    with pytest.raises(SystemExit, match="other request contents"):
        _export(tmp_path, [d], [req(1, text="Změněný prompt"), req(2)], "--strict")
    # two directories answering different contents under one id are not merged
    d2 = _run_into(tmp_path, "run2", c, [req(1, text="Změněný prompt")], lambda r: httpx.Response(200, json=chat("new")))
    with pytest.raises(SystemExit, match="different request contents"):
        ICLI._load_runs([str(d), str(d2)], later_wins=True)


def test_failed_responses_never_export_an_output(tmp_path):
    r = CL.parse_response(chat("Odpověď jiného modelu", model="other/model"), cfg(require_model_match=True))
    assert r["status"] == "failed" and r["output"] is None
    c = cfg(require_model_match=True)
    d = _run_into(tmp_path, "run", c, [req(1)], lambda q: httpx.Response(200, json=chat("x", model="other/model")))
    rec = read_results(d / "results.jsonl")["r1"]
    assert rec["output"] is None and rec["raw"]["choices"][0]["message"]["content"] == "x"
    # an older record with a stale output and status failed still exports null
    with open(d / "results.jsonl", "a") as f:
        f.write(json.dumps({**rec, "output": "stale", "status": "failed"}) + "\n")
    out = _export(tmp_path, [d], [req(1)])
    assert out["r1"]["output"] is None and out["r1"]["error"]
    assert c.settings()["require_model_match"] and c.fingerprint() != cfg().fingerprint()


def test_truncated_judgements_are_retried_but_predictions_are_kept(tmp_path):
    c = cfg()
    d = _run_into(tmp_path, "run", c, [req(1)], lambda q: httpx.Response(200, json=chat('{"claims": []}', finish="length")))
    assert _export(tmp_path, [d], [req(1)])["r1"]["output"] == '{"claims": []}'
    j = _export(tmp_path, [d], [req(1)], "--kind", "judgements")["r1"]
    assert j["output"] is None and "truncated" in j["error"]
    with pytest.raises(SystemExit):
        _export(tmp_path, [d], [req(1)], "--kind", "judgements", "--strict")


def test_retried_results_replace_earlier_ones_with_later_wins(tmp_path):
    c = cfg()
    d1 = _run_into(tmp_path, "judge", c, [req(1), req(2)], lambda q: httpx.Response(200, json=chat("{}")))
    d2 = _run_into(tmp_path, "retry1", c, [req(2)], lambda q: httpx.Response(200, json=chat('{"claims": []}')))
    with pytest.raises(SystemExit, match="later-wins"):
        _export(tmp_path, [d1, d2], [req(1), req(2)])
    out = _export(tmp_path, [d1, d2], [req(1), req(2)], "--later-wins")
    assert out["r1"]["output"] == "{}" and out["r2"]["output"] == '{"claims": []}'


def _session(tmp_path, c):
    s = RunStore(tmp_path / "run")
    return s, s.open(c.settings(), c.fingerprint(), {})


def test_resume_after_write_cut_inside_a_multibyte_character(tmp_path):
    c = cfg()
    s, _ = _session(tmp_path, c)
    s.write({"id": "r1", "status": "ok", "output": "a", "request_sha256": "x"})
    s.close()
    rec = json.dumps({"id": "r2", "status": "ok", "output": "žluťoučký kůň", "request_sha256": "y"},
                     ensure_ascii=False).encode()
    cut = rec[:rec.index("ž".encode()) + 1]                       # inside the 2-byte "ž"
    with open(tmp_path / "run" / "results.jsonl", "ab") as f:
        f.write(cut)
    assert set(read_results(tmp_path / "run" / "results.jsonl")) == {"r1"}   # a reader does not crash
    s, latest = _session(tmp_path, c)
    assert set(latest) == {"r1"}                                  # r2 will be run again
    s.close()
    assert (tmp_path / "run" / "results.jsonl").read_bytes().endswith(b"\n")


def test_complete_record_without_newline_is_kept_not_deleted(tmp_path):
    c = cfg()
    s, _ = _session(tmp_path, c)
    s.write({"id": "r1", "status": "ok", "output": "a", "request_sha256": "x"})
    s.close()
    with open(tmp_path / "run" / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "r2", "status": "ok", "output": "žluť", "request_sha256": "y"}, ensure_ascii=False))
    s, latest = _session(tmp_path, c)
    assert set(latest) == {"r1", "r2"}                            # done, and still on disk
    s.write({"id": "r3", "status": "ok", "output": "c", "request_sha256": "z"})
    s.close()
    assert set(read_results(tmp_path / "run" / "results.jsonl")) == {"r1", "r2", "r3"}
