"""The local-judge filter (#179): prompt, resuming, thresholds."""
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("judge_filter", Path(__file__).resolve().parent.parent / "scripts/judge_filter.py")
jf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jf)

TASK = "rw.paraphrase"


def verdict(overall=5, usable=True):
    return {"errors": [], "grounding": 5, "completeness": 5, "conventions": 5, "czech": 5, "adherence": 5,
            "overall": overall, "usable": usable}


def make_run(d: Path, answers: dict[str, str], rejected=(), task=TASK) -> Path:
    (d / "teacher" / "requests").mkdir(parents=True, exist_ok=True)
    recs, reqs, led = [], [], []
    for i, text in answers.items():
        iid = f"{task}/{i}"
        recs.append({"record_id": f"{iid}@r", "instance_id": iid, "task_id": task,
                     "validation": {"status": "rejected" if i in rejected else "accepted"}})
        reqs += [{"id": iid, "messages": [{"role": "user", "content": f"Paraphrase: vstup {i}"}]},
                 {"id": f"{iid}~a2", "messages": [{"role": "user", "content": "retry"}]}]
        led += [{"type": "result", "job": f"{iid}|x", "part": "main", "outcome": "invalid", "output": "první pokus"},
                {"type": "result", "job": f"{iid}|x", "part": "main", "outcome": "ok", "output": text}]
    for p, xs in ((d / "records.jsonl", recs), (d / f"teacher/requests/{task}.g.batch-001.jsonl", reqs),
                  (d / "teacher/ledger.jsonl", led)):
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in xs), encoding="utf-8")
    return d


@pytest.fixture
def judge():
    """A fake server: `reply(prompt)` gives the answer; `seen` lists the prompts."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            p = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
            srv.seen.append(p)
            body = json.dumps({"choices": [{"message": {"content": srv.reply(p)}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    srv.seen, srv.reply = [], lambda p: json.dumps(verdict())
    srv.url = f"http://127.0.0.1:{srv.server_port}/v1"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def run(judge, out, *runs, model="m"):
    return jf.main(["run", *map(str, runs), "--task", TASK, "--out", str(out), "--base-url", judge.url, "--model", model,
                    "--concurrency", "2"])


def test_prompt_has_instructions_and_final_answer(tmp_path):
    d = make_run(tmp_path / "r", {"a": "konečná odpověď", "b": "x"}, rejected={"b"})
    (r,) = jf.requests_of(d, [TASK])
    assert r["id"] == f"{TASK}/a@r"
    assert "Paraphrase: vstup a" in r["prompt"] and "=== CANDIDATE ===\nkonečná odpověď\n" in r["prompt"]
    assert "retry" not in r["prompt"] and "první pokus" not in r["prompt"] and "Several annotators" not in r["prompt"]


def test_run_resumes_and_judges_changed_answers_again(tmp_path, judge):
    out = tmp_path / "j.jsonl"
    d = make_run(tmp_path / "r", {"a": "jedna", "b": "dvě"})
    assert run(judge, out, d) == 0 and len(judge.seen) == 2
    with open(out, "a") as f:
        f.write('{"id": "torn')                                   # killed while writing
    assert run(judge, out, d) == 0 and len(judge.seen) == 2       # nothing left to do
    make_run(tmp_path / "r", {"a": "jedna", "b": "tři", "c": "čtyři"})
    assert run(judge, out, d) == 0 and len(judge.seen) == 4
    assert len(jf.read_verdicts(out)) == 4


def test_invalid_answers_are_not_verdicts(tmp_path, judge, capsys):
    out, d = tmp_path / "j.jsonl", make_run(tmp_path / "r", {"a": "jedna", "b": "dvě"})
    judge.reply = lambda p: "nevím" if "vstup a" in p else json.dumps(verdict())
    assert run(judge, out, d) == 1 and len(judge.seen) == 3 + 1   # three attempts for a
    drop = ["drop", str(out), str(d), "--task", TASK, "--out", str(tmp_path / "drop.json")]
    assert jf.main(drop) == 1 and not (tmp_path / "drop.json").exists()
    assert jf.main([*drop, "--unjudged", "drop"]) == 0
    assert list(json.loads((tmp_path / "drop.json").read_text())) == [f"{TASK}/a@r"]
    judge.reply = lambda p: json.dumps(verdict())
    assert run(judge, out, d) == 0 and jf.main(drop) == 0
    assert json.loads((tmp_path / "drop.json").read_text()) == {}


def test_thresholds(tmp_path, judge):
    out, d = tmp_path / "j.jsonl", make_run(tmp_path / "r", {"a": "a", "b": "b", "c": "c"})
    judge.reply = lambda p: json.dumps(verdict(4) if "vstup a" in p else verdict(5, "vstup b" not in p))
    run(judge, out, d)
    args = ["drop", str(out), str(d), "--task", TASK, "--out", str(tmp_path / "drop.json")]
    jf.main(args)
    assert set(json.loads((tmp_path / "drop.json").read_text())) == {f"{TASK}/a@r", f"{TASK}/b@r"}   # 5 and usable
    jf.main([*args, "--threshold", f"{TASK}=4"])
    assert set(json.loads((tmp_path / "drop.json").read_text())) == {f"{TASK}/b@r"}


def test_refuses_remote_judges_and_mixed_models(tmp_path, judge):
    out, d = tmp_path / "j.jsonl", make_run(tmp_path / "r", {"a": "a"})
    with pytest.raises(SystemExit, match="local server"):
        jf.main(["run", str(d), "--task", TASK, "--out", str(out), "--base-url", "https://openrouter.ai/api/v1", "--model", "m"])
    run(judge, out, d)
    with pytest.raises(SystemExit, match="verdicts of m"):
        run(judge, out, d, model="other")
