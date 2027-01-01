"""Filter generated records with a local judge (#179).

The judge sees the instructions the teacher got (its attempt-1 requests) and the teacher's final answer, in
the prompt that was validated in the local-judge trial (docs/experiments/142/next-steps.md): one record per
request, no thinking, temperature 0. A record is kept if the judge calls it usable and its overall score
reaches the threshold of the task (`THRESHOLDS`).

    python scripts/judge_filter.py run RUN_DIR ... --task rw.paraphrase ... --out judge.jsonl \\
        --base-url http://127.0.0.1:8021/v1 --model Qwen/Qwen3.5-122B-A10B-FP8 [--limit N]
    python scripts/judge_filter.py drop judge.jsonl RUN_DIR ... --task rw.paraphrase ... --out drop.json

`run` appends every answer to --out as it arrives; the same command continues an interrupted run and asks again
for records without a valid verdict. A verdict belongs to one version of the answer (`sha`): a record that was
generated again is judged again. `drop` writes {record id: reason} for `drop_records` of the export config, and
refuses to write while a record of the runs has no verdict (--unjudged drop leaves such records out).

The verdicts quote the texts in their error notes: keep them under $CZECH_CORPUS_DATA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from czech_infer.store import request_sha256  # noqa: E402
from teacher_routes_bench import JUDGE_SYSTEM, instructions_of, judge_prompt, judgement_problem, show_raw  # noqa: E402

THRESHOLDS = {"rw.paraphrase": 5, "rw.simplify": 4, "gen.question_for_answer": 4, "gen.instruction_for_text": 3}
PROMPT = "judge-filter-1"


def rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def accepted_records(run: Path, tasks) -> dict[str, dict]:
    """record id -> its latest version, if that one is accepted and of the requested tasks (as the exporter picks
    them: an instance can have several records, one per teacher job)."""
    out = {}
    for r in rows(run / "records.jsonl"):
        if r["task_id"] in tasks:
            out[r["record_id"]] = r
    return {i: r for i, r in out.items() if r["validation"]["status"] == "accepted"}


def prompt(task_id: str, instructions: str, answer: str) -> str:
    """The benchmark's rubric for a single candidate (the local-judge trial of #142)."""
    head = judge_prompt(task_id, instructions, [("A", "")]).split("\n=== CANDIDATES ===\n", 1)[0]
    head, n = re.subn(r"^Several annotators.*?Rate each candidate \([^)]*\) independently",
                      "An annotator (an LLM) received the instructions below and produced the candidate output below, "
                      "shown as its final answer. Rate the candidate", head, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError("the rubric of teacher_routes_bench.judge_prompt changed; the filter was validated with the old one")
    return (f"{head}\n=== CANDIDATE ===\n{answer}\n\nFirst look for concrete errors by comparing the candidate with the "
            "source text and the instructions, then score. Answer with one JSON object: "
            '{"errors": [at most 3 short strings], "grounding": n, "completeness": n, "conventions": n, "czech": n or null, '
            '"adherence": n, "overall": n, "usable": true/false}.')


PAIR = """Below is a real Czech text and an instruction that an LLM wrote for it. A training example will ask a model \
to write a text following the instruction, with the real text as the reference answer. Judge whether the pair makes a \
good training example.

Scores from 1 to 5 (1 = unusable, 3 = usable but with clear flaws, 5 = fully correct):
- grounding: every requirement of the instruction holds for the text: the facts, names, numbers and dates, the ideas, \
and the stated tone, kind of language, reader, purpose, structure and perspective. A requirement the text clearly does \
not meet is a serious error. The subject may be named only in the title given with the text. The extent (words, \
sentences, paragraphs) was measured in the text by a program and is given with it: never report the extent as an \
error, and do not count words, sentences or paragraphs yourself.
- completeness: the instruction gives the main facts and ideas a writer needs to produce a text like this one (it \
need not list every detail).
- conventions: the instruction reads as a real request to a writer: it does not refer to an existing text, source or \
author ("v textu", "podle předlohy") and does not copy long runs of the text.
- czech: grammar, spelling, inflection and agreement of the instruction (names inflected as the sentence needs).
- adherence: the real text is coherent natural Czech (a deliberate style, such as historical or spoken language, is \
fine) that is worth learning to write: not machine translation, spam, a list of links or broken OCR. A few typos of a \
real text are no reason to reject it.
Then "overall" (1-5), "usable" (true if the pair is a good training example as it is; minor imperfections allowed) \
and "errors" (at most 3 short strings naming concrete errors; empty list if none). Judge only the pair: not the \
instruction's own length or layout.

=== TEXT ({about}; measured extent: {extent}) ===
{text}

=== INSTRUCTION ===
{instruction}

First look for requirements of the instruction that the text does not meet and for errors in its Czech, then score. \
Answer with one JSON object: {{"errors": [...], "grounding": n, "completeness": n, "conventions": n, "czech": n, \
"adherence": n, "overall": n, "usable": true/false}}."""


def pair_prompt(instructions: str, answer: str) -> str:
    """gen.instruction_for_text: the real text (from the teacher's request) and the instruction (its answer)."""
    m = re.search(r"\nTEXT:\n<<<\n(.*?)\n>>>\n", instructions, re.S)
    if not m:
        raise ValueError("no TEXT block in the request")
    try:
        instruction = json.loads(answer)["zadani"]
    except (ValueError, KeyError, TypeError):
        instruction = answer
    about = re.search(r"Below is a real Czech text \((.*?)\)\. Write the instruction", instructions, re.S)
    extent = re.search(r"^- its extent: (.*)$", instructions, re.M)
    return PAIR.format(text=m.group(1), instruction=instruction, about=about.group(1) if about else "a real text",
                       extent=extent.group(1) if extent else "as stated in the instruction")


CUSTOM = {"gen.instruction_for_text": pair_prompt}      # tasks whose teacher output is judged with its own rubric


def final_shas(rec: dict) -> dict[str, str]:
    """part -> request hash of the attempt whose answer the record holds."""
    g = rec["generation"]
    return dict(g["requests"]) if g.get("requests") else {"main": g["request_sha256"]}


def requests_of(run: Path, tasks) -> list[dict]:
    """One judge request per accepted record of a run: id, task, sha of the judged prompt, prompt.

    The record's request hashes pick its answers in the ledger and so its job; the job's attempt-1 requests are the
    instructions. Results of other jobs of the same instance (another teacher or generator version) are not used."""
    recs = accepted_records(run, tasks)
    if not recs:
        return []
    insts = {r["instance_id"] for r in recs.values()}
    wanted = {sha for r in recs.values() for sha in final_shas(r).values()}
    results: dict[str, list[dict]] = defaultdict(list)       # request hash -> ok results answering it
    firsts: dict[str, dict[str, str]] = defaultdict(dict)    # job -> {attempt-1 request id: request hash}
    for ev in rows(run / "teacher" / "ledger.jsonl"):
        if ev["job"].split("|")[0] not in insts:
            continue
        if ev.get("type") == "result" and ev["outcome"] == "ok" and ev["request_sha256"] in wanted:
            results[ev["request_sha256"]].append(ev)
        elif ev.get("type") == "attempt" and int(ev["attempt"]) == 1:
            firsts[ev["job"]][ev["request_id"]] = ev["request_sha256"]
    jobs, answers = {}, {}
    for rid, rec in recs.items():
        parts, job = {}, set()
        for part, sha in final_shas(rec).items():
            evs = [e for e in results.get(sha, []) if e["part"] == part]
            if not evs:
                raise SystemExit(f"{run}: no stored answer of the accepted record {rid} (part {part})")
            job |= {e["job"] for e in evs}
            parts[part] = evs[-1].get("output") or ""
        if len(job) != 1:
            raise SystemExit(f"{run}: the answers of {rid} belong to {len(job)} teacher jobs")
        jobs[rid], answers[rid] = job.pop(), parts
    need = {(q, sha) for j in set(jobs.values()) for q, sha in firsts.get(j, {}).items()}
    ids = {q for q, _ in need}
    first_reqs: dict[tuple[str, str], dict] = {}
    for f in sorted((run / "teacher" / "requests").glob("*.jsonl")):
        if f.name.startswith(tuple(f"{t}." for t in tasks)):
            for r in rows(f):
                if r["id"] in ids and (key := (r["id"], request_sha256(r))) in need:
                    first_reqs.setdefault(key, r)
    out = []
    for rid, rec in recs.items():
        reqs = {q: first_reqs[(q, sha)] for q, sha in firsts.get(jobs[rid], {}).items() if (q, sha) in first_reqs}
        if not reqs or len(reqs) != len(firsts[jobs[rid]]):
            raise SystemExit(f"{run}: no stored attempt-1 request of the accepted record {rid}")
        if rec["task_id"] in CUSTOM:
            p = CUSTOM[rec["task_id"]](instructions_of(rec["instance_id"], reqs), answers[rid]["main"])
        else:
            p = prompt(rec["task_id"], instructions_of(rec["instance_id"], reqs), show_raw(answers[rid]))
        out.append({"id": rid, "task": rec["task_id"], "prompt": p,
                    "sha": hashlib.sha256((PROMPT + p).encode()).hexdigest()[:16]})
    return out


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", (text or "").split("</think>")[-1], re.S)
    if not m:
        raise ValueError("no JSON object")
    j = json.loads(m.group(0))
    if p := judgement_problem(j):
        raise ValueError(p)
    return j


def read_verdicts(path: Path, model: str | None = None) -> dict[tuple[str, str], dict]:
    """(record id, sha) -> the last valid verdict. A torn last line of a killed run is ignored."""
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if model and r.get("model") != model:
                raise SystemExit(f"{path} has verdicts of {r.get('model')}; use another file for {model}")
            if r.get("verdict"):
                out[(r["id"], r["sha"])] = r
    return out


LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))    # never through a proxy: restricted texts


def ask(base_url: str, model: str, user: str, temperature: float, timeout: float) -> str:
    body = {"model": model, "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
            "seed": 0, "temperature": temperature, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}
    q = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    with LOCAL.open(q, timeout=timeout) as f:
        return json.load(f)["choices"][0]["message"]["content"] or ""


def cmd_run(a) -> int:
    if urlparse(a.base_url).hostname not in ("127.0.0.1", "localhost"):
        raise SystemExit("the judge must be a local server: the records may hold restricted texts")
    out = Path(a.out)
    done = read_verdicts(out, a.model)
    todo, n = [], 0
    for run in a.runs:
        rs = requests_of(Path(run), a.task)
        n += len(rs)
        todo += [r for r in rs if (r["id"], r["sha"]) not in done]
    todo = todo[:a.limit]
    print(f"{n} accepted records, {len(todo)} to judge", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torn = out.exists() and out.stat().st_size > 0 and not out.read_bytes().endswith(b"\n")
    lock, failed, count = threading.Lock(), Counter(), Counter()
    with open(out, "a", encoding="utf-8") as fh:
        if torn:
            fh.write("\n")

        def one(r):
            res = {"id": r["id"], "sha": r["sha"], "task": r["task"], "model": a.model, "prompt": PROMPT, "verdict": None}
            for i in range(a.attempts):          # an answer that does not parse is asked for again, less greedily
                try:
                    res["verdict"] = parse(ask(a.base_url, a.model, r["prompt"], 0.3 * i, a.timeout))
                    res.pop("error", None)
                    break
                except Exception as e:           # noqa: BLE001 - recorded; the next run asks again
                    res["error"] = repr(e)[:200]
            with lock:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                count["n"] += 1
                if not res["verdict"]:
                    failed[res["error"]] += 1
                if count["n"] % 1000 == 0:
                    print(f"{count['n']}/{len(todo)}, {sum(failed.values())} without a verdict", flush=True)

        with ThreadPoolExecutor(a.concurrency) as pool:
            list(pool.map(one, todo))
    print(f"judged {len(todo) - sum(failed.values())}, without a verdict {sum(failed.values())} {dict(failed.most_common(3))}")
    return 1 if failed else 0


def reason(task: str, v: dict, threshold: int) -> str | None:
    """Why the filter leaves a record out (None: keep)."""
    if v["usable"] and v["overall"] >= threshold:
        return None
    return f"judge: {task} scored {int(v['overall'])}{'' if v['usable'] else ', not usable'} (kept from {threshold})"


def derived_drops(runs, drop: dict[str, str]) -> dict[str, str]:
    """Records of the runs made from a dropped record (`derived[].record_id`), e.g. the writing example whose
    instruction the judge rejected: {record id: reason}."""
    out, n = {}, Counter()
    for run in runs:
        for r in rows(Path(run) / "records.jsonl"):
            src = [d["record_id"] for d in r.get("derived") or [] if d.get("record_id") in drop]
            if src and r["record_id"] not in drop:
                out[r["record_id"]] = f"made from {src[0]}: {drop[src[0]]}"
                n[r["task_id"]] += 1
    for t, c in sorted(n.items()):
        print(t, json.dumps({"dropped as derived": c}))
    return out


def cmd_drop(a) -> int:
    limits = dict(THRESHOLDS)
    for x in a.threshold:
        t, _, s = x.partition("=")
        limits[t] = int(s)
    if miss := [t for t in a.task if t not in limits]:
        raise SystemExit(f"no threshold for {miss}; give --threshold TASK=SCORE")
    verdicts = read_verdicts(Path(a.verdicts))
    drop, unjudged, stats = {}, [], defaultdict(Counter)
    for run in a.runs:
        for r in requests_of(Path(run), a.task):
            v = verdicts.get((r["id"], r["sha"]))
            if v is None:
                unjudged.append(r["id"])
                stats[r["task"]]["unjudged"] += 1
                continue
            why = reason(r["task"], v["verdict"], limits[r["task"]])
            stats[r["task"]]["dropped" if why else "kept"] += 1
            stats[r["task"]][f"score {int(v['verdict']['overall'])}"] += 1
            if why:
                drop[r["id"]] = why
    for t, c in sorted(stats.items()):
        print(t, json.dumps(dict(sorted(c.items()))))
    if unjudged:
        if a.unjudged != "drop":
            print(f"{len(unjudged)} records have no verdict: run the judge again, or use --unjudged drop", file=sys.stderr)
            return 1
        drop.update((i, "judge: no valid verdict") for i in unjudged)
    if a.with_derived:
        drop.update(derived_drops(a.runs, drop))
    Path(a.out).write_text(json.dumps(drop, indent=0, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run", help="judge the accepted records of generation runs")
    r.add_argument("runs", nargs="+")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--attempts", type=int, default=3)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--limit", type=int, help="judge at most N records in this call")
    r.set_defaults(func=cmd_run)
    d = sub.add_parser("drop", help="write the drop list of the export")
    d.add_argument("verdicts")
    d.add_argument("runs", nargs="+")
    d.add_argument("--threshold", action="append", default=[], metavar="TASK=SCORE")
    d.add_argument("--unjudged", choices=("fail", "drop"), default="fail")
    d.add_argument("--with-derived", action="store_true",
                   help="also drop the records of the runs made from a dropped record (derived[].record_id)")
    d.set_defaults(func=cmd_drop)
    for p in (r, d):
        p.add_argument("--task", nargs="+", required=True)
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
