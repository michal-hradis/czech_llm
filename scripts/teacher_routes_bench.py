"""Teacher-route pilot of #142: production teacher routes, several hosted teachers, paired cases.

The pilot runs the production teacher generators of czech_gen (sampler, prompt, parameters,
output budget, validation, retries) unchanged; this script only prepares one run config per
teacher, collects the results and evaluates them. Report: docs/experiments/142/report.md.

    G=$CZECH_CORPUS_DATA/generation
    python scripts/teacher_routes_bench.py inventory --out docs/experiments/142/inventory.md
    python scripts/teacher_routes_bench.py configs --out $G/tb142-configs        # one config per teacher and stage
    scripts/gen_chain.sh $G/tb142-configs/tb142-routes.gemma-31b-or.yaml $G/tb142-routes.gemma-31b-or "" 1
    ... (the other teachers, then stage B: tb142-routes-derived.<teacher>; see the report)
    python scripts/teacher_routes_bench.py cost $G/tb142-routes.* $G/tb142-routes-derived.*
    python scripts/teacher_routes_bench.py manifest --runs $G/tb142-routes.gemma-31b-or \\
        $G/tb142-routes-derived.gemma-31b-or --out benchmark/teacher-routes-0.1
    python scripts/teacher_routes_bench.py evaluate --root $G --out $G/tb142-eval/mechanical.json
    python scripts/teacher_routes_bench.py judge-requests --root $G --out $G/tb142-eval/judge_requests.jsonl
    python scripts/teacher_routes_bench.py judge-run --requests $G/tb142-eval/judge_requests.jsonl \\
        --config configs/teachers/judge_sonnet56.yaml --out $G/tb142-eval/judge-run
    python scripts/teacher_routes_bench.py report --root $G --out docs/experiments/142/results.md

Every record of the runs is evaluation-only (purpose heldout_evaluation, validation split), and
only documents with redistribution `allowed` enter their pools (`redistribution: [allowed]`).
Raw answers and judgements stay under $CZECH_CORPUS_DATA/generation/tb142-*.
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from czech_gen.policy import hosted_problem

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

STAGES = {"tb142-routes": "configs/generation/tb142_routes.yaml",
          "tb142-routes-derived": "configs/generation/tb142_routes_derived.yaml"}
TEACHERS = ("gemma-31b-or", "gemma-26b-or", "qwen-27b-or")
BASELINE = "gemma-31b-or"


def sha256(obj) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def latest_records(run: Path) -> dict[str, dict]:
    """instance id -> its latest record (a retried record replaces the earlier one)."""
    out = {}
    for r in jsonl(run / "records.jsonl"):
        out[r["instance_id"]] = r
    return out


def run_dirs(root: Path) -> dict[tuple[str, str], Path]:
    """(stage, teacher) -> run directory under root."""
    out = {}
    for stage in STAGES:
        for t in TEACHERS:
            d = root / f"{stage}.{t}"
            if (d / "run.json").exists():
                out[(stage, t)] = d
    return out


# --------------------------------------------------------------------------- inventory
# Comparative evidence on the teacher of a task before #142 (docs/teachers.md, docs/pilot.md).
# "bench-0.2": the 22-configuration selection of #6, on benchmark prompts (not the production
# prompts); "pilot-alt": paired alternative-teacher comparison of the pilot (#8, 15 judged pairs);
# "ud-gold": teacher morphology against UD gold (czech-gen morph-agreement, Gemma only).
EVIDENCE = {
    "ext.ner": "bench-0.2", "sum.abstractive": "bench-0.2", "hist.modernize": "bench-0.2, pilot-alt (Qwen3.8)",
    "tr.translate": "bench-0.2, pilot-alt (Gemma 26B)", "ret.relevance_classify": "bench-0.2 (relevance, other format)",
    "ret.rerank": "bench-0.2 (ranking; now a projection)", "ret.relevant_span_highlight": "bench-0.2",
    "ret.grounded_answer": "bench-0.2", "sem.claim_verify": "bench-0.2 (claims, other format)",
    "morph.lemmatize": "bench-0.2, ud-gold", "morph.pos_tag": "ud-gold", "morph.feature_identify": "ud-gold",
}
PILOT_ROUTES = {"ext.ner", "ext.events", "ext.atomic_claims", "ext.relations", "sum.abstractive", "tr.translate",
                "hist.modernize", "rw.paraphrase", "rw.simplify", "cls.topic", "gen.question_for_answer",
                "ret.query_generate", "ret.relevance_classify", "ret.grounded_answer"}


def cmd_inventory(a) -> None:
    """Every task spec of the production configs: generator kind (teacher, deterministic,
    annotation, tool, hybrid, projection), summed n and whether it derives from another task."""
    from czech_gen import registry
    from czech_gen.interfaces import TeacherGenerator
    rows: dict = defaultdict(lambda: {"n": 0, "configs": [], "from": set()})
    for f in sorted(glob.glob(str(REPO / "configs/generation/prod*.yaml"))):
        cfg = yaml.safe_load(open(f, encoding="utf-8"))
        for tid, spec in (cfg.get("tasks") or {}).items():
            gname = spec["generator"]
            cls = registry.GENERATORS[gname]
            g = cls(None)
            if isinstance(g, TeacherGenerator):
                kind = "teacher"
            else:
                kind = g.method
            if "projection" in gname or "from_grades" in gname:
                kind = f"{kind} (projection)" if kind != "teacher" else "projection"
            key = (tid, gname, kind, spec.get("route") or "")
            rows[key]["n"] += int(spec.get("n", 0))
            rows[key]["configs"].append(Path(f).stem)
            ups = spec.get("from_task")
            if ups:
                rows[key]["from"].update([ups] if isinstance(ups, str) else ups)
    lines = ["| task | generator | kind | route | n (sum over prod configs) | configs | derived from | earlier teacher evidence | #142 pilot |",
             "|---|---|---|---|---:|---|---|---|---|"]
    order = {"teacher": 0, "projection": 1}
    for (tid, g, kind, route), v in sorted(rows.items(), key=lambda x: (order.get(x[0][2], 2), x[0][0], x[0][1])):
        lines.append(f"| `{tid}` | `{g}` | {kind} | {route} | {v['n']:,} | {', '.join(sorted(set(v['configs'])))} "
                     f"| {', '.join(sorted(v['from']))} | {EVIDENCE.get(tid, '–') if kind == 'teacher' else ''} "
                     f"| {'yes' if kind == 'teacher' and tid in PILOT_ROUTES and (tid, g) != ('ret.query_generate', 'topic_bundle') and g != 'search_bundle' else ''} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    kinds = Counter(k[2] for k in rows)
    print(json.dumps({"specs": len(rows), "kinds": kinds}, indent=1))


# --------------------------------------------------------------------------- configs
def cmd_configs(a) -> None:
    """One copy of each stage config per teacher: only `name` and `teacher.profile` differ, and
    neither is part of the run fingerprint, so the runs sample identical instances."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for stage, path in STAGES.items():
        base = yaml.safe_load((REPO / path).read_text(encoding="utf-8"))
        for t in a.teachers:
            if t not in base["teachers"]:
                raise SystemExit(f"{path}: no teacher profile {t}")
            cfg = copy.deepcopy(base)      # (a JSON round trip would turn boolean choice keys into strings)
            cfg["name"] = f"{stage}.{t}"
            cfg["teacher"]["profile"] = t
            # endpoint paths stay relative to the repository: czech-gen runs from there (gen_chain.sh)
            if cfg.get("upstream_runs"):
                cfg["upstream_runs"] = [str(Path(a.root) / u) if a.root else u for u in cfg["upstream_runs"]]
            dst = out / f"{stage}.{t}.yaml"
            dst.write_text(f"# generated by scripts/teacher_routes_bench.py configs from {path}\n"
                           + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            print(dst)


# --------------------------------------------------------------------------- cost
def ledger_usage(run: Path) -> dict:
    """Tokens and cost of every collected answer of a run's ledger (also failed and retried ones)."""
    tot = Counter()
    for ev in jsonl(run / "teacher" / "ledger.jsonl"):
        if ev.get("event") != "result" and "outcome" not in ev:
            continue
        u = ev.get("usage") or {}
        tot["answers"] += 1
        tot["prompt_tokens"] += u.get("prompt_tokens") or 0
        tot["completion_tokens"] += u.get("completion_tokens") or 0
        tot["cost"] += u.get("cost") or 0.0
    return dict(tot)


def cmd_cost(a) -> None:
    total = 0.0
    for d in a.runs:
        u = ledger_usage(Path(d))
        total += u.get("cost", 0.0)
        print(f"{Path(d).name}: {json.dumps(u)}")
    print(f"total ${total:.4f}")


# --------------------------------------------------------------------------- manifest
def cmd_manifest(a) -> None:
    """The versioned case set: case ids, parameters, provenance and hashes of every input and of
    the production prompt template; no text. Plus the exclusion list of its documents."""
    from czech_gen import registry
    from czech_gen.interfaces import TeacherGenerator
    from czech_gen.run import load_config
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, docs, comps = [], set(), set()
    gens = {}
    for run in map(Path, a.runs):
        rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
        cfg = rj.get("config") or load_config(run / "config.yaml")
        # attempt-1 request hash of every part: the exact production prompt each teacher received
        # (the request does not depend on the teacher; the runs of the other teachers have the same)
        first = defaultdict(dict)
        for ev in jsonl(run / "teacher" / "ledger.jsonl"):
            if ev.get("type") == "attempt" and ev.get("attempt") == 1 and ev.get("reason") == "new":
                first[ev["instance_id"]].setdefault(ev["part"], ev["request_sha256"])
        for inst in jsonl(run / "instances.jsonl"):
            spec = cfg["tasks"][inst["task_id"]]
            gname = spec["generator"]
            if gname not in gens:
                g = registry.GENERATORS[gname](None)
                assert isinstance(g, TeacherGenerator)
                gens[gname] = {"generator": gname, "version": g.version, "prompt_version": g.prompt_version,
                               "prompt_template_sha256": sha256(g.prompt_template()),
                               "max_output_tokens": g.max_output_tokens}
            srcs = [{k: s.get(k) for k in ("doc_id", "component", "split", "source", "period", "genre", "text_origin",
                                            "redistribution", "role", "field", "start", "end", "text_sha1")}
                    for s in inst["sources"]]
            assert hosted_problem({"sources": srcs}) is None and all(s["split"] == "validation" for s in srcs), inst["instance_id"]
            docs.update(s["doc_id"] for s in srcs)
            comps.update(s["component"] for s in srcs)
            cases.append({"case_id": inst["instance_id"], "task_id": inst["task_id"], "generator": gname,
                          "stage": rj["fingerprint_parts"].get("upstream_runs") and "derived" or "root",
                          "parameters": inst["parameters"], "strata": inst.get("strata"),
                          "input_sha256": sha256(inst["input"]), "sources": srcs,
                          "request_sha256": dict(sorted(first.get(inst["instance_id"], {}).items())),
                          "derived": [{k: d.get(k) for k in ("field", "kind", "generator", "model", "prompt_sha256",
                                                             "request_sha256", "transform", "rule")
                                       if d.get(k) is not None} for d in inst.get("derived") or []]})
    cases.sort(key=lambda c: (c["task_id"], c["case_id"]))
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    excl = {"benchmark_version": "teacher-routes-0.1", "dataset_version": "v0.3", "split": "validation",
            "note": "documents and split components of the teacher-route case set (#142); never use them for "
                    "generation (see docs/experiments/142/report.md, 'Exclusions')",
            "documents": sorted(docs), "components": sorted(comps)}
    (out / "exclusions.json").write_text(json.dumps(excl, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    first = json.loads((Path(a.runs[0]) / "run.json").read_text(encoding="utf-8"))["fingerprint_parts"]
    manifest = {
        "benchmark_version": "teacher-routes-0.1", "issue": 142,
        "dataset_version": first["dataset_version"], "dataset_build_sha256": first["dataset_build_sha256"],
        "exclusions_sha256": first["exclusions_sha256"], "splits": first["splits"],
        "redistribution": first.get("redistribution"), "configs": {k: {"path": v, "sha256": sha256(
            (REPO / v).read_text(encoding="utf-8"))} for k, v in STAGES.items()},
        "generators": sorted(gens.values(), key=lambda g: g["generator"]),
        "counts": {"cases": len(cases), "documents": len(docs), "components": len(comps),
                   "per_task": dict(sorted(Counter(c["task_id"] for c in cases).items()))},
        "files": {n: sha256((out / n).read_text(encoding="utf-8")) for n in ("cases.jsonl", "exclusions.json")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))


# --------------------------------------------------------------------------- mechanical evaluation
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"|«[^»]*»|„[^“]*“")


def reason_class(problem: str) -> str:
    """A rejection reason without its instance-specific parts (quoted strings, numbers, part ids)."""
    p = re.sub(r"^[\w.#:-]+?: ", "", problem, count=1) if re.match(r"^(main|k[0-9a-f]+|[\w-]+): ", problem) else problem
    p = _QUOTED.sub("…", p)
    p = re.sub(r"\d+", "N", p)
    return p[:90]


def ledger_events(run: Path) -> dict[str, dict[str, list[dict]]]:
    """instance id -> part -> the collected results in order."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for ev in jsonl(run / "teacher" / "ledger.jsonl"):
        if ev.get("type") == "result":
            out[ev["job"].split("|")[0]][ev["part"]].append(ev)
    return out


def mechanical(run: Path) -> dict[str, dict]:
    """Per task: statuses, first-attempt validity, attempts, rejection reasons (final records and
    first attempts), truncations, tokens and cost of every attempt, providers."""
    recs = latest_records(run)
    events = ledger_events(run)
    tasks: dict = defaultdict(lambda: {"instances": 0, "status": Counter(), "first_attempt_ok": 0, "attempts": 0,
                                       "requests": 0, "reject_reasons": Counter(), "first_attempt_problems": Counter(),
                                       "outcomes": Counter(), "prompt_tokens": 0, "completion_tokens": 0,
                                       "cost": 0.0, "providers": Counter(), "accepted_ids": [], "first_ok_ids": [],
                                       "all_ids": []})
    for iid, rec in recs.items():
        t = tasks[rec["task_id"]]
        t["instances"] += 1
        t["all_ids"].append(iid)
        st = rec["validation"]["status"]
        t["status"][st] += 1
        parts = events.get(iid, {})
        # every part answered once and ok at attempt 1 (generation.attempts sums the parts' attempts)
        first_ok = bool(parts) and all(len(evs) == 1 and evs[0].get("attempt") == 1 and evs[0]["outcome"] == "ok"
                                       for evs in parts.values())
        if st == "accepted" and first_ok:
            t["first_attempt_ok"] += 1
            t["first_ok_ids"].append(iid)
        if st == "accepted":
            t["accepted_ids"].append(iid)
        t["attempts"] += max((len(evs) for evs in parts.values()), default=0)
        for evs in parts.values():
            for i, ev in enumerate(evs):
                t["requests"] += 1
                t["outcomes"][ev["outcome"]] += 1
                u = ev.get("usage") or {}
                t["prompt_tokens"] += u.get("prompt_tokens") or 0
                t["completion_tokens"] += u.get("completion_tokens") or 0
                t["cost"] += u.get("cost") or 0.0
                t["providers"][ev.get("upstream_provider") or "?"] += 1
                if i == 0 and ev["outcome"] != "ok":
                    for pr in ev.get("problems") or [ev["outcome"]]:
                        t["first_attempt_problems"][reason_class(pr)] += 1
        if st == "rejected":
            probs = [x for x in rec["validation"].get("problems") or [] if "rejected after" not in x] or ["?"]
            for pr in probs:
                t["reject_reasons"][reason_class(pr)] += 1
    return tasks


def cmd_evaluate(a) -> None:
    root = Path(a.root)
    out = {}
    for (stage, teacher), run in sorted(run_dirs(root).items()):
        for tid, t in mechanical(run).items():
            out.setdefault(tid, {})[teacher] = {**t, "run": run.name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=dict) + "\n", encoding="utf-8")
    for tid, by in sorted(out.items()):
        print(tid, {k: f"{v['status'].get('accepted', 0)}/{v['instances']} first-ok {v['first_attempt_ok']} "
                       f"${v['cost']:.4f}" for k, v in by.items()})


# --------------------------------------------------------------------------- judge
JUDGE_SYSTEM = ("You are an expert Czech linguist and a strict reviewer of annotations and rewrites. You evaluate "
                "candidate outputs against the exact instructions the annotators were given and against the source "
                "text. Judge each candidate on its own merits; several different outputs can be equally good. "
                "Answer with a single JSON object and nothing else.")

FOCUS = {
    "ext.ner": "every named entity of the requested types found, with exact boundaries and correct types as defined; "
               "no common nouns or non-entities; nesting only if allowed",
    "ext.events": "events actually reported in the text, with the requested fields filled only from the text "
                  "(dates, places, participants as stated); no invented or merged events; event filter respected",
    "ext.atomic_claims": "claims are atomic, self-contained (resolved references), faithful and cover the passage; "
                         "claim types and the inferred/explicit distinction follow the instructions",
    "ext.relations": "relations or attributes are stated in the text, correctly typed and directed, with correct "
                     "arguments; nothing outside the given relation set; none missing",
    "sum.abstractive": "faithful summary of the main content in the requested length; no added facts; fluent Czech",
    "tr.translate": "accurate, complete and fluent translation into the target language; names, numbers and "
                    "structure preserved; nothing added or omitted",
    "hist.modernize": "meaning fully preserved; spelling, morphology and vocabulary modernized to the requested "
                      "degree (light vs full) and no further; nothing added or omitted",
    "rw.paraphrase": "meaning fully preserved, wording changed to the requested degree; sentence count kept when "
                     "required; fluent Czech",
    "rw.simplify": "meaning preserved, text simpler for the stated audience; terms handled as requested (explain/"
                   "replace/keep); sentence splitting only if allowed; no added facts",
    "cls.topic": "the chosen topic label(s) and any label set or definitions the annotator wrote fit the text and "
                 "the label mode (single/multi) and set size requested",
    "gen.question_for_answer": "the question is answerable from the passage with exactly the given answer, is "
                               "unambiguous, paraphrased if requested; multiple-choice distractors plausible but "
                               "wrong",
    "ret.query_generate": "queries are natural search queries a user would type, answerable from the passage, in "
                          "the requested style, distinct; evidence quotes support them",
    "ret.relevance_classify": "each candidate's grade follows the rubric: relevant only if it answers the query, "
                              "partial if related, otherwise not relevant",
    "ret.grounded_answer": "the answer is supported by the passages, in the requested answer type (span or short "
                           "free answer), cites the right passages; unanswerable recognized when the passages do "
                           "not contain the answer",
}


def _strip_offsets(x):
    if isinstance(x, dict):
        return {k: _strip_offsets(v) for k, v in x.items() if k not in ("start", "end", "offsets")}
    if isinstance(x, list):
        return [_strip_offsets(v) for v in x]
    return x


def show_target(target: dict) -> str:
    t = _strip_offsets(target)
    if set(t) == {"text"} and isinstance(t["text"], str):
        return t["text"]
    return json.dumps(t, ensure_ascii=False)


def first_requests(run: Path) -> dict[str, dict]:
    """request id -> the attempt-1 request (the production prompt) of a run."""
    out = {}
    for f in sorted((run / "teacher" / "requests").glob("*.jsonl")):
        for r in jsonl(f):
            if "~a" not in r["id"]:
                out.setdefault(r["id"], r)
    return out


def instructions_of(iid: str, reqs: dict[str, dict]) -> str:
    parts = sorted(k for k in reqs if k == iid or k.startswith(iid + "#"))
    if not parts:
        raise KeyError(iid)
    out = []
    for k in parts:
        msgs = reqs[k]["messages"]
        head = f"--- request for part {k.split('#', 1)[1]} ---\n" if "#" in k else ""
        if len(parts) > 1 and k != parts[0]:      # same system message and rubric: keep only the user turn
            out.append(head + msgs[-1]["content"])
        else:
            out.append(head + "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs))
    if len(parts) > 1:
        out.insert(0, f"(The job had {len(parts)} separate requests, one per item; their answers were combined into "
                      "one target.)")
    return "\n\n".join(out)


SHOWN = {
    "raw": "Each candidate is shown as the annotator's final answer, the one that passed the automatic format "
           "checks (for a job of several requests: the answer to each request).",
    "target": "Each candidate is shown as the canonical target stored for training: the annotator's answer after "
              "parsing (character offsets removed; item ids are the ids of the instructions).",
}


def judge_prompt(task_id: str, instructions: str, cands: list[tuple[str, str]], show: str = "raw") -> str:
    labels = ", ".join(l for l, _ in cands)
    body = "\n\n".join(f"[{l}]\n{txt}" for l, txt in cands)
    keys = ", ".join(f'"{l}": {{...}}' for l, _ in cands)
    return f"""Several annotators (LLMs) received the same instructions and produced the candidate outputs below. {SHOWN[show]} Rate each candidate ({labels}) independently against the instructions and the source text they contain.

Task-specific focus: {FOCUS.get(task_id, "correctness and instruction adherence")}.

Scores from 1 to 5 (1 = unusable, 3 = usable but with clear flaws, 5 = fully correct):
- grounding: everything stated or extracted is supported by the source text; no invented facts, names, numbers or dates.
- completeness: everything the instructions ask for is there (all entities, events, claims, items ...); nothing important missing.
- conventions: the annotation conventions, label definitions, boundaries and output schema of the instructions are followed.
- czech: grammar, spelling, diacritics and naturalness of any text the annotator wrote (for another target language: that language); null if the candidate contains no text written by the annotator (only labels, ids or verbatim quotes).
- adherence: the requested parameters (length, number of items, style, audience, degree, language, mode) are met.
Then "overall" (1-5), "usable" (true if you would accept it as a training target as it is; minor imperfections allowed) and "errors" (at most 3 short strings naming concrete errors; empty list if none).

=== INSTRUCTIONS GIVEN TO THE ANNOTATORS ===
{instructions}

=== CANDIDATES ===
{body}

Answer with one JSON object: {{{keys}}}, each value {{"grounding": n, "completeness": n, "conventions": n, "czech": n or null, "adherence": n, "overall": n, "usable": true/false, "errors": [...]}}."""


def final_answers(run: Path) -> dict[str, dict[str, str]]:
    """instance id -> part -> the last answer with outcome ok (the one the accepted record used)."""
    out: dict = defaultdict(dict)
    for iid, parts in ledger_events(run).items():
        for part, evs in parts.items():
            ok = [e for e in evs if e["outcome"] == "ok"]
            if ok:
                out[iid][part] = ok[-1].get("output") or ""
    return out


def show_raw(parts: dict[str, str]) -> str:
    if list(parts) == ["main"]:
        return parts["main"].strip()
    return "\n".join(f"{k}: {v.strip()}" for k, v in sorted(parts.items()))


def cases_for_judging(root: Path, show: str = "raw") -> list[dict]:
    """Every case with at least one accepted target: its instructions (the baseline's attempt-1
    request; all teachers get the same prompt) and each teacher's accepted output, shown as its
    final answer (`raw`, the format the instructions asked for) or as the canonical target."""
    runs = run_dirs(root)
    out = []
    for stage in STAGES:
        mine = {t: runs[(stage, t)] for t in TEACHERS if (stage, t) in runs}
        if not mine:
            continue
        recs = {t: latest_records(r) for t, r in mine.items()}
        raw = {t: final_answers(r) for t, r in mine.items()} if show == "raw" else {}
        reqs = first_requests(mine.get(BASELINE) or next(iter(mine.values())))
        for iid in sorted(set().union(*[set(v) for v in recs.values()])):
            acc = {t: recs[t][iid] for t in recs if iid in recs[t] and recs[t][iid]["validation"]["status"] == "accepted"}
            if not acc:
                continue
            try:
                instr = instructions_of(iid, reqs)
            except KeyError:
                instr = instructions_of(iid, first_requests(mine[next(iter(acc))]))
            out.append({"case_id": iid, "task_id": iid.split("/")[0], "instructions": instr,
                        "targets": {t: show_raw(raw[t][iid]) if show == "raw" else show_target(r["target"])
                                    for t, r in acc.items()}})
    return out


def cmd_judge_requests(a) -> None:
    cases = cases_for_judging(Path(a.root), a.show)
    if a.tasks:
        cases = [c for c in cases if c["task_id"] in a.tasks]
    if a.per_task:
        by = defaultdict(list)
        for c in cases:
            by[c["task_id"]].append(c)
        rng = random.Random(a.seed)
        cases = [c for v in by.values() for c in sorted(rng.sample(v, min(a.per_task, len(v))), key=lambda c: c["case_id"])]
    out, keys, chars = [], {}, 0
    for c in cases:
        teachers = sorted(c["targets"])
        random.Random(f"{a.seed}:{c['case_id']}").shuffle(teachers)
        labels = [chr(ord("A") + i) for i in range(len(teachers))]
        prompt = judge_prompt(c["task_id"], c["instructions"], [(l, c["targets"][t]) for l, t in zip(labels, teachers)],
                              a.show)
        rid = c["case_id"]
        out.append({"id": rid, "task_id": c["task_id"], "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                                                                     {"role": "user", "content": prompt}],
                    # the judge may reason before answering (Sonnet 5.5 does on long cases): room for both
                    "max_output_tokens": 4000, "temperature": 0.0,
                    "response_format": {"type": "json_object"}})
        keys[rid] = dict(zip(labels, teachers))
        chars += len(JUDGE_SYSTEM) + len(prompt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(a.out).with_suffix(".key.json").write_text(json.dumps(keys, indent=1) + "\n", encoding="utf-8")
    est_in = chars / 3.0
    est_out = sum(250 * len(k) for k in keys.values())
    print(json.dumps({"requests": len(out), "per_task": Counter(r["task_id"] for r in out),
                      "est_prompt_tokens": int(est_in), "est_completion_tokens": est_out,
                      "est_cost_usd_at_2_10": round(est_in * 2e-6 + est_out * 10e-6, 3)}, indent=1))


def cmd_judge_run(a) -> None:
    from czech_infer.config import load_config
    from czech_gen.teacher import run_requests
    reqs = list(jsonl(Path(a.requests)))
    if a.ids:
        keep = set(Path(a.ids).read_text().split())
        reqs = [r for r in reqs if r["id"] in keep]
    if a.skip_done:
        from czech_infer.store import read_results
        done = {k for d in a.skip_done for k, v in read_results(Path(d) / "results.jsonl").items() if v["status"] == "ok"}
        reqs = [r for r in reqs if r["id"] not in done]
    ep = load_config(a.config, {"concurrency": a.concurrency} if a.concurrency else None)
    res = run_requests(ep, reqs, Path(a.out), label=str(a.requests))
    cost = sum((r.get("usage") or {}).get("cost") or 0 for r in res.values())
    print(json.dumps({"results": len(res), "ok": sum(r["status"] == "ok" for r in res.values()), "cost": cost}))


def parse_judgement(text: str | None, labels: list[str]) -> dict | None:
    from czech_gen import answers
    if not text:
        return None
    try:
        val = answers.parse_json(answers.final_answer(text))[0] if hasattr(answers, "parse_json") else json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            val = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(val, dict) or not all(isinstance(val.get(l), dict) for l in labels):
        return None
    return val


def load_judgements(judge_dirs: list[Path], key_path: Path) -> dict[str, dict[str, dict]]:
    """case id -> teacher -> the judge's scores (several run directories: a later one wins)."""
    from czech_infer.store import read_results
    keys = json.loads(key_path.read_text(encoding="utf-8"))
    out = {}
    results = {}
    for d in judge_dirs:
        results.update({k: v for k, v in read_results(Path(d) / "results.jsonl").items() if v.get("status") == "ok"})
    for rid, r in results.items():
        if rid not in keys or r.get("status") != "ok":
            continue
        val = parse_judgement(r.get("output"), list(keys[rid]))
        if val is None:
            continue
        out[rid] = {keys[rid][l]: val[l] for l in keys[rid]}
    return out


# --------------------------------------------------------------------------- report
CRITERIA = ("grounding", "completeness", "conventions", "czech", "adherence", "overall")


def boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float] | None:
    if not vals:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
    return sum(vals) / len(vals), means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def fmt_ci(ci, digits=2) -> str:
    if ci is None:
        return "–"
    m, lo, hi = ci
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def cmd_report(a) -> None:
    root = Path(a.root)
    mech = json.loads(Path(a.mechanical).read_text(encoding="utf-8"))
    judg = load_judgements(a.judge_dir, Path(a.judge_key)) if a.judge_dir else {}
    second = load_judgements(a.second_dir, Path(a.second_key)) if a.second_dir else {}
    teachers = [t for t in TEACHERS if any(t in v for v in mech.values())]
    L = []
    L.append("## Per route and teacher\n")
    L.append("first-ok: accepted at the first attempt of every part; acc: accepted after at most 3 attempts; "
             "req/inst: requests per instance (parts and retries); judged: mean overall score of the accepted "
             "targets (1-5) with a 95 % bootstrap interval; usable: share of judged accepted targets the judge "
             "would keep; yield: usable accepted targets per instance (rejected = 0); tok: prompt / completion "
             "tokens per instance (all attempts); $/1k usable: OpenRouter cost per 1,000 usable accepted targets.\n")
    L.append("| route | teacher | n | first-ok | acc | req/inst | judged overall | usable | yield | tok in/out | $/1k inst | $/1k usable |")
    L.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    summary = defaultdict(lambda: defaultdict(list))
    yields = {}
    for tid in sorted(mech):
        for t in teachers:
            m = mech[tid].get(t)
            if not m:
                continue
            n = m["instances"]
            acc_ids = m["accepted_ids"]
            judged = [judg[i][t] for i in acc_ids if i in judg and t in judg[i]]
            ov = [_num(j.get("overall")) for j in judged if _num(j.get("overall")) is not None]
            us = [bool(j.get("usable")) for j in judged]
            # yield over instances that are rejected/skipped (0) or accepted and judged
            considered = [i for i in mech[tid][t]["accepted_ids"] if i in judg and t in judg[i]]
            n_cons = n - len(acc_ids) + len(considered)
            usable_n = sum(bool(judg[i][t].get("usable")) for i in considered)
            y = usable_n / n_cons if n_cons else None
            yields[(tid, t)] = y
            cost = m["cost"]
            per_usable = cost / (y * n) * 1000 if y else None
            L.append(f"| `{tid}` | {t} | {n} | {m['first_attempt_ok'] / n:.0%} | {m['status'].get('accepted', 0) / n:.0%} "
                     f"| {m['requests'] / n:.2f} | {fmt_ci(boot_ci(ov))} | {(sum(us) / len(us)) if us else float('nan'):.0%} "
                     f"| {y if y is not None else float('nan'):.0%} | {m['prompt_tokens'] / n:,.0f} / {m['completion_tokens'] / n:,.0f} "
                     f"| {cost / n * 1000:.3f} | {per_usable if per_usable else float('nan'):.3f} |")
            for j in judged:
                for c in CRITERIA:
                    if _num(j.get(c)) is not None:
                        summary[t][c].append(_num(j[c]))
                summary[t]["usable"].append(1.0 if j.get("usable") else 0.0)
            summary[t]["first_ok"] += [1.0] * m["first_attempt_ok"] + [0.0] * (n - m["first_attempt_ok"])
            summary[t]["accepted"] += [1.0] * m["status"].get("accepted", 0) + [0.0] * (n - m["status"].get("accepted", 0))
            summary[t]["cost"].append(cost)
            summary[t]["n"].append(n)
    L.append("\n## Paired differences against the baseline (Gemma 4 31B, OpenRouter)\n")
    L.append("Δ overall: mean difference of the judged overall score on the cases where both teachers have an "
             "accepted, judged target; Δ yield: mean difference of usable-accepted (1/0) over all cases judged or "
             "rejected for both. 95 % paired bootstrap intervals; an interval excluding 0 is marked *.\n")
    others = [t for t in teachers if t != BASELINE]
    L.append("| route | " + " | ".join(f"{t}: Δ overall | {t}: Δ yield" for t in others) + " |")
    L.append("|---|" + "---|---|" * len(others))
    pooled = defaultdict(lambda: {"ov": [], "y": []})
    for tid in sorted(mech):
        if BASELINE not in mech[tid]:
            continue
        row = [f"`{tid}`"]
        for t in others:
            if t not in mech[tid]:
                row += ["–", "–"]
                continue
            b_acc, o_acc = set(mech[tid][BASELINE]["accepted_ids"]), set(mech[tid][t]["accepted_ids"])
            d_ov, d_y = [], []
            ids = set(latest_ids(mech[tid][BASELINE])) | set(latest_ids(mech[tid][t]))
            for i in sorted(ids):
                jb, jo = (judg.get(i) or {}).get(BASELINE), (judg.get(i) or {}).get(t)
                if jb and jo and _num(jb.get("overall")) is not None and _num(jo.get("overall")) is not None:
                    d_ov.append(_num(jo["overall"]) - _num(jb["overall"]))
                ub = (1.0 if jb.get("usable") else 0.0) if jb else (0.0 if i not in b_acc else None)
                uo = (1.0 if jo.get("usable") else 0.0) if jo else (0.0 if i not in o_acc else None)
                if ub is not None and uo is not None:
                    d_y.append(uo - ub)
            pooled[t]["ov"] += d_ov
            pooled[t]["y"] += d_y
            for vals in (d_ov, d_y):
                ci = boot_ci(vals)
                star = "*" if ci and (ci[1] > 0 or ci[2] < 0) else ""
                row.append(fmt_ci(ci) + star + (f" (n={len(vals)})" if vals else ""))
        L.append("| " + " | ".join(row) + " |")
    row = ["**all routes (pooled cases)**"]
    for t in others:
        for k in ("ov", "y"):
            ci = boot_ci(pooled[t][k])
            row.append(fmt_ci(ci) + ("*" if ci and (ci[1] > 0 or ci[2] < 0) else "") + f" (n={len(pooled[t][k])})")
    L.append("| " + " | ".join(row) + " |")
    L.append("\n## Overall per teacher (all routes)\n")
    L.append("| teacher | first-ok | accepted | " + " | ".join(CRITERIA) + " | usable | cost $ | instances |")
    L.append("|---|---:|---:|" + "---|" * len(CRITERIA) + "---:|---:|---:|")
    for t in teachers:
        sm = summary[t]
        L.append(f"| {t} | {sum(sm['first_ok']) / len(sm['first_ok']):.1%} | {sum(sm['accepted']) / len(sm['accepted']):.1%} | "
                 + " | ".join(fmt_ci(boot_ci(sm[c])) for c in CRITERIA)
                 + f" | {sum(sm['usable']) / max(1, len(sm['usable'])):.1%} | {sum(sm['cost']):.3f} | {sum(sm['n'])} |")
    L.append("\n## Rejections and first-attempt problems\n")
    L.append("| route | teacher | final rejections (reason classes) | first-attempt problems |")
    L.append("|---|---|---|---|")
    for tid in sorted(mech):
        for t in teachers:
            m = mech[tid].get(t)
            if not m:
                continue
            rr = "; ".join(f"{k} ({v})" for k, v in Counter(m["reject_reasons"]).most_common(3))
            fp = "; ".join(f"{k} ({v})" for k, v in Counter(m["first_attempt_problems"]).most_common(3))
            if rr or fp:
                L.append(f"| `{tid}` | {t} | {rr or '–'} | {fp or '–'} |")
    L.append("\n## Upstream providers (OpenRouter routing, all requests)\n")
    prov = defaultdict(Counter)
    for tid in mech:
        for t in teachers:
            if t in mech[tid]:
                prov[t].update(mech[tid][t]["providers"])
    for t in teachers:
        L.append(f"- {t}: " + ", ".join(f"{k} {v}" for k, v in prov[t].most_common()))
    if second:
        L.append("\n## Second judge (agreement on the subset)\n")
        pairs, agree_u, n_u, pref_agree, pref_n = [], 0, 0, 0, 0
        for i, by in second.items():
            if i not in judg:
                continue
            for t, j2 in by.items():
                j1 = judg[i].get(t)
                if not j1:
                    continue
                if _num(j1.get("overall")) is not None and _num(j2.get("overall")) is not None:
                    pairs.append((_num(j1["overall"]), _num(j2["overall"])))
                n_u += 1
                agree_u += bool(j1.get("usable")) == bool(j2.get("usable"))
            ts = [t for t in by if t in judg[i]]
            for x in range(len(ts)):
                for y in range(x + 1, len(ts)):
                    a1 = _num(judg[i][ts[x]].get("overall")) - _num(judg[i][ts[y]].get("overall"))
                    a2 = _num(by[ts[x]].get("overall")) - _num(by[ts[y]].get("overall"))
                    if a1 != 0 or a2 != 0:
                        pref_n += 1
                        pref_agree += (a1 > 0) == (a2 > 0) and a1 != 0 and a2 != 0
        if pairs:
            mx = sum(p[0] for p in pairs) / len(pairs)
            my = sum(p[1] for p in pairs) / len(pairs)
            cov = sum((p[0] - mx) * (p[1] - my) for p in pairs)
            vx = sum((p[0] - mx) ** 2 for p in pairs) ** 0.5
            vy = sum((p[1] - my) ** 2 for p in pairs) ** 0.5
            r = cov / (vx * vy) if vx and vy else float("nan")
            exact = sum(p[0] == p[1] for p in pairs) / len(pairs)
            within1 = sum(abs(p[0] - p[1]) <= 1 for p in pairs) / len(pairs)
            L.append(f"{len(second)} cases, {len(pairs)} judged targets. Overall score: mean {mx:.2f} (primary) vs "
                     f"{my:.2f} (second), Pearson r = {r:.2f}, identical {exact:.0%}, within 1 point {within1:.0%}. "
                     f"Usable verdict agreement {agree_u / max(1, n_u):.0%} ({n_u} targets). Pairwise preference "
                     f"between teachers of one case (pairs where either judge has a preference): same strict "
                     f"preference {pref_agree}/{pref_n}.")
    if a.alt_dir:
        alt = load_judgements(a.alt_dir, Path(a.judge_key))
        L.append("\n## Same judge, candidates shown as canonical targets instead of final answers\n")
        L.append("Routes judged both ways: mean overall and usable share of the same accepted outputs (same "
                 "candidate order), canonical-target display -> final-answer display (the primary results above).\n")
        L.append("| route | teacher | n | overall: target -> answer | usable: target -> answer | Δ overall vs baseline: target -> answer |")
        L.append("|---|---|---:|---|---|---|")
        changed = {c.split("/")[0] for c in alt if c in judg and alt[c] != judg[c]}
        for tid in sorted(changed):
            ids = [c for c in alt if c.startswith(tid + "/") and c in judg]
            for t in teachers:
                pairs = [(alt[c][t], judg[c][t]) for c in ids if t in alt[c] and t in judg[c]]
                if not pairs:
                    continue
                o = [(_num(x.get("overall")), _num(y.get("overall"))) for x, y in pairs]
                u = [(bool(x.get("usable")), bool(y.get("usable"))) for x, y in pairs]
                d = ""
                if t != BASELINE:
                    dd = [(_num(alt[c][t]["overall"]) - _num(alt[c][BASELINE]["overall"]),
                           _num(judg[c][t]["overall"]) - _num(judg[c][BASELINE]["overall"]))
                          for c in ids if all(x in alt[c] and x in judg[c] for x in (t, BASELINE))]
                    d = f"{sum(x for x, _ in dd) / len(dd):+.2f} -> {sum(y for _, y in dd) / len(dd):+.2f}" if dd else ""
                L.append(f"| `{tid}` | {t} | {len(pairs)} | {sum(x for x, _ in o) / len(o):.2f} -> {sum(y for _, y in o) / len(o):.2f} "
                         f"| {sum(x for x, _ in u) / len(u):.0%} -> {sum(y for _, y in u) / len(u):.0%} | {d} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")



# --------------------------------------------------------------------------- re-trials on the case set
def cmd_seed_cases(a) -> None:
    """Copy the case-set instances of the tasks of a new run into its (empty) instances.jsonl, so
    that a later prompt or teacher re-trial answers exactly the same cases (#66 wave 2). Every run
    excludes the registered case sets (benchmark/extra_exclusions.yaml); the run config's
    `case_set` lifts this one for the evaluation run, and copying (rather than sampling) keeps the
    cases when a sampler version changed. The copied instances keep their ids and inputs, checked
    against the case manifest (input sha256). The new run must be evaluation-only and must exist
    (run.json, made by `czech-gen generate --config ... --out ...`) and have no instances yet."""
    run, src = Path(a.run), Path(a.source)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    parts = meta["fingerprint_parts"]
    if parts.get("purpose") != "heldout_evaluation" or parts.get("splits") != ["validation"]:
        raise SystemExit(f"{run}: only an evaluation run (purpose heldout_evaluation, validation split) may take cases")
    if Path(parts.get("case_set") or "").parent != Path(a.cases).relative_to(REPO):
        raise SystemExit(f"{run}: the run config needs case_set: {Path(a.cases).relative_to(REPO)}/exclusions.json "
                         "(else every case is excluded from its pool)")
    inst_path = run / "instances.jsonl"
    if inst_path.exists() and inst_path.stat().st_size:
        raise SystemExit(f"{inst_path}: not empty")
    cases = {c["case_id"]: c for c in jsonl(Path(a.cases) / "cases.jsonl")}
    tasks = set(parts["specs"])
    out, n = [], Counter()
    for inst in jsonl(src / "instances.jsonl"):
        cid = f"{inst['task_id']}/{inst['instance_id'].split('/', 1)[-1]}"
        if inst["task_id"] not in tasks or cid not in cases:
            continue
        if sha256(inst["input"]) != cases[cid]["input_sha256"]:
            raise SystemExit(f"{cid}: the input differs from the case manifest")
        if hosted_problem(inst) and a.hosted:
            raise SystemExit(f"{cid}: {hosted_problem(inst)}")
        out.append(inst)
        n[inst["task_id"]] += 1
    with open(inst_path, "a", encoding="utf-8") as f:
        for inst in out:
            f.write(json.dumps(inst, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(n.items()))))


def latest_ids(m: dict) -> list[str]:
    return list(m.get("all_ids") or m["accepted_ids"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inventory")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_inventory)
    p = sub.add_parser("configs")
    p.add_argument("--out", required=True)
    p.add_argument("--root", help="directory of the run directories (resolves upstream_runs); default: siblings")
    p.add_argument("--teachers", nargs="+", default=list(TEACHERS))
    p.set_defaults(fn=cmd_configs)
    p = sub.add_parser("cost")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_cost)
    p = sub.add_parser("manifest")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("evaluate")
    p.add_argument("--root", required=True, help="directory of the tb142 run directories")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("judge-requests")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--per-task", type=int, help="sample at most this many cases per task")
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--show", choices=["raw", "target"], default="raw",
                   help="candidates as the teacher's final answers (default) or as canonical targets (the first "
                        "pilot judgement: the judge then penalized the target format, see the report)")
    p.set_defaults(fn=cmd_judge_requests)
    p = sub.add_parser("judge-run")
    p.add_argument("--requests", required=True)
    p.add_argument("--config", required=True, help="judge endpoint config")
    p.add_argument("--out", required=True, help="resumable czech-infer run directory")
    p.add_argument("--ids", help="file with the request ids to run (default: all)")
    p.add_argument("--skip-done", nargs="*", default=[], help="run directories whose ok results are not repeated")
    p.add_argument("--concurrency", type=int)
    p.set_defaults(fn=cmd_judge_run)
    p = sub.add_parser("report")
    p.add_argument("--mechanical", required=True, help="output of evaluate")
    p.add_argument("--root", required=True)
    p.add_argument("--judge-dir", nargs="+", help="primary judge czech-infer run directories")
    p.add_argument("--judge-key", help="the .key.json of the judge requests")
    p.add_argument("--second-dir", nargs="+")
    p.add_argument("--second-key")
    p.add_argument("--alt-dir", nargs="+", help="judgements of the same cases with candidates shown as targets")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("seed-cases", help="copy case-set instances into a new evaluation run (prompt re-trials)")
    p.add_argument("--run", required=True, help="the new run directory (run.json present, no instances)")
    p.add_argument("--source", required=True, help="a run directory holding the case instances (tb142-routes.*)")
    p.add_argument("--cases", default=str(REPO / "benchmark" / "teacher-routes-0.1"), type=lambda x: str(Path(x).resolve()))
    p.add_argument("--hosted", action="store_true", help="the new run uses a hosted teacher: check the source policy")
    p.set_defaults(fn=cmd_seed_cases)
    args = ap.parse_args()
    args.fn(args)
