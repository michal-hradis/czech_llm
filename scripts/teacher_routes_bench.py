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

The full benchmark (teacher-routes-0.2: inventory2, plan, run, freeze, check, evaluate2,
judge2-requests, gold-morph, gold-translate, report2) is described in
docs/experiments/142/benchmark.md ("Full benchmark: how to run").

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
    if not (run / "teacher" / "ledger.jsonl").exists():
        return {}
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
    if not (run / "teacher" / "ledger.jsonl").exists():      # a run without teacher tasks
        return out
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
    # teacher-routes-0.2: further routes of the extended benchmark
    "rw.register_transfer": "meaning preserved, text moved to the requested register (formal/informal/...) "
                            "consistently, no added facts, natural Czech",
    "rw.shorten": "the most important content kept within the requested length; no added facts; fluent Czech",
    "sum.title": "the title fits the main content, is specific, in the requested style and length; no invented facts",
    "sum.keywords_generate": "keywords are relevant, specific, cover the main topics, in the requested number and form",
    "ext.keyphrases": "key phrases occur in the text (as required), are the most important ones, requested number",
    "ext.custom_entities": "every mention of the defined entity types found with exact boundaries; nothing outside "
                           "the definitions",
    "tr.constrained_translate": "accurate, fluent translation that uses every required term/constraint exactly as "
                                "requested",
    "cls.sentiment_stance": "the sentiment/stance label fits the text and the definitions; target respected",
    "cls.custom_categories": "the chosen categories fit the text and the given definitions; mode (single/multi) respected",
    "sum.structured": "every requested field filled faithfully from the text; nothing invented; requested structure",
    "sum.extractive": "the selected sentences are the most informative ones and the requested number",
    "sum.focused": "the summary covers what the query asks for, from the passages only; requested length",
    "ret.query_classify": "the query labels follow the label definitions",
    "ret.relevant_span_highlight": "the highlighted spans are exactly the parts that answer the query; none missing",
    "ret.evidence_sufficiency": "the sufficiency decision is right for the passages (do they contain the answer?), "
                                "with the right missing information named",
    "sem.multi_passage_qa": "the answer combines the passages correctly, cites them, recognizes unanswerable",
    "sem.claim_verify": "the verdict (supported/refuted/not enough info) is right for the evidence, with the right "
                        "evidence cited",
    "sem.nli": "the entailment label is right for the premise and hypothesis",
    "ext.coreference": "mentions grouped into the right entities; boundaries and pronouns correct",
    "ext.schema_records": "records filled from the text according to the schema; nothing invented",
    "gen.brief_for_text": "the brief is specific to the text (content, form, style), would let a writer produce a "
                          "text like it, and does not copy the text",
    "morph.lemmatize": "every lemma correct for the word in context under the requested convention",
    "lex.word_sense": "the chosen sense fits the word in this context and the given sense inventory",
    "hist.archaism_explain": "the archaic words found and explained correctly (modern equivalent fits the context)",
    "ext.entity_link": "each mention linked to the right entry (or none when no candidate fits)",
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
    meta_p = Path(a.requests).with_suffix(".meta.json")      # written by judge2-requests
    if meta_p.exists():
        from czech_gen.policy import is_hosted
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if is_hosted(ep) and (not meta.get("hosted_endpoint") or meta.get("local_only_cases")):
            raise SystemExit(f"{a.requests} was built for a local judge (it may hold local_only cases); "
                             f"{a.config} is hosted")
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
    `evaluates_benchmarks` lifts this one for the evaluation run, and copying (rather than sampling) keeps the
    cases when a sampler version changed. The copied instances keep their ids and inputs, checked
    against the case manifest (input sha256). The new run must be evaluation-only and must exist
    (run.json, made by `czech-gen generate --config ... --out ...`) and have no instances yet."""
    run, src = Path(a.run), Path(a.source)
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    parts = meta["fingerprint_parts"]
    if parts.get("purpose") != "heldout_evaluation" or parts.get("splits") != ["validation"]:
        raise SystemExit(f"{run}: only an evaluation run (purpose heldout_evaluation, validation split) may take cases")
    version = json.loads((Path(a.cases) / "exclusions.json").read_text(encoding="utf-8"))["benchmark_version"]
    if version not in (parts.get("evaluates_benchmarks") or []):
        raise SystemExit(f"{run}: the run config needs evaluates_benchmarks: [{version}] "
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


# =========================================================================== extended benchmark
# teacher-routes-0.2 (#142 full benchmark): the same machinery as the pilot (production specs run
# unchanged by czech_gen runs, one config copy per teacher), generalised to
#   * a re-runnable inventory of every generation config (production and trial-only routes);
#   * a route selection (configs/teacher_bench/teacher-routes-0.2.yaml) resolved against the
#     latest production config of each route, with per-route quotas;
#   * two access strata: `open` (redistribution allowed: local and hosted teachers) and
#     `local_only` (restricted / noncommercial / unknown sources, incl. real OCR: local teachers
#     and local judges only, enforced by czech_gen.policy);
#   * derived routes in depth stages built from the baseline teacher's upstream records;
#   * frozen cases (ids, provenance, input and request hashes) and an extra exclusion manifest;
#   * strict judge validation, paired completeness, cost per usable accepted example.
# Every run is purpose heldout_evaluation (validation split; export, presentation and czech_train
# refuse its records), so no candidate, reference or judge output can become training data.

SELECTION_DEFAULT = "configs/teacher_bench/teacher-routes-0.2.yaml"
# licence strata, reported separately. `local_only` (restricted, noncommercial, unknown) was local
# teachers and judges only until 2026-12-28; czech_gen.policy.HOSTED_CLASSES now admits every class,
# so hosted teachers and judges get both strata (the name stays: it is part of the unit names)
STRATA = {"open": ["allowed"], "local_only": ["restricted", "noncommercial", "unknown"]}

# route (generator) -> the #33 workstream issue that introduced or reworked it
ISSUE = {
    "sense_teacher": "#34", "relation_fit_teacher": "#34", "phrase_explain_teacher": "#34",
    "archaism_gloss_teacher": "#34", "archaism_teacher": "#34", "orthography_teacher": "#34",
    "orthography_teacher_strict": "#34", "orthography_teacher_conservative": "#34", "ocr_teacher": "#34",
    "ocr_teacher_conservative": "#34", "modernize": "#34",
    "entity_link_checked": "#14", "custom_entities_teacher": "#14", "coref_teacher": "#14",
    "rename_teacher": "#14", "ner_teacher": "#14/#136",
    "multi_hop_teacher": "#35", "iterative_search_teacher": "#35", "expansion_teacher": "#35",
    "expansion_corpus_teacher": "#35", "search_bundle": "#35", "grounded_answer_teacher": "#35",
    "sufficiency_teacher": "#35", "query_bundle": "#35", "relevance_grades": "#35/#136",
    "student_assessment": "#36", "claim_reverifier": "#36", "nli_reverifier": "#36", "claim_verifier": "#36",
    "nli_verifier": "#36", "assertion_status_teacher": "#36",
    "brief_teacher": "#141", "translate_items_teacher": "#107",
}
# judged usable yield of the pilot baseline (teacher-routes-0.1, Gemma 31B hosted; report section 5)
PILOT_YIELD = {"hist.modernize": 0.37, "ext.events": 0.40, "ret.query_generate": 0.41, "rw.paraphrase": 0.47,
               "rw.simplify": 0.50, "sum.abstractive": 0.53, "ext.atomic_claims": 0.57, "gen.question_for_answer": 0.64,
               "ext.relations": 0.63, "ret.grounded_answer": 0.70, "ret.relevance_classify": 0.73, "ext.ner": 0.75,
               "tr.translate": 0.80, "cls.topic": 0.96}
NO_TEACHER = {"deterministic": "deterministic target (no teacher)", "annotation": "gold annotation (no teacher)",
              "tool": "tool annotation (no teacher)", "projection": "projected from upstream records (no new call)",
              "hybrid": "deterministic target on upstream teacher records (no new call)"}


def git_times(paths: list[Path]) -> dict[str, float]:
    """Repository path -> time of its last commit; modified or untracked files: their mtime (so a
    new wave-2 config counts as the latest)."""
    import os
    import subprocess
    out: dict[str, float] = {}
    try:
        log = subprocess.run(["git", "-C", str(REPO), "log", "--format=@%ct", "--name-only", "--", "configs/generation"],
                             capture_output=True, text=True, check=True).stdout
        t = None
        for line in log.splitlines():
            if line.startswith("@"):
                t = float(line[1:])
            elif line.strip() and line.strip() not in out:
                out[line.strip()] = t
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "configs/generation"],
                               capture_output=True, text=True, check=True).stdout
        dirty_paths = {ln[3:].strip() for ln in dirty.splitlines()}
    except (OSError, subprocess.CalledProcessError):
        dirty_paths = set()
    res = {}
    for p in paths:
        rel = str(p.relative_to(REPO)) if p.is_absolute() and REPO in p.parents else str(p)
        res[rel] = os.path.getmtime(p) if rel in dirty_paths or rel not in out else out[rel]
    return res


def config_index(gen_dir: Path | None = None) -> list[dict]:
    """Every generation config: {path, stem, mode, time, cfg}, newest first."""
    files = sorted((gen_dir or REPO / "configs/generation").glob("*.yaml"))
    times = git_times(files)
    out = []
    for f in files:
        cfg = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        if not isinstance(cfg.get("tasks"), dict):
            continue
        rel = str(f.relative_to(REPO)) if REPO in f.parents else str(f)
        out.append({"path": rel, "stem": f.stem, "mode": cfg.get("mode"), "time": times.get(rel, 0.0), "cfg": cfg,
                    "sha256": sha256(f.read_text(encoding="utf-8"))})
    out.sort(key=lambda c: (-(c["time"] or 0.0), c["stem"]))
    return out


def generator_kind(gname: str) -> str:
    from czech_gen import registry
    from czech_gen.interfaces import TeacherGenerator
    g = registry.GENERATORS[gname](None)
    kind = "teacher" if isinstance(g, TeacherGenerator) else g.method
    if "projection" in gname or "from_grades" in gname:
        kind = "projection"
    return kind


def inventory_rows(index: list[dict] | None = None) -> list[dict]:
    """One row per (task, generator): kind, production configs (latest first) with the latest
    production n, trial-only configs, upstream tasks, versions, evidence, issue, priority."""
    from czech_gen import registry
    from czech_gen.interfaces import TeacherGenerator
    index = index if index is not None else config_index()
    pilot = {(t, s.get("generator")) for c in index if c["stem"].startswith("tb142_routes")
             for t, s in c["cfg"]["tasks"].items()}
    rows: dict = {}
    for c in index:
        for tid, spec in c["cfg"]["tasks"].items():
            gname = spec.get("generator")
            if gname not in registry.GENERATORS:
                continue
            r = rows.setdefault((tid, gname), {"task": tid, "generator": gname, "kind": generator_kind(gname),
                                               "route": spec.get("route") or "", "production": [], "trial": [],
                                               "n_latest": 0, "n_sum": 0, "from": set()})
            if c["mode"] == "production":
                if not r["production"]:
                    r["n_latest"] = int(spec.get("n", 0))
                r["production"].append(c["stem"])
                r["n_sum"] += int(spec.get("n", 0))
            elif not c["stem"].startswith("tb142"):
                r["trial"].append(c["stem"])
            r["from"].update(from_tasks_of(spec))
    for gname, cls in registry.GENERATORS.items():          # registered teachers without any config
        g = cls(None)
        if isinstance(g, TeacherGenerator) and not any(k[1] == gname for k in rows) and gname != "summary_teacher":
            rows[("?", gname)] = {"task": "?", "generator": gname, "kind": "teacher", "route": "", "production": [],
                                  "trial": [], "n_latest": 0, "n_sum": 0, "from": set()}
    out = []
    for (tid, gname), r in rows.items():
        g = registry.GENERATORS[gname](None)
        r["version"] = g.version
        r["prompt_version"] = getattr(g, "prompt_version", None) if r["kind"] == "teacher" else None
        r["from"] = sorted(r["from"])
        r["needs_teacher"] = r["kind"] == "teacher"
        r["no_teacher_reason"] = NO_TEACHER.get(r["kind"], "") if not r["needs_teacher"] else ""
        ev = []
        if tid in EVIDENCE:
            ev.append(EVIDENCE[tid])
        if (tid, gname) in pilot:
            ev.append("teacher-routes-0.1")
        r["evidence"] = ", ".join(ev)
        r["issue"] = ISSUE.get(gname, "")
        r["status"] = ("production" if r["production"] else "trial only" if r["trial"] else "no config")
        r["priority"] = route_priority(r) if r["needs_teacher"] else 0.0
        out.append(r)
    out.sort(key=lambda r: (not r["needs_teacher"], -r["priority"], r["task"], r["generator"]))
    return out


def from_tasks_of(spec: dict) -> list[str]:
    up = spec.get("from_task")
    return [] if up is None else [up] if isinstance(up, str) else list(up)


def route_priority(r: dict) -> float:
    """Heuristic order of the teacher routes for the selection: volume (log10 of the latest
    production n, or 3 for a trial-only route), no comparative evidence (+2), a route of the
    current expansion issues (+1.5), low judged yield in the pilot (difficulty, up to +1.5)."""
    import math
    vol = math.log10(max(r["n_latest"], 100)) if r["production"] else 3.0
    score = vol
    if not r["evidence"]:
        score += 2.0
    if r["issue"]:
        score += 1.5
    y = PILOT_YIELD.get(r["task"])
    if y is not None and r["evidence"]:
        score += max(0.0, (0.8 - y) * 3.5)
    if r["status"] == "no config":
        score -= 3.0
    return round(score, 2)


def cmd_inventory2(a) -> None:
    rows = inventory_rows()
    sel = load_selection(a.selection) if a.selection and Path(a.selection).exists() else None
    chosen = {(r["task"], r["generator"]) for r in (sel or {}).get("routes", [])}
    teacher_rows = [r for r in rows if r["needs_teacher"]]
    L = ["# Teacher-route inventory (#142), generated by `scripts/teacher_routes_bench.py inventory2`\n",
         "Every task spec of `configs/generation/*.yaml` with a registered generator, plus registered "
         "teacher generators without a config. Production: configs with `mode: production`, newest first "
         "(last commit, or file time if uncommitted); *n latest* is the n of the newest production config, "
         "*n sum* sums all production configs (earlier runs included). Re-run after new configs land.\n",
         "Kinds that need no teacher call in the benchmark: " + "; ".join(f"**{k}**: {v}" for k, v in NO_TEACHER.items()) + ".\n",
         f"Priority (teacher routes only): {route_priority.__doc__.split(':', 1)[1].strip()}\n",
         "## Teacher routes\n",
         "| task | generator | status | n latest | n sum | latest production config | trial configs | upstream | version / prompt | evidence | issue | priority | selected |",
         "|---|---|---|---:|---:|---|---|---|---|---|---|---:|---|"]
    for r in teacher_rows:
        L.append(f"| `{r['task']}` | `{r['generator']}` | {r['status']} | {r['n_latest']:,} | {r['n_sum']:,} "
                 f"| {r['production'][0] if r['production'] else ''} | {', '.join(r['trial'][:3])} | {', '.join(r['from'])} "
                 f"| {r['version']} / {r['prompt_version']} | {r['evidence'] or '–'} | {r['issue']} | {r['priority']:.2f} "
                 f"| {'yes' if (r['task'], r['generator']) in chosen else ''} |")
    L += ["\n## Routes that need no teacher in the benchmark\n",
          "| task | generator | kind | why no teacher | n latest | upstream | latest production config |", "|---|---|---|---|---:|---|---|"]
    for r in rows:
        if not r["needs_teacher"]:
            L.append(f"| `{r['task']}` | `{r['generator']}` | {r['kind']} | {r['no_teacher_reason']} | {r['n_latest']:,} "
                     f"| {', '.join(r['from'])} | {r['production'][0] if r['production'] else '(' + ', '.join(r['trial'][:2]) + ')'} |")
    kinds = Counter(r["kind"] for r in rows)
    L.insert(4, "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) +
             f"; teacher routes with a production config: {sum(1 for r in teacher_rows if r['production'])}, "
             f"trial only: {sum(1 for r in teacher_rows if r['status'] == 'trial only')}, "
             f"no config: {sum(1 for r in teacher_rows if r['status'] == 'no config')}.\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=list) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "kinds": kinds, "teacher_routes": len(teacher_rows),
                      "selected": len(chosen)}, indent=1))


# --------------------------------------------------------------------------- selection and plan
def load_selection(path: str | Path) -> dict:
    sel = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k in ("benchmark_version", "prefix", "dataset_version", "routes", "teachers", "baseline"):
        if k not in sel:
            raise SystemExit(f"{path}: missing {k}")
    if sel["baseline"] not in sel["teachers"]:
        raise SystemExit(f"{path}: baseline {sel['baseline']} is not a teacher")
    dotted = [t for t in sel["teachers"] if "." in t or "/" in t]
    if dotted:
        raise SystemExit(f"{path}: teacher names {dotted} may not contain '.' or '/' (they end run directory names)")
    return sel


def teacher_entries(sel: dict) -> dict[str, dict]:
    """Teacher name -> {endpoint, base_url?, concurrency?, hosted, evaluation_only, enabled, server}."""
    from czech_gen.policy import is_hosted
    from czech_infer.config import load_config as load_ep
    out = {}
    for name, t in sel["teachers"].items():
        prof = {k: t[k] for k in ("endpoint", "base_url", "concurrency") if t.get(k) is not None}
        ep = load_ep(prof["endpoint"], {k: v for k, v in prof.items() if k != "endpoint"})
        out[name] = {"profile": prof, "hosted": is_hosted(ep), "model": ep.model,
                     "evaluation_only": bool(t.get("evaluation_only")), "enabled": t.get("enabled", True),
                     "server": t.get("server"), "role": t.get("role", "")}
    if out[sel["baseline"]]["hosted"]:
        raise SystemExit("the baseline (case-building) teacher must be local: it also answers the local_only cases")
    return out


def _clean_teacher(*layers) -> dict:
    out = {}
    for layer in layers:
        if isinstance(layer, dict):
            out.update({k: v for k, v in layer.items() if k != "profile"})
    return out


def resolve_routes(sel: dict, index: list[dict] | None = None) -> list[dict]:
    """The selected routes with the spec they run: inline `spec`, the named `source` config, or
    the newest production config with the task and generator (else the newest trial config,
    flagged `trial`). Upstream tasks of derived routes that are not selected are added (role
    upstream). Depth: 0 for root routes, 1 + the depth of the upstream otherwise; group: routes of
    one task id with another generator go to a later group (one spec per task id and config)."""
    index = index if index is not None else config_index()
    by_stem = {c["stem"]: c for c in index}

    def find(task, gname, source=None):
        cands = [by_stem[source]] if source else [c for c in index if c["mode"] == "production"] + \
            [c for c in index if c["mode"] != "production" and not c["stem"].startswith("tb142")]
        for c in cands:
            spec = c["cfg"]["tasks"].get(task)
            if spec is not None and (gname is None or spec.get("generator") == gname):
                return c, spec
        raise SystemExit(f"route {task} / {gname}: no config has it" + (f" ({source})" if source else ""))

    routes = []
    for r in sel["routes"]:
        if "spec" in r:
            c, spec = {"path": "(inline)", "stem": "inline", "mode": "inline", "sha256": sha256(r["spec"]), "cfg": {}}, r["spec"]
        else:
            c, spec = find(r["task"], r.get("generator"), r.get("source"))
        routes.append(_route(sel, r, c, spec))
    tasks = {x["task"] for x in routes}
    k = 0
    while k < len(routes):                       # add missing upstream tasks (from the same config if it has them)
        x = routes[k]
        for up in from_tasks_of(x["spec"]):
            if up in tasks:
                continue
            src = by_stem.get(x["source_stem"])
            if src and up in src["cfg"]["tasks"]:
                c, spec = src, src["cfg"]["tasks"][up]
            else:
                c, spec = find(up, None)
            quota = int(round(max(y["quota"] for y in routes if up in from_tasks_of(y["spec"])) * sel.get("upstream_factor", 1.5)))
            routes.append(_route(sel, {"task": up, "generator": spec.get("generator"), "quota": quota, "role": "upstream",
                                       "why": f"upstream of {x['task']}"}, c, spec))
            tasks.add(up)
        k += 1
    by_task = {}
    for x in routes:
        by_task.setdefault(x["task"], []).append(x)
    for xs in by_task.values():                  # groups: a, b, ... for a task's further generators
        for i, x in enumerate(sorted(xs, key=lambda y: y.get("group") or "")):
            x["group"] = x.get("group") or "abcdefgh"[i]
    depth: dict[str, int] = {}

    def depth_of(x, seen=()):
        # a route deriving from its own task id (e.g. criterion grades over the relevance records of
        # another generator) reads that task's group-a route, one depth earlier
        key = (x["task"], x["group"])
        if key in seen:
            raise SystemExit(f"from_task cycle at {x['task']}")
        ups = from_tasks_of(x["spec"])
        if not ups:
            return 0
        d = 0
        for up in ups:
            want = (x.get("upstream_generator") or {}).get(up)   # records of another generator of the task
            prim = [y for y in by_task[up] if (y["generator"] == want if want else y["group"] == "a")]
            if not prim:
                raise SystemExit(f"{x['task']}: upstream {up} has no " + (f"{want} route" if want else "group-a route"))
            x.setdefault("upstream_groups", {})[up] = prim[0]["group"]
            if prim[0] is x:
                raise SystemExit(f"{x['task']} / {x['generator']}: derives from its own task, so it cannot be the "
                                 f"task's group-a route (select the upstream generator first)")
            d = max(d, depth_of(prim[0], seen + (key,)) + 1)
        return d

    # a derived route in a later group (a second generator of its task) is a leaf: downstream
    # routes and upstream_runs only read group-a units
    for x in routes:
        x["depth"] = depth_of(x)
        depth[x["task"]] = x["depth"]
    return routes


def _route(sel: dict, r: dict, c: dict, spec: dict) -> dict:
    spec = copy.deepcopy(spec)
    spec.pop("n", None)
    gname = spec.get("generator")
    fam = r["task"].split(".", 1)[0]
    src_cfg = c.get("cfg") or {}
    teacher = _clean_teacher(src_cfg.get("teacher"), (src_cfg.get("families") or {}).get(fam), spec.get("teacher"))
    teacher.pop("max_attempts", None)            # the benchmark's own (selection max_attempts)
    if teacher:
        spec["teacher"] = teacher
    else:
        spec.pop("teacher", None)
    for k, v in (r.get("override") or {}).items():
        spec[k] = v
    return {"task": r["task"], "generator": gname, "spec": spec, "quota": int(r.get("quota", sel.get("default_quota", 50))),
            "local_share": float(r.get("local_share", sel.get("local_share", 0.3))), "role": r.get("role", "selected"),
            "why": r.get("why", ""), "group": r.get("group"), "upstream_generator": dict(r.get("upstream_generator") or {}),
            "source": c["path"], "source_stem": c["stem"],
            "source_mode": c["mode"], "source_sha256": c["sha256"], "trial": c["mode"] != "production",
            "source_rules": list(src_cfg.get("source_rules") or []),
            "resource_documents": list(src_cfg.get("resource_documents") or [])}


def stratum_pool(sel: dict, stratum: str, source_rules: list[str], resources: list[str], dataset_dir: Path | None = None):
    """The validation pool of a stratum as its runs see it (exclusions with the registered extra
    manifests except the benchmark's own, source rules, resource documents, redistribution)."""
    from czech_gen.pool import SourcePool
    from czech_gen.run import RESOURCE_DOCUMENTS, load_exclusions
    cfg = base_config(sel, stratum, source_rules, resources)
    pool = SourcePool.from_dataset(sel["dataset_version"], load_exclusions(cfg), ["validation"], dataset_dir=dataset_dir,
                                   redistribution=STRATA[stratum])
    if source_rules:
        pool.apply_source_rules(source_rules)
    for name in resources:
        docs, sha = RESOURCE_DOCUMENTS[name]()
        pool.add_resource_documents(docs, name, sha)
    pool.restrict_redistribution(STRATA[stratum])
    return pool


def base_config(sel: dict, stratum: str, source_rules: list[str], resources: list[str]) -> dict:
    cfg = {"name": None, "mode": "smoke", "purpose": "heldout_evaluation", "dataset_version": sel["dataset_version"],
           "exclusions": sel.get("exclusions"), "splits": ["validation"], "redistribution": list(STRATA[stratum]),
           "evaluates_benchmarks": [sel["benchmark_version"]], "seed": int(sel.get("seed", 142))}
    if sel.get("exclusions_fixture"):              # tests only (smoke)
        cfg.pop("exclusions")
        cfg["exclusions_fixture"] = sel["exclusions_fixture"]
    if source_rules:
        cfg["source_rules"] = list(source_rules)
    if resources:
        cfg["resource_documents"] = list(resources)
    return cfg


def adjust_mixture(spec: dict, task: str, pool, cat) -> tuple[dict | None, dict]:
    """The spec for this stratum's pool: mixture cells without an eligible document dropped (the
    rest keep their weights); None if no document is eligible. Returns (spec, info)."""
    from czech_gen.sample import SpecError, resolve_spec, stratum_of
    try:
        res = resolve_spec(cat, task, {**spec, "n": 1})
    except SpecError as e:
        return None, {"error": str(e)}
    elig = pool.eligible(res["select"])
    mix = spec.get("mixture")
    if not mix:
        return (spec if elig else None), {"eligible": len(elig)}
    cells = Counter(stratum_of(d, mix) for d in elig)
    keep = {c: w for c, w in mix["weights"].items() if cells.get(c)}
    info = {"eligible": len(elig), "cells": {c: cells.get(c, 0) for c in mix["weights"]},
            "dropped_cells": sorted(set(mix["weights"]) - set(keep))}
    if not keep:
        return None, info
    out = copy.deepcopy(spec)
    out["mixture"] = {**mix, "weights": keep}
    return out, info


# instance strata whose values are model output (a teacher-written query of an upstream record),
# hashed in the committed case manifest: no model output or source text enters the repository
FREE_TEXT_STRATA = ("need_query",)


def frozen_strata(strata: dict | None) -> dict:
    out = {}
    for k, v in (strata or {}).items():
        if not isinstance(v, (str, int, float, bool)):
            continue
        out[k] = "sha256:" + sha256(v)[:16] if k in FREE_TEXT_STRATA and isinstance(v, str) else v
    return out


def unit_name(sel: dict, stratum: str, depth: int, group: str) -> str:
    return f"{sel['prefix']}-{stratum.replace('_', '')}-d{depth}{'' if group == 'a' else group}"


def cmd_plan(a, dataset_dir: Path | None = None) -> dict:
    """Resolve the selection and write one run config per (stratum, depth, group) unit and teacher
    into --out, plus plan.json. Only `name` and `teacher.profile` differ between the teachers of
    a unit (neither is in the run fingerprint), so all its runs answer identical instances."""
    from czech_tasks import catalogue as catmod
    sel = load_selection(a.selection)
    teachers = teacher_entries(sel)
    routes = resolve_routes(sel)
    cat = catmod.load()
    rules = list(dict.fromkeys(x for r in routes for x in r["source_rules"]))
    resources = list(dict.fromkeys(x for r in routes for x in r["resource_documents"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    units: dict = {}
    strata = sel.get("strata", list(STRATA))
    adjusted: dict = {}
    for stratum in strata:
        pool = stratum_pool(sel, stratum, rules, resources, dataset_dir)
        for r in routes:
            adjusted[(stratum, id(r))] = adjust_mixture(r["spec"], r["task"], pool, cat)
    warnings = []
    for r in routes:
        local_ok = "local_only" in strata and adjusted[("local_only", id(r))][0] is not None
        n_local = int(round(r["quota"] * r["local_share"])) if local_ok else 0
        want = {"open": r["quota"] - n_local, "local_only": n_local}   # no local material: all cases open
        r["strata"] = {}
        for stratum in strata:
            spec, info = adjusted[(stratum, id(r))]
            n = want[stratum] if spec is not None else 0
            r["strata"][stratum] = {"n": n, **info}
            if n <= 0:
                continue
            cap = info.get("eligible", 0) * int(spec.get("passages_per_document", 1))
            if cap < n:
                warnings.append(f"{r['task']} / {r['generator']} ({stratum}): {info.get('eligible')} eligible documents "
                                f"for {n} cases (the cell will be short)")
            units.setdefault((stratum, r["depth"], r["group"]), {})[r["task"]] = {**spec, "n": n}
        for stratum in strata:
            info = adjusted[(stratum, id(r))][1]
            if info.get("error"):
                warnings.append(f"{r['task']} / {r['generator']} ({stratum}): spec refused: {info['error']}")
        if "open" in strata and want["open"] and adjusted[("open", id(r))][0] is None:
            warnings.append(f"{r['task']} / {r['generator']}: no eligible document in the open stratum")
    by_task_route = {(r["task"], r["group"]): r for r in routes}
    baseline = sel["baseline"]
    plan_units = []
    def up_unit(stratum, depth, task, up):
        """The (stratum, depth, group) unit holding the upstream route of `task` (its group-a route
        unless `upstream_generator` names another), if it has cases in this stratum."""
        g = (by_task_route[(task, group)].get("upstream_groups") or {}).get(up, "a")
        d = by_task_route[(up, g)]["depth"]
        key = (stratum, d, g)
        return key if d < depth and up in units.get(key, {}) else None
    for (stratum, depth, group), tasks in sorted(units.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        # a derived task whose upstream has no cases in this stratum cannot be sampled here
        tasks = {t: s for t, s in tasks.items() if all(up_unit(stratum, depth, t, u) for u in from_tasks_of(s))}
        if not tasks:
            continue
        name = unit_name(sel, stratum, depth, group)
        extra = sorted({k for t, s in tasks.items() for u in from_tasks_of(s)
                        for k in [up_unit(stratum, depth, t, u)] if k[2] != "a"}, key=lambda k: (k[1], k[2]))
        upstream = ([f"{unit_name(sel, stratum, d, 'a')}.{baseline}" for d in range(depth)
                     if (stratum, d, "a") in units] + [f"{unit_name(sel, *k)}.{baseline}" for k in extra]) if depth else []
        from czech_gen.policy import HOSTED_CLASSES
        hosted_ok = set(STRATA[stratum]) <= set(HOSTED_CLASSES)   # policy: which classes may go to hosted models
        allowed = {t: e for t, e in teachers.items() if e["enabled"] and (hosted_ok or not e["hosted"])}
        mine = [by_task_route[(t, group)] for t in tasks]
        u_rules = [x for x in rules if any(x in r["source_rules"] for r in mine)]
        u_res = [x for x in resources if any(x in r["resource_documents"] for r in mine)]
        configs = {}
        for t, e in allowed.items():
            cfg = base_config(sel, stratum, u_rules, u_res)
            cfg["name"] = f"{name}.{t}"
            if upstream:
                cfg["upstream_runs"] = upstream
            cfg["teachers"] = {t: e["profile"]}
            cfg["teacher"] = {"profile": t, "max_attempts": int(sel.get("max_attempts", 3))}
            cfg["tasks"] = tasks
            path = out / f"{name}.{t}.yaml"
            path.write_text(f"# generated by scripts/teacher_routes_bench.py plan from {a.selection}\n"
                            f"# {sel['benchmark_version']}, stratum {stratum}, depth {depth}, group {group}, teacher {t}"
                            f"{' (evaluation-only reference)' if e['evaluation_only'] else ''}\n"
                            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
            configs[t] = str(path)
        plan_units.append({"unit": name, "stratum": stratum, "depth": depth, "group": group, "tasks": sorted(tasks),
                           "case_run": f"{name}.{baseline}", "upstream_runs": upstream, "configs": configs,
                           "access": "open" if stratum == "open" else "local_only"})
    plan = {"benchmark_version": sel["benchmark_version"], "prefix": sel["prefix"], "selection": str(a.selection),
            "selection_sha256": sha256(Path(a.selection).read_text(encoding="utf-8")), "baseline": baseline,
            "dataset_version": sel["dataset_version"], "exclusions": sel.get("exclusions"),
            "teachers": teachers, "judges": sel.get("judges") or {}, "units": plan_units,
            "routes": [{k: v for k, v in r.items() if k != "spec"} | {"spec_sha256": sha256(r["spec"])} for r in routes],
            "source_rules": rules, "resource_documents": resources}
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    short = {f"{r['task']}/{r['generator']}": {s: v.get("n", 0) for s, v in r["strata"].items()} for r in routes}
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    plan["warnings"] = warnings
    (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"units": [u["unit"] for u in plan_units], "routes": len(routes),
                      "cases_wanted": sum(v for x in short.values() for v in x.values()),
                      "trial_routes": [f"{r['task']}/{r['generator']}" for r in routes if r["trial"]]}, indent=1))
    return plan


def load_plan(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- runs
def read_server(path: str | Path | None) -> dict | None:
    """A server record (JSON or YAML, e.g. written by scripts/serve_vllm.sh with SERVER_RECORD):
    host, gpus (count), gpu_type, tp, dp, model, revision, quantization, port."""
    if not path:
        return None
    import os
    p = Path(os.path.expandvars(str(path)))
    data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") else json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data.get("gpus"), int) or data["gpus"] < 1:
        raise SystemExit(f"{p}: the server record needs gpus (an integer >= 1)")
    return data


def run_benchmark(config: str | Path, out: str | Path, cases: str | Path | None = None, server: dict | None = None,
                  max_rounds: int = 10, overrides: dict | None = None, send=None, dataset_dir: Path | None = None,
                  cases_manifest: str | Path | None = None) -> dict:
    """One benchmark run. Case building (no `cases`): sample, generate, teacher-run (the baseline;
    for derived units its upstream records are the baseline's earlier units). Otherwise the
    frozen instances of the case run are copied (same fingerprint required) and only the teacher
    runs. Appends a session to <out>/bench_run.json: wall time of the teacher step, requests,
    tokens, cost, the server record (GPU count) and the endpoint."""
    import time
    from czech_gen.run import Run, load_config, unfinished
    from czech_gen.schema import sha16
    from czech_gen.store import read_instances
    from czech_gen.teacher import load_profile
    cfg = load_config(config)
    run = Run.from_config(config, dataset_dir=dataset_dir)
    out = Path(out)
    fp = sha16(run.fingerprint_parts())
    frozen = None
    if cases is not None:
        theirs = json.loads((Path(cases) / "run.json").read_text(encoding="utf-8"))
        if theirs["fingerprint"] != fp:
            changed = sorted(k for k in set(theirs["fingerprint_parts"]) | set(run.fingerprint_parts())
                             if theirs["fingerprint_parts"].get(k) != run.fingerprint_parts().get(k))
            raise SystemExit(f"{config}: another fingerprint than the case run {cases} (changed: {changed})")
        frozen = list(read_instances(cases))
        if cases_manifest:
            want = {c["instance_id"]: c["input_sha256"] for c in jsonl(Path(cases_manifest))
                    if c.get("unit") == Path(cases).name.rsplit(".", 1)[0]}
            have = {i["instance_id"]: sha256(i["input"]) for i in frozen}
            if want != have:
                raise SystemExit(f"{cases}: its instances differ from the frozen case manifest {cases_manifest}")
    prof = cfg["teacher"]["profile"]
    ep = load_profile(cfg, prof, overrides) if send is None else None
    store = run.open(out, "teacher_routes_bench run" + (f" --cases {cases}" if cases else " (case building)"))
    t_start = time.time()
    rep = {}
    try:
        if frozen is not None:
            added = sum(store.add_instance(i) for i in frozen)
            mine = {i["instance_id"] for i in store.instances()}
            if mine != {i["instance_id"] for i in frozen}:
                raise SystemExit(f"{out}: has instances that are not in the case run {cases}")
            rep["instances_added"] = added
        else:
            rep["sample"] = run.sample(store)
        rep["generate"] = run.generate(store)
        t0 = time.time()
        rep["teacher"] = run.teacher_run(store, out / "teacher", max_rounds=max_rounds, overrides=overrides, send=send)
        teacher_s = time.time() - t0
        rep["generate_after"] = run.generate(store)
    finally:
        store.close({"bench": True})
    left = unfinished(out)
    usage = ledger_usage(out) if (out / "teacher" / "ledger.jsonl").exists() else {}
    path = out / "bench_run.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sessions": []}
    rec.update({"config": str(config), "config_sha256": sha256(Path(config).read_text(encoding="utf-8")),
                "fingerprint": fp, "teacher": prof, "case_run": str(cases) if cases else None,
                "model": ep.model if ep else "stub", "endpoint": ep.base_url if ep else "stub",
                "endpoint_fingerprint": ep.fingerprint() if ep else None,
                "server": server or rec.get("server"), "usage": usage, "unfinished": left})
    rec["sessions"].append({"started": t_start, "wall_s": round(time.time() - t_start, 2), "teacher_s": round(teacher_s, 2),
                            "rounds": len(rep["teacher"]["rounds"]), "server": server})
    rec["teacher_s"] = round(sum(s["teacher_s"] for s in rec["sessions"]), 2)
    gpus = (rec.get("server") or {}).get("gpus")
    rec["gpu_hours"] = round(rec["teacher_s"] * gpus / 3600, 4) if gpus else None
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"out": str(out), "unfinished": left, "teacher_s": rec["teacher_s"], "usage": usage,
            "gpu_hours": rec["gpu_hours"], "sample": {t: {k: v for k, v in s.items() if k in ("new", "short")}
                                                      for t, s in (rep.get("sample") or {}).items()}}


def cmd_run(a) -> None:
    server = read_server(a.server_record)
    if server is None and a.plan:
        plan = load_plan(a.plan)
        t = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))["teacher"]["profile"]
        import os
        srv = (plan["teachers"].get(t) or {}).get("server")
        server = read_server(srv) if srv and Path(os.path.expandvars(srv)).exists() else None
        if server is None and not plan["teachers"][t]["hosted"]:
            print(f"WARNING: no server record for {t}: GPU-hours will be missing", file=sys.stderr)
    overrides = {k: v for k, v in (("base_url", a.base_url), ("concurrency", a.concurrency)) if v}
    res = run_benchmark(a.config, a.out, a.cases, server, a.max_rounds, overrides or None, cases_manifest=a.manifest)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if res["unfinished"]:
        print(f"WARNING: unfinished instances {res['unfinished']} (rerun to resume)", file=sys.stderr)


# --------------------------------------------------------------------------- freeze
def first_attempts(run: Path) -> dict[str, dict[str, dict]]:
    """instance id -> part -> {request_sha256, base_sha256} of its attempt 1."""
    out: dict = defaultdict(dict)
    p = run / "teacher" / "ledger.jsonl"
    if not p.exists():
        return out
    for ev in jsonl(p):
        if ev.get("type") == "attempt" and ev.get("attempt") == 1 and ev.get("reason") == "new":
            out[ev["instance_id"]].setdefault(ev["part"], {"request_sha256": ev["request_sha256"],
                                                           "base_sha256": ev.get("base_sha256")})
    return out


def _safe_params(params: dict) -> dict:
    """Parameters for the committed manifest: long strings (possibly source text) replaced by a hash."""
    out = {}
    for k, v in params.items():
        flat = json.dumps(v, ensure_ascii=False)
        out[k] = v if len(flat) <= 80 else {"sha256": sha256(v), "chars": len(flat)}
    return out


def case_id_of(unit: dict, iid: str) -> str:
    return iid if unit["group"] == "a" else f"{iid}@{unit['group']}"


def cmd_freeze(a) -> None:
    """Freeze the case set from the baseline's case runs: cases.jsonl (ids, unit, access, task,
    generator, parameters, strata, input hash, source spans with hashes, attempt-1 request hashes),
    exclusions.json (its documents and split components) and manifest.json; no text. With
    --register the exclusions are added to benchmark/extra_exclusions.yaml."""
    from czech_gen import registry
    from czech_gen.interfaces import TeacherGenerator
    from czech_gen.run import unfinished
    from czech_gen.store import read_instances
    plan = load_plan(a.plan)
    root, out = Path(a.root), Path(a.out)
    cases, docs, comps, gens, runs = [], set(), set(), {}, {}
    for u in plan["units"]:
        run = root / u["case_run"]
        if not (run / "run.json").exists():
            raise SystemExit(f"case run {run} is missing (build it first: run --config {u['configs'][plan['baseline']]})")
        left = unfinished(run)
        if left and not a.allow_unfinished:
            raise SystemExit(f"case run {run} is unfinished: {left}")
        rj = json.loads((run / "run.json").read_text(encoding="utf-8"))
        cfg = rj["config"]
        if not (run / "instances.jsonl").exists():
            print(f"WARNING: case run {run} has no cases (pool or upstream exhausted); unit left out", file=sys.stderr)
            runs[u["unit"]] = {"fingerprint": rj["fingerprint"], "config_sha256": sha256(cfg), "instances_sha256": None}
            continue
        runs[u["unit"]] = {"fingerprint": rj["fingerprint"], "config_sha256": sha256(cfg),
                           "instances_sha256": sha256((run / "instances.jsonl").read_text(encoding="utf-8"))}
        first = first_attempts(run)
        for inst in read_instances(run):
            gname = cfg["tasks"][inst["task_id"]]["generator"]
            if gname not in gens:
                g = registry.GENERATORS[gname](None)
                gens[gname] = {"generator": gname, "version": g.version}
                if isinstance(g, TeacherGenerator):
                    gens[gname].update(prompt_version=g.prompt_version, prompt_template_sha256=sha256(g.prompt_template()),
                                       max_output_tokens=g.max_output_tokens)
            srcs = [{k: s.get(k) for k in ("doc_id", "component", "split", "source", "period", "genre", "text_origin",
                                            "redistribution", "role", "field", "start", "end", "text_sha1")}
                    for s in inst["sources"]]
            if any(s["split"] != "validation" for s in srcs):
                raise SystemExit(f"{inst['instance_id']}: a source outside the validation split")
            access = "open" if hosted_problem({"sources": srcs}) is None else "local_only"
            if u["access"] == "open" and access != "open":
                raise SystemExit(f"{inst['instance_id']}: a non-allowed source in the open stratum")
            docs.update(s["doc_id"] for s in srcs)
            comps.update(s["component"] for s in srcs if s.get("component"))
            fa = first.get(inst["instance_id"], {})
            cases.append({"case_id": case_id_of(u, inst["instance_id"]), "instance_id": inst["instance_id"],
                          "unit": u["unit"], "stratum": u["stratum"], "depth": u["depth"], "access": access,
                          "task_id": inst["task_id"], "generator": gname, "parameters": _safe_params(inst["parameters"]),
                          "strata": frozen_strata(inst.get("strata")),
                          "input_sha256": sha256(inst["input"]), "sources": srcs,
                          "request_sha256": {p: v["request_sha256"] for p, v in sorted(fa.items())},
                          "base_sha256": {p: v["base_sha256"] for p, v in sorted(fa.items())}})
    ids = Counter(c["case_id"] for c in cases)
    if any(v > 1 for v in ids.values()):
        raise SystemExit(f"duplicate case ids: {[k for k, v in ids.items() if v > 1][:5]}")
    cases.sort(key=lambda c: (c["task_id"], c["unit"], c["case_id"]))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    bv = plan["benchmark_version"]
    excl = {"benchmark_version": bv, "dataset_version": plan["dataset_version"], "split": "validation",
            "note": f"documents and split components of the teacher-route case set {bv} (#142); never use them for "
                    "generation (registered in benchmark/extra_exclusions.yaml)",
            "documents": sorted(docs), "components": sorted(comps)}
    (out / "exclusions.json").write_text(json.dumps(excl, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    per = Counter((c["task_id"], c["access"]) for c in cases)
    manifest = {
        "benchmark_version": bv, "issue": 142, "dataset_version": plan["dataset_version"],
        "selection": plan["selection"], "selection_sha256": plan["selection_sha256"], "baseline": plan["baseline"],
        "units": [{k: u[k] for k in ("unit", "stratum", "depth", "group", "access", "tasks", "case_run", "upstream_runs")}
                  | runs[u["unit"]] for u in plan["units"]],
        "routes": [{k: r.get(k) for k in ("task", "generator", "role", "quota", "local_share", "depth", "group", "source",
                                          "source_sha256", "trial", "spec_sha256", "strata", "why")} for r in plan["routes"]],
        "generators": sorted(gens.values(), key=lambda g: g["generator"]),
        "counts": {"cases": len(cases), "documents": len(docs), "components": len(comps),
                   "open": sum(c["access"] == "open" for c in cases),
                   "local_only": sum(c["access"] == "local_only" for c in cases),
                   "per_task": {f"{t} ({acc})": n for (t, acc), n in sorted(per.items())}},
        "files": {n: sha256((out / n).read_text(encoding="utf-8")) for n in ("cases.jsonl", "exclusions.json")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    if a.register:
        register_exclusions(out / "exclusions.json", Path(a.registry) if a.registry else None)


def register_exclusions(path: Path, registry: Path | None = None) -> None:
    """Append a manifest to the extra-exclusion registry (never changes a registered entry)."""
    from czech_gen.exclusions import EXTRA_REGISTRY, file_sha256
    reg = registry or EXTRA_REGISTRY
    rel = str(path.resolve().relative_to(REPO)) if REPO in path.resolve().parents else str(path)
    text = reg.read_text(encoding="utf-8") if reg.exists() else "manifests:\n"
    data = yaml.safe_load(text) or {}
    sha = file_sha256(path)
    for e in data.get("manifests") or []:
        if e["path"] == rel:
            if e["sha256"] != sha:
                raise SystemExit(f"{rel} is registered with another sha256: a registered manifest is never changed "
                                 "(freeze a new benchmark version)")
            print(f"{rel} already registered")
            return
    n = json.loads(path.read_text(encoding="utf-8"))
    reg.write_text(text.rstrip("\n") + f"\n  - path: {rel}   # {n.get('benchmark_version')}, "
                   f"{len(n.get('documents') or [])} documents\n    sha256: {sha}\n", encoding="utf-8")
    print(f"registered {rel} in {reg}")


# --------------------------------------------------------------------------- completeness and pairing
def plan_runs(plan: dict, root: Path) -> list[dict]:
    """Every (unit, enabled teacher) of the plan with its run directory and status: missing,
    incomplete (instances without a terminal record), mismatch (another fingerprint or other
    instances than the case run), complete."""
    from czech_gen.run import unfinished
    out = []
    for u in plan["units"]:
        base = root / u["case_run"]
        base_inst = sha256((base / "instances.jsonl").read_text(encoding="utf-8")) if (base / "instances.jsonl").exists() else None
        base_fp = json.loads((base / "run.json").read_text(encoding="utf-8"))["fingerprint"] if (base / "run.json").exists() else None
        for t in u["configs"]:
            d = root / f"{u['unit']}.{t}"
            row = {"unit": u["unit"], "teacher": t, "dir": d, "stratum": u["stratum"], "access": u["access"]}
            if not (d / "run.json").exists():
                row["status"] = "missing"
            else:
                fp = json.loads((d / "run.json").read_text(encoding="utf-8"))["fingerprint"]
                inst = sha256((d / "instances.jsonl").read_text(encoding="utf-8")) if (d / "instances.jsonl").exists() else None
                left = unfinished(d)
                row["unfinished"] = left
                row["status"] = ("empty (no cases)" if inst is None else
                                 "mismatch: fingerprint" if base_fp and fp != base_fp else
                                 "mismatch: instances" if base_inst and inst != base_inst else
                                 "incomplete" if left else "complete")
            out.append(row)
    return out


def pairing_problems(plan: dict, root: Path) -> dict:
    """Per run: attempt-1 prompt hashes (base_sha256: the request without id and teacher) that
    differ from the baseline's, and parts the baseline sent that the run never sent."""
    out = {}
    for u in plan["units"]:
        base = first_attempts(root / u["case_run"])
        for t in u["configs"]:
            d = root / f"{u['unit']}.{t}"
            if t == plan["baseline"] or not (d / "run.json").exists():
                continue
            mine = first_attempts(d)
            diff = missing = 0
            for iid, parts in base.items():
                for p, h in parts.items():
                    m = mine.get(iid, {}).get(p)
                    if m is None:
                        missing += 1
                    elif m["base_sha256"] != h["base_sha256"]:
                        diff += 1
            out[f"{u['unit']}.{t}"] = {"different_prompts": diff, "unsent_parts": missing}
    return out


def cmd_check(a) -> None:
    plan = load_plan(a.plan)
    root = Path(a.root)
    rows = plan_runs(plan, root)
    pairs = pairing_problems(plan, root)
    for r in rows:
        p = pairs.get(f"{r['unit']}.{r['teacher']}", {})
        print(f"{r['unit']:<28} {r['teacher']:<26} {r['status']:<22} "
              f"{json.dumps(r.get('unfinished') or {})} {json.dumps(p) if p else ''}")
    bad = [r for r in rows if r["status"] != "complete"] + [k for k, v in pairs.items() if any(v.values())]
    if bad and a.strict:
        sys.exit(1)


# --------------------------------------------------------------------------- mechanical evaluation
def cmd_evaluate2(a) -> None:
    """Mechanical results of every run of the plan: per unit, teacher and task (statuses incl.
    skipped, first-attempt validity, requests, retries, rejection reasons, tokens, cost), the
    run's bench_run.json (teacher wall time, GPU count, GPU-hours) and its completeness status."""
    plan = load_plan(a.plan)
    root = Path(a.root)
    out = {"runs": {}, "missing": []}
    for r in plan_runs(plan, root):
        key = f"{r['unit']}.{r['teacher']}"
        if r["status"] == "missing":
            out["missing"].append(key)
            continue
        bench = json.loads((r["dir"] / "bench_run.json").read_text(encoding="utf-8")) if (r["dir"] / "bench_run.json").exists() else {}
        out["runs"][key] = {"unit": r["unit"], "teacher": r["teacher"], "status": r["status"], "access": r["access"],
                            "unfinished": r.get("unfinished") or {},
                            "bench": {k: bench.get(k) for k in ("teacher_s", "gpu_hours", "server", "model", "endpoint", "usage")},
                            "tasks": mechanical(r["dir"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=dict) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(out["runs"]), "missing": out["missing"]}, indent=1))


# --------------------------------------------------------------------------- judging
SHOWN["canonical"] = ("Each candidate is shown as the content that was kept after automatic parsing and validation "
                      "(the canonical target that would become training data), rendered in the representation the "
                      "task requests (named before each candidate). Field names and layout may therefore differ "
                      "from the answer format in the instructions, and character offsets are omitted: judge the "
                      "content, not the layout.")
SHOWN["first"] = ("Each candidate is shown as the annotator's FIRST answer to each request, before any automatic "
                  "check or retry; it may break the requested format. Judge it as it is.")
SCORE_KEYS = ("grounding", "completeness", "conventions", "adherence", "overall")
JUDGE_KEYS = SCORE_KEYS + ("czech", "usable", "errors")


def judgement_problem(j) -> str | None:
    """Why one candidate's judgement is invalid (None if valid): every key present, scores
    integers 1-5 (czech may be null), usable a JSON boolean, errors a list of at most 3 strings."""
    if not isinstance(j, dict):
        return "missing"
    miss = [k for k in JUDGE_KEYS if k not in j]
    if miss:
        return f"missing keys {miss}"
    for k in SCORE_KEYS + ("czech",):
        v = j[k]
        if k == "czech" and v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not 1 <= v <= 5:
            return f"{k}: {v!r} is not an integer 1-5"
    if not isinstance(j["usable"], bool):
        return f"usable: {j['usable']!r} is not a boolean"
    if not isinstance(j["errors"], list) or not all(isinstance(e, str) for e in j["errors"]) or len(j["errors"]) > 3:
        return "errors: not a list of at most 3 strings"
    return None


def parse_judgement_strict(text: str | None, labels: list[str]) -> tuple[dict[str, dict], dict[str, str]]:
    """(valid judgements by label, problems by label). The answer must be one JSON object (after
    removing reasoning and a code fence) with exactly the candidate labels."""
    from czech_gen import answers
    if not text:
        return {}, {l: "no answer" for l in labels}
    try:
        val, _ = answers.parse_json(text)
    except Exception as e:                       # Reject or JSON error
        return {}, {l: f"unparseable: {str(e)[:60]}" for l in labels}
    if not isinstance(val, dict):
        return {}, {l: "not a JSON object" for l in labels}
    ok, bad = {}, {}
    for l in labels:
        p = judgement_problem(val.get(l))
        if p:
            bad[l] = p
        else:
            ok[l] = {k: (int(val[l][k]) if k in SCORE_KEYS or (k == "czech" and val[l][k] is not None) else val[l][k])
                     for k in JUDGE_KEYS}
    return ok, bad


def stable_fraction(key: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def show_canonical(rec: dict, cat) -> tuple[str, str]:
    """(text, representation): the accepted target rendered in the record's requested (default)
    representation; the canonical JSON (offsets removed) if that rendering cannot show it."""
    from czech_gen.render import render_target
    from czech_tasks import catalogue as catmod
    try:
        rep = catmod.default_representation(cat.task(rec["task_id"]), rec["parameters"])
        return render_target(rec, rep, cat), rep
    except Exception:                            # NotDetermined, or a target the renderer cannot take
        return show_target(rec["target"]), "canonical JSON"


def first_answers(run: Path) -> dict[str, dict[str, str]]:
    """instance id -> part -> the output of its attempt 1 (whatever its outcome)."""
    out: dict = defaultdict(dict)
    for iid, parts in ledger_events(run).items():
        for part, evs in parts.items():
            first = [e for e in evs if e.get("attempt") == 1]
            if first:
                out[iid][part] = first[0].get("output") or ""
    return out


def judge_cases(plan: dict, root: Path, show: str = "canonical", teachers: list[str] | None = None) -> list[dict]:
    """Every case with at least one candidate: instructions (the baseline's attempt-1 requests),
    access, and each teacher's candidate: its accepted target (canonical, rendered) or final
    answer (raw), or its first answer (first; also rejected instances)."""
    from czech_tasks import catalogue as catmod
    from czech_gen.store import read_instances
    cat = catmod.load()
    out = []
    for u in plan["units"]:
        base = root / u["case_run"]
        if not (base / "run.json").exists():
            continue
        reqs = first_requests(base)
        names = [t for t in u["configs"] if not teachers or t in teachers]
        recs, ans = {}, {}
        for t in names:
            d = root / f"{u['unit']}.{t}"
            if not (d / "records.jsonl").exists():
                continue
            recs[t] = latest_records(d)
            if show == "raw":
                ans[t] = final_answers(d)
            elif show == "first":
                ans[t] = first_answers(d)
                # a first answer that was accepted as it is equals the final one: its final judgement
                # stands for it (report2), so only retried or failed first answers are judged again
                for iid, parts in ledger_events(d).items():
                    if parts and all(len(evs) == 1 and evs[0].get("attempt") == 1 and evs[0]["outcome"] == "ok"
                                     for evs in parts.values()):
                        ans[t].pop(iid, None)
        for inst in read_instances(base):
            iid = inst["instance_id"]
            cands = {}
            for t in recs:
                r = recs[t].get(iid)
                if show == "first":
                    if iid in ans[t]:
                        cands[t] = (show_raw(ans[t][iid]), "answer", r)
                elif r is not None and r["validation"]["status"] == "accepted":
                    cands[t] = (show_raw(ans[t].get(iid, {})), "answer", r) if show == "raw" else (*show_canonical(r, cat), r)
            if not cands:
                continue
            try:
                instr = instructions_of(iid, reqs)
            except KeyError:
                continue
            srcs = [s for _, _, r in cands.values() if r for s in r.get("sources") or []] + list(inst["sources"])
            out.append({"case_id": case_id_of(u, iid), "unit": u["unit"], "task_id": inst["task_id"],
                        "access": "open" if hosted_problem({"sources": srcs}) is None else "local_only",
                        "instructions": instr, "candidates": {t: (txt, rep) for t, (txt, rep, _) in cands.items()}})
    return out


def judge_prompt2(task_id: str, instructions: str, cands: list[tuple[str, str, str]], show: str) -> str:
    """The pilot's judge prompt; with --show canonical each candidate names its representation."""
    return judge_prompt(task_id, instructions,
                        [(l, (f"(representation: {rep})\n" if show == "canonical" else "") + txt) for l, txt, rep in cands],
                        show)


def cmd_judge2_requests(a) -> None:
    """Judge requests for one judge endpoint. A hosted judge gets only cases whose every source
    (instance and candidates) is redistributable (czech_gen.policy); the others are counted as
    needing the local judge (--access local_only with a local endpoint). --fraction selects a
    stable subset of cases (the second judge); --show canonical (default), raw or first."""
    from czech_gen.policy import is_hosted
    from czech_infer.config import load_config as load_ep
    plan = load_plan(a.plan)
    ep = load_ep(a.endpoint, {"base_url": a.base_url} if a.base_url else None)
    hosted = is_hosted(ep)
    cases = judge_cases(plan, Path(a.root), a.show, a.teachers)
    skipped = Counter()
    out, keys, chars = [], {}, 0
    for c in cases:
        if a.tasks and c["task_id"] not in a.tasks:
            continue
        if a.access != "all" and c["access"] != a.access:
            skipped[f"access {c['access']}"] += 1
            continue
        if hosted and c["access"] != "open":
            skipped["local_only case for a hosted judge"] += 1
            continue
        if a.fraction < 1.0 and stable_fraction(c["case_id"], a.seed) >= a.fraction:
            continue
        teachers = sorted(c["candidates"])
        random.Random(f"{a.seed}:{c['case_id']}").shuffle(teachers)
        labels = [chr(ord("A") + i) for i in range(len(teachers))]
        cands = [(l, *c["candidates"][t]) for l, t in zip(labels, teachers)]
        prompt = judge_prompt2(c["task_id"], c["instructions"], cands, a.show)
        out.append({"id": c["case_id"], "task_id": c["task_id"],
                    "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                    "max_output_tokens": a.max_output_tokens, "temperature": 0.0, "response_format": {"type": "json_object"}})
        keys[c["case_id"]] = dict(zip(labels, teachers))
        chars += len(JUDGE_SYSTEM) + len(prompt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(a.out).with_suffix(".key.json").write_text(json.dumps(keys, indent=1) + "\n", encoding="utf-8")
    meta = {"plan": a.plan, "endpoint": a.endpoint, "hosted_endpoint": hosted, "show": a.show, "fraction": a.fraction,
            "seed": a.seed, "access": a.access, "requests": len(out),
            "local_only_cases": sum(1 for r in out if any(c["case_id"] == r["id"] and c["access"] != "open" for c in cases)),
            "skipped": dict(skipped)}
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    est_in = chars / 3.0
    est_out = sum(220 * len(k) + 60 for k in keys.values())
    print(json.dumps({**meta, "candidates": sum(len(k) for k in keys.values()), "est_prompt_tokens": int(est_in),
                      "est_completion_tokens": est_out}, indent=1))


def load_judgements2(judge_dirs: list[Path], key_path: Path) -> tuple[dict, dict]:
    """(case id -> teacher -> valid judgement, case id -> teacher -> problem) over several judge
    run directories; the latest valid judgement wins. A case without any answer is absent (not
    listed); absent and invalid judgements are missing data, never rejections."""
    from czech_infer.store import read_results
    keys = json.loads(key_path.read_text(encoding="utf-8"))
    ok: dict = defaultdict(dict)
    bad: dict = defaultdict(dict)
    for d in judge_dirs:
        p = Path(d) / "results.jsonl"
        if not p.exists():
            continue
        for rid, r in read_results(p).items():
            if rid not in keys:
                continue
            labels = list(keys[rid])
            if r.get("status") != "ok":
                for l in labels:
                    if keys[rid][l] not in ok[rid]:
                        bad[rid][keys[rid][l]] = f"judge request {r.get('status')}"
                continue
            good, probs = parse_judgement_strict(r.get("output"), labels)
            for l, j in good.items():
                ok[rid][keys[rid][l]] = j
                bad[rid].pop(keys[rid][l], None)
            for l, pr in probs.items():
                if keys[rid][l] not in ok[rid]:
                    bad[rid][keys[rid][l]] = pr
    return dict(ok), {k: v for k, v in bad.items() if v}


# --------------------------------------------------------------------------- gold references
def cmd_gold_morph(a) -> None:
    """Morphology routes against the UD gold of the same tokens (czech_gen.pilot.morph_agreement)
    for every run of the plan with morph.* records."""
    from czech_gen.pilot import morph_agreement
    from czech_gen.run import Run
    from czech_gen.store import read_records
    plan = load_plan(a.plan)
    out = {}
    for r in plan_runs(plan, Path(a.root)):
        if r["status"] == "missing":
            continue
        recs = [x for x in read_records(r["dir"]).values() if x["task_id"].startswith("morph.")]
        if not recs:
            continue
        cfg_path = r["dir"] / "config.bench.yaml"
        rj = json.loads((r["dir"] / "run.json").read_text(encoding="utf-8"))
        # Only the morph tasks: JSON turned YAML's boolean choice keys ({true: 3}) of other tasks
        # into strings, which resolve_spec rejects, and the pool does not need them.
        cfg = {**rj["config"], "tasks": {k: v for k, v in rj["config"]["tasks"].items() if k.startswith("morph.")}}
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        run = Run.from_config(cfg_path)
        out[f"{r['unit']}.{r['teacher']}"] = {"teacher": r["teacher"], **morph_agreement(recs, run.pool)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=dict) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({len(out)} runs)")


def cmd_gold_translate(a, send=None) -> dict:
    """The production `translate` prompt on the bench-0.2 tr.translate cases (cs -> X, human WMT
    references), scored with chrF (czech_bench.metrics). WMT texts are not redistributable, so a
    hosted endpoint is refused. Output: <out>/scores.json."""
    import gzip
    from czech_bench import metrics as M
    from czech_gen.answers import final_answer
    from czech_gen.interfaces import Reject, Skip
    from czech_gen.policy import is_hosted
    from czech_gen.teacher import run_requests
    from czech_gen.teacher_tasks import TranslateTeacher
    from czech_infer.config import load_config as load_ep
    ep = load_ep(a.endpoint, {k: v for k, v in (("base_url", a.base_url), ("concurrency", a.concurrency)) if v})
    if is_hosted(ep):
        raise SystemExit(f"{a.endpoint}: a hosted endpoint; the WMT references and sources may not leave our servers")
    gen = TranslateTeacher(None)
    opener = gzip.open if str(a.cases).endswith(".gz") else open
    cases = []
    with opener(a.cases, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["task_id"] == "tr.translate" and c["parameters"]["direction"].startswith("cs-"):
                cases.append(c)
    reqs, insts = [], {}
    for c in cases[: a.n or None]:
        inst = {"instance_id": c["case_id"], "task_id": "tr.translate", "input": c["input"],
                "parameters": {k: v for k, v in c["parameters"].items() if k in ("direction", "style", "preserve")}}
        try:
            req = gen.requests(inst)["main"]
        except Skip:
            continue
        reqs.append({"id": c["case_id"], **req})
        insts[c["case_id"]] = (inst, c["target"]["text"])
    out = Path(a.out)
    res = send(reqs) if send else run_requests(ep, reqs, out / "runs" / ep.fingerprint(), "gold-translate")
    rows = []
    for cid, (inst, ref) in insts.items():
        r = res.get(cid) or {}
        hyp = None
        if r.get("status") == "ok":
            try:
                hyp = gen.parse(inst, final_answer(r.get("output")))["text"]
            except (Reject, Skip):
                hyp = None
        rows.append({"case_id": cid, "direction": inst["parameters"]["direction"], "ok": hyp is not None,
                     "chrf": M.chrf(hyp, ref) if hyp else 0.0, "hyp": hyp, "ref": ref})
    ok = [r for r in rows if r["ok"]]
    summary = {"endpoint": a.endpoint, "model": ep.model, "generator": gen.name, "generator_version": gen.version,
               "prompt_version": gen.prompt_version, "cases": len(rows), "parsed": len(ok),
               "chrf_mean": round(sum(r["chrf"] for r in rows) / len(rows), 2) if rows else None,
               "corpus_chrf": round(M.corpus_chrf([r["hyp"] for r in ok], [r["ref"] for r in ok]), 2) if ok else None,
               "per_direction": {d: round(sum(r["chrf"] for r in rows if r["direction"] == d) /
                                          max(1, sum(r["direction"] == d for r in rows)), 2)
                                 for d in sorted({r["direction"] for r in rows})}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


# --------------------------------------------------------------------------- report
def paired_boot(vals: list[float]) -> str:
    ci = boot_ci(vals)
    if ci is None:
        return "–"
    return fmt_ci(ci) + ("*" if ci[1] > 0 or ci[2] < 0 else "") + f" (n={len(vals)})"


def kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def agreement(j1: dict, j2: dict) -> dict:
    """Agreement of two judges on the targets both judged validly."""
    pairs, usable, pref_n, pref_same = [], [], 0, 0
    for cid, by2 in j2.items():
        by1 = j1.get(cid) or {}
        common = [t for t in by2 if t in by1]
        for t in common:
            pairs.append((by1[t]["overall"], by2[t]["overall"]))
            usable.append((by1[t]["usable"], by2[t]["usable"]))
        for x in range(len(common)):
            for y in range(x + 1, len(common)):
                a1 = by1[common[x]]["overall"] - by1[common[y]]["overall"]
                a2 = by2[common[x]]["overall"] - by2[common[y]]["overall"]
                if a1 or a2:
                    pref_n += 1
                    pref_same += bool(a1 and a2 and (a1 > 0) == (a2 > 0))
    if not pairs:
        return {"targets": 0}
    mx, my = sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs)
    vx = sum((p[0] - mx) ** 2 for p in pairs) ** 0.5
    vy = sum((p[1] - my) ** 2 for p in pairs) ** 0.5
    r = sum((p[0] - mx) * (p[1] - my) for p in pairs) / (vx * vy) if vx and vy else None
    k = kappa(usable)
    return {"targets": len(pairs), "cases": len([c for c in j2 if c in j1]), "mean_primary": round(mx, 2),
            "mean_second": round(my, 2), "pearson_overall": round(r, 3) if r is not None else None,
            "identical_overall": round(sum(p[0] == p[1] for p in pairs) / len(pairs), 3),
            "within_1": round(sum(abs(p[0] - p[1]) <= 1 for p in pairs) / len(pairs), 3),
            "usable_agreement": round(sum(x == y for x, y in usable) / len(usable), 3),
            "usable_kappa": round(k, 3) if k is not None else None,
            "usable_rate_primary": round(sum(x for x, _ in usable) / len(usable), 3),
            "usable_rate_second": round(sum(y for _, y in usable) / len(usable), 3),
            "pairwise_preference_same": f"{pref_same}/{pref_n}"}


def cmd_report2(a) -> None:
    plan = load_plan(a.plan)
    mech = json.loads(Path(a.mechanical).read_text(encoding="utf-8"))
    judg, jbad = {}, {}
    for spec in a.judge or []:                   # DIR[,DIR...]:KEY (several judge sets, e.g. hosted open + local)
        dirs, key = spec.rsplit(":", 1)
        ok, bad = load_judgements2([Path(d) for d in dirs.split(",")], Path(key))
        for cid, by in ok.items():
            judg.setdefault(cid, {}).update(by)
        for cid, by in bad.items():
            jbad.setdefault(cid, {}).update({t: p for t, p in by.items() if t not in judg.get(cid, {})})
    first_j = {}
    for spec in a.first or []:
        dirs, key = spec.rsplit(":", 1)
        ok, _ = load_judgements2([Path(d) for d in dirs.split(",")], Path(key))
        for cid, by in ok.items():
            first_j.setdefault(cid, {}).update(by)
    second = {}
    if a.second:
        dirs, key = a.second.rsplit(":", 1)
        second, _ = load_judgements2([Path(d) for d in dirs.split(",")], Path(key))
    baseline = plan["baseline"]
    teachers = [t for t, e in plan["teachers"].items() if e["enabled"]]
    group_of = {u["unit"]: u["group"] for u in plan["units"]}
    # route -> teacher -> aggregates
    agg = defaultdict(lambda: defaultdict(lambda: {"n": 0, "status": Counter(), "first_ok": 0, "requests": 0, "parts": 0,
                                                   "cost": 0.0, "completion_tokens": 0, "prompt_tokens": 0,
                                                   "gpu_hours": 0.0, "gpu_known": True, "outcome": {}, "overall": {},
                                                   "first_usable": {}, "judged_missing": 0}))
    for key, run in mech["runs"].items():
        t, unit = run["teacher"], run["unit"]
        tot_ct = sum(m["completion_tokens"] for m in run["tasks"].values()) or 1
        gh = (run["bench"] or {}).get("gpu_hours")
        for tid, m in run["tasks"].items():
            pr = next((r for r in plan["routes"] if r["task"] == tid and r["group"] == group_of[unit]), None)
            route = f"{tid} / {pr['generator']}" if pr else tid
            A = agg[route][t]
            A["n"] += m["instances"]
            A["status"].update(m["status"])
            A["first_ok"] += m["first_attempt_ok"]
            A["requests"] += m["requests"]
            A["cost"] += m["cost"]
            A["completion_tokens"] += m["completion_tokens"]
            A["prompt_tokens"] += m["prompt_tokens"]
            if gh is not None:
                A["gpu_hours"] += gh * m["completion_tokens"] / tot_ct      # the unit's GPU time, by decode share
            elif not plan["teachers"][t]["hosted"]:
                A["gpu_known"] = False
            acc = set(m["accepted_ids"])
            first_ok = set(m["first_ok_ids"])
            for iid in m["all_ids"]:
                cid = iid if group_of[unit] == "a" else f"{iid}@{group_of[unit]}"
                j = (judg.get(cid) or {}).get(t)
                if iid not in acc:
                    A["outcome"][cid] = 0.0                # rejected / skipped / unfinished: no usable target
                elif j is not None:
                    A["outcome"][cid] = 1.0 if j["usable"] else 0.0
                    A["overall"][cid] = float(j["overall"])
                else:
                    A["judged_missing"] += 1             # accepted but no valid judgement: missing, not 0
                fj = (first_j.get(cid) or {}).get(t)
                if fj is None and first_j and iid in first_ok:
                    fj = j                               # accepted at attempt 1: the first answer is the final one
                if fj is not None:
                    A["first_usable"][cid] = 1.0 if fj["usable"] else 0.0
    L = [f"# {plan['benchmark_version']}: results\n",
         f"Generated by `scripts/teacher_routes_bench.py report2`. Baseline: `{baseline}`. "
         "acc / rej / skip: final statuses; first-ok: every part valid at attempt 1; retries: requests per "
         "instance minus 1 (multi-part routes count each part); usable: share of validly judged accepted targets "
         "the judge would keep; yield: usable accepted targets per case with a known outcome (rejected or skipped "
         "count 0; accepted targets without a valid judgement are *missing* and left out, listed in the column); "
         "first usable: the judge's verdict on the first answers (separate diagnostic); cost per 1k usable: "
         "API $ or GPU-hours (the unit's teacher wall time × GPUs, shared among its routes by completion "
         "tokens).\n"]
    if mech.get("missing"):
        L.append(f"**Missing runs** (not run yet; their cases count as missing, not rejected): {', '.join(mech['missing'])}\n")
    inc = [k for k, r in mech["runs"].items() if r["status"] != "complete"]
    if inc:
        L.append("**Incomplete or mismatched runs:** " + ", ".join(f"{k} ({mech['runs'][k]['status']})" for k in inc) + "\n")
    L += ["## Per route and teacher\n",
          "| route | teacher | n | acc | rej | skip | first-ok | retries | judged | missing judg. | overall | usable | yield | first usable | tok in/out per case | $ per 1k usable | GPU-h per 1k usable |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|"]
    for route in sorted(agg):
        for t in teachers:
            A = agg[route].get(t)
            if not A or not A["n"]:
                continue
            n = A["n"]
            ys = list(A["outcome"].values())
            usable_n = sum(ys)
            judged = len(A["overall"])
            ov = list(A["overall"].values())
            ucount = sum(A["outcome"][c] for c in A["overall"])
            per_usable_cost = A["cost"] / usable_n * 1000 if usable_n and A["cost"] else None
            per_usable_gpu = A["gpu_hours"] / usable_n * 1000 if usable_n and A["gpu_hours"] and A["gpu_known"] else None
            fu = list(A["first_usable"].values())
            L.append(f"| `{route}` | {t} | {n} | {A['status'].get('accepted', 0)} | {A['status'].get('rejected', 0)} "
                     f"| {A['status'].get('skipped', 0)} | {A['first_ok'] / n:.0%} | {A['requests'] / n - 1:.2f} | {judged} "
                     f"| {A['judged_missing']} | {fmt_ci(boot_ci(ov))} | {(ucount / judged) if judged else float('nan'):.0%} "
                     f"| {fmt_ci(boot_ci(ys))} | {(sum(fu) / len(fu)) if fu else float('nan'):.0%} "
                     f"| {A['prompt_tokens'] / n:,.0f} / {A['completion_tokens'] / n:,.0f} "
                     f"| {per_usable_cost if per_usable_cost is not None else float('nan'):.3f} "
                     f"| {per_usable_gpu if per_usable_gpu is not None else float('nan'):.3f} |")
    others = [t for t in teachers if t != baseline]
    L += [f"\n## Paired differences against `{baseline}`\n",
          "Δ overall: on cases where both have a validly judged accepted target; Δ yield: usable (1/0) on cases where "
          "both outcomes are known. 95 % paired bootstrap intervals; * marks an interval excluding 0.\n",
          "| route | teacher | Δ overall | Δ yield |", "|---|---|---|---|"]
    pooled = defaultdict(lambda: {"ov": [], "y": []})
    for route in sorted(agg):
        B = agg[route].get(baseline)
        if not B:
            continue
        for t in others:
            O = agg[route].get(t)
            if not O:
                continue
            d_ov = [O["overall"][c] - B["overall"][c] for c in sorted(set(O["overall"]) & set(B["overall"]))]
            d_y = [O["outcome"][c] - B["outcome"][c] for c in sorted(set(O["outcome"]) & set(B["outcome"]))]
            pooled[t]["ov"] += d_ov
            pooled[t]["y"] += d_y
            L.append(f"| `{route}` | {t} | {paired_boot(d_ov)} | {paired_boot(d_y)} |")
    for t in others:
        L.append(f"| **all routes (pooled cases)** | {t} | {paired_boot(pooled[t]['ov'])} | {paired_boot(pooled[t]['y'])} |")
    L += ["\n## Throughput and cost per run\n",
          "| run | teacher | model | status | teacher wall s | requests | tok in / out | out tok/s | GPUs | GPU-h | API $ |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, run in sorted(mech["runs"].items()):
        b = run["bench"] or {}
        u = b.get("usage") or {}
        ts = b.get("teacher_s")
        L.append(f"| {key} | {run['teacher']} | {b.get('model') or ''} | {run['status']} | {ts if ts is not None else '–'} "
                 f"| {u.get('answers', 0)} | {u.get('prompt_tokens', 0):,} / {u.get('completion_tokens', 0):,} "
                 f"| {(u.get('completion_tokens', 0) / ts) if ts else float('nan'):.1f} | {((b.get('server') or {}).get('gpus')) or '–'} "
                 f"| {b.get('gpu_hours') if b.get('gpu_hours') is not None else '–'} | {u.get('cost', 0.0):.4f} |")
    L += ["\n## Missing and invalid judgements\n"]
    probs = Counter(p.split(":")[0][:50] for by in jbad.values() for p in by.values())
    per_t = Counter(t for by in jbad.values() for t in by)
    L.append(f"{sum(per_t.values())} candidate judgements invalid or failed (missing data): "
             + (", ".join(f"{k} {v}" for k, v in probs.most_common(6)) or "none")
             + ("; per teacher: " + ", ".join(f"{t} {n}" for t, n in per_t.most_common()) if per_t else "") + ".")
    if second:
        ag = agreement(judg, second)
        L += ["\n## Second judge (agreement on its subset)\n", "```json", json.dumps(ag, indent=1), "```"]
    gold = [(g, json.loads(Path(g).read_text(encoding="utf-8"))) for g in a.gold or []]
    tr = [d["summary"] for _, d in gold if "summary" in d]
    if tr:                                       # gold-translate: one row per endpoint
        L += ["\n## Gold / reference: translation (bench-0.2 WMT, chrF)\n",
              "| model | endpoint | cases | parsed | chrF mean | corpus chrF | per direction |", "|---|---|---:|---:|---:|---:|---|"]
        for s_ in sorted(tr, key=lambda s_: -(s_.get("corpus_chrf") or 0)):
            L.append(f"| {s_.get('model')} | `{s_.get('endpoint')}` | {s_.get('cases')} | {s_.get('parsed')} "
                     f"| {s_.get('chrf_mean')} | {s_.get('corpus_chrf')} | {s_.get('per_direction')} |")
    for g, data in gold:
        if "summary" not in data:                # gold-morph: run -> task -> agreement
            L.append(f"\n## Gold / reference: {Path(g).name}\n")
            L.append("| run | task | records | UPOS acc | lemma acc | feature acc |")
            L.append("|---|---|---|---:|---:|---:|")
            for run, by in sorted(data.items()):
                for tid, v in sorted(by.items()):
                    if not isinstance(v, dict) or "records" not in v:
                        continue
                    L.append(f"| {run} | `{tid}` | {dict(v['records'])} | {v.get('upos_accuracy', '–')} "
                             f"| {v.get('lemma_accuracy', '–')} | {v.get('feature_accuracy', '–')} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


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
    # ------------------------------------------------------------------ teacher-routes-0.2 (full benchmark)
    p = sub.add_parser("inventory2", help="re-runnable inventory of every generation config (0.2)")
    p.add_argument("--out", required=True)
    p.add_argument("--json", help="also the rows as JSON")
    p.add_argument("--selection", default=SELECTION_DEFAULT, help="marks the selected routes")
    p.set_defaults(fn=cmd_inventory2)
    p = sub.add_parser("plan", help="resolve the selection; one run config per unit and teacher + plan.json")
    p.add_argument("--selection", default=SELECTION_DEFAULT)
    p.add_argument("--out", required=True, help="config directory, e.g. $G/tb142x-configs")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run", help="one benchmark run: case building (no --cases) or a teacher on frozen cases")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cases", help="the unit's case run (the baseline's run directory)")
    p.add_argument("--manifest", help="frozen cases.jsonl: the case run's instances must match it")
    p.add_argument("--server-record", help="server record JSON/YAML (gpus, gpu_type, host, ...)")
    p.add_argument("--plan", help="plan.json: the teacher's server record if --server-record is not given")
    p.add_argument("--base-url")
    p.add_argument("--concurrency", type=int)
    p.add_argument("--max-rounds", type=int, default=10)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("freeze", help="freeze the case set from the case runs (cases, exclusions, manifest)")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True, help="directory of the run directories ($G)")
    p.add_argument("--out", required=True, help="e.g. benchmark/teacher-routes-0.2")
    p.add_argument("--register", action="store_true", help="add exclusions.json to benchmark/extra_exclusions.yaml")
    p.add_argument("--registry", help=argparse.SUPPRESS)
    p.add_argument("--allow-unfinished", action="store_true")
    p.set_defaults(fn=cmd_freeze)
    p = sub.add_parser("check", help="completeness and pairing of every planned run")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--strict", action="store_true", help="exit 1 unless every run is complete and paired")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("evaluate2", help="mechanical results of every planned run")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_evaluate2)
    p = sub.add_parser("judge2-requests", help="judge requests for one judge endpoint (policy-checked)")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--endpoint", required=True, help="the judge's endpoint config (decides hosted vs local)")
    p.add_argument("--base-url")
    p.add_argument("--show", choices=["canonical", "raw", "first"], default="raw",
                   help="raw (default): the final accepted answer, in the format the instructions ask for")
    p.add_argument("--access", choices=["open", "local_only", "all"], default="all")
    p.add_argument("--fraction", type=float, default=1.0, help="stable subset of the cases (second judge)")
    p.add_argument("--teachers", nargs="*")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--max-output-tokens", type=int, default=12000)   # 4000 truncated ~5 % of 8-candidate judgements
    p.set_defaults(fn=cmd_judge2_requests)
    p = sub.add_parser("gold-morph", help="morphology routes against UD gold")
    p.add_argument("--plan", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_gold_morph)
    p = sub.add_parser("gold-translate", help="production translate prompt on bench-0.2 references (local only)")
    p.add_argument("--cases", required=True, help="bench-0.2 cases.jsonl.gz")
    p.add_argument("--endpoint", required=True)
    p.add_argument("--base-url")
    p.add_argument("--concurrency", type=int)
    p.add_argument("--n", type=int, help="at most this many cases")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_gold_translate)
    p = sub.add_parser("report2", help="the 0.2 report")
    p.add_argument("--plan", required=True)
    p.add_argument("--mechanical", required=True)
    p.add_argument("--judge", nargs="*", help="DIR[,DIR...]:KEY primary judgements (several: hosted open + local)")
    p.add_argument("--first", nargs="*", help="DIR[,DIR...]:KEY judgements of the first answers (--show first)")
    p.add_argument("--second", help="DIR[,DIR...]:KEY second-judge subset")
    p.add_argument("--gold", nargs="*", help="gold-morph / gold-translate outputs")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_report2)
    args = ap.parse_args()
    args.fn(args)
