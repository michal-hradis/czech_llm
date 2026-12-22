"""Compare query-only expansion teachers side by side (#35, the review of #41).

The same queries (the keyword forms, or the queries, of the accepted bundles of a ret.query_generate
run) are sent with the same `expansion_teacher` request to each teacher profile; the answers are
parsed with the generator's own checks, and a Markdown report shows the expansions next to each
other with the diagnostics (rejections, words not in the pool lexicon). Comparison only: nothing
is written to a run store.

    OPENROUTER_API_KEY="$(cat ~/.config/czech_llm/openrouter.key)" uv run python \\
        scripts/compare_expansion_teachers.py data/generation/rag-query-35b \\
        --teachers configs/teachers/gemma-4-31b.openrouter.yaml configs/teachers/qwen3.5-397b-a17b.openrouter.yaml \\
        --n 40 --out report.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from czech_gen.interfaces import Reject
from czech_gen.rag.queries import ExpansionTeacher
from czech_infer.config import load_config
from czech_infer.runner import execute

TYPES = ("synonyms", "related_entities", "historical_vocabulary", "mixed")


def pick_queries(run_dir: Path, n: int) -> list[dict]:
    """n expansion instances (query, expansion_type, max_items 8) from the accepted bundles,
    in record order; the expansion type rotates."""
    out = []
    for line in open(run_dir / "records.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["task_id"] != "ret.query_generate" or r["validation"]["status"] != "accepted":
            continue
        t = r["target"]
        for k, q in enumerate(t["items"]):
            v = (t.get("variants") or [{}] * len(t["items"]))[k]
            query = v.get("keywords") or q
            out.append({"id": f"{r['record_id']}/{k}", "input": {"query": query},
                        "parameters": {"expansion_type": TYPES[len(out) % len(TYPES)], "max_items": 8},
                        "strata": {}})
            if len(out) == n:
                return out
    return out


def run_teacher(path: str, insts: list[dict]) -> dict[str, dict]:
    cfg = load_config(path)
    gen = ExpansionTeacher(None)
    reqs = [{"id": i["id"], **gen.request(i)} for i in insts]
    results: dict[str, dict] = {}
    asyncio.run(execute(cfg, reqs, lambda rec: results.__setitem__(rec["id"], rec), total=len(reqs)))
    return results


def judge(inst: dict, rec: dict, pool) -> dict:
    gen = ExpansionTeacher(pool)
    if rec.get("status") != "ok":
        return {"status": rec.get("status"), "items": [], "notes": [str(rec.get("error"))]}
    try:
        t = gen.parse(inst, rec["output"])
        return {"status": "accepted", "items": t["items"], "notes": gen.take_notes()}
    except Reject as e:
        return {"status": "rejected", "items": [], "notes": [str(e)]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-lexicon", action="store_true", help="skip the pool-lexicon diagnostic")
    args = ap.parse_args(argv)
    pool = None
    if not args.no_lexicon:
        from czech_gen.run import load_exclusions
        from czech_gen.pool import SourcePool
        run = json.loads((args.run_dir / "run.json").read_text())
        cfg = run.get("config") or run
        pool = SourcePool.from_dataset(cfg["dataset_version"], load_exclusions(cfg), cfg.get("splits", ["train"]))
    insts = pick_queries(args.run_dir, args.n)
    names = [Path(t).name.removesuffix(".yaml") for t in args.teachers]
    res = {n: run_teacher(t, insts) for n, t in zip(names, args.teachers)}
    cost = {n: sum(((r.get("usage") or {}).get("cost") or 0) for r in rs.values()) for n, rs in res.items()}
    lines = [f"# Query expansion: {' vs '.join(names)}\n",
             f"{len(insts)} queries from `{args.run_dir}` (keyword forms of the bundle queries), max_items 8, "
             "expansion types rotating. Checks are `expansion_teacher`'s; *unknown* lists lower-case words not "
             "in the pool lexicon (a diagnostic, not a gate).\n"]
    summary = {n: {"accepted": 0, "rejected": 0, "items": 0, "empty": 0, "unknown": 0} for n in names}
    rows = []
    for inst in insts:
        row = [f"\n## {inst['input']['query']} — *{inst['parameters']['expansion_type']}*\n"]
        for n in names:
            j = judge(inst, res[n].get(inst["id"], {}), pool)
            s = summary[n]
            s[j["status"] if j["status"] in ("accepted", "rejected") else "rejected"] += 1
            s["items"] += len(j["items"])
            s["empty"] += j["status"] == "accepted" and not j["items"]
            unknown = [x for x in j["notes"] if "not in the pool lexicon" in x]
            s["unknown"] += len(unknown)
            shown = ", ".join(j["items"]) if j["items"] else ("(empty)" if j["status"] == "accepted" else "—")
            row.append(f"- **{n}** [{j['status']}]: {shown}\n")
            if unknown or j["status"] != "accepted":
                row.append("  - " + "; ".join(x.removeprefix("diagnostic: ") for x in (unknown or j["notes"]))[:400]
                           + "\n")
        rows += row
    lines.append("\n| teacher | accepted | rejected | expressions | empty lists | unknown-word notes | cost $ |\n"
                 "|---|---|---|---|---|---|---|\n")
    for n in names:
        s = summary[n]
        lines.append(f"| {n} | {s['accepted']} | {s['rejected']} | {s['items']} | {s['empty']} | {s['unknown']} | "
                     f"{cost[n]:.4f} |\n")
    args.out.write_text("".join(lines + rows), encoding="utf-8")
    print(json.dumps({"summary": summary, "cost": cost}, indent=1))


if __name__ == "__main__":
    main()
