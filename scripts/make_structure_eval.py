"""Held-out prompt-structure evaluation set (#138; used by the student evaluation of #60).

Renders validation-split records in prompt structures that training never shows (structure.yaml
`heldout`: held-out English instruction cores, the held-out position `split_reversed`, held-out
system messages, reserved combined task pairs, held-out combined and follow-up wording), each
next to a control: the same records in the corresponding seen structure. The difference between
a condition and its control measures the effect of the unseen structure (or wording) on the
same records, separately from the wording variation of #136.

    # build: the evaluation file, inference requests and references (project environment)
    uv run --offline python scripts/make_structure_eval.py build \\
        --manifest $G/<export>/manifest.json --split $T/splits/<export>-s0 \\
        --config configs/presentation/export_v5_example.yaml --per-task 40 --out $G/<prefix>-structure-eval

    # the student answers every request (docs/training.md#evaluating-a-student: serve the model)
    uv run czech-infer run --config configs/inference/vllm_local.yaml --model student \\
        --requests $OUT/requests.jsonl --out $OUT/gen-<model>
    uv run czech-infer export $OUT/gen-<model> --requests $OUT/requests.jsonl --out $OUT/pred-<model>.jsonl

    # score: per condition and its control (paired on the same records)
    uv run --offline python scripts/make_structure_eval.py score --out $OUT $OUT/pred-<model>.jsonl

Validation-split records: every source split unit of the record (czech_train.data.unit_key) is
in the validation files of the split (validation.jsonl, validation_new.jsonl) and none is in its
train.jsonl, and no source document is in train.jsonl. The evaluation file can be audited
against the training file with `czech-train check-split train=$T/.../train.jsonl
structure_eval=$OUT/structure_eval.jsonl`. The file contains restricted texts: it stays under
$CZECH_CORPUS_DATA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

VERSION = 1
SPLIT_FILES = ("train", "validation", "validation_new")


def conditions(structure: dict) -> dict[str, dict]:
    """name -> {config: Structurer config, keep: (meta.structure -> bool), control: name, extra: bool}.
    Single-record conditions render one example per record; extra ones (combined, follow-up)
    use Structurer.extra over all validation records."""
    comb_tasks = list((structure.get("combined") or {}).get("tasks") or [])
    fu = {k: v for k, v in (structure.get("followup") or {}).items() if k not in ("reformat_types", "bullets_tasks")}
    kinds = [k for k, v in fu.items() if v]
    followup = {k: 1.0 / len(kinds) for k in kinds} if kinds else {}
    for k in ("reformat_types", "bullets_tasks"):
        if (structure.get("followup") or {}).get(k):
            followup[k] = structure["followup"][k]
    comb = {"share": 1.0, "tasks": comb_tasks}
    sys_mix = {"generic": 0.5, "task": 0.5}
    return {
        "seen": {"config": {}, "keep": lambda s: s["kind"] == "single" and s["language"] == "cs", "control": None},
        "english_seen": {"config": {"english": {"share": 1.0}}, "keep": lambda s: s["language"] == "en",
                         "control": "seen"},
        "english_heldout": {"config": {"english": {"share": 1.0}, "heldout": ["english"]},
                            "keep": lambda s: s["language"] == "en", "control": "english_seen"},
        "position_seen": {"config": {"position": {"split": 1.0}}, "keep": lambda s: s["position"] == "split",
                          "control": "seen"},
        "position_heldout": {"config": {"position": {"split_reversed": 1.0}, "heldout": ["position"]},
                             "keep": lambda s: s["position"] == "split_reversed", "control": "position_seen"},
        "system_seen": {"config": {"system": sys_mix}, "keep": lambda s: s["system"] in sys_mix, "control": "seen"},
        "system_heldout": {"config": {"system": sys_mix, "heldout": ["system"]},
                           "keep": lambda s: s["system"] in sys_mix, "control": "system_seen"},
        "combined_seen": {"config": {"combined": comb}, "keep": lambda s: s["kind"] == "combined", "control": None,
                          "extra": True},
        "combined_heldout_wording": {"config": {"combined": comb, "heldout": ["combined_wording"]},
                                     "keep": lambda s: s["kind"] == "combined", "control": "combined_seen",
                                     "extra": True},
        "combined_heldout_pairs": {"config": {"combined": comb, "heldout": ["combined_pairs"]},
                                   "keep": lambda s: s["kind"] == "combined", "control": "combined_seen",
                                   "extra": True, "unpaired": True},
        "followup_seen": {"config": {"followup": followup}, "keep": lambda s: s["kind"] == "followup",
                          "control": None, "extra": True},
        "followup_heldout": {"config": {"followup": followup, "heldout": ["followup"]},
                             "keep": lambda s: s["kind"] == "followup", "control": "followup_seen", "extra": True},
    }


# ----------------------------------------------------------------------------- the split

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(root: Path) -> dict:
    """Source split keys and documents of the train file and of the validation files of a
    czech-train split directory (refused if its audit is not clean)."""
    from czech_train.data import unit_key
    sj = root / "split.json"
    if sj.exists() and not (json.loads(sj.read_text(encoding="utf-8")).get("audit") or {}).get("disjoint", False):
        raise SystemExit(f"{sj}: the split audit is not clean")
    sets = {k: set() for k in ("train_keys", "train_docs", "val_keys", "val_docs")}
    prov = {}
    for name in SPLIT_FILES:
        f = root / f"{name}.jsonl"
        if not f.exists():
            if name == "train":
                raise SystemExit(f"{f}: no train file")
            continue
        prov[name] = {"path": str(f), "sha256": sha256(f)}
        side = "train" if name == "train" else "val"
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                for s in (json.loads(line).get("meta") or {}).get("sources") or []:
                    if (k := unit_key(s)):
                        sets[f"{side}_keys"].add(k)
                    if s.get("doc_id"):
                        sets[f"{side}_docs"].add(s["doc_id"])
    return {**sets, "provenance": prov}


def in_validation(rec: dict, split: dict) -> bool:
    from czech_train.data import unit_key
    keys = [unit_key(s) for s in rec["sources"]]
    docs = [s.get("doc_id") for s in rec["sources"]]
    return (bool(keys) and all(k and k in split["val_keys"] and k not in split["train_keys"] for k in keys)
            and not any(d in split["train_docs"] for d in docs))


# ----------------------------------------------------------------------------- build

def _order(name: str, ex: dict) -> str:
    return hashlib.sha1(f"{name}|{ex['meta']['record_id']}".encode()).hexdigest()


def build(args) -> dict:
    from czech_gen.present import export as exp
    from czech_gen.present.compose import Presenter, example_sources
    from czech_gen.present.structure import Structurer

    cfg = exp.load_config(args.config)
    runs = list(args.runs or [])
    if args.manifest:
        runs += [r["dir"] for r in json.loads(Path(args.manifest).read_text(encoding="utf-8"))["runs"]]
    if not runs:
        raise SystemExit("no runs (--runs or --manifest)")
    split = read_split(Path(args.split))
    not_exported: Counter = Counter()
    records = exp.accepted(runs, None if args.allow_smoke else cfg["require"], not_exported, cfg.get("exclude"),
                           {} if args.allow_smoke else exp._dropped(cfg.get("drop_records")))
    records = exp.overlap_gated(records, not_exported, Counter())
    val = [r for r in records if in_validation(r, split)]
    print(f"records {len(records)}, validation-split {len(val)}", file=sys.stderr, flush=True)
    p = Presenter(config=cfg.get("presenter"))
    seed = int(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conds = conditions(cfg.get("structure") or {})
    rows, counts = [], defaultdict(Counter)
    for name, c in conds.items():
        st = Structurer(p, c["config"], seed)
        if c.get("extra"):
            exs = st.extra(val, 0)
        else:
            exs = []
            for rec in val:
                ex = st.example(rec, 0)
                if ex is not None:
                    ex["meta"]["sources"] = example_sources(rec, ex["meta"])
                    exs.append(ex)
        exs = [e for e in exs if c["keep"](e["meta"]["structure"])]
        per_task: Counter = Counter()
        for ex in sorted(exs, key=lambda e: _order(name, e)):
            t = ex["meta"]["task_id"]
            if per_task[t] >= args.per_task:
                continue
            per_task[t] += 1
            ex["meta"]["structure_eval"] = {"version": VERSION, "condition": name, "control": c["control"],
                                            "heldout": sorted(c["config"].get("heldout") or [])}
            rows.append(ex)
            counts[name][t] += 1
    # the controls must cover the records of their conditions where the record has one
    rows.sort(key=lambda e: (e["meta"]["structure_eval"]["condition"], e["meta"]["record_id"]))
    with open(out / "structure_eval.jsonl", "w", encoding="utf-8") as f, \
            open(out / "requests.jsonl", "w", encoding="utf-8") as fr:
        for i, ex in enumerate(rows):
            cond = ex["meta"]["structure_eval"]["condition"]
            rid = f"{cond}/{i:06d}"
            ex["meta"]["structure_eval"]["id"] = rid
            f.write(json.dumps(ex, ensure_ascii=False, sort_keys=True) + "\n")
            ans = ex["messages"][-1]["content"]
            fr.write(json.dumps({"id": rid, "messages": ex["messages"][:-1], "temperature": 0.0,
                                 "max_output_tokens": max(256, min(4096, 2 * len(ans) // 3 + 64)),
                                 "task_id": ex["meta"]["task_id"], "condition": cond,
                                 "record_id": ex["meta"]["record_id"]}, ensure_ascii=False) + "\n")
    leaks = [r["meta"]["record_id"] for r in rows
             if any(s.get("doc_id") in split["train_docs"] for s in r["meta"].get("sources") or [])]
    if leaks:
        raise SystemExit(f"{len(leaks)} evaluation examples share a document with train.jsonl, e.g. {leaks[:3]}")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest = {"version": VERSION, "examples": len(rows), "validation_records": len(val),
                "conditions": {k: {"control": c["control"], "heldout": sorted(c["config"].get("heldout") or []),
                                   "examples": sum(counts[k].values()), "tasks": dict(sorted(counts[k].items()))}
                               for k, c in conds.items()},
                "per_task": args.per_task, "seed": seed, "config": args.config, "runs": runs,
                "split": split["provenance"], "presentation_version": p.spec.version, "commit": commit,
                "sha256": {"structure_eval": sha256(out / "structure_eval.jsonl"),
                           "requests": sha256(out / "requests.jsonl")}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


# ----------------------------------------------------------------------------- score

def _norm(t: str | None) -> str:
    return " ".join((t or "").split())


def similarity(a: str, b: str) -> float:
    a, b = _norm(a)[:4000], _norm(b)[:4000]
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def headings_ok(row: dict, output: str) -> bool | None:
    """A combined answer: the part headings of the reference, in order, each on its own line."""
    s = row["meta"]["structure"]
    if s["kind"] != "combined":
        return None
    ref_lines = row["messages"][-1]["content"].split("\n")
    heads = [ln for ln in ref_lines if re.fullmatch(r"(Úkol \d:|\d\)|### Odpověď \d|Odpověď \(\d\):|== \d ==)", ln.strip())]
    lines = [ln.strip() for ln in (output or "").split("\n")]
    pos = 0
    for h in heads:
        try:
            pos = lines.index(h.strip(), pos) + 1
        except ValueError:
            return False
    return True


def score(args) -> dict:
    out = Path(args.out)
    rows = {}
    with open(out / "structure_eval.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["meta"]["structure_eval"]["id"]] = r
    preds = {}
    with open(args.predictions, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            preds[p["id"]] = p.get("output")
    per = defaultdict(dict)          # condition -> record key -> metrics
    for rid, r in rows.items():
        se = r["meta"]["structure_eval"]
        o = preds.get(rid)
        ref = r["messages"][-1]["content"]
        m = {"exact": float(_norm(o) == _norm(ref)), "similarity": similarity(o or "", ref), "answered": float(o is not None)}
        h = headings_ok(r, o or "")
        if h is not None:
            m["headings"] = float(h)
        key = r["meta"]["record_id"]
        if r["meta"]["structure"]["kind"] == "followup":
            key = key.split("~followup-")[0]
        per[se["condition"]][key] = m
    res = {}
    conds = {r["meta"]["structure_eval"]["condition"]: r["meta"]["structure_eval"]["control"] for r in rows.values()}
    for cond, ctrl in sorted(conds.items()):
        d = per[cond]
        mean = {k: round(sum(x[k] for x in d.values() if k in x) / max(1, sum(1 for x in d.values() if k in x)), 4)
                for k in ("exact", "similarity", "answered", "headings") if any(k in x for x in d.values())}
        entry = {"n": len(d), **mean, "control": ctrl}
        if ctrl and ctrl in per:
            shared = sorted(set(d) & set(per[ctrl]))
            entry["paired_n"] = len(shared)
            for k in ("exact", "similarity"):
                if shared:
                    entry[f"delta_{k}"] = round(sum(d[x][k] - per[ctrl][x][k] for x in shared) / len(shared), 4)
        res[cond] = entry
    (out / f"scores-{Path(args.predictions).stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", nargs="*", default=[])
    b.add_argument("--manifest", help="an export's manifest.json: its runs")
    b.add_argument("--split", required=True, help="a czech-train split directory (train.jsonl, validation*.jsonl)")
    b.add_argument("--config", default="configs/presentation/export_v5_example.yaml")
    b.add_argument("--per-task", type=int, default=40, help="examples per condition and task")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--allow-smoke", action="store_true", help="fixture records (tests)")
    b.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True, help="the build directory")
    s.add_argument("predictions", help="czech-infer export of the student's answers to requests.jsonl")
    args = ap.parse_args(argv)
    res = build(args) if args.cmd == "build" else score(args)
    print(json.dumps(res if args.cmd == "score" else {k: res[k] for k in ("examples", "validation_records", "conditions")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
