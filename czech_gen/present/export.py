"""Training export (#24): accepted canonical records -> chat messages. docs/instructions.md

    czech-gen export --runs DIR ... --out D [--config configs/presentation/export.yaml]

writes D/train.jsonl (one {"messages", "meta"} per example, in record-id order) and
D/manifest.json (configuration, versions, runs, counts, output hash). The same runs, config and
code give byte-identical output. For per-epoch variation during training, use the rendering API
instead of a static export:

    p = Presenter()
    for ex in epoch_examples(p, records, epoch=e, seed=s): ...

Before presentation, exact projections add records derived from existing annotations, without a
teacher call (they are the same canonical target restricted to a subset):

    all_words -> selected   morph.lemmatize / morph.pos_tag: a few words of a fully annotated text
    all -> subset           ext.ner: the spans of some of the entity types

Only production records are exported by default: provenance mode production, the configured
dataset version and the definitive benchmark exclusions (`require` in the config); smoke and
fixture records need allow_smoke (--allow-smoke), for training-infrastructure tests. Records of a
held-out composition, and every record of a held-out evaluation run, are never exported, not even
with allow_smoke (czech_gen.heldout).

Only format, identifier and grounding checks apply here (the presenter checks every rendered
answer with the #3 validator in its displayed context); no semantic filter.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from czech_corpus.utils import REPO_ROOT, stable_hash, stable_unit

from ..heldout import training_problem
from ..store import read_records
from .compose import Presenter

DEFAULT_CONFIG = REPO_ROOT / "configs" / "presentation" / "export.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------- projections

def _word_tokens(rec: dict) -> list[int]:
    """Indices of tokens that can be asked about: words (no punctuation) whose form occurs once
    in the text, so that naming the word identifies it."""
    text, toks = rec["input"]["text"], rec["target"]["tokens"]
    forms = Counter(t["form"] for t in toks)
    return [i for i, t in enumerate(toks) if t.get("upos") != "PUNCT" and forms[t["form"]] == 1
            and any(c.isalpha() for c in t["form"]) and text.count(t["form"]) == 1]


def project_selected(rec: dict, n: int, rng: random.Random) -> dict | None:
    """An all_words morphology record restricted to n selected words."""
    cand = _word_tokens(rec)
    if len(cand) < n:
        return None
    sel = sorted(rng.sample(cand, n))
    out = copy.deepcopy(rec)
    out["parameters"]["mode"] = "selected"
    if rec["task_id"] == "morph.lemmatize":
        out["parameters"]["n_selected"] = n
    out["input"]["words"] = [rec["target"]["tokens"][i]["form"] for i in sel]
    out["target"]["selected"] = sel
    return _mark(out, rec, "all_words->selected")


def project_subset(rec: dict, rng: random.Random, max_types: int = 3) -> dict | None:
    """An ext.ner record with label_set=all restricted to a subset of the entity types: present
    types are preferred, an absent one is sometimes included (an empty answer for it).

    Exact only for annotations with nested entities (allow_nested=true): without them, an
    entity inside a wider one of another type ("Praze" in "Univerzita Karlova v Praze") is not
    annotated, and a subset without the wider type would miss it. None otherwise."""
    if not rec["target"].get("allow_nested"):
        return None
    labels = list(rec["target"].get("label_set") or [])
    present = [x for x in labels if any(s["label"] == x for s in rec["target"]["spans"])]
    if len(labels) < 2:
        return None
    k = rng.randint(1, min(max_types, len(labels) - 1))
    pool = present if present and rng.random() < 0.8 else labels
    chosen = set(rng.sample(pool, min(k, len(pool))))
    subset = [x for x in labels if x in chosen]
    out = copy.deepcopy(rec)
    out["parameters"]["label_set"] = "subset"
    out["input"]["label_set"] = ", ".join(subset)
    out["target"]["label_set"] = subset
    out["target"]["spans"] = [s for s in rec["target"]["spans"] if s["label"] in chosen]
    out["derived"] = list(out.get("derived") or []) + [{"field": "label_set", "kind": "given", "rule": "projection"}]
    return _mark(out, rec, "all->subset")


def _mark(out: dict, rec: dict, rule: str) -> dict:
    out["record_id"] = f"{rec['record_id']}~{rule.split('->')[1]}"
    out["generation"] = dict(out["generation"], projection={"from": rec["record_id"], "rule": rule})
    return out


def projections(records: list[dict], cfg: dict, seed: int) -> list[dict]:
    """Projected records of the configured share of eligible records (deterministic)."""
    pc = cfg.get("projections") or {}
    out = []
    for rec in records:
        u = stable_unit(seed, rec["record_id"], "projection")
        rng = random.Random(stable_hash(seed, rec["record_id"], "projection"))
        t, p = rec["task_id"], rec["parameters"]
        if t in ("morph.lemmatize", "morph.pos_tag") and p.get("mode") == "all_words":
            c = pc.get(t) or {}
            if u < c.get("share", 0):
                n = 1 if t == "morph.pos_tag" else rng.randint(1, c.get("max_words", 3))
                x = project_selected(rec, n, rng)
                if x:
                    out.append(x)
        elif t == "ext.ner" and p.get("label_set") == "all":
            c = pc.get(t) or {}
            if u < c.get("share", 0):
                x = project_subset(rec, rng, c.get("max_types", 3))
                if x:
                    out.append(x)
    return out


# ----------------------------------------------------------------------------- export

def provenance_problem(rec: dict, require: dict | None) -> str | None:
    """Why a record may not be exported as training data (None: it may). `require`: the
    production provenance a record must have (dataset_version, benchmark_version); None
    accepts smoke and fixture records (training-infrastructure tests only)."""
    if require is None:
        return None
    p = rec.get("provenance") or {}
    ex = p.get("exclusions") or {}
    if p.get("mode") != "production":
        return f"mode {p.get('mode')!r}"
    if p.get("dataset_version") != require["dataset_version"]:
        return f"dataset {p.get('dataset_version')!r}"
    if ex.get("benchmark_version") != require["benchmark_version"] or p.get("exclusions_fixture") is not False:
        return f"exclusions {ex.get('benchmark_version')!r}{' (fixture)' if p.get('exclusions_fixture') else ''}"
    return None


def accepted(runs: list[str | Path], require: dict | None = None, rejected: Counter | None = None) -> list[dict]:
    """Accepted records of the runs that have the required provenance (rejected ones counted
    by reason)."""
    recs = {}
    for d in runs:
        for rid, r in read_records(d).items():
            if r["validation"]["status"] != "accepted" or r.get("target") is None:
                continue
            # held-out compositions and held-out evaluation runs: never, whatever `require` is
            why = training_problem(r) or provenance_problem(r, require)
            if why:
                if rejected is not None:
                    rejected[why] += 1
                continue
            recs[rid] = r
    return [recs[k] for k in sorted(recs)]


def epoch_examples(presenter: Presenter, records: list[dict], *, epoch: int = 0, seed: int = 0,
                   demos: list[dict] | None = None):
    """The rendering API for training: one example per record and epoch (None skipped)."""
    for rec in records:
        if training_problem(rec):          # held-out: never a training example (czech_gen.heldout)
            continue
        ex = presenter.example(rec, seed=seed, epoch=epoch, demos=demos)
        if ex is not None:
            yield ex


def export(runs: list[str | Path], out: Path, config: dict | None = None, presenter: Presenter | None = None,
           allow_smoke: bool = False) -> dict:
    """Export the runs. Only production records with the configured dataset and benchmark
    exclusions are exported, unless allow_smoke (training-infrastructure tests)."""
    cfg = config or load_config()
    seed = int(cfg.get("seed", 0))
    p = presenter or Presenter(config=cfg.get("presenter"))
    not_exported: Counter = Counter()
    records = accepted(runs, None if allow_smoke else cfg["require"], not_exported)
    records = records + projections(records, cfg, seed)
    records.sort(key=lambda r: r["record_id"])
    demos = records if cfg.get("demonstrations", False) else None
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter] = {k: Counter() for k in ("task", "rendering", "style", "core_origin", "scheme",
                                                          "wrapper", "skipped", "demonstration", "projection")}
    h = hashlib.sha256()
    n = 0
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for epoch in range(int(cfg.get("presentations", 1))):
            for rec in records:
                ex = p.example(rec, seed=seed, epoch=epoch, demos=demos)
                if ex is None:
                    counts["skipped"][rec["task_id"]] += 1
                    continue
                m = ex["meta"]
                m["sources"] = [{k: s.get(k) for k in ("doc_id", "component", "redistribution")} for s in rec["sources"]]
                m["label_quality"] = rec["generation"].get("label_quality")
                if rec["generation"].get("projection"):
                    m["projection"] = rec["generation"]["projection"]
                    counts["projection"][rec["task_id"]] += 1
                line = json.dumps(ex, ensure_ascii=False, sort_keys=True) + "\n"
                f.write(line)
                h.update(line.encode())
                n += 1
                counts["task"][rec["task_id"]] += 1
                counts["rendering"][f"{rec['task_id']}:{m['rendering']}"] += 1
                counts["style"][m["core"]["style"]] += 1
                counts["core_origin"][m["core"]["origin"]] += 1
                counts["scheme"][(m.get("ids") or {}).get("scheme", "none")] += 1
                counts["wrapper"][m["layout"]["wrapper"]] += 1
                if m.get("demonstration"):
                    counts["demonstration"][rec["task_id"]] += 1
    manifest = {
        "examples": n, "records": len(records),
        "projected_records": sum(1 for r in records if r["generation"].get("projection")), "sha256": h.hexdigest(), "config": cfg, "allow_smoke": allow_smoke,
        "not_exported": dict(sorted(not_exported.items())),
        "presentation_version": p.spec.version,
        "pools": {t: p.pool_version(t) for t in sorted({r["task_id"] for r in records})},
        "runs": [_run_info(d) for d in runs],
        "counts": {k: dict(sorted(v.items())) for k, v in counts.items()},
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, sort_keys=True)
    return {k: manifest[k] for k in ("examples", "records", "sha256", "presentation_version")} | \
        {"skipped": manifest["counts"]["skipped"], "not_exported": manifest["not_exported"]}


def _run_info(d) -> dict:
    path = Path(d) / "run.json"
    if not path.exists():
        return {"dir": str(d)}
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    return {"dir": str(d), "name": (run.get("config") or {}).get("name"), "fingerprint": run.get("fingerprint")}
