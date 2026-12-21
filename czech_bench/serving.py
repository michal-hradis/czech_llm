"""Serving provenance of the teacher runs (#6, scripts/run_teachers.sh).

* `revision`: the model revision every configuration of one server names. All configurations
  served by one server must name the same model and revision; it is passed to vLLM (`--revision`),
  so the served snapshot is the recorded one also offline.
* `record`: decide, before a configuration is run, what happens to its serving record
  (`servers/<config>.json`), so that a resumed or repeated invocation never rewrites the record of
  a finished run (its GPU count is what its cost is computed from):

  - the run is complete (every request has an ok / truncated result): nothing runs, the record is
    kept (exit 10);
  - the run is partial: the new server must be compatible with the recorded one (same model,
    revision, vLLM version, tensor parallelism, GPU type, context length and extra arguments);
    the record is kept (exit 0), or the run is refused (exit 1);
  - nothing has run yet: the new record is written (exit 0).

Usage: python -m czech_bench.serving revision MODEL CONFIG.yaml ...
       python -m czech_bench.serving record NEW_RECORD.json CONFIG_NAME RUN_DIR REQUESTS.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

COMPATIBLE = ("model", "revision", "vllm_version", "tp", "gpu", "max_len", "extra", "gpu_util", "max_seqs")
DONE = {"ok", "truncated"}


def revision(model: str, configs: list[Path]) -> str:
    revs = set()
    for p in configs:
        c = yaml.safe_load(p.read_text(encoding="utf-8"))
        if c.get("model") != model:
            raise SystemExit(f"{p.name}: model {c.get('model')!r}, but the server serves {model!r}")
        if not c.get("model_revision"):
            raise SystemExit(f"{p.name}: no model_revision")
        revs.add(c["model_revision"])
    if len(revs) != 1:
        raise SystemExit(f"configurations of one server name different revisions: {sorted(revs)}")
    return revs.pop()


def run_state(run_dir: Path, requests: Path) -> str:
    """"complete", "partial" or "new"."""
    res = run_dir / "results.jsonl"
    if not res.exists():
        return "new"
    last = {}
    with res.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r.get("status")
    if not last:
        return "new"
    with requests.open(encoding="utf-8") as f:
        ids = [json.loads(line)["id"] for line in f if line.strip()]
    return "complete" if all(last.get(i) in DONE for i in ids) else "partial"


def incompatible(old: dict, new: dict) -> list[str]:
    return [f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in COMPATIBLE if old.get(k) != new.get(k)]


def record(new_path: Path, cfg: str, run_dir: Path, requests: Path) -> int:
    new = json.loads(new_path.read_text(encoding="utf-8"))
    target = run_dir / "servers" / f"{cfg}.json"
    state = run_state(run_dir / "runs" / cfg, requests)
    if state == "complete":
        print(f"{cfg}: complete; serving record kept", file=sys.stderr)
        return 10
    if state == "partial" and target.exists():
        bad = incompatible(json.loads(target.read_text(encoding="utf-8")), new)
        if bad:
            print(f"{cfg}: partial run made with another serving configuration ({'; '.join(bad)}); "
                  f"finish it with the recorded one or move runs/{cfg} away", file=sys.stderr)
            return 1
        print(f"{cfg}: resuming; serving record kept", file=sys.stderr)
        return 0
    target.write_text(json.dumps(new, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "revision" and len(a) >= 3:
        print(revision(a[1], [Path(p) for p in a[2:]]))
        return 0
    if a and a[0] == "record" and len(a) == 5:
        return record(Path(a[1]), a[2], Path(a[3]), Path(a[4]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
