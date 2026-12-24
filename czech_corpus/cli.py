"""Command line entry point.

    czech-corpus prepare wikipedia wikisource ...   # adapters -> data/sources/<name>.jsonl.gz
    czech-corpus --config configs/sources.v0.3.yaml prepare semant   # -> data/sources/v0.3/semant.jsonl.gz
    czech-corpus build --version v0.2               # filter, dedup, split, stats -> $CZECH_CORPUS_DATA/dataset/v0.2
    czech-corpus stats $CZECH_CORPUS_DATA/dataset/v0.2   # recompute statistics
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from .sources import ADAPTERS, get_adapter
from .utils import REPO_ROOT, SOURCES_DIR, write_jsonl

CONFIG = REPO_ROOT / "configs" / "sources.yaml"


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def load_config(path: Path = CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sources_dir(cfg_all: dict) -> Path:
    """Where prepared sources go: ``$CZECH_CORPUS_DATA/sources`` (v0.1, v0.2), or the config's
    ``sources_dir`` below it (``sources/v0.3``), so a new version never overwrites the inputs an
    earlier version was built from."""
    sub = cfg_all.get("sources_dir")
    return SOURCES_DIR / sub if sub else SOURCES_DIR


def cmd_prepare(args) -> None:
    cfg_all = load_config(Path(args.config))
    for name in args.sources:
        cfg = dict(cfg_all.get(name) or {})
        for kv in args.set or []:
            k, v = kv.split("=", 1)
            cfg[k] = yaml.safe_load(v)
        adapter = get_adapter(name)
        out = sources_dir(cfg_all) / f"{name}.jsonl.gz"
        t0 = time.time()
        seen: set[str] = set()

        def records():
            for doc in tqdm(adapter.iter_documents(cfg), desc=name, unit="doc",
                            disable=not sys.stderr.isatty(), mininterval=10):
                if doc.id in seen:
                    continue
                seen.add(doc.id)
                yield doc.to_json()

        n = write_jsonl(out, records())
        manifest = {
            "source": name,
            "n_documents": n,
            "config": cfg,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
            "git_commit": git_commit(),
        }
        stats = getattr(adapter, "STATS", None)   # what the adapter reports about its run
        if stats:
            manifest["adapter_stats"] = stats
        out.with_suffix("").with_suffix(".manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {n} documents -> {out}", file=sys.stderr)


def cmd_build(args) -> None:
    from .build import build
    build(version=args.version, sources=args.sources, config=load_config(Path(args.config)))


def cmd_stats(args) -> None:
    from .stats import write_stats
    write_stats(Path(args.dataset_dir))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="czech-corpus")
    p.add_argument("--config", default=str(CONFIG))
    sub = p.add_subparsers(required=True)

    a = sub.add_parser("prepare", help="run source adapters")
    a.add_argument("sources", nargs="+", choices=sorted(ADAPTERS))
    a.add_argument("--set", action="append", help="override config key=value (YAML value)")
    a.set_defaults(func=cmd_prepare)

    b = sub.add_parser("build", help="filter, deduplicate, split and describe")
    b.add_argument("--version", required=True)
    b.add_argument("--sources", nargs="*", help="default: all prepared sources")
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("stats", help="recompute statistics of a built dataset")
    s.add_argument("dataset_dir")
    s.set_defaults(func=cmd_stats)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
