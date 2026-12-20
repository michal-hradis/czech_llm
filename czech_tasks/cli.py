"""czech-tasks validate | summary | docs"""

from __future__ import annotations

import argparse
import json
import sys

from . import catalogue


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="czech-tasks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="check the catalogue in tasks/")
    sub.add_parser("summary", help="counts by family, method, target type, benchmark slice")
    d = sub.add_parser("docs", help="regenerate docs/task_catalogue.md from tasks/")
    d.add_argument("--check", action="store_true", help="fail if the generated file is out of date")
    args = ap.parse_args(argv)

    if args.cmd == "validate":
        errs = catalogue.validate()
        for e in errs:
            print(e)
        n = len(catalogue.load().tasks)
        print(f"{n} tasks, {len(errs)} errors", file=sys.stderr)
        sys.exit(1 if errs else 0)
    elif args.cmd == "summary":
        print(json.dumps(catalogue.summary(), ensure_ascii=False, indent=2))
    elif args.cmd == "docs":
        from .docs import DOC_PATH, render
        text = render(catalogue.load())
        if args.check:
            ok = DOC_PATH.exists() and DOC_PATH.read_text(encoding="utf-8") == text
            print("up to date" if ok else f"{DOC_PATH} is out of date: run czech-tasks docs")
            sys.exit(0 if ok else 1)
        DOC_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {DOC_PATH}")


if __name__ == "__main__":
    main()
