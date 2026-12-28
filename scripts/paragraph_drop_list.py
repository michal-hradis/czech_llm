"""Accepted seg.split paragraph records whose targets are not all prose paragraphs (#171): headings,
list items, table rows. Written as {record id: reason} for `drop_records` of an export config.

    python scripts/paragraph_drop_list.py RUN_DIR ... --out drop_paragraphs.json
"""
import argparse
import json
from pathlib import Path

from czech_gen.det.chunks import prose_line
from czech_gen.store import read_records

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    drop = {}
    for run in a.runs:
        recs = [r for r in read_records(run).values() if r["task_id"] == "seg.split" and
                r["parameters"].get("unit") == "paragraph" and r["validation"]["status"] == "accepted"]
        bad = [r["record_id"] for r in recs if not all(prose_line(s) for s in r["target"]["segments"])]
        drop.update({i: "a target segment is not a prose paragraph (#171)" for i in bad})
        print(f"{run.name}: {len(recs)} paragraph records, {len(bad)} dropped")
    a.out.write_text(json.dumps(drop, indent=0), encoding="utf-8")
