"""Validation translation examples of the #120 split, with their direction and source text.
usage: val_translate.py vloss.npz OUT.jsonl   (main environment; reads the export's canonical records)

Writes one line per validation `tr.translate` example: row number, record id, direction, source text,
target, and the prompt (all messages but the last), for generation with `copies.py generate`."""
import json, os, sys
import numpy as np
from pathlib import Path
from czech_gen.store import _read

G = os.environ["CZECH_CORPUS_DATA"] + "/generation/prod-export-v3"
Z = np.load(sys.argv[1])
tasks = list(Z["tasks"])
rows = {int(r) for r, t in zip(Z["row"], Z["task"]) if tasks[int(t)] == "tr.translate"}
ex, n = {}, 0
with open(G + "/train.jsonl") as f:
    for line in f:
        if not line.strip():
            continue
        if n in rows:
            r = json.loads(line)
            ex[n] = {"row": n, "record_id": r["meta"]["record_id"], "prompt": r["messages"][:-1],
                     "target": r["messages"][-1]["content"]}
        n += 1
want = {e["record_id"]: e for e in ex.values()}
for run in json.load(open(G + "/manifest.json"))["runs"]:
    p = os.path.join(run["dir"], "records.jsonl")
    if not os.path.exists(p):
        continue
    for rec in _read(Path(p)):
        e = want.get(rec["record_id"])
        if e is not None and rec["task_id"] == "tr.translate":
            e["direction"] = rec["parameters"]["direction"]
            e["source"] = rec["input"]["text"]
missing = [e["record_id"] for e in ex.values() if "source" not in e]
assert not missing, f"{len(missing)} records not found, e.g. {missing[:3]}"
with open(sys.argv[2], "w") as f:
    for e in ex.values():
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
from collections import Counter
print(len(ex), Counter(e["direction"] for e in ex.values()))
