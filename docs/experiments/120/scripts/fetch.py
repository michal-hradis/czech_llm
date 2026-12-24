"""ClearML scalars of the four #120 runs (train/eval curves). usage: fetch.py OUT.json (needs clearml and ~/clearml.conf)"""
import json, os, sys
from clearml import Task
RR = os.environ["CZECH_CORPUS_DATA"] + "/training/runs/"
out = {}
for k, n in zip("ABCD", ["qwen3-0.6b-prod-v3-lr2e-5-b64-s0", "qwen3-0.6b-prod-v3-lr5e-5-b64-s0", "qwen3-0.6b-prod-v3-lr2e-5-b128-s0", "qwen3-0.6b-prod-v3-lr5e-5-b128-s0"]):
    tid = open(RR + n + "/clearml_task_id").read().strip()
    t = Task.get_task(task_id=tid)
    s = t.get_reported_scalars(max_samples=0)
    out[k] = {"task_id": tid, "name": n, "url": t.get_output_log_web_page(), "scalars": {g + "/" + m: {"x": v["x"], "y": v["y"]} for g, ms in s.items() for m, v in ms.items()}}
    print(k, tid, list(out[k]["scalars"]), {m: len(v["x"]) for m, v in out[k]["scalars"].items()})
json.dump(out, open(sys.argv[1], "w"))
