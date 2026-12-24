"""Validation loss with source-clustered paired bootstrap (#120). usage: vboot.py vloss.npz OUT.json
Clusters: connected components of the examples' source keys (czech_train.data.source_keys)."""
import json, os, sys, numpy as np
from czech_train.data import source_keys, assign_split, VALIDATION

TRAIN = os.environ["CZECH_CORPUS_DATA"] + "/generation/prod-export-v3/train.jsonl"
Z = np.load(sys.argv[1])
rows = Z["row"]; want = set(int(r) for r in rows)
keys, fam = {}, {}
n = 0
with open(TRAIN) as f:
    for line in f:
        if not line.strip():
            continue
        if n in want:
            r = json.loads(line)
            assert assign_split(r, 0.01, 0) == VALIDATION, n
            keys[n] = source_keys(r); fam[n] = r["meta"]["task_id"]
        n += 1
parent = {}
def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for ks in keys.values():
    for k in ks[1:]:
        parent[find(k)] = find(ks[0])
cl = np.array([hash(find(keys[int(r)][0])) for r in rows])
uniq, cid = np.unique(cl, return_inverse=True)
names = {"A": "qwen3-0.6b-prod-v3-lr2e-5-b64-s0", "B": "qwen3-0.6b-prod-v3-lr5e-5-b64-s0",
         "C": "qwen3-0.6b-prod-v3-lr2e-5-b128-s0", "D": "qwen3-0.6b-prod-v3-lr5e-5-b128-s0"}
nll = {k: np.bincount(cid, Z[v + ".nll"]) for k, v in names.items()}
cnt = np.bincount(cid, Z[names["A"] + ".n"])
NB = 2000
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(NB)])
den = W @ cnt
reps = {k: W @ v / den for k, v in nll.items()}
q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
out = {"examples": int(len(rows)), "clusters": int(len(uniq)), "response_tokens": int(cnt.sum()), "n_boot": NB,
       "loss": {k: {"point": float(v.sum() / cnt.sum()), "ci95": q(reps[k])} for k, v in nll.items()}, "diff": {}}
for a, b in [("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("D", "A"), ("C", "B")]:
    d = reps[a] - reps[b]
    out["diff"][f"{a}-{b}"] = {"point": out["loss"][a]["point"] - out["loss"][b]["point"], "ci95": q(d),
                               "p_a_lower": float((d < 0).mean())}
# per family (task prefix), point estimates
famv = np.array([fam[int(r)].split(".")[0] for r in rows])
out["family"] = {}
for f in sorted(set(famv)):
    m = famv == f
    out["family"][f] = {"examples": int(m.sum()), "tokens": int(Z[names["A"] + ".n"][m].sum()),
                        **{k: float(Z[v + ".nll"][m].sum() / Z[v + ".n"][m].sum()) for k, v in names.items()}}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: out[k] for k in ("examples", "clusters", "loss", "diff")}, indent=1))
for f, v in out["family"].items():
    print(f, v["examples"], " ".join(f"{k}={v[k]:.4f}" for k in "ABCD"))
