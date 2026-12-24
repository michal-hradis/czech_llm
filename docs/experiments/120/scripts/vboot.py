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
cl = np.array([find(keys[int(r)][0]) for r in rows])        # the component key itself: deterministic
uniq, cid = np.unique(cl, return_inverse=True)
names = {"A": "qwen3-0.6b-prod-v3-lr2e-5-b64-s0", "B": "qwen3-0.6b-prod-v3-lr5e-5-b64-s0",
         "C": "qwen3-0.6b-prod-v3-lr2e-5-b128-s0", "D": "qwen3-0.6b-prod-v3-lr5e-5-b128-s0"}
NB = 2000
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(NB)])
q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
PAIRS = [("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"), ("D", "A"), ("C", "B")]


def stats(mask):
    """Loss and paired differences over the examples in mask; the same cluster resamples (W) for every
    subset, clusters without an example of the subset contribute nothing."""
    tok = Z[names["A"] + ".n"] * mask
    cnt = np.bincount(cid, tok, minlength=len(uniq))
    nll = {k: np.bincount(cid, Z[v + ".nll"] * mask, minlength=len(uniq)) for k, v in names.items()}
    den = W @ cnt
    reps = {k: W @ v / den for k, v in nll.items()}
    o = {"examples": int(mask.sum()), "clusters": int((cnt > 0).sum()), "response_tokens": int(cnt.sum()),
         "loss": {k: {"point": float(v.sum() / cnt.sum()), "ci95": q(reps[k])} for k, v in nll.items()}, "diff": {}}
    for a, b in PAIRS:
        d = reps[a] - reps[b]
        o["diff"][f"{a}-{b}"] = {"point": o["loss"][a]["point"] - o["loss"][b]["point"], "ci95": q(d),
                                 "p_a_lower": float((d < 0).mean())}
    return o


out = {"n_boot": NB, **stats(np.ones(len(rows)))}
taskv = np.array([fam[int(r)] for r in rows])
out["tasks"] = {t: stats((taskv == t).astype(float)) for t in ("tr.translate",)}
# per family (task prefix), point estimates
famv = np.array([t.split(".")[0] for t in taskv])
out["family"] = {}
for f in sorted(set(famv)):
    m = famv == f
    out["family"][f] = {"examples": int(m.sum()), "tokens": int(Z[names["A"] + ".n"][m].sum()),
                        **{k: float(Z[v + ".nll"][m].sum() / Z[v + ".n"][m].sum()) for k, v in names.items()}}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for name, o in [("all", out)] + list(out["tasks"].items()):
    print(name, o["examples"], "examples,", o["clusters"], "clusters")
    for k, v in o["loss"].items():
        print("  %s %.5f [%.5f, %.5f]" % (k, v["point"], *v["ci95"]))
    for k, v in o["diff"].items():
        print("  %s %+.5f [%+.5f, %+.5f] p_lower %.3f" % (k, v["point"], *v["ci95"], v["p_a_lower"]))
for f, v in out["family"].items():
    print(f, v["examples"], " ".join(f"{k}={v[k]:.4f}" for k in "ABCD"))
