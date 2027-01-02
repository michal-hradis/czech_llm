"""Per-task answers NLL of two students against the growth of each task's training data (#188).

usage: tasks.py OLD.jsonl NEW.jsonl OLD_TRAIN.jsonl NEW_TRAIN.jsonl OUT.json [SVG]

OLD/NEW.jsonl: per-text scores of text_perplexity.py (set "answers"), on the same validation file.
*_TRAIN.jsonl: the training splits; examples are counted per task from meta.record_id.
NLL is summed per task and divided by the answer characters, so models with other tokenizers compare.
Intervals: 1,000 bootstrap replicates over validation source clusters (seed 0)."""
import collections, json, math, random, re, sys

old_f, new_f, old_tr, new_tr, out = sys.argv[1:6]
svg = sys.argv[6] if len(sys.argv) > 6 else None


def counts(path):
    c = collections.Counter()
    pat = re.compile(r'"record_id": "([^/"]+)/')
    with open(path) as f:
        for line in f:
            m = pat.search(line)
            c[m.group(1) if m else "(no record id)"] += 1
    return c


def scores(path):
    return {r["id"]: r for r in map(json.loads, open(path)) if r["set"] == "answers"}


c_old, c_new = counts(old_tr), counts(new_tr)
a, b = scores(old_f), scores(new_f)
ids = sorted(set(a) & set(b))
NAMES = {"qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B", "qwen3.5-2b": "Qwen3.5-2B", "gemma4-e2b": "Gemma 4 E2B"}
_run = b[ids[0]]["model"].split("-prod-")[0] if ids else "?"
model_name = NAMES.get(_run, _run)
by_cluster = collections.defaultdict(list)
for i in ids:
    by_cluster[a[i]["cluster"]].append(i)


def agg(sel):
    t = collections.defaultdict(lambda: [0.0, 0.0, 0, 0])
    for i in sel:
        g = t[a[i]["group"]]
        g[0] += a[i]["nll"]; g[1] += b[i]["nll"]; g[2] += a[i]["chars"]; g[3] += 1
    return t


def growth(task):
    if "+" in task:    # combined request: several tasks in one prompt, its own bin
        return -1.0
    o = c_old.get(task, 0)
    return c_new.get(task, 0) / o if o else math.inf


BINS = [("unchanged (< 1.05×)", 0, 1.05), ("1.05–1.5×", 1.05, 1.5), ("1.5–2.5×", 1.5, 2.5),
        ("≥ 2.5×", 2.5, math.inf), ("new task (not in old training)", math.inf, math.inf),
        ("combined requests (several tasks in one prompt)", -1.0, 0.0)]


def in_bin(task, lo, hi):
    g = growth(task)
    return g == math.inf if lo == math.inf else lo <= g < hi


def summary(t):
    res = {"all": None, "bins": {}}
    X = sum(v[0] for v in t.values()); Y = sum(v[1] for v in t.values())
    res["all"] = Y / X
    for name, lo, hi in BINS:
        T = [v for k, v in t.items() if in_bin(k, lo, hi)]
        x = sum(v[0] for v in T); y = sum(v[1] for v in T)
        res["bins"][name] = y / x if x else None
    return res


point = agg(ids)
est = summary(point)
rng = random.Random(0); clusters = sorted(by_cluster); reps = []
for _ in range(1000):
    sel = [i for c in (rng.choice(clusters) for _ in clusters) for i in by_cluster[c]]
    reps.append(summary(agg(sel)))


def ci(get):
    v = sorted(x for x in map(get, reps) if x is not None)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]] if v else None


result = {
    "examples": len(ids), "refused_or_missing": len(set(a) ^ set(b)), "clusters": len(clusters),
    "train_examples": {"old": sum(c_old.values()), "new": sum(c_new.values())},
    "all": {"ratio": est["all"], "ci": ci(lambda r: r["all"])},
    "bins": {n: {"tasks": sum(1 for k in point if in_bin(k, lo, hi)),
                 "examples": sum(v[3] for k, v in point.items() if in_bin(k, lo, hi)),
                 "ratio": est["bins"][n], "ci": ci(lambda r, n=n: r["bins"][n])}
             for n, lo, hi in BINS},
    "tasks": {k: {"n": v[3], "train_old": c_old.get(k, 0), "train_new": c_new.get(k, 0),
                  "old_nll_per_100_chars": 100 * v[0] / v[2], "new_nll_per_100_chars": 100 * v[1] / v[2],
                  "ratio": v[1] / v[0] if v[0] else None} for k, v in sorted(point.items())},
}
# rank correlation of data growth and NLL ratio, tasks in both trainings with >= 30 examples and
# old loss >= 1 per 100 characters (near-zero losses give unstable ratios)
R = [(growth(k), v["ratio"]) for k, v in result["tasks"].items()
     if v["n"] >= 30 and v["old_nll_per_100_chars"] >= 1 and 0 < growth(k) < math.inf]


def ranks(xs):
    o = sorted(range(len(xs)), key=xs.__getitem__); r = [0] * len(xs)
    for k, i in enumerate(o): r[i] = k
    return r


x, y = ranks([g for g, _ in R]), ranks([q for _, q in R]); n = len(R); m = (n - 1) / 2
result["spearman"] = {"tasks": n, "rho": sum((p - m) * (q - m) for p, q in zip(x, y)) /
                      math.sqrt(sum((p - m) ** 2 for p in x) * sum((q - m) ** 2 for q in y))}
# least-squares slope of log ratio on log growth (same tasks): NLL ∝ data^slope
lx = [math.log(g) for g, _ in R]; ly = [math.log(q) for _, q in R]
mx, my = sum(lx) / n, sum(ly) / n
sl = sum((p - mx) * (q - my) for p, q in zip(lx, ly)) / sum((p - mx) ** 2 for p in lx)
result["loglog"] = {"slope": sl, "intercept": my - sl * mx}
json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)

if svg:   # static scatter: one series, colour slot 1 of the default palette, direct labels for extremes
    W, H, L, Rm, T, B = 760, 440, 70, 30, 40, 56
    pw, ph = W - L - Rm, H - T - B
    pts = [(k, growth(k), v["ratio"], v["n"]) for k, v in result["tasks"].items()
           if v["n"] >= 30 and v["old_nll_per_100_chars"] >= 1 and 0 < growth(k) < math.inf]
    gx0, gx1, y0, y1 = math.log(0.8), math.log(6), 0.7, 1.2
    X = lambda g: L + (math.log(g) - gx0) / (gx1 - gx0) * pw
    Y = lambda q: T + (y1 - q) / (y1 - y0) * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="14" fill="#191919" font-weight="600">Tasks with more new training data improved more '
         f'({model_name}, v4 → v6.1, {n} tasks)</text>']
    for q in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
        s.append(f'<line x1="{L}" x2="{L+pw}" y1="{Y(q):.1f}" y2="{Y(q):.1f}" stroke="{"#999999" if q == 1.0 else "#e6e6e6"}" stroke-width="1"/>')
        s.append(f'<text x="{L-8}" y="{Y(q)+4:.1f}" text-anchor="end" fill="#666666">{q:.1f}</text>')
    for g in (1, 1.5, 2, 3, 4, 5):
        s.append(f'<line x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{T}" y2="{T+ph}" stroke="#e6e6e6"/>')
        s.append(f'<text x="{X(g):.1f}" y="{T+ph+18}" text-anchor="middle" fill="#666666">{g:g}×</text>')
    s.append(f'<text x="{L+pw/2}" y="{H-10}" text-anchor="middle" fill="#666666">training examples of the task, v6.1 / v4 (log scale)</text>')
    s.append(f'<text transform="translate(18,{T+ph/2}) rotate(-90)" text-anchor="middle" fill="#666666">answers NLL, v6.1 / v4 (lower is better)</text>')
    a0 = result["loglog"]["intercept"]
    s.append(f'<line x1="{X(0.8):.1f}" y1="{Y(math.exp(a0+sl*gx0)):.1f}" x2="{X(6):.1f}" y2="{Y(math.exp(a0+sl*gx1)):.1f}" '
             'stroke="#666666" stroke-width="2" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{X(5.2):.1f}" y="{Y(math.exp(a0+sl*math.log(5.2)))-8:.1f}" text-anchor="end" fill="#666666">fit: NLL ∝ data^{sl:.2f}</text>')
    for k, g, q, nn in pts:
        r = 4 + min(6, math.sqrt(nn) / 4)
        s.append(f'<circle cx="{X(g):.1f}" cy="{Y(min(max(q, y0), y1)):.1f}" r="{r:.1f}" fill="#257de0" fill-opacity="0.85" stroke="#ffffff" stroke-width="2"><title>{k}: {g:.2f}× data, ratio {q:.3f}, n={nn}</title></circle>')
    lab = sorted(pts, key=lambda p: p[2])[:4] + sorted(pts, key=lambda p: -p[2])[:2]
    for k, g, q, nn in lab:
        s.append(f'<text x="{X(g)+10:.1f}" y="{Y(min(max(q, y0), y1))+4:.1f}" fill="#191919">{k}</text>')
    s.append('</svg>')
    open(svg, "w").write("\n".join(s))
print(json.dumps({k: result[k] for k in ("examples", "all", "bins", "spearman", "loglog")}, ensure_ascii=False, indent=1))
