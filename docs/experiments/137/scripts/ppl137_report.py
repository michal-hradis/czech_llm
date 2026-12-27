"""Groups of ppl137.py output: perplexity, bits per char, and the paired difference in mean NLL
per token against the base model, with a bootstrap over documents (2,000 replicates)."""
import json, math, sys
from collections import defaultdict
import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
models = list(dict.fromkeys(r["model"] for r in rows))
by = defaultdict(dict)
meta = {}
for r in rows:
    by[r["id"]][r["model"]] = r
    meta[r["id"]] = r
ids = [i for i in by if len(by[i]) == len(models)]


def clean(m):
    return m["text_origin"] in ("born_digital", "transcription")


groups = {
    "clean (born-digital + transcription)": lambda m: clean(m),
    "OCR": lambda m: m["text_origin"] == "ocr",
}
for key in sorted({(meta[i]["source"], meta[i]["text_origin"]) for i in ids}):
    groups[f"{key[0]} / {key[1]}"] = (lambda k: lambda m: (m["source"], m["text_origin"]) == k)(key)
for p in sorted({meta[i]["period"] for i in ids if clean(meta[i])}, key=str):
    groups[f"clean, period {p}"] = (lambda p: lambda m: clean(m) and m["period"] == p)(p)

rng = np.random.default_rng(0)
cols = " | ".join(f"{m} ppl | {m} bpc" for m in models)
diffs = " | ".join(f"{m} − base NLL/token [95 %]" for m in models if m != "base")
print(f"| group | docs | tokens | {cols} | {diffs} |")
print("|---" * (3 + 2 * len(models) + len(models) - 1) + "|")
for g, f in groups.items():
    sel = [i for i in ids if f(meta[i])]
    if not sel:
        continue
    tok = np.array([by[i]["base"]["tokens"] for i in sel], float)
    ch = np.array([by[i]["base"]["chars"] for i in sel], float)
    nll = {m: np.array([by[i][m]["nll"] for i in sel]) for m in models}
    cells = []
    for m in models:
        cells += [f"{math.exp(nll[m].sum() / tok.sum()):.2f}", f"{nll[m].sum() / ch.sum() / math.log(2):.3f}"]
    boots = rng.integers(0, len(sel), size=(2000, len(sel)))
    for m in models:
        if m == "base":
            continue
        d = nll[m] - nll["base"]
        point = d.sum() / tok.sum()
        bs = d[boots].sum(1) / tok[boots].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        cells.append(f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"| {g} | {len(sel)} | {int(tok.sum()):,} | " + " | ".join(cells) + " |")
