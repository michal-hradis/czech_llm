"""SVG training curves for the #120 report (no plotting library available): colour = learning rate,
dash = effective batch. usage: curves120.py scalars.json OUTDIR"""
import json, math, sys
S = json.load(open(sys.argv[1])); out = sys.argv[2]
COL = {"2e-5": "#257de0", "5e-5": "#f47230"}
RUN = {"A": ("2e-5", 64), "B": ("5e-5", 64), "C": ("2e-5", 128), "D": ("5e-5", 128)}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def series(k, name, smooth=0):
    sc = S[k]["scalars"]
    ep = dict(zip(sc["train/epoch"]["x"], sc["train/epoch"]["y"]))
    steps = sorted(ep)
    def epoch_at(x):           # eval/train scalars are indexed by optimizer step
        if x in ep: return ep[x]
        return x / max(steps) * ep[max(steps)]
    xs, ys = sc[name]["x"], sc[name]["y"]
    pts = [(epoch_at(x), y) for x, y in zip(xs, ys)]
    if smooth:
        sm, acc = [], None
        for x, y in pts:
            acc = y if acc is None else smooth * acc + (1 - smooth) * y
            sm.append((x, acc))
        pts = sm
    return pts


def chart(fname, title, ylabel, data, ymin, ymax, yticks, logy=False, note=""):
    W, H, L, R, T, B = 720, 420, 64, 150, 48, 52
    pw, ph = W - L - R, H - T - B
    fy = (lambda v: math.log(v)) if logy else (lambda v: v)
    X = lambda x: L + x * pw
    Y = lambda y: T + ph - (fy(y) - fy(ymin)) / (fy(ymax) - fy(ymin)) * ph
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="Helvetica, Arial, Lato, sans-serif" font-size="12"><rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="24" font-size="15" font-weight="bold" fill="{TXT}">{title}</text>']
    if note:
        o.append(f'<text x="{L}" y="40" fill="{TXT2}">{note}</text>')
    for t in yticks:
        o.append(f'<line x1="{L}" x2="{L+pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}"/>'
                 f'<text x="{L-6}" y="{Y(t)+4:.1f}" text-anchor="end" fill="{TXT2}">{t:g}</text>')
    for t in [0, .2, .4, .6, .8, 1.0]:
        o.append(f'<text x="{X(t):.1f}" y="{T+ph+18}" text-anchor="middle" fill="{TXT2}">{t:g}</text>')
    o.append(f'<line x1="{L}" x2="{L+pw}" y1="{T+ph}" y2="{T+ph}" stroke="{TXT2}"/>')
    o.append(f'<text x="{L+pw/2}" y="{H-12}" text-anchor="middle" fill="{TXT2}">epoch</text>')
    o.append(f'<text transform="translate(16,{T+ph/2}) rotate(-90)" text-anchor="middle" fill="{TXT2}">{ylabel}</text>')
    ends = []
    for k, pts in data.items():
        lr, b = RUN[k]
        pts = [(x, min(max(y, ymin), ymax)) for x, y in pts]
        d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        dash = ' stroke-dasharray="7 4"' if b == 128 else ""
        o.append(f'<polyline points="{d}" fill="none" stroke="{COL[lr]}" stroke-width="2"{dash} stroke-linejoin="round"/>')
        ends.append([Y(pts[-1][1]), f"{k}: lr {lr}, b{b}", COL[lr], dash])
    ends.sort()
    for i in range(1, len(ends)):              # keep end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for y, lab, c, dash in ends:
        o.append(f'<line x1="{L+pw+6}" x2="{L+pw+24}" y1="{y:.1f}" y2="{y:.1f}" stroke="{c}" stroke-width="2"{dash}/>'
                 f'<text x="{L+pw+28}" y="{y+4:.1f}" fill="{TXT}">{lab}</text>')
    o.append("</svg>")
    open(f"{out}/{fname}", "w").write("\n".join(o))


chart("val_loss.svg", "Validation loss (11,799 held-out examples)", "loss",
      {k: series(k, "eval/loss")[1:] for k in "ABCD"}, 0.135, 0.30, [0.14, 0.16, 0.18, 0.20, 0.25, 0.30], logy=True,
      note="colour: learning rate · dashed: effective batch 128 · log scale; the value before training (0.56) is not shown")
chart("train_loss.svg", "Training loss (exponential moving average, 0.98)", "loss",
      {k: series(k, "train/loss", smooth=0.98) for k in "ABCD"}, 0.12, 0.60, [0.12, 0.15, 0.20, 0.30, 0.40, 0.60], logy=True,
      note="colour: learning rate · dashed: effective batch 128 · log scale")
