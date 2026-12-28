"""Trial of the 18 classification prompts of the library annotation app (#172): is the teacher
consistent enough on each dimension to label training data?

Every passage gets every prompt twice, with the classes listed in the app's order and in reversed
order. Reported per dimension: exact agreement of the label sets, agreement of the primary label,
Cohen's kappa of the primary label and the label counts. Agreement shows consistency, not
correctness; read the sample as well (--show).

    python scripts/characterize_trial.py sample --dataset DIR/train.jsonl.gz --out DIR
    python scripts/characterize_trial.py run --out DIR --url http://127.0.0.1:8036/v1 [--url ...]
    python scripts/characterize_trial.py report --out DIR
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import json
import random
import re
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "tasks/classification/library_app"
MODEL = "RedHatAI/gemma-4-31B-it-FP8-block"
CLASS = re.compile(r"^\s*-\s*`([^`]+)`")
# (source, text origins, passages); periodicals and books of the library corpus lead
QUOTA = [("semant", ("ocr",), 26), ("butlcc", ("ocr",), 4), ("wikisource", ("transcription",), 10),
         ("psp", ("ocr", "born_digital"), 4), ("butlcc", ("born_digital",), 10), ("wikipedia", ("born_digital",), 6)]


def load_prompts() -> dict:
    """{dimension: {text, classes, multi}} of the app's prompt files."""
    out = {}
    for f in sorted(PROMPTS.glob("*.md")):
        t, inside, classes = f.read_text(encoding="utf-8"), False, []
        if "{text}" not in t:
            continue                         # README
        for line in t.splitlines():
            if re.match(r"^#\s+(Possible\s+)?Classes\s*$", line, re.I):
                inside = True
            elif line.startswith("# "):
                inside = False
            elif inside and CLASS.match(line):
                classes.append(CLASS.match(line)[1])
        out[f.stem] = {"text": t, "classes": classes, "multi": '"classes"' in t}
    return out


def reverse_classes(text: str) -> str:
    """The prompt with its class lines in reversed order (other lines stay in place)."""
    lines, inside, at = text.split("\n"), False, []
    for i, line in enumerate(lines):
        if re.match(r"^#\s+(Possible\s+)?Classes\s*$", line, re.I):
            inside = True
        elif line.startswith("# "):
            inside = False
        elif inside and CLASS.match(line):
            at.append(i)
    rev = [lines[i] for i in reversed(at)]
    for i, line in zip(at, rev):
        lines[i] = line
    return "\n".join(lines)


def sample(a):
    rng = random.Random(172)
    pools = collections.defaultdict(list)
    with gzip.open(a.dataset, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 40 == 7:                  # a thin systematic sample is enough for 60 passages
                d = json.loads(line)
                if len(d["text"].split()) >= 150:
                    pools[d["source"], d["text_origin"]].append(d)
    rows = []
    for src, origins, n in QUOTA:
        docs = [d for o in origins for d in pools[src, o]]
        rng.shuffle(docs)
        for d in docs[:n]:
            w = [m.span() for m in re.finditer(r"\S+", d["text"])]
            size = rng.choice([50, 100, 150, 250])
            i = rng.randrange(0, max(1, len(w) - size))
            j = min(len(w), i + size) - 1
            if a.sentences:                  # start after and stop at a sentence end, where there is one near
                ends = [n for n in range(max(0, i - 40), min(len(w), j + 40)) if d["text"][w[n][1] - 1] in ".!?"]
                i = next((n + 1 for n in ends if n + 1 >= i and n + 30 < j), i)
                j = max((n for n in ends if n >= i + 20), default=j)
            k = max(0, i - 120)
            rows.append({"id": f"{d['id']}:{w[i][0]}-{w[j][1]}", "source": src, "origin": d["text_origin"],
                         "genre": d.get("genre"), "year": d.get("year"),
                         "prefix": d["text"][w[k][0]:w[i][0]].strip(), "text": d["text"][w[i][0]:w[j][1]]})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "passages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(len(rows), collections.Counter((r["source"], r["origin"]) for r in rows))


def parse(output: str, p: dict) -> tuple[list | None, str]:
    m = re.search(r"\{.*\}", output, re.S)
    try:
        d = json.loads(m[0])
    except (TypeError, ValueError):
        return None, "no JSON"
    x = d.get("classes", d.get("class"))
    x = [x] if isinstance(x, str) else x
    if not isinstance(x, list) or any(c not in p["classes"] for c in x):
        return None, f"not in the class list: {x}"
    if len(x) > (2 if p["multi"] else 1):
        return None, "too many classes"
    return x, d.get("reason", "")


async def run(a):
    import httpx
    prompts = {k: v for k, v in load_prompts().items() if not a.dimension or k in a.dimension}
    rows = [json.loads(x) for x in (a.out / "passages.jsonl").open()]
    jobs = [(r, dim, order) for r in rows for dim in prompts for order in ("app", "reversed")]
    sem = asyncio.Semaphore(200 * len(a.url))
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=None)) as c:
        async def one(i, r, dim, order):
            p = prompts[dim]
            t = p["text"] if order == "app" else reverse_classes(p["text"])
            t = t.replace("{prefix_text}", r["prefix"] or "(none)").replace("{text}", r["text"])
            async with sem:
                q = await c.post(a.url[i % len(a.url)] + "/chat/completions", json={
                    "model": MODEL, "messages": [{"role": "user", "content": t}], "temperature": 0, "seed": 0,
                    "max_tokens": 500, "chat_template_kwargs": {"enable_thinking": False}})
                q.raise_for_status()
            labels, note = parse(q.json()["choices"][0]["message"]["content"] or "", p)
            return {"id": r["id"], "dimension": dim, "order": order, "labels": labels, "note": note}
        got = await asyncio.gather(*(one(i, *j) for i, j in enumerate(jobs)))
    (a.out / "labels.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in got))
    print(len(got), "requests,", sum(g["labels"] is None for g in got), "unusable")


def report(a):
    by = collections.defaultdict(dict)
    for x in map(json.loads, (a.out / "labels.jsonl").open()):
        by[x["dimension"], x["id"]][x["order"]] = x
    print("| dimension | n | unusable | same set | same primary | kappa | labels used / offered | most frequent |")
    print("|---|---|---|---|---|---|---|---|")
    for dim, p in load_prompts().items():
        pairs = [v for (d, _), v in by.items() if d == dim]
        ok = [(v["app"]["labels"], v["reversed"]["labels"]) for v in pairs
              if v["app"]["labels"] is not None and v["reversed"]["labels"] is not None]
        if not pairs:
            continue
        n = len(ok) or 1
        first = [((x or ["-"])[0], (y or ["-"])[0]) for x, y in ok]
        po = sum(x == y for x, y in first) / n
        ca, cb = (collections.Counter(z[k] for z in first) for k in (0, 1))
        pe = sum(ca[k] * cb[k] for k in ca) / n / n
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        same = sum(set(x) == set(y) for x, y in ok) / n
        print(f"| {dim} | {len(pairs)} | {len(pairs) - len(ok)} | {same:.2f} | {po:.2f} | {kappa:.2f} | "
              f"{len(ca)} / {len(p['classes'])} | " + ", ".join(f"{k} {v}" for k, v in ca.most_common(3)) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("sample", "run", "report"))
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", action="append", default=[])
    ap.add_argument("--sentences", action="store_true", help="sample passages of whole sentences")
    ap.add_argument("--dimension", action="append", help="run only these dimensions")
    a = ap.parse_args()
    asyncio.run(run(a)) if a.step == "run" else {"sample": sample, "report": report}[a.step](a)
