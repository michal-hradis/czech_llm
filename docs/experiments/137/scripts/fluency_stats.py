"""Automatic measures of the open-ended outputs (#137) and a summary of the manual annotations.

usage: python fluency_stats.py outputs.jsonl annotations.jsonl"""
import json, re, sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher

EN = set("the a an and of to in is are for with on as that this it be by from at or was".split())


def words(t):
    return re.findall(r"\w+", t.lower())


def ngrams(w, n):
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def measures(r):
    out, prompt = r["output"], r["prompt"]
    w = words(out)
    g3 = ngrams(w, 3)
    loop = len(g3) >= 20 and (Counter(g3).most_common(1)[0][1] >= 5 or len(set(g3)) / len(g3) < 0.5)
    if r.get("doc"):        # share of the output's 8-grams that are in the passage
        pg = set(ngrams(words(prompt), 8))
        og = ngrams(w, 8)
        echo = bool(og) and sum(g in pg for g in og) / len(og) >= 0.5
    else:                   # the request restated
        echo = SequenceMatcher(None, prompt.lower(), out.lower()).ratio() >= 0.7 or out.strip() in prompt
    foreign = bool(re.search(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]", out)) or \
        (len(w) >= 10 and sum(x in EN for x in w) / len(w) > 0.15)
    return {"stopped": r["stopped"], "tokens": r["new_tokens"], "loop": loop, "echo": echo, "foreign": foreign}


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    ann = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], r["mode"], "doc" if r.get("doc") else "free")].append(measures(r))
    print("| model | decoding | prompts | n | stopped | median tokens | copy / echo | loop | other language |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for (m, mode, kind), ms in sorted(agg.items()):
        n = len(ms)
        med = sorted(x["tokens"] for x in ms)[n // 2]
        cnt = lambda k: sum(x[k] for x in ms)
        print(f"| {m} | {mode} | {'passage' if kind == 'doc' else 'no source'} | {n} | {cnt('stopped')} | {med} | "
              f"{cnt('echo')} | {cnt('loop')} | {cnt('foreign')} |")
    print()
    for key in ("behaviour", "czech", "task"):
        print(f"| greedy, manual: {key} | " + " | ".join(sorted({a['model'] for a in ann})) + " |")
        print("|---|" + "---:|" * len({a['model'] for a in ann}))
        vals = sorted({a[key] for a in ann})
        for v in vals:
            print(f"| {v} | " + " | ".join(str(sum(1 for a in ann if a['model'] == m and a[key] == v))
                                           for m in sorted({a['model'] for a in ann})) + " |")
        print()


if __name__ == "__main__":
    main()
