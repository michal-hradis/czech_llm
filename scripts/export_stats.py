"""Per-task statistics of a training export as a Markdown table (counts only, no text).

    python scripts/export_stats.py EXPORT_DIR --tokens tokens.json --dataset DATASET_DIR \
        [--previous OLD_EXPORT_DIR] --out stats.md

`--tokens` is the output of scripts/token_stats.py for the same export. `--previous` splits the
examples into those already in an earlier export and new ones. `--dataset` (the source dataset with
{split}.jsonl.gz) gives the size of the source documents in words.

Copying (#137): **copied** is the share of response words that the prompt already contains: a
response word counts as copied when it lies in a word 4-gram (lower-cased) that also occurs in the
prompt (system, user and earlier turns); a response shorter than 4 words counts as copied when
the prompt contains it as a word sequence (a label listed in the instruction). **new response
tokens** applies a task's uncopied share to its response tokens (an estimate: words, not
tokenizer tokens). A last table reports the writing routes with human targets together
(`--writing-tasks`, default WRITING_TASKS): their examples, supervised response tokens and share
of all response tokens. The 5-10 % of #137 is a provisional planning range, not a quota.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

NGRAM = 4
# the writing / continuation / brief routes with human-written targets (#137, #140, #141)
WRITING_TASKS = ("gen.continue", "gen.text_from_brief", "gen.text_from_brief_teacher", "gen.text_from_instruction",
                 "rw.expand_notes")
_WORD = re.compile(r"\w+")


RESOURCES = ("wiktionary:",)    # dictionary entries cited as sources: not documents of the dataset; counted apart

def copied_words(prompt: str, response: str, n: int = NGRAM) -> tuple[int, int]:
    """(copied, all) response words: a word is copied when it lies in a word n-gram that the
    prompt has; a response of fewer than n words is copied when the prompt has it as a sequence."""
    r = _WORD.findall(response.lower())
    if not r:
        return 0, 0
    p = _WORD.findall(prompt.lower())
    if len(r) < n:
        k = len(r)
        return (k if any(p[i:i + k] == r for i in range(len(p) - k + 1)) else 0), k
    have = {tuple(p[i:i + n]) for i in range(len(p) - n + 1)}
    hit = [False] * len(r)
    for i in range(len(r) - n + 1):
        if tuple(r[i:i + n]) in have:
            hit[i:i + n] = [True] * n
    return sum(hit), len(r)


def copy_stats(export: Path) -> dict[str, list[int]]:
    """{task: [copied response words, response words]} over the export (last assistant turn
    against everything before it)."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    with open(export / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            c, n = copied_words("\n".join(m["content"] for m in msgs[:last]), msgs[last]["content"])
            t = out[ex["meta"]["task_id"]]
            t[0] += c
            t[1] += n
    return out


def rows(export: Path):
    with open(export / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["meta"]


def split_sources(sources) -> tuple[set[str], set[str]]:
    """(dataset documents, cited resources such as dictionary entries) of the sources of examples."""
    docs, res = set(), set()
    for s in sources:
        (res if s["doc_id"].startswith(RESOURCES) else docs).add(s["doc_id"])
    return docs, res


def source_lines(used: set[str], size: dict[str, int], source: dict[str, str], entries: dict[str, set[str]]) -> list[str]:
    """The source table (documents, words) and a note on the cited resources, apart from the documents."""
    by_source = Counter(source[i] for i in used)
    words = Counter()
    for i in used:
        words[source[i]] += size[i]
    out = ["", "| source | documents | words | avg document (words) |", "|---|---:|---:|---:|"]
    out += [f"| {k} | {c:,} | {words[k]:,} | {words[k] / c:,.0f} |" for k, c in by_source.most_common()]
    out.append(f"| **all** | {len(used):,} | {sum(words.values()):,} | {sum(words.values()) / max(1, len(used)):,.0f} |")
    ent = set().union(*entries.values())
    if ent:
        out += ["", f"Not dataset documents, cited as sources and left out of the counts above: {len(ent):,} dictionary entries ("
                + ", ".join(f"`{t}` {len(v):,}" for t, v in sorted(entries.items(), key=lambda x: -len(x[1])) if v) + ")."]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--previous", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--writing-tasks", nargs="*", default=list(WRITING_TASKS))
    a = ap.parse_args()
    copy = copy_stats(a.export)
    tokens = json.loads(a.tokens.read_text(encoding="utf-8"))["tasks"]
    old = {m["record_id"] for m in rows(a.previous)} if a.previous else set()
    n, new = Counter(), Counter()
    cores, formats, docs, entries = defaultdict(Counter), defaultdict(set), defaultdict(set), defaultdict(set)
    for m in rows(a.export):
        t = m["task_id"]
        n[t] += 1
        new[t] += m["record_id"] not in old
        cores[t][(m["core"]["origin"], m["core"]["id"])] += 1
        formats[t].add(m["rendering"])
        d, e = split_sources(m["sources"])
        docs[t] |= d
        entries[t] |= e
    if {t: v["examples"] for t, v in tokens.items()} != dict(n):
        raise SystemExit("the token statistics are of another export")
    used = set().union(*docs.values())
    size, source = {}, {}
    with gzip.open(a.dataset / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in used:
                size[d["id"]], source[d["id"]] = len(d["text"].split()), d["source"]
    if used - size.keys():
        raise SystemExit(f"{len(used - size.keys())} source documents are not in the dataset's train split")
    total = sum(v["tokens"] for v in tokens.values())
    total_resp = sum(v["response_tokens"] for v in tokens.values())

    def copied(ts):
        """Share of copied response words of the tasks, weighted by response tokens."""
        r = sum(tokens[t]["response_tokens"] for t in ts)
        return sum(tokens[t]["response_tokens"] * copy[t][0] / max(1, copy[t][1]) for t in ts) / max(1, r)

    def line(name, ts, bold=""):
        e, p, r = (sum(tokens[t][k] for t in ts) for k in ("examples", "prompt_tokens", "response_tokens"))
        ids = set().union(*(docs[t] for t in ts))
        return e, sum(new[t] for t in ts), len(ids), sum(size[i] for i in ids) / max(1, len(ids)), p / e, r / e, (p + r) / total

    out = ["| family | tasks | examples | new | source documents | avg document (words) | avg prompt | avg response | copied "
           "| share of tokens |", "|---|" + "---:|" * 9]
    fam = defaultdict(list)
    for t in sorted(n):
        fam[t.split(".")[0]].append(t)
    for f, ts in [*sorted(fam.items(), key=lambda x: -sum(n[t] for t in x[1])), ("**all**", list(n))]:
        e, w, d, z, p, r, s = line(f, ts)
        out.append(f"| {f} | {len(ts)} | {e:,} | {w:,} | {d:,} | {z:,.0f} | {p:,.0f} | {r:,.0f} | {copied(ts):.0%} | {s:.1%} |")
    out += ["", "| task | examples | new | source documents | avg document (words) | instructions | most used | output formats | avg prompt "
            "| avg response | copied | p95 total | share of tokens |", "|---|" + "---:|" * 12]
    for f in sorted(fam):
        for t in fam[f]:
            e, w, d, z, p, r, s = line(t, [t])
            top = cores[t].most_common(1)[0][1] / e
            out.append(f"| `{t}` | {e:,} | {w:,} | {d:,} | {z:,.0f} | {len(cores[t])} | {top:.0%} | {len(formats[t])} | {p:,.0f} "
                       f"| {r:,.0f} | {copied([t]):.0%} | {tokens[t]['total_length']['p95']:,.0f} | {s:.2%} |")
    out += source_lines(used, size, source, entries)
    out += response_table(tokens, copied, total_resp, total, a.writing_tasks)
    out += structure_table(a.export)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")


def response_table(tokens: dict, copied, total_resp: int, total: int, writing: list[str]) -> list[str]:
    """Supervised response tokens: all, the uncopied estimate, and the writing routes with human
    targets together (#137: 5-10 % of response tokens is a provisional planning range)."""
    all_t = list(tokens)
    new_all = sum(tokens[t]["response_tokens"] * (1 - copied([t])) for t in all_t)
    out = ["", "| supervised response tokens | examples | response tokens | share of response tokens | share of all tokens "
           "| copied | new response tokens |", "|---|" + "---:|" * 6]

    def row(name, ts):
        e = sum(tokens[t]["examples"] for t in ts)
        r = sum(tokens[t]["response_tokens"] for t in ts)
        nr = sum(tokens[t]["response_tokens"] * (1 - copied([t])) for t in ts)
        return (f"| {name} | {e:,} | {r:,} | {r / max(1, total_resp):.1%} | {r / max(1, total):.1%} | "
                f"{copied(ts):.0%} | {nr:,.0f} ({nr / max(1, new_all):.1%} of new) |")
    present = [t for t in writing if t in tokens]
    for t in present:
        out.append(row(f"`{t}`", [t]))
    out.append(row(f"**writing routes** ({len(present)} of {len(writing)} present)", present))
    out.append(row("**all tasks**", all_t))
    return out


def structure_table(export: Path) -> list[str]:
    """The prompt-structure mixture (#138, meta["structure"]): example kinds, instruction position,
    system messages and instruction language, as counts and shares (empty for an export without it)."""
    from czech_gen.present.structure import count_keys

    c, n = Counter(), 0
    for m in rows(export):
        if "structure" in m:
            n += 1
            c.update(count_keys(m))
    if not n:
        return []
    out = ["", "| prompt structure | examples | share |", "|---|---:|---:|"]
    for group in ("kind", "position", "system", "language"):
        out += [f"| {k} | {v:,} | {v / n:.1%} |" for k, v in sorted(c.items()) if k.split(":")[0] == group]
    pairs = [(k, v) for k, v in c.items() if k.startswith("pair:")]
    if pairs:
        out += ["", "| combined task pair | examples |", "|---|---:|"]
        out += [f"| {k[5:]} | {v:,} |" for k, v in sorted(pairs, key=lambda x: -x[1])]
    return out


if __name__ == "__main__":
    main()
