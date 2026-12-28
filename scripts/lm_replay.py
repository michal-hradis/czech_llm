"""Plain Czech text for language-model replay in student training (#137).

Writes a training file of passages of clean human-written Czech, to be mixed into `data.train` next
to the task exports. The trainer reads a row with `text` instead of `messages` as plain text: no chat
template, the loss on every token (czech_train.data.encode_text). With `--format chat` the passages are
written instead as answers to a short generic request ("Napiš český text."), the format in which #137
measured perplexity, for a comparison of the two.

Why: after training on prod-export-v4 every student predicts held-out Czech worse as plain text than
its base model (#168, scripts/text_perplexity.py). A small share of plain text keeps the base model's
language modelling in training.

Selection, the same rules as the human-target writing tasks (czech_gen/det/writing.py, #137):

* dataset documents of the train split only, after the benchmark exclusions and the registered extra
  exclusions (czech_gen.pool.SourcePool, czech_gen.run.load_exclusions);
* clean edited text only (`clean_kind`: Wikipedia, BUT-LCC news/web, Wikisource transcriptions before
  1945), no raw OCR; source rules (default `wikipedia_body`: no appendix sections);
* runs of prose paragraphs (`prose_runs`); a passage is whole consecutive paragraphs of
  --passage-words words, at most --max-per-document passages per document;
* every passage inside the perplexity band of its source group in the corpus quality file (`quality_ok`,
  the same file, scorer and quantiles as prod4-writing; provenance mismatches stop the script);
* documents with a human target in an --avoid-run (e.g. prod4-writing, the briefs run) are skipped
  whole, so replay text never repeats a generation target.

The passages carry their source spans in `meta.sources`, so the trainer's split and czech-train
split / check-split treat them like any other example: a passage of a held-out unit is never trained on.
The budget (--words) is split over sources by --mixture; a manifest next to the output records the
settings, counts and words per source.

    uv run python scripts/lm_replay.py --out $CZECH_CORPUS_DATA/training/replay/lm-replay-v0.3.jsonl \\
        --avoid-run $CZECH_CORPUS_DATA/generation/prod4-writing --words 6000000

Then, in a training config:

    data:
      train:
        - $CZECH_CORPUS_DATA/generation/prod-export-v5/train.jsonl
        - {path: $CZECH_CORPUS_DATA/training/replay/lm-replay-v0.3.jsonl, weight: 1}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from czech_bench.text import words  # noqa: E402
from czech_gen.det.common import clean_kind  # noqa: E402
from czech_gen.det.writing import balanced, check_quality_spec, lines, prose_runs, quality_ok  # noqa: E402
from czech_gen.pool import SourcePool  # noqa: E402
from czech_gen.run import load_exclusions  # noqa: E402
from czech_gen.schema import source_ref  # noqa: E402
from czech_gen.target_spans import run_dir, run_targets  # noqa: E402

TASK_RAW = "lm.text"
TASK_CHAT = "lm.text_chat"
# Generic requests of --format chat: the request says nothing about the content, so the answer is
# free text, as in the #137 perplexity measurement.
CHAT_REQUESTS = ("Napiš český text.", "Napiš souvislý text v češtině.", "Napiš nějaký text česky.",
                 "Napiš odstavec českého textu.", "Napiš krátký text.")
QUALITY = {"file": "resources/quality/v0.3-train.qwen3-0.6b.jsonl.gz", "quantiles": [0.10, 0.98],
           "scorer": {"model": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
                      "window": 512, "max_windows": 8}}


def parse_mixture(s: str) -> dict[str, float]:
    out = {}
    for part in s.split(","):
        k, _, v = part.partition("=")
        if not k or not v or float(v) <= 0:
            raise argparse.ArgumentTypeError(f"--mixture: {part!r} is not source=positive weight")
        out[k.strip()] = float(v)
    return out


def passages(doc: dict, lo: int, hi: int, rng: random.Random) -> list[tuple[int, int]]:
    """Non-overlapping spans of whole consecutive prose paragraphs of lo-hi words: each passage grows
    paragraph by paragraph until it reaches a length drawn from [lo, hi], so the lengths vary. A
    paragraph longer than hi alone is not used."""
    text = doc["text"]
    out = []
    for run in prose_runs(text, lines(text)):
        start, n, end, goal = None, 0, None, rng.randint(lo, hi)
        for a, b in run:
            k = len(words(text[a:b]))
            if start is not None and n + k > hi:          # would be too long: close what we have
                if n >= lo:
                    out.append((start, end))
                start = None
            if k > hi:
                continue
            if start is None:
                start, n, goal = a, 0, rng.randint(lo, hi)
            n, end = n + k, b
            if n >= goal:
                out.append((start, end))
                start = None
        if start is not None and n >= lo:
            out.append((start, end))
    return out


def build(args, pool: SourcePool | None = None, quality: dict = QUALITY) -> dict:
    """The rows and manifest. `pool` and `quality` are for tests; by default the train split of the
    dataset with the configured exclusions, and the quality file of prod4-writing."""
    if pool is None:
        cfg = {"dataset_version": args.dataset_version, "exclusions": args.exclusions, "mode": "production"}
        pool = SourcePool.from_dataset(args.dataset_version, load_exclusions(cfg), ["train"])
    rule_stats = pool.apply_source_rules(args.source_rules)
    spec = {"id": TASK_RAW, "quality": quality}
    check_quality_spec(TASK_RAW, spec)
    ctx = SimpleNamespace(pool=pool)
    avoid = run_targets(tuple(str(run_dir(d)) for d in args.avoid_run)) if args.avoid_run else None

    rng = random.Random(args.seed)
    by_source: dict[str, list[dict]] = {}
    skipped = Counter()
    for d in pool.docs():
        if d["source"] not in args.mixture:
            continue
        if clean_kind(d) is None:
            skipped["not_clean_text"] += 1
            continue
        if avoid is not None and avoid.count(d["id"]):
            skipped["avoid_run_target"] += 1
            continue
        by_source.setdefault(d["source"], []).append(d)
    total_w = sum(args.mixture.values())
    budget = {s: args.words * w / total_w for s, w in args.mixture.items()}

    rows, got = [], Counter()
    for source in sorted(args.mixture):
        docs = by_source.get(source, [])
        rng.shuffle(docs)
        for d in docs:
            if got[source] >= budget[source]:
                break
            spans = passages(d, *args.passage_words, rng)
            rng.shuffle(spans)
            used = 0
            for a, b in spans:
                if used >= args.max_per_document or got[source] >= budget[source]:
                    break
                text = d["text"][a:b].strip()
                if not balanced(text):
                    skipped["unbalanced_quotes"] += 1
                    continue
                if not quality_ok(spec, d, [(a, b)], ctx):
                    skipped["outside_quality_band"] += 1
                    continue
                ref = source_ref(d, (a, b), "main", "text")
                rid = f"{TASK_RAW}:{d['id']}:{a}-{b}"
                if args.format == "chat":
                    req = CHAT_REQUESTS[rng.randrange(len(CHAT_REQUESTS))]
                    row = {"messages": [{"role": "user", "content": req}, {"role": "assistant", "content": text}],
                           "meta": {"task_id": TASK_CHAT, "record_id": rid, "sources": [ref]}}
                else:
                    row = {"text": text, "meta": {"task_id": TASK_RAW, "record_id": rid, "sources": [ref]}}
                rows.append(row)
                got[source] += len(words(text))
                used += 1
    rng.shuffle(rows)
    short = {s: round(budget[s] - got[s]) for s in budget if got[s] < budget[s] * 0.99}
    return {"rows": rows, "manifest": {
        "script": "scripts/lm_replay.py", "format": args.format, "seed": args.seed,
        "task_id": TASK_CHAT if args.format == "chat" else TASK_RAW,
        "pool": pool.provenance(), "source_rules": rule_stats, "quality": quality,
        "avoid_runs": list(args.avoid_run), "avoided_target_spans": len(avoid) if avoid is not None else 0,
        "passage_words": list(args.passage_words), "max_per_document": args.max_per_document,
        "mixture": args.mixture, "words_budget": args.words,
        "examples": len(rows), "words": dict(sorted(got.items())), "words_total": sum(got.values()),
        "eligible_documents": {s: len(v) for s, v in sorted(by_source.items())},
        "skipped": dict(sorted(skipped.items())),
        **({"budget_not_reached": short} if short else {}),
    }}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output JSONL (manifest next to it)")
    ap.add_argument("--dataset-version", default="v0.3")
    ap.add_argument("--exclusions", default="splits/v0.3/exclusions/bench-0.2.json")
    ap.add_argument("--source-rules", nargs="*", default=["wikipedia_body"])
    ap.add_argument("--avoid-run", action="append", default=[],
                    help="generation run whose human targets' documents are skipped (repeatable)")
    ap.add_argument("--words", type=int, default=6_000_000, help="total words of text to write")
    ap.add_argument("--mixture", type=parse_mixture, default=parse_mixture("wikipedia=2,butlcc=2,wikisource=1"),
                    help="source=weight,... (sources not named are not used)")
    ap.add_argument("--passage-words", type=int, nargs=2, default=[120, 600], metavar=("MIN", "MAX"))
    ap.add_argument("--max-per-document", type=int, default=2)
    ap.add_argument("--format", choices=("raw", "chat"), default="raw")
    ap.add_argument("--seed", type=int, default=1373)
    return ap


def main(argv=None) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    if not 0 < args.passage_words[0] <= args.passage_words[1]:
        ap.error("--passage-words: need 0 < MIN <= MAX")
    if args.out.exists():
        ap.error(f"{args.out} exists; choose a new name (replay files are versioned, never overwritten)")
    res = build(args)
    if not res["rows"]:
        print("no passages selected", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in res["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = args.out.with_suffix(".manifest.json")
    man.write_text(json.dumps(res["manifest"], indent=1, ensure_ascii=False) + "\n")
    m = res["manifest"]
    print(f"{m['examples']} passages, {m['words_total']} words {m['words']} -> {args.out}")
    if "budget_not_reached" in m:
        print(f"budget not reached (words missing per source): {m['budget_not_reached']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
