"""Language-model scores of dataset documents, for choosing human-written generation targets (#137).

Scores the text of every non-OCR document of a dataset split with a base language model
(Qwen3-0.6B-Base by default) and writes one record per document with the negative log-likelihood
of consecutive windows of the text. Samplers of the generative tasks (`czech_gen/det/writing.py`)
read the file and keep only spans whose windows fall inside a perplexity band: very high
perplexity marks noise, broken text or code; very low perplexity marks boilerplate, lists and
repetition.

Each window is up to --window tokens of the text, scored after the end-of-text token alone (no
context from the previous window). Windows are consecutive and cover at most --max-windows of
them per document.

    python scripts/corpus_quality.py --dataset $CZECH_CORPUS_DATA/dataset/v0.3 --split train \\
        --out $CZECH_CORPUS_DATA/resources/quality/v0.3-train.qwen3-0.6b.jsonl.gz

Runs with vLLM (prompt log-probabilities); --gpu-memory-utilization caps the GPU memory.
Output record:

    {"id", "source", "collection", "text_origin", "genre", "n_chars", "text_sha1",
     "windows": [[char_start, char_end, n_tokens, nll_sum], ...]}

Provenance: a manifest next to the output (`<name>.manifest.json`) names the dataset version and
build (sha256 of build.json), the split, the model and revision and the window settings. A resumed
run must match it. The samplers refuse a score file without a manifest, one computed for another
dataset build, and a document whose text no longer has the scored text_sha1.

--add-provenance writes the manifest and the text_sha1 of each record for a file scored before
these existed, after checking that every record's n_chars and window offsets fit the current
dataset text (no scoring, no GPU):

    python scripts/corpus_quality.py --dataset ... --split train --out FILE --add-provenance
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

EOT = 151643  # <|endoftext|> of the Qwen tokenizers


def documents(path: Path, skip_origins: set[str], done: set[str]):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["text_origin"] in skip_origins or d["id"] in done or d["source"] == "wmt":
                continue
            yield d


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def manifest_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".jsonl.gz") + ".manifest.json")


def manifest_of(args) -> dict:
    build = args.dataset / "build.json"
    return {"dataset_version": json.loads(build.read_text(encoding="utf-8"))["version"],
            "dataset_build_sha256": hashlib.sha256(build.read_bytes()).hexdigest(),
            "split": args.split, "model": args.model, "revision": args.revision,
            "window": args.window, "max_windows": args.max_windows, "min_window_tokens": 16,
            "context": "end-of-text token only", "skipped_sources": ["wmt"],
            "skipped_origins": [] if args.include_ocr else ["ocr"]}


def add_provenance(args) -> int:
    """Manifest and text_sha1 for a file scored without them; every record checked against the
    current dataset text first (n_chars equal, windows inside the text)."""
    texts = {}
    with gzip.open(args.dataset / f"{args.split}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            texts[d["id"]] = d["text"]
    tmp = args.out.with_name(args.out.name + ".tmp")
    n = 0
    with gzip.open(args.out, "rt", encoding="utf-8") as fi, gzip.open(tmp, "wt", encoding="utf-8") as fo:
        for line in fi:
            r = json.loads(line)
            t = texts.get(r["id"])
            if t is None or len(t) != r["n_chars"] or any(b > len(t) for a, b, *_ in r["windows"]):
                print(f"{r['id']}: text differs from the scored one; nothing written", file=sys.stderr)
                tmp.unlink()
                return 1
            r["text_sha1"] = text_sha1(t)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, args.out)
    m = manifest_of(args)
    m["text_sha1_added_after_scoring"] = True
    m["documents"] = n
    manifest_path(args.out).write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    print(f"{n} records, manifest {manifest_path(args.out)}", file=sys.stderr)
    return 0


def windows(tok, text: str, size: int, max_windows: int):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    out = []
    for k in range(0, min(len(ids), size * max_windows), size):
        piece = ids[k:k + size]
        if len(piece) < 16:
            break
        out.append((offs[k][0], offs[k + len(piece) - 1][1], piece))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--revision", default="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max-windows", type=int, default=8)
    ap.add_argument("--batch-docs", type=int, default=512)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--include-ocr", action="store_true", help="also score uncorrected OCR documents")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--add-provenance", action="store_true", help="only write the manifest and text_sha1 "
                    "for a file scored without them (see above)")
    args = ap.parse_args()
    if args.add_provenance:
        return add_provenance(args)
    manifest = manifest_of(args)
    mp = manifest_path(args.out)
    if args.out.exists():
        old = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
        keep = {k: v for k, v in (old or {}).items() if k in manifest}
        if keep != manifest:
            print(f"{args.out}: exists with another or no manifest; not resuming", file=sys.stderr)
            return 1
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    llm = LLM(model=args.model, revision=args.revision, dtype="bfloat16", max_model_len=args.window + 2,
              gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=False, seed=0)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)

    done: set[str] = set()
    if args.out.exists():          # resume: keep what is scored
        with gzip.open(args.out, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    break
    skip = set() if args.include_ocr else {"ocr"}
    src = documents(args.dataset / f"{args.split}.jsonl.gz", skip, done)
    n_docs = n_tok = 0
    t0 = time.time()
    with gzip.open(args.out, "at", encoding="utf-8") as fo:
        while True:
            batch = []
            for d in src:
                batch.append(d)
                if len(batch) >= args.batch_docs:
                    break
            if not batch:
                break
            prompts, owners = [], []
            recs = []
            for d in batch:
                rec = {"id": d["id"], "source": d["source"], "collection": d.get("collection"),
                       "text_origin": d["text_origin"], "genre": d["genre"], "n_chars": len(d["text"]),
                       "text_sha1": text_sha1(d["text"]), "windows": []}
                for a, b, piece in windows(tok, d["text"], args.window, args.max_windows):
                    prompts.append({"prompt_token_ids": [EOT] + piece})
                    owners.append((len(recs), a, b, len(piece)))
                recs.append(rec)
            outs = llm.generate(prompts, sp, use_tqdm=False) if prompts else []
            for (ri, a, b, n), o in zip(owners, outs):
                ids = o.prompt_token_ids
                nll = 0.0
                for t, lp in zip(ids[1:], o.prompt_logprobs[1:]):
                    nll -= lp[t].logprob
                recs[ri]["windows"].append([a, b, n, round(nll, 3)])
                n_tok += n
            for rec in recs:
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            n_docs += len(recs)
            dt = time.time() - t0
            print(f"{n_docs} docs, {n_tok / 1e6:.1f}M tokens, {n_tok / dt:,.0f} tok/s", file=sys.stderr, flush=True)
            if args.limit and n_docs >= args.limit:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
