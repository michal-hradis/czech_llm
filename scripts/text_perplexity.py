"""Perplexity that is comparable between models with different tokenizers (#135).

Every model scores exactly the same texts with its own tokenizer and chat template. The summed negative
log-likelihood of a text does not depend on how many tokens it is cut into, so it is divided by the words
(whitespace-separated) or characters of the text, never by the model's own tokens:

    word perplexity = exp(NLL / words)        bits per character = NLL / characters / ln 2

Three text sets (``--sets``):
    raw      held-out corpus documents as plain text after the model's start token
    chat     the same documents as the assistant's answer to "Napiš český text."
    answers  the reference answers of a training export's validation file, given their prompts, with the end token

    python scripts/text_perplexity.py score --out DIR --docs validation.jsonl.gz --answers validation.jsonl \\
        RUN/final [RUN/final:base ...]
    python scripts/text_perplexity.py report DIR [--reference NAME] [--groups]

A model is an exported run (``final/``); ``:base`` scores its untrained base model with the run's tokenizer, chat
template and end token. Output: one line per text with counts and NLL, never the text itself.

Limits: NLL is of the tokenizer's own segmentation, an upper bound on the text's true NLL under the model.
Base models were not trained on our chat format: read their ``raw`` and ``chat`` results together."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SETS = ("raw", "chat", "answers")
CHAT_PROMPT = "Napiš český text."
MAX_CHARS, MIN_CHARS = 3000, 200


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def cut(text: str, limit: int = MAX_CHARS) -> str:
    """The first ``limit`` characters, back to the last whole word: the cut must not depend on a tokenizer."""
    text = text.strip()
    if len(text) <= limit:
        return text
    head = text[:limit + 1]
    return head[: max((i for i, c in enumerate(head) if c.isspace()), default=limit)].rstrip()


def read_docs(path) -> list[dict]:
    out = []
    with _open(path) as f:
        for line in f:
            d = json.loads(line)
            text = cut(d["text"])
            if d["source"] == "wmt" or len(text) < MIN_CHARS:  # wmt: benchmark-only source
                continue
            kind = "OCR" if d.get("text_origin") == "ocr" else "clean"
            out.append({"id": d["id"], "cluster": d["id"], "group": f"{kind}: {d['source']}", "text": text})
    return out


def read_answers(path) -> list[dict]:
    from czech_train.data import row_tasks, source_keys

    out = []
    with _open(path) as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            keys = source_keys(r)
            out.append({"id": f"{n}", "cluster": keys[0] if keys else f"row:{n}", "group": "+".join(row_tasks(r)),
                        "text": r["messages"][-1]["content"], "messages": r["messages"]})
    return out


class Encoder:
    """Texts of one model as (token ids, position of the first scored token)."""

    def __init__(self, tok, template_kwargs: dict, end_token: str):
        from czech_train.data import control_strings, detect_end_token

        self.tok, self.kwargs = tok, template_kwargs
        self.end_id = tok.convert_tokens_to_ids(end_token)
        self.template_end = detect_end_token(tok, template_kwargs)
        self.control = control_strings(tok)
        self.start_id = tok.bos_token_id if tok.bos_token_id is not None else self.end_id

    def __call__(self, item: dict, kind: str) -> tuple[list[int], int]:
        from czech_train.data import encode

        if kind == "raw":
            return [self.start_id] + self.tok(item["text"], add_special_tokens=False)["input_ids"], 1
        messages = item["messages"] if kind == "answers" else [
            {"role": "user", "content": CHAT_PROMPT}, {"role": "assistant", "content": item["text"]}]
        ids, start = encode(messages, self.tok, self.kwargs, self.end_id, self.template_end, self.control)
        return (ids if kind == "answers" else ids[:-1]), start  # a cut document does not end here


def nll(model, encoded: list[tuple[list[int], int]], max_tokens: int) -> list[float]:
    """Summed NLL in nats of each sequence from its start position on, in right-padded batches of similar length."""
    import torch

    device = next(model.parameters()).device
    out = [0.0] * len(encoded)
    order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i][0]))
    i = 0
    while i < len(order):
        width = len(encoded[order[i]][0])
        idx = order[i:i + max(1, max_tokens // width)]
        i += len(idx)
        ids = torch.zeros((len(idx), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, k in enumerate(idx):
            seq = encoded[k][0]
            ids[r, :len(seq)] = torch.tensor(seq)
            mask[r, :len(seq)] = 1
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            for r, k in enumerate(idx):
                seq, start = encoded[k]
                out[k] = float(torch.nn.functional.cross_entropy(
                    logits[r, start - 1:len(seq) - 1].float(), ids[r, start:len(seq)], reduction="sum"))
        del logits
    return out


def score(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from czech_train.data import EncodeError

    items = {}
    if args.docs:
        items["raw"] = items["chat"] = read_docs(args.docs)
    if args.answers:
        items["answers"] = read_answers(args.answers)
    if args.limit:
        items = {k: v[:args.limit] for k, v in items.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    for spec in args.models:
        base = spec.endswith(":base")
        final = Path(spec.removesuffix(":base"))
        info = json.loads((final / "czech_train.json").read_text())
        name = info["base_model"]["name"].split("/")[-1] + " (untrained)" if base else info["run"]
        path = args.out / (name.replace(" ", "_") + ".jsonl")
        if path.exists():
            print(f"{name}: {path} exists, skipped", flush=True)
            continue
        source = (info["base_model"]["name"], {"revision": info["base_model"]["revision"]}) if base else (final, {})
        encoder = Encoder(AutoTokenizer.from_pretrained(final), info["chat_template_kwargs"], info["end_token"])
        model = AutoModelForCausalLM.from_pretrained(source[0], **source[1], dtype=torch.bfloat16,
                                                     attn_implementation=args.attn).to(args.device).eval()
        rows, t0 = [], time.time()
        for kind in args.sets:
            if kind not in items:
                continue
            kept, encoded, refused, altered = [], [], 0, 0
            for item in items[kind]:
                try:
                    ids, start = encoder(item, kind)
                except EncodeError:
                    refused += 1
                    continue
                if len(ids) > args.max_length:
                    refused += 1
                    continue
                scored = ids[start:-1] if kind == "answers" else ids[start:]
                altered += encoder.tok.decode(scored).strip() != item["text"].strip()
                kept.append(item)
                encoded.append((ids, start))
            values = nll(model, encoded, args.max_tokens)
            for item, (ids, start), v in zip(kept, encoded, values):
                rows.append({"model": name, "set": kind, "id": item["id"], "cluster": item["cluster"],
                             "group": item["group"], "sha": hashlib.sha1(item["text"].encode()).hexdigest()[:12],
                             "words": len(item["text"].split()), "chars": len(item["text"]),
                             "tokens": len(ids) - start, "nll": v})
            n = sum(len(e[0]) - e[1] for e in encoded)
            print(f"{name} {kind}: {len(kept)} texts, {refused} refused, {altered} not restored exactly by the "
                  f"tokenizer, NLL/token {sum(values) / max(1, n):.4f}, {time.time() - t0:.0f} s", flush=True)
        part = path.with_suffix(".part")
        part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        part.rename(path)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


def summarise(rows: list[dict], reference: str | None = None, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Word perplexity and bits per character per set, group and model over the texts that every model scored, with
    95 % intervals and the paired difference to ``reference`` from a bootstrap over sources."""
    import numpy as np

    sets: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        sets[r["set"]][r["id"]][r["model"]] = r
    out = []
    for kind, texts in sets.items():
        models = sorted({m for t in texts.values() for m in t})
        common = [t for t in texts.values() if len(t) == len(models)]
        for t in common:
            if len({(r["sha"], r["words"], r["chars"]) for r in t.values()}) != 1:
                raise SystemExit(f"{kind}: the models scored different texts")
        first = [next(iter(t.values())) for t in common]
        groups = {"all": list(range(len(common)))}
        for i, r in enumerate(first):
            groups.setdefault(r["group"], []).append(i)
            if ": " in r["group"]:
                groups.setdefault(r["group"].split(": ")[0], []).append(i)
        for group, idx in groups.items():
            clusters = {c: k for k, c in enumerate(dict.fromkeys(first[i]["cluster"] for i in idx))}
            at = np.array([clusters[first[i]["cluster"]] for i in idx])
            total = lambda v: np.bincount(at, weights=np.array(v, float), minlength=len(clusters))  # noqa: E731
            words, chars = (total([first[i][k] for i in idx]) for k in ("words", "chars"))
            if not words.sum():
                continue
            loss = {m: total([common[i][m]["nll"] for i in idx]) for m in models}
            draw = np.random.default_rng(seed).multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                                                           size=n_boot).astype(np.float32)
            bw, bc = draw @ words, draw @ chars
            ci = lambda x: [float(q) for q in np.nanpercentile(x, [2.5, 97.5])]  # noqa: E731
            boot = {m: draw @ loss[m] for m in models}
            ln2 = math.log(2)
            with np.errstate(divide="ignore", invalid="ignore"):
                for m in models:
                    o = {"set": kind, "group": group, "model": m, "texts": len(idx), "sources": len(clusters),
                         "dropped": len(texts) - len(common) if group == "all" else None,
                         "words": int(words.sum()), "word_ppl": math.exp(loss[m].sum() / words.sum()),
                         "word_ppl_ci": ci(np.exp(boot[m] / bw)), "bpc": loss[m].sum() / chars.sum() / ln2,
                         "bpc_ci": ci(boot[m] / bc / ln2),
                         "token_ppl": math.exp(loss[m].sum() / sum(common[i][m]["tokens"] for i in idx))}
                    if reference in models and m != reference:
                        o["bpc_diff"] = (loss[m].sum() - loss[reference].sum()) / chars.sum() / ln2
                        o["bpc_diff_ci"] = ci((boot[m] - boot[reference]) / bc / ln2)
                    out.append(o)
    return out


def markdown(summary: list[dict], groups: bool = False) -> str:
    lines = []
    for kind in dict.fromkeys(o["set"] for o in summary):
        part = [o for o in summary if o["set"] == kind and (o["group"] in ("all", "clean", "OCR") or groups)]
        for group in dict.fromkeys(o["group"] for o in part):
            sel = sorted((o for o in part if o["group"] == group), key=lambda o: o["bpc"])
            lines += [f"\n### {kind}: {group} ({sel[0]['texts']} texts, {sel[0]['words']:,} words)\n",
                      "| model | word perplexity [95 %] | bits/char [95 %] | difference in bits/char [95 %] |",
                      "|---|---:|---:|---:|"]
            for o in sel:
                d = "–" if "bpc_diff" not in o else "{:+.4f} [{:+.4f}, {:+.4f}]".format(o["bpc_diff"], *o["bpc_diff_ci"])
                lines.append("| {} | {:.3f} [{:.3f}, {:.3f}] | {:.4f} [{:.4f}, {:.4f}] | {} |".format(
                    o["model"], o["word_ppl"], *o["word_ppl_ci"], o["bpc"], *o["bpc_ci"], d))
    return "\n".join(lines) + "\n"


def report(args) -> None:
    rows = [json.loads(line) for p in sorted(args.dir.glob("*.jsonl")) for line in open(p, encoding="utf-8")]
    if not rows:
        raise SystemExit(f"no results in {args.dir}")
    if args.reference and args.reference not in {r["model"] for r in rows}:
        raise SystemExit(f"unknown reference {args.reference}")
    summary = summarise(rows, args.reference)
    (args.dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.dir / "report.md").write_text(markdown(summary, groups=True), encoding="utf-8")
    print(markdown(summary, groups=args.groups))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser("score", help="score texts with models")
    s.add_argument("models", nargs="+", help="exported run (final/), or final/:base for its untrained base model")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--docs", help="corpus split (.jsonl.gz) for the sets raw and chat")
    s.add_argument("--answers", help="validation file of a training export")
    s.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    s.add_argument("--max-length", type=int, default=4096, help="longer sequences are refused, as in training")
    s.add_argument("--max-tokens", type=int, default=16384, help="padded tokens per batch")
    s.add_argument("--limit", type=int, help="only the first N texts per set (a test)")
    s.add_argument("--device", default="cuda")
    s.add_argument("--attn", default="sdpa")
    s.set_defaults(func=score)
    r = sub.add_parser("report", help="compare the scored models")
    r.add_argument("dir", type=Path)
    r.add_argument("--reference", help="model for paired differences")
    r.add_argument("--groups", action="store_true", help="also print sources and tasks (always in report.md)")
    r.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
