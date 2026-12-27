"""#137 section 1: raw-text perplexity of held-out Czech for base / student models.

Scores the v0.3 validation split (never in any training export: those use train only), the
first `max_tokens` tokens of each document, no chat template, the end token as the start
token. Writes one line per document and model: summed NLL (nats), scored tokens and chars.

usage: python ppl137.py VALIDATION_JSONL_GZ OUT_JSONL name=path[@revision] ...
"""
import gzip, json, math, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_TOKENS = 1024
MIN_TOKENS = 64
START_ID = 151643  # <|endoftext|>, the Qwen3 end token


def main():
    args = sys.argv[1:]
    chat = args[0] == "--chat"      # text as the assistant answer to a neutral request
    if chat:
        args = args[1:]
    val, out, *models = args
    docs = []
    with gzip.open(val, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source"] == "wmt":       # benchmark-only source
                continue
            docs.append({k: d.get(k) for k in ("id", "source", "text_origin", "period", "genre", "text")})
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
    enc = []
    for d in docs:
        ids = tok(d["text"], add_special_tokens=False)["input_ids"][:MAX_TOKENS]
        if len(ids) < MIN_TOKENS:
            continue
        enc.append((d, ids, len(tok.decode(ids))))
    print(f"{len(enc)} of {len(docs)} documents scored", flush=True)
    prefix = [START_ID]
    if chat:
        prefix = tok.apply_chat_template([{"role": "user", "content": "Napiš český text."}], tokenize=True,
                                         add_generation_prompt=True, enable_thinking=False)
        prefix = list(prefix["input_ids"] if hasattr(prefix, "keys") else prefix)
        print("prefix:", repr(tok.decode(prefix)), flush=True)
    with open(out, "w", encoding="utf-8") as fo:
        for spec in models:
            name, path = spec.split("=", 1)
            path, _, rev = path.partition("@")
            m = AutoModelForCausalLM.from_pretrained(path, revision=rev or None, torch_dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").cuda().eval()
            t0 = time.time()
            with torch.no_grad():
                for d, ids, nch in enc:
                    x = torch.tensor([prefix + ids], device="cuda")
                    k = len(prefix)
                    logits = m(x).logits[0, k - 1:-1].float()
                    nll = torch.nn.functional.cross_entropy(logits, x[0, k:], reduction="sum").item()
                    fo.write(json.dumps({"model": name, "id": d["id"], "source": d["source"],
                                         "text_origin": d["text_origin"], "period": d["period"],
                                         "genre": d["genre"], "nll": nll, "tokens": len(ids),
                                         "chars": nch}) + "\n")
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
