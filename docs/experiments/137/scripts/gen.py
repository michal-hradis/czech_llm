"""Open-ended generation (#137, fluency): chat prompts, greedy and one sample, batched HF generate.
usage: python gen.py PROMPTS VALIDATION_JSONL_GZ OUT name=path ..."""
import gzip, json, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW = 768
DOC_WORDS = 250


def passage(text):
    """First paragraphs up to about DOC_WORDS words, cut at a sentence end."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", " ".join(text.split())):
        out.append(sent)
        if len(" ".join(out).split()) >= DOC_WORDS:
            break
    return " ".join(out)


def main():
    prompts_path, val, out, *models = sys.argv[1:]
    prompts = [json.loads(l) for l in open(prompts_path, encoding="utf-8")]
    need = {p["doc"] for p in prompts if p.get("doc")}
    docs = {}
    with gzip.open(val, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["id"] in need:
                docs[d["id"]] = passage(d["text"])
    for p in prompts:
        p["text"] = p["prompt"].replace("{doc}", docs[p["doc"]]) if p.get("doc") else p["prompt"]
    with open(out, "w", encoding="utf-8") as fo:
        for spec in models:
            name, path = spec.split("=", 1)
            tok = AutoTokenizer.from_pretrained(path, padding_side="left")
            m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
            eos = [tok.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")]
            texts = [tok.apply_chat_template([{"role": "user", "content": p["text"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for p in prompts]
            batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            for mode, kw in (("greedy", dict(do_sample=False)),
                             ("sample", dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20))):
                torch.manual_seed(0)
                t0 = time.time()
                with torch.no_grad():
                    gen = m.generate(**batch, max_new_tokens=MAX_NEW, eos_token_id=eos, pad_token_id=tok.pad_token_id, **kw)
                for p, g in zip(prompts, gen[:, batch["input_ids"].shape[1]:]):
                    ids = g.tolist()
                    stopped = any(t in eos for t in ids)
                    if stopped:
                        ids = ids[:min(ids.index(t) for t in eos if t in ids)]
                    fo.write(json.dumps({"model": name, "mode": mode, "id": p["id"], "group": p["group"],
                                         "doc": p.get("doc"), "prompt": p["text"], "output": tok.decode(ids).strip(),
                                         "new_tokens": len(ids), "stopped": stopped}, ensure_ascii=False) + "\n")
                print(f"{name} {mode}: {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
