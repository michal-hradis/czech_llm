"""Per-example validation loss of final models on the #120 validation split.
usage: vloss.py OUT.npz MODEL_DIR...   (writes per model: sum of token NLL and number of response tokens)"""
import json, os, sys, numpy as np, torch
from transformers import AutoModelForCausalLM

CACHE = os.environ["CZECH_CORPUS_DATA"] + "/training/cache/a82218fb7423f7cf2be6"
tokens = np.load(f"{CACHE}/tokens.npy", mmap_mode="r")
index = np.load(f"{CACHE}/index.npy")
val = index[index[:, 3] == 1]
order = np.argsort(val[:, 1])
out, models = sys.argv[1], sys.argv[2:]
res = {"row": val[:, 5], "task": val[:, 4], "tasks": np.array(json.load(open(f"{CACHE}/tasks.json")))}
for m in models:
    model = AutoModelForCausalLM.from_pretrained(m, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    nll = np.zeros(len(val)); cnt = np.zeros(len(val), dtype=np.int64)
    budget = 16384
    i = 0
    with torch.no_grad():
        while i < len(order):
            j = i
            while j < len(order) and (j - i + 1) * int(val[order[j], 1]) <= budget:
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]; T = int(val[idx, 1].max())
            ids = torch.full((len(idx), T), 0, dtype=torch.long); lab = torch.full((len(idx), T), -100, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for r, k in enumerate(idx):
                off, ln, pl = (int(x) for x in val[k, :3])
                t = torch.from_numpy(np.asarray(tokens[off:off + ln], dtype=np.int64))
                ids[r, :ln] = t; att[r, :ln] = 1; lab[r, pl:ln] = t[pl:]
            logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float()
            y = lab[:, 1:].cuda()
            l = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), y, ignore_index=-100, reduction="none")
            nll[idx] = l.sum(1).cpu().numpy(); cnt[idx] = (y != -100).sum(1).cpu().numpy()
            i = j
    name = m.rstrip("/").split("/")[-2]
    res[name + ".nll"] = nll; res[name + ".n"] = cnt
    print(name, "loss", nll.sum() / cnt.sum(), flush=True)
    del model; torch.cuda.empty_cache()
np.savez(out, **res)
