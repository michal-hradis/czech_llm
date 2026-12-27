"""Training mixes of the writing comparison (#137): A = a random v4 subset, B = the same subset with a
share of its response tokens replaced by gen.continue / gen.text_from_brief examples, at the same
total token count (prompt + response, Qwen3 chat template, enable_thinking false).

usage: python make_mix.py BASE.jsonl NEW.jsonl SHARE OUT_DIR
B keeps every base example except a seeded random set whose total tokens equal those of the added
new examples; the new examples are a seeded random draw whose response tokens are SHARE of B's."""
import json, random, sys
from pathlib import Path
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")


def counts(ex):
    full = tok.apply_chat_template(ex["messages"], tokenize=False, enable_thinking=False)
    prompt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    n_full, n_prompt = len(tok(full)["input_ids"]), len(tok(prompt)["input_ids"])
    return n_full, n_full - n_prompt


def main():
    base_path, new_path, share, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
    base = [json.loads(x) for x in open(base_path, encoding="utf-8")]
    new = [json.loads(x) for x in open(new_path, encoding="utf-8")]
    rng = random.Random(137)
    bc = [counts(e) for e in base]
    total = sum(t for t, _ in bc)
    resp = sum(r for _, r in bc)
    rng.shuffle(new)
    take, t_new, r_new = [], 0, 0
    for e in new:                       # response tokens of the additions reach SHARE of B's
        if r_new >= share * resp:
            break
        t, r = counts(e)
        take.append(e)
        t_new += t
        r_new += r
    order = list(range(len(base)))
    rng.shuffle(order)
    drop, t_drop, r_drop = set(), 0, 0
    for i in order:                     # remove as many base tokens as the additions bring
        if t_drop >= t_new:
            break
        drop.add(i)
        t_drop += bc[i][0]
        r_drop += bc[i][1]
    out.mkdir(parents=True, exist_ok=True)
    mix = [e for i, e in enumerate(base) if i not in drop] + take
    rng.shuffle(mix)
    with open(out / "train_B.jsonl", "w", encoding="utf-8") as f:
        for e in mix:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats = {"base_examples": len(base), "base_tokens": total, "base_response_tokens": resp,
             "added_examples": len(take), "added_tokens": t_new, "added_response_tokens": r_new,
             "dropped_examples": len(drop), "dropped_tokens": t_drop, "dropped_response_tokens": r_drop,
             "B_examples": len(mix), "B_tokens": total - t_drop + t_new,
             "B_response_tokens": resp - r_drop + r_new,
             "added_share_of_B_response": r_new / (resp - r_drop + r_new),
             "added_by_task": {t: sum(e["meta"]["task_id"] == t for e in take) for t in
                               sorted({e["meta"]["task_id"] for e in take})}}
    (out / "mix.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
