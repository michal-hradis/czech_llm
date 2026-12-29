"""Token statistics of a training export with the student tokenizer (#65): prompt, response and
whole-sequence lengths as the training adapter encodes them (czech_train.data.encode: chat template,
generation prompt, end token), before any truncation or filtering, and what the adapter's
max_length filter keeps.

    python scripts/token_stats.py EXPORT_DIR --config configs/training/qwen3-0.6b-pilot.yaml \
        [--out stats.json] [--workers 32]

Needs transformers (the train extra). Writes JSON: tokenizer (name, pinned revision, template
kwargs, end token, fingerprint), totals, length quantiles (input / output / total), examples and
tokens over max_length, and per task family and task: examples, prompt / response / total tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from czech_train import data as D  # noqa: E402
from czech_train.config import load_config  # noqa: E402

_W: dict = {}


def _init(name, revision, template, kwargs, end_id, template_end):
    tok = D.load_tokenizer(name, revision, template)
    _W.update(tok=tok, kwargs=kwargs, end_id=end_id, template_end=template_end, control=D.control_strings(tok))


def _encode(lines: list[str]) -> list[tuple]:
    out = []
    for line in lines:
        ex = json.loads(line)
        task = ex["meta"]["task_id"]
        try:
            ids, p = D.encode_row(D.row_payload(ex), _W["tok"], _W["kwargs"], _W["end_id"], _W["template_end"],
                                  _W["control"])
            out.append((task, p, len(ids) - p, len(ids), None))
        except D.EncodeError as e:
            out.append((task, 0, 0, 0, e.reason))
    return out


def _chunks(path: Path, size: int = 2000):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) == size:
                yield buf
                buf = []
    if buf:
        yield buf


def _q(v: np.ndarray) -> dict:
    if not len(v):
        return {}
    return {"mean": round(float(v.mean()), 1), "p50": int(np.quantile(v, 0.5)), "p95": int(np.quantile(v, 0.95)),
            "p99": int(np.quantile(v, 0.99)), "max": int(v.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--config", default="configs/training/qwen3-0.6b-pilot.yaml")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    cfg = load_config(a.config)
    m, d = cfg["model"], cfg["data"]
    s = D.tokenizer_setup(cfg)          # as czech_train.data.build_cache: template and end tokens from `data`
    revision, tok, kwargs, end_id, template_end = s["revision"], s["tok"], s["kwargs"], s["end_id"], s["template_end"]
    fp = D.tokenizer_fingerprint(tok, kwargs, end_id)
    max_len = int(d.get("max_length", 4096))
    rows, errors = [], defaultdict(int)
    with Pool(a.workers, initializer=_init,
              initargs=(m["name"], D.pinned(revision), s["template"], kwargs, end_id, template_end)) as pool:
        for res in pool.imap(_encode, _chunks(Path(a.export) / "train.jsonl"), chunksize=1):
            for task, p, r, n, err in res:
                if err:
                    errors[err] += 1
                else:
                    rows.append((task, p, r, n))
    tasks = np.array([t for t, *_ in rows])
    p = np.array([x[1] for x in rows])
    r = np.array([x[2] for x in rows])
    n = np.array([x[3] for x in rows])
    keep = n <= max_len
    per_task, per_family = {}, defaultdict(lambda: {"examples": 0, "prompt_tokens": 0, "response_tokens": 0,
                                                    "tokens": 0, "over_max_length": 0})
    for t in sorted(set(tasks.tolist())):
        sel = tasks == t
        x = {"examples": int(sel.sum()), "prompt_tokens": int(p[sel].sum()), "response_tokens": int(r[sel].sum()),
             "tokens": int(n[sel].sum()), "over_max_length": int((~keep & sel).sum()),
             "total_length": _q(n[sel])}
        per_task[t] = x
        f = per_family[t.split(".")[0]]
        for k in ("examples", "prompt_tokens", "response_tokens", "tokens", "over_max_length"):
            f[k] += x[k]
    tot = int(n.sum())
    for f in per_family.values():
        f["token_share"] = round(f["tokens"] / max(1, tot), 4)
        f["example_share"] = round(f["examples"] / max(1, len(n)), 4)
    out = {
        "export": str(a.export),
        "tokenizer": {"model": m["name"], "revision": revision, "chat_template": s["template"] or "model's own",
                      "chat_template_kwargs": kwargs, "end_token_id": end_id, "template_end_token_id": template_end,
                      "fingerprint": fp,
                      "convention": "czech_train.data.encode: prompt = chat template with generation prompt; "
                                    "response = assistant text up to the template's end token, plus the end token"},
        "max_length": max_len,
        "examples": len(n), "encode_errors": dict(errors),
        "raw": {"prompt_tokens": int(p.sum()), "response_tokens": int(r.sum()), "tokens": tot,
                "input_length": _q(p), "output_length": _q(r), "total_length": _q(n)},
        "over_max_length": {"examples": int((~keep).sum()), "share": round(float((~keep).mean()), 5),
                            "tokens": int(n[~keep].sum())},
        "after_max_length_filter": {"examples": int(keep.sum()), "prompt_tokens": int(p[keep].sum()),
                                    "response_tokens": int(r[keep].sum()), "tokens": int(n[keep].sum())},
        "families": dict(sorted(per_family.items())),
        "tasks": per_task,
    }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("examples", "encode_errors", "raw", "over_max_length",
                                          "after_max_length_filter")}, indent=1))


if __name__ == "__main__":
    main()
