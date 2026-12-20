"""Build a dataset release from prepared sources: filter -> deduplicate -> split -> stats.

Split policy (see docs/dataset.md):
* Documents are joined into components by shared ``group_id`` (a work, a session,
  a library document, a Wikipedia article ...) and by exact or near-duplicate
  text across sources. Relationships are recorded for all documents *before*
  duplicates are dropped, so a removed duplicate still connects its groups.
  A component never crosses split boundaries.
* Each component is assigned by a seeded hash of its key: ``test`` (benchmark
  reserve for issue #4, never used for training-data generation), ``validation``
  and ``train``.
* Near-duplicates (MinHash LSH candidates verified by exact word 5-gram Jaccard)
  with the same text origin are dropped, one copy kept. Near-duplicates of
  different origin (e.g. OCR vs. manual transcription of the same text) are
  kept and cross-referenced in ``dedup.near_duplicates`` because they are
  valuable aligned pairs.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from datasketch import LeanMinHash, MinHash, MinHashLSH

from .stats import write_stats
from .utils import DATASET_DIR, SOURCES_DIR, guess_language, language_scores, read_jsonl, stable_unit, write_jsonl

SPLITS = ("train", "validation", "test")
DEFAULTS = {
    "seed": 2026,
    "test_fraction": 0.03,
    "validation_fraction": 0.02,
    "min_chars": 300,
    "min_letter_ratio": 0.6,
    "min_czech_score": 0.06,
    "minhash_perm": 128,
    "minhash_threshold": 0.8,
    "shingle_words": 5,
    "max_chars_for_hash": 30000,
    # which copy survives when same-origin duplicates are dropped (earlier wins)
    "source_priority": ["ud", "wikisource", "psp", "semant", "wikipedia", "butlcc", "wmt"],
}

_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)


def normalize_for_hash(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    return _WS.sub(" ", text).strip()


def _minhash(args) -> LeanMinHash:
    text, num_perm, k, max_chars = args
    words = _WORD.findall(normalize_for_hash(text[:max_chars]))
    shingles = {" ".join(words[i:i + k]).encode("utf-8") for i in range(max(1, len(words) - k + 1))}
    m = MinHash(num_perm=num_perm, seed=1)
    m.update_batch(list(shingles))
    return LeanMinHash(m)


def quality_reason(doc: dict, cfg: dict) -> str | None:
    text = doc["text"]
    if len(text) < cfg["min_chars"]:
        return "too_short"
    non_space = len(text) - sum(ch.isspace() for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    if letters / max(1, non_space) < cfg["min_letter_ratio"]:
        return "low_letter_ratio"
    lang = guess_language(text[:20000])
    if lang == "sk":
        return "language_sk"
    if lang not in ("cs", "und") and language_scores(text[:20000])["cs"] < cfg["min_czech_score"]:
        # Czech docs quoting many foreign titles keep a solid Czech function-word rate
        return f"language_{lang}"
    return None


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:  # smallest key becomes root -> deterministic component keys
                ra, rb = rb, ra
            self.parent[rb] = ra


def _shingles(text: str, k: int) -> set[str]:
    words = _WORD.findall(normalize_for_hash(text))
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def build(version: str, sources: list[str] | None, config: dict) -> Path:
    cfg = {**DEFAULTS, **(config.get("build") or {})}
    out_dir = DATASET_DIR / version
    files = sorted(SOURCES_DIR.glob("*.jsonl.gz"))
    if sources:
        files = [f for f in files if f.name.split(".")[0] in sources]
    log = lambda *a: print("[build]", *a, file=sys.stderr)  # noqa: E731
    log("sources:", [f.name for f in files])

    # 1) load + quality filter --------------------------------------------------
    docs: list[dict] = []
    rejected: Counter = Counter()
    for f in files:
        for d in read_jsonl(f):
            reason = quality_reason(d, cfg)
            if reason:
                rejected[f"{d['source']}/{reason}"] += 1
            else:
                docs.append(d)
    log(f"{len(docs)} docs pass quality filter; rejected {sum(rejected.values())}")

    # All relationships (group membership, exact and near duplicates) are recorded in the
    # union-find over *every* document before anything is dropped, so a removed duplicate still
    # links the groups it belonged to and they end up in one split component.
    prio = {s: i for i, s in enumerate(cfg["source_priority"])}
    docs.sort(key=lambda d: (prio.get(d["source"], 99), d["id"]))
    uf = UnionFind()
    for d in docs:
        uf.union("doc:" + d["id"], "group:" + (d.get("group_id") or d["id"]))

    # 2) exact duplicates (normalized text) ----------------------------------------
    seen: dict[bytes, str] = {}
    exact_dups: Counter = Counter()
    dropped: dict[str, str] = {}  # dropped id -> id of the kept copy
    for d in docs:
        h = hashlib.sha1(normalize_for_hash(d["text"]).encode("utf-8")).digest()
        if h in seen:
            exact_dups[d["source"]] += 1
            dropped[d["id"]] = seen[h]
            uf.union("doc:" + d["id"], "doc:" + seen[h])
        else:
            seen[h] = d["id"]
    candidates = [d for d in docs if d["id"] not in dropped]
    log(f"{len(candidates)} docs after exact dedup")

    # 3) near duplicates: MinHash LSH proposes candidates, exact shingle Jaccard on the
    #    full texts verifies them --------------------------------------------------------
    with Pool() as pool:
        sigs = pool.map(_minhash, [(d["text"], cfg["minhash_perm"], cfg["shingle_words"],
                                    cfg["max_chars_for_hash"]) for d in candidates], chunksize=32)
    lsh = MinHashLSH(threshold=cfg["minhash_threshold"], num_perm=cfg["minhash_perm"])
    by_id = {d["id"]: d for d in candidates}
    shingle_cache: dict[str, set[str]] = {}

    def shingles(doc_id: str) -> set[str]:
        if doc_id not in shingle_cache:
            shingle_cache[doc_id] = _shingles(by_id[doc_id]["text"], cfg["shingle_words"])
        return shingle_cache[doc_id]

    near: dict[str, set[str]] = defaultdict(set)
    near_dups: Counter = Counter()
    unverified = 0
    for d, m in zip(candidates, sigs):
        same_origin = None
        for other in sorted(lsh.query(m)):
            if jaccard(shingles(d["id"]), shingles(other)) < cfg["minhash_threshold"]:
                unverified += 1
                continue
            uf.union("doc:" + d["id"], "doc:" + other)
            if same_origin is None and by_id[other]["text_origin"] == d["text_origin"]:
                same_origin = other
            else:
                near[d["id"]].add(other)
                near[other].add(d["id"])
        if same_origin:
            dropped[d["id"]] = same_origin
            near_dups[d["source"]] += 1
        else:
            lsh.insert(d["id"], m)
    shingle_cache.clear()
    docs = [d for d in candidates if d["id"] not in dropped]
    log(f"{len(docs)} docs after near-dup removal ({sum(near_dups.values())} dropped, "
        f"{unverified} LSH candidates rejected by exact Jaccard)")

    # 4) split assignment per component ------------------------------------------------
    def split_of(root: str) -> str:
        u = stable_unit(cfg["seed"], "split", root)
        if u < cfg["test_fraction"]:
            return "test"
        if u < cfg["test_fraction"] + cfg["validation_fraction"]:
            return "validation"
        return "train"

    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for d in docs:
        root = uf.find("doc:" + d["id"])
        d["split"] = split_of(root)
        d["component"] = root
        d["dedup"] = {"near_duplicates": sorted(near.get(d["id"], ()))[:20]}
        by_split[d["split"]].append(d)

    # 5) write -------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splits").mkdir(exist_ok=True)
    for split, items in by_split.items():
        items.sort(key=lambda d: d["id"])
        write_jsonl(out_dir / f"{split}.jsonl.gz", items)
        (out_dir / "splits" / f"{split}.ids.txt").write_text(
            "".join(d["id"] + "\n" for d in items), encoding="utf-8")
        log(f"{split}: {len(items)} docs")
    (out_dir / "splits" / "dropped_duplicates.tsv").write_text(
        "".join(f"{k}\t{v}\n" for k, v in sorted(dropped.items())), encoding="utf-8")

    manifests = {}
    for f in files:
        mf = f.with_suffix("").with_suffix(".manifest.json")
        if mf.exists():
            manifests[f.name.split(".")[0]] = json.loads(mf.read_text(encoding="utf-8"))
    from .cli import git_commit
    build_info = {
        "version": version,
        "config": cfg,
        "git_commit": git_commit(),
        "source_manifests": manifests,
        "filtering": {"rejected": dict(sorted(rejected.items())),
                      "exact_duplicates": dict(exact_dups),
                      "near_duplicates_dropped": dict(near_dups),
                      "lsh_candidates_rejected": unverified},
    }
    (out_dir / "build.json").write_text(json.dumps(build_info, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    write_stats(out_dir)
    return out_dir
