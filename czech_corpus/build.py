"""Build a dataset release from prepared sources: filter -> deduplicate -> split -> stats.

Split policy (see docs/dataset.md):
* Documents are joined into components by shared ``group_id`` (a work, a session,
  a library document, a Wikipedia article ...), by shared Kramerius uuids (a
  semANT document or its parent volume, the scans a Wikisource page cites), by
  exact or near-duplicate text across sources, and by partial overlap (much of a
  shorter document's text inside a longer one, e.g. an OCR excerpt of a book that
  Wikisource transcribes chapter by chapter). Relationships are recorded for all documents *before*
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
from .utils import (DATASET_DIR, REPO_ROOT, SOURCES_DIR, guess_language, language_scores, read_jsonl,
                    stable_unit, write_jsonl)

SPLITS = ("train", "validation", "test")
DEFAULTS = {
    "seed": 2026,
    "frozen_versions": ["v0.1", "v0.2"],   # released versions; a build never overwrites them
    "test_fraction": 0.03,
    "validation_fraction": 0.02,
    "min_chars": 300,
    "min_letter_ratio": 0.6,
    "min_czech_score": 0.06,
    "minhash_perm": 128,
    "minhash_threshold": 0.8,
    "shingle_words": 5,
    "max_chars_for_hash": 30000,
    # partial overlap (an excerpt inside a longer text, e.g. a semANT OCR excerpt of a book that
    # Wikisource transcribes chapter by chapter): documents sharing >= containment_threshold of the
    # smaller one's sampled word 5-grams (1 in containment_sample, at least containment_min_hits of
    # them) are linked into one split component; nothing is dropped. 5-grams found in more than
    # containment_max_postings documents (boilerplate) are ignored.
    "containment_sample": 8,
    "containment_threshold": 0.1,
    "containment_min_hits": 8,
    "containment_max_postings": 5,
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


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def kramerius_uuids(doc: dict) -> set[str]:
    """Kramerius object uuids a document comes from or cites (the semANT document and its parent,
    the scans a Wikisource transcription links to). Documents sharing one share a split."""
    prov, meta = doc.get("provenance") or {}, doc.get("meta") or {}
    vals = [prov.get("kramerius_uuid"), prov.get("parent_uuid"), *(meta.get("kramerius_uuids") or [])]
    found = {u for v in vals if isinstance(v, str) for u in _UUID.findall(v.lower())}
    # OCR records whose id embeds the Kramerius object, i.e. BUT-LCC historical "uuid:<uuid>-r000"
    # (other BUT-LCC parts use the same form for their own record ids)
    if doc.get("text_origin") == "ocr":
        found.update(m[5:] for m in re.findall(r"uuid:" + _UUID.pattern, str(doc.get("source_id", "")).lower()))
    return found


def _sampled_shingles(args) -> list[int]:
    """Word 5-gram hashes (stable across runs) kept when hash % sample == 0."""
    text, k, sample = args
    words = _WORD.findall(normalize_for_hash(text))
    out = set()
    for i in range(max(1, len(words) - k + 1)):
        h = int.from_bytes(hashlib.blake2b(" ".join(words[i:i + k]).encode("utf-8"),
                                           digest_size=8).digest(), "big")
        if h % sample == 0:
            out.add(h)
    return sorted(out)


def containment_links(texts: list[str], cfg: dict) -> list[tuple[int, int, float]]:
    """Pairs (i, j, containment) whose shared sampled 5-grams cover >= the threshold of the
    smaller side's (i is the side it is measured on)."""
    with Pool() as pool:
        sh = pool.map(_sampled_shingles, [(t, cfg["shingle_words"], cfg["containment_sample"])
                                          for t in texts], chunksize=32)
    cap = cfg["containment_max_postings"]
    post: dict[int, int | list[int]] = {}
    for i, hs in enumerate(sh):
        for h in hs:
            p = post.get(h)
            if p is None:
                post[h] = i
            elif isinstance(p, int):
                post[h] = [p, i]
            elif len(p) <= cap:
                p.append(i)
    links = []
    for i, hs in enumerate(sh):
        if len(hs) < cfg["containment_min_hits"]:
            continue
        hits: Counter = Counter()
        for h in hs:
            p = post[h]
            if isinstance(p, int):
                continue  # only in this document
            if len(p) <= cap:
                hits.update(j for j in p if j != i)
        for j, n in hits.items():
            c = n / len(hs)
            if n >= cfg["containment_min_hits"] and c >= cfg["containment_threshold"] \
                    and len(hs) <= len(sh[j]):
                links.append((i, j, round(c, 3)))
    return links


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


def source_files(config: dict, sources: list[str] | None) -> list[Path]:
    """Prepared source files: from ``sources/<sources_dir>/`` when the config names one (v0.3),
    else, or for a source not prepared there, from ``sources/`` (the v0.1/v0.2 inputs). A source
    in ``build.versioned_sources`` must be in ``sources/<sources_dir>/``."""
    found = {f.name.split(".")[0]: f for f in SOURCES_DIR.glob("*.jsonl.gz")}
    sub = config.get("sources_dir")
    if sub:
        versioned = {f.name.split(".")[0]: f for f in (SOURCES_DIR / sub).glob("*.jsonl.gz")}
        # sources this version prepares anew must not silently fall back to the old inputs
        required = set((config.get("build") or {}).get("versioned_sources") or [])
        missing = sorted(k for k in required - set(versioned) if not sources or k in sources)
        if missing:
            raise SystemExit(f"prepared sources missing from {SOURCES_DIR / sub}: {missing} "
                             f"(build.versioned_sources; prepare them first)")
        found.update(versioned)
    return [found[k] for k in sorted(found) if not sources or k in sources]


def load_base(base: str) -> tuple[list[dict], dict[str, str]]:
    """The documents of the base version (every split) and its dropped duplicates (id -> kept)."""
    root = DATASET_DIR / base
    if not (root / "build.json").exists():
        raise SystemExit(f"base version {base} not found at {root}")
    docs = [d for split in SPLITS for d in read_jsonl(root / f"{split}.jsonl.gz")]
    dropped = {}
    tsv = root / "splits" / "dropped_duplicates.tsv"
    if tsv.exists():
        for line in tsv.read_text(encoding="utf-8").splitlines():
            if line.strip():
                k, v = line.split("\t")
                dropped[k] = v
    return docs, dropped


class SplitConflict(RuntimeError):
    pass


def base_aliases(base: str, dropped: dict[str, str], base_split: dict[str, str]) -> dict[str, tuple[str, list[str]]]:
    """The documents the base version dropped as duplicates: ``{dropped id: (kept id, nodes)}``,
    with each one's group and Kramerius nodes read from the frozen inputs the base was built from
    (its build.json manifests; ``sources/<source>.jsonl.gz`` for v0.1/v0.2). A dropped duplicate
    may be what linked two groups in the base, so the new build keeps that link. Fails if a
    dropped document cannot be found."""
    if not dropped:
        return {}
    info = json.loads((DATASET_DIR / base / "build.json").read_text(encoding="utf-8"))
    manifests = info.get("source_manifests") or {}
    files = [SOURCES_DIR / (m.get("file") or f"{name}.jsonl.gz") for name, m in sorted(manifests.items())] \
        if manifests else sorted(SOURCES_DIR.glob("*.jsonl.gz"))
    want = set(dropped)
    out: dict[str, tuple[str, list[str]]] = {}
    for f in files:
        if not f.exists():
            continue
        for d in read_jsonl(f):
            if d["id"] in want:
                kept = dropped[d["id"]]
                seen = {d["id"]}
                while kept not in base_split and kept in dropped and kept not in seen:
                    seen.add(kept)
                    kept = dropped[kept]
                out[d["id"]] = (kept, ["group:" + (d.get("group_id") or d["id"])] +
                                ["kramerius:" + u for u in sorted(kramerius_uuids(d))])
    missing = sorted(want - set(out))
    if missing:
        raise SplitConflict(f"{len(missing)} documents {base} dropped as duplicates are not in its inputs "
                            f"(needed to keep their links), e.g. {missing[:3]}")
    bad = [k for k, (kept, _) in out.items() if kept not in base_split]
    if bad:
        raise SplitConflict(f"the kept copies of {len(bad)} duplicates {base} dropped are not in it, e.g. {bad[:3]}")
    return out


def components(nodes: dict[str, list[str]], edges: list[tuple[str, str, str | None]],
               removed: set[str]) -> UnionFind:
    """Union-find over each kept document's own nodes and the relationship edges; a removed
    document and every edge it introduced are left out."""
    uf = UnionFind()
    for doc_id, ns in nodes.items():
        if doc_id in removed:
            continue
        for n in ns:
            uf.union("doc:" + doc_id, n)
    for a, b, owner in edges:
        if owner is None or owner not in removed:
            uf.union(a, b)
    return uf


def assign_with_base(docs: list[dict], nodes: dict[str, list[str]], edges: list, base_split: dict[str, str],
                     new_ids: set[str], log, aliases: dict[str, tuple[str, list[str]]] | None = None
                     ) -> tuple[UnionFind, set[str]]:
    """Every base document keeps its split. The base documents and the edges among them are
    joined first (two base documents of different splits in one component fail the build). Then
    the duplicates the base dropped (``aliases``) join their kept copies, with their groups and
    uuids. The nodes of a base document include its base component, so the base components stay
    whole even where an edge that formed them is gone. Then
    the new documents are added one at a time, in the order of ``nodes`` (each edge belongs to
    the later of its new documents): a new document whose own nodes and edges would join
    components of two different base splits is left out, with its edges; the rest stay."""
    uf = UnionFind()
    pin: dict[str, str] = {}

    def join(keys: list[str]) -> None:
        split = None
        for k in keys:
            sp = pin.pop(uf.find(k), None)
            if sp and split and sp != split:
                raise SplitConflict(f"base documents of different splits share a component: {keys[:4]}")
            split = sp or split
        for k in keys[1:]:
            uf.union(keys[0], k)
        if split:
            pin[uf.find(keys[0])] = split

    for doc_id, ns in nodes.items():
        if doc_id in base_split:
            join(["doc:" + doc_id, *ns])
            root = uf.find("doc:" + doc_id)
            if pin.get(root, base_split[doc_id]) != base_split[doc_id]:
                raise SplitConflict(f"base document {doc_id} joins a component of another split")
            pin[root] = base_split[doc_id]
    for dropped_id, (kept, ns) in sorted((aliases or {}).items()):
        join(["doc:" + kept, "doc:" + dropped_id, *ns])     # a duplicate the base dropped
    owned: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for x, y, owner in edges:
        if owner is None:
            join([x, y])
        else:
            owned[owner].append((x, y))
    removed: set[str] = set()
    n_conflicts = 0
    for doc_id, ns in nodes.items():
        if doc_id not in new_ids:
            continue
        own = [(x, y) for x, y in owned.get(doc_id, ())
               if x[4:] not in removed and y[4:] not in removed]
        keys = ["doc:" + doc_id, *ns, *(k for e in own for k in e)]
        splits = {pin[r] for r in {uf.find(k) for k in keys} if r in pin}
        if len(splits) > 1:
            removed.add(doc_id)
            n_conflicts += 1
            continue
        join(["doc:" + doc_id, *ns])
        for x, y in own:
            join([x, y])
    if removed:
        log(f"{n_conflicts} new documents would join components of different base splits; left out")
    return uf, removed


def project_exclusions(bench_dir: Path, docs: list[dict], base_component: dict[str, str]) -> dict:
    """The benchmark's exclusions (written for the base version) carried to this version: the
    same splits, sources and documents, and every component of this version that contains an
    excluded document or a document of an excluded base component."""
    ex = json.loads((bench_dir / "exclusions.json").read_text(encoding="utf-8"))
    listed = set(ex["documents"]) | set(ex.get("non_test_documents", []))
    comps = set(ex["components"])
    hit = {d["component"] for d in docs
           if d["id"] in listed or base_component.get(d["id"]) in comps}
    return {"ex": ex, "components": sorted(hit)}


def build(version: str, sources: list[str] | None, config: dict) -> Path:
    cfg = {**DEFAULTS, **(config.get("build") or {})}
    out_dir = DATASET_DIR / version
    frozen = set(cfg.get("frozen_versions") or []) | ({cfg["base_version"]} if cfg.get("base_version") else set())
    if version in frozen:
        raise SystemExit(f"dataset {version} is frozen (build.frozen_versions or the base version): "
                         f"build a new version instead")
    files = source_files(config, sources)
    log = lambda *a: print("[build]", *a, file=sys.stderr)  # noqa: E731
    log("sources:", [str(f.relative_to(SOURCES_DIR)) for f in files])
    base = cfg.get("base_version")

    # 0) base version: every document carried over unchanged, in its split ---------------
    base_docs: list[dict] = []
    base_dropped: dict[str, str] = {}
    if base:
        base_docs, base_dropped = load_base(base)
        log(f"base {base}: {len(base_docs)} documents carried over")
    base_split = {d["id"]: d["split"] for d in base_docs}
    base_component = {d["id"]: d["component"] for d in base_docs}
    aliases = base_aliases(base, base_dropped, base_split) if base else {}
    if aliases:
        log(f"{len(aliases)} duplicates dropped in {base} keep their links (from its inputs)")

    # 1) load + quality filter --------------------------------------------------
    docs: list[dict] = []
    rejected: Counter = Counter()
    carried: Counter = Counter()
    for f in files:
        for d in read_jsonl(f):
            if d["id"] in base_split or d["id"] in base_dropped:
                carried["in_base" if d["id"] in base_split else "dropped_in_base"] += 1
                continue
            reason = quality_reason(d, cfg)
            if reason:
                rejected[f"{d['source']}/{reason}"] += 1
            else:
                docs.append(d)
    log(f"{len(docs)} new docs pass quality filter; rejected {sum(rejected.values())}")

    # All relationships (group membership, exact and near duplicates) are recorded for *every*
    # document before anything is dropped, so a removed duplicate still links the groups it
    # belonged to and they end up in one split component. Base documents come first, so a new
    # document is the one dropped as a duplicate of a base document, never the reverse.
    prio = {s: i for i, s in enumerate(cfg["source_priority"])}
    docs.sort(key=lambda d: (prio.get(d["source"], 99), d["id"]))
    for d in base_docs:
        for k in ("split", "component", "dedup", "base"):
            d.pop(k, None)
    base_docs.sort(key=lambda d: (prio.get(d["source"], 99), d["id"]))
    new_ids = {d["id"] for d in docs}
    docs = base_docs + docs
    nodes: dict[str, list[str]] = {}
    for d in docs:
        nodes[d["id"]] = ["group:" + (d.get("group_id") or d["id"])] + \
                         ["kramerius:" + u for u in sorted(kramerius_uuids(d))] + \
                         (["base:" + base_component[d["id"]]] if d["id"] in base_component else [])
    edges: list[tuple[str, str, str | None]] = []     # (node, node, the new document that made it)

    order = {d["id"]: i for i, d in enumerate(docs)}

    def owner(*ids: str) -> str | None:
        """The document an edge belongs to: the later new document (assign_with_base adds new
        documents in this order), None for an edge between base documents."""
        new = [i for i in ids if i in new_ids]
        return max(new, key=order.__getitem__) if new else None

    # 2) exact duplicates (normalized text) ----------------------------------------
    seen: dict[bytes, str] = {}
    exact_dups: Counter = Counter()
    dropped: dict[str, str] = {}  # dropped id -> id of the kept copy
    for d in docs:
        h = hashlib.sha1(normalize_for_hash(d["text"]).encode("utf-8")).digest()
        if h in seen:
            edges.append(("doc:" + d["id"], "doc:" + seen[h], owner(d["id"], seen[h])))
            if d["id"] in new_ids:
                exact_dups[d["source"]] += 1
                dropped[d["id"]] = seen[h]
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
            edges.append(("doc:" + d["id"], "doc:" + other, owner(d["id"], other)))
            if same_origin is None and by_id[other]["text_origin"] == d["text_origin"] \
                    and d["id"] in new_ids:
                same_origin = other
            else:
                near[d["id"]].add(other)
                near[other].add(d["id"])
        if same_origin:
            dropped[d["id"]] = same_origin
            near_dups[d["source"]] += 1
        else:
            lsh.insert(d["id"], m)
        shingle_cache.pop(d["id"], None)
    shingle_cache.clear()
    del sigs, lsh
    docs = [d for d in candidates if d["id"] not in dropped]
    log(f"{len(docs)} docs after near-dup removal ({sum(near_dups.values())} dropped, "
        f"{unverified} LSH candidates rejected by exact Jaccard)")

    # 3b) partial overlap: link (never drop) a document to the longer ones containing much of it
    overlaps: dict[str, set[str]] = defaultdict(set)
    n_links = 0
    for i, j, _ in containment_links([d["text"] for d in docs], cfg):
        a, b = docs[i], docs[j]
        edges.append(("doc:" + a["id"], "doc:" + b["id"], owner(a["id"], b["id"])))
        if (a.get("group_id") or a["id"]) != (b.get("group_id") or b["id"]):
            overlaps[a["id"]].add(b["id"])
            overlaps[b["id"]].add(a["id"])
            n_links += 1
    log(f"{n_links} partial-overlap links across groups")

    # 4) split assignment per component ------------------------------------------------
    removed: set[str] = set()
    if base:
        uf, removed = assign_with_base(docs, nodes, edges, base_split, new_ids, log, aliases)
    else:
        uf = components(nodes, edges, set())
    docs = [d for d in docs if d["id"] not in removed]

    def split_of(root: str) -> str:
        u = stable_unit(cfg["seed"], "split", root)
        if u < cfg["test_fraction"]:
            return "test"
        if u < cfg["test_fraction"] + cfg["validation_fraction"]:
            return "validation"
        return "train"

    pinned: dict[str, str] = {}
    for d in docs:
        if d["id"] in base_split:
            pinned[uf.find("doc:" + d["id"])] = base_split[d["id"]]
    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for d in docs:
        root = uf.find("doc:" + d["id"])
        d["split"] = pinned.get(root) or split_of(root)
        d["component"] = root
        d["dedup"] = {"near_duplicates": sorted(near.get(d["id"], ()))[:20],
                      "overlaps": sorted(overlaps.get(d["id"], ()))[:20]}
        if d["id"] in base_component:
            d["base"] = {"version": base, "split": base_split[d["id"]], "component": base_component[d["id"]]}
        by_split[d["split"]].append(d)

    # 4b) base compatibility and benchmark checks (fail closed) ------------------------------
    checks = {}
    if base:
        checks = check_base(docs, base_split, base_component, cfg.get("benchmarks") or [], log)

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
            m = json.loads(mf.read_text(encoding="utf-8"))
            m["file"] = str(f.relative_to(SOURCES_DIR))
            m["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            manifests[f.name.split(".")[0]] = m
    from .cli import git_commit
    build_info = {
        "version": version,
        "config": cfg,
        "git_commit": git_commit(),
        "source_manifests": manifests,
        "filtering": {"rejected": dict(sorted(rejected.items())),
                      "exact_duplicates": dict(exact_dups),
                      "near_duplicates_dropped": dict(near_dups),
                      "lsh_candidates_rejected": unverified,
                      "partial_overlap_links": n_links},
    }
    if base:
        build_info["base"] = {"version": base, "documents": len(base_split),
                              "build_sha256": hashlib.sha256((DATASET_DIR / base / "build.json").read_bytes()).hexdigest(),
                              "already_in_base": dict(carried),
                              "dropped_duplicates_linked": len(aliases),
                              "new_documents_removed_for_split_conflicts": len(removed),
                              "checks": checks}
    (out_dir / "build.json").write_text(json.dumps(build_info, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    if base:
        write_projected_exclusions(out_dir, version, docs, base_component, cfg.get("benchmarks") or [], log)
    write_stats(out_dir)
    return out_dir


def check_base(docs: list[dict], base_split: dict[str, str], base_component: dict[str, str],
               benchmarks: list[str], log) -> dict:
    """Fail closed unless every base document is present in its base split, every component that
    holds a base document has that document's split, and every benchmark document (and every
    document sharing a component with one) stays out of train."""
    present = {d["id"]: d for d in docs}
    missing = [i for i in base_split if i not in present]
    if missing:
        raise SplitConflict(f"{len(missing)} base documents are missing, e.g. {missing[:3]}")
    moved = [i for i, s in base_split.items() if present[i]["split"] != s]
    if moved:
        raise SplitConflict(f"{len(moved)} base documents changed split, e.g. {moved[:3]}")
    comp_split: dict[str, set[str]] = defaultdict(set)
    for d in docs:
        comp_split[d["component"]].add(d["split"])
    mixed = [c for c, s in comp_split.items() if len(s) > 1]
    if mixed:
        raise SplitConflict(f"{len(mixed)} components span splits, e.g. {mixed[:3]}")
    new = [d for d in docs if d["id"] not in base_split]
    out = {"base_documents_in_place": len(base_split),
           "new_documents": len(new),
           "new_documents_by_split": dict(Counter(d["split"] for d in new)),
           "benchmarks": {}}
    test_comps = {present[i]["component"] for i, s in base_split.items() if s == "test"}
    out["new_documents_in_base_test_components"] = sum(1 for d in new if d["component"] in test_comps)
    for b in benchmarks:
        ex = json.loads((REPO_ROOT / "benchmark" / b / "exclusions.json").read_text(encoding="utf-8"))
        listed = set(ex["documents"]) | set(ex.get("non_test_documents", []))
        comps = set(ex["components"])
        absent = [i for i in listed if i not in present]
        if absent:
            raise SplitConflict(f"{b}: {len(absent)} benchmark documents are not in the dataset, e.g. {absent[:3]}")
        test_docs = set(ex["documents"])
        bench_comps = {present[i]["component"] for i in test_docs} | \
                      {d["component"] for d in docs if base_component.get(d["id"]) in comps}
        in_train = [d["id"] for d in docs if d["component"] in bench_comps and d["split"] == "train"
                    and d["id"] not in base_split]
        if in_train:
            raise SplitConflict(f"{b}: {len(in_train)} new documents share a component with benchmark "
                                f"documents and are in train, e.g. {in_train[:3]}")
        out["benchmarks"][b] = {
            "documents": len(listed),
            "documents_by_split": dict(Counter(present[i]["split"] for i in listed)),
            "components_now": len(bench_comps),
            "new_documents_joined": sum(1 for d in new if d["component"] in bench_comps),
            "new_documents_joined_by_split": dict(Counter(d["split"] for d in new if d["component"] in bench_comps)),
        }
        log(f"{b}: {out['benchmarks'][b]}")
    return out


def write_projected_exclusions(out_dir: Path, version: str, docs: list[dict], base_component: dict[str, str],
                               benchmarks: list[str], log) -> None:
    """``<out_dir>/exclusions/<benchmark>.json``: the benchmark's exclusions carried to this
    version (czech_gen.exclusions loads them: ``projected_from`` names the original manifest,
    whose checks still run, and ``dataset_build_sha256`` this build)."""
    build_sha = hashlib.sha256((out_dir / "build.json").read_bytes()).hexdigest()
    (out_dir / "exclusions").mkdir(exist_ok=True)
    for b in benchmarks:
        path = REPO_ROOT / "benchmark" / b / "exclusions.json"
        p = project_exclusions(path.parent, docs, base_component)
        ex = p["ex"]
        listed = set(ex["documents"]) | set(ex.get("non_test_documents", []))
        out = {
            "benchmark_version": ex["benchmark_version"],
            "dataset_version": version,
            "dataset_build_sha256": build_sha,
            "projected_from": {"path": f"benchmark/{b}/exclusions.json",
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "dataset_version": ex["dataset_version"]},
            "rule": ex.get("rule", "") + f" Carried to {version}: the components are this version's "
                    f"components that contain an excluded document or a document of an excluded "
                    f"{ex['dataset_version']} component.",
            "splits": ex["splits"],
            "sources": ex["sources"],
            "components": p["components"],
            "documents": ex["documents"],
            "non_test_documents": ex.get("non_test_documents", []),
            "base_components": ex["components"],
            "counts": {"documents": len(listed), "components": len(p["components"]),
                       "documents_in_components": sum(1 for d in docs if d["component"] in set(p["components"]))},
        }
        (out_dir / "exclusions" / f"{b}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                          encoding="utf-8")
        log(f"{b}: exclusions carried to {version}: {out['counts']}")
