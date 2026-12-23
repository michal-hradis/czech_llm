"""One tool annotation of general-corpus passages, stored once and reused by many tasks (#52).

UDPipe 1 (`ufal.udpipe`, MPL 2.0) with the UD 2.5 Czech-PDT model (czech-pdt-ud-2.5-191206,
CC BY-NC-SA 4.0, LINDAT handle 11234/1-3131) tokenizes, segments, lemmatizes, tags and parses a
window of each document. The result is the UD Czech convention of the treebanks of #22: UPOS,
UD features, UD lemmas (negation and degree removed), multiword tokens (abych = aby + bych) and
dependency relations, here predicted (silver), not manual.

Rights (#52 decision): the model file is CC BY-NC-SA, but the annotations it generates are not
treated as inheriting that licence. No copyright is claimed in automatically generated
annotations and no per-record tool licence or exclusion follows from the tool; the source texts
keep their own rights. The model, its sha256 and the tool version are recorded for
reproducibility only.

The annotation store (`AnnotationStore`) is a directory:

    manifest.json        tool, model (file name and sha256), tool version, convention, parser on/off,
                         window rule, format version: the identity of every annotation in it
    part-*.jsonl         one document per line: doc_id, text_sha1, the annotated window
                         [start, end) in the document text and its sentences

A sentence is [start, end, tokens, mwts] with offsets in the document text; a token is
[form, lemma, upos, xpos, feats, head, deprel, start, end] and a multiword token
[first id, last id, form, start, end] (its words carry the multiword token's offsets).
Alignment is checked mechanically when a window is annotated: every token and multiword token is
the document text at its offsets (TokenRange of the UDPipe tokenizer), offsets increase, and the
sentence is the text from its first to its last token. A sentence that fails is dropped and
counted (`dropped_sentences`); nothing is repaired.

`sentences(doc)` gives a document's sentences, with the features harmonized with the newer UD
release of the treebanks (`harmonize`), in the format of `ud.sentences` (span in the
document, {id, text, tokens: [{form, lemma, upos, feats, id, head, deprel, udeprel, xpos}], mwt}),
so the samplers and generators written for the UD treebanks run unchanged on tool annotation.

Windows: a document of at most `window_chars` characters is annotated whole; a longer one from a
seeded paragraph block on, whole paragraph blocks up to window_chars (a first block longer than
that: its sentences from a seeded one on). The window depends only on the document and the
store's window rule, so annotating on demand (`ensure`, during sampling) and in advance
(`czech-gen annotate`, several processes) give the same annotation, and every task of every run
that uses the store sees the same tokens for a document.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from czech_corpus.utils import DATA_ROOT

from .. import units

FORMAT = "1"
CONVENTION = "UD Czech (UD 2.5 Czech-PDT conventions), predicted by UDPipe 1"
DEFAULT_MODEL = "resources/udpipe/czech-pdt-ud-2.5-191206.udpipe"
DEFAULT_WINDOW = 6000


def data_path(p: str | Path) -> Path:
    """An absolute path, or one relative to the data root (CZECH_CORPUS_DATA)."""
    p = Path(os.path.expandvars(str(p)))
    return p if p.is_absolute() else DATA_ROOT / p


@lru_cache(maxsize=8)
def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- the tool

def _feats(s: str) -> dict:
    if s == "_":
        return {}
    return dict(kv.split("=", 1) for kv in s.split("|") if "=" in kv)


# The model follows UD 2.5 Czech-PDT; the treebanks of #22 (PDT-C, a newer UD release) differ in
# two features that can be mapped without guessing (measured on the PDT-C dev data, #52):
# Polarity only on adjectives, adverbs and verbs (UD 2.5 also put Polarity=Pos on nouns,
# numerals and pronouns), and Aspect=Imp on every form of "být" (AUX). The tool gives no aspect
# for many full verbs; other differences (particles tagged ADV, foreign names PROPN where the
# treebank has X) are left as the tool gives them.
HARMONIZATION = "1"
_POLARITY_UPOS = {"ADJ", "ADV", "VERB", "AUX"}


def harmonize(upos: str, feats: dict) -> dict:
    out = dict(feats)
    if upos not in _POLARITY_UPOS:
        out.pop("Polarity", None)
    if upos == "AUX" and "Aspect" not in out:
        out["Aspect"] = "Imp"
    return out


def _range(misc: str) -> tuple[int, int] | None:
    for kv in misc.split("|"):
        if kv.startswith("TokenRange="):
            a, b = kv.split("=", 1)[1].split(":")
            return int(a), int(b)
    return None


def parse_conllu(conllu: str, text: str, offset: int = 0) -> tuple[list[list], int]:
    """Sentences of UDPipe CoNLL-U output with TokenRange offsets (relative to `text`), as store
    rows with offsets in the document (`offset` added), and the number of sentences dropped
    because a token is not the text at its offsets."""
    sents, dropped = [], 0
    toks: list = []
    mwts: list = []
    pending: dict = {}

    def close():
        nonlocal toks, mwts, dropped, pending
        if toks:
            ok = all(text[t[7]:t[8]] == t[0] or t[9] for t in toks) and \
                all(text[m[3]:m[4]] == m[2] for m in mwts)
            starts = [t[7] for t in toks]
            ok = ok and starts == sorted(starts)
            if ok:
                rows = [[t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7] + offset, t[8] + offset] for t in toks]
                sents.append([toks[0][7] + offset, toks[-1][8] + offset, rows,
                              [[m[0], m[1], m[2], m[3] + offset, m[4] + offset] for m in mwts]])
            else:
                dropped += 1
        toks, mwts = [], []
        pending.clear()                   # a multiword token never spans a sentence boundary

    for line in conllu.split("\n"):
        if not line:
            close()
            continue
        if line.startswith("#"):
            continue
        c = line.split("\t")
        if len(c) != 10 or "." in c[0]:
            continue
        if "-" in c[0]:
            a, b = (int(x) for x in c[0].split("-"))
            r = _range(c[9])
            if r is None:
                dropped += 1
                continue
            mwts.append([a, b, c[1], r[0], r[1]])
            pending = {"last": b, "range": r}
            continue
        i = int(c[0])
        inside = bool(pending) and i <= pending["last"]
        r = pending["range"] if inside else _range(c[9])
        if not inside:
            pending = {}
        if r is None:
            r = (-1, -1)
        head = int(c[6]) if c[6].isdigit() else -1
        # [form, lemma, upos, xpos, feats, head, deprel, start, end, inside an mwt]
        toks.append([c[1], c[2], c[3], c[4], c[5], head, c[7], r[0], r[1], inside])
    close()
    return sents, dropped


class Udpipe:
    """The UDPipe 1 pipeline: tokenizer with ranges, tagger and lemmatizer, optionally parser."""

    def __init__(self, model: str | Path, parse: bool = True):
        try:
            import ufal.udpipe as u
        except ImportError as e:          # an optional dependency (pyproject extra "morph")
            raise RuntimeError("ufal.udpipe is not installed (uv sync --extra morph)") from e
        path = data_path(model)
        if not path.exists():
            raise RuntimeError(f"UDPipe model not found: {path} (docs/generation_deterministic.md, #52)")
        self.model = u.Model.load(str(path))
        if self.model is None:
            raise RuntimeError(f"cannot load the UDPipe model {path}")
        self.pipeline = u.Pipeline(self.model, "tokenizer=ranges", u.Pipeline.DEFAULT,
                                   u.Pipeline.DEFAULT if parse else u.Pipeline.NONE, "conllu")
        self.error = u.ProcessingError()

    def __call__(self, text: str, offset: int = 0) -> tuple[list[list], int]:
        out = self.pipeline.process(text, self.error)
        if self.error.occurred():
            raise RuntimeError(f"UDPipe: {self.error.message}")
        return parse_conllu(out, text, offset)


def tool_version() -> str:
    try:
        from importlib.metadata import version
        return f"ufal.udpipe {version('ufal.udpipe')}"
    except Exception:          # noqa: BLE001 - only provenance
        return "ufal.udpipe unknown"


# ----------------------------------------------------------------------------- windows

def window(doc: dict, window_chars: int, seed: int = 0) -> tuple[int, int] | None:
    """The annotated window of a document (module docstring)."""
    text = doc["text"]
    blocks = units.block_spans(text)
    if not blocks:
        return None
    if len(text) <= window_chars:
        return blocks[0][0], blocks[-1][1]
    rng = random.Random(f"{seed}:window:{doc['id']}")
    k = rng.randrange(len(blocks))
    a, b = blocks[k]
    if b - a > window_chars:
        sents = units.sentence_spans(text, a, b)
        if not sents:
            return None
        j = rng.randrange(len(sents))
        a, b = sents[j]
        for s, e in sents[j + 1:]:
            if e - a > window_chars:
                break
            b = e
        return (a, b) if b - a <= window_chars else (a, a + window_chars)
    for s, e in blocks[k + 1:]:
        if e - a > window_chars:
            break
        b = e
    return a, b


# ----------------------------------------------------------------------------- the store

class StoreError(RuntimeError):
    pass


class AnnotationStore:
    """The annotation of documents by one tool configuration (module docstring)."""

    def __init__(self, path: str | Path, model: str | Path = DEFAULT_MODEL, parse: bool = True,
                 window_chars: int = DEFAULT_WINDOW, seed: int = 0, create: bool = True):
        self.root = data_path(path)
        self.model_path = data_path(model)
        want = {"format": FORMAT, "tool": "udpipe", "model": self.model_path.name, "parse": bool(parse),
                "window_chars": int(window_chars), "seed": int(seed), "convention": CONVENTION}
        mf = self.root / "manifest.json"
        if mf.exists():
            self.manifest = json.loads(mf.read_text(encoding="utf-8"))
            have = {k: self.manifest.get(k) for k in want}
            if have != want:
                raise StoreError(f"{self.root}: annotation store of another configuration {have}, wanted {want}")
            if self.model_path.exists() and file_sha256(str(self.model_path)) != self.manifest["model_sha256"]:
                raise StoreError(f"{self.root}: the store was made with another file {self.model_path.name}")
        else:
            if not create:
                raise StoreError(f"{self.root}: no annotation store")
            if not self.model_path.exists():
                raise StoreError(f"UDPipe model not found: {self.model_path}")
            self.manifest = {**want, "model_sha256": file_sha256(str(self.model_path)),
                             "tool_version": tool_version(),
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = mf.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(mf)
        self.window_chars, self.seed, self.parse = int(window_chars), int(seed), bool(parse)
        self._index: dict[str, tuple[Path, int]] | None = None
        self._cache: dict[str, dict] = {}
        self._tool: Udpipe | None = None
        self._out = None

    # -- identity
    def identity(self) -> dict:
        """What a record built from this store depends on (its generator's tools)."""
        m = self.manifest
        return {"tool": m["tool_version"], "model": m["model"], "model_sha256": m["model_sha256"][:16],
                "parse": m["parse"], "window_chars": m["window_chars"], "seed": m["seed"], "format": m["format"],
                "harmonization": HARMONIZATION}

    # -- reading
    def _scan(self) -> dict[str, tuple[Path, int]]:
        if self._index is None:
            idx = {}
            for part in sorted(self.root.glob("part-*.jsonl")):
                with open(part, "rb") as f:
                    pos = 0
                    for line in f:
                        if line.endswith(b"\n") and line.startswith(b'{"doc_id": "'):
                            k = line.index(b'"', 12)
                            idx[line[12:k].decode()] = (part, pos)
                        pos += len(line)
            self._index = idx
        return self._index

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._scan()

    def __len__(self) -> int:
        return len(self._scan())

    def doc_ids(self) -> list[str]:
        return list(self._scan())

    def entry(self, doc_id: str) -> dict | None:
        if doc_id in self._cache:
            return self._cache[doc_id]
        loc = self._scan().get(doc_id)
        if loc is None:
            return None
        if self._out is not None:
            self._out.flush()
        with open(loc[0], "rb") as f:
            f.seek(loc[1])
            e = json.loads(f.readline())
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[doc_id] = e
        return e

    def changed(self, doc: dict) -> bool:
        """The document is in the store, annotated from another text."""
        e = self.entry(doc["id"]) if doc["id"] in self._scan() else None
        return e is not None and e["text_sha1"] != _sha1(doc)

    def _check_text(self, doc: dict, e: dict) -> None:
        if e["text_sha1"] != _sha1(doc):
            raise StoreError(
                f"{self.root}: document {doc['id']} changed since it was annotated (text sha1 "
                f"{e['text_sha1'][:12]}, now {_sha1(doc)[:12]}). Re-annotate the changed documents with "
                "`czech-gen annotate --config C --refresh`, or point `annotation.store` at a new store "
                "for this dataset version.")

    def sentences(self, doc: dict) -> list[tuple[tuple[int, int], dict]] | None:
        """The document's sentences in the ud.sentences format, or None if it is not annotated or
        has no usable sentences. A document whose text changed since it was annotated is an error
        (StoreError, with what to do), never silently unusable."""
        e = self.entry(doc["id"])
        if e is None:
            return None
        self._check_text(doc, e)
        if not e["sentences"]:
            return None
        if "_ud" not in e:
            out = []
            for k, (a, b, toks, mwts) in enumerate(e["sentences"]):
                tokens = [{"form": t[0], "lemma": t[1], "upos": t[2], "xpos": t[3], "feats": harmonize(t[2], _feats(t[4])),
                           "id": i, "head": t[5], "deprel": t[6], "udeprel": t[6].split(":")[0]}
                          for i, t in enumerate(toks, 1)]
                out.append(((a, b), {"id": f"{doc['id']}#{k}", "text": doc["text"][a:b], "tokens": tokens,
                                     "mwt": bool(mwts)}))
            e["_ud"] = out
        return e["_ud"]

    # -- writing
    def tool(self) -> Udpipe:
        if self._tool is None:
            self._tool = Udpipe(self.model_path, self.parse)
        return self._tool

    def annotate_doc(self, doc: dict, tool: Udpipe | None = None) -> dict:
        """The store entry of a document (not written)."""
        return annotate_entry(doc, tool or self.tool(), self.window_chars, self.seed)

    def add(self, entry: dict, part: str | None = None, replace: bool = False) -> None:
        """Append an entry. An entry of a document already in the store is ignored, unless
        `replace` (a refresh): then the new entry is appended and is the one read from now on (the
        last line of a document wins; part files sort by creation time)."""
        if entry["doc_id"] in self._scan() and not replace:
            return
        self._cache.pop(entry["doc_id"], None)
        if self._out is None:
            name = part or f"part-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}.jsonl"
            self._out_path = self.root / name
            self._out = open(self._out_path, "ab")
        pos = self._out.tell()
        self._out.write((json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
                         .replace('{"doc_id":', '{"doc_id": ', 1) + "\n").encode())
        self._index[entry["doc_id"]] = (self._out_path, pos)

    def ensure(self, doc: dict) -> list[tuple[tuple[int, int], dict]] | None:
        """sentences(doc), annotating and storing the document first if it is not in the store."""
        if doc["id"] not in self._scan():
            self.add(self.annotate_doc(doc))
        return self.sentences(doc)

    def close(self) -> None:
        if self._out is not None:
            self._out.close()
            self._out = None


def _sha1(doc: dict) -> str:
    return doc.get("text_sha1") or hashlib.sha1(doc["text"].encode("utf-8")).hexdigest()


def annotate_entry(doc: dict, tool, window_chars: int, seed: int) -> dict:
    w = window(doc, window_chars, seed)
    entry = {"doc_id": doc["id"], "text_sha1": _sha1(doc), "window": list(w) if w else None, "sentences": [],
             "dropped_sentences": 0}
    if w:
        sents, dropped = tool(doc["text"][w[0]:w[1]], w[0])
        entry["sentences"], entry["dropped_sentences"] = sents, dropped
    return entry


# one store object per configuration in a process (samplers and generators share it)
_STORES: dict[tuple, AnnotationStore] = {}


def store_of(conf: dict) -> AnnotationStore:
    """The store of a spec's `annotation` setting: {store: path, model: path (default
    resources/udpipe/czech-pdt-ud-2.5-191206.udpipe under the data root), parse: true,
    window_chars: 6000, seed: 0}."""
    if not isinstance(conf, dict) or not conf.get("store"):
        raise StoreError("the tool route needs `annotation: {store: PATH}` in the task spec")
    key = (str(data_path(conf["store"])), str(data_path(conf.get("model", DEFAULT_MODEL))),
           bool(conf.get("parse", True)), int(conf.get("window_chars", DEFAULT_WINDOW)), int(conf.get("seed", 0)))
    if key not in _STORES:
        _STORES[key] = AnnotationStore(conf["store"], conf.get("model", DEFAULT_MODEL), conf.get("parse", True),
                                       conf.get("window_chars", DEFAULT_WINDOW), conf.get("seed", 0))
    return _STORES[key]


# ----------------------------------------------------------------------------- annotate in advance

# the tool of a worker process, per (model, parse): one process may fill stores of several
# configurations (cmd_annotate with --workers 1 runs the jobs in the calling process)
_WORKER: dict[tuple[str, bool], Udpipe] = {}


def _work(args):
    doc, model, parse, window_chars, seed = args
    key = (str(model), bool(parse))
    if key not in _WORKER:
        _WORKER[key] = Udpipe(model, parse)
    t = time.perf_counter()
    e = annotate_entry(doc, _WORKER[key], window_chars, seed)
    return e, time.perf_counter() - t


def annotate_docs(store: AnnotationStore, docs: list[dict], workers: int = 1, progress=None,
                  refresh: bool = False) -> dict:
    """Annotate the documents that are not in the store yet (in parallel) and append them. A
    document whose text changed since it was stored is an error, or with `refresh` is annotated
    again (the new entry replaces the old). Returns
    statistics: documents, sentences, tokens, dropped sentences, worker seconds, wall seconds and
    tokens per second."""
    changed = [d for d in docs if store.changed(d)]
    if changed and not refresh:
        store._check_text(changed[0], store.entry(changed[0]["id"]))    # raises, with what to do
    todo = [d for d in docs if d["id"] not in store] + changed
    st = Counter(documents_in_store_before=len(store), documents=len(todo), refreshed=len(changed))
    t0 = time.perf_counter()
    jobs = ((d, str(store.model_path), store.parse, store.window_chars, store.seed) for d in todo)
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)
        it = pool.imap(_work, jobs, chunksize=4)
    else:
        pool, it = None, map(_work, jobs)
    try:
        for k, (e, sec) in enumerate(it, 1):
            store.add(e, replace=refresh)
            st["sentences"] += len(e["sentences"])
            st["tokens"] += sum(len(s[2]) for s in e["sentences"])
            st["window_chars"] += (e["window"][1] - e["window"][0]) if e["window"] else 0
            st["dropped_sentences"] += e["dropped_sentences"]
            st["no_window"] += e["window"] is None
            st["worker_seconds"] += sec
            if progress and k % 200 == 0:
                progress(k, len(todo), dict(st))
    finally:
        store.close()
        if pool is not None:
            pool.close()
            pool.join()
    out = dict(st)
    out["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out["worker_seconds"] = round(out.get("worker_seconds", 0.0), 1)
    out["tokens_per_second"] = round(out.get("tokens", 0) / out["wall_seconds"]) if out["wall_seconds"] else None
    out["tokens_per_worker_second"] = round(out.get("tokens", 0) / out["worker_seconds"]) if out["worker_seconds"] else None
    return out
