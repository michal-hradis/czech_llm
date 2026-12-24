"""Lexical resources (#127, scope 5): MorfFlex CZ 2.0, DeriNet 2.3 and the Czech Wiktionary dump.

The files live under the data root (`$CZECH_CORPUS_DATA/resources/<name>/`), never in the
repository. `czech-gen resources fetch` downloads what is missing and, on the first install,
writes `resources/<name>/manifest.json` (url, handle, version, licence, file names, sizes, sha256, date);
`czech-gen resources verify` recomputes the sha256 of every file against its manifest.

* **morfflex**: the MorphoDiTa Czech models 220710 (MorfFlex CZ 2.0 + PDT-C 1.0). Only the
  dictionary `czech-morfflex2.0-220710.dict` is used (lemma + PDT tag <-> form, with variant
  marks); `MorfFlex` wraps it (ufal.morphodita, the `morph` extra).
* **derinet**: DeriNet 2.3, one TSV line per lemma (parent, relation type, semantic label, corpus
  count). `derinet_index()` reads it once and caches a compact index (lemma -> nodes, nodes ->
  parent and children) as a pickle under `generation/cache/`.
* **wiktionary**: the cswiktionary pages-articles dump of 2026-12-01, pinned (no loader yet: it is
  fetched for the lexical tasks of #127 that need definitions, senses and relations).

**Integrity.** `fetch` writes a manifest only on the first install of a resource; afterwards it
checks the files against the manifest and fails on any difference (never rebaselining silently);
an intentional replacement is `fetch --rebaseline NAME`. Every process checks a resource file
against its manifest once before using it (`checked`: MorfFlex before loading the dictionary,
DeriNet before using or building the index cache), and the DeriNet cache records the TSV's
sha256, so a cache of another file is rebuilt.

Licences: MorfFlex and DeriNet are CC BY-NC-SA, Wiktionary CC BY-SA. Generated annotations and
targets do not inherit the licence of a resource (project decision); the resource name, version
and sha256 are recorded with every record that uses it (provenance).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import time
import zipfile
from functools import lru_cache
from pathlib import Path

from czech_corpus.utils import DATA_ROOT

RES_DIR = DATA_ROOT / "resources"
CACHE_DIR = DATA_ROOT / "generation" / "cache"
UA = "czech-llm-resources/1.0 (academic research)"

RESOURCES = {
    "morfflex": {
        "title": "Czech Models (MorfFlex CZ 2.0 + PDT-C 1.0) for MorphoDiTa 220710",
        "version": "MorfFlex CZ 2.0, models 220710",
        "handle": "http://hdl.handle.net/11234/1-4794",
        "url": "https://lindat.mff.cuni.cz/repository/bitstreams/482149a8-59c7-477d-805b-0826c63b66df/download",
        "file": "czech-morfflex2.0-pdtc1.0-220710.zip",
        "unpack": ["czech-morfflex2.0-pdtc1.0-220710/czech-morfflex2.0-220710.dict",
                   "czech-morfflex2.0-pdtc1.0-220710/README", "czech-morfflex2.0-pdtc1.0-220710/LICENSE"],
        "licence": "CC BY-NC-SA 4.0",
    },
    "derinet": {
        "title": "DeriNet 2.3",
        "version": "2.3 (2025-01-29)",
        "handle": "http://hdl.handle.net/11234/1-5846",
        "url": "https://lindat.mff.cuni.cz/repository/bitstreams/6fa2bce5-51cd-42a9-ba70-cb640542cd13/download",
        "file": "derinet-2-3.tsv",
        "licence": "CC BY-NC-SA (the repository page lists 3.0 and 4.0)",
    },
    "wiktionary": {
        "title": "Czech Wiktionary, pages-articles dump 2026-12-01",
        "version": "20261201",
        "handle": "https://dumps.wikimedia.org/cswiktionary/20261201/",
        # a dated snapshot (Wikimedia keeps dated dumps only for some months: an archived copy
        # is the installed file with its manifest)
        "url": "https://dumps.wikimedia.org/cswiktionary/20261201/cswiktionary-20261201-pages-articles.xml.bz2",
        "file": "cswiktionary-20261201-pages-articles.xml.bz2",
        "licence": "CC BY-SA 4.0 (texts; GFDL dual licence)",
    },
}
MORFFLEX_DICT = "czech-morfflex2.0-pdtc1.0-220710/czech-morfflex2.0-220710.dict"


def res_dir(name: str) -> Path:
    return RES_DIR / name


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(name: str) -> dict | None:
    p = res_dir(name) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def _download(url: str, dest: Path) -> dict:
    import requests

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=60) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            raise SystemExit(f"{url} answered with a web page (a licence form or a login?): download it by hand "
                             f"into {dest} and run `czech-gen resources fetch` again")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        last = r.headers.get("Last-Modified")
    tmp.replace(dest)
    return {"last_modified": last}


def _last_modified(url: str) -> str | None:
    import requests

    try:
        return requests.head(url, headers={"User-Agent": UA}, allow_redirects=True, timeout=30).headers.get("Last-Modified")
    except requests.RequestException:
        return None


class ResourceError(RuntimeError):
    """A resource file is missing, or differs from its manifest."""


def _files(name: str) -> list[str]:
    spec = RESOURCES[name]
    return [spec["file"]] + list(spec.get("unpack") or [])


def _check(name: str, man: dict, files=None) -> list[str]:
    probs = []
    for f in files or man["files"]:
        meta = man["files"].get(f)
        p = res_dir(name) / f
        if meta is None:
            probs.append(f"{f} is not in the manifest")
        elif not p.exists():
            probs.append(f"missing {f}")
        elif p.stat().st_size != meta["bytes"] or sha256(p) != meta["sha256"]:
            probs.append(f"sha256 mismatch: {f}")
    return probs


def _manifest_of(name: str, old: dict, info: dict) -> dict:
    spec, d = RESOURCES[name], res_dir(name)
    main = d / spec["file"]
    return {"name": name, **{k: spec[k] for k in ("title", "version", "handle", "url", "licence")},
            "downloaded": old.get("downloaded") or time.strftime("%Y-%m-%d", time.gmtime(main.stat().st_mtime)),
            "last_modified": info.get("last_modified") or old.get("last_modified"),
            "files": {f: {"bytes": (d / f).stat().st_size, "sha256": sha256(d / f)} for f in _files(name)}}


def fetch(names=None, log=print, rebaseline: bool = False) -> dict:
    """Install the missing resources and check the installed ones against their manifests.

    * no manifest: download what is missing (unpack archives) and write the manifest (a first
      install, also of files put there by hand);
    * a manifest: download / unpack only missing files, then check every file against the
      manifest; a mismatch raises ResourceError and the manifest is never rewritten silently.
    * rebaseline=True (`czech-gen resources fetch --rebaseline NAME`): an intentional replacement,
      the manifest is rewritten from the files as they are now (the old one is kept as
      manifest.<date>.json)."""
    out = {}
    for name in names or RESOURCES:
        spec = RESOURCES[name]
        d = res_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        main = d / spec["file"]
        old = manifest(name)
        info = {}
        if not main.exists():
            log(f"{name}: downloading {spec['url']}")
            info = _download(spec["url"], main)
        for m in spec.get("unpack") or []:
            if not (d / m).exists():
                with zipfile.ZipFile(main) as z:
                    z.extract(m, d)
        if old is not None and not rebaseline:
            probs = _check(name, old, _files(name))
            if probs:
                raise ResourceError(f"{name}: the files differ from {d / 'manifest.json'}: {'; '.join(probs)} "
                                    f"(restore them, or replace on purpose with --rebaseline {name})")
            out[name] = old
            log(f"{name}: {len(old['files'])} file(s) match the manifest")
            continue
        if old is not None:
            (d / f"manifest.{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(old, ensure_ascii=False, indent=1) + "\n")
        if not info.get("last_modified") and not (old or {}).get("last_modified"):
            info = {"last_modified": _last_modified(spec["url"])}
        man = _manifest_of(name, {} if rebaseline else (old or {}), info)
        (d / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
        out[name] = man
        log(f"{name}: {len(man['files'])} file(s), manifest {'rebaselined' if old else 'written'}")
    return out


def verify(names=None) -> dict[str, list[str]]:
    """name -> problems (missing manifest or file, size or sha256 mismatch)."""
    out = {}
    for name in names or RESOURCES:
        man = manifest(name)
        out[name] = ["no manifest (run `czech-gen resources fetch`)"] if man is None else _check(name, man)
    return out


_CHECKED: dict = {}


def checked(name: str, path: Path) -> str:
    """The sha256 of a resource file, verified against the resource's manifest once per process
    (before a cache built from it is used or a target generated); ResourceError otherwise."""
    path = Path(path)
    key = (str(RES_DIR), name, str(path))
    if key not in _CHECKED:
        man = manifest(name)
        if man is None:
            raise ResourceError(f"{name}: no manifest (run `czech-gen resources fetch {name}`)")
        try:
            rel = path.relative_to(res_dir(name)).as_posix()
        except ValueError:
            raise ResourceError(f"{name}: {path} is not a file of the installed resource") from None
        probs = _check(name, man, [rel])
        if probs:
            raise ResourceError(f"{name}: {'; '.join(probs)} (czech-gen resources verify {name})")
        _CHECKED[key] = man["files"][rel]["sha256"]
    return _CHECKED[key]


def provenance(name: str) -> str:
    """'<title> (<version>), sha256 <first 12 hex digits of the main file>' for record tools."""
    man = manifest(name)
    if man is None:
        return f"{RESOURCES[name]['title']} (not installed)"
    main = RESOURCES[name]["unpack"][0] if RESOURCES[name].get("unpack") else RESOURCES[name]["file"]
    return f"{man['title']}, sha256 {checked(name, res_dir(name) / main)[:12]}"


# ============================================================================ MorfFlex

# PDT positional tag positions (0-based): POS, SubPOS, gender, number, case, possessor's gender,
# possessor's number, person, tense, degree, negation, voice, reserve, reserve, variant
POS, SUB, GENDER, NUMBER, CASE, PERSON, TENSE, DEGREE, NEG, VOICE, VAR = 0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14
# variant marks: "-" the basic form, "1" a less frequent standard variant; 2-9 rare, archaic,
# colloquial or special forms (never used)
STANDARD_VARIANTS = ("-", "1")


class MorfFlex:
    """Lemma + tag pattern -> forms, and form -> analyses, from the MorfFlex dictionary
    (no guesser: unknown words have no analysis)."""

    def __init__(self, path: Path | str | None = None):
        from ufal.morphodita import Morpho

        self.path = Path(path) if path else res_dir("morfflex") / MORFFLEX_DICT
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} (run `czech-gen resources fetch morfflex`)")
        # the installed dictionary must be the one its manifest (and so every record) names
        self.sha256 = checked("morfflex", self.path) if path is None else sha256(self.path)
        self.m = Morpho.load(str(self.path))
        if self.m is None:
            raise RuntimeError(f"cannot load {self.path}")

    def analyze(self, form: str) -> list[tuple[str, str]]:
        from ufal.morphodita import TaggedLemmas

        out = TaggedLemmas()
        if self.m.analyze(form, self.m.NO_GUESSER, out) < 0:
            return []
        return [(a.lemma, a.tag) for a in out]

    def generate(self, lemma: str, pattern: str) -> list[tuple[str, str]]:
        """(form, tag) of the lemma whose tag matches the pattern ('?' = any value)."""
        from ufal.morphodita import TaggedLemmasForms

        out = TaggedLemmasForms()
        self.m.generate(lemma, pattern, self.m.NO_GUESSER, out)
        return [(f.form, f.tag) for tl in out if tl.lemma == lemma for f in tl.forms]

    def raw(self, lemma: str) -> str:
        """The lemma without its technical suffixes (pes_^(zvíře) -> pes; also -1 homonym numbers)."""
        return self.m.rawLemma(lemma)


@lru_cache(maxsize=None)
def morfflex() -> MorfFlex:
    return MorfFlex()


def morfflex_available() -> bool:
    return (res_dir("morfflex") / MORFFLEX_DICT).exists()


# ============================================================================ DeriNet

def _derinet_rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = line.rstrip("\n").split("\t")
            yield c


def _count(misc: str) -> int:
    try:
        return int(json.loads(misc).get("corpus_stats", {}).get("absolute_count") or 0)
    except (ValueError, AttributeError):
        return 0


def build_derinet_index(path: Path | None = None) -> dict:
    """Compact DeriNet index: nodes[i] = (lemma, pos, gender, animacy, count, parent index or -1,
    relation, semantic label), children[i] = [indices], by_lemma[lemma] = [indices]. Only
    derivation and conversion edges (no compounding or variant links) are kept as parent links."""
    path = path or res_dir("derinet") / RESOURCES["derinet"]["file"]
    ids, rows = {}, []
    for c in _derinet_rows(path):
        ids[c[0]] = len(rows)
        feats = dict(kv.split("=", 1) for kv in c[4].split("&") if "=" in kv)
        rel = dict(kv.split("=", 1) for kv in c[7].split("&") if "=" in kv) if c[7] else {}
        rows.append((c[2], c[3], feats.get("Gender", ""), feats.get("Animacy", ""), _count(c[9]) if len(c) > 9 else 0,
                     c[6], rel.get("Type", ""), rel.get("SemanticLabel", "")))
    nodes, children, by_lemma = [], [[] for _ in rows], {}
    for i, (lemma, pos, g, a, n, parent, typ, label) in enumerate(rows):
        p = ids.get(parent, -1) if parent and typ in ("Derivation", "Conversion") else -1
        nodes.append((lemma, pos, g, a, n, p, typ if p >= 0 else "", label if p >= 0 else ""))
        if p >= 0:
            children[p].append(i)
        by_lemma.setdefault(lemma, []).append(i)
    return {"nodes": nodes, "children": children, "by_lemma": by_lemma}


INDEX_FORMAT = 1


def _load_cache(cache: Path, want: str) -> dict | None:
    try:
        with gzip.open(cache, "rb") as f:
            obj = pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError):
        return None                         # truncated or corrupted: rebuilt
    if not isinstance(obj, dict) or obj.get("source_sha256") != want or obj.get("format") != INDEX_FORMAT:
        return None                         # built from another file or by another version: rebuilt
    return obj["index"]


@lru_cache(maxsize=None)
def derinet_index() -> dict:
    """The DeriNet index. The TSV is first checked against its manifest (ResourceError if it
    differs); the index is cached as a pickle under generation/cache/ that records the TSV's
    sha256 and the index format, and a cache built from anything else is rebuilt."""
    path = res_dir("derinet") / RESOURCES["derinet"]["file"]
    want = checked("derinet", path)
    cache = CACHE_DIR / f"derinet-index-{want[:16]}-f{INDEX_FORMAT}.pkl.gz"
    if cache.exists():
        idx = _load_cache(cache, want)
        if idx is not None:
            return idx
    idx = build_derinet_index(path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".part")
    with gzip.open(tmp, "wb") as f:
        pickle.dump({"source_sha256": want, "format": INDEX_FORMAT, "index": idx}, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    return idx


def derinet_available() -> bool:
    return (res_dir("derinet") / RESOURCES["derinet"]["file"]).exists()
