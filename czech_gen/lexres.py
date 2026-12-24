"""Lexical resources (#127, scope 5): MorfFlex CZ 2.0, DeriNet 2.3 and the Czech Wiktionary dump.

The files live under the data root (`$CZECH_CORPUS_DATA/resources/<name>/`), never in the
repository. `czech-gen resources fetch` downloads what is missing and writes
`resources/<name>/manifest.json` (url, handle, version, licence, file names, sizes, sha256, date);
`czech-gen resources verify` recomputes the sha256 of every file against its manifest.

* **morfflex**: the MorphoDiTa Czech models 220710 (MorfFlex CZ 2.0 + PDT-C 1.0). Only the
  dictionary `czech-morfflex2.0-220710.dict` is used (lemma + PDT tag <-> form, with variant
  marks); `MorfFlex` wraps it (ufal.morphodita, the `morph` extra).
* **derinet**: DeriNet 2.3, one TSV line per lemma (parent, relation type, semantic label, corpus
  count). `derinet_index()` reads it once and caches a compact index (lemma -> nodes, nodes ->
  parent and children) as a pickle under `generation/cache/`.
* **wiktionary**: the latest cswiktionary pages-articles dump (no loader yet: it is fetched for the
  lexical tasks of #127 that need definitions, senses and relations).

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
        "title": "Czech Wiktionary, pages-articles dump",
        "version": "latest (dump date in the manifest)",
        "handle": "https://dumps.wikimedia.org/cswiktionary/",
        "url": "https://dumps.wikimedia.org/cswiktionary/latest/cswiktionary-latest-pages-articles.xml.bz2",
        "file": "cswiktionary-latest-pages-articles.xml.bz2",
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


def fetch(names=None, log=print) -> dict:
    """Download the missing resources and (re)write their manifests. Existing files are kept."""
    out = {}
    for name in names or RESOURCES:
        spec = RESOURCES[name]
        d = res_dir(name)
        d.mkdir(parents=True, exist_ok=True)
        main = d / spec["file"]
        info = {}
        if not main.exists():
            log(f"{name}: downloading {spec['url']}")
            info = _download(spec["url"], main)
        old = manifest(name) or {}
        if not info.get("last_modified") and not old.get("last_modified"):
            info = {"last_modified": _last_modified(spec["url"])}
        files = [spec["file"]]
        if spec.get("unpack"):
            with zipfile.ZipFile(main) as z:
                for m in spec["unpack"]:
                    if not (d / m).exists():
                        z.extract(m, d)
            files += spec["unpack"]
        man = {"name": name, **{k: spec[k] for k in ("title", "version", "handle", "url", "licence")},
               "downloaded": old.get("downloaded") or time.strftime("%Y-%m-%d", time.gmtime(main.stat().st_mtime)),
               "last_modified": info.get("last_modified") or old.get("last_modified"),
               "files": {f: {"bytes": (d / f).stat().st_size, "sha256": sha256(d / f)} for f in files}}
        (d / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
        out[name] = man
        log(f"{name}: {len(files)} file(s), manifest written")
    return out


def verify(names=None) -> dict[str, list[str]]:
    """name -> problems (missing manifest or file, sha256 mismatch)."""
    out = {}
    for name in names or RESOURCES:
        man, probs = manifest(name), []
        if man is None:
            probs.append("no manifest (run `czech-gen resources fetch`)")
        else:
            for f, meta in man["files"].items():
                p = res_dir(name) / f
                if not p.exists():
                    probs.append(f"missing {f}")
                elif sha256(p) != meta["sha256"]:
                    probs.append(f"sha256 mismatch: {f}")
        out[name] = probs
    return out


def provenance(name: str) -> str:
    """'<title> (<version>), sha256 <first 12 hex digits of the main file>' for record tools."""
    man = manifest(name)
    if man is None:
        return f"{RESOURCES[name]['title']} (not installed)"
    main = RESOURCES[name]["unpack"][0] if RESOURCES[name].get("unpack") else RESOURCES[name]["file"]
    return f"{man['title']}, sha256 {man['files'][main]['sha256'][:12]}"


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


@lru_cache(maxsize=None)
def derinet_index() -> dict:
    """The DeriNet index, cached as a pickle under generation/cache/ (keyed by the TSV's sha256
    recorded in the manifest, so a new release rebuilds it)."""
    man = manifest("derinet")
    key = (man["files"][RESOURCES["derinet"]["file"]]["sha256"][:16] if man else "nomanifest")
    cache = CACHE_DIR / f"derinet-index-{key}.pkl.gz"
    if cache.exists():
        with gzip.open(cache, "rb") as f:
            return pickle.load(f)
    idx = build_derinet_index()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".part")
    with gzip.open(tmp, "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    return idx


def derinet_available() -> bool:
    return (res_dir("derinet") / RESOURCES["derinet"]["file"]).exists()
