"""The benchmark exclusion manifest (benchmark/<version>/exclusions.json, written by #4).

Training generation must not use, as main input or as any auxiliary context (candidate,
distractor, demonstration ...), a document of an excluded split, of an excluded source (any
split), a listed document, or any document of a listed split component.

Extra benchmark exclusions (#142): `benchmark/extra_exclusions.yaml` registers further manifests
(documents and split components of later benchmarks, e.g. teacher-routes-0.1) with their sha256.
They are always applied, on top of the main manifest: by every run (`with_extra`, checked in
`reason`; an evaluation run of a registered benchmark itself, `evaluates_benchmarks`, is exempt
from that benchmark's own manifest only) and by every export (`extra_exclusion_problem`, any source of a record, by document id
or split unit, across dataset versions). A registered manifest that is missing or changed fails
closed.

`Exclusions.load` fails closed: the manifest must exclude the test split and WMT, and it must
agree with the benchmark manifest next to it (benchmark and dataset version, every case document
excluded, the recorded document and component counts); the pool then checks the dataset build.
Smoke runs may instead use an explicit fixture (`Exclusions.fixture`); a production run may not
(run.py).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRA_REGISTRY = REPO_ROOT / "benchmark" / "extra_exclusions.yaml"
REQUIRED = ("benchmark_version", "dataset_version", "splits", "sources", "components", "documents")
REQUIRED_SOURCES = ("wmt",)
LIST_FIELDS = ("splits", "sources", "components", "documents", "non_test_documents")          # benchmark-only sources: never training material


class ExclusionError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Exclusions:
    dataset_version: str
    splits: frozenset
    sources: frozenset
    components: frozenset
    documents: frozenset
    origin: str                        # the manifest path, or "fixture"
    sha256: str                        # of the manifest file (fixture: of its canonical JSON)
    benchmark_version: str | None = None
    dataset_build_sha256: str | None = None   # from the benchmark manifest next to the exclusions
    fixture_only: bool = False         # an explicit test fixture (allowed only in smoke runs)
    # exclusions carried to a later dataset version (czech_corpus build, base_version): the
    # components of the version the benchmark was built from; a carried document records its
    # component there (``base.component``)
    base_components: frozenset = frozenset()
    base_sha256: str | None = None     # sha256 of the original manifest these were carried from
    projected: bool = False            # carried to a later version: SourcePool checks it is complete
    extra: dict = field(default_factory=dict, compare=False)
    extra_documents: frozenset = frozenset()     # registered extra manifests (load_extra)
    extra_components: frozenset = frozenset()   # split units (components without base:)

    @classmethod
    def load(cls, path: str | Path) -> "Exclusions":
        path = Path(path)
        if not path.exists():
            raise ExclusionError(f"exclusion manifest {path} not found; production generation needs the "
                                 "definitive manifest of the benchmark (#4)")
        data = json.loads(path.read_text(encoding="utf-8"))
        if "projected_from" in data:
            return cls._load_projected(path, data)
        missing = [k for k in REQUIRED if k not in data]
        if missing:
            raise ExclusionError(f"{path}: missing {missing}")
        for k in LIST_FIELDS:
            v = data.get(k, [])
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise ExclusionError(f"{path}: {k} must be a list of non-empty strings")
        if "test" not in data["splits"]:
            raise ExclusionError(f"{path}: the test split is not excluded")
        missing_src = [s for s in REQUIRED_SOURCES if s not in data["sources"]]
        if missing_src:
            raise ExclusionError(f"{path}: benchmark-only sources {missing_src} are not excluded")
        build_sha = cls._check_manifest(path, data)
        return cls(dataset_version=data["dataset_version"], splits=frozenset(data["splits"]),
                   sources=frozenset(data["sources"]), components=frozenset(data["components"]),
                   documents=frozenset(data["documents"]) | frozenset(data.get("non_test_documents", [])),
                   origin=str(path), sha256=file_sha256(path),
                   benchmark_version=data.get("benchmark_version"), dataset_build_sha256=build_sha)

    @classmethod
    def _load_projected(cls, path: Path, data: dict) -> "Exclusions":
        """Exclusions carried to a later dataset version (``dataset/<v>/exclusions/<bench>.json``,
        committed under ``splits/<v>/``). The original manifest must exist unchanged (its sha256)
        and pass its own checks; the carried one must exclude at least everything it does, and
        names the build it was computed for (``dataset_build_sha256``, checked by the pool)."""
        src = data["projected_from"]
        base_path = REPO_ROOT / src["path"]
        if not base_path.exists():
            raise ExclusionError(f"{path}: the original exclusions {base_path} are missing")
        if file_sha256(base_path) != src.get("sha256"):
            raise ExclusionError(f"{path}: {base_path} changed since the exclusions were carried over")
        base = cls.load(base_path)
        if src.get("dataset_version") != base.dataset_version:
            raise ExclusionError(f"{path}: carried from {src.get('dataset_version')}, the original is for "
                                 f"{base.dataset_version}")
        for k in ("splits", "sources", "documents", "components", "dataset_build_sha256", "dataset_version"):
            if k not in data:
                raise ExclusionError(f"{path}: missing {k}")
        for k in LIST_FIELDS:
            v = data.get(k, [])
            if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
                raise ExclusionError(f"{path}: {k} must be a list of non-empty strings")
        docs = frozenset(data["documents"]) | frozenset(data.get("non_test_documents", []))
        if not base.splits <= set(data["splits"]) or not base.sources <= set(data["sources"]) \
                or not base.documents <= docs or set(data.get("base_components", [])) != base.components:
            raise ExclusionError(f"{path}: excludes less than the original {base_path}")
        return cls(dataset_version=data["dataset_version"], splits=frozenset(data["splits"]),
                   sources=frozenset(data["sources"]), components=frozenset(data["components"]),
                   documents=docs, origin=str(path), sha256=file_sha256(path),
                   benchmark_version=data.get("benchmark_version"),
                   dataset_build_sha256=data["dataset_build_sha256"], base_components=base.components,
                   base_sha256=base.sha256, projected=True)

    @staticmethod
    def _check_manifest(path: Path, data: dict) -> str:
        """The benchmark manifest next to the exclusions must exist and agree with them: same
        benchmark and dataset version, every document of every case excluded, and the document and
        component counts it records. Returns the dataset build hash it records."""
        mpath = path.parent / "manifest.json"
        if not mpath.exists():
            raise ExclusionError(f"{mpath} not found: cannot check the exclusions against the benchmark")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for k in ("benchmark_version", "dataset_version"):
            if m.get(k) != data.get(k):
                raise ExclusionError(f"{path}: {k} {data.get(k)!r} differs from the manifest's {m.get(k)!r}")
        if not m.get("dataset_build_sha256"):
            raise ExclusionError(f"{mpath}: no dataset_build_sha256")
        listed = set(data["documents"]) | set(data.get("non_test_documents", []))
        used = {d for c in m.get("cases", []) for d in c.get("documents", [])}
        if not used:
            raise ExclusionError(f"{mpath}: no case documents to check the exclusions against")
        if used - listed:
            raise ExclusionError(f"{path}: {len(used - listed)} benchmark documents are not excluded, e.g. "
                                 f"{sorted(used - listed)[:3]}")
        counts = m.get("counts") or {}
        if counts.get("documents") != len(set(data["documents"])) or \
                counts.get("components") != len(set(data["components"])):
            raise ExclusionError(f"{path}: {len(set(data['documents']))} documents / {len(set(data['components']))} "
                                 f"components, the manifest counts {counts.get('documents')} / {counts.get('components')}")
        return m["dataset_build_sha256"]

    @classmethod
    def fixture(cls, dataset_version: str, splits=("test",), sources=(), components=(), documents=()) -> "Exclusions":
        """Explicit exclusions for smoke tests (never production)."""
        for name, v in (("splits", splits), ("sources", sources), ("components", components), ("documents", documents)):
            if isinstance(v, str) or not all(isinstance(x, str) and x for x in v):
                raise ExclusionError(f"exclusions_fixture: {name} must be a list of non-empty strings")
        canon = json.dumps({"dataset_version": dataset_version, "splits": sorted(splits), "sources": sorted(sources),
                            "components": sorted(components), "documents": sorted(documents)}, sort_keys=True)
        return cls(dataset_version=dataset_version, splits=frozenset(splits), sources=frozenset(sources),
                   components=frozenset(components), documents=frozenset(documents), origin="fixture",
                   sha256=hashlib.sha256(canon.encode()).hexdigest(), fixture_only=True)

    def reason(self, doc: dict) -> str | None:
        """Why the document may not be used for training generation, or None if it may."""
        if doc.get("split") is None or doc.get("component") is None:
            return "no_split_or_component"          # fail closed: provenance unknown
        if doc["split"] in self.splits:
            return f"split:{doc['split']}"
        if doc.get("source") in self.sources:
            return f"source:{doc['source']}"
        if doc.get("id") in self.documents:
            return "document"
        if doc["component"] in self.components:
            return "component"
        if self.base_components and (doc.get("base") or {}).get("component") in self.base_components:
            return "base_component"
        if doc.get("id") in self.extra_documents or _unit(doc["component"]) in self.extra_components \
                or _unit((doc.get("base") or {}).get("component")) in self.extra_components:
            return "extra_benchmark"
        return None

    def with_extra(self, registry: str | Path | None = None, exempt: tuple[str, ...] = ()) -> "Exclusions":
        """These exclusions plus every registered extra manifest (all dataset versions: document
        ids are stable, components are compared as split units). `exempt`: benchmark versions
        whose own documents an evaluation run of that benchmark reads (run config
        `evaluates_benchmarks`, only with purpose heldout_evaluation; run.load_exclusions)."""
        ex = load_extra(str(registry or EXTRA_REGISTRY), tuple(sorted(exempt)))
        return replace(self, extra_documents=ex["documents"], extra_components=ex["components"],
                       extra={**self.extra, "extra_manifests": ex["manifests"],
                              **({"exempt_benchmarks": sorted(exempt)} if exempt else {})})

    def summary(self) -> dict:
        return {"origin": self.origin, "sha256": self.sha256, "fixture": self.fixture_only,
                **({"extra_manifests": self.extra["extra_manifests"]} if self.extra.get("extra_manifests") else {}),
                "benchmark_version": self.benchmark_version, "dataset_version": self.dataset_version,
                "dataset_build_sha256": self.dataset_build_sha256,
                "counts": {"splits": sorted(self.splits), "sources": sorted(self.sources),
                           "components": len(self.components), "documents": len(self.documents)}}


def _unit(component: str | None) -> str | None:
    return component.removeprefix("base:") if component else None


@lru_cache(maxsize=8)
def load_extra(registry: str, exempt: tuple[str, ...] = ()) -> dict:
    """The registered extra exclusion manifests: {documents, components (split units), manifests:
    [{path, sha256, benchmark_version, documents, components}]}. A registered manifest that is
    missing or whose sha256 differs is an error (fail closed). Manifests of the `exempt`
    benchmark versions are checked like the others but not applied (listed with exempt: true)."""
    import yaml

    reg = Path(registry)
    if not reg.exists():
        return {"documents": frozenset(), "components": frozenset(), "manifests": []}
    docs, comps, info = set(), set(), []
    for e in (yaml.safe_load(reg.read_text(encoding="utf-8")) or {}).get("manifests") or []:
        path = REPO_ROOT / e["path"]
        if not path.exists():
            raise ExclusionError(f"{reg}: registered exclusions {path} are missing")
        sha = file_sha256(path)
        if sha != e.get("sha256"):
            raise ExclusionError(f"{reg}: {path} changed (sha256 {sha[:12]}, registered {str(e.get('sha256'))[:12]})")
        data = json.loads(path.read_text(encoding="utf-8"))
        d, c = set(data.get("documents") or []), {_unit(x) for x in data.get("components") or []}
        if not d and not c:
            raise ExclusionError(f"{path}: no documents or components")
        if data.get("benchmark_version") in exempt:
            info.append({"path": e["path"], "sha256": sha, "benchmark_version": data.get("benchmark_version"),
                         "documents": len(d), "components": len(c), "exempt": True})
            continue
        docs |= d
        comps |= c
        info.append({"path": e["path"], "sha256": sha, "benchmark_version": data.get("benchmark_version"),
                     "documents": len(d), "components": len(c)})
    return {"documents": frozenset(docs), "components": frozenset(comps), "manifests": info}


def extra_exclusion_problem(rec: dict, registry: str | Path | None = None) -> str | None:
    """Why a record may not be training data under the registered extra exclusions: any source
    (input, candidate, distractor, context ...) that is a listed document or in a listed unit."""
    ex = load_extra(str(registry or EXTRA_REGISTRY))
    if not ex["manifests"]:
        return None
    for s in rec.get("sources") or []:
        if s.get("doc_id") in ex["documents"] or _unit(s.get("component")) in ex["components"]:
            return "extra_benchmark_excluded"
    return None
