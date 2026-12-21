"""The benchmark exclusion manifest (benchmark/<version>/exclusions.json, written by #4).

Training generation must not use, as main input or as any auxiliary context (candidate,
distractor, demonstration ...), a document of an excluded split, of an excluded source (any
split), a listed document, or any document of a listed split component.

Production runs load the definitive manifest with `Exclusions.load` and fail closed: a missing
manifest, another dataset version or another dataset build is an error, and so is a manifest
that does not exclude the test split. Smoke tests may build an explicit fixture
(`Exclusions.fixture`); records made with it are marked `mode: smoke` and cannot be exported as
production data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("dataset_version", "splits", "sources", "components", "documents")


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
    mode: str = "production"           # production | smoke
    extra: dict = field(default_factory=dict, compare=False)

    @classmethod
    def load(cls, path: str | Path) -> "Exclusions":
        path = Path(path)
        if not path.exists():
            raise ExclusionError(f"exclusion manifest {path} not found; production generation needs the "
                                 "definitive manifest of the benchmark (#4)")
        data = json.loads(path.read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED if k not in data]
        if missing:
            raise ExclusionError(f"{path}: missing {missing}")
        if "test" not in data["splits"]:
            raise ExclusionError(f"{path}: the test split is not excluded")
        build_sha = None
        manifest = path.parent / "manifest.json"
        if manifest.exists():
            build_sha = json.loads(manifest.read_text(encoding="utf-8")).get("dataset_build_sha256")
        return cls(dataset_version=data["dataset_version"], splits=frozenset(data["splits"]),
                   sources=frozenset(data["sources"]), components=frozenset(data["components"]),
                   documents=frozenset(data["documents"]) | frozenset(data.get("non_test_documents", [])),
                   origin=str(path), sha256=file_sha256(path),
                   benchmark_version=data.get("benchmark_version"), dataset_build_sha256=build_sha)

    @classmethod
    def fixture(cls, dataset_version: str, splits=("test",), sources=(), components=(), documents=()) -> "Exclusions":
        """Explicit exclusions for smoke tests (never production)."""
        canon = json.dumps({"dataset_version": dataset_version, "splits": sorted(splits), "sources": sorted(sources),
                            "components": sorted(components), "documents": sorted(documents)}, sort_keys=True)
        return cls(dataset_version=dataset_version, splits=frozenset(splits), sources=frozenset(sources),
                   components=frozenset(components), documents=frozenset(documents), origin="fixture",
                   sha256=hashlib.sha256(canon.encode()).hexdigest(), mode="smoke")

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
        return None

    def summary(self) -> dict:
        return {"origin": self.origin, "sha256": self.sha256, "mode": self.mode,
                "benchmark_version": self.benchmark_version, "dataset_version": self.dataset_version,
                "dataset_build_sha256": self.dataset_build_sha256,
                "counts": {"splits": sorted(self.splits), "sources": sorted(self.sources),
                           "components": len(self.components), "documents": len(self.documents)}}
