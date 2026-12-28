"""SourcePool: the only way generation code gets documents.

Every document is checked against the exclusions when the pool is built; an excluded document
is never stored, so a sampler cannot use it as main input, candidate, distractor or
demonstration. `get()` of an excluded or unknown id raises. Records are checked again at
validation (`validate.check_sources`), so a sampler that bypassed the pool is caught.

The pool reads only the configured splits (default: train). The test split is never read.

**Resource documents** (`add_resource_documents`, run config `resource_documents: [name]`): texts
of a lexical resource made into documents (e.g. the Czech Wiktionary entries of
czech_gen.wiktionary, whose usage examples are the contexts of lex.word_sense). They pass the
exclusions and the split selection like dataset documents (a resource assigns its own splits),
are returned by `get()` and count for `in`, but never by `docs()` or `len()` and only by an
`eligible()` selection that names their source explicitly (`select: {source: [wiktionary]}`), so
no other task samples them, also not as distractors or demonstrations. Every resource document
must carry its provenance (licence with `redistribution`, `resource` name and sha256 of the
resource file, `text_sha1` of its text) and pass the resource's own check (RESOURCE_CHECKS: for
Wiktionary, the split and component recomputed from the title, so a held-out title group cannot
be relabelled train); a document that fails is an error, not a silent drop.
"""

from __future__ import annotations

import gzip
import re
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from czech_corpus.utils import DATASET_DIR

from .exclusions import ExclusionError, Exclusions, file_sha256


def _sha1(text: str) -> str:
    from .schema import text_sha1
    return text_sha1(text)

ALLOWED_SPLITS = ("train", "validation")
REDISTRIBUTION = ("allowed", "noncommercial", "restricted", "unknown")      # license.redistribution classes


class ExcludedDocument(KeyError):
    pass


# Document flags of tasks/resources.yaml (`requires_flags`). Approximations are documented in
# docs/generation.md; a flag without a test here is an error, not "always true".
def _paragraph_count(text: str) -> int:
    from czech_bench.text import paragraphs
    return len(paragraphs(text))


FLAGS = {
    "date": lambda d: d.get("year") is not None,
    "paragraphs": lambda d: _paragraph_count(d["text"]) >= 3,
    "parallel_en": lambda d: "en" in (d.get("variants") or {}),
    "parallel_de": lambda d: "de" in (d.get("variants") or {}),
    "ud_annotation": lambda d: d["source"] == "ud",
    "ocr_pair": lambda d: d["text_origin"] == "ocr" and bool((d.get("dedup") or {}).get("near_duplicates")),
    "headings": lambda d: d["source"] in ("wikipedia", "wikisource"),
    "multi_article": lambda d: d["source"] == "semant" and d.get("genre") == "periodical",
}


# Source text rules (run config `source_rules: [...]`, #9). A rule keeps a prefix of a
# document's text, so every offset into the kept text is an offset into the original document
# (spans, text_sha1 and the exclusion checks are unchanged); samplers simply never see the rest.
_WIKIPEDIA_FOOTER = re.compile(r"(?m)^[ \t]*(?:Odkazy|Reference|Externí odkazy|Související články)[ \t]*$")


def _wikipedia_body(doc: dict) -> int | None:
    """Wikipedia: the text before the first appendix heading (Odkazy, Reference, Externí odkazy,
    Související články). The appendix holds reference and literature lists, related-article and
    external-link lists and the category lines, which make low-value passages (the pilot, #8,
    found such footer material in about 11 % of its Wikipedia-text records). Headings such as
    Poznámky, Galerie or Bibliografie also occur inside articles and do not cut."""
    if doc["source"] != "wikipedia":
        return None
    m = _WIKIPEDIA_FOOTER.search(doc["text"])
    return m.start() if m else None


SOURCE_RULES = {"wikipedia_body": _wikipedia_body}


def has_flag(doc: dict, flag: str) -> bool:
    if flag not in FLAGS:
        raise ValueError(f"unknown document flag {flag!r} (known: {sorted(FLAGS)})")
    return bool(FLAGS[flag](doc))


def matches(doc: dict, select: dict) -> bool:
    """The document is in a selection (see SourcePool.eligible)."""
    if any(k in select and doc.get(k) not in select[k] for k in ("genre", "text_origin", "period", "source")):
        return False
    return all(has_flag(doc, f) for f in select.get("requires") or [])


def check_projection(root: Path, exclusions: Exclusions) -> None:
    """Exclusions carried to a later dataset version must be complete for that build: every
    benchmark document (test and non-test) is in the dataset, and every component holding one,
    or holding a document of an excluded base component, is listed. Fails closed."""
    present: set[str] = set()
    required: set[str] = set()
    for split in ("train", "validation", "test"):
        with gzip.open(root / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["id"] in exclusions.documents:
                    present.add(d["id"])
                    required.add(d["component"])
                elif (d.get("base") or {}).get("component") in exclusions.base_components:
                    required.add(d["component"])
    missing_docs = exclusions.documents - present
    if missing_docs:
        raise ExclusionError(f"{len(missing_docs)} benchmark documents are not in {root}, "
                             f"e.g. {sorted(missing_docs)[:3]}")
    missing = required - exclusions.components
    if missing:
        raise ExclusionError(f"the exclusions {exclusions.origin} miss {len(missing)} components of {root} "
                             f"that hold benchmark documents, e.g. {sorted(missing)[:3]}")


def _check_wiktionary(doc: dict) -> str | None:
    from .wiktionary import check_document
    return check_document(doc)


# resource name -> check of one resource document (None if fine, else the problem); a resource
# without a check cannot be added (fail closed)
RESOURCE_CHECKS = {"wiktionary": _check_wiktionary}


def resource_problem(doc: dict, name: str, sha256: str | None) -> str | None:
    """Why a document may not be a resource document of `name` (provenance missing or
    inconsistent), or None."""
    for k in ("id", "text", "source", "component", "split"):
        if not doc.get(k):
            return f"no {k}"
    lic = doc.get("license") or {}
    if lic.get("redistribution") not in ("allowed", "noncommercial", "restricted", "unknown"):
        return f"licence without a redistribution value: {lic!r}"
    res = doc.get("resource") or {}
    if res.get("name") != name:
        return f"resource {res.get('name')!r} is not {name!r}"
    if sha256 is not None and res.get("sha256") != sha256:
        return f"resource sha256 {str(res.get('sha256'))[:12]} differs from {sha256[:12]}"
    if doc.get("text_sha1") != _sha1(doc["text"]):
        return "text_sha1 does not match the text"
    if name not in RESOURCE_CHECKS:
        return f"no document check for resource {name!r} (known: {sorted(RESOURCE_CHECKS)})"
    return RESOURCE_CHECKS[name](doc)


class SourcePool:
    def __init__(self, docs: Iterable[dict], exclusions: Exclusions, splits: Iterable[str] = ("train",),
                 dataset_version: str | None = None, dataset_build_sha256: str | None = None,
                 base: dict | None = None):
        splits = tuple(splits)
        bad = [s for s in splits if s not in ALLOWED_SPLITS]
        if bad:
            raise ExclusionError(f"splits {bad} may not be used for training generation")
        self.exclusions = exclusions
        self.splits = splits
        self.dataset_version = dataset_version or exclusions.dataset_version
        self.dataset_build_sha256 = dataset_build_sha256
        self.base = base          # build.json `base`: the version whose documents this one carries unchanged
        self.excluded: Counter = Counter()
        self._docs: dict[str, dict] = {}
        self._resource: dict[str, dict] = {}
        self.resources: dict[str, dict] = {}
        for d in docs:
            why = exclusions.reason(d)
            if why is None and d.get("split") not in splits:
                why = f"split_not_selected:{d.get('split')}"
            if why:
                self.excluded[why] += 1
                continue
            if d["id"] in self._docs:
                raise ValueError(f"duplicate document id {d['id']}")
            self._docs[d["id"]] = d

    @classmethod
    def from_dataset(cls, dataset_version: str, exclusions: Exclusions, splits: Iterable[str] = ("train",),
                     sources: Iterable[str] | None = None, dataset_dir: Path | None = None,
                     redistribution: Iterable[str] | None = None) -> "SourcePool":
        root = (dataset_dir or DATASET_DIR) / dataset_version
        if exclusions.dataset_version != dataset_version:
            raise ExclusionError(f"exclusions are for dataset {exclusions.dataset_version}, not {dataset_version}")
        build = root / "build.json"
        build_sha = file_sha256(build) if build.exists() else None
        if not exclusions.fixture_only:
            if build_sha is None:
                raise ExclusionError(f"{build} not found: cannot check the dataset build")
            if exclusions.dataset_build_sha256 is None:
                raise ExclusionError("the exclusion manifest records no dataset build (benchmark manifest.json)")
            if build_sha != exclusions.dataset_build_sha256:
                raise ExclusionError(f"dataset build {build_sha[:12]} differs from the one the benchmark "
                                     f"was built from ({exclusions.dataset_build_sha256[:12]})")
        keep = set(sources) if sources else None
        red = set(redistribution) if redistribution else None
        if exclusions.projected:
            check_projection(root, exclusions)

        def read() -> Iterator[dict]:
            for split in splits:
                with gzip.open(root / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
                    for line in f:
                        d = json.loads(line)
                        if (keep is None or d["source"] in keep) and \
                                (red is None or (d.get("license") or {}).get("redistribution") in red):
                            yield d
        base = json.loads(build.read_text(encoding="utf-8")).get("base") if build.exists() else None
        return cls(read(), exclusions, splits, dataset_version, build_sha, base)

    def __len__(self) -> int:
        return len(self._docs)

    def __contains__(self, doc_id: str) -> bool:
        """Membership as `get()`: dataset and resource documents."""
        return doc_id in self._docs or doc_id in self._resource

    def resource_docs(self, name: str | None = None) -> list[dict]:
        """The resource documents (of one resource), in id order."""
        return [self._resource[k] for k in sorted(self._resource)
                if name is None or self._resource[k]["resource"]["name"] == name]

    def get(self, doc_id: str) -> dict:
        try:
            return self._docs[doc_id]
        except KeyError:
            pass
        try:
            return self._resource[doc_id]
        except KeyError:
            raise ExcludedDocument(f"{doc_id} is not in the pool (excluded, another split, or unknown)") from None

    def docs(self) -> list[dict]:
        """The dataset documents (resource documents are not included)."""
        return [self._docs[k] for k in sorted(self._docs)]

    def eligible(self, select: dict) -> list[dict]:
        """Documents matching a selection: genre / text_origin / period / source value lists and
        `requires` flags (all must hold). Resource documents only when the selection names their
        source."""
        out = [d for d in self.docs() if matches(d, select)]
        named = set(select.get("source") or ())
        if named and self._resource:
            out += [self._resource[k] for k in sorted(self._resource)
                    if self._resource[k]["source"] in named and matches(self._resource[k], select)]
        return out

    def add_resource_documents(self, docs: Iterable[dict], name: str, sha256: str | None = None) -> dict:
        """Add the documents of a lexical resource (see the module docstring). Each needs an id,
        text, source, component, split and license like a dataset document, and the resource
        provenance (`resource_problem`; a document without it raises); excluded documents and
        other splits are dropped and counted. Returns {name, sha256, documents, excluded}."""
        if name in self.resources:
            raise ValueError(f"resource documents {name!r} are already in the pool")
        n, excl, licences = 0, Counter(), Counter()
        for d in docs:
            bad = resource_problem(d, name, sha256)
            if bad:
                raise ExclusionError(f"resource document {d.get('id')!r} of {name}: {bad}")
            why = self.exclusions.reason(d)
            if why is None and d.get("split") not in self.splits:
                why = f"split_not_selected:{d.get('split')}"
            red = d["license"].get("redistribution") or "unknown"
            if why is None and getattr(self, "redistribution", None) and red not in self.redistribution:
                why = f"redistribution:{red}"       # a run restricted for hosted inference (czech_gen.policy)
            if why:
                excl[why] += 1
                continue
            if d["id"] in self._docs or d["id"] in self._resource:
                raise ValueError(f"duplicate document id {d['id']}")
            self._resource[d["id"]] = d
            lic = d["license"]
            licences[(lic.get("id") or lic.get("name") or "?", lic["redistribution"])] += 1
            n += 1
        self.resources[name] = {"sha256": sha256, "documents": n, "excluded": dict(sorted(excl.items())),
                                "licences": [{"id": k[0], "redistribution": k[1], "documents": v}
                                             for k, v in sorted(licences.items())]}
        return {"name": name, **self.resources[name]}

    def restrict_redistribution(self, classes) -> dict:
        """Keep only documents whose `license.redistribution` is one of `classes` (run config
        `redistribution: [allowed]`, e.g. for a run that sends its inputs to a hosted model, #142).
        Every role (main input, candidate, distractor, context) comes from the pool, so no other
        document can reach a request; validation then refuses a record citing a removed document.
        Returns {class: documents removed}."""
        classes = list(classes or [])
        unknown = [c for c in classes if c not in REDISTRIBUTION]
        if not classes or unknown:
            raise ValueError(f"redistribution must list classes of {list(REDISTRIBUTION)} (got {classes})")
        removed: Counter = Counter()
        for store in (self._docs, self._resource):     # lexical-resource documents too
            for k, d in list(store.items()):
                red = (d.get("license") or {}).get("redistribution") or "unknown"
                if red not in classes:
                    del store[k]
                    removed[red] += 1
                    self.excluded[f"redistribution:{red}"] += 1
        self.redistribution = classes
        return dict(sorted(removed.items()))

    def apply_source_rules(self, rules) -> dict:
        """Keep the prefix a source rule (SOURCE_RULES) chooses of each document's text. The
        documents are replaced by copies (another pool sharing them is unaffected); text_sha1
        stays that of the full text, so records still name the document version. Returns
        {rule: {documents, chars_removed}}."""
        unknown = [r for r in rules or [] if r not in SOURCE_RULES]
        if unknown:
            raise ValueError(f"unknown source rules {unknown} (known: {sorted(SOURCE_RULES)})")
        stats = {}
        for rule in rules or []:
            n = removed = 0
            for k, d in list(self._docs.items()):
                cut = SOURCE_RULES[rule](d)
                if cut is None or cut >= len(d["text"]):
                    continue
                self._docs[k] = {**d, "text": d["text"][:cut].rstrip(), "text_sha1": d.get("text_sha1") or
                                 _sha1(d["text"]), "source_rules": [*(d.get("source_rules") or []), rule]}
                n += 1
                removed += len(d["text"]) - len(self._docs[k]["text"])
            stats[rule] = {"documents": n, "chars_removed": removed}
        self.source_rules = list(rules or [])
        return stats

    def provenance(self) -> dict:
        return {"dataset_version": self.dataset_version, "dataset_build_sha256": self.dataset_build_sha256,
                "splits": list(self.splits), "exclusions": self.exclusions.summary(),
                "documents": len(self._docs), "excluded": dict(sorted(self.excluded.items())),
                **({"source_rules": self.source_rules} if getattr(self, "source_rules", None) else {}),
                **({"redistribution": self.redistribution} if getattr(self, "redistribution", None) else {}),
                **({"resource_documents": self.resources} if self.resources else {})}
