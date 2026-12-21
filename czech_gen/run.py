"""A generation run: configuration, fingerprint, and the steps on a run directory.

Configuration (configs/generation/*.yaml):

    name: smoke
    dataset_version: v0.2
    exclusions: benchmark/bench-0.2/exclusions.json   # required (production); or, only with
    # mode: smoke, an explicit fixture: exclusions_fixture: {splits: [test], sources: [wmt], ...}
    splits: [train]
    seed: 0
    tasks:
      corr.diacritics_restore: {n: 50, sampler: diacritics_passage, generator: diacritics_restore, ...}

Steps: `sample` (instances), `generate` (local generators), `teacher_requests` and
`teacher_collect` (teacher generators through the #5 runner).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml

from czech_corpus.cli import git_commit
from czech_tasks import catalogue as catmod

from . import registry
from .exclusions import ExclusionError, Exclusions
from .interfaces import LocalGenerator, Reject, Skip, TeacherGenerator
from .pool import SourcePool
from .sample import SampleCtx, resolve_spec, sample_task
from .schema import SCHEMA_VERSION, make_record, primary_source, sha16
from .store import RunStore, StoreError
from .teacher import collect, requests_for
from .validate import check_instance, check_record

# a record of these generation fields makes an instance done for the generator
PENDING_KEY = ("generator", "generator_version", "prompt_sha256", "tools")
# the parts of a catalogue task that define what a canonical record means
TASK_SEMANTICS = ("id", "inputs", "parameters", "canonical_target", "sources", "generation")


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k in ("dataset_version", "tasks"):
        if k not in cfg:
            raise ValueError(f"{path}: missing {k}")
    return cfg


MODES = ("production", "smoke")


def run_mode(cfg: dict) -> str:
    """The run mode, stated explicitly in the config: production (definitive exclusions only) or
    smoke (definitive exclusions or an explicit fixture; temporary teachers). Records carry it,
    and production exports must refuse smoke records."""
    mode = cfg.get("mode")
    if mode not in MODES:
        raise ValueError(f"the run config must state mode: production | smoke (got {mode!r})")
    return mode


def load_exclusions(cfg: dict) -> Exclusions:
    mode = run_mode(cfg)
    if "exclusions_fixture" in cfg:
        if mode != "smoke":
            raise ExclusionError("exclusions_fixture is only allowed with mode: smoke")
        fx = cfg["exclusions_fixture"]
        return Exclusions.fixture(cfg["dataset_version"], **fx)
    if not cfg.get("exclusions"):
        raise ExclusionError("no exclusion manifest configured (exclusions: benchmark/<version>/exclusions.json)")
    return Exclusions.load(cfg["exclusions"])


class Run:
    def __init__(self, cfg: dict, pool: SourcePool, cat: catmod.Catalogue | None = None, samplers=None,
                 generators=None):
        self.cfg = cfg
        self.mode = run_mode(cfg)
        if self.mode == "production" and pool.exclusions.fixture_only:
            raise ExclusionError("a production run needs the definitive exclusion manifest, not a fixture")
        self.pool = pool
        self.cat = cat or catmod.load()
        self.seed = int(cfg.get("seed", 0))
        self.samplers = samplers or registry.SAMPLERS
        self.generator_classes = generators or registry.GENERATORS
        self.specs = {tid: resolve_spec(self.cat, tid, spec) for tid, spec in cfg["tasks"].items()}
        self.generators = {}
        for tid, spec in self.specs.items():
            if spec.get("sampler") not in self.samplers:
                raise ValueError(f"{tid}: unknown sampler {spec.get('sampler')!r}")
            check = getattr(self.samplers[spec["sampler"]], "check_spec", None)
            if check:                      # settings the sampler cannot generate are refused up front
                check(self.cat.task(tid), spec)
            gname = spec.get("generator")
            if gname is not None:
                if gname not in self.generator_classes:
                    raise ValueError(f"{tid}: unknown generator {gname!r}")
                self.generators[tid] = self.generator_classes[gname](pool)

    @classmethod
    def from_config(cls, path: str | Path, dataset_dir: Path | None = None) -> "Run":
        cfg = load_config(path)
        excl = load_exclusions(cfg)
        pool = SourcePool.from_dataset(cfg["dataset_version"], excl, cfg.get("splits", ["train"]),
                                       dataset_dir=dataset_dir)
        return cls(cfg, pool)

    # ------------------------------------------------------------------ fingerprint, provenance
    def fingerprint_parts(self) -> dict:
        specs = {tid: {k: v for k, v in spec.items() if k != "n"} for tid, spec in self.specs.items()}
        return {
            "schema_version": SCHEMA_VERSION,
            "dataset_version": self.pool.dataset_version,
            "dataset_build_sha256": self.pool.dataset_build_sha256,
            "splits": list(self.pool.splits),
            "exclusions_sha256": self.pool.exclusions.sha256,
            "mode": self.mode,
            "exclusions_fixture": self.pool.exclusions.fixture_only,
            "seed": self.seed,
            "specs": specs,
            "tasks": {tid: sha16({k: self.cat.task(tid).get(k) for k in TASK_SEMANTICS}) for tid in self.specs},
            "samplers": {tid: self.samplers[s["sampler"]].info() for tid, s in self.specs.items()},
            "generators": {tid: g.generation() for tid, g in self.generators.items()},
        }

    def provenance(self, store: RunStore) -> dict:
        return {"run_fingerprint": store.fingerprint, "dataset_version": self.pool.dataset_version,
                "dataset_build_sha256": self.pool.dataset_build_sha256, "splits": list(self.pool.splits),
                "exclusions": {"origin": self.pool.exclusions.origin, "sha256": self.pool.exclusions.sha256,
                               "benchmark_version": self.pool.exclusions.benchmark_version},
                "mode": self.mode, "exclusions_fixture": self.pool.exclusions.fixture_only,
                "git_commit": git_commit()}

    def expected_provenance(self) -> dict:
        p = {"run_fingerprint": sha16(self.fingerprint_parts()), "dataset_version": self.pool.dataset_version,
             "dataset_build_sha256": self.pool.dataset_build_sha256, "mode": self.mode,
             "exclusions_fixture": self.pool.exclusions.fixture_only}
        return p

    def open(self, out: str | Path, command: str) -> RunStore:
        return RunStore(out).open(self.fingerprint_parts(), self.cfg, command)

    # ------------------------------------------------------------------ steps
    def sample(self, store: RunStore) -> dict:
        ctx = SampleCtx(self.pool, self.cat, self.seed)
        report = {}
        for tid, spec in self.specs.items():
            insts, stats = sample_task(ctx, spec, self.samplers[spec["sampler"]])
            self._check_cap(store, tid, spec, insts)
            new = invalid = 0
            for inst in insts:
                problems = check_instance(inst, self.pool, self.cat)
                if problems:                       # a sampler bug: never store it
                    invalid += 1
                    stats.setdefault("invalid_examples", []).append({"id": inst["instance_id"], "problems": problems})
                    continue
                new += store.add_instance(inst)
            report[tid] = {**stats, "new": new, "invalid": invalid}
        return report

    @staticmethod
    def _check_cap(store: RunStore, tid: str, spec: dict, new: list[dict]) -> None:
        """Stored and new instances together respect max_per_component (the component of an
        instance is that of its primary source, schema.primary_source)."""
        insts = {i["instance_id"]: i for i in store.instances() if i["task_id"] == tid}
        insts.update({i["instance_id"]: i for i in new})
        primaries = {iid: primary_source(i) for iid, i in insts.items()}
        lacking = [iid for iid, p in primaries.items() if p is None]
        if lacking:
            raise StoreError(f"{tid}: {len(lacking)} instances without a primary (main or context) source, "
                             f"e.g. {lacking[0]}")
        used = Counter(p["component"] for p in primaries.values())
        over = {c: k for c, k in used.items() if k > spec["max_per_component"]}
        if over:
            raise StoreError(f"{tid}: extending the run would exceed max_per_component for {len(over)} components")

    def _pending(self, store: RunStore, tid: str) -> list[dict]:
        """Instances of the task without a record of this generator (name, version, prompt). The
        teacher model is not known before the answer, so it does not take part: an instance
        answered by any configured teacher is done."""
        g = self.generators[tid].generation()
        mine = {k: g.get(k) for k in PENDING_KEY}
        done = {r["instance_id"] for r in store.records().values()
                if r["task_id"] == tid and {k: r["generation"].get(k) for k in PENDING_KEY} == mine}
        return [i for i in store.instances() if i["task_id"] == tid and i["instance_id"] not in done]

    def generate(self, store: RunStore) -> dict:
        """Targets of the local generators for every stored instance that has no record yet."""
        prov = self.provenance(store)
        report = {}
        for tid, gen in self.generators.items():
            if not isinstance(gen, LocalGenerator):
                continue
            c: Counter = Counter()
            for inst in self._pending(store, tid):
                generation = gen.generation()
                try:
                    target = gen.target(inst)
                except Reject as e:
                    rec = make_record(inst, target=None, generation=generation, status="rejected",
                                      problems=[str(e)], provenance=prov)
                except Skip as e:
                    rec = make_record(inst, target=None, generation=generation, status="skipped",
                                      problems=[str(e)], provenance=prov)
                else:
                    rec = make_record(inst, target=target, generation=generation, status="accepted", provenance=prov)
                    problems = check_record(rec, self.pool, self.cat, gen, self.expected_provenance())
                    if problems:
                        rec = make_record(inst, target=target, generation=generation, status="rejected",
                                          problems=problems, provenance=prov)
                store.add_record(rec)
                c[rec["validation"]["status"]] += 1
            report[tid] = dict(c)
        return report

    def teacher_requests(self, store: RunStore, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        report = {}
        for tid, gen in self.generators.items():
            if not isinstance(gen, TeacherGenerator):
                continue
            reqs = requests_for(self._pending(store, tid), gen)
            # immutable batches: every call writes a new numbered file, never overwriting one
            k = 1
            while (out / f"{tid}.{gen.name}.batch-{k:03d}.jsonl").exists():
                k += 1
            path = out / f"{tid}.{gen.name}.batch-{k:03d}.jsonl"
            with open(path, "x", encoding="utf-8") as f:
                for r in reqs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            report[tid] = {"requests": len(reqs), "file": str(path)}
        return report

    def teacher_collect(self, store: RunStore, answers: dict[str, dict]) -> dict:
        prov = self.provenance(store)
        report = {}
        for tid, gen in self.generators.items():
            if not isinstance(gen, TeacherGenerator):
                continue
            recs, stats = collect(self._pending(store, tid), answers, gen, prov,
                                  check=lambda r: check_record(r, self.pool, self.cat,
                                                               provenance=self.expected_provenance()))
            for r in recs:
                store.add_record(r)
            report[tid] = dict(stats)
        return report


def status(store_root: str | Path) -> dict:
    from .store import read_instances, read_records
    insts = read_instances(store_root)
    recs = read_records(store_root)
    by_task: dict[str, Counter] = {}
    for i in insts:
        by_task.setdefault(i["task_id"], Counter())["instances"] += 1
    for r in recs.values():
        by_task.setdefault(r["task_id"], Counter())[r["validation"]["status"]] += 1
    return {t: dict(c) for t, c in sorted(by_task.items())}
