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

    teachers: {gemma-31b: {endpoint: configs/teachers/gemma-4-31b.nothink.yaml}}   # #23
    teacher: {profile: gemma-31b, max_attempts: 3}

Steps: `sample` (instances; tasks with `from_task` are derived from accepted records of an earlier
task), `generate` (local generators), `teacher_run` (issue, send through the #5 runner, collect,
retry), or by hand `teacher_requests` and `teacher_collect` (docs/teacher_generation.md).
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path

import yaml

from czech_corpus.cli import git_commit
from czech_tasks import catalogue as catmod

from . import heldout, registry
from .exclusions import ExclusionError, Exclusions
from .interfaces import LocalGenerator, Reject, Skip, TeacherGenerator
from .pool import SourcePool, matches
from .sample import SampleCtx, quotas, resolve_spec, sample_task, stratum_of
from .schema import SCHEMA_VERSION, make_record, primary_source, sha16
from .store import RunStore, StoreError, read_instances, read_records
from .policy import check_hosted
from .teacher import Ledger, TeacherJobs, load_profile, resolve_settings, run_requests, teacher_identity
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


def scale_n(cfg: dict, factor: float) -> dict:
    """The config with every task's n scaled (rounded up, at least 1; an explicit 0, an excluded
    task, stays 0): a batch of a large run.
    n is not part of the run fingerprint, and a larger n keeps every earlier instance, so later
    batches (a larger factor, finally the config itself) extend the same run directory."""
    if not 0 < factor <= 1:
        raise ValueError(f"n scale {factor} must be in (0, 1]")
    tasks = {t: {**s, "n": 0 if s.get("n") == 0 else max(1, math.ceil(int(s.get("n", 0)) * factor))}
             for t, s in cfg["tasks"].items()}
    return {**cfg, "tasks": tasks}


def pool_filter(cfg: dict) -> dict:
    """The optional `pool` section of a run config: load only documents of the listed `sources`
    (a smaller pool in memory). Part of the run fingerprint. Licence classes are the run-level
    `redistribution` (czech_gen.policy), not a pool setting."""
    p = cfg.get("pool") or {}
    if "redistribution" in p:
        raise ValueError("pool.redistribution: redistribution is a run setting (czech_gen.policy): "
                         "redistribution: [allowed] at the top level")
    unknown = set(p) - {"sources"}
    if unknown:
        raise ValueError(f"pool: unknown keys {sorted(unknown)} (known: sources)")
    return {"sources": list(p["sources"])} if p.get("sources") else {}


MODES = ("production", "smoke")


def run_mode(cfg: dict) -> str:
    """The run mode, stated explicitly in the config: production (definitive exclusions only) or
    smoke (definitive exclusions or an explicit fixture; temporary teachers). Records carry it,
    and production exports must refuse smoke records."""
    mode = cfg.get("mode")
    if mode not in MODES:
        raise ValueError(f"the run config must state mode: production | smoke (got {mode!r})")
    return mode


def evaluated_benchmarks(cfg: dict) -> tuple[str, ...]:
    """`evaluates_benchmarks: [teacher-routes-0.2]`: the registered benchmark case sets whose own
    documents this run reads (the benchmark's teacher runs, #142). Only a held-out evaluation run
    (purpose heldout_evaluation: validation split only, never training data) may state it; every
    other registered extra manifest still applies, and exports always apply all of them."""
    names = cfg.get("evaluates_benchmarks") or []
    if isinstance(names, str) or not all(isinstance(x, str) and x for x in names):
        raise ExclusionError("evaluates_benchmarks must be a list of benchmark versions")
    if names and heldout.run_purpose(cfg) != heldout.EVALUATION:
        raise ExclusionError(f"evaluates_benchmarks {names}: only a purpose: {heldout.EVALUATION} run may read "
                             "the documents of a registered benchmark")
    return tuple(sorted(names))


def load_exclusions(cfg: dict) -> Exclusions:
    mode = run_mode(cfg)
    exempt = evaluated_benchmarks(cfg)
    if "exclusions_fixture" in cfg:
        if mode != "smoke":
            raise ExclusionError("exclusions_fixture is only allowed with mode: smoke")
        fx = cfg["exclusions_fixture"]
        return Exclusions.fixture(cfg["dataset_version"], **fx).with_extra(exempt=exempt)
    if not cfg.get("exclusions"):
        raise ExclusionError("no exclusion manifest configured (exclusions: benchmark/<version>/exclusions.json)")
    return Exclusions.load(cfg["exclusions"]).with_extra(exempt=exempt)   # + registered extra benchmarks (#142)



def from_tasks(spec: dict) -> list[str]:
    """The upstream tasks of a derived spec: `from_task` is one task id or a list of them (e.g.
    an evidence decision over grounded answers and multi-passage answers alike)."""
    up = spec.get("from_task")
    if up is None:
        return []
    return [up] if isinstance(up, str) else list(up)

def _wiktionary_documents():
    from . import wiktionary
    idx = wiktionary.index()
    return wiktionary.documents(idx["entries"], idx["source_sha256"]), idx["source_sha256"]


# run config `resource_documents`: name -> () -> (documents, sha256 of the resource file)
RESOURCE_DOCUMENTS = {"wiktionary": _wiktionary_documents}


class Run:
    def __init__(self, cfg: dict, pool: SourcePool, cat: catmod.Catalogue | None = None, samplers=None,
                 generators=None):
        self.cfg = cfg
        self.mode = run_mode(cfg)
        if self.mode == "production" and pool.exclusions.fixture_only:
            raise ExclusionError("a production run needs the definitive exclusion manifest, not a fixture")
        self.pool = pool
        self.source_rules = list(cfg.get("source_rules") or [])
        if self.source_rules and getattr(pool, "source_rules", None) != self.source_rules:
            if getattr(pool, "source_rules", None):
                raise ValueError(f"the pool already applies source rules {pool.source_rules}")
            self.source_rule_stats = pool.apply_source_rules(self.source_rules)
        for name in cfg.get("resource_documents") or []:     # lexical-resource documents (pool.py)
            if name not in pool.resources:
                if name not in RESOURCE_DOCUMENTS:
                    raise ValueError(f"unknown resource_documents {name!r} (known: {sorted(RESOURCE_DOCUMENTS)})")
                docs, sha = RESOURCE_DOCUMENTS[name]()
                pool.add_resource_documents(docs, name, sha)
        self.redistribution = list(cfg.get("redistribution") or [])
        if self.redistribution and getattr(pool, "redistribution", None) != self.redistribution:
            if getattr(pool, "redistribution", None):
                raise ValueError(f"the pool already keeps only redistribution {pool.redistribution}")
            self.redistribution_removed = pool.restrict_redistribution(self.redistribution)
        self.cat = cat or catmod.load()
        self.purpose = heldout.check_run(cfg, self.cat, pool.splits)   # held-out compositions: evaluation only
        self.seed = int(cfg.get("seed", 0))
        self.samplers = samplers or registry.SAMPLERS
        self.generator_classes = generators or registry.GENERATORS
        self.specs = {tid: resolve_spec(self.cat, tid, spec) for tid, spec in cfg["tasks"].items()}
        self.generators = {}
        self.teacher_settings = {}
        self.teacher_identity = {}         # task -> {profile, model, config_fingerprint}: jobs are pinned to it
        for tid, spec in self.specs.items():
            if spec.get("sampler") not in self.samplers:
                raise ValueError(f"{tid}: unknown sampler {spec.get('sampler')!r}")
            ups = from_tasks(spec)
            for up in ups:
                if up == tid and cfg.get("upstream_runs"):
                    continue          # the task's records of earlier runs (tr.translate reversed)
                if up in self.specs:
                    if list(self.specs).index(up) >= list(self.specs).index(tid):
                        raise ValueError(f"{tid}: from_task {up!r} must be a task listed before it")
                elif not cfg.get("upstream_runs"):
                    raise ValueError(f"{tid}: from_task {up!r} must be a task listed before it, "
                                     "or a task of the runs in upstream_runs")
            if ups:
                if not hasattr(self.samplers[spec["sampler"]], "make_derived"):
                    raise ValueError(f"{tid}: sampler {spec['sampler']!r} cannot derive instances from records")
            check = getattr(self.samplers[spec["sampler"]], "check_spec", None)
            if check:                      # settings the sampler cannot generate are refused up front
                check(self.cat.task(tid), spec)
            gname = spec.get("generator")
            if gname is not None:
                if gname not in self.generator_classes:
                    raise ValueError(f"{tid}: unknown generator {gname!r}")
                gen = self.generator_classes[gname](pool)
                gen.check_spec(self.cat.task(tid), spec)   # parameters it would not honour are refused
                if isinstance(gen, TeacherGenerator):
                    self.teacher_settings[tid] = resolve_settings(cfg, tid, spec)
                    gen.configure(self.teacher_settings[tid])
                    prof = self.teacher_settings[tid].get("profile")
                    if prof:
                        self.teacher_identity[tid] = teacher_identity(cfg, prof)
                self.generators[tid] = gen
        # text of restricted documents never goes to a hosted model (czech_gen.policy)
        profiles = {i["profile"]: load_profile(cfg, i["profile"]) for i in self.teacher_identity.values()}
        check_hosted(self.redistribution, profiles)

    @classmethod
    def from_config(cls, path: str | Path, dataset_dir: Path | None = None, n_scale: float | None = None) -> "Run":
        cfg = load_config(path)
        if n_scale is not None:
            cfg = scale_n(cfg, n_scale)
        excl = load_exclusions(cfg)
        pool = SourcePool.from_dataset(cfg["dataset_version"], excl, cfg.get("splits", ["train"]),
                                       dataset_dir=dataset_dir, **pool_filter(cfg),
                                       redistribution=cfg.get("redistribution"))   # also filtered while loading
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
            **({"continues": list(self.cfg["continues"])} if self.cfg.get("continues") else {}),
            **({"upstream_runs": list(self.cfg["upstream_runs"])} if self.cfg.get("upstream_runs") else {}),
            **({"source_rules": self.source_rules} if self.source_rules else {}),
            **({"redistribution": self.redistribution} if self.redistribution else {}),
            **({"resource_documents": {k: v["sha256"] for k, v in sorted(self.pool.resources.items())}}
               if getattr(self.pool, "resources", None) else {}),
            **({"pool": pool_filter(self.cfg)} if pool_filter(self.cfg) else {}),
            **({"purpose": self.purpose} if self.purpose != "training" else {}),
            **({"quality_files": self.quality_files()} if self.quality_files() else {}),
            **({"evaluates_benchmarks": list(evaluated_benchmarks(self.cfg))} if self.cfg.get("evaluates_benchmarks") else {}),
        }

    def quality_files(self) -> dict:
        """The corpus quality score files of the specs (`quality.file`, #137): their sha256 and
        manifest, so that a run resumed or validated with other scores no longer matches its
        fingerprint."""
        from .det.tool_annotation import data_path, file_sha256
        from .det.writing import manifest_path
        out = {}
        for spec in self.specs.values():
            f = (spec.get("quality") or {}).get("file")
            if f and f not in out:
                p = data_path(f)
                if not p.exists():
                    raise ValueError(f"quality file {p} does not exist")
                out[f] = {"sha256": file_sha256(str(p)),
                          "manifest": json.loads(manifest_path(p).read_text(encoding="utf-8"))
                          if manifest_path(p).exists() else None}
        return out

    def provenance(self, store: RunStore) -> dict:
        return {"run_fingerprint": store.fingerprint, "dataset_version": self.pool.dataset_version,
                "dataset_build_sha256": self.pool.dataset_build_sha256, "splits": list(self.pool.splits),
                "exclusions": {"origin": self.pool.exclusions.origin, "sha256": self.pool.exclusions.sha256,
                               "benchmark_version": self.pool.exclusions.benchmark_version},
                "mode": self.mode, "exclusions_fixture": self.pool.exclusions.fixture_only,
                "git_commit": git_commit(), **({"purpose": self.purpose} if self.purpose != "training" else {})}

    def expected_provenance(self) -> dict:
        p = {"run_fingerprint": sha16(self.fingerprint_parts()), "dataset_version": self.pool.dataset_version,
             "dataset_build_sha256": self.pool.dataset_build_sha256, "mode": self.mode,
             "exclusions_fixture": self.pool.exclusions.fixture_only}
        if self.purpose != "training":
            p["purpose"] = self.purpose
        return p

    def open(self, out: str | Path, command: str) -> RunStore:
        return RunStore(out).open(self.fingerprint_parts(), self.cfg, command)

    def upstream_records(self, store: RunStore) -> dict[str, dict]:
        """Records that derived tasks (`from_task`) and projections may read: this run's records
        and, with `upstream_runs: [run directory, ...]` (paths with environment variables, or
        siblings of this run's directory), the accepted records of those runs, e.g. the claims,
        translations or query bundles of an earlier production run, so that a new task projects
        them without new inference. The upstream runs must share the dataset build, the
        exclusions, the splits and the mode; they are read once per run object (they are
        finished runs). This run's own records win on a shared id."""
        return {**self.external_records(store.root), **store.records()}

    def external_records(self, root: Path) -> dict[str, dict]:
        """The accepted records of `upstream_runs` (none without it), for the run at `root`."""
        dirs = self.cfg.get("upstream_runs")
        if not dirs:
            return {}
        if getattr(self, "_upstream", None) is None:
            mine = self.fingerprint_parts()
            ext: dict[str, dict] = {}
            for d in dirs:
                up_root = self._run_root(root, d, "upstream_runs")
                theirs = json.loads((up_root / "run.json").read_text(encoding="utf-8"))["fingerprint_parts"]
                # redistribution too: an upstream record may not bring a removed document into the run
                for k in ("dataset_version", "dataset_build_sha256", "exclusions_sha256", "mode", "splits",
                          "redistribution"):
                    if theirs.get(k) != mine.get(k):
                        raise StoreError(f"upstream_runs: {up_root} has another {k} ({theirs.get(k)!r}, "
                                         f"this run {mine.get(k)!r})")
                if not (up_root / "records.jsonl").exists():
                    # read_records would give nothing, which looks like an exhausted pool
                    raise StoreError(f"upstream_runs: {up_root} has no records.jsonl (not generated yet?)")
                for rid, rec in read_records(up_root).items():
                    if rec["validation"]["status"] == "accepted":
                        ext[rid] = rec
            self._upstream = ext
        return self._upstream

    @staticmethod
    def _run_root(root: Path, d: str, key: str) -> Path:
        expanded = os.path.expandvars(str(d))
        if "$" in expanded:
            raise StoreError(f"{key}: {d!r} names an unset environment variable")
        up = Path(expanded) if Path(expanded).is_absolute() else Path(root).parent / expanded
        if not (up / "run.json").exists():
            raise StoreError(f"{key}: {up} is not a run directory")
        return up

    # ------------------------------------------------------------------ steps
    def continued_documents(self, store: RunStore) -> dict[str, dict[str, list]] | None:
        """`continues: [run directory, ...]` (relative paths: siblings of this run's directory):
        task -> {primary document: its main spans} those runs sampled for it. A continuation adds
        data to earlier runs (e.g. with another teacher, which a run directory cannot change)
        without using a document twice for a task, or, with passages_per_document > 1, without
        using a span of it twice. The continued runs must share the dataset build, the exclusions
        and the mode; a run on a later dataset version may also continue runs on its base version
        (`build.base_version`), whose documents it contains unchanged under the same ids, if its
        exclusions are the base run's carried over."""
        dirs = self.cfg.get("continues")
        if not dirs:
            return None
        mine = self.fingerprint_parts()
        b = self.pool.base
        base = {"dataset_version": b["version"], "dataset_build_sha256": b["build_sha256"],
                "exclusions_sha256": self.pool.exclusions.base_sha256} if b else None
        used: dict[str, dict[str, list]] = {}
        for d in dirs:
            root = Path(d) if Path(d).is_absolute() else store.root.parent / d
            run_json = root / "run.json"
            if not run_json.exists():
                raise StoreError(f"continues: {root} is not a run directory")
            theirs = json.loads(run_json.read_text(encoding="utf-8"))["fingerprint_parts"]
            on_base = base is not None and all(theirs.get(k) == v for k, v in base.items())
            for k in ("dataset_version", "dataset_build_sha256", "exclusions_sha256", "mode", "splits", "purpose"):
                if theirs.get(k) != mine.get(k) and not (on_base and k in base):
                    raise StoreError(f"continues: {root} has another {k} ({theirs.get(k)!r}, this run {mine.get(k)!r})")
            for inst in read_instances(root):
                src = primary_source(inst)
                if src:
                    used.setdefault(inst["task_id"], {}).setdefault(src["doc_id"], []).append((src["start"], src["end"]))
        return used

    def sample(self, store: RunStore) -> dict:
        ctx = SampleCtx(self.pool, self.cat, self.seed, self.mode)
        report = {}
        continued = self.continued_documents(store)
        for tid, spec in self.specs.items():
            if spec.get("from_task"):
                insts, stats = self._sample_derived(ctx, store, tid, spec)
            else:
                insts, stats = sample_task(ctx, spec, self.samplers[spec["sampler"]],
                                           None if continued is None else continued.get(tid, {}))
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

    def _sample_derived(self, ctx: SampleCtx, store: RunStore, tid: str, spec: dict) -> tuple[list[dict], dict]:
        """Instances built from accepted records of an upstream task (`from_task`): e.g. relevance
        candidates around a teacher-generated query, or a projection of graded candidates into a
        ranking. Upstream records are taken in a seeded order; the same record always gives the
        same instance, so a rerun after more upstream records only adds instances, up to n.

        The downstream task's own restrictions apply: the primary document of every derived
        instance (the upstream record's primary source, e.g. the query's passage) must be in the
        task's selection (`select`, after the catalogue's), and the instances fill the task's
        mixture quotas, counting the stored ones. A sampler may use another primary document (a
        hard-negative passage) only from the same selection and mixture cell."""
        sampler = self.samplers[spec["sampler"]]
        task = self.cat.task(tid)
        mixture = spec.get("mixture")
        want = quotas(spec["n"], mixture)
        ups = from_tasks(spec)
        records = self.upstream_records(store)
        up = sorted((r for r in records.values()
                     if r["task_id"] in ups and r["validation"]["status"] == "accepted"),
                    key=lambda r: ctx.u(tid, "order", r["record_id"]))
        stored = [i for i in store.instances() if i["task_id"] == tid]
        have = {i["instance_id"] for i in stored}
        filled = Counter((i.get("strata") or {}).get("cell", "all") for i in stored)
        comp_used = Counter((primary_source(i) or {}).get("component") for i in stored)
        cap = int(spec.get("max_per_component", 1))
        out: list[dict] = []
        skipped: Counter = Counter()
        if hasattr(sampler, "prepare"):          # e.g. a retrieval index over the pool
            sampler.prepare(ctx, task, spec)
        if getattr(sampler, "needs_records", False):  # e.g. variants of the record's own upstream
            sampler.records = records
        for rec in up:
            if all(filled[c] >= k for c, k in want.items()):
                break
            prim = primary_source(rec)
            doc = self.pool.get(prim["doc_id"]) if prim else None
            if doc is None or not matches(doc, spec["select"]):
                skipped["not_in_selection"] += 1          # e.g. a contemporary passage for a historical task
                continue
            cell = stratum_of(doc, mixture)
            if cell is None or filled[cell] >= want.get(cell, 0):
                skipped["cell_full_or_unwanted"] += 1
                continue
            stratum = {"cell": cell, **({"by": mixture["by"]} if mixture else {})}
            inst = sampler.make_derived(ctx, task, spec, rec, stratum)
            if inst is None:
                skipped["no_suitable_input"] += 1
                continue
            p = primary_source(inst)
            other = self.pool.get(p["doc_id"]) if p is not None and p["doc_id"] != doc["id"] else None
            if p is None or (other is not None and not (matches(other, spec["select"])
                                                        and stratum_of(other, mixture) == cell)):
                # the upstream record's document, or (e.g. a hard-negative passage) another one in
                # the task's selection and the same mixture cell
                raise ValueError(f"sampler {sampler.name}: the primary source of {inst['instance_id']} must be the "
                                 f"upstream record's primary document {doc['id']} or one in the same selection "
                                 "and cell")
            if inst["instance_id"] in have:
                continue
            if comp_used[p["component"]] >= cap:
                skipped["component_full"] += 1            # e.g. a second negative from one component
                continue
            out.append(inst)
            have.add(inst["instance_id"])
            filled[cell] += 1
            comp_used[p["component"]] += 1
        sampled = {c: filled[c] for c in want}
        stats = {"upstream_records": len(up), **dict(skipped), "wanted": want, "sampled": sampled,
                 "short": {c: k - sampled[c] for c, k in want.items() if sampled[c] < k}}
        return out, stats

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
        cap = spec["max_per_component"] * int(spec.get("passages_per_document", 1))
        over = {c: k for c, k in used.items() if k > cap}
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
            gen.records = self.upstream_records(store)   # projections read their upstream record
            with store.bulk():
                report[tid] = self._generate_task(store, tid, gen, prov)
        return report

    def _generate_task(self, store: RunStore, tid: str, gen: LocalGenerator, prov: dict) -> dict:
        c: Counter = Counter()
        for inst in self._pending(store, tid):
            generation = gen.generation_for(inst)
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
        return dict(c)

    def _teacher_jobs(self, store: RunStore, tid: str) -> TeacherJobs:
        return TeacherJobs(self.generators[tid], self.teacher_settings[tid], self.provenance(store),
                           check=lambda r: check_record(r, self.pool, self.cat, provenance=self.expected_provenance()),
                           identity=self.teacher_identity.get(tid))

    def _teacher_tasks(self, tasks: set[str] | None = None) -> list[str]:
        return [t for t, g in self.generators.items() if isinstance(g, TeacherGenerator) and (not tasks or t in tasks)]

    def _task_instances(self, store: RunStore, tid: str) -> list[dict]:
        return [i for i in store.instances() if i["task_id"] == tid]

    def _issue(self, store: RunStore, ledger: Ledger, tid: str, out: Path) -> tuple[list[dict], Path | None]:
        gen = self.generators[tid]
        out.mkdir(parents=True, exist_ok=True)
        k = 1                    # immutable batches: every call writes a new numbered file
        while (out / f"{tid}.{gen.name}.batch-{k:03d}.jsonl").exists():
            k += 1
        path = out / f"{tid}.{gen.name}.batch-{k:03d}.jsonl"
        with store.bulk():
            reqs = self._teacher_jobs(store, tid).issue(store, ledger, self._task_instances(store, tid), path.name)
        if not reqs:
            return [], None
        with open(path, "x", encoding="utf-8") as f:
            for r in reqs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return reqs, path

    def teacher_requests(self, store: RunStore, out: Path, tasks: set[str] | None = None) -> dict:
        """Write the pending teacher requests (new parts, retries, outstanding attempts) as numbered
        batches, for a manual `czech-infer run`; `teacher_collect` reads the answers back."""
        ledger = Ledger(store)
        report = {}
        for tid in self._teacher_tasks(tasks):
            reqs, path = self._issue(store, ledger, tid, out)
            report[tid] = {"requests": len(reqs), "file": str(path) if path else None}
        return report

    def teacher_collect(self, store: RunStore, answers: dict[str, dict], tasks: set[str] | None = None) -> dict:
        ledger = Ledger(store)
        report = {}
        for tid in self._teacher_tasks(tasks):
            with store.bulk():
                stats = self._teacher_jobs(store, tid).collect(store, ledger, self._task_instances(store, tid), answers)
            report[tid] = dict(stats)
        return report

    def teacher_progress(self, store: RunStore) -> dict:
        ledger = Ledger(store)
        return {tid: dict(self._teacher_jobs(store, tid).progress(store, ledger, self._task_instances(store, tid)))
                for tid in self._teacher_tasks()}

    def teacher_run(self, store: RunStore, out: Path, tasks: set[str] | None = None, max_rounds: int = 10,
                    overrides: dict | None = None, send=None, transport=None) -> dict:
        """Issue, send through the #5 runner and collect, round after round, until no job is
        open (retries included) or a round brings no new answer. Each teacher profile has one
        resumable runner directory (`teacher/runs/<profile>.<fingerprint>`), so a stopped run is
        resumed by running it again. `send(profile, requests) -> {id: result}` replaces the
        runner (tests); `transport` replaces the network under the real runner (tests)."""
        rounds = []
        for rnd in range(1, max_rounds + 1):
            ledger = Ledger(store)
            by_profile: dict[str, list[dict]] = {}
            issued = {}
            recs = self.upstream_records(store)
            for tid in self._teacher_tasks(tasks):
                self.generators[tid].records = recs  # teachers whose checks read the upstream record
                prof = self.teacher_settings[tid].get("profile")
                if not prof and send is None:
                    raise ValueError(f"{tid}: no teacher profile configured (teacher: {{profile: ...}})")
                reqs, _ = self._issue(store, ledger, tid, out / "requests")
                issued[tid] = len(reqs)
                by_profile.setdefault(prof, []).extend(reqs)
            if not any(issued.values()):
                break
            answers: dict[str, dict] = {}
            for prof, reqs in by_profile.items():
                if not reqs:
                    continue
                if send is not None:
                    answers.update(send(prof, reqs))
                    continue
                endpoint = load_profile(self.cfg, prof, overrides)
                if endpoint.fingerprint() != teacher_identity(self.cfg, prof)["config_fingerprint"]:
                    raise ValueError(f"profile {prof}: the overrides {sorted(overrides or {})} change the teacher's "
                                     "inference settings; configure another profile instead")
                answers.update(run_requests(endpoint, reqs, out / "runs" / f"{prof}.{endpoint.fingerprint()}",
                                            f"round {rnd}", transport=transport))
            collected = self.teacher_collect(store, answers, tasks)
            rounds.append({"round": rnd, "issued": issued, "collected": collected})
            if not any(v for c in collected.values() for k, v in c.items() if k.startswith("answer:")):
                break
        return {"rounds": rounds, "progress": self.teacher_progress(store)}


def unfinished(store_root: str | Path) -> dict[str, int]:
    """Sampled instances without a terminal record (accepted, rejected or skipped), per task: open
    teacher jobs (teacher-run stopped at max_rounds or without new answers), or a step that did not
    run. Completion is about sampled instances only: a mixture cell the sampler left short (pool or
    parent records exhausted) is not unfinished."""
    from .store import read_instances, read_records
    have = {r["instance_id"] for r in read_records(store_root).values()}
    return dict(sorted(Counter(i["task_id"] for i in read_instances(store_root)
                               if i["instance_id"] not in have).items()))


def status(store_root: str | Path) -> dict:
    from .store import read_instances, read_records
    insts = read_instances(store_root)
    recs = read_records(store_root)
    by_task: dict[str, Counter] = {}
    for i in insts:
        by_task.setdefault(i["task_id"], Counter())["instances"] += 1
    for r in recs.values():
        by_task.setdefault(r["task_id"], Counter())[r["validation"]["status"]] += 1
    for t, n in unfinished(store_root).items():
        by_task[t]["unfinished"] = n
    return {t: dict(c) for t, c in sorted(by_task.items())}
