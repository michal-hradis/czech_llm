"""Load and validate the task catalogue in tasks/.

The catalogue is plain YAML:
    tasks/representations.yaml   canonical target types and their renderings
    tasks/resources.yaml         data, annotations, tools, teachers (with licences and allowed use)
    tasks/variation.yaml         instruction variation, composition, benchmark slices, held-out items
    tasks/families/*.yaml        task definitions, one file per family

`validate()` returns a list of error strings (empty = valid). Checks are structural (required
fields, references between files, enums from the #2 document schema) plus example consistency:
span and edit anchors in examples must occur in the example input.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from czech_corpus.schema import GENRES, PERIODS, TEXT_ORIGINS

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "tasks"

ID_RE = re.compile(r"^[a-z]+\.[a-z0-9_]+$")
# id prefix -> family file
PREFIXES = {
    "morph": "morphology", "lex": "morphology",
    "corr": "correction", "hist": "correction",
    "ext": "extraction",
    "ret": "retrieval",
    "sem": "semantics",
    "seg": "discourse",
    "rw": "rewriting",
    "sum": "summarization",
    "cls": "classification",
    "tr": "translation",
    "gen": "generation",
    "comp": "composite",
    "eval": "evaluation",
}
METHODS = {"deterministic", "annotation", "tool", "teacher", "hybrid"}
FEASIBILITY = {"high", "medium", "low"}
STYLES_FALLBACK = {"terse", "descriptive", "explicit_output", "with_demonstration", "user_request"}
REQUIRED = ["id", "name", "purpose", "priority", "feasibility", "inputs", "sources", "parameters",
            "canonical_target", "representations", "generation", "validation", "edge_cases",
            "benchmark", "instructions", "examples", "limitations"]
MIN_TASKS = 50          # #3 planning guideline; there is deliberately no upper limit
EVAL_APPROACHES = {"reference", "silver", "judge"}
PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")
# placeholders filled from the target/rendering (format clauses), allowed in seeds as well
RENDERING_PLACEHOLDERS = {"columns", "json_keys", "label_clause", "tag_examples", "field_name", "example",
                          "line_template", "unit_name", "n", "cutoff_clause", "grade_names", "json_shape",
                          "example_pair", "label_set"}


@dataclass
class Catalogue:
    representations: dict
    resources: dict
    variation: dict
    families: dict[str, dict] = field(default_factory=dict)

    @property
    def tasks(self) -> list[dict]:
        return [t for fam in self.families.values() for t in fam.get("tasks", [])]

    def task(self, task_id: str) -> dict:
        for t in self.tasks:
            if t["id"] == task_id:
                return t
        raise KeyError(task_id)

    def target_types(self) -> dict:
        return self.representations["target_types"]


def default_representation(task: dict, parameters: dict | None = None) -> str:
    """The task's default rendering for an example with these parameters (`default_by`)."""
    reps = task["representations"]
    dby = reps.get("default_by")
    if dby and parameters and dby["parameter"] in parameters:
        v = parameters[dby["parameter"]]
        for key, r in (dby.get("values") or {}).items():
            if key == v or str(key).lower() == str(v).lower():
                return r
    return reps["default"]


def _load(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load(tasks_dir: Path = TASKS_DIR) -> Catalogue:
    cat = Catalogue(
        representations=_load(tasks_dir / "representations.yaml"),
        resources=_load(tasks_dir / "resources.yaml"),
        variation=_load(tasks_dir / "variation.yaml"),
    )
    for p in sorted((tasks_dir / "families").glob("*.yaml")):
        fam = _load(p)
        cat.families[p.stem] = fam
    return cat


# ---------------------------------------------------------------------------- anchoring

def find_occurrence(source: str, needle: str, occurrence: int = 0) -> int:
    """Start offset of the `occurrence`-th (0-based) occurrence of needle in source, or -1."""
    pos = -1
    for _ in range(occurrence + 1):
        pos = source.find(needle, pos + 1)
        if pos < 0:
            return -1
    return pos


def anchor(source: str, text: str, occurrence: int = 0) -> tuple[int, int] | None:
    """Offsets (start, end) of a span given by its text, per the catalogue offset convention."""
    start = find_occurrence(source, text, occurrence)
    return None if start < 0 else (start, start + len(text))


def apply_edits(source: str, edits: list[dict]) -> str:
    """Apply anchored edits ({original, replacement, occurrence?}) left to right."""
    out, cursor = [], 0
    for e in edits:
        start = find_occurrence(source, e["original"], e.get("occurrence", 0)) if e["original"] else None
        if start is None:
            raise ValueError("insertions need explicit offsets")
        if start < cursor:
            raise ValueError(f"edit {e['original']!r} not found after offset {cursor}")
        out.append(source[cursor:start])
        out.append(e["replacement"])
        cursor = start + len(e["original"])
    out.append(source[cursor:])
    return "".join(out)


def _example_sources(example: dict) -> dict[str, str]:
    inp = example.get("input")
    if isinstance(inp, str):
        return {"text": inp}
    if isinstance(inp, dict):
        out = {}
        for k, v in inp.items():
            if isinstance(v, str):
                out[k] = v
            elif isinstance(v, dict):          # e.g. candidates / documents keyed by id
                for kk, vv in v.items():
                    if isinstance(vv, str):
                        out[f"{k}.{kk}"] = vv
            elif isinstance(v, list):
                for i, vv in enumerate(v):
                    if isinstance(vv, str):
                        out[f"{k}.{i}"] = vv
        return out
    return {}


def _primary_source(example: dict) -> str | None:
    inp = example.get("input")
    if isinstance(inp, str):
        return inp
    if isinstance(inp, dict) and isinstance(inp.get("text"), str):
        return inp["text"]
    return None


def check_example(task: dict, example: dict, cat: Catalogue) -> list[str]:
    """Consistency of an example's canonical target with its input."""
    errs: list[str] = []
    tid = task["id"]
    ttype = task.get("canonical_target", {}).get("type")
    target = example.get("target")
    sources = _example_sources(example)
    all_text = "\n".join(sources.values())
    primary = _primary_source(example)
    if target is None:
        return [f"{tid}: example without target"]
    if "output" not in example:
        errs.append(f"{tid}: example without output")
    rep = example.get("representation")
    supported = task.get("representations", {}).get("supported", [])
    if rep not in supported:
        errs.append(f"{tid}: example representation {rep!r} not in supported {supported}")

    def in_source(s: str, source_id: str | None = None) -> bool:
        if source_id is not None:
            for k, v in sources.items():
                if k == source_id or k.endswith("." + str(source_id)):
                    return s in v
            return False
        return s in all_text

    if ttype == "text_edit":
        edits = target.get("edits")
        if edits and primary is not None:
            try:
                if apply_edits(primary, edits) != target.get("text"):
                    errs.append(f"{tid}: applying example edits does not give target text")
            except ValueError as e:
                errs.append(f"{tid}: example edits: {e}")
    elif ttype == "spans":
        for s in target.get("spans", []):
            if not in_source(s["text"], s.get("source_id")):
                errs.append(f"{tid}: span {s['text']!r} not in input")
            if s["text"] != s["text"].strip():
                errs.append(f"{tid}: span {s['text']!r} has surrounding whitespace")
        label_set = target.get("label_set")
        if label_set:
            for s in target.get("spans", []):
                if s.get("label") not in label_set:
                    errs.append(f"{tid}: span label {s.get('label')!r} not in label_set")
    elif ttype == "token_annotation":
        for t in target.get("tokens", []):
            if not in_source(t["form"]):
                errs.append(f"{tid}: token {t['form']!r} not in input")
    elif ttype == "grounded_answer":
        if bool(target.get("answerable")) != (target.get("answer") is not None):
            errs.append(f"{tid}: answerable flag inconsistent with answer")
        for ev in target.get("evidence", []) or []:
            if not in_source(ev["text"], ev.get("source_id")):
                errs.append(f"{tid}: evidence {ev['text'][:40]!r} not in input")
        if target.get("answer_is_span") and target.get("answer") and not in_source(target["answer"]):
            errs.append(f"{tid}: span answer not in input")
    elif ttype == "verdict":
        label_set = target.get("label_set") or task["canonical_target"].get("label_set") or []
        if target.get("verdict") not in label_set:
            errs.append(f"{tid}: verdict {target.get('verdict')!r} not in label_set")
        required = task["canonical_target"].get("evidence_required") or []
        ev = target.get("evidence") or []
        if (target.get("verdict") in required) != bool(ev):
            errs.append(f"{tid}: evidence must be given exactly for verdicts {required}")
        for e in ev:
            if not in_source(e["text"], e.get("source_id")):
                errs.append(f"{tid}: evidence {e['text'][:40]!r} not in its source")
    elif ttype == "records":
        fields = target.get("fields", {})
        for rec in target.get("records", []):
            for k in rec:
                if fields and k not in fields:
                    errs.append(f"{tid}: record key {k!r} not in fields")
            for k, spec in fields.items():
                v = rec.get(k)
                if isinstance(spec, dict) and spec.get("verbatim") and isinstance(v, str) and not in_source(v, spec.get("in")):
                    errs.append(f"{tid}: verbatim field {k}={v!r} not in input")
    elif ttype == "labels":
        label_set = target.get("label_set") or task["canonical_target"].get("label_set")
        values = list(target.get("labels") or [])
        for v in (target.get("per_item") or {}).values():
            values.extend(v if isinstance(v, list) else [v])
        if label_set:
            for v in values:
                if v not in label_set:
                    errs.append(f"{tid}: label {v!r} not in label_set")
    elif ttype in ("ordering", "item_selection", "ranking"):
        key = {"ordering": "order", "item_selection": "selected", "ranking": "ranked"}[ttype]
        ids = target.get(key, [])
        if len(set(map(str, ids))) != len(ids):
            errs.append(f"{tid}: duplicate ids in {key}")
    elif ttype == "segmentation":
        segs = target.get("segments")
        if segs and primary is not None:
            if re.sub(r"\s+", "", "".join(segs)) != re.sub(r"\s+", "", primary):
                errs.append(f"{tid}: segments do not concatenate to the input")
    for k, v in sources.items():
        if unicodedata.normalize("NFC", v) != v:
            errs.append(f"{tid}: input {k} is not NFC")
    return errs


# ---------------------------------------------------------------------------- validation

def validate(cat: Catalogue | None = None) -> list[str]:
    cat = cat or load()
    errs: list[str] = []
    ttypes = cat.target_types()
    resources = cat.resources.get("resources", {})
    slices = set(cat.variation.get("benchmark_slices", {}))
    styles = set(cat.variation.get("instruction_styles", {})) or STYLES_FALLBACK
    req_flags = set(cat.resources.get("dataset", {}).get("requires_flags", {}))
    ids: dict[str, str] = {}

    for t_name, t in ttypes.items():
        for r_name, r in (t.get("renderings") or {}).items():
            if "format_clause" not in r or "empty_output" not in r:
                errs.append(f"representation {t_name}.{r_name}: needs format_clause and empty_output")

    for fam_name, fam in cat.families.items():
        if fam.get("family") != fam_name:
            errs.append(f"{fam_name}.yaml: family field is {fam.get('family')!r}")
        for task in fam.get("tasks", []):
            tid = task.get("id", "?")
            for k in REQUIRED:
                if k not in task:
                    errs.append(f"{tid}: missing field {k}")
            if not ID_RE.match(tid):
                errs.append(f"{tid}: bad id")
                continue
            if tid in ids:
                errs.append(f"{tid}: duplicate id (also in {ids[tid]})")
            ids[tid] = fam_name
            prefix = tid.split(".")[0]
            if PREFIXES.get(prefix) != fam_name:
                errs.append(f"{tid}: prefix {prefix!r} does not belong to family {fam_name}")
            if task.get("priority") not in (1, 2, 3):
                errs.append(f"{tid}: priority must be 1, 2 or 3")
            if task.get("feasibility") not in FEASIBILITY:
                errs.append(f"{tid}: feasibility must be one of {sorted(FEASIBILITY)}")

            ct = task.get("canonical_target") or {}
            ttype = ct.get("type")
            if ttype not in ttypes:
                errs.append(f"{tid}: unknown canonical target type {ttype!r}")
                renderings = {}
            else:
                renderings = ttypes[ttype].get("renderings") or {}
            reps = task.get("representations") or {}
            supported = reps.get("supported") or []
            if reps.get("default") not in supported:
                errs.append(f"{tid}: default representation not in supported")
            for r in supported:
                if r not in renderings:
                    errs.append(f"{tid}: representation {r!r} not defined for target type {ttype}")
            dby = reps.get("default_by")
            if dby:
                if dby.get("parameter") not in {p.get("name") for p in task.get("parameters") or []}:
                    errs.append(f"{tid}: default_by refers to unknown parameter {dby.get('parameter')!r}")
                for r in (dby.get("values") or {}).values():
                    if r not in supported:
                        errs.append(f"{tid}: default_by rendering {r!r} not supported")
            for r in (reps.get("options") or {}):
                if r not in supported:
                    errs.append(f"{tid}: options for unsupported representation {r!r}")

            src = task.get("sources") or {}
            for r in src.get("resources", []):
                if r not in resources:
                    errs.append(f"{tid}: unknown resource {r!r}")
            sel = src.get("select") or {}
            for key, allowed in (("period", PERIODS), ("genre", GENRES), ("text_origin", TEXT_ORIGINS)):
                for v in sel.get(key, []) or []:
                    if v not in allowed:
                        errs.append(f"{tid}: select.{key} value {v!r} not in the #2 schema")
            for flag in sel.get("requires", []) or []:
                if flag not in req_flags:
                    errs.append(f"{tid}: unknown requires flag {flag!r}")

            gen = task.get("generation") or {}
            if gen.get("method") not in METHODS:
                errs.append(f"{tid}: generation.method must be one of {sorted(METHODS)}")
            for r in gen.get("resources", []) or []:
                if r not in resources:
                    errs.append(f"{tid}: unknown generation resource {r!r}")
            for rname, route in (gen.get("routes") or {}).items():
                # another generation method for the same task, with its own source eligibility
                where = f"{tid}: generation.routes.{rname}"
                if route.get("method") not in METHODS:
                    errs.append(f"{where}: method must be one of {sorted(METHODS)}")
                if not route.get("description") or not route.get("validation"):
                    errs.append(f"{where}: needs a description and validation")
                for r in route.get("resources", []) or []:
                    if r not in resources:
                        errs.append(f"{where}: unknown resource {r!r}")
                rsel = route.get("select") or {}
                for key, allowed in (("period", PERIODS), ("genre", GENRES), ("text_origin", TEXT_ORIGINS)):
                    for v in rsel.get(key, []) or []:
                        if v not in allowed:
                            errs.append(f"{where}: select.{key} value {v!r} not in the #2 schema")
                for flag in rsel.get("requires", []) or []:
                    if flag not in req_flags:
                        errs.append(f"{where}: unknown requires flag {flag!r}")
                lw = route.get("length_words")
                if lw is not None and not (isinstance(lw, list) and len(lw) == 2 and 0 < lw[0] <= lw[1]):
                    errs.append(f"{where}: length_words must be [min, max]")
            val = task.get("validation") or {}
            for k in ("target", "format", "metric"):
                if not val.get(k):
                    errs.append(f"{tid}: validation.{k} is empty")
            appr = (val.get("evaluation") or {}).get("approach") or []
            if not appr or any(a not in EVAL_APPROACHES for a in appr):
                errs.append(f"{tid}: validation.evaluation.approach must be a non-empty subset of {sorted(EVAL_APPROACHES)}")

            bm = task.get("benchmark") or {}
            if bm.get("initial"):
                if not bm.get("slices"):
                    errs.append(f"{tid}: benchmark.initial without slices")
            for s in bm.get("slices", []) or []:
                if s not in slices:
                    errs.append(f"{tid}: unknown benchmark slice {s!r}")

            ins = task.get("instructions") or []
            if len(ins) < 2:
                errs.append(f"{tid}: needs at least 2 instruction seeds")
            for i in ins:
                if not isinstance(i, dict) or not i.get("text"):
                    errs.append(f"{tid}: instruction seeds must be {{text, style}}")
                elif i.get("style") not in styles:
                    errs.append(f"{tid}: unknown instruction style {i.get('style')!r}")
            names = {p.get("name") for p in task.get("parameters") or []} | \
                    {i.get("name") for i in task.get("inputs") or []} | RENDERING_PLACEHOLDERS
            heldout_reps = {r.partition(".")[2] for r in cat.variation.get("heldout", {}).get("representations", [])
                            if r.partition(".")[0] == ttype}
            for i in ins:
                if not isinstance(i, dict):
                    continue
                for ph in PLACEHOLDER_RE.findall(i.get("text", "")):
                    if ph not in names:
                        errs.append(f"{tid}: placeholder {{{ph}}} is not a parameter or input")
                rep = i.get("representation")
                if rep is not None and rep not in supported:
                    errs.append(f"{tid}: seed pinned to unsupported representation {rep!r}")
                if rep in heldout_reps and not i.get("heldout"):
                    errs.append(f"{tid}: training seed pinned to held-out representation {rep!r}")
            if ins and all(i.get("heldout") for i in ins if isinstance(i, dict)):
                errs.append(f"{tid}: all instruction seeds are held out")

            exs = task.get("examples") or []
            if not exs:
                errs.append(f"{tid}: needs at least one example")
            for ex in exs:
                errs.extend(check_example(task, ex, cat))

            ec = task.get("edge_cases") or {}
            if not ec.get("description"):
                errs.append(f"{tid}: edge_cases.description is empty")

    for task in cat.tasks:
        for ref in (task.get("composes") or []) + (task.get("related") or []):
            if ref not in ids:
                errs.append(f"{task['id']}: reference to unknown task {ref!r}")
        if task.get("id", "").startswith("comp.") and len(task.get("composes") or []) < 2:
            errs.append(f"{task['id']}: composite task must compose at least 2 tasks")

    for comp in cat.variation.get("heldout", {}).get("compositions", []) or []:
        if comp not in ids:
            errs.append(f"variation.heldout: unknown composition {comp!r}")
    for rep in cat.variation.get("heldout", {}).get("representations", []) or []:
        t, _, r = rep.partition(".")
        if r not in (ttypes.get(t, {}).get("renderings") or {}):
            errs.append(f"variation.heldout: unknown representation {rep!r}")

    if len(ids) < MIN_TASKS:
        errs.append(f"catalogue has {len(ids)} tasks; expected at least {MIN_TASKS}")
    excl = (cat.resources.get("dataset", {}).get("training_exclusions") or {})
    for r in excl.get("resources", []) or []:
        if r not in resources:
            errs.append(f"dataset.training_exclusions: unknown resource {r!r}")
        elif "train" in (resources[r].get("use") or []):
            errs.append(f"dataset.training_exclusions: resource {r!r} is marked for training use")
    bm_tasks = [t for t in cat.tasks if (t.get("benchmark") or {}).get("initial")]
    for s in ("historical", "ocr", "applications", "contemporary"):
        k = sum(s in (t["benchmark"].get("slices") or []) for t in bm_tasks)
        if k < 5:
            errs.append(f"benchmark slice {s!r} has only {k} tasks (need >= 5)")
    return errs


def summary(cat: Catalogue | None = None) -> dict:
    cat = cat or load()
    from collections import Counter
    tasks = cat.tasks
    return {
        "n_tasks": len(tasks),
        "by_family": dict(Counter(PREFIXES[t["id"].split(".")[0]] for t in tasks)),
        "by_priority": dict(sorted(Counter(t["priority"] for t in tasks).items())),
        "by_method": dict(Counter(t["generation"]["method"] for t in tasks)),
        "by_evaluation": dict(Counter("+".join(t["validation"]["evaluation"]["approach"]) for t in tasks)),
        "by_target_type": dict(Counter(t["canonical_target"]["type"] for t in tasks)),
        "benchmark_initial": sum(bool(t["benchmark"].get("initial")) for t in tasks),
        "benchmark_slices": dict(Counter(s for t in tasks if t["benchmark"].get("initial")
                                         for s in t["benchmark"].get("slices", []))),
    }
