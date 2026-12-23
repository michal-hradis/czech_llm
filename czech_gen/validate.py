"""Common validation of instances and canonical records.

An instance is valid when:
* its id is the hash of its content (nothing was edited after sampling);
* the task is in the catalogue, every parameter is known and has an allowed value, and every
  input field is one of the task's inputs;
* every source span is a span of a document of the pool (so it passes the exclusions, whatever
  its role), the document text has the recorded hash, and the offsets are inside it;
* every input text, at any depth of the input, is covered: *extracted* (exactly its source
  span), *transformed* (the recorded transform of its span, `derived` kind `transform`) or
  *generated* (`derived` kind `generated`: generator, version, method, and for a teacher the
  model, prompt and request hashes; `from` names the source fields of its contexts, which are
  checked against the exclusions like any source) or *given* (`derived` kind `given`: a text the
  task configuration sets, such as a label set, with its rule). An input text that comes from
  nowhere, and a source that explains no input (other than a `reference` source, which the
  target generator reads), are problems.

A record is valid when its instance is, its status and target agree, its generation method is
one the catalogue allows for the task, and its target renders in the task's default
representation and passes the #3 format validator in the record's own input context.
"""

from __future__ import annotations

from czech_tasks import catalogue as catmod
from czech_tasks.render import NotDetermined

from . import transforms
from .pool import ExcludedDocument, SourcePool
from .pool import matches
from .render import check_rendered, render_target
from .sample import param_allowed
from .schema import INSTANCE_FIELDS, ROLES, SCHEMA_VERSION, STATES, generation_key, make_instance, primary_source

SOURCE_META = ("component", "split", "source", "period", "genre", "text_origin")
# record provenance fields that must equal the run's (validate against the run that made them)
PROVENANCE_KEYS = ("run_fingerprint", "dataset_version", "dataset_build_sha256", "mode", "exclusions_fixture",
                   "purpose")
# catalogue generation.method -> methods a record of the task may use
METHODS_ALLOWED = {"deterministic": {"deterministic"}, "annotation": {"annotation", "deterministic"},
                   "tool": {"tool"}, "teacher": {"teacher"},
                   "hybrid": {"deterministic", "annotation", "tool", "teacher", "hybrid"}}


def _leaves(value, path: str = "") -> dict[str, str]:
    """Input text leaves at any depth, by path: "text", "items.k3f9a1", "passages.0",
    "candidates.k1.text". Non-text scalars (numbers, booleans, null) are not texts."""
    out = {}
    if isinstance(value, str):
        out[path] = value
    elif isinstance(value, dict):
        for k, v in value.items():
            out.update(_leaves(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            out.update(_leaves(v, f"{path}.{i}" if path else str(i)))
    return out


GENERATED_REQUIRED = ("generator", "generator_version", "method")
GENERATED_TEACHER = ("model", "prompt_sha256", "request_sha256")


def _check_generated(path: str, value: str, d: dict, source_fields: set[str]) -> list[str]:
    """A generated input text (a query, question or false claim made by a generator from source
    contexts): its generator is recorded, and its contexts are source spans of the instance, so
    the exclusions apply to them."""
    p = []
    if not value.strip():
        p.append(f"input {path}: empty generated text")
    p += [f"input {path}: generated without {k}" for k in GENERATED_REQUIRED if not d.get(k)]
    if d.get("method") == "teacher":
        p += [f"input {path}: teacher-generated without {k}" for k in GENERATED_TEACHER if not d.get(k)]
    ctx = d.get("from") or []
    if not ctx:
        p.append(f"input {path}: generated from no source context")
    p += [f"input {path}: context {c!r} is not a source of the instance" for c in ctx if c not in source_fields]
    return p


def check_sources(inst: dict, pool: SourcePool) -> list[str]:
    problems = []
    for s in inst.get("sources") or []:
        if s.get("role") not in ROLES:
            problems.append(f"source {s.get('doc_id')}: unknown role {s.get('role')!r}")
        try:
            doc = pool.get(s["doc_id"])
        except ExcludedDocument:
            problems.append(f"source {s['doc_id']} ({s.get('role')}): not in the pool (excluded or unknown)")
            continue
        why = pool.exclusions.reason(doc)
        if why:
            problems.append(f"source {s['doc_id']}: excluded ({why})")
        for k in SOURCE_META:
            if s.get(k) != doc.get(k):
                problems.append(f"source {s['doc_id']}: {k} {s.get(k)!r} differs from the document's {doc.get(k)!r}")
        red = (doc.get("license") or {}).get("redistribution")
        if s.get("redistribution") != red:
            problems.append(f"source {s['doc_id']}: redistribution {s.get('redistribution')!r} differs from {red!r}")
        if s.get("text_sha1") != doc.get("text_sha1"):
            problems.append(f"source {s['doc_id']}: the document text changed")
        if not (0 <= s["start"] < s["end"] <= len(doc["text"])):
            problems.append(f"source {s['doc_id']}: span {s['start']}-{s['end']} outside the document")
    return problems


def check_instance(inst: dict, pool: SourcePool, cat: catmod.Catalogue) -> list[str]:
    problems = []
    if inst.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version {inst.get('schema_version')!r} is not {SCHEMA_VERSION}")
    try:
        again = make_instance(**{k: inst[k] for k in INSTANCE_FIELDS if k != "instance_id"})
    except KeyError as e:
        return problems + [f"missing field {e}"]
    if again["instance_id"] != inst["instance_id"]:
        problems.append("instance_id does not match the content")
    try:
        task = cat.task(inst["task_id"])
    except KeyError:
        return problems + [f"task {inst['task_id']} not in the catalogue"]
    defs = {p["name"]: p for p in task.get("parameters") or []}
    for k, v in inst["parameters"].items():
        if k not in defs:
            problems.append(f"unknown parameter {k!r}")
        elif not param_allowed(defs[k], v):
            problems.append(f"parameter {k}={v!r} not allowed")
    names = {i["name"] for i in task["inputs"]}
    problems += [f"input field {k!r} is not an input of {task['id']}" for k in inst["input"] if k not in names]
    problems += check_sources(inst, pool)
    if inst["sources"] and primary_source(inst) is None:
        problems.append("no primary source (role main, or context without a main source)")
    if problems:
        return problems
    # every input text is extracted (its source span), transformed (a recorded transform of its
    # span) or generated (recorded generator, from source contexts); every source is used
    spans: dict[str, list[dict]] = {}
    for s in inst["sources"]:
        spans.setdefault(s["field"], []).append(s)
    derived = {d["field"]: d for d in inst.get("derived") or []}
    leaves = _leaves(inst["input"])
    used_fields: set[str] = set()
    for path, value in leaves.items():
        d = derived.get(path)
        kind = (d or {}).get("kind", "transform") if d else "extracted"
        if kind == "generated":
            if path in spans:
                problems.append(f"input {path}: generated, but also has a source span")
            problems += _check_generated(path, value, d, set(spans))
            used_fields.update(d.get("from") or [])
            continue
        if kind == "given":
            if path in spans:
                problems.append(f"input {path}: given, but also has a source span")
            if not value.strip() or not d.get("rule"):
                problems.append(f"input {path}: a given text needs a value and its rule")
            continue
        if kind != "transform" and d:
            problems.append(f"input {path}: unknown derivation kind {kind!r}")
            continue
        ss = spans.get(path)
        if not ss:
            problems.append(f"input {path}: no source span")
            continue
        used_fields.add(path)
        if len(ss) > 1:
            problems.append(f"input {path}: several source spans")
            continue
        s = ss[0]
        raw = pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        if d:
            try:
                expected = transforms.apply(d["transform"], raw, d.get("params"))
            except (KeyError, ValueError, TypeError) as e:
                problems.append(f"input {path}: {e}")
                continue
        else:
            expected = raw
        if value != expected:
            problems.append(f"input {path}: differs from its source span" + (" transform" if d else ""))
    problems += [f"derived {f}: not an input text" for f in derived if f not in leaves]
    problems += [f"source field {f!r}: neither an input text nor a generation context"
                 for f, ss in spans.items() if f not in used_fields and any(s["role"] != "reference" for s in ss)]
    return problems


def check_record(rec: dict, pool: SourcePool, cat: catmod.Catalogue, generator=None,
                 provenance: dict | None = None) -> list[str]:
    """`provenance`: the expected run provenance (Run.expected_provenance()); the record's must
    agree, including the exclusion manifest hash."""
    problems = check_instance({"schema_version": rec.get("schema_version"),
                               **{k: rec.get(k) for k in INSTANCE_FIELDS}}, pool, cat)
    if rec.get("record_id") != f"{rec.get('instance_id')}@{generation_key(rec.get('generation') or {})}":
        problems.append("record_id does not match the instance and generation")
    if provenance is not None:
        prov = rec.get("provenance") or {}
        for k in PROVENANCE_KEYS:
            if prov.get(k) != provenance.get(k):
                problems.append(f"provenance.{k} {prov.get(k)!r} differs from the run's {provenance.get(k)!r}")
        if (prov.get("exclusions") or {}).get("sha256") != pool.exclusions.sha256:
            problems.append("provenance: another exclusion manifest")
    status = (rec.get("validation") or {}).get("status")
    if status not in STATES:
        problems.append(f"unknown status {status!r}")
    gen = rec.get("generation") or {}
    for k in ("method", "generator", "generator_version"):
        if not gen.get(k):
            problems.append(f"generation.{k} missing")
    try:
        task = cat.task(rec["task_id"])
    except KeyError:
        return problems
    problems += _check_method(rec, gen, task, pool)
    if gen.get("method") == "teacher" and status != "skipped" and not gen.get("model") \
            and gen.get("attempts", 1) != 0:          # a target made without a request (e.g. rw.shorten within its limit)
        problems.append("a teacher record needs generation.model")
    if status != "accepted":
        if rec.get("target") is not None:
            problems.append(f"a {status} record has a target")
        return problems
    if rec.get("target") is None:
        return problems + ["an accepted record has no target"]
    problems += check_target(rec, cat)
    if generator is not None:
        problems += generator.validate(rec, rec["target"])
    return problems


def _check_method(rec: dict, gen: dict, task: dict, pool: SourcePool) -> list[str]:
    """The record's generation method is the task's (catalogue generation.method), or that of the
    route it names (generation.route: e.g. teacher annotation of unannotated text next to the
    gold annotation route). For a task with routes, the primary document must also be eligible
    for the record's route: a gold-annotation record needs an annotated document, and a teacher
    record never stands in for gold annotation."""
    routes = task["generation"].get("routes") or {}
    route = gen.get("route")
    if route is not None:
        r = routes.get(route)
        if r is None:
            return [f"generation route {route!r} is not a route of the task"]
        if gen.get("method") != r["method"]:
            return [f"generation method {gen.get('method')!r} is not the {route} route's {r['method']!r}"]
        select = r.get("select") or {}
    else:
        allowed = METHODS_ALLOWED.get(task["generation"]["method"], set())
        if gen.get("method") not in allowed:
            hint = f" (routes: {sorted(routes)})" if routes else ""
            return [f"generation method {gen.get('method')!r} not allowed for a "
                    f"{task['generation']['method']} task{hint}"]
        select = task["sources"].get("select") or {}
    if not routes:
        return []
    prim = primary_source(rec)
    doc = pool.get(prim["doc_id"]) if prim else None
    if doc is None or not matches(doc, select):
        return [f"the primary document is not eligible for the {route or 'default'} route ({select})"]
    return []


def check_target(rec: dict, cat: catmod.Catalogue) -> list[str]:
    """The target renders in the default representation and the rendering passes the format
    validator in the record's input context (spans in the source, valid permutation, ...).

    If the default representation cannot express this target (e.g. a span across an OCR line
    break in a one-line-per-span list), another supported representation must render and pass
    instead; which renderings apply to a record is for the export to choose
    (render.applicable_renderings)."""
    first = _check_rendering(rec, None, cat)
    if first is None or not first[0].startswith("not renderable"):
        return [] if first is None else first
    task = cat.task(rec["task_id"])
    for r in task["representations"]["supported"]:
        if _check_rendering(rec, r, cat) is None:
            return []
    return [f"target {first[0]} (nor in any other supported representation)"]


def _check_rendering(rec: dict, rendering: str | None, cat: catmod.Catalogue) -> list[str] | None:
    try:
        out = render_target(rec, rendering, cat)
    except NotDetermined as e:
        return [f"not renderable in the {'default' if rendering is None else rendering} representation: {e}"]
    except (KeyError, ValueError, TypeError) as e:
        return [f"target does not match its type: {type(e).__name__}: {e}"]
    problems = [f"{'default' if rendering is None else rendering} rendering: {p}"
                for p in check_rendered(rec, out, rendering, cat)]
    return problems or None
