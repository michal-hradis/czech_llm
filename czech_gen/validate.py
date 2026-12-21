"""Common validation of instances and canonical records.

An instance is valid when:
* its id is the hash of its content (nothing was edited after sampling);
* the task is in the catalogue, every parameter is known and has an allowed value, and every
  input field is one of the task's inputs;
* every source span is a span of a document of the pool (so it passes the exclusions, whatever
  its role), the document text has the recorded hash, and the offsets are inside it;
* every input text is covered: a field is exactly its source span, or the recorded transform of
  it (`derived`). An input text that comes from nowhere is a problem.

A record is valid when its instance is, its status and target agree, its generation method is
one the catalogue allows for the task, and its target renders in the task's default
representation and passes the #3 format validator in the record's own input context.
"""

from __future__ import annotations

from czech_tasks import catalogue as catmod
from czech_tasks.render import NotDetermined

from . import transforms
from .pool import ExcludedDocument, SourcePool
from .render import check_rendered, render_target
from .sample import param_allowed
from .schema import INSTANCE_FIELDS, ROLES, SCHEMA_VERSION, STATES, make_instance

# catalogue generation.method -> methods a record of the task may use
METHODS_ALLOWED = {"deterministic": {"deterministic"}, "annotation": {"annotation", "deterministic"},
                   "tool": {"tool"}, "teacher": {"teacher"},
                   "hybrid": {"deterministic", "annotation", "tool", "teacher", "hybrid"}}


def _leaves(inp: dict) -> dict[str, str]:
    """Input text leaves by path: "text", "items.k3f9a1", "passages.0"."""
    out = {}
    for k, v in inp.items():
        if isinstance(v, str):
            out[k] = v
        elif isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in v.items() if isinstance(vv, str)})
        elif isinstance(v, list):
            out.update({f"{k}.{i}": vv for i, vv in enumerate(v) if isinstance(vv, str)})
    return out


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
    if problems:
        return problems
    # every input text is its source span, or a recorded transform of it
    spans: dict[str, list[dict]] = {}
    for s in inst["sources"]:
        spans.setdefault(s["field"], []).append(s)
    derived = {d["field"]: d for d in inst.get("derived") or []}
    for path, value in _leaves(inst["input"]).items():
        ss = spans.get(path)
        if not ss:
            problems.append(f"input {path}: no source span")
            continue
        if len(ss) > 1:
            problems.append(f"input {path}: several source spans")
            continue
        s = ss[0]
        raw = pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        if path in derived:
            d = derived[path]
            try:
                expected = transforms.apply(d["transform"], raw, d.get("params"))
            except (ValueError, TypeError) as e:
                problems.append(f"input {path}: {e}")
                continue
        else:
            expected = raw
        if value != expected:
            problems.append(f"input {path}: differs from its source span" + (" transform" if path in derived else ""))
    return problems


def check_record(rec: dict, pool: SourcePool, cat: catmod.Catalogue, generator=None) -> list[str]:
    problems = check_instance({"schema_version": rec.get("schema_version"),
                               **{k: rec.get(k) for k in INSTANCE_FIELDS}}, pool, cat)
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
    allowed = METHODS_ALLOWED.get(task["generation"]["method"], set())
    if gen.get("method") not in allowed:
        problems.append(f"generation method {gen.get('method')!r} not allowed for a "
                        f"{task['generation']['method']} task")
    if gen.get("method") == "teacher" and not gen.get("model"):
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


def check_target(rec: dict, cat: catmod.Catalogue) -> list[str]:
    """The target renders in the default representation and the rendering passes the format
    validator in the record's input context (spans in the source, valid permutation, ...)."""
    try:
        out = render_target(rec, None, cat)
    except NotDetermined as e:
        return [f"target not renderable in the default representation: {e}"]
    except (KeyError, ValueError, TypeError) as e:
        return [f"target does not match its type: {type(e).__name__}: {e}"]
    return [f"default rendering: {p}" for p in check_rendered(rec, out, None, cat)]
