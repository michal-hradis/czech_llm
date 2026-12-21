"""Sampled task instances and canonical records (schema `gen-0.1`, docs/generation.md).

An **instance** is a task input with its semantic parameters, before any target exists:

    instance_id   "<task_id>/<16 hex>": a hash of the content (task, parameters, input, source
                  spans, derivations, sampler name), so the same sample always has the same id
    task_id, parameters, input        input fields as in the catalogue examples (`text`, `items`, ...)
    sources       one entry per used document span: doc_id, component, split, source, period,
                  genre, text_origin, redistribution, role (main | candidate | distractor |
                  demonstration | context | reference), field (the input field it fills, e.g. "text" or
                  "items.k3f9"), start, end (character offsets in the document text), text_sha1
    derived       input texts that are not verbatim spans: kind "transform" ({field, transform,
                  params}: recomputed from its span) or kind "generated" ({field, generator,
                  generator_version, method, model, prompt_sha256, request_sha256, from: [source
                  fields of its contexts]}) or kind "given" ({field, rule}: a text set by the
                  task configuration, such as a label set or the requested features, not taken
                  from any document); every other input text is its verbatim source span.
                  A source with role "reference" explains no input: the target generator reads
                  it (e.g. the manual transcription of a real OCR page); it passes the
                  exclusions like any other source
    sampler       {name, version}; seed; strata (the mixture cell it was drawn for)

The **primary source** is the sampled document: the first source with role main, or, in
instances without one (retrieval: candidates and a query context), the first with role context.
Every instance has one; the component cap counts its component (primary_source()).

A **canonical record** is an instance plus one canonical target:

    record_id     "<instance_id>@<16 hex>": the instance and the generation key (generator,
                  version, model, settings fingerprint, prompt hash, tools)
    target        the canonical target in the catalogue's target-type schema (tasks/representations.yaml),
                  offsets computed programmatically; null when not accepted
    generation    method, generator, generator_version, model, config_fingerprint, prompt_version,
                  prompt_sha256, request_sha256, response_model, tools, seed
    validation    {status: accepted | rejected | skipped, problems: [...]}
    provenance    run fingerprint, dataset version and build, exclusion manifest, mode

Teacher requests and student-facing renderings are not part of the record (#23, #24).
"""

from __future__ import annotations

import hashlib
import json

SCHEMA_VERSION = "gen-0.1"
STATES = ("accepted", "rejected", "skipped")
ROLES = ("main", "candidate", "distractor", "demonstration", "context", "reference")
GENERATION_KEY = ("method", "generator", "generator_version", "model", "config_fingerprint", "prompt_sha256",
                  "tools")
INSTANCE_FIELDS = ("instance_id", "task_id", "parameters", "input", "sources", "derived", "sampler", "seed",
                   "strata")


PRIMARY_ROLES = ("main", "context")


def primary_source(inst: dict) -> dict | None:
    """The source of the sampled document (see the module docstring), or None."""
    for role in PRIMARY_ROLES:
        for s in inst.get("sources") or []:
            if s.get("role") == role:
                return s
    return None


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha16(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:16]


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def source_ref(doc: dict, span: tuple[int, int], role: str = "main", field: str = "text") -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    a, b = span
    if not (0 <= a < b <= len(doc["text"])):
        raise ValueError(f"span {span} outside {doc['id']}")
    return {"doc_id": doc["id"], "component": doc.get("component"), "split": doc.get("split"),
            "source": doc["source"], "period": doc.get("period"), "genre": doc.get("genre"),
            "text_origin": doc.get("text_origin"),
            "redistribution": (doc.get("license") or {}).get("redistribution"),
            "role": role, "field": field, "start": a, "end": b,
            "text_sha1": doc.get("text_sha1") or text_sha1(doc["text"])}


def item_id(*parts) -> str:
    """An opaque, stable canonical item id (carries no order information)."""
    return "k" + sha16(list(parts))[:6]


def make_instance(*, task_id: str, parameters: dict, input: dict, sources: list[dict], sampler: dict,
                  seed: int, strata: dict | None = None, derived: list[dict] | None = None) -> dict:
    derived = derived or []
    ident = {"task_id": task_id, "parameters": parameters, "input": input, "derived": derived,
             "sampler": sampler["name"],
             "sources": [[s["doc_id"], s["start"], s["end"], s["role"], s["field"]] for s in sources]}
    if (strata or {}).get("from_record"):     # derived from a record: another upstream record
        ident["from_record"] = strata["from_record"]   # (e.g. another teacher's grades) is another instance
    return {"schema_version": SCHEMA_VERSION, "instance_id": f"{task_id}/{sha16(ident)}", "task_id": task_id,
            "parameters": parameters, "input": input, "sources": sources, "derived": derived,
            "sampler": dict(sampler), "seed": seed, "strata": strata or {}}


def generation_key(generation: dict) -> str:
    return sha16({k: generation.get(k) for k in GENERATION_KEY})


def make_record(instance: dict, *, target: dict | None, generation: dict, status: str,
                problems: list[str] | None = None, provenance: dict | None = None) -> dict:
    """A rejected record keeps its candidate target under validation.candidate (for analysis);
    only an accepted record has a `target`."""
    if status not in STATES:
        raise ValueError(f"unknown status {status!r}")
    if status == "accepted" and target is None:
        raise ValueError("an accepted record needs a target")
    rec = {"schema_version": SCHEMA_VERSION,
           "record_id": f"{instance['instance_id']}@{generation_key(generation)}"}
    rec.update({k: instance[k] for k in INSTANCE_FIELDS})
    rec.update({"target": target if status == "accepted" else None, "generation": generation,
                "validation": {"status": status, "problems": list(problems or []),
                               **({"candidate": target} if status == "rejected" and target is not None else {})},
                "provenance": provenance or {}})
    return rec


def instance_of(record: dict) -> dict:
    return {"schema_version": record["schema_version"], **{k: record[k] for k in INSTANCE_FIELDS}}
