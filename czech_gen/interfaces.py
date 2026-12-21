"""The interfaces the task-specific code implements (#22, #23).

* A **Sampler** turns an eligible document into a task instance (`make`), or returns None when
  the document offers no suitable input. `GenericSampler` takes one verbatim unit (passage,
  document start, whole document) for tasks whose input is a single text; tasks with items,
  candidates or several documents have their own samplers. Samplers get documents only from
  the SourcePool (`ctx.pool`), including any auxiliary context.
* A **LocalGenerator** (deterministic, annotation or tool) returns the canonical target of an
  instance directly.
* A **TeacherGenerator** writes a runner request (#5) for an instance and parses the teacher's
  answer into a canonical target. Requests are kept apart from the records.
* Both raise `Reject` for a demonstrably wrong or unusable target and `Skip` when the instance
  is not applicable (the record is stored with that status). `validate` adds task-specific
  checks on top of the common ones (validate.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import units
from .schema import make_instance, sha16, source_ref

if TYPE_CHECKING:
    from .sample import SampleCtx


class Reject(Exception):
    """The target is malformed or demonstrably incorrect."""


class Skip(Exception):
    """The instance is not applicable for this generator."""


class Sampler:
    name = "abstract"
    version = "0"

    def info(self) -> dict:
        return {"name": self.name, "version": self.version}

    def make(self, ctx: "SampleCtx", task: dict, spec: dict, doc: dict, stratum: dict) -> dict | None:
        raise NotImplementedError


class GenericSampler(Sampler):
    """One verbatim unit of the document as the input field `text`."""
    name = "generic_text"
    version = "2"

    def make(self, ctx, task, spec, doc, stratum):
        span = units.take(spec["unit"], doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(text, spec):
            return None
        params = ctx.parameters(task, spec, doc)
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum)


class _Generator:
    name = "abstract"
    version = "0"
    method = "deterministic"

    def __init__(self, pool=None):
        self.pool = pool                # the SourcePool, for generators that read the source documents

    def generation(self) -> dict:
        return {"method": self.method, "generator": self.name, "generator_version": self.version}

    def validate(self, instance: dict, target: dict) -> list[str]:
        return []


class LocalGenerator(_Generator):
    tools: dict = {}

    def generation(self) -> dict:
        return {**super().generation(), "tools": dict(self.tools) or None}

    def target(self, instance: dict) -> dict:
        raise NotImplementedError


class TeacherGenerator(_Generator):
    method = "teacher"
    prompt_version = "0"

    def prompt_template(self) -> str:
        """Everything of the prompt that does not depend on the instance (hashed into the
        generation key, so a changed prompt makes new records)."""
        raise NotImplementedError

    def generation(self) -> dict:
        return {**super().generation(), "prompt_version": self.prompt_version,
                "prompt_sha256": sha16(self.prompt_template())}

    def request(self, instance: dict) -> dict:
        raise NotImplementedError

    def parse(self, instance: dict, output: str) -> dict:
        raise NotImplementedError
