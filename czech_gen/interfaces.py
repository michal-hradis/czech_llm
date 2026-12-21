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


def configured_values(spec: dict, task: dict, name: str) -> list | None:
    """The values a run can give a parameter: the spec's (a value or the keys of a choice), else
    the catalogue default; None if neither (the parameter is then absent)."""
    conf = spec.get("parameters") or {}
    if name in conf:
        v = conf[name]
        return list(v["choice"]) if isinstance(v, dict) and "choice" in v else [v]
    d = next((p for p in task.get("parameters") or [] if p["name"] == name), {})
    return [d["default"]] if "default" in d else None


class _Generator:
    name = "abstract"
    version = "0"
    method = "deterministic"
    # parameter -> the values the generator honours; REQUIRED_PARAMS must be configured (no default)
    SUPPORTED: dict[str, tuple] = {}
    REQUIRED_PARAMS: tuple = ()
    route: str | None = None       # the catalogue generation route the generator implements (None: the default)

    def check_spec(self, task: dict, spec: dict) -> None:
        """Refuse, when the run is set up, a spec whose parameter values the generator would not
        honour (instead of silently producing other targets)."""
        from .sample import SpecError
        if spec.get("route") != self.route:
            raise SpecError(f"{task['id']}: generator {self.name} implements the "
                            f"{self.route or 'default'} route, the spec asks for {spec.get('route') or 'the default'}")
        for name in self.REQUIRED_PARAMS:
            if configured_values(spec, task, name) is None:
                raise SpecError(f"{task['id']}: generator {self.name} needs parameters.{name} configured")
        for name, allowed in self.SUPPORTED.items():
            vals = configured_values(spec, task, name)
            flat = [x for v in vals or [] for x in (v if isinstance(v, list) else [v])]
            bad = [v for v in flat if str(v).lower() not in {str(a).lower() for a in allowed}]
            if bad:
                raise SpecError(f"{task['id']}: generator {self.name} does not generate {name}={bad}; "
                                f"configure parameters.{name} within {list(allowed)}")

    def __init__(self, pool=None):
        self.pool = pool                # the SourcePool, for generators that read the source documents
        self.records = {}               # record_id -> stored record (set by the run; projections read it)

    def generation(self) -> dict:
        g = {"method": self.method, "generator": self.name, "generator_version": self.version}
        if self.route:
            g["route"] = self.route
        return g

    def generation_for(self, instance: dict) -> dict:
        """The generation of one record: generation() plus per-record provenance (e.g. the
        upstream record a projection reads)."""
        return self.generation()

    def validate(self, instance: dict, target: dict) -> list[str]:
        return []


class LocalGenerator(_Generator):
    tools: dict = {}

    def generation(self) -> dict:
        return {**super().generation(), "tools": dict(self.tools) or None}

    def target(self, instance: dict) -> dict:
        raise NotImplementedError


class TeacherGenerator(_Generator):
    """A teacher target (#23). An instance needs one request (`request`) or several independent
    parts (`requests`, e.g. one grade per retrieval candidate). Each answer is parsed on its own
    (`parse_part`; Reject with the reason, which a retry feeds back to the teacher), and the parts
    are combined into the canonical target (`combine`). Offsets and item ids are computed in code
    (anchor.py), never copied from the teacher."""
    method = "teacher"
    prompt_version = "0"
    max_output_tokens = 1024        # budget of one request; the run config may override it
    temperature = 0.0
    checks: tuple = ()              # acceptance checks beyond the common validation (coverage)
    diagnostics: tuple = ()         # signals recorded as notes for the pilot analysis (#8), never gates
    limitations: tuple = ()

    def configure(self, settings: dict) -> None:
        """Per-task teacher settings from the run config (max_output_tokens, ...)."""
        if settings.get("max_output_tokens"):
            self.max_output_tokens = int(settings["max_output_tokens"])

    def prompt_template(self) -> str:
        """Everything of the prompt that does not depend on the instance (hashed into the
        generation key, so a changed prompt makes new records)."""
        raise NotImplementedError

    def generation(self) -> dict:
        return {**super().generation(), "prompt_version": self.prompt_version,
                "prompt_sha256": sha16(self.prompt_template())}

    def budget(self, n_words: int, per_word: float = 3.0, floor: int | None = None) -> int:
        """An output budget for a rewrite of an `n_words` input: `per_word` tokens a word, at
        least the configured max_output_tokens (or `floor`)."""
        return max(floor or self.max_output_tokens, int(n_words * per_word))

    def request(self, instance: dict) -> dict:
        raise NotImplementedError

    def requests(self, instance: dict) -> dict[str, dict]:
        """part -> runner request (without id). One part, "main", unless overridden."""
        return {"main": self.request(instance)}

    def parse(self, instance: dict, output: str) -> dict:
        raise NotImplementedError

    def parse_part(self, instance: dict, part: str, output: str):
        return self.parse(instance, output)

    def combine(self, instance: dict, values: dict) -> dict:
        """The canonical target from the parsed parts (raise Reject / Skip)."""
        return values["main"]

    def feedback(self, problems: list[str]) -> str:
        """The follow-up message of a retry after a rejected answer."""
        listed = "\n".join(f"- {p}" for p in problems)
        return ("Your answer does not meet the requirements:\n" + listed +
                "\n\nWrite the whole answer again, corrected, following all instructions above and in the "
                "same output format. Answer with the corrected answer only.")

    # notes about an answer (e.g. a removed preamble), recorded with the attempt
    def note(self, msg: str) -> None:
        self._notes = getattr(self, "_notes", []) + [msg]

    def take_notes(self) -> list[str]:
        notes, self._notes = getattr(self, "_notes", []), []
        return notes
