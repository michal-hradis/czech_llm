"""The samplers and generators a run config can name: the #21 fixture examples and the teacher
task adapters of #23 (teacher_tasks.py). #22 adds its deterministic generators here."""

from __future__ import annotations

from . import fixtures, teacher_tasks

SAMPLERS = {**fixtures.SAMPLERS, **teacher_tasks.SAMPLERS}
GENERATORS = {**fixtures.GENERATORS, **teacher_tasks.GENERATORS}

_clash = (set(fixtures.SAMPLERS) & set(teacher_tasks.SAMPLERS)) | (set(fixtures.GENERATORS) & set(teacher_tasks.GENERATORS))
assert not _clash, f"registry name clash: {_clash}"


def coverage() -> list[dict]:
    """Supported teacher generators: name, version, prompt version, checks, limitations."""
    from .interfaces import TeacherGenerator
    out = []
    for name, cls in GENERATORS.items():
        g = cls(None)
        row = {"generator": name, "version": g.version, "method": g.method}
        if isinstance(g, TeacherGenerator):
            row.update(prompt_version=g.prompt_version, max_output_tokens=g.max_output_tokens,
                       checks=list(g.checks), limitations=list(g.limitations))
        out.append(row)
    return out
