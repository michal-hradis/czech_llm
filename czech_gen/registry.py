"""The samplers and generators a run config can name: the #21 fixture examples, the deterministic
and annotation-based generators of #22 (det/) and the teacher task adapters of #23
(teacher_tasks.py, morph_teacher.py), the #34 teacher generators (teacher_ext/), the query/retrieval
generators of #35 (rag/) and the evaluation tasks of #36 (evaluation/)."""

from __future__ import annotations

from . import det, evaluation, fixtures, morph_teacher, rag, teacher_ext, teacher_tasks

_PARTS = (fixtures, det, teacher_tasks, morph_teacher, teacher_ext, rag, evaluation)
SAMPLERS = {k: v for m in _PARTS for k, v in m.SAMPLERS.items()}
GENERATORS = {k: v for m in _PARTS for k, v in m.GENERATORS.items()}
if len(SAMPLERS) != sum(len(m.SAMPLERS) for m in _PARTS) or \
        len(GENERATORS) != sum(len(m.GENERATORS) for m in _PARTS):
    raise RuntimeError("duplicate sampler or generator name")


def coverage() -> list[dict]:
    """Every registered generator: name, version, method; for teachers the prompt version,
    output budget, checks, diagnostics and limitations."""
    from .interfaces import TeacherGenerator
    out = []
    for name, cls in GENERATORS.items():
        g = cls(None)
        row = {"generator": name, "version": g.version, "method": g.method}
        if isinstance(g, TeacherGenerator):
            row.update(prompt_version=g.prompt_version, max_output_tokens=g.max_output_tokens,
                       checks=list(g.checks),
                       diagnostics=list(getattr(g, "diagnostics", ())), limitations=list(g.limitations))
        out.append(row)
    return out
