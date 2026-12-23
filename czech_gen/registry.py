"""The samplers and generators a run config can name: the #21 fixture examples, the deterministic
and annotation-based generators of #22 (det/) and the teacher task adapters of #23
(teacher_tasks.py, morph_teacher.py), the #34 teacher generators (teacher_ext/), the query/retrieval
generators of #35 (rag/), the evaluation tasks of #36 (evaluation/) and the held-out composition
routes of #107 (heldout_tasks.py: evaluation runs only, czech_gen.heldout)."""

from __future__ import annotations

from . import det, evaluation, fixtures, heldout_tasks, morph_teacher, rag, teacher_ext, teacher_tasks

_PARTS = (fixtures, det, teacher_tasks, morph_teacher, teacher_ext, rag, evaluation, heldout_tasks)
SAMPLERS = {k: v for m in _PARTS for k, v in m.SAMPLERS.items()}
GENERATORS = {k: v for m in _PARTS for k, v in m.GENERATORS.items()}
if len(SAMPLERS) != sum(len(m.SAMPLERS) for m in _PARTS) or \
        len(GENERATORS) != sum(len(m.GENERATORS) for m in _PARTS):
    raise RuntimeError("duplicate sampler or generator name")


def _module_names(part, attr: str) -> list[str]:
    out = []
    for mod in getattr(part, "MODULES", ()):
        x = getattr(mod, attr, ())
        out += list(x) if isinstance(x, dict) else [c.name for c in x]
    return out


# within a part the modules' lists are merged into one dict, where a repeated name would silently
# replace another module's sampler or generator
for _part in _PARTS:
    for _attr in ("SAMPLERS", "GENERATORS"):
        _n = _module_names(_part, _attr)
        if len(_n) != len(set(_n)):
            raise RuntimeError(f"duplicate {_attr[:-1].lower()} name in {_part.__name__}: "
                               f"{sorted({x for x in _n if _n.count(x) > 1})}")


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
