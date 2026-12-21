"""Canonical record -> catalogue example, so the #3 renderers and format validators apply
unchanged (`czech_tasks.render.render_example`, `czech_tasks.checks.check_example_output`).

This is the hand-over point to #24: student-facing instructions, identifier variants and
training export build on `as_example` / `render_target`; they never call a teacher again.
"""

from __future__ import annotations

from czech_tasks import catalogue as catmod
from czech_tasks.checks import check_example_output
from czech_tasks.render import NotDetermined, render_example


def as_example(record: dict, rendering: str | None = None, cat: catmod.Catalogue | None = None) -> dict:
    if record.get("target") is None:
        raise ValueError(f"{record.get('record_id')}: no accepted target")
    task = (cat or catmod.load()).task(record["task_id"])
    rendering = rendering or catmod.default_representation(task, record["parameters"])
    return {"input": record["input"], "parameters": record["parameters"], "target": record["target"],
            "representation": rendering}


def render_target(record: dict, rendering: str | None = None, cat: catmod.Catalogue | None = None) -> str:
    """The canonical target in a rendering; raises NotDetermined if the rendering would lose or
    change information of this target."""
    cat = cat or catmod.load()
    task = cat.task(record["task_id"])
    ex = as_example(record, rendering, cat)
    return render_example(task, ex, ex["representation"])


def check_rendered(record: dict, output: str, rendering: str | None = None,
                   cat: catmod.Catalogue | None = None) -> list[str]:
    """Format and source-fidelity problems of an output in a rendering, in the record's input
    context (#3 validators)."""
    cat = cat or catmod.load()
    task = cat.task(record["task_id"])
    ex = as_example(record, rendering, cat)
    return check_example_output(task, ex, output, ex["representation"])


def applicable_renderings(record: dict, cat: catmod.Catalogue | None = None) -> dict[str, str | None]:
    """Supported renderings of the task -> None if applicable to this record, else the reason."""
    cat = cat or catmod.load()
    task = cat.task(record["task_id"])
    out = {}
    for r in task["representations"]["supported"]:
        try:
            render_target(record, r, cat)
            out[r] = None
        except NotDetermined as e:
            out[r] = str(e)
    return out
