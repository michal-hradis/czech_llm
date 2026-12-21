"""All registered samplers and generators: the #21 fixtures and the #22 task implementations
(det/). A run config names them under `sampler` / `generator`."""

from __future__ import annotations

from . import det, fixtures

SAMPLERS = {**fixtures.SAMPLERS, **det.SAMPLERS}
GENERATORS = {**fixtures.GENERATORS, **det.GENERATORS}
if len(SAMPLERS) != len(fixtures.SAMPLERS) + len(det.SAMPLERS) or \
        len(GENERATORS) != len(fixtures.GENERATORS) + len(det.GENERATORS):
    raise RuntimeError("duplicate sampler or generator name")
