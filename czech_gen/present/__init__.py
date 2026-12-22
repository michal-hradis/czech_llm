"""Student-facing presentation of canonical records (#24): instruction pools, composition,
displayed identifiers, rendering API and training export. See docs/instructions.md.

    ids        displayed identifier schemes, target remapping, round trip
    compose    Presenter: one training example per (record, seed, epoch)
    pools      instruction core pools: generation, checks, deduplication, judging, report
    export     static export of runs to training messages
"""

from .compose import Presenter, load_spec  # noqa: F401
