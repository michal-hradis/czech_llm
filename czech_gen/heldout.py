"""Held-out compositions (variation.yaml#heldout.compositions, #107): never training data.

The catalogue reserves whole compositions (comp.ocr_extract_normalize, comp.translate_extracted)
for evaluating generalization: "Training generation must import this list and refuse to emit
held-out combinations." Their generators exist only as an evaluation route, and every path to
training data fails closed:

* **Run.** A run config that lists a held-out composition must state `purpose:
  heldout_evaluation`, and such a run may not read the train split (only `validation`), so
  neither its composite records nor the upstream records it annotates on the way (ext.ner,
  ext.keyphrases) come from training documents. The purpose is in the run fingerprint and in
  every record's provenance.
* **Export.** `training_problem` refuses a record of a held-out composition, and any record of a
  held-out evaluation run, whatever the export options (also with allow_smoke).
* **Presentation.** The presenter never presents such a record and never uses one as a
  demonstration (`training_problem` on the primary record and on every demonstration).
* **Training.** czech_train refuses an export row whose task is a held-out composition.

Evaluation renders these records with the catalogue's (held-out) instructions in a later
benchmark version (`heldout_composition` slice), not with the training presenter.
"""

from __future__ import annotations

from functools import lru_cache

PURPOSES = ("training", "heldout_evaluation")
EVALUATION = "heldout_evaluation"
EVALUATION_SPLITS = ("validation",)


@lru_cache(maxsize=1)
def _default() -> frozenset:
    from czech_tasks import catalogue as catmod
    return compositions(catmod.load())


def compositions(cat=None) -> frozenset:
    """The held-out composition task ids of the catalogue (default: the repository's)."""
    if cat is None:
        return _default()
    return frozenset((cat.variation.get("heldout") or {}).get("compositions") or [])


def run_purpose(cfg: dict) -> str:
    """The purpose a run config states (default training)."""
    p = cfg.get("purpose", "training")
    if p not in PURPOSES:
        raise ValueError(f"purpose must be one of {list(PURPOSES)} (got {p!r})")
    return p


def check_run(cfg: dict, cat, splits) -> str:
    """The run's purpose; refuses a held-out composition in a training run and a held-out
    evaluation run that reads other splits than validation."""
    purpose = run_purpose(cfg)
    held = sorted(t for t in cfg.get("tasks") or {} if t in compositions(cat))
    if held and purpose != EVALUATION:
        raise ValueError(f"{held}: held-out compositions (variation.yaml#heldout) are never generated for training; "
                         f"a run that evaluates them states purpose: {EVALUATION}")
    if purpose == EVALUATION:
        bad = [s for s in splits if s not in EVALUATION_SPLITS]
        if bad:
            raise ValueError(f"a {EVALUATION} run reads only the {list(EVALUATION_SPLITS)} split (not {bad})")
    return purpose


def training_problem(rec: dict, cat=None) -> str | None:
    """Why a record may never be training data (None: no held-out reason)."""
    if rec.get("task_id") in compositions(cat):
        return f"held-out composition {rec['task_id']}"
    if (rec.get("provenance") or {}).get("purpose", "training") != "training":
        return f"{rec['provenance']['purpose']} run"
    return None
