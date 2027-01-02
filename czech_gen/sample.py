"""Task eligibility, mixtures and seeded sampling of task instances.

A task spec (configs/generation/*.yaml, `tasks.<task_id>`):

    n: 200                         # instances wanted (raising it later extends the same sample)
    sampler: generic_text          # registry name (registry.py)
    generator: diacritics_strip    # registry name (registry.py)
    select: {text_origin: [...], period: [...], genre: [...], source: [...], requires: [...]}
                                   # narrows the catalogue's sources.select; never widens it
    route: teacher                 # optional: a generation route of the task (catalogue
                                   # generation.routes): its select and length_words replace the
                                   # task's, e.g. teacher annotation of unannotated text
    length_words: [40, 200]        # inside the catalogue's sources.length_words
    unit: passage                  # default: the catalogue's sources.unit
    parameters: {removal: full, period: {choice: {contemporary: 1, historical: 1}}}
    mixture: {by: period_group, weights: {historical: 2, contemporary: 1}}
    max_per_component: 1           # documents per split component within the task
    passages_per_document: 1       # passes over those documents (#9): non-overlapping main spans
    min_letter_ratio: 0.6
    max_nonword_share: 0.1         # optional: at most this share of tokens neither words nor numbers
                                   # (OCR debris, table fragments; #190)

Sampling goes through the eligible documents in a seeded hash order and fills a quota per
mixture cell (`round(n * w / sum(w))`). Each split component offers only its first
`max_per_component` documents of that order, whatever their cell, so each cell takes a prefix
of a fixed candidate list: a larger n keeps every earlier instance (incremental runs) without
exceeding the cap, and the same seed and pool always give the same instances.

With `passages_per_document: k`, the candidate list is gone through k times. Pass j > 0 draws
every position and parameter with the pass in the seed (SampleCtx.for_pass), and an instance
whose main span overlaps a span already taken from that document for the task (in an earlier
pass or in a continued run) is not used. A document therefore gives up to k distinct passages
per task, and the prefix property holds as before: each cell takes a prefix of the fixed
sequence of (pass, document) candidates.
"""

from __future__ import annotations

import random
import re
from collections import Counter

from czech_corpus.utils import guess_language, stable_hash, stable_unit
from czech_bench.cases import period_group
from czech_bench.text import letter_ratio
from czech_tasks import catalogue as catmod

from . import units
from .pool import FLAGS, SourcePool
from .schema import primary_source

_WORD = re.compile(r"[^\W\d_]{2,}")                  # two or more letters
_NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*\.?%?")
_ONE_LETTER_WORDS = frozenset("aikosuvz")           # Czech one-letter words; any capital (initials) passes
_SYMBOLS = frozenset("%§&+=×")
_EDGE = ".,;:!?()[]„“”\"'’‚‘»«-–—…"


def nonword_share(text: str) -> float:
    """The share of whitespace tokens that are neither a word (two or more letters, hyphens and
    dots inside allowed), a Czech one-letter word, a capital initial, a common symbol nor a number, after stripping edge
    punctuation: the debris of bad OCR, table fragments and stray symbols (#190)."""
    toks = text.split()
    if not toks:
        return 1.0
    bad = 0
    for t in toks:
        c = t.strip(_EDGE)
        if c in _ONE_LETTER_WORDS or c in _SYMBOLS or (len(c) == 1 and c.isupper()) or (c and _NUMBER.fullmatch(c)):
            continue
        if c and _WORD.fullmatch(c.replace("-", "").replace(".", "")):
            continue
        bad += 1
    return bad / len(toks)


SELECT_KEYS = ("genre", "text_origin", "period", "source", "requires")
MIXTURE_BY = {"period_group": lambda d: period_group(d.get("period")), "period": lambda d: d.get("period"),
              "source": lambda d: d["source"], "text_origin": lambda d: d["text_origin"],
              "genre": lambda d: d.get("genre")}
DATASET_RESOURCES = {"dataset_contemporary", "dataset_historical", "dataset_ocr"}


class SpecError(ValueError):
    pass


class SampleCtx:
    def __init__(self, pool: SourcePool, cat: catmod.Catalogue, seed: int = 0, mode: str | None = None):
        self.pool, self.cat, self.seed, self.mode = pool, cat, seed, mode     # mode: the run's

        self.pass_index = 0
        self.state: dict = {}       # a sampler's run state (shared by the passes): e.g. words already used

    def for_pass(self, k: int) -> "SampleCtx":
        """The context of pass k over the candidates (passages_per_document): pass 0 is this
        context; a later pass draws every position and parameter anew."""
        if k == 0:
            return self
        other = SampleCtx(self.pool, self.cat, self.seed, self.mode)
        other.pass_index = k
        other.state = self.state
        return other

    def _salt(self, parts: tuple) -> tuple:
        return parts + ("pass", self.pass_index) if self.pass_index else parts

    def u(self, *parts) -> float:
        return stable_unit(self.seed, *self._salt(parts))

    def rng(self, *parts) -> random.Random:
        return random.Random(stable_hash(self.seed, *self._salt(parts)))

    def text_ok(self, text: str, spec: dict) -> bool:
        if len(text) > spec.get("max_chars", 12000):
            return False
        if letter_ratio(text) < spec.get("min_letter_ratio", 0.6):
            return False
        if "max_nonword_share" in spec and nonword_share(text) > spec["max_nonword_share"]:
            return False
        return guess_language(text) == spec.get("language", "cs")

    def parameters(self, task: dict, spec: dict, doc: dict, **fixed) -> dict:
        """Semantic parameters: fixed ones, then the spec's (a value or {choice: {value: weight}},
        drawn per document), then catalogue defaults."""
        out = {}
        defs = {p["name"]: p for p in task.get("parameters") or []}
        for name, p in defs.items():
            if name in fixed:
                out[name] = fixed[name]
            elif name in (spec.get("parameters") or {}):
                v = spec["parameters"][name]
                if isinstance(v, dict) and "choice" in v:
                    vals, ws = zip(*v["choice"].items())
                    v = self.rng(task["id"], "param", name, doc["id"]).choices(vals, ws)[0]
                out[name] = v
            elif "default" in p:
                out[name] = p["default"]
        return out


# ----------------------------------------------------------------------------- eligibility

def param_allowed(pdef: dict, value) -> bool:
    vals = pdef.get("values")
    if vals is None:
        return True
    if isinstance(vals, list):
        if isinstance(value, list):        # a multi-valued parameter (e.g. requested features)
            return bool(value) and all(v in vals for v in value)
        return value in vals
    if isinstance(vals, str) and "-" in vals:              # "3-8": an integer range
        lo, _, hi = vals.partition("-")
        try:
            return isinstance(value, int) and int(lo) <= value <= int(hi)
        except ValueError:
            return True                                    # free-form description
    return True


def resolve_spec(cat: catmod.Catalogue, task_id: str, spec: dict) -> dict:
    """The spec completed from the catalogue, or SpecError if it asks for something the task does
    not allow (other sources than the catalogue's selection, unknown parameters or values,
    lengths outside the catalogue's range)."""
    try:
        task = cat.task(task_id)
    except KeyError:
        raise SpecError(f"{task_id}: not in the catalogue") from None
    src = dict(task["sources"])
    if not DATASET_RESOURCES & set(src.get("resources") or []):
        raise SpecError(f"{task_id}: the catalogue names no dataset source for this task")
    route = spec.get("route")
    if route is not None:          # another generation route: its own source selection and lengths
        routes = task["generation"].get("routes") or {}
        if route not in routes:
            raise SpecError(f"{task_id}: unknown route {route!r} (routes: {sorted(routes)})")
        src["select"] = routes[route].get("select") or {}
        src["length_words"] = routes[route].get("length_words") or src.get("length_words")
    csel = dict(src.get("select") or {})
    sel = dict(spec.get("select") or {})
    for k, v in sel.items():
        if k not in SELECT_KEYS:
            raise SpecError(f"{task_id}: unknown select key {k!r}")
        if k == "requires":
            bad = [f for f in v if f not in FLAGS]
            if bad:
                raise SpecError(f"{task_id}: unknown document flags {bad}")
        elif k in csel and not set(v) <= set(csel[k]):
            raise SpecError(f"{task_id}: select.{k} {sorted(set(v) - set(csel[k]))} outside the catalogue's {csel[k]}")
    merged = {k: v for k, v in csel.items() if k in SELECT_KEYS}
    merged.update({k: v for k, v in sel.items() if k != "requires"})
    merged["requires"] = sorted(set(csel.get("requires") or []) | set(sel.get("requires") or []))
    clo, chi = src.get("length_words") or [1, 10**6]
    lo, hi = spec.get("length_words") or [clo, chi]
    if lo < clo or hi > chi or lo > hi:
        raise SpecError(f"{task_id}: length_words {[lo, hi]} outside the catalogue's {[clo, chi]}")
    defs = {p["name"]: p for p in task.get("parameters") or []}
    for name, v in (spec.get("parameters") or {}).items():
        if name not in defs:
            raise SpecError(f"{task_id}: unknown parameter {name!r}")
        vals = list(v["choice"]) if isinstance(v, dict) and "choice" in v else [v]
        bad = [x for x in vals if not param_allowed(defs[name], x)]
        if bad:
            raise SpecError(f"{task_id}: parameter {name}: values {bad} not allowed")
    mix = spec.get("mixture")
    if mix and mix.get("by") not in MIXTURE_BY:
        raise SpecError(f"{task_id}: mixture.by must be one of {sorted(MIXTURE_BY)}")
    out = dict(spec)
    out.update(task_id=task_id, select=merged, length_words=[lo, hi], unit=spec.get("unit") or src["unit"],
               max_per_component=int(spec.get("max_per_component", 1)), n=int(spec.get("n", 0)))
    return out


def quotas(n: int, mixture: dict | None) -> dict[str, int]:
    if not mixture:
        return {"all": n}
    w = mixture["weights"]
    tot = sum(w.values())
    return {k: int(round(n * v / tot)) for k, v in w.items()}


def stratum_of(doc: dict, mixture: dict | None) -> str | None:
    if not mixture:
        return "all"
    cell = MIXTURE_BY[mixture["by"]](doc)
    return cell if cell in mixture["weights"] else None


def _overlaps(span: tuple[int, int], taken: list) -> bool:
    return any(span[0] < b and a < span[1] for a, b in taken)


def sample_task(ctx: SampleCtx, spec: dict, sampler, used: dict | set | None = None) -> tuple[list[dict], dict]:
    """Instances for one resolved spec, and statistics (eligible documents, per-cell counts,
    cells left short). `used`: documents this task already used in continued runs (a set, or a
    dict document -> main spans). With one passage per document they are not sampled again but
    still count towards max_per_component, so a continuation with the same spec and seed gives
    exactly the instances a larger n would have added. With passages_per_document > 1, only
    their spans are avoided (a dict is needed)."""
    task = ctx.cat.task(spec["task_id"])
    mixture = spec.get("mixture")
    left = quotas(spec["n"], mixture)
    want = dict(left)
    eligible = ctx.pool.eligible(spec["select"])
    order = sorted(eligible, key=lambda d: ctx.u(task["id"], "order", d["id"]))
    # A component contributes its first max_per_component documents of the order, whatever their
    # cell. The candidates therefore do not depend on n or on other cells' quotas, and each cell
    # takes a prefix of its own candidates: a larger n only adds instances, within the cap.
    per_comp: Counter = Counter()
    candidates = []
    for d in order:
        if per_comp[d["component"]] < spec["max_per_component"]:
            per_comp[d["component"]] += 1
            candidates.append(d)
    passes = int(spec.get("passages_per_document", 1))
    if passes < 1:
        raise SpecError(f"{spec['task_id']}: passages_per_document must be at least 1")
    if passes > 1 and used and not isinstance(used, dict):
        raise SpecError(f"{spec['task_id']}: passages_per_document needs the spans of the continued runs")
    taken: dict[str, list] = {k: list(v) for k, v in used.items()} if passes > 1 and used else {}
    out, tried, no_input, skipped_used, overlapping = [], 0, 0, 0, 0
    for k in range(passes):
        pctx = ctx.for_pass(k)
        for d in candidates:
            if all(v <= 0 for v in left.values()):
                break
            if passes == 1 and used and d["id"] in used:
                skipped_used += 1
                continue
            cell = stratum_of(d, mixture)
            if cell is None or left.get(cell, 0) <= 0:
                continue
            tried += 1
            inst = sampler.make(pctx, task, spec, d, {"cell": cell, **({"by": mixture["by"]} if mixture else {})})
            if inst is None:
                no_input += 1
                continue
            primary = primary_source(inst)
            if primary is None or primary["doc_id"] != d["id"]:
                raise ValueError(f"sampler {sampler.name}: the primary source of {inst['instance_id']} must be the "
                                 f"sampled document {d['id']} (role main, or context without a main source)")
            if passes > 1:
                span = (primary["start"], primary["end"])
                if _overlaps(span, taken.get(d["id"], [])):
                    overlapping += 1
                    continue
                taken.setdefault(d["id"], []).append(span)
            left[cell] -= 1
            out.append(inst)
    got = Counter(i["strata"]["cell"] for i in out)
    stats = {"eligible_documents": len(eligible), "documents_tried": tried, "no_suitable_input": no_input,
             "wanted": want, "sampled": dict(got),
             "short": {k: want[k] - got.get(k, 0) for k in want if got.get(k, 0) < want[k]}}
    if used is not None and passes == 1:
        stats["used_in_continued_runs"] = skipped_used
    if passes > 1:
        stats["overlapping_spans"] = overlapping
    return out, stats
