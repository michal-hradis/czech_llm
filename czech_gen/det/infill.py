"""gen.infill with known targets (#22): masked spans of real clean text.

The removed text is the reference (one acceptable answer among many for sentence and paragraph
gaps; #3 evaluates those with a judge). Gaps are chosen where the context constrains them: a
word repeated elsewhere in the passage or a connective (word gaps), a non-initial sentence of a
paragraph (sentence gaps), a middle paragraph (paragraph gaps). Uncorrected OCR is never used
(the reference would contain OCR errors).
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, blocks_window, clean_kind, configured_values, main_text

CONNECTIVES = {"proto", "však", "avšak", "ale", "protože", "neboť", "tedy", "totiž", "také", "pak", "potom",
               "proto", "přesto", "zatímco", "aby", "když", "jestliže", "pokud", "nebo", "ani", "jenž", "který",
               "která", "které", "což", "kde", "kdy", "jako", "než", "tak", "takže", "ačkoli", "i", "a"}
MAX_GAPS = {"word": 3, "sentence": 2, "paragraph": 1}


def _word_gaps(text: str, n: int, rng) -> list[tuple[int, int]]:
    toks = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\w+", text) if not m.group().isdigit()]
    counts: dict[str, int] = {}
    for _, _, w in toks:
        counts[w.lower()] = counts.get(w.lower(), 0) + 1
    cands = [(a, b) for k, (a, b, w) in enumerate(toks) if k > 2 and
             ((len(w) >= 4 and counts[w.lower()] >= 2) or (w.lower() in CONNECTIVES and len(w) >= 3))]
    rng.shuffle(cands)
    out: list[tuple[int, int]] = []
    for a, b in cands:
        if len(out) >= n:
            break
        if all(abs(a - x) > 40 for x, _ in out):      # gaps apart from each other
            out.append((a, b))
    return sorted(out)


class InfillGaps(DetSampler):
    """Passages of clean contemporary or historical text with n_gaps masked units
    (transform mask_gaps). gap_unit phrase (needs a parser) and continuation are not generated."""
    name = "infill_gaps"
    version = "1"
    SUPPORTED = {"gap_unit": tuple(MAX_GAPS)}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        unit_vals = configured_values(spec, "gap_unit") or [p["default"] for p in task["parameters"]
                                                            if p["name"] == "gap_unit"]
        n_vals = [int(v) for v in configured_values(spec, "n_gaps") or [1]]
        for u in unit_vals:
            if u in MAX_GAPS and all(n > MAX_GAPS[u] for n in n_vals):
                raise SpecError(f"{task['id']}: gap_unit {u} has at most {MAX_GAPS[u]} gaps, "
                                f"the spec asks for {n_vals}")

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        unit = params["gap_unit"]
        n = int(params.get("n_gaps", 1))
        if n > MAX_GAPS[unit]:          # this draw combines a unit with too many gaps: no instance
            return None
        u = ctx.u(task["id"], "pos", doc["id"])
        rng = ctx.rng(task["id"], "gaps", doc["id"])
        span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=False)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        if unit == "word":
            gaps = _word_gaps(raw, n, rng)
        elif unit == "sentence":
            ss = [(a - span[0], b - span[0]) for a, b in units.sentence_spans(doc["text"], *span)]
            firsts = {a - span[0] for a, _ in units.block_spans(doc["text"]) if span[0] <= a < span[1]}
            cands = [s for s in ss if s[0] not in firsts and "\n" not in raw[s[0]:s[1]]
                     and 4 <= len(words(raw[s[0]:s[1]])) <= 50]
            rng.shuffle(cands)
            gaps = sorted(cands[:n])
        else:
            bs = [(a - span[0], b - span[0]) for a, b in units.block_spans(doc["text"]) if span[0] <= a < span[1]]
            gaps = [bs[rng.randrange(1, len(bs) - 1)]] if len(bs) >= 3 else []
        if len(gaps) < n:
            return None
        tp = {"gaps": [list(g) for g in gaps], "numbered": n > 1}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": apply_transform("mask_gaps", raw, tp)},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "mask_gaps", "params": tp}])


class MaskedOriginal(LocalGenerator):
    """The masked text (gap_only: one gap as is, several as "1: ...\\n2: ..."), or the whole
    original passage (full_text)."""
    name = "masked_original"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        original = main_text(self.pool, instance)
        if instance["parameters"].get("output_scope") == "full_text":
            return {"text": original}
        gaps = next(d for d in instance["derived"] if d["field"] == "text")["params"]["gaps"]
        parts = [original[a:b] for a, b in gaps]
        if any(not p.strip() for p in parts) or (len(parts) > 1 and any("\n" in p for p in parts)):
            raise Reject("an empty gap, or a multi-line gap among several")
        return {"text": parts[0] if len(parts) == 1 else "\n".join(f"{k}: {p}" for k, p in enumerate(parts, 1))}

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        n = len(re.findall(r"\[DOPLŇ(?: \d+)?\]", text))
        if n != rec["parameters"].get("n_gaps", 1):
            p.append(f"{n} gaps in the input, n_gaps={rec['parameters'].get('n_gaps')}")
        if rec["parameters"].get("output_scope") != "full_text":
            fills = [target["text"]] if n == 1 else [re.sub(r"^\d+: ", "", x) for x in target["text"].split("\n")]
            if len(fills) == n:
                it = iter(fills)
                filled = re.sub(r"\[DOPLŇ(?: \d+)?\]", lambda m: next(it), text)
                if filled != main_text(self.pool, rec):
                    p.append("filling the gaps does not give the source")
            else:
                p.append("the number of answers differs from the number of gaps")
        return p


SAMPLERS = [InfillGaps()]
GENERATORS = [MaskedOriginal]
TASKS = {"gen.infill": ("infill_gaps", "masked_original")}
