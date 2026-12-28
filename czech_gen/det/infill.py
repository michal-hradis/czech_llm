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
from . import ud
from .common import DetSampler, blocks_window, clean_kind, configured_values, main_text

CONNECTIVES = {"proto", "však", "avšak", "ale", "protože", "neboť", "tedy", "totiž", "také", "pak", "potom",
               "proto", "přesto", "zatímco", "aby", "když", "jestliže", "pokud", "nebo", "ani", "jenž", "který",
               "která", "které", "což", "kde", "kdy", "jako", "než", "tak", "takže", "ačkoli", "i", "a"}
MAX_GAPS = {"word": 3, "phrase": 2, "sentence": 2, "paragraph": 1}
PHRASE_WORDS = (2, 5)
PHRASE_HEADS = ("NOUN", "PROPN")
PHRASE_INNER = {"NOUN", "PROPN", "ADJ", "ADP", "DET", "PRON", "ADV", "CCONJ"}       # no verbs, numerals, punctuation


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


def _phrase_gaps(doc: dict, span: tuple[int, int], n: int, rng) -> list[tuple[int, int]]:
    """gap_unit phrase (#28), UD treebank documents only: a nominal phrase of the manual
    dependencies (a noun or proper noun with its whole subtree, PHRASE_WORDS words, contiguous,
    of nouns, adjectives, prepositions, determiners, pronouns, adverbs and conjunctions only: no
    verb, numeral or punctuation, so no clause or new number is masked) that is not the start of
    its sentence and whose head lemma occurs elsewhere in the passage (the context constrains
    it). Offsets relative to the span; gaps 40 characters apart."""
    from .syntax import Tree, _sentence_tokens
    sents = [(a, b) for (a, b), _ in (ud.sentences(doc) or []) if a >= span[0] and b <= span[1]]
    toks_of = []
    for a, b in sents:
        toks = _sentence_tokens(doc, (a, b))
        if toks:
            toks_of.append((a, toks))
    lemmas: dict[str, int] = {}
    for _, toks in toks_of:
        for t in toks:
            lemmas[t["lemma"].lower()] = lemmas.get(t["lemma"].lower(), 0) + 1
    cands = []
    for a, toks in toks_of:
        try:
            tree = Tree(toks)
        except ValueError:
            continue
        for k, t in enumerate(toks):
            if t["upos"] not in PHRASE_HEADS or t["deprel"] in ("flat", "fixed", "compound", "flat:foreign") \
                    or lemmas.get(t["lemma"].lower(), 0) < 2:
                continue
            sub = sorted(tree.subtree(k))
            if not PHRASE_WORDS[0] <= len(sub) <= PHRASE_WORDS[1] or sub[-1] - sub[0] + 1 != len(sub) or sub[0] == 0:
                continue
            if any(toks[j]["upos"] not in PHRASE_INNER for j in sub if j != k):
                continue
            if toks[sub[0]]["upos"] in ("CCONJ", "ADV") or toks[sub[-1]]["upos"] in ("CCONJ", "ADP"):
                continue
            x, y = a + toks[sub[0]]["start"] - span[0], a + toks[sub[-1]]["end"] - span[0]
            cands.append((x, y))
    rng.shuffle(cands)
    out: list[tuple[int, int]] = []
    for x, y in cands:
        if len(out) >= n:
            break
        if all(y + 40 < c or x > d + 40 for c, d in out):
            out.append((x, y))
    return sorted(out)


class InfillGaps(DetSampler):
    """Passages of clean contemporary or historical text with n_gaps masked units
    (transform mask_gaps). gap_unit phrase (#28) only in UD treebank documents (_phrase_gaps).
    continuation is not generated: gen.continue (#137) continues a passage with its human-written
    original."""
    name = "infill_gaps"
    version = "2"           # 2: phrase gaps (#28)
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
        elif unit == "phrase":
            if ud.sentences(doc) is None:
                return None
            gaps = _phrase_gaps(doc, span, n, rng)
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
