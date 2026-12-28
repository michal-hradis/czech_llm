"""Correction tasks with known targets (#22).

The target is always a text the dataset already holds: the clean original of a deterministic
corruption (diacritics, layout, spelling, letter case, punctuation, synthetic OCR noise), or the manual
transcription of a real OCR page aligned to it. Corruptions are recorded transforms of the source
span (seed and settings), so the input is recomputed by validation.

Real OCR (input_kind aligned_real) and synthetic noise (input_kind synthetic) are told apart by
the parameter and by the record's sources: an aligned record has a `reference` source, the
transcription span the target comes from.
"""

from __future__ import annotations

import gzip
import random
import re
from collections import Counter

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from czech_bench import corrupt
from czech_bench.text import looks_clean, strip_diacritics, words
from czech_corpus.utils import DATA_ROOT

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..pool import ExcludedDocument
from ..schema import make_instance, sha16, source_ref
from ..transforms import apply as apply_transform
from ..transforms import recase_char, recase_t, remove_punctuation_t
from .common import (ALIGN_TOOL, DetSampler, RestoreOriginal, apply_edits, blocks_window, changed_word_ratio,
                     char_edits, check_text_edit, clean_kind, configured_values, main_text, restore_edits, seed_of)


def _passage(doc: dict, u: float, spec: dict, single_line: bool = False) -> tuple[int, int] | None:
    span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=single_line)
    if span is None and not single_line:
        span = units.passage(doc["text"], u, tuple(spec["length_words"]))
    return span


def _instance(ctx, task, spec, doc, stratum, span, params, derived=None, text=None, extra_sources=(),
              sampler=None):
    raw = doc["text"][span[0]:span[1]]
    return make_instance(task_id=task["id"], parameters=params, input={"text": raw if text is None else text},
                         sources=[source_ref(doc, span, "main", "text"), *extra_sources], sampler=sampler.info(),
                         seed=ctx.seed, strata=stratum, derived=derived or [])


# ----------------------------------------------------------------------------- diacritics

class StripDiacritics(DetSampler):
    """corr.diacritics_restore: a clean passage (contemporary edited text or a historical
    transcription), stripped fully, partially (a seeded 30-70 % of the words) or not at all."""
    name = "strip_diacritics"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        kind = clean_kind(doc)
        if kind is None:
            return None
        span = _passage(doc, ctx.u(task["id"], "pos", doc["id"]), spec)
        if span is None or not looks_clean(doc["text"][span[0]:span[1]]):
            return None
        params = self.params(ctx, task, spec, doc, period=kind)
        if params is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if params["removal"] == "none":
            return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self)
        share = 1.0 if params["removal"] == "full" else round(0.3 + 0.4 * ctx.u(task["id"], "share", doc["id"]), 3)
        tp = {"share": share, "seed": seed_of(ctx, task["id"], "strip", doc["id"])}
        text = apply_transform("strip_diacritics", raw, tp)
        if text == raw:
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": "strip_diacritics", "params": tp}])


class RestoreDiacritics(RestoreOriginal):
    name = "restore_diacritics"

    def validate(self, rec, target):
        p = super().validate(rec, target)
        inp = rec["input"]["text"]
        if strip_diacritics(target["text"]) != strip_diacritics(inp) or len(target["text"]) != len(inp):
            p.append("input and target differ in more than diacritics")
        if rec["parameters"]["removal"] == "none" and target["edits"]:
            p.append("removal=none, but the input was changed")
        return p


# ----------------------------------------------------------------------------- layout

class LayoutReflow(DetSampler):
    """corr.whitespace_hyphenation: whole single-line paragraphs of clean text laid out as a
    narrow printed column (real hyphens are never split). By operations:

    * all: Czech line-end hyphenation plus 0-2 glued or split words; the target is the original
      paragraphs;
    * word_boundaries: only 1-3 glued or split words, no line breaks;
    * join_lines (#28): the column without boundary errors, hyphenated at line ends in half of
      the inputs (joining the lines then removes the hyphenation); the target is the original
      paragraphs;
    * dehyphenate (#28): the hyphenated column without boundary errors; the target keeps the
      layout lines and only rejoins the hyphenated words (dehyphenated()).

    keep_paragraphs false (#28/#136, join_lines and all only): the target joins the paragraphs
    into one. A share of the inputs (spec unchanged_share, default 0.08) is left as is."""
    name = "layout_reflow"
    version = "2"           # 2: join_lines, dehyphenate, keep_paragraphs false (#28)
    SUPPORTED = {"operations": ("all", "word_boundaries", "join_lines", "dehyphenate"), "keep_paragraphs": (True, False)}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        u = ctx.u(task["id"], "pos", doc["id"])
        span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=True, max_blocks=6)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        params = self.params(ctx, task, spec, doc)
        op = params["operations"]
        if op not in ("join_lines", "all"):
            params["keep_paragraphs"] = True          # nothing joins paragraphs: the clause is not stated
        elif params.get("keep_paragraphs") is False and "\n\n" not in raw:
            return None                               # one paragraph: false would mean nothing
        if ctx.u(task["id"], "unchanged", doc["id"]) < spec.get("unchanged_share", 0.08):
            if op == "dehyphenate" or (op in ("join_lines", "all") and params.get("keep_paragraphs") is False):
                return None                           # paragraphs to join, or nothing for dehyphenate to show
            return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self)
        rng = ctx.rng(task["id"], "layout", doc["id"])
        seed = seed_of(ctx, task["id"], "reflow", doc["id"])
        if op == "all":
            tp = {"width": rng.randint(28, 60), "seed": seed, "boundary_errors": rng.randint(0, 2)}
        elif op == "word_boundaries":
            tp = {"width": 10**6, "seed": seed, "boundary_errors": rng.randint(1, 3)}
        elif op == "join_lines":
            tp = {"width": rng.randint(28, 60), "seed": seed, "boundary_errors": 0}
            if rng.random() < 0.5:
                tp["hyphenate"] = False
        else:
            tp = {"width": rng.randint(28, 60), "seed": seed, "boundary_errors": 0}
        text = apply_transform("reflow", raw, tp)
        if text == raw or (op == "all" and "-\n" not in text) or \
                (op == "dehyphenate" and not _HYPHEN_BREAK.search(text)) or \
                (op == "join_lines" and text.count("\n") <= raw.count("\n")):
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": "reflow", "params": tp}])


def _letters(s: str) -> str:
    return re.sub(r"[\s\-]", "", s)


_HYPHEN_BREAK = re.compile(r"(?<=\w)-\n")


def dehyphenated(text: str) -> str:
    """The column with every line-end hyphenation rejoined and the layout lines otherwise kept:
    the second part of the word (with its punctuation) moves up to the end of the line, and a
    line it leaves empty disappears. Only for reflowed inputs, where a hyphen at a line end after
    a letter is always a hyphenation (reflow never splits a word with a real hyphen)."""
    pars = []
    for par in text.split("\n\n"):
        lines = par.split("\n")
        i = 0
        while i < len(lines):
            while i + 1 < len(lines) and re.search(r"\w-$", lines[i]):
                head, _, rest = lines[i + 1].partition(" ")
                lines[i] = lines[i][:-1] + head
                if rest:
                    lines[i + 1] = rest
                else:
                    del lines[i + 1]
            i += 1
        pars.append("\n".join(lines))
    return "\n\n".join(pars)


class RestoreLayout(RestoreOriginal):
    """The original paragraphs (joined into one with keep_paragraphs false), or for dehyphenate
    the input with the hyphenated words rejoined (dehyphenated). Edits from a character alignment
    widened to tokens (common.char_edits): word-level alignment cannot express line breaks
    between unchanged words."""
    name = "restore_layout"
    version = "3"           # 3: dehyphenate, keep_paragraphs false (#28)
    tools = {"align": "czech_gen.det.common.char_edits (rapidfuzz character Levenshtein)"}

    def target(self, instance):
        p = instance["parameters"]
        if p.get("operations") == "dehyphenate":
            original = dehyphenated(instance["input"]["text"])
        else:
            original = main_text(self.pool, instance)
            if p.get("keep_paragraphs") is False:
                original = re.sub(r"\s*\n\s*\n\s*", " ", original)
        return {"text": original, "edits": char_edits(instance["input"]["text"], original)}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if _letters(target["text"]) != _letters(rec["input"]["text"]):
            p.append("input and target differ in more than spaces, hyphens and line breaks")
        op = rec["parameters"].get("operations")
        if op == "dehyphenate":
            if _HYPHEN_BREAK.search(target["text"]):
                p.append("dehyphenate: a hyphenation is left")
            if target["text"].replace("\n", " ").split() != \
                    _HYPHEN_BREAK.sub("", rec["input"]["text"]).replace("\n", " ").split():
                p.append("dehyphenate: the words differ from the input's rejoined words")
        if op in ("join_lines", "all") and "\n" in target["text"].replace("\n\n", ""):
            p.append(f"{op}: a layout line break is left in the target")
        if rec["parameters"].get("keep_paragraphs") is False and "\n" in target["text"]:
            p.append("keep_paragraphs false, but the target has a paragraph break")
        return p


# ----------------------------------------------------------------------------- spelling

EDIT_TYPES = {"typo", "i_y", "mne_me", "prefix_s_z", "capitalization", "u_ring", "other_orthography"}
_RULE_TYPE = {"bje_be": "other_orthography", "doubled": "other_orthography"}
ERROR_GROUPS = {"typos": {"typo"}, "orthography": {"i_y", "mne_me", "prefix_s_z", "u_ring", "other_orthography"},
                "capitalization": {"capitalization"}, "all": EDIT_TYPES}
LEXICON_MIN = 3


def lexicon(pool) -> tuple[set[str], str]:
    """Case-folded word forms seen at least LEXICON_MIN times in the non-OCR documents of the
    pool, and a hash of the list. A corrupted word in this list is a real word (byli/bily) and is
    never produced. Cached per pool (dataset build and exclusions) under DATA_ROOT."""
    key = sha16({"build": pool.dataset_build_sha256, "exclusions": pool.exclusions.sha256,
                 "splits": sorted(pool.splits), "min": LEXICON_MIN, "n": len(pool)})
    memo = getattr(pool, "_lexicon_memo", None)
    if memo and memo[0] == key:
        return memo[1], memo[2]
    path = DATA_ROOT / "generation" / "cache" / f"lexicon-{key}.txt.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            lex = set(f.read().split("\n"))
    else:
        cnt: Counter = Counter()
        for d in pool.docs():
            if d["text_origin"] != "ocr":
                cnt.update(w.lower() for w in words(d["text"]))
        lex = {w for w, c in cnt.items() if c >= LEXICON_MIN}
        if pool.dataset_build_sha256:                 # not for synthetic test pools
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                f.write("\n".join(sorted(lex)))
            tmp.replace(path)
    digest = sha16(sorted(lex))
    pool._lexicon_memo = (key, lex, digest)
    return lex, digest


def _sentence_initial(text: str, s: int) -> bool:
    before = text[:s].rstrip(" \t\"„“(«»")
    return not before or before[-1] in ".!?…\n"


def spelling_edits(text: str, n: int, rng, lex: set[str], types: set[str]) -> list[list]:
    """n misspelled words as [start, end, misspelling, type] in text coordinates. Rule-based
    orthography errors (i/y, mě/mně, s-/z-, ú/ů, bje/bě, doubled n), keyboard typos and
    capitalization; a misspelling that is a known word form is never used (except for
    capitalization, which changes only the case)."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\W\d_]{3,}", text)]
    rng.shuffle(spans)
    out = []
    for s, e in spans:
        if len(out) >= n:
            break
        w = text[s:e]
        if w.isupper() and len(w) > 1:                 # acronyms
            continue
        cands: list[tuple[str, str]] = []
        lw = w.lower()
        if types & ERROR_GROUPS["orthography"]:
            for pat, rep, typ in corrupt.SPELLING_RULES:
                typ = _RULE_TYPE.get(typ, typ)
                if typ in types:
                    cands += [(lw[:m.start()] + rep + lw[m.end():], typ) for m in re.finditer(pat, lw)]
        if "typo" in types:
            t = corrupt._typo(lw, rng)
            if t:
                cands.append((t, "typo"))
        rng.shuffle(cands)
        new = None
        for c, typ in cands:
            if c != lw and c not in lex:
                new = ((c[:1].upper() + c[1:]) if w[:1].isupper() else c, typ)
                break
        if new is None and "capitalization" in types and w[:1].isupper() and w[1:].islower():
            new = (lw, "capitalization")                # "praha", or a lower-case sentence start
        elif new is None and "capitalization" in types and w.islower() and not _sentence_initial(text, s) \
                and rng.random() < 0.3:
            new = (w[:1].upper() + w[1:], "capitalization")
        if new:
            out.append([s, e, new[0], new[1]])
    return sorted(out)


class SpellingNoise(DetSampler):
    """corr.spelling_correct: clean contemporary text with n_errors typed misspellings. The
    corruption is recorded as explicit replacements (transform replace_spans) with its recipe
    (seed, error types, lexicon hash): the lexicon depends on the pool, the replacements do not."""
    name = "spelling_noise"
    version = "1"

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        from ..interfaces import configured_values
        from ..sample import SpecError
        only = [v for v in configured_values(spec, task, "correct_only") or [] if v != "all"]
        if only and (configured_values(spec, task, "error_types") or []) != ["all"]:
            raise SpecError(f"{task['id']}: correct_only {only} needs error_types all (mixed errors)")

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "contemporary":
            return None
        span = _passage(doc, ctx.u(task["id"], "pos", doc["id"]), spec)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        params = self.params(ctx, task, spec, doc)
        if "n_errors" not in params:        # not configured: uniform over the catalogue's 0-8
            params["n_errors"] = ctx.rng(task["id"], "n_errors", doc["id"]).randint(0, 8)
        n = int(params["n_errors"])
        if n == 0:
            return _instance(ctx, task, spec, doc, stratum, span, {**params, "n_errors": 0}, sampler=self)
        lex, digest = lexicon(ctx.pool)
        seed = seed_of(ctx, task["id"], "spell", doc["id"])

        edits = spelling_edits(raw, n, random.Random(seed), lex, ERROR_GROUPS[params["error_types"]])
        if len(edits) < n:
            return None
        only = params.get("correct_only", "all")
        if only != "all":
            # #136 scope variant: mixed errors, at least one of another kind (it stays in the target)
            if params["error_types"] != "all" or all(e[3] in ERROR_GROUPS[only] for e in edits):
                return None
            # none of the requested kind (the answer is the unchanged input) only in only_none_share
            if not any(e[3] in ERROR_GROUPS[only] for e in edits) and \
                    ctx.u(task["id"], "only_none", doc["id"]) >= spec.get("only_none_share", 0.15):
                return None
        tp = {"edits": edits, "recipe": {"rule": f"{self.name}-{self.version}", "seed": seed,
                                         "error_types": params["error_types"],
                                         "lexicon": {"min_count": LEXICON_MIN, "sha16": digest}}}
        text = apply_transform("replace_spans", raw, tp)
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}])


class SpellingTarget(LocalGenerator):
    """The original text; one typed edit per corrupted word (the inverse of the corruption)."""
    name = "spelling_inverse"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        original = main_text(self.pool, instance)
        d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
        only = ERROR_GROUPS[instance["parameters"].get("correct_only", "all")]
        edits, shift, text, last = [], 0, [], 0
        for s, e, new, typ in (d["params"]["edits"] if d else []):
            # with correct_only, an error of another kind stays in the target (#136)
            fix = typ in only
            a = s + shift
            text.append(original[last:s] + (original[s:e] if fix else new))
            last = e
            if fix:
                edits.append({"original": new, "replacement": original[s:e], "start": a, "end": a + len(new),
                              "type": typ})
            shift += len(new) - (e - s)
        text.append(original[last:])
        return {"text": "".join(text), "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, EDIT_TYPES)
        only = rec["parameters"].get("correct_only", "all")
        if only == "all" and len(target["edits"]) != rec["parameters"].get("n_errors", 0):
            p.append(f"{len(target['edits'])} edits, n_errors={rec['parameters'].get('n_errors')}")
        if only != "all":
            p += [f"edit type {e['type']} outside correct_only" for e in target["edits"]
                  if e["type"] not in ERROR_GROUPS[only]]
        allowed = ERROR_GROUPS[rec["parameters"]["error_types"]]
        p += [f"edit type {e['type']} outside error_types" for e in target["edits"] if e["type"] not in allowed]
        return p


# ----------------------------------------------------------------------------- capitalization

CASE_MODES = ("lowercase", "uppercase", "sentence_start", "names", "mixed", "none")
_LETTERS = re.compile(r"[^\W\d_]+")


def case_fold(text: str) -> str:
    """The text with every letter that lower-cases to one letter lower-cased: input and target of
    a case restoration agree on it (punctuation, whitespace, digits and diacritics included)."""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


def _recased(w: str, how: str) -> str:
    if how == "lower":
        return "".join(recase_char(c, False) for c in w)
    if how == "upper":
        return "".join(recase_char(c, True) for c in w)
    if how == "first_lower":
        return recase_char(w[0], False) + w[1:]
    return recase_char(w[0], True) + "".join(recase_char(c, False) for c in w[1:])     # capitalize


def case_edits(text: str, mode: str, rng) -> list[list]:
    """Word case corruptions [start, end, recased, "capitalization"] of a partial mode, chosen
    from the observed letters of the source (no claim of complete name recognition):
    sentence_start  the capital letter of every sentence (or line) start lower-cased
    names           every capitalized or upper-case word inside a sentence lower-cased (proper
                    names, geographical names, acronyms, and whatever else the source capitalizes)
    mixed           a seeded 15-40 % of the words get wrong or missing case: capitals dropped,
                    lower-case words capitalized or upper-cased, acronyms lower-cased"""
    share = 0.15 + 0.25 * rng.random()
    out = []
    for m in _LETTERS.finditer(text):
        w, s = m.group(), m.start()
        initial = _sentence_initial(text, s)
        new = None
        if mode == "sentence_start":
            if initial and w[0].isupper():
                new = _recased(w, "first_lower")
        elif mode == "names":
            if not initial and w[0].isupper():
                new = _recased(w, "lower")
        elif mode == "mixed":
            if rng.random() >= share:
                continue
            if w.isupper() and len(w) > 1:
                new = _recased(w, rng.choice(["lower", "capitalize"]))
            elif w[0].isupper() and (len(w) == 1 or w[1:].islower()):
                new = _recased(w, "lower")
            elif w.islower():
                new = _recased(w, "upper" if len(w) > 1 and rng.random() < 0.2 else "capitalize")
        else:
            raise ValueError(f"no partial case mode {mode!r}")
        if new is not None and new != w:
            out.append([s, m.end(), new, "capitalization"])
    return out


class CaseCorruption(DetSampler):
    """corr.capitalization_restore: a clean passage (contemporary edited text or a historical
    transcription, with its own capitalization) whose letter case is corrupted and nothing else:
    lower-cased or upper-cased as a whole (transform recase), or partially (recorded word
    replacements: sentence starts, capitalized words inside sentences, a random share of the
    words); corruption none leaves it unchanged. Passages that are mostly upper case (headings,
    lists of acronyms) are skipped."""
    name = "case_corruption"
    version = "1"
    SUPPORTED = {"corruption": CASE_MODES}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        span = _passage(doc, ctx.u(task["id"], "pos", doc["id"]), spec)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        letters = [c for c in raw if c.isalpha()]
        if not looks_clean(raw) or not any(c.isupper() for c in letters) or \
                sum(c.islower() for c in letters) < 0.7 * len(letters):
            return None
        params = self.params(ctx, task, spec, doc)
        mode = params["corruption"]
        if mode == "none":
            return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self)
        if mode in ("lowercase", "uppercase"):
            name, tp = "recase", {"mode": "lower" if mode == "lowercase" else "upper"}
        else:
            seed = seed_of(ctx, task["id"], "case", doc["id"])
            name, tp = "replace_spans", {"edits": case_edits(raw, mode, random.Random(seed)),
                                         "recipe": {"rule": f"{self.name}-{self.version}", "mode": mode, "seed": seed}}
        text = apply_transform(name, raw, tp)
        if text == raw:
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": name, "params": tp}])


class RestoreCase(LocalGenerator):
    """The original text; one capitalization edit per word whose case differs (offsets are the
    same in input and target: only the case of letters changes)."""
    name = "restore_case"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        original = main_text(self.pool, instance)
        inp = instance["input"]["text"]
        if len(inp) != len(original) or case_fold(inp) != case_fold(original):
            raise Reject("the input differs from the source in more than letter case")
        edits = [{"original": m.group(), "replacement": original[m.start():m.end()], "start": m.start(),
                  "end": m.end(), "type": "capitalization"}
                 for m in _LETTERS.finditer(inp) if original[m.start():m.end()] != m.group()]
        return {"text": original, "edits": edits}

    def validate(self, rec, target):
        inp = rec["input"]["text"]
        p = check_text_edit(inp, target, {"capitalization"})
        if len(target["text"]) != len(inp) or case_fold(target["text"]) != case_fold(inp):
            p.append("input and target differ in more than letter case")
        mode = rec["parameters"].get("corruption")
        if (mode == "none") != (not target["edits"]):
            p.append(f"corruption {mode}, but {len(target['edits'])} edits")
        if mode in ("lowercase", "uppercase") and inp != recase_t(target["text"], mode[:5]):
            p.append(f"the input is not the target in {mode}")
        return p


# ----------------------------------------------------------------------------- punctuation

PUNCT_SOURCES = {"wikipedia", "ud", "butlcc"}


class PunctuationStrip(DetSampler):
    """corr.punctuation_restore: edited contemporary text (Wikipedia, written UD, BUT-LCC news)
    with the punctuation of the scope removed (and lower-cased for punctuation_and_case). A
    passage where the removal would glue two words ("O(n)" -> "On", "kW (129" -> "kW129") or
    split one is not used (#66): its target would change the words, not the punctuation."""
    name = "punctuation_strip"
    version = "2"           # 2: no passages whose words the removal changes (#66)

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "contemporary" or doc["source"] not in PUNCT_SOURCES:
            return None
        if doc["source"] == "butlcc" and doc.get("genre") != "news":
            return None
        span = _passage(doc, ctx.u(task["id"], "pos", doc["id"]), spec)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or not re.search(r"[.!?]\s*$", raw):
            return None
        params = self.params(ctx, task, spec, doc)
        if ctx.u(task["id"], "unchanged", doc["id"]) < spec.get("unchanged_share", 0.05):
            return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self)
        tp = {"scope": params["scope"]}
        text = apply_transform("remove_punctuation", raw, tp)
        if text == raw or _word_projection(text) != _word_projection(raw):
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": "remove_punctuation",
                                   "params": tp}])


def _word_projection(s: str) -> list[str]:
    return re.findall(r"\w+(?:[-'’]\w+)*", s.lower())


def punctuation_target(original: str, inp: str, scope: str) -> str:
    """The target of a punctuation record: the source passage, with runs of spaces and tabs
    collapsed as the removal collapses them in the input (#66: a double space or trailing spaces
    of the source are not punctuation to restore, and word-level edits cannot express them). The
    unchanged records (input = source) and commas_only (no collapsing) keep the source as is."""
    if inp == original or scope == "commas_only":
        return original
    return re.sub(r"[ \t]{2,}", " ", original).strip()


class RestorePunctuation(RestoreOriginal):
    name = "restore_punctuation"
    version = "2"           # 2: whitespace of the target aligned with the input's (#66)

    def target(self, instance):
        inp = instance["input"]["text"]
        original = punctuation_target(main_text(self.pool, instance), inp, instance["parameters"]["scope"])
        return {"text": original, "edits": restore_edits(inp, original)}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if _word_projection(target["text"]) != _word_projection(rec["input"]["text"]):
            p.append("the words or their order differ between input and target")
        if target["edits"] and remove_punctuation_t(target["text"], rec["parameters"]["scope"]) != rec["input"]["text"]:
            p.append("removing the punctuation of the scope from the target does not give the input")
        return p


# ----------------------------------------------------------------------------- OCR

SYNTHETIC_LEVELS = {"clean": 1, "light": 3, "medium": 3, "heavy": 1}
NOISE_BANDS = (("clean", 0.0), ("light", 0.03), ("medium", 0.07), ("heavy", 1.0))   # CER upper bounds
_QUOTES = str.maketrans({"„": '"', "“": '"', "”": '"', "«": '"', "»": '"', "‚": "'", "‘": "'", "’": "'",
                         "–": "-", "—": "-", "ſ": "s"})
# differences between an OCR'd print and its transcription that are edition (orthography) choices,
# not OCR errors: a passage with any of them is not used (the reference would be ambiguous)
_EDITION = [("w", "v"), ("au", "ou"), ("g", "j"), ("j", "í"), ("y", "j"), ("s", "z"), ("z", "s")]
ALIGN_MIN_SCORE = 75
ALIGN_TRIES = 6
REF_MARGIN = 80          # characters of the transcription added around the aligned span


def _norm_token(t: str) -> str:
    return t.translate(_QUOTES)


def _edition_difference(o: str, r: str) -> bool:
    ol, rl = o.lower(), r.lower()
    for a, b in _EDITION:
        for x, y in ((a, b), (b, a)):
            if x in ol and ol.replace(x, y) == rl:
                return True
    return ol in ("jest", "jsou") and rl in ("je",)


def _ocr_explainable(o: str, r: str) -> bool:
    """A plausible OCR error: at most 2 character edits (and at most a third of the word), not an
    orthographic edition difference."""
    if _edition_difference(o, r):
        return False
    d = Levenshtein.distance(o, r)
    return d <= 2 and d <= max(1, len(r) // 3)


def _is_word(token: str, lex: set[str]) -> bool:
    parts = re.findall(r"[^\W\d_]+", token.lower())
    return bool(parts) and all(p in lex for p in parts)


def aligned_target(ocr: str, ref: str, lex: set[str] | None = None) -> tuple[dict, dict]:
    """The corrected OCR passage and its edits, from the manual transcription of the same text.

    Whitespace tokens are aligned (quotes, dashes and long s normalized). The OCR layout is kept:
    line breaks, line-end hyphenation ("zastupitel-" + "stvo" against "zastupitelstvo") and
    differences only in quote or dash style are not edits. A substituted, split or merged word is
    an edit only if it is an explainable OCR confusion; anything else (missing or extra words,
    edition spellings such as w/v, au/ou, jest/je, bigger rewrites) raises Reject, because the
    transcription would then not be a faithful reference for this OCR text. With a lexicon, an
    OCR form that is itself a known word form ("Vídni" against a transcription's "Vídní", "peron"
    against "perón") is not taken for an OCR error either: the difference is then as likely an
    edition spelling or a transcription error.
    Returns (target, stats)."""
    ot = [(m.start(), m.end()) for m in re.finditer(r"\S+", ocr)]
    # join line-end hyphenation into one virtual token (no edit is made inside it)
    toks, k = [], 0
    while k < len(ot):
        s, e = ot[k]
        if ocr[e - 1] == "-" and e - s > 2 and k + 1 < len(ot) and "\n" in ocr[e:ot[k + 1][0]]:
            toks.append((s, ot[k + 1][1], ocr[s:e - 1] + ocr[ot[k + 1][0]:ot[k + 1][1]], True))
            k += 2
            continue
        toks.append((s, e, ocr[s:e], False))
        k += 1
    rt = ref.split()
    a = [_norm_token(t[2]) for t in toks]
    b = [_norm_token(t) for t in rt]
    edits, dist = [], 0
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            continue
        i1, i2, j1, j2 = op.src_start, op.src_end, op.dest_start, op.dest_end
        # free ends: the reference span may run past the OCR passage, which may start or end in
        # the middle of a word ("me" of "jedeme", "do-" of "doorati")
        if op.tag == "insert" and (i1 == 0 or i1 == len(a)):
            continue
        if op.tag == "replace" and i2 - i1 == 1 and (
                (i1 == 0 and b[j2 - 1].endswith(a[0])) or
                (i2 == len(a) and b[j1].startswith(a[-1].rstrip("-")) and len(a[-1].rstrip("-")) >= 2)):
            continue
        if op.tag in ("insert", "delete"):
            raise Reject(f"{op.tag} of whole words between OCR and transcription")
        if i2 - i1 == j2 - j1:
            pairs = [([i], [j]) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif max(i2 - i1, j2 - j1) <= 2:
            pairs = [(list(range(i1, i2)), list(range(j1, j2)))]      # a split or merged word
        else:
            raise Reject("unaligned run of words")
        for ii, jj in pairs:
            o = " ".join(a[i] for i in ii)
            r = " ".join(b[j] for j in jj)
            if o.replace(" ", "") == r.replace(" ", "") and len(ii) == len(jj):
                continue
            if not _ocr_explainable(o, r):
                raise Reject(f"{o!r} -> {r!r} is not an explainable OCR error")
            if lex is not None and _is_word(o, lex):
                raise Reject(f"{o!r} -> {r!r}: the OCR form is a known word")
            if any(toks[i][3] for i in ii):
                raise Reject("an OCR error inside a hyphenated line break")
            s, e = toks[ii[0]][0], toks[ii[-1]][1]
            rep = " ".join(rt[j] for j in jj)
            if _norm_token(rep) != rep and _norm_token(ocr[s:e]) == ocr[s:e]:
                rep = _norm_token(rep)                 # keep the OCR's quote style
            edits.append({"original": ocr[s:e], "replacement": rep, "start": s, "end": e})
            dist += Levenshtein.distance(o, r)
    text = apply_edits(ocr, edits)
    cer = dist / max(1, len(ocr))
    level = next(name for name, hi in NOISE_BANDS if cer <= hi)
    return {"text": text, "edits": edits}, {"cer": round(cer, 4), "noise_level": level}


def _ws_map(text: str) -> tuple[str, list[int]]:
    """Whitespace runs collapsed to one space, and the original offset of each character."""
    out, idx, prev_space = [], [], False
    for i, c in enumerate(text):
        if c.isspace():
            if prev_space:
                continue
            out.append(" ")
            prev_space = True
        else:
            out.append(c)
            prev_space = False
        idx.append(i)
    return "".join(out), idx


def find_reference(ocr: str, ref_doc_text: str) -> tuple[int, int] | None:
    """The span of the transcription that corresponds to an OCR passage (fuzzy alignment on
    whitespace-normalized text), extended to whole words."""
    a, _ = _ws_map(_norm_token(ocr))
    a = re.sub(r"-\s(?=\w)", "", a)                # line-end hyphenation
    b, bidx = _ws_map(_norm_token(ref_doc_text))
    al = fuzz.partial_ratio_alignment(a, b, score_cutoff=ALIGN_MIN_SCORE)
    if not al:
        return None
    s, e = bidx[al.dest_start], bidx[al.dest_end - 1] + 1
    s, e = max(0, s - REF_MARGIN), min(len(ref_doc_text), e + REF_MARGIN)
    while s > 0 and not ref_doc_text[s - 1].isspace():
        s -= 1
    while e < len(ref_doc_text) and not ref_doc_text[e].isspace():
        e += 1
    return s, e


def transcription_partner(pool, doc: dict) -> dict | None:
    """A manual transcription of the same text in the pool (#2 dedup links)."""
    for o in (doc.get("dedup") or {}).get("overlaps", []) + (doc.get("dedup") or {}).get("near_duplicates", []):
        try:
            t = pool.get(o)
        except ExcludedDocument:
            continue
        if t["text_origin"] == "transcription":
            return t
    return None


def _clean_transcription(doc: dict) -> bool:
    """A manual Wikisource transcription of any period, e.g. 1945-1989 (`synthetic_from:
    transcription`, #9); the task's selection still restricts the periods."""
    return doc["source"] == "wikisource" and doc["text_origin"] == "transcription"


class OcrPassages(DetSampler):
    """corr.ocr_correct and corr.ocr_flag, both input kinds:

    * aligned_real: an OCR passage (original lines) of a document with a manual transcription in
      the pool; accepted only when aligned_target() explains every difference as an OCR error
      (or none: noise_level clean). The transcription span is a `reference` source.
    * synthetic: a clean historical transcription passage corrupted by the OCR noise model at
      the noise_level of the spec (clean = unchanged). With `synthetic_from: transcription` in
      the spec, any Wikisource transcription the task selects (also 1945-1989) is used; combine
      with passages_per_document for several passages of a long transcription.

    Which kind a document gives follows from the document: OCR text with a transcription ->
    aligned_real; a clean historical transcription -> synthetic; use a mixture by text_origin to
    set the shares."""
    name = "ocr_passages"
    version = "1"
    SUPPORTED = {"keep_line_breaks": (True,), "input_kind": ("synthetic", "aligned_real"), "granularity": ("word",)}

    def make(self, ctx, task, spec, doc, stratum):
        u = ctx.u(task["id"], "pos", doc["id"])
        if doc["text_origin"] == "ocr":
            return self._aligned(ctx, task, spec, doc, stratum, u)
        if clean_kind(doc) == "historical" or (spec.get("synthetic_from") == "transcription" and _clean_transcription(doc)):
            return self._synthetic(ctx, task, spec, doc, stratum, u)
        return None

    def _aligned(self, ctx, task, spec, doc, stratum, u):
        kinds = configured_values(spec, "input_kind")
        if kinds is not None and "aligned_real" not in kinds:
            return None
        partner = transcription_partner(ctx.pool, doc)
        if partner is None:
            return None
        found = None
        for k in range(ALIGN_TRIES):                  # several passages of the page: many do not align
            span = units.passage(doc["text"], (u + k / ALIGN_TRIES) % 1.0, tuple(spec["length_words"]))
            if span is None:
                return None
            ocr = doc["text"][span[0]:span[1]]
            ref_span = find_reference(ocr, partner["text"])
            if ref_span is None:
                continue
            try:
                target, st = aligned_target(ocr, partner["text"][ref_span[0]:ref_span[1]], lexicon(ctx.pool)[0])
            except Reject:
                continue
            if changed_word_ratio(ocr, target["text"]) <= 0.3:
                found = (span, ref_span, st)
                break
        if found is None:
            return None
        span, ref_span, st = found
        params = self.params(ctx, task, spec, doc, noise_level=st["noise_level"], input_kind="aligned_real")
        if params is None:                 # the measured noise level is not among the configured ones
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self,
                         extra_sources=[source_ref(partner, ref_span, "reference", "target")])

    def _synthetic(self, ctx, task, spec, doc, stratum, u):
        span = units.passage(doc["text"], u, tuple(spec["length_words"]))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw):
            return None
        params = self.params(ctx, task, spec, doc, input_kind="synthetic")
        if params is None:
            return None
        level = params.get("noise_level")
        if level is None:                 # corr.ocr_flag has no noise_level parameter; spec noise_levels
            weights = spec.get("noise_levels", SYNTHETIC_LEVELS)
            level = ctx.rng(task["id"], "noise", doc["id"]).choices(list(weights), list(weights.values()))[0]
            if "noise_level" in {p["name"] for p in task.get("parameters") or []}:
                params["noise_level"] = level
        if level == "clean":
            return _instance(ctx, task, spec, doc, stratum, span, params, sampler=self)
        tp = {"cer": corrupt.NOISE_LEVELS[level], "seed": seed_of(ctx, task["id"], "ocr", doc["id"])}
        text = apply_transform("ocr_noise", raw, tp)
        if text == raw or changed_word_ratio(text, raw) > 0.3:     # the task keeps >= 70 % of the words
            return None
        return _instance(ctx, task, spec, doc, stratum, span, params, text=text, sampler=self,
                         derived=[{"field": "text", "kind": "transform", "transform": "ocr_noise", "params": tp}])


class OcrReference(LocalGenerator):
    """The OCR target: the transcription aligned to the OCR passage (aligned_real), or the clean
    original of the synthetic noise. corr.ocr_flag renders the same target as flagged spans."""
    name = "ocr_reference"
    version = "2"           # 2: synthetic targets through restore_edits (#66)
    method = "deterministic"
    tools = {"align": ALIGN_TOOL, "ocr_noise_model": "czech_bench.corrupt.ocr_noise (OCR_CONFUSIONS)",
             "ocr_alignment": "czech_gen.det.correction.aligned_target v2 (pool lexicon)"}

    def target(self, instance):
        ref = [s for s in instance["sources"] if s["role"] == "reference"]
        if ref:
            r = ref[0]
            target, _ = aligned_target(instance["input"]["text"], self.pool.get(r["doc_id"])["text"][r["start"]:r["end"]],
                                       lexicon(self.pool)[0])
            return target
        original = main_text(self.pool, instance)
        return {"text": original, "edits": restore_edits(instance["input"]["text"], original)}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target)
        if changed_word_ratio(rec["input"]["text"], target["text"]) > 0.3:
            p.append("more than 30 % of the words changed")
        level = rec["parameters"].get("noise_level")
        if level == "clean" and target["edits"]:
            p.append("noise_level clean, but the target has edits")
        if level not in (None, "clean") and not target["edits"]:
            p.append(f"noise_level {level}, but no edits")
        if rec["parameters"].get("input_kind") == "aligned_real" and \
                not any(s["role"] == "reference" for s in rec["sources"]):
            p.append("aligned_real without a reference transcription")
        return p


SAMPLERS = [StripDiacritics(), LayoutReflow(), SpellingNoise(), CaseCorruption(), PunctuationStrip(), OcrPassages()]
GENERATORS = [RestoreDiacritics, RestoreLayout, SpellingTarget, RestoreCase, RestorePunctuation, OcrReference]
TASKS = {"corr.diacritics_restore": ("strip_diacritics", "restore_diacritics"),
         "corr.whitespace_hyphenation": ("layout_reflow", "restore_layout"),
         "corr.spelling_correct": ("spelling_noise", "spelling_inverse"),
         "corr.capitalization_restore": ("case_corruption", "restore_case"),
         "corr.punctuation_restore": ("punctuation_strip", "restore_punctuation"),
         "corr.ocr_correct": ("ocr_passages", "ocr_reference"),
         "corr.ocr_flag": ("ocr_passages", "ocr_reference")}
