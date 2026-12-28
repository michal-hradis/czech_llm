"""Real student responses: assessment and correction (#36), eval.response_errors and eval.refine
with `candidate: student`.

The perturbation routes (responses.py) show only the canonical answer and its controlled edits.
Here the response is what a small student model actually wrote for the presented request of an
accepted upstream record (scripts/student_candidates.py: the record presented exactly as in
responses.py, the request answered by the student with its training chat template; the
candidate file keeps the request, the correct answer, the model, the decoding settings and the
presentation seed and epoch). The sampler re-presents the upstream record and refuses a
candidate whose request or correct answer no longer match, so a candidate always answers the
request the record shows.

Two assessments (`assess` in the spec):

* `exact` (deterministic, error_scheme exact): upstream tasks with one correct answer (a gold
  synthetic or treebank target, EXACT below). The differences between the student's answer and
  the correct answer, as word/punctuation hunks, are the error records, typed in code:
  - correction tasks shown as corrected text: a hunk where the student kept the input's text
    over a needed correction is "neopravená chyba", one that changes text the correct answer
    keeps from the input is "nežádoucí změna", any other is "chybná hodnota";
  - otherwise: text only in the response "nadbytečný údaj", only in the correct answer
    "chybějící údaj", both "chybná hodnota" ("chybný identifikátor" for item identifiers);
    only brackets, quotes or commas of a JSON answer, or commentary around an answer that the
    format clause wants alone: "chybný formát". Commentary that the request allows is not an
    error, and such a candidate is not used (its correction is not the canonical answer).
  The records are localized with perturb.localize, so undoing them gives the correct answer
  exactly; the existing response_errors / refined_response generators and their checks apply
  unchanged. A correct answer (no difference) is an error-free record. Candidates with more
  than `max_errors` errors, or whose errors cannot be told apart, are not used.

* `semantic` (teacher, error_scheme semantic, route student_teacher): free-text upstream tasks
  (summaries, rewrites, grounded answers, titles, questions; SEMANTIC below) of sources whose
  redistribution is allowed (hosted teachers). One teacher call sees the request, the response
  and the upstream answer as a non-binding reference, and returns a verdict (correct / flawed /
  unusable), the errors (type, verbatim quote, fix, one Czech feedback sentence) and, for a
  flawed response, the response with exactly these fixes. Code checks every quote (verbatim,
  unique), builds the corrected response itself from the quote -> fix replacements (an omission's
  insertion is taken from the teacher's corrected text, which may differ from the replacements
  only by insertions), and rejects inconsistent verdicts. The eval.refine record is a projection
  of the accepted assessment (sampler refine_from_assessment, from_task eval.response_errors): the
  corrected response (flawed), the response itself (correct, feedback none) or the canonical
  upstream answer (unusable: no local fix exists); with feedback given, the teacher's feedback
  sentences.

Silver: exact records inherit the upstream record's correctness (gold upstream tasks only);
semantic records are one teacher's judgement (calibrated on a sample against a stronger judge,
docs/generation_evaluation.md). The semantic route is smoke-only until calibrated (its generator
refuses production records), and a teacher's "correct" verdict, which nothing independent checks,
is marked uncertain and is not projected to eval.refine unless asked for.
"""

from __future__ import annotations

import json
import os
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

from czech_bench.text import words
from czech_corpus.utils import stable_hash

from .. import perturb
from ..answers import parse_json
from ..det.common import rechecked
from ..heldout import training_problem
from ..interfaces import LocalGenerator, Reject, Skip, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .responses import (GOLD_METHODS, UpstreamSampler, feedback_text, format_clause, present, upstream_index,
                        upstream_info)

VERSION = "1"
MISSING, EXTRA, VALUE, ORDER, IDENT, FORMAT, UNFIXED, CHANGED = perturb.ERROR_TYPES

# upstream tasks with one correct answer (gold synthetic or treebank targets): the student's
# differences from it are errors. "edit": correction tasks (typed against the input in the
# corrected-text rendering). Not here: tasks whose answer has valid alternatives (seg.reorder:
# two orders may read well; corr.grammar_correct: another word may be fixed; morph.agreement_transform:
# another word order or form keeps the meaning, assessed semantically; ext.text_diff: a change may be
# divided into hunks in more than one way; gen.infill, gen.minimal_pairs, ret.query_rewrite /
# query_decompose: free text), rule-based extraction that may be incomplete
# (ext.temporal_expressions, rw.anonymize).
EDIT, GENERIC = "edit", "generic"
EXACT: dict[str, str] = {
    **{t: EDIT for t in ("corr.diacritics_restore", "corr.punctuation_restore", "corr.spelling_correct",
                         "corr.capitalization_restore", "corr.whitespace_hyphenation", "corr.ocr_correct",
                         "corr.abbreviation_expand", "corr.numeric_normalize", "corr.duplicate_remove",
                         "corr.artifact_cleanup", "corr.ocr_consolidate")},
    **{t: GENERIC for t in ("corr.ocr_flag", "corr.ocr_select", "cls.period_estimate", "ext.lexical_match",
                            "ext.metadata", "gen.format_convert", "gen.record_operations",
                            "rw.apply_inline_edits", "rw.entity_replace", "seg.intruder", "seg.insertion_point",
                            "seg.continuation_select", "seg.discontinuity", "seg.split", "seg.unit_align",
                            "seg.structure_restore", "seg.section_type", "morph.syntax_constituents",
                            "ret.evidence_sufficiency")},
}
# correction tasks whose input may hold real errors the gold keeps (an original typo, an archaic or
# inconsistent spelling, an OCR slip outside the injected ones, a comma the original lacks): a
# student's change of text the gold keeps may be a valid alternative correction, so such a candidate
# is not used, and the task is assessed only in the corrected-text rendering, where such a change can
# be told from an error
FREE_EDIT = {"corr.spelling_correct", "corr.ocr_correct", "corr.punctuation_restore", "corr.artifact_cleanup"}
# answers that are sets: the order of the selected items (or aligned pairs) carries no meaning
UNORDERED_TYPES = {"item_selection"}
UNORDERED_TASKS = {"seg.unit_align"}
# tasks whose answer is the whitespace itself: no whitespace normalisation
WHITESPACE_TASKS = {"corr.whitespace_hyphenation", "seg.split", "seg.structure_restore"}
# free-text upstream tasks assessed by a teacher
SEMANTIC = ("sum.abstractive", "sum.structured", "sum.title", "rw.simplify", "rw.shorten", "rw.paraphrase",
            "rw.register_transfer", "hist.modernize", "ret.grounded_answer", "sem.multi_passage_qa",
            "gen.question_for_answer", "morph.agreement_transform")
EDIT_RENDERINGS = {"corrected_text"}
ID_RE = re.compile(r"^\[?[A-Za-z]?\d{0,3}[A-Za-z]?\]?$")
JSON_PUNCT = set('[]{}",: \n\t')

# the semantic error types (catalogue error_scheme semantic)
SEMANTIC_TYPES = {"unsupported": "nepodložené tvrzení", "contradiction": "rozpor se zdrojem",
                  "omission": "chybějící údaj", "meaning_shift": "posun významu", "scope": "mimo zadání",
                  "extra": "nadbytečný údaj", "format": "chybný formát", "language": "jazyková chyba"}
SEMANTIC_FIELDS = {"typ": {"type": "enum", "enum": list(SEMANTIC_TYPES.values()), "required": True},
                   "uryvek": {"type": "str", "verbatim": True, "in": "response"},
                   "spravne": {"type": "str"}}
VERDICTS = ("correct", "flawed", "unusable")
# seams a fix may leave in the corrected response: a repeated word, a space before punctuation, a
# conjunction left before punctuation
SEAM_PATTERNS = (r"\b(\w+)\s+\1\b", r"\s[.,;:!?]", r"\b(?:a|i|ani|nebo|že)\s*[.,;:!?]")
MAX_SEMANTIC_ERRORS = 6


# ----------------------------------------------------------------------------- candidates

_CANDIDATES: dict[tuple, dict[str, list[dict]]] = {}


def candidate_index(paths: list[str]) -> dict[str, list[dict]]:
    """Student candidates (scripts/student_candidates.py) by the upstream record's primary
    document, in a stable order. A path may contain environment variables."""
    key = tuple(paths)
    if key not in _CANDIDATES:
        idx: dict[str, list[dict]] = {}
        for p in paths:
            path = Path(os.path.expandvars(p))
            if "$" in str(path) or not path.exists():
                raise ValueError(f"candidates: {p!r} does not exist (or names an unset variable)")
            with open(path, encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    idx.setdefault(c["doc_id"], []).append(c)
        for v in idx.values():
            v.sort(key=lambda c: c["candidate_id"])
        _CANDIDATES[key] = idx
    return _CANDIDATES[key]


def student_info(c: dict) -> dict:
    return {"candidate_id": c["candidate_id"], "model": c["model"], "model_path": c["model_path"],
            "checkpoint": c.get("checkpoint"), "decoding": c["decoding"], "chat_template": c.get("chat_template"),
            "finish_reason": c["finish_reason"], "new_tokens": c["new_tokens"],
            "train_split": c.get("train_split")}


def candidate_problem(c: dict, mode: str | None) -> str | None:
    """Why a candidate may not be used: in production, a candidate without the provenance that
    ties it to the student-train partition (train_split, scripts/student_candidates.py
    --train-split) and to one checkpoint (checkpoint fingerprint) and decoding."""
    if mode != "production":
        return None
    if not (c.get("train_split") or {}).get("train", {}).get("sha256"):
        return "no train-split provenance"
    if not c.get("checkpoint") or not (c.get("decoding") or {}).get("mode"):
        return "no checkpoint or decoding provenance"
    return None


# ----------------------------------------------------------------------------- exact errors

def _source_hunks(correct: str, source: str) -> list[tuple[int, int, int, int]]:
    return perturb.hunks(correct, source)


def _edit_typ(correct, student, h, src_hunks, source) -> str:
    """The type of a hunk of a correction task in the corrected-text rendering: against the
    input's text (the source) over the needed corrections."""
    a0, a1, b0, b1 = h
    over = [s for s in src_hunks if (s[0] < a1 and a0 < s[1]) or (s[0] == s[1] and a0 <= s[0] <= a1)
            or (a0 == a1 and s[0] <= a0 <= s[1])]
    if not over:
        return CHANGED
    u0, u1 = min([a0] + [s[0] for s in over]), max([a1] + [s[1] for s in over])
    sb0, sb1 = b0 - (a0 - u0), b1 + (u1 - a1)
    if sb0 < 0 or correct[u0:a0] != student[sb0:b0] or correct[a1:u1] != student[b1:sb1]:
        return VALUE
    first, last = over[0], over[-1]
    src0, src1 = first[2] - (first[0] - u0), last[3] + (u1 - last[1])
    return UNFIXED if student[sb0:sb1] == source[src0:src1] else VALUE


def _generic_typ(correct, student, h, json_like: bool, ttype: str) -> str:
    a0, a1, b0, b1 = h
    c, s = correct[a0:a1], student[b0:b1]
    if json_like and set(c + s) <= JSON_PUNCT:
        return FORMAT
    if not c.strip():
        return EXTRA
    if not s.strip():
        return MISSING
    if ttype == "item_selection" and ID_RE.match(c.strip()) and ID_RE.match(s.strip()):
        return IDENT
    return VALUE


def _merge(hs: list[tuple], student: str, gap_re=r"\s*") -> list[tuple]:
    """Hunks separated only by whitespace in the response, merged into one."""
    out: list[list] = []
    for h in hs:
        if out and re.fullmatch(gap_re, student[out[-1][3]:h[2]]):
            out[-1][1], out[-1][3] = h[1], h[3]
        else:
            out.append(list(h))
    return [tuple(h) for h in out]


# renderings compared word by word (running text, single values, one JSON object); other
# multi-line answers are compared line by line, JSON arrays of objects object by object
WORD_RENDERINGS = {"corrected_text", "unchanged_marker", "plain", "inline_tags", "inline_corrections",
                   "inline_edit_markup", "flagged_spans", "json_object", "label_only", "ids"}
OBJECT_RE = re.compile(r"(?:\s*,\s*)?\{[^{}]*\}")
MAX_QUOTE_WORDS = 40


def compare_units(correct: str, rendering: str, ttype: str) -> str:
    """How an answer is compared with the correct one: word, line or object."""
    if correct.lstrip().startswith("[{") and correct.rstrip().endswith("}]"):
        return "object"
    if ttype == "labels" and rendering not in ("json", "json_object"):
        return "line"
    if "\n" in correct.strip() and rendering not in WORD_RENDERINGS:
        return "line"
    return "word"


def _units(text: str, mode: str) -> list[tuple[int, int]]:
    """Spans covering the text: its lines (with their line break), or its JSON objects (with a
    preceding comma) and the text between them."""
    if mode == "line":
        return [m.span() for m in re.finditer(r"[^\n]*\n|[^\n]+", text)]
    out, cur = [], 0
    for m in OBJECT_RE.finditer(text):
        if m.start() > cur:
            out.append((cur, m.start()))
        out.append(m.span())
        cur = m.end()
    if cur < len(text):
        out.append((cur, len(text)))
    return out


def unit_hunks(a: str, b: str, mode: str) -> list[tuple[int, int, int, int]]:
    """Differing regions of whole units (lines, objects); a replacement of k units by k units is
    k regions, one per pair."""
    ua, ub = _units(a, mode), _units(b, mode)
    sa, sb = [a[x:y] for x, y in ua], [b[x:y] for x, y in ub]
    out = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        pairs = list(zip(range(i1, i2), range(j1, j2))) if tag == "replace" and i2 - i1 == j2 - j1 else [None]
        for pr in pairs:
            (x1, x2, y1, y2) = (pr[0], pr[0] + 1, pr[1], pr[1] + 1) if pr else (i1, i2, j1, j2)
            a0 = ua[x1][0] if x1 < len(ua) else len(a)
            a1 = ua[x2 - 1][1] if x2 > x1 else a0
            b0 = ub[y1][0] if y1 < len(ub) else len(b)
            b1 = ub[y2 - 1][1] if y2 > y1 else b0
            out.append((a0, a1, b0, b1))
    return out


def _unit_records(correct: str, student: str, hs: list[tuple], typs: list[str]) -> list[dict]:
    """Error records of whole-unit hunks (the region is the unit; a missing unit has no place)."""
    out = []
    for (a0, a1, b0, b1), typ in zip(hs, typs):
        u, sp = perturb._trim(student[b0:b1], perturb.TRIM), perturb._trim(correct[a0:a1], perturb.TRIM)
        if u is None and sp is None:
            raise perturb.Unlocalizable("an error without text")
        if u is not None and student.count(u) != 1:
            raise perturb.Unlocalizable("a unit that is not unique in the response")
        out.append({"typ": typ, "start": b0, "end": b1, "replacement": correct[a0:a1], "uryvek": u, "spravne": sp})
    out.sort(key=lambda r: (r["uryvek"] is None, r["start"]))
    return out


_SPACE_RE = re.compile(r"[ \t\u00a0\u202f]+")
TABLE_RULE_RE = re.compile(r"^\|?[\s:|-]+\|?$")


def _ws(text: str, strict: bool) -> str:
    """Text with insignificant whitespace normalised: runs of spaces (also no-break) as one
    space, no spaces around line breaks; line breaks kept. `strict`: only the ends stripped."""
    if strict:
        return text.strip()
    return "\n".join(_SPACE_RE.sub(" ", line).strip() for line in text.strip().split("\n"))


def _json(text: str):
    t = text.strip()
    if t[:1] not in ("[", "{"):
        return None
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def _canon_json(v, unordered: bool):
    """A JSON value with object key order ignored and, when `unordered`, the order of the
    top-level list (a selection, aligned pairs) ignored."""
    if isinstance(v, dict):
        return ("obj", tuple(sorted((k, _canon_json(x, False)) for k, x in v.items())))
    if isinstance(v, list):
        items = [_canon_json(x, False) for x in v]
        return ("set", tuple(sorted(items, key=repr))) if unordered else ("list", tuple(items))
    return v


def _items(text: str, rendering: str) -> list[str] | None:
    """The items of an unordered selection in a text rendering (ids, pair lines), or None."""
    if rendering in ("ids", "id_sequence"):
        return re.findall(r"[^\s,;]+", text)
    if rendering in ("pair_lines", "quoted_items"):
        return [_ws(x, False) for x in text.strip().split("\n") if x.strip()]
    return None


def canonical(text: str, *, rendering: str, unordered: bool, strict_ws: bool):
    """The meaning of an answer for comparison: parsed JSON (key order ignored; a set when the
    answer is unordered), table cells, the items of an unordered selection, or the text with
    insignificant whitespace normalised."""
    v = _json(text)
    if v is not None:
        return ("json", _canon_json(v, unordered))
    if rendering == "markdown_table":
        rows = [tuple(c.strip() for c in line.strip().strip("|").split("|")) for line in text.strip().split("\n")
                if line.strip() and not TABLE_RULE_RE.match(line.strip())]
        return ("table", tuple(rows))
    if unordered and (items := _items(text, rendering)) is not None:
        return ("items", tuple(sorted(items)))
    return ("text", _ws(text, strict_ws))


def _same_order(a: list, b: list) -> bool:
    """The items a and b share are in the same relative order in both."""
    sa, sb = set(map(repr, a)), set(map(repr, b))
    return [repr(x) for x in a if repr(x) in sb] == [repr(x) for x in b if repr(x) in sa]


def order_consistent(correct: str, student: str, *, rendering: str, unordered: bool) -> bool:
    """Whether a token diff of the two answers shows only differences of meaning: object keys
    both have are in the same order (recursively), and the items of an unordered selection both
    have are in the same order. Otherwise a valid reordering would show as errors."""
    c, s = _json(correct), _json(student)
    if c is not None and s is not None:
        def ok(x, y, top):
            if isinstance(x, dict) and isinstance(y, dict):
                return _same_order(list(x), list(y)) and all(ok(x[k], y[k], False) for k in x if k in y)
            if isinstance(x, list) and isinstance(y, list):
                if top and unordered:
                    return _same_order([_canon_json(v, False) for v in x], [_canon_json(v, False) for v in y])
                return all(ok(v, w, False) for v, w in zip(x, y))
            return True
        return ok(c, s, True)
    if unordered:
        ci, si = _items(correct, rendering), _items(student, rendering)
        if ci is not None and si is not None:
            return _same_order(ci, si)
    return True


def student_errors(correct: str, student: str, *, kind: str, rendering: str, ttype: str, source: str | None,
                   bare: bool, max_errors: int, task_id: str | None = None) -> tuple[list[dict] | None, str]:
    """(error records of the student's answer against the correct answer, reason). None with
    the reason when the answer cannot be assessed exactly: an equivalent rendering of the correct
    answer (parsed JSON with another key order or layout, the same selection in another order,
    other whitespace: not an error, but not the canonical text either), a valid reordering mixed
    with real differences, a change a free correction task may make (FREE_EDIT), too many errors,
    errors that touch or quote more than MAX_QUOTE_WORDS words, commentary the request allows.
    The differences are found on the raw text only after these checks, so every error is a
    difference of meaning."""
    if student == correct:
        return [], "correct"
    if not student.strip():
        return None, "empty response"
    unordered = ttype in UNORDERED_TYPES or task_id in UNORDERED_TASKS
    opts = {"rendering": rendering, "unordered": unordered}
    if canonical(correct, strict_ws=task_id in WHITESPACE_TASKS, **opts) == \
            canonical(student, strict_ws=task_id in WHITESPACE_TASKS, **opts):
        return None, "an equivalent rendering of the correct answer"
    if not order_consistent(correct, student, **opts):
        return None, "a valid reordering mixed with other differences"
    json_like = correct.lstrip()[:1] in "[{"
    edit = kind == EDIT and rendering in EDIT_RENDERINGS and source is not None
    if task_id in FREE_EDIT and not edit:
        return None, "a free correction task outside the corrected-text rendering"
    src_hunks = _source_hunks(correct, source) if edit else []
    mode = "word" if edit else compare_units(correct, rendering, ttype)
    # hunks separated by little in the response are one error: a space (corrections: two words
    # are two errors), or a few non-word characters within a line ("1900–1944" is one label)
    gaps = (r"[ \t]?", r"\s*") if edit else (r"[^\w\n]{0,3}", r"[^\w]*")
    for gap in gaps:
        hs = unit_hunks(correct, student, mode) if mode != "word" else \
            _merge(perturb.hunks(correct, student), student, gap)
        if len(hs) > max_errors:
            return None, "too many errors"
        typs = []
        for h in hs:
            a0, a1, b0, b1 = h
            at_edge = a0 == a1 and (a0 == 0 or a0 == len(correct)) and len(words(student[b0:b1])) >= 2
            if at_edge and not edit and mode == "word":
                if not bare:
                    return None, "commentary the request allows"
                typs.append(FORMAT)
            elif edit:
                typs.append(_edit_typ(correct, student, h, src_hunks, source))
                if typs[-1] == CHANGED and task_id in FREE_EDIT:
                    return None, "a change the correct answer does not make (possibly a valid alternative correction)"
            else:
                typs.append(_generic_typ(correct, student, h, json_like and mode == "word", ttype))
        try:
            if mode == "word":
                errs = perturb.localize(correct, student, [(t, correct[:h[0]] + student[h[2]:h[3]] + correct[h[1]:])
                                                           for t, h in zip(typs, hs)])
            else:
                errs = _unit_records(correct, student, hs, typs)
        except perturb.Unlocalizable:
            if mode != "word":
                break
            continue
        if any(len(words(e[k] or "")) > MAX_QUOTE_WORDS for e in errs for k in ("uryvek", "spravne")):
            return None, "an error quotes too much"
        try:
            if perturb.undo(student, errs) == correct:
                return errs, "errors"
        except ValueError:
            pass
        if mode != "word":
            break
    return None, "errors not localizable"


# ----------------------------------------------------------------------------- sampler

class StudentResponseSampler(UpstreamSampler):
    """A student's real response to the presented request of an upstream record of the sampled
    document (a candidate of `candidates`), with its errors for the exact assessment.

    Spec: from_runs (the upstream runs of the candidates), candidates (candidate files), assess
    (exact | semantic), models (optional: only these students), decoding (optional: greedy |
    sample), max_errors (exact, default 5), max_words (request and response, default 900),
    prefer_flawed (exact: a candidate with errors first, when the document has one; feedback given
    always needs one)."""
    name = "student_response"
    version = VERSION
    salt = "student"

    def check_spec(self, task, spec):
        from ..sample import SpecError
        super().check_spec(task, spec)
        if not spec.get("candidates"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs candidates (student candidate files)")
        if spec.get("assess") not in ("exact", "semantic"):
            raise SpecError(f"{task['id']}: sampler {self.name} needs assess: exact | semantic")

    def _eligible(self, spec, c, rec, mode=None) -> bool:
        if training_problem(rec) or candidate_problem(c, mode):
            return False
        if spec.get("models") and c["model"] not in spec["models"]:
            return False
        if spec.get("decoding") and c["decoding"]["mode"] != spec["decoding"]:
            return False
        if spec["assess"] == "exact":
            return c["task_id"] in EXACT and rec["generation"].get("method") in GOLD_METHODS
        # hosted teacher: every source of the record must be redistributable
        return c["task_id"] in SEMANTIC and all(s.get("redistribution") == "allowed" for s in rec["sources"])

    def _assessable(self, p, spec, c, rec):
        """(presented example, errors or None for the semantic route), or None when the candidate
        cannot be used: the presentation changed since it was generated, it is too long or empty,
        or (exact) its errors cannot be assessed exactly."""
        ex = present(p, rec, c["seed"], c["epoch"])
        if ex is None or ex["messages"][0]["content"] != c["request"] or ex["messages"][1]["content"] != c["correct"] \
                or ex["meta"]["rendering"] != c["rendering"]:
            return None
        if len(words(c["request"])) + len(words(c["output"])) > int(spec.get("max_words", 900)) \
                or not c["output"].strip():
            return None
        if spec["assess"] != "exact":
            return ex, None
        errs, _ = student_errors(c["correct"], c["output"], kind=EXACT[rec["task_id"]], rendering=c["rendering"],
                                 ttype=p.cat.task(rec["task_id"])["canonical_target"]["type"],
                                 source=ex["_shown"]["input"].get("text"),
                                 bare=perturb.bare_clause(format_clause(p, rec, ex)),
                                 max_errors=int(spec.get("max_errors", 5)), task_id=rec["task_id"])
        return None if errs is None else (ex, errs)

    def make(self, ctx, task, spec, doc, stratum):
        p = self.presenter(ctx.cat)
        cands = candidate_index(list(spec["candidates"])).get(doc["id"])
        if not cands:
            return None
        mode = getattr(ctx, "mode", None)
        recs = {r["record_id"]: r for r in upstream_index(spec["from_runs"], spec.get("from_tasks"), p,
                                                          mode).get(doc["id"], [])}
        cands = [c for c in cands if c["record_id"] in recs and self._eligible(spec, c, recs[c["record_id"]], mode)]
        if not cands:
            return None
        rng = ctx.rng(task["id"], self.salt, doc["id"])
        rng.shuffle(cands)
        params = ctx.parameters(task, spec, doc, candidate="student", error_scheme=spec["assess"])
        need_errors = params.get("feedback") == "given" or bool(spec.get("prefer_flawed"))
        chosen = None
        for c in cands:            # in a seeded order; with feedback or prefer_flawed one with errors first
            got = self._assessable(p, spec, c, recs[c["record_id"]])
            if got is None:
                continue
            if chosen is None:
                chosen = (c, *got)
            if not need_errors or spec["assess"] != "exact" or got[1]:
                chosen = (c, *got)
                break
        if chosen is None:
            return None
        c, ex, errs = chosen
        rec = recs[c["record_id"]]
        params["source_task"] = rec["task_id"]
        common, req_entry = self.request_entry(p, rec, c["seed"], c["epoch"])
        entry = {"field": "response", "generator": "student", "generator_version": VERSION, **common,
                 "method": "student_model", "student": student_info(c), "upstream": upstream_info(rec),
                 "correct": c["correct"], "rendering": c["rendering"]}
        inp = {"request": c["request"], "response": c["output"]}
        derived = [req_entry, entry]
        if spec["assess"] == "exact":
            params["n_errors"] = len(errs)
            entry.update(ops=[], errors=errs)
            if params.get("feedback") == "given":
                if not errs:
                    return None
                inp["feedback"] = feedback_text(errs, random.Random(stable_hash(rec["record_id"], "feedback",
                                                                                c["candidate_id"])))
                derived.append({"field": "feedback", "generator": "error_feedback", "generator_version": VERSION,
                                **common})
        else:
            params.pop("n_errors", None)            # found by the teacher
            params.pop("feedback", None)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[dict(s) for s in rec["sources"]],
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"], "candidate": c["candidate_id"],
                                     "student": c["model"]},
                             derived=derived)


# ----------------------------------------------------------------------------- teacher assessment

PROMPT = """Assess a response that a small Czech language model wrote to a task, then write feedback and a corrected version (training data for Czech evaluation and correction tasks).

TASK REQUEST (exactly as the model saw it):
<<<
{request}
>>>

RESPONSE TO ASSESS:
<<<
{response}
>>>

REFERENCE ANSWER (written by another model: one of possibly many valid answers, possibly imperfect; never require the response to match it):
<<<
{reference}
>>>

Find the real errors of the RESPONSE, judging it only against the request and the texts the request contains (not outside knowledge):
- "unsupported": a claim the input texts do not support (an added or invented detail).
- "contradiction": a claim the input texts contradict (another number, date, name, negation, who did what).
- "omission": important content that the instruction requires and the response leaves out. A summary, title or shortened text need not keep every detail; when the instruction sets a maximum or allows a selection, do not demand more.
- "meaning_shift": a rewrite changes the meaning of the source: a qualifier, modality, certainty, attribution or scope ("některé" -> "všechny").
- "scope": the response does something other than asked: another task, another language or register than requested, a stated constraint (length, number of items, form) ignored, the input repeated instead of an answer.
- "extra": text that does not belong: repeated sentences, commentary, irrelevant content.
- "format": the requested output format is not followed.
- "language": a clear Czech grammar or word error (wrong form or agreement, a non-existent word) that is plainly ungrammatical or obscures the meaning. Never report style preferences.
Valid alternatives are NOT errors: other wording, another valid selection or order, a shorter but adequate answer, details the reference has and the instruction does not require.

"verdict":
- "correct": no error;
- "flawed": one or more errors that local edits can fix;
- "unusable": the response does not attempt the task or is mostly wrong (the input echoed, a loop, another task, mostly invented content), so no local fix exists.

"errors" (none for "correct"; at most 6, in the order they occur in the response, omissions last):
- "type": one of the types above;
- "quote": the erroneous passage copied EXACTLY, character for character, from the response: the shortest span of whole words that shows the error (a word up to a sentence), occurring only once in the response; null only for an omission;
- "fix": what the corrected response has instead of the quote ("" to delete it); for an omission, the missing text to add. The quote is replaced by the fix as it stands, so the result must read correctly: do not repeat words next to the quote in the fix, and to delete a list item or a clause include its comma or conjunction in the quote;
- "feedback": one specific sentence in Czech telling the author what is wrong and why, with reference to the input (e.g. "Text uvádí rok 1905, ne 1950.").

"improved": for "flawed", the whole response with exactly these fixes applied and nothing else changed (keep every correct part, its wording and its format); null for "correct" and "unusable".

JSON: {"verdict": "...", "errors": [{"type": "...", "quote": "...", "fix": "...", "feedback": "..."}], "improved": "..."}"""


def _locate(quote: str, response: str) -> tuple[int, int] | None:
    """The unique place of a quote in the response (exact; else with any whitespace run
    matching any whitespace run), or None."""
    if response.count(quote) == 1:
        i = response.index(quote)
        return i, i + len(quote)
    pat = r"\s+".join(re.escape(w) for w in quote.split())
    ms = list(re.finditer(pat, response)) if pat else []
    if len(ms) == 1:
        return ms[0].span()
    return None


def assessment(output: str, response: str) -> tuple[dict, list[str]]:
    """The teacher's assessment checked against the response: (assessment, notes); Reject with
    the reason the teacher can fix on a retry. The corrected response is built in code from the
    quote -> fix replacements; an omission's insertion comes from the teacher's corrected text,
    which may differ from the replacements only by insertions."""
    d, notes = parse_json(output)
    verdict = str(d.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise Reject('"verdict" must be "correct", "flawed" or "unusable"')
    errs = d.get("errors") or []
    if not isinstance(errs, list):
        raise Reject('"errors" must be a list')
    if verdict == "correct" and errs:
        raise Reject('a "correct" response has no errors; give the verdict "flawed" if they are real')
    if verdict != "correct" and not errs:
        raise Reject(f'a "{verdict}" response needs its errors listed')
    if len(errs) > MAX_SEMANTIC_ERRORS:
        raise Reject(f"list at most {MAX_SEMANTIC_ERRORS} errors, the most important ones")
    out, places = [], []
    for e in errs:
        if not isinstance(e, dict):
            raise Reject("every error must be an object")
        typ = str(e.get("type", "")).strip().lower()
        if typ not in SEMANTIC_TYPES:
            raise Reject(f'unknown error type {e.get("type")!r}; use one of {", ".join(SEMANTIC_TYPES)}')
        quote, fix, fb = e.get("quote"), e.get("fix"), str(e.get("feedback") or "").strip()
        fix = "" if fix is None else str(fix)
        if not fb:
            raise Reject("every error needs a feedback sentence")
        if quote in (None, ""):
            if typ != "omission" and verdict != "unusable":
                raise Reject(f'a {typ} error needs a "quote" from the response')
            if typ == "omission" and not fix.strip():
                raise Reject('an omission needs the missing text as "fix"')
            out.append({"type": typ, "quote": None, "fix": fix, "feedback": fb})
            continue
        place = _locate(str(quote), response)
        if place is None:
            n = response.count(str(quote))
            raise Reject(f"the quote {str(quote)[:80]!r} " + ("occurs %d times in the response; quote a longer, "
                                                              "unique passage" % n if n else
                                                              "is not copied exactly from the response"))
        out.append({"type": typ, "quote": response[place[0]:place[1]], "fix": fix, "feedback": fb,
                    "start": place[0], "end": place[1]})
        places.append(place)
    places.sort()
    if any(b[0] < a[1] for a, b in zip(places, places[1:])):
        raise Reject("two quoted errors overlap; quote each error separately")
    improved = None
    if verdict == "flawed":
        code = response
        for e in sorted((e for e in out if e["quote"] is not None), key=lambda e: -e["start"]):
            code = code[:e["start"]] + e["fix"] + code[e["end"]:]
        if any(e["quote"] is None for e in out):
            teacher = d.get("improved")
            if not isinstance(teacher, str) or not teacher.strip():
                raise Reject('"improved" must be the corrected response')
            teacher = teacher.strip()
            hs = perturb.hunks(code, teacher)
            if not hs or any(h[1] > h[0] and code[h[0]:h[1]].strip() for h in hs):
                raise Reject('"improved" must apply exactly the listed fixes (the omissions inserted) and change '
                             "nothing else")
            improved = teacher
        else:
            improved = code
            if isinstance(d.get("improved"), str) and " ".join(d["improved"].split()) != " ".join(code.split()):
                notes.append("the teacher's improved text differs from its fixes; the fixes are applied")
        if improved.strip() == response.strip():
            raise Reject('the fixes do not change the response; give the verdict "correct" if it has no error')
        seams = [p for p in SEAM_PATTERNS if len(re.findall(p, improved)) > len(re.findall(p, response))]
        if seams:
            raise Reject("applying the fixes leaves a repeated word or a stray space before punctuation (e.g. "
                         "\"byl byl\", \"a .\"); make each quote cover the whole words its fix replaces")
    order = sorted(out, key=lambda e: (e["quote"] is None, e.get("start", 0)))
    return {"verdict": verdict, "errors": order, "improved": improved}, notes


def records_of(a: dict) -> list[dict]:
    return [{"typ": SEMANTIC_TYPES[e["type"]], "uryvek": e["quote"],
             "spravne": e["fix"] if e["fix"].strip() else None} for e in a["errors"]]


def feedback_lines(a: dict) -> str:
    return "\n".join(f"- {e['feedback']}" for e in a["errors"])


class StudentAssessment(TeacherGenerator):
    """eval.response_errors (route student_teacher): a teacher's assessment of a real student
    response to a free-text task, with localized errors, feedback and a minimal correction."""
    name = "student_assessment"
    version = VERSION
    prompt_version = "student-assess-2"
    route = "student_teacher"
    max_output_tokens = 2048
    checks = ("verdict correct / flawed / unusable, consistent with the errors",
              "every quote verbatim and unique in the response, quotes not overlapping",
              "types from the semantic scheme, a Czech feedback sentence per error",
              "the corrected response is built from the quote -> fix replacements; an omission's insertion "
              "comes from the teacher's corrected text, which may differ from them only by insertions")
    limitations = ("one teacher's judgement (silver), calibrated on a sample against a stronger judge",
                   "the reference answer is shown and may bias the teacher towards its content",
                   "a 'correct' (no error) verdict has no independent check: it is marked uncertain, not projected "
                   "to eval.refine by default, and the route is refused in production until calibrated")

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}

    def prompt_template(self):
        return PROMPT

    def request(self, inst):
        d = next(x for x in inst["derived"] if x["field"] == "response")
        prompt = fill(PROMPT, request=inst["input"]["request"], response=inst["input"]["response"],
                      reference=d["correct"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        a, notes = assessment(output, inst["input"]["response"])
        for n in notes:
            self.note(n)
        return a

    def combine(self, inst, values):
        a = {**values["main"], "uncertain": values["main"]["verdict"] == "correct"}
        return {"fields": SEMANTIC_FIELDS, "records": records_of(a), "assessment": a}

    def validate(self, rec, target):
        p = []
        a = target.get("assessment") or {}
        resp = rec["input"]["response"]
        if (rec.get("provenance") or {}).get("mode") == "production":
            p.append("the semantic student assessment is smoke-only until it is calibrated (#36)")
        if a.get("verdict") not in VERDICTS:
            p.append("no verdict")
        if a.get("uncertain") is not (a.get("verdict") == "correct"):
            p.append("a teacher's 'correct' verdict must be marked uncertain")
        if target.get("records") != records_of(a):
            p.append("the records are not the assessment's errors")
        for e in a.get("errors") or []:
            if e["quote"] is not None and resp[e["start"]:e["end"]] != e["quote"]:
                p.append(f"quote {e['quote'][:40]!r} is not at its place in the response")
        if (a.get("verdict") == "flawed") != (a.get("improved") is not None):
            p.append("a corrected response exactly for a flawed one")
        return p


# ----------------------------------------------------------------------------- refinement projection

class RefineFromAssessment(UpstreamSampler):
    """eval.refine (route student_teacher) from an accepted assessment of the same run
    (from_task eval.response_errors): the request, the student's response and, with feedback
    given, the teacher's feedback sentences. An uncertain assessment (a teacher's 'correct'
    verdict, which no exact check confirms) is not projected (its target would keep a response
    that may be flawed) unless the spec says include_uncertain: true."""
    name = "refine_from_assessment"
    version = VERSION

    def check_spec(self, task, spec):
        from ..sample import SpecError
        if spec.get("from_task") != "eval.response_errors":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: eval.response_errors")

    def make_derived(self, ctx, task, spec, rec, stratum):
        a = (rec.get("target") or {}).get("assessment")
        if a is None or rec["parameters"].get("candidate") != "student":
            return None
        if a.get("uncertain", a.get("verdict") == "correct") and not spec.get("include_uncertain"):
            return None
        prim = next(s for s in rec["sources"] if s["role"] in ("main", "context"))
        params = ctx.parameters(task, spec, ctx.pool.get(prim["doc_id"]),
                                source_task=rec["parameters"].get("source_task"), candidate="student",
                                error_scheme="semantic", n_errors=len(a["errors"]))
        inp = {"request": rec["input"]["request"], "response": rec["input"]["response"]}
        derived = [dict(d) for d in rec["derived"]]
        if params.get("feedback") == "given":
            if not a["errors"]:
                return None
            inp["feedback"] = feedback_lines(a)
            g = rec["generation"]
            derived.append({"field": "feedback", "kind": "generated", "generator": g["generator"],
                            "generator_version": g["generator_version"], "method": "teacher",
                            "model": g.get("model"), "prompt_sha256": g.get("prompt_sha256"),
                            "request_sha256": g.get("request_sha256"), "record_id": rec["record_id"],
                            "from": sorted({s["field"] for s in rec["sources"]})})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=[dict(s) for s in rec["sources"]],
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"],
                                     "verdict": a["verdict"]}, derived=derived)


class AssessedRefinement(LocalGenerator):
    """eval.refine (route student_teacher): the corrected response of the assessment (flawed),
    the response unchanged (correct) or the canonical upstream answer (unusable)."""
    name = "assessed_refinement"
    version = VERSION
    method = "teacher"
    route = "student_teacher"
    SUPPORTED = {"feedback": ("given", "none")}

    def generation_for(self, inst):
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "model": g.get("model"), "label_quality": "silver", "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def target(self, inst):
        up = self.records.get(inst["strata"].get("from_record"))
        a = ((up or {}).get("target") or {}).get("assessment")
        if a is None:
            raise Skip("the assessment it is projected from is not accepted")
        if up["input"]["response"] != inst["input"]["response"]:
            raise Reject("the assessment is of another response")
        if a["verdict"] == "flawed":
            return {"text": a["improved"]}
        if a["verdict"] == "correct":
            return {"text": inst["input"]["response"]}
        return {"text": next(d for d in inst["derived"] if d["field"] == "response")["correct"]}


SAMPLERS = [StudentResponseSampler(), RefineFromAssessment()]
GENERATORS = [StudentAssessment, rechecked(AssessedRefinement)]
TASKS = {}
