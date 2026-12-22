"""Teacher route of OCR correction and flagging (#34): real uncorrected OCR with a teacher target.

The deterministic routes of #22 (det/correction.py) give synthetic noise on clean transcriptions
and real OCR aligned to a manual transcription. Most real OCR pages have no such transcription;
here a teacher reads a real OCR passage (numbered lines, original layout) and lists the words it
recognizes as misread, each with its correction. The code then

* anchors every correction to its line, at word boundaries (offsets never come from the teacher;
  a string repeated in the line needs its occurrence index),
* flags, as diagnostics, corrections that a recognition-error heuristic would doubt: more than two
  character edits or a third of the word, an orthographic edition difference (w/v, au/ou, g/j),
  or an OCR form that is a word form of the pool lexicon. These are imperfect heuristics, not
  correctness constraints (real-word OCR errors and misread w/g/au exist), so the default route
  only records them (`generation.notes`); the conservative route (`ocr_teacher_conservative`)
  rejects them and asks the teacher to leave those words,
* builds the text_edit target from the input: the original layout, line breaks and hyphenation
  stay; nothing is added, so missing or unreadable text is never reconstructed.

A record of this route has `input_kind: teacher` (corr.ocr_correct), `generation.route: teacher`
and the teacher's provenance: silver, never gold, and distinguishable from the synthetic and
aligned_real records. A passage the teacher leaves unchanged is the teacher's judgement only: these
records are not verified clean OCR (no-op labels are not verified negatives), and the synthetic
route of #22 remains the primary source of OCR correction data. corr.ocr_flag renders the same target as flagged spans (the source side of
the edits).
"""

from __future__ import annotations

import re

from .. import units
from ..answers import parse_json
from ..det.common import apply_edits, changed_word_ratio, check_text_edit
from ..det.correction import _is_word, _norm_token, _ocr_explainable, lexicon
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters
from .orthography import orthography_of

MAX_CHANGED = 0.3          # the task keeps >= 70 % of the words (catalogue target check)

OCR_PROMPT = """The Czech text below was produced by OCR (automatic recognition) of a printed page, often a
historical print. It may contain recognition errors. Find the words that the recognition damaged and
give their corrections.

Correct only recognition errors:
- characters misread as similar ones (rn/m, n/u, c/e, li/h, ſ/f, l/1/I, o/0, é/č), lost or wrongly
  added diacritics, a stray character inside a word;
- a word wrongly split by a space, or two words glued together.

Do not change anything else:
- the period spelling and word forms are not errors (w for v, au for ou, g for j, "jest", "býti",
  old endings and old spellings of names); neither are misprints of the original print, the
  punctuation, or capital letters, unless the recognition clearly damaged them;
- keep line breaks and hyphenation at line ends; do not join or reorder lines, even when the
  text seems out of order or a line seems to be missing;
- do not add missing words and do not reconstruct lost, cut-off or unreadable text: leave
  garbled characters and fragments as they are when the printed word cannot be recognized with
  confidence;
- if a word is so damaged that you cannot tell the printed word, leave it.

Only correct a word when you are confident which printed word it was. A clean text has no
corrections: return an empty list.

The lines are numbered; the numbers in brackets are not part of the text. For each correction give
the line number, the damaged word exactly as it is written in that line ("original": one word, or
two words for a wrongly split word) and its correction ("replacement"). Keep the punctuation
attached to the word as it is. If the same original occurs more than once in the line, add
"occurrence": 1 for its first occurrence in the line, 2 for the second, and so on.

TEXT:
{numbered}

JSON: {"corrections": [{"line": 1, "original": "...", "replacement": "..."}]}"""


def numbered_lines(text: str) -> tuple[list[tuple[int, int]], str]:
    """The line spans of the text (empty lines kept, so numbers follow the layout) and the numbered
    block shown to the teacher."""
    spans, pos = [], 0
    for line in text.split("\n"):
        spans.append((pos, pos + len(line)))
        pos += len(line) + 1
    block = "\n".join(f"[{i}] {text[a:b]}" for i, (a, b) in enumerate(spans, 1))
    return spans, block


def _pattern(original: str) -> re.Pattern:
    toks = original.split()
    body = r"[ \t]+".join(re.escape(t) for t in toks)
    return re.compile(r"(?<![\w])" + body + r"(?![\w])")


def _old_spelling_changed(o: str, r: str, old: bool) -> bool:
    """The correction changes letters of the older orthography (w, g, au; in a passage in the
    older orthography also j and y), which are period spelling, not recognition errors."""
    lo, lr = o.lower(), r.lower()
    return any(lo.count(x) != lr.count(x) for x in ("w", "g", "au") + (("j", "y") if old else ()))


def doubts(o: str, r: str, lex: set[str] | None, old: bool) -> list[str]:
    """Why a recognition-error heuristic would doubt the correction o -> r (empty: none)."""
    out = []
    if not _ocr_explainable(o, r):
        out.append(f"{o!r} -> {r!r} is not a typical recognition error (more than two characters, or a "
                   "spelling or word-form change)")
    if _old_spelling_changed(o, r, old):
        out.append(f"{o!r} -> {r!r} changes letters of the period spelling (w, g, j, y, au)")
    if lex is not None and " " not in o and _is_word(o, lex):
        out.append(f"{o!r} is a word form of the lexicon (a real-word error at most)")
    return out


def ocr_edits(text: str, corrections: list, lex: set[str] | None,
              strict: bool = False) -> tuple[list[dict], list[str]]:
    """(anchored edits, diagnostic flags) from the teacher's corrections. Structural problems
    (anchoring, occurrence, overlap, another script) reject (Reject listing every problem); the
    heuristic doubts (`doubts`) reject only when `strict`, else they are returned as flags."""
    lines, _ = numbered_lines(text)
    old = orthography_of({}, text) == "bratrsky"
    problems, edits, flags = [], [], []
    for c in corrections:
        ok = isinstance(c, dict) and isinstance(c.get("line"), int) and 1 <= c["line"] <= len(lines) \
            and isinstance(c.get("original"), str) and c["original"].strip() \
            and isinstance(c.get("replacement"), str) and c["replacement"].strip() \
            and (c.get("occurrence") is None or isinstance(c["occurrence"], int))
        if not ok:
            problems.append(f"each correction needs a line number 1-{len(lines)}, a non-empty original and "
                            f"replacement (and an integer occurrence if given): {c!r}"[:300])
            continue
        o, r = " ".join(c["original"].split()), " ".join(c["replacement"].split())
        if len(o.split()) > 2 or len(r.split()) > 2 or (len(o.split()) == 2 and len(r.split()) == 2):
            problems.append(f"{o!r} -> {r!r}: a correction is one word, or joins or splits one word")
            continue
        a, b = lines[c["line"] - 1]
        hits = [(m.start(), m.end()) for m in _pattern(o).finditer(text, a, b)]
        if not hits:
            problems.append(f"{o!r} is not a word of line {c['line']} (copy it exactly as written there)")
            continue
        occ = c.get("occurrence")
        if occ is None and len(hits) > 1:
            problems.append(f"{o!r} occurs {len(hits)} times in line {c['line']}: add its occurrence")
            continue
        if occ is not None and not 1 <= occ <= len(hits):
            problems.append(f"{o!r} occurs {len(hits)} times in line {c['line']}, not {occ}")
            continue
        s, e = hits[(occ or 1) - 1]
        if _norm_token(o) == _norm_token(r):
            continue                                   # a quote or dash style only: not an edit
        if foreign_letters(r, text):
            problems.append(f"{o!r} -> {r!r}: letters of another script; use the letters of the text")
            continue
        doubt = doubts(o, r, lex, old)
        if doubt and strict:
            problems += [d + "; leave the word as it is" for d in doubt]
            continue
        flags += doubt
        edits.append({"original": text[s:e], "replacement": r, "start": s, "end": e})
    edits.sort(key=lambda x: x["start"])
    for x, y in zip(edits, edits[1:]):
        if y["start"] < x["end"]:
            problems.append(f"corrections {x['original']!r} and {y['original']!r} overlap")
    if problems:
        raise Reject("; ".join(dict.fromkeys(problems)))
    return edits, flags


class RealOcrPassages(Sampler):
    """A passage of a real OCR page (text_origin ocr, original lines kept) for the teacher route.
    The noise level is not known before the teacher answers, so `noise_level` is not set;
    `input_kind` is `teacher` where the task has that parameter."""
    name = "real_ocr_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        if doc["text_origin"] != "ocr":
            return None
        span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(text, spec):
            return None
        names = {p["name"] for p in task.get("parameters") or []}
        fixed = {"input_kind": "teacher"} if "input_kind" in names else {}
        params = ctx.parameters(task, spec, doc, **fixed)
        params.pop("noise_level", None)
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                             seed=ctx.seed, strata=stratum)


class OcrTeacher(TeacherGenerator):
    name = "ocr_teacher"
    version = "3"
    prompt_version = "ocr-2"
    route = "teacher"
    max_output_tokens = 1200
    strict = False             # the conservative subclass rejects the heuristic doubts
    SUPPORTED = {"keep_line_breaks": (True,), "input_kind": ("teacher",), "granularity": ("word",)}
    checks = ("valid JSON; each correction anchored by code to a word of its numbered line (occurrence "
              "index for repeated strings), within the line, corrections do not overlap",
              "no letters of another script than the passage's",
              "at most 30 % of the words changed; the target is the input with the edits (layout kept, "
              "nothing added)")
    diagnostics = ("corrections a recognition-error heuristic doubts (more than 2 character edits or a third "
                   "of the word; w/g/au/j/y spelling letters changed; the OCR form a lexicon word): notes "
                   "'diagnostic: ...', not gates",
                   "corrected characters as a share of the input (a note)")
    limitations = ("silver: recall and precision are the teacher's; a passage left unchanged is not verified "
                   "clean OCR (not a verified negative)",
                   "the noise level of the input is not a parameter of these records (unknown before the "
                   "teacher answers); the corrected share is a note",
                   "the synthetic route of #22 stays the primary source of OCR correction data; the mixture "
                   "weight of this route follows a read sample of the diagnostics")

    def prompt_template(self):
        return OCR_PROMPT

    def request(self, inst):
        _, block = numbered_lines(inst["input"]["text"])
        prompt = fill(OCR_PROMPT, numbered=block)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def feedback(self, problems):
        listed = "\n".join(f"- {p}" for p in problems)
        return ("Some of your corrections are not allowed:\n" + listed +
                "\n\nAnswer again with the whole JSON object: leave out the corrections listed above (those "
                "words stay as they are) or fix them as explained, and keep all your other corrections.")

    def _lexicon(self):
        return lexicon(self.pool)[0] if self.pool is not None else None

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        corr = d.get("corrections")
        if not isinstance(corr, list):
            raise Reject('"corrections" must be a list')
        text = inst["input"]["text"]
        edits, flags = ocr_edits(text, corr, self._lexicon(), strict=self.strict)
        for f in flags:
            self.note("diagnostic: " + f)
        target = {"text": apply_edits(text, edits), "edits": edits}
        if changed_word_ratio(text, target["text"]) > MAX_CHANGED:
            raise Reject("more than 30 % of the words corrected: correct only clear recognition errors")
        n = sum(len(e["original"]) for e in edits)
        self.note(f"corrections: {len(edits)}, corrected characters {n / max(1, len(text)):.3f} of the input")
        return target

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = check_text_edit(text, target)
        if changed_word_ratio(text, target["text"]) > MAX_CHANGED:
            p.append("more than 30 % of the words changed")
        old = orthography_of({}, text) == "bratrsky"
        for e in target["edits"]:
            if self.strict:
                p += doubts(" ".join(e["original"].split()), e["replacement"], self._lexicon(), old)
            if "\n" in e["original"] or "\n" in e["replacement"]:
                p.append(f"edit {e['original']!r} crosses a line break")
        if rec["parameters"].get("input_kind", "teacher") != "teacher":
            p.append("a teacher target needs input_kind teacher")
        return p


class ConservativeOcrTeacher(OcrTeacher):
    """An explicit conservative subset: the heuristic doubts reject the correction (the retry asks
    the teacher to leave those words). Its unchanged passages are still the teacher's judgement,
    not verified clean OCR, and real-word errors and longer misreadings are never corrected here."""
    name = "ocr_teacher_conservative"
    strict = True
    checks = OcrTeacher.checks + (
        "conservative: a correction with more than 2 character edits or a third of the word, changing "
        "w/g/au (j/y in the older orthography), or of a lexicon word form is refused",)
    limitations = OcrTeacher.limitations + (
        "conservative: real-word OCR errors and misreadings of more than two characters are never "
        "corrected; the subset is biased to light corrections",)


SAMPLERS = [RealOcrPassages()]
GENERATORS = [OcrTeacher, ConservativeOcrTeacher]
