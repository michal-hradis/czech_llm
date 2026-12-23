"""hist.archaism_explain with a teacher (#34).

* mode find_and_explain: the teacher lists up to `max_items` archaic or obsolete words and
  expressions of a historical passage, each copied verbatim, with a short gloss in contemporary
  Czech that fits the context. The code anchors each expression (offsets never come from the
  teacher) and orders the records by position. A passage without archaisms gives an empty list
  (the catalogue's "Žádné" case).
* mode given_expressions is not generated: its expressions would come from an accepted
  find_and_explain record of the same task, and a run has one spec (and generator) per task, so
  a task cannot be derived from itself; Wiktionary or period-frequency candidates are not
  available either.

Gates: the count, verbatim anchoring at word boundaries, expressions of at most 5 words, distinct
and non-overlapping, glosses of 1-12 words that are not the expression itself, no letters of
another script. Trusted: what counts as archaic and the meaning (the catalogue's Wiktionary
candidates and judge are not available).
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters
from .rewrite import odd_letters

FIELDS = {"vyraz": {"type": "str", "verbatim": True, "in": "text"}, "vyznam": {"type": "str"}}
MAX_GLOSS_WORDS = 12
MAX_EXPR_WORDS = 5
_EDGE = " \t\n.,;:!?\"'„“”‚‘’()[]«»"

PROMPT = """The Czech text below was written in the {period}. Find the words and expressions in it that a
reader of today would not understand or would misunderstand because they are archaic or obsolete:
old words, old meanings of words still in use, old grammatical forms used as fixed phrases, old
units, currencies, offices and institutions. Explain each one in contemporary Czech, in the
meaning it has in this text.

Requirements:
- At most {max_items} expressions; the most important first. Fewer is fine; if the text has none,
  return an empty list.
- Copy each expression exactly as it is written in the text (the same characters, inflected form
  and old spelling), a continuous part of the text of one to five words.
- Not names of people or places, and not words that are only spelled the old way (e.g. "wláda" for
  "vláda") but mean what they mean today.
- The explanation ("vyznam") is short contemporary Czech (at most 12 words): a synonym or a short
  description, not a sentence about the text.

TEXT:
<<<
{text}
>>>

JSON: {"items": [{"vyraz": "...", "vyznam": "..."}]}"""

PERIOD_EN = {"pre1800": "time before 1800", "1800-1849": "first half of the 19th century",
             "1850-1899": "second half of the 19th century", "1900-1944": "first half of the 20th century"}


def anchor(text: str, expr: str) -> tuple[int, int] | None:
    for a, b in find(text, expr):
        if (a == 0 or not text[a - 1].isalnum()) and (b == len(text) or not text[b].isalnum()):
            return a, b
    return None


class ArchaismTeacher(TeacherGenerator):
    name = "archaism_teacher"
    version = "1"
    prompt_version = "arch-1"
    max_output_tokens = 700
    SUPPORTED = {"mode": ("find_and_explain",)}
    REQUIRED_PARAMS = ("max_items",)
    checks = ("at most max_items records; each vyraz a verbatim continuous part of the text at word boundaries "
              "(anchored by code), at most 5 words, distinct and non-overlapping; records in text order",
              "vyznam 1-12 words, not the expression itself; no letters of another script or outside the Czech "
              "alphabet that the text does not have",
              "an empty list is a valid answer (no archaisms)")
    diagnostics = ("a capitalized expression inside a sentence (possibly a name) is a note",)
    limitations = ("no Wiktionary candidates or period-frequency contrast and no judge: what is archaic and the "
                   "gloss are the teacher's",)

    def prompt_template(self):
        return PROMPT + repr(PERIOD_EN)

    def request(self, inst):
        p = inst["parameters"]
        src = next((x for x in inst["sources"] if x["role"] == "main"), None)
        doc = self.pool.get(src["doc_id"]) if self.pool is not None and src else None
        period = PERIOD_EN.get((doc or {}).get("period") or "", "19th or early 20th century")
        prompt = fill(PROMPT, period=period, max_items=p["max_items"], text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        items = d.get("items")
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            raise Reject('"items" must be a list of {"vyraz", "vyznam"} objects')
        text = inst["input"]["text"]
        mx = int(inst["parameters"]["max_items"])
        problems, recs = [], []
        if len(items) > mx:
            problems.append(f"{len(items)} expressions, at most {mx}")
        for it in items:
            v = str(it.get("vyraz") or "").strip(_EDGE)
            g = " ".join(str(it.get("vyznam") or "").split()).rstrip(".")
            if not v or not g:
                problems.append("an expression or an explanation is empty")
                continue
            span = anchor(text, v)
            if span is None:
                problems.append(f"{v!r} is not written like this in the text (copy it exactly)")
                continue
            if " ".join(text[span[0]:span[1]].split()) != " ".join(v.split()):
                problems.append(f"{v!r} is hyphenated at a line end in the text; leave it out")
                continue
            if len(words(v)) > MAX_EXPR_WORDS:
                problems.append(f"{v!r} has more than {MAX_EXPR_WORDS} words")
            n = len(words(g))
            if n > MAX_GLOSS_WORDS:
                problems.append(f"the explanation of {v!r} has {n} words (at most {MAX_GLOSS_WORDS})")
            if g.casefold() == v.casefold():
                problems.append(f"the explanation of {v!r} repeats it")
            bad = foreign_letters(g, text) + odd_letters(g, text)
            if bad:
                problems.append(f"the explanation of {v!r} has letters that are not Czech: {''.join(bad)}")
            if v[:1].isupper() and span[0] > 0 and text[:span[0]].rstrip()[-1:] not in ".!?:\"„":
                self.note(f"diagnostic: {v!r} is capitalized inside a sentence (a name?)")
            recs.append((span, {"vyraz": text[span[0]:span[1]], "vyznam": g}))
        recs.sort(key=lambda x: x[0])
        for (a, b), (c, _) in zip(recs, recs[1:]):
            if c[0] < a[1]:
                problems.append(f"{text[a[0]:a[1]]!r} and {text[c[0]:c[1]]!r} overlap: list each expression once")
        if problems:
            raise Reject("; ".join(problems))
        if not recs:
            self.note("no archaisms found (empty answer)")
        return {"fields": FIELDS, "records": [r for _, r in recs],
                "spans": [{"start": a, "end": b} for (a, b), _ in recs]}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = []
        if len(target["records"]) > int(rec["parameters"]["max_items"]):
            p.append("more records than max_items")
        for r, s in zip(target["records"], target.get("spans") or []):
            if text[s["start"]:s["end"]] != r["vyraz"]:
                p.append(f"{r['vyraz']!r} is not its source span")
            if not 1 <= len(words(r["vyznam"])) <= MAX_GLOSS_WORDS:
                p.append(f"gloss of {r['vyraz']!r} has a bad length")
        return p


SAMPLERS: list = []
GENERATORS = [ArchaismTeacher]
