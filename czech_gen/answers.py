"""Teacher answers -> the final answer text and structured values (#23).

The runner (#5) already separates reasoning from the answer when the endpoint reports it
(`reasoning_content`, `reasoning`, or `<think>` tags with `strip_think`). Answers are cleaned here
again, because a target must never contain teacher thinking:

* `final_answer` removes the `<think>...</think>` blocks before the answer (one or several; the
  first one's opening tag may be missing); an unterminated one means that the model gave no final
  answer, and reasoning markup after the start of the answer is a Reject. Code fences around the whole answer are
  removed.
* `parse_json` reads a JSON value of the expected type. A preamble or epilogue around one JSON
  value ("Here is the JSON: {...}") is tolerated and reported in `notes`; anything else is a
  Reject with the reason, which the retry feeds back to the teacher.
* `plain_text` checks a free-text answer that is new text (a summary): no label line
  ("Shrnutí:"), no Markdown headings or bullets where the task wants prose, no meta commentary
  ("Poznámka:", "Here is ..."). A rewrite or translation of a source is kept as given (only
  reasoning and a code fence around it are removed): regular expressions cannot tell its
  content from commentary.
"""

from __future__ import annotations

import json
import re

from .interfaces import Reject

_FENCE = re.compile(r"^\s*```[\w-]*[ \t]*\n(.*?)\n?```\s*$", re.S)
_THINK_OPEN = re.compile(r"<think>|<thinking>|<reasoning>", re.I)
_THINK_CLOSE = re.compile(r"</(think|thinking|reasoning)>", re.I)
_THINK_ANY = re.compile(r"</?(think|thinking|reasoning)>", re.I)
_LEADING_THINK = re.compile(r"\s*<(think|thinking|reasoning)>", re.I)


def final_answer(output: str | None) -> str:
    if output is None:
        raise Reject("no answer")
    text = output
    first = _THINK_CLOSE.search(text)
    if first:                       # leading reasoning; its opening tag may be in the chat template
        head = text[:first.start()]
        op = _THINK_OPEN.search(head)
        if op and head[:op.start()].strip():
            raise Reject("reasoning markup inside the answer; give the final answer only")
        text = text[first.end():]
        while _LEADING_THINK.match(text):           # further reasoning blocks before the answer
            close = _THINK_CLOSE.search(text)
            if not close:
                raise Reject("the answer is an unterminated reasoning trace, without a final answer")
            text = text[close.end():]
    if _LEADING_THINK.match(text) and not _THINK_CLOSE.search(text):
        raise Reject("the answer is an unterminated reasoning trace, without a final answer")
    if _THINK_ANY.search(text):
        raise Reject("reasoning markup inside the answer; give the final answer only")
    m = _FENCE.match(text)
    if m:
        text = m.group(1)
    text = text.strip()
    if not text:
        raise Reject("empty answer")
    return text


def _raw_decode_at(text: str, i: int):
    try:
        return json.JSONDecoder().raw_decode(text, i)
    except json.JSONDecodeError:
        return None


def _check_unicode(value: object) -> object:
    """A JSON escape can decode to a lone surrogate (`"\\ud8b4"`), which is no text and cannot be
    stored as UTF-8: such an answer is malformed (rejected, so the teacher retries)."""
    try:
        json.dumps(value, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise Reject("the answer contains an invalid Unicode escape") from None
    return value


def parse_json(output: str, kind: type = dict) -> tuple[object, list[str]]:
    """(value, notes). The whole answer is one JSON value of `kind`; otherwise one JSON value of
    that kind surrounded by prose (noted), else Reject."""
    text = final_answer(output)
    try:
        value = json.loads(text)
        if isinstance(value, kind):
            return _check_unicode(value), []
        raise Reject(f"the answer is JSON but not a {'JSON object' if kind is dict else 'JSON array'}")
    except json.JSONDecodeError:
        pass
    opener = "{" if kind is dict else "["
    found = []
    for i, ch in enumerate(text):
        if ch != opener:
            continue
        r = _raw_decode_at(text, i)
        if r is not None and isinstance(r[0], kind):
            found.append((i, r[1], r[0]))
            break
    if not found:
        raise Reject("the answer is not valid JSON")
    start, end, value = found[0]
    after = text[end:]
    j = after.find(opener)
    if j >= 0 and _raw_decode_at(after, j) is not None:
        raise Reject("the answer contains more than one JSON value")
    rest = (text[:start] + after).strip()
    return _check_unicode(value), ([f"text around the JSON removed ({len(rest)} chars)"] if rest else [])


LABEL_LINE = re.compile(r"^\s*(?:\*\*)?(shrnutí|souhrn|překlad|translation|summary|přepis|text|odpověď|answer|"
                        r"modernizovaný text|modernizace|výsledek|übersetzung|preklad)(?:\*\*)?\s*:\s*", re.I)
META = re.compile(r"^\s*(here is|here's|here are|sure[,!]|certainly[,!]|below is|hier ist)", re.I)
NOTE_LINE = re.compile(r"^\s*(?:\*\*)?(poznámka|pozn\.|note|vysvětlení|explanation|komentář|anmerkung)"
                       r"(?:\*\*)?\s*:", re.I | re.M)
MD_HEADING = re.compile(r"^\s*#{1,6}\s", re.M)
MD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S", re.M)


def plain_text(output: str, *, allow_lines: bool = True, allow_bullets: bool = False,
               source: str | None = None) -> tuple[str, list[str]]:
    """(text, notes) of a free-text answer. Without `source` (a summary: new text), a leading
    label ("Shrnutí:") is removed and noted, and meta commentary, notes and Markdown are rejected.
    With `source` (a rewrite or translation of it) the answer is kept as the teacher gave it:
    only unambiguous wrappers (reasoning, a code fence around the whole answer) are removed,
    because a faithful rendering of the source can look like a label or a comment ("Zde je
    návod" -> "Here is a guide"; "Znění:" -> "Text:")."""
    text = final_answer(output)
    if source is not None:
        return text, []
    notes = []
    m = LABEL_LINE.match(text)
    if m:
        text = text[m.end():].strip()
        notes.append(f"label {m.group(1)!r} removed")
        if not text:
            raise Reject("the answer is only a label")
    if META.match(text):
        raise Reject("the answer starts with a comment to the user instead of the requested text")
    if NOTE_LINE.search(text):
        raise Reject("the answer contains a note or explanation besides the requested text")
    if MD_HEADING.search(text):
        raise Reject("the answer contains Markdown headings")
    if not allow_bullets and MD_BULLET.search(text):
        raise Reject("the answer contains a list where running text was requested")
    if text.count("**") >= 2:
        raise Reject("the answer contains Markdown emphasis")
    if not allow_lines and "\n" in text:
        raise Reject("the answer has several lines where one paragraph was requested")
    return text, notes
