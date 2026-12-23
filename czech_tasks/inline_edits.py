"""Inline edit markup (#56): a small, explicit convention for marking edits inside a text.

    <delete>text</delete>              delete the text
    <insert>text</insert>              insert the text here
    <replace new="new">text</replace>  replace the text by `new`
    <uppercase>text</uppercase>        the text in upper case
    <lowercase>text</lowercase>        the text in lower case

Tags are neither nested nor overlapping. The content is exact: spaces inside a tag belong to the
edit, and nothing outside the tags changes. In the attribute `new`, "&" is written "&amp;",
'"' "&quot;", "<" "&lt;" and ">" "&gt;" (and only these four entities are read there); the
content is literal text. Any other "<" is ordinary text: only these exact tags
are markup. A text that contains one of the tag strings literally cannot be marked (the markup
would be ambiguous). This is not an XML editing language: there is no nesting, no other
attribute and no other entity.

Applying the markup gives the edited text; reverting it (keeping the marked original, dropping
the inserts) gives the original text.
"""

from __future__ import annotations

import re

OPS = ("delete", "insert", "replace", "uppercase", "lowercase")
TAG_STRINGS = tuple(f"<{t}" for t in OPS) + tuple(f"</{t}>" for t in OPS)
_TAG = re.compile(r'<(delete|insert|uppercase|lowercase)>(.*?)</\1>|<replace new="([^"<>]*)">(.*?)</replace>', re.S)


class MarkupError(ValueError):
    pass


def has_markup(text: str) -> bool:
    """Does the text contain a tag string of the convention (literally or as markup)?"""
    return any(t in text for t in TAG_STRINGS)


_ESCAPES = (("&", "&amp;"), ('"', "&quot;"), ("<", "&lt;"), (">", "&gt;"))
_ENTITY = re.compile("|".join(re.escape(e) for _, e in _ESCAPES))
_UNESCAPE = {e: c for c, e in _ESCAPES}


def escape_attr(s: str) -> str:
    for c, e in _ESCAPES:
        s = s.replace(c, e)
    return s


def unescape_attr(s: str) -> str:
    return _ENTITY.sub(lambda m: _UNESCAPE[m.group(0)], s)


def tag(op: str, content: str, new: str | None = None) -> str:
    if has_markup(content):
        raise MarkupError("the content contains a tag string of the convention")
    if op == "replace":
        return f'<replace new="{escape_attr(new or "")}">{content}</replace>'
    if op not in OPS:
        raise MarkupError(f"unknown operation {op!r}")
    return f"<{op}>{content}</{op}>"


def result(op: str, content: str, new: str | None = None) -> str:
    """What a tag stands for in the edited text."""
    return {"delete": "", "insert": content, "replace": new or "", "uppercase": content.upper(),
            "lowercase": content.lower()}[op]


def parse(text: str) -> list[dict]:
    """The tags of a marked text: start, end (of the tag in the marked text), op, content, new.
    MarkupError for a tag string outside a well-formed tag (unbalanced, nested, misspelled)."""
    out, cur, rest = [], 0, []
    for m in _TAG.finditer(text):
        rest.append(text[cur:m.start()])
        if m.group(1):
            op, content, new = m.group(1), m.group(2), None
        else:
            op, content, new = "replace", m.group(4), unescape_attr(m.group(3))
        if has_markup(content):
            raise MarkupError("nested or unbalanced tags")
        out.append({"start": m.start(), "end": m.end(), "op": op, "content": content, "new": new})
        cur = m.end()
    rest.append(text[cur:])
    if any(has_markup(r) for r in rest):
        raise MarkupError("a tag outside the convention, or an unbalanced one")
    return out


def _rebuild(text: str, piece) -> str:
    out, cur = [], 0
    for t in parse(text):
        out.append(text[cur:t["start"]])
        out.append(piece(t))
        cur = t["end"]
    out.append(text[cur:])
    return "".join(out)


def apply(text: str) -> str:
    """The edited text."""
    return _rebuild(text, lambda t: result(t["op"], t["content"], t["new"]))


def revert(text: str) -> str:
    """The original text: marked originals kept, inserts dropped."""
    return _rebuild(text, lambda t: "" if t["op"] == "insert" else t["content"])


def edit_tags(original: str, replacement: str) -> str:
    """The markup of one edit original -> replacement: an insertion, a deletion, a change of
    letter case (of the letters that change), an addition around the original (two insertions, e.g. wrapping in brackets), a
    removal around it (two deletions), or a replacement."""
    if original == replacement:
        return original
    if not original:
        return tag("insert", replacement)
    if not replacement:
        return tag("delete", original)
    # punctuation, quotes and spaces both sides share stay outside the tag ("pritelem,“" ->
    # "přítelem,“" marks only the word)
    a = 0
    while a < min(len(original), len(replacement)) and original[a] == replacement[a] and not original[a].isalnum():
        a += 1
    b = 0
    while (b < min(len(original), len(replacement)) - a and original[-1 - b] == replacement[-1 - b]
           and not original[-1 - b].isalnum()):
        b += 1
    if a or b:
        end = len(original) - b
        return original[:a] + edit_tags(original[a:end], replacement[a:len(replacement) - b]) + original[end:]
    # a change of spaces, hyphens or punctuation only ("zdestál" -> "zde stál", "pro-\nblém" ->
    # "problém") marks just that change
    n = min(len(original), len(replacement))
    p = 0
    while p < n and original[p] == replacement[p]:
        p += 1
    q = 0
    while q < n - p and original[-1 - q] == replacement[-1 - q]:
        q += 1
    mo, mr = original[p:len(original) - q], replacement[p:len(replacement) - q]
    if (p or q) and not any(c.isalnum() for c in mo + mr):
        return original[:p] + edit_tags(mo, mr) + original[len(original) - q:]
    cased = _case_runs(original, replacement)
    if cased is not None:
        return cased
    if replacement == original.upper():
        return tag("uppercase", original)
    if replacement == original.lower():
        return tag("lowercase", original)
    k = replacement.find(original)
    if k >= 0:
        a, b = replacement[:k], replacement[k + len(original):]
        return (tag("insert", a) if a else "") + original + (tag("insert", b) if b else "")
    k = original.find(replacement)
    if k >= 0:
        a, b = original[:k], original[k + len(replacement):]
        return (tag("delete", a) if a else "") + replacement + (tag("delete", b) if b else "")
    return tag("replace", original, replacement)


def _case_runs(original: str, replacement: str) -> str | None:
    """A change of letter case only, marked on the letters that change (e.g. "praha" -> "Praha"
    is <uppercase>p</uppercase>raha); None if the edit is not a pure change of case."""
    if len(original) != len(replacement):
        return None
    kinds = []
    for c, r in zip(original, replacement):
        kinds.append(None if c == r else "uppercase" if r == c.upper() else "lowercase" if r == c.lower() else "x")
    if "x" in kinds:
        return None
    out, i = [], 0
    while i < len(original):
        j = i
        while j < len(original) and kinds[j] == kinds[i]:
            j += 1
        out.append(original[i:j] if kinds[i] is None else tag(kinds[i], original[i:j]))
        i = j
    marked = "".join(out)
    return marked if apply(marked) == replacement else None


def mark_edits(source: str, edits: list[dict]) -> str:
    """The source with text_edit edits (source offsets, sorted) marked inline. MarkupError if
    the source or an edit contains a tag string of the convention."""
    if has_markup(source):
        raise MarkupError("the source contains a tag string of the convention")
    out, cur = [], 0
    for e in edits:
        out.append(source[cur:e["start"]])
        out.append(edit_tags(source[e["start"]:e["end"]], e["replacement"]))
        cur = e["end"]
    out.append(source[cur:])
    return "".join(out)
