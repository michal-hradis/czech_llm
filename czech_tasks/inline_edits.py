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
    letter case, an addition around the original (two insertions, e.g. wrapping in brackets), a
    removal around it (two deletions), or a replacement."""
    if original == replacement:
        return original
    if not original:
        return tag("insert", replacement)
    if not replacement:
        return tag("delete", original)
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
