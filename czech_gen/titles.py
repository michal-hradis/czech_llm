"""Academic titles next to person names (#136, ext.ner `titles`).

The NER annotation keeps titles and functions outside person spans ("Dr.", "starosta"). Academic
titles are a closed list, so a person span can be extended over the titles written directly
before it ("prof. MUDr. Jan Novák") and after it ("Jan Novák, Ph.D.") without a teacher:
`with_titles` gives the target of a request for names including their titles. Functions and
roles ("starosta", "ministr") are an open class and are not handled here.
"""

from __future__ import annotations

import re

PRE = ["Ing. arch.", "akad. mal.", "akad. soch.", "Bc.", "BcA.", "Ing.", "Mgr.", "MgA.", "MUDr.", "MDDr.",
       "MVDr.", "JUDr.", "PhDr.", "RNDr.", "PharmDr.", "ThDr.", "ThLic.", "PaedDr.", "RSDr.", "ICDr.", "PhMr.",
       "Dr.", "dr.", "doc.", "Doc.", "prof.", "Prof."]
POST = ["Ph.D.", "Th.D.", "CSc.", "DrSc.", "DiS.", "MBA", "LL.M.", "dr. h. c.", "Dr. h. c."]
_P = "|".join(re.escape(t) for t in sorted(PRE, key=len, reverse=True))
_Q = "|".join(re.escape(t) for t in sorted(POST, key=len, reverse=True))
BEFORE = re.compile(rf"(?:(?<=\s)|(?<=^)|(?<=[(„\"]))(?:(?:{_P})\s+)+$")
AFTER = re.compile(rf"^(?:,?\s(?:{_Q}))+(?![\w])")
STARTS = re.compile(rf"^(?:{_P})(?:\s|$)")
ENDS = re.compile(rf"(?:^|\s|,)(?:{_Q})$")


def title_extent(text: str, start: int, end: int) -> tuple[int, int]:
    """The span extended over the academic titles directly before and after it."""
    m = BEFORE.search(text[max(0, start - 80):start])
    s = start - len(m.group(0)) if m else start
    m = AFTER.match(text[end:end + 60])
    return s, (end + len(m.group(0)) if m else end)


def has_title(span_text: str) -> bool:
    """The span already contains a title at its start or end (an annotation that did not keep
    titles outside: no titles variant can be derived from it)."""
    return bool(STARTS.match(span_text) or ENDS.search(span_text))


def with_titles(text: str, spans: list[dict], person: str = "osoba") -> list[dict] | None:
    """The spans with every person span extended over its titles; None if a person span already
    contains a title or another span lies in the added titles."""
    out, added = [], []
    for sp in spans:
        if sp.get("label") == person:
            if has_title(sp["text"]):
                return None
            s, e = title_extent(text, sp["start"], sp["end"])
            added += [(s, sp["start"]), (sp["end"], e)]
            sp = {**sp, "start": s, "end": e, "text": text[s:e]}
        out.append(sp)
    for sp in spans:
        if any(a < b and sp["start"] < b and a < sp["end"] for a, b in added):
            return None
    return out


def titled(text: str, spans: list[dict], person: str = "osoba") -> bool:
    """Some person span has an academic title next to it (and none contains one already)."""
    ps = [sp for sp in spans if sp.get("label") == person]
    if not ps or any(has_title(sp["text"]) for sp in ps):
        return False
    return any(title_extent(text, sp["start"], sp["end"]) != (sp["start"], sp["end"]) for sp in ps)
