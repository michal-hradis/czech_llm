"""Parse a model output in a given rendering back into a canonical prediction.

The same reference and metric then apply whatever rendering the case asked for: a reordering
given as ids, as JSON or as reordered text all become `{"order": [...]}`; a lemmatization given as
text, as word/lemma pairs or as JSON all become `{"lemmas": [...]}`.

`parse(case, output, lenient=False)` returns (prediction or None, problems). Strict parsing
accepts exactly the rendering. Lenient parsing (a diagnostic, never the primary score) first
removes a Markdown code fence, surrounding quotes and a trailing period of a label, the most
common harmless deviations, so that "recovered" scores can show how much of a model's loss is
pure formatting.
"""

from __future__ import annotations

import json
import re

from czech_tasks.checks import strip_tags
from czech_tasks.render import UNCHANGED

from .text import nfc

_FENCE = re.compile(r"^\s*```[\w-]*\n(.*?)\n?```\s*$", re.S)


def unfence(out: str) -> str:
    m = _FENCE.match(out)
    return m.group(1) if m else out


def _json(out: str):
    try:
        return json.loads(out)
    except (json.JSONDecodeError, TypeError):
        return None


def _apply_inline_corrections(out: str) -> str:
    return re.sub(r'<opr puv="[^"]*">(.*?)</opr>', lambda m: m.group(1), out, flags=re.S)


_LIST_MARK = re.compile(r"(?:[-*•]|\d{1,2}[.)]|\[[^\]\s]{1,3}\]|[A-Z][.)])[ \t]+")


def _split_items(out: str, items: dict[str, str], lenient: bool = False) -> tuple[list[str] | None, str | None]:
    """Segment `out` into complete, non-overlapping items, each exactly once, separated only by
    whitespace (lenient: also list markers such as "1.", "-", "[B]" before an item). Returns the
    item ids in order, or (None, problem) if no segmentation exists or two segmentations give
    different orders (an item that is a prefix of another can make that possible)."""
    text = out.strip()
    found: list[list[str]] = []

    def skip(pos: int) -> int:
        while True:
            m = re.compile(r"\s+").match(text, pos)
            if m and m.end() > pos:
                pos = m.end()
                continue
            if lenient:
                m = _LIST_MARK.match(text, pos)
                if m:
                    pos = m.end()
                    continue
            return pos

    def rec(pos: int, left: dict[str, str], acc: list[str]) -> None:
        if len(found) > 1:
            return
        pos = skip(pos)
        if not left:
            if pos == len(text):
                found.append(list(acc))
            return
        for k, v in left.items():
            if text.startswith(v, pos):
                end = pos + len(v)
                if end < len(text) and not (text[end].isspace() or (lenient and _LIST_MARK.match(text, end))):
                    continue                   # an item must end where a separator starts
                rec(end, {kk: vv for kk, vv in left.items() if kk != k}, acc + [k])
    rec(0, dict(items), [])
    if not found:
        return None, "output is not the items, each exactly once, in some order"
    if len(found) > 1 and found[0] != found[1]:
        return None, "ambiguous: the output can be split into the items in more than one order"
    return found[0], None


def parse(case: dict, output: str | None, lenient: bool = False) -> tuple[dict | None, list[str]]:
    if output is None:
        return None, ["missing output"]
    out = nfc(output)
    if lenient:
        out = unfence(out).strip()
    ttype, rep = case["target_type"], case["representation"]
    src = case["input"].get("text")
    try:
        if ttype == "text":
            if rep == "plain":
                return {"text": out.strip()}, []
            if rep == "json_wrapper":
                d = _json(out)
                if isinstance(d, dict) and isinstance(d.get("text"), str):
                    return {"text": d["text"]}, []
                return None, ['expected {"text": ...}']
        if ttype == "text_edit":
            if rep == "corrected_text":
                return {"text": out.rstrip()}, []
            if rep == "unchanged_marker":
                return {"text": src if out.strip() == UNCHANGED else out.rstrip()}, []
            if rep == "inline_corrections":
                return {"text": _apply_inline_corrections(out).rstrip()}, []
        if ttype == "ordering":
            items = case["input"]["items"]
            o = out.strip()
            if rep == "id_sequence":
                ids = [x.strip() for x in o.split(",")]
                if lenient:
                    ids = [x.strip(" []().") for x in re.split(r"[,\s]+", o) if x.strip(" []().")]
                return {"order": ids}, []
            if rep == "json_ids":
                d = _json(o)
                if isinstance(d, list):
                    return {"order": [str(x) for x in d]}, []
                return None, ["expected a JSON array"]
            if rep == "tagged_items":
                ids = re.findall(r"^\[([^\]]+)\]", o, flags=re.M)
                return {"order": ids}, []
            if rep == "reordered_text":
                order, prob = _split_items(o, items, lenient)
                return ({"order": order}, []) if order else (None, [prob])
            if rep == "renumbered_items":
                inv = {v: k for k, v in items.items()}
                lines = [re.sub(r"^\s*\d+\.\s+", "", x).strip() for x in o.split("\n") if x.strip()]
                order = [inv.get(x) for x in lines]
                if None in order or sorted(order) != sorted(items):
                    return None, ["lines are not the items, each exactly once"]
                return {"order": order}, []
        if ttype == "token_annotation":
            if rep == "lemmatized_text":
                return {"lemmas": [t for t in _strip_punct(out.split())]}, []
            if rep == "word_slash":
                pairs = [t.rsplit("/", 1) for t in out.split() if "/" in t]
                return {"lemmas": [lem for w, lem in pairs if not _is_punct(w)]}, []
            if rep == "json_tokens":
                d = _json(out)
                if isinstance(d, list) and all(isinstance(x, dict) for x in d):
                    return {"lemmas": [str(x.get("lemma", "")) for x in d
                                       if not _is_punct(str(x.get("slovo", "")))]}, []
                return None, ["expected a JSON array of objects"]
        if ttype == "labels":
            if rep == "label_only":
                lab = out.strip()
                if lenient:
                    lab = lab.strip("\"'„“*").rstrip(".").strip()
                return {"labels": [lab]}, []
            if rep == "json":
                d = _json(out)
                if isinstance(d, dict) and "kategorie" in d:
                    v = d["kategorie"]
                    return {"labels": v if isinstance(v, list) else [v]}, []
                return None, ['expected {"kategorie": ...}']
    except Exception as e:                     # never crash on a malformed output
        return None, [f"unparsable ({type(e).__name__}: {e})"]
    return None, [f"no parser for {ttype}.{rep}"]


_PUNCT_RE = re.compile(r"^[\W_]+$")


def _is_punct(tok: str) -> bool:
    return bool(_PUNCT_RE.match(tok))


def _strip_punct(toks: list[str]) -> list[str]:
    """Whitespace tokens of a lemmatized text without attached punctuation ("voda." -> "voda")."""
    out = []
    for t in toks:
        core = re.sub(r"^[^\w]+|[^\w]+$", "", t)
        if core:
            out.append(core)
    return out


def gold_lemma_words(case: dict) -> list[str]:
    """The reference lemmas in the unit the parsers produce (one per word token)."""
    return [t["lemma"] for t in case["target"]["tokens"] if t["upos"] != "PUNCT"]


__all__ = ["parse", "unfence", "gold_lemma_words", "strip_tags"]
