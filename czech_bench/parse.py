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


def _split_items(out: str, items: dict[str, str]) -> list[str] | None:
    """Ids of the items in the order they appear in `out` (reordered or renumbered text)."""
    text = out.strip()
    by_len = sorted(items.items(), key=lambda kv: -len(kv[1]))
    found = []
    for k, v in by_len:
        pos = text.find(v)
        if pos < 0:
            return None
        found.append((pos, k))
    found.sort()
    return [k for _, k in found]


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
            if rep in ("reordered_text", "renumbered_items"):
                order = _split_items(o, items)
                return ({"order": order}, []) if order else (None, ["items not found verbatim"])
        if ttype == "token_annotation":
            if rep == "lemmatized_text":
                return {"lemmas": [t for t in _strip_punct(out.split())]}, []
            if rep == "word_slash":
                return {"lemmas": [t.rsplit("/", 1)[1] for t in out.split() if "/" in t]}, []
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
