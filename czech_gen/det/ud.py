"""UD Czech annotation of the dataset's UD documents (data/raw/ud, the CoNLL-U files the #2
documents were built from; `meta.ud` names the treebank, file and sentence ids).

A UD document's text is its sentences' `# text` joined by a space within a paragraph and a blank
line between paragraphs, so every sentence is a verbatim span of the document; documents whose
text was detokenized (spoken transcripts) do not match and are not used.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from czech_corpus.utils import RAW_DIR

UD_DIR = RAW_DIR / "ud"
_MEMO: dict = {}


@lru_cache(maxsize=None)
def version() -> str:
    """Commits of the treebanks in data/raw/ud (part of the generator's tools)."""
    out = []
    for d in sorted(UD_DIR.glob("UD_Czech-*")):
        c = d / "COMMIT"
        out.append(f"{d.name}@{c.read_text().strip()[:12] if c.exists() else 'unknown'}")
    return ", ".join(out) or "unavailable"


def _feats(s: str) -> dict:
    if s == "_":
        return {}
    return dict(kv.split("=", 1) for kv in s.split("|") if "=" in kv)


@lru_cache(maxsize=64)
def read_conllu(path: Path) -> dict[str, dict]:
    """sent_id -> {text, tokens: [{form, lemma, upos, feats, id, head, deprel, udeprel}], mwt}; id and
    head are the CoNLL-U word indices within the sentence (head 0 = the root, -1 if not a number);
    deprel is the full relation (with its subtype), udeprel the universal relation without it."""
    out, cur = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id = "):
                cur = {"id": line.split("=", 1)[1].strip(), "text": None, "tokens": [], "mwt": False}
                out[cur["id"]] = cur
            elif line.startswith("# text = ") and cur is not None:
                cur["text"] = line.split("=", 1)[1].strip()
            elif line and not line.startswith("#") and cur is not None:
                cols = line.split("\t")
                if "-" in cols[0]:
                    cur["mwt"] = True
                elif "." not in cols[0]:
                    tok = {"form": cols[1], "lemma": cols[2], "upos": cols[3], "feats": _feats(cols[5]),
                           "id": int(cols[0]), "head": int(cols[6]) if cols[6].isdigit() else -1,
                           "deprel": cols[7], "udeprel": cols[7].split(":")[0]}
                    fun = _functor(cols[9]) if len(cols) > 9 else None
                    if fun:
                        tok["functor"] = fun
                    cur["tokens"].append(tok)
    return out


def _functor(misc: str) -> str | None:
    """The tectogrammatical functor of a PDT-C token (MISC `Functor=<head>:<functor>,...`, the
    entry of the first t-node; e.g. CAUS, COND, TWHEN, CSQ, ADVS, PREC), or None. Only the
    PDT-C files with tectogrammatical annotation (the *-t* parts and dev/test) carry it."""
    for kv in misc.split("|"):
        if kv.startswith("Functor="):
            first = kv[len("Functor="):].split(",")[0]
            return first.split(":")[-1] or None
    return None


def sentences(doc: dict) -> list[tuple[tuple[int, int], dict]] | None:
    """[(span in doc text, sentence)] in document order, or None if the document is not a UD
    document or its text does not contain its sentences verbatim."""
    meta = (doc.get("meta") or {}).get("ud")
    if doc.get("source") != "ud" or not meta:
        return None
    key = (doc["id"], doc.get("text_sha1"))
    if key in _MEMO:
        return _MEMO[key] or None
    path = UD_DIR / meta["treebank"] / meta["file"]
    out = []
    if path.exists():
        sents = read_conllu(path)
        cur = 0
        for sid in meta["sent_ids"]:
            s = sents.get(sid)
            if not s or not s["text"]:
                out = []
                break
            k = doc["text"].find(s["text"], cur)
            if k < 0:
                out = []
                break
            out.append(((k, k + len(s["text"])), s))
            cur = k + len(s["text"])
    _MEMO[key] = out
    return out or None


def anchored_sentences(doc: dict) -> list[tuple[tuple[int, int], dict]] | None:
    """Like sentences(), but each sentence is found by its tokens, left to right in the document
    text (span: first token start to last token end), so detokenized documents (the PDTSC spoken
    transcripts, whose `# text` has a space before punctuation) are covered too. None if a token
    is not found."""
    meta = (doc.get("meta") or {}).get("ud")
    if doc.get("source") != "ud" or not meta:
        return None
    key = ("anchored", doc["id"], doc.get("text_sha1"))
    if key in _MEMO:
        return _MEMO[key] or None
    path = UD_DIR / meta["treebank"] / meta["file"]
    out, cur, text = [], 0, doc["text"]
    sents = read_conllu(path) if path.exists() else {}
    for sid in meta["sent_ids"]:
        s = sents.get(sid)
        first = None
        for t in (s or {}).get("tokens") or []:
            k = text.find(t["form"], cur)
            if k < 0 or text[cur:k].strip():         # only whitespace between tokens and sentences
                first = None
                break
            first = k if first is None else first
            cur = k + len(t["form"])
        if first is None:
            out = []
            break
        out.append(((first, cur), s))
    _MEMO[key] = out
    return out or None


def sentence_spans(doc: dict) -> list[tuple[int, int]] | None:
    s = sentences(doc)
    return [x[0] for x in s] if s else None


def treebank(doc: dict) -> str | None:
    return ((doc.get("meta") or {}).get("ud") or {}).get("treebank")
