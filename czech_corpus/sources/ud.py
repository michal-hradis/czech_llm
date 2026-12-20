"""Universal Dependencies Czech treebanks – manually annotated documents.

Plain text is reconstructed per document from ``# text`` comments; the
morphological/syntactic annotation stays in the raw CoNLL-U files and is
referenced by ``meta.ud`` (file + sentence ids), so tasks built on morphology,
lemmas or syntax can join it back exactly.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from ..schema import Document, License
from ..utils import RAW_DIR, stable_unit

NAME = "ud"

BY_SA = License(id="CC-BY-SA-4.0", redistribution="allowed",
                url="https://creativecommons.org/licenses/by-sa/4.0/")
BY_NC_SA = License(id="CC-BY-NC-SA-4.0", redistribution="noncommercial",
                   url="https://creativecommons.org/licenses/by-nc-sa/4.0/")

TREEBANKS = {
    "UD_Czech-PDT": BY_NC_SA,
    "UD_Czech-CAC": BY_SA,
    "UD_Czech-CLTT": BY_SA,
    "UD_Czech-FicTree": BY_NC_SA,
    "UD_Czech-PUD": BY_SA,
}

# PDT-C document id prefixes: (genre, collection, year rule)
_PDT = [
    (r"^lnd?(\d\d)", "news", "Lidové noviny"),
    (r"^mf(\d\d)", "news", "Mladá fronta Dnes"),
    (r"^cmpr(\d\d)", "periodical", "Českomoravský Profit (business weekly)"),
    (r"^vesm(\d\d)", "scientific", "Vesmír (popular science)"),
    (r"^wsj", "news", "Wall Street Journal (translated to Czech)"),
    (r"^pdtsc", "spoken", "PDTSC (transcribed dialogues)"),
    (r"^faust", "web", "Faust (user requests to MT)"),
]


def _classify(treebank: str, doc_id: str) -> tuple[str, str, int | None, str]:
    """Return genre, collection, year, year semantics."""
    if treebank == "UD_Czech-PDT":
        for pat, genre, coll in _PDT:
            m = re.match(pat, doc_id)
            if m:
                year = 1900 + int(m.group(1)) if m.groups() else None
                if coll.startswith("Wall"):
                    return genre, coll, 2000, "approximate (translated 2000s, originals 1989)"
                if coll.startswith("PDTSC"):
                    return genre, coll, 2005, "approximate (recorded 2000s)"
                if coll.startswith("Faust"):
                    return genre, coll, 2010, "approximate (collected ~2010)"
                return genre, coll, year, "from document id"
        return "news", "PDT-C", 1994, "approximate"
    if treebank == "UD_Czech-CAC":
        genre = {"a": "administrative", "n": "news", "s": "scientific"}.get(doc_id[:1], "other")
        return genre, "Czech Academic Corpus", 1978, "approximate (collection range 1971-1985)"
    if treebank == "UD_Czech-CLTT":
        return "administrative", "Czech Legal Text Treebank (accounting law)", 2010, "approximate"
    if treebank == "UD_Czech-FicTree":
        return "fiction", "FicTree (Czech fiction)", 2000, "approximate (1990s-2000s novels)"
    if treebank == "UD_Czech-PUD":
        return "news", "PUD (translated from English news/wiki)", 2017, "release year"
    return "other", treebank, None, None


def _iter_conllu_docs(path: Path) -> Iterator[tuple[str, list[list[str]], list[str]]]:
    """Yield (doc_id, paragraphs as lists of sentences, sentence ids)."""
    doc_id, paras, sent_ids = None, [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# newdoc"):
                if doc_id is not None and paras:
                    yield doc_id, paras, sent_ids
                m = re.match(r"# newdoc(?: id = (.*))?", line.strip())
                doc_id = (m.group(1) if m and m.group(1) else f"{path.stem}-{len(sent_ids)}").strip()
                paras, sent_ids = [[]], []
            elif line.startswith("# newpar"):
                if paras and paras[-1]:
                    paras.append([])
            elif line.startswith("# sent_id = "):
                sent_ids.append(line.split("=", 1)[1].strip())
            elif line.startswith("# text = "):
                if not paras:
                    paras = [[]]
                paras[-1].append(line.split("=", 1)[1].strip())
    if doc_id is not None and paras:
        yield doc_id, paras, sent_ids


def _detokenize(text: str) -> str:
    """Some UD parts (PDTSC transcripts) store space-separated tokens in ``# text``."""
    if text.count(" ,") < 0.5 * max(1, text.count(",")):
        return text
    text = re.sub(r" ([,.!?:;)\]“])", r"\1", text)
    text = re.sub(r"([(\[„]) ", r"\1", text)
    return text


def iter_documents(cfg: dict) -> Iterator[Document]:
    min_chars = int(cfg.get("min_chars", 300))
    seed = cfg.get("seed", 0)
    rate = cfg.get("sample_rate", {})
    for tb, lic in TREEBANKS.items():
        tb_dir = RAW_DIR / "ud" / tb
        if not tb_dir.exists():
            continue
        tb_rate = float(rate.get(tb, 1.0)) if isinstance(rate, dict) else float(rate)
        for path in sorted(tb_dir.glob("*.conllu")):
            for doc_id, paras, sent_ids in _iter_conllu_docs(path):
                if stable_unit(seed, NAME, tb, doc_id) >= tb_rate:
                    continue
                text = _detokenize("\n\n".join(" ".join(p) for p in paras if p).strip())
                if len(text) < min_chars:
                    continue
                genre, coll, year, ysem = _classify(tb, doc_id)
                yield Document(
                    source=NAME,
                    source_id=f"{tb.removeprefix('UD_Czech-')}/{doc_id}",
                    title=None,
                    text=text,
                    genre=genre,
                    text_origin="transcription" if genre == "spoken" else "born_digital",
                    year=year,
                    group_id=f"{NAME}:{tb}:{doc_id}",
                    collection=coll,
                    license=lic,
                    url="https://universaldependencies.org/treebanks/cs-comparison.html",
                    provenance={"dataset": f"github:UniversalDependencies/{tb}", "file": path.name,
                                "sampling": f"stable hash < {tb_rate}, >= {min_chars} chars"},
                    meta={"year_semantics": ysem,
                          "ud": {"treebank": tb, "file": path.name, "sent_ids": sent_ids},
                          "ud_split": path.stem.split("-ud-")[-1]},
                )
