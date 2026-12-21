"""A tiny synthetic v0.2-like dataset for the czech_gen tests and fixtures (invented text only, so
the committed fixture records contain no third-party or restricted data).

Documents cover train / validation / test, a benchmark-only source (wmt, in train), a train
document in an excluded component, and a train document linked into a test component.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

SENTENCES = [
    "Dne třetího května se sešlo obecní zastupitelstvo k mimořádné schůzi.",
    "Starosta oznámil, že okresní úřad nařídil opravu silnice k mlýnu.",
    "Po delší rozpravě bylo usneseno, aby se náklad uhradil z obecní pokladny.",
    "Učitel Josef Novák navrhl, aby se při škole zřídila malá knihovna.",
    "Návrh byl přijat všemi hlasy kromě dvou.",
    "Na jaře přijeli do vesnice zeměměřiči a vyměřili nové pozemky.",
    "Místní spolek dobrovolných hasičů koupil novou stříkačku.",
    "Ve čtvrtek večer se v hostinci U Zlatého lva konala taneční zábava.",
    "Výtěžek zábavy byl věnován chudým dětem z obce.",
    "Letošní úroda obilí byla podle hospodářů lepší než loňská.",
    "Kostelní věž byla poškozena bleskem a musí se opravit.",
    "Farář požádal obec o příspěvek na novou střechu fary.",
    "Obecní les byl rozdělen na dvanáct dílů pro těžbu dříví.",
    "Školní děti sázely na podzim mladé lípy podél cesty.",
    "Mlynář Karel Dvořák prodal svůj mlýn sousední obci.",
    "Nový most přes potok bude postaven ze dřeva a kamene.",
    "Zimní měsíce byly letos velmi chladné a sněhu napadlo mnoho.",
    "Poštovní úřad v městečku bude otevřen také v neděli dopoledne.",
    "Ředitel cukrovaru slíbil, že přijme na sezónu další dělníky.",
    "Večerní kurzy pro dospělé navštěvovalo přes třicet posluchačů.",
]


def _text(k: int, n_pars: int = 3, per_par: int = 5) -> str:
    pars = []
    for p in range(n_pars):
        ss = [SENTENCES[(k * 7 + p * 5 + i * 3) % len(SENTENCES)] for i in range(per_par)]
        pars.append(" ".join(ss))
    return "\n\n".join(pars)


def _doc(i: int, split: str, source: str = "wikisource", period: str = "1850-1899", year: int | None = 1870,
         component: str | None = None, genre: str = "periodical", text_origin: str = "transcription", **extra) -> dict:
    did = f"{source}:synthetic-{i:03d}"
    text = _text(i)
    d = {"id": did, "schema_version": "1.0", "source": source, "source_id": f"synthetic-{i:03d}", "text": text,
         "genre": genre, "text_origin": text_origin,
         "license": {"id": "synthetic", "redistribution": "allowed"}, "title": f"Dokument {i}", "year": year,
         "language": "cs", "group_id": None, "variants": {}, "provenance": {"synthetic": True}, "meta": {},
         "period": period, "n_chars": len(text), "text_sha1": hashlib.sha1(text.encode()).hexdigest(),
         "split": split, "component": component or f"doc:{did}", "dedup": {"near_duplicates": [], "overlaps": []}}
    d.update(extra)
    return d


def documents() -> list[dict]:
    docs = []
    for i in range(30):                                   # ordinary train documents, two periods
        hist = i % 2 == 0
        docs.append(_doc(i, "train", source="wikisource" if hist else "wikipedia",
                         period="1850-1899" if hist else "2010+", year=1870 if hist else 2015,
                         genre="periodical" if hist else "encyclopedic",
                         text_origin="transcription" if hist else "born_digital"))
    docs.append(_doc(40, "validation"))
    docs += [_doc(50, "test"), _doc(51, "test", component="doc:wikisource:synthetic-050")]
    docs.append(_doc(60, "train", source="wmt", genre="news", text_origin="born_digital", period="2010+", year=2019))
    docs.append(_doc(70, "train", component="comp:benchmark-linked"))   # listed component (fixture)
    return docs


def exclusions_dict() -> dict:
    return {"benchmark_version": "bench-test", "dataset_version": "vtest", "rule": "synthetic",
            "splits": ["test"], "sources": ["wmt"],
            "components": ["doc:wikisource:synthetic-050", "comp:benchmark-linked"],
            "documents": ["wikisource:synthetic-050", "wikisource:synthetic-051"],
            "non_test_documents": ["wmt:synthetic-060"]}


def manifest_dict(build_sha: str) -> dict:
    return {"benchmark_version": "bench-test", "dataset_version": "vtest", "dataset_build_sha256": build_sha,
            "counts": {"documents": 2, "components": 2},
            "cases": [{"id": "t/1", "documents": ["wikisource:synthetic-050"]},
                      {"id": "t/2", "documents": ["wikisource:synthetic-051", "wmt:synthetic-060"]}]}


def write_dataset(root: Path, version: str = "vtest") -> Path:
    """data/dataset/<version>/{split}.jsonl.gz + build.json, and a benchmark dir with the
    exclusions and a manifest recording the build hash. Returns the exclusions path."""
    ds = root / "dataset" / version
    ds.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        with gzip.open(ds / f"{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for d in documents():
                if d["split"] == split:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
    (ds / "build.json").write_text(json.dumps({"version": version, "synthetic": True}))
    build_sha = hashlib.sha256((ds / "build.json").read_bytes()).hexdigest()
    bench = root / "benchmark"
    bench.mkdir(parents=True, exist_ok=True)
    (bench / "exclusions.json").write_text(json.dumps(exclusions_dict()))
    (bench / "manifest.json").write_text(json.dumps(manifest_dict(build_sha)))
    return bench / "exclusions.json"
