"""Czech Wikipedia (wikimedia/wikipedia, 20231101.cs) – contemporary encyclopedic text."""

from __future__ import annotations

from collections.abc import Iterator

import pyarrow.parquet as pq

from ..schema import Document, License
from ..utils import RAW_DIR, stable_unit

NAME = "wikipedia"
LICENSE = License(
    id="CC-BY-SA-4.0",
    redistribution="allowed",
    url="https://creativecommons.org/licenses/by-sa/4.0/",
    notes="Attribution via article URL; share-alike applies to derived text.",
)
SNAPSHOT = "20231101"


def iter_documents(cfg: dict) -> Iterator[Document]:
    files = sorted((RAW_DIR / "wikipedia").glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError("run scripts/download_public.sh first")
    rate = float(cfg.get("sample_rate", 0.03))
    min_chars = int(cfg.get("min_chars", 1500))
    max_chars = int(cfg.get("max_chars", 60000))
    seed = cfg.get("seed", 0)
    for f in files:
        table = pq.read_table(f, columns=["id", "url", "title", "text"])
        for row in table.to_pylist():
            if stable_unit(seed, NAME, row["id"]) >= rate:
                continue
            text = row["text"].strip()
            if not (min_chars <= len(text) <= max_chars):
                continue
            yield Document(
                source=NAME,
                source_id=row["id"],
                title=row["title"],
                text=text,
                genre="encyclopedic",
                text_origin="born_digital",
                year=2023,
                date=f"{SNAPSHOT[:4]}-{SNAPSHOT[4:6]}-{SNAPSHOT[6:]}",
                url=row["url"],
                group_id=f"{NAME}:{row['id']}",
                license=LICENSE,
                provenance={
                    "dataset": f"hf:wikimedia/wikipedia/{SNAPSHOT}.cs",
                    "file": f.name,
                    "sampling": f"stable hash < {rate}, {min_chars}<=chars<={max_chars}",
                },
                meta={"year_semantics": "snapshot date (text is contemporary, continuously edited)"},
            )
