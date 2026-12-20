"""Source adapters. Each module exposes ``NAME`` and ``iter_documents(cfg) -> Iterator[Document]``.

``cfg`` is the source's section of configs/sources.yaml. Adapters must be
deterministic given the config (seeded sampling, sorted inputs) so that the
dataset can be rebuilt bit-for-bit from the same raw inputs.
"""

from importlib import import_module

ADAPTERS = {
    "wikipedia": "czech_corpus.sources.wikipedia",
    "wikisource": "czech_corpus.sources.wikisource",
    "ud": "czech_corpus.sources.ud",
    "psp": "czech_corpus.sources.psp",
    "butlcc": "czech_corpus.sources.butlcc",
    "semant": "czech_corpus.sources.semant",
    "wmt": "czech_corpus.sources.wmt",
}


def get_adapter(name: str):
    return import_module(ADAPTERS[name])
