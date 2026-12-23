"""Metadata labels (#22, #34).

* cls.period_estimate: the label is the bucket of the document's year.
* cls.genre_register, dimension genre: the label is the document's genre, from sources where the
  genre is fixed per source or sub-source (see GENRE_SOURCES). The label set is one of the fixed
  MENUS (genres no two of which are easily confused, CONFUSABLE), sometimes with one genre left
  out, and "jiné"; it is drawn without looking at the gold genre, so the offered labels carry no
  information about the answer. The answer is the gold genre if offered, "jiné" if the gold genre
  is left out and not confusable with any offered one; otherwise the passage is not used.

cls.period_estimate details:

Only documents whose year dates the language of the text are used (the benchmark's rule,
czech_bench.cases._language_period_ok): first editions of periodicals, psp.cz sessions, dated
BUT-LCC news, Wikipedia; not reprints or editions of older texts. Years and full dates are masked
(transform mask_years) unless years_masked is false.
"""

from __future__ import annotations

from czech_bench.cases import PERIOD_LABELS, PERIOD_ORDER, _language_period_ok
from czech_bench.text import has_year, looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject, Sampler
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import blocks_window

COARSE = [("před rokem 1850", None, 1849), ("1850–1944", 1850, 1944), ("1945–1989", 1945, 1989),
          ("od roku 1990", 1990, None)]
DECADES = [(f"{y}–{y + 9}", y, y + 9) for y in range(1850, 1990, 10)]


def label_set(granularity: str) -> list[str]:
    if granularity == "period":
        return [PERIOD_LABELS[k] for k in PERIOD_ORDER]
    if granularity == "coarse":
        return [x[0] for x in COARSE]
    if granularity == "decade":
        return [x[0] for x in DECADES]
    raise ValueError(f"unknown granularity {granularity!r}")


def label_of(doc: dict, granularity: str) -> str | None:
    if granularity == "period":
        return PERIOD_LABELS.get(doc.get("period"))
    y = doc.get("year")
    if y is None:
        return None
    buckets = COARSE if granularity == "coarse" else DECADES
    for name, lo, hi in buckets:
        if (lo is None or y >= lo) and (hi is None or y <= hi):
            return name
    return None


class PeriodPassage(Sampler):
    name = "period_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        if not _language_period_ok(doc):
            return None
        params = ctx.parameters(task, spec, doc)
        if label_of(doc, params["granularity"]) is None:
            return None
        u = ctx.u(task["id"], "pos", doc["id"])
        span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=False) \
            if doc["text_origin"] != "ocr" else None
        span = span or units.passage(doc["text"], u, tuple(spec["length_words"]))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw, 0.7):
            return None
        derived = []
        text = raw
        if params["years_masked"]:
            text = apply_transform("mask_years", raw, {})
            if has_year(text):
                return None
            if text != raw:
                derived.append({"field": "text", "kind": "transform", "transform": "mask_years", "params": {}})
        derived.append({"field": "label_set", "kind": "given", "rule": f"period_labels/{params['granularity']}"})
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text, "label_set": ", ".join(label_set(params["granularity"]))},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata=stratum, derived=derived)


class MetadataPeriod(LocalGenerator):
    name = "metadata_period"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        doc = self.pool.get(instance["sources"][0]["doc_id"])
        g = instance["parameters"]["granularity"]
        label = label_of(doc, g)
        if label is None:
            raise Reject("the document has no year for this granularity")
        return {"labels": [label], "label_set": label_set(g)}

    def validate(self, rec, target):
        p = []
        g = rec["parameters"]["granularity"]
        if rec["input"]["label_set"] != ", ".join(label_set(g)):
            p.append("the label_set input is not the label set of the granularity")
        if target["labels"][0] not in target["label_set"]:
            p.append("the label is not in the label set")
        if rec["parameters"]["years_masked"] and has_year(rec["input"]["text"]):
            p.append("a year is left in the masked text")
        return p


# ============================================================================ cls.genre_register (genre)

# Czech label of each #2 genre: the catalogue's names (czech_default) and alternative wordings
# (paraphrased, one drawn per record)
GENRE_LABELS = {
    "news": ("zpravodajství", ("novinová zpráva", "zpravodajský text")),
    "periodical": ("časopisecký text", ("článek z časopisu", "časopisecký článek")),
    "fiction": ("beletrie", ("krásná literatura", "umělecká literatura")),
    "nonfiction": ("naučná literatura", ("populárně naučný text", "naučný text")),
    "scientific": ("odborný text", ("vědecký nebo odborný text", "odborná publikace")),
    "administrative": ("úřední a parlamentní text", ("úřední nebo parlamentní text", "text úřadu nebo parlamentu")),
    "spoken": ("mluvený projev nebo diskuse", ("přepis mluvené řeči nebo diskuse", "rozhovor nebo diskuse")),
    "encyclopedic": ("encyklopedické heslo", ("heslo z encyklopedie", "encyklopedický text")),
    "web": ("webový text", ("text z internetu", "internetový text")),
}
OTHER_GENRE = "jiné"
# (source, genre) pairs whose genre is fixed by the source or sub-source; UD by treebank
# (the document's collection). semANT genres are guessed from periodical titles or defaulted
# for books, BUT-LCC "other" is a remainder: neither is used.
GENRE_SOURCES = {("psp", "administrative"), ("wikipedia", "encyclopedic"),
                 ("wikisource", "fiction"), ("wikisource", "nonfiction"), ("wikisource", "encyclopedic"),
                 ("wikisource", "administrative"), ("wikisource", "news"),
                 ("butlcc", "news"), ("butlcc", "spoken"), ("butlcc", "web"),
                 ("ud", "news"), ("ud", "periodical"), ("ud", "fiction"), ("ud", "scientific"),
                 ("ud", "spoken"), ("ud", "administrative")}
UD_EXCLUDED = ("Faust",)            # user requests to MT: not a web genre a reader would name
# label pairs a passage can belong to both of (a parliamentary speech is spoken and official, an
# online discussion is a web text): such a label is never a distractor of the other
CONFUSABLE = {frozenset(x) for x in (("news", "periodical"), ("news", "web"), ("periodical", "web"),
                                      ("web", "spoken"), ("spoken", "administrative"),
                                      ("nonfiction", "encyclopedic"), ("nonfiction", "scientific"),
                                      ("encyclopedic", "scientific"), ("periodical", "scientific"),
                                      ("nonfiction", "periodical"))}




def _menus() -> list[tuple[str, ...]]:
    """The maximal sets of genres no two of which are confusable, in a fixed order."""
    from itertools import combinations
    gs = list(GENRE_LABELS)
    ok = [set(c) for k in range(1, len(gs) + 1) for c in combinations(gs, k)
          if not any(frozenset(p) in CONFUSABLE for p in combinations(c, 2))]
    return sorted(tuple(g for g in gs if g in s) for s in ok if not any(s < t for t in ok))


MENUS = _menus()
MENU_DROP_SHARE = 1 / 3            # share of label sets with one genre of the menu left out


def genre_menu(rng) -> list[str]:
    """A label set drawn independently of the gold genre: a menu, sometimes with one genre left
    out (which makes "jiné" the answer if the left-out genre is the gold one)."""
    menu = list(rng.choice(MENUS))
    if rng.random() < MENU_DROP_SHARE:
        menu.pop(rng.randrange(len(menu)))
    return menu


def genre_answer(gold: str, offered: list[str]) -> str | None:
    """The gold genre if offered, OTHER_GENRE if it is not offered and not confusable with any
    offered genre, else None (the passage cannot be labelled with this set)."""
    if gold in offered:
        return gold
    if any(frozenset((g, gold)) in CONFUSABLE for g in offered):
        return None
    return OTHER_GENRE


def genre_of(doc: dict) -> str | None:
    """The document's genre if it is a reliable label (GENRE_SOURCES), else None."""
    g = doc.get("genre")
    if (doc.get("source"), g) not in GENRE_SOURCES:
        return None
    if doc.get("source") == "ud" and any(x in (doc.get("collection") or "") for x in UD_EXCLUDED):
        return None
    return g


_APPARATUS = {"reference", "externí odkazy", "literatura", "poznámky", "související články", "odkazy", "zdroje",
              "obsah", "galerie"}


def label_span(ctx, task: dict, spec: dict, doc: dict) -> tuple[int, int] | None:
    """A passage of whole paragraphs (a word window for OCR) to be classified: clean text, the
    first line a real sentence (not a heading such as "Reference" or a separator line) and no
    line that is only punctuation or a Wikipedia apparatus heading."""
    u = ctx.u(task["id"], "pos", doc["id"])
    span = blocks_window(doc["text"], u, tuple(spec["length_words"]), single_line=False) \
        if doc["text_origin"] != "ocr" else None
    span = span or units.passage(doc["text"], u, tuple(spec["length_words"]))
    if span is None:
        return None
    text = doc["text"][span[0]:span[1]]
    if not looks_clean(text, 0.7) or not ctx.text_ok(text, spec):
        return None
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    if not lines or len(lines[0].split()) < 3:
        return None
    if any(x.lower().rstrip(":") in _APPARATUS or not any(c.isalpha() for c in x) for x in lines):
        return None
    return span


def genre_name(genre: str, names: str, k: int) -> str:
    default, alts = GENRE_LABELS[genre]
    return default if names == "czech_default" else alts[k % len(alts)]


class GenrePassage(Sampler):
    """A passage of a document with a reliable genre (genre_of) and a label set drawn without
    looking at the gold genre (genre_menu), shuffled, and "jiné" last; label names in the
    catalogue's wording or paraphrased (one alternative wording per record, the same for every
    label). Passages whose genre the set cannot label (genre_answer) are not used."""
    name = "genre_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        gold = genre_of(doc)
        if gold is None:
            return None
        params = ctx.parameters(task, spec, doc)
        if params.get("dimension") != "genre":
            return None
        span = label_span(ctx, task, spec, doc)
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        rng = ctx.rng(task["id"], "labels", doc["id"])
        chosen = genre_menu(rng)
        if genre_answer(gold, chosen) is None:
            return None
        rng.shuffle(chosen)
        k = rng.randrange(6)
        names = [genre_name(g, params.get("label_names", "czech_default"), k) for g in chosen] + [OTHER_GENRE]
        params = dict(params, label_source="metadata")
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text, "label_set": ", ".join(names)},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "genre": gold},
                             derived=[{"field": "label_set", "kind": "given", "rule": "genre_labels"}])


class MetadataGenre(LocalGenerator):
    name = "metadata_genre"
    version = "1"
    method = "deterministic"
    SUPPORTED = {"dimension": ("genre",), "label_source": ("metadata",),
                 "label_names": ("czech_default", "paraphrased")}

    def target(self, instance):
        doc = self.pool.get(instance["sources"][0]["doc_id"])
        gold = genre_of(doc)
        if gold is None:
            raise Reject("the document's genre is not a reliable label")
        names = [x.strip() for x in instance["input"]["label_set"].split(",")]
        by_name = {n: g for g, (d, alts) in GENRE_LABELS.items() for n in (d, *alts)}
        offered = [by_name.get(n) for n in names[:-1]]
        if None in offered or len(set(offered)) != len(offered):
            raise Reject("the label set is not a set of distinct genres")
        answer = genre_answer(gold, offered)
        if answer is None:
            raise Reject("the document's genre is left out but confusable with an offered one")
        hit = [OTHER_GENRE] if answer == OTHER_GENRE else [names[offered.index(gold)]]
        return {"labels": hit, "label_set": names, "multi_label": False, "per_item": None}

    def validate(self, rec, target):
        p = []
        names = [x.strip() for x in rec["input"]["label_set"].split(",")]
        if target["label_set"] != names or names[-1] != OTHER_GENRE:
            p.append("the label set is not the given one ending with jiné")
        if len(target["labels"]) != 1 or target["labels"][0] not in names:
            p.append("not exactly one label from the set")
        doc = self.pool.get(rec["sources"][0]["doc_id"])
        by_name = {n: g for g, (d, alts) in GENRE_LABELS.items() for n in (d, *alts)}
        shown = [by_name.get(n) for n in names[:-1]]
        if None in shown:
            p.append("a label outside the genre inventory")
        if any(frozenset((a, b)) in CONFUSABLE for i, a in enumerate(shown) for b in shown[i + 1:]):
            p.append("two confusable genres are offered")
        if not any(set(shown) <= set(m) for m in MENUS):
            p.append("the label set is not drawn from a menu")
        gold = genre_of(doc)
        if target["labels"] and target["labels"][0] in names[:-1] and by_name.get(target["labels"][0]) != gold:
            p.append("the label is not the document's genre")
        if target["labels"] == [OTHER_GENRE] and genre_answer(gold, shown) != OTHER_GENRE:
            p.append("jiné although the genre is offered or confusable with an offered one")
        return p


SAMPLERS = [PeriodPassage(), GenrePassage()]
GENERATORS = [MetadataPeriod, MetadataGenre]
TASKS = {"cls.period_estimate": ("period_passage", "metadata_period"),
         "cls.genre_register": ("genre_passage", "metadata_genre")}
