"""Lossless format conversion of catalogue records (#28): gen.format_convert, route
`catalogue_metadata`.

The records are real bibliographic and archival metadata of the dataset's documents, the kind of
catalogue an archive or a digital library keeps, not synthetic values:

* **wikisource**: works of the Czech Wikisource (název, autor, rok, žánr, překladatel); a missing
  author (`neuveden`) or translator is a missing value;
* **semant**: Kramerius digital-library items (název, druh, místo vydání, vydavatel, rok), with
  the historical spelling of the catalogue (`W Praze`, `pjsmem a nákladem`);
* **psp**: stenographic records of Czech parliaments (označení, schůze, den, datum), from the
  record title and identifier.

An instance is 2-8 records of one catalogue, one per document (the sampled document first, then
other documents of the same source with distinct works or sittings). Its `data` input is the
records rendered in `from_format`; the target is the records themselves, which the presenter
renders in `to_format`. Values are verbatim unless the instruction asks for a type normalization:
`numbers` (years and sitting numbers become JSON numbers; only with JSON output, where it is
visible) or `dates` (the Czech date of a sitting becomes ISO 8601).

The documents are generation contexts of the `data` input (derived kind `generated`): their text
is not shown, their metadata is. The generator recomputes the records from the documents, and
validation re-renders the input from them, so the input and the target are two renderings of the
same records by construction.
"""

from __future__ import annotations

import json
import random
import re

from czech_bench.text import words
from czech_tasks.render import _md_table, records_prose

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from .common import DetSampler, words_ok

VERSION = "1"
MONTHS = ("ledna", "února", "března", "dubna", "května", "června", "července", "srpna", "září", "října",
          "listopadu", "prosince")
GENRE = {"fiction": "beletrie", "nonfiction": "naučná literatura", "encyclopedic": "encyklopedické heslo",
         "administrative": "úřední text", "news": "zpravodajství"}
KIND = {"periodicalitem": "číslo periodika", "periodicalvolume": "ročník periodika", "monograph": "monografie",
        "monographunit": "část monografie"}
# catalogue -> fields in order: (key, label, prose phrase, kind); the first is required and heads the
# prose sentence; kind int / date says which type normalization applies to the field
CATALOGUES = {
    "wikisource": [("název", "název", "„{}“", "str"), ("autor", "autor", "autor {}", "str"),
                   ("rok", "rok", "rok {}", "int"), ("žánr", "žánr", "žánr {}", "str"),
                   ("překladatel", "překladatel", "překlad {}", "str")],
    "semant": [("název", "název", "„{}“", "str"), ("druh", "druh", "druh {}", "str"),
               ("místo vydání", "místo vydání", "místo vydání {}", "str"), ("vydavatel", "vydavatel", "vydavatel {}", "str"),
               ("rok", "rok", "rok {}", "int")],
    "psp": [("označení", "označení", "Zasedání {}", "str"), ("schůze", "schůze", "schůze č. {}", "int"),
            ("den", "den", "den {}", "str"), ("datum", "datum", "datum {}", "date")],
    # synthetic library holdings and reader ratings of gen.record_operations' synthetic route
    # (czech_gen/det/record_synth.py); never a document source
    "knihovna": [("kód", "kód", "kód {}", "str"), ("název", "název", "„{}“", "str"), ("autor", "autor", "autor {}", "str"),
                 ("rok", "rok", "rok {}", "int"), ("pobočka", "pobočka", "pobočka {}", "str"),
                 ("výtisky", "výtisky", "výtisků {}", "int"), ("cena", "cena", "cena {}", "int"),
                 ("datum", "datum", "datum {}", "date"), ("hodnocení", "hodnocení", "hodnocení {}", "int"),
                 ("čtenář", "čtenář", "čtenář {}", "str")],
}
FROM_FORMATS = ("text", "bullets", "markdown_table", "json", "key_value_lines", "flat_cells", "aligned_columns")
# flattened tables (#28): the table as text extraction or OCR leaves it, recoverable without loss:
# flat_cells = the header cells and then the cells row by row, one per line; aligned_columns = rows
# of space-padded columns (two or more spaces between columns). A missing value is "–" in both.
TO_FORMATS = ("markdown_table", "json")   # records.lines is a held-out representation (tasks/variation.yaml);
#                                          prose: the student cannot know the fixed template
SAME = {("text", "prose"), ("markdown_table", "markdown_table"), ("json", "json")}
MAX_LEN = {"název": 90, "autor": 60, "překladatel": 60, "místo vydání": 60, "vydavatel": 70}
_PSP_TITLE = re.compile(r"^Stenoprotokol (\S+) – (\S+) (\d{1,2})\. (\S+) (\d{4})$")
_BAD = re.compile(r"[\n|\"\\\t]|\s–\s|^\s|\s$|\s{2}")
# a value that is only dashes reads as the table's missing-value marker "–": it is a missing value
_DASHES = re.compile(r"^[-–—‒―]+$")


def _clean(v) -> str | None:
    if v is None:
        return None
    v = re.sub(r"[\s:;,/]+$", "", str(v).strip())
    return None if not v or _DASHES.match(v) else v


def catalogue_row(doc: dict) -> dict | None:
    """The catalogue record of a document ({key: str | None}, plus `_iso` for a psp date), or None
    when the document has no usable record (no title, an unusual value)."""
    src = doc["source"]
    if src == "wikisource":
        m = doc.get("meta") or {}
        author = _clean(m.get("author"))
        row = {"název": _clean(doc.get("title")), "autor": None if author in (None, "neuveden") else author,
               "rok": str(doc["year"]) if doc.get("year") else None, "žánr": GENRE.get(doc.get("genre")),
               "překladatel": _clean(m.get("translator"))}
        if row["žánr"] is None:
            return None
    elif src == "semant":
        m = doc.get("meta") or {}
        title = _clean(doc.get("title"))
        if not title or len(title) < 5 or not re.search(r"[^\W\d_]{3}", title):
            return None                       # missing or a bare part number ("6", "7")
        row = {"název": title, "druh": KIND.get(m.get("record_type")), "místo vydání": _clean(m.get("place")),
               "vydavatel": _clean(m.get("publisher")), "rok": str(doc["year"]) if doc.get("year") else None}
        if row["druh"] is None:
            return None
    elif src == "psp":
        t = _PSP_TITLE.match(doc.get("title") or "")
        s = re.search(r"/(\d+)schuz/", doc.get("source_id") or "")
        if not t or not s or t.group(4) not in MONTHS:
            return None
        iso = f"{t.group(5)}-{MONTHS.index(t.group(4)) + 1:02d}-{int(t.group(3)):02d}"
        if iso != doc.get("date"):
            return None                       # the title and the catalogue date disagree
        row = {"označení": t.group(1), "schůze": str(int(s.group(1))), "den": t.group(2).lower(),
               "datum": f"{int(t.group(3))}. {t.group(4)} {t.group(5)}", "_iso": iso}
    else:
        return None
    if not row[CATALOGUES[src][0][0]]:
        return None
    for k, v in row.items():
        if v is not None and (_BAD.search(v) or len(v) > MAX_LEN.get(k, 40)):
            return None
    return row


def fields_spec(catalogue: str, keys: list[str], normalization: str) -> dict:
    spec = {}
    for key, label, phrase, kind in CATALOGUES[catalogue]:
        if key not in keys:
            continue
        if normalization == "numbers" and kind == "int":
            f = {"type": "int"}
        elif normalization == "dates" and kind == "date":
            f = {"type": "date"}
        else:
            f = {"type": "str", "verbatim": True}
        f["required"] = key == keys[0]
        if label != key:
            f["label"] = label
        f["phrase"] = phrase
        spec[key] = f
    return {k: spec[k] for k in keys}


def normalized(catalogue: str, keys: list[str], row: dict, normalization: str) -> dict:
    kinds = {k: kind for k, _, _, kind in CATALOGUES[catalogue]}
    out = {}
    for k in keys:
        v = row.get(k)
        if v is not None and normalization == "numbers" and kinds[k] == "int":
            v = int(v)
        elif v is not None and normalization == "dates" and kinds[k] == "date":
            v = row["_iso"]
        out[k] = v
    return out


def render_data(fmt: str, catalogue: str, keys: list[str], rows: list[dict]) -> str:
    """The input rendering of verbatim records (null values: "–" in tables, null in JSON, omitted
    elsewhere)."""
    labels = {k: label for k, label, _, _ in CATALOGUES[catalogue]}
    recs = [{k: r.get(k) for k in keys} for r in rows]
    if fmt == "markdown_table":
        return _md_table([labels[k] for k in keys], [["–" if r[k] is None else r[k] for k in keys] for r in recs])
    if fmt == "json":
        return json.dumps(recs, ensure_ascii=False)
    if fmt in ("flat_cells", "aligned_columns"):
        grid = [[labels[k] for k in keys]] + [["–" if r[k] is None else str(r[k]) for k in keys] for r in recs]
        if fmt == "flat_cells":
            return "\n".join(c for row in grid for c in row)
        width = [max(len(row[i]) for row in grid) for i in range(len(keys))]
        return "\n".join("  ".join(c.ljust(width[i]) for i, c in enumerate(row)).rstrip() for row in grid)
    if fmt == "text":
        return records_prose(fields_spec(catalogue, keys, "none"), keys, recs)
    if fmt == "key_value_lines":
        return "\n\n".join("\n".join(f"{labels[k]}: {r[k]}" for k in keys if r[k] is not None) for r in recs)
    if fmt == "bullets":
        head = keys[0]
        return "\n".join(f"- {r[head]}" + "".join(f"\n  - {labels[k]}: {r[k]}" for k in keys[1:] if r[k] is not None)
                         for r in recs)
    raise ValueError(f"unknown input format {fmt!r}")


def parse_flat(fmt: str, data: str, n_cols: int) -> list[list[str]]:
    """The rows (header first) of a flattened table with `n_cols` columns; checks that the
    flattening can be undone (validation and tests)."""
    if fmt == "flat_cells":
        cells = data.split("\n")
        if len(cells) % n_cols:
            raise ValueError("the cells do not fill whole rows")
        return [cells[i:i + n_cols] for i in range(0, len(cells), n_cols)]
    rows = [re.split(r" {2,}", line) for line in data.split("\n")]
    if any(len(r) != n_cols for r in rows):
        raise ValueError("a row does not split into the columns")
    return rows


def unambiguous(params: dict, keys: list[str], rows: list[dict]) -> bool:
    """Values that cannot be told apart from the separators of a rendering are not used with it:
    commas in the prose input (the phrases are comma-separated; the quoted first value may have
    them), Czech quotation marks in the quoted first value of the prose input, a value equal to the
    table's missing-value marker "–" (catalogue_row already maps dash-only values to missing),
    semicolons in `lines` output ("field: value; field: value")."""
    vals = [r.get(k) for r in rows for k in keys if r.get(k) is not None]
    if any(_DASHES.match(str(v)) for v in vals):
        return False
    if params["from_format"] == "text":
        if any("," in (r.get(k) or "") for r in rows for k in keys[1:]):
            return False
        if any(c in (r.get(keys[0]) or "") for r in rows for c in "„“”"):
            return False
    return not (params["to_format"] == "lines" and any(";" in v for v in vals))


class CatalogueSampler(DetSampler):
    """2-8 catalogue records of one source; the sampled document's record first."""
    name = "catalogue_records"
    version = VERSION
    SUPPORTED = {"from_format": FROM_FORMATS, "to_format": TO_FORMATS,
                 "type_normalization": ("none", "numbers", "dates")}

    def __init__(self):
        self._index: dict = {}

    def _rows(self, ctx, source: str) -> list[tuple[dict, dict]]:
        key = (id(ctx.pool), source)
        if key not in self._index:
            rows, groups = [], set()
            for d in sorted((d for d in ctx.pool.docs() if d["source"] == source), key=lambda d: d["id"]):
                r = catalogue_row(d)
                if r is not None and d["group_id"] not in groups:
                    groups.add(d["group_id"])        # one record per work or sitting
                    rows.append((d, r))
            self._index[key] = rows
        return self._index[key]

    def make(self, ctx, task, spec, doc, stratum):
        cat = doc["source"]
        row = catalogue_row(doc) if cat in CATALOGUES else None
        if row is None:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None or (params["from_format"], params["to_format"]) in SAME:
            return None
        norm = params["type_normalization"]
        if norm == "numbers" and params["to_format"] != "json":
            return None                          # not visible outside JSON
        u = lambda *k: ctx.u(task["id"], doc["id"], *k)      # noqa: E731
        fields = CATALOGUES[cat]
        optional = [f[0] for f in fields[1:]]
        n_opt = 1 + int(u("n_fields") * len(optional))
        chosen = sorted(optional, key=lambda k: u("field", k))[:n_opt]
        if norm == "dates" and "datum" not in chosen:
            chosen.append("datum")
        keys = [fields[0][0]] + [k for k in optional if k in chosen]
        kinds = {k: kind for k, _, _, kind in fields}
        if norm != "none" and not any(kinds[k] == {"numbers": "int", "dates": "date"}[norm] for k in keys):
            return None
        indexed = self._rows(ctx, cat)
        n = 2 + int(u("n") * 7)
        # a seeded sample of indices: the index holds one row per work or sitting, so at most one
        # row (the sampled document's own) is excluded from n drawn
        rng = random.Random(int(u("others") * 2 ** 52))
        picks = rng.sample(range(len(indexed)), min(n, len(indexed)))
        others = [indexed[i] for i in picks
                  if indexed[i][0]["id"] != doc["id"] and indexed[i][0]["group_id"] != doc["group_id"]][:n - 1]
        if len(others) < n - 1:
            return None
        docs = [doc] + [d for d, _ in others]
        rows = [row] + [r for _, r in others]
        keys = [k for i, k in enumerate(keys) if i == 0 or any(r.get(k) is not None for r in rows)]
        if len(keys) < 2 or (norm != "none" and not any(kinds[k] == {"numbers": "int", "dates": "date"}[norm]
                                                        for k in keys)):
            return None                          # a field only of missing values is not shown
        if not unambiguous(params, keys, rows):
            return None
        data = render_data(params["from_format"], cat, keys, rows)
        if not words_ok([data], spec):
            return None
        sources = [source_ref(d, (0, len(d["text"])), "context", f"catalogue.{i}") for i, d in enumerate(docs)]
        derived = [{"field": "data", "kind": "generated", "generator": "catalogue_records", "generator_version": VERSION,
                    "method": "deterministic", "from": [s["field"] for s in sources],
                    "params": {"catalogue": cat, "keys": keys}}]
        return make_instance(task_id=task["id"], parameters=params, input={"data": data}, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


class CatalogueRecords(LocalGenerator):
    """The records of the instance's documents, in source order, with the requested type
    normalization."""
    name = "catalogue_records"
    version = VERSION
    method = "deterministic"
    route = "catalogue_metadata"

    def _rows(self, instance) -> tuple[str, list[str], list[dict]]:
        d = next(x for x in instance["derived"] if x["field"] == "data")
        cat, keys = d["params"]["catalogue"], d["params"]["keys"]
        rows = []
        for s in instance["sources"]:
            r = catalogue_row(self.pool.get(s["doc_id"]))
            if r is None:
                raise Reject(f"document {s['doc_id']} has no catalogue record")
            rows.append(r)
        return cat, keys, rows

    def target(self, instance):
        cat, keys, rows = self._rows(instance)
        norm = instance["parameters"]["type_normalization"]
        return {"fields": fields_spec(cat, keys, norm), "records": [normalized(cat, keys, r, norm) for r in rows],
                "value_spans": None}

    def validate(self, rec, target):
        p = []
        params = rec["parameters"]
        if (params["from_format"], params["to_format"]) in SAME:
            p.append("the input and output formats are the same")
        cat, keys, rows = self._rows(rec)
        if render_data(params["from_format"], cat, keys, rows) != rec["input"]["data"]:
            p.append("the input is not the records rendered in from_format")
        if not unambiguous(params, keys, rows):
            p.append("a value contains a separator of the input or output rendering")
        if params["from_format"] in ("flat_cells", "aligned_columns"):
            labels = {k: label for k, label, _, _ in CATALOGUES[cat]}
            grid = [[labels[k] for k in keys]] + [["–" if r.get(k) is None else r[k] for k in keys] for r in rows]
            try:
                lossless = parse_flat(params["from_format"], rec["input"]["data"], len(keys)) == grid
            except ValueError:
                lossless = False
            if not lossless:
                p.append("the flattened table cannot be read back into its cells")
        if any(all(r.get(k) is None for r in rows) for k in keys):
            p.append("a field has no value in any record")
        if len(target["records"]) < 2:
            p.append("fewer than two records")
        if not words(rec["input"]["data"]):
            p.append("empty input")
        return p


SAMPLERS = [CatalogueSampler()]
GENERATORS = [CatalogueRecords]
TASKS = {"gen.format_convert": ("catalogue_records", "catalogue_records")}
