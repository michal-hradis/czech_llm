"""Student-facing training examples from canonical records (#24): the rendering API.

    p = Presenter()                                   # catalogue + tasks/presentation
    ex = p.example(record, seed=0, epoch=3)           # one example, or None
    ex["messages"]   [{"role": "user", ...}, {"role": "assistant", "content": output}]
    ex["meta"]       record_id, task_id, epoch, core (id, style, origin), rendering, format clause
                     id, stated clauses, layout (position, wrapper, labels, id scheme, decoration),
                     demonstration record, presentation and pool versions

Every choice is a pure function of (seed, record_id, epoch, part): the same call always gives the
same example, another epoch another presentation of the same canonical target, without
materializing combinations or calling a teacher. A record's semantics never change here: the
parameters select compatible cores and the wording that states them; the rendering must express
the target losslessly (catalogue renderer) and the rendered answer must pass the #3 format
validator in the displayed input's context. See docs/instructions.md.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from czech_bench.cases import period_group
from czech_corpus.utils import REPO_ROOT, stable_hash, stable_unit
from czech_tasks import catalogue as catmod
from czech_tasks.checks import ANNOTATED_SOURCE_TASKS, check_output
from czech_tasks.render import NotDetermined, _field_name, _json_key, render

from ..heldout import training_problem
from ..titles import titled
from .ids import IdView, remap_target
from .register import match, register

PRESENTATION_DIR = REPO_ROOT / "tasks" / "presentation"
ITEM_KINDS = ("items", "candidates", "requirements", "passages", "options", "version_a", "version_b", "claims",
              "sentences", "source_sentences", "translated_sentences", "texts", "documents", "statements",
              "entity_records", "sources", "senses", "criteria")
LANG_TO = {"cs": "do češtiny", "en": "do angličtiny", "de": "do němčiny", "sk": "do slovenštiny", "pl": "do polštiny"}
LANG_NAME = {"cs": "čeština", "en": "angličtina", "de": "němčina", "sk": "slovenština", "pl": "polština"}
LANG_FROM = {"cs": "z češtiny", "en": "z angličtiny", "de": "z němčiny", "sk": "ze slovenštiny", "pl": "z polštiny"}
LENGTH_GEN = {"one_sentence": "jedné věty", "2-3_sentences": "dvou až tří vět", "max_50_words": "nejvýše 50 slov",
              "max_100_words": "nejvýše 100 slov", "max_200_words": "nejvýše 200 slov"}
NUMERALS = {1: "jeden", 2: "dva", 3: "tři", 4: "čtyři", 5: "pět", 6: "šest", 7: "sedm", 8: "osm"}
# placeholders whose value comes from the record's input: an instruction using one of them names
# something specific to this input (a word, the label subset, the first item), so it cannot be
# shared with a demonstration on another input
INPUT_DEPENDENT = {"words", "word", "features", "label_set", "types", "first_id", "max_words", "focus"}
UNIT = {"sentence": ("věta", "větu"), "paragraph": ("odstavec", "odstavec"), "line": ("řádek", "řádek"),
        "clause": ("klauze", "klauzi")}


# raised when the composition code changes what an example says for the same specification (2:
# one form of address per instruction, #65; 3: an instruction pointing forward ("následující text")
# is never put after the input, one pointing back ("výše") never before it, #138 review); part of
# the presentation version
COMPOSITION_REVISION = 3
# fill values that are instruction wording written here (second person): they follow the register
CLAUSE_FILLS = ("label_clause", "line_template")


def top_k_phrase(k: int) -> str:
    """"nejrelevantnější pasáž", "tři nejrelevantnější pasáže", "pět nejrelevantnějších pasáží"."""
    if k == 1:
        return "jedinou nejrelevantnější pasáž"
    word = NUMERALS.get(k, str(k))
    return f"{word} nejrelevantnější pasáže" if 2 <= k <= 4 else f"{word} nejrelevantnějších pasáží"


def query_phrase(n: int) -> str:
    """"tři dotazy", "pět dotazů" (Czech numeral agreement)."""
    word = NUMERALS.get(n, str(n))
    return f"{word} {'dotaz' if n == 1 else 'dotazy' if 2 <= n <= 4 else 'dotazů'}"


# ----------------------------------------------------------------------------- the specification

@dataclass
class Spec:
    tasks: dict
    layouts: dict
    formats: dict
    seeds: dict
    pools: dict = field(default_factory=dict)       # task id -> {version, cores}
    version: str = ""


def load_spec(root: Path = PRESENTATION_DIR, with_pools: bool = True) -> Spec:
    def y(name):
        with open(root / name, encoding="utf-8") as f:
            return yaml.safe_load(f)
    tasks, layouts, formats, seeds = y("tasks.yaml"), y("layouts.yaml"), y("formats.yaml"), y("seeds.yaml")
    pools = {}
    for p in sorted((root / "pools").glob("*.yaml")) if with_pools else []:
        with open(p, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        pools[d["task_id"]] = d
    version = stable_hash(json.dumps([tasks, layouts, formats, seeds, {k: v.get("version") for k, v in pools.items()},
                                      COMPOSITION_REVISION], sort_keys=True, ensure_ascii=False)) % 16**8
    return Spec(tasks["tasks"], layouts, formats["renderings"], seeds["seeds"], pools, f"{version:08x}")


def matches(cond: dict | None, values: dict) -> bool:
    """A `when` condition: every listed parameter's value is among the given ones ({contains: v}:
    a list-valued parameter contains v). A parameter the record lacks does not match."""
    for k, allowed in (cond or {}).items():
        if k not in values:
            return False
        v = values[k]
        if isinstance(allowed, dict):
            if allowed.get("contains") not in (v if isinstance(v, list) else [v]):
                return False
        elif not any(v == a or (not isinstance(v, (list, dict)) and str(v).lower() == str(a).lower())
                     for a in allowed):
            return False
    return True


def seed_cores(cat: catmod.Catalogue, spec: Spec, task_id: str) -> list[dict]:
    """The catalogue's instruction seeds of a task as cores (seeds.yaml annotations)."""
    ann = spec.seeds.get(task_id) or {}
    out = []
    for i, s in enumerate(cat.task(task_id)["instructions"]):
        a = ann.get(i) or {}
        if a.get("exclude"):
            continue
        out.append({"id": f"seed{i}", "text": s["text"], "style": s.get("style", "descriptive"),
                    "origin": "catalogue", "heldout": bool(s.get("heldout")),
                    **{k: a[k] for k in ("when", "states", "renderings", "format") if k in a}})
    return out


# ----------------------------------------------------------------------------- the presenter

class Presenter:
    def __init__(self, cat: catmod.Catalogue | None = None, spec: Spec | None = None, config: dict | None = None):
        self.cat = cat or catmod.load()
        self.spec = spec or load_spec()
        c = config or {}
        self.default_share = float(c.get("default_share", 0.4))
        self.demo_share = float(c.get("demo_share", self.cat.variation["instruction_styles"]["with_demonstration"]["share"]))
        styles = {k: v["share"] for k, v in self.cat.variation["instruction_styles"].items() if k != "with_demonstration"}
        self.styles = c.get("styles", styles)
        held = self.cat.variation.get("heldout", {}).get("representations", [])
        self.heldout_renderings = set(held)
        self._cores = {}

    def supported(self, rec: dict) -> bool:
        """The record's task and parameter values can be presented (tasks.yaml `supported`)."""
        tspec = self.spec.tasks.get(rec["task_id"])
        if tspec is None or training_problem(rec, self.cat):
            return False                   # held-out: never a training example (czech_gen.heldout)
        p = rec["parameters"]
        return all(p.get(k) in vs for k, vs in (tspec.get("supported") or {}).items() if k in p)

    # -------------------------------------------------------------- pools
    def cores(self, task_id: str) -> list[dict]:
        """Training cores of a task: the pool (generated + seeds) or, without a pool, the seeds."""
        if task_id not in self._cores:
            pool = self.spec.pools.get(task_id)
            cores = pool["cores"] if pool else seed_cores(self.cat, self.spec, task_id)
            self._cores[task_id] = [c for c in cores if not c.get("heldout")]
        return self._cores[task_id]

    def pool_version(self, task_id: str) -> str:
        pool = self.spec.pools.get(task_id)
        return str(pool["version"]) if pool else "seeds"

    # -------------------------------------------------------------- record facts
    def values(self, rec: dict) -> dict:
        """Parameters plus derived values (_items, _selected, _single, _gaps, _period, _generator)."""
        v = dict(rec["parameters"])
        # the generation route (a task made by several generators may word a clause per route)
        v["_generator"] = (rec.get("generation") or {}).get("generator")
        items = self._items_field(rec)
        if items:
            v["_items"] = len(rec["input"][items])
            v["_single"] = v["_items"] == 1
        sel = (rec.get("target") or {}).get("selected")
        if isinstance(sel, list):
            v["_selected"] = len(sel)
        if isinstance(v.get("n_gaps"), int):
            v["_gaps"] = "one" if v["n_gaps"] == 1 else "several"
        tgt = rec.get("target") or {}
        if rec["task_id"] == "ext.ner" and isinstance(tgt.get("spans"), list):
            # the requested types, and whether a person in the text has an academic title (#136:
            # the titles clause is stated only where it decides the answer)
            v["_types"] = list(tgt.get("label_set") or [])
            v["_titled"] = "osoba" in v["_types"] and (v.get("titles") == "included" or
                                                       titled(rec["input"].get("text") or "", tgt["spans"]))
            # roles / parties (#136, ner_scope_teacher records and their contrast projections): the
            # excluded / all clauses are stated only where a role or a party is in the text
            comp = tgt.get("components") or {}
            v["_roled"] = v.get("roles") == "included" or bool(comp.get("roles"))
            v["_parties"] = v.get("organizations") == "no_parties" or bool(comp.get("parties"))
        per = rec["parameters"].get("period")
        if per in ("contemporary", "historical"):
            v["_period"] = per
        else:
            v["_period"] = "contemporary" if period_group((rec["sources"][0] or {}).get("period")) in \
                ("contemporary", "1945-1989") else "historical"
        return v

    def _tspec(self, rec: dict) -> dict:
        return self.spec.tasks[rec["task_id"]]

    def _items_field(self, rec: dict) -> str | None:
        """The labelled items the target refers to: the task's `items_field`, else its first input
        of an item kind (a task with two, e.g. sources and the sentences that cite them, names it)."""
        spec = self.spec.tasks.get(rec["task_id"], {})
        if spec.get("items_field"):
            return spec["items_field"]
        for f in spec.get("input", []):
            if f["kind"] in ITEM_KINDS:
                return f["field"]
        return None

    # -------------------------------------------------------------- renderings
    def offered(self, rec: dict) -> list[str]:
        """Renderings the task offers for training given the record's parameters (before the
        lossless-rendering check)."""
        task = self.cat.task(rec["task_id"])
        ttype = task["canonical_target"]["type"]
        rs = self._tspec(rec).get("renderings") or {}
        allow = [r for r in rs.get("allow") or task["representations"]["supported"] if r not in (rs.get("exclude") or {})]
        vals = self.values(rec)
        out = []
        for r in allow:
            if f"{ttype}.{r}" in self.heldout_renderings or f"{ttype}.{r}" not in self.spec.formats:
                continue
            if not matches((rs.get("require") or {}).get(r), vals) and r in (rs.get("require") or {}):
                continue
            out.append(r)
        return out

    def format_spec(self, rec: dict, rendering: str) -> dict:
        """The format clauses of a rendering for the record: formats.yaml `variants` replace the
        clauses (and empty clauses) when their condition matches (#136: a ranking with a cutoff
        does not list every passage)."""
        ttype = self.cat.task(rec["task_id"])["canonical_target"]["type"]
        fmt = self.spec.formats[f"{ttype}.{rendering}"]
        vals = self.values(rec)
        for v in fmt.get("variants") or []:
            if matches(v.get("when"), vals):
                return {**fmt, **{k: v[k] for k in ("clauses", "empty", "optional") if k in v}}
        return fmt

    def render_options(self, rec: dict, rendering: str) -> dict:
        task = self.cat.task(rec["task_id"])
        opts = dict(((task["representations"].get("options") or {}).get(rendering)) or {})
        vals = self.values(rec)
        for o in (self._tspec(rec).get("renderings") or {}).get("options") or []:
            if matches(o.get("when"), vals):
                opts.update(o["set"])
        return opts

    # -------------------------------------------------------------- the example
    def example(self, rec: dict, *, seed: int = 0, epoch: int = 0, rendering: str | None = None,
                demos: list[dict] | None = None, private: bool = False) -> dict | None:
        """One training example of an accepted record (None if no compatible rendering or core).
        `private`: keep the working fields (`_shown`: displayed input and target, `_instruction`),
        for callers that derive further examples from this one (#36 response evaluation)."""
        if rec.get("target") is None or not self.supported(rec):
            return None
        u = lambda *part: stable_unit(seed, rec["record_id"], epoch, *part)          # noqa: E731
        rng = lambda *part: random.Random(stable_hash(seed, rec["record_id"], epoch, *part))   # noqa: E731
        layout = self._layout(u, len(self._tspec(rec)["input"]), self._tspec(rec).get("id_schemes"))
        shown = self._shown(rec, layout, rng)
        offered = self.offered(rec)
        if rendering is not None:
            offered = [r for r in offered if r == rendering]
        default = catmod.default_representation(self.cat.task(rec["task_id"]), rec["parameters"])
        order = sorted(offered, key=lambda r: u("rendering", r))
        if default in order and u("default") < self.default_share:
            order.remove(default)
            order.insert(0, default)
        for r in order:
            out = self._output(rec, r, shown)
            if out is None:
                continue
            ex = self._compose(rec, r, out, shown, layout, u, rng)
            if ex is None:
                continue
            if demos and not ex["_input_dependent"] and u("demo") < self.demo_share:
                self._add_demo(ex, rec, r, demos, layout, seed, epoch)
            ex["meta"].update(record_id=rec["record_id"], task_id=rec["task_id"], epoch=epoch, seed=seed,
                              presentation_version=self.spec.version, pool_version=self.pool_version(rec["task_id"]))
            return ex if private else strip_private(ex)
        return None

    # -------------------------------------------------------------- layout and identifiers
    def _draw(self, shares: dict, x: float, ok=lambda k: True) -> str:
        items = [(k, (v if isinstance(v, (int, float)) else v.get("share", 0))) for k, v in shares.items() if ok(k)]
        total = sum(w for _, w in items)
        acc = 0.0
        for k, w in items:
            acc += w / total
            if x < acc:
                return k
        return items[-1][0]

    def _layout(self, u, n_fields: int = 1, schemes: list | None = None) -> dict:
        L = self.spec.layouts
        scheme = self._draw(L["id_schemes"], u("ids"), lambda k: not schemes or k in schemes)
        deco = self._draw(L["id_decorations"], u("deco"),
                          lambda k: scheme not in (L["id_decorations"][k].get("not_with") or []))
        return {"position": self._draw(L["position"], u("position")),
                "wrapper": self._draw(L["text_wrappers"], u("wrapper"),
                                      lambda k: n_fields == 1 or not L["text_wrappers"][k].get("single_field_only")),
                "label_draw": u("labels"), "scheme": scheme, "decoration": deco}

    def _shown(self, rec: dict, layout: dict, rng) -> dict:
        """The displayed input: items in presentation order with displayed ids, and the target
        in displayed ids."""
        task = self.cat.task(rec["task_id"])
        ttype = task["canonical_target"]["type"]
        field_ = self._items_field(rec)
        inp, tgt = dict(rec["input"]), rec["target"]
        view = None
        if field_ and not self._tspec(rec).get("fixed_ids"):
            canon = list(rec["input"][field_])
            if self._tspec(rec).get("shuffle"):
                rng("order").shuffle(canon)
            view = IdView(canon, layout["scheme"], rng("codes"))
            inp[field_] = view.items(rec["input"][field_])
            tgt = remap_target(ttype, tgt, view)
        return {"input": inp, "target": tgt, "view": view, "items_field": field_}

    # -------------------------------------------------------------- output
    def _context(self, rec: dict, shown: dict) -> dict:
        task = self.cat.task(rec["task_id"])
        inp, tgt = shown["input"], shown["target"]
        sources = {k: v for k, v in inp.items() if isinstance(v, str)}
        items = inp.get(shown["items_field"]) if shown["items_field"] else None
        if items:
            sources.update(items)
        ls = tgt.get("label_set") or task["canonical_target"].get("label_set")
        sel = tgt.get("selected")
        n_sel = len(sel) if isinstance(sel, list) and task["canonical_target"]["type"] == "token_annotation" else None
        if task["canonical_target"]["type"] == "ranking":
            n_sel = len(tgt["ranked"])
        two = {k: inp[k] for k in ("left", "right") if isinstance(inp.get(k), dict)}
        return dict(source=inp.get("text"), sources=sources or None, items=items, **two,
                    label_set=ls if isinstance(ls, list) else None, allow_nested=bool(tgt.get("allow_nested")),
                    n_selected=n_sel, annotated_source=rec["task_id"] in ANNOTATED_SOURCE_TASKS)

    def _output(self, rec: dict, rendering: str, shown: dict) -> str | None:
        task = self.cat.task(rec["task_id"])
        ttype = task["canonical_target"]["type"]
        opts = self.render_options(rec, rendering)
        if shown["items_field"]:
            opts.setdefault("items", shown["input"][shown["items_field"]])
        try:
            out = render(ttype, rendering, shown["target"], shown["input"].get("text"), **opts)
        except NotDetermined:
            return None
        if check_output(ttype, rendering, out, **self._context(rec, shown)):
            return None
        return out

    # -------------------------------------------------------------- instruction
    def fill_values(self, rec: dict, shown: dict, rendering: str) -> dict:
        """Placeholder values of cores, stated clauses and format clauses."""
        task = self.cat.task(rec["task_id"])
        ttype = task["canonical_target"]["type"]
        inp, tgt, p = rec["input"], rec["target"], rec["parameters"]
        f = {}
        ls = inp.get("label_set") if isinstance(inp.get("label_set"), str) else None
        if ls is None and isinstance(tgt.get("label_set"), list):
            ls = ", ".join(tgt["label_set"])
        if ls:
            f["label_set"] = ls
            f["types"] = ls
        if isinstance(inp.get("focus"), str):       # sum.focused: the focus is part of the instruction
            f["focus"] = inp["focus"]
        if inp.get("word"):
            f["word"] = inp["word"]
        if inp.get("words"):
            f["words"] = ", ".join(f"„{w}“" for w in inp["words"])
        if inp.get("features"):
            f["features"] = inp["features"]
        if "n_queries" in p:
            f["n_queries_phrase"] = query_phrase(int(p["n_queries"]))
        src, _, dst = str(p.get("direction", "")).partition("-")
        if src in LANG_FROM and dst in LANG_TO:          # a translation direction (not morph.agreement_transform's)
            f["to_lang"], f["from_lang"] = LANG_TO[dst], LANG_FROM[src]
            f["to_lang_name"] = LANG_NAME[dst]
        if p.get("length") in LENGTH_GEN:
            f["length"] = LENGTH_GEN[p["length"]]
        if ttype == "ordering" and shown["target"].get("order"):
            f["first_id"] = shown["target"]["order"][0]
        if p.get("unit") in UNIT:
            f["unit_name"], f["unit_acc"] = UNIT[p["unit"]]
        if p.get("cutoff") == "top_k" and isinstance(p.get("k"), int):
            f["top_k_phrase"] = top_k_phrase(p["k"])
        opts = self.render_options(rec, rendering)
        view = shown["view"]
        fixed = (shown["input"].get(shown["items_field"]) if view is None and shown["items_field"] else None)
        if view is not None or isinstance(fixed, dict):
            ids = list(view.to_canonical) if view is not None else list(fixed)      # fixed_ids: as shown
            ex = random.Random(stable_hash(rec["record_id"], "example")).sample(ids, min(3, len(ids)))
            f["example"] = ", ".join(ex)          # independent of the answer
            f["example_id"] = ids[0]
            if ttype == "labels":
                f["json_shape"] = "{" + ", ".join(f'"{i}": ["…"]' for i in ids[:2]) + (", …}" if len(ids) > 2 else "}")
        if ttype == "labels" and "json_shape" not in f:     # a list for a multi-label design (#65), as rendered
            f["json_shape"] = '{"kategorie": ["…"]}' if tgt.get("multi_label") else '{"kategorie": "…"}'
            if rendering == "json_with_reason":
                f["json_shape"] = '{"zdůvodnění": "…", ' + f["json_shape"][1:]
            if rendering == "json_app":
                f["json_shape"] = '{"reason": "…", "classes": ["…"]}' if tgt.get("multi_label") else \
                    '{"reason": "…", "class": "…"}'
        if ttype == "token_annotation":
            fields = self._token_fields(rec, opts)
            names = [_field_name(x) for x in fields]
            f["columns"] = ", ".join(["slovo"] + names)
            f["columns_rest"] = ", ".join(names)
            f["json_keys"] = " a ".join(", ".join(f'"{k}"' for k in ["slovo"] + [_json_key(x) for x in fields])
                                        .rsplit(", ", 1))
            if fields == ["lemma"]:
                f["field_name"], f["example"] = "základní tvar", "psy/pes"
            elif fields == ["upos"] and opts.get("values") == "ud":
                f["field_name"], f["example"] = "značku UD", "psy/NOUN"
            elif fields == ["upos"]:
                f["field_name"], f["example"] = "slovní druh", "psy/podstatné jméno"
        if ttype == "spans":
            labelled = isinstance(tgt.get("label_set"), list) and len(tgt["label_set"]) > 1
            first = tgt["label_set"][0] if labelled else ""
            f["label_clause"] = (f" a před něj napiš kategorii a dvojtečku (např. „{first}: …“)" if labelled else "")
            if labelled:
                f["tag_examples"] = ", ".join(f"<{x}>…</{x}>" for x in tgt["label_set"])
        if ttype == "segmentation":
            f["json_keys"] = '"nadpis" a "text"' if tgt.get("titles") else '"text"'
        for k in self._tspec(rec).get("input_placeholders") or []:      # given texts named in cores
            if isinstance(inp.get(k), str):
                f[k] = inp[k]
            elif isinstance(inp.get(k), list) and len(inp[k]) == 1 and isinstance(inp[k][0], str):
                f[k] = inp[k][0]                # one given expression names itself; several only as a field
        for k in self._tspec(rec).get("param_placeholders") or []:      # scalar parameters named in cores
            if k in p:
                f[k] = p[k]
        if ttype == "records" and isinstance(tgt.get("fields"), dict):     # the record's own fields
            names = list(tgt["fields"])
            f["json_keys"] = " a ".join(", ".join(f'"{k}"' for k in names).rsplit(", ", 1))
            f["columns"] = ", ".join((v.get("label") if isinstance(v, dict) else None) or k   # table headings
                                     for k, v in tgt["fields"].items())
            f["line_template"] = "„" + "; ".join(f"{k}: …" for k in names) + "“ (údaj bez hodnoty vynech)"
        for k, v in p.items():             # integer parameters (max_items, n_items) as such
            if isinstance(v, int) and not isinstance(v, bool):
                f.setdefault(k, v)
        f.update(self._tspec(rec).get("fill") or {})
        for o in self._tspec(rec).get("fill_when") or []:      # fills that depend on a design parameter
            if matches(o.get("when"), self.values(rec)):
                f.update(o["set"])
        f["grade_names"] = opts.get("grade_names", "2 = relevantní, 1 = částečně relevantní, 0 = nerelevantní")
        return f

    def _token_fields(self, rec: dict, opts: dict) -> list[str]:
        if opts.get("fields"):
            return list(opts["fields"])
        if opts.get("field"):
            return [opts["field"]]
        sel = rec["target"].get("selected") or []
        feats = []
        for k in sel:
            for x in rec["target"]["tokens"][k].get("feats") or {}:
                if x not in feats:
                    feats.append(x)
        return feats or ["lemma"]

    @staticmethod
    def fill(text: str, values: dict) -> str | None:
        """The text with its {placeholders} filled; None if a placeholder has no value."""
        import re
        missing = [k for k in re.findall(r"\{(\w+)\}", text) if k not in values]
        if missing:
            return None
        return re.sub(r"\{(\w+)\}", lambda m: str(values[m.group(1)]), text)

    @classmethod
    def fill_addressed(cls, text: str, values: dict, reg: str) -> str | None:
        """`fill` in the instruction's form of address `reg` (formal | informal | neutral, an
        example's meta["register"]): a second-person template, and the wording fill_values writes
        (CLAUSE_FILLS), are converted to it (#65). How clause texts of an example are recomputed."""
        if register(text) != "neutral":
            text = match(text, reg)
        own = {k: match(values[k], reg) for k in CLAUSE_FILLS if k in values}
        return cls.fill(text, {**values, **own})

    def eligible_cores(self, rec: dict, rendering: str, values: dict | None = None) -> list[dict]:
        tspec = self._tspec(rec)
        vals = self.values(rec)
        fills = values or {}
        required = tspec.get("core_placeholders") or []
        defaults = tspec.get("core_defaults") or {}
        if defaults:
            # a record made before a core_defaults parameter existed has its catalogue default (#136)
            cat_defaults = {p["name"]: p["default"] for p in self.cat.task(rec["task_id"]).get("parameters") or []
                            if "default" in p}
            vals = {**{k: cat_defaults[k] for k in defaults if k not in vals and k in cat_defaults}, **vals}
        out = []
        for c in self.cores(rec["task_id"]):
            if not matches(c.get("when"), vals):
                continue
            # a core without a condition on a core_defaults parameter presupposes its default value
            if any(k not in (c.get("when") or {}) and not matches({k: d}, vals) for k, d in defaults.items()):
                continue
            if c.get("renderings") and rendering not in c["renderings"]:
                continue
            states = set(c.get("states") or [])
            # a required placeholder, or one of a list of alternatives ([pattern, command])
            if any(not any("{" + x + "}" in c["text"] for x in ([ph] if isinstance(ph, str) else ph))
                   for ph in required) and "direction" not in states:
                continue
            if values is not None and self.fill(c["text"], fills) is None:
                continue
            out.append(c)
        return out

    def _compose(self, rec, rendering, output, shown, layout, u, rng) -> dict | None:
        task = self.cat.task(rec["task_id"])
        ttype = task["canonical_target"]["type"]
        tspec = self._tspec(rec)
        vals = self.values(rec)
        fills = self.fill_values(rec, shown, rendering)
        cores = self.eligible_cores(rec, rendering, fills)
        if not cores:
            return None
        style = self._draw(self.styles, u("style"))
        of_style = [c for c in cores if c.get("style") == style] or cores
        core = of_style[int(u("core") * len(of_style))]
        used = [core["text"]]
        # one form of address per instruction (#65): the clauses follow the core's register; a
        # neutral core takes that of its first clause with a second-person verb
        reg = {"register": register(core["text"])}

        def adopt(template: str) -> None:
            r = register(template)
            if reg["register"] == "neutral" and r in ("formal", "informal"):
                reg["register"] = r

        def fill(template: str) -> str | None:
            adopt(self.fill(template, fills) or template)     # with the wording fill_values writes
            return self.fill_addressed(template, fills, reg["register"])

        parts = [fill(core["text"])]

        stated_meta = []
        states = set(core.get("states") or [])
        for i, st in enumerate(tspec.get("stated") or []):
            if st["param"] in states or not matches(st.get("when"), vals):
                continue
            k = int(u("stated", i) * len(st["text"]))
            txt = fill(st["text"][k])
            if txt is None:
                return None
            stated_meta.append(f"{i}.{k}")
            used.append(st["text"][k])
            if txt:
                parts.append(txt)
        fmt = self.format_spec(rec, rendering)
        own = core.get("format") == "own"
        k = int(u("format") * len(fmt["clauses"]))
        clause = "" if own else fmt["clauses"][k]
        if fmt.get("optional") and core.get("style") in ("terse", "user_request") and u("omit_format") < 0.5:
            clause = ""
        clause_txt = fill(clause)
        if clause_txt is None:
            return None
        if clause_txt:
            parts.append(clause_txt)
        empty = tspec.get("empty")
        empty_k = None
        if not own and fmt.get("empty") and (empty is True or (isinstance(empty, dict) and matches(empty, vals))):
            empty_k = int(u("empty") * len(fmt["empty"]))
            adopt(fmt["empty"][empty_k])
            parts.append(match(fmt["empty"][empty_k], reg["register"]))
        instruction = " ".join(p.strip() for p in parts if p and p.strip())
        block, labels = self._input_block(rec, shown, layout)
        fwd, back = direction_res()
        if layout["position"] == "after" and fwd.search(instruction):
            layout = {**layout, "position": "before"}          # "následující text" points at what follows
        elif layout["position"] == "before" and back.search(instruction) and not fwd.search(instruction):
            layout = {**layout, "position": "after"}           # "výše uvedený text" points back
        if not block.strip():          # every input is in the instruction (a word, a phrase)
            content = instruction
        elif layout["position"] == "after":
            content = f"{block}\n\n{instruction}"
        else:
            content = f"{instruction}\n\n{block}"
        meta = {"core": {"id": core["id"], "style": core.get("style"), "origin": core.get("origin")},
                "register": reg["register"],
                "rendering": rendering, "format": {"clause": None if own else k, "own": own,
                                                    "omitted": not clause_txt, "empty": empty_k},
                "stated": stated_meta, "layout": {**{x: layout[x] for x in ("position", "wrapper")},
                                                   "labels": labels},
                "ids": ({"scheme": layout["scheme"], "decoration": layout["decoration"],
                         "shown": shown["view"].to_shown} if shown["view"] else None)}
        return {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": output}],
                "meta": meta, "_shown": shown, "_instruction": instruction,
                # the parts the prompt-structure variants (#138, structure.py) rearrange: the core
                # (the short task), the rest (stated, format and empty-answer clauses) and the input
                "_task": parts[0].strip(), "_constraints": " ".join(p.strip() for p in parts[1:] if p and p.strip()),
                "_block": block, "_format_clause": clause_txt,
                "_input_dependent": any("{" + x + "}" in t for t in used + [clause]
                                        for x in INPUT_DEPENDENT | set(self._tspec(rec).get("input_placeholders") or []))}

    # -------------------------------------------------------------- input display
    def _input_block(self, rec: dict, shown: dict, layout: dict) -> tuple[str, dict]:
        L = self.spec.layouts
        blocks, labels = [], {}
        for i, f in enumerate(self._tspec(rec)["input"]):
            kind, value = f["kind"], shown["input"].get(f["field"])
            if value is None:
                continue
            lab = L["labels"][kind]
            label = lab["labels"][int(((layout["label_draw"] * 7919 * (i + 1)) % 1) * len(lab["labels"]))]
            labels[f["field"]] = label
            if kind in ITEM_KINDS:
                tmpl = L["id_decorations"][layout["decoration"]]["template"]
                sep = "\n\n" if any("\n" in v for v in value.values()) or rec["parameters"].get("unit") == "paragraph" \
                    else "\n"
                text = sep.join(tmpl.format(id=k, text=v) for k, v in value.items())
            elif isinstance(value, list):              # a list of given strings (expressions), one a line
                text = "\n".join(str(v) for v in value)
            else:
                text = value
            blocks.append(self._wrap(text, label, lab["tag"], layout["wrapper"], len(self._tspec(rec)["input"]) > 1))
        return "\n\n".join(blocks), labels

    def _wrap(self, text: str, label: str, tag: str, wrapper: str, several: bool = False) -> str:
        """One input field in the drawn wrapper; with several fields, every field is named (a
        label or a named tag)."""
        W = self.spec.layouts["text_wrappers"]
        w = W[wrapper]
        if (w.get("single_line_only") and "\n" in text) or (w.get("no_backticks_inside") and "```" in text) \
                or (wrapper == "triple_quotes" and '"""' in text) or (several and w.get("single_field_only")):
            w = W["label_colon"]
        out = w["template"].replace("{label}", label).replace("{tag}", tag).replace("{text}", text)
        if several and "{label}" not in w["template"] and "{tag}" not in w["template"]:
            out = f"{label}:\n{out}"
        return out

    # -------------------------------------------------------------- demonstrations
    def _demo_key(self, rec: dict) -> tuple:
        """Records that can demonstrate each other: same task and the same values of every
        partition and stated parameter."""
        tspec = self._tspec(rec)
        keys = sorted({st["param"] for st in tspec.get("stated") or []} | set(tspec.get("partition") or {}))
        v = self.values(rec)
        return (rec["task_id"], json.dumps([v.get(k) for k in keys], sort_keys=True, default=str))

    def _demo_bucket(self, demos: list[dict], rec: dict) -> list[dict]:
        """The compatible demonstration records (an index built once per demos list)."""
        if getattr(self, "_demo_src", None) is not demos:
            index: dict[tuple, list[dict]] = {}
            for d in demos:
                if d.get("target") is not None and d["task_id"] in self.spec.tasks \
                        and not training_problem(d, self.cat):     # held-out records are never demonstrations
                    index.setdefault(self._demo_key(d), []).append(d)
            self._demo_src, self._demo_index = demos, index
        return self._demo_index.get(self._demo_key(rec), [])

    def _add_demo(self, ex: dict, rec: dict, rendering: str, demos: list[dict], layout: dict, seed: int,
                  epoch: int) -> None:
        """One worked example of the same task, the same stated parameters and the same
        rendering, from another source component, in the same layout (its own displayed ids).
        At most a few compatible records are tried (bounded cost per example)."""
        bucket = self._demo_bucket(demos, rec)
        if not bucket:
            return
        comp = rec["sources"][0].get("component")
        rng = random.Random(stable_hash(seed, rec["record_id"], epoch, "demo"))
        for d in (bucket[rng.randrange(len(bucket))] for _ in range(min(8, len(bucket)))):
            if d["record_id"] == rec["record_id"] or d["sources"][0].get("component") == comp:
                continue
            drng = lambda *part, _d=d: random.Random(stable_hash(seed, _d["record_id"], epoch, "as_demo", *part))  # noqa: E731
            dshown = self._shown(d, layout, drng)
            out = self._output(d, rendering, dshown)
            if out is None:
                continue
            block, _ = self._input_block(d, dshown, layout)
            mine_block, _ = self._input_block(rec, ex["_shown"], layout)
            ex["messages"][0]["content"] = (f"{ex['_instruction']}\n\nPříklad:\n{block}\nOdpověď:\n{out}\n\n"
                                            f"Úloha:\n{mine_block}")
            ex["meta"]["demonstration"] = d["record_id"]
            ex["meta"]["demonstration_sources"] = source_meta(d["sources"], "demonstration")
            ex["meta"]["layout"]["position"] = "before"
            return


def spec_problems(cat: catmod.Catalogue | None = None, spec: Spec | None = None) -> list[str]:
    """Consistency of tasks/presentation with the catalogue."""
    cat = cat or catmod.load()
    spec = spec or load_spec()
    held = set(cat.variation.get("heldout", {}).get("representations", []))
    errs = []
    for tid, t in spec.tasks.items():
        try:
            task = cat.task(tid)
        except KeyError:
            errs.append(f"{tid}: not in the catalogue")
            continue
        params = {p["name"] for p in task["parameters"]}
        inputs = {i["name"] for i in task.get("inputs") or []}
        covered = set(t.get("partition") or {}) | {x["param"] for x in t.get("stated") or []} | \
            set(t.get("unstated") or {}) | set(t.get("supported") or {}) | set(t.get("core_defaults") or {})
        for k in sorted(params - covered):
            errs.append(f"{tid}: parameter {k} is neither partition, stated, unstated nor supported")
        notes = {x["param"] for x in t.get("stated") or [] if x.get("note")}
        for k in sorted(covered - params - inputs - notes - {"_single", "_items", "_selected", "_gaps", "_period", "_generator", "_types", "_titled", "_roled", "_parties"}):
            errs.append(f"{tid}: unknown parameter {k}")
        ttype = task["canonical_target"]["type"]
        rs = t.get("renderings") or {}
        for r in rs.get("allow") or task["representations"]["supported"]:
            if f"{ttype}.{r}" not in spec.formats and f"{ttype}.{r}" not in held and r not in (rs.get("exclude") or {}):
                errs.append(f"{tid}: no format clauses for {ttype}.{r}")
        for f in t["input"]:
            if f["kind"] not in spec.layouts["labels"]:
                errs.append(f"{tid}: no labels for input kind {f['kind']}")
    for tid, seeds in spec.seeds.items():
        n = len(cat.task(tid)["instructions"])
        for k in seeds:
            if not 0 <= int(k) < n:
                errs.append(f"seeds.yaml {tid}: no seed {k}")
    return errs


@lru_cache(maxsize=1)
def direction_res() -> tuple:
    """Forward / backward pointing words (structure.yaml direction_words) as regular expressions."""
    from .structure import STRUCTURE_FILE, _yaml, direction_re
    words = _yaml(STRUCTURE_FILE)["direction_words"]
    return direction_re(words["forward"]), direction_re(words["backward"])


def split_unit(source: dict) -> str | None:
    """The source's split key, comparable across dataset versions: its component without the
    ``base:`` prefix that a later version gives a component carried over from its base version
    (#135). The trainer also joins keys that share a document (czech_train.data.Units)."""
    k = source.get("component") or source.get("doc_id")
    return k.removeprefix("base:") if k else None


def source_meta(sources: list[dict], role: str | None = None) -> list[dict]:
    """Export provenance of record sources: document, component, redistribution and split unit,
    plus the role when the source is not the example's own input (e.g. ``demonstration``). Every
    text a prompt shows must be listed, so the split and its audit see it (#135)."""
    out = []
    for s in sources:
        m = {**{k: s.get(k) for k in ("doc_id", "component", "redistribution")}, "unit": split_unit(s)}
        if role:
            m["role"] = role
        out.append(m)
    return out


def example_sources(rec: dict, meta: dict) -> list[dict]:
    """All sources of a presented example: the record's own and those of its demonstration
    (moved out of ``meta["demonstration_sources"]``)."""
    return source_meta(rec["sources"]) + meta.pop("demonstration_sources", [])


def strip_private(ex: dict) -> dict:
    """The example without the presenter's working fields."""
    return {k: v for k, v in ex.items() if not k.startswith("_")}
