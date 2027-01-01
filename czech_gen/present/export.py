"""Training export (#24): accepted canonical records -> chat messages. docs/instructions.md

    czech-gen export --runs DIR ... --out D [--config configs/presentation/export.yaml]

writes D/train.jsonl (one {"messages", "meta"} per example, in record-id order) and
D/manifest.json (configuration, versions, runs, counts, output hash). The same runs, config and
code give byte-identical output. For per-epoch variation during training, use the rendering API
instead of a static export:

    p = Presenter()
    for ex in epoch_examples(p, records, epoch=e, seed=s): ...

Before presentation, exact projections add records derived from existing annotations, without a
teacher call (they are the same canonical target restricted to a subset):

    all_words -> selected   morph.lemmatize / morph.pos_tag: a few words of a fully annotated text
    all -> subset           ext.ner: the spans of some of the entity types
    excluded -> titles      ext.ner: person names with their academic titles (#136; ext.ner.titles)
    roles -> names          ext.ner roles=included record: the same persons without roles and titles (#136;
                            ext.ner.scope_contrast; the contrasting request on the same text)
    no_parties -> all_orgs  ext.ner organizations=no_parties record: all organizations, parties included
    set -> relations        ext.relations: the relations of 1-2 of the requested types (#136: only the given
                            relation types; the teacher was asked for every type of the larger set)
    fields -> fields_subset ext.events: the same events with fewer requested fields (#136: requested fields)
    several -> single       ret.relevance_classify: the grade of one of the graded passages
    listwise -> pairwise    ret.rerank: two passages of different grades, in their order

Variants (#136) replace a configured share of records by the same record with another stated
parameter value whose target follows exactly from the annotation (no added records):

    ret.rerank              cutoff relevant_only (the candidates graded >= 1) or top_k (k at a grade boundary)
    seg.reorder             anchor_first (the instruction names the first item; the order is unchanged)
    morph.pos_tag           tag_names upos_codes, include_punctuation (the same tokens, rendered so)
    ret.relevance_classify  label_set binary (only records without a "částečně relevantní" grade)
    corr.abbreviation_expand scope selected (the instruction lists some of the abbreviations; only
                            those are expanded, #136)

Records stating ret.query_generate lexical_overlap=avoid are checked again with the current
gate (`overlap_gate`, #136), whatever generator version made them: a record whose queries share a
word with the passage is restated as lexical_overlap=allowed (its queries are valid there), one
with a query that points at the passage ("tento předpis") is left out (not_exported
lexical_overlap_deictic); counted in the manifest (`counts.relabel`).

Records of the writing routes whose human targets overlap (the same passage of a document under
several prompts or runs) are deduplicated by `target_overlap` (#137, czech_gen.target_spans):
one record per overlapping passage, at most `max_per_document` per document, the rest counted in
the manifest (`target_overlap`, not_exported target_overlap:TASK).

A balancing step (`balance`, #136) can then cap the share of a label (or of empty answers) per
task; every record it leaves out is counted in the manifest (`balance`, `not_exported`).

Only production records are exported by default: provenance mode production, the configured
dataset version and the definitive benchmark exclusions (`require` in the config); smoke and
fixture records need allow_smoke (--allow-smoke), for training-infrastructure tests. Records of a
held-out composition, and every record of a held-out evaluation run, are never exported, not even
with allow_smoke (czech_gen.heldout).

Only format, identifier and grounding checks apply here (the presenter checks every rendered
answer with the #3 validator in its displayed context); no semantic filter.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import yaml

from czech_corpus.utils import REPO_ROOT, stable_hash, stable_unit

from ..exclusions import extra_exclusion_problem
from ..heldout import training_problem
from ..pilot import REDISTRIBUTION_ORDER
from ..store import read_records
from ..target_spans import dedupe
from ..teacher_tasks import DEICTIC, cut_ranking, rerank_problems, shared_terms, top_k_values
from ..titles import has_title, titled, with_titles
from .compose import Presenter, example_sources, split_unit  # noqa: F401 (split_unit re-exported)
from .structure import Structurer, count_keys

DEFAULT_CONFIG = REPO_ROOT / "configs" / "presentation" / "export.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------- projections

def _word_tokens(rec: dict) -> list[int]:
    """Indices of tokens that can be asked about: words (no punctuation) whose form occurs once
    in the text, so that naming the word identifies it."""
    text, toks = rec["input"]["text"], rec["target"]["tokens"]
    forms = Counter(t["form"] for t in toks)
    return [i for i, t in enumerate(toks) if t.get("upos") != "PUNCT" and forms[t["form"]] == 1
            and any(c.isalpha() for c in t["form"]) and text.count(t["form"]) == 1]


def project_selected(rec: dict, n: int, rng: random.Random) -> dict | None:
    """An all_words morphology record restricted to n selected words."""
    cand = _word_tokens(rec)
    if len(cand) < n:
        return None
    sel = sorted(rng.sample(cand, n))
    out = copy.deepcopy(rec)
    out["parameters"]["mode"] = "selected"
    if rec["task_id"] == "morph.lemmatize":
        out["parameters"]["n_selected"] = n
    out["input"]["words"] = [rec["target"]["tokens"][i]["form"] for i in sel]
    out["target"]["selected"] = sel
    return _mark(out, rec, "all_words->selected")


def project_subset(rec: dict, rng: random.Random, max_types: int = 3) -> dict | None:
    """An ext.ner record with label_set=all restricted to a subset of the entity types: present
    types are preferred, an absent one is sometimes included (an empty answer for it).

    Exact for annotations with nested entities (allow_nested=true). Without them, an entity
    inside a wider one of another type ("Praze" in "Univerzita Karlova v Praze") is not
    annotated, and a subset without the wider type would miss it; such a record is projected
    only when every left-out span is atomic (#136): one word or a date, which cannot contain
    another entity. None otherwise."""
    nested = bool(rec["target"].get("allow_nested"))
    labels = list(rec["target"].get("label_set") or [])
    present = [x for x in labels if any(s["label"] == x for s in rec["target"]["spans"])]
    if len(labels) < 2:
        return None
    k = rng.randint(1, min(max_types, len(labels) - 1))
    pool = present if present and rng.random() < 0.8 else labels
    chosen = set(rng.sample(pool, min(k, len(pool))))
    if not nested and any(len(sp["text"].split()) > 1 and sp["label"] != "datum"
                          for sp in rec["target"]["spans"] if sp["label"] not in chosen):
        return None
    subset = [x for x in labels if x in chosen]
    out = copy.deepcopy(rec)
    out["parameters"]["label_set"] = "subset"
    out["input"]["label_set"] = ", ".join(subset)
    out["target"]["label_set"] = subset
    out["target"]["spans"] = [s for s in rec["target"]["spans"] if s["label"] in chosen]
    out["derived"] = list(out.get("derived") or []) + [{"field": "label_set", "kind": "given", "rule": "projection"}]
    return _mark(out, rec, "all->subset")


def project_titles(rec: dict) -> dict | None:
    """An ext.ner record whose text has a person with an academic title, restated with
    titles: included: the person spans extended over the titles next to them (czech_gen.titles,
    a closed list of academic titles; #136). None without such a person, or when a person span
    already contains a title (the annotation then did not keep titles outside)."""
    t = rec["target"]
    if rec["parameters"].get("titles", "excluded") != "excluded" or "osoba" not in (t.get("label_set") or []) \
            or not titled(rec["input"]["text"], t["spans"]):
        return None
    spans = with_titles(rec["input"]["text"], t["spans"])
    if spans is None:
        return None
    out = copy.deepcopy(rec)
    out["parameters"]["titles"] = "included"
    out["target"]["spans"] = spans
    return _mark(out, rec, "excluded->titles")


def project_scope_contrast(rec: dict) -> dict | None:
    """The contrasting request on the same text of an ext.ner record of the ner_scope_teacher
    (#136), from the annotation it keeps in target.components: roles=included -> the person names
    only (roles and titles excluded); organizations=no_parties -> every organization, the parties
    included. None when the record has no contrast (no role or no party in the text) or a name
    already contains a title."""
    t, p = rec["target"], rec["parameters"]
    comp = t.get("components") or {}
    out = copy.deepcopy(rec)
    if p.get("roles") == "included" and comp.get("names") is not None:
        if not comp.get("roles") and not titled(rec["input"]["text"], comp["names"]):
            return None
        if any(has_title(n["text"]) for n in comp["names"]):
            return None
        out["parameters"].update(roles="excluded", titles="excluded")
        out["target"]["spans"] = copy.deepcopy(comp["names"])
        return _mark(out, rec, "roles->names")
    if p.get("organizations") == "no_parties" and comp.get("all") is not None:
        if not comp.get("parties"):
            return None
        out["parameters"]["organizations"] = "all"
        out["target"]["spans"] = copy.deepcopy(comp["all"])
        return _mark(out, rec, "no_parties->all_orgs")
    return None


def project_relation_subset(rec: dict, rng: random.Random, max_types: int = 2, present_share: float = 0.85) -> dict | None:
    """An ext.relations record over 3 or more relation types restricted to 1-`max_types` of them
    (#136: only the given relation types). Exact: the teacher listed every relation of the larger
    set, so the relations of a subset are its records of those types. A type with records is
    included in `present_share` of the projections (when there is one), so that the narrower
    request mostly has an answer. The relation_set input keeps the definitions of the kept types."""
    rels = list(rec["parameters"].get("relation_set") or [])
    if len(rels) < 3:
        return None
    present = [r for r in rels if any(x["vztah"] == r for x in rec["target"]["records"])]
    k = rng.randint(1, min(max_types, len(rels) - 1))
    if present and rng.random() < present_share:
        first = rng.choice(present)
        chosen = {first} | set(rng.sample([r for r in rels if r != first], k - 1))
    elif not present or rng.random() < 0.5:
        chosen = set(rng.sample(rels, k))
    else:
        return None
    parts = [x.strip() for x in (rec["input"].get("relation_set") or "").split("; ")]
    named = {x.split(" ", 1)[0]: x for x in parts}
    if set(named) != set(rels):
        return None                     # an input whose definitions cannot be split by type
    sub = [r for r in rels if r in chosen]
    out = copy.deepcopy(rec)
    out["parameters"]["relation_set"] = sub
    out["input"]["relation_set"] = "; ".join(named[r] for r in sub)
    out["target"]["fields"]["vztah"]["enum"] = sub
    out["target"]["records"] = [x for x in rec["target"]["records"] if x["vztah"] in chosen]
    out["derived"] = list(out.get("derived") or []) + [{"field": "relation_set", "kind": "given", "rule": "projection"}]
    return _mark(out, rec, "set->relations")


EVENT_FIELD_ORDER = ["udalost", "datum", "misto", "ucastnici", "vysledek", "citace"]


def project_event_fields(rec: dict, rng: random.Random, field_sets: list[str]) -> dict | None:
    """An ext.events record restated with fewer requested fields (#136: requested fields): one of
    `field_sets` that is a proper subset of the record's fields (each with udalost), the records
    restricted to them. None when no set fits or two events become identical."""
    have = list(rec["target"].get("fields") or {})
    fits = [f.split() for f in field_sets if set(f.split()) < set(have) and "udalost" in f.split()]
    if not fits:
        return None
    keep = [x for x in EVENT_FIELD_ORDER if x in rng.choice(fits)]
    rows = [{k: x.get(k) for k in keep} for x in rec["target"]["records"]]
    if len({json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows}) != len(rows):
        return None
    out = copy.deepcopy(rec)
    out["parameters"]["fields"] = keep
    out["target"]["fields"] = {k: v for k, v in rec["target"]["fields"].items() if k in keep}
    out["target"]["records"] = rows
    if "datum" not in keep:
        out["target"].pop("date_expressions", None)      # the written dates behind the datum values
    return _mark(out, rec, "fields->fields_subset")


def _keep_candidates(out: dict, keep: list[str]) -> None:
    """Only the kept candidates in the input and sources (the query context stays)."""
    out["input"]["candidates"] = {k: v for k, v in out["input"]["candidates"].items() if k in keep}
    fields = {f"candidates.{k}" for k in keep}
    out["sources"] = [s for s in out["sources"] if s.get("role") != "candidate" or s.get("field") in fields]


def project_single(rec: dict, rng: random.Random) -> dict | None:
    """A ret.relevance_classify record over several passages restricted to one passage and its
    grade: a relevant or partly relevant one half the time when there is one, else any."""
    per = rec["target"].get("per_item") or {}
    if len(per) < 2 or rec["parameters"].get("criteria", "none") != "none":
        return None
    positive = [k for k, v in per.items() if v and v[0] != "nerelevantní"]
    pick = rng.choice(positive) if positive and rng.random() < 0.5 else rng.choice(sorted(per))
    out = copy.deepcopy(rec)
    out["parameters"]["n_candidates"] = 1
    out["target"]["per_item"] = {pick: per[pick]}
    _keep_candidates(out, [pick])
    return _mark(out, rec, "several->single")


def project_pairwise(rec: dict, rng: random.Random) -> dict | None:
    """A listwise ret.rerank record restricted to two passages of different grades (the more
    relevant one has a positive grade), ranked by grade."""
    t = rec["target"]
    grades = t.get("grades") or {}
    if rec["parameters"].get("cutoff", "none") != "none" or len(grades) < 3:
        return None
    pos = sorted(k for k, g in grades.items() if g > 0)
    if not pos:
        return None
    a = rng.choice(pos)
    lower = sorted(k for k, g in grades.items() if g < grades[a])
    if not lower:
        return None
    b = rng.choice(lower)
    out = copy.deepcopy(rec)
    out["parameters"].update(mode="pairwise", n_candidates=2)
    out["target"]["ranked"] = [a, b]
    out["target"]["grades"] = {a: grades[a], b: grades[b]}
    _keep_candidates(out, [a, b])
    return _mark(out, rec, "listwise->pairwise")


def _mark(out: dict, rec: dict, rule: str) -> dict:
    out["record_id"] = f"{rec['record_id']}~{rule.split('->')[1]}"
    out["generation"] = dict(out["generation"], projection={"from": rec["record_id"], "rule": rule})
    return out


def projections(records: list[dict], cfg: dict, seed: int) -> list[dict]:
    """Projected records of the configured share of eligible records (deterministic)."""
    pc = cfg.get("projections") or {}
    out = []
    for rec in records:
        u = stable_unit(seed, rec["record_id"], "projection")
        rng = random.Random(stable_hash(seed, rec["record_id"], "projection"))
        t, p = rec["task_id"], rec["parameters"]
        if t in ("morph.lemmatize", "morph.pos_tag") and p.get("mode") == "all_words":
            c = pc.get(t) or {}
            if u < c.get("share", 0):
                n = 1 if t == "morph.pos_tag" else rng.randint(1, c.get("max_words", 3))
                x = project_selected(rec, n, rng)
                if x:
                    out.append(x)
        elif t == "ext.ner" and p.get("label_set") == "all":
            c = pc.get(t) or {}
            if u < c.get("share", 0):
                x = project_subset(rec, rng, c.get("max_types", 3))
                if x:
                    out.append(x)
            if stable_unit(seed, rec["record_id"], "titles") < (pc.get("ext.ner.titles") or {}).get("share", 0):
                x = project_titles(rec)
                if x:
                    out.append(x)
        elif t == "ext.ner" and (p.get("roles") == "included" or p.get("organizations") == "no_parties"):
            if stable_unit(seed, rec["record_id"], "scope") < (pc.get("ext.ner.scope_contrast") or {}).get("share", 0):
                x = project_scope_contrast(rec)
                if x:
                    out.append(x)
        elif t == "ext.relations":
            c = pc.get(t) or {}
            if u < c.get("share", 0):
                x = project_relation_subset(rec, rng, c.get("max_types", 2), c.get("present_share", 0.85))
                if x:
                    out.append(x)
        elif t == "ext.events" and p.get("n_documents", 1) == 1:
            c = pc.get(t) or {}
            if u < c.get("share", 0) and c.get("field_sets"):
                x = project_event_fields(rec, rng, c["field_sets"])
                if x:
                    out.append(x)
        elif t == "ret.relevance_classify" and int(p.get("n_candidates", 0)) > 1:
            if u < (pc.get(t) or {}).get("share", 0):
                x = project_single(rec, rng)
                if x:
                    out.append(x)
        elif t == "ret.rerank" and p.get("mode") == "listwise":
            if u < (pc.get(t) or {}).get("share", 0):
                x = project_pairwise(rec, rng)
                if x:
                    out.append(x)
    return out


# ----------------------------------------------------------------------------- variants (#136)

def variant_cutoff(rec: dict, cutoff: str, rng: random.Random) -> dict | None:
    """A complete listwise ret.rerank ranking (cutoff none) restated with a cutoff: relevant_only
    keeps the candidates graded at least 1 (possibly none), top_k the first k for a k at a grade
    boundary (None when all candidates share one grade)."""
    t, p = rec["target"], rec["parameters"]
    if p.get("mode") != "listwise" or p.get("cutoff", "none") != "none" or not t.get("grades"):
        return None
    out = copy.deepcopy(rec)
    out["parameters"]["cutoff"] = cutoff
    if cutoff == "top_k":
        ks = top_k_values(t["grades"])
        if not ks:
            return None
        out["parameters"]["k"] = rng.choice(ks)
    out["target"]["ranked"] = cut_ranking(t["ranked"], t["grades"], cutoff, out["parameters"].get("k"))
    out["target"]["cutoff"] = out["parameters"].get("k")
    return out if not rerank_problems(out, out["target"]) else None


def variant_anchor_first(rec: dict) -> dict | None:
    """seg.reorder with the first item named in the instruction (the target is unchanged)."""
    if rec["parameters"].get("anchor_first") is not False:
        return None
    out = copy.deepcopy(rec)
    out["parameters"]["anchor_first"] = True
    return out


def variant_pos(rec: dict, rule: str) -> dict | None:
    """morph.pos_tag with UD codes (upos_codes) and/or punctuation (include_punctuation, whole
    texts only): the same tokens, rendered by the stated parameters."""
    p = rec["parameters"]
    out = copy.deepcopy(rec)
    for r in rule.split("+"):
        if r == "upos_codes" and p.get("tag_names") == "czech":
            out["parameters"]["tag_names"] = "upos_codes"
        elif r == "include_punctuation" and p.get("include_punctuation") is False and p.get("mode") == "all_words" \
                and any(t.get("upos") == "PUNCT" for t in rec["target"]["tokens"]):
            out["parameters"]["include_punctuation"] = True
        else:
            return None
    return out


def variant_binary(rec: dict) -> dict | None:
    """ret.relevance_classify on the binary scale, only for graded records without a "částečně
    relevantní" grade: relevantní and nerelevantní keep their meaning on the binary scale."""
    per = rec["target"].get("per_item") or {}
    if rec["parameters"].get("label_set") != "graded" or not per or \
            any(v != ["relevantní"] and v != ["nerelevantní"] for v in per.values()):
        return None
    out = copy.deepcopy(rec)
    out["parameters"]["label_set"] = "binary"
    out["target"]["label_set"] = ["relevantní", "nerelevantní"]
    return out


def variant_selected_abbreviations(rec: dict, rng: random.Random) -> dict | None:
    """corr.abbreviation_expand with scope selected (#136): the instruction lists some of the
    abbreviations of the input (input `abbreviations`, every occurrence of each), only their
    edits are kept and the others stay abbreviated in the target. Records with fewer than two
    distinct abbreviations do not apply."""
    p, t = rec["parameters"], rec["target"]
    edits = t.get("edits") or []
    if p.get("scope", "all") != "all" or p.get("inflect") is False:
        return None
    kinds = list(dict.fromkeys(e["original"] for e in edits))
    if len(kinds) < 2:
        return None
    chosen = set(rng.sample(kinds, rng.randint(1, len(kinds) - 1)))
    keep = [e for e in edits if e["original"] in chosen]
    out = copy.deepcopy(rec)
    out["parameters"]["scope"] = "selected"
    out["input"]["abbreviations"] = ", ".join(k for k in kinds if k in chosen)
    out["target"]["edits"] = copy.deepcopy(keep)
    src, cur, parts = rec["input"]["text"], 0, []
    for e in keep:
        parts += [src[cur:e["start"]], e["replacement"]]
        cur = e["end"]
    out["target"]["text"] = "".join(parts) + src[cur:]
    return out


VARIANTS = {
    "corr.abbreviation_expand": {"selected": lambda r, rng: variant_selected_abbreviations(r, rng)},
    "ret.rerank": {"relevant_only": lambda r, rng: variant_cutoff(r, "relevant_only", rng),
                   "top_k": lambda r, rng: variant_cutoff(r, "top_k", rng)},
    "seg.reorder": {"anchor_first": lambda r, rng: variant_anchor_first(r)},
    "morph.pos_tag": {k: (lambda r, rng, _k=k: variant_pos(r, _k))
                      for k in ("upos_codes", "include_punctuation", "upos_codes+include_punctuation")},
    "ret.relevance_classify": {"binary": lambda r, rng: variant_binary(r)},
}


def variants(records: list[dict], cfg: dict, seed: int, counts: Counter | None = None) -> list[dict]:
    """The records with the configured share replaced by a variant (`variants`: {task: {rule:
    share}}; the rules of a task are exclusive, drawn with one number per record). A record for
    which the drawn rule does not apply stays as it is."""
    vc = cfg.get("variants") or {}
    for t, rules in vc.items():
        for r in rules:
            if r not in VARIANTS.get(t, {}):
                raise ValueError(f"variants: unknown rule {t}:{r}")
    out = []
    for rec in records:
        rules = vc.get(rec["task_id"])
        new = None
        if rules:
            u = stable_unit(seed, rec["record_id"], "variant")
            acc = 0.0
            for rule, share in rules.items():
                acc += float(share)
                if u < acc:
                    rng = random.Random(stable_hash(seed, rec["record_id"], "variant", rule))
                    new = VARIANTS[rec["task_id"]][rule](rec, rng)
                    if new is not None:
                        new["record_id"] = f"{rec['record_id']}~{rule}"
                        new["generation"] = dict(new["generation"], variant={"from": rec["record_id"], "rule": rule})
                        if counts is not None:
                            counts[f"{rec['task_id']}:{rule}"] += 1
                    break
        out.append(new or rec)
    return out


# ----------------------------------------------------------------------------- lexical_overlap (#136)

def overlap_gate(rec: dict) -> tuple[dict | None, str | None]:
    """A ret.query_generate record stating lexical_overlap=avoid, checked again with the current
    gate (czech_gen.teacher_tasks.shared_terms and DEICTIC; records of earlier generator versions
    were accepted without it). Returns (record, None) when it complies or does not state avoid;
    (the record restated as lexical_overlap=allowed, "avoid->allowed") when a query shares a word
    with the passage, since every query is valid without the constraint; (None,
    "lexical_overlap_deictic") when a query points at the passage instead of naming what it asks
    about, which no variant of the task allows."""
    if rec["task_id"] != "ret.query_generate" or rec["parameters"].get("lexical_overlap") != "avoid":
        return rec, None
    items = [q for q in (rec["target"] or {}).get("items") or [] if isinstance(q, str)]
    if any(DEICTIC.search(q) for q in items):
        return None, "lexical_overlap_deictic"
    shared = sorted({t for q in items for t in shared_terms(q, rec["input"]["text"])})
    if not shared:
        return rec, None
    out = copy.deepcopy(rec)
    out["parameters"]["lexical_overlap"] = "allowed"
    out["generation"] = dict(out["generation"], relabel={"rule": "avoid->allowed", "shared": shared})
    return out, "avoid->allowed"


def overlap_gated(records: list[dict], not_exported: Counter, counts: Counter) -> list[dict]:
    """`overlap_gate` over the records: relabelled ones counted in `counts`, left-out ones in
    `not_exported`."""
    out = []
    for rec in records:
        new, why = overlap_gate(rec)
        if new is None:
            not_exported[why] += 1
            continue
        if why:
            counts[f"{rec['task_id']}:{why}"] += 1
        out.append(new)
    return out


# ----------------------------------------------------------------------------- balance (#136)

def balance_key(rec: dict, key: str = "label") -> str:
    """What a balancing cap counts for a record:

    label        "empty" for an empty target (no spans, records, items, labels or selected items), else
                 the one label of the record (the labels of a single-label target, of every
                 item, or the enum values of every record row when they agree), else "mixed"
    field:NAME   the value of field NAME of the record rows when they agree ("empty" without
                 rows, "mixed" otherwise)"""
    t = rec.get("target") or {}
    if key.startswith("field:"):
        rows = t.get("records") or []
        vals = {str(r.get(key[6:])) for r in rows}
        return "empty" if not rows else vals.pop() if len(vals) == 1 else "mixed"
    for k in ("spans", "records", "selected", "items"):
        if k in t and isinstance(t[k], list):
            if not t[k]:
                return "empty"
            if k == "records":
                enums = [f for f, d in (t.get("fields") or {}).items() if isinstance(d, dict) and d.get("enum")]
                vals = {str(r.get(f)) for r in t[k] for f in enums}
                return vals.pop() if len(vals) == 1 else "mixed"
            return "mixed"
    labels = []
    if isinstance(t.get("labels"), list):
        labels += t["labels"]
    if isinstance(t.get("per_item"), dict):
        for v in t["per_item"].values():
            labels += v if isinstance(v, list) else [v]
    if isinstance(t.get("labels"), list) and not labels:
        return "empty"
    vals = set(map(str, labels))
    return vals.pop() if len(vals) == 1 else "mixed" if vals else "other"


def balance_caps(bc: dict) -> dict[str, dict[str, float]]:
    """The validated caps of a `balance` config: {task: {value: share}}, each share in [0, 1], the
    key `label` or `field:NAME`. ValueError otherwise."""
    out = {}
    for t, c in bc.items():
        key = c.get("key", "label")
        if key != "label" and not (isinstance(key, str) and key.startswith("field:") and len(key) > 6):
            raise ValueError(f"balance: {t}: unknown key {key!r}")
        caps = {str(k): float(v) for k, v in (c.get("max_share") or {}).items()}
        if not caps or any(not 0 <= v <= 1 for v in caps.values()):
            raise ValueError(f"balance: {t}: max_share needs values with shares in [0, 1], got {c.get('max_share')!r}")
        out[t] = caps
    return out


def balance_counts(n: dict[str, int], caps: dict[str, float]) -> dict[str, int]:
    """The largest kept count per value with every capped value's share of the kept total at most
    its cap (uncapped values are all kept). Leaving out records of one value raises the share of
    every other one, so the caps are applied again, each with the total of the moment, until
    nothing changes (counts only fall, so this ends, at the greatest such solution). ValueError
    when only an empty task satisfies the caps (every value present is capped and the caps sum
    to less than 1)."""
    keep = dict(n)
    changed = True
    while changed:
        changed = False
        for k, cap in caps.items():
            if k not in keep or cap >= 1:
                continue
            rest = sum(keep.values()) - keep[k]
            most = int(cap * rest / (1 - cap) + 1e-9)          # the largest x with x <= cap * (rest + x)
            if keep[k] > most:
                keep[k] = most
                changed = True
    total = sum(keep.values())
    if sum(n.values()) and not total:
        raise ValueError(f"balance: the caps {caps} leave no record of {dict(n)} (infeasible)")
    bad = [k for k, cap in caps.items() if k in keep and keep[k] > cap * total + 1e-9]
    if bad:
        raise AssertionError(f"balance: caps {caps} still exceeded for {bad}: {keep}")
    return keep


def balance(records: list[dict], cfg: dict, seed: int) -> tuple[list[dict], dict]:
    """Cap the share of a key per task (`balance`: {task: {key: label | field:NAME, max_share:
    {value: share}}}, several caps per task allowed; `balance_counts`). Of the records over a cap, a
    stable random subset is left out so that each capped value's share of the task's records
    after balancing is at most its cap; the result is checked. Returns the kept records and a
    report {task: {key, caps, total: {before, after}, values: {value: {before, after, share}}}};
    the caller counts the left-out records under not_exported (nothing is dropped silently).
    ValueError for an invalid config or caps that only an empty task satisfies."""
    bc = cfg.get("balance") or {}
    if not bc:
        return records, {}
    all_caps = balance_caps(bc)
    groups: dict[str, dict[str, list[dict]]] = {}
    for r in records:
        if r["task_id"] in bc:
            groups.setdefault(r["task_id"], {}).setdefault(balance_key(r, bc[r["task_id"]].get("key", "label")), []).append(r)
    drop: set[str] = set()
    report = {}
    for t, by in sorted(groups.items()):
        caps = all_caps[t]
        try:
            keep_n = balance_counts({k: len(v) for k, v in by.items()}, caps)
        except ValueError as e:
            raise ValueError(f"{t}: {e}") from None
        for k, rs in by.items():
            if keep_n[k] < len(rs):
                rs = sorted(rs, key=lambda r: stable_unit(seed, r["record_id"], "balance"))
                drop.update(r["record_id"] for r in rs[keep_n[k]:])
        total = sum(keep_n.values())
        report[t] = {"key": bc[t].get("key", "label"), "caps": caps,
                     "total": {"before": sum(len(v) for v in by.values()), "after": total},
                     "values": {k: {"before": len(by[k]), "after": keep_n[k], "share": round(keep_n[k] / total, 4)}
                                for k in sorted(by)}}
    kept = [r for r in records if r["record_id"] not in drop]
    for t, rep in report.items():          # the invariant on the records actually kept
        n = Counter(balance_key(r, rep["key"]) for r in kept if r["task_id"] == t)
        assert all(n[k] <= c * rep["total"]["after"] + 1e-9 for k, c in rep["caps"].items()), (t, n, rep["caps"])
    return kept, report


# ----------------------------------------------------------------------------- export

def provenance_problem(rec: dict, require: dict | None) -> str | None:
    """Why a record may not be exported as training data (None: it may). `require`: the
    production provenance a record must have (dataset_version, one or a list of versions, and
    benchmark_version); None accepts smoke and fixture records (training-infrastructure tests only)."""
    if require is None:
        return None
    p = rec.get("provenance") or {}
    ex = p.get("exclusions") or {}
    if p.get("mode") != "production":
        return f"mode {p.get('mode')!r}"
    versions = require["dataset_version"]
    if p.get("dataset_version") not in ([versions] if isinstance(versions, str) else versions):
        return f"dataset {p.get('dataset_version')!r}"
    if ex.get("benchmark_version") != require["benchmark_version"] or p.get("exclusions_fixture") is not False:
        return f"exclusions {ex.get('benchmark_version')!r}{' (fixture)' if p.get('exclusions_fixture') else ''}"
    return None


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def content_problem(rec: dict, exclude: list[str] | None) -> str | None:
    """Why an accepted record is left out of training by a configured content rule (`exclude`):

    contradicted_facts   gen.data_to_text (route claims) whose fact list has a deliberately
                         contradicted claim (made for eval.claim_coverage): the text would state
                         a false fact about a real entity. The coverage records stay.
    stale_highlight_instruction
                         a response-evaluation record embedding a ret.relevant_span_highlight
                         JSON instruction that asked for "typ": null while the answer has
                         "relevantní" (presentation before the #7 fix; prod-eval-r2).
    (conflicting_sufficiency is decided across records: see accepted.)"""
    if "contradicted_facts" in (exclude or []) and rec["task_id"] == "gen.data_to_text":
        facts = (((rec.get("strata") or {}).get("plan") or {}).get("facts")) or []
        if any(f.get("origin") == "contradiction" for f in facts):
            return "contradicted_facts"
    if ("stale_highlight_instruction" in (exclude or [])
            and (rec.get("sampler") or {}).get("name") in RESPONSE_SAMPLERS
            and str((rec.get("strata") or {}).get("from_record", "")).startswith("ret.relevant_span_highlight/")
            and any('"typ" je vždy null' in s for s in _strings(rec.get("input")))):
        return "stale_highlight_instruction"
    return None


CONTENT_RULES = ("contradicted_facts",)          # rules whose records must not be shown as a correct answer
# samplers that show an accepted upstream record's answer as a response, taken as correct (refined
# target, compliance labels, the clean side of injected errors): eval.response_errors, eval.refine,
# eval.instruction_compliance. Tasks built on the excluded records on purpose (eval.claim_coverage,
# eval.citation_check, sem.shared_unique) use other samplers and stay.
RESPONSE_SAMPLERS = ("flawed_response", "compliance_response")


def upstream_problem(rec: dict, excluded: set[str]) -> str | None:
    """A response-evaluation record whose upstream answer a content rule keeps out of training."""
    if (rec.get("sampler") or {}).get("name") in RESPONSE_SAMPLERS:
        up = (rec.get("strata") or {}).get("from_record") or ((rec.get("generation") or {}).get("upstream") or {}).get("record_id")
        if up in excluded:
            return "upstream_excluded"
    return None


def conflicting_sufficiency(recs: dict[str, dict]) -> list[str]:
    """ret.evidence_sufficiency records that share task, input and parameters with another one
    of a different decision: the teacher ones (#108's route over #9 bundles), keeping the
    original projections. Groups where every record is a teacher one lose all of them."""
    def key(r):
        return json.dumps([r["input"], r["parameters"]], sort_keys=True, ensure_ascii=False)

    def decision(r):
        return json.dumps([x.get("rozhodnuti") for x in (r["target"].get("records") or [])], ensure_ascii=False)

    groups: dict[str, list[dict]] = {}
    for r in recs.values():
        if r["task_id"] == "ret.evidence_sufficiency":
            groups.setdefault(key(r), []).append(r)
    out = []
    for g in groups.values():
        if len({decision(r) for r in g}) > 1:
            out += [r["record_id"] for r in g if r["generation"].get("method") == "teacher"]
    return sorted(out)


def accepted(runs: list[str | Path], require: dict | None = None, rejected: Counter | None = None,
             exclude: list[str] | None = None, drop: dict[str, str] | None = None) -> list[dict]:
    """Accepted records of the runs that have the required provenance (rejected ones counted
    by reason). `drop`: record id -> reason, single records left out after a check of the runs.
    Response-evaluation records whose upstream record is excluded go too (`upstream_excluded`;
    the upstream run must be among `runs`)."""
    recs = {}
    excluded: set[str] = set()
    for d in runs:
        for rid, r in read_records(d).items():
            if r["validation"]["status"] != "accepted" or r.get("target") is None:
                continue
            # held-out compositions and held-out evaluation runs: never, whatever `require` is
            why = (training_problem(r) or provenance_problem(r, require) or extra_exclusion_problem(r)
                   or content_problem(r, exclude) or (drop or {}).get(rid))
            if why:
                if rejected is not None:
                    rejected[why] += 1
                if why in CONTENT_RULES:
                    excluded.add(rid)
                continue
            recs[rid] = r
    if "conflicting_sufficiency" in (exclude or []):
        for rid in conflicting_sufficiency(recs):
            del recs[rid]
            excluded.add(rid)
            if rejected is not None:
                rejected["conflicting_sufficiency"] += 1
    for rid in [k for k, r in recs.items() if upstream_problem(r, excluded)]:
        del recs[rid]
        if rejected is not None:
            rejected["upstream_excluded"] += 1
    return [recs[k] for k in sorted(recs)]


def _dropped(path: str | None) -> dict[str, str]:
    """`drop_records` of the export config: a JSON file {record id: reason} (environment variables
    expanded; it stays with the runs, outside the repository)."""
    return json.loads(Path(os.path.expandvars(path)).read_text(encoding="utf-8")) if path else {}


def epoch_examples(presenter: Presenter, records: list[dict], *, epoch: int = 0, seed: int = 0,
                   demos: list[dict] | None = None, structure: dict | None = None):
    """The rendering API for training: one example per record and epoch (None skipped). With
    `structure` (the export config's), the prompt-structure variants and extra examples (#138)."""
    records = [r for r in records if not training_problem(r)]   # held-out: never a training example
    st = Structurer(presenter, structure, seed) if structure else None
    if st and st.is_heldout:
        raise ValueError(f"structure: held-out parts {sorted(st.heldout)} are evaluation only, never training examples")
    for rec in records:
        ex = st.example(rec, epoch, demos) if st else presenter.example(rec, seed=seed, epoch=epoch, demos=demos)
        if ex is not None:
            yield ex
    if st:
        yield from st.extra(records, epoch)


def redistribution_class(sources: list[dict]) -> str:
    """The most restrictive license.redistribution class among an example's sources (#28: e.g.
    the noncommercial PDT-C records of the discourse routes): counted per export in the manifest
    (counts.redistribution); every source keeps its own class in meta.sources."""
    have = {s.get("redistribution") or "unknown" for s in sources}
    return next((c for c in REDISTRIBUTION_ORDER if c in have), "unknown")


def export(runs: list[str | Path], out: Path, config: dict | None = None, presenter: Presenter | None = None,
           allow_smoke: bool = False) -> dict:
    """Export the runs. Only production records with the configured dataset and benchmark
    exclusions are exported, unless allow_smoke (training-infrastructure tests)."""
    cfg = config or load_config()
    seed = int(cfg.get("seed", 0))
    p = presenter or Presenter(config=cfg.get("presenter"))
    not_exported: Counter = Counter()
    records = accepted(runs, None if allow_smoke else cfg["require"], not_exported, cfg.get("exclude"),
                       _dropped(cfg.get("drop_records")))
    counts: dict[str, Counter] = {k: Counter() for k in ("task", "rendering", "style", "core_origin", "scheme",
                                                          "wrapper", "skipped", "demonstration", "projection",
                                                          "variant", "core", "relabel", "redistribution")}
    records = overlap_gated(records, not_exported, counts["relabel"])
    # overlapping human targets of the writing routes (#137, czech_gen.target_spans): one kept
    records, target_overlap = dedupe(records, cfg["target_overlap"], seed, not_exported) \
        if cfg.get("target_overlap") else (records, {})
    records = variants(records, cfg, seed, counts["variant"])
    records = records + projections(records, cfg, seed)
    records, balanced = balance(records, cfg, seed)
    for t, rep in balanced.items():
        for k, v in rep["values"].items():
            if v["after"] < v["before"]:
                not_exported[f"balance:{t}:{k}"] += v["before"] - v["after"]
    records.sort(key=lambda r: r["record_id"])
    demos = records if cfg.get("demonstrations", False) else None
    # prompt-structure variants (#138, structure.py): without `structure` every example is one user turn
    st = Structurer(p, cfg["structure"], seed) if cfg.get("structure") else None
    if st and st.is_heldout and not allow_smoke:
        raise ValueError(f"structure: held-out parts {sorted(st.heldout)} (the held-out English cores, positions, system "
                         "messages, combined pairs or wording, follow-up wording) evaluate generalization: never in a "
                         "training export (scripts/make_structure_eval.py renders them)")
    out.mkdir(parents=True, exist_ok=True)
    if st:
        counts["structure"] = Counter()
    h = hashlib.sha256()
    n = 0
    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for epoch in range(int(cfg.get("presentations", 1))):
            for rec in records + (st.extra(records, epoch) if st else []):
                if "messages" in rec:          # a combined or multi-turn example (structure.extra), meta complete
                    ex, m = rec, rec["meta"]
                    rec = {"task_id": m["task_id"]}
                else:
                    ex = st.example(rec, epoch, demos) if st else p.example(rec, seed=seed, epoch=epoch, demos=demos)
                    if ex is None:
                        counts["skipped"][rec["task_id"]] += 1
                        continue
                    m = ex["meta"]
                    m["sources"] = example_sources(rec, m)
                    if rec["generation"].get("variant"):
                        m["variant"] = rec["generation"]["variant"]
                    if rec["generation"].get("relabel"):
                        m["relabel"] = rec["generation"]["relabel"]
                    m["label_quality"] = rec["generation"].get("label_quality")
                    if rec["generation"].get("projection"):
                        m["projection"] = rec["generation"]["projection"]
                        counts["projection"][rec["task_id"]] += 1
                if st:
                    counts["structure"].update(count_keys(m))
                line = json.dumps(ex, ensure_ascii=False, sort_keys=True) + "\n"
                f.write(line)
                h.update(line.encode())
                n += 1
                counts["task"][rec["task_id"]] += 1
                counts["rendering"][f"{rec['task_id']}:{m['rendering']}"] += 1
                counts["style"][m["core"]["style"]] += 1
                counts["core_origin"][m["core"]["origin"]] += 1
                counts["scheme"][(m.get("ids") or {}).get("scheme", "none")] += 1
                counts["wrapper"][m["layout"]["wrapper"]] += 1
                counts["core"][f"{rec['task_id']}:{m['core']['id']}"] += 1
                counts["redistribution"][redistribution_class(m.get("sources") or [])] += 1
                if m.get("demonstration"):
                    counts["demonstration"][rec["task_id"]] += 1
    manifest = {
        "examples": n, "records": len(records),
        "projected_records": sum(1 for r in records if r["generation"].get("projection")), "sha256": h.hexdigest(), "config": cfg, "allow_smoke": allow_smoke,
        "not_exported": dict(sorted(not_exported.items())),
        "balance": balanced,
        **({"target_overlap": target_overlap} if target_overlap else {}),
        "presentation_version": p.spec.version,
        "pools": {t: p.pool_version(t) for t in sorted({r["task_id"] for r in records})},
        "runs": [_run_info(d) for d in runs],
        "counts": {k: dict(sorted(v.items())) for k, v in counts.items()},
    }
    with open(out / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, sort_keys=True)
    return {k: manifest[k] for k in ("examples", "records", "sha256", "presentation_version")} | \
        {"skipped": manifest["counts"]["skipped"], "not_exported": manifest["not_exported"]}


def _run_info(d) -> dict:
    path = Path(d) / "run.json"
    if not path.exists():
        return {"dir": str(d)}
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    return {"dir": str(d), "name": (run.get("config") or {}).get("name"), "fingerprint": run.get("fingerprint")}
