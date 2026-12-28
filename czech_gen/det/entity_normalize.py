"""Normalization of named-entity mentions to their base form (#14 A): ext.entity_normalize.

A mention is the name exactly as written in the passage (verbatim, with its offsets); its
normalized form is the same name in the nominative (the citation form of the name). The
normalized form is not an identity: two people called Jan Novák have the same normalized name,
and linking a mention to an identity is ext.entity_link.

Route ud_gold (annotation): real passages of the UD Czech treebanks (consecutive usable
sentences of one document, text unchanged).

* A **mention** is a maximal run of tokens with a UD NameType feature separated by single spaces
  (PROPN, and ADJ inside names: Karlových Varech, Hradce Králové). Its type is osoba when every
  NameType value is Giv or Sur, místo when it is Geo only; other runs (Oth, Pro, Com, mixed
  values) are of unknown type, and nationality nouns (Nat) are not names here.
* A place run next to a place-name preposition (nad, pod, na, u, při) and another name token
  (Ústí nad Labem, Nové Město na Moravě), a given name alone followed by z/ze and a name (Jan z
  Rožmberka), or a run glued to a word by a hyphen is part of a longer name: not a mention, and
  a passage containing one is not used for the all_mentions mode (Petr Svoboda z Brna is two
  mentions).
* The **normalized form** is
  - the mention itself when every token is in the nominative (already normalized), else
  - the nominative attested for the same name elsewhere in the pool's UD documents: a run with
    the same lemmas, parts of speech, gender and number whose tokens are all nominative, with a
    single attested spelling (an all-capitals variant is ignored when another one exists), else
  - for a person (Giv / Sur tokens only), the concatenation of the tokens' attested nominatives
    (each token keyed by lemma, part of speech, NameType, gender and number, attested inside
    nominative person names), when every token has exactly one.
  Plural person mentions (bratři Čapkové) are never normalized. No lemma concatenation is ever
  used: UD lemmas of adjectival name parts (Karlův for Karlovy) and of women's surnames (Novák
  for Nováková) are not the name's nominative. A mention with no or several attested forms is
  unresolved: it is never selected, and a passage with an unresolved mention of a requested
  type is not used for the all_mentions mode.
  Every attested form is recorded as a `reference` source (document, offsets), and validation
  re-derives it from the annotation of that document.

Route synthetic (deterministic): passages of the case-diverse sentence templates of rename.py
(target and distractor people of the explicit declension table, with neutral fillers): every
mention has a known person, case and form; its normalized form is the table's nominative of the
same form (full name -> full name, surname after a title or in an address -> surname).

Modes: all_mentions lists every distinct mention of the requested types once, in order of first
occurrence, with its normalized form and type (an empty list when there is none: a passage with
names of another type only); given_mention normalizes one named mention (the instruction quotes
it). entity_type all = people and places.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .common import DetSampler, seed_of
from .morphology import _tokens_in, _usable
from .rename import (DISTRACTOR_KINDS, build_sentences, compose, distractor, draw_person, family_of, full,
                     surname, _weighted)

VERSION = "1"
LABELS = {"person": "osoba", "place": "místo"}
TYPE_OF_LABEL = {v: k for k, v in LABELS.items()}
FIELDS = {"text": {"type": "str", "verbatim": True, "label": "zmínka"},
          "normalizovano": {"type": "str", "label": "základní tvar"},
          "typ": {"type": "enum", "enum": ["osoba", "místo"]}}
MAX_MENTIONS = 8


# ----------------------------------------------------------------------------- UD name runs

def _nt(t: dict) -> set[str]:
    v = (t.get("feats") or {}).get("NameType")
    return set(v.split(",")) if v else set()


def name_runs(toks: list[dict], text: str) -> list[list[int]]:
    """Maximal runs of NameType tokens separated by single spaces."""
    out, cur = [], []
    for k, t in enumerate(toks):
        if _nt(t) and (not cur or text[toks[cur[-1]]["end"]:t["start"]] == " "):
            cur.append(k)
            continue
        if cur:
            out.append(cur)
        cur = [k] if _nt(t) else []
    if cur:
        out.append(cur)
    return out


def run_type(toks: list[dict], run: list[int]) -> str:
    """person | place | nationality | possessive | other. A run of adjectives only (Millova,
    Masarykova) is a possessive adjective derived from a name, not a mention; a person run is
    proper nouns only."""
    s = set().union(*(_nt(toks[k]) for k in run))
    if all(toks[k]["upos"] == "ADJ" for k in run):
        return "possessive"
    if s <= {"Giv", "Sur"}:
        return "person" if all(toks[k]["upos"] == "PROPN" for k in run) else "other"
    if s == {"Geo"}:
        return "place"
    if s == {"Nat"}:
        return "nationality"
    return "other"


def _f(t: dict, name: str) -> str | None:
    return (t.get("feats") or {}).get(name)


def run_key(toks: list[dict], run: list[int]) -> tuple:
    last = toks[run[-1]]
    return (tuple(toks[k]["lemma"] for k in run), tuple(toks[k]["upos"] for k in run),
            _f(last, "Gender"), _f(last, "Number"))


def token_key(t: dict) -> tuple:
    return (t["lemma"], t["upos"], _f(t, "NameType"), _f(t, "Gender"), _f(t, "Number"))


def is_nominative(toks: list[dict], run: list[int]) -> bool:
    return all(_f(toks[k], "Case") == "Nom" for k in run)


# prepositions inside place names (Ústí nad Labem, Nové Město na Moravě, Sedlec u Kutné Hory)
# and of predicates of personal names (Jan z Rožmberka)
PLACE_PREPS = {"nad", "pod", "na", "u", "při"}
PRED_PREPS = {"z", "ze"}


def part_of_longer(toks: list[dict], run: list[int], text: str) -> bool:
    """The run continues a longer name or is glued to a neighbouring word by a hyphen or letters:
    a place run next to a place-name preposition and another name token (Ústí | nad Labem), a
    given name alone followed by z/ze and a name (Jan | z Rožmberka)."""
    a, b = run[0], run[-1]
    ty = run_type(toks, run)
    nxt = toks[b + 1]["form"].lower() if b + 2 < len(toks) and toks[b + 1]["upos"] == "ADP" and _nt(toks[b + 2]) else None
    prv = toks[a - 1]["form"].lower() if a >= 2 and toks[a - 1]["upos"] == "ADP" and _nt(toks[a - 2]) else None
    if ty == "place" and (nxt in PLACE_PREPS or prv in PLACE_PREPS):
        return True
    if ty == "person" and nxt in PRED_PREPS and len(run) == 1 and _nt(toks[a]) == {"Giv"}:
        return True
    if prv in PRED_PREPS and ty == "place" and run_type(toks, [a - 2]) == "person" and _nt(toks[a - 2]) == {"Giv"}:
        return True
    s, e = toks[a]["start"], toks[b]["end"]
    before, after = text[s - 1:s], text[e:e + 1]
    return bool(re.match(r"[\w\-–]", before) or re.match(r"[\w\-–]", after))


def run_problem(toks: list[dict], run: list[int], text: str) -> str | None:
    if part_of_longer(toks, run, text):
        return "part of a longer name"
    if any(not _f(toks[k], "Case") or not _f(toks[k], "Number") for k in run):
        return "a token without case or number"
    if len({_f(toks[k], "Number") for k in run}) != 1:
        return "tokens of different number"
    if run_type(toks, run) == "person" and _f(toks[run[-1]], "Number") != "Sing":
        return "a plural person mention"
    return None


# ----------------------------------------------------------------------------- attested nominatives

_LEXICON: dict = {}


def _variants(forms: dict) -> list[str]:
    v = sorted(forms)
    if len(v) > 1:
        v = [f for f in v if not f.isupper()] or v
    return v


def lexicon(pool) -> dict:
    """Attested nominatives of the pool's UD documents: {"runs": run key -> {form: [doc, start,
    end]}, "tokens": token key -> {form: [doc, start, end]}} (first attestation of each spelling,
    documents in id order)."""
    key = id(pool)
    if key in _LEXICON and _LEXICON[key][0] is pool:        # the same object (ids can be reused)
        return _LEXICON[key][1]
    runs, tokens = {}, {}
    for doc in pool.docs():
        if doc.get("source") != "ud":
            continue
        for (a, b), sent in ud.sentences(doc) or []:
            if not _usable(sent) or not any(_nt(t) for t in sent["tokens"]):
                continue
            toks = _tokens_in(doc, (a, b))
            if not toks:
                continue
            text = doc["text"][a:b]
            for run in name_runs(toks, text):
                ty = run_type(toks, run)
                if ty not in LABELS or not is_nominative(toks, run) or run_problem(toks, run, text):
                    continue
                s, e = toks[run[0]]["start"], toks[run[-1]]["end"]
                runs.setdefault(run_key(toks, run), {}).setdefault(text[s:e], [doc["id"], a + s, a + e])
                if ty == "person":
                    for k in run:
                        t = toks[k]
                        tokens.setdefault(token_key(t), {}).setdefault(t["form"], [doc["id"], a + t["start"], a + t["end"]])
    _LEXICON[key] = (pool, {"runs": runs, "tokens": tokens})
    return _LEXICON[key][1]


def normalize_run(toks: list[dict], run: list[int], text: str, lex: dict) -> tuple[str | None, list, str]:
    """(normalized form, references [[doc, start, end]], how) or (None, [], reason)."""
    s, e = toks[run[0]]["start"], toks[run[-1]]["end"]
    if is_nominative(toks, run):
        return text[s:e], [], "nominative"
    forms = lex["runs"].get(run_key(toks, run)) or {}
    v = _variants(forms)
    if len(v) == 1:
        return v[0], [forms[v[0]]], "attested"
    if len(v) > 1:
        return None, [], "several attested nominatives"
    if run_type(toks, run) != "person":
        return None, [], "no attested nominative"
    parts, refs = [], []
    for k in run:
        tf = lex["tokens"].get(token_key(toks[k])) or {}
        tv = _variants(tf)
        if len(tv) != 1:
            return None, [], f"no single attested nominative of {toks[k]['form']!r}"
        parts.append(tv[0])
        refs.append(tf[tv[0]])
    return " ".join(parts), refs, "attested_tokens"


def analyze_passage(toks: list[dict], text: str, lex: dict) -> dict:
    """Every name run of the passage: [{start, end, text, type, normalized, refs, how, problem}]
    and whether the passage's annotation is complete enough for listing all mentions."""
    out = []
    for run in name_runs(toks, text):
        s, e = toks[run[0]]["start"], toks[run[-1]]["end"]
        ty = run_type(toks, run)
        m = {"start": s, "end": e, "text": text[s:e], "type": ty, "normalized": None, "refs": [], "how": None,
             "problem": None, "key": list(map(list, run_key(toks, run)[:2])) + list(run_key(toks, run)[2:])}
        if ty in LABELS:
            m["problem"] = run_problem(toks, run, text)
            if m["problem"] is None:
                norm, refs, how = normalize_run(toks, run, text, lex)
                if norm is None:
                    m["problem"] = how
                else:
                    m.update(normalized=norm, refs=refs, how=how)
        out.append(m)
    bare = any(t["upos"] == "PROPN" and not _nt(t) for t in toks)
    return {"mentions": out, "complete": not bare and not any(m["type"] == "other" for m in out)}


def requested(entity_type: str) -> set[str]:
    return set(LABELS) if entity_type == "all" else {entity_type}


def records_of(mentions: list[dict], types: set[str]) -> list[dict] | None:
    """Distinct mentions of the requested types in order of first occurrence (None if a mention
    of a requested type is unresolved or one surface string has two readings)."""
    seen: dict = {}
    for m in mentions:
        if m["type"] not in types:
            continue
        if m["normalized"] is None:
            return None
        prev = seen.get(m["text"])
        if prev is not None and (prev["normalized"], prev["type"]) != (m["normalized"], m["type"]):
            return None
        seen.setdefault(m["text"], m)
    return list(seen.values())


def _surface_repeats_outside(text: str, m: dict, mentions: list[dict]) -> bool:
    """The surface string also occurs where it is not a mention of the same reading."""
    spans = {(x["start"], x["end"]) for x in mentions if x["text"] == m["text"] and x["normalized"] == m["normalized"]
             and x["type"] == m["type"]}
    for k in re.finditer(r"(?<!\w)" + re.escape(m["text"]) + r"(?!\w)", text):
        if (k.start(), k.end()) not in spans:
            return True
    return False


# ----------------------------------------------------------------------------- target

def target_of(text: str, recs: list[dict]) -> dict:
    out, spans = [], []
    for i, m in enumerate(recs):
        out.append({"text": m["text"], "normalizovano": m["normalized"], "typ": LABELS[m["type"]]})
        spans.append({"record": i, "field": "text", "start": m["start"], "end": m["end"]})
    return {"fields": FIELDS, "records": out, "value_spans": spans, "as_list": True}


def _recipe(inst: dict) -> dict:
    d = next((d for d in inst.get("derived") or [] if d.get("field") in ("text", "mention")
              and (d.get("params") or {}).get("recipe")), None)
    if d is None:
        raise Reject("the instance has no recorded entity-normalization recipe")
    return d["params"]["recipe"]


class _Base(DetSampler):
    version = VERSION
    SUPPORTED = {"mode": ("all_mentions", "given_mention"), "entity_type": ("all", "person", "place")}

    def _params(self, ctx, task, spec, doc, rng):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        if "mode" not in (spec.get("parameters") or {}):
            params["mode"] = "given_mention" if rng.random() < spec.get("given_share", 0.35) else "all_mentions"
        return params


class UdEntityMentions(_Base):
    """ext.entity_normalize, route ud_gold: consecutive usable sentences of one UD document."""
    name = "ud_entity_mentions"

    def make(self, ctx, task, spec, doc, stratum):
        sents = ud.sentences(doc)
        if not sents or doc.get("genre") == "spoken":
            return None
        named = [_usable(s) and any(_nt(t) for t in s["tokens"]) for _, s in sents]
        if not any(named):
            return None
        rng = ctx.rng(task["id"], "entnorm", doc["id"])
        params = self._params(ctx, task, spec, doc, rng)
        if params is None:
            return None
        lex = lexicon(ctx.pool)
        lo, hi = spec["length_words"]
        counts = [sum(1 for t in s["tokens"] if t["upos"] != "PUNCT") if _usable(s) else None for _, s in sents]
        cands = []
        for k in range(len(sents)):
            nw, has = 0, False
            for j in range(k, min(len(sents), k + 12)):
                if counts[j] is None:
                    break
                nw += counts[j]
                has = has or named[j]
                if nw > hi:
                    break
                if nw >= lo and has:
                    cands.append((sents[k][0][0], sents[j][0][1]))
        rng.shuffle(cands)
        no_match = params["mode"] == "all_mentions" and rng.random() < spec.get("no_match_share", 0.1)
        for span in cands[:8]:
            toks = _tokens_in(doc, span)
            if not toks:
                continue
            inst = self._make(ctx, task, spec, doc, stratum, span, toks, lex, params, rng, no_match)
            if inst:
                return inst
        return None

    def _make(self, ctx, task, spec, doc, stratum, span, toks, lex, params, rng, no_match):
        text = doc["text"][span[0]:span[1]]
        a = analyze_passage(toks, text, lex)
        ms = a["mentions"]
        params = dict(params)
        if params["mode"] == "all_mentions":
            if not a["complete"] or any(m["type"] in LABELS and m["problem"] == "part of a longer name" for m in ms):
                return None
            present = {m["type"] for m in ms if m["type"] in LABELS}
            if "entity_type" not in (spec.get("parameters") or {}):
                if no_match:
                    absent = [t for t in LABELS if t not in present]
                    if not absent or not present:
                        return None
                    params["entity_type"] = rng.choice(absent)
                else:
                    params["entity_type"] = rng.choice(["all", "all"] + sorted(present)) if present else "all"
            types = requested(params["entity_type"])
            recs = records_of(ms, types)
            if recs is None or len(recs) > MAX_MENTIONS:
                return None
            if not recs and not any(m["type"] in LABELS for m in ms):
                return None                      # an empty answer needs names of another type
            if recs and not any(m["how"] != "nominative" for m in recs) and rng.random() < 0.7:
                return None                      # mostly passages with something to normalize
            mention = None
        else:
            pool = [m for m in ms if m["type"] in LABELS and m["normalized"] is not None
                    and not _surface_repeats_outside(text, m, ms)]
            if "entity_type" in (spec.get("parameters") or {}) and params["entity_type"] != "all":
                pool = [m for m in pool if m["type"] == params["entity_type"]]
            if not pool:
                return None
            inflected = [m for m in pool if m["how"] != "nominative"]
            if inflected and rng.random() >= spec.get("nominative_share", 0.15):
                pool = inflected
            mention = rng.choice(pool)
            if "entity_type" not in (spec.get("parameters") or {}):
                params["entity_type"] = mention["type"]
            recs = [mention]
        if len(words(text)) > spec.get("max_words", 320):
            return None
        refs = {tuple(r) for m in recs for r in m["refs"]}
        sources = [source_ref(doc, span, "main", "text")]
        for i, (d, s, e) in enumerate(sorted(refs)):
            sources.append(source_ref(ctx.pool.get(d), (s, e), "reference", f"reference.{i}"))
        inp, derived = {"text": text}, []
        if mention is not None:
            inp["mention"] = mention["text"]
            recipe = {"rule": f"{self.name}-{self.version}", "route": "ud_gold",
                      "mention": [mention["start"], mention["end"]]}
            derived = [{"field": "mention", "kind": "given", "params": {"recipe": recipe},
                        "rule": "a name mention of the passage, verbatim (UD NameType run)"}]
        params["n_mentions"] = len(recs)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def ud_records(pool, inst: dict) -> list[dict]:
    """The target mentions of a ud_gold instance, re-derived from the UD annotation of the
    passage and the pool's attested nominatives (Reject if they cannot be)."""
    main = next(s for s in inst["sources"] if s["role"] == "main")
    doc = pool.get(main["doc_id"])
    toks = _tokens_in(doc, (main["start"], main["end"]))
    if toks is None:
        raise Reject("the passage has no usable UD annotation")
    text, par = inst["input"]["text"], inst["parameters"]
    a = analyze_passage(toks, text, lexicon(pool))
    if par.get("mode") == "all_mentions":
        if not a["complete"]:
            raise Reject("the passage has names of unknown type")
        recs = records_of(a["mentions"], requested(par.get("entity_type", "all")))
        if recs is None:
            raise Reject("a requested mention is unresolved or has two readings")
        return recs
    r = _recipe(inst)
    m = next((m for m in a["mentions"] if [m["start"], m["end"]] == r["mention"]), None)
    if m is None or m["normalized"] is None or m["type"] not in LABELS:
        raise Reject("the quoted mention is not a resolved name mention of the annotation")
    if inst["input"].get("mention") != m["text"]:
        raise Reject("the quoted mention is not the recorded span")
    if _surface_repeats_outside(text, m, a["mentions"]):
        raise Reject("the quoted mention also occurs with another reading")
    return [m]


class UdEntityNormalize(LocalGenerator):
    """records: the mentions (verbatim, anchored) with their nominatives from the UD annotation
    (route ud_gold); the target is re-derived from the annotation, and every attested nominative
    is a reference source of the record."""
    name = "ud_entity_normalize"
    version = VERSION
    method = "annotation"
    tools = {"annotation": "UD Czech treebanks (NameType, Case, Number, Gender, lemmas)"}

    def target(self, instance):
        return target_of(instance["input"]["text"], ud_records(self.pool, instance))

    def validate(self, rec, target):
        try:
            recs = ud_records(self.pool, rec)
        except Reject as e:
            return [str(e)]
        p = []
        refs = {tuple(r) for m in recs for r in m["refs"]}
        have = {(s["doc_id"], s["start"], s["end"]) for s in rec["sources"] if s["role"] == "reference"}
        if refs != have:
            p.append("the reference sources are not the attested nominatives")
        for m in recs:
            for d, s, e in m["refs"]:
                if self.pool.get(d)["text"][s:e] not in (m["normalized"], *m["normalized"].split(" ")):
                    p.append(f"the reference {d}:{s} is not the normalized form")
        if int(rec["parameters"].get("n_mentions", -1)) != len(recs):
            p.append("n_mentions differs from the records")
        return p + check_target(rec["input"]["text"], target)


def check_target(text: str, target: dict) -> list[str]:
    p = []
    for vs in target.get("value_spans") or []:
        rec = target["records"][vs["record"]]
        if text[vs["start"]:vs["end"]] != rec["text"]:
            p.append(f"value span of {rec['text']!r} is not the source text")
    for rec in target.get("records") or []:
        if not rec.get("normalizovano"):
            p.append(f"{rec.get('text')!r} has no normalized form")
        if rec.get("typ") not in TYPE_OF_LABEL:
            p.append(f"unknown type {rec.get('typ')!r}")
    texts = [r.get("text") for r in target.get("records") or []]
    if len(set(texts)) != len(texts):
        p.append("a mention is listed twice")
    return p


# ----------------------------------------------------------------------------- synthetic route

class SyntheticEntityMentions(_Base):
    """ext.entity_normalize, route synthetic: template sentences about 1-4 people of the explicit
    declension table (rename.py) with neutral fillers; the sampled document is only the sampling
    unit."""
    name = "synthetic_entity_mentions"
    SUPPORTED = {"mode": ("all_mentions", "given_mention"), "entity_type": ("all", "person")}

    def make(self, ctx, task, spec, doc, stratum):
        rng = ctx.rng(task["id"], "entnorm-syn", doc["id"])
        params = self._params(ctx, task, spec, doc, rng)
        if params is None:
            return None
        params.setdefault("entity_type", "person")
        if params["entity_type"] not in ("all", "person"):
            return None
        female = rng.random() < 0.5
        target = draw_person(rng, female, set())
        people, used = [target], {family_of(target["last"])}
        for _ in range(int(_weighted(rng, {0: 1, 1: 3, 2: 2, 3: 1}))):
            d = distractor(rng.choice(DISTRACTOR_KINDS), target, rng, used)
            if d is None or any(d["first"] == q["first"] and d["last"] == q["last"] for q in people):
                continue
            used.add(family_of(d["last"]))
            people.append(d)
        n = rng.randint(1, 4)
        style = rng.choice(("full_name", "full_and_surname"))
        sents = build_sentences(rng, people, n, style, spec)
        if not sents:
            return None
        text, mentions = compose(sents, rng, fillers=True)
        recs = _synthetic_records(text, people, mentions)
        if recs is None:
            return None
        if params["mode"] == "given_mention":
            cands = [m for m in recs if m["case"] != "nom"] or recs
            pick = rng.choice(cands)
            if text.count(pick["text"]) != sum(1 for i, c, f, a, b in mentions if text[a:b] == pick["text"]):
                return None
            chosen = [pick]
        else:
            chosen = recs
        if len(chosen) > MAX_MENTIONS:
            return None
        recipe = {"rule": f"{self.name}-{self.version}", "route": "synthetic",
                  "people": [{k: q[k] for k in ("first", "last", "female")} for q in people],
                  "mentions": sorted(mentions, key=lambda m: m[3]),
                  "chosen": [[m["start"], m["end"]] for m in chosen]}
        params["n_mentions"] = len(chosen)
        sp = ctx.pool.get(doc["id"])["text"]
        anchor = (0, min(len(sp), 200))
        inp = {"text": text}
        derived = [{"field": "text", "kind": "generated", "method": "deterministic", "generator": self.name,
                    "generator_version": self.version, "from": ["sampling_unit"],
                    "rule": "sentence templates about people of the explicit declension table with neutral "
                            "fillers; the sampled document is only the sampling unit",
                    "params": {"recipe": recipe, "seed": seed_of(ctx, task["id"], doc["id"])}}]
        if params["mode"] == "given_mention":
            inp["mention"] = chosen[0]["text"]
            derived.append({"field": "mention", "kind": "given", "rule": "a mention of the passage, verbatim"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, anchor, "context", "sampling_unit")],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _synthetic_records(text: str, people: list[dict], mentions: list) -> list[dict] | None:
    seen: dict = {}
    for i, case, form, a, b in sorted(mentions, key=lambda m: m[3]):
        q = people[i]
        norm = full(q, "nom") if form == "full" else surname(q, "nom")
        m = {"start": a, "end": b, "text": text[a:b], "type": "person", "normalized": norm, "case": case}
        prev = seen.get(m["text"])
        if prev is not None and prev["normalized"] != norm:
            return None
        seen.setdefault(m["text"], m)
    return list(seen.values())


class SyntheticEntityNormalize(LocalGenerator):
    """records: the template mentions with the declension table's nominative (route synthetic)."""
    name = "synthetic_entity_normalize"
    version = VERSION
    method = "deterministic"
    route = "synthetic"
    tools = {"declension": "czech_gen.det.rename (explicit declension table of regular Czech names)"}

    def target(self, instance):
        r = _recipe(instance)
        if r.get("route") != "synthetic":
            raise Reject("not a synthetic recipe")
        text = instance["input"]["text"]
        recs = _synthetic_records(text, r["people"], r["mentions"])
        if recs is None:
            raise Reject("a surface form with two normalizations")
        chosen = {tuple(x) for x in r["chosen"]}
        return target_of(text, [m for m in recs if (m["start"], m["end"]) in chosen])

    def validate(self, rec, target):
        try:
            r = _recipe(rec)
        except Reject as e:
            return [str(e)]
        text, p = rec["input"]["text"], []
        for i, case, form, a, b in r["mentions"]:
            q = r["people"][i]
            want = full(q, case) if form == "full" else surname(q, case)
            if text[a:b] != want:
                p.append(f"mention {text[a:b]!r} is not the {case} {form} form of person {i}")
        if rec["parameters"].get("mode") == "given_mention":
            if len(r["chosen"]) != 1 or rec["input"].get("mention") != text[r["chosen"][0][0]:r["chosen"][0][1]]:
                p.append("given_mention needs exactly the quoted mention")
        elif len(r["chosen"]) != len({text[a:b] for _i, _c, _f, a, b in r["mentions"]}):
            p.append("all_mentions must list every distinct mention")
        return p + check_target(text, target)


SAMPLERS = [UdEntityMentions(), SyntheticEntityMentions()]
GENERATORS = [UdEntityNormalize, SyntheticEntityNormalize]
TASKS = {"ext.entity_normalize": ("ud_entity_mentions", "ud_entity_normalize")}
