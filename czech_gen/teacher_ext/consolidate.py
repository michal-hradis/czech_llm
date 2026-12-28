"""sem.consolidate, route retrieved (#14 C): consolidating what real passages of different
documents say about one person, with the teacher.

The synthetic route (det/consolidate.py) knows every fact of its bundles; here the bundle is
real text and the consolidation is the teacher's, checked conservatively in code.

Bundle (`wiki_entity_bundle`, built from the pool's Wikipedia articles):

* the **subject**: a person article of the pool (entity_link.index: a 2-4 word capitalized title
  whose first sentence gives life dates). Its lead (the first sentences, 15-90 words) is one
  source (role main). Names that are the title of several pool articles (entity_link's
  same_title groups: Jiří Burian (politik) / (hudebník)) are not used: their mentions elsewhere
  cannot be told apart. Leads with dates before the common era are not used (the date format).
* **mentions**: windows (one paragraph, 20-100 words around the mention) of 1-3 *other*
  documents of other split components that name the subject's full title (multihop.title_mentions:
  the title's words, inflected, consecutive, capitalized mid-sentence; a link recovered from the
  text, role candidate). At least one window has a field cue (a year, or narodil/zemřel/rodák...)
  so that consolidation has something to merge; the others may name the person without any field.
  A full-name match is no proof of identity: the teacher is told that a source may be about
  someone else with the same name, and such a source is simply not cited.
* a **distractor** (`distractor_share`, default 0.4): the lead of a pool article about another
  person with the same surname (entity_link's same_surname group; role distractor).

The fields are fixed: datum narození, místo narození, datum úmrtí, místo úmrtí, povolání.

The teacher (`consolidate_teacher`, prompt consolidate-retrieved-2) returns one record per field
value with the sources and an exact quote per source. The target has the synthetic route's
format (údaj, hodnota, zdroje, stav: shoda / jeden zdroj / rozpor / neuvedeno, in schema order)
plus `evidence`: the quotes as {údaj, hodnota, source_id, start, end, text}, the located-quote
representation of the #35 grounded answers and the #36 claim verifier. Checks (Reject and
retry with the problem, unless said otherwise):

* every field is answered; údaj, stav and ids are known; null exactly for neuvedeno, which has no
  sources; one record per field unless rozpor, which has 2+ records with disjoint sources;
  povolání is never rozpor (shoda / jeden zdroj follow from the number of sources and are set in
  code, with a note when the teacher's differs);
* every cited source has a quote located in that source (anchor.find), at most one sentence;
* dates are YYYY, YYYY-MM or YYYY-MM-DD, optionally "asi " (asi, kolem, cca in the source); every
  quote contains the year, and a full date's day number is in one of its quotes; rozpor values
  of a date are incompatible (1874 and 1874-03-12 agree); a death year before the birth year is
  refused;
* a place value's words (3+ letters) are, inflected, in each of its quotes; an occupation has at
  most 12 words (the prompt asks for 10) and a word shared with a quote;
* Skip (never a retry, which would leak the construction): a distractor source is cited; the
  subject's lead gives a birth year ("(* 1874", "(1874–1950)") and the answer has no birth date
  with that year, the same for the death year; a rozpor that involves the subject's own lead (in
  the trial such "conflicts" were mostly another person of the same name, Oldřich Černý * 1946 /
  * 1901). A rozpor among the other sources only is kept.

What is not checked: that a mention window is about the subject (the teacher's judgement), that
an uncited source really gives none of the fields, and that a value is the best normalization.
Agreement among real Wikipedia articles is common and conflicts are rare, so this route mostly
teaches agreement, complementary fields and ignoring same-name sources; the synthetic route
covers conflicts systematically.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..anchor import find
from ..answers import parse_json
from ..det import entity_link as el
from ..det.common import DetSampler
from ..det.consolidate import ID_STYLES, STATES, TARGET_FIELDS
from ..interfaces import Reject, Skip, TeacherGenerator
from ..rag.multihop import _same_word, lead_span, title_index, title_mentions, window_around
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill

VERSION = "1"
FIELDS = ["datum narození", "místo narození", "datum úmrtí", "místo úmrtí", "povolání"]
DATE_FIELDS = {"datum narození", "datum úmrtí"}
PLACE_FIELDS = {"místo narození", "místo úmrtí"}
CUE = re.compile(r"(?<!\d)1[0-9]{3}|20[0-2][0-9](?!\d)|\b(?:narodil|narozen|rodák|rodem|zemřel|zesnul|skonal|"
                 r"pohřben)\w*", re.I)
BCE = re.compile(r"př\.\s*n\.\s*l\.|před naším letopočtem")
DATE = re.compile(r"^(asi )?(\d{3,4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_INDEX: dict = {}


def mention_index(pool, sources: tuple[str, ...]) -> dict:
    """{person doc id: [(doc id, start, end), ...]}: mentions of the pool's person article
    titles (entity_link.index people) in documents of `sources`, other components only."""
    key = (id(pool), sources)
    if key in _INDEX and _INDEX[key][0] is pool:
        return _INDEX[key][1]
    idx = el.index(pool)
    tix = title_index({d: idx["articles"][d]["title"] for d in idx["people"]})
    out: dict = {}
    for doc in pool.docs():
        if doc.get("source") not in sources:
            continue
        for a, b, d in title_mentions(doc["text"], tix):
            if d != doc["id"] and d in pool and pool.get(d)["component"] != doc["component"]:
                out.setdefault(d, []).append((doc["id"], a, b))
    _INDEX[key] = (pool, out)
    return out


def prose(text: str) -> bool:
    """A window of running text, not a flattened list or table (Dílo  Šest dnů Kondora (1974) ...,
    bibliographies): no table bars, double spaces or line breaks, at most a fifth of the words
    numbers and at least half lower-case words."""
    ws = words(text)
    if not ws or "|" in text or "  " in text or "\n" in text:
        return False
    return sum(w.isdigit() for w in ws) <= len(ws) / 5 and sum(w.islower() for w in ws) >= len(ws) / 2


def same_title_ids(idx: dict) -> set[str]:
    return {d for k, v in idx["groups"].items() if k[0] == "same_title" for d in v}


class WikiEntityBundle(DetSampler):
    """sem.consolidate, route retrieved: a person article's lead, windows of other documents
    naming the person, and optionally the lead of another person with the same surname."""
    name = "wiki_entity_bundle"
    version = VERSION
    SUPPORTED = {"entity_kind": ("person",), "source_format": ("passages",), "entity_present": (True,)}

    def make(self, ctx, task, spec, doc, stratum):
        idx = el.index(ctx.pool)
        if doc["id"] not in idx["people"] or doc["id"] in same_title_ids(idx):
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        sp = lead_span(doc["text"], tuple(spec.get("lead_words", (15, 90))))
        if sp is None or BCE.search(doc["text"][sp[0]:sp[1]]):
            return None
        ment = mention_index(ctx.pool, tuple(spec.get("mention_sources", ("wikipedia",))))
        rng = ctx.rng(task["id"], "bundle", doc["id"])
        ww = tuple(spec.get("window_words", (20, 100)))
        windows, seen = [], {doc["component"]}
        hits = list(ment.get(doc["id"]) or [])
        rng.shuffle(hits)
        for did, a, b in hits:
            other = ctx.pool.get(did)
            if other["component"] in seen:
                continue                       # one window per document (and component)
            w = window_around(other["text"], a, b, ww)
            if w is None or not prose(other["text"][w[0]:w[1]]):
                continue
            seen.add(other["component"])
            windows.append((other, w, bool(CUE.search(other["text"][w[0]:w[1]]))))
        if not any(c for _, _, c in windows):
            return None
        windows.sort(key=lambda x: not x[2])          # a window with a field cue first
        n_win = min(len(windows), rng.choice([1, 2, 2, 3]))
        chosen = windows[:n_win]
        dist = None
        if rng.random() < spec.get("distractor_share", 0.4):
            sur = idx["articles"][doc["id"]]["base"].split()[-1]
            given = idx["articles"][doc["id"]]["base"].split()[0]
            peers = [d for d in idx["groups"].get(("same_surname", sur), [])
                     if d != doc["id"] and idx["articles"][d]["base"].split()[0] != given
                     and ctx.pool.get(d)["component"] not in seen]
            if peers:
                pd = ctx.pool.get(peers[int(rng.random() * len(peers))])
                psp = lead_span(pd["text"], tuple(spec.get("lead_words", (15, 90))))
                if psp is not None:
                    dist = (pd, psp)
        items = [(doc, sp, "main")] + [(o, w, "candidate") for o, w, _ in chosen]
        if dist:
            items.append((dist[0], dist[1], "distractor"))
        rng.shuffle(items)
        style = rng.choice(sorted(ID_STYLES))
        texts, sources = {}, []
        for k, (d, (a, b), role) in enumerate(items):
            sid = ID_STYLES[style](k)
            texts[sid] = d["text"][a:b]
            sources.append(source_ref(d, (a, b), role, f"sources.{sid}"))
        lo, hi = spec["length_words"]
        if not lo <= sum(len(words(t)) for t in texts.values()) <= hi:
            return None
        params.update({"entity_kind": "person", "source_format": "passages", "entity_present": True,
                       "n_sources": len(texts), "distractor": dist is not None})
        params.pop("conflicts", None)          # the teacher's answer, not a construction
        inp = {"entity": idx["articles"][doc["id"]]["base"], "fields": ", ".join(FIELDS), "sources": texts}
        derived = [{"field": "entity", "kind": "given",
                    "rule": "the title of the subject's Wikipedia article without a qualifier (nominative)"},
                   {"field": "fields", "kind": "given", "rule": "the person fields of the retrieved route"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "route": "retrieved", "subject": doc["id"],
                                     "cue_windows": sum(1 for _, _, c in chosen if c)},
                             derived=derived)


# ============================================================================ the teacher

CONSOLIDATE_PROMPT = """Below are numbered Czech sources: short passages from different documents. Merge
what they say about the person {entity} into one record per field. Fields: {fields}.

- Use only what the sources state, never outside knowledge.
- A source may be about another person with the same or a similar name (judge by the first name,
  dates, places, occupation, generation): never use it. A source whose dates or places do not fit
  the other sources is more likely about another person of the same name than a conflict. A
  source that names the person but gives none of the fields is simply not cited.
- For every value list every source that states it, each with an exact quote copied character
  for character from that source (the shortest part that states the value, at most one sentence).
- Values: dates as YYYY-MM-DD, or YYYY-MM or YYYY when the sources give only the month or the
  year, with "asi " before an approximate date (asi, kolem, cca); places: the name of the town or
  village in the nominative (without the country or region); occupation: a short phrase in the
  nominative, at most 10 words, as the sources describe the person.
- Sources agree when they give the same value, also in other words or less precisely (1874 and
  12. března 1874 agree): give the most precise value and cite all of them.
- When sources give incompatible values of a date or a place (another year, another town), give
  each value as a separate record with its own sources and the status "rozpor"; do not choose
  between them. The occupation is never "rozpor": give what the sources say in one value.
- "stav": "shoda" (two or more sources give the value), "jeden zdroj" (one source), "rozpor"
  (see above) or "neuvedeno" (no source gives the field: "hodnota": null, "zdroje": []).

SOURCES:
{sources}

JSON: {"records": [{"údaj": "datum narození", "hodnota": "...", "stav": "...", "zdroje": [{"zdroj": "<id>", "citace": "..."}]}]}"""


def date_parts(v: str):
    m = DATE.match(v or "")
    return None if not m else (m.group(2), m.group(3), m.group(4))


def compatible(a: str, b: str) -> bool:
    """Two dates of which one refines the other (1874, 1874-03, 1874-03-12)."""
    pa, pb = date_parts(a), date_parts(b)
    if pa is None or pb is None:
        return a == b
    return all(x == y for x, y in zip(pa, pb) if x is not None and y is not None)


def _stem_in(word: str, text: str) -> bool:
    """`word` (a place-name word), inflected, is a word of `text`: multihop._same_word, or a
    shared prefix of all but the last 2-3 letters (Praha / Praze, Brno / Brně)."""
    w = word.casefold().replace("ů", "o")
    k = min(len(w) - 1, max(3, len(w) - 3))
    return any(_same_word(word, t) or t.casefold().replace("ů", "o").startswith(w[:k])
               for t in words(text) if t[:1].isalpha())


def lead_years(lead: str) -> tuple[str | None, str | None]:
    """The birth and death years a Wikipedia lead states in its parenthesis: "(* 12. března 1874
    Plzeň – † 1950 Praha)", "(1874–1950)", "(* 1972)"."""
    m = re.search(r"\(([^()]{0,160})\)", lead)
    if not m:
        return None, None
    par = m.group(1)
    years = re.findall(r"(?<!\d)(\d{3,4})(?!\d)", par)
    if not years or re.search(r"asi|kolem|cca|\?|po |před ", par):
        return None, None
    if "*" in par and "†" not in par and "–" not in par and "-" not in par:
        return years[0], None
    if "†" in par and "*" not in par:
        return None, years[-1]
    if len(years) >= 2:
        return years[0], years[-1]
    return None, None


class ConsolidateTeacher(TeacherGenerator):
    """sem.consolidate, route retrieved: the teacher's consolidation of real passages with
    located quotes (module docstring)."""
    name = "consolidate_teacher"
    version = VERSION
    prompt_version = "consolidate-retrieved-2"
    route = "retrieved"
    max_output_tokens = 1200
    checks = ("every field answered; known údaj, stav and source ids; null exactly for neuvedeno, without sources; "
              "rozpor 2+ records with disjoint sources; povolání never rozpor; shoda / jeden zdroj set from the count",
              "every cited source has a quote located in it (at most one sentence)",
              "dates YYYY[-MM[-DD]] (optionally asi): the year in every quote, a full date's day in one; rozpor dates "
              "incompatible; death not before birth",
              "place words (inflected) in every quote; occupation at most 12 words sharing a word with a quote",
              "skipped: a distractor source cited; a birth or death year of the subject's lead missing; a rozpor "
              "involving the subject's lead")
    limitations = ("whether a mention window is about the subject is the teacher's judgement (a same-name match "
                   "is no identity)",
                   "an uncited source is not checked to give none of the fields",
                   "real conflicts are rare among Wikipedia articles; the synthetic route covers conflicts")

    def prompt_template(self):
        return CONSOLIDATE_PROMPT

    def request(self, inst):
        srcs = "\n\n".join(f"[{k}] {v}" for k, v in inst["input"]["sources"].items())
        prompt = fill(CONSOLIDATE_PROMPT, entity=inst["input"]["entity"], fields=inst["input"]["fields"], sources=srcs)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        rows = d.get("records") if isinstance(d, dict) else d
        if not isinstance(rows, list):
            raise Reject('the answer must be {"records": [...]}')
        srcs = inst["input"]["sources"]
        ids = list(srcs)
        problems, out, evidence, answered = [], [], [], set()
        for r in rows:
            if not isinstance(r, dict):
                problems.append("every record must be an object")
                continue
            f, v, st = r.get("údaj"), r.get("hodnota"), r.get("stav")
            if f not in FIELDS:
                problems.append(f"unknown field {f!r} (fields: {', '.join(FIELDS)})")
                continue
            answered.add(f)
            if st not in STATES:
                problems.append(f"{f}: unknown stav {st!r}")
                continue
            if isinstance(v, str):
                v = " ".join(v.split()) or None
            elif v is not None:
                v = str(v)
            cited, quotes, bad_quote = [], {}, False
            for z in r.get("zdroje") or []:
                if not isinstance(z, dict) or not isinstance(z.get("citace"), str):
                    problems.append(f'{f}: every source needs "zdroj" and "citace"')
                    continue
                sid = str(z.get("zdroj", "")).strip().strip("[]")
                if sid not in srcs:
                    problems.append(f"{f}: {sid!r} is not a source id")
                    continue
                q = z["citace"].strip().strip('„“"').strip()
                hits = find(srcs[sid], q) if q else []
                if not hits:
                    problems.append(f"{f}: the quote {q[:60]!r} is not in source {sid}: copy it exactly")
                    bad_quote = True
                    continue
                a, b = hits[0]
                if len(words(q)) > 60:
                    problems.append(f"{f}: the quote {q[:40]!r} is too long: quote one sentence at most")
                    bad_quote = True
                    continue
                if sid not in cited:
                    cited.append(sid)
                    quotes[sid] = (a, b)
            if (v is None) != (st == "neuvedeno") or (st == "neuvedeno" and r.get("zdroje")):
                problems.append(f"{f}: neuvedeno exactly when there is no value and no source")
                continue
            if bad_quote:
                continue
            if st != "neuvedeno" and not cited:
                problems.append(f"{f}: a value needs its sources with quotes (or neuvedeno)")
                continue
            if st in ("shoda", "jeden zdroj"):         # follows from the number of sources
                want = "shoda" if len(cited) > 1 else "jeden zdroj"
                if want != st:
                    self.note(f"stav {st} of {f} set to {want} (sources: {len(cited)})")
                    st = want
            problems += self._value_problems(f, v, [srcs[s][a:b] for s, (a, b) in quotes.items()])
            out.append({"údaj": f, "hodnota": v, "zdroje": sorted(cited, key=ids.index), "stav": st})
            evidence += [{"údaj": f, "hodnota": v, "source_id": s, "start": a, "end": b, "text": srcs[s][a:b]}
                         for s, (a, b) in quotes.items()]
        problems += self._field_problems(out, answered)
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        self._skips(inst, out)
        order = {f: i for i, f in enumerate(FIELDS)}
        out.sort(key=lambda x: (order[x["údaj"]], min((ids.index(s) for s in x["zdroje"]), default=0)))
        evidence.sort(key=lambda e: (order[e["údaj"]], ids.index(e["source_id"]), e["start"]))
        n_conf = len({x["údaj"] for x in out if x["stav"] == "rozpor"})
        if n_conf:
            self.note(f"diagnostic: {n_conf} field(s) in conflict")
        return {"fields": TARGET_FIELDS, "records": out, "as_list": True, "evidence": evidence}

    @staticmethod
    def _value_problems(f: str, v: str | None, quotes: list[str]) -> list[str]:
        if v is None:
            return []
        p = []
        if f in DATE_FIELDS:
            parts = date_parts(v)
            if parts is None:
                return [f"{f}: {v!r} is not YYYY, YYYY-MM or YYYY-MM-DD (optionally with asi)"]
            y, _, day = parts
            if any(not re.search(rf"(?<!\d){y}(?!\d)", q) for q in quotes):
                p.append(f"{f}: the year {y} is not in every quote of {v!r}")
            if day and not any(re.search(rf"(?<!\d)0?{int(day)}\.", q) for q in quotes):
                p.append(f"{f}: the day of {v!r} is in no quote: give only what the sources say")
        elif f in PLACE_FIELDS:
            ws = [w for w in words(v) if w[:1].isalpha() and len(w) >= 3]
            if not ws or len(words(v)) > 5:
                p.append(f"{f}: {v!r} is not a town or village name")
            elif any(not all(_stem_in(w, q) for w in ws) for q in quotes):
                p.append(f"{f}: {v!r} is not in every quote cited for it")
        else:
            if len(words(v)) > 12:
                p.append(f"{f}: at most 10 words")
            elif not any(len(w) >= 4 and any(_stem_in(w, q) for q in quotes) for w in words(v)):
                p.append(f"{f}: {v!r} shares no word with its quotes")
        return p

    @staticmethod
    def _field_problems(out: list[dict], answered: set) -> list[str]:
        p = []
        by: dict = {}
        for x in out:
            by.setdefault(x["údaj"], []).append(x)
        for f in FIELDS:
            xs = by.get(f)
            if not xs:
                if f not in answered:
                    p.append(f"the field {f} is missing (neuvedeno when no source gives it)")
            elif len(xs) > 1 or xs[0]["stav"] == "rozpor":
                if f == "povolání":
                    p.append("povolání is never rozpor: one record")
                elif len(xs) < 2 or any(x["stav"] != "rozpor" for x in xs):
                    p.append(f"{f}: several values are rozpor, one record per value, and rozpor needs 2+ values")
                else:
                    srcs = [s for x in xs for s in x["zdroje"]]
                    if len(srcs) != len(set(srcs)):
                        p.append(f"{f}: a source cited for two conflicting values")
                    vals = [x["hodnota"] for x in xs]
                    if f in DATE_FIELDS and any(compatible(a, b) for i, a in enumerate(vals) for b in vals[i + 1:]):
                        p.append(f"{f}: compatible dates ({', '.join(vals)}) are no conflict: one record, the most "
                                 "precise value")
                    if len(set(vals)) != len(vals):
                        p.append(f"{f}: the same value twice")
        b = [date_parts(x["hodnota"]) for x in by.get("datum narození", []) if x["hodnota"]]
        dth = [date_parts(x["hodnota"]) for x in by.get("datum úmrtí", []) if x["hodnota"]]
        if len(b) == 1 and len(dth) == 1 and b[0] and dth[0] and int(dth[0][0]) < int(b[0][0]):
            p.append("the death year is before the birth year")
        return p

    def _skips(self, inst, out: list[dict]) -> None:
        roles = {s["field"].split(".", 1)[1]: s for s in inst["sources"] if s["field"].startswith("sources.")}
        dist = {k for k, s in roles.items() if s["role"] == "distractor"}
        if any(set(x["zdroje"]) & dist for x in out):
            raise Skip("a source about another person (the distractor) is cited")
        main = next(k for k, s in roles.items() if s["role"] == "main")
        for x in out:
            if x["stav"] == "rozpor" and main in x["zdroje"]:
                raise Skip(f"{x['údaj']}: a conflict with the person's own entry: the other source may be about "
                           "another person of the same name")
        by_year, dy = lead_years(inst["input"]["sources"][main])
        for f, y in (("datum narození", by_year), ("datum úmrtí", dy)):
            if y and not any(x["údaj"] == f and x["hodnota"] and date_parts(x["hodnota"])
                             and date_parts(x["hodnota"])[0] == y for x in out):
                raise Skip(f"{f}: the year {y} of the subject's own entry is missing")

    def validate(self, rec, target):
        p = []
        srcs = rec["input"].get("sources") or {}
        roles = {s["field"].split(".", 1)[1]: s["role"] for s in rec["sources"] if s["field"].startswith("sources.")}
        if set(roles) != set(srcs) or list(roles.values()).count("main") != 1:
            p.append("the sources are not one subject lead with mention windows and distractors")
        for x in target.get("records") or []:
            if x.get("stav") not in STATES or x.get("údaj") not in FIELDS:
                p.append("an unknown field or state")
            if any(i not in srcs for i in x.get("zdroje") or []):
                p.append("a source id that is not in the input")
            if any(roles.get(i) == "distractor" for i in x.get("zdroje") or []):
                p.append("a distractor source is cited")
            if (x.get("hodnota") is None) != (x.get("stav") == "neuvedeno"):
                p.append("a missing value must be neuvedeno and the other way round")
        for e in target.get("evidence") or []:
            if srcs.get(e.get("source_id"), "")[e.get("start", 0):e.get("end", 0)] != e.get("text"):
                p.append("an evidence quote is not its source's text")
        cited = {(x["údaj"], x["hodnota"], i) for x in target.get("records") or [] for i in x.get("zdroje") or []}
        quoted = {(e["údaj"], e["hodnota"], e["source_id"]) for e in target.get("evidence") or []}
        if cited != quoted:
            p.append("the cited sources and the evidence quotes differ")
        if {x.get("údaj") for x in target.get("records") or []} != set(FIELDS):
            p.append("not every field is answered")
        return p

    def generation(self):
        return {**super().generation(), "label_quality": "teacher consolidation with located quotes and code checks"}


SAMPLERS = [WikiEntityBundle()]
GENERATORS = [ConsolidateTeacher]
