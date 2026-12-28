"""Linking a mention to one of several candidate identity records (#14 B): ext.entity_link.

Gold identities come from the structure of Wikipedia: a passage of an article that mentions the
article's own subject refers to that subject, and distinct articles are distinct entities.

Candidate groups (built once per pool from the pool's Wikipedia articles):

* **same_title**: articles whose titles are equal apart from a parenthesized qualifier
  ("Jiří Burian (politik ODS)", "Jiří Burian (hudebník)"; "Kostel svatého Jiří (Krnsko)").
* **same_surname**: people (a title of 2-4 capitalized words whose first sentence gives life
  dates, "(* 1950)", "(1878–1949)") sharing the last word of the title.

The candidate record of an article is its first sentence (6-70 words, verbatim), which names the
entity and usually describes it (dates, occupation, place). The passage is a paragraph block of
the article after the first one, before the appendix headings, that mentions the subject:

* a person: a capitalized word starting with the surname's stem (the surname without a final
  vowel, or without -ek/-ec for the mobile e), optionally preceded by a word starting like the
  given name; a preceding capitalized word that is not the given name (another person with the
  surname, a relative) disqualifies the occurrence;
* other articles: the exact title without the qualifier, not at a sentence start.

match=present shows the article's own record among 2-6 candidates of its group (filled up with
other people for small person groups); match=none removes it, so the remaining candidates share
the name or surname but none is the subject. The target is a function of the sources: the
selected id is the candidate whose source document is the passage's document.

The gold route does not check that the passage has enough evidence to choose; the teacher_checked
route (teacher_ext/entity_link.py) asks a teacher the same question without the answer and keeps only
records where it agrees with the gold identity (a disagreement is a Skip, never a relabel).
"""

from __future__ import annotations

import re

from czech_bench.text import words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..pool import _WIKIPEDIA_FOOTER
from ..schema import item_id, make_instance, source_ref
from .common import DetSampler

VERSION = "2"
# life dates in the parenthesis after the name: "(* 1950)", "(1878–1949)", "(* 3. února 1893 Praha",
# "(asi 1450", "(rozená Nová; * 5. 3. 1901"
_LIFE = re.compile(r"^[^.]{0,160}?\((?:[^()]{0,60}?;\s*)?(?:\*|†)?\s*(?:asi |kolem |cca )?"
                   r"(?:\d{1,2}\.\s*(?:\d{1,2}\.|[^\W\d]+)\s*)?\d{3,4}")
_QUAL = re.compile(r"\s*\(([^()]*)\)$")
_UPPER = "A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ"
_INDEX: dict = {}
MIN_LEAD, MAX_LEAD = 6, 70


def base_title(title: str) -> str:
    return _QUAL.sub("", title).strip()


def lead_span(text: str) -> tuple[int, int] | None:
    """The first sentence of the first paragraph block, 6-70 words."""
    blocks = units.block_spans(text)
    if not blocks:
        return None
    a, b = blocks[0]
    sents = units.sentence_spans(text, a, b)
    if not sents:
        return None
    s = sents[0]
    n = len(words(text[s[0]:s[1]]))
    if not MIN_LEAD <= n <= MAX_LEAD or "\n" in text[s[0]:s[1]]:
        return None
    return s


def is_person(title: str, lead: str) -> bool:
    """A 2-4 word capitalized title whose first sentence gives life dates after the name and does
    not describe a place (Moravský Beroun (1869–1910 jen Beroun) je moravské město)."""
    toks = base_title(title).split()
    return 2 <= len(toks) <= 4 and all(re.match(f"[{_UPPER}]", w) for w in toks) and bool(_LIFE.search(lead)) \
        and not _PLACE_LEAD.search(lead)


def surname_stem(sur: str) -> str:
    if re.search(r"e[kc]$", sur) and len(sur) > 4:
        return sur[:-2]
    if re.search(r"[aeiouyáéíóúýě]$", sur):
        return sur[:-1]
    return sur


def index(pool) -> dict:
    """{doc_id: {title, base, person, lead}} for the pool's Wikipedia articles with a usable lead
    sentence, and the candidate groups {("same_title" | "same_surname", key): [doc_id, ...]}."""
    key = id(pool)
    if key in _INDEX and _INDEX[key][0] is pool:          # the same object (ids can be reused)
        return _INDEX[key][1]
    arts = {}
    for doc in pool.docs():
        if doc.get("source") != "wikipedia" or not doc.get("title"):
            continue
        sp = lead_span(doc["text"])
        if sp is None:
            continue
        lead = doc["text"][sp[0]:sp[1]]
        arts[doc["id"]] = {"title": doc["title"], "base": base_title(doc["title"]),
                           "person": is_person(doc["title"], lead), "place": bool(_PLACE_LEAD.search(lead)),
                           "lead": list(sp)}
    groups: dict = {}
    for d, a in arts.items():
        groups.setdefault(("same_title", a["base"]), []).append(d)
        if a["person"]:
            groups.setdefault(("same_surname", a["base"].split()[-1]), []).append(d)
    groups = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    # a same_title group of people is also a same_surname group: keep the more specific one
    of = {}
    for k, v in groups.items():
        for d in v:
            of.setdefault(d, []).append(k)
    _INDEX[key] = (pool, {"articles": arts, "groups": groups, "of": of,
                          "people": sorted(d for d, a in arts.items() if a["person"])})
    return _INDEX[key][1]


_PLACE_LEAD = re.compile(r"\b(?:je|byla?|bylo|jsou)\b[^.]{0,80}?\b(?:obec|vesnice|vesnička|město|městys|městečko|"
                        r"část|osada|samota|kostel|kaple|zámek|hrad|tvrz|klášter|hora|vrch|kopec|rybník|řeka|potok|"
                        r"ulice|náměstí|čtvrť|katastrální|přírodní)")
# a surname occurrence that names something else (a firm, a street, a prize) or is part of a
# longer name
_NOT_PERSON_BEFORE = re.compile(r"(?:firm[ayuoě]\w*|společnost\w*|závod\w*|ulic\w*|náměstí|třída|třídě|tříd[uy]|"
                                r"cen[auyě]|nadac\w*|ateliér\w*|hotel\w*|kavárn\w*)\s+$", re.I)


# an adjectival surname (Kinský, Španělský, Nováková's -ská) is the person only with a singular
# adjectival ending; the stem with a noun ending is often a land (Španělsko, Sasku, Dánsku)
_ADJ_SURNAME = re.compile(r"[sc]k[ýá]$|zk[ýá]$")
_ADJ_SINGULAR = frozenset("ý ého ému ým á é ou".split())
# plural endings of a surname: the family or several people (Kinských, Fürstenbergů, Novákové, Novákům)
_PLURAL = frozenset("ů ové ých ům ými".split())


def find_mentions(text: str, a: int, b: int, art: dict) -> list[tuple[int, int]]:
    """Mentions of the article's subject in text[a:b] (absolute offsets); full-name mentions of a
    person first."""
    seg = text[a:b]
    out = []
    if art["person"]:
        parts = art["base"].split()
        sur, given = parts[-1], parts[0]
        stem = surname_stem(sur)
        if len(stem) < 3:
            return []
        adjectival = bool(_ADJ_SURNAME.search(sur))
        for m in re.finditer(rf"(?<![\w-]){re.escape(stem)}[a-záčďéěíňóřšťúůýž]{{0,4}}(?![\w-])", seg):
            s, e = m.start(), m.end()
            ending = m.group(0)[len(stem):]
            if adjectival and ending not in _ADJ_SINGULAR:
                continue                        # Španělska, Sasku: the land of a territorial name (Karel Španělský)
            if ending in _PLURAL:
                continue                        # Kinských, Fürstenbergů, Novákové: the family, not the person
            if re.match(r"\s*(?:&|a spol|[-–]\w)", seg[e:e + 8]) or _NOT_PERSON_BEFORE.search(seg[max(0, s - 20):s]):
                continue
            if re.match(rf"\s+[{_UPPER}]", seg[e:e + 3]) and not re.match(r"\s*[.!?]", seg[e:e + 2]):
                continue                        # followed by another capitalized word: a longer name
            prev = re.search(rf"([{_UPPER}][\w.]*)\s+$", seg[max(0, s - 30):s])
            if prev:
                w = prev.group(1)
                if w[:3] != given[:3]:
                    continue                    # another person with the surname
                s = s - len(prev.group(0))
            out.append((a + s, a + e))
        out.sort(key=lambda m: (" " not in text[m[0]:m[1]], m[0]))
    else:
        base = art["base"]
        if not art["place"] or (len(base) < 6 and " " not in base):
            return []                           # only places and buildings refer to themselves reliably
        for m in re.finditer(rf"(?<![\w-]){re.escape(base)}(?![\w-])", seg):
            before = seg[:m.start()].rstrip()
            if not before or before[-1] in ".!?:\n" or not re.search(r"[a-záčďéěíňóřšťúůýž,]$", before):
                continue                        # at a sentence start (or after a heading)
            out.append((a + m.start(), a + m.end()))
    return out


def passages(doc: dict, art: dict, lo: int, hi: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """(passage span, mention span) pairs: paragraph blocks after the first one and before the
    appendix, lo-hi words, one prose block, with a mention of the subject."""
    text = doc["text"]
    m = _WIKIPEDIA_FOOTER.search(text)
    end = m.start() if m else len(text)
    out = []
    for i, (a, b) in enumerate(units.block_spans(text)):
        if i == 0 or b > end or a < art["lead"][1]:
            continue
        seg = text[a:b]
        n = len(words(seg))
        if not lo <= n <= hi or "\n" in seg or "|" in seg:
            continue
        ms = find_mentions(text, a, b, art)
        if ms:
            out.append(((a, b), ms[0]))
    return out


class WikiMentionCandidates(DetSampler):
    """ext.entity_link: a later paragraph of a Wikipedia article mentioning its subject, with the
    first sentences of articles sharing the name or surname as candidates."""
    name = "wiki_mention_candidates"
    version = VERSION
    SUPPORTED = {"match": ("present", "none"), "group": ("same_surname", "same_title")}

    def make(self, ctx, task, spec, doc, stratum):
        idx = index(ctx.pool)
        art = idx["articles"].get(doc["id"])
        if art is None or doc["id"] not in idx["of"]:
            return None
        rng = ctx.rng(task["id"], "entlink", doc["id"])
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        keys = sorted(idx["of"][doc["id"]], key=lambda k: (k[0] != "same_title", k[1]))
        want = (spec.get("parameters") or {}).get("group")
        if isinstance(want, str):
            keys = [k for k in keys if k[0] == want]
        if not keys:
            return None
        gkey = keys[0]
        if "match" not in (spec.get("parameters") or {}):
            params["match"] = "none" if rng.random() < spec.get("none_share", 0.2) else "present"
        lo, hi = spec["length_words"]
        found = passages(doc, art, lo, hi)
        if not found:
            return None
        span, mspan = found[int(ctx.u(task["id"], "passage", doc["id"]) * len(found))]
        others = [d for d in idx["groups"][gkey] if d != doc["id"]]
        rng.shuffle(others)
        n_max = int(spec.get("max_candidates", 5))
        chosen = others[:n_max - (1 if params["match"] == "present" else 0)]
        fill_up = []
        if art["person"]:
            need = max(0, 2 - len(chosen) - (1 if params["match"] == "present" else 0))
            if params["match"] == "none" or rng.random() < spec.get("filler_share", 0.3):
                need = max(need, 1)
            people = [d for d in idx["people"] if d != doc["id"] and d not in others]
            while need and people:
                d = people[int(rng.random() * len(people))]
                if d not in fill_up:
                    fill_up.append(d)
                    need -= 1
        cand_docs = chosen + fill_up + ([doc["id"]] if params["match"] == "present" else [])
        if len(cand_docs) < 2 or not others:
            return None
        rng.shuffle(cand_docs)
        text = doc["text"][span[0]:span[1]]
        mention = doc["text"][mspan[0]:mspan[1]]
        if text.count(mention) > 3:
            return None
        sources = [source_ref(doc, span, "main", "text")]
        cands = {}
        for d in cand_docs:
            a = idx["articles"][d]
            cid = item_id(d, *a["lead"])
            cands[cid] = ctx.pool.get(d)["text"][a["lead"][0]:a["lead"][1]]
            role = "candidate" if d == doc["id"] or d in others else "distractor"
            sources.append(source_ref(ctx.pool.get(d), tuple(a["lead"]), role, f"candidates.{cid}"))
        params.update({"group": gkey[0], "n_candidates": len(cands)})
        recipe = {"rule": f"{self.name}-{self.version}", "group": list(gkey), "mention": list(mspan),
                  "subject": doc["id"], "fillers": fill_up}
        derived = [{"field": "mention", "kind": "given", "params": {"recipe": recipe},
                    "rule": "the mention of the article's own subject in the passage, verbatim"}]
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text, "mention": mention, "candidates": cands},
                             sources=sources, sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def gold(rec: dict) -> list[str]:
    main = next(s for s in rec["sources"] if s["role"] == "main")
    return [s["field"].split(".", 1)[1] for s in rec["sources"]
            if s["field"].startswith("candidates.") and s["doc_id"] == main["doc_id"]]


def _recipe(rec: dict) -> dict:
    d = next((d for d in rec.get("derived") or [] if d.get("field") == "mention"), None)
    r = ((d or {}).get("params") or {}).get("recipe")
    if not r:
        raise Reject("the instance has no recorded entity-link recipe")
    return r


def check_link(pool, rec: dict, target: dict) -> list[str]:
    p = []
    try:
        r = _recipe(rec)
    except Reject as e:
        return [str(e)]
    inp, par = rec["input"], rec["parameters"]
    main = next(s for s in rec["sources"] if s["role"] == "main")
    doc = pool.get(main["doc_id"])
    idx = index(pool)
    art = idx["articles"].get(doc["id"])
    if art is None:
        return ["the passage's article has no candidate record"]
    a, b = r["mention"]
    if doc["text"][a:b] != inp.get("mention") or not (main["start"] <= a and b <= main["end"]):
        p.append("the mention is not the recorded span of the passage")
    if (a, b) not in find_mentions(doc["text"], main["start"], main["end"], art):
        p.append("the mention is not a mention of the article's subject")
    if main["start"] < art["lead"][1]:
        p.append("the passage overlaps the article's first sentence")
    g = gold(rec)
    want = g if par.get("match") == "present" else []
    if par.get("match") == "present" and len(g) != 1:
        p.append("match=present needs the article's own record among the candidates")
    if par.get("match") == "none" and g:
        p.append("match=none with the article's own record among the candidates")
    if list(target.get("selected") or []) != want:
        p.append("the selection is not the gold identity")
    group = idx["groups"].get(tuple(r["group"])) or []
    for s in rec["sources"]:
        if s["field"].startswith("candidates.") and s["doc_id"] != doc["id"]:
            if s["doc_id"] not in group and s["doc_id"] not in r["fillers"]:
                p.append(f"candidate {s['doc_id']} is not of the group")
    if len(inp.get("candidates") or {}) != par.get("n_candidates"):
        p.append("n_candidates differs from the candidates")
    return p


class EntityLinkGold(LocalGenerator):
    """item_selection: the candidate record of the passage's own article (or none)."""
    name = "entity_link_gold"
    version = VERSION
    method = "annotation"
    tools = {"identity": "Wikipedia article structure (a passage of an article mentions its subject)"}

    def target(self, instance):
        sel = gold(instance) if instance["parameters"].get("match") == "present" else []
        return {"selected": sel, "position": None}

    def validate(self, rec, target):
        return check_link(self.pool, rec, target)


SAMPLERS = [WikiMentionCandidates()]
GENERATORS = [EntityLinkGold]
TASKS = {"ext.entity_link": ("wiki_mention_candidates", "entity_link_gold")}
