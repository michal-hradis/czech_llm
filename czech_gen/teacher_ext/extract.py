"""Extraction with a teacher (#34): user-defined entity categories, relations and events.

* ext.custom_entities: 1-4 categories invented for the example and drawn by the sampler from two
  inventories: open categories (non-entity classes: plodiny, nemoci, nářadí, ...) and role
  constraints on entities (organizers, not visitors; authors, not the persons written about).
  Each category is a name, a one-sentence definition and, with exclusion=explicit, what must not
  be extracted. A keyword hint (stems) only enriches the choice: in `random_share` of the instances
  the categories are random (mostly empty answers), otherwise hinted ones are preferred. One
  teacher call lists the mentions of each category by numbered sentence, and also the mentions
  it considered and excluded (hard negatives, kept as metadata). Offsets come from the code
  (anchor_located). A role-constraint example needs at least one hard negative (else Skip:
  the catalogue requires one). The CNEC fine-type route is not available (no CNEC).
* ext.relations: a relation set of 2-8 relations drawn from the catalogue pool, with Czech
  definitions; mode relations_between_entities (all stated triples) or attributes_of_entity
  (the triples whose subject is a given entity, a capitalized name of the text chosen by the
  sampler). One teacher call; subjekt and objekt verbatim (anchored), vztah from the set,
  distinct triples. Infobox distant supervision and NameTag type signatures are not available.
* ext.events: one passage (n_documents 1), optionally restricted by an event type or topic drawn
  from an inventory (with a keyword hint). One teacher call returns the events with a verbatim
  citace, misto, ucastnici, the date as written and its ISO normalization; code anchors the
  verbatim fields (misto and the date expression inside citace), checks the date against the
  date as written (day and month by position, the written precision kept, the year in the
  citation), orders the records by their citation and keeps only the requested fields.

Validation policy (#23/#26): the teacher's semantic decisions are trusted; only mechanically
verifiable constraints reject an answer. No judge pass (the catalogue's judge_llm is a later
route); recall is not checked.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from .. import units
from ..anchor import anchor_located, find
from .common import foreign_letters
from ..answers import parse_json
from ..interfaces import GenericSampler, Reject, Skip, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .summaries import written_date

_EDGE = " \t\n.,;:!?\"'„“”‚‘’()[]«»"


def _request(prompt: str, max_tokens: int, temperature: float) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
            "response_format": JSON_FORMAT, "max_output_tokens": max_tokens, "temperature": temperature}


def _hits(text: str, stems: tuple) -> int:
    """Words of the text that start with a stem (a stem of up to two letters: the whole word)."""
    return sum(1 for w in words(text)
               if any(w.lower() == s if len(s) <= 2 else w.lower().startswith(s) for s in stems))


def _stem(w: str) -> str:
    return w.lower()[:max(3, len(w) - 3)]


def _exact(source: str, mention: str) -> str:
    """The source text of the first (exact or loose) occurrence of a mention: a verbatim value
    even when the teacher normalized whitespace or a line-break hyphenation."""
    a, b = find(source, mention)[0]
    return source[a:b]


def _numbered(text: str) -> tuple[list[tuple[int, int]], str]:
    sents = units.sentence_spans(text)
    return sents, "\n".join(f"[{i}] {text[a:b]}" for i, (a, b) in enumerate(sents, 1))


def _clean(x) -> str | None:
    if x is None:
        return None
    if not isinstance(x, str):
        raise Reject(f"expected a string or null, got {x!r}")
    x = x.strip().strip(_EDGE[:3]).strip()
    return x or None


# ============================================================================ ext.custom_entities

# name: (definition, exclusion, keyword stems)
OPEN_CATEGORIES = {
    "plodiny a potraviny": ("zemědělské plodiny, potraviny a pokrmy", "ne nápoje",
                            ("žit", "pšenic", "ječm", "oves", "brambor", "chléb", "chleb", "mouk", "maso", "mlék",
                             "sýr", "ovoc", "zelenin", "jabl", "kukuřic", "cukr")),
    "nápoje": ("nápoje včetně alkoholických", "ne nádoby na nápoje", ("piv", "vín", "kořal", "čaj", "káv", "mlék",
                                                                     "limonád", "pálenk")),
    "nemoci a zranění": ("nemoci, epidemie, zranění a jejich příznaky", "ne léky a léčba",
                         ("nemoc", "chorob", "epidemi", "cholery", "tyf", "neštovic", "zraněn", "horečk", "chřipk",
                          "rakovin", "mor")),
    "nástroje a nářadí": ("ruční nástroje, nářadí a stroje", "ne zbraně", ("nářad", "nástroj", "sekyr", "pil",
                                                                          "kladiv", "stroj", "pluh", "kos", "lopat")),
    "zvířata": ("zvířata, domácí i divoká, včetně ptáků a hmyzu", "ne výrobky ze zvířat, například maso nebo kůže",
                ("kůň", "koně", "krav", "pes", "psa", "ps", "kočk", "pták", "ryb", "ovc", "vepř", "slepic", "včel",
                 "zvěř", "jelen", "vlk", "zaj")),
    "funkce a tituly osob": ("úřední funkce, hodnosti, akademické a šlechtické tituly osob",
                             "ne jména osob", ("starost", "purkmistr", "farář", "hrabě", "kníže", "ministr",
                                               "předsed", "poslan", "ředitel", "učitel", "dr.", "profesor", "radní",
                                               "děkan", "biskup", "král", "císař", "prezident")),
    "peněžní částky a ceny": ("peněžní částky a ceny včetně měny", "ne jiná čísla, například roky nebo počty osob",
                              ("zl", "kr", "korun", "kč", "haléř", "krejcar", "eur", "dolar", "cen")),
    "dopravní prostředky": ("vozidla, plavidla, letadla a jiné dopravní prostředky", "ne cesty a stavby",
                            ("vlak", "vůz", "voz", "auto", "lodí", "loď", "letad", "tramvaj", "kočár", "autobus",
                             "kol", "parník", "lokomotiv")),
    "stavby a budovy": ("budovy, stavby a jejich části", "ne obce a města",
                        ("kostel", "škol", "most", "dům", "domu", "budov", "radnic", "zámek", "zámk", "hrad",
                         "věž", "nádraž", "kaple", "nemocnic", "továrn", "mlýn")),
    "vodstvo": ("vlastní jména řek, potoků, rybníků, jezer a moří", "ne obecná slova jako řeka nebo voda",
                ("řek", "potok", "rybník", "jezer", "vltav", "labe", "labi", "morav", "dunaj", "moř")),
    "periodika": ("názvy novin a časopisů", "ne názvy knih a článků", ("novin", "časopis", "list", "věstník",
                                                                       "noviny", "týdeník", "deník")),
    "povolání": ("povolání a řemesla", "ne úřední funkce a tituly",
                 ("řemesl", "kovář", "truhlář", "rolník", "sedlák", "dělník", "lékař", "učitel", "obchodník",
                  "krejčí", "pekař", "mlynář", "zedník", "inženýr", "úředník")),
    "materiály a suroviny": ("materiály a suroviny, například dřevo, kov, kámen nebo uhlí", "ne výrobky z nich",
                             ("dřev", "železo", "želez", "kámen", "kamen", "uhl", "cihl", "sklo", "skla", "zlat",
                              "stříbr", "měď", "olov", "vápn", "písek")),
    "oděvy a textilie": ("oděvy, obuv a textilie", "ne šperky", ("šat", "kabát", "košil", "boty", "obuv", "plátn",
                                                                "sukn", "klobouk", "čepic", "kroj", "sukno")),
}
ROLE_CATEGORIES = {
    "pořadatelé": ("osoby a organizace, které akci pořádaly, organizovaly nebo řídily",
                   "ne účastníci, návštěvníci ani hosté",
                   ("uspořád", "pořád", "pořad", "organiz", "svolal", "řídil", "zahájil", "spolek")),
    "autoři": ("osoby, které text uvádí jako autory díla, dopisu nebo projevu",
               "ne osoby, o nichž dílo pojednává nebo jimž je určeno",
               ("napsal", "složil", "autor", "dílo", "kniha", "báseň", "dopis", "vydal", "přeložil")),
    "zemřelí": ("osoby, o nichž text uvádí, že zemřely nebo zahynuly", "ne pozůstalí ani ostatní zmínění",
                ("zemřel", "zesnul", "zahynul", "pohřb", "úmrt", "skonal", "padl")),
    "nositelé funkcí": ("osoby, které podle textu zastávají nebo zastávaly úřad či funkci",
                        "ne osoby bez uvedené funkce", ("starost", "předsed", "ministr", "poslan", "ředitel",
                                                         "farář", "purkmistr", "zvolen", "jmenován", "radní")),
    "místa konání": ("místa, kde se popisovaná událost konala", "ne místa původu nebo bydliště osob",
                     ("konal", "konala", "proběhl", "odehrál", "v sále", "zasedání", "schůz", "výstav", "slavnost")),
    "řečníci": ("osoby, které podle textu promluvily, řečnily nebo jsou citovány", "ne posluchači a jiné zmíněné osoby",
                ("řekl", "pravil", "promluvil", "řečn", "uvedl", "prohlásil", "odpověděl", "navrhl", "projev")),
    "obdarovaní": ("osoby nebo organizace, které obdržely dar, cenu, vyznamenání nebo platbu",
                   "ne dárci ani ti, kdo platili", ("daroval", "obdržel", "udělen", "vyznamenán", "cen", "odměn",
                                                    "věnoval", "dostal", "přispěl")),
}
CATEGORIES = {"open_category": OPEN_CATEGORIES, "role_constraint": ROLE_CATEGORIES}


def describe_category(name: str, table: dict, exclusion: bool) -> str:
    d, ex = table[name][0], table[name][1]
    return f"{name} ({d}; {ex})" if exclusion else f"{name} ({d})"


def category_names(given: str) -> list[str]:
    """Names of a given category list ("a (definition; exclusion); b (definition)")."""
    out = []
    for part in re.split(r";\s*(?![^()]*\))", given):
        n = re.sub(r"\s*\(.*\)\s*$", "", part).strip()
        if n:
            out.append(n)
    return out


class CustomEntitiesPassage(GenericSampler):
    """generic_text with 1-4 categories of category_source (see the module docstring); input
    `categories` (given text). A category is hinted by at least two words with its stems; only
    passages with a hinted category are used. In `random_share` of them the categories are
    random (independent of the hints: mostly empty answers). Role constraints need two
    capitalized names."""
    name = "custom_entities_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        p = dict(inst["parameters"])
        source = p.get("category_source", "open_category")
        table = CATEGORIES.get(source)
        if table is None:
            return None
        text = inst["input"]["text"]
        if source == "role_constraint" and len(candidate_entities(text)) < 2:
            return None                     # a role needs at least two named candidates (a hard negative)
        rng = ctx.rng(task["id"], "categories", doc["id"])
        n = int(p.get("n_categories", 1))
        hits = {c: _hits(text, v[2]) for c, v in table.items()}
        hinted = sorted((c for c, k in hits.items() if k >= spec.get("hint_min_hits", 2)), key=lambda c: (-hits[c], c))
        if not hinted:
            return None                     # only passages with a hinted category (the random share is exact)
        if rng.random() >= spec.get("random_share", 0.15):
            kind = "hinted"
            rest = [c for c in table if c not in hinted]
            rng.shuffle(rest)
            chosen = (hinted[:n] + rest)[:n]
        else:
            kind = "random"                 # independent of the hints: mostly empty answers
            chosen = list(table)
            rng.shuffle(chosen)
            chosen = chosen[:n]
        if len(chosen) < n:
            return None
        explicit = p.get("exclusion") == "explicit"
        given = "; ".join(describe_category(c, table, explicit) for c in chosen)
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "categories": given},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "category_hint": kind},
                             derived=[{"field": "categories", "kind": "given", "rule": "custom_entity_categories"}])


CUSTOM_PROMPT = """Find in the Czech text below the expressions that belong to these user-defined categories:
{categories}

Guidelines:
- A category is defined by its name and the definition in brackets; what follows the semicolon is
  explicitly excluded. Judge only from the text: an expression belongs to a category only if the
  text itself shows that it satisfies the definition (for a role, the text must state the role).
- Copy every expression exactly as written in the text (inflected form, original spelling, OCR
  errors included); no added or omitted words. Give the shortest complete expression: for a
  person the name ("Václav Mrázek", not "architekt Václav Mrázek"), for an amount the number with
  its unit or currency ("9 zl.").
- The text is split into numbered sentences; the numbers in brackets are not part of the text.
  List every occurrence separately, in the order of the text, with the number of its sentence;
  if a string occurs more than once in one sentence, add "occurrence" (1 for its first
  occurrence in that sentence, 2 for the second, ...).
- One expression has at most one category.{nested}
- Also list in "excluded" the expressions you considered and rejected: mentions of the same kind
  that do NOT satisfy the definition (a visitor when organizers are asked; a person who is not
  stated to have died). Each with its sentence number and the category it was rejected for.
- If nothing in the text satisfies a category, list nothing for it.

TEXT:
<<<
{numbered}
>>>

JSON: {"mentions": [{"text": "...", "category": "{choices}", "sentence": 1}],
       "excluded": [{"text": "...", "category": "...", "sentence": 1}]}"""
NESTED = {False: " Do not list an expression inside another listed expression.",
          True: " An expression inside another listed one may be listed for another category."}


class CustomEntitiesTeacher(TeacherGenerator):
    name = "custom_entities_teacher"
    version = "2"           # 2: shared anchoring of #150 (OCR hyphenation incl. "= ", ambiguous occurrences)
    prompt_version = "custom-ent-1"
    max_output_tokens = 1500
    SUPPORTED = {"category_source": ("open_category", "role_constraint"), "exclusion": ("none", "explicit"),
                 "allow_nested": (False, True)}
    checks = ("valid JSON; categories from the given list (names as given)",
              "every mention and every excluded expression found verbatim at word boundaries in its numbered "
              "sentence (offsets computed in code; a repeated string needs its occurrence index)",
              "one expression with two categories or crossing mentions rejected; nesting per allow_nested",
              "an expression listed both as a mention and as excluded for the same category rejected",
              "role_constraint: at least one hard negative (excluded expression), else the instance is skipped")
    limitations = ("no CNEC route (cnec_fine_type) and no NameTag/UDPipe candidate hints",
                   "no judge pass: the teacher's decisions on borderline expressions are trusted; recall not checked",
                   "categories come from a fixed inventory of 14 open categories and 7 role constraints")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != CustomEntitiesPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {CustomEntitiesPassage.name} sampler")

    def prompt_template(self):
        return CUSTOM_PROMPT + repr(NESTED)

    def request(self, inst):
        text = inst["input"]["text"]
        _, numbered = _numbered(text)
        names = category_names(inst["input"]["categories"])
        cats = "\n".join(f"- {c}" for c in re.split(r";\s*(?![^()]*\))", inst["input"]["categories"]))
        prompt = fill(CUSTOM_PROMPT, categories=cats, numbered=numbered, choices="|".join(names),
                      nested=NESTED[bool(inst["parameters"].get("allow_nested"))])
        return _request(prompt, self.max_output_tokens, self.temperature)

    def _located(self, items, names, n_sents, key):
        if not isinstance(items, list):
            raise Reject(f'"{key}" must be a list')
        out, bad = [], []
        for e in items:
            ok = isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip(_EDGE) \
                and e.get("category") in names and isinstance(e.get("sentence"), int) \
                and 1 <= e["sentence"] <= n_sents and (e.get("occurrence") is None or isinstance(e["occurrence"], int))
            if not ok:
                bad.append(e)
                continue
            out.append({"text": e["text"].strip(_EDGE), "label": e["category"], "sentence": e["sentence"] - 1,
                        "occurrence": e.get("occurrence")})
        if bad:
            raise Reject(f'each entry of "{key}" needs a non-empty text, a category from {names} and a sentence '
                         f"number 1-{n_sents}: {bad[:3]!r}")
        return out

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        text = inst["input"]["text"]
        sents, _ = _numbered(text)
        names = category_names(inst["input"]["categories"])
        nested = bool(inst["parameters"].get("allow_nested"))
        if "mentions" not in d:   # a missing list is a broken reply, not a no-answer example
            raise Reject('"mentions" is missing (use [] when nothing in the text qualifies)')
        pos = self._located(d["mentions"], names, len(sents), "mentions")
        neg = self._located(d.get("excluded", []), names, len(sents), "excluded")
        spans = anchor_located(text, sents, pos, allow_nested=nested)
        negs = anchor_located(text, sents, neg, allow_nested=True) if neg else []
        both = {(s["start"], s["end"], s["label"]) for s in spans} & {(s["start"], s["end"], s["label"]) for s in negs}
        if both:
            raise Reject("listed both as a mention and as excluded: "
                         + ", ".join(repr(text[a:b]) for a, b, _ in sorted(both)[:5]))
        if inst["parameters"].get("category_source") == "role_constraint" and not negs:
            raise Skip("role_constraint without a hard negative in the passage")
        target = {"spans": spans, "label_set": names}
        if nested:
            target["allow_nested"] = True
        target["hard_negatives"] = [{k: s[k] for k in ("start", "end", "text", "label")} for s in negs]
        return target

    def validate(self, rec, target):
        names = category_names(rec["input"]["categories"])
        p = []
        if target.get("label_set") != names:
            p.append("label_set is not the given categories")
        if any(s.get("label") not in names for s in target["spans"]):
            p.append("a span label outside the categories")
        return p


# ============================================================================ ext.relations

# relation: (Czech definition, English guidance for the teacher)
RELATIONS = {
    "narozen_v": ("místo narození osoby", "subject: a person; object: the place where the person was born"),
    "zemřel_v": ("místo úmrtí osoby", "subject: a person; object: the place where the person died"),
    "datum_narození": ("datum narození osoby", "subject: a person; object: the date of birth as written"),
    "datum_úmrtí": ("datum úmrtí osoby", "subject: a person; object: the date of death as written"),
    "funkce": ("úřad, funkce nebo povolání osoby", "subject: a person; object: the office, function or profession"),
    "člen_organizace": ("organizace, jíž je osoba členem", "subject: a person; object: an organization the person "
                        "is a member of (party, association, board)"),
    "sídlo": ("místo, kde sídlí organizace", "subject: an organization; object: the place where it is seated"),
    "zakladatel": ("kdo organizaci nebo instituci založil", "subject: an organization or institution; object: "
                   "the person or body that founded it"),
    "vlastník": ("kdo věc, podnik nebo nemovitost vlastní", "subject: a property, firm or estate; object: its "
                 "owner"),
    "příbuzný": ("příbuzenský vztah dvou osob", "subject: a person; object: a relative of the person (parent, "
                 "child, spouse, sibling)"),
}
RELATION_HINTS = {
    "narozen_v": ("narodil", "narozen", "rodák", "rodem"), "zemřel_v": ("zemřel", "zesnul", "skonal", "zahynul"),
    "datum_narození": ("narodil", "narozen"), "datum_úmrtí": ("zemřel", "zesnul", "skonal"),
    "funkce": ("starost", "předsed", "ministr", "ředitel", "farář", "poslan", "profesor", "učitel", "purkmistr"),
    "člen_organizace": ("člen", "členk", "strany", "spolk", "výbor"), "sídlo": ("sídl", "sídel"),
    "zakladatel": ("založ", "zaklad", "zřídil"), "vlastník": ("vlastn", "majitel", "držitel", "patřil"),
    "příbuzný": ("otec", "otce", "matk", "syn", "dcer", "manžel", "bratr", "sestr", "choť", "vdov")}
_NAME = re.compile(r"(?<![\w.])([A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+(?: [A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+)+)(?![\w])")
_NOT_NAME = {"The", "This", "Is", "Of", "And", "In", "On", "At", "To", "For", "With", "Der", "Die", "Das", "Und", "Von"}


def near_name(text: str, stems: tuple, distance: int = 60) -> bool:
    """Whether a word with one of the stems is within `distance` characters of a multi-word name."""
    names = [m.span() for m in _NAME.finditer(text) if not set(m.group(1).split()) & _NOT_NAME]
    return any(a - distance <= m.start() <= b + distance for m in re.finditer(r"[^\W\d_]+", text)
               if m.group().lower().startswith(stems) for a, b in names)


def candidate_entities(text: str) -> list[str]:
    """Names of two or three capitalized words on one line, not at a sentence start (a rough cue;
    never a gold label), the most frequent (by their last word) first."""
    out = []
    for m in _NAME.finditer(text):
        name = m.group(1)
        before = text[:m.start()].rstrip(" ")
        if not before or before[-1] in ".!?:\n\"„":
            if name.count(" ") < 2:
                continue
            name = name.split(" ", 1)[1]    # "Učitel Josef Novák" at a sentence start: the name
        if set(name.split()) & _NOT_NAME or name.count(" ") > 2:
            continue                        # a title or heading of capitalized words, not a name
        if name not in out:
            out.append(name)
    return sorted(out, key=lambda n: -_hits(text, (_stem(n.split()[-1]),)))


class RelationsPassage(GenericSampler):
    """generic_text with a relation set (2-8 relations of the pool, with Czech definitions) and,
    for attributes_of_entity, an entity: a multi-word capitalized name of the text. With
    `cue_near_name` in the spec, a relation cue counts only near a name."""
    name = "relations_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        p = dict(inst["parameters"])
        text = inst["input"]["text"]
        rng = ctx.rng(task["id"], "relations", doc["id"])
        lo, hi = spec.get("relation_set_size", [2, 5])
        size = rng.randint(lo, hi)
        hinted = [r for r in RELATIONS if _hits(text, RELATION_HINTS[r])]
        if spec.get("cue_near_name"):
            hinted = [r for r in hinted if near_name(text, RELATION_HINTS[r])]
        rest = [r for r in RELATIONS if r not in hinted]
        rng.shuffle(hinted)
        rng.shuffle(rest)
        if not hinted:
            return None                     # only passages with a relation cue (the random share is exact)
        if rng.random() >= spec.get("random_share", 0.15):
            names, kind = hinted[:size] + rest, "hinted"
        else:
            names, kind = rest + hinted, "random"     # independent of the cues: mostly empty answers
        chosen = sorted(names[:size], key=list(RELATIONS).index)
        inp = {"text": text, "relation_set": "; ".join(f"{r} ({RELATIONS[r][0]})" for r in chosen)}
        if p.get("mode") == "attributes_of_entity":
            ents = candidate_entities(text)
            if not ents:
                return None
            inp["entity"] = ents[0] if rng.random() < 0.7 else rng.choice(ents)
        p["relation_set"] = chosen
        return make_instance(task_id=task["id"], parameters=p, input=inp, sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata={**stratum, "relation_hint": kind},
                             derived=[{"field": "relation_set", "kind": "given", "rule": "relation_set_draw"}]
                             + ([{"field": "entity", "kind": "given", "rule": "capitalized_name"}]
                                if "entity" in inp else []))


RELATIONS_PROMPT = """Extract from the Czech text below the relations of these types:
{relations}

{scope}
Guidelines:
- Only relations the text states explicitly; nothing inferred from world knowledge or guessed.
- "subjekt" and "objekt" are copied exactly as written in the text (inflected form, original
  spelling): the shortest complete expression (a name, a place, a date, a function), a continuous
  part of the text. The subject is the entity itself: a person's or organization's name (for
  vlastník the property), never a function word or common noun ("členem", "otec"). If the subject
  is only implied (a pronoun, a dropped subject), use the nearest explicit mention of that entity
  in the text.
- Each relation once (the same subject, relation and object are not repeated), in the order of the
  text.
- If no such relation is stated, return an empty list.

TEXT:
<<<
{text}
>>>

JSON: {"relations": [{"subjekt": "...", "vztah": "{choices}", "objekt": "..."}]}"""
SCOPE = {"relations_between_entities": "List every stated relation of these types between any entities of the text.",
         "attributes_of_entity": "List only the relations whose subject is {entity} (any mention of this entity)."}


class RelationsTeacher(TeacherGenerator):
    name = "relations_teacher"
    version = "2"
    prompt_version = "relations-2"
    max_output_tokens = 1200
    SUPPORTED = {"mode": ("relations_between_entities", "attributes_of_entity")}
    checks = ("valid JSON; vztah from the relation set",
              "subjekt and objekt non-empty and verbatim in the text (exact, or up to whitespace and line-break "
              "hyphenation), different from each other",
              "no repeated triple",
              "a subjekt is a name (has a capital letter), except for vlastník (a property)",
              "attributes_of_entity: every subjekt shares the stem of the given entity's last word (a mention of it)")
    limitations = ("no Wikipedia infobox distant supervision (no wikipedia markup) and no NameTag type signature check",
                   "no judge pass: whether a relation is stated (not inferred) is the teacher's decision; recall "
                   "not checked",
                   "the entity of attributes_of_entity is a capitalized multi-word name found by a rough pattern")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != RelationsPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {RelationsPassage.name} sampler")

    def prompt_template(self):
        return RELATIONS_PROMPT + repr(SCOPE) + repr(RELATIONS)

    def request(self, inst):
        rels = inst["parameters"]["relation_set"]
        mode = inst["parameters"].get("mode", "relations_between_entities")
        scope = SCOPE[mode].replace("{entity}", f"„{inst['input'].get('entity', '')}“")
        prompt = fill(RELATIONS_PROMPT, relations="\n".join(f"- {r}: {RELATIONS[r][1]}" for r in rels), scope=scope,
                      choices="|".join(rels), text=inst["input"]["text"])
        return _request(prompt, self.max_output_tokens, self.temperature)

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got = d.get("relations")
        if not isinstance(got, list):
            raise Reject('"relations" must be a list')
        text, rels = inst["input"]["text"], inst["parameters"]["relation_set"]
        entity = inst["input"].get("entity")
        problems, records, seen = [], [], set()
        for r in got:
            if not isinstance(r, dict):
                problems.append("each relation is an object")
                continue
            s, v, o = _clean(r.get("subjekt")), r.get("vztah"), _clean(r.get("objekt"))
            if v not in rels:
                problems.append(f"relation {v!r} is not one of {rels}")
                continue
            if not s or not o or s == o:
                problems.append(f"subjekt and objekt must be two different non-empty expressions: {r!r}")
                continue
            if not find(text, s) or not find(text, o):
                problems.append(f"{(s if not find(text, s) else o)!r} is not written like this in the text "
                                "(copy it exactly)")
                continue
            s, o = _exact(text, s), _exact(text, o)
            if v != "vlastník" and not any(c.isupper() for c in s):
                problems.append(f"subjekt {s!r} of {v} must be a named person or organization (a name as written "
                                "in the text, not a common noun)")
                continue
            if entity and not any(w.lower().startswith(_stem(words(entity)[-1])) for w in words(s)):
                problems.append(f"subjekt {s!r} is not a mention of {entity!r}")
            key = (s, v, o)
            if key in seen:
                problems.append(f"repeated relation {key!r}")
            seen.add(key)
            records.append({"subjekt": s, "vztah": v, "objekt": o})
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        records.sort(key=lambda x: (find(text, x["subjekt"])[0][0], find(text, x["objekt"])[0][0]))
        return {"fields": {"subjekt": {"type": "str", "verbatim": True}, "vztah": {"type": "enum", "enum": list(rels)},
                           "objekt": {"type": "str", "verbatim": True}},
                "records": records}

    def validate(self, rec, target):
        rels = rec["parameters"]["relation_set"]
        text = rec["input"]["text"]
        p = [f"relation {r['vztah']!r} not in the set" for r in target["records"] if r["vztah"] not in rels]
        p += [f"{r[k]!r} not in the text" for r in target["records"] for k in ("subjekt", "objekt") if not find(text, r[k])]
        return p


# ============================================================================ ext.events

EVENT_FILTERS = {
    "stavby a opravy": ("stav", "oprav", "postav", "zbud", "přestav", "zřízen", "vystav", "rekonstruk"),
    "volby": ("volb", "zvolen", "volil", "kandid", "hlasov"),
    "požáry a živelní pohromy": ("požár", "oheň", "ohně", "vyhořel", "povodeň", "povodn", "krupobit", "vichřic",
                                 "sucho", "záplav"),
    "úmrtí a pohřby": ("zemřel", "zesnul", "pohřb", "úmrt", "zahynul"),
    "slavnosti a oslavy": ("slavnost", "oslav", "výroč", "jubile", "pouť", "posvícen", "svěcen"),
    "schůze a jednání": ("schůz", "zasedán", "jednán", "porad", "sněm", "valn", "usnes"),
    "návštěvy": ("navštív", "návštěv", "zavítal", "přijel", "přibyl"),
    "soudní a úřední řízení": ("soud", "odsouz", "rozsud", "žalob", "řízení", "výnos", "nařízen"),
}
EVENT_FIELDS = ("udalost", "datum", "misto", "ucastnici", "vysledek", "citace")
FIELD_SPEC = {"udalost": {"type": "str"}, "datum": {"type": "date"}, "misto": {"type": "str", "verbatim": True},
              "ucastnici": {"type": "list"}, "vysledek": {"type": "str"}, "citace": {"type": "str", "verbatim": True}}
_ISO = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_YEAR = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)")


def event_fields(p: dict) -> list[str]:
    f = p.get("fields", ["udalost", "datum", "misto", "citace"])
    if isinstance(f, str):
        f = [x.strip() for x in f.strip("[]").split(",") if x.strip()]
    if any(x not in EVENT_FIELDS for x in f) or "udalost" not in f:
        raise Skip(f"fields {f!r}: a subset of {EVENT_FIELDS} with udalost")
    return [x for x in EVENT_FIELDS if x in f]


class EventsPassage(GenericSampler):
    """generic_text; the requested fields drawn from the spec's `field_sets` ({"udalost datum
    citace": weight, ...}; a list parameter cannot be a choice key), else the parameter; for
    event_filter type/topic an event filter drawn from the inventory, the hinted ones (keyword
    stems in the text) preferred in `hint_share` of the instances."""
    name = "events_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        p = dict(inst["parameters"])
        if spec.get("field_sets"):
            sets, ws = zip(*spec["field_sets"].items())
            p["fields"] = ctx.rng(task["id"], "fields", doc["id"]).choices(sets, ws)[0].split()
        p["fields"] = event_fields(p)
        text = inst["input"]["text"]
        n_hits = sum(_hits(text, st) for st in EVENT_FILTERS.values())
        cue = n_hits >= 2 or bool(_YEAR.search(text)) and n_hits >= 1
        if not cue and ctx.u(task["id"], "cue", doc["id"]) >= spec.get("plain_share", 0.15):
            return None                     # a passage without a cue: kept with probability plain_share
        stratum = {**stratum, "cue": "event" if cue else "plain"}
        if p.get("event_filter", "none") == "none":
            return make_instance(task_id=task["id"], parameters=p, input=inst["input"], sources=inst["sources"],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum)
        rng = ctx.rng(task["id"], "filter", doc["id"])
        hits = {f: _hits(text, st) for f, st in EVENT_FILTERS.items()}
        hinted = sorted((f for f, k in hits.items() if k), key=lambda f: (-hits[f], f))
        if hinted and rng.random() < spec.get("hint_share", 0.75):
            kind, chosen = "hinted", hinted[0]
        else:
            kind, chosen = "random", rng.choice(sorted(EVENT_FILTERS))
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "event_filter": chosen},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "filter_hint": kind},
                             derived=[{"field": "event_filter", "kind": "given", "rule": "event_filter_draw"}])


EVENTS_PROMPT = """List the events reported in the Czech text below{filter}.

An event is something that happened or is reported to happen at a particular time: one record per
finite predicate describing a change (a construction, an election, a fire, a birth, a death, an
appointment, a founding, a publication, a meeting, a visit, a decision, ...). Descriptions of
states, properties, opinions, decisions of attitude ("rozhodujeme se pro Evropu"), general
statements and mere references to a document ("zákon ze dne 19. prosince 1918", a title) are not
events. Mentions of the same event are
merged into one record (keep the first citation). List every event of the text, not only the
dated ones; return an empty list only when the text reports no event at all (a pure description or
definition).

For each event:
- "udalost": a short Czech description of the event as a noun phrase or a short clause (at most 12
  words, in contemporary Czech, no date and no place in it) that says who or what it concerns, e.g.
  "narození Josefa Kajetána Tyla", "zvolení Nováka starostou", "otevření nové školy", not only
  "narození" or "účast v seriálu".
- "citace": the sentence or clause of the text that reports the event, copied exactly
  (characters, spelling and OCR errors as in the text; a continuous part of the text). A birth or
  death given only as a date in parentheses after a name ("(* 3. května 1820 v Praze)", "(1661–1743)")
  is an event too: its citation is that parenthesis content without the brackets.
- "datum_text": the date expression exactly as written in the citation, without a leading "v" or
  "ve" ("3. září 1891", "roku 1848", "květnu 1920" from "v květnu 1920"), or null if the
  citation has none. "datum": its value as YYYY, YYYY-MM or YYYY-MM-DD with exactly the precision
  written (no invented day or month); the year must be written in the citation. For a period
  ("od února do dubna 2003", "1914–1918") give the whole expression as datum_text and its
  beginning as datum. Use null for a relative date ("o týden později", "loni", "včera") and for a
  date without a written year.
- "misto": the geographical place where the event happened (a country, town, street, building or
  venue), copied exactly from the citation in the form written there, without a preposition
  ("Praze" from "v Praze"), or null if the citation does not state it. Not an institution, a
  person, an electoral district or the destination of a journey, and never an implied place.
- "ucastnici": the people, groups or institutions taking part, each named and copied exactly from
  the text (a name or a noun phrase, never a pronoun such as "on", "ho", "jeho"), as a list
  (possibly empty).
- "vysledek": the outcome in a few Czech words (who won, what was decided, how many votes), or null
  if the text does not state one; not a repetition of the description.

Records in the order of the text.

TEXT:
<<<
{text}
>>>

JSON: {"events": [{"udalost": "...", "citace": "...", "datum_text": null, "datum": null, "misto": null,
                    "ucastnici": [], "vysledek": null}]}"""

# a locative preposition in front of a date expression or a place ("v květnu 1920", "v Praze"):
# removed, the rest is still inside the citation (#66, #142 pilot: inconsistent datum_text, misto
# "v Praze"). Prepositions that change the meaning ("před rokem 1900", "od února", "do Egypta") stay.
_LEAD_PREP = {"date": re.compile(r"^(?:v|ve)\s+(?=\S)", re.I),
              "place": re.compile(r"^(?:v|ve|na|u|při)\s+(?=\S)", re.I)}
PRONOUNS = {"on", "ona", "ono", "oni", "ony", "ho", "jej", "jeho", "ji", "jí", "je", "jim", "jich", "jemu", "mu",
            "něj", "něho", "ní", "nich", "nim", "nimi", "ním", "já", "my", "vy", "ty", "se", "sebe", "který",
            "která", "které", "kteří", "jenž", "jež", "ten", "ta", "to", "ti", "ty"}


def strip_preposition(x: str | None, kind: str) -> str | None:
    if not x:
        return x
    y = _LEAD_PREP[kind].sub("", x, count=1).strip()
    return y or x


def iso_problem(iso: str, date_text: str) -> str | None:
    """A normalized ISO date against the date as written: day and month by position, the written
    precision kept, the year written in the date expression."""
    import datetime
    m = _ISO.match(iso)
    if not m:
        return f"datum {iso!r} is not YYYY, YYYY-MM or YYYY-MM-DD"
    y, mo, d = m.group(1), int(m.group(2) or 0), int(m.group(3) or 0)
    if y not in date_text:
        return f"the year {y} is not written in {date_text!r}"
    if d:
        try:
            datetime.date(int(y), mo, d)
        except ValueError:
            return f"{iso} is not a calendar date"
    wd, wm, parsed = written_date(date_text)
    if not parsed:
        return None
    if (wd or 0, wm or 0) != (d, mo):
        return (f"datum {iso!r} does not keep the date as written in {date_text!r} "
                f"(day {wd or '-'}, month {wm or '-'})")
    return None


class EventsTeacher(TeacherGenerator):
    name = "events_teacher"
    version = "3"           # 3: a leading locative preposition removed from datum_text and misto; pronoun participants
    #                         and letters of another script in udalost/vysledek rejected (#66)
    prompt_version = "events-3"     # 2: #142 pilot: every event, lifespan parentheses, dates without preposition,
    #                                 periods, misto a geographical place, named participants; 3 (after the re-trial):
    #                                 descriptions name what they concern, no attitudes or document references
    max_output_tokens = 2000
    SUPPORTED = {"event_filter": ("none", "type", "topic"), "n_documents": (1,)}
    checks = ("valid JSON; udalost non-empty, at most 12 words",
              "citace verbatim in the text (exact, or up to whitespace and line-break hyphenation); misto and the "
              "date expression inside the citation (a leading v/ve, for places also na/u/při, removed); every participant verbatim "
              "in the text and not a pronoun",
              "datum YYYY / YYYY-MM / YYYY-MM-DD with its year written in the date expression; day and month by "
              "position against the date as written (numeric, Roman or named month), the written precision kept; "
              "a date expression in another form (a feast day) keeps the teacher's value (a note)",
              "records ordered by their citation in code; an event listed twice (same citation and description) "
              "rejected; only the requested fields kept")
    diagnostics = ("date expressions the parser cannot read (feast days, 'počátkem roku'), normalized by the "
                   "teacher (notes)", "a place without a capitalized word ('v něm', 'studny') (notes)")
    limitations = ("single documents only (n_documents 2-3, the merging test, is not generated)",
                   "relative dates are null (no anchor-date resolution); dates without a written year are null",
                   "no judge pass and no NameTag participant check: completeness and the udalost description are the "
                   "teacher's")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != EventsPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {EventsPassage.name} sampler")

    def prompt_template(self):
        return EVENTS_PROMPT

    def request(self, inst):
        flt = inst["input"].get("event_filter")
        prompt = fill(EVENTS_PROMPT, text=inst["input"]["text"],
                      filter=f" that belong to this type or topic: „{flt}“ (list no other events)" if flt else "")
        return _request(prompt, self.budget(len(words(inst["input"]["text"])), 2.5), self.temperature)

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        evs = d.get("events")
        if not isinstance(evs, list):
            raise Reject('"events" must be a list')
        text = inst["input"]["text"]
        fields = event_fields(inst["parameters"])
        problems, rows, cites = [], [], set()
        for e in evs:
            if not isinstance(e, dict):
                problems.append("each event is an object")
                continue
            try:
                ud, cit, dt, iso = (_clean(e.get("udalost")), _clean(e.get("citace")), _clean(e.get("datum_text")),
                                    _clean(e.get("datum")))
                misto, vys = strip_preposition(_clean(e.get("misto")), "place"), _clean(e.get("vysledek"))
                dt = strip_preposition(dt, "date")
            except Reject as ex:
                problems.append(str(ex))
                continue
            parts = e.get("ucastnici") or []
            if not isinstance(parts, list) or not all(isinstance(x, str) for x in parts):
                problems.append('"ucastnici" must be a list of strings')
                continue
            parts = [x.strip(_EDGE) for x in parts if x.strip(_EDGE)]
            alien = foreign_letters((ud or "") + " " + (vys or ""), text)
            if alien:
                problems.append(f"udalost/vysledek {ud!r} contains letters of another script: {''.join(alien)}")
                continue
            pron = [x for x in parts if x.lower() in PRONOUNS]
            if pron:
                problems.append(f"participants {pron!r} are pronouns: name the participant as the text does or leave "
                                "it out")
                continue
            if not ud or len(words(ud)) > 12:
                problems.append(f"udalost {ud!r} must be a description of at most 12 words")
                continue
            if not cit:
                problems.append(f"event {ud!r} has no citace")
                continue
            loc = find(text, cit)
            if not loc:
                problems.append(f"citace {cit[:60]!r} is not copied exactly from the text")
                continue
            cit = text[loc[0][0]:loc[0][1]]
            if (cit, ud.casefold()) in cites:
                problems.append(f"event {ud!r} listed twice (merge mentions of one event)")
                continue
            cites.add((cit, ud.casefold()))
            if misto and not find(cit, misto):
                problems.append(f"misto {misto!r} is not written in its citation")
            elif misto:
                misto = _exact(cit, misto)
                if not any(c.isupper() for c in misto):
                    self.note(f"diagnostic: misto {misto!r} has no capitalized word")
            if dt and not find(cit, dt):
                problems.append(f"datum_text {dt!r} is not written in its citation")
            missing = [x for x in parts if not find(text, x)]
            for x in missing:
                problems.append(f"participant {x!r} is not copied exactly from the text")
            parts = [_exact(text, x) for x in parts if x not in missing]
            if iso:
                if not dt:
                    problems.append(f"datum {iso!r} without datum_text")
                else:
                    bad = iso_problem(iso, dt)
                    if bad:
                        problems.append(bad)
                    elif not written_date(dt)[2]:
                        self.note(f"diagnostic: date {dt!r} normalized by the teacher as {iso}")
            elif dt and _YEAR.search(dt) and written_date(dt)[2]:
                problems.append(f"datum_text {dt!r} has a written year: give datum")
            rec = {"udalost": ud, "datum": iso, "misto": misto, "ucastnici": parts, "vysledek": vys, "citace": cit}
            rows.append((loc[0][0], {k: rec[k] for k in fields}, dt))
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        rows.sort(key=lambda r: r[0])
        target = {"fields": {k: dict(FIELD_SPEC[k]) for k in fields}, "records": [r[1] for r in rows]}
        target["date_expressions"] = [r[2] for r in rows]
        return target

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = []
        for r in target["records"]:
            if "citace" in r and not find(text, r["citace"]):
                p.append(f"citace {r['citace'][:40]!r} not in the text")
            if r.get("misto") and not find(text, r["misto"]):
                p.append(f"misto {r['misto']!r} not in the text")
        return p


SAMPLERS = [CustomEntitiesPassage(), RelationsPassage(), EventsPassage()]
GENERATORS = [CustomEntitiesTeacher, RelationsTeacher, EventsTeacher]
