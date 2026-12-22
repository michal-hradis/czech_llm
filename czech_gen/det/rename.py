"""Renaming a specified person with Czech inflection (#58): rw.entity_replace.

The user names one person (first name and surname, in the nominative) and a new name of the same
gender; every mention of that person is to be replaced in the grammatical case of the mention,
everything else stays. This is not literal string replacement (rw.selective_edit): the old name
occurs in several case forms, and the new name must take the same case.

Bootstrapping route (deterministic, complete annotation): passages are built in code from
case-diverse sentence templates (all seven cases, prepositions, agreeing verbs and titles) about
the target person and 0-3 distractor people, from a small explicit declension table of regular
Czech first names and surnames (no general morphology engine). Distractors are another person,
one with the same first name, a family member with the same surname of the other gender
(Nováková next to Novák), one with a similar surname (Nováček) or one with the same surname and
another first name. Mentions are the full name, or (mention_style full_and_surname) the title and
surname (pan Novák, s panem Novákem, „Pane Nováku, …“) after a first full mention; a surname alone
is used only when no other person of the text has that surname and gender, so the reference is
unambiguous. n_mentions 0 gives texts where only the distractors occur (the text stays as it is).

Two backgrounds, drawn per record (spec synthetic_share): a short synthetic passage of the
template sentences and neutral filler sentences (route synthetic; the sampled document is only
the sampling unit), or the template sentences inserted at sentence ends of a clean contemporary
passage that contains no form of any surname of the table (route insertion). The insertion is a
recorded replace_spans transform; the recipe lists every mention (person, case, form, position),
so the target is a function of the sources and the recipe.

Conventions: in the dative and locative of a full male name, the first name takes -u and only
the surname -ovi (Janu Novákovi, o Petru Svobodovi), as the codified norm prefers; a title is
not part of the mention (pan, paní stay; the gender does not change). Real natural text with a
teacher (or UD gold proper nouns) is a later route.
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, apply_edits, check_text_edit, clean_kind, main_text

CASES = ("nom", "gen", "dat", "acc", "voc", "loc", "ins")


def _forms(table: dict[str, str]) -> dict[str, dict[str, str]]:
    out = {}
    for nom, s in table.items():
        f = s.split("|")
        assert len(f) == 7 and f[0] == nom, nom
        out[nom] = dict(zip(CASES, f))
    return out


# nominative | genitive | dative | accusative | vocative | locative | instrumental
# dative and locative of male first names: the form before a surname (Janu Novákovi)
MALE_FIRST = _forms({
    "Jan": "Jan|Jana|Janu|Jana|Jane|Janu|Janem",
    "Petr": "Petr|Petra|Petru|Petra|Petře|Petru|Petrem",
    "Pavel": "Pavel|Pavla|Pavlu|Pavla|Pavle|Pavlu|Pavlem",
    "Tomáš": "Tomáš|Tomáše|Tomáši|Tomáše|Tomáši|Tomáši|Tomášem",
    "Jiří": "Jiří|Jiřího|Jiřímu|Jiřího|Jiří|Jiřím|Jiřím",
    "Martin": "Martin|Martina|Martinu|Martina|Martine|Martinu|Martinem",
    "Karel": "Karel|Karla|Karlu|Karla|Karle|Karlu|Karlem",
    "Josef": "Josef|Josefa|Josefu|Josefa|Josefe|Josefu|Josefem",
    "Lukáš": "Lukáš|Lukáše|Lukáši|Lukáše|Lukáši|Lukáši|Lukášem",
    "Ondřej": "Ondřej|Ondřeje|Ondřeji|Ondřeje|Ondřeji|Ondřeji|Ondřejem",
    "Michal": "Michal|Michala|Michalu|Michala|Michale|Michalu|Michalem",
    "David": "David|Davida|Davidu|Davida|Davide|Davidu|Davidem",
})
FEMALE_FIRST = _forms({
    "Eva": "Eva|Evy|Evě|Evu|Evo|Evě|Evou",
    "Jana": "Jana|Jany|Janě|Janu|Jano|Janě|Janou",
    "Marie": "Marie|Marie|Marii|Marii|Marie|Marii|Marií",
    "Lucie": "Lucie|Lucie|Lucii|Lucii|Lucie|Lucii|Lucií",
    "Petra": "Petra|Petry|Petře|Petru|Petro|Petře|Petrou",
    "Hana": "Hana|Hany|Haně|Hanu|Hano|Haně|Hanou",
    "Kateřina": "Kateřina|Kateřiny|Kateřině|Kateřinu|Kateřino|Kateřině|Kateřinou",
    "Lenka": "Lenka|Lenky|Lence|Lenku|Lenko|Lence|Lenkou",
    "Tereza": "Tereza|Terezy|Tereze|Terezu|Terezo|Tereze|Terezou",
    "Alena": "Alena|Aleny|Aleně|Alenu|Aleno|Aleně|Alenou",
    "Zuzana": "Zuzana|Zuzany|Zuzaně|Zuzanu|Zuzano|Zuzaně|Zuzanou",
    "Martina": "Martina|Martiny|Martině|Martinu|Martino|Martině|Martinou",
})
MALE_SURNAMES = _forms({
    "Novák": "Novák|Nováka|Novákovi|Nováka|Nováku|Novákovi|Novákem",
    "Dvořák": "Dvořák|Dvořáka|Dvořákovi|Dvořáka|Dvořáku|Dvořákovi|Dvořákem",
    "Horák": "Horák|Horáka|Horákovi|Horáka|Horáku|Horákovi|Horákem",
    "Svoboda": "Svoboda|Svobody|Svobodovi|Svobodu|Svobodo|Svobodovi|Svobodou",
    "Procházka": "Procházka|Procházky|Procházkovi|Procházku|Procházko|Procházkovi|Procházkou",
    "Kučera": "Kučera|Kučery|Kučerovi|Kučeru|Kučero|Kučerovi|Kučerou",
    "Růžička": "Růžička|Růžičky|Růžičkovi|Růžičku|Růžičko|Růžičkovi|Růžičkou",
    "Fiala": "Fiala|Fialy|Fialovi|Fialu|Fialo|Fialovi|Fialou",
    "Černý": "Černý|Černého|Černému|Černého|Černý|Černém|Černým",
    "Veselý": "Veselý|Veselého|Veselému|Veselého|Veselý|Veselém|Veselým",
    "Pokorný": "Pokorný|Pokorného|Pokornému|Pokorného|Pokorný|Pokorném|Pokorným",
    "Němec": "Němec|Němce|Němcovi|Němce|Němče|Němcovi|Němcem",
    "Marek": "Marek|Marka|Markovi|Marka|Marku|Markovi|Markem",
    "Jelínek": "Jelínek|Jelínka|Jelínkovi|Jelínka|Jelínku|Jelínkovi|Jelínkem",
    "Král": "Král|Krále|Královi|Krále|Králi|Královi|Králem",
    "Beneš": "Beneš|Beneše|Benešovi|Beneše|Beneši|Benešovi|Benešem",
    "Zeman": "Zeman|Zemana|Zemanovi|Zemana|Zemane|Zemanovi|Zemanem",
    # similar surnames (distractors of Novák, Horák, Dvořák, Král, Marek)
    "Nováček": "Nováček|Nováčka|Nováčkovi|Nováčka|Nováčku|Nováčkovi|Nováčkem",
    "Horáček": "Horáček|Horáčka|Horáčkovi|Horáčka|Horáčku|Horáčkovi|Horáčkem",
    "Dvořáček": "Dvořáček|Dvořáčka|Dvořáčkovi|Dvořáčka|Dvořáčku|Dvořáčkovi|Dvořáčkem",
    "Králík": "Králík|Králíka|Králíkovi|Králíka|Králíku|Králíkovi|Králíkem",
    "Mareš": "Mareš|Mareše|Marešovi|Mareše|Mareši|Marešovi|Marešem",
})
# the female surname of each family (adjectival declension: -á, -é, -é, -ou, -á, -é, -ou)
FEMALE_OF = {"Novák": "Nováková", "Dvořák": "Dvořáková", "Horák": "Horáková", "Svoboda": "Svobodová",
             "Procházka": "Procházková", "Kučera": "Kučerová", "Růžička": "Růžičková", "Fiala": "Fialová",
             "Černý": "Černá", "Veselý": "Veselá", "Pokorný": "Pokorná", "Němec": "Němcová", "Marek": "Marková",
             "Jelínek": "Jelínková", "Král": "Králová", "Beneš": "Benešová", "Zeman": "Zemanová",
             "Nováček": "Nováčková", "Horáček": "Horáčková", "Dvořáček": "Dvořáčková", "Králík": "Králíková",
             "Mareš": "Marešová"}
SIMILAR = {"Novák": "Nováček", "Horák": "Horáček", "Dvořák": "Dvořáček", "Král": "Králík", "Marek": "Mareš"}
SIMILAR.update({FEMALE_OF[a]: FEMALE_OF[b] for a, b in list(SIMILAR.items())})
SIMILAR_ONLY = {"Nováček", "Horáček", "Dvořáček", "Králík", "Mareš"}   # never a target or new name


def female_surname(nom: str) -> dict[str, str]:
    if not nom.endswith("á"):
        raise ValueError(nom)
    st = nom[:-1]
    return dict(zip(CASES, [nom, st + "é", st + "é", st + "ou", nom, st + "é", st + "ou"]))


FEMALE_SURNAMES = {f: female_surname(f) for f in FEMALE_OF.values()}
TITLE = {False: dict(zip(CASES, ["pan", "pana", "panu", "pana", "pane", "panu", "panem"])),
         True: dict(zip(CASES, ["paní"] * 7))}
GENDERS = ("male", "female")
STYLES = ("full_name", "full_and_surname")


def firsts(female: bool) -> dict:
    return FEMALE_FIRST if female else MALE_FIRST


def surnames(female: bool) -> dict:
    return FEMALE_SURNAMES if female else MALE_SURNAMES


def family_of(last: str) -> str:
    """The family's male surname (the key of FEMALE_OF) of a male or female surname."""
    return next((m for m, f in FEMALE_OF.items() if f == last), last)


def full(person: dict, case: str) -> str:
    return firsts(person["female"])[person["first"]][case] + " " + surnames(person["female"])[person["last"]][case]


def surname(person: dict, case: str) -> str:
    return surnames(person["female"])[person["last"]][case]


def mention_text(person: dict, case: str, form: str) -> str:
    return full(person, case) if form == "full" else surname(person, case)


# ----------------------------------------------------------------------------- sentence templates
# {1:case} / {2:case}: a mention of person 1 / 2 (full name, or title + surname); {1:voc}: the
# surname alone in an address with its own title; [1:m/f]: words agreeing with person 1's gender;
# [1:T]: the title of person 1 in the case of the slot that follows (only before a surname mention)
TEMPLATES = [
    "{1:nom} [1:přišel/přišla] na schůzi o něco dříve.",
    "Ráno {1:nom} [1:odjel/odjela] vlakem do krajského města.",
    "Na dotazy novinářů [1:odpovídal/odpovídala] {1:nom}.",
    "Projekt od samého začátku [1:vedl/vedla] {1:nom}.",
    "{1:nom} [1:předal/předala] {2:dat} dopis od starosty.",
    "{1:nom} [1:pozval/pozvala] na oslavu také {2:acc}.",
    "Bez pomoci {1:gen} by se oprava nepodařila.",
    "Návrh {1:gen} výbor nakonec schválil.",
    "Do kanceláře {1:gen} přišel dopis z ministerstva.",
    "Podle {1:gen} je potřeba začít co nejdříve.",
    "U {1:gen} se sešli všichni členové spolku.",
    "Starosta poděkoval {1:dat} za odvedenou práci.",
    "Díky {1:dat} se akce nakonec vydařila.",
    "Kvůli {1:dat} se jednání o hodinu posunulo.",
    "Proti {1:dat} se postavila většina zastupitelů.",
    "Na chodbě potkali {1:acc} až po obědě.",
    "Výbor zvolil {1:acc} [1:předsedou/předsedkyní].",
    "Pro {1:acc} to byl náročný den.",
    "Na {1:acc} čekali přes půl hodiny.",
    "„[1:Pane/Paní] {1:voc}, máte chvíli?“ zeptala se sekretářka.",
    "„Děkujeme, [1:pane/paní] {1:voc},“ řekl ředitel na závěr.",
    "O {1:loc} se v obci hodně mluvilo.",
    "V dopise se psalo hlavně o {1:loc}.",
    "Po {1:loc} převzal funkci [1:jeho/její] zástupce.",
    "S {1:ins} se pak setkal starosta.",
    "Rozhovor s {1:ins} trval téměř hodinu.",
    "Za {1:ins} přišli večer dva sousedé.",
    "Před {1:ins} vystoupil ředitel školy.",
    "Mezi {1:ins} a {2:ins} panovala shoda.",
    "Spor mezi {1:ins} a {2:ins} se táhl celé léto.",
    "Na schůzi [1:dorazil/dorazila] {1:nom} spolu s {2:ins}.",
]
FILLERS = ["Schůze se konala v sále kulturního domu.", "Počasí tentokrát přálo.",
           "Program se protáhl až do večera.", "Na závěr se podávalo občerstvení.",
           "Účast byla vyšší, než se čekalo.", "Hlavním tématem byla oprava místní školy.",
           "O výsledku se bude hlasovat na příštím jednání.", "Zápis bude zveřejněn na úřední desce."]
_SLOT = re.compile(r"\{([12]):(\w+)\}|\[([12]):([^\]/]*)/([^\]]*)\]")


_PREP_S = re.compile(r"(?<!\w)([sS])(e?) $")


def needs_se(mention: str) -> bool:
    """The preposition s is vocalized (se) before a word starting with s, z, š or ž."""
    return mention[:1].lower() in "szšž"


def vocalize(before: str, mention: str) -> str:
    """The text before a mention with a final s / se in the form the mention needs."""
    m = _PREP_S.search(before)
    if not m:
        return before
    return before[:m.start()] + m.group(1) + ("e" if needs_se(mention) else "") + " "


def template_slots(t: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in _SLOT.finditer(t) if m.group(1)]


def realize(template: str, people: dict[str, dict], forms: dict[str, str]) -> list:
    """The sentence as parts: plain strings and (person index, case, form, text) mentions.
    people maps slot "1"/"2" to the person; forms maps the slot to full / title (title + surname)."""
    parts, cur = [], 0
    for m in _SLOT.finditer(template):
        parts.append(template[cur:m.start()])
        if m.group(1):
            who, case = people[m.group(1)], m.group(2)
            if case == "voc":
                nxt = surname(who, case)
            elif forms[m.group(1)] == "title":
                nxt = TITLE[who["female"]][case]
            else:
                nxt = full(who, case)
            parts[-1] = vocalize(parts[-1], nxt)      # s / se fitting the next word
            if case == "voc":
                parts.append((who["idx"], case, "surname", surname(who, case)))
            elif forms[m.group(1)] == "title":
                parts.append(TITLE[who["female"]][case] + " ")
                parts.append((who["idx"], case, "surname", surname(who, case)))
            else:
                parts.append((who["idx"], case, "full", full(who, case)))
        else:
            parts.append(m.group(5) if people[m.group(3)]["female"] else m.group(4))
        cur = m.end()
    parts.append(template[cur:])
    # sentence-initial capital (a title or an agreeing word may start the sentence)
    for i, p in enumerate(parts):
        if isinstance(p, str) and p:
            q = p.lstrip("„")
            parts[i] = p[:len(p) - len(q)] + q[:1].upper() + q[1:]
            break
        if isinstance(p, tuple):
            break
    return parts


# ----------------------------------------------------------------------------- people

def draw_person(rng, female: bool, exclude_last: set, exclude_first: set = frozenset(), last: str | None = None) -> dict:
    fs = [f for f in sorted(firsts(female)) if f not in exclude_first]
    first = rng.choice(fs)
    if last is None:
        pool = [s for s in sorted(surnames(female)) if family_of(s) not in exclude_last
                and family_of(s) not in SIMILAR_ONLY]
        last = rng.choice(pool)
    return {"first": first, "last": last, "female": female}


def distractor(kind: str, target: dict, rng, used_families: set) -> dict | None:
    f = target["female"]
    if kind == "other":
        return draw_person(rng, rng.random() < 0.5, used_families)
    if kind == "same_first":
        return draw_person(rng, f, used_families, last=None) | {"first": target["first"]}
    if kind == "family":
        fam = family_of(target["last"])
        last = fam if f else FEMALE_OF[fam]
        return draw_person(rng, not f, set(), last=last)
    if kind == "similar_surname":
        sim = SIMILAR.get(target["last"])
        if sim is None:
            return None
        g = rng.random() < 0.5
        last = sim if g == f else (FEMALE_OF[family_of(sim)] if not f else family_of(sim))
        return draw_person(rng, g, set(), last=last)
    if kind == "same_surname":
        return draw_person(rng, f, set(), {target["first"]}, last=target["last"])
    raise ValueError(kind)


DISTRACTOR_KINDS = ("other", "same_first", "family", "similar_surname", "same_surname")


def _weighted(rng, weights: dict):
    items = [(k, w) for k, w in weights.items() if w]
    x = rng.random() * sum(w for _, w in items)
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def build_sentences(rng, people: list[dict], n_mentions: int, style: str, spec: dict) -> list[list] | None:
    """Sentences (as parts) mentioning the target (people[0]) n_mentions times and each distractor
    1-2 times. A person's first mention is the full name; later ones may be title + surname (or a
    vocative address) under full_and_surname when the surname is unambiguous in the text."""
    for i, p in enumerate(people):
        p["idx"] = i
    unambiguous = {i for i, p in enumerate(people)
                   if sum(1 for q in people if q["last"] == p["last"] and q["female"] == p["female"]) == 1}
    appearances = [0] * n_mentions + [i for i in range(1, len(people)) for _ in range(rng.randint(1, 2))]
    rng.shuffle(appearances)
    if not appearances:
        return None
    seen: set = set()
    used_t: set = set()
    sents = []
    one = [t for t in TEMPLATES if {s for s, _ in template_slots(t)} == {"1"}]
    two = [t for t in TEMPLATES if {s for s, _ in template_slots(t)} == {"1", "2"}]
    k = 0
    while k < len(appearances):
        a = appearances[k]
        b = appearances[k + 1] if k + 1 < len(appearances) else None
        use_two = b is not None and b != a and rng.random() < spec.get("pair_share", 0.3)
        whos = [a, b] if use_two else [a]
        forms = {}
        voc_ok = True
        for slot, i in zip("12", whos):
            later = i in seen
            surname_ok = style == "full_and_surname" and later and i in unambiguous
            forms[slot] = "title" if surname_ok and rng.random() < spec.get("surname_share", 0.6) else "full"
            voc_ok = voc_ok and surname_ok
        pool = two if use_two else one
        pool = [t for t in pool if "voc" not in t or (voc_ok and not use_two)]
        t = rng.choice([t for t in pool if t not in used_t] or pool)     # no template twice, if possible
        used_t.add(t)
        sents.append(realize(t, {s: people[i] for s, i in zip("12", whos)}, forms))
        seen.update(whos)
        k += 2 if use_two else 1
    return sents


def same_preposition(sents: list[list], new: dict) -> bool:
    """Renaming changes the name only: a mention of the target right after s / se must need the
    same preposition form under the new name (s Evou -> s Janou, never s Evou -> s Zuzanou)."""
    for parts in sents:
        for before, p in zip(parts, parts[1:]):
            if isinstance(p, tuple) and p[0] == 0 and isinstance(before, str) and _PREP_S.search(before):
                if needs_se(p[3]) != needs_se(mention_text(new, p[1], p[2])):
                    return False
    return True


def mentions_of(chunk_parts: list, base: int) -> tuple[str, list]:
    text, ms = "", []
    for p in chunk_parts:
        if isinstance(p, tuple):
            ms.append([p[0], p[1], p[2], base + len(text), base + len(text) + len(p[3])])
            text += p[3]
        else:
            text += p
    return text, ms


def all_surname_forms() -> set[str]:
    return {f for t in (MALE_SURNAMES, FEMALE_SURNAMES) for forms in t.values() for f in forms.values()}


_SURNAME_RE = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, all_surname_forms()), key=len, reverse=True)) + r")\b")


def has_table_surname(text: str) -> bool:
    return bool(_SURNAME_RE.search(text))


def compose(sents: list[list], rng, fillers: bool) -> tuple[str, list]:
    """A synthetic passage: the sentences in order, with 0-3 filler sentences, in 1-2 paragraphs."""
    items = list(sents)
    if fillers:
        for f in rng.sample(FILLERS, rng.randint(0, 3)):
            items.insert(rng.randint(0, len(items)), [f])
    cut = rng.randint(1, len(items) - 1) if len(items) > 3 and rng.random() < 0.5 else len(items)
    text, ms = "", []
    for i, s in enumerate(items):
        if i:
            text += "\n\n" if i == cut else " "
        t, m = mentions_of(s, len(text))
        text += t
        ms += m
    return text, ms


def insert_sentences(body: str, sents: list[list], rng) -> tuple[list, list] | None:
    """Zero-width insertion edits putting the sentences, in order, after sentence ends of the
    passage's paragraphs, and the mentions [person, case, form, start, end] in the result."""
    blocks = units.block_spans(body)
    ends = sorted({b for a, b in units.sentence_spans(body) if body[b - 1] in ".!?"
                   and any(x <= a and b <= y for x, y in blocks)})
    if not ends:
        return None
    slots = sorted(rng.choice(ends) for _ in sents)
    edits, mentions, shift = [], [], 0
    for pos in sorted(set(slots)):
        chunk = ""
        here = []
        for s in [s for p, s in zip(slots, sents) if p == pos]:
            chunk += " "
            t, m = mentions_of(s, len(chunk))
            chunk += t
            here += m
        for m in here:
            mentions.append([m[0], m[1], m[2], m[3] + pos + shift, m[4] + pos + shift])
        edits.append([pos, pos, chunk, "insert"])
        shift += len(chunk)
    return edits, mentions


class PersonMentions(DetSampler):
    """rw.entity_replace, deterministic route: a target person (gender parameter), a new name of
    the same gender, 0-3 distractor people (spec distractors {kind: weight}, n_distractors), and
    n_mentions mentions of the target in template sentences, as a synthetic passage (spec
    synthetic_share, default 0.5) or inserted into a clean contemporary passage that holds no
    surname of the table."""
    name = "person_mentions"
    version = "2"
    SUPPORTED = {"gender": GENDERS, "mention_style": STYLES}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "contemporary":
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rng = ctx.rng(task["id"], "rename", doc["id"])
        params.setdefault("gender", rng.choice(GENDERS))
        params.setdefault("mention_style", rng.choice(STYLES))
        if "n_mentions" not in params:
            params["n_mentions"] = int(_weighted(rng, spec.get("n_mentions") or {0: 1, 1: 2, 2: 3, 3: 3, 4: 2, 5: 1}))
        n = int(params["n_mentions"])
        female = params["gender"] == "female"
        target = draw_person(rng, female, set())
        new = draw_person(rng, female, {family_of(target["last"])}, {target["first"]})
        people = [target]
        weights = spec.get("distractors") or {"other": 2, "same_first": 1, "family": 2, "similar_surname": 2,
                                              "same_surname": 1}
        n_d = int(_weighted(rng, spec.get("n_distractors") or {0: 1, 1: 3, 2: 3, 3: 1}))
        if n == 0:
            n_d = max(n_d, 1)
        used = {family_of(target["last"]), family_of(new["last"])}
        kinds = []
        for _ in range(n_d):
            kind = _weighted(rng, {k: w for k, w in weights.items() if k not in kinds})
            d = distractor(kind, target, rng, used)
            if d is None or any(d["first"] == p["first"] and d["last"] == p["last"] for p in people):
                continue
            if family_of(d["last"]) == family_of(new["last"]):
                continue
            kinds.append(kind)
            used.add(family_of(d["last"]))
            people.append(d)
        if n == 0 and len(people) == 1:
            return None
        sents = build_sentences(rng, people, n, params["mention_style"], spec)
        if not sents or not same_preposition(sents, new):
            return None
        synthetic = rng.random() < spec.get("synthetic_share", 0.5)
        if synthetic:
            sp = units.sentence_spans(doc["text"])
            span = sp[0] if sp else (0, min(len(doc["text"]), 200))
            text, mentions = compose(sents, rng, fillers=True)
            tp = {"recipe": None}
        else:
            span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
            if span is None:
                return None
            body = doc["text"][span[0]:span[1]]
            if not looks_clean(body) or not ctx.text_ok(body, spec) or has_table_surname(body):
                return None
            ins = insert_sentences(body, sents, rng)
            if ins is None:
                return None
            edits, mentions = ins
            text = apply_transform("replace_spans", body, {"edits": edits})
            tp = {"edits": edits}
        if len(words(text)) > spec.get("max_words", 320):
            return None
        recipe = {"rule": f"{self.name}-{self.version}", "route": "synthetic" if synthetic else "insertion",
                  "people": [{k: p[k] for k in ("first", "last", "female")} for p in people],
                  "distractors": kinds, "new": {k: new[k] for k in ("first", "last", "female")},
                  "mentions": sorted(mentions, key=lambda m: m[3])}
        tp["recipe"] = recipe
        inp = {"text": text, "old": full(target, "nom"), "new": full(new, "nom"),
               "old_acc": full(target, "acc"), "new_acc": full(new, "acc")}
        if synthetic:
            derived = [{"field": "text", "kind": "generated", "method": "deterministic",
                        "generator": self.name, "generator_version": self.version, "from": ["sampling_unit"],
                        "rule": "sentence templates about the target and distractor people (explicit declension "
                                "table) with neutral fillers; the sampled document is only the sampling unit, "
                                "none of its text is used",
                        "params": tp}]
            sources = [source_ref(doc, span, "context", "sampling_unit")]
        else:
            derived = [{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}]
            sources = [source_ref(doc, span, "main", "text")]
        for f, rule in (("old", "the person to rename, nominative (part of the instruction)"),
                        ("new", "the new name, nominative (part of the instruction)"),
                        ("old_acc", "the person to rename, accusative (part of the instruction)"),
                        ("new_acc", "the new name, accusative (part of the instruction)")):
            derived.append({"field": f, "kind": "given", "rule": rule})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _derivation(instance: dict) -> dict:
    d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
    ok = d is not None and "mentions" in ((d.get("params") or {}).get("recipe") or {}) and (
        d.get("transform") == "replace_spans" or d.get("kind") == "generated")
    if not ok:
        raise Reject("the input is not a recorded person-mention construction")
    return d


def rename_edits(text: str, recipe: dict) -> list[dict]:
    people, new = recipe["people"], recipe["new"]
    out = []
    for i, case, form, a, b in sorted(recipe["mentions"], key=lambda m: m[3]):
        if i != 0:
            continue
        out.append({"start": a, "end": b, "original": text[a:b],
                    "replacement": mention_text(new, case, form), "type": "entity_replace", "case": case})
    return out


class RenameTarget(LocalGenerator):
    """text_edit: every mention of the target person replaced by the new name in the same case
    and form (full name, or surname after a title / in an address)."""
    name = "rename_target"
    version = "1"
    method = "deterministic"
    tools = {"declension": "czech_gen.det.rename (explicit declension table of regular Czech names)"}

    def target(self, instance):
        text = instance["input"]["text"]
        edits = rename_edits(text, _derivation(instance)["params"]["recipe"])
        return {"text": apply_edits(text, edits), "edits": edits}

    def validate(self, rec, target):
        inp, par = rec["input"], rec["parameters"]
        p = check_text_edit(inp["text"], target, {"entity_replace"})
        try:
            d = _derivation(rec)
        except Reject as e:
            return p + [str(e)]
        r = d["params"]["recipe"]
        people, new, text = r["people"], r["new"], inp["text"]
        tgt = people[0]
        if inp.get("old") != full(tgt, "nom") or inp.get("new") != full(new, "nom") or \
                inp.get("old_acc") != full(tgt, "acc") or inp.get("new_acc") != full(new, "acc"):
            p.append("the given names do not match the recipe")
        if new["female"] != tgt["female"] or family_of(new["last"]) in {family_of(x["last"]) for x in people}:
            p.append("the new name changes the gender or collides with a surname of the text")
        if sum(1 for m in r["mentions"] if m[0] == 0) != int(par["n_mentions"]):
            p.append("the target's mentions differ from n_mentions")
        if par.get("gender") != ("female" if tgt["female"] else "male"):
            p.append("the gender parameter does not match the target")
        for i, case, form, a, b in r["mentions"]:
            if text[a:b] != mention_text(people[i], case, form):
                p.append(f"mention {text[a:b]!r} is not the {case} {form} form of person {i}")
            if form == "surname" and par.get("mention_style") != "full_and_surname":
                p.append("a surname mention under mention_style full_name")
        out = target.get("text", "")
        for case in CASES:      # the old full name never survives; distractor mentions all do
            if re.search(r"(?<!\w)" + re.escape(full(tgt, case)) + r"(?!\w)", out):
                p.append(f"the old name survives in the output ({case})")
        spans = {(e.get("start"), e.get("end")) for e in target.get("edits") or []}
        if spans != {(a, b) for i, _c, _f, a, b in r["mentions"] if i == 0}:
            p.append("the edits are not exactly the mentions of the person")
        for i, _c, _f, a, b in r["mentions"]:
            if i and any(s < b and a < e for s, e in spans):
                p.append(f"the distractor mention {text[a:b]!r} was changed")
        edits_at = {e.get("start"): e.get("replacement", "") for e in target.get("edits") or []}
        for i, _c, _f, a, b in r["mentions"]:   # s / se fits the mention before and after renaming
            m = _PREP_S.search(text, max(0, a - 4), a)
            if m and (bool(m.group(2)) != needs_se(text[a:b]) or
                      (i == 0 and bool(m.group(2)) != needs_se(edits_at.get(a, text[a:b])))):
                p.append(f"the preposition before {text[a:b]!r} does not fit the name")
        masked, cur = [], 0     # complete annotation: no surname of the table outside the mentions
        for _i, _c, _f, a, b in sorted(r["mentions"], key=lambda m: m[3]):
            masked.append(text[cur:a])
            cur = b
        masked.append(text[cur:])
        if has_table_surname(" ¤ ".join(masked)):
            p.append("a surname of the table occurs outside the recorded mentions")
        if d.get("kind") != "generated" and has_table_surname(main_text(self.pool, rec)):
            p.append("the source passage itself holds a surname of the table")
        return p


SAMPLERS = [PersonMentions()]
GENERATORS = [RenameTarget]
TASKS = {"rw.entity_replace": ("person_mentions", "rename_target")}
