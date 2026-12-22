"""Anonymization of requested identifier types with known targets (#28): rw.anonymize.

Two routes, drawn per record (spec synthetic_share):

* insertion (real background): a clean contemporary passage gets 1-4 short carrier sentences (or a contact block) with
synthetic identifiers of known types inserted at sentence or paragraph boundaries: phone
numbers, e-mail addresses, birth dates, personal ID numbers (rodné číslo, ID card), bank
accounts and postal addresses, plus distractors that are never requested (other dates, case
reference numbers) and identifiers of the types that are not requested. The instruction names
the requested types; every mention of them is replaced by the requested convention, everything
else stays.

The insertion is recorded as a replace_spans transform of the source span (zero-width edits),
and its recipe lists every inserted identifier with its type and position in the input, so the
target is a function of the sources and the recipe. Passages that already contain anything that
looks like an identifier (digit groups, e-mails, birth or address cues) are not used: the only
identifiers in the input are the known ones.

The screen is a heuristic: it cannot guarantee that a real passage holds no requested
identifier (e.g. an address cued by a town only), so this route's annotation is complete only as
far as the screen goes (docs/generation_deterministic.md).

* synthetic (fully controlled): the background is a short notice, letter or minutes assembled
from a fixed pool of neutral sentences with no identifier, digit or identifier cue, so every
identifier in the input is one of the recorded ones. The sampled document is only the sampling
unit (a context source for split, exclusion and component accounting); none of its text is used.
Empty cases (nothing requested in the text, optionally nothing at all) are included.

Values are synthetic and marked as such: e-mails use reserved example domains (RFC 2606/6761),
rodná čísla and bank accounts deliberately fail their mod-11 checks, so a generated value is never
a valid real identifier of those kinds. Phone and ID card numbers have no public check, so they are
random strings in realistic formats, not drawn from any directory.

Person names are only context here (never requested): name pseudonymization with inflection
needs coreference and morphology (#58, the catalogue's teacher route).
"""

from __future__ import annotations

import re
import unicodedata

from czech_bench.text import looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, apply_edits, check_text_edit, clean_kind, main_text

TYPES = ("phone_numbers", "emails", "birth_dates", "id_numbers", "bank_accounts", "addresses")
DISTRACTOR_ONLY = ("other_date", "reference")
MODES = ("placeholder", "marker", "mask")
MARKER = "[ANONYMIZOVÁNO]"
LABELS = {"phone_numbers": "TELEFON", "emails": "E-MAIL", "birth_dates": "DATUM NAROZENÍ",
          "id_numbers": "IDENTIFIKAČNÍ ČÍSLO", "bank_accounts": "ÚČET", "addresses": "ADRESA"}
# accusative plural, as the instruction names them (alternatives drawn per record)
NAMES = {"phone_numbers": ["telefonní čísla", "telefonní kontakty"],
         "emails": ["e-mailové adresy", "e-maily"],
         "birth_dates": ["data narození"],
         "id_numbers": ["rodná čísla a čísla osobních dokladů", "osobní identifikační čísla (rodná čísla, čísla dokladů)"],
         "bank_accounts": ["čísla bankovních účtů", "bankovní účty"],
         "addresses": ["poštovní adresy", "adresy bydliště a doručovací adresy", "poštovní adresy (bydliště, doručení)"]}

# ----------------------------------------------------------------------------- synthetic people

MALE = [("Jan", "Novák"), ("Petr", "Svoboda"), ("Tomáš", "Dvořák"), ("Martin", "Černý"), ("Jiří", "Procházka"),
        ("Pavel", "Kučera"), ("Lukáš", "Veselý"), ("Ondřej", "Horák"), ("Jakub", "Němec"), ("Michal", "Pokorný"),
        ("Karel", "Marek"), ("David", "Pospíšil"), ("Vojtěch", "Hájek"), ("Filip", "Král"), ("Roman", "Jelínek")]
FEMALE = [("Jana", "Malá"), ("Eva", "Růžičková"), ("Lucie", "Benešová"), ("Kateřina", "Fialová"),
          ("Tereza", "Sedláčková"), ("Petra", "Doležalová"), ("Markéta", "Zemanová"), ("Hana", "Kolářová"),
          ("Lenka", "Navrátilová"), ("Veronika", "Čermáková"), ("Alena", "Urbanová"), ("Martina", "Vaněčková"),
          ("Zuzana", "Blažková"), ("Monika", "Kříž"), ("Barbora", "Kopecká")]
# reserved for examples (RFC 2606, RFC 6761): never a real mailbox
DOMAINS = ["example.com", "example.org", "example.net", "posta.example", "mail.example", "firma.example",
           "obec.example", "skola.example"]
STREETS = ["Nádražní", "Školní", "Husova", "Komenského", "Palackého", "Masarykova", "Zahradní", "Lipová", "Krátká",
           "Polní", "Na Výsluní", "U Potoka", "Družstevní", "Sokolská", "Tyršova", "Jiráskova", "Smetanova",
           "Havlíčkova", "Revoluční", "Pražská", "Za Humny", "K Lesu"]
TOWNS = [("Kolín", "280 02"), ("Písek", "397 01"), ("Třebíč", "674 01"), ("Vsetín", "755 01"), ("Beroun", "266 01"),
         ("Tábor", "390 02"), ("Žatec", "438 01"), ("Šumperk", "787 01"), ("Hodonín", "695 01"), ("Přerov", "750 02"),
         ("Kutná Hora", "284 01"), ("Chrudim", "537 01"), ("Brno", "602 00"), ("Praha 4", "140 00"),
         ("Ostrava", "702 00"), ("Jihlava", "586 01"), ("Klatovy", "339 01")]
VILLAGES = [("Lhota", "281 63"), ("Dolní Újezd", "569 61"), ("Petrovice", "262 55"), ("Horní Branná", "512 36")]
BANKS = ["0100", "0300", "0800", "2010", "0600", "5500", "3030", "6100", "2700"]
MONTHS = ["ledna", "února", "března", "dubna", "května", "června", "července", "srpna", "září", "října",
          "listopadu", "prosince"]


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).lower()


def _date(rng, y0: int, y1: int) -> tuple[int, int, int]:
    return rng.randint(1, 28), rng.randint(1, 12), rng.randint(y0, y1)


def fmt_date(d: int, m: int, y: int, style: int) -> str:
    return [f"{d}. {m}. {y}", f"{d}.{m}.{y}", f"{d}. {MONTHS[m - 1]} {y}", f"{d:02d}.{m:02d}.{y}"][style % 4]


def _mod11(digits: str, weights) -> int:
    return sum(int(c) * k for c, k in zip(digits.zfill(len(weights)), weights)) % 11


def birth_number(d: int, m: int, y: int, female: bool, rng) -> str:
    """A rodné číslo of the date in the real format, deliberately invalid: the ten-digit number is
    never divisible by 11, so it cannot be anyone's real number."""
    base = f"{y % 100:02d}{m + (50 if female else 0):02d}{d:02d}{rng.randint(0, 999):03d}"
    c = rng.choice([x for x in range(10) if int(base + str(x)) % 11])
    return f"{base[:6]}/{base[6:]}{c}"


def account_number(rng) -> str:
    """A bank account in the real format (optional prefix, number, bank code), deliberately invalid:
    the number fails the mod-11 check, so it cannot be a real account."""
    def invalid(n_digits: int) -> str:
        while True:
            s = str(rng.randint(10 ** (n_digits - 1), 10 ** n_digits - 1))
            if _mod11(s, ACCOUNT_WEIGHTS):
                return s
    num = invalid(rng.choice([8, 9, 10]))
    pre = str(rng.randint(10, 999999)) + "-" if rng.random() < 0.25 else ""
    return f"{pre}{num}/{rng.choice(BANKS)}"


ACCOUNT_WEIGHTS = [6, 3, 7, 9, 10, 5, 8, 4, 2, 1]


def phone(rng) -> str:
    first = rng.choice("67") if rng.random() < 0.7 else rng.choice("2345")
    d = first + "".join(str(rng.randint(0, 9)) for _ in range(8))
    style = rng.randint(0, 3)
    if style == 0:
        return f"{d[:3]} {d[3:6]} {d[6:]}"
    if style == 1:
        return f"+420 {d[:3]} {d[3:6]} {d[6:]}"
    if style == 2:
        return d
    return f"+420{d}"


def email(first: str, last: str, rng) -> str:
    f, l = _fold(first), _fold(last)
    local = rng.choice([f"{f}.{l}", f"{f[0]}{l}", f"{l}.{f}", f"{f}{l}{rng.randint(1, 99)}", f"{l}{rng.randint(50, 99)}"])
    return f"{local}@{rng.choice(DOMAINS)}"


def address(rng) -> str:
    if rng.random() < 0.2:
        v, psc = rng.choice(VILLAGES)
        return f"{v} {rng.randint(1, 250)}, {psc}" if rng.random() < 0.5 else f"{psc} {v} {rng.randint(1, 250)}"
    t, psc = rng.choice(TOWNS)
    num = f"{rng.randint(100, 3500)}/{rng.randint(1, 60)}" if rng.random() < 0.5 else str(rng.randint(1, 120))
    return f"{rng.choice(STREETS)} {num}, {psc} {t}" if rng.random() < 0.7 else f"{rng.choice(STREETS)} {num}, {t}"


def person(rng, used: set) -> dict:
    female = rng.random() < 0.5
    for _ in range(20):
        first, last = rng.choice(FEMALE if female else MALE)
        if last not in used:
            break
    used.add(last)
    bd = _date(rng, 1940, 2004)
    return {"name": f"{first} {last}", "female": female, "first": first, "last": last, "birth": bd}


def value_of(kind: str, who: dict | None, rng) -> str:
    if kind == "phone_numbers":
        return phone(rng)
    if kind == "emails":
        return email(who["first"], who["last"], rng) if who else \
            f"{rng.choice(['info', 'podatelna', 'kancelar', 'sekretariat', 'objednavky'])}@{rng.choice(DOMAINS)}"
    if kind == "birth_dates":
        return fmt_date(*who["birth"], rng.randint(0, 3))
    if kind == "id_numbers":
        if rng.random() < 0.7:
            return birth_number(*who["birth"], who["female"], rng)
        return str(rng.randint(100000000, 999999999))
    if kind == "bank_accounts":
        return account_number(rng)
    if kind == "addresses":
        return address(rng)
    if kind == "other_date":
        return fmt_date(*_date(rng, 2015, 2025), rng.randint(0, 3))
    if kind == "reference":
        return f"{rng.choice(['MMB', 'KUJCK', 'OU', 'SZ', 'MeÚ'])}/{rng.randint(100, 99999)}/{rng.randint(2015, 2025)}"
    raise ValueError(kind)


# a person's items: cue + value ({v}); birth cues agree in gender
CUES = {"phone_numbers": ["tel. {v}", "telefon {v}", "mobil {v}"],
        "emails": ["e-mail {v}", "e-mail: {v}"],
        "birth_dates": ["nar. {v}", "{narozen} {v}", "datum narození {v}"],
        "id_numbers": ["r. č. {v}", "rodné číslo {v}"],
        "id_card": ["č. OP {v}", "číslo občanského průkazu {v}"],
        "bank_accounts": ["č. ú. {v}", "číslo účtu {v}"],
        "addresses": ["bytem {v}", "trvale bytem {v}", "adresa {v}"]}
PERSON_FRAMES = ["Kontaktní osobou je {name}, {items}.", "Bližší informace podá {name}, {items}.",
                 "Za žadatele jedná {name}, {items}.", "Přihlášku podal{a} {name}, {items}.",
                 "Smlouvu za druhou stranu podepsal{a} {name}, {items}.", "Svědkem události byl{a} {name}, {items}.",
                 "Objednávku vyřizuje {name}, {items}."]
STANDALONE = {"phone_numbers": ["Informace získáte na telefonu {v}.", "Volejte na číslo {v}."],
              "emails": ["Dotazy posílejte na adresu {v}.", "Přihlášky zasílejte e-mailem na {v}."],
              "bank_accounts": ["Poplatek uhraďte na účet č. {v}.", "Příspěvky lze posílat na účet {v}."],
              "addresses": ["Podklady doručte na adresu {v}.", "Kancelář sídlí na adrese {v}."],
              "other_date": ["Žádost byla podána dne {v}.", "Lhůta pro připomínky končí {v}.",
                             "Schůzka se uskuteční {v}."],
              "reference": ["Věc je vedena pod č. j. {v}.", "Spis má číslo jednací {v}."]}
REPEAT = {"phone_numbers": ["V naléhavých případech volejte opět na {v}.", "Číslo {v} je k dispozici i o víkendu."],
          "emails": ["Odpověď zašlete také na {v}.", "Na adresu {v} lze poslat i přílohy."],
          "bank_accounts": ["Zálohu převeďte rovněž na účet {v}."],
          "addresses": ["Na adrese {v} se lze zastavit i osobně."]}
BLOCK_LABEL = {"phone_numbers": "Telefon", "emails": "E-mail", "birth_dates": "Datum narození",
               "id_numbers": "Rodné číslo", "id_card": "Číslo OP", "bank_accounts": "Číslo účtu",
               "addresses": "Adresa"}
PERSON_BOUND = ("birth_dates", "id_numbers")

# passages that may already hold an identifier (or cue one) are not used
_SUSPECT = re.compile(
    r"@|https?:|www\.|\d{3}\s?\d{3}\s?\d{3}|\d{6}/\d{3,4}|\b\d{5,10}/\d{4}\b|\b\d{3} \d{2}\b|\+\d|\*\s*\d"
    r"|\bnar(\.|oz|odil)|\bbytem\b|\btel\.|telefon|e-mail|\bč\. ?[pjú]\.|\br\. ?č\.|\bPSČ\b|\bulic[ie]\b", re.I)


def suspect(text: str) -> bool:
    return bool(_SUSPECT.search(text))


# ----------------------------------------------------------------------------- synthetic backgrounds
# neutral sentences with no identifier, digit or identifier cue (checked by tests and validation)
BACKGROUNDS = {
    "oznámení": {"heads": ["Oznámení", "Informace pro veřejnost", "Upozornění"],
                 "sentences": ["Obecní úřad oznamuje, že se připravuje oprava místní knihovny.",
                               "Během prací bude knihovna uzavřena a výpůjčky se přesouvají do sálu kulturního domu.",
                               "Prosíme čtenáře, aby si vypůjčené knihy vrátili včas.",
                               "Děkujeme všem za trpělivost a pochopení.",
                               "Bližší podrobnosti budou zveřejněny na úřední desce.",
                               "Zájemci o dobrovolnou výpomoc se mohou přihlásit na podatelně.",
                               "Na akci se mohou přihlásit i rodiny s malými dětmi.",
                               "Program zahrnuje prohlídku zahrady a krátkou přednášku o místní přírodě."]},
    "dopis": {"heads": ["Vážená paní, vážený pane,", "Dobrý den,", "Milí rodiče,"],
              "sentences": ["obracíme se na vás ve věci připravované sbírky pro místní spolek.",
                            "Děkujeme za vaši dosavadní podporu i za ochotu pomoci.",
                            "Sbírka proběhne během jarních měsíců a výtěžek poslouží k opravě klubovny.",
                            "Pokud máte dotazy, rádi je zodpovíme.",
                            "Prosíme o vyplnění přihlášky a její odevzdání třídnímu učiteli.",
                            "Výlet se uskuteční za každého počasí, proto doporučujeme vhodné oblečení.",
                            "Svačinu a pití si děti přinesou z domova.",
                            "S pozdravem a poděkováním za spolupráci."]},
    "zápis": {"heads": ["Zápis z jednání", "Záznam z pracovní schůzky", "Zápis ze schůze výboru"],
              "sentences": ["Jednání zahájil předseda a přivítal přítomné členy výboru.",
                            "Výbor projednal návrh rozpočtu na příští rok a doporučil jej ke schválení.",
                            "Diskuse se týkala hlavně údržby hřiště a nového osvětlení.",
                            "Členové se shodli, že oprava hřiště má přednost.",
                            "Pokladník informoval o stavu hospodaření spolku.",
                            "Další jednání bude svoláno podle potřeby.",
                            "Na závěr předseda poděkoval všem za účast.",
                            "Výbor pověřil jednatele přípravou podkladů pro valnou hromadu."]},
}


def synthetic_background(rng) -> tuple[str, str]:
    """A short notice, letter or minutes: its heading and a body of 2-6 neutral sentences in 1-2
    paragraphs (carriers go into the body only)."""
    kind = rng.choice(sorted(BACKGROUNDS))
    b = BACKGROUNDS[kind]
    pool = b["sentences"]      # in the pool's (natural) order
    sents = [pool[i] for i in sorted(rng.sample(range(len(pool)), rng.randint(2, min(6, len(pool)))))]
    if kind == "dopis":        # the salutation ends with a comma: the body starts in lower case
        sents = [x[0].lower() + x[1:] if i == 0 else x[0].upper() + x[1:] for i, x in enumerate(sents)]
    cut = rng.randint(1, len(sents)) if len(sents) > 2 and rng.random() < 0.6 else len(sents)
    paras = [" ".join(sents[:cut])] + ([" ".join(sents[cut:])] if cut < len(sents) else [])
    return rng.choice(b["heads"]), "\n\n".join(paras)


def _weighted(rng, weights: dict):
    items = [(k, w) for k, w in weights.items() if w]
    x = rng.random() * sum(w for _, w in items)
    for k, w in items:
        x -= w
        if x < 0:
            return k
    return items[-1][0]


def build_carriers(rng, requested: list[str], n_targets: int, n_distractors: int, types: tuple,
                   spec: dict) -> list[dict] | None:
    """Carrier units (sentence or block) as lists of parts: plain strings and (type, value)
    identifiers. n_targets mentions of requested types (each requested type once when there are
    enough), n_distractors of other types (not requested, or never requested)."""
    want = [requested[i % len(requested)] for i in range(n_targets)] if n_targets >= len(requested) else \
        rng.sample(requested, n_targets)
    others = [t for t in types if t not in requested] + list(DISTRACTOR_ONLY)
    want += [rng.choice(others) for _ in range(n_distractors)]
    rng.shuffle(want)
    used, people, units_, frames = set(), [], [], set()

    def frame(options):        # a carrier wording not used yet in this text, when there is one
        x = rng.choice([o for o in options if o not in frames] or options)
        frames.add(x)
        return x
    pending = list(want)
    repeat_share = spec.get("repeat_share", 0.25)
    while pending:
        kind = pending.pop(0)
        bound = kind in PERSON_BOUND or (kind in ("phone_numbers", "emails", "addresses", "bank_accounts")
                                         and rng.random() < 0.6)
        if not bound:
            # a repeated mention of an earlier value of this type: same value, same placeholder
            earlier = [p for u in units_ for p in u["parts"] if isinstance(p, tuple) and p[0] == kind]
            if earlier and kind in REPEAT and rng.random() < repeat_share:
                v = rng.choice(earlier)[1]
                units_.append(_sentence(frame(REPEAT[kind]), kind, v))
                continue
            v = value_of(kind, None, rng)
            units_.append(_sentence(frame(STANDALONE[kind]), kind, v))
            continue
        who = person(rng, used)
        people.append(who)
        kinds = [kind]
        for k in list(pending):      # up to 3 items per person, one per type
            if len(kinds) < 3 and k not in kinds and k not in DISTRACTOR_ONLY and rng.random() < 0.6:
                kinds.append(k)
                pending.remove(k)
        items = []
        for k in kinds:
            v = value_of(k, who, rng)
            cue_kind = "id_card" if k == "id_numbers" and "/" not in v else k
            cue = rng.choice(CUES[cue_kind])
            items.append((cue, k, v, cue_kind))
        if rng.random() < spec.get("block_share", 0.3):
            parts = ["Jméno: " + who["name"]]
            for _cue, k, v, ck in items:
                parts += ["\n" + BLOCK_LABEL[ck] + ": ", (k, v)]
            units_.append({"kind": "block", "parts": parts})
        else:
            head, _, tail = frame(PERSON_FRAMES).partition("{items}")
            parts = [head.replace("{name}", who["name"]).replace("{a}", "a" if who["female"] else "")]
            for i, (cue, k, v, _ck) in enumerate(items):
                pre, _, post = cue.replace("{narozen}", "narozena" if who["female"] else "narozen").partition("{v}")
                parts += [(", " if i else "") + pre, (k, v), post]
            parts.append(tail)
            units_.append({"kind": "sentence", "parts": parts})
    return units_


def _sentence(frame: str, kind: str, v: str) -> dict:
    pre, _, post = frame.partition("{v}")
    return {"kind": "sentence", "parts": [pre, (kind, v), post]}


def insert_carriers(text: str, carriers: list[dict], rng) -> tuple[list, list] | None:
    """Zero-width insertion edits [pos, pos, text, "insert"] into text and the identifiers
    [type, start, end] in the resulting text. Sentences go after a sentence end inside a prose
    paragraph, or as a paragraph of their own; blocks are paragraphs of their own."""
    blocks = units.block_spans(text)
    sent_ends = sorted({b for a, b in units.sentence_spans(text) if text[b - 1] in ".!?"
                        and any(x <= a and b <= y for x, y in blocks)})
    block_ends = [b for _a, b in blocks]
    slots: list[tuple[int, dict, str]] = []
    for c in carriers:
        if c["kind"] == "sentence" and sent_ends and rng.random() < 0.7:
            slots.append((rng.choice(sent_ends), c, " "))
        else:
            slots.append((rng.choice(block_ends), c, "\n\n"))
    edits, ids, shift = [], [], 0
    # group by position, keep the carriers' order at one position
    for pos in sorted({s[0] for s in slots}):
        chunk = ""
        here = []
        # at one position, sentences continuing the paragraph come before new paragraphs (a block
        # must not be followed by a sentence on its last line)
        for p, c, sep in sorted((x for x in slots if x[0] == pos), key=lambda x: x[2] != " "):
            chunk += sep
            for part in c["parts"]:
                if isinstance(part, tuple):
                    here.append((part[0], len(chunk), len(chunk) + len(part[1]), part[1]))
                    chunk += part[1]
                else:
                    chunk += part
        base = pos + shift
        for k, a, b, v in here:
            ids.append([k, base + a, base + b])
        edits.append([pos, pos, chunk, "insert"])
        shift += len(chunk)
    return edits, ids


def requested_phrase(types: list[str], rng) -> str:
    """The requested types in Czech; with several types, only names without their own " a "."""
    names = [rng.choice([n for n in NAMES[t] if len(types) == 1 or " a " not in n]) for t in types]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " a " + names[-1]


def label_examples(types: list[str]) -> str:
    return ", ".join(f"[{LABELS[t]} 1]" for t in types)


class IdentifierInsertion(DetSampler):
    """rw.anonymize, deterministic routes: requested types (1-3 of TYPES, spec type_weights and
    n_types), n_targets mentions of them and spec distractors (0-3 by default) of other types, as
    carrier sentences or contact blocks. spec synthetic_share (default 0.35) of the records get a
    fully controlled synthetic background (route synthetic), the rest a clean contemporary passage
    that holds no identifier-like string of its own (route insertion). spec repeat_share (default
    0.25) repeats an earlier value (the same placeholder number), block_share (default 0.3) writes
    a person's items as a contact block, empty_share (default 0.3) of the synthetic records with
    n_targets 0 have no identifier at all."""
    name = "identifier_insertion"
    version = "2"
    SUPPORTED = {"mode": MODES}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "contemporary":
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rng = ctx.rng(task["id"], "anon", doc["id"])
        synthetic = rng.random() < spec.get("synthetic_share", 0.35)
        if synthetic:
            sents = units.sentence_spans(doc["text"])
            span = sents[0] if sents else (0, min(len(doc["text"]), 200))
            head, body = synthetic_background(rng)
        else:
            span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
            if span is None:
                return None
            body = doc["text"][span[0]:span[1]]
            if not looks_clean(body) or not ctx.text_ok(body, spec) or suspect(body):
                return None
        types = tuple(spec.get("types") or TYPES)
        if "types" not in params or not params["types"]:
            n_types = int(_weighted(rng, spec.get("n_types") or {1: 3, 2: 2, 3: 1}))
            weights = {t: w for t, w in (spec.get("type_weights") or {t: 1 for t in types}).items() if t in types}
            req = []
            while len(req) < min(n_types, len(weights)):
                t = _weighted(rng, {k: v for k, v in weights.items() if k not in req})
                req.append(t)
            params["types"] = [t for t in TYPES if t in req]
        req = list(params["types"])
        if any(t not in TYPES for t in req):
            return None
        if "n_targets" not in params:
            params["n_targets"] = int(_weighted(rng, spec.get("n_targets") or {0: 1, 1: 2, 2: 3, 3: 3, 4: 2, 5: 1, 6: 1}))
        n = int(params["n_targets"])
        dmax = spec.get("max_distractors", 3)
        if synthetic and n == 0 and rng.random() < spec.get("empty_share", 0.3):
            n_d = 0                 # nothing at all: a plain notice stays as it is
        else:
            n_d = rng.randint(1 if n == 0 else 0, dmax)
        carriers = build_carriers(rng, req, n, n_d, types, spec)
        edits, ids = insert_carriers(body, carriers, rng) if carriers else ([], [])
        recipe = {"rule": f"{self.name}-{self.version}", "route": "synthetic" if synthetic else "insertion",
                  "identifiers": ids}
        if synthetic:
            off = len(head) + 2
            background = head + "\n\n" + body
            edits = [[a + off, b + off, t, k] for a, b, t, k in edits]
            recipe["identifiers"] = [[k, a + off, b + off] for k, a, b in ids]
            tp = {"edits": edits, "recipe": recipe, "background": background}
            text = apply_transform("replace_spans", background, {"edits": edits})
        else:
            tp = {"edits": edits, "recipe": recipe}
            text = apply_transform("replace_spans", body, tp)
        if sum(1 for k, *_ in recipe["identifiers"] if k in req) != n:
            return None
        if len(words(text)) > spec.get("max_words", 320):
            return None
        inp = {"text": text, "what": requested_phrase(req, rng)}
        if params.get("mode", "placeholder") == "placeholder":
            inp["labels"] = label_examples(req)
        if synthetic:
            derived = [{"field": "text", "kind": "generated", "method": "deterministic",
                        "generator": self.name, "generator_version": self.version, "from": ["sampling_unit"],
                        "rule": "a synthetic notice, letter or minutes (fixed neutral sentence pool) with "
                                "identifiers inserted at recorded positions; the sampled document is only "
                                "the sampling unit, none of its text is used",
                        "params": tp}]
            sources = [source_ref(doc, span, "context", "sampling_unit")]
        else:
            derived = [{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}]
            sources = [source_ref(doc, span, "main", "text")]
        derived.append({"field": "what", "kind": "given", "rule": "the requested types in Czech (part of the instruction)"})
        if "labels" in inp:
            derived.append({"field": "labels", "kind": "given", "rule": "the first placeholder of each requested type"})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _derivation(instance: dict) -> dict:
    d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
    ok = d is not None and "identifiers" in (d.get("params") or {}).get("recipe", {}) and (
        d.get("transform") == "replace_spans" or (d.get("kind") == "generated" and "background" in d["params"]))
    if not ok:
        raise Reject("the input is not a recorded identifier insertion")
    return d


def _identifiers(instance: dict) -> list:
    return _derivation(instance)["params"]["recipe"]["identifiers"]


def replacement(mode: str, kind: str, value: str, number: int) -> str:
    if mode == "placeholder":
        return f"[{LABELS[kind]} {number}]"
    if mode == "marker":
        return MARKER
    if mode == "mask":
        return re.sub(r"[^\W_]", "X", value)
    raise Reject(f"mode {mode!r} is not generated deterministically")


def anonymize_edits(text: str, identifiers: list, types: list[str], mode: str) -> list[dict]:
    """Edits replacing every identifier of a requested type; placeholders numbered per type in
    order of first mention, the same value -> the same number."""
    numbers: dict[str, dict[str, int]] = {}
    out = []
    for kind, a, b in sorted(identifiers, key=lambda x: x[1]):
        if kind not in types:
            continue
        v = text[a:b]
        seen = numbers.setdefault(kind, {})
        num = seen.setdefault(v, len(seen) + 1)
        out.append({"start": a, "end": b, "original": v, "replacement": replacement(mode, kind, v, num), "type": kind})
    return out


class AnonymizeTarget(LocalGenerator):
    """text_edit: every inserted identifier of a requested type replaced by the convention."""
    name = "anonymize_target"
    version = "2"
    method = "deterministic"
    tools = {"identifiers": "czech_gen.det.anonymize (synthetic identifiers inserted at known positions)"}

    def target(self, instance):
        text, p = instance["input"]["text"], instance["parameters"]
        edits = anonymize_edits(text, _identifiers(instance), list(p["types"]), p.get("mode", "placeholder"))
        return {"text": apply_edits(text, edits), "edits": edits}

    def validate(self, rec, target):
        inp, par = rec["input"], rec["parameters"]
        p = check_text_edit(inp["text"], target, set(par["types"]))
        try:
            ids = _identifiers(rec)
        except Reject as e:
            return p + [str(e)]
        if sum(1 for k, *_ in ids if k in par["types"]) != int(par["n_targets"]):
            p.append("the requested identifiers differ from n_targets")
        for k, a, b in ids:
            if k not in TYPES + DISTRACTOR_ONLY:
                p.append(f"unknown identifier type {k!r}")
            elif not PATTERNS[k].fullmatch(inp["text"][a:b]):
                p.append(f"identifier {inp['text'][a:b]!r} does not have the form of {k}")
        out = target.get("text", "")
        for k, a, b in ids:            # no leak: a requested value never survives; others all stay
            v = inp["text"][a:b]
            if k in par["types"] and v in out:
                p.append(f"the requested {k} value {v!r} remains in the output")
            if k not in par["types"] and v not in out:
                p.append(f"the non-requested {k} value {v!r} was changed")
        d = _derivation(rec)
        if d.get("kind") == "generated":
            bg = d["params"]["background"]
            if suspect(bg) or re.search(r"\d", bg):
                p.append("the synthetic background holds something like an identifier")
            if apply_transform("replace_spans", bg, {"edits": d["params"]["edits"]}) != inp["text"]:
                p.append("the input is not the synthetic background with the recorded insertions")
        elif suspect(main_text(self.pool, rec)):
            p.append("the source passage itself holds something like an identifier")
        if par.get("mode", "placeholder") == "placeholder" and inp.get("labels") != label_examples(list(par["types"])):
            p.append("the placeholder examples do not match the requested types")
        return p


_D = r"(?:\d{1,2}\. ?\d{1,2}\. ?\d{4}|\d{1,2}\. (?:" + "|".join(MONTHS) + r") \d{4}|\d{2}\.\d{2}\.\d{4})"
PATTERNS = {"phone_numbers": re.compile(r"(?:\+420 ?)?\d{3} ?\d{3} ?\d{3}"),
            "emails": re.compile(r"[a-z0-9.]+@[a-z0-9.-]+\.[a-z]{2,}"),
            "birth_dates": re.compile(_D), "other_date": re.compile(_D),
            "id_numbers": re.compile(r"\d{6}/\d{4}|\d{9}"),
            "bank_accounts": re.compile(r"(?:\d{2,6}-)?\d{8,10}/\d{4}"),
            "addresses": re.compile(r"(?:\d{3} \d{2} )?[^\W\d_][\w ]*? \d+(?:/\d+)?"
                                    r"(?:, (?:\d{3} \d{2}(?: [^\W\d_][\w ]*)?|[^\W\d_][\w ]*))?"),
            "reference": re.compile(r"[^\W\d_]+/\d+/\d{4}")}

SAMPLERS = [IdentifierInsertion()]
GENERATORS = [AnonymizeTarget]
TASKS = {"rw.anonymize": ("identifier_insertion", "anonymize_target")}
