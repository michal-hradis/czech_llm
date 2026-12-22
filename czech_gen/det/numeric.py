"""Dates, times and numbers with known values (#28): corr.numeric_normalize and
ext.temporal_expressions.

A clean passage (contemporary edited text or a historical transcription) that contains no
number, date or time expression is the background: no digit, no number word, ordinal, month,
weekday, Roman numeral or time word (BACKGROUND_RE, a deliberately broad screen). Into it go 1-5
template sentences, between its sentences, each with one expression whose value the sampler
drew and rendered in a Czech surface form from small explicit tables (no general morphology):

  date       full date: 12. března 1868 | 12. 3. 1868 | 12.3.1868 | 12. III. 1868 |
             1868-03-12 | dvanáctého března 1868 (after "dne")
  month      v březnu 1868                      year     roku 1868 / v roce 1868
  period     v letech 1880–1889                 relative včera, předevčírem, dnes, zítra,
  time       ve 14:30 | ve 14.30 hod. |                  pozítří, loni, letos
             v devět hodin ráno                 set      každou středu
  duration   tři dny | 5 let | jednu hodinu
  count      tři návrhy | 25 návrhů             currency 250 korun | jedno euro
  unit       pět kilometrů | 3 procenta

Numbers in words are 1-9999 in the accusative of the template's noun, limited to forms whose
agreement is fixed (1-4 with the noun's gender; above 4 not ending in 1-4, except teens).

Two backgrounds (spec key `synthetic_share`, default 0.35, drawn per document):

* real       a clean passage of the document, screened by background_ok(). The screen is a
             curated word list, not a temporal annotator: an expression outside its tables
             ("o Velikonocích", "za úsvitu") can pass and then stays unannotated. The input is a
             recorded replace_spans transform of the source span.
* synthetic  2-7 sentences of FILLERS (written for this purpose, no expression of any kind) and
             the template sentences: the annotation is complete by construction. The input is a
             generated text; the sampled (contemporary) document is only its anchor source (role
             context, field anchor: split component, exclusions, stratum), its text is not used.

The recipe records every inserted expression with its offsets, kind, value and form (and the
numeral's offsets, n and noun for numbers). The target is built from the recipe; the grammar
(scan()) is the round-trip check: at sampling and in validate() it must read exactly the recorded
expressions from the whole input (so the background has no hit and every inserted expression
parses back to its value):

* corr.numeric_normalize   text_edit: each expression of the requested types is rewritten in the
                           target form; an edit covers only the number part (pět -> 5 in "pět
                           kilometrů", dvanáctého -> 12. in a date) or the whole date (-> ISO);
                           attrs carry the value.
* ext.temporal_expressions spans of the requested types with attrs.hodnota (TIMEX-like value;
                           relative expressions resolved against reference_date, else null).

Not generated: written_out_for_speech, years and decimals in words, abbreviated units and
currencies (Kč, km), dates without a year, feast-day datings, centuries and decades.
"""

from __future__ import annotations

import datetime as dt
import random
import re

from czech_bench.text import looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, blocks_window, check_text_edit, clean_kind, configured_values, seed_of

# ----------------------------------------------------------------------------- tables

MONTH_GEN = ["ledna", "února", "března", "dubna", "května", "června", "července", "srpna", "září", "října",
             "listopadu", "prosince"]
MONTH_LOC = ["lednu", "únoru", "březnu", "dubnu", "květnu", "červnu", "červenci", "srpnu", "září", "říjnu",
             "listopadu", "prosinci"]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
WEEKDAY_ACC = ["pondělí", "úterý", "středu", "čtvrtek", "pátek", "sobotu", "neděli"]
EACH = {"pondělí": "každé", "úterý": "každé", "středu": "každou", "čtvrtek": "každý", "pátek": "každý",
        "sobotu": "každou", "neděli": "každou"}

UNITS_W = ["", "", "", "", "", "pět", "šest", "sedm", "osm", "devět", "deset", "jedenáct", "dvanáct", "třináct",
           "čtrnáct", "patnáct", "šestnáct", "sedmnáct", "osmnáct", "devatenáct"]
TENS_W = ["", "", "dvacet", "třicet", "čtyřicet", "padesát", "šedesát", "sedmdesát", "osmdesát", "devadesát"]
SMALL = {1: {"m": "jeden", "f": "jednu", "n": "jedno"}, 2: {"m": "dva", "f": "dvě", "n": "dvě"},
         3: {"m": "tři", "f": "tři", "n": "tři"}, 4: {"m": "čtyři", "f": "čtyři", "n": "čtyři"}}
HUNDREDS_W = ["", "sto", "dvě stě", "tři sta", "čtyři sta", "pět set", "šest set", "sedm set", "osm set", "devět set"]
THOUSANDS_W = ["", "tisíc", "dva tisíce", "tři tisíce", "čtyři tisíce", "pět tisíc", "šest tisíc", "sedm tisíc",
               "osm tisíc", "devět tisíc"]
ORD_GEN = ["", "prvního", "druhého", "třetího", "čtvrtého", "pátého", "šestého", "sedmého", "osmého", "devátého",
           "desátého", "jedenáctého", "dvanáctého", "třináctého", "čtrnáctého", "patnáctého", "šestnáctého",
           "sedmnáctého", "osmnáctého", "devatenáctého", "dvacátého"]

# nouns: lemma -> (gender, accusative singular, 2-4, genitive plural)
NOUNS = {
    "návrh": ("m", "návrh", "návrhy", "návrhů"), "žádost": ("f", "žádost", "žádosti", "žádostí"),
    "kniha": ("f", "knihu", "knihy", "knih"), "strom": ("m", "strom", "stromy", "stromů"),
    "koncert": ("m", "koncert", "koncerty", "koncertů"), "dopis": ("m", "dopis", "dopisy", "dopisů"),
    "stroj": ("m", "stroj", "stroje", "strojů"), "třída": ("f", "třídu", "třídy", "tříd"),
    "koruna": ("f", "korunu", "koruny", "korun"), "zlatý": ("m", "zlatý", "zlaté", "zlatých"),
    "euro": ("n", "euro", "eura", "eur"), "dolar": ("m", "dolar", "dolary", "dolarů"),
    "kilometr": ("m", "kilometr", "kilometry", "kilometrů"), "kilogram": ("m", "kilogram", "kilogramy", "kilogramů"),
    "litr": ("m", "litr", "litry", "litrů"), "procento": ("n", "procento", "procenta", "procent"),
    "metr": ("m", "metr", "metry", "metrů"), "hektar": ("m", "hektar", "hektary", "hektarů"),
    "den": ("m", "den", "dny", "dní"), "týden": ("m", "týden", "týdny", "týdnů"),
    "měsíc": ("m", "měsíc", "měsíce", "měsíců"), "rok": ("m", "rok", "roky", "let"),
    "hodina": ("f", "hodinu", "hodiny", "hodin"), "minuta": ("f", "minutu", "minuty", "minut"),
}
DURATION_UNIT = {"den": "D", "týden": "W", "měsíc": "M", "rok": "Y", "hodina": "TH", "minuta": "TM"}
NOUN_KIND = {"count": ["návrh", "žádost", "kniha", "strom", "koncert", "dopis", "stroj", "třída"],
             "currency": ["koruna", "zlatý", "euro", "dolar"],
             "unit": ["kilometr", "kilogram", "litr", "procento", "metr", "hektar"],
             "duration": list(DURATION_UNIT)}
RELATIVE = {"předevčírem": ("d", -2), "včera": ("d", -1), "dnes": ("d", 0), "zítra": ("d", 1),
            "pozítří": ("d", 2), "loni": ("y", -1), "letos": ("y", 0)}
DAYPART = {"ráno": (range(5, 10), 0), "dopoledne": (range(8, 12), 0), "odpoledne": (range(1, 6), 12),
           "večer": (range(6, 11), 12)}
VE_HOURS = {2, 3, 4, 12, 13, 14, 20, 21, 22, 23}   # "ve 14:30", "ve dvě hodiny": the hour read aloud

# expression kind -> temporal type (ext.temporal_expressions label); the rest are numbers
LABEL = {"date": "datum", "month": "datum", "year": "datum", "relative": "datum", "time": "čas",
         "duration": "doba_trvání", "period": "období", "set": "opakování"}
TYPES = ["datum", "čas", "doba_trvání", "období", "opakování"]
# corr.numeric_normalize expression_types -> expression kinds
EXPR_KINDS = {"dates": {"date"}, "numbers": {"count"}, "currency": {"currency"}, "units": {"unit"},
              "all": {"date", "count", "currency", "unit"}}
DATE_FORMS = ["gen_month", "dotted", "dotted_tight", "roman", "iso", "words"]

# ----------------------------------------------------------------------------- templates
# {} is the slot; the expression's preposition (v/ve) is written by the slot, never part of the span

TEMPLATES = {
    "date": ["Schůze obecního zastupitelstva se konala dne {}.", "Smlouva byla podepsána dne {}.",
             "Žádost byla podána dne {}.", "Spolek byl založen dne {}.", "Rozhodnutí nabylo platnosti dne {}.",
             "Most byl slavnostně otevřen dne {}.", "Zpráva byla odeslána dne {}."],
    "month": ["Výstava byla zahájena {}.", "Volby se v obci konaly {}.", "Stavba byla dokončena {}."],
    "year": ["Nová škola byla otevřena {}.", "Kostel byl opraven {}.", "Spolek vydal sborník {}."],
    "period": ["Spolek působil {}.", "Budova byla rozšiřována {}.", "Časopis vycházel {}."],
    "time": ["Jednání bylo zahájeno {}.", "Vlak odjel {}.", "Shromáždění začalo {}."],
    "relative_past": ["Výbor se sešel {}.", "Zpráva dorazila {}.", "Starosta o tom informoval {}."],
    "relative_future": ["Výbor se sejde {}.", "Zpráva bude zveřejněna {}.", "O návrhu se bude hlasovat {}."],
    "set": ["Trh se konal {}.", "Knihovna byla otevřena {}.", "Spolek se scházel {}."],
    "duration": ["Jednání trvalo {}.", "Oprava mostu trvala {}.", "Cesta trvala {}."],
    "count": {"návrh": "Komise projednala {}.", "žádost": "Úřad přijal {}.", "kniha": "Knihovna získala {}.",
              "strom": "Obec vysadila {}.", "koncert": "Spolek uspořádal {}.", "dopis": "Redakce obdržela {}.",
              "stroj": "Firma vyrobila {}.", "třída": "Škola otevřela {}."},
    "currency": {"koruna": "Oprava stála {}.", "zlatý": "Za pozemek zaplatil {}.", "euro": "Lístek stál {}.",
                 "dolar": "Vstupné činilo {}."},
    "unit": {"kilometr": "Cesta měřila {}.", "kilogram": "Náklad vážil {}.", "litr": "Sud pojal {}.",
             "procento": "Cena vzrostla o {}.", "metr": "Zeď měla výšku {}.", "hektar": "Pole měřilo {}."},
}

# ----------------------------------------------------------------------------- words <-> numbers


def words_ok(n: int) -> bool:
    """n has a written-out form with fixed agreement (see the module docstring)."""
    if not 1 <= n <= 9999:
        return False
    if n <= 4:
        return True
    r = n % 100
    if r in (1, 2, 3, 4) or (r > 20 and r % 10 in (1, 2, 3, 4)):
        return False
    k = n // 1000
    return n < 1000 or k <= 9          # thousands 1-9: tisíc, dva tisíce, ..., devět tisíc


def cardinal(n: int, gender: str) -> str:
    if not words_ok(n):
        raise ValueError(f"{n} has no written-out form here")
    if n <= 4:
        return SMALL[n][gender]
    parts = []
    if n >= 1000:
        parts.append(THOUSANDS_W[n // 1000])
    if n % 1000 >= 100:
        parts.append(HUNDREDS_W[n % 1000 // 100])
    r = n % 100
    if 5 <= r < 20:
        parts.append(UNITS_W[r])
    elif r >= 20:
        parts.append(TENS_W[r // 10])
        if r % 10:
            parts.append(UNITS_W[r % 10])
    return " ".join(parts)


_WORD_VALUE = {w: i for i, w in enumerate(UNITS_W) if w} | {w: 10 * i for i, w in enumerate(TENS_W) if w}
_WORD_VALUE |= {f: i for i, g in SMALL.items() for f in g.values()}
_MULT = {"sto": 100, "stě": 100, "sta": 100, "set": 100, "tisíc": 1000, "tisíce": 1000}
NUMBER_WORDS = set(_WORD_VALUE) | set(_MULT)


def parse_cardinal(text: str) -> int:
    total = cur = 0
    for w in text.split():
        if w in ("tisíc", "tisíce"):
            total += (cur or 1) * 1000
            cur = 0
        elif w in _MULT:
            cur = (cur or 1) * 100
        else:
            cur += _WORD_VALUE[w]
    return total + cur


def day_words(d: int) -> str:
    return ORD_GEN[d] if d <= 20 else (ORD_GEN[20] if d < 30 else "třicátého") + \
        ("" if d % 10 == 0 else " " + ORD_GEN[d % 10])


_DAY_WORDS = {day_words(d): d for d in range(1, 32)}


def noun_form(noun: str, n: int) -> str:
    g, sg, few, many = NOUNS[noun]
    return sg if n == 1 else few if n <= 4 else many


# ----------------------------------------------------------------------------- rendering


def iso(y, m=None, d=None) -> str:
    return f"{y:04d}" + (f"-{m:02d}" if m else "") + (f"-{d:02d}" if d else "")


def render_date(y: int, m: int, d: int, form: str) -> tuple[str, list[int]]:
    """The date in a surface form, and the [start, end] of its day part when written out."""
    if form == "gen_month":
        return f"{d}. {MONTH_GEN[m - 1]} {y}", []
    if form == "dotted":
        return f"{d}. {m}. {y}", []
    if form == "dotted_tight":
        return f"{d}.{m}.{y}", []
    if form == "roman":
        return f"{d}. {ROMAN[m - 1]}. {y}", []
    if form == "iso":
        return iso(y, m, d), []
    if form == "words":
        w = day_words(d)
        return f"{w} {MONTH_GEN[m - 1]} {y}", [0, len(w)]
    raise ValueError(form)


def _prep(hour: int) -> str:
    return "ve " if hour in VE_HOURS else "v "


def draw(kind: str, rng: random.Random, ref: dt.date, numeral: str | None = None) -> dict:
    """One expression of a kind: {kind, prefix, text, value, form, noun?, n?, number: [s, e]?}.
    numeral digits | words fixes the form of a number (count, currency, unit, duration)."""
    if kind == "date":
        y, m = rng.randint(1800, 2020), rng.randint(1, 12)
        d = rng.randint(1, 28)
        form = numeral or rng.choice(DATE_FORMS)
        text, num = render_date(y, m, d, form)
        return {"kind": kind, "prefix": "", "text": text, "value": iso(y, m, d), "form": form, "number": num}
    if kind == "month":
        y, m = rng.randint(1800, 2020), rng.randint(1, 12)
        return {"kind": kind, "prefix": "v ", "text": f"{MONTH_LOC[m - 1]} {y}", "value": iso(y, m), "form": "loc"}
    if kind == "year":
        y = rng.randint(1500, 2020)
        return {"kind": kind, "prefix": rng.choice(["roku ", "v roce "]), "text": str(y), "value": iso(y),
                "form": "digits"}
    if kind == "period":
        a = rng.randint(1500, 2010)
        b = a + rng.choice([1, 2, 3, 5, 9, 10, 15, 20, 25])
        return {"kind": kind, "prefix": "v letech ", "text": f"{a}{rng.choice(['–', '-'])}{b}", "value": f"{a}/{b}",
                "form": "range"}
    if kind == "set":
        k = rng.randrange(7)
        w = WEEKDAY_ACC[k]
        return {"kind": kind, "prefix": "", "text": f"{EACH[w]} {w}", "value": f"XXXX-WXX-{k + 1}", "form": "weekday"}
    if kind == "relative":
        w = rng.choice(list(RELATIVE))
        return {"kind": kind, "prefix": "", "text": w, "value": None, "form": "relative"}
    if kind == "time":
        form = rng.choice(["colon", "dot_hod", "words"])
        if form == "words":
            part = rng.choice(list(DAYPART))
            hours, add = DAYPART[part]
            h = rng.choice(list(hours))
            text = f"{cardinal(h, 'f')} {noun_form('hodina', h)} {part}"
            return {"kind": kind, "prefix": _prep(h + add), "text": text, "value": f"T{h + add:02d}:00", "form": form}
        h, mi = rng.randint(0, 23), rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50])
        text = f"{h}:{mi:02d}" if form == "colon" else f"{h}.{mi:02d} hod."
        return {"kind": kind, "prefix": _prep(h), "text": text, "value": f"T{h:02d}:{mi:02d}", "form": form}
    nouns = NOUN_KIND[kind]
    noun = rng.choice(nouns)
    form = numeral or rng.choice(["digits", "words"])
    hi = 30 if kind == "duration" else rng.choice([20, 100, 1000, 9999])
    while True:
        n = rng.randint(1, hi)
        if words_ok(n):              # also in digits: any number may be asked to be written out
            break
    num = str(n) if form == "digits" else cardinal(n, NOUNS[noun][0])
    text = f"{num} {noun_form(noun, n)}"
    if kind == "duration":
        u = DURATION_UNIT[noun]
        value = f"PT{n}{u[1]}" if u.startswith("T") else f"P{n}{u}"
    else:
        value = n
    return {"kind": kind, "prefix": "", "text": text, "value": value, "form": form, "noun": noun, "n": n,
            "number": [0, len(num)]}


def sentence(kind: str, e: dict, rng: random.Random) -> tuple[str, int]:
    """A template sentence with the expression, and the expression's offset in it."""
    if kind in ("count", "currency", "unit"):
        tpl = TEMPLATES[kind][e["noun"]]
    elif kind == "relative":
        past = RELATIVE[e["text"]][1] < 0 or (RELATIVE[e["text"]][1] == 0 and rng.random() < 0.5)
        tpl = rng.choice(TEMPLATES["relative_past" if past else "relative_future"])
    else:
        tpl = rng.choice(TEMPLATES[kind])
    head = tpl.index("{}")
    tail = tpl[head + 2:]
    if e["text"].endswith(".") and tail.startswith("."):
        tail = tail[1:]                  # "v 14.30 hod." ends the sentence
    s = tpl[:head] + e["prefix"] + e["text"] + tail
    return s, head + len(e["prefix"])


# ----------------------------------------------------------------------------- scanning

_MG = "|".join(MONTH_GEN)
_ML = "|".join(MONTH_LOC)
_RM = "|".join(sorted(ROMAN, key=len, reverse=True))
_DW = "|".join(sorted(_DAY_WORDS, key=len, reverse=True))
_NW = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
_NUMWORDS = rf"(?:{_NW})(?: (?:{_NW}))*"
_NOUNFORMS = {f: lemma for lemma, (_, *forms) in NOUNS.items() for f in forms}
_NF = "|".join(sorted(_NOUNFORMS, key=len, reverse=True))
_DP = "|".join(DAYPART)
_B = r"(?<![\w.,:–-])"            # not inside a longer token
_E = r"(?![\w–-])"

SCAN = re.compile("|".join([
    rf"{_B}(?P<iso>(\d{{4}})-(\d{{2}})-(\d{{2}})){_E}",
    rf"{_B}(?P<gen>(\d{{1,2}})\. ({_MG}) (\d{{4}})){_E}",
    rf"{_B}(?P<words>({_DW}) ({_MG}) (\d{{4}})){_E}",
    rf"{_B}(?P<roman>(\d{{1,2}})\. ({_RM})\. (\d{{4}})){_E}",
    rf"{_B}(?P<dotted>(\d{{1,2}})\. ?(\d{{1,2}})\. ?(\d{{4}})){_E}",
    rf"(?<=\bv )(?P<month>({_ML}) (\d{{4}})){_E}",
    rf"(?<=\bv letech )(?P<period>(\d{{4}})[–-](\d{{4}})){_E}",
    rf"(?:(?<=\broku )|(?<=\bv roce ))(?P<year>\d{{4}}){_E}",
    rf"{_B}(?P<colon>(\d{{1,2}}):(\d{{2}})){_E}",
    rf"{_B}(?P<dothod>(\d{{1,2}})\.(\d{{2}}) hod\.)",
    rf"{_B}(?P<wtime>({_NUMWORDS}) (hodinu|hodiny|hodin) ({_DP})){_E}",
    rf"\b(?P<set>(každé|každou|každý) ({'|'.join(WEEKDAY_ACC)})){_E}",
    rf"\b(?P<rel>{'|'.join(RELATIVE)}){_E}",
    rf"{_B}(?P<amount>(\d+|{_NUMWORDS}) ({_NF})){_E}",
]), re.IGNORECASE)

_MONTHS = {w: i + 1 for i, w in enumerate(MONTH_GEN)}
_MONTHS_LOC = {w: i + 1 for i, w in enumerate(MONTH_LOC)}
_ROMANS = {w: i + 1 for i, w in enumerate(ROMAN)}


def _date(y: str, m: int, d: str) -> str:
    dt.date(int(y), m, int(d))         # ValueError for an invalid date
    return iso(int(y), m, int(d))


def scan(text: str) -> list[dict]:
    """Every expression of the grammar in the text: [{start, end, text, kind, value, number?}].
    number: [start, end] of the numeral (count/currency/unit/duration, and a written-out day)."""
    out = []
    for m in SCAN.finditer(text):
        g = m.lastgroup
        s, e = m.span(g)
        sub = [m.group(i) for i in range(m.re.groupindex[g] + 1, m.re.groupindex[g] + 5) if i <= m.re.groups]
        rec = {"start": s, "end": e, "text": m.group(g)}
        try:
            if g == "iso":
                rec.update(kind="date", value=_date(sub[0], int(sub[1]), sub[2]), form="iso")
            elif g == "gen":
                rec.update(kind="date", value=_date(sub[2], _MONTHS[sub[1]], sub[0]), form="gen_month")
            elif g == "words":
                rec.update(kind="date", value=_date(sub[2], _MONTHS[sub[1]], str(_DAY_WORDS[sub[0]])), form="words",
                           number=[s, s + len(sub[0])])
            elif g == "roman":
                rec.update(kind="date", value=_date(sub[2], _ROMANS[sub[1]], sub[0]), form="roman")
            elif g == "dotted":
                rec.update(kind="date", value=_date(sub[2], int(sub[1]), sub[0]),
                           form="dotted" if " " in m.group(g) else "dotted_tight")
            elif g == "month":
                rec.update(kind="month", value=iso(int(sub[1]), _MONTHS_LOC[sub[0]]), form="loc")
            elif g == "period":
                rec.update(kind="period", value=f"{sub[0]}/{sub[1]}", form="range")
            elif g == "year":
                rec.update(kind="year", value=m.group(g), form="digits")
            elif g in ("colon", "dothod"):
                h, mi = int(sub[0]), int(sub[1])
                if h > 23 or mi > 59:
                    raise ValueError("no such time")
                rec.update(kind="time", value=f"T{h:02d}:{mi:02d}", form="colon" if g == "colon" else "dot_hod")
            elif g == "wtime":
                h = parse_cardinal(sub[0])
                hours, add = DAYPART[sub[2]]
                if h not in hours or noun_form("hodina", h) != sub[1] or cardinal(h, "f") != sub[0]:
                    raise ValueError("no such time")
                rec.update(kind="time", value=f"T{h + add:02d}:00", form="words")
            elif g == "set":
                if EACH[sub[1]] != sub[0]:
                    raise ValueError("agreement")
                rec.update(kind="set", value=f"XXXX-WXX-{WEEKDAY_ACC.index(sub[1]) + 1}", form="weekday")
            elif g == "rel":
                rec.update(kind="relative", value=None, form="relative")
            elif g == "amount":
                lemma = _NOUNFORMS[sub[1]]
                digits = sub[0].isdigit()
                n = int(sub[0]) if digits else parse_cardinal(sub[0])
                if noun_form(lemma, n) != sub[1] or (not digits and cardinal(n, NOUNS[lemma][0]) != sub[0]):
                    raise ValueError("agreement")
                kind = next(k for k, ns in NOUN_KIND.items() if lemma in ns)
                if kind == "duration":
                    u = DURATION_UNIT[lemma]
                    value = f"PT{n}{u[1]}" if u.startswith("T") else f"P{n}{u}"
                else:
                    value = n
                rec.update(kind=kind, value=value, form="digits" if digits else "words", noun=lemma, n=n,
                           number=[s, s + len(sub[0])])
        except (ValueError, KeyError) as ex:
            rec.update(kind="invalid", value=str(ex), form="")
        out.append(rec)
    return out


def resolve(e: dict, ref: str | None):
    """The TIMEX-like value (hodnota) of a temporal expression; relative ones need the reference
    date (else None)."""
    if e["kind"] != "relative":
        return e["value"]
    if not ref:
        return None
    unit, k = RELATIVE[e["text"].lower()]
    r = dt.date.fromisoformat(ref)
    return (r + dt.timedelta(days=k)).isoformat() if unit == "d" else iso(r.year + k)


# ----------------------------------------------------------------------------- background

# Tokens (exact, lower case) and token prefixes that may belong to a number, date or time
# expression: a passage with any of them, a digit or a Roman numeral is no background. Broad on
# purpose (it also rejects "jednou", "druhý" in the sense "other", "tunel"): a missed
# expression in the background would be a wrong target.
_EXACT = set("""
jeden jedna jedno jednu jednoho jedné jednomu jedním jednou jedni jedny jedněch jedněm jedněmi
dva dvě dvou dvěma tři tří třem třemi čtyři čtyř čtyřem čtyřmi pět pěti sto sta stě set stu stem stech
půl den dne dni dnu dny dní dnů dnem dnech dnům dnes rok roku roce roky roků rokem let letech letům lety
léta lét týden hodina minuta ráno rána ránem večer večera večerem noc noci nocí léto létě jaro jaře
zima zimě zimu zimy podzim podzimu loni letos nyní dosud tehdy brzy dříve později včera zítra předevčírem
pozítří období datum data euro eura eur procento procenta procent den doba doby době dobu dobou dob dobách
čas času časem časy časů teď kdysi věk věku věky věků
""".split())
_PREFIX = tuple("""
šest sedm osm devět devít devát deset desít desát jedenáct dvanáct třináct čtrnáct patnáct dvacet dvacát
třicet třicát čtyřicet čtyřicát padesát šedesát sedmdesát osmdesát devadesát tisíc milion miliard
první prvního prvním prvnímu druhý druhá druhé druhého druhou druhém druhému třetí čtvrt pátý pátá
páté pátého stý stol ledn leden únor březen březn duben dubn květen květn červen červn červenec
červenc srpen srpn září říjen říjn listopad prosinec prosinc pondělí úterý středa středu středy
středě čtvrtek čtvrtk pátek pátk sobot neděl korun zlat halé krejcar dolar kilometr kilogram litr
hektar metr gram tun výroč kalendář ročník půlnoc poledn dopoledn odpoledn večern noční jarní letní
podzimní zimní loňsk letošní dnešní včerejší zítřejší nedávn každ chvíl vteřin sekund hodin minut
týdn týden měsí epoch éra tenkrát tenkrá dávn odedávn posléz současn budoucn minul příští letopoč počát
polovin
""".split())
_ROMAN_RE = re.compile(r"\b[IVXLCDM]{2,}\b|\b[IVX]+\.")


def prose(text: str) -> bool:
    """Paragraphs of running text (no headings, list items or link lists between which a template
    sentence would land): every block one line of 4+ words ending a sentence."""
    return all(len(b.split()) >= 4 and re.search(r"[.!?…][\"“”»)]?$", b.strip())
               for b in re.split(r"\n\s*\n", text.strip()))


def background_ok(text: str) -> bool:
    if re.search(r"\d", text) or _ROMAN_RE.search(text):
        return False
    for t in re.findall(r"\w+", text.lower()):
        if t in _EXACT or t.startswith(_PREFIX):
            return False
    return not scan(text)


# ----------------------------------------------------------------------------- sampler

TARGET_FORMS = ("iso_date", "digits", "words")
EXPR_TYPES = ("dates", "numbers", "currency", "units", "all")
RESOLVE = (True, False)


def _insert(text: str, sents: list[tuple[int, int]], items: list[tuple[str, dict, int]], rng) -> list[list]:
    """replace_spans edits putting each sentence after a random sentence of the passage (or before
    the first), with the expression offsets recorded in the recipe."""
    slots = [sents[0][0]] + [b for _, b in sents]
    chosen = sorted(rng.choices(range(len(slots)), k=len(items)))
    edits = []
    for (s, e, off), k in zip(items, chosen):
        pos = slots[k]
        if k == 0:
            edits.append([pos, pos, s + " ", "inserted"])
        else:
            edits.append([pos, pos, " " + s, "inserted"])
    return edits


def expressions_of(edits: list[list], recipe_items: list[dict]) -> list[dict]:
    """The recorded expressions at their offsets in the transformed text (number: the numeral's
    offsets in the text)."""
    out, shift = [], 0
    for (pos, _, rep, *_), item in zip(sorted(edits, key=lambda x: x[0]), recipe_items):
        lead = 1 if rep.startswith(" ") else 0
        start = pos + shift + lead + item["offset"]
        e = {**{k: v for k, v in item.items() if k != "offset"}, "start": start, "end": start + len(item["text"])}
        if item.get("number"):
            e["number"] = [start + item["number"][0], start + item["number"][1]]
        else:
            e.pop("number", None)
        out.append(e)
        shift += len(rep)
    return out


# Background sentences of the synthetic route: no number, date, time or quantity word (a test
# runs them through background_ok()).
FILLERS = [
    "Starosta přivítal hosty a poděkoval jim za pomoc.",
    "Výbor spolku projednal návrh nových stanov.",
    "Členové se shodli, že akci zopakují.",
    "Knihovna rozšířila nabídku o naučnou literaturu.",
    "Občané si stěžovali na hluk z nedaleké stavby.",
    "Radnice slíbila, že situaci prověří.",
    "Na náměstí se sešlo mnoho lidí.",
    "Hasiči předvedli novou techniku.",
    "Ředitelka školy ocenila práci učitelů.",
    "Návrh podpořila většina přítomných.",
    "Opozice požadovala podrobnější vysvětlení.",
    "Most přes řeku potřeboval opravu.",
    "Obec získala na projekt dotaci z kraje.",
    "Místní firma nabídla pomoc s úklidem.",
    "Spolek pořádá také přednášky o historii regionu.",
    "Kronikář zaznamenal průběh slavnosti.",
    "Farář připomněl zásluhy zakladatelů obce.",
    "Divadelní soubor sklidil velký potlesk.",
    "Zastupitelé se k návrhu ještě vrátí.",
    "Muzeum připravilo výstavu lidových krojů.",
    "Silnice byla kvůli opravám uzavřena.",
    "Účastníci si prohlédli zrekonstruovanou budovu.",
    "Správa parku vysadila nové keře.",
    "Redakce děkuje čtenářům za podněty.",
    "Komise doporučila žádost schválit.",
    "Obyvatelé ulice uvítali nové osvětlení.",
    "Sportovní klub hledá nové trenéry.",
    "Akce se konala za příznivého počasí.",
    "Výsledky ankety budou zveřejněny na webu obce.",
    "Pořadatelé děkují všem dobrovolníkům.",
]


class NumericPassages(DetSampler):
    """Both tasks: a clean background passage with 1-5 template sentences carrying expressions of
    known value (see the module docstring); task-specific mixes in plan()."""
    name = "numeric_passages"
    version = "2"

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        for name in ("types",):
            vals = configured_values(spec, name)
            for v in vals or []:
                if not (isinstance(v, list) and v and set(v) <= set(TYPES)):
                    raise SpecError(f"{task['id']}: types must be a non-empty list of {TYPES}, not {v!r}")

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        synthetic = clean_kind(doc) == "contemporary" and \
            ctx.u(task["id"], "background", doc["id"]) < float(spec.get("synthetic_share", 0.35))
        if synthetic:
            return self._make(ctx, task, spec, doc, stratum, None)
        lo, hi = spec["length_words"]
        span = blocks_window(doc["text"], ctx.u(task["id"], "pos", doc["id"]), (lo, max(lo, hi - 40)))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or not prose(raw) or not background_ok(raw):
            return None
        sents = [(a - span[0], b - span[0]) for a, b in units.sentence_spans(doc["text"], span[0], span[1])]
        if not sents:
            return None
        return self._make(ctx, task, spec, doc, stratum, (span, raw, sents))

    def _make(self, ctx, task, spec, doc, stratum, real):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        seed = seed_of(ctx, task["id"], "numeric", doc["id"])
        rng = random.Random(seed)
        ref = self.reference(doc, rng)
        plan = self.plan(task, spec, params, rng)
        if plan is None:
            return None
        params = plan.pop("params", params)
        if real is None:                 # synthetic background: filler sentences
            fill = rng.sample(FILLERS, rng.randint(2, 7))
            raw, sents, pos = " ".join(fill), [], 0
            for f in fill:
                sents.append((pos, pos + len(f)))
                pos += len(f) + 1
        else:
            span, raw, sents = real
        items, recipe = [], []
        for kind, numeral in plan["kinds"]:
            e = draw(kind, rng, ref, numeral)
            s, off = sentence(kind, e, rng)
            items.append((s, e, off))
            recipe.append({"kind": e["kind"], "text": e["text"], "value": e["value"], "form": e["form"],
                           "offset": off, **{k: e[k] for k in ("number", "n", "noun") if e.get(k)}})
        edits = _insert(raw, sents, items, rng)
        order = sorted(range(len(edits)), key=lambda i: edits[i][0])     # stable: insertion order kept
        edits = [edits[i] for i in order]
        exprs = expressions_of(edits, [recipe[i] for i in order])
        recipe = {"rule": f"{self.name}-{self.version}", "seed": seed, "expressions": exprs}
        tp = {"edits": edits, "recipe": recipe}
        text = apply_transform("replace_spans", raw, tp)
        if mismatch(text, exprs):
            return None                  # the background or a neighbour changes what the grammar reads
        inp = {"text": text}
        if real is None:
            # nothing of the document is in the text; the document is the instance's anchor (its
            # split component, exclusions and stratum), as every sampled instance needs one
            derived = [{"field": "text", "kind": "generated", "method": "deterministic", "generator": self.name,
                        "generator_version": self.version, "from": ["anchor"], "background": "synthetic",
                        "recipe": recipe,
                        "rule": "filler sentences without any expression (numeric.FILLERS) and template sentences "
                                "with expressions of known value drawn in code; the anchor document's text is "
                                "not used"}]
            sources = [source_ref(doc, (0, len(doc["text"])), "context", "anchor")]
        else:
            derived = [{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}]
            sources = [source_ref(doc, span, "main", "text")]
        if plan.get("reference_date"):
            inp["reference_date"] = ref.isoformat()
            derived.append({"field": "reference_date", "kind": "given",
                            "rule": "a date in the document's year (or a random year of its period) drawn in code; "
                                    "relative expressions are resolved against it"})
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata=stratum, derived=derived)

    @staticmethod
    def reference(doc: dict, rng) -> dt.date:
        y = doc.get("year")
        if not isinstance(y, int) or not 1500 <= y <= 2030:
            y = rng.randint(1850, 1940) if clean_kind(doc) == "historical" else rng.randint(1995, 2024)
        return dt.date(y, rng.randint(1, 12), rng.randint(1, 28))

    def plan(self, task, spec, params, rng) -> dict | None:
        raise NotImplementedError


class NumericNormalizeSampler(NumericPassages):
    """corr.numeric_normalize: targets in the source form of the requested conversion (dates in
    non-ISO forms for iso_date; numbers in words for digits; in digits for words), distractors of
    other types; an 8 % share has no target (unchanged text). Combinations that would be
    ambiguous are refused: iso_date only with dates, words never with dates or all, and no
    written_out_for_speech. Distractors for words are never dates (a year would be a number
    too); for digits a non-target date is never written out."""
    name = "numeric_normalize_passages"
    SUPPORTED = {"target_form": TARGET_FORMS, "expression_types": EXPR_TYPES}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        forms = configured_values(spec, "target_form") or [TARGET_FORMS[0]]
        types = configured_values(spec, "expression_types") or [EXPR_TYPES[0]]
        for f in forms:
            ok = [t for t in types if _combo_ok(f, t)]
            if not ok:
                raise SpecError(f"{task['id']}: target_form {f} cannot be generated with expression_types {types}")

    def plan(self, task, spec, params, rng):
        form, types = params["target_form"], params["expression_types"]
        if not _combo_ok(form, types):
            # parameters are drawn independently; an incompatible pair is drawn again from the
            # configured compatible pairs, weight w(form) * w(types): overall the same as rejecting
            # incompatible draws, and never a value the spec does not configure
            fw, tw = _weights(spec, "target_form", form), _weights(spec, "expression_types", types)
            pairs = [(f, t) for f in fw for t in tw if _combo_ok(f, t)]
            form, types = rng.choices(pairs, [fw[f] * tw[t] for f, t in pairs])[0]
            params = {**params, "target_form": form, "expression_types": types}
        target_kinds = sorted(EXPR_KINDS[types])
        others = [k for k in ("count", "currency", "unit", "date") if k not in target_kinds]
        if form == "words":
            others = [k for k in others if k != "date"]
        empty = rng.random() < 0.08          # nothing to convert: the text stays unchanged
        n_t = rng.randint(0 if others else 1, 2) if empty else rng.randint(1, 4)
        n_d = rng.randint(1 if empty and not n_t else 0, 2) if others else 0
        src_form = {"iso_date": None, "digits": "words", "words": "digits"}[form]
        kinds = []
        for _ in range(n_t):
            k = rng.choice(target_kinds)
            done = empty or rng.random() < 0.15        # already in the target form: no edit
            if k == "date":
                f = rng.choice([x for x in DATE_FORMS if x != "iso"]) if form == "iso_date" else "words"
                if done:
                    f = "iso" if form == "iso_date" else rng.choice(["gen_month", "dotted"])
                kinds.append(("date", f))
            else:
                kinds.append((k, form if done else src_form))
        for _ in range(n_d):
            k = rng.choice(others)
            if k == "date":
                kinds.append(("date", rng.choice([x for x in DATE_FORMS if x != "words"])))
            else:
                kinds.append((k, rng.choice(["digits", "words"])))
        rng.shuffle(kinds)
        return {"kinds": kinds, "params": params}


def _weights(spec: dict, name: str, drawn: str) -> dict:
    v = (spec.get("parameters") or {}).get(name, drawn)
    if isinstance(v, dict) and "choice" in v:
        return {str(k): float(w) for k, w in v["choice"].items()}
    return {str(v): 1.0}


def _combo_ok(form: str, types: str) -> bool:
    if form == "iso_date":
        return types == "dates"
    if form == "words":
        return types in ("numbers", "currency", "units")
    return form == "digits"


class TemporalSampler(NumericPassages):
    """ext.temporal_expressions: 0-4 expressions of the requested types, 0-2 distractors (numbers
    and temporal expressions of other types); types drawn per document unless configured (all
    five, datum alone, or 2-3 of them); with resolve_relative a reference date is given."""
    name = "temporal_passages"
    SUPPORTED = {"resolve_relative": RESOLVE}

    def plan(self, task, spec, params, rng):
        if configured_values(spec, "types") is None:
            r = rng.random()
            types = list(TYPES) if r < 0.35 else ["datum"] if r < 0.65 else \
                sorted(rng.sample(TYPES, rng.randint(2, 3)), key=TYPES.index)
            params = {**params, "types": types}
        types = params["types"]
        resolve_rel = str(params.get("resolve_relative", True)).lower() == "true"
        params = {**params, "resolve_relative": resolve_rel}
        tkinds = [k for k, lab in LABEL.items() if lab in types]
        others = [k for k, lab in LABEL.items() if lab not in types] + ["count", "currency", "unit"]
        n_t = 0 if rng.random() < 0.08 else rng.randint(1, 4)
        n_d = rng.randint(1 if n_t == 0 else 0, 2)
        kinds = [(rng.choice(tkinds), None) for _ in range(n_t)] + [(rng.choice(others), None) for _ in range(n_d)]
        if sum(k == "relative" for k, _ in kinds) > 1:
            return None
        rng.shuffle(kinds)
        return {"kinds": kinds, "params": params, "reference_date": resolve_rel}


# ----------------------------------------------------------------------------- generators

def recorded(instance: dict) -> list[dict]:
    """The expressions the sampler inserted (recipe of the text's transform or given text)."""
    d = next(x for x in instance.get("derived") or [] if x["field"] == "text")
    recipe = d["params"]["recipe"] if d.get("kind") == "transform" else d["recipe"]
    return recipe["expressions"]


def mismatch(text: str, exprs: list[dict]) -> str | None:
    """The round-trip check: the grammar reads exactly the recorded expressions from the text."""
    for e in exprs:
        if text[e["start"]:e["end"]] != e["text"]:
            return f"recorded expression {e['text']!r} is not the input at its offsets"
    found = [(x["start"], x["end"], x["kind"], x["value"], x.get("number")) for x in scan(text)]
    want = [(x["start"], x["end"], x["kind"], x["value"], x.get("number")) for x in exprs]
    if found != want:
        return "the expressions the grammar reads in the input are not the recorded ones"
    return None


def _recorded_checked(instance: dict) -> list[dict]:
    why = mismatch(instance["input"]["text"], recorded(instance))
    if why:
        raise Reject(why)
    return recorded(instance)


def converted(e: dict, form: str) -> tuple[int, int, str] | None:
    """The edit (start, end, replacement) rewriting an expression in the target form, or None."""
    if form == "iso_date":
        return None if e["form"] == "iso" else (e["start"], e["end"], e["value"])
    if form == "digits":
        if e["form"] != "words":
            return None
        s, t = e["number"]
        if e["kind"] == "date":
            return s, t, f"{int(e['value'][-2:])}."
        return s, t, str(e["n"])
    if form == "words":
        if e["form"] != "digits":
            return None
        if not words_ok(e["n"]):
            raise Reject(f"{e['n']} has no written-out form with fixed agreement")
        s, t = e["number"]
        return s, t, cardinal(e["n"], NOUNS[e["noun"]][0])
    raise Reject(f"target_form {form} is not generated")


class NumericNormalize(LocalGenerator):
    """The input with each expression of the requested types in the target form (edits with
    attrs: date or value)."""
    name = "numeric_normalize"
    version = "2"
    method = "deterministic"
    tools = {"grammar": "czech_gen.det.numeric.scan (explicit Czech date/number tables)"}

    def target(self, instance):
        p = instance["parameters"]
        form, kinds = p["target_form"], EXPR_KINDS[p["expression_types"]]
        if not _combo_ok(form, p["expression_types"]):
            raise Reject(f"target_form {form} with expression_types {p['expression_types']} is not generated")
        text = instance["input"]["text"]
        edits = []
        for e in _recorded_checked(instance):
            if e["kind"] not in kinds:
                continue
            if form == "words" and e["kind"] == "date":
                raise Reject("a date with target_form words")
            c = converted(e, form)
            if c is None:
                continue
            s, t, rep = c
            attrs = {"date": e["value"]} if e["kind"] == "date" else {"value": str(e["n"])}
            edits.append({"original": text[s:t], "replacement": rep, "start": s, "end": t, "attrs": attrs})
        out, cur = [], 0
        for x in edits:
            out += [text[cur:x["start"]], x["replacement"]]
            cur = x["end"]
        return {"text": "".join(out) + text[cur:], "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target)
        why = mismatch(rec["input"]["text"], recorded(rec))
        if why:
            p.append(why)
        form, kinds = rec["parameters"]["target_form"], EXPR_KINDS[rec["parameters"]["expression_types"]]
        # what is left of the requested types is in the target form, and every value is kept
        before = [x for x in scan(rec["input"]["text"]) if x["kind"] != "invalid"]
        after = scan(target["text"])
        if any(x["kind"] == "invalid" for x in after):
            p.append("the target contains an expression that does not parse")
        if [(x["kind"], x["value"]) for x in before] != [(x["kind"], x["value"]) for x in after]:
            p.append("the expressions of the target differ in kind or value from the input's")
        for x in after:
            if x["kind"] in kinds and converted(x, form) is not None:
                p.append(f"{x['text']!r} is not in the target form {form}")
        return p


class TemporalSpans(LocalGenerator):
    """Spans of the requested temporal types with attrs.hodnota."""
    name = "temporal_spans"
    version = "2"
    method = "deterministic"
    tools = {"grammar": "czech_gen.det.numeric.scan (explicit Czech date/number tables)"}

    def target(self, instance):
        types = instance["parameters"]["types"]
        ref = instance["input"].get("reference_date") if instance["parameters"].get("resolve_relative") else None
        spans = [{"start": e["start"], "end": e["end"], "text": e["text"], "label": LABEL[e["kind"]],
                  "attrs": {"hodnota": resolve(e, ref)}}
                 for e in _recorded_checked(instance) if LABEL.get(e["kind"]) in types]
        return {"spans": spans, "label_set": list(types)}

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        why = mismatch(text, recorded(rec))
        if why:
            p.append(why)
        types = rec["parameters"]["types"]
        ref = rec["input"].get("reference_date")
        if rec["parameters"].get("resolve_relative") and not ref:
            p.append("resolve_relative without a reference_date")
        for s in target["spans"]:
            if text[s["start"]:s["end"]] != s["text"]:
                p.append(f"span {s['text']!r} is not the input at its offsets")
            if s["label"] not in types:
                p.append(f"label {s['label']} was not requested")
            v = s["attrs"]["hodnota"]
            if v is not None and not _TIMEX.fullmatch(v):
                p.append(f"hodnota {v!r} is not a TIMEX-like value")
        return p


_TIMEX = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?|T\d{2}:\d{2}|PT?\d+[DWMYH]|\d{4}/\d{4}|XXXX-WXX-[1-7]")

SAMPLERS = [NumericNormalizeSampler(), TemporalSampler()]
GENERATORS = [NumericNormalize, TemporalSpans]
TASKS = {"corr.numeric_normalize": ("numeric_normalize_passages", "numeric_normalize"),
         "ext.temporal_expressions": ("temporal_passages", "temporal_spans")}
