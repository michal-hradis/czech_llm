"""Exact lexical search and delimited spans for ext.lexical_match (#28).

A request is a small JSON plan (one dict) sampled in code. From it the code derives both the Czech
request shown to the student (`describe`) and the exact answer spans (`plan_spans`); there is no
natural-language parser. A record stores the plan (input field `plan`, JSON) and the request text
(input field `command`); validation recomputes both and the answer.

Operations (`op`):

    occurrences    every / the first, second, third or last occurrence of a term
    context        the sentences or paragraphs containing (every / the first / the last
                   occurrence of) a term; a unit is listed once
    quote_source   the sentence or paragraph from which a verbatim excerpt (5-12 words) comes
    boolean        the sentences or paragraphs containing A and B / A or B / A but not B
    proximity      the sentences in which A and B stand at most N other words apart (any order)
    delimited      the text between explicitly named delimiters („ “, » «, ( ), [ ]), with or
                   without them; nothing is said about direct speech or speakers

Matching (`matching`), stated in every request with a term: exact_word (the exact form as a
whole word, case- and diacritics-sensitive), exact_string (the exact string anywhere, also
inside a longer word), ignore_case (the exact form as a whole word in any letter case),
ignore_case_diacritics (a whole word equal to the term up to letter case and diacritics; other
word forms never match). any_form (every token whose annotated lemma is the term, whatever its
sense) needs a lemma annotation and
is generated only by the UD route of czech_gen.det.ud_extract (#35); MATCHINGS here are the
text-only rules. A whole word is delimited by non-letters; a term of several words
matches with single spaces between them. Words for proximity are runs of letters or digits;
punctuation is not a word.

Units are the sentences and paragraphs of prose passages with unambiguous sentence boundaries
(czech_gen.det.commands.sentences). Spans are verbatim, anchored by offsets, in text order; units
whose texts repeat and delimited spans that nest, cross a line or repeat are not generated.
"""

from __future__ import annotations

import json
import re
import unicodedata

from czech_bench.text import looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import commands as C
from .common import DetSampler, clean_kind, rechecked
from .selective import _TOKEN, _phrases, find_matches

OPERATIONS = ("occurrences", "context", "quote_source", "boolean", "proximity", "delimited")
MATCHINGS = ("exact_word", "exact_string", "ignore_case", "ignore_case_diacritics")
OCCURRENCES = ("all", "first", "second", "third", "last")
CONDITIONS = ("and", "or", "and_not")
DISTANCES = (1, 2, 3, 5)
DELIMITERS = {"quotes": ("„", "“"), "guillemets": ("»", "«"), "parentheses": ("(", ")"), "brackets": ("[", "]")}
UNIT_OPS = ("context", "quote_source", "boolean")
LABEL = "shoda"          # the single label of every answer span (the tag of inline_tags)
_WORDTOK = re.compile(r"[^\W_]+")


# ----------------------------------------------------------------------------- matching

def fold(s: str) -> str:
    """Lower case without diacritics, character by character (offsets are kept)."""
    out = []
    for c in s:
        b = unicodedata.normalize("NFD", c)[0].lower()
        out.append(b if len(b) == 1 else c)
    return "".join(out)


def _regex(term: str, matching: str, text: str) -> tuple[str, str, int]:
    """(pattern, haystack, flags) of a term under a matching rule; offsets in haystack are text's."""
    whole = r"(?<![^\W\d_])" + "{}" + r"(?![^\W\d_])"
    if matching == "exact_word":
        return whole.format(re.escape(term)), text, 0
    if matching == "exact_string":
        return re.escape(term), text, 0
    if matching == "ignore_case":
        return whole.format(re.escape(term)), text, re.IGNORECASE
    if matching == "ignore_case_diacritics":
        return whole.format(re.escape(fold(term))), fold(text), 0
    raise ValueError(f"unknown matching {matching!r}")


def find(text: str, term: str, matching: str) -> list[tuple[int, int]]:
    pat, hay, flags = _regex(term, matching, text)
    return [(m.start(), m.end()) for m in re.finditer(pat, hay, flags)
            if matching != "ignore_case" or len(m.group(0)) == len(term)]


def has_overlap(text: str, term: str, matching: str) -> bool:
    """Two occurrences of the term overlap ("velmi velmi" in "velmi velmi velmi"): non-overlapping
    search would miss one, so such plans are refused."""
    pat, hay, flags = _regex(term, matching, text)
    starts = [m.start() for m in re.finditer(f"(?=({pat}))", hay, flags)
              if matching != "ignore_case" or len(m.group(1)) == len(term)]
    return len(starts) > len(find(text, term, matching))


def selected(matches: list, occurrence: str) -> list:
    return C.selected(matches, occurrence)


def unit_spans(text: str, unit: str) -> list[tuple[int, int]]:
    return C.unit_spans(text, unit)


def _inside(span, unit) -> bool:
    return unit[0] <= span[0] and span[1] <= unit[1]


def word_positions(text: str, a: int, b: int) -> list[tuple[int, int]]:
    return [(m.start() + a, m.end() + a) for m in _WORDTOK.finditer(text[a:b])]


def near(text: str, unit, ma: list, mb: list, distance: int) -> bool:
    """A match of A and a match of B in the unit with at most `distance` words between them."""
    toks = word_positions(text, *unit)

    def idx(span):          # first and last word index covered by a match
        cover = [i for i, (s, e) in enumerate(toks) if s < span[1] and e > span[0]]
        return (cover[0], cover[-1]) if cover else None
    ia = [idx(s) for s in ma if _inside(s, unit)]
    ib = [idx(s) for s in mb if _inside(s, unit)]
    for x in filter(None, ia):
        for y in filter(None, ib):
            if x[1] < y[0] and y[0] - x[1] - 1 <= distance:
                return True
            if y[1] < x[0] and x[0] - y[1] - 1 <= distance:
                return True
    return False


def delimited_spans(text: str, delim: str, include: bool) -> list[tuple[int, int]]:
    """Spans between the named delimiters; ValueError when they are unbalanced, nested, empty,
    padded or cross a line (the answer would be ambiguous)."""
    o, c = DELIMITERS[delim]
    out, start = [], None
    for i, ch in enumerate(text):
        if ch == o:
            if start is not None:
                raise ValueError("nested or unclosed delimiter")
            start = i
        elif ch == c:
            if start is None:
                raise ValueError("closing delimiter without an opening one")
            inner = text[start + 1:i]
            if not inner.strip() or inner != inner.strip() or "\n" in inner:
                raise ValueError("empty, padded or multi-line delimited span")
            out.append((start, i + 1) if include else (start + 1, i))
            start = None
    if start is not None:
        raise ValueError("unclosed delimiter")
    return out


def plan_spans(text: str, plan: dict) -> list[tuple[int, int]]:
    op = plan["op"]
    if op == "occurrences":
        return selected(find(text, plan["term"], plan["matching"]), plan["occurrence"])
    if op == "delimited":
        return delimited_spans(text, plan["delimiter"], plan["include"])
    if op == "proximity":
        us = unit_spans(text, "sentence")
        ma, mb = (find(text, t, plan["matching"]) for t in plan["terms"])
        return [u for u in us if near(text, u, ma, mb, plan["distance"])]
    us = unit_spans(text, plan["unit"])
    if op in ("context", "quote_source"):
        m = find(text, plan["term"], plan["matching"])
        m = selected(m, plan.get("occurrence", "all"))
        return [u for u in us if any(_inside(s, u) for s in m)]
    if op == "boolean":
        ma, mb = (find(text, t, plan["matching"]) for t in plan["terms"])
        out = []
        for u in us:
            a, b = any(_inside(s, u) for s in ma), any(_inside(s, u) for s in mb)
            if {"and": a and b, "or": a or b, "and_not": a and not b}[plan["condition"]]:
                out.append(u)
        return out
    raise ValueError(f"unknown operation {op!r}")


# ----------------------------------------------------------------------------- the Czech request

MATCH_NOTE = {
    "exact_word": ["Počítá se jen přesně tento tvar jako celé slovo; velká a malá písmena i diakritiku rozlišuj.",
                   "Hledej přesně tento tvar jako samostatné slovo, se stejnými velkými a malými písmeny i diakritikou."],
    "exact_string": ["Počítá se každý výskyt tohoto řetězce znaků, i uvnitř delšího slova; velká a malá písmena i diakritiku rozlišuj.",
                     "Hledej přesně tento řetězec kdekoli v textu, i jako část jiného slova, se stejnými velkými a malými písmeny i diakritikou."],
    "ignore_case": ["Počítá se jen přesně tento tvar jako celé slovo, velká a malá písmena ale nerozlišuj.",
                    "Hledej tento tvar jako samostatné slovo bez ohledu na velká a malá písmena (diakritiku rozlišuj)."],
    "ignore_case_diacritics": ["Velká a malá písmena ani diakritiku nerozlišuj, počítá se ale jen celé slovo v tomto tvaru, ne jiné tvary slova.",
                               "Hledej celé slovo bez ohledu na velká a malá písmena a na diakritiku; jiné tvary slova se nepočítají."],
    # the UD-lemma route (czech_gen.det.ud_extract, #35): the term is the base form of the word
    # an operational rule: the tokens whose UD lemma is the term; UD lemmas do not separate senses
    "any_form": ["Počítá se každé slovo, jehož základní tvar je tento (jiný pád, číslo, osoba nebo čas), v jakékoli velikosti písmen; rozhoduje jen základní tvar, ne význam, a slova s jiným základním tvarem (odvozená) se nepočítají.",
                 "Hledej všechna slova se stejným základním tvarem, ať jsou skloňovaná nebo časovaná, bez ohledu na velká a malá písmena; na významu nezáleží a odvozená slova s jiným základním tvarem se nepočítají."],
}
MATCH_NOTE_PL = {
    "exact_word": ["Obě slova se počítají jen přesně v uvedeném tvaru jako celá slova; velká a malá písmena i diakritiku rozlišuj.",
                   "Hledej přesně tyto tvary jako samostatná slova, se stejnými velkými a malými písmeny i diakritikou."],
    "ignore_case": ["Obě slova se počítají jen přesně v uvedeném tvaru jako celá slova, velká a malá písmena ale nerozlišuj.",
                    "Hledej tyto tvary jako samostatná slova bez ohledu na velká a malá písmena (diakritiku rozlišuj)."],
    "ignore_case_diacritics": ["Velká a malá písmena ani diakritiku nerozlišuj, počítají se ale jen celá slova v těchto tvarech, ne jiné tvary slov.",
                               "Hledej celá slova bez ohledu na velká a malá písmena a na diakritiku; jiné tvary slov se nepočítají."],
}
ORD = {"first": "první", "second": "druhý", "third": "třetí", "last": "poslední"}
UNIT_ACC_PL = {"sentence": "celé věty", "paragraph": "celé odstavce"}
UNIT_ACC = {"sentence": "celou větu", "paragraph": "celý odstavec"}
DELIM_NAME = {"quotes": "v uvozovkách „ “", "guillemets": "v uvozovkách » «",
              "parentheses": "v kulatých závorkách ( )", "brackets": "v hranatých závorkách [ ]"}
DELIM_SELF = {"quotes": "uvozovek", "guillemets": "uvozovek", "parentheses": "závorek", "brackets": "závorek"}
OTHER_WORDS = {1: "nejvýše jedno jiné slovo", 2: "nejvýše dvě jiná slova", 3: "nejvýše tři jiná slova",
               5: "nejvýše pět jiných slov"}


PHRASE_WORDING = (("počítá se ale jen celé slovo v tomto tvaru", "počítá se ale jen tento výraz z celých slov"),
                  ("Hledej celé slovo bez", "Hledej výraz z celých slov bez"),
                  ("tento tvar", "tento výraz"), ("celé slovo", "celá slova"), ("samostatné slovo", "samostatná slova"),
                  ("v tomto tvaru", "v tomto znění"), ("jiné tvary slova", "jiné tvary slov"))


def _note(matching: str, v: int, plural: bool, phrase: bool = False) -> str:
    """The matching rule; a term of several words (phrase) is "výraz" matched as whole words."""
    s = (MATCH_NOTE_PL if plural else MATCH_NOTE)[matching][v % 2]
    if phrase and not plural and matching != "exact_string":
        for a, b in PHRASE_WORDING:
            s = s.replace(a, b)
    return s


def describe(plan: dict) -> str:
    op, v = plan["op"], plan.get("v", 0)
    if op == "occurrences":
        t, occ = plan["term"], plan["occurrence"]
        if occ == "all":
            head = [f"Najdi v textu všechny výskyty „{t}“.", f"Vyhledej v textu každý výskyt „{t}“."][v % 2]
        else:
            head = [f"Najdi v textu jen {ORD[occ]} výskyt „{t}“.",
                    f"Vyhledej v textu {ORD[occ]} výskyt „{t}“ (ostatní ne)."][v % 2]
            if occ in ("second", "third"):
                head += " Pokud tolik výskytů v textu není, nevybírej nic."
        if plan["matching"] == "any_form":
            head = head.replace(f"„{t}“", f"slova „{t}“", 1)
        return head + " " + _note(plan["matching"], v, False, " " in t)
    if op == "context":
        t, unit, occ = plan["term"], plan["unit"], plan["occurrence"]
        each = "každou" if unit == "sentence" else "každý"
        if occ == "all":
            head = [f"Vypiš {UNIT_ACC_PL[unit]}, ve kterých se vyskytuje „{t}“; {each} jen jednou.",
                    f"Najdi {UNIT_ACC_PL[unit]}, které obsahují „{t}“, a uveď {each} jednou."][v % 2]
        else:
            when = {"first": "poprvé", "last": "naposledy"}[occ]
            rel = "které" if unit == "sentence" else "kterém"
            head = f"Vypiš {UNIT_ACC[unit]}, ve {rel} se „{t}“ vyskytuje {when}."
        if plan["matching"] == "any_form":
            head = head.replace(f"„{t}“", f"slovo „{t}“", 1)
        return head + " " + _note(plan["matching"], v, False, " " in t)
    if op == "quote_source":
        unit, q = plan["unit"], plan["term"]
        if unit == "sentence":
            heads = [f"Najdi v textu větu, ze které pochází úryvek „{q}“, a vypiš ji celou.",
                     f"Ve které větě textu stojí úryvek „{q}“? Vypiš celou tu větu."]
        else:
            heads = [f"Najdi v textu odstavec, ze kterého pochází úryvek „{q}“, a vypiš ho celý.",
                     f"Ve kterém odstavci textu stojí úryvek „{q}“? Vypiš celý ten odstavec."]
        return heads[v % 2] + " Počítá se jen výskyt úryvku v přesně tomto znění."
    if op == "boolean":
        a, b = plan["terms"]
        unit, cond = plan["unit"], plan["condition"]
        cond_txt = {"and": f"obsahují „{a}“ i „{b}“",
                    "or": f"obsahují „{a}“ nebo „{b}“ (nebo obojí)",
                    "and_not": f"obsahují „{a}“, ale neobsahují „{b}“"}[cond]
        head = [f"Vypiš všechny {UNIT_ACC_PL[unit].split()[1]}, které {cond_txt}.",
                f"Najdi {UNIT_ACC_PL[unit]}, které {cond_txt}."][v % 2]
        return head + " " + _note(plan["matching"], v, True)
    if op == "proximity":
        a, b = plan["terms"]
        n = plan["distance"]
        head = [f"Vypiš všechny věty, ve kterých stojí „{a}“ a „{b}“ blízko sebe: mezi nimi {'jsou' if n in (2, 3) else 'je'} {OTHER_WORDS[n]} "
                "(v libovolném pořadí).",
                f"Najdi celé věty, kde „{a}“ a „{b}“ dělí {OTHER_WORDS[n]}, v jakémkoli pořadí."][v % 2]
        head += " Slovem je každá skupina písmen nebo číslic; interpunkce se nepočítá."
        return head + " " + _note(plan["matching"], v, True)
    if op == "delimited":
        d = plan["delimiter"]
        what = f"včetně {DELIM_SELF[d]}" if plan["include"] else f"bez samotných {DELIM_SELF[d]}"
        head = [f"Vypiš doslova všechny úseky textu {DELIM_NAME[d]}, {what}.",
                f"Najdi v textu všechno, co stojí {DELIM_NAME[d]}, a uveď to přesně, {what}."][v % 2]
        if d in ("quotes", "guillemets"):
            head += " Nerozhoduj, zda jde o přímou řeč nebo citát; počítá se každý takto ohraničený úsek."
        return head
    raise ValueError(f"unknown operation {op!r}")


def dumps(plan: dict) -> str:
    return json.dumps(plan, ensure_ascii=False, sort_keys=True)


# ----------------------------------------------------------------------------- sampling

def _words(text: str) -> list[str]:
    return [w for w in dict.fromkeys(_TOKEN.findall(text)) if len(w) >= 3]


def _pick(rng, xs: list):
    return xs[int(rng.random() * len(xs))] if xs else None


def _variant_term(text: str, matching: str, rng) -> str | None:
    """A term whose looser match differs from the exact one when possible (a case variant for
    ignore_case, a form without diacritics for ignore_case_diacritics)."""
    ws = [w for w in _words(text) if len(w) >= 4]
    if matching == "ignore_case":
        good = [w for w in ws if len(find(text, w, "ignore_case")) > len(find_matches(text, w))]
        w = _pick(rng, good) or _pick(rng, ws)
        if w and rng.random() < 0.5:
            w = w.lower() if w[0].isupper() else w.capitalize()
        return w
    if matching == "ignore_case_diacritics":
        w = _pick(rng, [w for w in ws if fold(w) != w.lower()])
        return fold(w) if w else None
    return None


def _absent_term(text: str, outside: str, matching: str, rng) -> str | None:
    """A term with no match: a case variant only a looser reading would match (exact modes, half
    of the draws), or a word of the document outside the passage that no looser reading finds."""
    if matching in ("exact_word", "exact_string") and rng.random() < 0.5:
        cands = [w.lower() if w[0].isupper() else w.capitalize() for w in _words(text) if len(w) >= 4]
        cands = [c for c in cands if not find(text, c, matching)]
        if cands:
            return _pick(rng, cands)
    ft = fold(text)
    w = _pick(rng, [w for w in _words(outside) if len(w) >= 4 and fold(w) not in ft])
    if w and matching == "ignore_case_diacritics":
        w = fold(w)
    return w


def _term(text: str, matching: str, rng, n_min: int = 1) -> str | None:
    """A term of the passage with at least n_min matches."""
    if matching in ("ignore_case", "ignore_case_diacritics"):
        for _ in range(4):
            t = _variant_term(text, matching, rng)
            if t and len(find(text, t, matching)) >= n_min:
                return t
        return None
    if matching == "exact_string":      # inside a longer word, so whole-word matching would count fewer
        frags = list(dict.fromkeys(w[:k] for w in _TOKEN.findall(text) if len(w) >= 6 for k in (3, 4)))
        frags = [f for f in frags if len(find(text, f, matching)) >= n_min
                 and len(find_matches(text, f)) < len(find(text, f, matching))]
        return _pick(rng, frags)
    cands = [w for w in _words(text) if len(find_matches(text, w)) >= n_min]
    if rng.random() < 0.25:
        cands = [p for p in dict.fromkeys(_phrases(text, 2)) if len(find_matches(text, p)) >= n_min] or cands
    return _pick(rng, cands)


def _excerpts(text: str) -> list[str]:
    """Runs of 5-12 words of one line, starting and ending with a letter."""
    out = []
    for line in text.split("\n"):
        toks = line.split(" ")
        for n in (5, 7, 9, 12):
            for i in range(0, max(0, len(toks) - n + 1), 3):
                s = " ".join(toks[i:i + n])
                if s and s[0].isalpha() and s[-1].isalpha():
                    out.append(s)
    return out


def _pair_plan(op: str, params: dict, text: str, matching: str, empty: bool, v: int, rng) -> dict | None:
    """boolean / proximity: two terms; for and, and_not and proximity the first is drawn from one
    unit (the second too, except for and_not). Answers that select every unit are not used."""
    if matching == "exact_string":
        return None
    unit = params.get("unit", "sentence") if op == "boolean" else "sentence"
    us = unit_spans(text, unit)
    ws = [w for w in _words(text) if len(w) >= 4]
    if len(ws) < 2:
        return None
    together = op == "proximity" or params.get("condition") in ("and", "and_not")
    for _ in range(16):
        if together and not empty:
            u = us[int(rng.random() * len(us))]
            uw = [w for w in _words(text[u[0]:u[1]]) if len(w) >= 4]
            if len(uw) < 2:
                continue
            a, b = _pick(rng, uw), _pick(rng, uw)
            if params.get("condition") == "and_not":
                b = _pick(rng, ws)
        else:
            a, b = _pick(rng, ws), _pick(rng, ws)
        if a == b or fold(a) == fold(b):
            continue
        if matching == "ignore_case_diacritics":
            a, b = fold(a), fold(b)
        elif matching == "ignore_case" and rng.random() < 0.3:
            a = a.lower()
        plan = {"op": op, "terms": [a, b], "matching": matching, "v": v}
        if op == "boolean":
            plan.update(unit=unit, condition=params["condition"])
        else:
            plan["distance"] = int(params["distance"])
        got = plan_spans(text, plan)
        if bool(got) == empty or (got and len(got) == len(us)):
            continue
        return plan
    return None


def sample_plan(op: str, params: dict, text: str, outside: str, rng) -> dict | None:
    """A plan of the operation whose answer is empty exactly when params['result'] is empty."""
    empty = params["result"] == "empty"
    v = int(rng.random() * 2)
    matching = params.get("matching", "exact_word")
    if op == "occurrences":
        occ = params["occurrence"]
        need = {"second": 2, "third": 3}.get(occ, 1)
        if empty:
            term = None
            if need > 1 and rng.random() < 0.5:      # present, but fewer times than requested
                few = [w for w in dict.fromkeys(_words(text)) if 0 < len(find(text, w, matching)) < need]
                term = _pick(rng, few)
            term = term or _absent_term(text, outside, matching, rng)
        else:
            term = _term(text, matching, rng, 2) if occ in ("all", "last") and rng.random() < 0.6 else None
            term = term or _term(text, matching, rng, need)
        if not term:
            return None
        return {"op": op, "term": term, "matching": matching, "occurrence": occ, "v": v}
    if op == "context":
        term = _absent_term(text, outside, matching, rng) if empty else _term(text, matching, rng)
        if not term:
            return None
        return {"op": op, "term": term, "matching": matching, "unit": params["unit"],
                "occurrence": params["occurrence"], "v": v}
    if op == "quote_source":
        if empty:              # an excerpt of the same document outside the passage
            cands = [p for p in _excerpts(outside) if p not in text]
        else:
            us = unit_spans(text, params["unit"])
            u = us[int(rng.random() * len(us))]
            cands = [p for p in _excerpts(text[u[0]:u[1]]) if len(find(text, p, "exact_string")) == 1]
        q = _pick(rng, cands)
        if not q:
            return None
        return {"op": op, "term": q, "matching": "exact_string", "unit": params["unit"], "v": v}
    if op in ("boolean", "proximity"):
        return _pair_plan(op, params, text, matching, empty, v, rng)
    if op == "delimited":
        include = params["include_delimiters"] in (True, "true", "True")
        present = []
        for d in DELIMITERS:
            try:
                if delimited_spans(text, d, include):
                    present.append(d)
            except ValueError:
                continue
        wanted = params.get("delimiter")
        if empty:
            opts = [x for x in DELIMITERS if DELIMITERS[x][0] not in text and DELIMITERS[x][1] not in text]
        else:
            opts = present
        d = (wanted if wanted in opts else None) if wanted else _pick(rng, opts)
        if d is None:
            return None
        return {"op": op, "delimiter": d, "include": include, "v": v}
    raise ValueError(f"unknown operation {op!r}")


def check_plan(text: str, plan: dict) -> list[tuple[int, int]]:
    """The answer spans, or ValueError when the plan would be ambiguous on this text."""
    terms = plan["terms"] if "terms" in plan else [plan["term"]] if "term" in plan else []
    if any(has_overlap(text, t, plan.get("matching", "exact_word")) for t in terms):
        raise ValueError("two occurrences of a term overlap")
    spans = plan_spans(text, plan)
    texts = [text[a:b] for a, b in spans]
    if len(set(texts)) != len(texts) and plan["op"] != "occurrences":
        raise ValueError("two answer spans have the same text")
    if plan["op"] in UNIT_OPS + ("proximity",):
        ut = [text[a:b] for a, b in unit_spans(text, plan.get("unit", "sentence"))]
        if len(set(ut)) != len(ut):
            raise ValueError("two units of the passage have the same text")
    if any("[[" in t or "]]" in t for t in texts):
        raise ValueError("a span holds the marker [[ ]]")
    return spans


KEEP = {"occurrences": {"matching", "occurrence"},
        "context": {"matching", "occurrence", "unit"},
        "quote_source": {"unit"},
        "boolean": {"matching", "unit", "condition"},
        "proximity": {"matching", "distance"},
        "delimited": {"delimiter", "include_delimiters"}}


class LexicalPassages(DetSampler):
    """ext.lexical_match: a clean passage and a request plan sampled in code (module docstring).
    The spec's parameter weights choose the operation, matching, occurrence, unit, condition,
    distance and result; a parameter the operation does not use is dropped from the record. An
    unconfigured delimiter is one present in the passage (absent for an empty result).
    context takes all, first or last; boolean and proximity never use exact_string (such draws
    give no instance). Up to three passages of a document are tried."""
    name = "lexical_passages"
    version = "1"
    SUPPORTED = {"operation": OPERATIONS, "matching": MATCHINGS, "occurrence": OCCURRENCES,
                 "unit": ("sentence", "paragraph"), "condition": CONDITIONS, "distance": DISTANCES,
                 "delimiter": tuple(DELIMITERS), "result": ("nonempty", "empty")}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        op = params["operation"]
        if op == "context" and params.get("occurrence") in ("second", "third"):
            return None
        if op in ("boolean", "proximity") and params.get("matching") == "exact_string":
            return None
        if op == "delimited" and "delimiter" not in (spec.get("parameters") or {}):
            params.pop("delimiter", None)
        rng = ctx.rng(task["id"], "lexical", doc["id"])
        for k in range(3):
            span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"], k), tuple(spec["length_words"]))
            if span is None:
                continue
            text = doc["text"][span[0]:span[1]]
            if not looks_clean(text) or not ctx.text_ok(text, spec) or "[[" in text or "]]" in text:
                continue
            if op not in ("delimited", "occurrences"):
                try:
                    unit_spans(text, params.get("unit", "sentence") if op in UNIT_OPS else "sentence")
                except C.NotApplicable:
                    continue
            outside = doc["text"][:span[0]] + "\n\n" + doc["text"][span[1]:]
            try:
                plan = sample_plan(op, params, text, outside, rng)
                if plan is None:
                    continue
                spans = check_plan(text, plan)
            except (ValueError, C.NotApplicable):
                continue
            if bool(spans) == (params["result"] == "empty"):
                continue
            p = {k: v for k, v in params.items() if k in KEEP[op] | {"operation", "result"}}
            if op == "delimited":
                p["delimiter"] = plan["delimiter"]
            inp = {"text": text, "command": describe(plan), "plan": dumps(plan)}
            derived = [{"field": "command", "kind": "given",
                        "rule": "the Czech request derived in code from the plan (czech_gen.det.lexical.describe)"},
                       {"field": "plan", "kind": "given",
                        "rule": "the search plan sampled in code (JSON); the request and the target follow from it"}]
            return make_instance(task_id=task["id"], parameters=p, input=inp,
                                 sources=[source_ref(doc, span, "main", "text")], sampler=self.info(),
                                 seed=ctx.seed, strata=stratum, derived=derived)
        return None


@rechecked
class LexicalSpans(LocalGenerator):
    """spans: the verbatim answer spans of the plan, in text order, all labelled LABEL."""
    name = "lexical_spans"
    version = "1"
    method = "deterministic"
    tools = {"search": "czech_gen.det.lexical (exact matching; units of czech_gen.det.commands)"}

    def target(self, instance):
        inp = instance["input"]
        try:
            spans = check_plan(inp["text"], json.loads(inp["plan"]))
        except (ValueError, C.NotApplicable) as e:
            raise Reject(str(e)) from e
        return {"spans": [{"start": a, "end": b, "text": inp["text"][a:b], "label": LABEL} for a, b in spans],
                "label_set": [LABEL]}

    def validate(self, rec, target):
        p = []
        inp, par = rec["input"], rec["parameters"]
        try:
            plan = json.loads(inp["plan"])
        except (ValueError, KeyError) as e:
            return [f"the plan: {e}"]
        if plan.get("op") != par["operation"]:
            p.append("the plan's operation differs from the parameter")
        try:
            if describe(plan) != inp.get("command"):
                p.append("the command is not the one the plan gives")
        except (KeyError, ValueError) as e:
            p.append(f"the plan cannot be described: {e}")
        for k in ("matching", "occurrence", "unit", "condition", "delimiter"):
            if k in par and plan.get(k) != par[k]:
                p.append(f"the plan's {k} differs from the parameter")
        if "distance" in par and int(par["distance"]) != plan.get("distance"):
            p.append("the plan's distance differs from the parameter")
        if "include_delimiters" in par and (par["include_delimiters"] in (True, "true", "True")) != plan.get("include"):
            p.append("the plan's include differs from include_delimiters")
        if (par["result"] == "empty") != (not target["spans"]):
            p.append("result does not fit the answer")
        text = inp["text"]
        for s in target["spans"]:
            if text[s["start"]:s["end"]] != s["text"] or s["text"] != s["text"].strip():
                p.append(f"span {s['text'][:30]!r} is not the input at its offsets or is padded")
        return p


SAMPLERS = [LexicalPassages()]
GENERATORS = [LexicalSpans]
TASKS = {"ext.lexical_match": ("lexical_passages", "lexical_spans")}
