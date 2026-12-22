"""Literal, positional and compound edit commands for rw.selective_edit (#55).

A command is a small JSON plan (one dict) sampled in code. From it the code derives both the
Czech command shown to the student (`describe`) and the exact edited text (`command_edits`);
there is no natural-language parser. A record stores the plan (input field `plan`, JSON) and the
command text (input field `command`); validation recomputes both.

Commands (`op`):

    literal     case           letter case of selected spans: upper, lower, capitalize_words
                wrap           selected spans between two delimiters
                remove_chars   digits, punctuation, commas, quotation marks or parentheses
                replace_chars  digits -> "#", typographic quotes -> '"', dashes -> "-"
                replace, remove, redact, remove_sentence
                               the pattern operations of selective.py (in compound commands)
    positional  remove_unit, swap_units, move_unit (to the start or the end), duplicate_unit
                number_paragraphs ("1. " or "1) " before each paragraph)
                regroup        paragraphs of 2 or 3 sentences
    compound    2-3 commands, independent (positions and occurrences counted in the original
                text; their edits must neither overlap nor touch) or sequential (each applies to the previous result)

A selection (`select`, for case and wrap) is a pattern ({pattern, occurrence, matching}), a unit
({unit, index}) or the whole text ({whole: true}). Units are sentences and paragraphs of prose
passages only (every paragraph one line ending like a sentence, sentence boundaries
unambiguous); an index counts from 1, -1 is the last and -2 the last but one. An index past the
end selects nothing: such a command says what to do then (`guard`), and the text stays
unchanged.

Whitespace: removals use the policy of selective.removal_spans (a removal takes the spaces that
join it; an emptied paragraph goes with its blank line). Removing characters deletes only them,
except that a whitespace-separated word left empty is removed as a whole with its space (the
command says so). Moved and duplicated sentences are joined by one space, paragraphs by a blank
line.
"""

from __future__ import annotations

import json
import re
import unicodedata

from .. import units
from .common import apply_edits, char_edits

NEW_OPERATIONS = ("case", "wrap", "remove_chars", "replace_chars", "remove_unit", "swap_units",
                  "move_unit", "duplicate_unit", "number_paragraphs", "regroup", "compound")
PATTERN_OPS = ("replace", "remove", "redact", "remove_sentence")
UNIT_OPS = ("remove_unit", "swap_units", "move_unit", "duplicate_unit")
CASE_MODES = ("upper", "lower", "capitalize_words")
DELIMS = {"quotes": ("„", "“"), "parentheses": ("(", ")"), "brackets": ("[", "]"), "asterisks": ("*", "*")}
REMOVE_CHARS = ("digits", "punctuation", "comma", "quotes", "parentheses")
REPLACE_CHARS = {"digits": "#", "quotes": '"', "dashes": "-"}
QUOTES = "„“”«»\""
TYPO_QUOTES = "„“”«»"
SENT_END = ".!?…"
_UPPER_START = re.compile(r"^[„\"(«–—-]?\s?[^\W\d_]")
_HIDDEN_BOUNDARY = re.compile(r"[.!?…][\"“”»)]? +[„\"(«]?[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]")


class NotApplicable(ValueError):
    """The command cannot act on this text (e.g. sentence units in a non-prose passage)."""


# ----------------------------------------------------------------------------- characters and units

def char_class(chars: str):
    if chars == "digits":
        return lambda c: c.isdigit()
    if chars == "punctuation":
        return lambda c: unicodedata.category(c).startswith("P")
    if chars == "comma":
        return lambda c: c == ","
    if chars == "quotes":
        return lambda c: c in QUOTES
    if chars == "parentheses":
        return lambda c: c in "()"
    if chars == "dashes":
        return lambda c: c in "–—"
    raise ValueError(f"unknown character class {chars!r}")


def prose_blocks(text: str) -> list[tuple[int, int]] | None:
    """The paragraphs when every one is a single line ending like a sentence, else None."""
    blocks = units.block_spans(text)
    for a, b in blocks:
        blk = text[a:b]
        if "\n" in blk or blk.rstrip("“”\"»)")[-1:] not in SENT_END:
            return None
    return blocks


def sentences(text: str) -> list[tuple[int, int]] | None:
    """Sentence spans of a prose passage with unambiguous boundaries, else None: the splitter's
    sentences cover each paragraph (only spaces between them), each starts like a sentence and
    ends with sentence punctuation, and no sentence holds another likely boundary (". A")."""
    blocks = prose_blocks(text)
    if not blocks:
        return None
    spans = units.sentence_spans(text)
    for a, b in blocks:
        inner = [s for s in spans if a <= s[0] < b]
        if not inner or inner[0][0] != a or inner[-1][1] != b:
            return None
        for (_, e), (s, _) in zip(inner, inner[1:]):
            if text[e:s].strip(" "):
                return None
    for a, b in spans:
        s = text[a:b]
        if not _UPPER_START.match(s) or not (s[:1].isupper() or not s[:1].isalpha()) \
                or s.rstrip("“”\"»)")[-1:] not in SENT_END or _HIDDEN_BOUNDARY.search(s):
            return None
        first = next((c for c in s if c.isalpha()), "")
        if not first.isupper():
            return None
    return spans


def unit_spans(text: str, unit: str) -> list[tuple[int, int]]:
    if unit == "sentence":
        spans = sentences(text)
    elif unit == "paragraph":
        spans = prose_blocks(text) if sentences(text) is not None else None
    else:
        raise ValueError(f"unknown unit {unit!r}")
    if spans is None:
        raise NotApplicable(f"{unit} commands need a prose passage with clear sentence boundaries")
    return spans


def resolve(index: int, n: int) -> int | None:
    k = index - 1 if index > 0 else n + index
    return k if 0 <= k < n else None


# ----------------------------------------------------------------------------- matching

def find(text: str, pattern: str, matching: str) -> list[tuple[int, int]]:
    from .selective import find_matches
    if matching == "exact_word":
        return find_matches(text, pattern)
    if matching == "exact_string":
        return [(m.start(), m.end()) for m in re.finditer(re.escape(pattern), text)]
    raise ValueError(f"unknown matching {matching!r}")


def selected(matches: list, occurrence: str) -> list:
    k = {"first": 0, "second": 1, "third": 2, "last": -1}.get(occurrence)
    if occurrence == "all":
        return list(matches)
    if k is None:
        raise ValueError(f"unknown occurrence {occurrence!r}")
    try:
        return [matches[k]]
    except IndexError:
        return []


def selection_spans(text: str, sel: dict) -> list[tuple[int, int]]:
    if sel.get("whole"):
        return [(0, len(text))]
    if "pattern" in sel:
        return selected(find(text, sel["pattern"], sel["matching"]), sel["occurrence"])
    spans = unit_spans(text, sel["unit"])
    k = resolve(sel["index"], len(spans))
    return [] if k is None else [spans[k]]


# ----------------------------------------------------------------------------- edits

def _case(s: str, mode: str) -> str:
    if mode == "upper":
        return s.upper()
    if mode == "lower":
        return s.lower()

    def cap(m):
        tok = m.group(0)
        i = 0
        while i < len(tok) and unicodedata.category(tok[i]).startswith("P"):
            i += 1
        return tok[:i] + tok[i].upper() + tok[i + 1:] if i < len(tok) and tok[i].isalpha() else tok
    return re.sub(r"\S+", cap, s)


def _edit(text, a, b, rep, typ):
    return {"start": a, "end": b, "original": text[a:b], "replacement": rep, "type": typ}


def _sep(unit: str) -> str:
    return " " if unit == "sentence" else "\n\n"


def command_edits(text: str, cmd: dict) -> list[dict]:
    """text_edit edits of one command on text (source offsets, sorted, non-overlapping)."""
    from .selective import removal_spans, selective_edits
    op = cmd["op"]
    if op in PATTERN_OPS:
        out = selective_edits(text, cmd["pattern"], op, cmd["occurrence"], cmd.get("replacement"),
                              matching=cmd.get("matching", "exact_word"))
    elif op == "case":
        out = []
        for a, b in selection_spans(text, cmd["select"]):
            new = _case(text[a:b], cmd["mode"])
            if new != text[a:b]:
                out.append(_edit(text, a, b, new, op))
    elif op == "wrap":
        o, c = DELIMS[cmd["delims"]]
        out = [_edit(text, a, b, o + text[a:b] + c, op) for a, b in selection_spans(text, cmd["select"])]
    elif op == "remove_chars":
        hit = char_class(cmd["chars"])
        empty, out = [], []
        for m in re.finditer(r"\S+", text):
            new = "".join(c for c in m.group(0) if not hit(c))
            if not new:
                empty.append((m.start(), m.end()))
            elif new != m.group(0):
                out.append(_edit(text, m.start(), m.end(), new, op))
        out += [_edit(text, a, b, "", op) for a, b in removal_spans(text, empty)]
    elif op == "replace_chars":
        hit, rep = char_class(cmd["chars"]), REPLACE_CHARS[cmd["chars"]]
        out = [_edit(text, i, i + 1, rep, op) for i, c in enumerate(text) if hit(c) and c != rep]
    elif op in UNIT_OPS:
        spans = unit_spans(text, cmd["unit"])
        k = resolve(cmd["index"], len(spans))
        if k is None:
            return []
        a, b = spans[k]
        if op == "remove_unit":
            out = [_edit(text, x, y, "", op) for x, y in removal_spans(text, [(a, b)])]
        elif op == "swap_units":
            j = resolve(cmd["index2"], len(spans))
            if j is None:
                return []
            if j == k:
                raise ValueError("swapping a unit with itself")
            c, d = spans[j]
            out = [_edit(text, a, b, text[c:d], op), _edit(text, c, d, text[a:b], op)]
        elif op == "move_unit":
            if (cmd["to"] == "start" and k == 0) or (cmd["to"] == "end" and k == len(spans) - 1):
                raise ValueError("moving a unit to where it is")
            out = [_edit(text, x, y, "", op) for x, y in removal_spans(text, [(a, b)])]
            if cmd["to"] == "start":
                out.append(_edit(text, spans[0][0], spans[0][0], text[a:b] + _sep(cmd["unit"]), op))
            else:
                out.append(_edit(text, spans[-1][1], spans[-1][1], _sep(cmd["unit"]) + text[a:b], op))
        else:                                   # duplicate_unit
            out = [_edit(text, b, b, _sep(cmd["unit"]) + text[a:b], op)]
    elif op == "number_paragraphs":
        blocks = unit_spans(text, "paragraph")
        fmt = {"dot": "{}. ", "paren": "{}) "}[cmd["style"]]
        out = [_edit(text, a, a, fmt.format(i + 1), op) for i, (a, _) in enumerate(blocks)]
    elif op == "regroup":
        sents = unit_spans(text, "sentence")
        out = []
        for i, ((_, e), (s, _)) in enumerate(zip(sents, sents[1:])):
            want = "\n\n" if (i + 1) % cmd["size"] == 0 else " "
            if text[e:s] != want:
                out.append(_edit(text, e, s, want, op))
    else:
        raise ValueError(f"unknown command {op!r}")
    out.sort(key=lambda e: (e["start"], e["end"]))
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"] or (y["start"] == x["start"] and x["start"] == x["end"]):
            raise ValueError("overlapping edits")
    return out


def plan_edits(text: str, plan: dict) -> tuple[str, list[dict]]:
    """(edited text, edits on the original) of a plan: one command, or a compound one."""
    if plan["op"] != "compound":
        edits = command_edits(text, plan)
        return apply_edits(text, edits), edits
    if plan["sequencing"] == "independent":
        edits = sorted((e for c in plan["commands"] for e in command_edits(text, c)),
                       key=lambda e: (e["start"], e["end"]))
        for x, y in zip(edits, edits[1:]):
            if y["start"] <= x["end"]:      # touching edits (e.g. a sentence changed and copied) are ambiguous
                raise ValueError("the commands' edits overlap or touch")
        return apply_edits(text, edits), edits
    cur = text
    for c in plan["commands"]:
        cur = apply_edits(cur, command_edits(cur, c))
    edits = [dict(e, type="compound") for e in char_edits(text, cur)] if cur != text else []
    return cur, edits


# ----------------------------------------------------------------------------- Czech commands

ORD_ACC = {
    "sentence": {1: "první", 2: "druhou", 3: "třetí", 4: "čtvrtou", 5: "pátou", 6: "šestou", 7: "sedmou",
                 8: "osmou", 9: "devátou", 10: "desátou", -1: "poslední", -2: "předposlední"},
    "paragraph": {1: "první", 2: "druhý", 3: "třetí", 4: "čtvrtý", 5: "pátý", 6: "šestý", 7: "sedmý",
                  8: "osmý", 9: "devátý", 10: "desátý", -1: "poslední", -2: "předposlední"},
}
NOUN_ACC = {"sentence": "větu", "paragraph": "odstavec"}
NOUN_GEN_PL = {"sentence": "vět", "paragraph": "odstavců"}
OCC_ACC = {"all": "každý výskyt", "first": "první výskyt", "second": "druhý výskyt", "third": "třetí výskyt",
           "last": "poslední výskyt"}
MATCH_NOTE = {"exact_word": ["(přesně v tomto tvaru, jako celé slovo, s rozlišením velkých a malých písmen)",
                             "(jen přesně tento tvar jako samostatné slovo; na velikosti písmen záleží)"],
              "exact_string": ["(přesně tento řetězec kdekoli, i uvnitř delšího slova; na velikosti písmen záleží)",
                               "(každý výskyt tohoto řetězce znaků, i jako části jiného slova, s rozlišením velkých a malých písmen)"]}
CASE_PHRASE = {"upper": ["velkými písmeny", "celé velkými písmeny"],
               "lower": ["malými písmeny", "celé malými písmeny"],
               "capitalize_words": ["tak, aby každé slovo začínalo velkým písmenem (ostatní písmena neměň)",
                                    "s velkým prvním písmenem každého slova (zbytek slov ponech)"]}
DELIM_PHRASE = {"quotes": "do uvozovek „ “", "parentheses": "do kulatých závorek", "brackets": "do hranatých závorek",
                "asterisks": "mezi hvězdičky (*…*)"}
REMOVE_CHARS_PHRASE = {
    "digits": ["Odstraň z textu všechny číslice.", "Vymaž z textu všechny číslice."],
    "punctuation": ["Odstraň z textu všechna interpunkční znaménka (tečky, čárky, uvozovky, závorky, pomlčky, spojovníky apod.).",
                    "Vymaž veškerou interpunkci (tečky, čárky, dvojtečky, uvozovky, závorky, pomlčky i spojovníky)."],
    "comma": ["Odstraň z textu všechny čárky.", "Vymaž z textu každou čárku."],
    "quotes": ["Odstraň z textu všechny uvozovky.", "Vymaž všechny uvozovky, text v nich ponech."],
    "parentheses": ["Odstraň z textu všechny kulaté závorky, jejich obsah ponech.",
                    "Vymaž kulaté závorky (jen samotné znaky závorek, obsah zůstane)."],
}
EMPTY_WORD_NOTE = ["Slovo, ze kterého nic nezbude, vynech i s mezerou.",
                   "Když tím z nějakého slova nezbude nic, odstraň ho i s mezerou za ním."]
REPLACE_CHARS_PHRASE = {
    "digits": ["Nahraď každou číslici znakem #.", "Místo každé číslice napiš znak #."],
    "quotes": ["Nahraď všechny typografické uvozovky („ “ ” « ») rovnými uvozovkami \".",
               "Všechny uvozovky typu „ “ ” « » změň na rovné uvozovky \"."],
    "dashes": ["Nahraď všechny pomlčky (– a —) obyčejným spojovníkem -.",
               "Každou pomlčku – nebo — změň na krátký spojovník -."],
}
GUARD = {"sentence": ["Pokud text tolik vět nemá, nech ho beze změny.",
                      "Když taková věta v textu není, text neměň."],
         "paragraph": ["Pokud text tolik odstavců nemá, nech ho beze změny.",
                       "Když takový odstavec v textu není, text neměň."]}
INDEPENDENT = ["Pořadí vět a odstavců i výskyty počítej vždy v původním textu.",
               "Všechny pokyny se vztahují k původnímu textu (i pořadí vět, odstavců a výskytů)."]
SEQUENTIAL = ["Proveď je postupně v tomto pořadí; každý další krok se týká textu po předchozích krocích (i pořadí vět, odstavců a výskytů).",
              "Postupuj krok za krokem: každý krok uplatni na výsledek předchozího a pořadí vět, odstavců i výskyty počítej v aktuální podobě textu."]


def match_note(pattern: str, matching: str, v: int) -> str:
    note = MATCH_NOTE[matching][v % 2]
    if matching == "exact_word" and " " in pattern:          # a phrase or a name
        note = note.replace("jako celé slovo", "jako celá slova").replace("jako samostatné slovo", "jako samostatná slova")
    return note


def _ord(unit: str, index: int) -> str:
    if index not in ORD_ACC[unit]:
        raise ValueError(f"no ordinal for {index}")
    return ORD_ACC[unit][index]


def _sel_phrase(sel: dict, v: int) -> str:
    """The selection in the accusative ("druhou větu", "každý výskyt „X“ (…)", "celý text")."""
    if sel.get("whole"):
        return "celý text"
    if "pattern" in sel:
        return f"{OCC_ACC[sel['occurrence']]} „{sel['pattern']}“ {match_note(sel['pattern'], sel['matching'], v)}"
    return f"{_ord(sel['unit'], sel['index'])} {NOUN_ACC[sel['unit']]}"


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def describe(cmd: dict) -> str:
    """The Czech command of one command (its phrasing variant cmd["v"])."""
    op, v = cmd["op"], cmd.get("v", 0)
    if op in PATTERN_OPS:
        occ = "" if cmd["occurrence"] == "all" else f" (jen {OCC_ACC[cmd['occurrence']]})"
        note = match_note(cmd["pattern"], cmd.get("matching", "exact_word"), v)
        p = f"„{cmd['pattern']}“ {note}"
        s = {"replace": [f"Nahraď {p} výrazem „{cmd.get('replacement')}“{occ}.",
                         f"Zaměň {p} za „{cmd.get('replacement')}“{occ}."],
             "remove": [f"Odstraň {p}{occ}.", f"Vymaž z textu {p}{occ}."],
             "redact": [f"Nahraď {p} značkou […]{occ}.", f"Začerni {p}: dej místo něj […]{occ}."],
             "remove_sentence": [f"Odstraň větu, která obsahuje {p}{occ}.",
                                 f"Vymaž větu s výrazem {p}{occ}."]}[op][v % 2]
        if op == "remove_sentence" and cmd["occurrence"] == "all":
            s = s.replace("větu", "každou větu", 1)
        return s
    if op == "case":
        what = _sel_phrase(cmd["select"], v)
        phrase = CASE_PHRASE[cmd["mode"]][v % 2]
        s = [f"Napiš {what} {phrase}.", f"Přepiš {what} {phrase}."][v // 2 % 2]
    elif op == "wrap":
        what = _sel_phrase(cmd["select"], v)
        unit = cmd["select"].get("unit")
        extra = {"sentence": " (celou, i s interpunkcí na konci)", "paragraph": " (celý, i s interpunkcí na konci)"}.get(unit, "")
        s = [f"Dej {what}{extra} {DELIM_PHRASE[cmd['delims']]}.",
             f"Uzavři {what}{extra} {DELIM_PHRASE[cmd['delims']]}."][v // 2 % 2]
    elif op == "remove_chars":
        s = REMOVE_CHARS_PHRASE[cmd["chars"]][v % 2]
        if cmd["chars"] in ("digits", "punctuation", "quotes", "parentheses"):
            s += " " + EMPTY_WORD_NOTE[v // 2 % 2]
    elif op == "replace_chars":
        s = REPLACE_CHARS_PHRASE[cmd["chars"]][v % 2]
    elif op in UNIT_OPS:
        u = cmd["unit"]
        what = f"{_ord(u, cmd['index'])} {NOUN_ACC[u]}"
        if op == "remove_unit":
            s = [f"Odstraň {what}.", f"Vymaž z textu {what}.", f"Vypusť {what}."][v % 3]
        elif op == "swap_units":
            pair = f"{_ord(u, cmd['index'])} a {_ord(u, cmd['index2'])} {NOUN_ACC[u]}"
            s = [f"Prohoď {pair}.", f"Vyměň mezi sebou {pair}."][v % 2]
        elif op == "move_unit":
            where = "na začátek textu" if cmd["to"] == "start" else "na konec textu"
            s = [f"Přesuň {what} {where}.", f"{_cap(what)} přesuň {where}."][v % 2]
        else:
            pron = "ji" if u == "sentence" else "ho"
            after = "za ni" if u == "sentence" else "za něj"
            s = [f"Zopakuj {what}: napiš {pron} ještě jednou hned {after}.",
                 f"Zdvoj {what} – kopii vlož hned {after}."][v % 2]
    elif op == "number_paragraphs":
        ex = {"dot": "„1. “, „2. “", "paren": "„1) “, „2) “"}[cmd["style"]]
        mark = {"dot": "s tečkou", "paren": "se závorkou"}[cmd["style"]]
        s = [f"Očísluj odstavce: na začátek každého odstavce napiš jeho pořadové číslo {mark} a mezerou ({ex} …).",
             f"Před každý odstavec dej jeho číslo {mark} a mezerou ({ex} atd.)."][v % 2]
    elif op == "regroup":
        loc, acc = {2: ("dvou", "dvě"), 3: ("třech", "tři")}[cmd["size"]]
        s = [f"Přeskup text do odstavců po {loc} větách (poslední odstavec může mít méně vět); "
             f"věty v odstavci odděl mezerou, odstavce prázdným řádkem a znění vět neměň.",
             f"Uspořádej věty do odstavců tak, aby každý měl {acc} věty v původním pořadí (jen poslední "
             f"jich může mít méně); věty v odstavci odděl mezerou, odstavce prázdným řádkem."][v % 2]
    else:
        raise ValueError(f"unknown command {op!r}")
    if cmd.get("guard"):
        s += " " + GUARD[guard_unit(cmd)][v // 2 % 2]
    return s


def guard_unit(cmd: dict) -> str:
    return cmd["unit"] if "unit" in cmd else cmd["select"]["unit"]


def describe_plan(plan: dict) -> str:
    if plan["op"] != "compound":
        return describe(plan)
    parts = [describe(c) for c in plan["commands"]]
    v = plan.get("v", 0)
    if plan["sequencing"] == "independent":
        return " ".join(parts) + " " + INDEPENDENT[v % 2]
    steps = " ".join(f"{i + 1}. {p}" for i, p in enumerate(parts))
    return f"{steps} {SEQUENTIAL[v % 2]}"


def dumps(plan: dict) -> str:
    return json.dumps(plan, ensure_ascii=False, sort_keys=True)
