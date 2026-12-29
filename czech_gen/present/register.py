"""Czech form of address in composed instructions (#65): formal (vykání: „Opravte“), informal
(tykání: „Oprav“) or neutral (no second person: „Výstupem je celý text.“, infinitives,
first-person requests).

An instruction is a core (generated pool text, any register) followed by stated, format and
empty-answer clauses (tasks/presentation, written informally). A formal core with an informal
clause mixes registers. The presenter therefore converts the clauses to the register of the
instruction (`match`): the clauses are our own fixed templates, so the conversion is a closed
table of their second-person verbs (CLAUSE_VERBS), and tests check that every clause converts
completely. Arbitrary text (cores, inputs) is only classified, never rewritten.

Quoted literals („BEZ ZMĚN“, "…"), {placeholders}, <tags>, [markers] and upper-case words are neither classified nor converted:
they are answer strings, not address.
"""

from __future__ import annotations

import re

# second-person singular words of the clause templates and their formal forms
CLAUSE_VERBS = {
    # imperatives
    "dej": "dejte", "doplň": "doplňte", "drž": "držte", "formuluj": "formulujte", "hledej": "hledejte",
    "kombinuj": "kombinujte", "modernizuj": "modernizujte", "měň": "měňte", "nahraď": "nahraďte",
    "napiš": "napište", "nedomýšlej": "nedomýšlejte", "nehledej": "nehledejte", "nemodernizuj": "nemodernizujte",
    "neměň": "neměňte", "neopisuj": "neopisujte", "neopravuj": "neopravujte", "nepiš": "nepište",
    "nepoužívej": "nepoužívejte", "neprováděj": "neprovádějte", "nepřebírej": "nepřebírejte",
    "nepřehazuj": "nepřehazujte", "nepřekládej": "nepřekládejte", "nepřekroč": "nepřekročte",
    "nepřeřazuj": "nepřeřazujte", "nepřidej": "nepřidejte", "nepřidávej": "nepřidávejte",
    "nerozděluj": "nerozdělujte", "nespojuj": "nespojujte", "neuváděj": "neuvádějte", "nevkládej": "nevkládejte",
    "nevymýšlej": "nevymýšlejte", "nevynechávej": "nevynechávejte", "nevypisuj": "nevypisujte",
    "nevysvětluj": "nevysvětlujte", "nezmiňuj": "nezmiňujte", "neřaď": "neřaďte", "neřeš": "neřešte",
    "obal": "obalte", "odděl": "oddělte", "odpověz": "odpovězte", "odstraň": "odstraňte", "opisuj": "opisujte",
    "opiš": "opište", "oprav": "opravte", "opravuj": "opravujte", "označ": "označte", "očísluj": "očíslujte",
    "piš": "pište", "pojmenuj": "pojmenujte", "popiš": "popište", "posuzuj": "posuzujte", "použij": "použijte",
    "používej": "používejte", "počítej": "počítejte", "předěl": "předělte", "překládej": "překládejte",
    "přelož": "přeložte", "přepiš": "přepište", "převeď": "převeďte", "převyprávěj": "převyprávějte",
    "převáděj": "převádějte", "přidej": "přidejte", "přiděl": "přidělte", "připoj": "připojte",
    "přiřaď": "přiřaďte", "rozepiš": "rozepište", "rozlišuj": "rozlišujte", "seřaď": "seřaďte", "shrň": "shrňte",
    "smaž": "smažte", "spoj": "spojte", "tykej": "tykejte", "uprav": "upravte", "urči": "určete",
    "uspořádej": "uspořádejte", "uveď": "uveďte", "uváděj": "uvádějte", "uzavři": "uzavřete", "vejdi": "vejděte",
    "vlož": "vložte", "vrať": "vraťte", "vybírej": "vybírejte", "vykej": "vykejte", "vypisuj": "vypisujte",
    "vypiš": "vypište", "vyplň": "vyplňte", "vyskloňuj": "vyskloňujte", "vyznač": "vyznačte",
    "vztahuj": "vztahujte", "zabal": "zabalte", "zachovej": "zachovejte", "zahrň": "zahrňte",
    "zamaskuj": "zamaskujte", "zapiš": "zapište", "začni": "začněte", "zařaď": "zařaďte", "zeptej": "zeptejte",
    "zkopíruj": "zkopírujte", "změň": "změňte", "zopakuj": "zopakujte", "zvol": "zvolte", "čísluj": "číslujte",
    "řaď": "řaďte", "řiď": "řiďte", "ponech": "ponechte", "nech": "nechte", "vyber": "vyberte",
    "převezmi": "převezměte", "seskup": "seskupte", "vysvětli": "vysvětlete", "vynech": "vynechte",
    "nevynech": "nevynechte", "zkrať": "zkraťte", "udělej": "udělejte", "zestručni": "zestručněte",
    # present tense and pronouns
    "máš": "máte", "můžeš": "můžete", "nahradíš": "nahradíte", "nemusíš": "nemusíte", "nenajdeš": "nenajdete",
    "označíš": "označíte", "použiješ": "použijete", "rozlišuješ": "rozlišujete", "najdeš": "najdete",
    "musíš": "musíte", "nesmíš": "nesmíte", "bys": "byste", "jsi": "jste", "tvůj": "váš", "tvoje": "vaše",
    "tvé": "vaše", "tvého": "vašeho", "tvým": "vaším", "tobě": "vám", "tebe": "vás",
}
FORMAL_TO_INFORMAL = {v: k for k, v in CLAUSE_VERBS.items() if v not in ("vaše",)}
FORMAL_TO_INFORMAL["vaše"] = "tvoje"

# formal address beyond -te verbs; words ending in -te that are not second person plural
FORMAL_WORDS = {"vám", "vás", "váš", "vaše", "vašeho", "vašemu", "vaším", "vaši", "vašich", "vašim", "vašimi"}
NOT_FORMAL = {"affectionate", "moderate", "private", "remote", "delete", "kvartete", "sonáte", "te"}
# singular imperatives of the generated cores (their plural forms occur in the pools as well), for
# classification only
CORE_IMPERATIVES = {
    "abys", "aktualizuj", "analyzuj", "ber", "cituj", "detekuj", "extrahuj", "identifikuj", "kategorizuj", "najdi",
    "navrhni", "nech", "nepřepisuj", "neupravuj", "nezasahuj", "nezměň", "obnov", "odhadni", "ohodnoť", "orientuj",
    "podívej", "pomoz", "ponech", "porovnej", "posuď", "prohledej", "projdi", "prostuduj", "proveď", "prováděj",
    "prověř", "připrav", "rozděl", "rozhodni", "sestav", "sleduj", "srovnej", "stanov", "udělej", "ukaž", "určuj",
    "vyber", "vycházej", "vyhledej", "vyhledávej", "vyjmenuj", "vymysli", "vypracuj", "vytvoř", "vytáhni",
    "využívej", "vyvaruj", "vyčisti", "zamysli", "zaměř", "zanalyzuj", "zhodnoť", "zjisti", "zkontroluj",
    "zkoumej", "zkus", "zlokalizuj", "zohledni", "zpracuj", "zruš", "zvaž", "řekni", "urč", "vezmi", "lematizuj",
    "znač", "vyčleň", "vygeneruj", "postarej", "přizpůsob", "vyjmi", "uvažuj", "vymyšli", "rekonstruuj",
    "poskládej", "všímej", "rozlož", "sjednoť", "slep", "ujisti", "rozhoduj", "hodnoť", "transformuj", "koukni",
    "opravuj", "doplňuj", "vypisuj", "zachovávej", "dbej", "soustřeď", "pracuj", "piš", "vrať",
}
INFORMAL_WORDS = set(CLAUSE_VERBS) | CORE_IMPERATIVES | {"tvá", "tvou", "tvých", "tvojí", "sis", "ses", "dokážeš", "zvládneš",
                                     "pomůžeš", "vezmeš", "poznáš", "přeložíš", "potřebuješ", "chceš", "víš",
                                     "uděláš", "napíšeš", "vrátíš", "najdeš", "zkusíš", "budeš"}

_LITERAL = re.compile(r"„[^“]*“|\"[^\"]*\"|\{\w+\}|<[^>]*>|`[^`]*`|\[[^\]]*\]|\b[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]{2,}\b")
_WORD = re.compile(r"[^\W\d_]+")


def markers(text: str) -> tuple[list[str], list[str]]:
    """(formal, informal) second-person words of a text, outside quoted literals."""
    formal, informal = [], []
    prev = ""
    for w in _WORD.findall(_LITERAL.sub(" ", text)):
        lw, after_prep, prev = w.lower(), prev in _PREPOSITIONS, w.lower()
        if after_prep:
            continue
        if lw in INFORMAL_WORDS or lw.endswith(("eš", "íš", "áš", "ěš")) and lw not in _NOT_2SG:
            informal.append(w)
        elif lw in FORMAL_WORDS or (lw.endswith("te") and len(lw) > 3 and lw not in NOT_FORMAL):
            formal.append(w)
    return formal, informal


# words ending like a second person singular verb that are not one
_NOT_2SG = {"též", "příliš", "spíš", "líš", "kdož", "mezitíš", "aniž", "ještě", "leš", "veš", "peš", "náš",
            "váš", "spíše", "tíš", "skrýš", "kaš", "plíš", "plášť", "guláš", "koláš", "baráš", "máš-li"}


def register(text: str) -> str:
    """formal | informal | neutral | mixed."""
    f, i = markers(text)
    if f and i:
        return "mixed"
    return "formal" if f else "informal" if i else "neutral"


# after a preposition a word is a noun form, not a verb („bez oprav“: no corrections)
_PREPOSITIONS = {"bez", "beze", "z", "ze", "do", "od", "ode", "u", "pro", "k", "ke", "na", "po", "při", "o", "s", "se",
                 "v", "ve", "za", "před", "mezi", "nad", "pod"}


def _convert(text: str, table: dict[str, str]) -> str:
    def word(m: re.Match) -> str:
        w = m.group(0)
        new = table.get(w.lower())
        before = re.findall(r"[^\W\d_]+", m.string[:m.start()])
        if new is None or (before and before[-1].lower() in _PREPOSITIONS):
            return w
        return new[0].upper() + new[1:] if w[0].isupper() else new

    out, last = [], 0
    for lit in _LITERAL.finditer(text):           # literals stay as they are
        out.append(_WORD.sub(word, text[last:lit.start()]))
        out.append(lit.group(0))
        last = lit.end()
    out.append(_WORD.sub(word, text[last:]))
    return "".join(out)


def match(clause: str, target: str) -> str:
    """The clause in the instruction's register: formal or informal (neutral: unchanged)."""
    if target == "formal":
        return _convert(clause, CLAUSE_VERBS)
    if target == "informal":
        return _convert(clause, FORMAL_TO_INFORMAL)
    return clause
