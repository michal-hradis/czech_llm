"""corr.abbreviation_expand by reverse construction (#34): full forms of a clean contemporary
passage are abbreviated by an explicit table, and the original passage is the target.

The catalogue's reverse route ("contemporary text can be produced in reverse: abbreviate full
forms deterministically"). The expansion the student must write is the original word in the form
its sentence needs (r. -> roku / roce, tzv. -> takzvaný / takzvané / ...), so `inflect` is true.
Each edit is exactly one abbreviation span; the target is the original text.

A rule applies only where the abbreviation is a common, unambiguous way to write the words in
contemporary Czech: an expression on its own (například -> např., a tak dále -> atd.) or a word
before a number or a name (roku 1920 -> r. 1920, číslo 5 -> č. 5, svatého Václava -> sv. Václava),
or a unit or amount word after a number (15 minut -> 15 min., 300 korun -> 300 Kč; korun only where
it is today's Czech crown: not before a foreign or historical crown adjective, and not in a
passage with a year before 1993 or another crown). A passage that
already contains an abbreviation of the table, or a lower-case word with a period followed by a
lower-case word (some other abbreviation), is not used: the target must expand every
abbreviation of the input. A passage gets at most `max_abbreviations` of them, at most two of one
abbreviation. A share has no abbreviation at all (the catalogue's edge case: the text is returned
unchanged): `unchanged_keep` of the passages without any full form are kept.

Titles are abbreviated only as prof. ("dr." before a name is conventionally kept abbreviated in
modern style, the catalogue's limitation). Not covered: historical abbreviations (sl. sněm), the
`selected` scope (the instruction would have to list the abbreviations), and expansions to a base
form (inflect false).
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean

from ..interfaces import LocalGenerator
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, check_text_edit, clean_kind, main_text, seed_of
from .correction import _passage

_W = r"(?<![\w-])"
_E = r"(?![\w-])"
NUM = r"(?=\s+\d)"
NAME = r"(?=\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ])"
AFTER_NUM = r"(?<=\d\s)"
# (pattern, abbreviation): the pattern matches the full form (case-sensitive unless (?i))
RULES = [
    (r"například", "např."), (r"Například", "Např."),
    (r"a tak dále", "atd."), (r"a podobně", "apod."), (r"to jest", "tj."), (r"to znamená", "tzn."),
    (r"mimo jiné", "mj."), (r"takzvan(?:ý|á|é|ého|ému|ém|ým|ou|í|ých|ými)", "tzv."),
    (r"(?:roku|roce)" + NUM, "r."), (r"(?:století)", "stol."),
    (r"(?:číslo|čísla|čísle|číslem)" + NUM, "č."), (r"(?:strana|straně|stranu|stranou|stran)" + NUM, "s."),
    (r"(?:ulice|ulici|ulicí)" + NAME, "ul."), (r"(?:náměstí)" + NAME, "nám."),
    (r"(?:svatý|svatého|svatému|svatém|svatým|svatá|svaté|svatou)" + NAME, "sv."),
    (r"(?:profesor|profesora|profesorovi|profesorem)" + NAME, "prof."),
    (AFTER_NUM + r"(?:minut|minuty|minutu)", "min."), (AFTER_NUM + r"(?:hodin|hodiny|hodinu)", "hod."),
    (AFTER_NUM + r"(?:korun|koruny|korunu)", "Kč"), (AFTER_NUM + r"(?:kilometrů|kilometry|kilometr)", "km"),
    (AFTER_NUM + r"(?:tisíc|tisíce)", "tis."), (AFTER_NUM + r"(?:milionů|miliony|milion|milionu)", "mil."),
    (AFTER_NUM + r"(?:miliard|miliardy|miliardu)", "mld."), (AFTER_NUM + r"(?:procent|procenta)", "%"),
]
COMPILED = [(re.compile(_W + p + _E), a) for p, a in RULES]
ABBREVS = sorted({a for _, a in RULES}, key=len, reverse=True)
_HAS_ABBR = re.compile(_W + "(?:" + "|".join(re.escape(a) for a in ABBREVS if a.endswith(".")) + ")" +
                       r"|\b(?:Kč|km)\b|%")
MAX_SAME = 2             # at most two edits of one abbreviation (r. for roku / roce dominates otherwise)
_OTHER_ABBR = re.compile(r"(?<![\w.])[a-zá-ž]{1,5}\.\s+[a-zá-ž]")


# "korun" is Kč only for the Czech crown of today: not before a foreign or historical crown
# (švédských korun is not matched anyway, the number must precede; 300 korun švédských is) and not
# in a passage that names a year before 1993 or another crown (Kčs, Slovak, Austrian, ...).
_OTHER_CROWN = re.compile(r"\s+(?:švédsk|norsk|dánsk|islandsk|slovensk|rakousk|uhersk|česko|československ|"
                          r"estonsk|zlat|stříbrn)", re.I)
_NOT_TODAY = re.compile(r"Kčs|Sk\b|(?<!\d)(?:1[0-8]\d\d|19[0-8]\d|199[0-2])(?!\d)|"
                        r"(?i:švédsk\w* kor|norsk\w* kor|dánsk\w* kor|slovensk\w* kor|rakousk\w* kor|"
                        r"československ\w* kor|Rakousko-Uhersk|protektorát)")


def _koruna_is_czech(text: str, end: int) -> bool:
    """Whether a "korun" ending at `end` is safely today's Czech crown (Kč)."""
    return not _OTHER_CROWN.match(text, end) and not _NOT_TODAY.search(text)


def abbreviation_edits(text: str) -> list[list]:
    """[start, end, abbreviation, "abbreviation"] for every full form a rule applies to, in
    text order, without overlaps."""
    out = []
    for rx, abbr in COMPILED:
        for m in rx.finditer(text):
            end = m.end()
            if abbr.endswith(".") and text[end:end + 1] == ".":
                end += 1                        # "a tak dále." -> "atd.", not "atd.."
            out.append([m.start(), end, abbr, "abbreviation"])
    out = [e for e in out if e[2] != "Kč" or _koruna_is_czech(text, e[1])]
    out.sort()
    keep = []
    for e in out:
        if not keep or e[0] >= keep[-1][1]:
            keep.append(e)
    return keep


def has_abbreviations(text: str) -> bool:
    return bool(_HAS_ABBR.search(text) or _OTHER_ABBR.search(text))


class AbbreviateFullForms(DetSampler):
    """A clean contemporary passage with 1-6 full forms abbreviated (seeded, up to
    max_abbreviations), or a passage without any (unchanged_keep)."""
    name = "abbreviate_full_forms"
    version = "1"
    SUPPORTED = {"scope": ("all",), "inflect": (True,)}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) != "contemporary":
            return None
        span = _passage(doc, ctx.u(task["id"], "pos", doc["id"]), spec)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or has_abbreviations(raw):
            return None
        params = self.params(ctx, task, spec, doc)
        params.update(scope="all", inflect=True)
        rng = ctx.rng(task["id"], "abbr", doc["id"])
        edits = abbreviation_edits(raw)
        src = source_ref(doc, span, "main", "text")
        if not edits:
            # passages without full forms are about twice as common as passages with them: keeping
            # 4 % of them gives about 8 % unchanged records (the catalogue's edge-case share)
            if rng.random() < float(spec.get("unchanged_keep", 0.04)):
                return make_instance(task_id=task["id"], parameters=params, input={"text": raw}, sources=[src],
                                     sampler=self.info(), seed=ctx.seed, strata=stratum)
            return None
        rng.shuffle(edits)
        per: dict = {}
        edits = [e for e in edits if per.setdefault(e[2], []).append(e) or len(per[e[2]]) <= MAX_SAME]
        edits = sorted(edits[:int(spec.get("max_abbreviations", 6))])
        tp = {"edits": edits, "recipe": {"rule": f"{self.name}-{self.version}",
                                         "seed": seed_of(ctx, task["id"], "abbr", doc["id"])}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": apply_transform("replace_spans", raw, tp)}, sources=[src],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp}])


class ExpandAbbreviations(LocalGenerator):
    """The original passage; one edit per abbreviation (its span in the input -> the full form)."""
    name = "expand_abbreviations"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        original = main_text(self.pool, instance)
        d = next((d for d in instance.get("derived") or [] if d["field"] == "text"), None)
        edits, shift = [], 0
        for s, e, new, typ in (d["params"]["edits"] if d else []):
            a = s + shift
            edits.append({"original": new, "replacement": original[s:e], "start": a, "end": a + len(new),
                          "type": typ})
            shift += len(new) - (e - s)
        return {"text": original, "edits": edits}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, {"abbreviation"})
        p += [f"edit {e['original']!r} is not an abbreviation of the table" for e in target["edits"]
              if e["original"] not in ABBREVS]
        return p


SAMPLERS = [AbbreviateFullForms()]
GENERATORS = [ExpandAbbreviations]
TASKS = {"corr.abbreviation_expand": ("abbreviate_full_forms", "expand_abbreviations")}
