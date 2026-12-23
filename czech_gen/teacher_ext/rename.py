"""Renaming a person in natural text with a teacher (#58): rw.entity_replace, route teacher.

The sampler takes a clean general-corpus passage (news, web, periodicals) that names a person in
the nominative with a first name of the declension table of det/rename.py followed by a surname
("Petr Pavlíček", "Jana Horká"; a woman's surname ending in -á), and draws a new name of the same
gender from the table that does not occur in the passage. The person (as written) and the new
name are part of the instruction before any teacher call.

The teacher only locates the person's mentions: each one verbatim, its occurrence among equal
strings, its kind (full name or surname alone) and its grammatical case. The replacement is not
the teacher's: code inflects the new name from the explicit table in that case and applies the
edits, so the text outside the mentions is preserved exactly.

Checks (mechanical): every mention is found at its occurrence; a full mention is a form of the
person's first name that fits the given case (the table form, or -ovi in the dative and locative
of a man's name) followed by a word with the surname's stem; a surname mention is one word with
that stem; mentions do not overlap; every word of the passage starting with the surname's stem
is inside a mention (no missed mention, no possessive "Pavlíčkův" left behind); 1-6 mentions; a
vocalizable preposition before a mention (s/se, z/ze, k/ke, v/ve) needs the same form before
the new name. A mention of another kind (first name alone, initials, a nickname, a possessive)
cannot be renamed by this route: such passages give no record (Skip).

Limits: the case of a surname mention and the identity of the mentions are the teacher's
(silver); surname forms are only checked by their stem; the target's first name always comes
from the small table.
"""

from __future__ import annotations

import re

from ..answers import parse_json
from ..det.rename import CASES, FEMALE_FIRST, MALE_FIRST, firsts
from ..det.rename_ud import _names_in, new_form, prep_ok
from ..interfaces import GenericSampler, Reject, Skip, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from ..det.common import check_text_edit
from ..det.rename import SIMILAR_ONLY, draw_person, full

MAX_MENTIONS = 6
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ"
_WORD = rf"[{_UPPER}][a-záčďéěíňóřšťúůýž]{{2,}}"
_CAND = re.compile(rf"(?<![\w.])({'|'.join(sorted(set(MALE_FIRST) | set(FEMALE_FIRST), key=len, reverse=True))}) ({_WORD})(?![\w-])")

CASE_EN = {"nom": "nominative (1. pád)", "gen": "genitive (2. pád)", "dat": "dative (3. pád)",
           "acc": "accusative (4. pád)", "voc": "vocative (5. pád)", "loc": "locative (6. pád)",
           "ins": "instrumental (7. pád)"}

RENAME_PROMPT = """The Czech text below mentions the person "{old}". List every mention of THIS person
in the text (not of other people, not pronouns).

For each mention give:
- "text": the mention exactly as written in the text (copy it character by character),
- "occurrence": 1 if it is the first place in the text where exactly this string occurs, 2 for
  the second place, and so on (count every place where the string occurs, also those that are not
  mentions of the person),
- "kind": "full" (first name and surname, e.g. "Petrem Novákem"), "surname" (the surname alone,
  e.g. "Novákovi", also after a title such as "pan" or "ministr": list only the surname), or
  "other" (anything else: the first name alone, initials such as "P. Novák", a nickname, a
  possessive adjective such as "Novákův", the name inside a longer name),
- "case": the grammatical case of the mention in its sentence, one of nom, gen, dat, acc, voc,
  loc, ins.

Return {"mentions": [{"text": ..., "occurrence": ..., "kind": ..., "case": ...}, ...]} in text
order.

TEXT:
<<<
{text}
>>>"""


def _stem(sur: str) -> str:
    """The part every case form of the surname starts with: without a mobile e (Marek -> Mar,
    Pavlíček -> Pavlíč) or the final letter (Svoboda -> Svobod, Nováková -> Novákov), at
    least four letters (Novák -> Nová)."""
    if re.search(r"[^aeiouyáéěíóúůý]e[kcl]$", sur):
        return sur[:-2]
    return sur[:max(4, len(sur) - 1)]


def candidates(text: str) -> list[tuple[str, str, bool]]:
    """(first, surname, female) of nominative full names whose first name is in the table: a man's
    nominative first name, or a woman's with a surname ending in -á; neither word is part of a
    longer capitalized chain."""
    out = []
    for m in _CAND.finditer(text):
        first, sur = m.group(1), m.group(2)
        before = text[:m.start()].rstrip()
        prev = re.search(r"(\S+)\s*$", before)
        if prev and prev.group(1)[:1] in _UPPER and not re.search(r"(^|[.!?…:\n])\s*\S+$", before):
            continue                                    # after a capitalized word inside a sentence
        if re.match(rf" [{_UPPER}]", text[m.end():m.end() + 2]):
            continue                                    # before a capitalized word: a longer name
        female = first in FEMALE_FIRST and first not in MALE_FIRST
        if female and not sur.endswith("á"):
            continue                                    # "Petra Nováka" is a man in the genitive
        if not female and first not in MALE_FIRST:
            continue
        out.append((first, sur, female))
    return list(dict.fromkeys(out))


class PersonPassage(GenericSampler):
    """A clean passage naming a person of the table's first names (see the module docstring), the
    person as written (old) and a new name of the same gender (new, new_acc)."""
    name = "person_passage"
    version = "2"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        cands = candidates(text)
        if not cands:
            return None
        rng = ctx.rng(task["id"], "rename-teacher", doc["id"])
        first, sur, female = rng.choice(cands)
        stem = _stem(sur)
        if sum(1 for c in cands if _stem(c[1]) == stem) > 1:
            return None                                 # two people with one surname stem
        # most passages name a person once, in the nominative: prefer (spec min_stem_count,
        # default 2) passages where the surname's stem occurs again, i.e. inflected mentions
        if len(re.findall(r"(?<!\w)" + re.escape(stem), text)) < int(spec.get("min_stem_count", 2)):
            return None
        new = None
        for _ in range(8):
            c = draw_person(rng, female, set(SIMILAR_ONLY))
            if not _names_in(text, c) and not c["last"].startswith(stem) and c["first"] != first:
                new = c
                break
        if new is None:
            return None
        params = {**inst["parameters"], "gender": "female" if female else "male"}
        for k in ("n_mentions", "mention_style"):       # what the teacher finds; the text shows it
            params.pop(k, None)
        inp = {"text": text, "old": f"{first} {sur}", "new": full(new, "nom"), "new_acc": full(new, "acc")}
        derived = [{"field": "old", "kind": "given", "params": {"new": new, "first": first, "surname": sur},
                    "rule": "a nominative full name of the passage whose first name is in the name table"},
                   {"field": "new", "kind": "given", "rule": "the new name, nominative (explicit name table)"},
                   {"field": "new_acc", "kind": "given", "rule": "the new name, accusative (explicit name table)"}]
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


def _given(inst: dict) -> dict:
    d = next((d for d in inst.get("derived") or [] if d["field"] == "old"), None)
    g = (d or {}).get("params") or {}
    if not {"new", "first", "surname"} <= set(g):
        raise Reject("the instance has no recorded person and new name")
    return g


def _first_ok(form: str, first: str, female: bool, case: str) -> bool:
    table = firsts(female)[first]
    if form == table[case]:
        return True
    if not female and case in ("dat", "loc"):          # Janovi Novákovi, besides Janu Novákovi
        gen = table["gen"]
        return form == (gen[:-1] if gen.endswith(("a", "e")) else gen) + "ovi"
    return False


def locate(text: str, s: str, occurrence: int) -> int | None:
    k = -1
    for _ in range(occurrence):
        k = text.find(s, k + 1)
        if k < 0:
            return None
    return k


def check_mentions(text: str, g: dict, mentions: list[dict]) -> list[str]:
    """Problems of located mentions [{form, case, start, end}] (see the module docstring)."""
    first, sur, new = g["first"], g["surname"], g["new"]
    female, stem = new["female"], _stem(sur)
    p = []
    if not 1 <= len(mentions) <= MAX_MENTIONS:
        p.append(f"{len(mentions)} mentions (1-{MAX_MENTIONS} supported)")
    last_end = -1
    for m in sorted(mentions, key=lambda m: m["start"]):
        s, e, ws = m["start"], m["end"], text[m["start"]:m["end"]].split(" ")
        if s < last_end:
            p.append(f"overlapping mentions at {s}")
        last_end = e
        if m["case"] not in CASES:
            p.append(f"unknown case {m['case']!r}")
            continue
        if m["form"] == "full":
            if len(ws) != 2 or not _first_ok(ws[0], first, female, m["case"]) or not ws[1].startswith(stem):
                p.append(f"{text[s:e]!r} is not a {CASE_EN[m['case']]} full-name form of {first} {sur}")
        elif len(ws) != 1 or not ws[0].startswith(stem):
            p.append(f"{text[s:e]!r} is not a surname form of {sur}")
        if not prep_ok(text[:s], text[s:e], new_form(new, m["form"], m["case"])):
            p.append(f"the preposition before {text[s:e]!r} would change with the new name")
    for w in re.finditer(r"(?<!\w)" + re.escape(stem) + r"\w*", text):
        if not any(m["start"] <= w.start() and w.end() <= m["end"] for m in mentions):
            p.append(f"the word {w.group()!r} (at {w.start()}) has the surname's stem but is not a listed mention")
    if not any(m["form"] == "full" and m["case"] == "nom" and text[m["start"]:m["end"]] == f"{first} {sur}"
               for m in mentions):
        p.append(f"the nominative mention \"{first} {sur}\" is missing")
    return p


class RenameTeacher(TeacherGenerator):
    """The teacher locates the mentions and their cases; code inflects the new name from the table
    and applies the edits (silver)."""
    name = "rename_teacher"
    version = "1"
    prompt_version = "rename-1"
    route = "teacher"
    max_output_tokens = 500
    checks = ("every mention found verbatim at its occurrence, no overlaps",
              "a full mention: the first name's table form of the given case (or -ovi in the dative / "
              "locative of a man's name) and a word with the surname's stem; a surname mention: one word "
              "with that stem",
              "every word starting with the surname's stem is inside a mention; 1-6 mentions",
              "the nominative full name of the instruction is among the mentions",
              "a vocalizable preposition before a mention keeps its form with the new name",
              "the replacements are the table forms of the new name, applied by code")
    limitations = ("mention identity and the case of surname mentions are the teacher's (silver)",
                   "first-name-only mentions, initials, nicknames and possessives are not renamed: such "
                   "passages give no record",
                   "the person's first name is one of the table's 24 names")

    def prompt_template(self):
        return RENAME_PROMPT

    def request(self, inst):
        prompt = fill(RENAME_PROMPT, old=inst["input"]["old"], text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        rows = d.get("mentions")
        if not isinstance(rows, list):
            raise Reject('"mentions" must be a list')
        text, g = inst["input"]["text"], _given(inst)
        mentions = []
        for r in rows:
            if not isinstance(r, dict) or not isinstance(r.get("text"), str) or type(r.get("occurrence")) is not int:
                raise Reject(f"every mention needs a text string and an integer occurrence: {r!r}"[:300])
            kind = r.get("kind")
            if kind == "other":
                raise Skip(f"a mention of another kind ({r['text']!r}): not renamed by this route")
            if kind not in ("full", "surname"):
                raise Reject(f"kind must be full, surname or other, not {kind!r}")
            k = locate(text, r["text"], r["occurrence"]) if r["occurrence"] >= 1 else None
            if k is None:
                raise Reject(f"{r['text']!r} does not occur {r['occurrence']} times in the text")
            case = str(r.get("case", "")).lower()[:3]
            mentions.append({"form": kind, "case": case, "start": k, "end": k + len(r["text"])})
        problems = check_mentions(text, g, mentions)
        if problems:
            raise Reject("; ".join(problems[:8]))
        mentions.sort(key=lambda m: m["start"])
        edits = [{"start": m["start"], "end": m["end"], "original": text[m["start"]:m["end"]],
                  "replacement": new_form(g["new"], m["form"], m["case"]), "type": "entity_replace",
                  "case": m["case"], "form": m["form"]} for m in mentions]
        out, cur = [], 0
        for e in edits:
            out.append(text[cur:e["start"]] + e["replacement"])
            cur = e["end"]
        out.append(text[cur:])
        return {"text": "".join(out), "edits": edits}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        try:
            g = _given(rec)
        except Reject as e:
            return [str(e)]
        edits = target.get("edits") or []
        mentions = [{"form": e.get("form"), "case": e.get("case"), "start": e.get("start"), "end": e.get("end")}
                    for e in edits]
        p = check_text_edit(text, target, {"entity_replace"}) + check_mentions(text, g, mentions)
        for e in edits:
            if e.get("replacement") != new_form(g["new"], e.get("form"), e.get("case")):
                p.append(f"the replacement of {e.get('original')!r} is not the table form")
        if rec["input"].get("new") != full(g["new"], "nom"):
            p.append("the new name does not match the recipe")
        return p

    def generation(self):
        return {**super().generation(), "label_quality": "silver"}


SAMPLERS = [PersonPassage()]
GENERATORS = [RenameTeacher]
