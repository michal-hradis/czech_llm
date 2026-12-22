"""rw.shorten with a teacher (#34): a shorter version within a hard word limit, keeping the requested
kinds of information and adding none.

The sampler draws the limit `max_words` from the catalogue values between 20 % and 60 % of the
passage length, so the shortening is real, and a small share (`within_limit_share`, default 0.05)
of passages already within a limit: their target is the passage itself (the instruction says
"at most"), made directly without a teacher request. `keep` always contains main_message and up to
two kinds of items the passage has (dates, numbers, persons, places); an item kind is requested
only when keeping all its items is feasible within the limit (about 3 words a date, 2 a number or
a name, together at most 70 % of the limit: the catalogue's excluded combinations).

Gates (mechanical, the explicit constraints): the word limit (whitespace tokens) and at least half
of it unless the passage is shorter; keep=numbers or dates: their digit groups in the output; no
digit group that is not in the passage (no new information). The digit checks are lightweight
proxies (a year may be a non-date; a kept digit group does not prove the date is kept). Persons
and places are not checked (no NER here): a diagnostic note lists capitalized words of the
passage whose stem the output lacks.
"""

from __future__ import annotations

import re


from ..answers import plain_text
from ..interfaces import GenericSampler, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import SYSTEM, _missing_numbers, _numbers, fill
from .common import foreign_letters

LIMITS = (30, 50, 80, 100, 150, 200)
KEEP_EN = {"dates": "all dates (days, months, years)", "numbers": "all numbers and amounts",
           "persons": "the names of all persons", "places": "the names of all places",
           "main_message": "the main message"}
_MONTHS = ("ledna|února|března|dubna|května|června|července|srpna|září|října|listopadu|prosince|"
           "leden|únor|březen|duben|květen|červen|červenec|srpen|říjen|listopad|prosinec")
DATE_RE = re.compile(rf"\b\d{{1,2}}\.\s*(?:\d{{1,2}}\.|{_MONTHS})(?:\s*\d{{4}})?|\b1[0-9]{{3}}\b|\b20[0-9]{{2}}\b",
                     re.I)

SHORTEN_PROMPT = """Shorten the Czech text below to at most {max_words} words.

Requirements:
- At most {max_words} words (every space-separated token counts, numbers too), and at least
  {min_words} words. Aim for about {aim} words and count them before you answer.
- Keep {keep}.
- Add no new information: no facts, names, numbers or evaluations that are not in the text. Do not
  write numbers that the text writes in words as digits.
- Write natural, fluent Czech in the language of the text (a historical text may keep its
  spelling); leave out the less important details.
- If the text already has at most {max_words} words, return it unchanged.
- Answer with the shortened text only: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


def date_groups(text: str) -> list[str]:
    return list(dict.fromkeys(g for m in DATE_RE.finditer(text) for g in _numbers(m.group())))


def _caps(text: str) -> list[str]:
    """Capitalized words that do not start a sentence (rough names; for a diagnostic only)."""
    out = []
    for m in re.finditer(r"\w+", text):
        w = m.group()
        before = text[:m.start()].rstrip(" \t\"„“(«»")
        if w[:1].isupper() and before and before[-1] not in ".!?…\n:" and len(w) > 2:
            out.append(w)
    return list(dict.fromkeys(out))


class ShortenPassage(GenericSampler):
    """generic_text with max_words and keep drawn from the passage (see the module docstring). A
    configured max_words or keep is honoured as far as the passage allows (else no instance).
    Passages of mostly short lines (lists, references, category lines) are not used."""
    name = "shorten_passage"
    version = "4"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        lines = [x for x in text.split("\n") if x.strip()]
        if sum(len(x.split()) < 5 for x in lines) > 0.3 * len(lines):
            return None                       # mostly short lines: a list, references, categories
        n = len(text.split())
        conf = spec.get("parameters") or {}
        limits = [v for v in LIMITS]
        if "max_words" in conf:
            v = conf["max_words"]
            limits = [int(x) for x in (v["choice"] if isinstance(v, dict) and "choice" in v else [v])]
        rng = ctx.rng(task["id"], "shorten", doc["id"])
        if rng.random() < spec.get("within_limit_share", 0.05):
            fits = [x for x in limits if x >= n]
            if not fits:
                return None
            max_words = min(fits)
        else:
            fits = [x for x in limits if 0.2 * n <= x <= 0.6 * n]
            if not fits:
                return None
            max_words = rng.choice(fits)
        avail = []
        if date_groups(text) and len(date_groups(text)) * 3 <= 0.7 * max_words:
            avail.append("dates")
        if _numbers(text) and len(set(_numbers(text))) * 2 <= 0.7 * max_words:
            avail.append("numbers")
        caps = _caps(text)
        if caps and len(caps) * 2 <= 0.7 * max_words:          # keeping all the names fits the limit
            avail += ["persons", "places"]
        if "keep" in conf:
            keep = conf["keep"]
            keep = list(keep) if isinstance(keep, list) else [keep]
            if any(k not in avail + ["main_message"] for k in keep):
                return None
        else:
            extra = rng.sample(avail, min(len(avail), rng.randint(0, 2)))
            keep = ["main_message"] + sorted(extra, key=list(KEEP_EN).index)
        params = {**inst["parameters"], "max_words": max_words, "keep": keep, "no_new_information": True}
        params.pop("incompatible", None)
        return make_instance(task_id=task["id"], parameters=params, input=inst["input"], sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum)


class ShortenTeacher(TeacherGenerator):
    name = "shorten_teacher"
    version = "2"
    prompt_version = "shorten-2"
    max_output_tokens = 700
    SUPPORTED = {"no_new_information": (True,)}
    REQUIRED_PARAMS = ()
    checks = ("non-empty text, kept as the teacher gave it (only reasoning and a code fence removed)",
              "word count <= max_words, and >= half of it unless the passage is shorter",
              "keep=dates / numbers: their digit groups occur in the output",
              "no digit group that is not in the passage (no new information)",
              "no letters of another script than the passage's (Cyrillic glitches)",
              "a passage already within the limit: the target is the passage itself, without a teacher request")
    diagnostics = ("capitalized words (names) of the passage missing from the output; language id (notes)",)
    limitations = ("main message, persons and places are the teacher's (no NER or judge here)",
                   "numbers written as words are not checked")

    def prompt_template(self):
        return SHORTEN_PROMPT + repr(KEEP_EN)

    def request(self, inst):
        p = inst["parameters"]
        text = inst["input"]["text"]
        n = len(text.split())
        keep = [KEEP_EN[k] for k in p.get("keep") or ["main_message"]]
        prompt = fill(SHORTEN_PROMPT, max_words=p["max_words"], min_words=min(n, (p["max_words"] + 1) // 2),
                      aim=max((p["max_words"] + 1) // 2, round(0.8 * p["max_words"])),
                      keep=", ".join(keep[:-1]) + (" and " if len(keep) > 1 else "") + keep[-1], text=text)
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": max(self.max_output_tokens, int(p["max_words"] * 4)),
                "temperature": self.temperature}

    def requests(self, inst):
        if len(inst["input"]["text"].split()) <= int(inst["parameters"]["max_words"]):
            return {}                         # already within the limit: no teacher request (combine)
        return {"main": self.request(inst)}

    def combine(self, inst, values):
        if not values:
            self.note("no teacher request: the passage is already within the limit, the target is the passage")
            return {"text": inst["input"]["text"]}
        return values["main"]

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        return {"text": " ".join(text.split()) if "\n\n" not in text else text.strip()}

    def validate(self, rec, target):
        p = rec["parameters"]
        src, text = rec["input"]["text"], target["text"]
        n_src, n = len(src.split()), len(text.split())
        mx = int(p["max_words"])
        problems = []
        if n_src <= mx:
            if " ".join(text.split()) != " ".join(src.split()):
                problems.append(f"the text has {n_src} words, already within the limit of {mx}: return it unchanged")
            return problems
        if n > mx:
            problems.append(f"the shortened text has {n} words; at most {mx} are allowed")
        if n < (mx + 1) // 2:
            problems.append(f"the shortened text has {n} words; at least {(mx + 1) // 2} are required")
        keep = p.get("keep") or []
        have = set(_numbers(text))
        if "numbers" in keep:
            miss = [g for g in dict.fromkeys(_numbers(src)) if g not in have]
            if miss:
                problems.append(f"numbers of the text missing: {', '.join(miss[:8])}")
        if "dates" in keep:
            miss = [g for g in date_groups(src) if g not in have]
            if miss:
                problems.append(f"dates of the text missing (digits {', '.join(miss[:8])})")
        alien = foreign_letters(text, src)
        if alien:
            problems.append(f"letters of another script: {''.join(alien[:10])} (write in Czech with Latin letters)")
        new = _missing_numbers(text, src)
        if new:
            problems.append(f"numbers not in the text: {', '.join(new[:8])} (add no new information)")
        lost = [w for w in _caps(src) if w[:4].lower() not in text.lower()]
        if lost and ({"persons", "places"} & set(keep)):
            self.note(f"diagnostic: capitalized words of the text not in the output: {', '.join(lost[:8])}")
        return problems


SAMPLERS = [ShortenPassage()]
GENERATORS = [ShortenTeacher]
