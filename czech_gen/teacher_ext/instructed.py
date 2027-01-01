"""Real texts written from detailed instructions (#185): gen.instruction_for_text -> gen.text_from_instruction.

A teacher reads a real human text and writes the instruction it could have been written from; **the
target is the human text, verbatim**. The general successor of the briefs of #141 (briefs.py):

* the instruction specifies a varying selection of aspects: always the ideas and facts, and any of
  extent, tone, language (modern, period, colloquial, specialist Czech), reader, purpose, structure
  and perspective, at three levels of detail, in several voices, as a paragraph or with a list of
  requirements; a small share is in English and asks for a Czech text;
* the texts are news, web pages, fiction, essays and other non-fiction, parliamentary speeches (one
  speaker's turn) and a minority of Wikipedia.

Two stages, as briefs.py: gen.instruction_for_text (`instruction_source` -> `instruction_teacher`) is
an intermediate annotation, never presented; gen.text_from_instruction (`instruction_from_record` ->
`instruction_original`) has the instruction as its input and needs no further teacher call.

Gates in code (a rejected answer is retried with the problems as feedback):
* the stated extent (words, sentences, paragraphs) agrees with the text; without the aspect `extent`
  no length is stated;
* names and numbers of the instruction are in the text; a factual text has enough of its facts named;
* claims about form (direct speech, quotations, first person, addressing the reader, questions,
  numbers) hold for the text (briefs.FORM_CLAIMS; Czech instructions only);
* no word 8-gram of the text, few shared content-word 4-grams, clearly shorter than the text;
* no reference to an existing text or source; it is a request; the right language.

Not checked in code: tone, language variety, reader, purpose and structure are the teacher's claims, and
so is the Czech of the instruction (a judge checks both after generation).
"""

from __future__ import annotations

import re

from czech_bench.text import words

from .. import units
from ..answers import parse_json
from ..det.writing import BriefFromDocument, balanced, is_prose, lines, prose_runs, quality_ok
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..present.register import register
from ..rag.common import FromRecord
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..target_spans import avoided
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .briefs import (META, SPECIFICS, _stem_match, content4_share, english_words, fact_coverage, form_mismatches,
                     name_match, shared_ngram, text_facts, work_title)
from .common import foreign_letters
from .generate import non_czech_letters

TEXT_TYPES = ("news", "web", "fiction", "nonfiction", "speech", "encyclopedia")
OPTIONAL_ASPECTS = ("extent", "tone", "language", "reader", "purpose", "structure", "perspective")
ASPECT_WEIGHT = {"extent": 5, "tone": 4, "language": 3, "reader": 3, "purpose": 2, "structure": 3, "perspective": 2}
DETAILS = ("brief", "normal", "detailed")
N_ASPECTS = {"brief": (1, 2), "normal": (2, 4), "detailed": (3, 6)}       # optional aspects per detail
WORDS = {"brief": (8, 40), "normal": (22, 90), "detailed": (50, 190)}     # words of the instruction
RATIO = {"brief": 0.4, "normal": 0.5, "detailed": 0.65}                   # instruction words / text words
MIN_TEXT = {"brief": 40, "normal": 60, "detailed": 120}                   # text words a detail needs
FACT_COVER = {"normal": 0.3, "detailed": 0.5}                             # share of a factual text's facts named
FREE_FACTS = 4                                                            # facts that may stay open regardless
VOICES = ("ty", "vy", "need", "question", "impersonal", "context")
LAYOUTS = ("paragraph", "list")
LANGUAGES = ("cs", "en")
N_WORDS = (40, 700)
MAX_C4 = 0.2
MODERN = ("1990-2009", "2010+")

SPEAKER = re.compile(r"^[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][^:!?]{0,160}?[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][\w-]+ [A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][\w-]+(?:\s*\([^)]*\))?:(?:\s+|$)")
UNWANTED = re.compile(r"\b(?:erotick|sexshop|bdsm|porn|eskort|casin|kasin|sázkov|hazardní h|automaty zdarma)\w*", re.I)      # adverts
ATTACK = re.compile(r"\b(?:uráž|uraz(?:it|te|liv)|lží\b|lživ|pomluv|zesměšn|vulgár|nenávist)\w*|\b(?:insult|slander|mock|hateful|vulgar)\w*", re.I)
ENGLISH = re.compile(r"\b(?:the|and|with|about|person|third|first|second|words?|paragraphs?|sentences?|style|tone|reader|mutual|mutually|"
                     r"[a-z]{3,}(?:ally|ously|ively|tion|ing))\b")
ORDINARY = re.compile(r"\b(?:modern\w+|současn\w+|dnešn\w+)(?:,? (?:a )?(?:spisovn|srozumiteln|standardn|knižn)\w+)?,? (?:češtin|jazy[kc]|spisovn)\w*|"
                      r"\bspisovn\w+ (?:češtin|jazy[kc])\w*|\b(?:modern|contemporary|standard)(?: standard)? Czech\b", re.I)
REQUEST_CS = re.compile(r"\b(?:napiš|sepiš|vytvoř|připrav|zpracuj|popiš|vylič|vypravuj|převyprávěj|sestav|slož|navrhni|zformuluj|"
                        r"vymysli|zachyť)(?:te)?\b|\b(?:napište|navrhněte|napsat|sepsat|napsal[a]?|napíšeš|napíšete|sepsal[a]?|"
                        r"vytvořit|připravit|zpracovat|popsat|potřebuj\w+|chci|chceme|chtěl\w*|hledám|prosím|úkol\w*|zadání|"
                        r"sepsání|napsání|vytvoření)\b", re.I)
REQUEST_EN = re.compile(r"\b(?:write|draft|compose|prepare|create|need|want|would like|could you|can you|please)\b", re.I)

NUM = {"jedn": 1, "one": 1, "a single": 1, "dv": 2, "two": 2, "tř": 3, "tři": 3, "three": 3, "čtyř": 4, "four": 4, "pět": 5, "pěti": 5,
       "five": 5, "šest": 6, "six": 6, "sedm": 7, "seven": 7, "osm": 8, "eight": 8, "devět": 9, "devíti": 9, "nine": 9,
       "deset": 10, "deseti": 10, "ten": 10}
LOANS = {"marketing", "leasing", "trénink", "training", "briefing", "kemping", "camping", "tuning", "jogging", "rafting", "meeting", "sing",
         "stand", "screening", "casting", "branding", "coaching", "parking", "shopping", "karting", "bowling", "outsourcing", "monitoring", "holding"}
_NUM = (r"(\d+|jedn(?:a|u|é|ou|om|oho|ím|omu|ě)|jeden|dv(?:a|ě|ou|ěma)|tř(?:i|í|em|emi|ech)|čtyř(?:i|ech|em|mi)?|pěti?|šesti?|"
        r"sedmi?|osmi?|devět|devíti|deseti?|one|two|three|four|five|six|seven|eight|nine|ten)")
_UNIT = (r"(slov(?:o|a|y|ech|ům)?|words?|vět(?:a|y|u|ou|ách|ami|ám)?|sentences?|odstav\w*|paragraphs?)")
EXTENT = re.compile(rf"(?:\b(nejvýše|nanejvýš|maximálně|do|at most|up to|no more than)\s+)?\b{_NUM}"
                    rf"(?:\s*(?:až|nebo|to|or|-|–)\s*{_NUM})?(?:\s+|-)(?:[^\W\d]+\s+)?{_UNIT}\b", re.I)


def _num(s: str) -> int:
    s = s.lower()
    if s.isdigit():
        return int(s)
    if s == "jeden":
        return 1
    return next(v for k, v in sorted(NUM.items(), key=lambda x: -len(x[0])) if s.startswith(k))


def extent_of(text: str) -> dict[str, int]:
    return {"words": len(words(text)), "sentences": len(units.sentence_spans(text)),
            "paragraphs": sum(1 for a, b in lines(text) if text[a:b].strip())}


def stated_extents(s: str) -> list[tuple[str, int, int, str]]:
    """(unit, lo, hi, as written) of every length the instruction states."""
    out = []
    for m in EXTENT.finditer(s):
        most, a, b, u = m.groups()
        u = u.lower()
        unit = "words" if u.startswith(("slov", "word")) else "sentences" if u.startswith(("vět", "sent")) else "paragraphs"
        lo, hi = _num(a), _num(b) if b else _num(a)
        out.append((unit, lo // 2 if most else min(lo, hi), max(lo, hi), m.group(0)))
    return out


def extent_problems(s: str, text: str, wanted: bool) -> list[str]:
    have, got = extent_of(text), stated_extents(s)
    if not wanted:
        return [f"states a length („{got[0][3]}“): the length is not one of the aspects to specify"] if got else []
    if not any(u == "words" or hi <= 12 for u, _, hi, _ in got):
        return ["the extent is not stated with a number of words, sentences or paragraphs"]
    p = []
    for unit, lo, hi, raw in got:
        n = have[unit]
        slack = 0.2 * n if unit == "words" else 0 if unit == "paragraphs" else max(1, 0.2 * n) if n > 2 else 0
        if not lo - slack <= n <= hi + slack:
            p.append(f"the stated extent („{raw}“) does not fit: {n} {unit}")
    return p


def extent_hint(text: str, rng) -> str:
    """How the length is to be stated: measured, in units natural for the text."""
    e = extent_of(text)
    step = 10 if e["words"] < 200 else 50
    w = f"about {max(step, round(e['words'] / step) * step)} words"
    par = f"{e['paragraphs']} paragraph{'s' if e['paragraphs'] > 1 else ''}"
    opts = [w]
    if e["sentences"] <= 6 and e["paragraphs"] == 1:
        opts.append(f"{e['sentences']} sentence{'s' if e['sentences'] > 1 else ''}")
    if 1 <= e["paragraphs"] <= 8:
        opts += [par, f"{par} and {w} in total"]
    return rng.choice(opts)


# ----------------------------------------------------------------------------- stage 1: sampler

def take_run(text: str, run: list[tuple[int, int]], want: int, lo: int = N_WORDS[0], hi: int = N_WORDS[1]):
    """The whole paragraphs from the start of `run` whose word count is nearest to `want`."""
    total, best = 0, None
    for a, b in run:
        total += len(words(text[a:b]))
        if total > hi:
            break
        if total >= lo and (best is None or abs(total - want) < abs(best[1] - want)):
            best = (b, total)
    return (run[0][0], best[0]) if best else None


def speech_runs(text: str) -> list[list[tuple[int, int]]]:
    """The turns of a debate whose speaker is named at their start: the prose paragraphs of one
    speaker after the name; a stage direction, a heading or another speaker ends the turn."""
    runs, cur = [], None
    for a, b in lines(text):
        s = text[a:b]
        m = SPEAKER.match(s)
        if m:
            if cur:
                runs.append(cur)
            cur = [(a + m.end(), b)] if is_prose(s[m.end():]) else None
        elif cur is not None:
            if is_prose(s) and not s.lstrip().startswith("("):
                cur.append((a, b))
            elif s.strip():
                runs.append(cur)
                cur = None
    # the last turn may be cut by the end of the page: dropped
    return runs


class InstructionSource(BriefFromDocument):
    """A human text for which the teacher writes the instruction (see the module docstring)."""
    name = "instruction_source"
    version = "1"
    SUPPORTED = {"text_type": TEXT_TYPES, "detail": DETAILS, "voice": VOICES, "layout": LAYOUTS,
                 "instruction_language": LANGUAGES, "grounding": ("grounded", "open")}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        for k in ("grounding", "aspects"):
            if k in (spec.get("parameters") or {}):
                raise SpecError(f"{task['id']}: {k} is drawn by the sampler, it is not configured")

    def _pick(self, rng, doc):
        """(text type, title or None, span) of the document, or None."""
        text, src, title = doc["text"], doc["source"], (doc.get("title") or "").strip()
        want = round(N_WORDS[0] * (N_WORDS[1] / N_WORDS[0]) ** rng.random())        # log-uniform: short texts too
        if src == "wikipedia":
            made = self._wikipedia(doc, rng.choice(("encyclopedia_lead", "encyclopedia_section")),
                                   rng.choice(("short", "medium", "long")), rng)
            if made is None:
                return None
            sec = made[3].get("section")
            return "encyclopedia", title + (f" – {text[sec[0]:sec[1]].strip()}" if sec else ""), made[4]
        if src == "psp":
            if doc["text_origin"] == "ocr" or doc.get("period") not in MODERN:
                return None
            kind, runs, title = "speech", speech_runs(text), None
        elif src == "butlcc":
            col = doc.get("collection")
            if doc.get("genre") not in ("news", "web") or ((doc.get("meta") or {}).get("prose_fraction") or 0) < 0.85:
                return None
            kind = "news" if col == "cs_media" else "web"
            runs = prose_runs(text, lines(text))[:1]            # the opening of the article
        elif src == "wikisource":
            if doc.get("genre") not in ("fiction", "nonfiction", "news") or doc["text_origin"] != "transcription":
                return None
            kind, title = "fiction" if doc["genre"] == "fiction" else "nonfiction", work_title(doc)
            runs = [r for r in prose_runs(text, lines(text))    # verse and lists have short lines
                    if sum(len(words(text[a:b])) for a, b in r) / len(r) >= 15]
            if runs and rng.random() < 0.5:                     # an excerpt from inside the work
                r = rng.choice(runs)
                runs = [r[rng.randrange(len(r)):]]
            else:
                runs = runs[:1]
        else:
            return None
        spans = [s for s in (take_run(text, r, want) for r in runs) if s]
        return (kind, title or None, rng.choice(spans)) if spans else None

    def make(self, ctx, task, spec, doc, stratum):
        rng = ctx.rng(task["id"], "instruction", doc["id"])
        made = self._pick(rng, doc)
        if made is None:
            return None
        kind, title, span = made
        text = doc["text"][span[0]:span[1]]
        n = len(words(text))
        if re.search(r"\(\s*\)", text) or text.count("…") * 25 > n or UNWANTED.search(text):      # lost markup, cast lists
            return None
        lo, hi = spec["length_words"]
        if not lo <= n <= hi or not balanced(text) or avoided(spec, doc["id"], span):
            return None
        if kind != "speech" and not quality_ok(spec, doc, [span], ctx):      # speeches are not scored
            return None
        p = self.params(ctx, task, spec, doc, text_type=kind, grounding="open" if kind == "fiction" else "grounded")
        if p is None:
            return None
        while n < MIN_TEXT[p["detail"]]:                                    # a short text has little to specify
            p["detail"] = DETAILS[DETAILS.index(p["detail"]) - 1]
        if p["detail"] == "brief":
            p["layout"] = "paragraph"
            if p["grounding"] == "grounded" and len(text_facts(text)) > 8:  # a short request would leave them all open
                if n < MIN_TEXT["normal"]:
                    return None
                p["detail"] = "normal"
        a, b = N_ASPECTS[p["detail"]]
        k, left, got = rng.randint(a, b), dict(ASPECT_WEIGHT), []
        if doc.get("period") in MODERN and kind != "fiction":               # ordinary modern Czech is no requirement
            left["language"] = 1
        for _ in range(k):
            x = rng.choices(list(left), list(left.values()))[0]
            got.append(x)
            del left[x]
        p["aspects"] = ", ".join(["facts"] + [x for x in OPTIONAL_ASPECTS if x in got])
        inp, derived = {"text": text}, []
        if title:
            inp["title"] = title
            derived.append({"field": "title", "kind": "generated", "generator": "document_title", "generator_version": "1",
                            "method": "deterministic", "from": ["text"], "rule": "the catalogue title, with the section "
                            "heading of an encyclopedia entry"})
        return make_instance(task_id=task["id"], parameters=p, input=inp, sources=[source_ref(doc, span, "main", "text")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "text_type": kind, "period": doc.get("period"), "detail": p["detail"]})


# ----------------------------------------------------------------------------- stage 1: teacher

PROMPT = """Below is a real Czech text ({kind}). Write the instruction that somebody could have given to a writer,
so that exactly this text would be an excellent answer. The writer never sees the text, only your instruction.

TEXT:
<<<
{text}
>>>

The instruction must specify:
{aspects}

Form of the instruction:
- Language: {language}
- Voice: {voice}
- Layout: {layout}
- Length: {min_words} to {max_words} words.

Rules:
- Weave the requirements together as a real person would. Do not follow a fixed order or a formula, do not name
  the categories above ("Tón:", "Čtenář:"), and start differently than "Napiš článek o" when you can.
- Everything you ask for must really hold for the text, because the text will be judged against your instruction.
  Mention what distinguishes this text; leave out what would be true of any text.
- {grounding}
- Name facts in your own words; never copy a run of more than four consecutive words (names excepted).
- Names, numbers and dates exactly as in the text, but inflect Czech names as the sentence needs
  ("rozhovor s Janem Novákem", not "rozhovor s Jan Novák"). Read your Czech once more: every adjective, numeral and
  noun must agree in case, gender and number ("dvě krátké věty", not "dva krátké věty").
- Do not fill the instruction with empty words such as "objektivní", "informativní", "srozumitelný": describe the tone
  only by what a reader would notice.
- The text does not exist yet: never refer to it, to a source or to its author ("v textu", "podle předlohy").
- {extent_rule}

JSON: {"zadani": "…"}"""
KIND_EN = {"news": "a news article or its opening", "web": "a text from a web page: article, blog, advice, review, product or "
           "service text", "fiction": "a passage of Czech fiction", "nonfiction": "an essay, letter, memoir, study, "
           "newspaper piece or other non-fiction, or a passage of one", "speech": "a speech in the Czech parliament",
           "encyclopedia": "a part of an encyclopedia entry"}
ASPECT_EN = {
    "facts": "what the text is and is about: its ideas, claims, events and facts",
    "extent": "its extent: {extent}",
    "tone": "its tone and attitude (e.g. matter-of-fact, ironic, solemn, critical, warm, urgent, playful), as concretely as it "
            "can be recognized",
    "language": "what is particular about its Czech: colloquial, specialist with terms, administrative, literary, the older "
                "Czech of a period, short or long sentences … Never ask for \"moderní spisovná čeština\": it says nothing",
    "reader": "for whom it is meant, as far as the text shows it",
    "purpose": "what it should achieve (inform, persuade, advise, sell, entertain, commemorate …)",
    "structure": "how it is built: how it opens, what follows what, how it ends, whether it has direct speech, questions, examples",
    "perspective": "the point of view: who speaks, in which person, whether the reader is addressed, how close the narrator is",
}
LANGUAGE_EN = {"cs": "natural contemporary Czech", "en": "English; it must say that the text is to be written in Czech. Keep "
               "names in their Czech form"}
VOICE_EN = {"ty": "a request in the second person singular (Napiš …, Zkus sepsat …)",
            "vy": "a polite request in the second person plural (Napište …, Připravte …)",
            "need": "what the person needs or wants, in the first person (Potřebuji …, Chtěla bych …)",
            "question": "a question asking for the text (Mohl bys napsat …?), further sentences may follow",
            "impersonal": "an impersonal assignment (Úkolem je napsat …, Zadání: …)",
            "context": "first the situation in which the text is needed, then the request"}
LAYOUT_EN = {"paragraph": "one paragraph of running text", "list": "one or two sentences of request, then a list of the "
             "requirements, each on its own line starting with \"- \""}
GROUND_EN = {
    "open": "This is fiction: give its situation, characters, mood and form; the writer invents the rest.",
    "brief": "Name the subject and its main point. Do not ask for specific data you do not give: the writer could only invent it.",
    "normal": "The writer cannot invent facts: give the main ones (who, what, where, when, key numbers).",
    "detailed": "The writer cannot invent facts: give most of the names, places, dates, numbers and claims the text is built on.",
}


def _aspects(p: dict) -> list[str]:
    return p["aspects"].split(", ")


def _norm(s: str) -> str:
    return "\n".join(x for x in (" ".join(line.split()) for line in s.strip().split("\n")) if x)


def _names_missing(ins: str, text: str, title: str) -> list[str]:
    """Numbers and capitalised non-initial words of the instruction the text or its title does not have
    (lengths excepted)."""
    s = EXTENT.sub(" ", ins)
    nums = set(re.findall(r"\d+", text + " " + title))
    out = [f"number {n}" for n in dict.fromkeys(re.findall(r"\d+", s)) if n not in nums]
    have = words(text + " " + title)
    for line in s.split("\n"):
        line = line.removeprefix("- ")
        for a, b in units.sentence_spans(line):
            for w in words(re.sub(r"[„\"(:]\s*\w+", " ", line[a:b]))[1:]:       # after a quote or colon: a new start
                if len(w) > 1 and w[:1].isupper() and not w.isdigit() and w not in have and not name_match(w, have):
                    out.append(f"name {w}")
    return list(dict.fromkeys(out))


CAPITAL_OK = re.compile(r"\b(?:Dne|(?:Zmi[nň]|Popiš|Piš|Napiš|Uveď|Zahrň|Použij|Zachov|Přidej|Začni|Zakonči|Zaměř)\w*|Czech|English|Vás|Vám|Vámi|Váš\w*|Vaš\w*|Vy|Ti|Tě|Tebe|Tvůj|I|AI|Wikipedi\w*)\b")
PERIOD = re.compile(r"\b\d{1,2}(?:\.|st|nd|rd|th)?\s*(?:(?:a|and|až|–|-)\s*\d{1,2}(?:\.|st|nd|rd|th)?\s*)?(?:stolet\w*|centur\w*)|"
                    r"\b\d0\.\s*let\w*|\b\d{4}s\b")


def instruction_problems(p: dict, ins: str, text: str, title: str = "") -> list[str]:
    """Every gate of an instruction (see the module docstring); empty when it is accepted."""
    detail, asp, out = p["detail"], _aspects(p), []
    czech = p["instruction_language"] == "cs"
    n, n_text = len(words(ins)), len(words(text))
    lo, hi = WORDS[detail]
    if not lo <= n <= hi or n > max(lo, RATIO[detail] * n_text):
        out.append(f"the instruction has {n} words; it needs {lo} to {max(lo, min(hi, int(RATIO[detail] * n_text)))}")
    listed = [x for x in ins.split("\n")[1:] if x.startswith("- ")]
    if p["layout"] == "paragraph" and "\n" in ins:
        out.append("the instruction must be one paragraph")
    if p["layout"] == "list" and (len(listed) < 2 or len(listed) != len(ins.split("\n")) - 1):
        out.append("the instruction must be a request on the first line and then at least 2 lines starting with \"- \"")
    if not (REQUEST_CS if czech else REQUEST_EN).search(ins):
        out.append("the instruction does not ask for a text to be written")
    out += extent_problems(ins, text, "extent" in asp)
    gram = shared_ngram(ins, text)
    if gram:
        out.append(f"copied from the text: „{gram}“ (name the facts in your own words)")
    share = content4_share(ins, text)
    if share > MAX_C4:
        out.append(f"{share:.0%} of the content-word 4-grams are copied from the text (at most {MAX_C4:.0%})")
    checked = CAPITAL_OK.sub(" ", PERIOD.sub(" ", ins))
    miss = _names_missing(checked, text, title)
    if miss:
        out.append(f"not in the text: {', '.join(miss[:8])}")
    m = ATTACK.search(ins)
    if m:
        out.append(f"asks for an insult or a lie („{m.group(0)}“): describe a critical text by its arguments")
    m = ORDINARY.search(ins)
    if m:
        out.append(f"empty requirement („{m.group(0)}“): say what is particular about the language or leave it out")
    m = META.search(ins)
    if m:
        out.append(f"refers to the text or a source („{m.group(0)}“): the text does not exist yet")
    if re.search(r"[{}<>|#*_`\[\]]", ins):
        out.append("markup characters")
    if czech:
        bad = foreign_letters(ins, text) or non_czech_letters(ins, text + title)
        if bad:
            out.append(f"non-Czech letters: {''.join(bad)}")
        have = set(words((text + " " + title).lower()))
        en = english_words(ins, text + " " + title) + [w for w in ENGLISH.findall(ins) if w not in have and w not in LOANS]
        if en:
            out.append(f"English words: {', '.join(sorted(set(en)))}")
        if register(ins) == "mixed":
            out.append("mixes „ty“ and „vy“: keep one form of address")
        form = form_mismatches(ins, text)
        if form:
            out.append(f"the text does not meet the stated form: {', '.join(form)}")
    elif not re.search(r"\bCzech\b", ins):
        out.append("an English instruction must say that the text is to be in Czech")
    if p["grounding"] == "grounded":
        got, total = fact_coverage(ins, text)
        need = FACT_COVER.get(detail)
        if need and total and got / total < need and total - got > FREE_FACTS:
            iw, inums = words(ins), set(re.findall(r"\d+", ins))
            left = [f for f in text_facts(text)
                    if not (f in inums if f.isdigit() else (_stem_match(f, iw) or name_match(f, iw)))]
            out.append(f"names only {got} of the text's {total} specific facts, at least {need:.0%} are needed: add e.g. "
                       f"{', '.join(left[:8])}")
        m = SPECIFICS.search(ins) if detail == "brief" else None
        if m:
            out.append(f"asks for specific facts it does not give („{m.group(0)}“)")
    return out


class InstructionTeacher(TeacherGenerator):
    """The instruction for a human text (gen.instruction_for_text): see the module docstring."""
    name = "instruction_teacher"
    version = "1"
    prompt_version = "instruct-2"
    max_output_tokens = 700
    temperature = 0.7                # varied wording is the point; every answer passes the gates
    SUPPORTED = {"detail": DETAILS, "voice": VOICES, "layout": LAYOUTS, "instruction_language": LANGUAGES}
    checks = ("the stated extent fits the text (words within 20 %, paragraphs exactly, sentences within 1 or 20 %); no length "
              "without the aspect",
              "every number and capitalised non-initial word is in the text or its title (by stem)",
              "claims about direct speech, quotations, person, address, questions and numbers hold (Czech instructions)",
              "no shared word 8-gram; at most 20 % shared content-word 4-grams; at most 40 / 50 / 65 % of the text's words",
              "a share of a factual text's names and numbers is given (normal 30 %, detailed 50 %)",
              "a request in the requested language and layout, no reference to the text or a source")
    diagnostics = ("instruction words / text words", "facts named")
    limitations = ("tone, kind of Czech, reader, purpose and structure are the teacher's claims, not checked in code",
                   "the Czech of the instruction is not checked (names left in the nominative pass)",
                   "names are matched by stem")

    def prompt_template(self):
        return PROMPT + repr((KIND_EN, ASPECT_EN, LANGUAGE_EN, VOICE_EN, LAYOUT_EN, GROUND_EN))

    def request(self, inst):
        import random
        p, inp = inst["parameters"], inst["input"]
        text, detail = inp["text"], p["detail"]
        lo, hi = WORDS[detail]
        hi = max(lo, min(hi, int(RATIO[detail] * len(words(text)))))
        extent = extent_hint(text, random.Random(inst["instance_id"]))
        kind = KIND_EN[p["text_type"]] + (f", title: „{inp['title']}“" if inp.get("title") else "")
        asp = _aspects(p)
        rule = "State the extent as given above; do not state any other length." if "extent" in asp else \
            "Do not state any length (number of words, sentences, paragraphs)."
        prompt = fill(PROMPT, kind=kind, text=text,
                      aspects="\n".join("- " + ASPECT_EN[a].replace("{extent}", extent) for a in asp),
                      language=LANGUAGE_EN[p["instruction_language"]], voice=VOICE_EN[p["voice"]],
                      layout=LAYOUT_EN[p["layout"]], min_words=lo, max_words=hi, extent_rule=rule,
                      grounding=GROUND_EN["open" if p["grounding"] == "open" else detail])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens, "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        z = d.get("zadani")
        if not isinstance(z, str) or not z.strip():
            raise Reject('"zadani" must be a non-empty string')
        target = {"text": _norm(z)}
        problems = self.validate(inst, target)
        if problems:
            raise Reject("; ".join(problems))
        text = inst["input"]["text"]
        got, total = fact_coverage(target["text"], text)
        self.note(f"ratio {len(words(target['text'])) / max(1, len(words(text))):.2f}; facts {got}/{total}")
        return target

    def validate(self, rec, target):
        inp = rec["input"]
        return instruction_problems(rec["parameters"], target["text"], inp["text"], inp.get("title", ""))


# ----------------------------------------------------------------------------- stage 2

SHARED = ("text_type", "aspects", "detail", "voice", "layout", "instruction_language", "grounding")


class InstructionFromRecord(Sampler):
    """gen.text_from_instruction from an accepted gen.instruction_for_text record (spec `from_task`)."""
    name = "instruction_from_record"
    version = "1"

    def check_spec(self, task, spec):
        if spec.get("from_task") != "gen.instruction_for_text":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: gen.instruction_for_text")

    def make_derived(self, ctx, task, spec, rec, stratum):
        ins = (rec.get("target") or {}).get("text")
        src = next((s for s in rec["sources"] if s["field"] == "text"), None)
        if not ins or src is None:
            return None
        doc, g = ctx.pool.get(src["doc_id"]), rec["generation"]
        derived = [{"field": "instruction", "kind": "generated", "generator": g["generator"],
                    "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
                    "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
                    "record_id": rec["record_id"], "from": ["instruction@context"],
                    "transform": {"rule": "the teacher's instruction as written"}}]
        params = {k: rec["parameters"][k] for k in SHARED}
        return make_instance(task_id=task["id"], parameters=params, input={"instruction": ins},
                             sources=[source_ref(doc, (src["start"], src["end"]), "context", "instruction@context")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "text_type": params["text_type"]})


class InstructionOriginal(FromRecord):
    """The human text the instruction was written for (the upstream record's input), verbatim."""
    name = "instruction_original"
    version = "1"
    checks = ("the input is the upstream record's instruction", "the target is the upstream text verbatim, its source span",
              "the upstream instruction passes its gates again")

    def target(self, inst):
        return {"text": self.upstream(inst)["input"]["text"]}

    def expected_input(self, inst, up):
        return {"instruction": up["target"]["text"]}

    def validate(self, rec, target):
        problems = super().validate(rec, target)
        if problems:
            return problems
        up = self.upstream(rec)
        src = next(s for s in up["sources"] if s["field"] == "text")
        if self.pool is not None and self.pool.get(src["doc_id"])["text"][src["start"]:src["end"]] != target["text"]:
            problems.append("the target is not the source span of the upstream text")
        if any(rec["parameters"].get(k) != up["parameters"].get(k) for k in SHARED):
            problems.append("the parameters differ from the upstream record's")
        return problems + [f"instruction: {x}" for x in instruction_problems(
            up["parameters"], up["target"]["text"], up["input"]["text"], up["input"].get("title", ""))]


SAMPLERS = [InstructionSource(), InstructionFromRecord()]
GENERATORS = [InstructionTeacher, InstructionOriginal]
