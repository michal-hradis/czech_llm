"""Extractive, title and structured summaries with a teacher (#34).

* sum.extractive: a run of 5-40 sentences of one document (opaque sentence ids, as the
  segmentation tasks use them). The teacher writes a short reference summary; the selection is
  then computed by code: a greedy oracle choosing the k sentences that maximize ROUGE-2 + chrF
  against the reference (ties: the earlier sentence), skipping a sentence with chrF > 60 to an
  already selected one (redundancy). The teacher never names sentence ids.
* sum.title: a title, subtitle, annotation, abstract or lead of a passage, in a style. Gates:
  length by kind, one line for titles, no final period and sentence case for titles (a
  capitalized word after the first must be capitalized in the text), no quotes or preamble, not
  the first sentence copied, numbers and capitalized words of the title present in the text.
* sum.structured: key facts, arguments, the thesis, or a timeline. Timeline items are built in
  code from the teacher's (date as written, normalized date, event) triples: the written date
  must occur in the text and its year in the normalized value; items are sorted by the
  normalized date and prefixed "YYYY – " or "D. M. YYYY – ". Other modes: at most max_items
  items (thesis exactly one), no new digit groups, no duplicates, no other script.
"""

from __future__ import annotations

import re

from czech_bench.metrics import chrf
from czech_bench.text import words

from .. import units
from ..answers import parse_json, plain_text
from ..interfaces import GenericSampler, Reject, Sampler, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters

_DIGITS = re.compile(r"\d+")
_YEAR = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)")


def _request(prompt: str, max_tokens: int, temperature: float, json_out: bool = True) -> dict:
    msgs = ([{"role": "system", "content": SYSTEM_JSON}] if json_out else []) + [{"role": "user", "content": prompt}]
    req = {"messages": msgs, "max_output_tokens": max_tokens, "temperature": temperature}
    if json_out:
        req["response_format"] = JSON_FORMAT
    return req


def new_digits(out: str, source: str) -> list[str]:
    have = set(_DIGITS.findall(source))
    return [d for d in _DIGITS.findall(out) if d not in have and d.lstrip("0") not in have]


_ABBREV_END = re.compile(r"(?:\b\w{1,3}|\b[IVXLC]+)\.$")


def sentences_of(text: str) -> int:
    """Sentences of a short generated text; a period after a word of 1-3 letters or a Roman
    numeral (sv., r., dr., III.) does not end a sentence."""
    parts = [x for x in re.split(r"(?<=[.!?…])\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9„\"])", text.strip()) if x.strip()]
    n = 0
    for i, x in enumerate(parts):
        if i == len(parts) - 1 or not _ABBREV_END.search(x):
            n += 1
    return max(1, n)


# ============================================================================ sum.extractive

def rouge2(hyp: str, ref: str) -> float:
    def bigrams(s):
        w = [x.lower() for x in words(s)]
        return [tuple(w[i:i + 2]) for i in range(len(w) - 1)]
    h, r = bigrams(hyp), bigrams(ref)
    if not h or not r:
        return 0.0
    rc: dict = {}
    for b in r:
        rc[b] = rc.get(b, 0) + 1
    hit = 0
    for b in h:
        if rc.get(b, 0) > 0:
            rc[b] -= 1
            hit += 1
    if not hit:
        return 0.0
    p, rr = hit / len(h), hit / len(r)
    return 2 * p * rr / (p + rr)


def oracle(sentences: dict[str, str], reference: str, k: int, redundancy: float = 60.0) -> tuple[list[str], float]:
    """Greedy: add the sentence that most increases ROUGE-2 + chrF/100 of the selection (in
    document order) against the reference; skip sentences with chrF > `redundancy` to a selected
    one. Returns the ids in document order and the final score."""
    ids = list(sentences)
    chosen: list[str] = []
    best_score = 0.0
    while len(chosen) < k:
        best = None
        for i in ids:
            if i in chosen or any(chrf(sentences[i], sentences[j]) > redundancy for j in chosen):
                continue
            sel = [x for x in ids if x in chosen or x == i]
            text = " ".join(sentences[x] for x in sel)
            score = rouge2(text, reference) + chrf(text, reference) / 100
            if best is None or score > best[0] + 1e-9:
                best = (score, i)
        if best is None:
            break
        chosen.append(best[1])
        best_score = best[0]
    return [x for x in ids if x in chosen], best_score


class SentenceRun(Sampler):
    """5-40 consecutive sentences of one document (in its paragraphs), each 4-80 words, as
    {sentence id: text}; k at most 30 % of the sentences (else no instance)."""
    name = "sentence_run"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        text = doc["text"]
        spans = [(a, b) for a, b in units.sentence_spans(text) if 4 <= len(words(text[a:b])) <= 80
                 and "\n" not in text[a:b]]
        lo, hi = spec.get("n_sentences", [6, 25])
        if len(spans) < lo:
            return None
        rng = ctx.rng(task["id"], "run", doc["id"])
        n = min(len(spans), rng.randint(lo, hi))
        start = int(ctx.u(task["id"], "pos", doc["id"]) * (len(spans) - n + 1))
        run = spans[start:start + n]
        texts = [text[a:b] for a, b in run]
        n_words = sum(len(words(t)) for t in texts)
        if not spec["length_words"][0] <= n_words <= spec["length_words"][1] or len(set(texts)) != n:
            return None
        if not ctx.text_ok(" ".join(texts), spec):
            return None
        p = ctx.parameters(task, spec, doc)
        if int(p["k"]) > 0.3 * n:
            return None
        ids = [item_id(doc["id"], a, b) for a, b in run]
        return make_instance(task_id=task["id"], parameters=p, input={"sentences": dict(zip(ids, texts))},
                             sources=[source_ref(doc, s, "main", f"sentences.{i}") for i, s in zip(ids, run)],
                             sampler=self.info(), seed=ctx.seed, strata=stratum)


EXTRACTIVE_PROMPT = """Summarize the Czech text below in {k_sentences} in Czech: the most important
information of the whole text, in your own words, about {n_words} words in total. Use only
information from the text.

TEXT:
<<<
{text}
>>>

JSON: {"summary": "..."}"""


class ExtractiveTeacher(TeacherGenerator):
    name = "extractive_teacher"
    version = "1"
    prompt_version = "ext-1"
    max_output_tokens = 400
    SUPPORTED = {"order": ("document_order",)}
    REQUIRED_PARAMS = ("k",)
    checks = ("the teacher's reference summary: no new digit groups, no other script, not longer than the text",
              "the selection is computed by code (greedy ROUGE-2 + chrF oracle against the reference), exactly k "
              "sentence ids in document order, no two selected sentences with chrF > 60 to each other")
    diagnostics = ("the oracle score (ROUGE-2 + chrF/100) of the selection (a note)",)
    limitations = ("the reference is a teacher summary, not a Wikipedia lead, and no judge checks it",
                   "a greedy oracle: not the optimal k-subset")

    def prompt_template(self):
        return EXTRACTIVE_PROMPT

    def request(self, inst):
        k = int(inst["parameters"]["k"])
        text = " ".join(inst["input"]["sentences"].values())
        n_words = sum(len(words(s)) for s in inst["input"]["sentences"].values())
        aim = max(15, min(25 * k, n_words // 3))
        prompt = fill(EXTRACTIVE_PROMPT, k_sentences="one sentence" if k == 1 else f"{k} sentences",
                      n_words=aim, text=text)
        return _request(prompt, self.max_output_tokens, self.temperature)

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        ref = d.get("summary")
        if not isinstance(ref, str) or len(words(ref)) < 5:
            raise Reject('"summary" must be a summary of at least five words')
        text = " ".join(inst["input"]["sentences"].values())
        problems = []
        if new_digits(ref, text):
            problems.append(f"numbers not in the text: {', '.join(new_digits(ref, text))}")
        if foreign_letters(ref, text):
            problems.append(f"letters of another script: {''.join(foreign_letters(ref, text))}")
        if len(words(ref)) > len(words(text)):
            problems.append("the summary is longer than the text")
        if problems:
            raise Reject("; ".join(problems))
        k = int(inst["parameters"]["k"])
        selected, score = oracle(inst["input"]["sentences"], ref, k)
        if len(selected) != k:
            raise Reject(f"only {len(selected)} non-redundant sentences")
        self.note(f"diagnostic: oracle score {score:.3f}")
        return {"selected": selected}

    def validate(self, rec, target):
        ids = list(rec["input"]["sentences"])
        sel = target["selected"]
        p = []
        if len(sel) != int(rec["parameters"]["k"]):
            p.append("not k sentences")
        if any(x not in ids for x in sel) or sel != [x for x in ids if x in sel]:
            p.append("ids not from the input or not in document order")
        return p


# ============================================================================ sum.title

KIND_EN = {"title": "a title (a heading) of at most 12 words, on one line, without a final period, in sentence case "
                    "(only the first word and proper names capitalized)",
           "subtitle": "a subtitle of at most 20 words, on one line, without a final period, in sentence case, which "
                       "adds a detail to what a title would say",
           "annotation": "an annotation as in a library catalogue: one or two sentences saying what the text is about; "
                         "state the content directly (e.g. \"Hasičský sbor na valné hromadě zhodnotil ...\"), do not "
                         "begin with \"Text popisuje\" or \"Článek pojednává\"",
           "abstract": "an abstract: two to five sentences with the main content of the text",
           "lead": "a lead (perex) as in a newspaper: two to five sentences that introduce the text and its main "
                   "point"}
STYLE_EN = {"neutral": "Neutral, factual style.",
            "newspaper": "Newspaper style: short and catchy, but accurate (no clickbait).",
            "scholarly": "Scholarly style: precise and factual, as in a journal or an archive catalogue."}
TITLE_PROMPT = """Write {kind} for the Czech text below, in Czech. {style}
Base it only on the text: no names, numbers or facts that the text does not contain. Write in
contemporary Czech, also when the text is historical or contains OCR errors. Do not copy the
first sentence of the text. Answer with the {name} only: no quotation marks, no label like
"Nadpis:".

TEXT:
<<<
{text}
>>>"""
WORD_LIMIT = {"title": 12, "subtitle": 20}
SENTENCES = {"annotation": (1, 2), "abstract": (2, 5), "lead": (2, 5)}
_PREAMBLE = re.compile(r"^(nadpis|titulek|název|podtitulek|anotace|abstrakt|perex|shrnutí)\s*:", re.I)


class TitlePassage(GenericSampler):
    """generic_text without a heading-like first line (a short line without final punctuation is
    left out of the span, so the input does not contain its title)."""
    name = "title_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        first, _, rest = text.partition("\n")
        if rest.strip() and len(words(first)) <= 12 and not first.rstrip().endswith((".", "!", "?", ":", ",")):
            src = inst["sources"][0]
            cut = len(text) - len(rest.lstrip())
            start = src["start"] + cut
            text = doc["text"][start:src["end"]]
            if len(words(text)) < spec["length_words"][0] or not ctx.text_ok(text, spec):
                return None
            return make_instance(task_id=task["id"], parameters=inst["parameters"], input={"text": text},
                                 sources=[source_ref(doc, (start, src["end"]), "main", "text")],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum)
        return make_instance(task_id=task["id"], parameters=inst["parameters"], input=inst["input"],
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed, strata=stratum)


def title_problems(out: str, text: str, kind: str) -> list[str]:
    p = []
    n = len(words(out))
    if kind in WORD_LIMIT:
        if "\n" in out:
            p.append("a title is one line")
        if n > WORD_LIMIT[kind]:
            p.append(f"{n} words; at most {WORD_LIMIT[kind]}")
        if out.rstrip().endswith("."):
            p.append("no final period in a title")
        ws = words(out)
        text_words = set(words(text))
        lower_text = {w.lower() for w in text_words}
        for w in ws[1:]:
            if w[:1].isupper() and not w.isupper() and w not in text_words and w.lower() in lower_text:
                p.append(f"{w!r} is capitalized but not a name in the text (sentence case)")
                break
            if w[:1].islower() and w not in text_words and w.capitalize() in text_words:
                p.append(f"{w!r}: keep the capitals of names as in the text")
                break
        if out.isupper() and n > 1:
            p.append("not in capitals; sentence case")
    else:
        lo, hi = SENTENCES[kind]
        s = sentences_of(out)
        if not lo <= s <= hi:
            p.append(f"{s} sentences; {lo}-{hi} required")
        if n > 60 * hi // 2:
            p.append(f"{n} words is too long")
    if out[:1] in "\"„“'‚" and out[-1:] in "\"“”'‘":
        p.append("no quotation marks around the answer")
    if _PREAMBLE.match(out):
        p.append("no label before the answer")
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    if out.strip().rstrip(".") == first.strip().rstrip("."):
        p.append("the first sentence copied")
    nd = new_digits(out, text)
    if nd:
        p.append(f"numbers not in the text: {', '.join(nd)}")
    if foreign_letters(out, text):
        p.append(f"letters of another script ({''.join(foreign_letters(out, text))}): write Czech words only")
    return p


def _unknown_caps(out: str, text: str) -> list[str]:
    """Capitalized words of `out`, not at a sentence start, whose first four letters do not occur
    in the text (a name the text may not contain)."""
    lower = text.lower()
    toks = re.findall(r"[.!?]?\s*\w+", out)
    caps = []
    for i, t in enumerate(toks):
        w = t.strip(" .!?\n")
        if i == 0 or t.lstrip()[:1] in ".!?":
            continue
        if w[:1].isupper() and w.lower()[:4] not in lower:
            caps.append(w)
    return caps


class TitleTeacher(TeacherGenerator):
    name = "title_teacher"
    version = "3"
    prompt_version = "title-2"
    max_output_tokens = 300
    SUPPORTED = {"kind": tuple(KIND_EN), "style": tuple(STYLE_EN)}
    checks = ("length by kind (title <= 12 words, subtitle <= 20 words, one line, no final period; annotation 1-2 "
              "and abstract / lead 2-5 sentences)",
              "sentence case for titles (a capitalized word after the first is capitalized in the text), no "
              "quotation marks, no label, not the first sentence copied",
              "no digit groups that the text does not contain, no letters of another script")
    diagnostics = ("capitalized words of the answer that do not occur in the text (a note)",)
    limitations = ("accuracy and informativeness are the teacher's (the catalogue's judge is not run)",
                   "no deterministic headings (Wikipedia sections, periodical headlines) as references")

    def prompt_template(self):
        return TITLE_PROMPT + repr(KIND_EN) + repr(STYLE_EN)

    def request(self, inst):
        p = inst["parameters"]
        kind = p.get("kind", "title")
        prompt = fill(TITLE_PROMPT, kind=KIND_EN[kind], style=STYLE_EN[p.get("style", "neutral")],
                      name=kind, text=inst["input"]["text"])
        return _request(prompt, self.max_output_tokens, self.temperature, json_out=False)

    def parse(self, inst, output):
        kind = inst["parameters"].get("kind", "title")
        out, notes = plain_text(output, allow_lines=kind not in WORD_LIMIT)
        for n in notes:
            self.note(n)
        out = out.strip()
        problems = title_problems(out, inst["input"]["text"], kind)
        if problems:
            raise Reject("; ".join(problems))
        caps = _unknown_caps(out, inst["input"]["text"])
        if caps:
            self.note(f"diagnostic: capitalized words not in the text: {', '.join(caps)}")
        return {"text": out}

    def validate(self, rec, target):
        return title_problems(target["text"], rec["input"]["text"], rec["parameters"].get("kind", "title"))


# ============================================================================ sum.structured

MODE_EN = {"key_facts": "the key facts of the text: one fact per item, a short sentence each, in the order of "
                        "importance",
           "arguments": "the author's main arguments, in the order of the text: one argument per item, a short "
                        "sentence each, as the author argues it (not your opinion of it)",
           "thesis": "the author's main claim (thesis) in exactly one sentence"}
STRUCTURED_PROMPT = """From the Czech text below, write {mode}. At most {max_items} items.
Write in Czech, in contemporary language, also when the text is historical. Use only what the
text says: no facts, names or numbers that it does not contain. Items must not repeat each other.

TEXT:
<<<
{text}
>>>

JSON: {"items": ["...", "..."]}"""
TIMELINE_PROMPT = """From the Czech text below, extract a timeline: the dated events the text reports, at most
{max_items} (the most important ones if there are more). For each event give:
- "date_text": the date exactly as it is written in the text (a continuous part of the text,
  e.g. "roku 1868", "14. června 1921", "v roce 1919"); only explicit dates with a year, either
  in the date itself or unambiguous from the same sentence,
- "date": the normalized date: "D. M. YYYY" when the text gives the day and the month,
  otherwise only the year "YYYY" (also when only the month and year are known),
- "event": a short description of the event in Czech, a noun phrase or a short clause, without
  the date (e.g. "založení spolku z podnětu místního faráře").
If the text contains no dated events, answer {"events": []}.

TEXT:
<<<
{text}
>>>

JSON: {"events": [{"date_text": "...", "date": "...", "event": "..."}]}"""
_NORM = re.compile(r"^(?:(\d{1,2})\.\s*(\d{1,2})\.\s*)?(\d{3,4})$")


class StructuredPassage(GenericSampler):
    """generic_text; mode timeline only for a passage with at least three distinct years, and
    arguments / thesis only for argumentative passages (`argumentative`). A configured mode the
    passage does not suit gives no instance."""
    name = "structured_passage"
    version = "2"
    ARGUMENT_GENRES = ("administrative", "periodical", "nonfiction", "scientific")

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        mode = inst["parameters"].get("mode")
        years = set(_YEAR.findall(inst["input"]["text"]))
        if mode == "timeline" and len(years) < 3:
            return None
        if mode in ("arguments", "thesis") and not argumentative(inst["input"]["text"], doc.get("genre")):
            return None
        p = dict(inst["parameters"])
        if mode == "thesis":
            p["max_items"] = 1
        return make_instance(task_id=task["id"], parameters=p, input=inst["input"], sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum)


_ARG_MARKERS = re.compile(r"\b(proto|tedy|totiž|však|neboť|musíme|musí|nutno|třeba|myslím|domnívám|soudím|"
                          r"tvrdím|navrhuji|žádám|nelze|měli bychom|je nutné|je potřeba|naopak|ovšem|"
                          r"jest|nesmí|důvod|protože)\b", re.I)
_DIALOGUE = re.compile(r"[»«„“]|^\s*[–-]\s", re.M)
# month names and their abbreviations ("listop.", "kv.", "srp."), most specific first
MONTHS = (("led", 1), ("ún", 2), ("břez", 3), ("bř", 3), ("dub", 4), ("kv", 5), ("červenc", 7), ("čc", 7),
          ("červ", 6), ("čn", 6), ("srp", 8), ("zář", 9), ("říj", 10), ("list", 11), ("pros", 12))


def argumentative(text: str, genre: str | None) -> bool:
    """An argumentative passage: an argumentative genre, at least three argument markers per
    150 words and little dialogue (narrative texts are often labelled nonfiction)."""
    if genre not in StructuredPassage.ARGUMENT_GENRES:
        return False
    n = max(1, len(words(text)))
    return len(_ARG_MARKERS.findall(text)) * 150 >= 3 * n and len(_DIALOGUE.findall(text)) <= 2


def _day_month_problem(date_text: str, month: int, day: int) -> str | None:
    """The day and month of a normalized date must be those written: a month name, or the
    numbers of a numeric date."""
    low = date_text.lower()
    named = next((m for stem, m in MONTHS if re.search(r"\b" + stem, low)), None)
    nums = [int(x) for x in re.findall(r"\d+", date_text) if len(x) <= 2]
    if named is not None and month and month != named:
        return f"month {month} for a date in month {named}"
    if month and named is None and month not in nums:
        return f"month {month} not written"
    if day and day not in nums:
        return f"day {day} not written"
    return None


def _date_key(norm: str) -> tuple[int, int, int]:
    m = _NORM.match(norm.strip())
    if not m:
        raise ValueError(norm)
    d, mo, y = m.groups()
    return int(y), int(mo or 0), int(d or 0)


def _fmt_date(norm: str) -> str:
    y, mo, d = _date_key(norm)
    return f"{d}. {mo}. {y}" if d and mo else str(y)


class StructuredTeacher(TeacherGenerator):
    name = "structured_teacher"
    version = "3"
    prompt_version = "struct-2"
    max_output_tokens = 900
    REQUIRED_PARAMS = ("max_items",)
    SUPPORTED = {"mode": ("key_facts", "arguments", "thesis", "timeline")}
    checks = ("at most max_items items (thesis exactly one), distinct after case folding, one line each, no "
              "digit groups that the text does not contain, no letters of another script",
              "timeline: each date as written occurs in the text, its year is the year of the normalized date "
              "(YYYY or D. M. YYYY), its day and month are the ones written (a month name or numbers); items sorted by the normalized date in code and "
              "prefixed 'date – '")
    diagnostics = ("capitalized words of the items that do not occur in the text (a note)",)
    limitations = ("faithfulness, coverage and the choice of facts or arguments are the teacher's (no judge)",
                   "timeline dates are matched as written; relative dates ('o rok později') are not resolved")

    def prompt_template(self):
        return STRUCTURED_PROMPT + TIMELINE_PROMPT + repr(MODE_EN)

    def request(self, inst):
        p = inst["parameters"]
        mode = p.get("mode", "key_facts")
        if mode == "timeline":
            prompt = fill(TIMELINE_PROMPT, max_items=p["max_items"], text=inst["input"]["text"])
        else:
            prompt = fill(STRUCTURED_PROMPT, mode=MODE_EN[mode], max_items=p["max_items"], text=inst["input"]["text"])
        return _request(prompt, self.max_output_tokens, self.temperature)

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        p, text = inst["parameters"], inst["input"]["text"]
        mode = p.get("mode", "key_facts")
        if mode == "timeline":
            items = self._timeline(d, text)
        else:
            items = d.get("items")
            if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
                raise Reject('"items" must be a list of strings')
            items = [" ".join(x.split()).lstrip("-•* ").strip() for x in items if x.strip()]
            if not items:
                raise Reject("no items")
        problems = []
        k = int(p["max_items"])
        if mode == "thesis" and len(items) != 1:
            problems.append("the thesis is exactly one item")
        elif len(items) > k:
            problems.append(f"{len(items)} items; at most {k}")
        if len({x.casefold() for x in items}) != len(items):
            problems.append("duplicate items")
        for x in items:
            nd = new_digits(x.split(" – ", 1)[1] if mode == "timeline" else x, text)   # dates: checked above
            if nd:
                problems.append(f"numbers not in the text in {x[:60]!r}: {', '.join(nd)}")
            if foreign_letters(x, text):
                problems.append(f"letters of another script in {x[:60]!r}")
            if len(words(x)) > 45:
                problems.append(f"item too long ({len(words(x))} words): one short sentence per item")
        if mode == "thesis" and items and sentences_of(items[0]) > 1:
            problems.append("the thesis is one sentence")
        if problems:
            raise Reject("; ".join(problems))
        caps = sorted({w for x in items for w in _unknown_caps(x.split(" – ", 1)[-1], text)})
        if caps:
            self.note(f"diagnostic: capitalized words not in the text: {', '.join(caps)}")
        return {"items": items, "ordered": mode in ("timeline", "arguments")}

    def _timeline(self, d: dict, text: str) -> list[str]:
        evs = d.get("events")
        if not isinstance(evs, list):
            raise Reject('"events" must be a list')
        problems, rows = [], []
        for e in evs:
            if not isinstance(e, dict) or not all(isinstance(e.get(k), str) for k in ("date_text", "date", "event")):
                problems.append("each event needs date_text, date and event")
                continue
            dt, norm, ev = e["date_text"].strip(), e["date"].strip(), " ".join(e["event"].split()).rstrip(".")
            if dt not in text and " ".join(dt.split()) not in " ".join(text.split()):
                problems.append(f"date_text {dt!r} is not written like this in the text")
                continue
            m = re.fullmatch(r"(\d{1,2})\.?\s+(\d{3,4})", norm)
            if m:                           # month and year only: the catalogue's form is the year
                norm = m.group(2)
            try:
                y, mo, day = _date_key(norm)
            except ValueError:
                problems.append(f"date {norm!r} is not YYYY or D. M. YYYY")
                continue
            if not (0 <= mo <= 12 and 0 <= day <= 31) or (day and not mo):
                problems.append(f"date {norm!r} is not a valid date")
                continue
            if str(y) not in dt and str(y) not in self._sentence_of(text, dt):
                problems.append(f"the year {y} is neither in {dt!r} nor in its sentence")
                continue
            bad = _day_month_problem(dt, mo, day)
            if bad:
                problems.append(f"date {norm!r} does not match {dt!r}: {bad}")
                continue
            if not ev or _YEAR.search(ev) and str(y) in ev:
                problems.append(f"event {ev!r} is empty or repeats the date")
                continue
            rows.append(((y, mo, day), f"{_fmt_date(norm)} – {ev}"))
        if problems:
            raise Reject("; ".join(problems))
        rows.sort(key=lambda r: r[0])        # stable: same date keeps the teacher's (text) order
        return [r[1] for r in rows]

    @staticmethod
    def _sentence_of(text: str, part: str) -> str:
        i = text.find(part)
        if i < 0:
            return ""
        a = max(text.rfind(".", 0, i), text.rfind("\n", 0, i)) + 1
        b = text.find(".", i + len(part))
        return text[a:b if b > 0 else len(text)]

    def validate(self, rec, target):
        p = []
        items = target["items"]
        mode = rec["parameters"].get("mode")
        if len(items) > int(rec["parameters"]["max_items"]):
            p.append("more than max_items items")
        if mode == "thesis" and len(items) != 1:
            p.append("thesis is one item")
        if mode == "timeline":
            try:
                keys = [_key_of_item(x) for x in items]
            except ValueError:
                return p + ["a timeline item without a date prefix"]
            if keys != sorted(keys):
                p.append("timeline not in date order")
        return p


def _key_of_item(item: str) -> tuple[int, int, int]:
    prefix = item.split(" – ", 1)[0]
    return _date_key(prefix)


SAMPLERS = [SentenceRun(), TitlePassage(), StructuredPassage()]
GENERATORS = [ExtractiveTeacher, TitleTeacher, StructuredTeacher]
