"""Extractive, title and structured summaries with a teacher (#34).

* sum.extractive: a contiguous run of 5-40 sentence spans of one document (opaque sentence ids,
  as the segmentation tasks use them). The teacher writes a short reference summary; the
  selection is then computed by code: a greedy oracle choosing the k sentences that maximize
  ROUGE-2 + chrF against the reference (ties: the earlier sentence), with a soft penalty for a
  sentence of chrF > 60 to an already selected one. The teacher never names sentence ids. The
  reference and the oracle score stay in the target for inspection and reuse with other k. The
  select-all edge case (k = the number of sentences) needs no teacher request.
* sum.title: a title, subtitle, annotation, abstract or lead of a passage, in a style. Gates:
  length by kind, one line and no final period for titles, no quotes, no label before the
  answer (unless the text uses that word). Capitalization against the source, digit groups not in
  the source and a copied first sentence are diagnostic notes.
* sum.structured: key facts, arguments, the thesis, or a timeline. Timeline items are built in
  code from the teacher's (date as written, normalized date, event) triples: the written date
  must occur in the text and its year in the normalized value; a numeric or named date is
  parsed by position (same day and month, a valid calendar date, the written precision kept);
  other forms keep the teacher's normalization with a diagnostic. Items are sorted by the
  normalized date and prefixed "YYYY – " or "D. M. YYYY – "; the events (quote, anchor, event)
  stay in the target. Other modes: at most max_items items (thesis at most one; arguments and
  thesis may be empty for a non-argumentative text), no new digit groups, no duplicates, no
  other script.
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


def oracle(sentences: dict[str, str], reference: str, k: int, redundancy: float = 60.0,
           penalty: float = 0.01) -> tuple[list[str], float]:
    """Greedy: add the sentence that most increases ROUGE-2 + chrF/100 of the selection (in
    document order) against the reference, minus a soft redundancy penalty (`penalty` per chrF
    point above `redundancy` to the most similar selected sentence: a surface overlap, not proof
    of semantic redundancy). Always returns min(k, n) ids, in document order, and the final score."""
    ids = list(sentences)
    chosen: list[str] = []
    best_score = 0.0
    while len(chosen) < min(k, len(ids)):
        best = None
        for i in ids:
            if i in chosen:
                continue
            sel = [x for x in ids if x in chosen or x == i]
            text = " ".join(sentences[x] for x in sel)
            overlap = max((chrf(sentences[i], sentences[j]) for j in chosen), default=0.0)
            score = rouge2(text, reference) + chrf(text, reference) / 100 - penalty * max(0.0, overlap - redundancy)
            if best is None or score > best[0] + 1e-9:
                best = (score, i)
        chosen.append(best[1])
        best_score = best[0]
    return [x for x in ids if x in chosen], best_score


class SentenceRun(Sampler):
    """A contiguous run of the document's sentence spans, 5-40 sentences (`n_sentences`), as
    {sentence id: text}. The run is chosen first, from all sentence spans, so no sentence in it
    is left out; a run with a sentence of more than `max_sentence_words` (100) words or across a
    paragraph break (a segmentation failure) is not used, and up to `tries` (4) other positions are
    tried. k is at most 30 % of the sentences, except the catalogue's select-all edge case
    (`select_all_share`, default 0.02): a run of exactly k sentences (k >= 2), all selected."""
    name = "sentence_run"
    version = "2"

    def make(self, ctx, task, spec, doc, stratum):
        text = doc["text"]
        spans = units.sentence_spans(text)
        p = ctx.parameters(task, spec, doc)
        k = int(p["k"])
        rng = ctx.rng(task["id"], "run", doc["id"])
        lo, hi = spec.get("n_sentences", [6, 25])
        select_all = k >= 2 and rng.random() < spec.get("select_all_share", 0.02)
        n = k if select_all else min(len(spans), rng.randint(lo, hi))
        if len(spans) < max(n, 1) or (not select_all and (n < lo or k > 0.3 * n)):
            return None
        longest = spec.get("max_sentence_words", 100)
        u = ctx.u(task["id"], "pos", doc["id"])
        for t in range(spec.get("tries", 4)):
            start = int(((u + t * 0.618) % 1.0) * (len(spans) - n + 1))
            run = spans[start:start + n]
            texts = [text[a:b] for a, b in run]
            if any(len(words(x)) > longest or not words(x) or re.search(r"\n\s*\n", x) for x in texts):
                continue
            n_words = sum(len(words(x)) for x in texts)
            if not select_all and not spec["length_words"][0] <= n_words <= spec["length_words"][1]:
                continue
            if len(set(texts)) != n or not ctx.text_ok(" ".join(texts), spec):
                continue
            ids = [item_id(doc["id"], a, b) for a, b in run]
            return make_instance(task_id=task["id"], parameters=p, input={"sentences": dict(zip(ids, texts))},
                                 sources=[source_ref(doc, sp, "main", f"sentences.{i}") for i, sp in zip(ids, run)],
                                 sampler=self.info(), seed=ctx.seed,
                                 strata={**stratum, "select_all": True} if select_all else stratum)
        return None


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
    version = "2"
    prompt_version = "ext-1"
    max_output_tokens = 400
    SUPPORTED = {"order": ("document_order",)}
    REQUIRED_PARAMS = ("k",)
    checks = ("the teacher's reference summary: no new digit groups, no other script, not longer than the text",
              "the selection is computed by code (greedy ROUGE-2 + chrF oracle against the reference, a soft "
              "penalty for chrF > 60 to a selected sentence), exactly k sentence ids in document order",
              "select-all edge case (k = the number of sentences): every id, without a teacher request")
    diagnostics = ("the oracle score (ROUGE-2 + chrF/100); the reference summary and the score are kept in the "
                   "target (`reference`, `oracle_score`) for inspection and reuse with other k",)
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
        self.note(f"diagnostic: oracle score {score:.3f}")
        return {"selected": selected, "reference": " ".join(ref.split()), "oracle_score": round(score, 4)}

    def requests(self, inst):
        if int(inst["parameters"]["k"]) >= len(inst["input"]["sentences"]):
            return {}                         # select-all: no teacher request
        return {"main": self.request(inst)}

    def combine(self, inst, values):
        if not values:
            self.note("no teacher request: k equals the number of sentences, every sentence is selected")
            return {"selected": list(inst["input"]["sentences"]), "reference": None, "oracle_score": None}
        return values["main"]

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


def _label_prefix(out: str, text: str) -> str | None:
    """A label before the answer ("Nadpis: ...", "Anotace: ..."), unless the text itself uses
    that word (a legitimate title about headings or annotations)."""
    m = _PREAMBLE.match(out)
    if not m:
        return None
    word = m.group(1).lower()
    return None if word[:5] in text.lower() else m.group(0)


def title_problems(out: str, text: str, kind: str) -> list[str]:
    """Gates: the explicit kind, length and shape of the answer."""
    p = []
    n = len(words(out))
    if not words(out):
        return ["an empty answer"]
    if kind in WORD_LIMIT:
        if "\n" in out:
            p.append("a title is one line")
        if n > WORD_LIMIT[kind]:
            p.append(f"{n} words; at most {WORD_LIMIT[kind]}")
        if out.rstrip().endswith("."):
            p.append("no final period in a title")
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
    label = _label_prefix(out, text)
    if label:
        p.append(f"no label ({label!r}) before the answer")
    if foreign_letters(out, text):
        p.append(f"letters of another script ({''.join(foreign_letters(out, text))}): write Czech words only")
    return p


def title_diagnostics(out: str, text: str, kind: str) -> list[str]:
    """Style proxies, recorded as notes: capitalization against the source's surface forms (an
    inflected name or a sentence-initial word can differ legitimately), digit groups not in the
    text (numbers can be spelled out or reformatted), a copied first sentence (a concise source
    sentence can be a valid title or summary), and capitalized words not in the text."""
    d = []
    if kind in WORD_LIMIT:
        text_words = set(words(text))
        lower_text = {w.lower() for w in text_words}
        for w in words(out)[1:]:
            if w[:1].isupper() and not w.isupper() and w not in text_words and w.lower() in lower_text:
                d.append(f"{w!r} capitalized, lower case in the text")
                break
            if w[:1].islower() and w not in text_words and w.capitalize() in text_words:
                d.append(f"{w!r} lower case, capitalized in the text")
                break
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    if out.strip().rstrip(".") == first.strip().rstrip("."):
        d.append("the first sentence of the text")
    nd = new_digits(out, text)
    if nd:
        d.append(f"digit groups not in the text: {', '.join(nd)}")
    caps = _unknown_caps(out, text)
    if caps:
        d.append(f"capitalized words not in the text: {', '.join(caps)}")
    return d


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
    version = "4"
    prompt_version = "title-2"
    max_output_tokens = 300
    SUPPORTED = {"kind": tuple(KIND_EN), "style": tuple(STYLE_EN)}
    checks = ("length by kind (title <= 12 words, subtitle <= 20 words, one line, no final period, not all "
              "capitals; annotation 1-2 and abstract / lead 2-5 sentences)",
              "no quotation marks around the answer, no label before it (unless the text uses that word), no "
              "letters of another script")
    diagnostics = ("notes: capitalization differing from the text, digit groups not in the text, the first "
                   "sentence copied, capitalized words not in the text",)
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
        for d in title_diagnostics(out, inst["input"]["text"], kind):
            self.note("diagnostic: " + d)
        return {"text": out}

    def validate(self, rec, target):
        return title_problems(target["text"], rec["input"]["text"], rec["parameters"].get("kind", "title"))


# ============================================================================ sum.structured

MODE_EN = {"key_facts": "the key facts of the text: one fact per item, a short sentence each, in the order of "
                        "importance",
           "arguments": "the author's main arguments, in the order of the text: one argument per item, a short "
                        "sentence each, as the author argues it (not your opinion of it)",
           "thesis": "the author's main claim (thesis) in exactly one sentence"}
NONE_EN = {"arguments": "If the text does not argue for anything (e.g. it only narrates or describes), answer "
                        "{\"items\": []}.",
           "thesis": "If the text has no thesis (it only narrates or describes), answer {\"items\": []}.",
           "key_facts": ""}
STRUCTURED_PROMPT = """From the Czech text below, write {mode}. At most {max_items} items.
Write in Czech, in contemporary language, also when the text is historical. Use only what the
text says: no facts, names or numbers that it does not contain. Items must not repeat each other.
{none}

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
    """generic_text. Cues enrich the sampling, they do not decide admissibility: mode timeline
    prefers passages with at least two distinct years, but `sparse_share` (0.15) of its instances
    take passages with fewer (no-date and one-date cases: an empty or short timeline); arguments /
    thesis prefer argumentative passages (`argumentative`), but `plain_share` (0.15) take other
    passages of an argumentative genre, where an empty answer (no thesis / no arguments) is
    allowed. With `timeline_fallback` in the spec, a passage unsuitable for the drawn arguments /
    thesis but with two distinct years gives a timeline instead of no instance."""
    name = "structured_passage"
    version = "3"
    ARGUMENT_GENRES = ("administrative", "periodical", "nonfiction", "scientific")

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        mode = inst["parameters"].get("mode")
        text = inst["input"]["text"]
        u = ctx.u(task["id"], "cue", doc["id"])
        cue = None
        p = dict(inst["parameters"])
        if (spec.get("timeline_fallback") and mode in ("arguments", "thesis")
                and not argumentative(text, doc.get("genre")) and len(set(_YEAR.findall(text))) >= 2):
            mode = p["mode"] = "timeline"
        if mode == "timeline":
            cue = "dated" if len(set(_YEAR.findall(text))) >= 2 else "sparse"
            if cue == "sparse" and u >= spec.get("sparse_share", 0.15):
                return None
        if mode in ("arguments", "thesis"):
            if doc.get("genre") not in self.ARGUMENT_GENRES:
                return None
            cue = "argumentative" if argumentative(text, doc.get("genre")) else "plain"
            if cue == "plain" and u >= spec.get("plain_share", 0.15):
                return None
        if mode == "thesis":
            p["max_items"] = 1
        return make_instance(task_id=task["id"], parameters=p, input=inst["input"], sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "cue": cue} if cue else stratum)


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


_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})\.\s*(\d{1,2})\.")
_ROMAN_DATE = re.compile(r"(?<!\d)(\d{1,2})\.\s*(XII|XI|IX|X|VIII|VII|VI|IV|V|III|II|I)\.")
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12}
_DAY_NAMED = re.compile(r"(?<!\d)(\d{1,2})\.\s*([^\W\d_]+)")


def _month_of(word: str) -> int | None:
    low = word.lower()
    return next((m for stem, m in MONTHS if low.startswith(stem)), None)


def written_date(date_text: str) -> tuple[int | None, int | None, bool]:
    """(day, month, parsed) of a date as written: a numeric "D. M." (also a Roman month,
    "16. XI.") by position, a day before a
    month name, or a month name alone; (None, None, True) for a year alone; parsed is False for
    another form (a feast day, a relative date, "počátkem ..."), whose normalization stays the
    teacher's (silver, with a diagnostic)."""
    m = _NUMERIC_DATE.search(date_text)
    if m:
        return int(m.group(1)), int(m.group(2)), True
    m = _ROMAN_DATE.search(date_text)
    if m:
        return int(m.group(1)), _ROMAN[m.group(2)], True
    for m in _DAY_NAMED.finditer(date_text):
        mo = _month_of(m.group(2))
        if mo:
            return int(m.group(1)), mo, True
    named = [mo for w in re.findall(r"[^\W\d_]+", date_text) if (mo := _month_of(w)) and len(w) >= 3]
    if named:
        return None, named[0], True
    rest = re.sub(r"(?<!\d)\d{3,4}(?!\d)", "", date_text)
    plain = not re.search(r"\d", rest) and not re.search(r"[^\W\d_]{3,}", re.sub(
        r"\b(roku|rok|roce|r|léta|létě|v|ve|od|do|a|až|z|ze|kolem|asi|okolo|po|před)\b", "", rest, flags=re.I))
    return None, None, plain


def _date_problem(date_text: str, y: int, mo: int, day: int) -> tuple[str | None, str | None]:
    """(problem, diagnostic) of a normalized date against the date as written: the day and month
    in position, a valid calendar date, the written precision kept (a written day and month give
    D. M. YYYY, else the year only: no invented day or month)."""
    import datetime
    if day or mo:
        try:
            datetime.date(y, mo, day)
        except ValueError:
            return f"{day}. {mo}. {y} is not a calendar date", None
    wd, wm, parsed = written_date(date_text)
    if not parsed:
        return None, f"date {date_text!r} normalized by the teacher as {day or ''}{'. ' if day else ''}" \
                     f"{mo or ''}{'. ' if mo else ''}{y}"
    if wd is not None and wm is not None:
        if (day, mo) == (0, 0):
            return f"the text gives the day and month ({wd}. {wm}.): use D. M. YYYY", None
        if (day, mo) != (wd, wm):
            return f"day {day} and month {mo}, but the text writes {wd}. {wm}.", None
        return None, None
    if day or mo:
        return "the text gives no day" + (" and month" if wm is None else "") + ": use the year only", None
    return None, None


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
    version = "4"
    prompt_version = "struct-3"
    max_output_tokens = 900
    REQUIRED_PARAMS = ("max_items",)
    SUPPORTED = {"mode": ("key_facts", "arguments", "thesis", "timeline")}
    checks = ("at most max_items items (thesis exactly one), distinct after case folding, one line each, no "
              "digit groups that the text does not contain, no letters of another script",
              "timeline: each date as written occurs in the text, its year is the year of the normalized date "
              "(YYYY or D. M. YYYY); a numeric or named date is parsed by position: the same day and month, a "
              "valid calendar date, the written precision kept (no invented day or month); items sorted by the "
              "normalized date in code and prefixed 'date – '; the events (date quote, anchor, event) kept in "
              "the target",
              "arguments / thesis: an empty answer is allowed (no arguments / no thesis)")
    diagnostics = ("capitalized words of the items that do not occur in the text (a note)",
                   "timeline dates in another form (a feast day, 'počátkem roku') normalized by the teacher (a note)")
    limitations = ("faithfulness, coverage and the choice of facts or arguments are the teacher's (no judge)",
                   "timeline dates are matched as written; relative dates ('o rok později') are not resolved")

    def prompt_template(self):
        return STRUCTURED_PROMPT + TIMELINE_PROMPT + repr(MODE_EN) + repr(NONE_EN)

    def request(self, inst):
        p = inst["parameters"]
        mode = p.get("mode", "key_facts")
        if mode == "timeline":
            prompt = fill(TIMELINE_PROMPT, max_items=p["max_items"], text=inst["input"]["text"])
        else:
            prompt = fill(STRUCTURED_PROMPT, mode=MODE_EN[mode], max_items=p["max_items"], none=NONE_EN[mode],
                          text=inst["input"]["text"])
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
            if not items and mode == "key_facts":
                raise Reject("no items")
        problems = []
        k = int(p["max_items"])
        if mode == "thesis" and len(items) > 1:
            problems.append("the thesis is exactly one item (or none when the text argues nothing)")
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
        out = {"items": items, "ordered": mode in ("timeline", "arguments")}
        if mode == "timeline":
            out["events"] = self._events         # date quote, its anchor and the event, for inspection
        return out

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
            if day and not mo:
                problems.append(f"date {norm!r} has a day without a month")
                continue
            if str(y) not in dt and str(y) not in self._sentence_of(text, dt):
                problems.append(f"the year {y} is neither in {dt!r} nor in its sentence")
                continue
            bad, diag = _date_problem(dt, y, mo, day)
            if bad:
                problems.append(f"date {norm!r} does not match {dt!r}: {bad}")
                continue
            if diag:
                self.note("diagnostic: " + diag)
            if not ev or _YEAR.search(ev) and str(y) in ev:
                problems.append(f"event {ev!r} is empty or repeats the date")
                continue
            a = text.find(dt)
            anchor = {"start": a, "end": a + len(dt)} if a >= 0 else {}
            rows.append(((y, mo, day), f"{_fmt_date(norm)} – {ev}",
                         {"date_text": dt, **anchor, "date": _fmt_date(norm), "event": ev}))
        if problems:
            raise Reject("; ".join(problems))
        rows.sort(key=lambda r: r[0])        # stable: same date keeps the teacher's (text) order
        self._events = [r[2] for r in rows]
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
        if mode == "thesis" and len(items) > 1:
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
