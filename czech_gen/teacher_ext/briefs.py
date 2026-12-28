"""Teacher-written briefs for human texts (#141): gen.brief_for_text -> gen.text_from_brief_teacher.

gen.text_from_brief (#140, det/writing.py) takes its briefs from the document itself (a headline,
an entry title, a section heading), which are thin assignments. Here a teacher reads a clean human
text and writes the brief it could have been commissioned with; **the target stays the human
text, verbatim**. The teacher writes only the prompt, never the answer.

Two stages, as rw.expand_notes (notes.py) reuses ext.atomic_claims:

* gen.brief_for_text (`brief_source` -> `brief_teacher`): the document selection and target spans
  of gen.text_from_brief (`BriefFromDocument.select`: Wikipedia leads and sections, BUT-LCC news
  and web, the corpus quality band) plus Wikisource prose (`prose_work`: the opening prose
  paragraphs of a pre-1945 story, essay, letter or speech, only with the instruction and
  constraints styles). The instance input is the text (and its title / section heading as
  context); the teacher writes the brief in the requested `brief_style` and `detail`. These
  records are intermediate annotations: they are not presented as a student task.
* gen.text_from_brief_teacher (`brief_from_record` -> `brief_original`): the brief as the input
  (`brief` for instruction / constraints, shown as the instruction itself; `points`, `outline`
  as list lines; `summary` as a labelled input), the human text as the target, read from the
  upstream record (no teacher call).

Gates in code (brief_teacher; a rejected answer is retried with the problems as feedback):
* copying: no word 8-gram shared with the text; at most MAX_C4 of the brief's content-word
  4-grams (words of 4+ letters, in sequence) occur in the text;
* grounding: every digit group occurs in the text; every capitalised word that does not start a
  sentence or an item occurs in the text, title or heading by stem (gen.data_to_text's
  `_stem_match`);
* length per style and detail (words; items for key_points / outline; sentences for summary),
  and at most MAX_RATIO of the text's words (a brief is not a version of the text);
* no meta reference to a source ("v textu", "výše uvedený článek", "autor textu", ...), no length
  requirement (the length clause is computed from the target in code and added by the presenter),
  no markup or braces;
* instruction / constraints are requests (a writing verb or "potřebuji", "chci"); a summary and
  the list items are not (no sentence or item opens with an imperative), and a summary states the
  content instead of labelling the topic ("Popis …");
* Czech: no letters outside the Czech alphabet that the text does not have, no other script, no
  English function words.

Restricted sources: the run config's `redistribution: [allowed]` keeps restricted documents out of
a hosted teacher (czech_gen.policy; a run with a hosted profile is refused without it).
"""

from __future__ import annotations

import re

from czech_bench.text import words

from .. import units
from ..answers import parse_json
from ..det.writing import (BriefFromDocument, LENGTH_CLASSES, balanced, length_class, lines, prose_runs, quality_ok,
                           take_length)
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..rag.common import FromRecord
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..target_spans import avoided
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters
from .generate import _stem_match, non_czech_letters

STYLES = ("key_points", "instruction", "outline", "summary", "constraints")
DETAILS = ("low", "medium", "high")
LIST_STYLES = ("key_points", "outline")
# the input field of the student task per style
FIELD_OF_STYLE = {"instruction": "brief", "constraints": "brief", "key_points": "points", "outline": "outline",
                  "summary": "summary"}
# styles a source can have: Wikisource works only as requests (their period language is described
# in the brief); a list of points of a 19th-century story asks for content, not its style
SOURCE_STYLES = {"wikisource": ("instruction", "constraints")}
# grounded: a factual text (news, encyclopedia, web, a Wikisource essay, speech or history), whose
# facts a writer cannot invent; open: a literary work (Wikisource fiction), where an invented detail
# is part of the task (#141). The pilot found Wikisource nonfiction (histories, biographies) to be as
# factual as an encyclopedia section.
def grounding_of(text_type: str, genre: str | None = None) -> str:
    return "open" if text_type == "prose_work" and genre == "fiction" else "grounded"

# brief length in words (lo, hi) per style and detail
BRIEF_WORDS = {
    "instruction": {"low": (6, 30), "medium": (12, 45), "high": (20, 70)},
    "constraints": {"low": (12, 50), "medium": (20, 70), "high": (30, 95)},
    "summary": {"low": (8, 30), "medium": (15, 50), "high": (25, 80)},
    "key_points": {"low": (6, 40), "medium": (12, 70), "high": (25, 110)},
    "outline": {"low": (4, 40), "medium": (10, 70), "high": (25, 110)},
}
ITEMS = {"key_points": {"low": (3, 4), "medium": (3, 6), "high": (5, 8)},
         "outline": {"low": (2, 5), "medium": (2, 7), "high": (3, 8)}}
SUMMARY_SENTENCES = {"low": (1, 1), "medium": (1, 2), "high": (2, 3)}
REQUEST_SENTENCES = {"low": (1, 2), "medium": (1, 3), "high": (1, 4)}
MAX_ITEM_WORDS = {"low": 10, "medium": 16, "high": 25}
DETAIL_MIN_WORDS = {"high": 80}                           # text words a detail needs
MAX_RATIO = {"low": 0.35, "medium": 0.45, "high": 0.55}   # brief words / text words
MAX_C4 = 0.2                                              # shared content-word 4-grams / the brief's
MAX_LOW_SHARE = 0.25                                      # the configured weight of detail low, at most
LOW_MAX_FACTS = 4             # a grounded text gets a low-detail brief only with at most this many facts
# a grounded brief must name this share of the text's facts (names, numbers), unless at most FREE_FACTS
# facts are left to the writer (#141 pilot: high p25 0.75, medium p25 0.31 before the gate)
MIN_FACT_COVER = {"medium": 0.4, "high": 0.6}
FREE_FACTS = {"medium": 3, "high": 2}
MAX_INVERSIONS = 1 / 3        # inverted item pairs / compared pairs of a list brief (3 or more pairs)
NGRAM = 8                                                 # no shared word n-gram of this length

META = re.compile(
    r"\b(?:(?:výše|níže)\s+(?:uveden|zmíněn|popsan)\w*|(?:text|článe?k\w*|dokument\w*|úryv\w*|pasáž\w*)\s+(?:výše|níže)|"
    r"(?:tento|tohoto|tomto|tomuto|daný|daného|daném|původní\w*|zdrojov\w*|předložen\w*|uveden\w*|následující\w*)\s+"
    r"(?:text\w*|článe?k\w*|dokument\w*|úryv\w*|pasáž\w*)|"
    r"(?:v|ve|z|ze|podle)\s+(?:textu|článku|dokumentu|úryvku|pasáže|předlohy|originálu)|"
    r"autor\w*\s+(?:textu|článku|úryvku)|zdrojov\w*\s+text\w*)\b", re.I)
LENGTH_REQ = re.compile(
    r"\b(?:\d+|jedn\w*|dv\w*|tř[ie]\w*|čtyř\w*|pět\w*|šest\w*|sedm\w*|osm\w*|devět\w*|deset\w*|několik\w*|pár)\s+"
    r"(?:slov(?:o|a|ech|y|ům)?|vět(?:a|y|u|ou|ách|ami|ám)?|odstav\w*|znak\w*|stran(?:a|y|u|ách|ami)?|řád(?:e)?k\w*)\b|"
    r"\brozsah(?:u|em)?\s*(?::|textu|článku|asi|zhruba|nejvýše|maximálně|do|kolem|přibližně)|"
    r"\bdélk\w*\s+(?:textu|článku|zhruba|asi|do|kolem)\b|"
    r"\b(?:krátk\w*|dlouh\w*|delší\w*|kratší\w*|stručn\w*)\s+(?:text|článek|zprávu|odstavec|pojednání)\w*\s+(?:o\s+)?(?:\d+|do)\b",
    re.I)
REQUEST = re.compile(r"\b(?:napiš|sepiš|vytvoř|připrav|zpracuj|popiš|vylič|shrň|vypravuj|převyprávěj|sestav|slož|"
                     r"navrhni|navrhn[ěe]te)(?:te)?\b|\b(?:potřebuj(?:i|u|eme)|chci|chceme|chtěl[a]?\s+bych|"
                     r"chtěli\s+bychom|rád[a]?\s+bych|prosím|mohl[a]?\s+bys(?:te)?)\b", re.I)
# an imperative that makes a list item or a summary an instruction ("Popište …", "Zmiň …")
IMPERATIVE = re.compile(r"^\W*(?:napiš|popiš|uveď|zmiň|vysvětli|doplň|shrň|zaměř|přidej|vytvoř|představ|"
                        r"charakterizuj|rozveď|definuj|připomeň|vylič|nastiň|sepiš)(?:te)?\b", re.I)
# a summary that labels its topic instead of stating the content ("Stručný popis filmu X …")
SUMMARY_LABEL = re.compile(r"^\W*(?:\w+(?:ý|á|é|í)\s+){0,2}(?:popis|přehled|charakteristik\w*|shrnutí|zpráv\w*|seznam|výčet|profil|"
                           r"informace|představení|úvod|souhrn|text|článek|pojednání)\b", re.I)
ENGLISH = re.compile(r"\b(?:the|and|of|with|write|text|article|about|for|this|that|should|must|is|are)\b")
CZECH_ONLY_EN = {"text"}                    # also a Czech word; counted only with other English words
PERIOD_STYLE = re.compile(r"\b\d{1,2}\.\s*(?:a\s+\d{1,2}\.\s*)?stolet\w*")
TEXT_TYPE_EN = {
    "news_article": "a news article (headline: „{title}“)",
    "encyclopedia_lead": "the opening (lead) of the encyclopedia entry „{title}“",
    "encyclopedia_section": "the section „{section}“ of the encyclopedia entry „{title}“ (only this section, "
                            "not the whole entry)",
    "web_article": "a web article (page title: „{title}“)",
    "prose_work": "the opening of an older Czech prose work „{title}“ (a story, essay, letter or speech; "
                  "a transcription in period language)",
}


# ----------------------------------------------------------------------------- stage 1: sampler

def prose_work_span(doc: dict, want: str) -> tuple[str, tuple[int, int]] | None:
    """(length class, span) of the opening prose paragraphs of a Wikisource work: the first run of
    prose paragraphs, every one of at least 10 words and on average 20 or more (verse lines are
    short and end a run), of the wanted length class or the largest reachable below it."""
    text = doc["text"]
    for run in prose_runs(text, lines(text)):
        n = [len(words(text[a:b])) for a, b in run]
        if min(n) < 10 or sum(n) / len(n) < 20:
            continue
        got = take_length(text, run, want)
        if got is None:
            return None
        return got[1], (run[0][0], got[0])
    return None


def work_title(doc: dict) -> str | None:
    """The work's title: the last part of a Wikisource subpage path, without a disambiguator."""
    t = (doc.get("title") or "").strip().rsplit("/", 1)[-1]
    t = re.sub(r"\s*\([^)]*\)$", "", t).strip()
    return t if t and len(words(t)) <= 12 and not re.fullmatch(r"[\d\W]+", t) else None


class BriefSource(BriefFromDocument):
    """A human text for which the teacher writes a brief: the spans of gen.text_from_brief, plus
    Wikisource prose works (see the module docstring)."""
    name = "brief_source"
    version = "2"            # 2: grounding, low detail only for fact-sparse grounded texts, avoid_targets
    SUPPORTED = {"text_type": ("news_article", "encyclopedia_lead", "encyclopedia_section", "web_article",
                               "prose_work"),
                 "length": tuple(LENGTH_CLASSES), "brief_style": STYLES, "detail": DETAILS,
                 "grounding": ("grounded", "open")}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if "grounding" in (spec.get("parameters") or {}):
            raise SpecError(f"{task['id']}: grounding follows from the text type, it is not configured")
        w = _choice_weights(spec, "detail", DETAILS)
        if w.get("low", 0) > MAX_LOW_SHARE * sum(w.values()):
            raise SpecError(f"{task['id']}: low detail weighs {w['low'] / sum(w.values()):.0%} of the details; grounded "
                            f"low-detail briefs must stay a minority (at most {MAX_LOW_SHARE:.0%})")
        if "redistribution" in spec:
            raise SpecError(f"{task['id']}: redistribution is a run setting (czech_gen.policy), not a task one")

    def _prose_work(self, ctx, task, spec, doc):
        if doc.get("text_origin") != "transcription" or doc.get("genre") not in ("fiction", "nonfiction") or \
                doc.get("period") not in ("1850-1899", "1900-1944", "before-1850"):
            return None
        title = work_title(doc)
        if title is None:
            return None
        want = ctx.rng(task["id"], "brief", doc["id"]).choice(list(LENGTH_CLASSES))
        got = prose_work_span(doc, want)
        if got is None:
            return None
        cls, span = got
        if not balanced(doc["text"][span[0]:span[1]]) or avoided(spec, doc["id"], span) or \
                not quality_ok(spec, doc, [span], ctx):
            return None
        return "prose_work", "title", cls, {"title": title}, span

    def make(self, ctx, task, spec, doc, stratum):
        made = self._prose_work(ctx, task, spec, doc) if doc["source"] == "wikisource" else \
            self.select(ctx, task, spec, doc)
        if made is None:
            return None
        kind, _, cls, fields, span = made
        params = self.params(ctx, task, spec, doc, text_type=kind, length=cls,
                             grounding=grounding_of(kind, doc.get("genre")))
        if params is None:
            return None
        n = len(words(doc["text"][span[0]:span[1]]))
        if n < DETAIL_MIN_WORDS.get(params.get("detail"), 0):
            # a short text has few facts: a high-detail brief would restate it. Drawn again among
            # the configured details the text allows (never a value the spec does not configure)
            w = _choice_weights(spec, "detail", DETAILS)
            opts = [d for d in DETAILS if d in w and n >= DETAIL_MIN_WORDS.get(d, 0)]
            if not opts:
                return None
            params["detail"] = ctx.rng(task["id"], "detail", doc["id"]).choices(opts, [w[d] for d in opts])[0]
        if params.get("grounding") == "grounded" and params.get("detail") == "low" and \
                len(text_facts(doc["text"][span[0]:span[1]])) > LOW_MAX_FACTS:
            # a factual text with many specific facts: a low-detail brief would leave them all to the
            # writer (the student learns to invent names and numbers). Drawn again among the other
            # configured details (#141 pilot); after the short-text redraw, which can draw low
            w = _choice_weights(spec, "detail", DETAILS)
            opts = [d for d in DETAILS if d in w and d != "low" and n >= DETAIL_MIN_WORDS.get(d, 0)]
            if not opts:
                return None
            params["detail"] = ctx.rng(task["id"], "detail_facts", doc["id"]).choices(opts, [w[d] for d in opts])[0]
        allowed = SOURCE_STYLES.get(doc["source"])
        if allowed and params.get("brief_style") not in allowed:
            w = _choice_weights(spec, "brief_style", STYLES)
            opts = [s for s in allowed if s in w]
            if not opts:
                return None
            params["brief_style"] = ctx.rng(task["id"], "style", doc["id"]).choices(opts, [w[s] for s in opts])[0]
        inp = {"text": doc["text"][span[0]:span[1]]}
        sources, derived = [source_ref(doc, span, "main", "text")], []
        for name, value in fields.items():
            if isinstance(value, tuple):                      # the headline line, a section heading
                inp[name] = doc["text"][value[0]:value[1]]
                sources.append(source_ref(doc, value, "context", name))
            else:                                             # the catalogue title
                inp[name] = value
                derived.append({"field": name, "kind": "generated", "generator": "document_title",
                                "generator_version": "1", "method": "deterministic", "from": ["text"],
                                "rule": "the document's catalogue title" +
                                        (", without the site name or the subpage path"
                                         if value != (doc.get("title") or "").strip() else "")})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "text_type": kind, "style_detail": f"{params.get('brief_style')}/"
                                                                                  f"{params.get('detail')}"})


def _choice_weights(spec: dict, name: str, values: tuple) -> dict:
    v = (spec.get("parameters") or {}).get(name)
    if isinstance(v, dict) and "choice" in v:
        return {str(k): float(w) for k, w in v["choice"].items()}
    return {str(v): 1.0} if v is not None else {x: 1.0 for x in values}


# ----------------------------------------------------------------------------- stage 1: teacher

BRIEF_PROMPT = """Below is a Czech text: {kind}. Write in Czech the brief (zadání) that a person could have given to
a writer, so that this very text is a good answer to it. The writer will never see the text: only
your brief (and, separately, the required length).

TEXT:
<<<
{text}
>>>

Brief style: {style}
Level of detail: {detail}

Rules:
- Write natural, contemporary Czech, as the person commissioning the text would.{address}
- The text does not exist yet when the brief is written: never refer to it, to a source, an
  original or its author ("v textu", "výše uvedený článek", "podle předlohy", "autor textu").
- Do not copy sentences or phrases from the text: name the facts in your own words. Never reuse a
  run of more than four consecutive words of the text (names and titles excepted).
- Include only what the text supports, nothing it does not say. Names, numbers and dates may be
  included where the writer needs them; write them exactly as the text does (numbers as digits
  if the text has digits).
- Do not state any length (number of words, sentences or paragraphs, "rozsah"): it is added
  separately.
- The brief must be clearly shorter than the text: {min_words} to {max_words} words in total. It is an
  assignment, not a rewrite.
- Every point, part or statement of the brief must be something the text really contains: the
  writer will be judged by whether the text fulfils the brief.
{grounding_rule}{style_rules}
JSON: {json}"""
GROUNDED_EN = {
    "low": "- This is a factual text. At this level of detail the brief names only the subject; do not add facts, "
           "and do not ask for specific data the brief does not give (no \"uveď konkrétní data / jména / "
           "čísla\"): the writer could only invent them.\n",
    "medium": "- This is a factual text: the writer cannot invent its facts. Name the main facts the text is built on "
              "(who, what, where, when, key numbers), so that most of the text follows from the brief.\n",
    "high": "- This is a factual text: the writer cannot invent its facts. Name nearly all specific facts of the text "
            "(names, places, dates, numbers, key claims), so that the text adds only wording and connections.\n",
}
OPEN_EN = ("- This is a literary text: the brief asks for a piece of writing (its kind, subject, situation, mood "
           "and form); the writer will invent the details.\n")
ADDRESS_EN = (' Address the writer in the second person singular, and vary the request as different people '
              'would ("Napiš …", "Potřebuji …", "Připrav …", "Sepiš …", "Chtěl bych …").')
STYLE_EN = {
    "key_points": "a list of {n} points the text must cover, in the text's order; each point a short noun phrase "
                  "or clause (at most {item_words} words), not a full rewritten sentence of the text and not an "
                  "instruction (no \"Popište\", \"Uveďte\").",
    "instruction": "one to {max_s} sentences of request: what kind of text to write ({genre}), about what, and for "
                   "whom or for what purpose, e.g. \"Napiš pro místní zpravodaj krátkou zprávu o …\".",
    "outline": "a plan of the text: one item per paragraph or part, in order ({n} items); each item "
               "a heading{outline_detail}, at most {item_words} words, not an instruction (no \"Popište\").",
    "summary": "an abstract of the content in {sents}: statements of what the text says, in the indicative "
               "(e.g. \"Obec X leží … Je známá …\"), as a neutral summary. Not an instruction (no \"Napiš\", "
               "\"Popiš\") and not a label of the topic (not \"Popis …\", \"Přehled …\").",
    "constraints": "a request (what kind of text, {genre}, about what, for whom) followed by two or three "
                   "explicit requirements on its form that are specific to this text and that it actually meets: "
                   "e.g. its register and tone (matter-of-fact, technical with terms, lively, solemn, humorous, "
                   "older literary language), its perspective or form of narration, whether it has dialogue or "
                   "quotations, dates and numbers, original titles in brackets, whether it addresses the reader, "
                   "or something it avoids. Pick what distinguishes this text; do not use a fixed formula such "
                   "as \"bez seznamů a první osoby\" unless it really matters. Every requirement must hold for "
                   "the text: ask for dialogue, quotations, the first person, addressing the reader, questions "
                   "or numbers only if the text has them, and exclude one only if the text has none. At most "
                   "{max_s} sentences.",
}
DETAIL_EN = {
    "low": "low: name only the topic, the kind of text and its purpose or reader; no specific facts beyond the "
           "main subject (no numbers, dates or further names). The writer will have to supply the details.",
    "medium": "medium: the topic and the main points, with a few specific facts (a name, a date, a number) "
              "where they matter.",
    "high": "high: most facts of the text that a writer could not invent (names, numbers, dates, key claims), "
            "still as an assignment and in your own words, not as a retelling.",
}
GENRE_EN = {"news_article": "a news article", "encyclopedia_lead": "the opening of an encyclopedia entry",
            "encyclopedia_section": "one section of an encyclopedia entry (say which entry and which aspect)",
            "web_article": "a web article (blog post, guide, product or service text, as the text is)",
            "prose_work": "a prose work of the kind the text is (story, fable, essay, letter, speech) in the "
                          "older language of its period"}
LIST_JSON = '{"body": ["…", "…"]}'
TEXT_JSON = '{"zadani": "…"}'


def render_brief(style: str, body) -> str:
    """The brief as it is stored and shown: list styles as "- " lines (outline numbered)."""
    if style == "key_points":
        return "\n".join(f"- {x}" for x in body)
    if style == "outline":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(body, 1))
    return body


def brief_items(style: str, brief: str) -> list[str]:
    """The items of a list brief (inverse of render_brief)."""
    out = []
    for i, ln in enumerate(brief.split("\n"), 1):
        prefix = "- " if style == "key_points" else f"{i}. "
        if not ln.startswith(prefix):
            raise ValueError(f"line {i} of a {style} brief does not start with {prefix!r}")
        out.append(ln[len(prefix):])
    return out


def _wseq(s: str) -> list[str]:
    return [w.lower() for w in words(s)]


def shared_ngram(brief: str, text: str, n: int = NGRAM) -> str | None:
    """A word n-gram of the brief that the text has (lower-cased), or None."""
    b, t = _wseq(brief), _wseq(text)
    have = {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    for i in range(len(b) - n + 1):
        if tuple(b[i:i + n]) in have:
            return " ".join(b[i:i + n])
    return None


def _content_seq(s: str) -> list[str]:
    return [w.lower() for w in words(s) if len(w) >= 4 and not w.isdigit()]


def content4_share(brief: str, text: str) -> float:
    """Share of the brief's content-word 4-grams (words of 4+ letters in sequence) that the text
    has; 0 for a brief with fewer than four content words."""
    b, t = _content_seq(brief), _content_seq(text)
    grams = [tuple(b[i:i + 4]) for i in range(len(b) - 3)]
    if not grams:
        return 0.0
    have = {tuple(t[i:i + 4]) for i in range(len(t) - 3)}
    return sum(g in have for g in grams) / len(grams)


def _units(style: str, brief: str) -> list[str]:
    """Sentences of a text brief; items of a list brief (an item may hold several sentences)."""
    if style in LIST_STYLES:
        return [s for it in brief_items(style, brief) for s in re.split(r"(?<=[.!?…])\s+", it) if s]
    return [brief[a:b] for a, b in units.sentence_spans(brief)]


def ungrounded(style: str, brief: str, text: str, context: str) -> list[str]:
    """Numbers and capitalised names of the brief that the text (or its title / heading) does not
    contain: digit groups exactly, words by stem; the first word of a sentence or item is not
    checked."""
    nums = set(re.findall(r"\d+", text + " " + context))
    sents = _units(style, brief)                      # without the list markers ("1. ")
    out = [f"number {n}" for n in dict.fromkeys(re.findall(r"\d+", " ".join(sents))) if n not in nums]
    have = words(text + " " + context)
    for s in sents:
        for w in words(s)[1:]:
            if len(w) == 1:                                # an initial (W. R. Hearst)
                continue
            if w[:1].isupper() and not w.isdigit() and w not in have and not name_match(w, have):
                out.append(f"name {w}")
    return list(dict.fromkeys(out))


def name_match(w: str, have: list[str]) -> bool:
    """A name of the brief is in the text by stem (gen.data_to_text's rule); a short name (up to 4
    letters) may change its last letter (Eco / Eca, Ota / Oty)."""
    if _stem_match(w, have):
        return True
    if len(w) <= 4 and not w.isupper():
        stem = w[:-1].lower()
        return any(o.lower().startswith(stem) and abs(len(o) - len(w)) <= 2 for o in have)
    return False


def english_words(brief: str, text: str = "") -> list[str]:
    """English function words of the brief that the text does not have (an English title of the
    text, "Black and Blue", is not English writing)."""
    have = {w.lower() for w in words(text)}
    found = [w for w in ENGLISH.findall(brief.lower()) if w not in have]
    return found if len([w for w in found if w not in CZECH_ONLY_EN]) >= 2 else []


# ----------------------------------------------------------------------------- fulfilment checks
# Whether the human text fulfils the brief cannot be proved in code; these checks catch the cases
# the trial found (#141): a point or outline item the text does not cover, an outline out of the
# text's order, a constraint on form the text does not meet, and (for grounded briefs) a brief
# that leaves most of the text's specific facts to the writer.

# words of the brief that say what to write, not what about (not anchored in the text)
FRAME_WORDS = {
    "napiš", "napište", "sepiš", "vytvoř", "připrav", "zpracuj", "popiš", "popište", "potřebuji", "potřebuju",
    "chtěl", "chtěla", "bych", "prosím", "článek", "článku", "text", "textu", "zprávu", "zpráva", "pojednání",
    "heslo", "hesla", "oddíl", "oddílu", "úvod", "úvodní", "encyklopedie", "encyklopedického", "encyklopedické",
    "encyklopedii", "čtenáře", "čtenáři", "čtenářům", "čtenářů", "webový", "webové", "stránky", "stránku",
    "který", "která", "které", "kteří", "jejich", "jeho", "také", "který", "kterou", "kterým", "o", "pro",
    "věcně", "věcný", "věcným", "srozumitelně", "stručně", "zajímavě", "poutavě", "tónem", "stylem", "styl",
    "jazykem", "formou", "zmiň", "uveď", "vysvětli", "přibliž", "představ", "shrň", "tématu", "téma", "téme",
    "informace", "informovat", "základní", "hlavní", "důležité", "souvislý", "souvisle", "odborný", "odborně",
    "běžné", "běžným", "široké", "veřejnost", "veřejnosti", "nadpisů", "seznamů", "odrážek", "mělo", "měl",
    "měla", "mají", "musí", "nebo", "však", "jako", "aby", "ať", "které", "zaměř", "zaměřit", "zejména",
    "především", "přitom", "dále", "nakonec", "závěr", "závěru", "nejprve", "potom", "následně",
}
STEM = 5                                   # content words of 5+ letters compared by their first 5 letters
MIN_SUPPORT = 1                            # anchored content words a point / outline item / summary sentence needs


def _stems(s: str) -> list[str]:
    return [w.lower()[:STEM] for w in words(s) if len(w) >= STEM and w.lower() not in FRAME_WORDS and not w.isdigit()]


def unsupported_units(style: str, brief: str, text: str, context: str = "") -> list[str]:
    """Points, outline items and summary sentences with content words none of which the text
    (or its title / heading) has (by a 5-letter prefix) and no number of the text: a point the
    text does not cover. Requests (instruction, constraints) are not checked: their words say
    what kind of text to write."""
    if style in ("instruction", "constraints"):
        return []
    have = set(_stems(text + " " + context))
    nums = set(re.findall(r"\d+", text))
    out = []
    for u in _units(style, brief):
        st = _stems(u)
        if len(st) < 2:
            continue
        hits = sum(x in have for x in st) + sum(n in nums for n in re.findall(r"\d+", u))
        if hits < MIN_SUPPORT:
            out.append(u)
    return out


def order_inversions(style: str, brief: str, text: str) -> tuple[int, int]:
    """(inverted pairs, compared pairs) of the items of a list brief by the position of their
    first anchored content word in the text: an outline or key points in another order than the
    text's. Items without an anchor are not compared."""
    if style not in LIST_STYLES:
        return 0, 0
    tw = [w.lower()[:STEM] for w in words(text)]
    first = {}
    for i, w in enumerate(tw):
        first.setdefault(w, i)
    pos = []
    for it in brief_items(style, brief):
        ps = sorted(first[x] for x in _stems(it) if x in first)
        if ps:
            pos.append(ps[len(ps) // 2])            # the median anchor: one stray early word does not move the item
    pairs = [(a, b) for i, a in enumerate(pos) for b in pos[i + 1:]]
    return sum(a > b for a, b in pairs), len(pairs)


def text_facts(text: str) -> list[str]:
    """The specific facts of a text a writer could not invent, as checkable tokens: digit groups
    and capitalised words that do not start a sentence (names), distinct."""
    out = list(re.findall(r"\d+", text))
    for a, b in units.sentence_spans(text):
        for w in words(text[a:b])[1:]:
            if len(w) >= 3 and w[:1].isupper() and not w.isdigit():
                out.append(w)
    return list(dict.fromkeys(out))


def fact_coverage(brief: str, text: str) -> tuple[int, int]:
    """(facts of the text the brief names, facts of the text): digit groups exactly, names by
    stem (_stem_match). The rest are target-only facts: details the student must invent."""
    facts = text_facts(text)
    bw, bn = words(brief), set(re.findall(r"\d+", brief))
    got = sum((f in bn) if f.isdigit() else (_stem_match(f, bw) or name_match(f, bw)) for f in facts)
    return got, len(facts)


# constraints on form a brief may claim, with what the text must then have (checked in code);
# a claim negated by a preceding "bez", "žádn…", "nepoužívej", "vyhni se" requires its absence
FORM_CLAIMS = {
    "dialogue": (re.compile(r"\b(?:dialog\w*|přím\w+\s+ře(?:č|či)\w*|rozhovor\w*|replik\w*)", re.I),
                 lambda t: len(re.findall(r"[„“”\"»«]", t)) >= 2 or re.search(r"(?m)^\s*[–—-]\s", t) is not None),
    "quotation": (re.compile(r"\b(?:citac\w*|citát\w*|cituj\w*|výrok\w*)", re.I),
                  lambda t: re.search(r"[„“”\"»«]", t) is not None),
    "first_person": (re.compile(r"\b(?:v\s+)?první\w*\s+osob\w*|\bich-form\w*|\bvlastní\w*\s+(?:zkušenost|zážit)\w*", re.I),
                     lambda t: re.search(r"\b(?:já|jsem|jsme|mě|mně|mi|můj|moje|mého|naš\w*|náš|nás|nám|my)\b", t,
                                         re.I) is not None),
    "address": (re.compile(r"\b(?:oslov\w*|obrac\w*\s+se)\s+(?:(?:přímo|na)\s+)*(?:čtenář\w*|zákazník\w*|návštěvník\w*)|"
                           r"\b(?:tykej\w*|tykání|tykat|vykej\w*|vykání|vykat)\b|\bv\s+druhé\s+osobě", re.I),
                lambda t: re.search(r"\b(?:vy|vás|vám|vámi|váš|vaš\w*|ty|tě|tebe|tobě|tvůj|tvoj\w*|tvé\w*)\b|"
                                    r"\b\w{2,}(?:ejte|ujte|ěte|ete|íte)\b", t, re.I) is not None),
    "questions": (re.compile(r"\b(?:řečnick\w*\s+)?otáz(?:ky|kami|ek|ku)\b", re.I), lambda t: "?" in t),
    "numbers": (re.compile(r"\b(?:čísl\w*|čísel|číseln\w*|statistik\w*|letopočt\w*|konkrétní\w*\s+údaj\w*|přesn\w*\s+údaj\w*)", re.I),
                lambda t: re.search(r"\d", t) is not None),
}
NEGATION = re.compile(r"\b(?:bez|žádn\w*|nepoužív\w*|vyhn\w*|vynech\w*|nevkládej\w*|neuváděj\w*|nepiš\w*)\b[^.;,]{0,40}$", re.I)


def form_mismatches(brief: str, text: str) -> list[str]:
    """Constraints on form the brief states that the text does not meet (FORM_CLAIMS)."""
    out = []
    for name, (pat, has) in FORM_CLAIMS.items():
        for m in pat.finditer(brief):
            negated = NEGATION.search(brief[max(0, m.start() - 60):m.start()]) is not None
            if has(text) == negated:
                out.append(f"{'no ' if negated else ''}{name} („{m.group(0)}“)")
                break
    return out


def brief_problems(params: dict, brief: str, text: str, context: str = "") -> list[str]:
    """Every gate of a brief (see the module docstring); empty when it is accepted."""
    style, detail = params["brief_style"], params["detail"]
    p = []
    n_text = len(words(text))
    n = len(words(" ".join(brief_items(style, brief)) if style in LIST_STYLES else brief))
    lo, hi = BRIEF_WORDS[style][detail]
    if not lo <= n <= hi:
        p.append(f"the brief has {n} words; the {style} style at {detail} detail needs {lo}-{hi}")
    if n > MAX_RATIO[detail] * n_text:
        p.append(f"the brief has {n} words, more than {MAX_RATIO[detail]:.0%} of the text's {n_text}: it must be an "
                 "assignment, much shorter than the text")
    if style in LIST_STYLES:
        items = brief_items(style, brief)
        ilo, ihi = ITEMS[style][detail]
        if not ilo <= len(items) <= ihi:
            p.append(f"{len(items)} items; the {style} style at {detail} detail needs {ilo}-{ihi}")
        long_items = [x for x in items if len(words(x)) > MAX_ITEM_WORDS[detail]]
        if long_items:
            p.append(f"{len(long_items)} items longer than {MAX_ITEM_WORDS[detail]} words")
        if len({x.lower() for x in items}) != len(items):
            p.append("repeated items")
        if any(REQUEST.match(x) or IMPERATIVE.match(x) for x in items):
            p.append("an item is an instruction (\"Napiš\", \"Popiš\", \"Uveď\" …), not a point of content")
    else:
        if "\n" in brief:
            p.append("the brief must be one paragraph (no line breaks)")
        ns = len(units.sentence_spans(brief))
        slo, shi = SUMMARY_SENTENCES[detail] if style == "summary" else REQUEST_SENTENCES[detail]
        if not slo <= ns <= shi:
            p.append(f"{ns} sentences; the {style} style at {detail} detail needs {slo}-{shi}")
        if style == "summary" and any(REQUEST.match(x.lstrip("„\"( ")) or IMPERATIVE.match(x)
                                      for x in _units(style, brief)):
            p.append("a summary must state the content, not ask for a text (no imperative)")
        elif style == "summary" and SUMMARY_LABEL.match(brief):
            p.append("a summary must state what the text says (e.g. \"X je …, vznikl …\"), not label its topic "
                     "(\"Popis …\", \"Přehled …\")")
        if style in ("instruction", "constraints") and not REQUEST.search(brief):
            p.append("the brief must be a request to write the text (e.g. \"Napiš …\")")
    gram = shared_ngram(brief, text)
    if gram:
        p.append(f"copied from the text: „{gram}“ (name the facts in your own words)")
    share = content4_share(brief, text)
    if share > MAX_C4:
        p.append(f"{share:.0%} of the brief's content-word 4-grams are copied from the text (at most {MAX_C4:.0%})")
    grounded = brief
    if params.get("text_type") == "prose_work":       # "v jazyce 19. století" describes the form
        grounded = PERIOD_STYLE.sub("", brief)
    miss = ungrounded(style, grounded, text, context)
    if miss:
        p.append(f"not in the text: {', '.join(miss[:8])}")
    m = META.search(brief)
    if m:
        p.append(f"refers to the text or a source („{m.group(0)}“): the text does not exist yet")
    m = LENGTH_REQ.search(brief)
    if m:
        p.append(f"states a length („{m.group(0)}“): the length is added separately")
    if re.search(r"[{}<>|#*_`\[\]]", brief):
        p.append("markup characters in the brief")
    bad = foreign_letters(brief, text) or non_czech_letters(brief, text + context)
    if bad:
        p.append(f"non-Czech letters: {''.join(bad)}")
    en = english_words(brief, text + " " + context)
    if en:
        p.append(f"English words: {', '.join(sorted(set(en)))}")
    return p + fulfilment_problems(params, brief, text, context)


# a request for specific facts the brief itself does not give ("uveď konkrétní data a jména")
SPECIFICS = re.compile(r"\b(?:konkrétn\w*|přesn\w*|detailn\w*)\s+(?:\w+\s+)?(?:údaj\w*|dat(?:a|um\w*|y)?|čísl\w*|hodnot\w*|"
                       r"jmén\w*|jména|názv\w*|letopočt\w*|výsled\w*|statistik\w*)\b|\blatinsk\w+\s+náz\w*", re.I)


def fulfilment_problems(params: dict, brief: str, text: str, context: str = "") -> list[str]:
    """The fulfilment gates (#141 pilot): points / items / summary sentences the text does not
    cover (medium and high detail), list items out of the text's order, form constraints the text
    does not meet; for grounded briefs, too few of the text's facts named (medium, high) or, at low
    detail, a request for specific facts the brief does not give. Records without `grounding`
    (made before brief-4) get only the grounding-independent gates."""
    style, detail, grounding = params["brief_style"], params["detail"], params.get("grounding")
    p = []
    if detail != "low":
        uns = unsupported_units(style, brief, text, context)
        if uns:
            p.append(f"the text does not cover: {'; '.join(f'„{u}“' for u in uns[:3])} (every point must be in the text)")
    inv, pairs = order_inversions(style, brief, text)
    if pairs >= 3 and inv / pairs > MAX_INVERSIONS:
        p.append(f"the items are not in the text's order ({inv} of {pairs} pairs inverted)")
    form = form_mismatches(brief, text)
    if form:
        p.append(f"the text does not meet the stated form: {', '.join(form)}")
    if grounding == "grounded" and detail in MIN_FACT_COVER:
        got, n = fact_coverage(brief, text)
        if n and got / n < MIN_FACT_COVER[detail] and n - got > FREE_FACTS[detail]:
            bw, bn = words(brief), set(re.findall(r"\d+", brief))
            miss = [f for f in text_facts(text)
                    if not ((f in bn) if f.isdigit() else (_stem_match(f, bw) or name_match(f, bw)))]
            p.append(f"names only {got} of the text's {n} specific facts (names, numbers); a {detail}-detail brief of a "
                     f"factual text needs at least {MIN_FACT_COVER[detail]:.0%}: add e.g. {', '.join(miss[:8])}")
    if grounding == "grounded" and detail == "low":
        m = SPECIFICS.search(brief)
        if m:
            p.append(f"asks for specific facts it does not give („{m.group(0)}“): the writer could only invent them")
    return p


class BriefTeacher(TeacherGenerator):
    """The brief of a human text (gen.brief_for_text): see the module docstring."""
    name = "brief_teacher"
    version = "5"            # 4: grounded / open (prompt brief-4); 5: fulfilment gates, low-detail rule (brief-5)
    prompt_version = "brief-5"
    max_output_tokens = 500
    SUPPORTED = {"brief_style": STYLES, "detail": DETAILS}
    checks = ("no shared word 8-gram with the text; at most 20 % of the brief's content-word 4-grams in the text",
              "every number in the text, every capitalised non-initial word in the text, title or heading (by stem)",
              "length in words per style and detail, items for key_points / outline, sentences for summary and "
              "requests; at most 35 / 45 / 55 % of the text's words (low / medium / high)",
              "no reference to the text or a source, no length requirement, no markup",
              "instruction / constraints are requests, a summary and list items are not",
              "Czech alphabet and script, no English words")
    diagnostics = ("brief words / text words", "content-word 4-gram share")
    limitations = ("whether the text fulfils the brief is not checked in code: the brief is grounded in the text "
                   "(names, numbers) and not copied, but a missing or wrong point of the brief is not detected",
                   "constraints claims about form (tone, register, addressing the reader) are the teacher's",
                   "grounding by stem, not lemmatization; a paraphrased name (Karel IV. / Karla IV.) passes, a "
                   "wrong name with the same stem would pass too")

    def prompt_template(self):
        return BRIEF_PROMPT + ADDRESS_EN + repr(STYLE_EN) + repr(DETAIL_EN) + repr(GENRE_EN) + repr(TEXT_TYPE_EN) + \
            repr(GROUNDED_EN) + OPEN_EN

    def request(self, inst):
        p, inp = inst["parameters"], inst["input"]
        style, detail, tt = p["brief_style"], p["detail"], p["text_type"]
        ilo, ihi = ITEMS.get(style, {}).get(detail, (0, 0))
        n = f"{ilo}" if ilo == ihi else f"{ilo} to {ihi}"
        slo, shi = SUMMARY_SENTENCES[detail]
        rule = fill(STYLE_EN[style], n=n, item_words=MAX_ITEM_WORDS[detail], genre=GENRE_EN[tt],
                    max_s=REQUEST_SENTENCES[detail][1],
                    sents=f"{slo} sentence" if shi == 1 else f"{slo} to {shi} sentences",
                    outline_detail=" only" if detail == "low" else " with what the part says")
        kind = fill(TEXT_TYPE_EN[tt], title=inp.get("title", ""), section=inp.get("section", ""))
        lo, hi = BRIEF_WORDS[style][detail]
        hi = max(lo, min(hi, int(MAX_RATIO[detail] * len(words(inp["text"])))))
        prompt = fill(BRIEF_PROMPT, kind=kind, text=inp["text"], style=f"{style}: {rule}", detail=DETAIL_EN[detail],
                      address=ADDRESS_EN if style in ("instruction", "constraints") else "",
                      grounding_rule=OPEN_EN if p.get("grounding") == "open" else GROUNDED_EN[detail],
                      style_rules="" if style not in LIST_STYLES else
                      "- Each item on its own, without numbering or bullets (they are added in code).\n",
                      json=LIST_JSON if style in LIST_STYLES else TEXT_JSON, min_words=lo, max_words=hi)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        style = inst["parameters"]["brief_style"]
        if style in LIST_STYLES:
            body = d.get("body")
            if not isinstance(body, list) or not body or not all(isinstance(x, str) and x.strip() for x in body):
                raise Reject('"body" must be a non-empty list of strings')
            items = [re.sub(r"^\s*(?:[-–•*]|\d+[.)])\s*", "", " ".join(x.split())) for x in body]
            if not all(items):
                raise Reject("an empty item")
            brief = render_brief(style, items)
        else:
            z = d.get("zadani")
            if not isinstance(z, str) or not z.strip():
                raise Reject('"zadani" must be a non-empty string')
            brief = " ".join(z.split())
        target = {"text": brief}
        problems = self.validate(inst, target)
        if problems:
            raise Reject("; ".join(problems))
        inp = inst["input"]
        ctx_text = " ".join(inp.get(k, "") for k in ("title", "section"))
        got, n_facts = fact_coverage(brief, inp["text"])
        inv, pairs = order_inversions(style, brief, inp["text"])
        self.note(f"ratio {len(words(brief)) / max(1, len(words(inp['text']))):.2f}; "
                  f"c4 {content4_share(brief, inp['text']):.2f}; facts {got}/{n_facts}; order {inv}/{pairs}; "
                  f"unsupported {len(unsupported_units(style, brief, inp['text'], ctx_text))}; "
                  f"form {len(form_mismatches(brief, inp['text']))}")
        return target

    def validate(self, rec, target):
        inp = rec["input"]
        try:
            return brief_problems(rec["parameters"], target["text"], inp["text"],
                                  " ".join(inp.get(k, "") for k in ("title", "section")))
        except ValueError as e:
            return [str(e)]


# ----------------------------------------------------------------------------- stage 2

def student_input(up: dict) -> dict:
    """The input of gen.text_from_brief_teacher from an accepted gen.brief_for_text record."""
    style = up["parameters"]["brief_style"]
    return {FIELD_OF_STYLE[style]: up["target"]["text"]}


class BriefFromRecord(Sampler):
    """gen.text_from_brief_teacher from an accepted gen.brief_for_text record (spec `from_task`):
    the brief as the input, the same style, detail, text type and length."""
    name = "brief_from_record"
    version = "1"

    def check_spec(self, task, spec):
        if spec.get("from_task") != "gen.brief_for_text":
            raise SpecError(f"{task['id']}: sampler {self.name} needs from_task: gen.brief_for_text")

    def make_derived(self, ctx, task, spec, rec, stratum):
        if not (rec.get("target") or {}).get("text"):
            return None
        src = next((s for s in rec["sources"] if s["field"] == "text"), None)
        if src is None:
            return None
        doc = ctx.pool.get(src["doc_id"])
        up = rec["parameters"]
        params = {k: up[k] for k in ("brief_style", "detail", "text_type", "length", "grounding") if k in up}
        if length_class(len(words(rec["input"]["text"]))) != params["length"]:
            return None
        g = rec["generation"]
        field = FIELD_OF_STYLE[params["brief_style"]]
        derived = [{"field": field, "kind": "generated", "generator": g["generator"],
                    "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
                    "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
                    "record_id": rec["record_id"], "from": ["brief@context"],
                    "transform": {"rule": "the teacher's brief as written" +
                                          (" (items as list lines)" if params["brief_style"] in LIST_STYLES else "")}}]
        return make_instance(task_id=task["id"], parameters=params, input=student_input(rec),
                             sources=[source_ref(doc, (src["start"], src["end"]), "context", "brief@context")],
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "text_type": params["text_type"],
                                     "style_detail": f"{params['brief_style']}/{params['detail']}"})


class BriefOriginal(FromRecord):
    """The human text the brief was written for (the upstream record's input), verbatim."""
    name = "brief_original"
    version = "1"
    checks = ("the input is the upstream record's brief (same style and field)",
              "the target is the upstream text verbatim, its source span, of the stated length class",
              "the upstream brief passes the brief gates again")

    def target(self, inst):
        return {"text": self.upstream(inst)["input"]["text"]}

    def expected_input(self, inst, up):
        return student_input(up)

    def validate(self, rec, target):
        problems = super().validate(rec, target)
        if problems:
            return problems
        up = self.upstream(rec)
        src = next(s for s in up["sources"] if s["field"] == "text")
        if self.pool is not None and self.pool.get(src["doc_id"])["text"][src["start"]:src["end"]] != target["text"]:
            problems.append("the target is not the source span of the upstream text")
        n = len(words(target["text"]))
        if length_class(n) != rec["parameters"].get("length"):
            problems.append(f"{n} words is not length {rec['parameters'].get('length')}")
        if any(rec["parameters"].get(k) != up["parameters"].get(k)
               for k in ("brief_style", "detail", "text_type", "grounding")):
            problems.append("the parameters differ from the upstream record's")
        inp = up["input"]
        problems += [f"brief: {x}" for x in brief_problems(up["parameters"], up["target"]["text"], inp["text"],
                                                           " ".join(inp.get(k, "") for k in ("title", "section")))]
        return problems


SAMPLERS = [BriefSource(), BriefFromRecord()]
GENERATORS = [BriefTeacher, BriefOriginal]
