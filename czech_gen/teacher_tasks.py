"""Teacher-based canonical targets (#23): controlled teacher prompts and task adapters.

Teacher prompts are not student prompts. They are precise, versioned annotation instructions:
scope, boundaries, empty cases and the answer schema. They reuse the annotation guidelines of the
bench-0.2 silver references (`czech_bench/silver.py`) where a task has them (NER, relevance,
relevant sentences, query writing), so the targets follow the same conventions as the benchmark
(#18). Student-facing instructions and formats are rendered later from the records (#24) and never
need another teacher call.

| task | sampler | generator | target |
|---|---|---|---|
| ext.ner | ner_passage (generic_text + the types of label_set=subset) | ner_teacher | spans: the listed occurrences (by sentence), anchored by code |
| sum.abstractive | generic_text | summary | text |
| hist.modernize | generic_text | modernize | text |
| tr.translate (cs -> en/de/sk/pl) | generic_text | translate | text |
| ret.query_generate | generic_text | query_teacher | text_list |
| ret.relevance_classify | relevance_candidates (from ret.query_generate) | relevance_grades (one request per candidate) | labels per item |
| ret.rerank | rerank_from_relevance (from ret.relevance_classify) | rank_from_grades (a projection, no teacher) | ranking |
| ret.relevant_span_highlight | highlight_from_query (from ret.query_generate; its passage or a hard negative) | highlight_teacher | spans of whole sentences, possibly none |

Every generator lists its own checks (`checks`, acceptance gates), diagnostics (`diagnostics`,
notes for the pilot analysis #8, never gates) and limitations; `czech-gen coverage` prints them.
Validation policy (review of #26): the teacher's semantic decisions are trusted; only
mechanically verifiable or explicitly requested constraints reject an answer.
Parameter values a generator does not honour are refused when the run is set up (`SUPPORTED`,
`REQUIRED_PARAMS`). The teacher route for morphology is in morph_teacher.py.
"""

from __future__ import annotations

import re

from czech_bench.silver import BM25, terms
from czech_bench.text import WORD_RE, split_sentences, strip_diacritics, words
from czech_corpus.utils import guess_language

from . import units
from .anchor import IdMap, anchor_located, find
from .answers import parse_json, plain_text
from .interfaces import (GenericSampler, LocalGenerator, Reject, Sampler, Skip, TeacherGenerator,
                         configured_values)
from .sample import SpecError, stratum_of
from .schema import item_id, make_instance, source_ref

SYSTEM = ("You are a meticulous annotator preparing training data for Czech language models. Follow the "
          "guidelines exactly, judge only from the texts given, and quote exactly.")
SYSTEM_JSON = SYSTEM + " Answer with a single JSON object and nothing else."
JSON_FORMAT = {"type": "json_object"}


def fill(template: str, **kw) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return out


def _numbers(text: str) -> list[str]:
    """Digit groups ("40 000" -> 40, 000; "3,5" -> 3, 5): separators differ between languages and
    adjacent numbers ("v roce 2011 16 810") must not merge, so numbers are compared group-wise."""
    return re.findall(r"\d+", text)


def _missing_numbers(source: str, target: str) -> list[str]:
    have = set(_numbers(target))
    return [n for n in dict.fromkeys(_numbers(source)) if n not in have]


def diagnose(gen, text: str, src: str, lang: str | None, *, ratio: bool = False, chars: bool = False,
             paragraphs: bool = False, shorter: bool = False) -> None:
    """Diagnostic notes of a free-text target for the pilot analysis (#8), never rejections: they
    are proxies a valid answer can fail (Czech/Slovak, OCR and historical text, other number
    notation, legitimate expansion or compression)."""
    if lang:
        got = guess_language(text)
        if got not in (lang, "und"):
            gen.note(f"diagnostic: language id {got}, expected {lang}")
    miss = _missing_numbers(src, text)
    if miss:
        gen.note(f"diagnostic: digit groups of the source not in the output: {', '.join(miss[:10])}")
    extra = _missing_numbers(text, src)
    if extra:
        gen.note(f"diagnostic: digit groups not in the source: {', '.join(extra[:10])}")
    if ratio:                     # outside the usual range only, to keep the notes readable
        r = (len(text) / max(1, len(src))) if chars else (len(words(text)) / max(1, len(words(src))))
        lo, hi = (0.5, 2.0) if chars else (0.7, 1.4)
        if not lo <= r <= hi:
            gen.note(f"diagnostic: length ratio {r:.1f} ({'characters' if chars else 'words'})")
    if paragraphs and len(_paragraphs(text)) != len(_paragraphs(src)):
        gen.note(f"diagnostic: {len(_paragraphs(text))} paragraphs, the source {len(_paragraphs(src))}")
    if shorter and len(words(text)) >= len(words(src)):
        gen.note("diagnostic: not shorter than the source")


def _structure(inst: dict) -> bool:
    """The instruction asks to keep paragraphs and lines (translation preserve=structure)."""
    pres = inst["parameters"].get("preserve")
    return "structure" in (pres if isinstance(pres, list) else [pres])


def _allowed(spec: dict, task: dict, name: str, value, explicit: bool = False) -> bool:
    """A value that follows from the input is allowed by the spec's configuration of the
    parameter (`explicit`: only a configured value restricts, not the catalogue default)."""
    if explicit and name not in (spec.get("parameters") or {}):
        return True
    vals = configured_values(spec, task, name)
    return vals is None or str(value).lower() in {str(v).lower() for v in vals}


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\n[ \t]*\n", text.strip()) if p.strip()]


def _sentences(text: str) -> int:
    return units.count_sentences(text)


# ============================================================================ ext.ner

NER_LABELS = ["osoba", "místo", "organizace", "událost", "datum", "dílo", "produkt"]
NER_DEFS = {
    "osoba": "people (names, surnames, nicknames; also fictional and mythological persons)",
    "místo": "places (countries, towns, streets, rivers, mountains, buildings as places)",
    "organizace": "organizations and institutions (companies, parties, schools, offices, newspapers as publishers)",
    "událost": "named events (wars, battles, festivals, congresses, named holidays)",
    "datum": "dates and named time expressions with a calendar value (\"1848\", \"15. května 1920\"; \"v pondělí\" "
             "is NOT a date)",
    "dílo": "titles of works (books, articles, plays, songs, paintings, laws)",
    "produkt": "named products (brands, vehicles, ships, devices)"}
NER_PROMPT = """Annotate the named entities in the Czech text below.

Entity types (use exactly these labels{only}):
{types}

Guidelines:
- Every entity exactly as written in the text: inflected form, original spelling, OCR errors included.
  Copy the characters exactly; do not normalize, translate or correct them.
- A date without its governing preposition ("1848", not "roku 1848"); titles and functions ("Dr.",
  "starosta", "král") are outside person spans unless part of a name.
- {nesting}
- The text is split into numbered sentences; the numbers in brackets are not part of the text. List
  every occurrence of an entity separately, in the order of the text, with the number of its
  sentence. The same string occurring again as an entity is listed again; an occurrence of the same
  string that is not this entity is not listed ("Četl jsem knihu Růže. Růže ve váze zvadla.": only
  the first "Růže" is a dílo).
- If a string occurs more than once in one sentence, add "occurrence" to each listed one: 1 for its
  first occurrence in that sentence, 2 for the second, and so on.
- Do not list common nouns, adjectives derived from names ("pražský"), or pronouns.
- If the text contains no entity{of_types}, return an empty list.

TEXT:
<<<
{numbered}
>>>

JSON: {"entities": [{"text": "...", "typ": "{choices}", "sentence": 1}]}"""
NESTING = {False: "Give only the outermost entity: in \"Univerzita Karlova v Praze\" (organizace) do not list "
                  "\"Praze\" separately.",
           True: "Also list entities nested inside other entities: \"Univerzita Karlova v Praze\" (organizace) "
                 "and \"Praze\" (místo)."}


def ner_types(inst: dict) -> list[str]:
    """The entity types of an instance: all seven, or the subset named in its `label_set` input
    (label_set=subset, written by the ner_passage sampler)."""
    if inst["parameters"].get("label_set") != "subset":
        return list(NER_LABELS)
    named = [t.strip() for t in (inst["input"].get("label_set") or "").split(",") if t.strip()]
    if not named or any(t not in NER_LABELS for t in named):
        raise Skip("label_set=subset without a valid label_set input")
    return [t for t in NER_LABELS if t in named]


class NerPassage(GenericSampler):
    """generic_text, and for label_set=subset 1-3 entity types chosen per document, named in the
    `label_set` input (a configured text, derived kind "given")."""
    name = "ner_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None or inst["parameters"].get("label_set") != "subset":
            return inst
        rng = ctx.rng(task["id"], "labels", doc["id"])
        chosen = sorted(rng.sample(NER_LABELS, rng.randint(1, 3)), key=NER_LABELS.index)
        return make_instance(task_id=task["id"], parameters=inst["parameters"],
                             input={**inst["input"], "label_set": ", ".join(chosen)}, sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "label_set", "kind": "given", "rule": "ner_label_subset"}])


class NerTeacher(TeacherGenerator):
    name = "ner_teacher"
    version = "5"           # 4: anchoring through OCR line-break hyphens, glued tokens, per-entity numbers (#66)
    #                         5: "Moraw= ského" for "Moraw=\nského" anchored again; malformed/ambiguous occurrences (#150 review)
    prompt_version = "ner-2"
    max_output_tokens = 2000
    SUPPORTED = {"label_set": ("all", "subset"), "allow_nested": (False, True), "dedup": ("types", "occurrences")}
    checks = ("valid JSON with known types (the instance's types for label_set=subset)",
              "every listed occurrence found verbatim at word boundaries in its numbered sentence",
              "offsets computed in code for the listed occurrences only; a repeated string needs its "
              "occurrence index, else the match is ambiguous and rejected",
              "nested spans resolved per allow_nested", "one mention with two types or crossing mentions rejected")
    limitations = ("no NameTag pre-annotation or second annotator (the catalogue's adjudication)",
                   "recall is not checked: an entity occurrence the teacher omits stays unlabelled",
                   "sentence numbers come from the code's sentence splitter; a mention may run past a "
                   "split but must start in its sentence")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        vals = configured_values(spec, task, "label_set") or []
        if "subset" in vals and spec.get("sampler") != NerPassage.name:
            raise SpecError(f"{task['id']}: label_set=subset needs the {NerPassage.name} sampler (it names the "
                            "chosen types in the input)")

    def prompt_template(self):
        return NER_PROMPT + repr(NESTING) + repr(NER_DEFS)

    def _sentences(self, inst):
        return units.sentence_spans(inst["input"]["text"])

    def request(self, inst):
        nested = bool(inst["parameters"].get("allow_nested"))
        types = ner_types(inst)
        text = inst["input"]["text"]
        numbered = "\n".join(f"[{i}] {text[a:b]}" for i, (a, b) in enumerate(self._sentences(inst), 1))
        subset = len(types) < len(NER_LABELS)
        prompt = fill(NER_PROMPT, nesting=NESTING[nested], numbered=numbered, choices="|".join(types),
                      types="\n".join(f"- {t}: {NER_DEFS[t]}" for t in types),
                      only="; annotate only these types, no others" if subset else "",
                      of_types=" of these types" if subset else "")
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        ents = d.get("entities")
        if not isinstance(ents, list):
            raise Reject('"entities" must be a list')
        types = ner_types(inst)
        sents = self._sentences(inst)
        bad = []
        mentions = []
        for e in ents:
            ok = isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip() \
                and e.get("typ") in types and isinstance(e.get("sentence"), int) and 1 <= e["sentence"] <= len(sents) \
                and (e.get("occurrence") is None or isinstance(e["occurrence"], int))
            if not ok:
                bad.append(e)
                continue
            mentions.append({"text": e["text"].strip(), "label": e["typ"], "sentence": e["sentence"] - 1,
                             "occurrence": e.get("occurrence")})
        if bad:
            raise Reject(f"each entity needs a non-empty text, a type from {types} and a sentence number "
                         f"1-{len(sents)} (and an integer occurrence if given): {bad[:3]!r}")
        nested = bool(inst["parameters"].get("allow_nested"))
        spans = anchor_located(inst["input"]["text"], sents, mentions, allow_nested=nested)
        target = {"spans": spans, "label_set": types}
        if nested:
            target["allow_nested"] = True
        return target


# ============================================================================ sum.abstractive

LENGTH_EN = {"one_sentence": "in exactly one sentence", "2-3_sentences": "in two or three sentences",
             "max_50_words": "in at most 50 words (aim for about 45 words, so that it stays within the limit)", "max_100_words": "in at most 100 words",
             "max_200_words": "in at most 200 words"}
AUDIENCE_EN = {"none": "",
               # sum-3 (#136): general and expert were hardly distinguishable with one-line audiences
               "general": "Write for a general adult reader without specialist knowledge: use everyday words; replace "
                          "technical terms, specialised abbreviations and foreign or Latin terms by common words or "
                          "explain them briefly; leave out details that only a specialist needs.",
               "expert": "Write for a specialist in the subject of the text: keep its technical terms, abbreviations, "
                         "names of methods and precise figures without explaining them, and use the space for the "
                         "specific details a specialist wants rather than background a specialist already knows.",
               "children": "Write for children of about ten: simple words and short sentences, no jargon."}
SUMMARY_PROMPT = """Summarize the Czech text below {length}.

Guidelines:
- Write in standard contemporary Czech, also when the text is historical or contains OCR errors
  (read past the errors; do not copy them). Past events in the past tense.
- Only what the text states: no outside knowledge, no evaluation, nothing invented. Keep names,
  numbers and dates exactly as they are meant in the text, and keep the relations exactly: who did
  what, a cause or purpose only where the text states it, an accusation, plan or claim not turned
  into a fact.
- Common, existing Czech words in correct forms; no words of another language.
- Cover the main point first, then the most important details that fit the length.
- {audience}
- One paragraph of running text: no title, no label such as "Shrnutí:", no list, no Markdown, no
  comment about the text or the task ("Text popisuje", "V textu se píše").
- Answer with the summary only.

TEXT:
<<<
{text}
>>>"""


# a summary that opens with a comment about its source (#142 pilot: "Text popisuje …")
ABOUT_TEXT = re.compile(r"^\W*(?:(?:tento|daný|uvedený|celý)\s+)?(?:text|úryvek|článek|pasáž|dokument|příspěvek|"
                        r"autor(?:\s+textu)?)\s+(?:se\s+)?(?:popisuje|pojednává|zabývá|uvádí|informuje|"
                        r"shrnuje|líčí|představuje|vypráví|hovoří|mluví|týká|říká|přináší)\b", re.I)


class SummaryTeacher(TeacherGenerator):
    name = "summary"
    version = "6"                   # 5: (#136); 6: commentary openers, other scripts and letter-case glitches rejected (#142 pilot)
    prompt_version = "sum-4"        # 2: max_50_words aims at about 45 words (#66); 3: general / expert audiences (#136);
    #                                 4: relations kept, existing words (#66 wave 2)
    max_output_tokens = 600
    SUPPORTED = {"language_of_summary": ("cs",)}
    REQUIRED_PARAMS = ("length",)
    checks = ("non-empty plain paragraph without label, list, Markdown or commentary",
              "no opening comment about the text ('Text popisuje', 'Článek pojednává')",
              "no letters of another script or outside the Czech alphabet that the source does not have, no word "
              "with a letter-case glitch ('TřebízskéhoH')",
              "length: the requested sentence count or word limit")
    diagnostics = ("language id, numbers not in the source, not shorter than the source (notes, not gates)",)
    limitations = ("faithfulness and coverage are the teacher's; assessed on the pilot sample (#8)",
                   "OCR inputs: the teacher sees only the OCR text")

    def prompt_template(self):
        return SUMMARY_PROMPT + repr(LENGTH_EN) + repr(AUDIENCE_EN)

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(SUMMARY_PROMPT, length=LENGTH_EN[p["length"]], text=inst["input"]["text"],
                      audience=AUDIENCE_EN[p.get("audience", "none")] or "Write for a general reader.")
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.max_output_tokens, "temperature": self.temperature}

    def parse(self, inst, output):
        text, notes = plain_text(output, allow_lines=False)
        for n in notes:
            self.note(n)
        return {"text": text}

    def validate(self, rec, target):
        problems = []
        text, length = target["text"], rec["parameters"]["length"]
        n_sent, n_words = _sentences(text), len(words(text))
        if length == "one_sentence" and n_sent != 1:
            problems.append(f"the summary has {n_sent} sentences; exactly one is required")
        if length == "2-3_sentences" and not 2 <= n_sent <= 3:
            problems.append(f"the summary has {n_sent} sentences; two or three are required")
        m = re.match(r"max_(\d+)_words", length)
        if m and n_words > int(m.group(1)):
            problems.append(f"the summary has {n_words} words; at most {m.group(1)} are allowed")
        src = rec["input"]["text"]
        diagnose(self, text, src, "cs", shorter=True)
        from .teacher_ext.common import foreign_letters
        from .teacher_ext.rewrite import case_problems, odd_letters
        if ABOUT_TEXT.match(text):
            problems.append("the summary comments on the text; state its content directly")
        alien = foreign_letters(text, src) + odd_letters(text, src)
        if alien:
            problems.append(f"letters that are not Czech: {''.join(alien[:10])} (write in Czech)")
        return problems + case_problems(src, text)


# ============================================================================ hist.modernize

DEGREE_EN = {
    "light": "Change only what is archaic: old spelling, archaic word forms and obsolete words. Keep the "
             "sentence structure, word order and style wherever they are still correct contemporary Czech "
             "(transgressives such as \"vyslechnuv\" may stay).",
    "full": "Rewrite it fully into natural contemporary Czech: spelling, word forms, vocabulary, and also "
            "sentence structure and style, so that a reader today reads it as a contemporary text "
            "(transgressives become clauses: \"vyslechnuv\" -> \"když vyslechl\").",
}
MODERNIZE_PROMPT = """Rewrite the historical Czech text below into contemporary standard Czech.

{degree}

What to change (examples):
- spelling: "theolog" -> "teolog", "president" -> "prezident", "universita" -> "univerzita",
  "po prvé" -> "poprvé", "s" / "z" by today's rules;
- archaic forms: "jest" -> "je", "žeś" -> "že jsi", every infinitive in -ti ("býti", "žíti",
  "vyprávěti", "nadotazovati") -> -t, "pijem" -> "pijeme",
  "v Polště" -> "v Polsku"; a possessive form stays possessive ("nemoci králově" -> "králově
  nemoci", never another person);
- obsolete words that a reader today does not understand, by their exact contemporary
  equivalent: "ježto" -> "protože", "neděle" (= week) -> "týden", "odvece" -> "odvětil".

What not to change:
- In light mode, words that are still correct today stay, even when old-fashioned or literary
  ("tázal se", "kterak", "rek"). In full mode, replace them and the old-fashioned constructions and
  word order by their usual contemporary counterparts, with the same meaning. Never replace a word by one with another meaning; if
  you do not know what an old word means, keep it.
- Keep the meaning exactly: every fact, statement, negation, modality, number and the order of the
  content. Do not add explanations, do not leave anything out (also pronunciations or notes in
  brackets), do not summarize.
- Keep all names of persons, places and institutions (in modern spelling, inflected as the sentence
  needs), titles of works, all numbers and dates, and abbreviations as they are (do not expand
  abbreviations).
- Verse stays verse: the same lines, modernized word by word, not reworded.
- Correct obvious OCR errors silently; keep paragraphs and line breaks between paragraphs.
- If the text is already contemporary Czech, return it unchanged.
- Write only Czech words in the Latin alphabet (no English, no Cyrillic).
- Answer with the rewritten text only: no added title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


class ModernizeTeacher(TeacherGenerator):
    name = "modernize"
    version = "5"           # 5: letters of another script / outside the Czech alphabet and letter-case glitches rejected (#66)
    prompt_version = "mod-4"        # 3: #142 pilot: what to change and what not (no lexical substitution, abbreviations, verse)
    #                                 4 (after the re-trial): -ti infinitives always; full mode rephrases old-fashioned wording
    max_output_tokens = 600
    SUPPORTED = {"preserve": ("names", "numbers")}     # the prompt always asks for both
    checks = ("non-empty text, kept as the teacher gave it (only reasoning and a code fence removed)",
              "no letters of another script or outside the Czech alphabet that the source does not have, no word "
              "with a letter-case glitch ('TřebízskéhoH')")
    diagnostics = ("language id, numbers of the source missing, word-count ratio, paragraph count, "
                   "unchanged text (notes, not gates: an unchanged rewrite is valid)",)
    limitations = ("meaning preservation and modernity are the teacher's; assessed on the pilot sample (#8)",
                   "no contemporary control items")

    def prompt_template(self):
        return MODERNIZE_PROMPT + repr(DEGREE_EN)

    def request(self, inst):
        text = inst["input"]["text"]
        prompt = fill(MODERNIZE_PROMPT, degree=DEGREE_EN[inst["parameters"].get("degree", "full")], text=text)
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(text))), "temperature": self.temperature}

    def parse(self, inst, output):
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        return {"text": text}

    def validate(self, rec, target):
        from .teacher_ext.common import foreign_letters
        from .teacher_ext.rewrite import odd_letters
        src, text = rec["input"]["text"], target["text"]
        diagnose(self, text, src, "cs", ratio=True, paragraphs=True)
        if " ".join(text.split()) == " ".join(src.split()):
            self.note("unchanged")
        from .teacher_ext.rewrite import case_problems
        alien = foreign_letters(text, src) + odd_letters(text, src)
        return ([f"letters that are not Czech: {''.join(alien[:10])} (write in Czech)"] if alien else []) + \
            case_problems(src, text)


# ============================================================================ tr.translate

LANG_EN = {"en": "English", "de": "German", "sk": "Slovak", "pl": "Polish"}
STYLE_EN = {"default": "Translate faithfully into natural, correct {lang}.",
            "literal": "Translate literally: stay close to the Czech sentence structure and word order as far as "
                       "correct {lang} allows.",
            "idiomatic": "Translate idiomatically: natural {lang} phrasing as a native writer would put it, "
                         "with the same meaning."}
TRANSLATE_PROMPT = """Translate the Czech text below into {lang}.

{style}

Guidelines:
- Translate everything: nothing added, omitted or explained.
{structure}- Keep names (use the established {lang} exonym only where one exists, e.g. Praha -> Prague in English),
  all numbers and dates (in {lang} conventions, the same values).
- Answer with the translation only: no label, note or comment.

TEXT:
<<<
{text}
>>>"""


class TranslateTeacher(TeacherGenerator):
    name = "translate"
    version = "4"
    prompt_version = "tr-2"
    max_output_tokens = 600
    SUPPORTED = {"direction": ("cs-en", "cs-de", "cs-sk", "cs-pl"), "preserve": ("structure", "names", "numbers")}
    REQUIRED_PARAMS = ("direction",)
    checks = ("only cs -> X directions (X -> cs targets are human or pivot references)",
              "non-empty text, kept as the teacher gave it (only reasoning and a code fence removed)",
              "preserve=structure: the same paragraphs and lines as the source")
    diagnostics = ("output language id, numbers of the source missing, character-length ratio (notes, not "
                   "gates)",)
    limitations = ("translation quality is the teacher's; assessed on the pilot sample (#8)",
                   "no COMET-QE, judge or back-translation")

    def prompt_template(self):
        return TRANSLATE_PROMPT + repr(STYLE_EN) + repr(LANG_EN)

    def _target_lang(self, inst) -> str:
        src, _, tgt = inst["parameters"]["direction"].partition("-")
        if src != "cs":
            raise Skip(f"direction {inst['parameters']['direction']}: teacher translation only from Czech")
        return tgt

    def requests(self, inst):
        lang = LANG_EN[self._target_lang(inst)]
        text = inst["input"]["text"]
        style = fill(STYLE_EN[inst["parameters"].get("style", "default")], lang=lang)
        structure = ("- Keep the structure: the same paragraphs and line breaks as the source.\n"
                     if _structure(inst) else "")
        prompt = fill(TRANSLATE_PROMPT, lang=lang, style=style, text=text, structure=structure)
        return {"main": {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                         "max_output_tokens": self.budget(len(words(text)), 3.0), "temperature": self.temperature}}

    def parse(self, inst, output):
        self._target_lang(inst)
        text, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        return {"text": text}

    def validate(self, rec, target):
        tgt = self._target_lang(rec)
        src, text = rec["input"]["text"], target["text"]
        problems = []
        if _structure(rec):                 # requested explicitly: well-defined, so a gate
            if len(_paragraphs(text)) != len(_paragraphs(src)):
                problems.append(f"the translation has {len(_paragraphs(text))} paragraphs, the text "
                                f"{len(_paragraphs(src))}")
            elif text.strip().count("\n") != src.strip().count("\n"):
                problems.append("the translation does not keep the line breaks of the text")
        diagnose(self, text, src, None if tgt == "pl" else tgt, ratio=True, chars=True)
        return problems


# ============================================================================ ret.query_generate

STYLE_Q = {"keywords": "keyword queries as typed into a search box (a name, a title or a few words)",
           "question": "natural questions, as a user would ask them",
           "mixed": "a mix of keyword queries and natural questions"}
OVERLAP_Q = {"allowed": "Write the queries as real users would: they may use words, names, exact titles or "
                        "phrases of the passage, and may be short or long.",
             "avoid": "Use your own words: no content word of the passage may appear in a query, not even in "
                      "another form or as the beginning of a longer word (proper names and numbers "
                      "excepted); use synonyms and describe the information instead. This is checked "
                      "automatically, and queries that break it are discarded."}
QUERY_PROMPT = """The Czech passage below comes from a collection of Czech documents (contemporary,
historical or OCR-scanned, so OCR errors are possible). Write {n} different realistic search queries in
Czech that a user of a search engine or digital library might type, for which this passage is a
relevant result: it contains the answer or the requested information.

Requirements:
- Style: {style}.
- Specific: each asks for a particular fact or piece of information, not just the general topic,
  and makes sense on its own, without seeing the passage (name the person, place or event): a
  user could search for exactly this.
- Answerable from the passage alone; do not rely on outside knowledge. Keep the facts and
  relations of the passage exactly: do not reverse who did what to whom, and do not change names,
  dates or numbers.
- {overlap}
- The queries ask for different information.
- For each query quote the evidence from the passage exactly: one or more verbatim passages (a
  sentence or a part of one) that contain the answer, copied character for character. If the
  answer is spread over several sentences, give one quote per sentence. The evidence is text of
  the passage, never the query or an answer in your own words. Example: for a passage with "Stavbu
  vedl Petr Parléř.", the query "kdo vedl stavbu Karlova mostu" has the evidence ["Stavbu vedl
  Petr Parléř."].{style_field}

PASSAGE:
<<<
{text}
>>>

JSON: {"queries": [{"query": "...", "evidence": ["..."]{style_json}}]}"""


AVOID_EXTRA = 3          # lexical_overlap=avoid: queries asked beyond n_queries, the first compliant n are kept


# a query that points at the passage ("tento předpis", "v textu") instead of naming what it asks about:
# the usual way out of lexical_overlap=avoid, and not a query that makes sense without the passage
DEICTIC = re.compile(r"\b(?:tent[oa]|tat[oa]|toto|tyto|tito|těchto|tohoto|této|tomto|touto|tímto|těmito|těmto|"
                     r"text[ua]?|textem|článk[uy]|úryvk[uy]|pasáž[ie]?)\b", re.I)


# Czech inflectional endings (case- and diacritics-folded), longest first: what `stem` strips so that
# "hrob"/"hrobem", "zemřel"/"zemřela" or "pohřeb"/"pohřbem" (not: vowel alternation) compare equal
_ENDINGS = sorted(set("""a e i o u y ou em am ach ami ich imi ym ymi eho emu ove ovi ova ovo ovy ech um
                  ata aty at ete eti ety ence enci ama ami ujes uje ujeme ujete uji ovat oval ovala ovali
                  ovalo ovaly al ala ali alo aly il ila ili ilo ily el ela eli elo ely it et ime ite ame ate
                  eji aji ni nim nich""".split()), key=len, reverse=True)
_OPENERS = " \t\r\"'„“”‚‘’»«([{*•–—-"


# function words beyond czech_bench.silver's stop list (folded): interrogatives, pronouns and
# auxiliaries that every query uses and that the instruction ("no word of the passage") does not mean
_ADJ = ("y", "a", "e", "eho", "emu", "em", "ym", "ou", "ych", "ymi", "i")
_FUNCTION = ({s + e for s in ("jak", "kter", "nekter", "kazd", "zadn", "jin", "tak", "cel", "vsechn") for e in _ADJ}
             | set("""kolik kolika kolikrat proc kdyz jeste take velmi pouze jiz uz nim nimi nich nemu jim jimi jej
                   jeji jemu sve svuj sveho svych svym svou sva svymi svemu byt bude budou byly mit ma maji mel
                   mela meli melo mely muze mohou mohl mohla lze jsou neni nebo ani tedy kdo kde kdy cim cem
                   koho komu nej nejen""".split()))


def _fold(w: str) -> str:
    return strip_diacritics(w.casefold())


def _stem(f: str) -> str:
    """A folded word without its inflectional ending (at least 3 letters stay)."""
    for e in _ENDINGS:
        if f.endswith(e) and len(f) - len(e) >= 3:
            return f[:-len(e)]
    return f


def _stems(f: str) -> set[str]:
    """The stem of a folded word and its forms under the two common Czech alternations: a movable
    e before the last consonant (obec/obci, pohřeb/pohřbu) and ů/o in the last syllable (dům/domu)."""
    st = _stem(f)
    out = {st}
    if len(st) >= 4 and st[-2] == "e" and st[-1] not in "aeiouy":
        out.add(st[:-2] + st[-1])
    if len(st) >= 3 and st[-2] == "u" and st[-1] not in "aeiouy":
        out.add(st[:-2] + "o" + st[-1])
    return out


def _related(a: str, b: str) -> bool:
    """Two folded content words are one word for lexical_overlap=avoid: a shared stem (`_stems`), the
    same first six letters (the index term, czech_bench.silver.terms), or a stem of five or more
    letters that begins the other word (a derivation or a compound starting with it: "železnic" in
    "železničář")."""
    sa, sb = _stems(a), _stems(b)
    return (bool(sa & sb) or a[:6] == b[:6]
            or any(len(x) >= 5 and b.startswith(x) for x in sa) or any(len(x) >= 5 and a.startswith(x) for x in sb))


def _names(s: str) -> set[str]:
    """Words capitalized inside a sentence of s (not first in a sentence, a line or the text),
    casefolded: names; a capital at the start of a sentence says nothing."""
    out = set()
    for m in WORD_RE.finditer(s):
        w = m.group()
        if not w[:1].isupper():
            continue
        prev = s[:m.start()].rstrip(_OPENERS)
        if prev and prev[-1] not in ".!?:;…\n" and "\n" not in s[len(prev):m.start()]:
            out.add(w.casefold())
    return out


def shared_terms(query: str, text: str) -> list[str]:
    """The query's content words (folded) that are a word of the passage in the sense of
    lexical_overlap=avoid (`_related`: same stem after an inflectional ending, same first six
    letters, or a stem of five or more letters starting the other word), leaving out numbers, short
    and function words (czech_bench.silver.terms) and names: words capitalized inside a sentence of
    the passage or of the query and never written in lower case in the passage. A capital at the
    start of a sentence is not a name. Not caught: other alternations and suppletion (zemřel /
    zemřít), compounds whose passage word is not their first part, names written only at the start
    of sentences and of the query (a false positive)."""
    lower = {w.casefold() for w in words(text) if w[:1].islower()}
    exempt_text, exempt_query = _names(text) - lower, _names(query) - lower

    def content(s, exempt):
        return {_fold(w) for w in words(s)
                if w.casefold() not in exempt and not any(c.isdigit() for c in w) and terms(w)
                and _fold(w) not in _FUNCTION}
    passage = content(text, exempt_text)
    return sorted(q for q in content(query, exempt_text | exempt_query) if any(_related(q, t) for t in passage))


class QueryTeacher(TeacherGenerator):
    name = "query_teacher"
    version = "7"            # 6: shared_terms by stem, names only inside a sentence (#136 review); 7: + #66 prompt
    prompt_version = "query-6"      # #66 query-4 (exact evidence example, facts and relations kept, standalone) + #136 query-5
    max_output_tokens = 800
    SUPPORTED = {"query_intent": ("factual",)}   # document-free intents: topic_bundle (rag/topics.py)
    checks = ("exactly n_queries non-empty, distinct queries",
              "each query has one or more evidence quotes, each found verbatim in the passage",
              "style=mixed: the teacher's style (keywords / question) of each query, kept in the target",
              "lexical_overlap=avoid: n_queries + 3 asked; the first n_queries sharing no content word with "
              "the passage (shared_terms: same stem after an inflectional ending, movable e or ů/o; same "
              "first six letters; a stem of 5+ letters starting the other word; names inside a sentence and "
              "numbers excepted) nor point at it ('tento předpis', 'v textu') are kept, fewer is a reject")
    limitations = ("style, specificity and answerability are the teacher's; assessed on the pilot sample (#8)",
                   "no retriever check that the passage ranks in the top 10 of its split",
                   "relevance_grades grades the passage again for the query it is used with")

    def prompt_template(self):
        return QUERY_PROMPT + repr(STYLE_Q) + repr(OVERLAP_Q)

    def request(self, inst):
        p = inst["parameters"]
        mixed = p.get("style", "mixed") == "mixed"
        prompt = fill(QUERY_PROMPT, n=self.n_asked(p), style=STYLE_Q[p.get("style", "mixed")],
                      overlap=OVERLAP_Q[p.get("lexical_overlap", "allowed")], text=inst["input"]["text"],
                      style_field='\n- For each query say whether it is a keyword query ("keywords") or a question '
                                  '("question").' if mixed else "",
                      style_json=', "style": "keywords|question"' if mixed else "")
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    @staticmethod
    def n_asked(p: dict) -> int:
        return int(p.get("n_queries", 3)) + (AVOID_EXTRA if p.get("lexical_overlap", "allowed") == "avoid" else 0)

    @staticmethod
    def selected(inst: dict, qs: list[dict]) -> list[dict]:
        """The teacher's queries that make the target: for lexical_overlap=avoid the first
        n_queries that share no index term with the passage and do not point at it (#136: enforced,
        not a note; fewer is a reject), otherwise all of them."""
        p, text = inst["parameters"], inst["input"]["text"]
        if p.get("lexical_overlap", "allowed") != "avoid":
            return qs
        n = int(p.get("n_queries", 3))
        ok = [q for q in qs if isinstance(q.get("query"), str) and q["query"].strip()
              and not shared_terms(q["query"], text) and not DEICTIC.search(q["query"])]
        if len(ok) < n:
            shared = sorted({t for q in qs if isinstance(q.get("query"), str) for t in shared_terms(q["query"], text)})
            raise Reject(f"{len(ok)} of {len(qs)} queries avoid the passage's words and name what they ask "
                         f"about, {n} required (shared: {', '.join(shared[:8])})")
        return ok[:n]

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        qs = d.get("queries")
        if not isinstance(qs, list) or not all(isinstance(q, dict) for q in qs):
            raise Reject('"queries" must be a list of objects')
        p, text = inst["parameters"], inst["input"]["text"]
        n = int(p.get("n_queries", 3))
        problems = []
        if p.get("lexical_overlap", "allowed") == "avoid":
            qs = self.selected(inst, qs)
        elif len(qs) != n:
            problems.append(f"{len(qs)} queries given, exactly {n} required")
        items, styles = [], []
        mixed = p.get("style", "mixed") == "mixed"
        for q in qs:
            query, ev = q.get("query"), q.get("evidence", q.get("answer_sentence"))
            if not isinstance(query, str) or not query.strip():
                problems.append("a query is empty")
                continue
            query = " ".join(query.split())
            ev = [ev] if isinstance(ev, str) else ev
            if not isinstance(ev, list) or not ev or not all(isinstance(e, str) and e.strip() for e in ev):
                problems.append(f"{query!r} needs one or more evidence quotes")
            elif not all(find(text, e.strip().strip('„“"')) for e in ev):
                problems.append(f"an evidence quote of {query!r} is not quoted exactly from the passage")
            if mixed:
                if q.get("style") not in ("keywords", "question"):
                    problems.append(f'{query!r} needs "style": "keywords" or "question"')
                styles.append(q.get("style"))
            items.append(query)
        if len({q.casefold() for q in items}) != len(items):
            problems.append("the queries are not all different")
        if problems:
            raise Reject("; ".join(problems))
        return {"items": items, "ordered": False, **({"styles": styles} if mixed else {})}


def _query_of(rec: dict, ctx, tid: str) -> str | None:
    items = (rec.get("target") or {}).get("items") or []
    if not items:
        return None
    return items[int(ctx.u(tid, "query", rec["record_id"]) * len(items))]


def query_style(rec: dict, query: str) -> str | None:
    """The style of a generated query from its ret.query_generate record: the record's style
    parameter, or for style=mixed the style the teacher gave the query (target `styles`); None if
    unknown (older records). Never inferred from punctuation."""
    style = rec["parameters"].get("style", "mixed")
    if style in ("keywords", "question"):
        return style
    styles = (rec.get("target") or {}).get("styles") or []
    items = rec["target"]["items"]
    return styles[items.index(query)] if len(styles) == len(items) and query in items else None


def _generated_query(rec: dict, context_field: str) -> dict:
    g = rec["generation"]
    return {"field": "query", "kind": "generated", "generator": g["generator"],
            "generator_version": g["generator_version"], "method": g["method"], "model": g.get("model"),
            "prompt_sha256": g.get("prompt_sha256"), "request_sha256": g.get("request_sha256"),
            "record_id": rec["record_id"], "from": [context_field]}


# ============================================================================ ret.relevance_classify

GRADE_PROMPT = """Grade how relevant the Czech passage is to the search query.

{labels}

Judge only from the passage (OCR errors do not matter); do not use outside knowledge.

QUERY: {query}

PASSAGE:
<<<
{text}
>>>

JSON: {"label": "{choices}", "reason": "one short sentence"}"""
GRADED = ["relevantní", "částečně relevantní", "nerelevantní"]
BINARY = ["relevantní", "nerelevantní"]
LABELS_TEXT = {
    "graded": """- "relevantní": the passage contains the answer or the requested information.
- "částečně relevantní": the passage is about the same specific subject the query asks about (the
  same person, place, organization, event, object or issue) but does not contain the requested
  information, or contains only part of it. Such a passage gives useful context.
- "nerelevantní": the passage is about another subject, even within the same general field or if it
  shares words with the query.""",
    "binary": """- "relevantní": the passage contains the answer or the requested information.
- "nerelevantní": it does not, even if it is about the same subject or shares words with the query.""",
}


class RelevanceCandidates(Sampler):
    """ret.relevance_classify from an accepted ret.query_generate record: the query (generated,
    with the teacher's provenance), the passage it was written from (the positive, known by
    construction; also the query's source context) and BM25 hard negatives plus at most one random
    passage (more if BM25 finds too few) from other split components of the pool, in a seeded
    presentation order."""
    name = "relevance_candidates"
    version = "1"

    def __init__(self):
        self._index = {}

    def prepare(self, ctx, task, spec):
        self._key = _prepare_index(self._index, ctx, task, spec)

    def make_derived(self, ctx, task, spec, rec, stratum):
        passages, index = self._index[self._key]
        query = _query_of(rec, ctx, task["id"])
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if not query or src is None:
            return None
        doc = ctx.pool.get(src["doc_id"])
        pos_span = (src["start"], src["end"])
        lo, hi = spec["length_words"]
        if not lo <= len(words(doc["text"][pos_span[0]:pos_span[1]])) <= hi:
            return None
        style = query_style(rec, query)
        if style is None and "query_style" in (spec.get("parameters") or {}):
            return None                           # a configured style needs a known one
        if style is not None and not _allowed(spec, task, "query_style", style, explicit=True):
            return None                           # the configured query style, not another one
        rng = ctx.rng(task["id"], "cands", rec["record_id"])
        conf_n = configured_values(spec, task, "n_candidates") if "n_candidates" in (spec.get("parameters") or {}) else None
        n = int(rng.choice(conf_n)) if conf_n else rng.randint(*spec.get("n_candidates", [3, 5]))
        n_random = 1 if n >= 4 and rng.random() < 0.5 else 0
        ok = lambda i: passages[i]["doc"]["component"] != doc["component"]
        hard = [passages[i] for i in index.top(terms(query), n - 1 - n_random + 5, ok)][:n - 1 - n_random]
        used = {p["doc"]["id"] for p in hard} | {doc["id"]}
        rest = [p for p in passages if p["doc"]["component"] != doc["component"] and p["doc"]["id"] not in used]
        rng.shuffle(rest)
        rand = rest[:n - 1 - len(hard)]            # random passages, also where BM25 finds too few
        cands = [{"doc": doc, "span": pos_span}] + hard + rand
        if len(cands) < 2 or (conf_n and len(cands) != n):
            return None
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        rng.shuffle(order)
        inp = {"query": query, "candidates": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])] for i in order}}
        sources = [source_ref(doc, pos_span, "context", "query@context")]
        sources += [source_ref(cands[i]["doc"], cands[i]["span"], "candidate", f"candidates.{ids[i]}") for i in order]
        params = ctx.parameters(task, spec, doc, n_candidates=len(cands), query_style=style)
        if style is None:                         # unknown: not the catalogue default
            params.pop("query_style", None)
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, strata={**stratum, "from_record": rec["record_id"]},
                             derived=[_generated_query(rec, "query@context")])


def _prepare_index(cache: dict, ctx, task, spec) -> tuple:
    """Passages of eligible documents of the pool (seeded order, at most `retrieval_docs`) and
    their BM25 index, cached by pool, seed, task and selection; returns the cache key."""
    key = (id(ctx.pool), ctx.seed, task["id"], repr(spec.get("select")), tuple(spec["length_words"]))
    if key in cache:
        return key
    docs = sorted(ctx.pool.eligible(spec["select"]), key=lambda d: ctx.u(task["id"], "retrieval", d["id"]))
    docs = docs[:int(spec.get("retrieval_docs", 4000))]
    passages = []
    for d in docs:
        sp = units.passage(d["text"], ctx.u(task["id"], "rpos", d["id"]), tuple(spec["length_words"]))
        if sp and ctx.text_ok(d["text"][sp[0]:sp[1]], spec):
            passages.append({"doc": d, "span": sp})
    cache[key] = (passages, BM25([terms(p["doc"]["text"][p["span"][0]:p["span"][1]]) for p in passages]))
    return key


def positive_candidate(inst: dict) -> str | None:
    """The candidate whose span is the query's source context (positive by construction)."""
    ctx = next((s for s in inst["sources"] if s["field"] == "query@context"), None)
    for s in inst["sources"]:
        if ctx and s["role"] == "candidate" and (s["doc_id"], s["start"], s["end"]) == (ctx["doc_id"], ctx["start"], ctx["end"]):
            return s["field"].split(".", 1)[1]
    return None


class RelevanceGrades(TeacherGenerator):
    """One request per candidate (order-independent, the annotators' rubric); every candidate must
    be graded. The passage the query was written from is a positive by construction, which is a
    sampling device, not proof: its grade is the teacher's (a note if it is not relevantní)."""
    name = "relevance_grades"
    version = "2"
    prompt_version = "grade-1"
    max_output_tokens = 200
    SUPPORTED = {"criteria": ("none",)}
    checks = ("one independent request per candidate, so no candidate can be skipped",
              "label from the label set of the parameter", "per-item labels for every candidate")
    diagnostics = ("the query's own passage graded other than relevantní (a note)",)
    limitations = ("no judge confirmation (the catalogue's second check)", "criteria=user_defined not generated",
                   "random and BM25 negatives only; no dense retriever")

    def prompt_template(self):
        return GRADE_PROMPT + repr(LABELS_TEXT)

    def _labels(self, inst):
        return BINARY if inst["parameters"].get("label_set") == "binary" else GRADED

    def requests(self, inst):
        kind = "binary" if inst["parameters"].get("label_set") == "binary" else "graded"
        out = {}
        for cid, text in inst["input"]["candidates"].items():
            prompt = fill(GRADE_PROMPT, labels=LABELS_TEXT[kind], query=inst["input"]["query"], text=text,
                          choices="|".join(self._labels(inst)))
            out[f"c:{cid}"] = {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                            {"role": "user", "content": prompt}],
                               "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                               "temperature": self.temperature}
        return out

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        if d.get("label") not in self._labels(inst):
            raise Reject(f'"label" must be one of {self._labels(inst)} (got {d.get("label")!r})')
        return d["label"]

    def combine(self, inst, values):
        per = {cid: [values[f"c:{cid}"]] for cid in inst["input"]["candidates"]}
        pos = positive_candidate(inst)
        if pos is None:
            raise Reject("no positive candidate in the instance")
        if per[pos] != ["relevantní"]:
            self.note(f"diagnostic: the passage the query was written from is graded {per[pos][0]!r}")
        return {"per_item": per, "label_set": list(self._labels(inst))}


# ============================================================================ ret.rerank (projection)

GRADE_OF = {"relevantní": 2, "částečně relevantní": 1, "nerelevantní": 0}


def top_k_values(grades: dict) -> list[int]:
    """The k of a top_k cutoff that are well defined by the grades (#136): the number of candidates
    graded at least 2 or at least 1, when it is neither 0 nor all of them. The k-th and the
    (k+1)-th candidate then differ in grade, so the returned set does not depend on how ties are
    broken."""
    n = len(grades)
    return sorted({k for k in (sum(1 for g in grades.values() if g >= t) for t in (2, 1)) if 0 < k < n})


def cut_ranking(ranked: list, grades: dict, cutoff: str, k: int | None = None) -> list:
    """The ranked ids a cutoff keeps (#136): relevant_only = the candidates graded at least 1
    (possibly none); top_k = the first k (k from top_k_values, so the set is unambiguous)."""
    if cutoff == "relevant_only":
        return [c for c in ranked if grades[c] >= 1]
    if cutoff == "top_k":
        if k not in top_k_values(grades):
            raise ValueError(f"top_k: k={k} does not fall on a grade boundary")
        return list(ranked[:k])
    return list(ranked)


class RerankFromRelevance(Sampler):
    """ret.rerank instances with the same query and candidates as an accepted graded
    ret.relevance_classify record (the target is a projection of its grades, no teacher call).
    A configured cutoff (relevant_only, top_k) applies to listwise items; top_k draws k among
    the grade boundaries of the graded record (top_k_values) and falls back to no cutoff when
    there is none (all candidates of one grade). With `criteria: user_defined` in the spec, only
    accepted criterion records (rag/criteria.py; binary grades, the criterion in the input) are
    projected: a ranking by the stated criterion."""
    name = "rerank_from_relevance"
    version = "3"

    def make_derived(self, ctx, task, spec, rec, stratum):
        if rec["task_id"] != "ret.relevance_classify":
            return None
        if spec.get("criteria", "none") == "user_defined":
            if rec["parameters"].get("criteria") != "user_defined" or not rec["input"].get("criteria"):
                return None
        elif rec["parameters"].get("label_set") == "binary" or rec["parameters"].get("criteria", "none") != "none":
            return None
        n = len(rec["input"]["candidates"])
        if not 2 <= n <= 10:
            return None
        doc = ctx.pool.get(next(s for s in rec["sources"] if s["role"] == "context")["doc_id"])
        mode = "pairwise" if n == 2 else "listwise"
        if not (_allowed(spec, task, "mode", mode) and _allowed(spec, task, "n_candidates", n, explicit=True)):
            return None                           # the record cannot give the configured mode / size
        params = ctx.parameters(task, spec, doc, mode=mode, n_candidates=n)
        if spec.get("criteria", "none") == "user_defined":
            params["criteria"] = "user_defined"
        params.setdefault("cutoff", "none")
        if mode == "pairwise":
            params["cutoff"] = "none"
        if params["cutoff"] == "top_k":
            ks = top_k_values({c: GRADE_OF[v[0]] for c, v in rec["target"]["per_item"].items()})
            if ks:
                params["k"] = ctx.rng(task["id"], "k", rec["record_id"]).choice(ks)
            else:
                params["cutoff"] = "none"
        return make_instance(task_id=task["id"], parameters=params, input=rec["input"], sources=rec["sources"],
                             sampler=self.info(), seed=ctx.seed, derived=rec["derived"],
                             strata={**stratum, "from_record": rec["record_id"]})


class RankFromGrades(LocalGenerator):
    """ranked = candidates by grade (2, 1, 0); within a grade in presentation order, which is
    arbitrary: ties are equally valid orders (the grades are part of the target). With a cutoff,
    only the candidates it keeps (cut_ranking): relevant_only those graded at least 1, top_k
    the first k (`cutoff` in the target is k)."""
    name = "rank_from_grades"
    version = "2"
    method = "deterministic"

    def generation_for(self, inst):
        """The projection names the graded record and the teacher that graded it."""
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def target(self, inst):
        up = self.records.get(inst["strata"].get("from_record"))
        if up is None or up["validation"]["status"] != "accepted":
            raise Skip("the graded record it is projected from is not accepted")
        if up["input"] != inst["input"]:
            raise Reject("the graded record has other candidates")
        grades = {cid: GRADE_OF[up["target"]["per_item"][cid][0]] for cid in inst["input"]["candidates"]}
        order = list(inst["input"]["candidates"])
        ranked = sorted(order, key=lambda c: (-grades[c], order.index(c)))
        p = inst["parameters"]
        try:
            ranked = cut_ranking(ranked, grades, p.get("cutoff", "none"), p.get("k"))
        except ValueError as e:
            raise Reject(str(e)) from None
        return {"ranked": ranked, "grades": grades, "cutoff": p.get("k") if p.get("cutoff") == "top_k" else None}

    def validate(self, rec, target):
        return rerank_problems(rec, target)


def rerank_problems(rec: dict, target: dict) -> list[str]:
    """A ranking consistent with its grades and the record's cutoff (generation and export
    variants, #136)."""
    g, ranked, p = target["grades"], target["ranked"], rec["parameters"]
    cutoff = p.get("cutoff", "none")
    full = sorted(rec["input"]["candidates"], key=lambda c: -g[c])
    probs = []
    if len(set(ranked)) != len(ranked) or not set(ranked) <= set(rec["input"]["candidates"]):
        probs.append("ranked ids are not distinct candidates")
    if not all(g[a] >= g[b] for a, b in zip(ranked, ranked[1:])):
        probs.append("ranking inconsistent with the grades")
    if cutoff == "none" and sorted(ranked) != sorted(full):
        probs.append("not every candidate is ranked")
    if cutoff == "relevant_only" and sorted(ranked) != sorted(c for c in full if g[c] >= 1):
        probs.append("relevant_only: not exactly the candidates graded at least 1")
    if cutoff == "top_k" and (p.get("k") not in top_k_values(g) or len(ranked) != p.get("k")
                              or target.get("cutoff") != p.get("k") or sorted(ranked) != sorted(full[:p["k"]])):
        probs.append("top_k: k is not a grade boundary, or the ranked ids are not the k best")
    return probs


# ============================================================================ ret.relevant_span_highlight

HL_PROMPT = """A user searched for the query below. List the numbers of {which} of the Czech
passage that are relevant to the query: they contain the information the user is looking for (the
answer or a direct part of it). Sentences that are only on the same topic, or only give background,
are not relevant. OCR errors do not matter. {empty}

QUERY: {query}

PASSAGE:
{numbered}

JSON: {"relevant": [numbers]}"""
WHICH = {"all": ("all sentences", "If no sentence is relevant, return an empty list."),
         "one": ("the single most relevant sentence (at most one number)",
                 "If no sentence is relevant, return an empty list.")}


class HighlightFromQuery(Sampler):
    """ret.relevant_span_highlight from an accepted ret.query_generate record: one of its generated
    queries with the passage it was written from (role main) or, for a share of the items
    (`negative_share`, default 0.2), with a BM25 hard negative from another split component of
    the pool (a random passage there if BM25 finds none; `strata.passage` says which), as the
    catalogue's empty items. Which sentences are relevant (none, for most
    negatives) is the teacher's call: neither kind is assumed relevant or irrelevant."""
    name = "highlight_from_query"
    version = "2"

    def __init__(self):
        self._index = {}

    def prepare(self, ctx, task, spec):
        if spec.get("negative_share", 0.2) > 0:
            self._key = _prepare_index(self._index, ctx, task, spec)

    def make_derived(self, ctx, task, spec, rec, stratum):
        query = _query_of(rec, ctx, task["id"])
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        if not query or src is None or rec["derived"]:
            return None
        doc = ctx.pool.get(src["doc_id"])
        span = (src["start"], src["end"])
        kind = "source"
        if ctx.u(task["id"], "negative", rec["record_id"]) < spec.get("negative_share", 0.2):
            passages, index = self._index[self._key]
            cell = stratum.get("cell", "all")
            ok = lambda i: (passages[i]["doc"]["component"] != doc["component"]          # noqa: E731
                            and stratum_of(passages[i]["doc"], spec.get("mixture")) == cell)
            hits = index.top(terms(query), 1, ok)
            kind = "hard_negative"
            if not hits:                      # BM25 finds nothing: a random passage of another component
                rest = [i for i in range(len(passages)) if ok(i)]
                if not rest:
                    return None
                hits, kind = [rest[int(ctx.u(task["id"], "rneg", rec["record_id"]) * len(rest))]], "random_negative"
            doc, span = passages[hits[0]]["doc"], passages[hits[0]]["span"]
        text = doc["text"][span[0]:span[1]]
        lo, hi = spec["length_words"]
        if not lo <= len(words(text)) <= hi or len(units.sentence_spans(text)) < 2:
            return None
        params = ctx.parameters(task, spec, doc, granularity="sentence")
        sources = [source_ref(doc, span, "main", "text")]
        if kind != "source":                 # the query was written from another passage
            sources.append(source_ref(ctx.pool.get(src["doc_id"]), (src["start"], src["end"]), "context",
                                      "query@context"))
        return make_instance(task_id=task["id"], parameters=params, input={"query": query, "text": text},
                             sources=sources, sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"], "passage": kind},
                             derived=[_generated_query(rec, "text" if kind == "source" else "query@context")])


class HighlightTeacher(TeacherGenerator):
    name = "highlight_teacher"
    version = "2"
    prompt_version = "hl-2"
    max_output_tokens = 200
    SUPPORTED = {"granularity": ("sentence",)}
    checks = ("sentence numbers mapped to sentence spans by code (offsets never from the teacher)",
              "known numbers, no repeats; at most one for max_spans=one; an empty list is a valid answer")
    limitations = ("sentence granularity only (clause/phrase not generated)",
                   "relevance is the teacher's; assessed on the pilot sample (#8), no judge")

    def prompt_template(self):
        return HL_PROMPT + repr(WHICH)

    def _sentences(self, inst):
        return units.sentence_spans(inst["input"]["text"])

    def request(self, inst):
        if inst["parameters"].get("granularity", "sentence") != "sentence":
            raise Skip("only sentence granularity")
        text = inst["input"]["text"]
        sents = self._sentences(inst)
        idmap = IdMap([str(i) for i in range(len(sents))])
        numbered = "\n".join(f"[{idmap.shown(str(i))}] {text[a:b]}" for i, (a, b) in enumerate(sents))
        which, empty = WHICH[inst["parameters"].get("max_spans", "all")]
        prompt = fill(HL_PROMPT, which=which, empty=empty, query=inst["input"]["query"], numbered=numbered)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        rel = d.get("relevant")
        if not isinstance(rel, list):
            raise Reject('"relevant" must be a list of sentence numbers')
        sents = self._sentences(inst)
        idmap = IdMap([str(i) for i in range(len(sents))])
        chosen = sorted(int(c) for c in idmap.canonical(rel))
        if inst["parameters"].get("max_spans") == "one" and len(chosen) > 1:
            raise Reject(f"{len(chosen)} sentences marked, at most one allowed")
        text = inst["input"]["text"]
        return {"spans": [{"start": sents[i][0], "end": sents[i][1], "text": text[sents[i][0]:sents[i][1]],
                           "label": "relevantní"} for i in chosen], "label_set": ["relevantní"]}


SAMPLERS = {s.name: s for s in (NerPassage(), RelevanceCandidates(), RerankFromRelevance(), HighlightFromQuery())}
GENERATORS = {g.name: g for g in (NerTeacher, SummaryTeacher, ModernizeTeacher, TranslateTeacher, QueryTeacher,
                                  RelevanceGrades, RankFromGrades, HighlightTeacher)}
