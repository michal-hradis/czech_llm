"""Keyphrases and keywords with a teacher (#34).

* ext.keyphrases: the k most important words or phrases *of the text*, verbatim, in importance
  order (spans with `ranked: true`). The teacher selects them; the code anchors each one to its
  first occurrence (offsets never come from the teacher) and checks the count, the phrase length
  and exact duplicates. A phrase may cross a plain line break (wrapped OCR or transcribed text);
  renderings of one span per line cannot show it and are not used for such a record. The
  catalogue's UDPipe noun-phrase candidates are not available; any verbatim phrase of up to five
  words is accepted.
* sum.keywords_generate: n generated keywords or topic labels (text_list, importance order),
  in the nominative and in contemporary spelling, also for historical and OCR text. Checked: the
  count, distinct items (exact, after case and whitespace normalization), item length by kind,
  no commas inside an item.

Possible near-duplicates (the same words up to their endings, by a rough prefix comparison) and
generic words (text, článek, informace, ...) are diagnostic notes, not gates: a prefix match
also pairs different words ("rada" / "radost"), and a generic word can be the real topic.
"""

from __future__ import annotations


from czech_bench.text import words

from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters

GENERIC = {"text", "článek", "informace", "dokument", "téma", "témata", "obsah", "úryvek", "pasáž", "zpráva",
           "klíčové slovo", "klíčová slova", "věc", "věci"}
LENGTH_EN = {"words": "single words only (one word each)",
             "phrases": "multi-word phrases only (two to five words each)",
             "both": "single words or phrases of up to five words"}
LENGTH_RANGE = {"words": (1, 1), "phrases": (2, 5), "both": (1, 5)}
_EDGE = " \t\n.,;:!?\"'„“”‚‘’()[]«»"


def stems(phrase: str) -> tuple[str, ...]:
    """A rough lemma substitute: each word without its last two letters (at least 3, at most 5
    letters kept), lower case: "mostu" / "mostů" -> "mos", "oprava" / "opravy" -> "opra"."""
    return tuple(_stem(w) for w in words(phrase))


def _stem(w: str) -> str:
    return w.lower()[:max(3, min(5, len(w) - 2))]


def _key(x: str) -> str:
    return " ".join(x.casefold().split())


def exact_duplicates(items: list[str]) -> list[str]:
    seen, dup = set(), []
    for x in items:
        if _key(x) in seen:
            dup.append(x)
        seen.add(_key(x))
    return dup


def near_duplicates(items: list[str]) -> list[str]:
    """Pairs with the same rough stems (a diagnostic: prefixes also pair different words)."""
    seen, dup = {}, []
    for x in items:
        k = stems(x)
        if k in seen:
            dup.append(f"{seen[k]!r} / {x!r}")
        else:
            seen[k] = x
    return dup


# ============================================================================ ext.keyphrases

KEYPHRASE_PROMPT = """Select the {k} most important keyphrases of the Czech text below: the words or phrases that
best express what the text is about, as a reader would use them to find or index it.

Requirements:
- Exactly {k} keyphrases, {length}.
- Copy each keyphrase exactly as it is written in the text: the same characters and the same
  inflected form, a continuous part of the text (no words left out or added, no change of case or
  spelling). Prefer noun phrases (a noun with its adjectives or genitive modifiers) and names.
- Order them by importance: the most important first.
- Each keyphrase is different: not the same words in another form or order, and not a part of
  another listed keyphrase.
- No generic words such as "text", "článek", "informace".

TEXT:
<<<
{text}
>>>

JSON: {"keyphrases": ["...", "..."]}"""


class KeyphraseTeacher(TeacherGenerator):
    name = "keyphrase_teacher"
    version = "3"
    prompt_version = "kp-1"
    max_output_tokens = 400
    SUPPORTED = {"phrase_length": ("words", "phrases", "both")}
    REQUIRED_PARAMS = ("k",)
    checks = ("exactly k keyphrases, each a verbatim continuous part of the text at word boundaries (anchored "
              "by code to its first occurrence); across a line break only at a plain break (not a hyphenation)",
              "phrase length by phrase_length (words: 1, phrases: 2-5, both: 1-5 words)",
              "no exact duplicates (case and whitespace normalized)")
    diagnostics = ("possible near-duplicates (rough stem comparison) and generic words (notes)",)
    limitations = ("no UDPipe noun-phrase candidates (the catalogue's candidate list): any verbatim phrase is "
                   "accepted",
                   "importance and ranking are the teacher's; no Wikipedia link/category recall check, no judge")

    def prompt_template(self):
        return KEYPHRASE_PROMPT + repr(LENGTH_EN)

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(KEYPHRASE_PROMPT, k=p["k"], length=LENGTH_EN[p.get("phrase_length", "both")],
                      text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        kps = d.get("keyphrases")
        if not isinstance(kps, list) or not all(isinstance(x, str) for x in kps):
            raise Reject('"keyphrases" must be a list of strings')
        p, text = inst["parameters"], inst["input"]["text"]
        k = int(p["k"])
        lo, hi = LENGTH_RANGE[p.get("phrase_length", "both")]
        problems, spans = [], []
        phrases = [x.strip(_EDGE) for x in kps]
        if len(phrases) != k:
            problems.append(f"{len(phrases)} keyphrases given, exactly {k} required")
        for x in phrases:
            if not x:
                problems.append("an empty keyphrase")
                continue
            n = len(words(x))
            if not lo <= n <= hi:
                problems.append(f"{x!r} has {n} words; {LENGTH_EN[p.get('phrase_length', 'both')]} are required")
            if x.lower() in GENERIC:
                self.note(f"diagnostic: generic keyphrase {x!r}")
            occ = find(text, x)              # exact, else up to whitespace and line-break hyphenation
            if not occ:
                problems.append(f"{x!r} is not written like this in the text (copy it exactly)")
                continue
            a, b = occ[0]
            if " ".join(text[a:b].split()) != " ".join(x.split()):
                problems.append(f"{x!r} is hyphenated at a line end in the text; choose another phrase")
                continue
            spans.append({"start": a, "end": b, "text": text[a:b]})
        dup = exact_duplicates(phrases)
        if dup or len({(s["start"], s["end"]) for s in spans}) != len(spans):
            problems.append(f"a keyphrase is listed twice: {', '.join(dup[:4])}")
        if problems:
            raise Reject("; ".join(problems))
        near = near_duplicates(phrases)
        if near:
            self.note(f"diagnostic: possible near-duplicate keyphrases: {'; '.join(near[:4])}")
        return {"spans": spans, "label_set": None, "ranked": True}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = []
        if len(target["spans"]) != int(rec["parameters"]["k"]):
            p.append("the number of keyphrases is not k")
        for s in target["spans"]:
            if text[s["start"]:s["end"]] != s["text"]:
                p.append(f"{s['text']!r} is not its source span")
        if not target.get("ranked"):
            p.append("keyphrases are ranked")
        return p


# ============================================================================ sum.keywords_generate

KIND_EN = {"keywords": "keywords: single words or short phrases of up to four words (names, terms, subjects)",
           "topic_labels": "topic labels: short descriptions of the topics of two to five words, built "
                           "around a common noun (e.g. \"obecní samospráva\", \"stavba vodovodu\", \"volby "
                           "do Senátu\"); a bare name of a person, place or organization is not a topic label"}
KIND_RANGE = {"keywords": (1, 4), "topic_labels": (2, 5)}
KEYWORDS_PROMPT = """Write {n} {kind} for the Czech text below, as a librarian would assign them to make the text
findable in a search over a digital collection.

Requirements:
- Exactly {n} items, ordered by importance (the most important first).
- Each item in contemporary standard Czech spelling, in the nominative (singular; plural only
  for words used in the plural or for category-like labels), lower case except proper names,
  without a final period. Use contemporary spelling also when the text is historical or contains
  OCR errors.
- Specific to this text: no generic words such as "text", "článek", "informace", "zpráva".
- Different items: not the same word in another form, and no commas inside an item.
- Only what the text is about; nothing that the text does not support.

TEXT:
<<<
{text}
>>>

JSON: {"items": ["...", "..."]}"""


class KeywordsTeacher(TeacherGenerator):
    name = "keywords_teacher"
    version = "2"
    prompt_version = "kw-2"
    max_output_tokens = 400
    SUPPORTED = {"kind": ("keywords", "topic_labels")}
    REQUIRED_PARAMS = ("n",)
    checks = ("exactly n distinct items (case and whitespace normalized)",
              "item length by kind (keywords 1-4 words, topic_labels 2-5 words), no commas, no final period",
              "no letters of another script")
    diagnostics = ("items none of whose words shares a stem with the text (a note when more than half)",
                   "possible near-duplicates (rough stem comparison) and generic words (notes)")
    limitations = ("nominative form and lower case are the teacher's (no UDPipe check)",
                   "relevance and specificity are the teacher's; no Wikipedia category reference, no judge")

    def prompt_template(self):
        return KEYWORDS_PROMPT + repr(KIND_EN)

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(KEYWORDS_PROMPT, n=p["n"], kind=KIND_EN[p.get("kind", "keywords")], text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        items = d.get("items")
        if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
            raise Reject('"items" must be a list of strings')
        items = [" ".join(x.split()).rstrip(".") for x in items]
        p, text = inst["parameters"], inst["input"]["text"]
        n = int(p["n"])
        lo, hi = KIND_RANGE[p.get("kind", "keywords")]
        problems = []
        if len(items) != n:
            problems.append(f"{len(items)} items given, exactly {n} required")
        for x in items:
            if not x:
                problems.append("an empty item")
                continue
            k = len(words(x))
            if not lo <= k <= hi:
                problems.append(f"{x!r} has {k} words; {lo}-{hi} are required")
            if x.lower() in GENERIC:
                self.note(f"diagnostic: generic item {x!r}")
            if "," in x or ";" in x:
                problems.append(f"{x!r} contains a comma; one item per keyword")
            if foreign_letters(x, text):
                problems.append(f"{x!r} contains letters of another script")
        dup = exact_duplicates(items)
        if dup:
            problems.append(f"duplicate items: {', '.join(dup[:4])}")
        if problems:
            raise Reject("; ".join(problems))
        near = near_duplicates(items)
        if near:
            self.note(f"diagnostic: possible near-duplicate items: {'; '.join(near[:4])}")
        text_stems = {_stem(w) for w in words(text)}
        unrelated = [x for x in items if not any(s in text_stems for s in stems(x))]
        if len(unrelated) > len(items) / 2:
            self.note(f"diagnostic: items sharing no stem with the text: {', '.join(unrelated)}")
        return {"items": items, "ordered": True}

    def validate(self, rec, target):
        p = []
        items = target["items"]
        if len(items) != int(rec["parameters"]["n"]):
            p.append("the number of items is not n")
        if exact_duplicates(items):
            p.append("duplicate items")
        return p


SAMPLERS = []
GENERATORS = [KeyphraseTeacher, KeywordsTeacher]
