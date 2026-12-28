"""Text from data and questions for a given answer, with a teacher (#34).

* gen.data_to_text: one real catalogue record (det/records.py: a Wikisource work or a semANT
  Kramerius item) shown as key-value lines, a JSON object, a one-row table or a fact list, in a
  shuffled field order; in `null_share` of the instances a field without a value is shown as
  missing ("–" or null). The teacher writes one sentence or a short paragraph. Checks in code:
  every value is expressed (numbers exactly; words by their stem, so inflected names and titles
  pass), no number and no capitalized name outside the data, a missing field is not mentioned
  ("neuveden", "neznámý", ...), sentence count of the length, Czech script.
* gen.question_for_answer: a passage of 1-6 sentences and an answer span chosen in code: a year,
  a full date, a number with its counted noun, or a name (a run of capitalized words inside a
  sentence); the span occurs once in the passage. The teacher writes the question (and, in
  multiple_choice mode, distractors of the same kind). Checks: one question ending with "?", the
  answer not in the question, the question word fits the answer kind (kdy for dates, kolik or an
  inflected form such as "o kolika", "v kolika" for numbers), with `paraphrased` at most half of its content words from the answer's sentence,
  distractors distinct, of the answer's kind and not in the passage. The catalogue's round-trip
  QA by a judge is not run (a limitation).
"""

from __future__ import annotations

import json
import re

from czech_bench.text import letter_ratio, words
from czech_tasks.render import _md_table

from .. import units
from ..answers import parse_json
from ..det.classification import label_span
from ..det.records import CATALOGUES, catalogue_row
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters

# ============================================================================ gen.data_to_text

NULL_WORDS = re.compile(r"\b(neuveden\w*|neznám\w*|není zn[áa]m\w*|nezn[áa]m\w*|chybí\w*|neurčen\w*|bez autora|"
                        r"anonym\w*|null|není uveden\w*)\b", re.I)


CZECH_LETTERS = set("abcdefghijklmnopqrstuvwxyzáčďéěíňóřšťúůýž")


def non_czech_letters(text: str, source: str) -> list[str]:
    """Letters outside the Czech alphabet that the source does not have ("sprzedaży", "Müllrem")."""
    have = {c.lower() for c in source}
    return sorted({c for c in text if c.isalpha() and c.lower() not in CZECH_LETTERS and c.lower() not in have})


def _stem_match(w: str, out_words: list[str]) -> bool:
    """A word of the data is expressed when an output word shares a prefix with it of at least
    max(3, len - 3) letters (inflection changes the ending: Němcová / Němcové, beletrie /
    beletristické)."""
    w = w.lower()
    need = max(3, len(w) - 3)
    return any(o.lower()[:need] == w[:need] and len(o) >= need for o in out_words)


def value_expressed(value, text: str) -> bool:
    out_words = words(text)
    if isinstance(value, int) or re.fullmatch(r"\d+", str(value)):
        return re.search(rf"(?<!\d){value}(?!\d)", text) is not None
    ws = [w for w in words(str(value)) if len(w) >= 3 or w.isdigit()]
    if not ws:
        return str(value) in text
    return all((re.search(rf"(?<!\d){w}(?!\d)", text) is not None) if w.isdigit() else _stem_match(w, out_words)
               for w in ws)


def extra_facts(record: dict, text: str) -> list[str]:
    """Numbers and capitalized names of the text that the record does not contain."""
    vals = [str(v) for v in record.values() if v is not None]
    data_words = [w for v in vals for w in words(v)]
    data_nums = {n for v in vals for n in re.findall(r"\d+", v)}
    out = [f"number {n}" for n in re.findall(r"\d+", text) if n not in data_nums]
    for s in re.split(r"(?<=[.!?…])\s+", text):
        for w in words(s)[1:]:                       # not the sentence-initial word
            if w[:1].isupper() and w not in data_words and not _stem_match(w, data_words):
                out.append(f"name {w}")
    return out



def render_record(fmt: str, labels: dict, keys: list[str], rec: dict) -> str:
    if fmt == "json":
        return json.dumps({labels[k]: rec[k] for k in keys}, ensure_ascii=False)
    if fmt == "table_row":
        return _md_table([labels[k] for k in keys], [["–" if rec[k] is None else rec[k] for k in keys]])
    if fmt == "key_value_lines":
        return "\n".join(f"{labels[k]}: {'–' if rec[k] is None else rec[k]}" for k in keys)
    if fmt == "fact_list":
        return "\n".join(f"- {labels[k]}: {'–' if rec[k] is None else rec[k]}" for k in keys)
    raise ValueError(f"unknown input format {fmt!r}")


class DataRecord(Sampler):
    """One catalogue record (Wikisource, semANT) with at least `min_fields` values, as the data input
    (see the module docstring)."""
    name = "data_record"
    version = "2"
    SOURCES = ("wikisource", "semant")

    def make(self, ctx, task, spec, doc, stratum):
        if doc["source"] not in self.SOURCES:
            return None
        row = catalogue_row(doc)
        if row is None or any(c in (row.get("název") or "") for c in "/()"):   # a subpage path, a disambiguator
            return None
        labels = {k: label for k, label, _, _ in CATALOGUES[doc["source"]]}
        present = [k for k in labels if row.get(k) is not None]
        missing = [k for k in labels if row.get(k) is None]
        if len(present) < spec.get("min_fields", 3):
            return None
        rng = ctx.rng(task["id"], "fields", doc["id"])
        keys = list(present)
        if missing and rng.random() < spec.get("null_share", 0.2):
            keys.append(rng.choice(missing))
        rng.shuffle(keys)
        p = ctx.parameters(task, spec, doc)
        data = render_record(p["input_format"], labels, keys, row)
        return make_instance(task_id=task["id"], parameters=p, input={"data": data},
                             sources=[source_ref(doc, (0, len(doc["text"])), "context", "catalogue.0")],
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "n_fields": len(present), "has_null": len(keys) > len(present)},
                             derived=[{"field": "data", "kind": "generated", "generator": self.name,
                                       "generator_version": self.version, "method": "deterministic",
                                       "from": ["catalogue.0"], "params": {"catalogue": doc["source"], "keys": keys}}])


def record_of(pool, inst: dict) -> dict:
    """{label: value} of the record an instance shows, recomputed from the catalogue."""
    d = next(x for x in inst["derived"] if x["field"] == "data")
    doc = pool.get(inst["sources"][0]["doc_id"])
    row = catalogue_row(doc)
    if row is None:
        raise Reject("the document has no catalogue record")
    labels = {k: label for k, label, _, _ in CATALOGUES[d["params"]["catalogue"]]}
    keys = d["params"]["keys"]
    if render_record(inst["parameters"]["input_format"], labels, keys, row) != inst["input"]["data"]:
        raise Reject("the data input is not the rendering of the catalogue record")
    return {labels[k]: row.get(k) for k in keys}


DATA_PROMPT = """Write Czech text from the data record below.

DATA ({fmt}):
{data}

Requirements:
- {length}
- Style: {style}.
- Express every value given in the data (names and titles may be inflected; keep numbers as digits).
- Use only the information in the data: add no other facts, names, numbers, dates or places, and do not
  guess what a field means beyond its label.
- A field shown as "–" or null has no value: do not mention it at all (do not write that it is unknown).
- Fluent, natural Czech; do not list the fields.

JSON: {"text": "..."}"""
LENGTH_EN = {"one_sentence": "Exactly one sentence.", "short_paragraph": "A short paragraph of 2-4 sentences."}
STYLE_EN = {"neutral": "neutral, plain", "encyclopedic": "encyclopedic (like a lexicon entry)",
            "news": "news (like a short newspaper notice)"}
FMT_EN = {"key_value_lines": "field: value lines", "json": "a JSON object", "table_row": "a one-row table",
          "fact_list": "a list of facts"}


class DataToTextTeacher(TeacherGenerator):
    name = "data_to_text_teacher"
    version = "4"
    prompt_version = "d2t-1"
    max_output_tokens = 400
    SUPPORTED = {"input_format": ("key_value_lines", "json", "table_row", "fact_list"),
                 "length": ("one_sentence", "short_paragraph"), "style": ("neutral", "encyclopedic", "news")}
    checks = ("every value expressed (numbers exactly, words by stem)", "no number or capitalized name outside "
              "the data", "a missing field not mentioned", "sentence count of the length",
              "Czech script and alphabet (no letters outside it unless the data has them)")
    limitations = ("records are catalogue metadata (3-5 fields), not Wikipedia infoboxes or extracted records",
                   "no judge: added claims without a number or a name (e.g. an invented adjective) are not "
                   "detected", "value matching by stem, not lemmatization (MorfFlex is not available)")

    def prompt_template(self):
        return DATA_PROMPT + repr(LENGTH_EN) + repr(STYLE_EN) + repr(FMT_EN)

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(DATA_PROMPT, fmt=FMT_EN[p["input_format"]], data=inst["input"]["data"],
                      length=LENGTH_EN[p["length"]], style=STYLE_EN[p["style"]])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        text = d.get("text")
        if not isinstance(text, str) or not text.strip():
            raise Reject('"text" must be a non-empty string')
        text = re.sub(r"\s+", " ", text).strip()
        problems = self._problems(inst, text)
        if problems:
            raise Reject("; ".join(problems))
        return {"text": text}

    def _problems(self, inst, text):
        rec = record_of(self.pool, inst)
        p = []
        missing = [k for k, v in rec.items() if v is not None and not value_expressed(v, text)]
        if missing:
            p.append(f"values not expressed: {', '.join(f'{k} = {rec[k]}' for k in missing)}")
        extra = extra_facts(rec, text)
        if extra:
            p.append(f"information not in the data: {', '.join(extra)}")
        m = NULL_WORDS.search(text)
        if m and not any(m.group(0).lower() in str(v).lower() for v in rec.values() if v is not None):
            p.append(f"a missing field is mentioned ({m.group(0)})")
        masked = text
        for v in sorted((str(v) for v in rec.values() if v is not None), key=len, reverse=True):
            masked = masked.replace(v, "hodnota")        # a title like "Sborník ÚVTI. 2" is not two sentences
        n = len(units.sentence_spans(masked))
        want = (1, 1) if inst["parameters"]["length"] == "one_sentence" else (2, 4)
        if not want[0] <= n <= want[1]:
            p.append(f"{n} sentences; the length asks for {want[0]}-{want[1]}")
        bad = foreign_letters(text, inst["input"]["data"]) or non_czech_letters(text, inst["input"]["data"])
        if bad:
            p.append(f"non-Czech letters: {''.join(bad)}")
        return p

    def validate(self, rec, target):
        return self._problems(rec, target["text"])


# ============================================================================ gen.question_for_answer

MONTHS_RE = "ledna|února|března|dubna|května|června|července|srpna|září|října|listopadu|prosince"
DATE = re.compile(rf"\b\d{{1,2}}\. ?(?:{MONTHS_RE}) \d{{4}}\b")
YEAR = re.compile(r"(?<![\d.,])(1[0-9]{3}|20[0-2][0-9])(?![\d.,])")
NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:[  ]\d{3})*(?:,\d+)? (?!(?:" + MONTHS_RE +
                    r"|nebo|než|anebo|až|krát|let|roků|procent)\b)[^\W\d_]{3,}")
# single-word names that are adjectives or possessives ("Národního", "Čingisova") are not answers
_ADJECTIVAL = re.compile(r"(ého|ému|ým|ých|ými|ní|ního|nímu|ském|ská|ský|ské|ského|ova|ovo|ovy|ův|ovu|ových|ově|"
                         r"(?<!ov)á|ý|é)$")
_PRONOUNS = {"Vy", "Vás", "Vám", "Vámi", "Váš", "Vaše", "Vašeho", "Vašemu", "Vaši", "Vašich", "Ty", "Tebe", "Tobě"}
_WORD = re.compile(r"[^\W\d_]+")
# question words of a date / year / number answer (#66, #142 pilot: a correct "Kterého dne …?" or
# "Jaký počet …?" was rejected by the kdy/kolik-only check, the most frequent final rejection)
_WHEN = ("kdy", "od kdy", "do kdy", "odkdy", "dokdy")
_DAY = r"(?:dne|dnu|dni|den|dnem|datum|data|datu|datem)"
_YEARWORD = r"(?:roce|roku|rok|letech|léta|let)"
_WHICH = r"(?:kter|jak)(?:ý|ého|ému|ém|ým|ou|á|é)"
KIND_WORD = {"date": _WHEN, "year": _WHEN, "number": (), "name": ()}
KIND_RE = {"date": re.compile(rf"\b{_WHICH}\s+{_DAY}\b|\b(?:v|ve|k|ke|od|do)\s+{_WHICH}\s+{_DAY}\b", re.I),
           "year": re.compile(rf"\b(?:v|ve|od|do|k|ke|po|před)?\s*{_WHICH}\s+{_YEARWORD}\b", re.I)}
# kolik and its inflected forms (genitive / dative / locative / instrumental "kolika", rarely
# "kolikem"), alone or after a preposition: "O kolika miliardách…?" for an answer "33 miliardách";
# also "jaký počet" and a measure ("Jak vysoký …?", "V jaké vzdálenosti …?" for "250 metrů");
# "kolikrát" asks a multiplier, not a count
KOLIK = re.compile(r"\bkolik(?:a|em)?\b|\b(?:jak|kter)(?:ý|ého|ému|ém|ým)\s+(?:počt|počet)\w*|"
                   r"\bjak\s+(?:daleko|dlouho|vysok|dlouh|velk|širok|hlubok|těžk|star|rychl)\w*|"
                   r"\b(?:v|ve|do|z|ze)\s+jak(?:é|ou)\s+(?:vzdálenost|výš|hloubc|hloubk|délc|délk|rychlost)\w*", re.I)


def asks_kind(q: str, kind: str) -> bool:
    """The question word fits a date / year (kdy, kterého dne, ve kterém roce, …) or number
    (kolik, kolika, jaký počet, …) answer."""
    if kind == "number":
        return bool(KOLIK.search(q))
    low = q.lower()
    if any(low.startswith(w + " ") or f" {w} " in low for w in KIND_WORD[kind]):
        return True
    # a date answer is also asked for by year ("V kterém roce …?" for "3. září 1891" is too broad: no)
    return bool(KIND_RE[kind].search(q)) if kind in KIND_RE else False


QUESTION_TYPE = {"date": "kdy", "year": "kdy", "number": "kolik", "name": "any"}


def _names(text: str) -> list[tuple[int, int]]:
    """Runs of 1-3 capitalized words inside a sentence: the word before the run is a lower-case
    word or a comma (so a sentence-initial word is never taken), the run is separated by single
    spaces and followed by a lower-case word or punctuation."""
    out = []
    for s, e in units.sentence_spans(text):
        ws = list(_WORD.finditer(text, s, e))
        i = 1
        while i < len(ws):
            if not (ws[i].group()[0].isupper() and ws[i].group()[1:].islower() and len(ws[i].group()) > 1):
                i += 1
                continue
            gap = text[ws[i - 1].end():ws[i].start()]
            if not (ws[i - 1].group().islower() and gap in (" ", ", ")):
                i += 1
                continue
            j = i
            while j + 1 < len(ws) and j - i < 2 and text[ws[j].end():ws[j + 1].start()] == " " and \
                    ws[j + 1].group()[0].isupper() and ws[j + 1].group()[1:].islower():
                j += 1
            if j > i or not (_ADJECTIVAL.search(ws[i].group()) or ws[i].group() in _PRONOUNS):
                out.append((ws[i].start(), ws[j].end()))
            i = j + 1
    return out


_NAME_BEFORE = re.compile(r"([A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][^\W\d_]+)[  ]$")


def _part_of_name(text: str, start: int) -> bool:
    """A number right after a capitalized word inside a sentence ("v Praze 10", "mise Apollo
    11") names something; it is not a count (#66). After a sentence-initial word ("Stála 12 000
    korun") it is still a count: a sentence-initial name with a number ("Praha 10 je ...") is
    missed, never a count taken for a name."""
    m = _NAME_BEFORE.search(text, max(0, start - 40), start)
    if not m:
        return False
    before = text[:m.start(1)].rstrip(" \t\"„“(«»")
    return bool(before) and before[-1] not in ".!?…:\n"


# the word after a number that makes no counted noun phrase of the span (#66, #142 pilot: "25
# dramatických" for "25 dramatických her", "20 mnohem", "94 historickém"): an adjectival ending, or
# an adverb / verb that often follows a figure; such a number is no answer candidate
_NOT_COUNTED = re.compile(r"(?:ých|ými|ého|ému|ího|ímu|ích|ími|ém|ým|ský|ská|ské|ští|cký|cká|cké|ný|ná|né|"
                          r"ový|ová|ové)$")
_AFTER_FIGURE = {"mnohem", "více", "méně", "víc", "míň", "přibližně", "zhruba", "asi", "téměř", "skoro", "už", "již",
                 "jen", "pouze", "také", "taky", "ještě", "celkem", "dalších", "další", "byl", "byla", "bylo", "byly",
                 "je", "jsou", "bude", "budou", "má", "mají", "měl", "měla", "měli", "přijede", "přijel", "odjede"}


def counted_word(w: str) -> bool:
    """The word after a number can be its counted noun (a noun form, not an adjective, adverb or verb)."""
    lw = w.lower()
    return lw not in _AFTER_FIGURE and not _NOT_COUNTED.search(lw)


def answer_candidates(text: str) -> list[tuple[str, int, int]]:
    """(kind, start, end) of every candidate answer span; dates first, so a year inside a date
    is not a separate candidate. A number or year that is part of a name ("v Praze 10 bylo", "Natura
    2000") is not a candidate, nor a number whose next word is no counted noun ("25 dramatických")."""
    out, taken = [], []
    found = [("date", m.span()) for m in DATE.finditer(text)] + \
        [("year", m.span(1)) for m in YEAR.finditer(text) if not _part_of_name(text, m.start(1))] + \
        [("number", m.span()) for m in NUMBER.finditer(text)
         if m.group().split()[-1].islower() and counted_word(m.group().split()[-1])
         and not _part_of_name(text, m.start())] + \
        [("name", sp) for sp in _names(text)]
    for kind, (a, b) in found:
        if any(a < y and x < b for x, y in taken):
            continue
        out.append((kind, a, b))
        taken.append((a, b))
    return out


def _sentence_of(text: str, a: int) -> str:
    for s, e in units.sentence_spans(text):
        if s <= a < e:
            return text[s:e]
    return text


class AnswerPassage(Sampler):
    """A passage of 1-6 sentences and one answer span (see the module docstring); the span's kind
    sets question_type (kdy / kolik / any). Passages with another candidate of the same kind are
    preferred in `confusable_share` of the instances."""
    name = "answer_passage"
    version = "3"           # 2: a number after a capitalized word ("Praha 10") is not a count (#66); 3: nor a year
    #                         ("Natura 2000"), nor a number before an adjective/adverb/verb ("25 dramatických") (#142 pilot)

    def make(self, ctx, task, spec, doc, stratum):
        span = label_span(ctx, task, spec, doc)
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if len(units.sentence_spans(text)) > 6 or letter_ratio(text) < 0.7:
            return None
        cands = [c for c in answer_candidates(text) if text.count(text[c[1]:c[2]]) == 1]
        if not cands:
            return None
        rng = ctx.rng(task["id"], "answer", doc["id"])
        if all(c[0] == "name" for c in cands) and rng.random() < spec.get("name_only_skip", 0.5):
            return None                    # most passages have only names: keep dates and numbers frequent
        kinds = {}
        for c in cands:
            kinds.setdefault(c[0], []).append(c)
        conf = [c for c in cands if len(kinds[c[0]]) > 1]
        pool = conf if conf and rng.random() < spec.get("confusable_share", 0.3) else cands
        kind = rng.choice(sorted({c[0] for c in pool}))          # kinds evenly, not names everywhere
        kind, a, b = rng.choice([c for c in pool if c[0] == kind])
        p = ctx.parameters(task, spec, doc)
        p["question_type"] = QUESTION_TYPE[kind]
        if p.get("mode") != "multiple_choice":
            p.pop("n_distractors", None)
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "answer": text[a:b]},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "answer_kind": kind, "confusable": len(kinds[kind]) > 1},
                             derived=[{"field": "answer", "kind": "given", "rule": f"answer_{kind}",
                                       "start": a, "end": b}])


QFA_PROMPT = """Write a Czech question about the text below whose correct answer is exactly "{answer}".

TEXT:
<<<
{text}
>>>

Requirements:
- One question ending with "?", answerable from the text alone, with exactly "{answer}" as its answer.
- It must be specific enough that no other part of the text answers it (the text may mention other
  {kind_en}).
- Do not include the answer in the question.
- The answer stays exactly "{answer}", in the form it has in the text. Phrase the question so that
  this form is its grammatically fitting short answer: the question word in the same case, with the
  same preposition if any (e.g. "Koho …?", not "Kdo …?", for an accusative "Warrena Hastingse";
  "Kolik osob …?" for "8 osob"; "O kolika miliardách …?" for "33 miliardách").{type_rule}{paraphrase}{mc}

JSON: {"otazka": "..."{mc_json}}"""
PARAPHRASE_EN = ("\n- Use your own wording: do not copy the phrasing of the sentence that contains the answer "
                 "(reuse at most a few of its words).")
MC_EN = ("\n- Also write {n} wrong options (distraktory) of the same kind as the answer ({kind_en}), "
         "plausible but not supported by the text and not mentioned in it, all different.")
KIND_EN = {"date": "dates", "year": "years", "number": "numbers", "name": "names"}
TYPE_EN = {"kdy": '\n- Ask with "Kdy" or a phrase like "V kterém roce".', "kdy_date": '\n- Ask with "Kdy" or "Kterého dne".', "kolik": '\n- Ask with "Kolik", or with the form of it that fits the case of the answer, alone or after a '
                    'preposition ("kolika", "o kolika", "v kolika", "s kolika"), e.g. "O kolika miliardách se jednalo?" '
                    'for the answer "33 miliardách".',
           "any": ""}


_DANGLING = {"v", "ve", "na", "k", "ke", "s", "se", "z", "ze", "o", "u", "do", "od", "po", "pro", "za", "jako", "a",
             "nebo", "než", "při", "před", "mezi", "nad", "pod"}


def dangling_ok(q: str) -> bool:
    w = words(q)
    return len(w) >= 3 and w[-1].lower() not in _DANGLING


def content_words(s: str) -> set[str]:
    return {w.lower() for w in words(s) if len(w) >= 4}


class QuestionTeacher(TeacherGenerator):
    name = "question_teacher"
    version = "3"           # 3: question words kterého dne / ve kterém roce / jaký počet / jak vysoký accepted (#66, #142 pilot)
    prompt_version = "qfa-3"        # 3: the question word agrees with the case of the stored answer
    max_output_tokens = 300
    SUPPORTED = {"mode": ("question", "multiple_choice"), "question_type": ("any", "kdy", "kolik"),
                 "paraphrased": (True, False)}
    checks = ('one question ending with "?", not with a preposition; the answer not in it; the question word fits '
              'a date or number answer', "Czech alphabet (no letters that neither the passage nor the answer has)",
              "paraphrased: at most half of the question's content words from the answer's sentence",
              "distractors: n, distinct, not the answer, not in the passage, of the answer's kind")
    limitations = ("no round-trip QA by a judge: answerability and specificity are the teacher's",
                   "answer spans by patterns (dates, years, numbers, capitalized names), not NameTag/UDPipe")

    def prompt_template(self):
        return QFA_PROMPT + PARAPHRASE_EN + MC_EN + repr(TYPE_EN) + repr(KIND_EN)

    def _kind(self, inst):
        return next(d["rule"] for d in inst["derived"] if d["field"] == "answer").removeprefix("answer_")

    def request(self, inst):
        p, kind = inst["parameters"], self._kind(inst)
        mc = p.get("mode") == "multiple_choice"
        prompt = fill(QFA_PROMPT, answer=inst["input"]["answer"], text=inst["input"]["text"], kind_en=KIND_EN[kind],
                      type_rule=TYPE_EN["kdy_date" if p.get("question_type") == "kdy" and kind == "date"
                                        else p.get("question_type", "any")],
                      paraphrase=PARAPHRASE_EN if p.get("paraphrased") else "",
                      mc=fill(MC_EN, n=p.get("n_distractors", 3), kind_en=KIND_EN[kind]) if mc else "",
                      mc_json=', "distraktory": ["...", "..."]' if mc else "")
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        q = d.get("otazka")
        if not isinstance(q, str) or not q.strip():
            raise Reject('"otazka" must be a non-empty string')
        q = re.sub(r"\s+", " ", q).strip()
        mc = inst["parameters"].get("mode") == "multiple_choice"
        dis = d.get("distraktory") if mc else None
        if mc:
            if not isinstance(dis, list) or not all(isinstance(x, str) and x.strip() for x in dis):
                raise Reject('"distraktory" must be a list of strings')
            dis = [re.sub(r"\s+", " ", x).strip() for x in dis]
        target = {"fields": {"otazka": {"type": "str"}, "odpoved": {"type": "str", "verbatim": True},
                             "distraktory": {"type": "list"}},
                  "records": [{"otazka": q, "odpoved": inst["input"]["answer"], "distraktory": dis}]}
        problems = self._problems(inst, target)
        if problems:
            raise Reject("; ".join(problems))
        return target

    def _problems(self, inst, target):
        p = []
        r = target["records"][0]
        q, ans, text = r["otazka"], inst["input"]["answer"], inst["input"]["text"]
        params, kind = inst["parameters"], self._kind(inst)
        d = next(x for x in inst["derived"] if x["field"] == "answer")
        if r["odpoved"] != ans or text[d["start"]:d["end"]] != ans or text.count(ans) != 1:
            p.append("the answer is not the given span (once in the text)")
        if not q.endswith("?") or q.count("?") != 1:
            p.append("not one question ending with a question mark")
        if ans.lower() in q.lower():
            p.append("the question contains the answer")
        qt = params.get("question_type", "any")
        if qt != "any" and not asks_kind(q, kind):
            p.append(f"the question does not ask {qt} ({kind} answer)")
        if params.get("paraphrased"):
            cw = content_words(q) - content_words(ans)
            sent = content_words(_sentence_of(text, text.find(ans)))
            if cw and len(cw & sent) / len(cw) > 0.5:
                p.append("the question copies the wording of the answer's sentence (more than half of its content "
                         "words); rephrase it")
        if params.get("mode") == "multiple_choice":
            dis = r["distraktory"] or []
            n = params.get("n_distractors", 3)
            if len(dis) != n or len({x.lower() for x in dis}) != n:
                p.append(f"{n} distinct distractors are required")
            if any(x.lower() == ans.lower() for x in dis):
                p.append("a distractor equals the answer")
            if any(x in text for x in dis):
                p.append("a distractor occurs in the text")
            if kind in ("date", "year", "number") and not all(re.search(r"\d", x) for x in dis):
                p.append("the distractors must be of the answer's kind (with digits)")
            if kind == "date" and not all(DATE.fullmatch(x) for x in dis):
                p.append("the distractors must be full dates like the answer")
            if kind == "name" and not all(x[:1].isupper() for x in dis):
                p.append("the distractors must be names like the answer")
        elif r["distraktory"] is not None:
            p.append("distractors in question mode")
        if not dangling_ok(q):
            p.append("the question ends with a preposition or a conjunction")
        bad = foreign_letters(q + " ".join(r["distraktory"] or []), text) or \
            non_czech_letters(q + " ".join(r["distraktory"] or []), text + ans)
        if bad:
            p.append(f"non-Czech letters: {''.join(bad)}")
        return p

    def validate(self, rec, target):
        return self._problems(rec, target)


SAMPLERS = [DataRecord(), AnswerPassage()]
GENERATORS = [DataToTextTeacher, QuestionTeacher]
