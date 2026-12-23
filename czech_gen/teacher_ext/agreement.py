"""Label tasks with two teacher runs that must agree (#34).

* cls.genre_register, dimension register or document_type: one passage and a label set; register
  labels are Czech functional styles (the catalogue's four, or six), document types are drawn from
  an inventory (DOC_TYPES), the types likely for the document's genre offered in `hint_share` of the
  instances (the label still comes from the teacher).
* cls.sentiment_stance, dimension sentiment, emotion or rhetorical_intent: one passage and the
  catalogue's label set of the dimension. Stance towards a target is not generated.
* cls.text_type: 1-5 consecutive paragraphs of one news, periodical, web or discussion document,
  each labelled zpráva / názor / reklama / citace (plus optional added types) or jiné.

Every instance gets two independent teacher requests: the labels listed in the student's order
with one wording, and in reversed order with another wording. A record is kept only when both runs
give the same labels (for text_type: for every paragraph); a disagreement rejects the record (the
catalogue's judge for disagreements is not run). Mechanical checks: labels from the set, single vs
multi label, "jiné" / "nelze určit" only alone, citace only for a paragraph mostly inside
quotation marks.
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, words

from .. import units
from ..answers import parse_json
from ..det.classification import label_span
from ..interfaces import Reject, Sampler, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .classify import _labels

OTHER = "jiné"
UNDECIDED = "nelze určit"
ALONE = (OTHER, UNDECIDED)

REGISTERS = {
    "spisovný neutrální": "standard written Czech without a marked style (ordinary informative text)",
    "odborný": "specialist or scientific style: terms, precise definitions, impersonal",
    "úřední": "administrative or legal style: fixed formulas, regulations, official communication",
    "hovorový": "colloquial or spoken style: informal forms, conversational phrasing",
    "publicistický": "journalistic style: news reporting, commentary, persuasive press language",
    "umělecký": "literary/artistic style: fiction, poetry, expressive imagery",
}
REGISTER_SETS = {"basic": ["spisovný neutrální", "odborný", "úřední", "hovorový"], "extended": list(REGISTERS)}

DOC_TYPES = {
    "dopis": "a letter addressed to someone",
    "zápis ze schůze": "minutes of a meeting",
    "inzerát": "an advertisement or classified ad",
    "recenze": "a review of a book, film, product, performance",
    "návod": "instructions or a how-to",
    "zákon nebo vyhláška": "a law, decree, regulation or official notice of rules",
    "kázání": "a sermon",
    "zpráva o události": "a news report about an event",
    "komentář": "an opinion piece, editorial or commentary",
    "životopis": "a biography",
    "encyklopedické heslo": "an encyclopedia entry",
    "povídka nebo román": "narrative fiction (a story or a novel excerpt)",
    "báseň": "a poem",
    "projev": "a speech (e.g. in parliament)",
    "rozhovor": "an interview or a conversation transcript",
    "diskusní příspěvek": "a post in an online discussion",
    "odborný článek": "a scientific or specialist article",
}
LIKELY_TYPES = {
    "news": ["zpráva o události", "komentář", "rozhovor", "inzerát"],
    "periodical": ["zpráva o události", "komentář", "odborný článek", "inzerát", "recenze"],
    "fiction": ["povídka nebo román", "báseň", "dopis"],
    "nonfiction": ["životopis", "odborný článek", "dopis", "kázání"],
    "scientific": ["odborný článek", "encyklopedické heslo"],
    "administrative": ["zákon nebo vyhláška", "zápis ze schůze", "projev"],
    "spoken": ["rozhovor", "diskusní příspěvek", "projev"],
    "encyclopedic": ["encyklopedické heslo", "životopis"],
    "web": ["diskusní příspěvek", "recenze", "návod", "zpráva o události"],
}

SENTIMENT_SETS = {
    ("sentiment", "3_way"): ["pozitivní", "negativní", "neutrální"],
    ("sentiment", "with_mixed"): ["pozitivní", "negativní", "neutrální", "smíšený"],
    ("emotion", None): ["radost", "smutek", "hněv", "strach", "překvapení", "znechucení", "žádná"],
    ("rhetorical_intent", None): ["informovat", "přesvědčit", "kritizovat", "vyzvat k činu", "pobavit", "jiné"],
}
SENTIMENT_EN = {
    "sentiment": "the overall sentiment (evaluation) the author expresses: positive, negative, neutral (no "
                 "evaluation) or mixed (both clearly positive and clearly negative evaluation)",
    "emotion": "the dominant emotion the text expresses; žádná = no emotion is expressed",
    "rhetorical_intent": "the main communicative intent of the author: inform, persuade, criticize, call to "
                         "action, entertain, or other",
}

TEXT_TYPES = {"zpráva": "factual reporting of events or facts",
              "názor": "the author's opinion, evaluation or commentary",
              "reklama": "an advertisement or promotion of goods or services",
              "citace": "mostly a quotation of someone's words (direct speech in quotation marks)"}
TEXT_TYPE_EXTRA = {"oznámení": "an announcement or invitation (event, meeting, notice to the public)",
                   "úřední vyhláška": "an official decree or notice of an authority",
                   "výzva": "an appeal calling readers to do something"}
_QUOTE = re.compile(r"„[^„“]*“|\"[^\"]*\"|»[^»«]*«|“[^“”]*”")


def quoted_share(text: str) -> float:
    """The share of the text's characters inside quotation marks."""
    return sum(len(m.group()) for m in _QUOTE.finditer(text)) / max(1, len(text))


def names_of(given: str) -> list[str]:
    return [x.strip() for x in given.split(",") if x.strip()]


# ============================================================================ samplers

class LabelPassage(Sampler):
    """A clean passage (det.classification.label_span) with the label set of the record's
    dimension (see the module docstring)."""
    name = "label_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        span = label_span(ctx, task, spec, doc)
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        p = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "labels", doc["id"])
        dim = p.get("dimension")
        hint = None
        if task["id"] == "cls.genre_register" and dim == "register":
            names = list(REGISTER_SETS[spec.get("register_set") or rng.choice(["basic", "extended"])])
            rng.shuffle(names)
            names.append(OTHER)
        elif task["id"] == "cls.genre_register" and dim == "document_type":
            likely = LIKELY_TYPES.get(doc.get("genre"), [])
            size = rng.randint(5, 8)
            if likely and rng.random() < spec.get("hint_share", 0.7):
                hint = "hinted"
                rest = [t for t in DOC_TYPES if t not in likely]
                rng.shuffle(rest)
                names = likely[:size - 1] + rest[:max(1, size - 1 - len(likely))]
            else:
                hint = "random"
                names = list(DOC_TYPES)
                rng.shuffle(names)
                names = names[:size - 1]
            rng.shuffle(names)
            names.append(OTHER)
        elif task["id"] == "cls.sentiment_stance":
            gran = p.get("granularity") if dim == "sentiment" else None
            names = list(SENTIMENT_SETS[(dim, gran)])
        else:
            return None
        if task["id"] == "cls.genre_register":
            p["label_source"] = "teacher"
        strata = {**stratum, **({"label_hint": hint} if hint else {})}
        inp = {"text": text, "label_set": ", ".join(names)}
        if task["id"] == "cls.sentiment_stance":
            inp = {"text": text, "target": None, "label_set": ", ".join(names)}
        return make_instance(task_id=task["id"], parameters=p, input=inp,
                             sources=[source_ref(doc, span, "main", "text")],
                             sampler=self.info(), seed=ctx.seed, strata=strata,
                             derived=[{"field": "label_set", "kind": "given", "rule": f"{dim}_labels"}])


class TextTypeItems(Sampler):
    """n_items (1-5) consecutive paragraphs of one news, periodical, web or discussion document,
    10-150 words each; the label set zpráva, názor, reklama, citace, optionally 1-2 added types
    (`extra_share`), and jiné."""
    name = "text_type_items"
    version = "1"

    GENRES = ("news", "periodical", "web", "spoken")

    def make(self, ctx, task, spec, doc, stratum):
        if doc.get("genre") not in self.GENRES:
            return None
        lo, hi = spec.get("item_words", [10, 150])
        blocks = [(a, b) for a, b in units.block_spans(doc["text"])
                  if lo <= len(words(doc["text"][a:b])) <= hi and letter_ratio(doc["text"][a:b]) >= 0.7]
        p = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "items", doc["id"])
        n = p.get("n_items")
        n = int(n) if isinstance(n, int) else rng.randint(1, 5)
        runs = [blocks[i:i + n] for i in range(len(blocks) - n + 1)
                if all(blocks[i + k + 1][0] - blocks[i + k][1] < 20 for k in range(n - 1))]
        runs = [r for r in runs if spec["length_words"][0] <= sum(len(words(doc["text"][a:b])) for a, b in r)
                <= spec["length_words"][1]]
        if not runs:
            return None
        run = runs[int(ctx.u(task["id"], "pos", doc["id"]) * len(runs))]
        texts = [doc["text"][a:b] for a, b in run]
        if len(set(texts)) != n or not all(ctx.text_ok(t, spec) for t in texts):
            return None
        names = list(TEXT_TYPES)
        if rng.random() < spec.get("extra_share", 0.3):
            extra = list(TEXT_TYPE_EXTRA)
            rng.shuffle(extra)
            names += extra[:rng.randint(1, 2)]
        names.append(OTHER)
        ids = [item_id(doc["id"], a, b) for a, b in run]
        p.update(n_items=n)
        return make_instance(task_id=task["id"], parameters=p,
                             input={"items": dict(zip(ids, texts)), "label_set": ", ".join(names)},
                             sources=[source_ref(doc, s, "main", f"items.{i}") for i, s in zip(ids, run)],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "label_set", "kind": "given", "rule": "text_type_labels"}])


# ============================================================================ generators

PASSAGE_PROMPT = """{task}

Labels:
{labels}

- Choose exactly one label{alone}.
- Use the label name exactly as listed (without the explanation after the dash).
- Judge the text as a whole, not single words.

TEXT:
<<<
{text}
>>>

JSON: {"label": "..."}"""
PASSAGE_PROMPT_B = """Read the Czech text and decide {question}

TEXT:
<<<
{text}
>>>

Possible answers (use one of these names exactly):
{labels}

Rules: exactly one answer{alone}. Base it on the whole text.

JSON: {"label": "..."}"""


class TwoRunLabels(TeacherGenerator):
    """Two requests with the labels in two orders and two wordings; kept on agreement."""
    method = "teacher"
    max_output_tokens = 200
    alone = ALONE

    def labels(self, inst) -> list[str]:
        return names_of(inst["input"]["label_set"])

    def glossary(self, inst) -> dict:
        return {}

    def _lines(self, names, gloss):
        return "\n".join(f"- {n} — {gloss[n]}" if n in gloss else f"- {n}" for n in names)

    def describe(self, inst) -> tuple[str, str]:
        """(task sentence of wording A, question of wording B)."""
        raise NotImplementedError

    def _alone(self, names):
        a = [x for x in self.alone if x in names]
        return f'; "{a[0]}" means that none of the other labels fits' if a and a[0] == OTHER else \
            (f'; "{a[0]}" when the text does not allow a decision' if a else "")

    def requests(self, inst):
        names, gloss = self.labels(inst), self.glossary(inst)
        task, question = self.describe(inst)
        a = fill(PASSAGE_PROMPT, task=task, labels=self._lines(names, gloss), alone=self._alone(names),
                 text=inst["input"]["text"])
        b = fill(PASSAGE_PROMPT_B, question=question, labels=self._lines(list(reversed(names)), gloss),
                 alone=self._alone(names), text=inst["input"]["text"])
        return {k: {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": v}],
                    "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature} for k, v in (("a", a), ("b", b))}

    def prompt_template(self):
        return PASSAGE_PROMPT + PASSAGE_PROMPT_B

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        return _labels({"label": d.get("label", d.get("labels"))}, "label", self.labels(inst), False, self.alone)

    def combine(self, inst, values):
        if values["a"] != values["b"]:
            raise Reject(f"the two teacher runs disagree: {values['a'][0]} / {values['b'][0]}")
        return {"labels": values["a"], "label_set": self.labels(inst), "multi_label": False, "per_item": None}

    def validate(self, rec, target):
        p = []
        names = self.labels(rec)
        if target["label_set"] != names:
            p.append("the label set is not the given one")
        if len(target["labels"]) != 1 or target["labels"][0] not in names:
            p.append("not exactly one label from the set")
        return p


class RegisterTeacher(TwoRunLabels):
    """cls.genre_register, dimension register or document_type."""
    name = "genre_register_teacher"
    version = "1"
    prompt_version = "register-1"
    SUPPORTED = {"dimension": ("register", "document_type"), "label_source": ("teacher",),
                 "label_names": ("czech_default",)}
    checks = ("two runs (label orders and wordings differ) give the same label; label from the set; jiné only "
              "alone",)
    limitations = ("no judge for disagreements: they are rejected", "difficulty is not generated",
                   "label sets come from fixed inventories (6 functional styles, 17 document types)")

    def glossary(self, inst):
        return REGISTERS if inst["parameters"]["dimension"] == "register" else DOC_TYPES

    def describe(self, inst):
        if inst["parameters"]["dimension"] == "register":
            return ("Classify the functional style (register) of the Czech text below.",
                    "which functional style (register) it is written in.")
        return ("Classify what kind of document the Czech text below is (or is an excerpt of).",
                "what kind of document it is (or is an excerpt of).")


class SentimentTeacher(TwoRunLabels):
    """cls.sentiment_stance, dimension sentiment, emotion or rhetorical_intent."""
    name = "sentiment_teacher"
    version = "1"
    prompt_version = "sentiment-1"
    SUPPORTED = {"dimension": ("sentiment", "emotion", "rhetorical_intent"), "granularity": ("3_way", "with_mixed")}
    checks = ("two runs (label orders and wordings differ) give the same label; label from the set",)
    limitations = ("stance towards a given target is not generated",
                   "no calibration on czech_sentiment (not available) and no judge for smíšený: both runs "
                   "must give it",
                   "5_way granularity is not generated")

    def describe(self, inst):
        d = SENTIMENT_EN[inst["parameters"]["dimension"]]
        return (f"Classify {d} of the Czech text below.", f"{d}.")

    def _alone(self, names):
        return ""


ITEMS_PROMPT = """{task}

Labels:
{labels}

- {mode}
- Use the label names exactly as listed (without the explanation after the dash).
- "jiné": the paragraph is none of the types; use it only alone.

PARAGRAPHS:
{items}

JSON: {"paragraphs": {"1": ["..."], "2": ["..."]}}"""
MODE = {False: "Give exactly one label per paragraph.",
        True: "Give every label that applies to a paragraph (e.g. a quoted opinion is both citace and názor)."}


class TextTypeTeacher(TwoRunLabels):
    """cls.text_type: every paragraph labelled in both runs, the same way."""
    name = "text_type_teacher"
    version = "1"
    prompt_version = "text-type-1"
    max_output_tokens = 400
    SUPPORTED = {"multi_label": (False, True)}
    checks = ("two runs (label orders and wordings differ) label every paragraph the same; labels from the set; "
              "jiné only alone; citace only for a paragraph at least 60 % inside quotation marks",)
    limitations = ("no rubric or layout labels: teacher labels only", "paragraphs come from one document")

    def glossary(self, inst):
        return {**TEXT_TYPES, **TEXT_TYPE_EXTRA}

    def requests(self, inst):
        names, gloss = self.labels(inst), self.glossary(inst)
        items = "\n\n".join(f"[{i}]\n{t}" for i, t in enumerate(inst["input"]["items"].values(), 1))
        multi = bool(inst["parameters"].get("multi_label", False))
        out = {}
        for part, order, task in (("a", names, "Label the type of each Czech newspaper/web paragraph below."),
                                  ("b", list(reversed(names[:-1])) + names[-1:],
                                   "For every paragraph below decide what kind of text it is.")):
            prompt = fill(ITEMS_PROMPT, task=task, labels=self._lines(order, gloss), mode=MODE[multi], items=items)
            out[part] = {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                      {"role": "user", "content": prompt}],
                         "response_format": JSON_FORMAT,
                         "max_output_tokens": max(self.max_output_tokens, 60 * len(inst["input"]["items"])),
                         "temperature": self.temperature}
        return out

    def prompt_template(self):
        return ITEMS_PROMPT + repr(MODE)

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got = d.get("paragraphs")
        keys = list(inst["input"]["items"])
        if not isinstance(got, dict):
            raise Reject('"paragraphs" must be an object mapping each paragraph number to its labels')
        want = {str(i) for i in range(1, len(keys) + 1)}
        have = {str(k).strip("[] ") for k in got}
        if have != want:
            raise Reject(f"label paragraphs 1-{len(keys)}, each exactly once")
        names = self.labels(inst)
        multi = bool(inst["parameters"].get("multi_label", False))
        per, problems = {}, []
        for k, v in got.items():
            i = int(str(k).strip("[] "))
            try:
                labs = _labels({"l": v}, "l", names, multi, (OTHER,))
            except Reject as e:
                problems.append(f"paragraph {i}: {e}")
                continue
            if "citace" in labs and quoted_share(inst["input"]["items"][keys[i - 1]]) < 0.6:
                problems.append(f"paragraph {i}: citace only for a paragraph that is mostly a quotation "
                                "in quotation marks")
            per[keys[i - 1]] = labs
        if problems:
            raise Reject("; ".join(problems))
        return {k: per[k] for k in keys}

    def combine(self, inst, values):
        diff = [i for i, k in enumerate(values["a"], 1) if values["a"][k] != values["b"][k]]
        if diff:
            raise Reject(f"the two teacher runs disagree on paragraph(s) {', '.join(map(str, diff))}")
        return {"per_item": values["a"], "labels": None, "label_set": self.labels(inst),
                "multi_label": bool(inst["parameters"].get("multi_label", False))}

    def validate(self, rec, target):
        p = []
        names = self.labels(rec)
        if target["label_set"] != names or names[-1] != OTHER:
            p.append("the label set is not the given one ending with jiné")
        if set(target["per_item"]) != set(rec["input"]["items"]):
            p.append("not every paragraph labelled exactly once")
        for k, labs in target["per_item"].items():
            if not labs or any(x not in names for x in labs):
                p.append(f"{k}: labels outside the set")
            if not target["multi_label"] and len(labs) != 1:
                p.append(f"{k}: several labels in a single-label record")
            if OTHER in labs and len(labs) > 1:
                p.append(f"{k}: jiné combined with another label")
            if "citace" in labs and quoted_share(rec["input"]["items"][k]) < 0.6:
                p.append(f"{k}: citace for a paragraph mostly outside quotation marks")
        return p


SAMPLERS = [LabelPassage(), TextTypeItems()]
GENERATORS = [RegisterTeacher, SentimentTeacher, TextTypeTeacher]
