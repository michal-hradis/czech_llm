"""Lexical tasks on dataset sentences with Czech Wiktionary as the grounding (#34, trial routes),
and hist.archaism_explain for expressions attested in Wiktionary with an archaic label.

The Wiktionary entries are resource documents of the pool (czech_gen.wiktionary; run config
`resource_documents: [wiktionary]`); candidate senses and definitions are quoted as spans of
them. Which documents may be sent to the teacher is the run's source policy (czech_gen.policy:
a hosted teacher needs `redistribution: [allowed]`; the local production teacher may read every
class); the samplers only keep Wiktionary entries out of the main inputs.

* lex.word_sense, route teacher (`corpus_sense_context` -> `sense_teacher`): a sentence with a
  word that is a form (title or inflection-table form) of exactly one Wiktionary title among all
  entries, of a content part of speech with 2-5 usable senses; all its senses are the candidates
  (random order). Two requests (sense orders and wordings differ) must name the same sense;
  "none" skips the record (the instance promised the correct sense), "unclear" or a
  disagreement rejects it.
* lex.lexical_relations, route teacher (`corpus_relation_context` -> `relation_fit_teacher`): the
  same kind of word with at least two senses and the unlabelled Wiktionary synonyms (or
  antonyms) of all senses as candidates; two requests select the candidates that fit the word's
  meaning in the sentence; the items are the candidates both select, in Wiktionary order (an
  empty intersection skips). The teacher adds no words of its own.
* lex.expression_explain, route teacher (`corpus_phrase_context` -> `phrase_explain_teacher`): a
  sentence containing a Wiktionary phrase entry (stem matching, `phrase_pattern`), the
  definitions given to the teacher; literal or unclear uses are skipped, the explanation must
  stay within the definition (`consistency`).
* hist.archaism_explain, mode given_expressions (`archaism_candidates` -> `archaism_gloss_teacher`):
  words of a historical Wikisource passage that are forms of a Wiktionary entry whose senses are
  all archaic (zast., arch., dř., stč., poněk. zast.; dialect senses aside); the teacher glosses
  each in context from the archaic definitions; a word whose archaic sense does not fit skips the
  record; glosses must share a stem with the chosen definition.
"""

from __future__ import annotations

import re

from czech_bench.text import strip_diacritics, words

from .. import units
from ..answers import parse_json
from ..det.common import DetSampler
from ..interfaces import Reject, Skip, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from ..wiktionary import ARCHAIC, STOP, stems, usable  # noqa: F401  (STOP, stems: re-exported)
from .common import foreign_letters

SOURCE = "wiktionary"
CONTENT_POS = ("podstatné jméno", "přídavné jméno", "sloveso", "příslovce")
PHRASE_POS = ("idiom", "fráze", "přísloví", "rčení", "úsloví", "pořekadlo", "slovní spojení", "idiomatická fráze",
              "sousloví")
IDIOM_POS = ("idiom", "fráze", "přísloví", "rčení", "úsloví", "pořekadlo", "idiomatická fráze")
# a "slovní spojení" starting with one of these is a function phrase (a to, mimo jiné, na rozdíl od,
# dejme tomu): its "meaning" is a discourse role, and the trial glosses restated the sentence
FUNCTION_START = ("a", "i", "ani", "ale", "na", "v", "ve", "mimo", "s", "se", "z", "ze", "k", "ke", "o", "po", "za",
                  "do", "od", "pro", "při", "bez", "dejme", "jak", "tak", "to", "co", "že", "aby", "než")
DIALECT = ("nář.", "obl.", "Mor.", "Slez.", "Čech.", "chods.")
MAX_GLOSS_WORDS = 12
_WORD = re.compile(r"[^\W\d_]+")


def main_doc(doc: dict) -> bool:
    """A dataset document (not a Wiktionary entry) may be a main input; the redistribution class is
    the run's policy (czech_gen.policy), not the sampler's."""
    return doc.get("source") != SOURCE


def consistency(gloss: str, definition: str, context: str = "", expression: str = "") -> tuple[int, float]:
    """(content stems the gloss shares with the definition, share of the gloss's content stems
    found in neither the definition, the context nor the expression)."""
    g = stems(gloss)
    d = stems(definition)
    known = d | stems(context) | stems(expression)
    if not g:
        return 0, 0.0
    return len(g & d), len(g - known) / len(g)


# ----------------------------------------------------------------------------- the lexicon

class Lexicon:
    """Indexes of the pool's Wiktionary documents: form -> (component, part of speech) groups,
    phrase entries, archaic entries."""

    def __init__(self, pool):
        self.groups: dict[tuple, list[dict]] = {}
        self.forms: dict[str, set] = {}
        for d in pool.eligible({"source": [SOURCE]}):
            m = d.get("wiktionary")
            if m is None:
                continue
            key = (d["component"], m["pos"])
            self.groups.setdefault(key, []).append(d)
            for f in {m["title"], *m["forms"]}:
                self.forms.setdefault(f.lower(), set()).add(key)
        self._phrases = None
        self._archaic = None

    # ---- senses
    def senses(self, key) -> list[tuple[dict, int]]:
        """Usable senses of a group with distinct definitions (as det.wiktionary_lex.senses_of)."""
        out, seen = [], {}
        for d in self.groups.get(key, []):
            for k, s in enumerate(d["wiktionary"]["senses"]):
                if usable(s):
                    t = d["text"][s["definition"][0]:s["definition"][1]].casefold()
                    seen[t] = seen.get(t, 0) + 1
                    out.append((d, k, t))
        return [(d, k) for d, k, t in out if seen[t] == 1]

    def word_group(self, form: str):
        """The one content group a lower-case form belongs to, or None (ambiguous or unknown)."""
        keys = self.forms.get(form)
        if not keys or len(keys) != 1:
            return None
        key = next(iter(keys))
        return key if key[1] in CONTENT_POS else None

    # ---- phrases
    def phrases(self) -> dict[str, list[tuple]]:
        """key stem -> [(group key, title, compiled pattern)] of phrase entries (2+ words, not
        capitalized, with a usable sense)."""
        if self._phrases is None:
            idx: dict[str, list[tuple]] = {}
            for key, docs in self.groups.items():
                if key[1] not in PHRASE_POS:
                    continue
                title = docs[0]["wiktionary"]["title"]
                ws = _WORD.findall(title)
                if len(ws) < 2 or title[:1].isupper() or not self.senses(key):
                    continue
                if key[1] not in IDIOM_POS and ws[0].lower() in FUNCTION_START:
                    continue
                pat = phrase_pattern(title)
                if pat is None:
                    continue
                longest = max(ws, key=len).lower()
                idx.setdefault(strip_diacritics(longest)[:4], []).append((key, title, pat))
            self._phrases = idx
        return self._phrases

    # ---- archaic entries
    def archaic(self) -> dict[str, list[tuple]]:
        """lower-case form -> [(doc, sense index)] of the archaic senses of entries whose senses are
        all archaic (dialect senses aside)."""
        if self._archaic is None:
            by_title: dict[str, list[dict]] = {}
            for key, docs in self.groups.items():
                by_title.setdefault(key[0], []).extend(docs)
            idx: dict[str, list[tuple]] = {}
            for comp, docs in by_title.items():
                arch, modern = [], False
                for d in docs:
                    for k, s in enumerate(d["wiktionary"]["senses"]):
                        labs = set(s["labels"])
                        if labs & set(ARCHAIC):
                            if usable(s):                   # a form description ("třetí osoba ... slovesa brát") is no meaning
                                arch.append((d, k))
                        elif not labs & set(DIALECT):
                            modern = True
                if modern or not arch:
                    continue
                title = docs[0]["wiktionary"]["title"]
                if " " in title or len(title) < 3 or title[:1].isupper():
                    continue
                forms = {title, *(f for d in docs for f in d["wiktionary"]["forms"])}
                if any(d["wiktionary"]["pos"] == "sloveso" for d in docs) and title.endswith(("ti", "ci")):
                    forms = {title}             # odpočinouti: the -ti infinitive is the archaism, not odpočinul
                for f in forms:
                    if " " not in f and len(f) >= 3:
                        idx.setdefault(f.lower(), []).extend(arch)
            # a form shared with a non-archaic entry is ambiguous
            for f in list(idx):
                if any(k[1] for k in self.forms.get(f, ()) if k[0] not in {d["component"] for d, _ in idx[f]}):
                    del idx[f]
            self._archaic = idx
        return self._archaic


def lexicon(pool) -> Lexicon:
    lx = pool.__dict__.get("_wikt_lexicon")
    if lx is None:
        lx = pool.__dict__["_wikt_lexicon"] = Lexicon(pool)
    return lx


def phrase_pattern(title: str):
    """A pattern of the phrase's words in order, contiguous: words of 5+ letters by their stem
    (all but the last two letters, then 0-4 letters), shorter words exactly; case-insensitive."""
    parts = []
    for w in _WORD.findall(title):
        if len(w) >= 5:
            parts.append(re.escape(w[:-2].lower()) + r"[^\W\d_]{0,4}")
        else:
            parts.append(re.escape(w.lower()))
    if len(parts) < 2:
        return None
    return re.compile(r"(?<![^\W\d_])" + r"\s+".join(parts) + r"(?![^\W\d_])", re.I)


def definition(doc: dict, k: int) -> str:
    a, b = doc["wiktionary"]["senses"][k]["definition"]
    return doc["text"][a:b]


def bare_definition(doc: dict, k: int) -> str:
    """The definition without its label parentheses."""
    t = definition(doc, k)
    if doc["wiktionary"]["senses"][k]["labels"]:
        t = re.sub(r"^\([^)]*\)\s*", "", t)
    return t.strip(" ;,.")


# ----------------------------------------------------------------------------- samplers

class _CorpusSentences(DetSampler):
    """Sentences of a dataset document, in a seeded order."""
    version = "1"

    def sentences(self, ctx, task, spec, doc):
        if not main_doc(doc):
            return []
        spans = units.sentence_spans(doc["text"])
        lo, hi = spec["length_words"]
        spans = [s for s in spans if lo <= len(words(doc["text"][s[0]:s[1]])) <= hi]
        rng = ctx.rng(task["id"], "sentences", doc["id"])
        rng.shuffle(spans)
        return spans[:40]

    def words_in(self, doc, span):
        for m in _WORD.finditer(doc["text"], span[0], span[1]):
            w = m.group()
            if w.islower() and len(w) >= 3:
                yield m.start(), m.end(), w


def _near_duplicates(defs: list[str]) -> bool:
    from ..det.wiktionary_lex import near_duplicate
    return any(near_duplicate(a, b) for i, a in enumerate(defs) for b in defs[i + 1:])


class CorpusSenseContext(_CorpusSentences):
    """lex.word_sense, route teacher: a sentence, a word of one Wiktionary content entry with 2-5
    usable senses, all its senses as candidates; a word with two near-duplicate senses is not
    used (either could be the answer)."""
    name = "corpus_sense_context"
    version = "2"
    SUPPORTED = {"include_correct": (True,), "explain": (False,)}

    def make(self, ctx, task, spec, doc, stratum):
        lx = lexicon(ctx.pool)
        seen = ctx.state.setdefault(("sense_words", task["id"]), set())
        for span in self.sentences(ctx, task, spec, doc):
            cands = []
            for a, b, w in self.words_in(doc, span):
                key = lx.word_group(w)
                if key is None or key in seen:
                    continue
                ss = lx.senses(key)
                if 2 <= len(ss) <= 5 and not _near_duplicates([definition(d, k) for d, k in ss]):
                    cands.append((a, b, key, ss))
            if not cands:
                continue
            a, b, key, ss = cands[int(ctx.u(task["id"], "word", doc["id"]) * len(cands))]
            seen.add(key)
            rng = ctx.rng(task["id"], "order", doc["id"])
            ss = list(ss)
            rng.shuffle(ss)
            params = ctx.parameters(task, spec, doc)
            params.update(n_senses=len(ss), include_correct=True, explain=False)
            sources = [source_ref(doc, span, "main", "text"), source_ref(doc, (a, b), "main", "word")]
            senses = {}
            for d, k in ss:
                cid = item_id(d["id"], k)
                senses[cid] = definition(d, k)
                sources.append(source_ref(d, tuple(d["wiktionary"]["senses"][k]["definition"]), "candidate",
                                          f"senses.{cid}"))
            strata = {**stratum, "route": "teacher", "construction": "corpus",
                      "wiktionary": {"title": key[0].split(":", 1)[1], "pos": key[1]}}
            return make_instance(task_id=task["id"], parameters=params,
                                 input={"text": doc["text"][span[0]:span[1]], "word": doc["text"][a:b],
                                        "senses": senses},
                                 sources=sources, sampler=self.info(), seed=ctx.seed, strata=strata)
        return None


def relation_candidates(lx: Lexicon, key, relation: str) -> list[str]:
    """Unlabelled items of the relation over all senses of the group, in Wiktionary order."""
    from ..det.wiktionary_lex import relation_items
    out = []
    for d, k in lx.senses(key):
        for x in relation_items(d, k, relation):
            if x not in out:
                out.append(x)
    return out


class CorpusRelationContext(_CorpusSentences):
    """lex.lexical_relations, route teacher: a sentence, a word of one Wiktionary content entry
    with 2+ senses, and the relation candidates of all senses (kept in the strata for the
    teacher, not shown to the student)."""
    name = "corpus_relation_context"
    SUPPORTED = {"relation": ("synonym", "antonym"), "form": ("lemma",)}

    def make(self, ctx, task, spec, doc, stratum):
        lx = lexicon(ctx.pool)
        params = ctx.parameters(task, spec, doc)
        rel = params.get("relation") or "synonym"
        if rel not in self.SUPPORTED["relation"]:
            rel = "synonym"
        seen = ctx.state.setdefault(("relation_words", task["id"]), set())
        for span in self.sentences(ctx, task, spec, doc):
            cands = []
            for a, b, w in self.words_in(doc, span):
                key = lx.word_group(w)
                if key is None or key in seen or len(lx.senses(key)) < 2:
                    continue
                items = relation_candidates(lx, key, rel)
                if len(items) >= 2:
                    cands.append((a, b, key, items))
            if not cands:
                continue
            a, b, key, items = cands[int(ctx.u(task["id"], "word", doc["id"]) * len(cands))]
            seen.add(key)
            n = params.get("n_items")
            params.update(relation=rel, form="lemma", n_items=int(n) if isinstance(n, int) else 3)
            # the group's documents are context sources: the teacher reads the candidates from them
            ctx_docs = sorted({d["id"]: d for d, _ in lx.senses(key)}.values(), key=lambda d: d["id"])
            sources = [source_ref(doc, span, "main", "text"), source_ref(doc, (a, b), "main", "word")]
            sources += [source_ref(d, (0, len(d["text"])), "reference", "wiktionary") for d in ctx_docs]
            strata = {**stratum, "route": "teacher", "construction": rel,
                      "wiktionary": {"title": key[0].split(":", 1)[1], "pos": key[1], "candidates": items}}
            return make_instance(task_id=task["id"], parameters=params,
                                 input={"text": doc["text"][span[0]:span[1]], "word": doc["text"][a:b]},
                                 sources=sources, sampler=self.info(), seed=ctx.seed, strata=strata)
        return None


class CorpusPhraseContext(_CorpusSentences):
    """lex.expression_explain, route teacher: a sentence with a Wiktionary phrase entry."""
    name = "corpus_phrase_context"
    version = "2"
    SUPPORTED = {"mode": ("explain",), "given": (True,), "expression_type": ("idiom", "any")}

    def make(self, ctx, task, spec, doc, stratum):
        lx = lexicon(ctx.pool)
        idx = lx.phrases()
        seen = ctx.state.setdefault(("phrases", task["id"]), set())
        conf = (spec.get("parameters") or {}).get("expression_type")
        conf = None if conf is None else (list(conf["choice"]) if isinstance(conf, dict) else [conf])
        for span in self.sentences(ctx, task, spec, doc):
            text = doc["text"]
            keys = {strip_diacritics(m.group().lower())[:4] for m in _WORD.finditer(text, span[0], span[1])}
            hits = []
            for k in sorted(keys):
                for key, title, pat in idx.get(k, []):
                    if key in seen:
                        continue
                    etype = "idiom" if key[1] in IDIOM_POS else "any"
                    if conf is not None and etype not in conf:
                        continue
                    m = pat.search(text, span[0], span[1])
                    if m:
                        hits.append((m.start(), m.end(), key, title, etype))
            if not hits:
                continue
            a, b, key, title, etype = hits[int(ctx.u(task["id"], "phrase", doc["id"]) * len(hits))]
            seen.add(key)
            params = ctx.parameters(task, spec, doc)
            params.update(mode="explain", given=True, expression_type=etype)
            ctx_docs = sorted({d["id"]: d for d, _ in lx.senses(key)}.values(), key=lambda d: d["id"])
            sources = [source_ref(doc, span, "main", "text"), source_ref(doc, (a, b), "main", "expressions.0")]
            sources += [source_ref(d, (0, len(d["text"])), "reference", "wiktionary") for d in ctx_docs]
            strata = {**stratum, "route": "teacher", "construction": etype,
                      "wiktionary": {"title": title, "pos": key[1]}}
            return make_instance(task_id=task["id"], parameters=params,
                                 input={"text": text[span[0]:span[1]], "expressions": [text[a:b]]},
                                 sources=sources, sampler=self.info(), seed=ctx.seed, strata=strata)
        return None


# Archaic forms so common in 19th-century prose that they would make most instances: kept with
# this probability (the smoke run without it gave "jest" in two thirds of the instances).
FREQUENT = {"jest": 0.04, "neb": 0.3, "sou": 0.3}
# Forms whose Wiktionary archaic senses miss their usual archaic use (the trial glossed "aneb"
# as "jinými slovy" where it means "nebo"; "ana" is also an interjection): never candidates.
UNRELIABLE = {"aneb", "ana", "toť"}      # toť: its Wiktionary sense describes a function ("vyjadřuje ...")


class ArchaismCandidates(DetSampler):
    """hist.archaism_explain, mode given_expressions: a historical passage of a dataset document
    and up to max_items words that are forms of entries with only archaic senses."""
    name = "archaism_candidates"
    version = "3"

    SUPPORTED = {"mode": ("given_expressions",)}

    def make(self, ctx, task, spec, doc, stratum):
        if not main_doc(doc):
            return None
        span = units.take(spec["unit"], doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"]
        if not ctx.text_ok(text[span[0]:span[1]], spec):
            return None
        arch = lexicon(ctx.pool).archaic()
        params = ctx.parameters(task, spec, doc)
        mx = int(params.get("max_items") or 3)
        found, forms = [], set()
        for m in _WORD.finditer(text, span[0], span[1]):
            w = m.group()
            if not w.islower() or w in forms or w not in arch or w in UNRELIABLE:
                continue
            if w in FREQUENT and ctx.u(task["id"], "frequent", doc["id"], w) >= FREQUENT[w]:
                continue                        # keep "jest" from filling the task
            forms.add(w)
            found.append((m.start(), m.end()))
        if not found:
            return None
        found = found[:mx]
        params.update(mode="given_expressions", max_items=mx)
        sources = [source_ref(doc, span, "main", "text")]
        sources += [source_ref(doc, sp, "main", f"expressions.{i}") for i, sp in enumerate(found)]
        comps = sorted({d["id"]: d for sp in found for d, _ in arch[text[sp[0]:sp[1]]]}.values(), key=lambda d: d["id"])
        sources += [source_ref(d, (0, len(d["text"])), "reference", "wiktionary") for d in comps]
        strata = {**stratum, "construction": "given_expressions", "wiktionary": {"n_expressions": len(found)}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": text[span[0]:span[1]], "expressions": [text[a:b] for a, b in found]},
                             sources=sources, sampler=self.info(), seed=ctx.seed, strata=strata)


# ----------------------------------------------------------------------------- teachers

def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))


SENSE_A = """In the Czech sentence below, in which sense is the word „{word}“ used? The candidate senses are
definitions from the Czech Wiktionary.

SENTENCE: {text}

SENSES:
{senses}

Answer with the number of the sense. Answer "none" if the word is used in a sense that none of the
definitions describes (for example as part of a name, as another word with the same spelling, or
in a meaning missing from the list), and "unclear" if the sentence does not allow a decision.

JSON: {"sense": <number> | "none" | "unclear"}"""

SENSE_B = """Here are senses of a Czech word, as the Czech Wiktionary defines them:
{senses}

Sentence: {text}

Which of these senses does „{word}“ have in this sentence? Give its number, or "none" when no listed
sense fits the use, or "unclear" when the sentence leaves it open.

JSON: {"sense": <number> | "none" | "unclear"}"""


def _sense_answer(output: str, n: int, note) -> int | str:
    d, notes = parse_json(output)
    for x in notes:
        note(x)
    v = d.get("sense")
    if isinstance(v, str) and v.strip().lower() in ("none", "unclear"):
        return v.strip().lower()
    try:
        k = int(str(v).strip())
    except (TypeError, ValueError):
        raise Reject('"sense" must be a number from the list, "none" or "unclear"') from None
    if not 1 <= k <= n:
        raise Reject(f"sense {k} is not in the list 1-{n}")
    return k


class SenseTeacher(TeacherGenerator):
    """lex.word_sense, route teacher: two requests with the senses in two orders must agree."""
    name = "sense_teacher"
    version = "1"
    prompt_version = "sense-1"
    route = "teacher"
    max_output_tokens = 60
    SUPPORTED = {"include_correct": (True,), "explain": (False,)}
    checks = ("two requests (sense orders and wordings differ) name the same sense; unclear or a disagreement "
              "rejects; none skips (the instance promised the correct sense)")
    limitations = ("silver: two runs of the same teacher, no independent judge",
                   "the candidates are all senses of the word in Wiktionary (2-5); a sense missing there is 'none' "
                   "and skipped",)

    def prompt_template(self):
        return SENSE_A + SENSE_B

    def _order(self, inst):
        return list(inst["input"]["senses"])

    def requests(self, inst):
        ids = self._order(inst)
        s = inst["input"]["senses"]
        a = fill(SENSE_A, word=inst["input"]["word"], text=inst["input"]["text"], senses=_numbered([s[i] for i in ids]))
        b = fill(SENSE_B, word=inst["input"]["word"], text=inst["input"]["text"],
                 senses=_numbered([s[i] for i in reversed(ids)]))
        return {k: {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": v}],
                    "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature} for k, v in (("a", a), ("b", b))}

    def parse_part(self, inst, part, output):
        ids = self._order(inst)
        if part == "b":
            ids = list(reversed(ids))
        v = _sense_answer(output, len(ids), self.note)
        return ids[v - 1] if isinstance(v, int) else v

    def combine(self, inst, values):
        a, b = values["a"], values["b"]
        if a == "none" and b == "none":
            raise Skip("both runs: none of the Wiktionary senses fits")
        if "unclear" in (a, b):
            raise Reject("a run finds the sense unclear")
        if a != b:
            raise Reject(f"the two runs disagree ({a} / {b})")
        return {"selected": [a]}

    def validate(self, rec, target):
        sel = target.get("selected") or []
        p = []
        if len(sel) != 1 or sel[0] not in rec["input"]["senses"]:
            p.append("not exactly one candidate selected")
        return p


REL_EN = {"synonym": "synonyms (words with the same meaning)", "antonym": "antonyms (words with the opposite meaning)"}
REL_A = """In the Czech sentence below, look at the word „{word}“ and the meaning it has in this sentence.
Here are {relation} that the Czech Wiktionary lists for the word in its various senses:
{items}

Which of them are {relation} of „{word}“ in exactly the meaning it has in this sentence? Keep a
candidate only if it could stand in this sentence for the word (inflected as needed) with the same
meaning and the same style. Leave out candidates that belong to another sense of the word, broader
or narrower terms, and diminutive, expressive, colloquial or slang words when the sentence is
neutral. For antonyms, keep only true opposites of this meaning. Ignore the grammatical form; list
only words from the list, copied exactly. An empty list is fine.

SENTENCE: {text}

JSON: {"items": ["..."]}"""
REL_B = """Sentence: {text}

Word: „{word}“. Candidate {relation} from Wiktionary (for different senses of the word):
{items}

Keep only the candidates that fit the sense of „{word}“ used in this sentence (form does not matter):
words that could replace it here without changing the meaning or the style (no other senses, no
broader or narrower terms, no diminutive, expressive or colloquial words in a neutral sentence; for
antonyms only true opposites). Copy them exactly from the list; return an empty list if none fits.

JSON: {"items": ["..."]}"""


class RelationFitTeacher(TeacherGenerator):
    """lex.lexical_relations, route teacher: the Wiktionary candidates both runs keep."""
    name = "relation_fit_teacher"
    version = "2"
    prompt_version = "relfit-2"
    route = "teacher"
    max_output_tokens = 200
    SUPPORTED = {"relation": ("synonym", "antonym"), "form": ("lemma",)}
    checks = ("every kept item is a Wiktionary candidate of the word (copied exactly); the items are those both "
              "runs (candidate orders and wordings differ) keep, in Wiktionary order, cut to n_items; an empty "
              "intersection skips")
    limitations = ("the candidates are Wiktionary's lists (incomplete); the teacher adds no words",
                   "silver: two runs of one teacher")

    def prompt_template(self):
        return REL_A + REL_B + repr(REL_EN)

    def _cands(self, inst) -> list[str]:
        return list(inst["strata"]["wiktionary"]["candidates"])

    def requests(self, inst):
        c = self._cands(inst)
        rel = REL_EN[inst["parameters"]["relation"]]
        kw = {"word": inst["input"]["word"], "text": inst["input"]["text"], "relation": rel}
        a = fill(REL_A, items="\n".join(f"- {x}" for x in c), **kw)
        b = fill(REL_B, items="\n".join(f"- {x}" for x in reversed(c)), **kw)
        return {k: {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": v}],
                    "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature} for k, v in (("a", a), ("b", b))}

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for x in notes:
            self.note(x)
        its = d.get("items")
        if not isinstance(its, list) or not all(isinstance(x, str) for x in its):
            raise Reject('"items" must be a list of strings')
        c = {x.casefold(): x for x in self._cands(inst)}
        out, bad = [], []
        for x in its:
            k = " ".join(x.split()).casefold()
            (out if k in c else bad).append(c.get(k, x))
        if bad:
            raise Reject(f"not in the candidate list: {', '.join(bad[:5])} (copy candidates exactly)")
        return out

    def combine(self, inst, values):
        both = set(values["a"]) & set(values["b"])
        items = [x for x in self._cands(inst) if x in both][:int(inst["parameters"].get("n_items", 3))]
        if not items:
            raise Skip("no candidate kept by both runs")
        return {"items": items}

    def validate(self, rec, target):
        c = set(self._cands(rec))
        its = target.get("items") or []
        p = []
        if not its or any(x not in c for x in its):
            p.append("items must be Wiktionary candidates (at least one)")
        if len(its) > int(rec["parameters"].get("n_items", 3)) or len(set(its)) != len(its):
            p.append("too many or duplicate items")
        return p


PHRASE_PROMPT = """The Czech sentence below contains the expression „{expr}“, which matches the Czech Wiktionary
entry „{title}“. Wiktionary defines the entry as:
{defs}

1. Decide whether the expression is used in this sentence in the defined (fixed, idiomatic) meaning
   ("defined"), or literally / as something else ("literal"), or whether this cannot be decided
   ("unclear").
2. If it is used in a defined meaning, give the number of that definition and explain in Czech what
   the expression means in this sentence: at most 12 words, a rephrasing of the definition adapted
   to the sentence (you may inflect it to fit). Use the words of the definition where possible.
   Explain what the expression means, not what the sentence says: no names, numbers or other
   details taken from the sentence. Do not add origins, history, examples or any facts that are not
   in the definition, and do not repeat the expression itself.

SENTENCE: {text}

JSON: {"use": "defined" | "literal" | "unclear", "sense": <number or null>, "vyznam": "..."}"""

EXPR_FIELDS = {"vyraz": {"type": "str", "verbatim": True, "in": "text"}, "vyznam": {"type": "str"}}


def _ref_docs(pool, inst) -> list[dict]:
    return [pool.get(s["doc_id"]) for s in inst["sources"] if s["role"] == "reference" and s["field"] == "wiktionary"]


class PhraseExplainTeacher(TeacherGenerator):
    """lex.expression_explain, route teacher: an explanation in context grounded in the Wiktionary
    definition."""
    name = "phrase_explain_teacher"
    version = "2"
    prompt_version = "phrase-2"
    route = "teacher"
    max_output_tokens = 200
    SUPPORTED = {"mode": ("explain",), "given": (True,)}
    MAX_NEW = 0.5
    checks = ("use 'defined' (literal or unclear uses are skipped); the definition number exists",
              "vyznam 1-12 words, not the expression, Czech letters only; it shares at least one content-word stem "
              "with the chosen definition and at most half of its content-word stems are in neither the "
              "definition, the sentence nor the expression")
    diagnostics = ("the share of new content stems is a note",)
    limitations = ("silver: the literal / idiomatic decision is the teacher's",
                   "the stem overlap is a proxy for consistency with the definition, not a proof")

    def prompt_template(self):
        return PHRASE_PROMPT

    def _defs(self, inst) -> list[str]:
        out = []
        for d in _ref_docs(self.pool, inst):
            out += [bare_definition(d, k) for k, s in enumerate(d["wiktionary"]["senses"]) if usable(s)]
        return out

    def request(self, inst):
        defs = self._defs(inst)
        if not defs:
            raise Skip("the Wiktionary entry has no usable definition")
        prompt = fill(PHRASE_PROMPT, expr=inst["input"]["expressions"][0], title=inst["strata"]["wiktionary"]["title"],
                      defs=_numbered(defs), text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for x in notes:
            self.note(x)
        use = str(d.get("use") or "").strip().lower()
        if use in ("literal", "unclear"):
            raise Skip(f"the expression is not used in a defined meaning ({use})")
        if use != "defined":
            raise Reject('"use" must be "defined", "literal" or "unclear"')
        defs = self._defs(inst)
        try:
            k = int(d.get("sense"))
        except (TypeError, ValueError):
            raise Reject('"sense" must be the number of a definition') from None
        if not 1 <= k <= len(defs):
            raise Reject(f"definition {k} does not exist")
        g = " ".join(str(d.get("vyznam") or "").split()).strip(" .")
        expr = inst["input"]["expressions"][0]
        text = inst["input"]["text"]
        problems = gloss_problems(g, defs[k - 1], text, expr, self.MAX_NEW)
        if problems:
            raise Reject("; ".join(problems))
        _, new = consistency(g, defs[k - 1], text, expr)
        if new:
            self.note(f"diagnostic: new content stems {new:.2f}")
        a = text.find(expr)
        return {"fields": EXPR_FIELDS, "records": [{"vyraz": expr, "vyznam": g}],
                "spans": [{"start": a, "end": a + len(expr)}]}

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        for r, s in zip(target["records"], target.get("spans") or []):
            if text[s["start"]:s["end"]] != r["vyraz"]:
                p.append(f"{r['vyraz']!r} is not its span")
            if not 1 <= len(words(r["vyznam"])) <= MAX_GLOSS_WORDS:
                p.append("the gloss has a bad length")
        return p


# Words of a gloss that describes the form ("genitiv plurálu slova bratr"), not the meaning.
GRAMMAR_TERMS = ("nominativ", "genitiv", "dativ", "akuzativ", "vokativ", "instrumentál", "plurál",
                 "singulár", "infinitiv", "tvar ", "tvaru", "tvarem", "spojka", "spojky", "souřadicí ",
                 "podřadicí ", "částice ", "vyjadřuje", "vyjadřující", "modifikuje")


def gloss_problems(g: str, definition: str, text: str, expr: str, max_new: float) -> list[str]:
    p = []
    if not g:
        return ["the explanation is empty"]
    n = len(words(g))
    if n > MAX_GLOSS_WORDS:
        p.append(f"the explanation has {n} words (at most {MAX_GLOSS_WORDS})")
    gw, ew = [w.casefold() for w in words(g)], [w.casefold() for w in words(expr)]
    if ew and any(gw[i:i + len(ew)] == ew for i in range(len(gw) - len(ew) + 1)):
        p.append("the explanation repeats the expression")
    gram = sorted({w for w in gw if (w + " ").startswith(GRAMMAR_TERMS)})
    if gram:
        p.append(f"the explanation describes a grammatical form ({', '.join(gram)}), not the meaning")
    dw = {w.casefold() for w in words(definition)}
    leaked = [w for w in words(g)[1:] if w[:1].isupper() and w.casefold() not in dw and w in words(text)]
    if leaked:
        p.append(f"the explanation takes names from the sentence ({', '.join(leaked[:3])}); explain the meaning only")
    bad = foreign_letters(g, text + " " + definition)
    if bad:
        p.append(f"letters of another script: {''.join(bad)}")
    shared, new = consistency(g, definition, text, expr)
    if shared == 0 and stems(definition):
        p.append(f"the explanation shares no word with the definition ({definition!r}); stay with its wording")
    if new > max_new:
        p.append("the explanation adds content that is neither in the definition nor in the sentence; rephrase "
                 "the definition only")
    return p


ARCH_PROMPT = """The Czech text below is from the {period}. It contains the words listed under WORDS, which the
Czech Wiktionary marks as archaic; their archaic senses, as Wiktionary defines them, are listed with
each word.

For each word, decide which archaic sense it has in this text and explain it in contemporary Czech
as it is meant here: at most 12 words, a rephrasing of the definition adapted to the context (you
may inflect it). Use the words of the definition where possible; do not add origins or facts, and
do not describe the word grammatically ("spojka", "tvar slova ..."): give its meaning. If the word
is used here in a meaning that is not one of the listed senses (for example in its current meaning,
or as another word with the same spelling), give "sense": null.

TEXT:
<<<
{text}
>>>

WORDS:
{words}

JSON: {"items": [{"vyraz": "...", "sense": <number or null>, "vyznam": "..."}]}"""

PERIOD_EN = {"pre1800": "time before 1800", "1800-1849": "first half of the 19th century",
             "1850-1899": "second half of the 19th century", "1900-1944": "first half of the 20th century"}


class ArchaismGlossTeacher(TeacherGenerator):
    """hist.archaism_explain, given_expressions: glosses grounded in Wiktionary's archaic senses."""
    name = "archaism_gloss_teacher"
    version = "2"
    prompt_version = "archgloss-2"
    max_output_tokens = 500
    SUPPORTED = {"mode": ("given_expressions",)}
    MAX_NEW = 0.5
    checks = ("one item per given word, in order; sense from that word's archaic Wiktionary senses (a word with "
              "no fitting sense skips the record)",
              "vyznam 1-12 words, not the word itself; it shares a content-word stem with the chosen definition "
              "(or is one of its words) and adds at most half new content stems")
    limitations = ("only words whose Wiktionary senses are all archaic (dialect senses aside): many archaic "
                   "words and old meanings of current words are not covered",
                   "the stem overlap is a proxy for consistency with the definition")

    def prompt_template(self):
        return ARCH_PROMPT + repr(PERIOD_EN)

    def _senses(self, inst) -> list[list[str]]:
        """The archaic definitions of each given word."""
        from ..wiktionary import ARCHAIC as A
        refs = _ref_docs(self.pool, inst)
        out = []
        for w in inst["input"]["expressions"]:
            defs = []
            for d in refs:
                m = d["wiktionary"]
                if w.lower() not in {m["title"].lower(), *(f.lower() for f in m["forms"])}:
                    continue
                defs += [bare_definition(d, k) for k, s in enumerate(m["senses"])
                         if s["clean"] and set(s["labels"]) & set(A)]
            out.append(defs)
        return out

    def request(self, inst):
        senses = self._senses(inst)
        if any(not s for s in senses):
            raise Skip("a given word has no archaic Wiktionary definition")
        block = "\n".join(f"- „{w}“:\n" + "\n".join(f"    {i}. {t}" for i, t in enumerate(ds, 1))
                          for w, ds in zip(inst["input"]["expressions"], senses))
        src = next((x for x in inst["sources"] if x["role"] == "main" and x["field"] == "text"), None)
        period = PERIOD_EN.get((src or {}).get("period") or "", "19th or early 20th century")
        prompt = fill(ARCH_PROMPT, period=period, text=inst["input"]["text"], words=block)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for x in notes:
            self.note(x)
        items = d.get("items")
        exprs = inst["input"]["expressions"]
        if not isinstance(items, list) or len(items) != len(exprs) or not all(isinstance(x, dict) for x in items):
            raise Reject(f'"items" must list the {len(exprs)} given words in order')
        senses = self._senses(inst)
        text = inst["input"]["text"]
        problems, recs = [], []
        for w, it, defs in zip(exprs, items, senses):
            if str(it.get("vyraz") or "").strip() != w:
                problems.append(f"item for {w!r} names {it.get('vyraz')!r}; keep the given words in order")
                continue
            if it.get("sense") is None:
                raise Skip(f"no archaic Wiktionary sense fits {w!r} in this text")
            try:
                k = int(it.get("sense"))
            except (TypeError, ValueError):
                problems.append(f"sense of {w!r} must be a number or null")
                continue
            if not 1 <= k <= len(defs):
                problems.append(f"{w!r} has no sense {k}")
                continue
            g = " ".join(str(it.get("vyznam") or "").split()).strip(" .")
            dfn = defs[k - 1]
            ps = gloss_problems(g, dfn, text, w, self.MAX_NEW)
            if ps and g and g.casefold() in {x.strip().casefold() for x in re.split(r"[,;]", dfn)}:
                ps = []                     # the gloss is one of the definition's items
            problems += [f"{w!r}: {x}" for x in ps]
            recs.append({"vyraz": w, "vyznam": g})
        if problems:
            raise Reject("; ".join(problems))
        spans = []
        for s in inst["sources"]:
            if s["field"].startswith("expressions."):
                i = int(s["field"].split(".")[1])
                src_text = next(x for x in inst["sources"] if x["field"] == "text")
                spans.append((i, {"start": s["start"] - src_text["start"], "end": s["end"] - src_text["start"]}))
        spans = [sp for _, sp in sorted(spans, key=lambda x: x[0])]
        return {"fields": EXPR_FIELDS, "records": recs, "spans": spans}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        p = []
        if len(target["records"]) != len(rec["input"]["expressions"]):
            p.append("not one record per given expression")
        for r, s in zip(target["records"], target.get("spans") or []):
            if text[s["start"]:s["end"]] != r["vyraz"]:
                p.append(f"{r['vyraz']!r} is not its source span")
            if not 1 <= len(words(r["vyznam"])) <= MAX_GLOSS_WORDS:
                p.append(f"gloss of {r['vyraz']!r} has a bad length")
        return p


SAMPLERS = [CorpusSenseContext(), CorpusRelationContext(), CorpusPhraseContext(), ArchaismCandidates()]
GENERATORS = [SenseTeacher, RelationFitTeacher, PhraseExplainTeacher, ArchaismGlossTeacher]
