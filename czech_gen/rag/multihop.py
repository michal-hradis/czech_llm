"""Multi-passage questions over linked passage pairs (#35): sem.multi_passage_qa with reasoning
`bridge`, `comparison` and `temporal`.

The aggregation route (evidence.py) cuts one passage into parts, so its facts are unrelated and
any one part answers its own sub-question. Here two passages of *different* documents are
linked, and the question needs both:

* **bridge**: passage 1 is a window of a Wikipedia article A around a mention of the title of
  another article B (a link recovered from the text: the title's words, by stem, consecutive and
  capitalized mid-sentence); passage 2 is the lead of B. The question identifies B only through
  what passage 1 says about it and asks for a fact of passage 2 ("Kde se narodil zakladatel
  ...?").
* **comparison** and **temporal**: the leads of two articles B1, B2 similar by BM25 (two
  composers, two towns), neither mentioning the other; the question compares a property both
  state (which is older, larger) or asks for the order of, or the time between, two dated events.

Two stages, as for query bundles:

1. `multi_hop_pair` (sampler) + `multi_hop_teacher` (generator): an intermediate
   ret.query_generate record (`query_intent: multi_hop`, not presented as ret.query_generate).
   Its input text is passage 1; passage 2 is a `reference` source. The teacher sees the pair and
   writes the question, the answer and an exact quote from each passage. Gates (rejection, retry
   with the problems): the quotes are located in the passage they name, at least one from each
   passage; the question is one line ending with "?" and does not refer to "the passages"; the
   answer is at most 15 words. Bridge: the question does not name B (stem of B's main title
   word), the passage-1 quote mentions B, the answer is not in passage 1 (as a string, and its
   numbers are not all there), and the answer's numbers, or a content word, are in a passage-2
   quote. Comparison: the question names both entities. Temporal: each passage's quotes contain
   a year, the years differ, and a number in the answer that is not a year equals a difference
   of a year of each passage, or the whole years between two full dates (an age); anything else,
   off by one included, is rejected. Comparison and temporal "which is older / earlier" questions:
   with exactly one year in each passage's quotes, the answer must pick the earlier one. The
   teacher may decline ({"question": null}): skipped.
2. `multi_hop_from_pair` (sampler): the sem.multi_passage_qa instance. Passages: the pair plus
   BM25 negatives for the question from other documents (allowed sources of the config), the
   first a passage that mentions the bridge entity (bridge) or a name of the question when one
   is found (a hard, same-entity distractor), none containing an evidence quote. In
   `insufficient_share` (default 0.2) one pair passage is removed (bridge: always passage 2, the
   description of B; else either), and no remaining passage contains the answer or the removed
   quotes (construction `missing_pair`).
   The target is `grounded_answer_teacher` answering from all shown passages, independently of
   stage 1 (the catalogue's "judge answers with all passages"). Accepted only when it agrees with
   stage 1: complete instances answered, citing both pair passages, with the same answer
   (`agreement`: strict; the same numbers, months, era, polarity and pick of the compared
   entities, every word of the shorter answer in the longer one, no new name; anything not shown
   to agree is a disagreement); missing_pair instances answered null. Disagreement is a skip,
   never a retry towards the expected answer.
   Single-passage ablation: for a complete instance the same teacher also answers with each pair
   passage removed (two more request parts, the other passages unchanged). The record is kept
   only when neither answer agrees with the pair record's (null, or a different answer): one
   passage, with the distractors and the teacher's world knowledge, does not suffice. The two
   outcomes are in the record's generation notes (`ablation: ...`).

Mechanical limits: a negative that states the same fact in other words is not detected; agreement
of two teacher answers is not proof; a two-way comparison guessed right without one passage is
dropped by the ablation (a coin flip), so comparison yield is lower. Conflicting evidence is not generated (no reliable source of real conflicts was found).
"""

from __future__ import annotations

import math
import re

from czech_bench.silver import BM25, terms
from czech_bench.text import words

from .. import units
from ..anchor import find
from ..answers import parse_json
from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..pool import SourcePool
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import generated_input, n_words, one_line, unknown_words
from .evidence import RetrievedPassages, YEAR, check_min_passages, entity_of, years_in
from .queries import NON_LATIN, refers_to_passage

REASONINGS = ("bridge", "comparison", "temporal")
REF_FIELD = "multihop@reference"
WORD = re.compile(r"\w+")
TITLE_WORD = re.compile(r"^[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+$")
SMALL = frozenset("a i v ve na o z ze u do od pro pod nad k ke s se za".split())


# ============================================================================ titles, mentions, leads

def clean_title(title: str) -> str:
    """The title without a disambiguation in parentheses or after a comma ("Praha (město)")."""
    return re.split(r"\s*[(,]", title or "", maxsplit=1)[0].strip()


def stem(w: str) -> str:
    """A crude stem for matching inflected forms: the word without its last three letters, at
    least four kept (Přeštice -> přeš..., matching Přeštic, Přešticích; Hlávka -> hláv)."""
    w = w.casefold()
    return w[:max(4, len(w) - 3)]


def coarse(w: str) -> str:
    return w.casefold()[:3]


VOWELS = "aeiouyáéíóúůýě"
# inflectional endings of nouns and adjectives (not the possessive -ův, -ova, -ovo...)
ENDINGS = frozenset("""- a e ě i í o u y ů ou em ům ám ách ech ích ami emi mi ovi ové é á ý ém ým ého ému ých ými ím
""".split()) | {""}


def title_stems(w: str) -> tuple[str, ...]:
    """The forms a title word's inflected forms start with: the word without a final vowel, and
    for a final -eC also without the mobile e (Karel -> karl, Čapek -> čapk)."""
    w = w.casefold()
    base = w[:-1] if len(w) > 3 and w[-1] in VOWELS else w
    out = [base]
    if len(base) >= 4 and base[-2] == "e" and base[-1] not in VOWELS:
        out.append(base[:-2] + base[-1])
    return tuple(out)


def inflects(form: str, title_word: str) -> bool:
    """`form` (case ignored) is the title word with an inflectional ending (Přeštic, Přešticích
    for Přeštice; Hlávky for Hlávka; not Caesarovým for Caesars, nor Salerna for Salento)."""
    f = form.casefold()
    return any(f.startswith(b) and f[len(b):] in ENDINGS for b in title_stems(title_word))


def title_key(title: str, min_words: int = 2) -> tuple[str, ...] | None:
    """The stems of a title's words, or None for titles that are not usable as link targets: a
    disambiguated title ("Paříž (Texas)", "Paříž, Texas": not the primary sense of the name),
    fewer than `min_words` (single words are often given names or common words: Petr, Délka) or
    more than 4 words, a word that is neither capitalized nor a short function word, digits or
    punctuation."""
    if re.search(r"[(),]", title or ""):
        return None
    ws = clean_title(title).split()
    if not max(1, min_words) <= len(ws) <= 4 or not TITLE_WORD.match(ws[0]) or not TITLE_WORD.match(ws[-1]):
        return None
    if any(not (TITLE_WORD.match(w) or w in SMALL) for w in ws):
        return None
    if len(ws) == 1 and len(ws[0]) < 5:
        return None
    return tuple(stem(w) for w in ws)


def title_index(titles: dict[str, str]) -> dict:
    """doc id -> title  =>  coarse key (first three letters of each word) -> [(title words, doc id)]."""
    out: dict = {}
    for doc_id, title in titles.items():
        k = title_key(title)
        if k:
            ws = tuple(clean_title(title).split())
            out.setdefault(tuple(coarse(w) for w in ws), []).append((ws, doc_id))
    return out


def head_word(title: str) -> str:
    """The title's main name word: its last capitalized word of 4+ letters (a surname, the main
    word of a place or institution)."""
    ws = [w for w in clean_title(title).split() if TITLE_WORD.match(w) and len(w) >= 4]
    return ws[-1] if ws else clean_title(title)


CAP_WORD = re.compile(r"\b[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+")


def names(text: str, title: str) -> bool:
    """`text` mentions the title's main word: a capitalized word starting with its stem (so
    inflected forms count; consonant alternations such as Praha / Praze are missed)."""
    st = stem(head_word(title))
    return any(m.group(0).casefold().startswith(st) for m in CAP_WORD.finditer(text))


def name_words(title: str) -> list[str]:
    return [w for w in clean_title(title).split() if TITLE_WORD.match(w) and len(w) >= 4] or [clean_title(title)]


def names_apart(text: str, title: str, other: str) -> bool:
    """`text` names the entity `title` so that it is told apart from `other`: its main word, and
    when that is shared with `other` (Horní Lhota, Dolní Lhota) also a word only `title` has."""
    if not names(text, title):
        return False
    if head_word(title).casefold() != head_word(other).casefold():
        return True
    theirs = {w.casefold() for w in name_words(other)}
    own = [w for w in name_words(title) if w.casefold() not in theirs]
    return any(names(text, w) for w in own)


def _sentence_initial(text: str, pos: int) -> bool:
    before = text[:pos].rstrip()
    return not before or before[-1] in ".!?:\n\"„“" or text[:pos].endswith("\n")


def title_mentions(text: str, index: dict) -> list[tuple[int, int, str]]:
    """(start, end, doc id) of title mentions in `text`: the longest run of consecutive words
    (whitespace between) that are the words of exactly one title of `index` (title_index) with
    inflectional endings (`inflects`), starting with a capitalized word that does not start a sentence. Single-word
    titles must be capitalized there too, so common nouns (lower case mid-sentence) never match."""
    toks = list(WORD.finditer(text))
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        w = t.group(0)
        if not (w[:1].isupper() and w[1:].islower()) or _sentence_initial(text, t.start()):
            i += 1
            continue
        hit, n = None, 1
        for n in (4, 3, 2, 1):
            if i + n > len(toks):
                continue
            seg = toks[i:i + n]
            if any(text[a.end():b.start()].strip() for a, b in zip(seg, seg[1:])):
                continue                    # the words must be separated by whitespace only
            forms = [x.group(0).casefold() for x in seg]
            cands = {doc for k, doc in index.get(tuple(coarse(f) for f in forms), ())
                     if all(inflects(f, w) for f, w in zip(forms, k))}
            if len(cands) == 1:
                hit = (seg[0].start(), seg[-1].end(), cands.pop())
                break
        if hit:
            out.append(hit)
            i += n
        else:
            i += 1
    return out


def lead_span(text: str, n_words: tuple[int, int]) -> tuple[int, int] | None:
    """The lead of an article: its first sentences, within its first block, with lo-hi words."""
    blocks = units.block_spans(text)
    if not blocks:
        return None
    sents = units.sentence_spans(text, *blocks[0])
    lo, hi = n_words
    end, n = None, 0
    for a, b in sents:
        k = len(words(text[a:b]))
        if n + k > hi:
            break
        n += k
        end = b
        if n >= lo:
            break
    if end is None or n < lo:
        return None
    return sents[0][0], end


COPULA = re.compile(r"\b(?:je|jsou|byl|byla|bylo|byli|byly|był)\b")
GENERIC = frozenset(terms("jeden jedna jedno český česká české který která které nachází jedním jednou významný "
                          "významná bývalý bývalá dnes také rovněž"))


def category_terms(lead: str) -> list[str]:
    """Index terms of the definition in an article's first sentence (the words after its first
    "je" / "byl"...: "stratovulkán v Kolumbii", "střední škola ve Frýdku-Místku"), at most the
    first 6 content terms; [] when the first sentence has no copula."""
    first = (units.sentence_spans(lead) or [(0, len(lead))])[0]
    sent = lead[slice(*first)]
    m = COPULA.search(sent)
    if not m:
        return []
    return [t for t in terms(sent[m.end():]) if t not in GENERIC][:6]


def window_around(text: str, a: int, b: int, n_words: tuple[int, int]) -> tuple[int, int] | None:
    """Consecutive sentences of one block around the span (a, b), with lo-hi words: the
    sentence of the span, then the following and preceding ones in turn."""
    block = next(((x, y) for x, y in units.block_spans(text) if x <= a and b <= y), None)
    if block is None:
        return None
    sents = units.sentence_spans(text, *block)
    k = next((i for i, (x, y) in enumerate(sents) if x <= a and b <= y), None)
    if k is None:
        return None
    lo, hi = n_words
    i = j = k
    n = len(words(text[slice(*sents[k])]))
    turn = 0
    while n < lo:
        grew = False
        for side in (turn, 1 - turn):
            if side == 0 and j + 1 < len(sents):
                m = len(words(text[slice(*sents[j + 1])]))
                if n + m <= hi:
                    j, n, grew = j + 1, n + m, True
                    break
            if side == 1 and i > 0:
                m = len(words(text[slice(*sents[i - 1])]))
                if n + m <= hi:
                    i, n, grew = i - 1, n + m, True
                    break
        turn = 1 - turn
        if not grew:
            break
    if not lo <= n <= hi:
        return None
    return sents[i][0], sents[j][1]


# ============================================================================ stage 1: the pair

class MultiHopPair(Sampler):
    """A linked passage pair of two Wikipedia articles for an intermediate multi-hop question
    record (ret.query_generate, query_intent multi_hop). `reasoning` (strata) is drawn from the
    spec's `reasonings` weights (default bridge 2, comparison 1, temporal 1)."""
    name = "multi_hop_pair"
    version = "1"

    def __init__(self):
        self._cache = {}

    def prepare(self, ctx, task, spec):
        key = (id(ctx.pool), ctx.seed, task["id"], repr(spec.get("select")), repr(spec.get("pair_words")))
        if key not in self._cache:
            docs = ctx.pool.eligible(spec["select"])
            index = title_index({d["id"]: d["title"] for d in docs if d.get("title")})
            lw = tuple(spec.get("pair_words", (30, 120)))
            leads = []
            for d in sorted(docs, key=lambda d: d["id"]):
                sp = lead_span(d["text"], lw)
                if sp and d.get("title") and category_terms(d["text"][slice(*sp)]):
                    leads.append((d, sp))
            bm = BM25([category_terms(d["text"][a:b]) for d, (a, b) in leads])
            self._cache[key] = (index, leads, {d["id"]: i for i, (d, _) in enumerate(leads)}, bm)
        self._key = key

    def check_spec(self, task, spec):
        from ..sample import SpecError
        bad = [r for r in (spec.get("reasonings") or {}) if r not in REASONINGS]
        if bad:
            raise SpecError(f"{task['id']}: unknown reasonings {bad} (known: {list(REASONINGS)})")

    def _reasoning(self, ctx, task, spec, doc) -> str:
        w = spec.get("reasonings") or {"bridge": 2, "comparison": 1, "temporal": 1}
        total = sum(w.values())
        r = ctx.u(task["id"], "reasoning", doc["id"]) * total
        for k, v in w.items():
            r -= v
            if r < 0:
                return k
        return list(w)[-1]

    def make(self, ctx, task, spec, doc, stratum):
        self.prepare(ctx, task, spec)           # (cached) primary samplers are not prepared by the run
        index, leads, lead_of, bm = self._cache[self._key]
        lw = tuple(spec.get("pair_words", (30, 120)))
        reasoning = self._reasoning(ctx, task, spec, doc)
        if reasoning == "bridge":
            pair = self._bridge(ctx, task, doc, index, lw)
        else:
            pair = self._similar(ctx, task, doc, leads, lead_of, bm, reasoning)
        if pair is None:
            return None
        (d1, s1), (d2, s2), extra = pair
        t1 = d1["text"][slice(*s1)]
        if not ctx.text_ok(t1, spec) or not ctx.text_ok(d2["text"][slice(*s2)], spec):
            return None
        params = ctx.parameters(task, spec, doc)
        params = {k: v for k, v in {**params, "query_intent": "multi_hop", "n_queries": 1, "style": "question"}.items()
                  if v is not None}
        sources = [source_ref(d1, s1, "main", "text"), source_ref(d2, s2, "reference", f"{REF_FIELD}.0")]
        return make_instance(task_id=task["id"], parameters=params, input={"text": t1}, sources=sources,
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "reasoning": reasoning, "route": "multi_hop",
                                     "titles": [d1.get("title"), d2.get("title")], **extra})

    def _bridge(self, ctx, task, doc, index, lw):
        """A mention in `doc` of another article's title: the window around it and that
        article's lead (one mention chosen at random among the usable ones)."""
        hits = [(a, b, i) for a, b, i in title_mentions(doc["text"], index) if i != doc["id"] and i in ctx.pool]
        rng = ctx.rng(task["id"], "mention", doc["id"])
        rng.shuffle(hits)
        for a, b, other in hits[:12]:
            d2 = ctx.pool.get(other)
            if d2["component"] == doc["component"]:
                continue
            s2 = lead_span(d2["text"], lw)
            s1 = window_around(doc["text"], a, b, lw)
            if not s1 or not s2:
                continue
            t1, t2 = doc["text"][slice(*s1)], d2["text"][slice(*s2)]
            if names(t2, doc.get("title") or ""):
                continue                    # B's lead mentions A: either passage might answer alone
            return (doc, s1), (d2, s2), {"bridge_entity": d2["title"], "mention": doc["text"][a:b],
                                         "mention_span": [a - s1[0], b - s1[0]]}
        return None

    def _similar(self, ctx, task, doc, leads, lead_of, bm, reasoning):
        """The doc's lead and the lead of an article of the same kind: BM25 over the definition
        terms of the first sentences (category_terms), the doc's first definition term among the
        other's first three; neither names the other, both with a year (temporal) or a number
        (comparison)."""
        k = lead_of.get(doc["id"])
        if k is None:
            return None
        d1, s1 = leads[k]
        t1 = d1["text"][slice(*s1)]
        need = (lambda t: bool(years_in(t))) if reasoning == "temporal" else (lambda t: bool(re.search(r"\d", t)))
        if not need(t1):
            return None
        cat1 = category_terms(t1)
        for j in bm.top(cat1[:3], 12, lambda j: j != k):
            d2, s2 = leads[j]
            t2 = d2["text"][slice(*s2)]
            if d2["component"] == d1["component"] or not need(t2) or cat1[0] not in category_terms(t2)[:3]:
                continue                    # the same kind of entity: the first definition term shared
            if clean_title(d1["title"]) == clean_title(d2["title"]) or \
                    names_apart(t1, d2["title"], d1["title"]) or names_apart(t2, d1["title"], d2["title"]):
                continue                    # one lead names the other entity: it might answer alone
            return (d1, s1), (d2, s2), {"entities": [d1["title"], d2["title"]]}
        return None


# ============================================================================ stage 1: the teacher

PAIR_PROMPT = """Below are two Czech passages from two different encyclopedia articles. Write one
question in Czech that can be answered only by combining information from BOTH passages, with its
answer and the evidence.

{kind}

Requirements:
- The question is natural and self-contained (a user of a search engine could ask it), one
  sentence ending with "?", in correct Czech. It never mentions "passage", "text", "article" or
  "the passages", and it names things explicitly, never with "tento", "uvedený", "zmíněný" or
  "z nich" pointing to the passages.
- "answer": a short answer in Czech (a name, number, date or short phrase; at most 12 words),
  following only from the passages, never from outside knowledge.
- "evidence": for each passage, the shortest exact quote (copied character for character, a clause
  or at most one sentence) that the answer needs, with the number of the passage (1 or 2). At
  least one quote from each passage.
- If the passages do not allow such a question, answer {"question": null}.

PASSAGE 1:
<<<
{p1}
>>>

PASSAGE 2:
<<<
{p2}
>>>

JSON: {"question": "...", "answer": "...", "evidence": [{"passage": 1, "quote": "..."}, {"passage": 2, "quote": "..."}]}"""
KIND = {
    "bridge": """Passage 1 mentions {entity} (written there as "{mention}"); passage 2 describes {entity}.
Write a BRIDGE question: it refers to {entity} only through what passage 1 says about it (its
role, deed or relation there), WITHOUT naming {entity} or using its name in any form, and it
asks for a fact that only passage 2 gives (e.g. "Kde se narodil architekt, který navrhl budovu
Národního muzea?"). The description must identify {entity} unambiguously by a specific detail of
passage 1 (a named work, place, event or date), not only by a general role such as "a politician"
or "a doctor who studied there". The answer must not be stated in passage 1.""",
    "comparison": """Passage 1 is about {e1}, passage 2 about {e2}. Write a COMPARISON question that names
both and compares a property both passages state: "Která z obcí má více obyvatel, X, nebo Y?".
Prefer a property other than age or the year of birth or founding when both passages state one
(size, height, length, population, number of members, duration, a count, a place, a type); compare
ages only when there is nothing else to compare. The answer is the one that fits (or both /
neither), possibly with the values.""",
    "temporal": """Passage 1 is about {e1}, passage 2 about {e2}. Write a TEMPORAL question that names both
and asks about the time relation between a dated event in passage 1 and a dated event in passage 2:
which came first, or how many years lie between them ("Kolik let po založení X vznikl Y?"). The
answer is the earlier one, or the number of years (computed from the years in the passages).""",
}


# demonstratives and "the mentioned" pointing at the passages (adjectival forms only: the passive
# "je poprvé zmíněna" is ordinary Czech)
DEMONSTRATIVE = re.compile(r"\b(?:tento|tato|toto|tyto|tohoto|této|tomto|tomuto|touto|těchto|těmto|tímto|výše|z nich|"
                           r"(?:uveden|zmíněn)(?:ý|á|é|ého|ému|ém|ým|ých|ými|ou|í))\b", re.I)


def _ints(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"(?<![\d.,])\d{1,4}(?![\d,]|\.\d)", s)]


MONTH_FORMS = {f: i + 1 for i, fs in enumerate((
    "leden ledna", "únor února", "březen března", "duben dubna", "květen května", "červen června",
    "červenec července", "srpen srpna", "září", "říjen října", "listopad listopadu", "prosinec prosince"))
    for f in fs.split()}
MONTH_WORD = re.compile(r"\b(?:" + "|".join(sorted(MONTH_FORMS, key=len, reverse=True)) + r")\b", re.I)
BC = re.compile(r"př\.\s*n\.\s*l\.|před\s+naším\s+letopočtem|př\.\s*kr", re.I)
BOTH = re.compile(r"\b(?:oba|obě|obou|oběma|obojí|obojího)\b", re.I)
NEITHER = re.compile(r"\b(?:žádn[ýáéí]|žádného|žádné|ani\s+jed(?:en|na|no))\b", re.I)
NEGATION = re.compile(r"\b(?:ne|nikoli|nikoliv|nikdy|nikdo|nic|žádn\w*|není|nejsou|nebyl\w*|nemá|nemají|nebude)\b",
                      re.I)
YES_NO = re.compile(r"^\s*(ano|ne)\b", re.I)
STOP = frozenset("""a i v ve na do u z ze se s o k ke po za pro při od nad pod před mezi je jsou byl byla bylo byli
byly bude být to ten ta tím jako který která které kterou kteří jeho její jejich než či nebo ani roce roku rok
let letech léta lety století dne den rovněž také přibližně asi zhruba""".split())


DATE = re.compile(r"(?<!\d)(\d{1,2})\.\s*(" + "|".join(sorted(MONTH_FORMS, key=len, reverse=True)) +
                  r")\s+(\d{3,4})(?!\d)", re.I)
EARLIER = re.compile(r"\b(?:starší|staršího|starším|dříve|dřív|dřívější|nejdříve|dřívějšího)\b", re.I)
LATER = re.compile(r"\b(?:mladší|později|pozdější|mladšího)\b", re.I)


def full_dates(quotes: list[str]) -> list[tuple[int, int, int]]:
    """(year, month, day) of the full dates ("16. listopadu 1917") in the quotes; none in a
    quote with an era before Christ."""
    out = []
    for x in quotes:
        if BC.search(x):
            continue
        out += [(int(y), MONTH_FORMS[m.casefold()], int(d)) for d, m, y in DATE.findall(x)]
    return out


def full_date_differences(q1: list[str], q2: list[str]) -> set[int]:
    """The whole years between a full date of each passage's quotes (an age: one less than the
    difference of the years before the anniversary)."""
    out = set()
    for a in full_dates(q1):
        for b in full_dates(q2):
            lo, hi = sorted((a, b))
            out.add(hi[0] - lo[0] - (1 if (hi[1], hi[2]) < (lo[1], lo[2]) else 0))
    return out


def order_problems(q: str, ans: str, entities: list[str], by: dict) -> list[str]:
    """A "which is older / earlier" (or "younger / later") question whose answer picks one entity:
    when each passage's quotes have exactly one year, and they differ, the pick must be the
    entity with the earlier (later) year. Not checked before Christ or with other questions."""
    early, late = bool(EARLIER.search(q)), bool(LATER.search(q))
    if early == late or re.search(r"\bkolik\b", q, re.I):
        return []
    pick = _selection(ans, entities)
    if not isinstance(pick, int):
        return []
    q1, q2 = " ".join(by[0]), " ".join(by[1])
    if BC.search(q1 + " " + q2):
        return []
    y1, y2 = years_in(q1), years_in(q2)
    if len(y1) != 1 or len(y2) != 1 or y1 == y2:
        return []
    first = 0 if int(next(iter(y1))) < int(next(iter(y2))) else 1
    want = first if early else 1 - first
    if pick != want:
        return [f"the quotes give {clean_title(entities[0])} {next(iter(y1))} and {clean_title(entities[1])} "
                f"{next(iter(y2))}: the answer must be {clean_title(entities[want])}"]
    return []


class MultiHopTeacher(TeacherGenerator):
    """The question, answer and per-passage evidence of a linked pair (intermediate record)."""
    name = "multi_hop_teacher"
    version = "5"
    prompt_version = "multi-hop-3"
    max_output_tokens = 600
    checks = ("one-line question ending with '?', not referring to the passages, no demonstrative or 'zmíněný' "
              "pointing to them, Latin script, every lower-case word in the pool lexicon; answer at most 15 words",
              "every quote located in the passage it names (at most 60 words); a quote from each passage",
              "bridge: the question does not name the bridge entity; the passage-1 quote mentions it; the answer is "
              "not in passage 1 (string, or all its numbers); its numbers or a content word are in a passage-2 quote",
              "comparison: the question names both entities",
              "temporal: a year in the quotes of each passage, different years; a non-year number in the answer is "
              "a difference of the two passages' years, or the whole years between two full dates (an age); off "
              "by one is rejected",
              "comparison / temporal 'which is older / earlier / younger / later': with exactly one year in each "
              "passage's quotes, the answer picks the entity with the earlier (later) year")
    diagnostics = ("the answer is not in the quotes (comparison)",)
    limitations = ("whether the question really needs both passages is checked lexically (names, numbers), not "
                   "semantically; world knowledge may answer it from one passage",)

    def prompt_template(self):
        return PAIR_PROMPT + repr(KIND)

    def _texts(self, inst) -> tuple[str, str]:
        ref = next(s for s in inst["sources"] if s["role"] == "reference")
        return inst["input"]["text"], self.pool.get(ref["doc_id"])["text"][ref["start"]:ref["end"]]

    def request(self, inst):
        st = inst["strata"]
        p1, p2 = self._texts(inst)
        r = st["reasoning"]
        if r == "bridge":
            kind = fill(KIND[r], entity=clean_title(st["bridge_entity"]), mention=st["mention"])
        else:
            kind = fill(KIND[r], e1=clean_title(st["entities"][0]), e2=clean_title(st["entities"][1]))
        prompt = fill(PAIR_PROMPT, kind=kind, p1=p1, p2=p2)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        if d.get("question") is None:
            raise Skip("the teacher found no question that needs both passages")
        st, r = inst["strata"], inst["strata"]["reasoning"]
        p1, p2 = self._texts(inst)
        q = one_line(d.get("question"), "question")
        ans = one_line(d.get("answer"), "answer")
        problems = []
        if not q.endswith("?"):
            problems.append("the question must end with '?'")
        if refers_to_passage(q) or re.search(r"\b(pasáž|pasáži|pasáže|úryv)", q, re.I):
            problems.append("the question must not refer to the passages or the text")
        demo = DEMONSTRATIVE.findall(q)
        if demo:
            problems.append(f"name things explicitly instead of {', '.join(sorted(set(demo)))!s}")
        if NON_LATIN.search(q + ans):
            problems.append("write the question and answer in Czech (Latin script only)")
        unknown = self._unknown(q)
        if unknown:
            problems.append(f"check the Czech of the question: {', '.join(unknown)} is not a Czech word form")
        if n_words(ans) > 15:
            problems.append("the answer is too long (at most 12 words)")
        ev, by = [], {0: [], 1: []}
        for e in d.get("evidence") or []:
            if not isinstance(e, dict) or not isinstance(e.get("quote"), str):
                problems.append('every evidence item needs "passage" and "quote"')
                continue
            try:
                k = int(e.get("passage")) - 1
                assert k in (0, 1)
            except (TypeError, ValueError, AssertionError):
                problems.append(f"passage {e.get('passage')!r} is not 1 or 2")
                continue
            text = (p1, p2)[k]
            quote = e["quote"].strip().strip('„“"').strip()
            hits = find(text, quote) if quote else []
            if not hits:
                problems.append(f"the quote {quote[:60]!r} is not in passage {k + 1}: copy it exactly")
                continue
            if n_words(quote) > 60:
                problems.append(f"the quote {quote[:40]!r} is too long")
                continue
            a, b = hits[0]
            item = {"passage": k + 1, "start": a, "end": b, "text": text[a:b]}
            if item not in ev:
                ev.append(item)
                by[k].append(text[a:b])
        for k in (0, 1):
            if not by[k] and not any("not in passage" in p for p in problems):
                problems.append(f"no quote from passage {k + 1}: the question must need both passages")
        if not problems:
            problems += self._route_problems(r, st, q, ans, p1, p2, by)
        if problems:
            raise Reject("; ".join(problems))
        return {"items": [q], "answer": ans, "evidence": ev, "reasoning": r, "ordered": False}

    MIN_LEXICON = 20000

    def _unknown(self, q: str) -> list[str]:
        """Lower-case words of the question not in the pool lexicon (English or garbled words); not
        checked against a lexicon too small to judge (fewer than MIN_LEXICON forms: test pools)."""
        if not isinstance(self.pool, SourcePool):
            return []
        from ..det.correction import lexicon
        if len(lexicon(self.pool)[0]) < self.MIN_LEXICON:
            return []
        return unknown_words(self.pool, q, sentence_initial=True)

    @staticmethod
    def _both_named(q: str, entities: list[str]) -> list[str]:
        e1, e2 = entities
        return [f"the question must name {clean_title(a)}" for a, b in ((e1, e2), (e2, e1)) if not names_apart(q, a, b)]

    def _route_problems(self, r, st, q, ans, p1, p2, by) -> list[str]:
        out = []
        q2 = " ".join(by[1])
        if r == "bridge":
            ent = clean_title(st["bridge_entity"])
            if names(q, ent):
                out.append(f"the question names {ent}: refer to it only through what passage 1 says about it")
            if not any(names(x, ent) or st["mention"] in x for x in by[0]):
                out.append(f"the quote from passage 1 must be the part that mentions {ent}")
            nums = answer_numbers(ans)
            if find(p1, ans) or (nums and nums <= set(re.findall(r"\d+", p1))):
                out.append("the answer is already stated in passage 1: ask for a fact only passage 2 gives")
            elif nums and not nums <= set(re.findall(r"\d+", q2)):
                out.append("the numbers of the answer must be in the quote from passage 2")
            elif not nums and not share_word(ans, q2) and not find(q2, ans):
                out.append("the answer must come from the quote from passage 2")
        elif r == "comparison":
            out += self._both_named(q, st["entities"])
            if not (any(re.search(r"\d", x) for x in by[0]) and any(re.search(r"\d", x) for x in by[1])):
                # a value comparison: without a number on each side the questions were mostly
                # "which of them is X" over the category both leads share ("Oba"), wave-2 trial
                out.append("compare a value both passages give as a number (a size, count, height, year): "
                           "quote the number from each passage")
            nums = answer_numbers(ans)
            if nums and not nums <= set(re.findall(r"\d+", " ".join(by[0] + by[1]))):
                self.note("diagnostic: a number of the answer is not in the quotes")
            out += order_problems(q, ans, st["entities"], by)
        else:
            out += self._both_named(q, st["entities"])
            y1 = {int(y) for x in by[0] for y in YEAR.findall(x)}
            y2 = {int(y) for x in by[1] for y in YEAR.findall(x)}
            if not y1 or not y2:
                out.append("quote the year of the event from each passage")
            elif y1 == y2:
                out.append("the two events must have different years")
            else:
                diffs = {abs(a - b) for a in y1 for b in y2} | full_date_differences(by[0], by[1])
                for n in _ints(ans):
                    if n in y1 | y2 or n in diffs:
                        continue
                    out.append(f"{n} is not the difference of the years in the quotes ({sorted(diffs)}): "
                               "compute it again from the years")
                out += order_problems(q, ans, st["entities"], by)
        return out


# ============================================================================ stage 2: the instance

def numbers_of(s: str) -> set[str]:
    """The numbers of a text, a digit group with thousands spaces as one number (101 168)."""
    s = re.sub(r"(?<=\d)[\u00a0\u202f ](?=\d{3}\b)", "", s)
    return set(re.findall(r"\d+", s))


def answer_numbers(ans: str) -> set[str]:
    return numbers_of(ans)


def months_of(s: str) -> set[int]:
    return {MONTH_FORMS[m.group(0).casefold()] for m in MONTH_WORD.finditer(s)}


def content_words(s: str) -> list[str]:
    return [w.casefold() for w in words(s) if w.isalpha() and len(w) >= 4]


def _same_word(x: str, y: str) -> bool:
    """Two word forms of one word (case ignored): equal, or the shorter's inflected forms (title_stems
    plus an ending) / a common prefix leaving at most 3 letters of the shorter (Přeštice ~
    Přešticích, Karolína ~ Karolíně, Linec ~ Linci); words of up to 3 letters only when equal."""
    x, y = x.casefold(), y.casefold()
    if x == y:
        return True
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    if len(short) <= 3:
        return False
    if inflects(long_, short) or inflects(short, long_):
        return True
    n = 0
    for c1, c2 in zip(short, long_):
        if c1 != c2:
            break
        n += 1
    return n >= max(4, len(short) - 3) and len(long_) - n <= 5


def share_word(a: str, b: str) -> bool:
    """A content word of `a` and one of `b` are forms of one word."""
    return any(_same_word(x, y) for x in content_words(a) for y in content_words(b))


def _key_words(s: str) -> list[str]:
    """The words an answer is made of, without function words and numbers: letters only, at least
    3 letters (or an all-caps abbreviation: USA)."""
    return [w for w in words(s) if w.isalpha() and w.casefold() not in STOP and (len(w) >= 3 or w.isupper())]


def _covered(w: str, text_words: list[str]) -> bool:
    return any(_same_word(w, y) for y in text_words)


def _negated(ans: str, question: str) -> bool:
    """The answer states a negation the question does not: a negation word, or a ne- form of a
    word of the question (dal -> nedal)."""
    q = {w.casefold() for w in words(question)}
    if any(m.group(0).casefold() not in q for m in NEGATION.finditer(ans)):
        return True
    for w in words(ans):
        lw = w.casefold()
        if lw.startswith("ne") and len(lw) > 4 and lw not in q and any(_same_word(lw[2:], x) for x in q):
            return True
    return False


def _selection(ans: str, entities: list[str]) -> int | str | None:
    """Which of the compared entities an answer picks: the index of the one it names, "both" or
    "neither"; None when it names none or both of them (an echo of the question: "61 let po X
    byl Y")."""
    if BOTH.search(ans):
        return "both"
    if NEITHER.search(ans):
        return "neither"
    picked = [i for i, e in enumerate(entities)
              if names_apart(ans, e, entities[1 - i]) or (clean_title(e) and clean_title(e).casefold() in ans.casefold())]
    if len(picked) == 2 and re.search(r"\s(?:i|a\s+také|stejně\s+jako)\s", ans):
        return "both"                                   # "X i Y"
    return picked[0] if len(picked) == 1 else None


def agreement(a: str, b: str, question: str = "", entities: list[str] | None = None,
              context: str = "") -> str | None:
    """Why two answers to one question do not agree, or None when they do. Strict and
    conservative: anything that is not shown to agree is a disagreement (reject when unsure).

    * numbers (thousands groups joined), month names and the era (př. n. l.) not given by the
      question must be the same in both answers; one answer may add numbers only when it has all
      of the other's and the added ones are in the `context` (a year quoted from a passage);
    * yes / no: the same polarity; a negation the question does not have must be in both or neither;
    * with `entities` (comparison, temporal: the two compared entities): the same pick (one, both
      — "oba", or "X i Y" — neither), and a pick in each answer when either has one;
    * every word of each answer (not a function word or a number) is in the other answer, the
      question, an entity's name or the `context` (the pair passages), in some inflected form, and
      every word of the shorter answer is in the longer one. A capitalized word in either answer
      that is in none of them is a new name: a disagreement."""
    entities = [e for e in (entities or []) if e]
    nq, nc = numbers_of(question), numbers_of(context)
    na, nb = numbers_of(a) - nq, numbers_of(b) - nq
    if na != nb:
        small, big = (na, nb) if len(na) <= len(nb) else (nb, na)
        if not (small < big and big - small <= nc):     # extra numbers only when quoted from the passages
            return f"different numbers ({sorted(na)} / {sorted(nb)})"
    mq = months_of(question)
    if months_of(a) - mq != months_of(b) - mq:
        return "different months"
    if bool(BC.search(a)) != bool(BC.search(b)) and not BC.search(question):
        return "different era (př. n. l.)"
    ya, yb = YES_NO.match(a), YES_NO.match(b)
    if ya or yb:
        pa = ya.group(1).casefold() if ya else ("ne" if _negated(a, question) else None)
        pb = yb.group(1).casefold() if yb else ("ne" if _negated(b, question) else None)
        if pa is None and pb is None or (pa or "ano") != (pb or "ano"):
            return "different yes / no answers"
    elif _negated(a, question) != _negated(b, question):
        return "a negation in only one answer"
    if len(entities) == 2:
        sa, sb = _selection(a, entities), _selection(b, entities)
        if (sa is not None or sb is not None) and sa != sb:
            return f"different picks of the compared entities ({sa} / {sb})"
    wa, wb = _key_words(a), _key_words(b)
    known = [w for t in (question, " ".join(entities), context) for w in words(t)]
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    missing = [w for w in short if not _covered(w, long_)]
    if missing and not (len(entities) == 2 and _selection(a, entities) is not None):
        return f"the shorter answer's {', '.join(missing[:3])} not in the other"
    for ans, other in ((a, wb), (b, wa)):
        caps = [w for k, w in enumerate(words(ans)) if k and w.isalpha() and w[:1].isupper()]   # not sentence-initial
        new = [w for w in caps if not _covered(w, other) and not _covered(w, known)]
        if new:
            return f"a name only in one answer: {', '.join(new[:3])}"
    return None


def answers_agree(a: str, b: str, question: str = "", entities: list[str] | None = None,
                  context: str = "") -> bool:
    """Two answers to one question agree (`agreement` finds no difference)."""
    return agreement(a, b, question, entities, context) is None


def pair_ok(rec: dict) -> bool:
    return (rec.get("generation") or {}).get("generator") == "multi_hop_teacher" and \
        rec["validation"]["status"] == "accepted" and bool((rec.get("target") or {}).get("items"))


class MultiHopFromPair(RetrievedPassages):
    """sem.multi_passage_qa from an accepted multi-hop pair record: the question, the pair and BM25
    negatives (construction `complete`), or with one pair passage removed (`missing_pair`)."""
    name = "multi_hop_from_pair"
    version = "1"

    def check_spec(self, task, spec):
        check_min_passages(task, spec, 3)

    def make_derived(self, ctx, task, spec, rec, stratum):
        if not pair_ok(rec):
            return None
        t, tid, st = rec["target"], task["id"], rec["strata"]
        main = next(s for s in rec["sources"] if s["role"] == "main")
        ref = next(s for s in rec["sources"] if s["role"] == "reference")
        d1, d2 = ctx.pool.get(main["doc_id"]), ctx.pool.get(ref["doc_id"])
        pair = [(d1, (main["start"], main["end"])), (d2, (ref["start"], ref["end"]))]
        missing = ctx.u(tid, "construction", rec["record_id"]) < spec.get("insufficient_share", 0.2)
        dropped = None
        if missing:
            dropped = 1 if t["reasoning"] == "bridge" else int(ctx.u(tid, "drop", rec["record_id"]) * 2)
        kept = [p for i, p in enumerate(pair) if i != dropped]
        n = int(ctx.parameters(task, spec, d1).get("n_passages", 3))
        if n < len(kept) + 1:
            return None
        quotes = [e["text"] for e in t["evidence"]]
        avoid = quotes + ([t["answer"]] if missing and len(t["answer"]) >= 4 else [])
        name = head_word(st["bridge_entity"]) if t["reasoning"] == "bridge" else entity_of(t["items"][0])
        negs = self.negatives(ctx, tid, rec, t["items"][0], d1, n - len(kept), avoid, same_entity=name,
                              exclude={d2["component"]})
        if negs is None:
            return None
        if missing and any(find(d["text"][slice(*sp)], t["answer"]) for d, sp in kept):
            return None                     # a kept passage states the answer: not insufficient
        return self.build_pair(ctx, task, spec, rec, stratum, kept, negs, dropped)

    def build_pair(self, ctx, task, spec, rec, stratum, kept, negs, dropped):
        cands = [{"doc": d, "span": sp} for d, sp in kept] + negs
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        ctx.rng(task["id"], "order", rec["record_id"]).shuffle(order)
        inp = {"question": rec["target"]["items"][0],
               "passages": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])] for i in order}}
        ctxs = [source_ref(p["doc"], p["span"], "context", "question@context")
                for p in ({"doc": ctx.pool.get(s["doc_id"]), "span": (s["start"], s["end"])}
                          for s in rec["sources"] if s["role"] in ("main", "reference"))]
        sources = ctxs + [source_ref(cands[i]["doc"], cands[i]["span"], "candidate", f"passages.{ids[i]}")
                          for i in order]
        d1 = ctx.pool.get(next(s for s in rec["sources"] if s["role"] == "main")["doc_id"])
        params = ctx.parameters(task, spec, d1, n_passages=len(cands), reasoning=rec["target"]["reasoning"])
        derived = [generated_input(rec, "question", context_field="question@context", variant="multi_hop")]
        cons = "missing_pair" if dropped is not None else "complete"
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "construction": cons,
                                     "part_ids": ids[:len(kept)], "dropped": dropped,
                                     "negative_kinds": {ids[i]: c["kind"] for i, c in enumerate(cands) if c.get("kind")}})


SAMPLERS = {s.name: s for s in (MultiHopPair(), MultiHopFromPair())}
GENERATORS = {g.name: g for g in (MultiHopTeacher,)}


# ============================================================================ iterative search
#
# ret.evidence_sufficiency, route iterative (#35): a step of a search assistant that has already
# searched. From an accepted pair record: the user's multi-hop question, the queries issued so
# far (`searches`) and everything they returned (`passages`). Steps (`steps` weights):
#
# * `found_first`: one search (the question itself) found passage 1 of the pair and BM25
#   negatives, not passage 2. Bridge: passage 1 names the bridge entity, which the question does
#   not: the next query must name it (narrowing by a newly found name). Comparison / temporal:
#   the passage about one entity is found, the other is missing: the next query must name the
#   missing entity.
# * `nothing`: the question found only negatives: a reformulated query, not a repetition.
# * `found_both`: a second query (the bridge entity, or the missing entity, by name) found the
#   other passage: everything is there, the answer.
#
# The teacher (`iterative_search_teacher`, the sufficiency prompt with the search history)
# decides; a decision other than the step's policy, a follow-up query that repeats an issued one
# or (found_first) does not name the entity is skipped, never retried towards the expected query.
# The decision of found_both is also the policy of the grounded answer over the same pair.

STEPS = ("found_first", "found_both", "nothing")


def searches_text(queries: list[str]) -> str:
    return "\n".join(f"{i + 1}. {q}" for i, q in enumerate(queries))


class IterativeFromPair(RetrievedPassages):
    """ret.evidence_sufficiency (route iterative) from an accepted multi-hop pair record."""
    name = "iterative_from_pair"
    version = "2"

    def check_spec(self, task, spec):
        from ..sample import SpecError
        bad = [s for s in (spec.get("steps") or {}) if s not in STEPS]
        if bad:
            raise SpecError(f"{task['id']}: unknown steps {bad} (known: {list(STEPS)})")
        rc = spec.get("retrieval_check")
        if rc is not None and (not isinstance(rc, dict) or set(rc) - {"k", "background", "words", "gate"}):
            raise SpecError(f"{task['id']}: retrieval_check is a mapping of k, background, words, gate")

    def make_derived(self, ctx, task, spec, rec, stratum):
        if not pair_ok(rec):
            return None
        t, tid, st = rec["target"], task["id"], rec["strata"]
        w = spec.get("steps") or {"found_first": 2, "found_both": 1, "nothing": 1}
        r = ctx.u(tid, "step", rec["record_id"]) * sum(w.values())
        step = next((k for k, v in w.items() if (r := r - v) < 0), list(w)[-1])
        main = next(s for s in rec["sources"] if s["role"] == "main")
        ref = next(s for s in rec["sources"] if s["role"] == "reference")
        d1, d2 = ctx.pool.get(main["doc_id"]), ctx.pool.get(ref["doc_id"])
        pair = [(d1, (main["start"], main["end"])), (d2, (ref["start"], ref["end"]))]
        q = t["items"][0]
        if t["reasoning"] == "bridge":
            found, missing_name = 0, clean_title(st["bridge_entity"])
        else:
            found = int(ctx.u(tid, "found", rec["record_id"]) * 2)
            missing_name = clean_title(st["entities"][1 - found])
        if step == "found_first":
            kept, queries = [pair[found]], [q]
        elif step == "found_both":
            kept, queries = pair, [q, missing_name]
        else:
            kept, queries = [], [q]
        n = int(ctx.parameters(task, spec, d1).get("n_passages", 3))
        if n < len(kept) + 1:
            return None
        quotes = [e["text"] for e in t["evidence"]]
        avoid = quotes + ([t["answer"]] if step != "found_both" and len(t["answer"]) >= 4 else [])
        negs = self.negatives(ctx, tid, rec, q, d1, n - len(kept), avoid, exclude={d2["component"]})
        if negs is None:
            return None
        cands = [{"doc": d, "span": sp} for d, sp in kept] + negs
        ids = [item_id(c["doc"]["id"], *c["span"]) for c in cands]
        order = list(range(len(cands)))
        ctx.rng(tid, "order", rec["record_id"]).shuffle(order)
        inp = {"query": q, "searches": searches_text(queries),
               "passages": {ids[i]: cands[i]["doc"]["text"][slice(*cands[i]["span"])] for i in order}}
        ctxs = [source_ref(d, sp, "context", "query@context") for d, sp in pair]
        sources = ctxs + [source_ref(cands[i]["doc"], cands[i]["span"], "candidate", f"passages.{ids[i]}")
                          for i in order]
        derived = [generated_input(rec, "query", variant="multi_hop")]
        rule = ("the queries issued so far: the user's question, then (found_both) the missing entity's article "
                "title (czech_gen.rag.multihop)")
        derived.append({"field": "searches", "kind": "generated", "method": "deterministic", "generator": self.name,
                        "generator_version": self.version, "from": ["query@context"], "rule": rule})
        params = ctx.parameters(task, spec, d1, n_passages=len(cands))
        return make_instance(task_id=tid, parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "from_record": rec["record_id"], "route": "iterative", "step": step,
                                     "reasoning": t["reasoning"], "missing_entity": missing_name,
                                     "found_ids": ids[:len(kept)],
                                     **({"retrieval_check": dict(spec["retrieval_check"])}
                                        if spec.get("retrieval_check") else {})})


ITERATIVE_PROMPT = """You are a search assistant. A user asked the query below. You have already searched
with the queries listed under SEARCHES (in this order), and the numbered Czech passages are everything
those searches returned. Decide the next step:

- "odpovědět": the passages contain everything needed to answer the query.
- "hledat dál": the passages do not answer the query, or only part of it. Give "dotaz": the next
  Czech search query (at most 12 words) aimed at the information that is still missing. Use what the
  passages revealed: if they name the person, place or thing the query asks about only indirectly,
  search for it by that name. Never repeat a query from SEARCHES; if the searches found nothing
  relevant, reformulate (other words, the key names and terms of the query). Do not guess the answer.
- "doptat se": it is unclear what the user means, and the passages do not settle it. Give "otazka":
  one Czech question to the user.

Give "dotaz" only for "hledat dál" and "otazka" only for "doptat se"; otherwise null. Add "duvod":
one short Czech sentence explaining the decision.

QUERY: {query}

SEARCHES:
{searches}

PASSAGES:
{passages}

JSON: {"rozhodnuti": "odpovědět|hledat dál|doptat se", "dotaz": null, "otazka": null, "duvod": "..."}"""


def _norm(q: str) -> str:
    return " ".join(words(q.casefold()))


class LeadRetriever:
    """BM25 over a fixed background of article leads (the passage kind a follow-up query must find:
    the missing pair passage is a lead too): the leads of the first `background` documents of the
    pool by a hash of their id (`words`: the lead's word range). `rank` places a target passage
    among the background (without the excluded documents) and extra competitors (the passages
    already shown)."""
    _cache: dict = {}

    def __init__(self, pool, background: int, n_words: tuple[int, int]):
        import hashlib
        key = (id(pool), background, n_words)
        if key not in self._cache:
            docs = sorted(pool.docs(), key=lambda d: hashlib.sha1(d["id"].encode()).hexdigest())
            leads = []
            for d in docs:
                sp = lead_span(d["text"], n_words)
                if sp:
                    leads.append((d["id"], d["text"][slice(*sp)]))
                    if len(leads) >= background:
                        break
            self._cache[key] = (leads, BM25([terms(t) for _, t in leads]))
        self.leads, self.bm = self._cache[key]

    def _score(self, q: list[str], doc: list[str]) -> float:
        from collections import Counter
        c, n, bm = Counter(doc), len(self.leads), self.bm
        out = 0.0
        for t in set(q):
            tf = c.get(t, 0)
            if tf:
                idf = bm.idf.get(t, math.log(1 + (n + 0.5) / 0.5))
                out += idf * tf * (bm.k1 + 1) / (tf + bm.k1 * (1 - bm.b + bm.b * len(doc) / max(bm.avg, 1)))
        return out

    def rank(self, query: str, target: str, exclude: set[str], competitors: list[str]) -> int:
        """1 + the number of background leads (not of `exclude` documents) and competitors that
        score above the target for the query; a target without a query term ranks last."""
        q = terms(query)
        mine = self._score(q, terms(target))
        if mine <= 0:
            return len(self.leads) + len(competitors) + 1
        bm, score = self.bm, {}
        for t in set(q):
            for i in bm.post.get(t, ()):
                tf = bm.docs[i][t]
                score[i] = score.get(i, 0.0) + bm.idf[t] * tf * (bm.k1 + 1) / (
                    tf + bm.k1 * (1 - bm.b + bm.b * bm.len[i] / bm.avg))
        above = sum(1 for i, v in score.items() if v > mine and self.leads[i][0] not in exclude)
        return 1 + above + sum(1 for t in competitors if self._score(q, terms(t)) > mine)


class IterativeSearchTeacher(TeacherGenerator):
    """ret.evidence_sufficiency (route iterative): the next step given the search history,
    accepted only when it follows the step's policy (see the section comment)."""
    name = "iterative_search_teacher"
    version = "2"
    prompt_version = "iterative-1"
    route = "iterative"
    max_output_tokens = 400
    POLICY = {"found_first": "hledat dál", "nothing": "hledat dál", "found_both": "odpovědět"}
    checks = ("the format checks of sufficiency_teacher (rozhodnuti, dotaz only and always for hledat dál, at most "
              "12 words; otazka only and always for doptat se)",
              "skipped (no retry) unless: the decision is the step's policy (found_first, nothing: hledat dál; "
              "found_both: odpovědět); the follow-up query repeats no issued query; found_first: it names the "
              "missing entity (the bridge entity found in passage 1, or the other compared entity)")
    checks = checks + ("with strata.retrieval_check (the sampler's spec key: k, background, words, gate): the "
                       "follow-up query of found_first / nothing must rank the missing pair passage (nothing: either "
                       "pair passage) within the top k of BM25 over `background` article leads of the pool plus the "
                       "shown passages (LeadRetriever); the ranks of the query and of the user's question are notes",)
    limitations = ("the retrieval check is BM25 over a sample of leads, not the production retriever or the whole "
                   "corpus",)

    def prompt_template(self):
        return ITERATIVE_PROMPT

    def request(self, inst):
        ids = list(inst["input"]["passages"])
        shown = "\n\n".join(f"[{i + 1}] {inst['input']['passages'][c]}" for i, c in enumerate(ids))
        prompt = fill(ITERATIVE_PROMPT, query=inst["input"]["query"], searches=inst["input"]["searches"],
                      passages=shown)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        from .evidence import SufficiencyTeacher
        base = SufficiencyTeacher(self.pool)
        base._diagnose = lambda *a, **k: None
        target = base.parse(inst, output)
        for n in base.take_notes():
            self.note(n)
        st = inst["strata"]
        d = target["records"][0]
        want = self.POLICY[st["step"]]
        if d["rozhodnuti"] != want:
            raise Skip(f"step {st['step']}: {d['rozhodnuti']!r}, the policy is {want!r}")
        if d["dotaz"]:
            issued = [_norm(re.sub(r"^\d+\.\s*", "", x)) for x in inst["input"]["searches"].split("\n")]
            if _norm(d["dotaz"]) in issued:
                raise Skip("the follow-up query repeats an issued query")
            if st["step"] == "found_first" and not names(d["dotaz"], st["missing_entity"]):
                raise Skip(f"found_first: the follow-up query does not name {st['missing_entity']}")
            if st.get("retrieval_check"):
                self._retrieval(inst, d["dotaz"])
        return target

    def _retrieval(self, inst, query: str) -> None:
        """The retrieval check (see `checks`): a note of the ranks; a Skip when the gate is on and
        the follow-up query misses the passage."""
        rc, st = inst["strata"]["retrieval_check"], inst["strata"]
        k = int(rc.get("k", 10))
        ret = LeadRetriever(self.pool, int(rc.get("background", 6000)), tuple(rc.get("words", (40, 150))))
        shown = list(inst["input"]["passages"].values())
        pair = [s for s in inst["sources"] if s["field"] == "query@context"]
        cands = {(s["doc_id"], s["start"], s["end"]) for s in inst["sources"] if s["role"] == "candidate"}
        missing = [s for s in pair if (s["doc_id"], s["start"], s["end"]) not in cands]
        if not missing:
            return
        exclude = {s["doc_id"] for s in pair}
        texts = [self.pool.get(s["doc_id"])["text"][s["start"]:s["end"]] for s in missing]
        r = min(ret.rank(query, t, exclude, shown) for t in texts)
        r0 = min(ret.rank(inst["input"]["query"], t, exclude, shown) for t in texts)
        self.note(f"retrieval: follow-up query rank {r}, question rank {r0} (top {k} of {len(ret.leads)} leads)")
        if r > k and rc.get("gate", True):
            raise Skip(f"{st['step']}: the follow-up query ranks the missing passage {r} (> {k})")


SAMPLERS[IterativeFromPair.name] = IterativeFromPair()
GENERATORS[IterativeSearchTeacher.name] = IterativeSearchTeacher
