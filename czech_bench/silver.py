"""Silver references for bench-0.2: NER, query-passage relevance, reranking, relevant-sentence
highlighting, grounded QA and claim verification (approach `silver` in the catalogue).

The references are prepared once by two independent annotator models (configured in the spec:
`silver.annotators.primary` / `.secondary`; neither may be an evaluated teacher candidate),
checked automatically, spot-checked and then frozen. Evaluated models are afterwards scored
against the frozen references without any model call.

Pipeline (file based; the model calls are run by the inference runner of #5, `czech-infer`):

0. `select`   - inputs chosen deterministically from the v0.2 test split (items.jsonl.gz).
1. `draft`    - requests: the primary writes the query / question / claim of an item; for NER
                both annotators annotate the passage independently.
2. `check`    - requests built from the draft results: both annotators grade every
                query-candidate pair and mark the relevant sentences, blind to each other and
                to the construction; the secondary answers the question and verifies the
                claim blind; the primary resolves NER disagreements.
3. `freeze`   - an item is kept only if the annotators agree on what is scored (details per
                task in `freeze_item`); disputed parts that do not decide the item are marked
                `ignore` (not scored either way). Agreement statistics and a review sample are
                written next to the frozen items.

Every request has a stable id `silver/<task>/<item>#<stage>:<role>[:<k>]`. The work proceeds in
rounds: each round's request files hold every current request without an accepted answer (all
drafts first, then the checks of the valid drafts, then retries). Results are the records
exported by `czech-infer export` into `silver/results/round<N>.<role>.jsonl`. An answer is
accepted only if it answers the current content of its request (`request_sha256`), completed
(`status: ok`), comes from the configured annotator, and passes the strict validation; among
several acceptable answers the latest round wins (`Answers`).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from czech_corpus.utils import DATA_ROOT, guess_language, stable_hash, stable_unit
from czech_infer.store import request_sha256

from .judge import find_spans
from .parse import unfence
from .text import letter_ratio, looks_clean, nfc, paragraphs, split_sentences, strip_diacritics, words

NER_LABELS = ["osoba", "místo", "organizace", "událost", "datum", "dílo", "produkt"]
REL_LABELS = ["relevantní", "částečně relevantní", "nerelevantní"]
GRADE = {"relevantní": 2, "částečně relevantní": 1, "nerelevantní": 0}
VERDICTS = ["podporováno", "vyvráceno", "nedostatek informací"]
KIND_VERDICT = {"supported": "podporováno", "refuted": "vyvráceno", "nei": "nedostatek informací"}
NO_ENTITY, UNSURE = "žádný", "nejisté"


def silver_dir(version: str) -> Path:
    return DATA_ROOT / "benchmark" / version / "silver"


# ----------------------------------------------------------------------------- passages, retrieval

def collapse(text: str) -> str:
    """One line: hyphenated line ends joined, other whitespace runs a single space."""
    t = re.sub(r"(\w)[-¬]\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", t).strip()


def doc_stratum(d: dict) -> str | None:
    """ocr / historical (transcription) / contemporary; None for other material."""
    from .cases import period_group
    if d["source"] == "wmt" or d.get("genre") == "spoken" or d.get("split") != "test":
        return None
    if d["text_origin"] == "ocr":
        return "ocr"
    pg = period_group(d.get("period"))
    return pg if pg in ("historical", "contemporary") else None


def chunks(d: dict, lo: int = 40, hi: int = 120) -> list[str]:
    """The document as consecutive passages of lo-hi words (whole sentences, one line each)."""
    out = []
    for par in paragraphs(d["text"]):
        sents = [s.strip() for s in split_sentences(collapse(par)) if s.strip()]
        cur: list[str] = []
        n = 0
        for s in sents:
            k = len(words(s))
            if k > hi:
                cur, n = [], 0
                continue
            if n + k > hi and n >= lo:
                out.append(" ".join(cur))
                cur, n = [], 0
            elif n + k > hi:
                cur, n = [], 0
            cur.append(s)
            n += k
        if n >= lo:
            out.append(" ".join(cur))
    return [c for c in out if passage_ok(c)]


def passage_ok(p: str) -> bool:
    return letter_ratio(p) >= 0.72 and guess_language(p) == "cs" and not re.search(r"https?:|www\.|[<>{}|]", p)


_STOP = set("""ale ani aby jak jako jen již jsem jsme jste jsou kde když kdo která které který kteří
mezi nebo než pak pod podle pro před při také tak tam této tento toho tom tomu tuto byl byla bylo
byli být jeho její jejich jsme jen mezi nad nás náš něj něm této však zde se na je to že do od za
the and""".split())


def terms(s: str) -> list[str]:
    """Crude Czech index terms: case- and diacritics-folded word prefixes (inflection)."""
    out = []
    for w in words(s):
        w = w.casefold()
        if len(w) < 3 or w in _STOP or w.isdigit() and len(w) < 3:
            continue
        out.append(strip_diacritics(w)[:6])
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.docs = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(1, len(docs))
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.post: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.docs):
            for t in d:
                self.post[t].append(i)
        self.k1, self.b = k1, b

    def top(self, query: list[str], k: int, allowed=None) -> list[int]:
        score: dict[int, float] = defaultdict(float)
        for t in set(query):
            for i in self.post.get(t, ()):
                if allowed is not None and not allowed(i):
                    continue
                tf = self.docs[i][t]
                score[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return [i for i, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]]


class Pool:
    """All test-split passages, per stratum, with a BM25 index for hard negatives."""

    def __init__(self, docs: list[dict]):
        self.passages: list[dict] = []
        for d in docs:
            st = doc_stratum(d)
            if st is None:
                continue
            for k, c in enumerate(chunks(d)):
                self.passages.append({"pid": f"{d['id']}#{k}", "doc": d["id"], "component": d.get("component") or d["id"],
                                      "stratum": st, "text": c})
        self.by_pid = {p["pid"]: i for i, p in enumerate(self.passages)}
        self.index = BM25([terms(p["text"]) for p in self.passages])

    def of_doc(self, doc_id: str) -> list[dict]:
        return [p for p in self.passages if p["doc"] == doc_id]

    def similar(self, text: str, k: int, stratum: str | None, exclude_components: set[str]) -> list[dict]:
        ok = lambda i: (stratum is None or self.passages[i]["stratum"] == stratum) and \
            self.passages[i]["component"] not in exclude_components
        return [self.passages[i] for i in self.index.top(terms(text), k, ok)]

    def random(self, rng: random.Random, stratum: str, exclude_components: set[str]) -> dict:
        cands = [p for p in self.passages if p["stratum"] == stratum and p["component"] not in exclude_components]
        return cands[rng.randrange(len(cands))]


# ----------------------------------------------------------------------------- stage 0: select

def select(spec: dict, docs: list[dict], pool: Pool) -> list[dict]:
    """Items to annotate (more than the benchmark needs: items are dropped on disagreement)."""
    from .cases import doc_ref, doc_slices, doc_strata, passage_lines, passage_paragraphs
    seed = spec.get("seed", 0)
    cap = int(spec.get("max_per_component", 2))
    sil = spec["silver"]["tasks"]
    items: list[dict] = []
    for task_id, ts in sil.items():
        left = dict(ts["draft"])
        used: Counter = Counter()
        order = sorted(docs, key=lambda d: stable_unit(seed, task_id, "silver", d["id"]))
        k = 0
        for d in order:
            st = doc_stratum(d)
            if st is None or left.get(st, 0) <= 0:
                continue
            comp = d.get("component") or d["id"]
            if used[comp] >= cap:
                continue
            u = stable_unit(seed, task_id, d["id"], "start")
            it = None
            if task_id == "ext.ner":
                lo, hi = ts.get("words", [40, 150])
                if st == "ocr":
                    text = passage_lines(d, u, (lo, hi))
                    ok = text and letter_ratio(text) >= 0.75 and guess_language(text) == "cs"
                else:
                    pars = passage_paragraphs(d, u, (lo, hi), single_line=False)
                    text = "\n\n".join(pars) if pars else None
                    ok = text and looks_clean(text)
                if ok:
                    it = {"text": text}
            elif task_id == "ret.relevant_span_highlight":
                lo, hi = ts.get("words", [60, 200])
                pars = passage_paragraphs(d, u, (lo, hi), single_line=False)
                text = collapse(" ".join(pars)) if pars else None
                sents = _sentence_spans(text) if text and passage_ok(text) else []
                # a repeated sentence could not be told apart in an answer listing sentences
                if len({_nspan_text(text[a:b]) for a, b in sents}) == len(sents):
                    mid = [i for i, (a, b) in enumerate(sents) if len(words(text[a:b])) >= 8]
                    if len(sents) >= 4 and mid:
                        empty = stable_unit(seed, task_id, d["id"], "empty") < ts.get("empty_share", 0.15)
                        it = {"text": text, "sentences": sents, "kind": "empty" if empty else "positive",
                              "target_sentence": None if empty else mid[int(u * len(mid))]}
            else:
                own = pool.of_doc(d["id"])
                if own:
                    p = own[int(u * len(own))]
                    it = {"seed_pid": p["pid"], "seed_text": p["text"]}
                    if task_id == "ret.grounded_answer":
                        unans = stable_unit(seed, task_id, d["id"], "kind") < ts.get("unanswerable_share", 0.2)
                        it["kind"] = "unanswerable" if unans else "answerable"
                    elif task_id == "sem.claim_verify":
                        it["kind"] = ["supported", "refuted", "nei"][k % 3]
                    elif task_id == "ret.relevance_classify":
                        none = stable_unit(seed, task_id, d["id"], "none") < ts.get("no_relevant_share", 0.1)
                        it["kind"] = "no_relevant" if none else "positive"
                        it["style"] = ["keywords", "question"][k % 2]
                    elif task_id == "ret.rerank":
                        it["style"] = ["keywords", "question"][k % 2]
            if it is None:
                continue
            k += 1
            used[comp] += 1
            left[st] -= 1
            it.update({"item_id": f"{task_id}/s{k:03d}", "task_id": task_id, "stratum": st,
                       "documents": [doc_ref(d)], "strata": doc_strata(d, input_kind=d["text_origin"]),
                       "slices": doc_slices(d)})
            items.append(it)
            if all(v <= 0 for v in left.values()):
                break
    _donors_and_pilot(items, spec)
    return items


def _nspan_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().casefold()


def _donors_and_pilot(items: list[dict], spec: dict) -> None:
    """Fix the donor query of every empty highlight item (a positive item of the same stratum and
    another component) and mark the pilot items: `pilot_per_kind` items of every task and kind,
    plus the donors they need, so that a pilot covers every request type."""
    seed = spec.get("seed", 0)
    pos = [x for x in items if x["task_id"] == "ret.relevant_span_highlight" and x.get("kind") == "positive"]
    for it in items:
        if it["task_id"] == "ret.relevant_span_highlight" and it.get("kind") == "empty":
            comp = it["documents"][0]["component"]
            ds = [x for x in pos if x["stratum"] == it["stratum"] and x["documents"][0]["component"] != comp] or \
                 [x for x in pos if x["documents"][0]["component"] != comp]
            it["donor"] = ds[stable_hash(seed, "donor", it["item_id"]) % len(ds)]["item_id"] if ds else None
    n = spec["silver"].get("pilot_per_kind", 2)
    seen: Counter = Counter()
    by_id = {x["item_id"]: x for x in items}
    for it in items:
        key = (it["task_id"], it.get("kind"), it.get("style"))
        if seen[key] < n:
            seen[key] += 1
            it["pilot"] = True
            if it.get("donor"):
                by_id[it["donor"]]["pilot"] = True


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    out, pos = [], 0
    for s in split_sentences(text):
        s = s.strip()
        if not s:
            continue
        a = text.find(s, pos)
        if a < 0:
            continue
        out.append((a, a + len(s)))
        pos = a + len(s)
    return out


# ----------------------------------------------------------------------------- prompts

SYSTEM = ("You are a meticulous annotator preparing reference data for a Czech NLP benchmark. Follow "
          "the guidelines exactly, judge only from the texts given, quote exactly. Answer with a "
          "single JSON object and nothing else.")

NER_PROMPT = """Annotate the named entities in the Czech text below.

Entity types (use exactly these labels):
- osoba: people (names, surnames, nicknames; also fictional and mythological persons)
- místo: places (countries, towns, streets, rivers, mountains, buildings as places)
- organizace: organizations and institutions (companies, parties, schools, offices, newspapers as publishers)
- událost: named events (wars, battles, festivals, congresses, named holidays)
- datum: dates and named time expressions with a calendar value ("1848", "15. května 1920", "v pondělí" is NOT a date)
- dílo: titles of works (books, articles, plays, songs, paintings, laws)
- produkt: named products (brands, vehicles, ships, devices)

Guidelines:
- Every entity exactly as written in the text: inflected form, original spelling, OCR errors included.
- A date without its governing preposition ("1848", not "roku 1848"); titles and functions ("Dr.",
  "starosta", "král") are outside person spans unless part of a name.
- List each distinct (text, type) once, even if it occurs several times. Do not list common nouns,
  adjectives derived from names ("pražský"), or pronouns.
- If the text contains no entity, return an empty list.

TEXT:
<<<
{text}
>>>

JSON: {{"entities": [{{"text": "...", "typ": "osoba|místo|organizace|událost|datum|dílo|produkt"}}]}}"""

NER_ADJUDICATE = """Two annotators annotated the named entities of the Czech text below with the types
osoba, místo, organizace, událost, datum, dílo, produkt (guidelines: entity exactly as written,
dates without a governing preposition, titles and functions outside person names, no adjectives
derived from names). They disagree on the mentions listed. For each, decide the correct type, or
"žádný" if it is not an entity of these types (or its boundaries are wrong), or "nejisté" if the
text does not allow a clear decision.

TEXT:
<<<
{text}
>>>

DISAGREEMENTS:
{disputes}

JSON: {{"decisions": [{{"id": 1, "typ": "osoba|místo|organizace|událost|datum|dílo|produkt|žádný|nejisté"}}]}}"""

QUERY_PROMPT = """The Czech passage below comes from {collection}. Write one realistic search query in
Czech that a user of a search engine or digital library might type, for which this passage is a
relevant result: it contains the answer or the requested information.

Requirements:
- Style: {style}.
- Specific: it asks for a particular fact or piece of information, not just the general topic.
- Answerable from the passage alone; do not rely on outside knowledge.
- Do not copy more than three consecutive words from the passage.
- Also give the sentence of the passage that answers it, quoted exactly.

PASSAGE:
<<<
{text}
>>>

JSON: {{"query": "...", "answer_sentence": "..."}}"""

STYLE = {"keywords": "keywords, 2-6 words, as typed into a search box",
         "question": "a natural question in one sentence"}
COLLECTION = {"ocr": "an OCR-scanned historical Czech newspaper, book or parliamentary record (OCR errors possible)",
              "historical": "a historical Czech text (19th or early 20th century)",
              "contemporary": "a contemporary Czech text (encyclopedia, news or web)"}

GRADE_PROMPT = """Grade how relevant the Czech passage is to the search query.

- "relevantní": the passage contains the answer or the requested information.
- "částečně relevantní": the passage is about the same specific subject the query asks about (the
  same person, place, organization, event, object or issue) but does not contain the requested
  information, or contains only part of it. Such a passage gives useful context.
- "nerelevantní": the passage is about another subject, even within the same general field or if it
  shares words with the query.

Judge only from the passage (OCR errors do not matter); do not use outside knowledge.

QUERY: {query}

PASSAGE:
<<<
{text}
>>>

JSON: {{"label": "relevantní|částečně relevantní|nerelevantní", "reason": "one short sentence"}}"""

HL_QUERY_PROMPT = """The Czech passage below has numbered sentences. Write one realistic search query
or question in Czech for which sentence [{target}] is the relevant part of the passage: it gives
the information the user is looking for. The query must be answerable from the passage alone and
must not copy more than three consecutive words of it.

PASSAGE:
{numbered}

JSON: {{"query": "..."}}"""

HL_MARK_PROMPT = """A user searched for the query below. List the numbers of all sentences of the Czech
passage that are relevant to the query: they contain the information the user is looking for (the
answer or a direct part of it). Sentences that are only on the same topic, or only give background,
are not relevant. If no sentence is relevant, return an empty list. OCR errors do not matter.

QUERY: {query}

PASSAGE:
{numbered}

JSON: {{"relevant": [numbers]}}"""

QA_PROMPT = """Write one question in Czech that the passage below answers explicitly with a short answer:
a name, number, date, place or a phrase of at most six words. The answer must be stated in the
passage (no outside knowledge, no calculation), and the question must make sense without seeing the
passage (name the person, place or event it is about; no "v textu", "autor").

Give:
- "answer_span": the answer exactly as written in the passage (verbatim substring);
- "answers": 1-3 acceptable answer forms (e.g. the span, its nominative, a shorter form);
- "evidence": the shortest clause or sentence of the passage that states the answer (verbatim).

PASSAGE:
<<<
{text}
>>>

JSON: {{"question": "...", "answer_span": "...", "answers": ["..."], "evidence": "..."}}"""

QA_UNANS_PROMPT = """Write one question in Czech about a person, place, organization or event mentioned in
the passage below that asks for a specific fact (a date, number, place, name ...) which the passage
does NOT state and which cannot be inferred from it. The question must be natural and make sense
without seeing the passage (name what it is about).

PASSAGE:
<<<
{text}
>>>

JSON: {{"question": "...", "about": "the entity, as written in the passage"}}"""

QA_CHECK_PROMPT = """Answer the question in Czech using only the numbered passages below; do not use outside
knowledge. Give a short answer (a name, number, date, place or short phrase) and the exact quotation
that states it, with the passage number. If the passages do not contain the answer, the answer is
null and the evidence list is empty.

QUESTION: {question}

PASSAGES:
{passages}

JSON: {{"answer": "..." or null, "evidence": [{{"passage": 1, "quote": "..."}}]}}"""

CLAIM_PROMPTS = {
    "supported": """Write one claim in Czech (one sentence) that the passage below supports: a paraphrase,
not a copy, of a fact stated in it (you may combine facts of one or two adjacent sentences). It must
make sense without seeing the passage (name what it is about). Give "evidence": the sentence(s) of
the passage that support it, quoted exactly.""",
    "refuted": """Write one claim in Czech (one sentence) that the passage below contradicts: take a fact
stated in it and change exactly one detail (a number, date, name, place, or negate it), worded as a
paraphrase. It must make sense without seeing the passage (name what it is about). Give "evidence":
the sentence of the passage that contradicts it, quoted exactly.""",
    "nei": """Write one claim in Czech (one sentence) about a person, place or event mentioned in the
passage below that the passage neither supports nor contradicts: plausible, specific, but not stated
or implied in it. It must make sense without seeing the passage (name what it is about). "evidence"
is null.""",
}
CLAIM_TAIL = """

PASSAGE:
<<<
{text}
>>>

JSON: {{"claim": "...", "evidence": "..." or null}}"""

CLAIM_CHECK_PROMPT = """Verify the Czech claim using only the numbered passages below; do not use outside
knowledge. Verdict: "podporováno" (the passages state or clearly imply it), "vyvráceno" (they state
something incompatible with it) or "nedostatek informací" (they do not say). For podporováno and
vyvráceno, quote the deciding sentence(s) exactly with the passage number; otherwise the evidence
list is empty.

CLAIM: {claim}

PASSAGES:
{passages}

JSON: {{"verdict": "podporováno|vyvráceno|nedostatek informací", "evidence": [{{"passage": 1, "quote": "..."}}]}}"""


def _numbered(text: str, sents: list) -> str:
    return "\n".join(f"[{i + 1}] {text[a:b]}" for i, (a, b) in enumerate(sents))


def _passages_block(passages: dict[str, str]) -> str:
    return "\n".join(f"[{k}] {v}" for k, v in passages.items())


def _req(item: dict, stage: str, role: str, prompt: str, spec: dict, k: str | None = None) -> dict:
    ann = spec["silver"]["annotators"][role]
    rid = f"silver/{item['item_id']}#{stage}:{role}" + (f":{k}" if k is not None else "")
    return {"id": rid, "item_id": item["item_id"], "task_id": item["task_id"], "stage": stage, "role": role,
            "annotator": ann, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}, "temperature": 0.0,
            "max_output_tokens": spec["silver"].get("max_output_tokens", 2048)}


# ----------------------------------------------------------------------------- stage 1: draft

def draft_requests(items: list[dict], spec: dict) -> list[dict]:
    out = []
    for it in items:
        t = it["task_id"]
        if t == "ext.ner":
            for role in ("primary", "secondary"):
                out.append(_req(it, "draft", role, NER_PROMPT.format(text=it["text"]), spec))
        elif t in ("ret.relevance_classify", "ret.rerank"):
            p = QUERY_PROMPT.format(collection=COLLECTION[it["stratum"]], style=STYLE[it["style"]], text=it["seed_text"])
            out.append(_req(it, "draft", "primary", p, spec))
        elif t == "ret.relevant_span_highlight":
            if it["kind"] == "positive":
                p = HL_QUERY_PROMPT.format(target=it["target_sentence"] + 1, numbered=_numbered(it["text"], it["sentences"]))
                out.append(_req(it, "draft", "primary", p, spec))
        elif t == "ret.grounded_answer":
            tpl = QA_PROMPT if it["kind"] == "answerable" else QA_UNANS_PROMPT
            out.append(_req(it, "draft", "primary", tpl.format(text=it["seed_text"]), spec))
        elif t == "sem.claim_verify":
            out.append(_req(it, "draft", "primary", CLAIM_PROMPTS[it["kind"]] + CLAIM_TAIL.format(text=it["seed_text"]), spec))
    return out


# ----------------------------------------------------------------------------- answer validation

def _load(raw: str | None):
    if raw is None:
        return None, "missing answer"
    try:
        d = json.loads(unfence(raw).strip())
    except (json.JSONDecodeError, TypeError):
        return None, "not valid JSON"
    if not isinstance(d, dict):
        return None, "not a JSON object"
    return d, None


def _str(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def validate(kind: str, raw: str | None, ctx: dict) -> tuple[dict | None, list[str]]:
    """Strict validation of an annotator answer (any problem makes it invalid; it is re-run or
    the item is dropped, never read as an empty annotation)."""
    d, err = _load(raw)
    if err:
        return None, [err]
    p: list[str] = []
    if kind == "ner":
        ents = d.get("entities")
        if not isinstance(ents, list):
            return None, ["entities must be a list"]
        clean = []
        for e in ents:
            if not isinstance(e, dict) or not _str(e.get("text")) or e.get("typ") not in NER_LABELS:
                p.append(f"bad entity {e!r}")
            elif e["text"].strip() not in ctx["text"]:
                p.append(f"entity {e['text']!r} not verbatim in the text")
            else:
                clean.append((e["text"].strip(), e["typ"]))
        return ({"entities": sorted(set(clean))}, []) if not p else (None, p)
    if kind == "adjudicate":
        dec = d.get("decisions")
        if not isinstance(dec, list):
            return None, ["decisions must be a list"]
        out = {}
        for x in dec:
            if not isinstance(x, dict) or not isinstance(x.get("id"), int) or \
                    x.get("typ") not in NER_LABELS + [NO_ENTITY, UNSURE]:
                p.append(f"bad decision {x!r}")
            else:
                out[x["id"]] = x["typ"]
        if not p and set(out) != set(range(1, ctx["n"] + 1)):
            p.append("a decision is missing or extra")
        return ({"decisions": out}, []) if not p else (None, p)
    if kind == "query":
        if not _str(d.get("query")) or not _str(d.get("answer_sentence")):
            return None, ["query and answer_sentence must be non-empty strings"]
        if not find_spans(d["answer_sentence"], ctx["text"]):
            return None, ["answer_sentence not found in the passage"]
        return {"query": d["query"].strip(), "answer_sentence": d["answer_sentence"].strip()}, []
    if kind == "hl_query":
        if not _str(d.get("query")):
            return None, ["query must be a non-empty string"]
        return {"query": d["query"].strip()}, []
    if kind == "grade":
        if d.get("label") not in REL_LABELS or not _str(d.get("reason")):
            return None, [f"label {d.get('label')!r} / reason invalid"]
        return {"label": d["label"]}, []
    if kind == "mark":
        rel = d.get("relevant")
        if not isinstance(rel, list) or not all(isinstance(x, int) and 1 <= x <= ctx["n"] for x in rel):
            return None, ["relevant must be a list of sentence numbers"]
        return {"relevant": sorted({x - 1 for x in rel})}, []
    if kind == "qa":
        if not all(_str(d.get(k)) for k in ("question", "answer_span", "evidence")) or \
                not isinstance(d.get("answers"), list) or not all(_str(a) for a in d["answers"]):
            return None, ["question, answer_span, answers, evidence required"]
        if d["answer_span"] not in ctx["text"] or d["evidence"] not in ctx["text"]:
            return None, ["answer_span and evidence must be verbatim in the passage"]
        if d["answer_span"] not in d["evidence"]:
            return None, ["the evidence must contain the answer span"]
        return {"question": d["question"].strip(), "answer_span": d["answer_span"],
                "answers": list(dict.fromkeys([d["answer_span"]] + [a.strip() for a in d["answers"]])),
                "evidence": d["evidence"]}, []
    if kind == "qa_unans":
        if not _str(d.get("question")) or not _str(d.get("about")):
            return None, ["question and about required"]
        return {"question": d["question"].strip(), "about": d["about"]}, []
    if kind == "claim":
        if not _str(d.get("claim")):
            return None, ["claim required"]
        ev = d.get("evidence")
        if ctx["kind"] == "nei":
            if ev not in (None, ""):
                return None, ["evidence must be null for nei"]
            return {"claim": d["claim"].strip(), "evidence": None}, []
        if not _str(ev) or ev not in ctx["text"]:
            return None, ["evidence must be verbatim in the passage"]
        return {"claim": d["claim"].strip(), "evidence": ev}, []
    if kind in ("qa_check", "claim_check"):
        ev = d.get("evidence")
        if not isinstance(ev, list) or not all(isinstance(e, dict) and str(e.get("passage")) in ctx["passages"]
                                              and _str(e.get("quote")) for e in ev):
            return None, ["evidence must be a list of {passage, quote}"]
        quotes = [(str(e["passage"]), e["quote"].strip()) for e in ev]
        for pid, q in quotes:
            if not find_spans(q.strip("„“\"'"), ctx["passages"][pid]):
                return None, [f"quotation {q[:60]!r} is not in passage {pid}"]
        if kind == "qa_check":
            if "answer" not in d:
                return None, ["answer required (null if the passages do not answer the question)"]
            a = d["answer"]
            if a is not None and not _str(a):
                return None, ["answer must be a non-empty string or null"]
            if (a is None) != (not quotes):
                return None, ["an answer needs quotations; no answer, no quotations"]
            return {"answer": a.strip() if a else None, "evidence": quotes}, []
        if d.get("verdict") not in VERDICTS:
            return None, [f"verdict {d.get('verdict')!r}"]
        if (d["verdict"] == "nedostatek informací") != (not quotes):
            return None, ["podporováno and vyvráceno need quotations, nedostatek informací none"]
        return {"verdict": d["verdict"], "evidence": quotes}, []
    raise ValueError(kind)


# ----------------------------------------------------------------------------- results

ROUND = re.compile(r"round(\d+)")


def read_results(paths: list[Path]) -> dict[str, list[dict]]:
    """All result records by request id, each with its round (`round<N>` in the file name, else
    0) and file order. Which one is used is decided by `Answers`, not by the order of files."""
    import gzip
    out: dict[str, list[dict]] = defaultdict(list)
    for i, p in enumerate(paths):
        with open(p, "rb") as fb:
            gz = fb.read(2) == b"\x1f\x8b"           # exports may or may not be compressed
        m = ROUND.search(Path(p).name)
        with (gzip.open(p, "rt", encoding="utf-8") if gz else open(p, encoding="utf-8")) as f:
            for j, x in enumerate(f):
                if x.strip():
                    r = json.loads(x)
                    r["_order"] = (int(m.group(1)) if m else 0, i, j)
                    r["_file"] = Path(p).name
                    out[r["id"]].append(r)
    return dict(out)


class Answers:
    """The annotator answers, each bound to the current content of its request.

    A record is acceptable only if (in this order):
    * it answers the current request: its `request_sha256` equals the hash of the request as
      generated now (a changed draft changes the check requests built from it: `stale`);
    * it completed: `status` is `ok` (`truncated` and `failed` answers are never used, even if
      their text parses);
    * it comes from the configured annotator: `model` and `provider` of the role; the model that
      actually answered (`response_model`) must be that model or a dated alias of it
      (`wrong_annotator`, `model_substituted`);
    * it passes `validate` (`invalid`).
    Among acceptable records the latest round wins (then the later file, then the later line).
    A request without one is listed with the reason of its latest record (or `missing`) and goes
    into the next round."""

    def __init__(self, records: dict[str, list[dict]], spec: dict):
        self.records = records
        self.spec = spec
        self.requests: dict[str, dict] = {}
        self.status: dict[str, str] = {}
        self.kind: dict[str, str] = {}
        self.accepted: dict[str, dict] = {}
        self.problems: dict[str, list[str]] = {}
        self._val: dict[str, dict | None] = {}

    def _problem(self, r: dict, req: dict) -> str | None:
        if r.get("request_sha256") != request_sha256(req):
            return "stale"
        if r.get("status") != "ok":
            return str(r.get("status") or "no_status")
        ann = self.spec["silver"]["annotators"][req["role"]]
        if r.get("model") != ann["model"] or (ann.get("provider") and r.get("provider") != ann["provider"]):
            return "wrong_annotator"
        rm = r.get("response_model")
        if rm and not str(rm).startswith(ann["model"].split("/", 1)[-1]) and not str(rm).startswith(ann["model"]):
            return "model_substituted"
        return None

    def get(self, req: dict, kind: str, ctx: dict) -> dict | None:
        rid = req["id"]
        if rid in self._val:
            return self._val[rid]
        self.requests[rid] = req
        self.kind[rid] = kind
        recs = sorted(self.records.get(rid, []), key=lambda r: r["_order"], reverse=True)
        out, reason = None, "missing"
        for i, r in enumerate(recs):
            why = self._problem(r, req)
            if why is None:
                a, probs = validate(kind, r.get("output"), ctx)
                if a is not None:
                    out = a
                    self.accepted[rid] = r
                    break
                why = "invalid"
                if i == 0:
                    self.problems[rid] = probs
            if i == 0:
                reason = why
        self.status[rid] = "ok" if out is not None else reason
        self._val[rid] = out
        return out

    def todo(self) -> list[dict]:
        """The current requests without an accepted answer (the next round)."""
        return [self.requests[i] for i, st in self.status.items() if st != "ok"]

    def summary(self) -> dict:
        """Counts by request kind and role: accepted and problems; usage of the accepted answers."""
        out: dict = {}
        for rid, st in sorted(self.status.items()):
            key = f"{self.kind[rid]}:{self.requests[rid]['role']}"
            d = out.setdefault(key, {"requests": 0, "accepted": 0, "problems": Counter(),
                                     "completion_tokens": 0, "reasoning_tokens": 0, "cost": 0.0})
            d["requests"] += 1
            if st == "ok":
                d["accepted"] += 1
                u = self.accepted[rid].get("usage") or {}
                d["completion_tokens"] += u.get("completion_tokens") or 0
                d["reasoning_tokens"] += u.get("reasoning_tokens") or 0
                d["cost"] += u.get("cost") or 0.0
            else:
                d["problems"][st] += 1
        for d in out.values():
            d["problems"] = dict(d["problems"])
            d["cost"] = round(d["cost"], 4)
        return out

    def provenance(self, item_id: str) -> list[dict]:
        """The accepted answers of an item: who answered and with which settings."""
        pre = f"silver/{item_id}#"
        return [{"id": rid, "round": r["_order"][0], "response_model": r.get("response_model"),
                 "upstream_provider": r.get("upstream_provider"), "config_fingerprint": r.get("config_fingerprint")}
                for rid, r in sorted(self.accepted.items()) if rid.startswith(pre)]

    def annotators(self) -> list[dict]:
        """Distinct annotator configurations and actual models of the accepted answers."""
        seen: dict[str, dict] = {}
        n: Counter = Counter()
        for rid, r in self.accepted.items():
            d = {"role": self.requests[rid]["role"], "model": r.get("model"), "provider": r.get("provider"),
                 "config_fingerprint": r.get("config_fingerprint"), "settings": r.get("settings"),
                 "response_model": r.get("response_model"), "upstream_provider": r.get("upstream_provider")}
            k = json.dumps(d, sort_keys=True, ensure_ascii=False)
            seen[k] = d
            n[k] += 1
        return [{**seen[k], "answers": n[k]} for k in sorted(seen)]


# ----------------------------------------------------------------------------- stage 2: check

def assemble(it: dict, draft: dict, pool: Pool, seed: int, spec: dict) -> dict | None:
    """The case input of an item once its draft is known: candidates (relevance, rerank),
    passages (QA, claims), the donor query of an empty highlight item. Deterministic."""
    t = it["task_id"]
    ts = spec["silver"]["tasks"][t]
    rng = random.Random(stable_hash(seed, "silver-assemble", it["item_id"]))
    comp = it["documents"][0]["component"] or it["documents"][0]["id"]
    if t in ("ret.relevance_classify", "ret.rerank"):
        # Candidates (shuffled): the seed passage (unless the item has no relevant one); the
        # passages next to it in its document (the same subject, usually without the answer:
        # the source of "částečně relevantní"); passages of other documents retrieved by the
        # query alone (its subject), then by the query and the answer sentence; a random
        # passage of the stratum only as a filler.
        n = ts.get("candidates", 5)
        idx = lambda p: int(p["pid"].rsplit("#", 1)[1])
        k0 = idx({"pid": it["seed_pid"]})
        own = [p for p in pool.of_doc(it["documents"][0]["id"]) if p["pid"] != it["seed_pid"]]
        cands = []
        if it.get("kind") != "no_relevant":
            cands.append({"pid": it["seed_pid"], "text": it["seed_text"], "origin": "positive"})
        for p in sorted(own, key=lambda p: (abs(idx(p) - k0), idx(p)))[:ts.get("same_document", 2)]:
            cands.append({"pid": p["pid"], "text": p["text"], "origin": "same_document"})
        seen_comp = {comp}
        for key in (draft["query"], draft["query"] + " " + draft["answer_sentence"]):
            for p in pool.similar(key, 4 * n, it["stratum"], seen_comp):
                if len(cands) >= n:
                    break
                if p["component"] not in seen_comp:
                    seen_comp.add(p["component"])
                    cands.append({"pid": p["pid"], "text": p["text"], "origin": "retrieved"})
        while len(cands) < n:
            p = pool.random(rng, it["stratum"], seen_comp)
            seen_comp.add(p["component"])
            cands.append({"pid": p["pid"], "text": p["text"], "origin": "random"})
        rng.shuffle(cands)
        return {"query": draft["query"], "candidates": {"ABCDEFGH"[i]: c for i, c in enumerate(cands)}}
    if t in ("ret.grounded_answer", "sem.claim_verify"):
        key = draft["question"] if t == "ret.grounded_answer" else draft["claim"]
        n_extra = ts.get("distractors", 1)
        ps = [{"pid": it["seed_pid"], "text": it["seed_text"], "origin": "source"}]
        seen_comp = {comp}
        for p in pool.similar(key, 10, it["stratum"], seen_comp):
            if len(ps) > n_extra:
                break
            if p["component"] not in seen_comp:
                seen_comp.add(p["component"])
                ps.append({"pid": p["pid"], "text": p["text"], "origin": "retrieved"})
        rng.shuffle(ps)
        return {"passages": {str(i + 1): p for i, p in enumerate(ps)}}
    return {}


def check_requests(items: list[dict], answers: Answers, pool: Pool, spec: dict) -> tuple[list[dict], dict]:
    """Stage-2 requests of the items whose drafts are accepted; returns (requests, assembled
    inputs by item). Deterministic given the drafts, so it is recomputed whenever needed."""
    seed = spec.get("seed", 0)
    out, assembled = [], {}
    drafts = {it["item_id"]: draft_of(it, answers, spec) for it in items}
    for it in items:
        t, dr = it["task_id"], drafts[it["item_id"]]
        if t == "ext.ner":
            if not dr:
                continue
            disputes = ner_disputes(dr["primary"], dr["secondary"])
            if disputes:
                lines = "\n".join(f"{i + 1}. „{x}“ — annotator 1: {a or 'není entita'}; annotator 2: {b or 'není entita'}"
                                  for i, (x, a, b) in enumerate(disputes))
                out.append(_req(it, "check", "primary", NER_ADJUDICATE.format(text=it["text"], disputes=lines), spec))
            continue
        if t == "ret.relevant_span_highlight":
            if it["kind"] == "empty":
                dq = drafts.get(it.get("donor") or "")
                if not dq:
                    continue                   # waits for the donor's query
                assembled[it["item_id"]] = {"query": dq["query"], "donor": it["donor"]}
            elif dr:
                assembled[it["item_id"]] = {"query": dr["query"]}
            else:
                continue
            p = HL_MARK_PROMPT.format(query=assembled[it["item_id"]]["query"], numbered=_numbered(it["text"], it["sentences"]))
            for role in ("primary", "secondary"):
                out.append(_req(it, "check", role, p, spec))
            continue
        if not dr:
            continue
        a = assemble(it, dr, pool, seed, spec)
        assembled[it["item_id"]] = a
        if t in ("ret.relevance_classify", "ret.rerank"):
            for cid, c in a["candidates"].items():
                p = GRADE_PROMPT.format(query=a["query"], text=c["text"])
                for role in ("primary", "secondary"):
                    out.append(_req(it, "check", role, p, spec, k=cid))
        elif t == "ret.grounded_answer":
            p = QA_CHECK_PROMPT.format(question=dr["question"],
                                       passages=_passages_block({k: v["text"] for k, v in a["passages"].items()}))
            out.append(_req(it, "check", "secondary", p, spec))
        elif t == "sem.claim_verify":
            p = CLAIM_CHECK_PROMPT.format(claim=dr["claim"],
                                          passages=_passages_block({k: v["text"] for k, v in a["passages"].items()}))
            out.append(_req(it, "check", "secondary", p, spec))
    return out, assembled


def draft_of(it: dict, answers: Answers, spec: dict) -> dict | None:
    """The accepted draft of an item ({} for an empty highlight item, which has none)."""
    t = it["task_id"]
    reqs = {r["id"]: r for r in draft_requests([it], spec)}
    rid = f"silver/{it['item_id']}#draft:primary"
    if t == "ext.ner":
        a = answers.get(reqs[rid], "ner", {"text": it["text"]})
        b = answers.get(reqs[f"silver/{it['item_id']}#draft:secondary"], "ner", {"text": it["text"]})
        return {"primary": a["entities"], "secondary": b["entities"]} if a and b else None
    if t == "ret.relevant_span_highlight" and it["kind"] == "empty":
        return {}
    kind, ctx = {
        "ret.relevance_classify": ("query", {"text": it.get("seed_text")}),
        "ret.rerank": ("query", {"text": it.get("seed_text")}),
        "ret.relevant_span_highlight": ("hl_query", {}),
        "ret.grounded_answer": ("qa" if it.get("kind") == "answerable" else "qa_unans", {"text": it.get("seed_text")}),
        "sem.claim_verify": ("claim", {"text": it.get("seed_text"), "kind": it.get("kind")}),
    }[t]
    return answers.get(reqs[rid], kind, ctx)


# QA agreement: the blind answer must be one of the accepted forms up to inflection
_LEAD = {"v", "ve", "na", "do", "z", "ze", "od", "k", "ke", "u", "o", "po", "při", "roku", "roce", "r", "dne", "asi"}


def _answer_tokens(s: str) -> list[str]:
    t = re.findall(r"\w+", nfc(s).casefold())
    while t and t[0] in _LEAD and len(t) > 1:
        t = t[1:]
    return t


def answers_match(a: str, b: str) -> bool:
    """Same answer: the same number of words, numbers identical, other words identical or
    differing only in their ending (at least four letters, a common stem of at least three and
    at most two letters different at the end: Praha / Prahy, Novák / Nováka; Karel / Josef,
    1920 / 1921 do not match). Leading prepositions and "roku" are ignored. Anything less
    clear does not match (the item is dropped)."""
    ta, tb = _answer_tokens(a), _answer_tokens(b)
    if not ta or len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        if not (x.isalpha() and y.isalpha()) or min(len(x), len(y)) < 4:
            return False
        k = len(os.path.commonprefix([x, y]))
        if k < 3 or k < max(len(x), len(y)) - 2:
            return False
    return True


def _supported_by(answer: str, quotes: list[tuple[str, str]]) -> bool:
    """Every word of the answer occurs, up to its ending, in the answerer's own quotations."""
    qt = [w for _, q in quotes for w in _answer_tokens(q)]
    return all(any(answers_match(w, x) for x in qt) for w in _answer_tokens(answer))


def ner_disputes(a: list, b: list) -> list[tuple[str, str | None, str | None]]:
    """Mentions on which the two annotations differ: (text, type by 1 or None, type by 2 or None)."""
    da: dict[str, set] = defaultdict(set)
    db: dict[str, set] = defaultdict(set)
    for x, t in a:
        da[x].add(t)
    for x, t in b:
        db[x].add(t)
    out = []
    for x in sorted(set(da) | set(db)):
        if da.get(x, set()) != db.get(x, set()):
            out.append((x, "/".join(sorted(da[x])) or None, "/".join(sorted(db[x])) or None))
    return out


# ----------------------------------------------------------------------------- stage 3: freeze

def _anchor_all(text: str, s: str) -> list[tuple[int, int]]:
    """Every occurrence of s in text at word boundaries."""
    out = []
    for m in re.finditer(re.escape(s), text):
        a, b = m.span()
        if (a == 0 or not text[a - 1].isalnum()) and (b == len(text) or not text[b].isalnum()):
            out.append((a, b))
    return out


def freeze_item(it: dict, answers: Answers, assembled: dict, creqs: dict, spec: dict, log: Counter) -> dict | None:
    """The frozen silver item with its canonical target, or None (dropped; reason in log). Every
    answer of the item is evaluated before it is dropped, so that the next round re-runs all of
    its missing answers at once."""
    t = it["task_id"]
    ts = spec["silver"]["tasks"][t]
    iid = it["item_id"]
    dr = draft_of(it, answers, spec)
    base = {k: it[k] for k in ("item_id", "task_id", "stratum", "documents", "strata", "slices")}

    def drop(reason: str):
        log[f"{t}:dropped:{reason}"] += 1
        return None

    def done(f: dict) -> dict:
        f["provenance"] = answers.provenance(iid)
        return f

    def chk(rid: str, kind: str, ctx: dict):
        return answers.get(creqs[rid], kind, ctx) if rid in creqs else None

    if dr is None:
        return drop("draft_invalid")
    if t == "ext.ner":
        disputes = ner_disputes(dr["primary"], dr["secondary"])
        agreed = sorted(set(dr["primary"]) & set(dr["secondary"]))
        log[f"{t}:mentions_agreed"] += len(agreed)
        log[f"{t}:mentions_disputed"] += len(disputes)
        ignore: list[str] = []
        final = list(agreed)
        if disputes:
            adj = chk(f"silver/{iid}#check:primary", "adjudicate", {"n": len(disputes)})
            if adj is None:
                return drop("adjudication_invalid")
            for i, (x, _, _) in enumerate(disputes, 1):
                v = adj["decisions"][i]
                if v == UNSURE:
                    ignore.append(x)
                elif v != NO_ENTITY:
                    final.append((x, v))
        if len(ignore) > ts.get("max_unsure", 2):
            return drop("too_many_unsure")
        if any("\n" in x for x, _ in final) or any("\n" in x for x in ignore):
            # an OCR mention across a line break cannot be written in a line-per-mention answer
            return drop("mention_across_line_break")
        spans = []
        for x, lab in sorted(set(final)):
            occ = _anchor_all(it["text"], x) or [(it["text"].find(x), it["text"].find(x) + len(x))]
            spans += [{"start": a, "end": b, "text": x, "label": lab} for a, b in occ]
        spans.sort(key=lambda s: (s["start"], -s["end"]))
        return done({**base, "input": {"text": it["text"]},
                     "target": {"spans": spans, "label_set": NER_LABELS}, "ignore": sorted(set(ignore)),
                     "annotation": {"agreed": len(agreed), "disputed": len(disputes), "unsure": len(ignore)}})
    a = assembled.get(iid)
    if a is None:
        return drop("no_query")                # an empty highlight item whose donor has no query
    if t in ("ret.relevance_classify", "ret.rerank"):
        pairs = {cid: (chk(f"silver/{iid}#check:primary:{cid}", "grade", {}),
                       chk(f"silver/{iid}#check:secondary:{cid}", "grade", {})) for cid in a["candidates"]}
        if any(ga is None or gb is None for ga, gb in pairs.values()):
            return drop("grade_invalid")
        grades, n_disagree = {}, 0
        for cid, (ga, gb) in pairs.items():
            log[f"{t}:grade_pairs"] += 1
            if ga["label"] == gb["label"]:
                grades[cid] = GRADE[ga["label"]]
                log[f"{t}:grade_agree"] += 1
            else:
                n_disagree += 1
        pos = [cid for cid, c in a["candidates"].items() if c["origin"] == "positive"]
        if pos and pos[0] not in grades:
            return drop("positive_disputed")
        if pos and grades.get(pos[0]) != 2:
            return drop("positive_not_relevant")
        if it.get("kind") == "no_relevant" and any(g == 2 for g in grades.values()):
            return drop("no_relevant_has_relevant")
        if len(grades) < ts.get("min_candidates", 3):
            return drop("too_few_candidates")
        if t == "ret.rerank" and len(set(grades.values())) < 2:
            return drop("one_grade_only")
        ids = [cid for cid in a["candidates"] if cid in grades]
        items = {"ABCDEFGH"[i]: a["candidates"][cid]["text"] for i, cid in enumerate(ids)}   # relabel A..
        g2 = {"ABCDEFGH"[i]: grades[cid] for i, cid in enumerate(ids)}
        origin = {"ABCDEFGH"[i]: a["candidates"][cid]["origin"] for i, cid in enumerate(ids)}
        inp = {"query": a["query"], "items": items}
        if t == "ret.relevance_classify":
            inv = {v: k for k, v in GRADE.items()}
            target = {"per_item": {k: [inv[g]] for k, g in g2.items()}, "label_set": REL_LABELS,
                      "labels": None, "multi_label": False, "explanation": None}
        else:
            ranked = sorted(g2, key=lambda k: (-g2[k], k))
            target = {"ranked": ranked, "grades": g2, "cutoff": None}
        return done({**base, "input": inp, "target": target, "candidate_origin": origin, "kind": it.get("kind"),
                     "annotation": {"dropped_candidates": n_disagree}})
    if t == "ret.relevant_span_highlight":
        n = len(it["sentences"])
        ma = chk(f"silver/{iid}#check:primary", "mark", {"n": n})
        mb = chk(f"silver/{iid}#check:secondary", "mark", {"n": n})
        if ma is None or mb is None:
            return drop("marks_invalid")
        A, B = set(ma["relevant"]), set(mb["relevant"])
        log[f"{t}:sentence_pairs"] += n
        log[f"{t}:sentence_agree"] += n - len(A ^ B)
        gold, ignore = sorted(A & B), sorted(A ^ B)
        if it["kind"] == "positive" and it["target_sentence"] not in gold:
            return drop("target_not_marked_by_both")
        if it["kind"] == "empty" and (A or B):
            return drop("empty_not_empty")
        if len(ignore) > ts.get("max_disputed", 1):
            return drop("too_many_disputed")
        sp = lambda i: {"start": it["sentences"][i][0], "end": it["sentences"][i][1],
                        "text": it["text"][it["sentences"][i][0]:it["sentences"][i][1]], "label": "relevantní"}
        return done({**base, "input": {"query": a["query"], "text": it["text"]},
                     "target": {"spans": [sp(i) for i in gold], "label_set": ["relevantní"]},
                     "ignore_spans": [sp(i) for i in ignore], "kind": it["kind"],
                     "annotation": {"marked_primary": sorted(A), "marked_secondary": sorted(B)}})
    passages = {k: v["text"] for k, v in a["passages"].items()}
    src = next(k for k, v in a["passages"].items() if v["origin"] == "source")
    origin = {k: v["origin"] for k, v in a["passages"].items()}
    if t == "ret.grounded_answer":
        c = chk(f"silver/{iid}#check:secondary", "qa_check", {"passages": passages})
        if c is None:
            return drop("check_invalid")
        if it["kind"] == "answerable":
            log[f"{t}:answerable_checked"] += 1
            if c["answer"] is None:
                return drop("blind_no_answer")
            if not any(answers_match(c["answer"], g) for g in dr["answers"]):
                return drop("blind_answer_differs")
            if not _supported_by(c["answer"], c["evidence"]):
                return drop("blind_answer_not_in_its_quotations")
            log[f"{t}:answerable_agree"] += 1
            a0 = passages[src].find(dr["evidence"])
            target = {"answer": dr["answers"][0], "answers": dr["answers"], "answer_is_span": True, "answerable": True,
                      "evidence": [{"source_id": src, "start": a0, "end": a0 + len(dr["evidence"]), "text": dr["evidence"]}]}
        else:
            log[f"{t}:unanswerable_checked"] += 1
            if c["answer"] is not None:
                return drop("blind_answered_unanswerable")
            log[f"{t}:unanswerable_agree"] += 1
            target = {"answer": None, "answers": [], "answer_is_span": False, "answerable": False, "evidence": []}
        return done({**base, "input": {"query": dr["question"], "items": passages}, "target": target, "kind": it["kind"],
                     "passage_origin": origin,
                     "annotation": {"blind_answer": c["answer"], "blind_evidence": c["evidence"]}})
    if t == "sem.claim_verify":
        c = chk(f"silver/{iid}#check:secondary", "claim_check", {"passages": passages})
        if c is None:
            return drop("check_invalid")
        log[f"{t}:checked:{it['kind']}"] += 1
        if c["verdict"] != KIND_VERDICT[it["kind"]]:
            return drop("blind_verdict_differs")
        log[f"{t}:agree:{it['kind']}"] += 1
        ev = []
        if dr["evidence"]:
            a0 = passages[src].find(dr["evidence"])
            ev = [{"source_id": src, "start": a0, "end": a0 + len(dr["evidence"]), "text": dr["evidence"]}]
        target = {"verdict": KIND_VERDICT[it["kind"]], "evidence": ev, "label_set": VERDICTS}
        return done({**base, "input": {"query": dr["claim"], "items": passages}, "target": target, "kind": it["kind"],
                     "passage_origin": origin,
                     "annotation": {"blind_verdict": c["verdict"], "blind_evidence": c["evidence"]}})
    raise ValueError(t)


def freeze(items: list[dict], answers: Answers, pool: Pool, spec: dict,
           doc_refs: dict[str, dict] | None = None) -> tuple[list[dict], dict, Counter]:
    """Frozen items, statistics and the log. Evaluates every current request: afterwards
    `answers.todo()` lists the requests of the next round."""
    log: Counter = Counter()
    creqs, assembled = check_requests(items, answers, pool, spec)
    creqs = {r["id"]: r for r in creqs}
    out = []
    for it in items:
        f = freeze_item(it, answers, assembled, creqs, spec, log)
        if f is not None:
            log[f"{it['task_id']}:kept"] += 1
            if doc_refs:                     # every document a passage of the case comes from
                a = assembled.get(it["item_id"]) or {}
                pids = [c["pid"] for c in a.get("candidates", {}).values()] + \
                       [c["pid"] for c in a.get("passages", {}).values()]
                have = {d["id"] for d in f["documents"]}
                for doc_id in dict.fromkeys(pid.rsplit("#", 1)[0] for pid in pids):
                    if doc_id not in have and doc_id in doc_refs:
                        f["documents"].append(doc_refs[doc_id])
                        have.add(doc_id)
            out.append(f)
    return out, agreement_stats(log, items, out, spec), log


def pick(frozen: list[dict], task_id: str, tspec: dict, seed: int, rejected: dict | None = None) -> list[dict]:
    """The frozen items a task's cases are built from: in hash order, up to the quota of each
    stratum or kind, without the items rejected in the spot check. A quota that cannot be
    filled is left short (a smaller reliable task rather than dubious references)."""
    key = tspec.get("quota_key", "stratum")
    left = dict(tspec["quotas"])
    out = []
    fs = [f for f in frozen if f["task_id"] == task_id and f["item_id"] not in (rejected or {})]
    for f in sorted(fs, key=lambda f: stable_unit(seed, task_id, "pick", f["item_id"])):
        k = f["stratum"] if key == "stratum" else f.get("kind")
        if left.get(k, 0) > 0:
            left[k] -= 1
            out.append(f)
    return out


def _quota_key(f: dict, tspec: dict) -> str:
    return f["stratum"] if tspec.get("quota_key", "stratum") == "stratum" else f.get("kind")


def agreement_stats(log: Counter, items: list[dict], frozen: list[dict], spec: dict) -> dict:
    """Agreement (a diagnostic of reference reliability, not a model metric), the reasons items
    were dropped, and the coverage of the frozen and of the selected (benchmark) items."""
    by_task = Counter(it["task_id"] for it in items)
    st: dict = {"tasks": {}}
    rejected = spec["silver"].get("rejected") or {}
    for t, n in sorted(by_task.items()):
        d = {"drafted": n, "kept": log[f"{t}:kept"],
             "dropped": {k.split(":dropped:")[1]: v for k, v in log.items() if k.startswith(f"{t}:dropped:")}}
        r = lambda a, b: round(log[a] / log[b], 3) if log[b] else None
        if t == "ext.ner":
            tot = log[f"{t}:mentions_agreed"] + log[f"{t}:mentions_disputed"]
            d["mention_agreement"] = round(log[f"{t}:mentions_agreed"] / tot, 3) if tot else None
        elif t in ("ret.relevance_classify", "ret.rerank"):
            d["grade_agreement"] = r(f"{t}:grade_agree", f"{t}:grade_pairs")
        elif t == "ret.relevant_span_highlight":
            d["sentence_agreement"] = r(f"{t}:sentence_agree", f"{t}:sentence_pairs")
        elif t == "ret.grounded_answer":
            d["blind_agreement_answerable"] = r(f"{t}:answerable_agree", f"{t}:answerable_checked")
            d["blind_agreement_unanswerable"] = r(f"{t}:unanswerable_agree", f"{t}:unanswerable_checked")
        elif t == "sem.claim_verify":
            d["blind_agreement"] = {k: r(f"{t}:agree:{k}", f"{t}:checked:{k}") for k in KIND_VERDICT}
        tspec = spec["tasks"].get(t) or {"quotas": {}}
        fs = [f for f in frozen if f["task_id"] == t]
        sel = pick(frozen, t, tspec, spec.get("seed", 0), rejected) if tspec.get("quotas") else []
        d["by_stratum"] = {s: {"drafted": sum(i["task_id"] == t and i["stratum"] == s for i in items),
                               "kept": sum(f["stratum"] == s for f in fs), "selected": sum(f["stratum"] == s for f in sel)}
                           for s in ("contemporary", "historical", "ocr")}
        kinds = sorted({i.get("kind") for i in items if i["task_id"] == t and i.get("kind")})
        if kinds:
            d["by_kind"] = {k: {"drafted": sum(i["task_id"] == t and i.get("kind") == k for i in items),
                                "kept": sum(f.get("kind") == k for f in fs), "selected": sum(f.get("kind") == k for f in sel)}
                            for k in kinds}
        if tspec.get("quotas"):
            got = Counter(_quota_key(f, tspec) for f in sel)
            d["short_of_quota"] = {k: v - got[k] for k, v in tspec["quotas"].items() if got[k] < v}
        d["rejected_in_review"] = sum(1 for f in fs if f["item_id"] in rejected)
        d["coverage_selected"] = _coverage(t, sel)
        st["tasks"][t] = d
    return st


def _coverage(t: str, fs: list[dict]) -> dict:
    if t == "ext.ner":
        c = Counter(s["label"] for f in fs for s in f["target"]["spans"])
        return {"mentions_by_type": dict(c), "cases_without_entity": sum(not f["target"]["spans"] for f in fs)}
    if t == "ret.relevance_classify":
        return {"grades": dict(Counter(v[0] for f in fs for v in f["target"]["per_item"].values())),
                "cases_without_relevant": sum("relevantní" not in [v[0] for v in f["target"]["per_item"].values()] for f in fs)}
    if t == "ret.rerank":
        return {"grades": dict(Counter(g for f in fs for g in f["target"]["grades"].values())),
                "candidates": dict(Counter(len(f["target"]["grades"]) for f in fs))}
    if t == "ret.relevant_span_highlight":
        return {"relevant_sentences": dict(Counter(len(f["target"]["spans"]) for f in fs)),
                "with_disputed_sentence": sum(bool(f.get("ignore_spans")) for f in fs)}
    if t in ("ret.grounded_answer", "sem.claim_verify"):
        return {"kinds": dict(Counter(f.get("kind") for f in fs)),
                "source_passage_position": dict(Counter(next(k for k, v in f["passage_origin"].items() if v == "source")
                                                        for f in fs))}
    return {}


def review_sample(frozen: list[dict], spec: dict, per_task: int = 8) -> str:
    """The spot-check sheet: per task the first `per_task` items the benchmark is built from (in
    their pick order, so a rejected item is replaced by the next one, which then appears here)."""
    rejected = spec["silver"].get("rejected") or {}
    lines = ["# Silver references: review sample", "",
             "These are items the benchmark will use. Read each; to reject an item, add it to "
             "`silver.rejected` in the spec with a short reason (`<item_id>: <reason>`), then freeze "
             "and build again: the next frozen item takes its place and appears here.", ""]
    for t, tspec in spec["tasks"].items():
        if tspec.get("builder") != "silver":
            continue
        sel = pick(frozen, t, tspec, spec.get("seed", 0), rejected)
        lines += [f"## {t}", ""]
        for f in sel[:per_task]:
            lines += [f"### {f['item_id']} ({f['stratum']}{', ' + f['kind'] if f.get('kind') else ''})", ""]
            inp = f["input"]
            if "query" in inp:
                lines += [f"**{'Tvrzení' if t == 'sem.claim_verify' else 'Dotaz'}:** {inp['query']}", ""]
            if "text" in inp:
                lines += ["```", inp["text"], "```", ""]
            for k, v in (inp.get("items") or {}).items():
                lines += [f"- **[{k}]** {v}"]
            lines += ["", "**Reference:** `" + json.dumps(_brief_target(f), ensure_ascii=False) + "`", ""]
    return "\n".join(lines)


def _brief_target(f: dict):
    t = f["target"]
    if f["task_id"] == "ext.ner":
        return {"entities": sorted({(s["text"], s["label"]) for s in t["spans"]}), "ignored": f.get("ignore")}
    if f["task_id"] == "ret.relevant_span_highlight":
        return {"relevant": [s["text"] for s in t["spans"]], "disputed (not scored)": [s["text"] for s in f["ignore_spans"]]}
    if f["task_id"] == "ret.relevance_classify":
        return t["per_item"]
    if f["task_id"] == "ret.rerank":
        return t["grades"]
    if f["task_id"] == "ret.grounded_answer":
        return {"answers": t["answers"], "evidence": [e["text"] for e in t["evidence"]],
                "blind answer": f["annotation"]["blind_answer"]}
    return {"verdict": t["verdict"], "evidence": [e["text"] for e in t["evidence"]],
            "blind evidence": f["annotation"]["blind_evidence"]}
