"""Silver references for bench-0.2: NER, query-passage relevance, reranking, relevant-sentence
highlighting, grounded QA and claim verification (approach `silver` in the catalogue).

The references are prepared once by two independent annotator models (configured in the spec:
`silver.annotators.primary` / `.secondary`; neither may be an evaluated teacher candidate),
checked automatically, spot-checked and then frozen. Evaluated models are afterwards scored
against the frozen references without any model call.

Pipeline (file based; the model calls are run by the inference runner of #5):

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

Every request has a stable id `silver/<task>/<item>#<stage>:<role>[:<k>]`; results are JSONL
records {id, output, model?, provider?, settings?, error?} as written by the #5 runner.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from czech_corpus.utils import DATA_ROOT, guess_language, stable_hash, stable_unit

from .judge import find_spans
from .metrics import token_f1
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
                if text and passage_ok(text):
                    sents = _sentence_spans(text)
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
    return items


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

- "relevantní": the passage answers the query or gives the requested information.
- "částečně relevantní": the passage is on the topic of the query and gives part of the requested
  information or necessary context, but does not answer it.
- "nerelevantní": anything else, including passages that share words with the query but are about
  another person, place, event or time.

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
        quotes = [(str(e["passage"]), e["quote"]) for e in ev]
        if kind == "qa_check":
            a = d.get("answer")
            if a is not None and not _str(a):
                return None, ["answer must be a string or null"]
            return {"answer": a, "evidence": quotes}, []
        if d.get("verdict") not in VERDICTS:
            return None, [f"verdict {d.get('verdict')!r}"]
        return {"verdict": d["verdict"], "evidence": quotes}, []
    raise ValueError(kind)


# ----------------------------------------------------------------------------- results

def read_results(paths: list[Path]) -> dict[str, dict]:
    """Result records by request id; a later successful record replaces an earlier one (reruns)."""
    import gzip
    out: dict[str, dict] = {}
    for p in paths:
        with open(p, "rb") as fb:
            gz = fb.read(2) == b"\x1f\x8b"           # runners may or may not compress
        with (gzip.open(p, "rt", encoding="utf-8") if gz else open(p, encoding="utf-8")) as f:
            recs = [json.loads(x) for x in f if x.strip()]
        for r in recs:
            if r.get("output") is None and r["id"] in out:
                continue
            out[r["id"]] = r
    return out


def _answer(results: dict, rid: str, kind: str, ctx: dict, log: Counter, spec: dict) -> dict | None:
    r = results.get(rid)
    if r is None:
        log["missing"] += 1
        log["_bad:" + rid] += 1
        return None
    role = rid.split("#")[1].split(":")[1]
    want = spec["silver"]["annotators"][role]["model"]
    if r.get("model") and not str(r["model"]).startswith(want):
        raise ValueError(f"{rid}: answered by {r['model']!r}, the {role} annotator is {want!r}")
    a, probs = validate(kind, r.get("output"), ctx)
    if a is None:
        log["invalid"] += 1
        log["invalid:" + kind] += 1
        log["_bad:" + rid] += 1
    return a


def bad_ids(log: Counter) -> set[str]:
    """Request ids whose answer is missing or invalid (to re-run)."""
    return {k[5:] for k in log if k.startswith("_bad:")}


# ----------------------------------------------------------------------------- stage 2: check

def assemble(it: dict, draft: dict, pool: Pool, seed: int, spec: dict) -> dict | None:
    """The case input of an item once its draft is known: candidates (relevance, rerank),
    passages (QA, claims), the donor query of an empty highlight item. Deterministic."""
    t = it["task_id"]
    ts = spec["silver"]["tasks"][t]
    rng = random.Random(stable_hash(seed, "silver-assemble", it["item_id"]))
    comp = it["documents"][0]["component"] or it["documents"][0]["id"]
    if t in ("ret.relevance_classify", "ret.rerank"):
        n = ts.get("candidates", 5)
        own = [p for p in pool.of_doc(it["documents"][0]["id"]) if p["pid"] != it["seed_pid"]]
        cands = []
        if it.get("kind") != "no_relevant":
            cands.append({"pid": it["seed_pid"], "text": it["seed_text"], "origin": "positive"})
        if own:
            p = own[rng.randrange(len(own))]
            cands.append({"pid": p["pid"], "text": p["text"], "origin": "same_document"})
        seen_comp = {comp}
        for p in pool.similar(draft["query"] + " " + draft["answer_sentence"], 4 * n, it["stratum"], seen_comp):
            if len(cands) >= n - 1:
                break
            if p["component"] in seen_comp:
                continue
            seen_comp.add(p["component"])
            cands.append({"pid": p["pid"], "text": p["text"], "origin": "retrieved"})
        p = pool.random(rng, it["stratum"], seen_comp)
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


def check_requests(items: list[dict], results: dict, pool: Pool, spec: dict) -> tuple[list[dict], dict]:
    """Stage-2 requests from the draft results; returns (requests, assembled inputs by item)."""
    seed = spec.get("seed", 0)
    log: Counter = Counter()
    out, assembled = [], {}
    drafts = {it["item_id"]: draft_of(it, results, log, spec) for it in items}
    hl_donors = defaultdict(list)          # stratum -> positive highlight items with a query
    for it in items:
        if it["task_id"] == "ret.relevant_span_highlight" and it["kind"] == "positive" and drafts[it["item_id"]]:
            hl_donors[it["stratum"]].append(it)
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
                donors = [x for x in hl_donors[it["stratum"]] if x["documents"][0]["component"] != it["documents"][0]["component"]]
                if not donors:
                    continue
                donor = donors[stable_hash(seed, "donor", it["item_id"]) % len(donors)]
                query = drafts[donor["item_id"]]["query"]
                assembled[it["item_id"]] = {"query": query, "donor": donor["item_id"]}
            elif dr:
                query = dr["query"]
                assembled[it["item_id"]] = {"query": query}
            else:
                continue
            p = HL_MARK_PROMPT.format(query=query, numbered=_numbered(it["text"], it["sentences"]))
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
    return out, assembled, log


def draft_of(it: dict, results: dict, log: Counter, spec: dict) -> dict | None:
    t = it["task_id"]
    rid = f"silver/{it['item_id']}#draft:primary"
    if t == "ext.ner":
        a = _answer(results, rid, "ner", {"text": it["text"]}, log, spec)
        b = _answer(results, f"silver/{it['item_id']}#draft:secondary", "ner", {"text": it["text"]}, log, spec)
        return {"primary": a["entities"], "secondary": b["entities"]} if a and b else None
    if t in ("ret.relevance_classify", "ret.rerank"):
        return _answer(results, rid, "query", {"text": it["seed_text"]}, log, spec)
    if t == "ret.relevant_span_highlight":
        return _answer(results, rid, "hl_query", {}, log, spec) if it["kind"] == "positive" else {}
    if t == "ret.grounded_answer":
        kind = "qa" if it["kind"] == "answerable" else "qa_unans"
        return _answer(results, rid, kind, {"text": it["seed_text"]}, log, spec)
    if t == "sem.claim_verify":
        return _answer(results, rid, "claim", {"text": it["seed_text"], "kind": it["kind"]}, log, spec)
    return None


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


def freeze_item(it: dict, results: dict, assembled: dict, spec: dict, log: Counter) -> dict | None:
    """The frozen silver item with its canonical target, or None (dropped; reason in log)."""
    t = it["task_id"]
    ts = spec["silver"]["tasks"][t]
    dr = draft_of(it, results, log, spec) if t != "ret.relevant_span_highlight" or it["kind"] == "positive" else {}
    base = {k: it[k] for k in ("item_id", "task_id", "stratum", "documents", "strata", "slices")}

    def drop(reason: str):
        log[f"{t}:dropped:{reason}"] += 1
        return None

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
            adj = _answer(results, f"silver/{it['item_id']}#check:primary", "adjudicate", {"n": len(disputes)}, log, spec)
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
        spans = []
        for x, lab in sorted(set(final)):
            occ = _anchor_all(it["text"], x) or [(it["text"].find(x), it["text"].find(x) + len(x))]
            spans += [{"start": a, "end": b, "text": x, "label": lab} for a, b in occ]
        spans.sort(key=lambda s: (s["start"], -s["end"]))
        return {**base, "input": {"text": it["text"]},
                "target": {"spans": spans, "label_set": NER_LABELS}, "ignore": sorted(set(ignore)),
                "annotation": {"agreed": len(agreed), "disputed": len(disputes), "unsure": len(ignore)}}
    if t in ("ret.relevance_classify", "ret.rerank"):
        a = assembled[it["item_id"]]
        grades, n_disagree = {}, 0
        for cid, c in a["candidates"].items():
            ga = _answer(results, f"silver/{it['item_id']}#check:primary:{cid}", "grade", {}, log, spec)
            gb = _answer(results, f"silver/{it['item_id']}#check:secondary:{cid}", "grade", {}, log, spec)
            if ga is None or gb is None:
                return drop("grade_invalid")
            log[f"{t}:grade_pairs"] += 1
            if ga["label"] == gb["label"]:
                grades[cid] = GRADE[ga["label"]]
                log[f"{t}:grade_agree"] += 1
            else:
                n_disagree += 1
                if c["origin"] == "positive":
                    return drop("positive_disputed")
        pos = [cid for cid, c in a["candidates"].items() if c["origin"] == "positive"]
        if pos and grades.get(pos[0]) != 2:
            return drop("positive_not_relevant")
        if it.get("kind") == "no_relevant" and any(g == 2 for g in grades.values()):
            return drop("no_relevant_has_relevant")
        min_n = ts.get("min_candidates", 3)
        if len(grades) < min_n:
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
        return {**base, "input": inp, "target": target, "candidate_origin": origin,
                "annotation": {"dropped_candidates": n_disagree}}
    if t == "ret.relevant_span_highlight":
        if it["item_id"] not in assembled:
            return drop("no_query")
        q = assembled[it["item_id"]]["query"]
        n = len(it["sentences"])
        ma = _answer(results, f"silver/{it['item_id']}#check:primary", "mark", {"n": n}, log, spec)
        mb = _answer(results, f"silver/{it['item_id']}#check:secondary", "mark", {"n": n}, log, spec)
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
        return {**base, "input": {"query": q, "text": it["text"]},
                "target": {"spans": [sp(i) for i in gold], "label_set": ["relevantní"]},
                "ignore_spans": [sp(i) for i in ignore], "kind": it["kind"],
                "annotation": {"marked_primary": sorted(A), "marked_secondary": sorted(B)}}
    if t == "ret.grounded_answer":
        a = assembled[it["item_id"]]
        passages = {k: v["text"] for k, v in a["passages"].items()}
        src = next(k for k, v in a["passages"].items() if v["origin"] == "source")
        chk = _answer(results, f"silver/{it['item_id']}#check:secondary", "qa_check", {"passages": passages}, log, spec)
        if chk is None:
            return drop("check_invalid")
        if it["kind"] == "answerable":
            f1 = max(token_f1(chk["answer"] or "", g) for g in dr["answers"])
            log[f"{t}:answerable_checked"] += 1
            if chk["answer"] is None or f1 < ts.get("min_answer_f1", 0.5):
                return drop("blind_answer_differs")
            log[f"{t}:answerable_agree"] += 1
            a0 = passages[src].find(dr["evidence"])
            target = {"answer": dr["answers"][0], "answers": dr["answers"], "answer_is_span": True, "answerable": True,
                      "evidence": [{"source_id": src, "start": a0, "end": a0 + len(dr["evidence"]), "text": dr["evidence"]}]}
        else:
            log[f"{t}:unanswerable_checked"] += 1
            if chk["answer"] is not None:
                return drop("blind_answered_unanswerable")
            log[f"{t}:unanswerable_agree"] += 1
            target = {"answer": None, "answers": [], "answer_is_span": False, "answerable": False, "evidence": []}
        return {**base, "input": {"query": dr["question"], "items": passages}, "target": target, "kind": it["kind"],
                "passage_origin": {k: v["origin"] for k, v in a["passages"].items()},
                "annotation": {"blind_answer": chk["answer"]}}
    if t == "sem.claim_verify":
        a = assembled[it["item_id"]]
        passages = {k: v["text"] for k, v in a["passages"].items()}
        src = next(k for k, v in a["passages"].items() if v["origin"] == "source")
        chk = _answer(results, f"silver/{it['item_id']}#check:secondary", "claim_check", {"passages": passages}, log, spec)
        if chk is None:
            return drop("check_invalid")
        log[f"{t}:checked:{it['kind']}"] += 1
        if chk["verdict"] != KIND_VERDICT[it["kind"]]:
            return drop("blind_verdict_differs")
        log[f"{t}:agree:{it['kind']}"] += 1
        ev = []
        if dr["evidence"]:
            a0 = passages[src].find(dr["evidence"])
            ev = [{"source_id": src, "start": a0, "end": a0 + len(dr["evidence"]), "text": dr["evidence"]}]
        target = {"verdict": KIND_VERDICT[it["kind"]], "evidence": ev, "label_set": VERDICTS}
        return {**base, "input": {"query": dr["claim"], "items": passages}, "target": target, "kind": it["kind"],
                "passage_origin": {k: v["origin"] for k, v in a["passages"].items()},
                "annotation": {"blind_verdict": chk["verdict"], "blind_evidence": chk["evidence"]}}
    raise ValueError(t)


def freeze(items: list[dict], results: dict, assembled: dict, spec: dict,
           doc_refs: dict[str, dict] | None = None) -> tuple[list[dict], dict, Counter]:
    """Frozen items, agreement statistics and the log (bad_ids(log) = answers to re-run)."""
    log: Counter = Counter()
    out = []
    for it in items:
        f = freeze_item(it, results, assembled, spec, log)
        if f is not None:
            log[f"{it['task_id']}:kept"] += 1
            if doc_refs:                     # every document a passage of the case comes from
                pids = [c["pid"] for c in (assembled.get(it["item_id"]) or {}).get("candidates", {}).values()] + \
                       [c["pid"] for c in (assembled.get(it["item_id"]) or {}).get("passages", {}).values()]
                have = {d["id"] for d in f["documents"]}
                for doc_id in dict.fromkeys(pid.rsplit("#", 1)[0] for pid in pids):
                    if doc_id not in have and doc_id in doc_refs:
                        f["documents"].append(doc_refs[doc_id])
                        have.add(doc_id)
            out.append(f)
    return out, agreement_stats(log, items), log


def agreement_stats(log: Counter, items: list[dict]) -> dict:
    by_task = Counter(it["task_id"] for it in items)
    st: dict = {"answers_missing": log["missing"], "answers_invalid": log["invalid"], "tasks": {}}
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
        st["tasks"][t] = d
    return st


def review_sample(frozen: list[dict], per_task: int = 8, seed: int = 0) -> str:
    """A Markdown sample of frozen items per task for reading (spot check)."""
    by: dict[str, list] = defaultdict(list)
    for f in frozen:
        by[f["task_id"]].append(f)
    lines = ["# Silver references: review sample", "",
             "Mark each item OK or describe the problem. Problems found here are fixed by dropping the item "
             "(or by a guideline change and a re-run before freezing).", ""]
    for t, fs in sorted(by.items()):
        rng = random.Random(stable_hash(seed, "review", t))
        lines += [f"## {t}", ""]
        for f in sorted(rng.sample(fs, min(per_task, len(fs))), key=lambda x: x["item_id"]):
            lines += [f"### {f['item_id']} ({f['stratum']})", ""]
            inp = f["input"]
            if "query" in inp:
                lines += [f"**{'Tvrzení' if t == 'sem.claim_verify' else 'Dotaz'}:** {inp['query']}", ""]
            if "text" in inp:
                lines += ["```", inp["text"], "```", ""]
            for k, v in (inp.get("items") or {}).items():
                lines += [f"- **[{k}]** {v}"]
            lines += ["", "**Reference:** `" + json.dumps(_brief_target(f), ensure_ascii=False) + "`", "", "- [ ] OK", ""]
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
        return {"answers": t["answers"], "evidence": [e["text"] for e in t["evidence"]]}
    return {"verdict": t["verdict"], "evidence": [e["text"] for e in t["evidence"]]}
