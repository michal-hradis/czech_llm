"""Query bundles not tied to an answering passage (#35): topic/discovery, known-document and
mixed-intent search needs.

The bundles of `query_bundle` all start from a narrowly answerable passage: every query asks for
a fact the passage states. Real search needs are broader. `topic_bundle` (a generator of
ret.query_generate with `query_intent` discovery, known_document or mixed) writes queries for
which a passage is one relevant result among many, or the document sought:

* **discovery**: an exploratory request about the passage's topic (an overview, materials,
  history of something, documents of a period), not a single fact;
* **known_document**: the user looks for this particular document and identifies it by what the
  catalogue says of it (title, author, year, kind, place, publisher, sitting) - only the
  metadata given to the teacher (`topic_seed` puts the document's catalogue record,
  `czech_gen.det.records.catalogue_row`, or a Wikipedia article's title in the instance's
  strata) and nothing invented;
* **mixed**: one request with two needs, e.g. a document and a fact about it, or a topic and a
  constraint (a period, a place, a kind of document).

Every query gets the variants of `query_bundle` (keywords, verbose, english, context/followup,
underspecified/clarification), so the query-only projections (ret.query_rewrite,
ret.query_clarify, ret.query_classify, ret.query_expansion) take these bundles as they take the
factual ones. There is no evidence: the evidence-based tasks (grounded answers, multi-passage
questions, focused summaries, titles) skip a bundle without `evidence`.

These records are intermediate annotations: their own ret.query_generate presentation is not
supported (tasks.yaml `supported: {query_intent: [factual]}`), because the student instruction
of ret.query_generate asks for queries the passage answers, and known-document queries use
catalogue metadata the student does not see. The passage grounds the generation only; the
derived inputs are document-free.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..answers import parse_json
from ..interfaces import GenericSampler, Reject
from ..det.records import catalogue_row
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .. import units
from .common import one_line
from .queries import PAIRS, QueryBundleTeacher, refers_to_passage

INTENTS = ("discovery", "known_document", "mixed")
TOPIC_VARIANTS = ("keywords", "verbose", "english", "context", "followup", "underspecified", "clarification")


def metadata(doc: dict) -> dict | None:
    """What a user may know of the document: its catalogue record (Wikisource, semANT/Kramerius,
    PSP; czech_gen.det.records) or, for Wikipedia, the article title. None when there is no
    reliable record."""
    if doc["source"] == "wikipedia":
        t = (doc.get("title") or "").strip()
        return {"název hesla": t, "zdroj": "Wikipedie"} if t else None
    row = catalogue_row(doc)
    if row is None:
        return None
    return {k: v for k, v in row.items() if not k.startswith("_") and v}


class TopicSeed(GenericSampler):
    """A passage as the seed of a topic bundle, with the document's catalogue metadata in
    strata (`metadata`). The query_intent is drawn per document; known_document and mixed need
    metadata (documents without it are not sampled for them)."""
    name = "topic_seed"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        params = ctx.parameters(task, spec, doc)
        intent = params.get("query_intent")
        if intent not in INTENTS:
            return None
        meta = metadata(doc)
        if intent in ("known_document", "mixed") and not meta:
            return None
        span = units.take(spec["unit"], doc["text"], ctx.u(task["id"], "pos", doc["id"]), tuple(spec["length_words"]))
        if span is None:
            return None
        text = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(text, spec):
            return None
        return make_instance(task_id=task["id"], parameters=params, input={"text": text},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "metadata": meta})


TOPIC_PROMPT = """The Czech passage below comes from a collection of Czech documents (contemporary,
historical or OCR-scanned). It is only a sample of what the collection holds. Write {n} different
realistic search requests in Czech that users of a search engine or digital library might type,
of this kind:

{intent}

Requirements:
- Each request makes sense without seeing the passage, and no request refers to "the text",
  "the article", "the passage" or "the document".
- The requests differ from each other.
- {style}

Then write, for each request, the same need in other forms. A form keeps exactly the need of the
request: the same subjects, titles, names, periods and constraints, nothing added and nothing
left out.
- "keywords": the request as a short keyword search (2 to 6 words, not a question).
- "verbose": the same request as a wordy, informal message (15 to 40 words); only add words that
  carry no information (a greeting, politeness, a general reason).
- "english": the request in English, as an English-speaking user would type it.
- "context" and "followup": one sentence a user said earlier in the conversation that names the
  main subject (it must not contain the request itself), and a follow-up request that refers to
  the subject only by a pronoun, "tam", "tehdy" or by leaving it out; together they mean exactly
  the request.
- "underspecified": the request rewritten so that it cannot be served without asking the user
  (an unresolved reference such as "ta kniha", "ten autor", or a missing constraint the results
  depend on), and "clarification": one short Czech question to the user asking for it.
{metadata}
PASSAGE:
<<<
{text}
>>>

JSON: {"queries": [{"query": "...", "keywords": "...", "verbose": "...", "english": "...", "context": "...", "followup": "...", "underspecified": "...", "clarification": "..."}]}"""
INTENT_EN = {
    "discovery": ("Exploratory requests about the topic of the passage: the user wants an overview, materials "
                  "or documents on the subject (its history, development, people, places, a period), not one "
                  "particular fact. The passage would be one of many relevant results. Examples of the kind: "
                  "\"dějiny cukrovarnictví na Kolínsku\", \"Jaké články psaly noviny o stavbě přehrady Orlík?\", "
                  "\"materiály o výchově dětí v 19. století\"."),
    "known_document": ("Requests by a user who looks for this particular document (the work, book, periodical "
                       "issue, article or record the passage comes from) and identifies it by what is known about "
                       "it. Use only the catalogue information below (and what the passage itself shows); never "
                       "invent a title, author, date or other detail. Each request names at least one of the "
                       "listed values (e.g. the title or the author), as users do: exactly or loosely, possibly "
                       "with the kind of document. Examples of the kind: \"Babička Božena Němcová celý text\", "
                       "\"Hledám stenozáznam ze 4. schůze sněmovny z 8. ledna 1997.\""),
    "mixed": ("Requests with two needs at once: the document itself together with a fact or topic in it, or a "
              "topic together with a constraint on the documents (a period, a place, a kind of document). Use "
              "only the catalogue information below and what the passage shows; invent nothing. Examples of the "
              "kind: \"Kdo napsal Babičku a kde si ji můžu přečíst?\", \"články o povodních v Praze z let 1890 až "
              "1900\"."),
}
STYLE_T = {"keywords": "Write them as keyword requests typed into a search box.",
           "question": "Write them as natural requests or questions, as a user would type them.",
           "mixed": "Write some as keyword requests and some as natural requests or questions."}
META_BLOCK = """
CATALOGUE INFORMATION ABOUT THE DOCUMENT (what a user may know of it):
{lines}
"""


class TopicBundleTeacher(QueryBundleTeacher):
    """ret.query_generate (query_intent discovery, known_document, mixed): requests with the
    query-only variants of query_bundle and no evidence; the intent of every query in target
    `intents`. Checks: n distinct one-line requests, not referring to the passage; a
    known_document request names a catalogue value (a word of the title or the author's
    surname, by its stem). Variants as query_bundle's (a failing variant is left out)."""
    name = "topic_bundle"
    route = "document_free"
    version = "3"           # 3: forms and clarifications naming catalogue values the request does not are left out (#66)
    prompt_version = "topic-1"
    max_output_tokens = 2200
    SUPPORTED = {"query_intent": INTENTS, "lexical_overlap": ("allowed",)}
    REQUIRED_PARAMS = ("query_intent",)
    checks = ("exactly n_queries non-empty, distinct one-line requests, none referring to the passage",
              "known_document: every request names a catalogue value (a title word or the author's surname, "
              "by stem); mixed: at least one request does",
              "variants as query_bundle's: a non-empty single line, context/followup and "
              "underspecified/clarification only as pairs, keywords at most 8 words and not a question, "
              "clarification a question",
              "context/followup left out when a name of the request (a capitalized word not starting it) is in "
              "neither, by stem",
              "catalogue leakage: a form naming a title word or the author's surname that the request does not "
              "name, or a clarification naming one that the underspecified request does not, is left out")
    diagnostics = ("discovery: a request with a digit-only or very short single-fact form (a lexical cue only)",
                   "a variant left out of the bundle, with the reason")
    limitations = ("the intent is the instruction's; whether a request is exploratory or names the document is "
                   "not judged (ret.query_classify annotates it independently)",
                   "known-document needs use only the catalogue metadata of Wikisource, semANT/Kramerius, PSP "
                   "and Wikipedia titles",
                   "no evidence: the passage is one relevant result, not the answer")

    def prompt_template(self):
        return TOPIC_PROMPT + repr(INTENT_EN) + repr(STYLE_T) + META_BLOCK

    def request(self, inst):
        p = inst["parameters"]
        meta = inst["strata"].get("metadata") or {}
        lines = "\n".join(f"- {k}: {v}" for k, v in meta.items())
        intent = p["query_intent"]
        prompt = fill(TOPIC_PROMPT, n=int(p.get("n_queries", 3)), intent=INTENT_EN[intent],
                      style=STYLE_T[p.get("style", "mixed")],
                      metadata=fill(META_BLOCK, lines=lines) if (meta and intent != "discovery") else "",
                      text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        qs = d.get("queries")
        if not isinstance(qs, list) or not all(isinstance(q, dict) for q in qs):
            raise Reject('"queries" must be a list of objects')
        p = inst["parameters"]
        n = int(p.get("n_queries", 3))
        intent = p["query_intent"]
        problems, items = [], []
        if len(qs) != n:
            problems.append(f"{len(qs)} requests given, exactly {n} required")
        meta = inst["strata"].get("metadata") or {}
        stems = catalogue_stems(meta)
        named = []
        for q in qs:
            try:
                query = one_line(q.get("query"), "query")
            except Reject as e:
                problems.append(str(e))
                continue
            if refers_to_passage(query):
                problems.append(f"{query!r} refers to the passage: the user has not seen it")
            hit = names_value(query, stems)
            named.append(hit)
            if intent == "known_document" and not hit:
                problems.append(f"{query!r} does not name the document by the catalogue information (its title "
                                "or author)")
            if intent == "discovery" and len(words(query)) <= 1:
                self.note(f"diagnostic: discovery request of one word: {query!r}")
            items.append(query)
        if len({q.casefold() for q in items}) != len(items):
            problems.append("the requests are not all different")
        if intent == "mixed" and stems and items and not any(named):
            problems.append("no request names the document or its catalogue information")
        if problems:
            raise Reject("; ".join(problems))
        good = [q for q in qs if isinstance(q.get("query"), str) and q["query"].strip()]
        variants = [self._variants(query, q, stems) for query, q in zip(items, good)]
        return {"items": items, "ordered": False, "variants": variants, "combined": None,
                "intents": [intent] * len(items)}

    def _variants(self, query: str, q: dict, stems: set[str] = frozenset()) -> dict:
        v = self.query_variants(query, {k: q.get(k) for k in TOPIC_VARIANTS})
        v.pop("broad", None)
        # catalogue leakage (#66): a form that names the title or author when the request does not, or a
        # clarification that names them when the underspecified request does not (the document-free
        # query_clarify target would then know the document)
        for k in [k for k in v if k not in ("clarification", "underspecified")]:
            if names_value(v[k], stems) and not names_value(query, stems):
                self.note(f"diagnostic: variant {k} left out: names the catalogue information, the request does not")
                v.pop(k)
        if "clarification" in v and names_value(v["clarification"], stems) and \
                not names_value(v.get("underspecified", ""), stems):
            self.note("diagnostic: variant underspecified/clarification left out: the clarification names the "
                      "catalogue information")
            v.pop("clarification")
        if "followup" in v:
            lost = names_lost(query, v["context"] + " " + v["followup"])
            if lost:                # the conversation would not mean the request: no resolve_context item
                self.note(f"diagnostic: variant context/followup left out: {', '.join(lost)} of the request "
                          "named in neither")
                v.pop("context", None)
                v.pop("followup", None)
        for a, b in PAIRS:
            if (a in v) != (b in v):
                v.pop(a, None)
                v.pop(b, None)
        return v


STEM_WORD = re.compile(r"[^\W\d_]{4,}")


def catalogue_stems(meta: dict) -> set[str]:
    """Stems (the first 4-5 letters, lower case) of the words of the title and of the author's
    surname (the last word of the name), or of the PSP designation; generic words left out."""
    out = set()
    for k in ("název", "název hesla", "autor", "označení"):
        v = meta.get(k)
        if not v:
            continue
        ws = STEM_WORD.findall(v)
        if k == "autor":
            ws = ws[-1:]
        for w in ws:
            if w.casefold() not in GENERIC:
                out.add(w.casefold()[:max(4, min(5, len(w) - 2))])
    return out


GENERIC = frozenset("""
stenoprotokol stenozáznam schůze sněmovny poslanecké České republiky českého čeština kniha díl svazek
sešit ročník číslo část kapitola příloha národní listy
""".split())


NAME = re.compile(r"(?<=\s)[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]{2,}")


def names_lost(query: str, conversation: str) -> list[str]:
    """The names of the request (capitalized words not starting it) of which neither the earlier
    message nor the follow-up has a word with the same stem (the first 3-6 letters)."""
    ws = [w.casefold() for w in re.findall(r"[^\W\d_]+", conversation)]
    lost = []
    for n in NAME.findall(query):
        stem = n.casefold()[:max(3, min(6, len(n) - 2))]
        if not any(w.startswith(stem) for w in ws):
            lost.append(n)
    return lost


def names_value(query: str, stems: set[str]) -> bool:
    return any(w.casefold().startswith(tuple(stems)) for w in STEM_WORD.findall(query)) if stems else False


SAMPLERS = {s.name: s for s in (TopicSeed(),)}
GENERATORS = {g.name: g for g in (TopicBundleTeacher,)}
