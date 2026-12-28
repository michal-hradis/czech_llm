"""Query understanding (#35): query variants, rewriting, decomposition, clarification,
expansion and classification, without the source passage in the student input.

One teacher call per passage writes the intermediate annotations (`query_bundle`, a generator of
ret.query_generate): the realistic queries the passage answers, each with its evidence quotes,
and for every query the same information need in other forms (a keyword query, a wordy user
message, an English query, a context-dependent follow-up with its preceding turn, an
underspecified version with the question that would clarify it, a broad exploratory version that
needs no clarification), plus one combined question
asking for all of them. The variants are written *from* the clean query, so the clean query is
the known target of the inverse operation (reverse generation):

| task | input (generated, from the bundle) | target |
|---|---|---|
| ret.query_rewrite spelling | the query with deterministic noise (diacritics, lower case, typos) | the query |
| ret.query_rewrite clarity | the wordy message | the query |
| ret.query_rewrite resolve_context | the follow-up and its context | the query |
| ret.query_rewrite to_czech | the English query | the query |
| ret.query_rewrite retrieval_keywords | the question or the wordy message | the keyword query |
| ret.query_decompose | the combined question | the queries |
| ret.query_clarify | the underspecified query | the clarification question |

No-change and control items use the clean query itself (spelling, clarity and resolve_context
return it unchanged; a simple query decomposes into itself; a specific query or its broad form
needs no clarification). A variant that fails its format check is left out of the bundle, and only
the projections that need it skip that query. These targets are projections of the bundle record (`FromRecord`, no further
teacher call); they are silver, as the bundle is a teacher's.

ret.query_expansion and ret.query_classify are teacher annotations of the queries and variants
(`expansion_teacher`, `classify_teacher`). The classification annotates every dimension in one
call; the record keeps the full annotation, and its target is the requested dimension, in the
default label set or in a user-defined taxonomy that groups the default labels (a deterministic
projection).
"""

from __future__ import annotations

import random
import re

from czech_bench import corrupt
from czech_bench.text import strip_diacritics, words
from czech_corpus.utils import guess_language

from .. import transforms
from ..answers import parse_json
from ..interfaces import Reject, TeacherGenerator
from ..sample import SpecError
from ..anchor import find
from ..teacher_tasks import JSON_FORMAT, OVERLAP_Q, STYLE_Q, SYSTEM_JSON, QueryTeacher, _fold, _names, fill
from .common import FromRecord, FromRecordSampler, generated_input, given_input, n_words, one_line, unknown_words

# ============================================================================ the query bundle

BUNDLE_PROMPT = """The Czech passage below comes from a collection of Czech documents (contemporary,
historical or OCR-scanned, so OCR errors are possible). Write {n} different realistic search queries in
Czech that a user of a search engine or digital library might type, for which this passage is a
relevant result: it contains the answer or the requested information.

Requirements for the queries:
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

Then write, for each query, the same information need in other forms. Unless said otherwise, a
form keeps exactly the information need of the query: the same persons, places, dates, numbers
and conditions, nothing added and nothing left out.
- "keywords": the query as a short keyword search (2 to 6 words, not a question).
- "verbose": the same request as a wordy, informal message a user might type into a search box or
  a chat (15 to 40 words); one request, no other questions. Only add words that carry no
  information (a greeting, politeness, a general reason such as studying local history); do not
  add any detail, example, name, place or constraint that is not in the query.
- "english": the query in English, as an English-speaking user would type it.
- "context" and "followup": one sentence a user said earlier in the conversation about their
  interest that names the main subject of the query by its name, exactly the person, place, work
  or event the query asks about (it must not ask for the information of the query and must not
  contain its answer), and a follow-up
  query that refers to that subject only by a pronoun, "tam", "tehdy" or by leaving it out, so it
  can be understood only together with the context. The follow-up together with the context
  means exactly the query; the follow-up does not repeat the subject's name.
- "underspecified": the query rewritten so that it cannot be answered or searched usefully
  without asking the user: its subject is an unresolved reference or ambiguous ("Kdy se narodil?",
  "Kdy byla postavena ta katedrála?"), or a constraint the answer depends on is missing ("Jak
  dopadly volby?" without saying which). Being short or general is not enough: it must leave
  open what exactly the user means. It differs from the follow-up (it has no preceding context).
  And "clarification": one short, grammatically correct Czech question to the user that asks for
  the missing detail.
- "broad": a broader, exploratory version of the query on the same subject (the general topic,
  an overview), which is still a clear search request that makes sense without asking the user
  anything.{combined}

The user has not seen the passage: no query or form may refer to "the text", "the article", "the
passage" or "the document" the information comes from ("v textu", "v tomto článku", "in the text").
A query that does so is rejected; a form that does so is discarded.

PASSAGE:
<<<
{text}
>>>

JSON: {"queries": [{"query": "...", "evidence": ["..."]{style_json}, "keywords": "...", "verbose": "...", "english": "...", "context": "...", "followup": "...", "underspecified": "...", "clarification": "...", "broad": "..."}]{combined_json}}"""
COMBINED = ('\n- "combined" (once, for all queries together): one natural Czech question, as a user with a '
            "complex information need would ask it, that asks for the information of all the queries at once.")
VARIANTS = ("keywords", "verbose", "english", "context", "followup", "underspecified", "clarification", "broad")
# variants that are only usable together: a follow-up needs its context, a clarification its
# underspecified query
PAIRS = (("context", "followup"), ("underspecified", "clarification"))


class QueryBundleTeacher(QueryTeacher):
    """ret.query_generate with the query variants as intermediate annotations (target
    `variants`, one dict per query, and `combined`) and the offsets of every query's evidence
    quotes in the passage (target `evidence`: per query a list of [start, end]). The queries
    themselves are checked as by query_teacher (a failure rejects the bundle); a variant that
    fails its format check is left out of the bundle (a note), and the projections that need it
    skip that query. No variant problem rejects the bundle or asks for a retry."""
    name = "query_bundle"
    version = "8"                    # 5: lexical_overlap=avoid enforced (QueryTeacher.selected, #136); 6: its gate by stem
    #                                  8: #142 pilot: a query pointing at the passage rejected; such forms, a follow-up
    #                                  naming the subject again, a context without the query's names and an
    #                                  underspecified form equal to the follow-up left out
    prompt_version = "bundle-7"     # 6: #66 (exact evidence example, facts and relations kept, standalone) + #136 (bundle-5)
    #                                 7: context names the subject, follow-up does not; grammatical clarification
    max_output_tokens = 2600
    checks = QueryTeacher.checks + (
        "no query points at the passage ('v textu', 'tento článek', 'in the text'; PASSAGE_REF_STRICT)",
        "a variant is kept only if it is a non-empty single line and does not point at the passage; "
        "context/followup and underspecified/clarification only as pairs",
        "context/followup: the context names a name of the query (when the query has one) and the follow-up "
        "does not repeat all the names of the context; underspecified differs from the follow-up",
        "keywords: at most 8 words, not a question; followup, underspecified, broad and combined differ "
        "from the query",
        "clarification is a question (ends with '?')")
    diagnostics = QueryTeacher.diagnostics + (
        "english not identified as English; verbose not longer than the query; underspecified not shorter than "
        "the query or equal to the follow-up",
        "a query or variant that starts with \"Text\" / \"Článek\" ... (a cue, which can be a meaningful standalone "
        "request: \"Text státní hymny\")",
        "a variant left out of the bundle, with the reason")
    limitations = QueryTeacher.limitations + (
        "the variants keep the information need of the query by instruction only (no judge); the reverse "
        "route is silver, not a proof of semantic equivalence",
        "only English as the foreign query language",
        "every bundle starts from a narrowly answerable passage: document-free topic/discovery, known-document "
        "and mixed-intent needs are topic_bundle's (rag/topics.py, route document_free)")

    def prompt_template(self):
        return BUNDLE_PROMPT + COMBINED + repr(STYLE_Q) + repr(OVERLAP_Q)

    def request(self, inst):
        p = inst["parameters"]
        n = int(p.get("n_queries", 3))
        mixed = p.get("style", "mixed") == "mixed"
        prompt = fill(BUNDLE_PROMPT, n=self.n_asked(p), style=STYLE_Q[p.get("style", "mixed")],
                      overlap=OVERLAP_Q[p.get("lexical_overlap", "allowed")], text=inst["input"]["text"],
                      style_field='\n- For each query say whether it is a keyword query ("keywords") or a question '
                                  '("question").' if mixed else "",
                      style_json=', "style": "keywords|question"' if mixed else "",
                      combined=COMBINED if n > 1 else "",
                      combined_json=', "combined": "..."' if n > 1 else "")
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        target = super().parse(inst, output)
        d, _ = parse_json(output)
        items = target["items"]
        pointing = [q for q in items if points_at_passage(q)] if self.name in STRICT_FORMS else []
        if pointing:
            raise Reject(f"queries refer to the text the user has not seen: {pointing[:2]!r}; name what they ask about")
        qs = self.selected(inst, [q for q in d["queries"] if isinstance(q.get("query"), str) and q["query"].strip()])
        variants = [self.query_variants(query, q) for query, q in zip(items, qs)]
        combined = None
        if len(items) > 1 and inst["parameters"].get("lexical_overlap", "allowed") == "avoid":
            self.note("diagnostic: combined left out: lexical_overlap=avoid asks more queries than it keeps")
        elif len(items) > 1:
            try:
                combined = one_line(d.get("combined"), "combined")
                if combined.casefold() in {q.casefold() for q in items}:
                    raise Reject("combined does not differ from a query")
            except Reject as e:
                self.note(f"diagnostic: combined left out: {e}")
                combined = None
            if combined and refers_to_passage(combined):
                self.note("diagnostic: combined may refer to the passage")
        text = inst["input"]["text"]
        evidence = []
        for q in qs:
            ev = q.get("evidence", q.get("answer_sentence"))
            ev = [ev] if isinstance(ev, str) else ev
            evidence.append([list(find(text, e.strip().strip('„“"'))[0]) for e in ev])
        return {**target, "variants": variants, "combined": combined, "evidence": evidence}

    def query_variants(self, query: str, q: dict) -> dict:
        """The usable variants of one query: each that passes its format check (others are left
        out, with a note); a pair only when both parts pass."""
        v = {}
        for name in VARIANTS:
            try:
                v[name] = one_line(q.get(name), name)
            except Reject as e:
                self.note(f"diagnostic: variant left out: {e}")
        drop = set()
        kw = v.get("keywords")
        if kw is not None and (n_words(kw) > 8 or kw.rstrip().endswith("?")):
            drop.add(("keywords", "more than 8 words or a question"))
        for name in ("followup", "underspecified", "broad"):
            if name in v and v[name].casefold() == query.casefold():
                drop.add((name, "equal to the query"))
        for name in VARIANTS if self.name in STRICT_FORMS else ():
            if name in v and name != "clarification" and points_at_passage(v[name]):
                drop.add((name, "refers to the passage"))
        if "context" in v and "followup" in v and self.name in STRICT_FORMS:
            qn, cn, fn = _name_keys(query), _name_keys(v["context"], initial=True), _name_keys(v["followup"])
            if qn and not qn & cn:
                drop.add(("context", "names none of the query's names"))
            cn_inner = _name_keys(v["context"])
            if cn_inner and cn_inner <= fn:
                drop.add(("followup", "repeats the names of the context"))
        if "underspecified" in v and "followup" in v and self.name in STRICT_FORMS and \
                v["underspecified"].casefold() == v["followup"].casefold():
            drop.add(("underspecified", "equal to the follow-up"))
        if "clarification" in v and not v["clarification"].rstrip().endswith("?"):
            drop.add(("clarification", "not a question"))
        for name, why in sorted(drop):
            self.note(f"diagnostic: variant {name} left out: {why}")
            v.pop(name, None)
        for a, b in PAIRS:
            if (a in v) != (b in v):
                self.note(f"diagnostic: variant {a if a in v else b} left out: its pair is missing")
                v.pop(a, None)
                v.pop(b, None)
        if "underspecified" in v:
            if n_words(v["underspecified"]) >= n_words(query):
                self.note("diagnostic: underspecified not shorter than the query")
            if "followup" in v and v["underspecified"].casefold() == v["followup"].casefold():
                self.note("diagnostic: underspecified equal to the follow-up")
        leaks = [name for name in ("query",) + VARIANTS
                 if name != "clarification" and refers_to_passage(query if name == "query" else v.get(name, ""))]
        if leaks:
            self.note(f"diagnostic: {', '.join(leaks)} may refer to the passage")
        if "english" in v and guess_language(v["english"]) not in ("en", "und"):
            self.note(f"diagnostic: english variant identified as {guess_language(v['english'])}")
        if "verbose" in v and n_words(v["verbose"]) <= n_words(query):
            self.note("diagnostic: verbose variant not longer than the query")
        return v


PASSAGE_REF = re.compile(
    r"\b(?:tomto|tom|daném|uvedeném|tohoto|toho|této|tento|tato|tuto)\s+(?:textu?|úryvku?|článku|článek|"
    r"dokumentu|pasáži|pasáže|pasáž)\b|\b(?:v|ve|z|ze|podle)\s+(?:textu|úryvku|pasáži|pasáže)\b|"
    r"^(?:text|úryvek|pasáž|článek)\s", re.I)


# generators with the bundle-8 form gates (#66 wave 2); topic_bundle and search_bundle inherit
# query_variants and keep their earlier behaviour until their own version bump
STRICT_FORMS = ("query_bundle",)

# the unambiguous part of PASSAGE_REF (#142 pilot: "Kdo je v textu novinářem?"): a gate for the
# queries and variants of query_bundle; a text starting with "Text" stays a diagnostic
PASSAGE_REF_STRICT = re.compile(
    r"\b(?:tomto|tom|daném|uvedeném|tohoto|této|tento|tato|tuto)\s+(?:textu?|úryvku?|článku|článek|"
    r"dokumentu|pasáži|pasáže|pasáž|popisu|příběhu)\b|\b(?:v|ve|z|ze|podle)\s+(?:textu|úryvku|pasáži|pasáže)\b|"
    r"\b(?:in|from)\s+the\s+(?:text|passage|article|document)\b", re.I)


def points_at_passage(s: str) -> bool:
    return bool(PASSAGE_REF_STRICT.search(s or ""))


def _name_keys(s: str, initial: bool = False) -> set[str]:
    """Names (capitalized inside a sentence; with `initial` every capitalized word, as a context
    sentence may start with its subject) of s by their first four folded letters."""
    ws = {w.casefold() for w in re.findall(r"[^\W\d_]+", s) if w[:1].isupper()} if initial else _names(s)
    return {_fold(w)[:4] for w in ws if len(w) >= 3}


def refers_to_passage(s: str) -> bool:
    """A lexical cue that a query or variant points at the passage it was written from ("v
    textu", "tento článek"). A diagnostic only: such a text can be a meaningful standalone
    request ("Text státní hymny")."""
    return bool(PASSAGE_REF.search(s))


def bundle_ok(rec: dict) -> bool:
    t = rec.get("target") or {}
    return bool(t.get("variants")) and len(t["variants"]) == len(t.get("items") or [])


def pick(ctx, tid: str, rec: dict, what: str, n: int) -> int:
    return int(ctx.u(tid, what, rec["record_id"]) * n)


def pick_with(ctx, tid: str, rec: dict, what: str, need: tuple[str, ...] = ()) -> int | None:
    """A query of the bundle (seeded) among those whose variants include all of `need`; None if
    no query has them (a variant can be left out of a bundle)."""
    t = rec["target"]
    ks = [k for k in range(len(t["items"])) if all(n in t["variants"][k] for n in need)]
    return ks[pick(ctx, tid, rec, what, len(ks))] if ks else None


# ============================================================================ deterministic noise

def query_noise(text: str, ops: list[str], seed: int) -> str:
    """Typing noise of a query, in the order given: `lower` (lower case), `diacritics` (all
    removed), `diacritics_partial` (a seeded half of the words), `typo` (one keyboard typo: a
    swapped, dropped, doubled or neighbouring letter in a word of 4+ letters)."""
    rng = random.Random(seed)
    for op in ops:
        if op == "lower":
            text = text.lower()
        elif op == "diacritics":
            text = strip_diacritics(text)
        elif op == "diacritics_partial":
            text = transforms.strip_diacritics_t(text, 0.5, seed)
        elif op == "typo":
            ws = [w for w in words(text) if len(w) >= 4 and w.isalpha()]
            if ws:
                w = ws[rng.randrange(len(ws))]
                t = corrupt._typo(w, rng)
                if t:
                    i = text.find(w)
                    text = text[:i] + t + text[i + len(w):]
        else:
            raise ValueError(f"unknown query noise {op!r}")
    return text


NOISE_RECIPES = (["diacritics"], ["lower", "diacritics"], ["diacritics_partial"], ["typo"],
                 ["lower", "typo"], ["diacritics", "typo"], ["lower"])


# ============================================================================ ret.query_rewrite

REWRITE_GOALS = ("spelling", "retrieval_keywords", "clarity", "resolve_context", "to_czech")


class RewriteFromBundle(FromRecordSampler):
    """ret.query_rewrite from a query bundle: the goal's input variant (see the module table);
    with `unchanged_share` (default 0.12) of spelling, clarity and resolve_context items the
    clean query itself (no change). The query language follows the goal (en for to_czech)."""
    name = "rewrite_from_bundle"
    version = "1"

    def check_spec(self, task, spec):
        vals = (spec.get("parameters") or {}).get("query_language")
        if vals is not None:
            raise SpecError(f"{task['id']}: query_language follows the goal (en for to_czech); do not configure it")

    def build(self, ctx, task, spec, rec, doc):
        if not bundle_ok(rec):
            return None
        tid = task["id"]
        goal = ctx.parameters(task, spec, doc)["goal"]
        t = rec["target"]
        unchanged = goal in ("spelling", "clarity", "resolve_context") and \
            ctx.u(tid, "unchanged", rec["record_id"]) < spec.get("unchanged_share", 0.12)
        need = {"spelling": (), "retrieval_keywords": ("keywords", "verbose"), "clarity": ("verbose",),
                "resolve_context": ("context", "followup"), "to_czech": ("english",)}.get(goal, ())
        if unchanged and goal == "clarity":
            need = ()
        if unchanged and goal == "resolve_context":
            need = ("context",)
        k = pick_with(ctx, tid, rec, "query", need)
        if k is None:
            return None
        q, v = t["items"][k], t["variants"][k]
        extra = {"query": k, "goal": goal, "unchanged": unchanged}
        inp, derived = {}, []
        if goal == "spelling":
            if unchanged:
                inp["query"], derived = q, [generated_input(rec, "query", query=k, variant="query")]
            else:
                ops = NOISE_RECIPES[pick(ctx, tid, rec, "noise", len(NOISE_RECIPES))]
                seed = int(ctx.u(tid, "seed", rec["record_id"]) * 2**31)
                noisy = query_noise(q, ops, seed)
                if noisy == q:
                    return None
                inp["query"] = noisy
                derived = [generated_input(rec, "query", query=k, variant="query",
                                           transform={"name": "query_noise", "ops": ops, "seed": seed})]
                extra["noise"] = {"ops": ops, "seed": seed}
        elif goal == "retrieval_keywords":
            src = "verbose" if ctx.u(tid, "kwsrc", rec["record_id"]) < 0.5 else "query"
            if src == "query" and (t.get("styles") or [None] * len(t["items"]))[k] == "keywords":
                src = "verbose"
            if src == "query" and rec["parameters"].get("style") == "keywords":
                src = "verbose"
            inp["query"] = q if src == "query" else v["verbose"]
            derived = [generated_input(rec, "query", query=k, variant=src)]
            extra["input_variant"] = src
        elif goal == "clarity":
            inp["query"] = q if unchanged else v["verbose"]
            derived = [generated_input(rec, "query", query=k, variant="query" if unchanged else "verbose")]
        elif goal == "resolve_context":
            inp["query"] = q if unchanged else v["followup"]
            inp["context"] = v["context"]
            derived = [generated_input(rec, "query", query=k, variant="query" if unchanged else "followup"),
                       generated_input(rec, "context", query=k, variant="context")]
        elif goal == "to_czech":
            inp["query"] = v["english"]
            derived = [generated_input(rec, "query", query=k, variant="english")]
        else:
            return None
        return {"goal": goal, "query_language": "en" if goal == "to_czech" else "cs"}, inp, derived, extra


class RewriteFromBundleGen(FromRecord):
    """The known target of a rewrite item: the clean query, or for retrieval_keywords its
    keyword variant (both from the bundle record)."""
    name = "rewrite_from_bundle"
    version = "1"
    tools = {"noise": "czech_gen.rag.queries.query_noise"}
    SUPPORTED = {"goal": REWRITE_GOALS, "query_language": ("cs", "en")}

    def expected_input(self, inst, up):
        s = inst["strata"]
        k = s["query"]
        q, v = up["target"]["items"][k], up["target"]["variants"][k]
        goal = s["goal"]
        if goal == "spelling":
            return {"query": q if s["unchanged"] else query_noise(q, s["noise"]["ops"], s["noise"]["seed"])}
        if goal == "retrieval_keywords":
            return {"query": q if s["input_variant"] == "query" else v["verbose"]}
        if goal == "clarity":
            return {"query": q if s["unchanged"] else v["verbose"]}
        if goal == "resolve_context":
            return {"query": q if s["unchanged"] else v["followup"], "context": v["context"]}
        return {"query": v["english"]}

    def target(self, inst):
        up = self.upstream(inst)
        s = inst["strata"]
        k = s["query"]
        if s["goal"] == "retrieval_keywords":
            return {"text": up["target"]["variants"][k]["keywords"]}
        return {"text": up["target"]["items"][k]}


# ============================================================================ ret.query_decompose

class DecomposeFromBundle(FromRecordSampler):
    """ret.query_decompose: the combined question of a bundle with two or more queries (target:
    the queries), or with `simple_share` (default 0.25) one of the queries as a simple control
    (target: the query alone). Only bundles whose queries are all questions (a keyword query is
    not a subquery of a question)."""
    name = "decompose_from_bundle"
    version = "2"

    def build(self, ctx, task, spec, rec, doc):
        if not bundle_ok(rec):
            return None
        styles = rec["target"].get("styles") or []
        if rec["parameters"].get("style") == "keywords" or "keywords" in styles:
            return None
        t, tid = rec["target"], task["id"]
        simple = ctx.u(tid, "simple", rec["record_id"]) < spec.get("simple_share", 0.25) or not t.get("combined")
        if simple:
            k = pick(ctx, tid, rec, "query", len(t["items"]))
            return ({"mode": "subqueries"}, {"query": t["items"][k]},
                    [generated_input(rec, "query", query=k, variant="query")], {"query": k, "simple": True})
        return ({"mode": "subqueries"}, {"query": t["combined"]},
                [generated_input(rec, "query", variant="combined")], {"simple": False})


class DecomposeFromBundleGen(FromRecord):
    name = "decompose_from_bundle"
    version = "1"
    SUPPORTED = {"mode": ("subqueries",)}

    def expected_input(self, inst, up):
        s = inst["strata"]
        return {"query": up["target"]["items"][s["query"]] if s["simple"] else up["target"]["combined"]}

    def target(self, inst):
        up, s = self.upstream(inst), inst["strata"]
        items = [up["target"]["items"][s["query"]]] if s["simple"] else list(up["target"]["items"])
        return {"items": items, "ordered": False}


# ============================================================================ ret.query_clarify

CLEAR = "Dotaz je dostatečně jasný."


class ClarifyFromBundle(FromRecordSampler):
    """ret.query_clarify: an underspecified query of a bundle (an unresolved reference or a
    missing constraint; target: its clarification question) or, with `clear_share` (default
    0.4), a control that needs no clarification (target: CLEAR): the specific query or, with
    `broad_share` of the controls (default 0.5), its broad exploratory form, so that being
    general is not taught as being unclear."""
    name = "clarify_from_bundle"
    version = "2"

    def build(self, ctx, task, spec, rec, doc):
        if not bundle_ok(rec):
            return None
        t, tid = rec["target"], task["id"]
        clear = ctx.u(tid, "clear", rec["record_id"]) < spec.get("clear_share", 0.4)
        if clear:
            k = pick_with(ctx, tid, rec, "query")
            broad = "broad" in t["variants"][k] and ctx.u(tid, "broad", rec["record_id"]) < spec.get("broad_share", 0.5)
            variant = "broad" if broad else "query"
        else:
            k = pick_with(ctx, tid, rec, "query", ("underspecified", "clarification"))
            if k is None:
                return None
            variant = "underspecified"
        q = t["items"][k] if variant == "query" else t["variants"][k][variant]
        return ({"ambiguous": not clear}, {"query": q},
                [generated_input(rec, "query", query=k, variant=variant)],
                {"query": k, "clear": clear, "input_variant": variant})


class ClarifyFromBundleGen(FromRecord):
    name = "clarify_from_bundle"
    version = "2"

    def expected_input(self, inst, up):
        s = inst["strata"]
        v = up["target"]["variants"][s["query"]]
        var = s.get("input_variant") or ("query" if s["clear"] else "underspecified")
        return {"query": up["target"]["items"][s["query"]] if var == "query" else v[var]}

    def target(self, inst):
        up, s = self.upstream(inst), inst["strata"]
        return {"text": CLEAR if s["clear"] else up["target"]["variants"][s["query"]]["clarification"]}

    def validate(self, rec, target):
        p = super().validate(rec, target)
        if rec["parameters"].get("ambiguous") == (target["text"] == CLEAR):
            p.append("the target does not match the ambiguous parameter")
        return p


# ============================================================================ query inputs of the annotation tasks

INPUT_VARIANTS = {"query": 4, "keywords": 2, "verbose": 2, "followup": 2, "underspecified": 2, "broad": 1,
                  "combined": 1}


class QueryFromBundle(FromRecordSampler):
    """One query or query variant of a bundle (drawn with weights `variants`, default
    INPUT_VARIANTS; a follow-up comes with its context) for a teacher annotation."""
    name = "query_from_bundle"
    version = "1"
    with_context = True

    def variants(self, spec):
        return spec.get("variants") or INPUT_VARIANTS

    def build(self, ctx, task, spec, rec, doc):
        if not bundle_ok(rec):
            return None
        t, tid = rec["target"], task["id"]
        k = pick(ctx, tid, rec, "query", len(t["items"]))
        w = {n: x for n, x in self.variants(spec).items()
             if (t.get("combined") if n == "combined" else n == "query" or n in t["variants"][k])}
        if not self.with_context:
            w.pop("followup", None)
        if not w:
            return None
        name = ctx.rng(tid, "variant", rec["record_id"]).choices(list(w), list(w.values()))[0]
        if name == "query":
            inp = {"query": t["items"][k]}
        elif name == "combined":
            inp = {"query": t["combined"]}
        else:
            inp = {"query": t["variants"][k][name]}
        derived = [generated_input(rec, "query", **({} if name == "combined" else {"query": k}), variant=name)]
        if name == "followup":
            inp["context"] = t["variants"][k]["context"]
            derived.append(generated_input(rec, "context", query=k, variant="context"))
        return self.fixed(ctx, task, spec, rec, doc, name), inp, derived, {"query": k, "input_variant": name}

    def fixed(self, ctx, task, spec, rec, doc, variant) -> dict:
        return {}


# ============================================================================ ret.query_expansion

EXPANSION_EN = {
    "synonyms": "synonyms and near-synonymous expressions of the query's key terms (other words for the same "
                "thing, including colloquial or official names)",
    "related_entities": "closely related entities and terms a relevant document would likely mention (the "
                        "institution behind a person, the place of an event, its official name, key participants)",
    "historical_vocabulary": "older Czech words, spellings and names used for the same things in texts from the "
                             "19th and early 20th century (e.g. biograf for kino, Brno as Brünn in German-era "
                             "documents); only expressions that were really used",
    "mixed": "a mix of synonyms, related terms and older or historical expressions",
}
EXPANSION_PROMPT = """A user searches a collection of Czech documents (contemporary and historical,
partly OCR-scanned) with the query below. Suggest at most {max_items} additional search expressions
in Czech that would help find relevant documents: {kind}.

Rules:
- Expand the key terms of the query: each expression stands for one term or name of the query
  (a word or a phrase of at most 4 words), not a rewording of the whole query.
- Each expression differs from the others and is not already in the query (repeating a term of
  the query is not an expansion); correct Czech spelling.
- Keep the meaning: no broader or narrower topics, no expressions that would find unrelated
  documents.
- If there is no suitable expression (for example a proper name has no synonym), return an empty
  list rather than inventing one.

QUERY: {query}

JSON: {"expressions": ["..."]}"""


class ExpansionFromBundle(QueryFromBundle):
    """ret.query_expansion: the keyword form of a bundle query (or the query itself)."""
    name = "expansion_from_bundle"
    version = "1"
    with_context = False

    def variants(self, spec):
        return spec.get("variants") or {"keywords": 3, "query": 1}


NON_LATIN = re.compile(r"[\u0370-\u03ff\u0400-\u04ff\u0590-\u06ff\u3040-\u9fff]")


def in_query(x: str, query: str) -> bool:
    """The expression occurs in the query as whole words (case ignored): "rada" is in "obecní
    rada", not in "radnice"."""
    xs, qs = [w.casefold() for w in words(x)], [w.casefold() for w in words(query)]
    return bool(xs) and any(qs[i:i + len(xs)] == xs for i in range(len(qs) - len(xs) + 1))


class ExpansionTeacher(TeacherGenerator):
    name = "expansion_teacher"
    version = "6"
    prompt_version = "expansion-3"
    max_output_tokens = 400
    SUPPORTED = {"expansion_type": ("synonyms", "related_entities", "historical_vocabulary", "mixed")}
    checks = ("a list of at most max_items expressions",
              "an expression of more than 4 words, not in Latin script, already in the query (whole words) or "
              "repeated is left out with a note; the rest is kept (no retry)",
              "an empty list is a valid answer; no fixed number")
    diagnostics = ("lower-case words not in the pool lexicon (seen 3+ times in non-OCR text): rare inflections, "
                   "historical spellings and technical terms are valid, so this is a note for inspection only",)
    limitations = ("inflected_forms not generated (needs MorfFlex)",
                   "the relation of each expression is the teacher's; historical terms are not checked against "
                   "the historical part of the dataset; no judge")

    def prompt_template(self):
        return EXPANSION_PROMPT + repr(EXPANSION_EN)

    def request(self, inst):
        p = inst["parameters"]
        prompt = fill(EXPANSION_PROMPT, max_items=p.get("max_items", 8), kind=EXPANSION_EN[p["expansion_type"]],
                      query=inst["input"]["query"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        xs = d.get("expressions")
        if not isinstance(xs, list):
            raise Reject('"expressions" must be a list')
        mx = int(inst["parameters"].get("max_items", 8))
        if len(xs) > mx:
            raise Reject(f"{len(xs)} expressions, at most {mx} allowed")
        raw = []
        for x in xs:
            try:
                raw.append(one_line(x, "expression"))
            except Reject as e:
                self.note(f"diagnostic: left out: {e}")
        return {"items": clean_expressions(raw, inst["input"]["query"], self.note, self.pool), "ordered": False}


def clean_expressions(xs: list[str], query: str, note, pool=None) -> list[str]:
    """The usable expansion expressions: an expression of more than 4 words, not in Latin script,
    already in the query (whole words) or a repeat is left out with a note (the rest of the
    answer is kept, never a retry); words not in the pool lexicon are a note only."""
    out, seen = [], set()
    for x in xs:
        why = ("more than 4 words" if n_words(x) > 4 else "not in Latin script" if NON_LATIN.search(x)
               else "already in the query" if in_query(x, query) else "a repeat" if x.casefold() in seen else None)
        if why:
            note(f"diagnostic: left out: {x!r} is {why}")
            continue
        seen.add(x.casefold())
        unknown = unknown_words(pool, x)
        if unknown:
            note(f"diagnostic: {x!r}: {', '.join(unknown)} not in the pool lexicon")
        out.append(x)
    return out


# ============================================================================ ret.query_classify

DIMENSIONS = {
    "intent": {
        "multi": True,
        "labels": {
            "faktografický": "asks for a particular fact (who, when, where, how much, what happened)",
            "hledání dokumentu": "looks for a particular known document, article, record or source",
            "entita nebo událost": "wants information about a particular person, place, organization or event in general",
            "tematický přehled": "wants an overview of a broad topic",
            "srovnání": "compares two or more things, periods or places",
            "citace": "looks for an exact quotation or a phrase as worded",
            "objevování": "explores what the collection contains, without a precise goal",
            "nejasné": "the intent cannot be determined",
        }},
    "answer_type": {
        "multi": True,
        "labels": {
            "osoba": "a person or group of people", "místo": "a place", "datum": "a date, year or period",
            "číslo": "a number, amount or quantity", "vysvětlení": "an explanation, cause or description of a process",
            "definice": "a definition or meaning", "výčet": "a list of several things",
            "dokument": "a document or text itself", "jiné": "another kind of answer",
            "nejasné": "the expected answer cannot be determined",
        }},
    "form": {
        "multi": False,
        "labels": {
            "klíčová slova": "keywords without sentence structure", "otázka": "a question",
            "fráze": "a phrase or title to be found as worded", "pokyn": "a request or command (Najdi..., Chci...)",
            "popis potřeby": "a declarative description of what the user wants or why",
        }},
    "specificity": {
        "multi": False,
        "labels": {
            "konkrétní": "a specific, well-defined information need",
            "obecný": "a broad need with many possible relevant documents",
            "nejednoznačný": "can mean different things; it is unclear which is meant",
        }},
    "temporal_scope": {
        "multi": False,
        "labels": {
            "bez časového určení": "no time restriction",
            "konkrétní datum nebo rozmezí": "a particular date, year or range of years",
            "historické období": "a historical period named without dates (e.g. za první republiky)",
            "současnost": "the present or recent time",
        }},
    "complexity": {
        "multi": False,
        "labels": {"jednoduchý": "one information need", "složený": "several information needs or conditions combined"}},
    "context_dependence": {
        "multi": False,
        "labels": {"samostatný": "understandable on its own",
                   "závislý na kontextu": "needs the preceding conversation to be understood"}},
    "strategy": {
        "multi": True,
        "labels": {
            "přesná fráze": "searching an exact phrase or name as worded",
            "klíčová slova": "lexical search with the important words",
            "sémantické vyhledávání": "search by meaning, the documents may use other words",
            "filtr metadat": "filtering by date, author, source or document type",
        }},
}
DIM_CZ = {"intent": "záměr", "answer_type": "typ odpovědi", "form": "forma dotazu", "specificity": "konkrétnost",
          "temporal_scope": "časové určení", "complexity": "složitost", "context_dependence": "závislost na kontextu",
          "strategy": "způsob vyhledávání"}
# user-defined taxonomies: a deterministic grouping of the default labels (projection)
TAXONOMIES = {
    "intent": [
        {"vyhledání faktu": ["faktografický", "entita nebo událost"],
         "dohledání dokumentu": ["hledání dokumentu", "citace"],
         "průzkum tématu": ["tematický přehled", "srovnání", "objevování"], "nelze určit": ["nejasné"]},
        {"konkrétní údaj": ["faktografický"], "konkrétní text": ["hledání dokumentu", "citace"],
         "širší informace": ["entita nebo událost", "tematický přehled", "srovnání", "objevování"],
         "nejasné": ["nejasné"]},
    ],
    "answer_type": [
        {"kdo": ["osoba"], "kde": ["místo"], "kdy": ["datum"], "kolik": ["číslo"],
         "proč nebo jak": ["vysvětlení", "definice"], "seznam": ["výčet"], "jiné": ["dokument", "jiné"],
         "nelze určit": ["nejasné"]},
        {"krátký údaj": ["osoba", "místo", "datum", "číslo"], "delší text": ["vysvětlení", "definice", "dokument"],
         "seznam": ["výčet"], "jiné": ["jiné", "nejasné"]},
    ],
    "temporal_scope": [
        {"bez času": ["bez časového určení"], "vymezené období": ["konkrétní datum nebo rozmezí", "historické období"],
         "dnešek": ["současnost"]},
    ],
}
TAXONOMY_NOTES = {
    "vyhledání faktu": "konkrétní údaj nebo informace o osobě, místě či události",
    "dohledání dokumentu": "konkrétní dokument nebo přesné znění",
    "průzkum tématu": "přehled, srovnání nebo procházení tématu",
    "konkrétní údaj": "jediný fakt", "konkrétní text": "dokument nebo citace",
    "širší informace": "informace o osobě, události nebo tématu obecně",
    "proč nebo jak": "vysvětlení nebo definice", "krátký údaj": "jméno, místo, datum nebo číslo",
    "delší text": "vysvětlení, definice nebo dokument",
    "vymezené období": "určité datum, rozmezí let nebo pojmenované období (minulé i budoucí)",
}

CLASSIFY_PROMPT = """Classify the search query below (written by a user of a search engine over Czech
documents, contemporary and historical) along each dimension. Use only the labels listed, in Czech
exactly as written.

{dimensions}

Rules:
- Dimensions marked (one) take exactly one label. Dimensions marked (one or more) take every label
  that clearly applies, the most important first; usually one.
- Judge the query as written{context_rule}. Do not guess a hidden intent; if it cannot be determined,
  use "nejasné" where offered.

{context}QUERY: {query}

JSON: {json}"""


def _dimension_text() -> str:
    out = []
    for d, spec in DIMENSIONS.items():
        out.append(f'"{d}" ({"one or more" if spec["multi"] else "one"}):')
        out += [f'  - "{lab}": {desc}' for lab, desc in spec["labels"].items()]
    return "\n".join(out)


def label_set_text(dimension: str, taxonomy: int | None, definitions: bool) -> tuple[list[str], str]:
    """The student's label set (labels, displayed text) of a dimension: the default labels or a
    user-defined taxonomy (with Czech notes for definitions=true where available)."""
    if taxonomy is None:
        labels = list(DIMENSIONS[dimension]["labels"])
        return labels, ", ".join(labels)
    tax = TAXONOMIES[dimension][taxonomy]
    labels = list(tax)
    if definitions:
        return labels, "; ".join(f"{lab} ({TAXONOMY_NOTES[lab]})" if lab in TAXONOMY_NOTES else lab for lab in labels)
    return labels, ", ".join(labels)


def project_annotation(annotation: dict, dimension: str, taxonomy: int | None, multi_label: bool) -> list[str]:
    """The target labels of any dimension and label set from one stored annotation (every
    dimension is annotated in one call, independent of the record's dimension): the same
    annotation serves every dimension/taxonomy example without another inference request."""
    labels = project_labels(dimension, taxonomy, annotation[dimension])
    return labels if multi_label else labels[:1]


def project_labels(dimension: str, taxonomy: int | None, labels: list[str]) -> list[str]:
    if taxonomy is None:
        return list(labels)
    tax = TAXONOMIES[dimension][taxonomy]
    out = []
    for lab in labels:
        group = next(g for g, members in tax.items() if lab in members)
        if group not in out:
            out.append(group)
    return out


class ClassifyFromBundle(QueryFromBundle):
    """ret.query_classify: a query or variant of a bundle, the dimension (spec choice) and the
    label set: the default labels or, for taxonomy=user_defined, a taxonomy that groups them
    (a `given` input field)."""
    name = "classify_from_bundle"
    version = "1"

    def build(self, ctx, task, spec, rec, doc):
        built = super().build(ctx, task, spec, rec, doc)
        if built is None:
            return None
        fixed, inp, derived, extra = built
        p = ctx.parameters(task, spec, doc)
        dim, kind = p["dimension"], p["taxonomy"]
        tax = None
        if kind == "user_defined":
            if dim not in TAXONOMIES:
                return None
            tax = pick(ctx, task["id"], rec, "taxonomy", len(TAXONOMIES[dim]))
        multi = bool(DIMENSIONS[dim]["multi"]) and str(p.get("multi_label")).lower() == "true"
        defs = tax is not None and ctx.u(task["id"], "defs", rec["record_id"]) < 0.5
        labels, shown = label_set_text(dim, tax, defs)
        inp["label_set"] = shown
        derived.append(given_input("label_set", f"query_classify {dim} "
                                                f"{'default' if tax is None else f'taxonomy {tax}'}"
                                                f"{' with definitions' if defs else ''}"))
        extra.update(taxonomy=tax, labels=labels)
        return {"dimension": dim, "taxonomy": kind, "multi_label": multi}, inp, derived, extra


class ClassifyTeacher(TeacherGenerator):
    """Every dimension annotated in one call (target `annotation`); the target labels are the
    record's dimension, projected to its taxonomy. Single-label targets of a multi-label
    dimension take the teacher's first (most important) label."""
    name = "classify_teacher"
    version = "1"
    prompt_version = "classify-1"
    max_output_tokens = 400
    checks = ("every dimension annotated with labels of its set; one label for single-label dimensions",
              "the target is the record's dimension, projected to the user-defined taxonomy by a fixed mapping")
    diagnostics = ("a label that contradicts how the input was made (a follow-up not context-dependent, a "
                   "combined question not complex, a keyword variant not keywords, an underspecified variant "
                   "specific)",)
    limitations = ("labels are the teacher's (silver); no judge",
                   "single-label targets of multi-label dimensions take the teacher's first label",
                   "user-defined taxonomies are groupings of the default labels, not free categories")

    def prompt_template(self):
        return CLASSIFY_PROMPT + _dimension_text()

    def request(self, inst):
        ctxt = inst["input"].get("context")
        js = "{" + ", ".join(f'"{d}": [...]' for d in DIMENSIONS) + "}"
        prompt = fill(CLASSIFY_PROMPT, dimensions=_dimension_text(), query=inst["input"]["query"], json=js,
                      context=f"PRECEDING CONVERSATION: {ctxt}\n" if ctxt else "",
                      context_rule=" (together with the preceding conversation, which is given)" if ctxt else "")
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        ann, problems = {}, []
        for dim, spec in DIMENSIONS.items():
            v = d.get(dim)
            v = [v] if isinstance(v, str) else v
            if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
                problems.append(f'"{dim}" must be a list of labels')
                continue
            v = list(dict.fromkeys(x.strip() for x in v))
            bad = [x for x in v if x not in spec["labels"]]
            if bad:
                problems.append(f'"{dim}": unknown labels {bad}; use {list(spec["labels"])}')
            elif not spec["multi"] and len(v) != 1:
                problems.append(f'"{dim}" takes exactly one label')
            ann[dim] = v
        if problems:
            raise Reject("; ".join(problems))
        self._diagnose(inst, ann)
        p, s = inst["parameters"], inst["strata"]
        labels = project_annotation(ann, p["dimension"], s.get("taxonomy"), bool(p.get("multi_label")))
        return {"labels": labels, "label_set": list(s["labels"]), "multi_label": bool(p.get("multi_label")),
                "per_item": None, "annotation": ann}

    def _diagnose(self, inst, ann):
        var = inst["strata"].get("input_variant")
        expect = {"followup": ("context_dependence", "závislý na kontextu"), "combined": ("complexity", "složený"),
                  "keywords": ("form", "klíčová slova")}
        if var in expect and expect[var][1] not in ann[expect[var][0]]:
            self.note(f"diagnostic: {var} input labelled {expect[var][0]}={ann[expect[var][0]]}")
        if var == "underspecified" and ann["specificity"] == ["konkrétní"]:
            self.note("diagnostic: underspecified input labelled specific")

    def validate(self, rec, target):
        p = []
        ls = rec["strata"].get("labels") or []
        if not target["labels"] or any(x not in ls for x in target["labels"]):
            p.append("labels outside the label set")
        if not rec["parameters"].get("multi_label") and len(target["labels"]) != 1:
            p.append("a single-label record needs exactly one label")
        if target.get("annotation") and project_labels(
                rec["parameters"]["dimension"], rec["strata"].get("taxonomy"),
                target["annotation"][rec["parameters"]["dimension"]])[:len(target["labels"])] != target["labels"]:
            p.append("the labels are not the projection of the annotation")
        return p


SAMPLERS = {s.name: s for s in (RewriteFromBundle(), DecomposeFromBundle(), ClarifyFromBundle(),
                                ExpansionFromBundle(), ClassifyFromBundle())}
GENERATORS = {g.name: g for g in (QueryBundleTeacher, RewriteFromBundleGen, DecomposeFromBundleGen,
                                  ClarifyFromBundleGen, ExpansionTeacher, ClassifyTeacher)}
