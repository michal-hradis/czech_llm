"""Discourse, temporal and causal relations from explicit connectives in PDT-C (#28):
seg.discourse_relation (route explicit_connective) and sem.temporal_causal (route
explicit_connective).

PDT-C's discourse annotation (PDiT) is not in the UD release, but UD Czech-PDT keeps the
tectogrammatical functor of every t-annotated node in MISC (`Functor=...`, ud._functor): the
relation of a dependent clause to its governing clause (CAUS cause, COND condition, TWHEN time,
CNCS concession, CONTRD confrontation) and the type of a clause coordination (CSQ consequence,
REAS reason, ADVS adversative). A relation is used only when an explicit connective from a fixed
table and the manual functor agree, e.g. "protože" + CAUS, "poté, co" + TWHEN, "takže" + CSQ:
the connective fixes the relation and its direction, the functor confirms that the annotators
read the clause that way ("když" is temporal or conditional by its functor; "zatímco" is
simultaneity with TWHEN and contrast with CONTRD). Between two sentences PDT-C marks a connective
only as PREC (a link to the preceding context, untyped), so sentence-initial connectives come
from the table alone and only unambiguous ones are listed (Proto, Přesto, Naopak, Například,
Potom, Poté, Avšak, Jenže, Nicméně, and "totiž" in the second sentence).

The clause that the connective introduces must be a contiguous prefix or suffix of the sentence,
separated by a comma, so both segments are verbatim spans. The connective is kept in the text
(`connective: kept`): the label is the connective's, and once it is removed the relation is a
reader's inference, not the annotation (removed and implicit variants are not generated).

Labels (seg.discourse_relation, of the second segment relative to the first): příčina (it gives
the cause of the first), důsledek (it is the consequence), podmínka (one segment is the
condition of the other), časová následnost (it happens after the first; only orders where the
second segment is the later event), kontrast (contrast and concession), příklad. "bez vztahu"
pairs two sentences of different documents of the same treebank and genre (`none_share`): a
constructed negative, not an annotation, so it is filtered conservatively (negative_problems: no
opening connective, conjunction or anaphor in the second sentence, no shared content lemma, both
finite non-question sentences) and
labelled (strata construction constructed_negative and segment_b's source role context; the
positives have construction explicit_connective). rozvedení and shrnutí are never produced: no
connective marks them reliably.

sem.temporal_causal: event A and event B are the two clauses as verbatim phrases (without the
connective), assigned to A and B in a seeded order. temporal: A před B / A po B / současně;
causal_conditional: A/B je příčinou / podmínkou B/A. "nelze určit" and "bez příčinné
souvislosti" are not generated: an explicit connective always determines the relation.

PDT-C is CC BY-NC-SA: the records are noncommercial and must not be sent to hosted models.
"""

from __future__ import annotations

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from . import ud
from .agreement import passage_tokens
from .common import DetSampler

DISCOURSE_LABELS = ["kontrast", "příčina", "důsledek", "rozvedení", "příklad", "časová následnost", "podmínka",
                    "shrnutí", "bez vztahu"]
TEMPORAL_LABELS = ["A před B", "A po B", "současně", "nelze určit"]
CAUSAL_LABELS = ["A je příčinou B", "B je příčinou A", "A je podmínkou B", "B je podmínkou A",
                 "bez příčinné souvislosti"]

# subordinate clauses: (connective, functor of the clause head) -> (relation, role of the clause)
#   cause: the clause is the cause; condition: the clause is the condition; before / after: the
#   clause's event is before / after the main clause's; simultaneous; concession; contrast
SUB = {}
for c in ("protože", "jelikož", "poněvadž"):
    SUB[(c, "CAUS")] = "cause"
for c in ("pokud", "jestliže", "jestli", "když", "kdyby"):
    SUB[(c, "COND")] = "condition"
for c in ("poté co", "potom co", "jakmile"):
    SUB[(c, "TWHEN")] = "before"
for c in ("než", "předtím než", "dříve než", "ještě než"):
    SUB[(c, "TWHEN")] = "after"
SUB[("zatímco", "TWHEN")] = "simultaneous"
SUB[("zatímco", "CONTRD")] = "contrast"
for c in ("ačkoli", "ačkoliv", "přestože", "třebaže", "i když"):
    SUB[(c, "CNCS")] = "concession"
# clause coordination: (conjunction, its functor) -> relation of the second conjunct to the first
COORD = {("takže", "CSQ"): "consequence", ("a", "CSQ"): "consequence", ("neboť", "REAS"): "cause",
         **{(c, "ADVS"): "contrast" for c in ("ale", "avšak", "však", "jenže", "nicméně")}}
# a connective of the second sentence: lemma -> (relation of the second sentence, must be first)
INTER = {"proto": ("consequence", True), "přesto": ("contrast", True), "naopak": ("contrast", True),
         "například": ("example", True), "potom": ("later", True), "poté": ("later", True),
         "avšak": ("contrast", True), "jenže": ("contrast", True), "nicméně": ("contrast", True),
         "totiž": ("cause", False)}
LEAD_ADVERBS = {"poté", "potom", "předtím", "dříve", "ještě"}


def _subtree(toks: list[dict], root: int) -> tuple[int, int]:
    """(first, last) token index of a token's subtree; ValueError if it is not contiguous."""
    kids: dict[int, list[int]] = {}
    for t in toks:
        if t["h"] is not None:
            kids.setdefault(t["h"], []).append(t["i"])
    seen, stack = set(), [root]
    while stack:
        k = stack.pop()
        seen.add(k)
        stack += kids.get(k, [])
    lo, hi = min(seen), max(seen)
    if len(seen) != hi - lo + 1:
        raise ValueError("discontinuous subtree")
    return lo, hi


def _key(toks: list[dict], c: dict) -> str:
    """The connective as written in the table: "poté co", "předtím než", "i když", ..."""
    lem = c["lemma"].lower()
    prev = [t for t in toks if t["i"] < c["i"]]
    if lem in ("co", "než") and prev:
        p = prev[-1] if prev[-1]["form"] != "," else (prev[-2] if len(prev) > 1 else None)
        if p is not None and p["form"].lower() in LEAD_ADVERBS:
            return f"{p['form'].lower()} {lem}"
    if lem == "když" and prev and prev[-1]["form"].lower() == "i":
        return "i když"
    return lem


def sentence_relations(toks: list[dict]) -> list[dict]:
    """Explicit relations inside one sentence (tokens with i, h, offsets; one sentence):
    {kind, relation, unit: (first, last) token indices of the connective's clause, connective
    token indices, position: prefix | suffix}."""
    out = []
    body = [t for t in toks if t["upos"] != "PUNCT"]
    if not body:
        return out
    first, last = body[0]["i"], body[-1]["i"]
    by_i = {t["i"]: t for t in toks}
    for c in toks:
        rel = head = None
        conn = [c["i"]]
        if c["udeprel"] == "mark" and c["h"] is not None:
            v = by_i[c["h"]]
            key = _key(toks, c)
            rel = SUB.get((key, v.get("functor")))
            head = v["i"]
            if rel and " " in key:              # "poté, co": the clause hangs on the adverb
                lead = next(t for t in reversed(toks) if t["i"] < c["i"] and t["form"].lower() == key.split()[0])
                conn = [lead["i"], c["i"]]
                head = lead["i"] if v["h"] == lead["i"] else v["i"]
            kind = "sub"
        elif c["udeprel"] == "cc" and c["h"] is not None:
            v = by_i[c["h"]]
            rel = COORD.get((c["lemma"].lower(), c.get("functor")))
            if rel and (v["udeprel"] != "conj" or v["upos"] not in ("VERB", "AUX")):
                rel = None
            head = v["i"]
            kind = "coord"
        if not rel:
            continue
        try:
            lo, hi = _subtree(toks, head)
        except ValueError:
            continue
        while hi > lo and by_i[hi]["upos"] == "PUNCT":
            hi -= 1
        while lo < hi and by_i[lo]["upos"] == "PUNCT":
            lo += 1
        if lo == first and hi < last and by_i.get(hi + 1, {}).get("form") == ",":
            pos = "prefix"
        elif hi == last and lo > first and by_i.get(lo - 1, {}).get("form") == ",":
            pos = "suffix"
        else:
            continue
        if kind == "coord" and pos != "suffix":
            continue
        # the connective opens its clause ("poté , co" with the comma between)
        lead_toks = [k for k in range(lo, hi + 1) if k <= max(conn)]
        if conn[0] != lo or any(k not in conn and by_i[k]["form"] != "," for k in lead_toks):
            continue
        out.append({"kind": kind, "relation": rel, "unit": (lo, hi), "connective": conn, "position": pos,
                    "lemma": " ".join(by_i[k]["form"].lower() for k in conn)})
    return out


def inter_relation(toks2: list[dict]) -> dict | None:
    """The relation of a sentence to the preceding one from its connective (INTER), or None."""
    body = [t for t in toks2 if t["upos"] != "PUNCT"]
    if len(body) < 3:
        return None
    root = next((t for t in toks2 if t["h"] is None), None)
    for k, t in enumerate(body[:2]):
        lem = t["lemma"].lower()
        if lem not in INTER or t["udeprel"] not in ("advmod", "cc", "advmod:emph"):
            continue
        rel, initial = INTER[lem]
        if initial and k != 0 or not initial and k != 1:
            continue
        if root is None or t["h"] != root["i"] and lem != "například":
            continue
        return {"relation": rel, "lemma": lem, "connective": [t["i"]]}
    return None


# ----------------------------------------------------------------------------- labels

def discourse_label(relation: str, unit_second: bool) -> str | None:
    """The label of the second segment relative to the first; unit_second: the connective's
    clause (or sentence) is the second segment."""
    if relation == "cause":                     # the unit is the cause
        return "příčina" if unit_second else "důsledek"
    if relation == "consequence":               # the unit (second conjunct / sentence) is the consequence
        return "důsledek" if unit_second else "příčina"
    if relation == "condition":
        return "podmínka"
    if relation in ("contrast", "concession"):
        return "kontrast"
    if relation == "example":
        return "příklad" if unit_second else None
    if relation == "later":                     # the unit happens after the other segment
        return "časová následnost" if unit_second else None
    if relation == "before":                    # the unit's event is earlier
        return None if unit_second else "časová následnost"
    if relation == "after":
        return "časová následnost" if unit_second else None
    return None


def event_label(relation: str, unit_is_a: bool) -> tuple[str, str] | None:
    """(relation_type, label) of sem.temporal_causal for events A and B, the unit being A or B."""
    u, o = ("A", "B") if unit_is_a else ("B", "A")
    if relation == "cause":
        return "causal_conditional", f"{u} je příčinou {o}"
    if relation == "consequence":                # the unit is the consequence of the other clause
        return "causal_conditional", f"{o} je příčinou {u}"
    if relation == "condition":
        return "causal_conditional", f"{u} je podmínkou {o}"
    if relation in ("before", "after"):
        unit_first = relation == "before"
        return "temporal", "A před B" if unit_first == unit_is_a else "A po B"
    if relation == "simultaneous":
        return "temporal", "současně"
    return None


# ----------------------------------------------------------------------------- samplers

def _sentences(doc):
    return ud.anchored_sentences(doc)


def _sent_tokens(doc, span):
    toks = passage_tokens(doc, span, sentences=_sentences)
    if not toks or len({t["sent"] for t in toks}) != 1:
        return None
    return toks


def _abs(span, toks, lo, hi):
    """Absolute document offsets of tokens lo..hi of a sentence at span."""
    by_i = {t["i"]: t for t in toks}
    return span[0] + by_i[lo]["start"], span[0] + by_i[hi]["end"]


def _candidates(doc):
    """(kind, data) of every explicit relation of a UD document, in document order."""
    sents = _sentences(doc)
    if not sents:
        return []
    out = []
    prev = None
    for span, s in sents:
        if not any("functor" in t for t in s["tokens"]):
            prev = None
            continue                                  # not a t-annotated file: no functors to agree with
        toks = _sent_tokens(doc, span)
        if toks is None:
            prev = None
            continue
        for r in sentence_relations(toks):
            out.append(("intra", span, toks, r))
        if prev is not None and "\n" not in doc["text"][prev[0][1]:span[0]]:
            r = inter_relation(toks)
            if r is not None and not (r["lemma"] == "ale" and doc.get("genre") == "spoken"):
                out.append(("inter", (prev[0], span), (prev[1], toks), r))
        prev = (span, toks)
    return out


def _words(text: str) -> int:
    return len(text.split())


def _strip(text: str, span):
    a, b = span
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return (a, b) if b > a else None


def segments(doc: dict, cand) -> tuple[tuple, tuple, str] | None:
    """(segment A span, segment B span, label) of a relation candidate (seg.discourse_relation):
    two sentences, or a sentence cut at the comma that separates the connective's clause (the
    comma stays with the first segment)."""
    kind, span, toks, r = cand
    if kind == "inter":
        a, b = span
        unit_second = True
    else:
        ulo, uhi = r["unit"]
        unit_second = r["position"] == "suffix"
        cut = _abs(span, toks, ulo, ulo)[0] if unit_second else _abs(span, toks, uhi + 1, uhi + 1)[1]
        a, b = _strip(doc["text"], (span[0], cut)), _strip(doc["text"], (cut, span[1]))
        if a is None or b is None:
            return None
    label = discourse_label(r["relation"], unit_second)
    return (a, b, label) if label else None


def events(doc: dict, cand) -> tuple[tuple, tuple] | None:
    """(unit event span, other event span) of an intra-sentence candidate (sem.temporal_causal):
    the connective's clause without the connective (and a following "proto"/"tak"), and the rest
    of the sentence without the separating comma and the final punctuation."""
    kind, span, toks, r = cand
    if kind != "intra":
        return None
    by_i = {t["i"]: t for t in toks}
    ulo, uhi = r["unit"]
    u_start = max(r["connective"]) + 1
    while u_start <= uhi and by_i[u_start]["lemma"].lower() in ("proto", "tak", "tedy"):
        u_start += 1
    body = [t["i"] for t in toks if t["upos"] != "PUNCT"]
    o_lo, o_hi = (uhi + 2, body[-1]) if r["position"] == "prefix" else (body[0], ulo - 2)
    # a correlative after a leading clause ("Když ..., tak ...", "Protože ..., proto ...")
    while o_lo <= o_hi and r["position"] == "prefix" and by_i[o_lo]["lemma"].lower() in ("tak", "pak", "proto", "potom"):
        o_lo += 1
    if u_start > uhi or o_hi < o_lo:
        return None
    return _abs(span, toks, u_start, uhi), _abs(span, toks, o_lo, o_hi)


LABEL_SET = ", ".join(DISCOURSE_LABELS)


class DiscoursePairs(DetSampler):
    """Two adjacent segments related by an explicit connective (see the module doc), or two
    sentences of different documents of the same treebank (none_share)."""
    name = "connective_segments"
    version = "2"           # 2: conservative constructed negatives with provenance (#28)
    SUPPORTED = {"connective": ("kept",), "multi_label": (False,)}

    def make(self, ctx, task, spec, doc, stratum):
        rng = ctx.rng(task["id"], "discourse", doc["id"])
        params = self.params(ctx, task, spec, doc)
        params.update(connective="kept", multi_label=False)
        given = [{"field": "label_set", "kind": "given", "rule": "discourse_labels/default"}]
        cands = []
        for cand in _candidates(doc):
            seg = segments(doc, cand)
            if seg and self._ok(doc["text"][seg[0][0]:seg[0][1]], doc["text"][seg[1][0]:seg[1][1]], spec):
                cands.append((seg, cand))
        if not cands:
            return None
        # the none share is drawn among the documents that give a related pair, so it is the
        # share of the records
        if rng.random() < float(spec.get("none_share", 0.08)):
            inst = self._none(ctx, task, spec, doc, stratum, rng, params, given)
            if inst is not None:
                return inst
        (a, b, label), cand = cands[int(rng.random() * len(cands))]
        return make_instance(
            task_id=task["id"], parameters=params,
            input={"segment_a": doc["text"][a[0]:a[1]], "segment_b": doc["text"][b[0]:b[1]], "label_set": LABEL_SET},
            sources=[source_ref(doc, a, "main", "segment_a"), source_ref(doc, b, "main", "segment_b")],
            sampler=self.info(), seed=ctx.seed, strata={**stratum, "construction": "explicit_connective"},
            derived=given)

    @staticmethod
    def _ok(ta: str, tb: str, spec) -> bool:
        lo, hi = spec["length_words"]
        return lo <= _words(ta) + _words(tb) <= hi and _words(ta) >= 3 and _words(tb) >= 3 and "\n" not in ta + tb

    def _none(self, ctx, task, spec, doc, stratum, rng, params, given):
        """A constructed negative (#28): a sentence of this document and one of another document
        of the same treebank and genre, which a reader should see as unrelated. Not an annotated
        absence of a relation, so it is filtered conservatively (negative_problems) and labelled
        as such: strata construction `constructed_negative` (the positives: explicit_connective), and
        segment_b's source has the role context."""
        sents = _sentences(doc)
        if not sents:
            return None
        tb_name = doc["meta"]["ud"]["treebank"]
        others = [d for d in ctx.pool.eligible({"source": ["ud"]}) if d["component"] != doc["component"]
                  and d["meta"]["ud"].get("treebank") == tb_name and d.get("genre") == doc.get("genre")]
        if not others:
            return None
        for j in range(NEGATIVE_DOCS):
            other = others[int(ctx.u(task["id"], "other", doc["id"], j) * len(others)) if j else
                           int(ctx.u(task["id"], "other", doc["id"]) * len(others))]
            osents = _sentences(other)
            if not osents:
                continue
            for _ in range(NEGATIVE_TRIES):
                a = sents[int(rng.random() * len(sents))][0]
                b = osents[int(rng.random() * len(osents))][0]
                ta, tb = doc["text"][a[0]:a[1]], other["text"][b[0]:b[1]]
                if not (self._ok(ta, tb, spec) and min(_words(ta), _words(tb)) >= 5 and ":" not in ta + tb and
                        ta.endswith((".", "?", "!")) and tb.endswith((".", "?", "!"))):
                    continue
                if negative_problems(_sent_tokens(doc, a), _sent_tokens(other, b)):
                    continue
                return make_instance(
                    task_id=task["id"], parameters=params,
                    input={"segment_a": ta, "segment_b": tb, "label_set": LABEL_SET},
                    sources=[source_ref(doc, a, "main", "segment_a"), source_ref(other, b, "context", "segment_b")],
                    sampler=self.info(), seed=ctx.seed, strata={**stratum, "construction": "constructed_negative"},
                    derived=given)
        return None


# constructed negatives (#28): a sentence that opens with a connective, a reference to its context
# or a conjunction would invite a relation; so would a shared content word
NEGATIVE_DOCS = 6               # other documents tried per negative
NEGATIVE_TRIES = 8              # sentence pairs tried per other document
CONTEXT_OPENERS = set(INTER) | {"však", "ale", "a", "i", "pak", "tedy", "také", "rovněž", "dále", "navíc", "zároveň",
                                "tehdy", "tam", "tak", "proto", "přitom", "současně", "naproti", "kromě", "ten",
                                "tento", "takový", "on", "jeho", "její", "jejich", "což", "tím", "zde", "nato",
                                "později", "nakonec", "konečně", "především", "hlavně", "ovšem", "zato"}
CONTENT_UPOS = {"NOUN", "PROPN", "VERB", "ADJ"}


def negative_problems(toks_a: list[dict] | None, toks_b: list[dict] | None) -> list[str]:
    """Why a cross-document pair may not be unrelated for a reader, from the UD annotation of the
    two sentences: no annotation; a sentence without a finite predicate (a heading, an elliptical
    answer of a dialogue) or a question; the second sentence (or its first two words) opens with a
    connective, a conjunction, an anaphoric or demonstrative word (CONTEXT_OPENERS, a personal,
    demonstrative or relative pronoun or determiner); or the two share a content lemma (noun,
    proper noun, verb other than být/mít, adjective)."""
    if not toks_a or not toks_b:
        return ["no UD annotation"]
    p = []
    from .syntax import Tree
    for name, toks in (("A", toks_a), ("B", toks_b)):
        try:
            tree = Tree(toks)
        except ValueError:
            return [f"segment {name}: no dependency tree"]
        r = tree.root
        nonfinite = (toks[r].get("feats") or {}).get("VerbForm") in ("Inf", "Conv", "Vnoun") and \
            not any(tree.rel(c) in ("aux", "aux:pass", "cop") for c in tree.kids[r])
        if not tree.predicate(r) or nonfinite:
            p.append(f"segment {name} has no finite predicate (a heading or an elliptical answer)")
        if toks[-1]["form"] == "?":
            p.append(f"segment {name} is a question (the other could read as its answer)")
    body = [t for t in toks_b if t["upos"] != "PUNCT"]
    for t in body[:2]:
        pron = set((t.get("feats") or {}).get("PronType", "").split(","))
        if t["lemma"].lower() in CONTEXT_OPENERS or t["upos"] in ("CCONJ", "SCONJ") or \
                (t["upos"] in ("PRON", "DET") and pron & {"Prs", "Dem", "Rel"}):
            p.append(f"segment B opens with a word that refers to its context ({t['form']})")
            break

    def content(toks):
        return {t["lemma"].lower() for t in toks if t["upos"] in CONTENT_UPOS and t["lemma"].lower() not in ("být", "mít")}
    shared = content(toks_a) & content(toks_b)
    if shared:
        p.append(f"a shared content word ({', '.join(sorted(shared)[:3])})")
    return p


class EventPairs(DetSampler):
    """Two clauses of one sentence related by an explicit temporal, causal or conditional
    connective, as verbatim event phrases A and B (in a seeded order), in a passage of the
    sentence and its neighbours (length_words)."""
    name = "connective_events"
    version = "1"
    SUPPORTED = {"relation_type": ("temporal", "causal_conditional")}
    MAX_EVENT_WORDS = 14

    def make(self, ctx, task, spec, doc, stratum):
        rng = ctx.rng(task["id"], "events", doc["id"])
        params = self.params(ctx, task, spec, doc)
        cands = []
        for cand in _candidates(doc):
            ev = events(doc, cand)
            lab = event_label(cand[3]["relation"], True)
            if ev is None or lab is None or lab[0] != params["relation_type"]:
                continue
            tu, to = (doc["text"][x[0]:x[1]] for x in ev)
            if not all(2 <= _words(t) <= self.MAX_EVENT_WORDS for t in (tu, to)):
                continue
            cands.append((cand, ev))
        if not cands:
            return None
        cand, (ev_u, ev_o) = cands[int(rng.random() * len(cands))]
        unit_is_a = rng.random() < 0.5
        rtype, label = event_label(cand[3]["relation"], unit_is_a)
        passage = self._passage(doc, cand[1], spec)
        if passage is None:
            return None
        text = doc["text"][passage[0]:passage[1]]
        ea, eb = (ev_u, ev_o) if unit_is_a else (ev_o, ev_u)
        pa, pb = doc["text"][ea[0]:ea[1]], doc["text"][eb[0]:eb[1]]
        if text.count(pa) != 1 or text.count(pb) != 1:
            return None
        return make_instance(
            task_id=task["id"], parameters=params, input={"text": text, "event_a": pa, "event_b": pb},
            sources=[source_ref(doc, passage, "main", "text"), source_ref(doc, ea, "main", "event_a"),
                     source_ref(doc, eb, "main", "event_b")],
            sampler=self.info(), seed=ctx.seed, strata=stratum)

    @staticmethod
    def _passage(doc, span, spec):
        """The sentence, with preceding (then following) sentences of its paragraph until it has
        length_words[0] words; None if it cannot get there or gets longer than length_words[1]."""
        lo, hi = spec["length_words"]
        sents = [sp for sp, _ in _sentences(doc)]
        k = sents.index(span)
        a, b, j1, j2 = span[0], span[1], k, k
        text = doc["text"]
        while _words(text[a:b]) < lo:
            if j1 > 0 and "\n" not in text[sents[j1 - 1][1]:a]:
                j1 -= 1
                a = sents[j1][0]
            elif j2 + 1 < len(sents) and "\n" not in text[b:sents[j2 + 1][0]]:
                j2 += 1
                b = sents[j2][1]
            else:
                return None
        return (a, b) if _words(text[a:b]) <= hi else None


# ----------------------------------------------------------------------------- generators

class ConnectiveRelation(LocalGenerator):
    """seg.discourse_relation: the label of the explicit connective (and agreeing PDT-C functor)
    between the two segments, recomputed from the treebank; "bez vztahu" for segments of two
    documents."""
    name = "connective_relation"
    version = "2"           # 2: "bez vztahu" only for constructed negatives with their provenance (#28)
    method = "annotation"
    route = "explicit_connective"
    tools = {"ud_czech": ud.version(), "functors": "PDT-C tectogrammatical functors (UD Czech-PDT MISC)",
             "connectives": "czech_gen.det.discourse SUB/COORD/INTER v1"}

    def target(self, instance):
        src = {s["field"]: s for s in instance["sources"]}
        a, b = src["segment_a"], src["segment_b"]
        if a["doc_id"] != b["doc_id"]:
            if (instance.get("strata") or {}).get("construction") != "constructed_negative" or b["role"] != "context":
                raise Reject("segments of two documents without the constructed-negative provenance")
            return {"labels": ["bez vztahu"], "label_set": list(DISCOURSE_LABELS)}
        doc = self.pool.get(a["doc_id"])
        for cand in _candidates(doc):
            seg = segments(doc, cand)
            if seg and seg[0] == (a["start"], a["end"]) and seg[1] == (b["start"], b["end"]):
                return {"labels": [seg[2]], "label_set": list(DISCOURSE_LABELS)}
        raise Reject("no explicit relation between the two segments")

    def validate(self, rec, target):
        p = []
        if target["labels"][0] not in target["label_set"]:
            p.append("the label is not in the label set")
        if rec["input"]["label_set"] != ", ".join(target["label_set"]):
            p.append("the label_set input is not the target's label set")
        return p


class ConnectiveEvents(LocalGenerator):
    """sem.temporal_causal: the temporal or causal label of two event clauses joined by an
    explicit connective (and agreeing PDT-C functor), recomputed from the treebank."""
    name = "connective_event_relation"
    version = "1"
    method = "annotation"
    route = "explicit_connective"
    tools = ConnectiveRelation.tools

    def target(self, instance):
        src = {s["field"]: s for s in instance["sources"]}
        ea = (src["event_a"]["start"], src["event_a"]["end"])
        eb = (src["event_b"]["start"], src["event_b"]["end"])
        doc = self.pool.get(src["event_a"]["doc_id"])
        for cand in _candidates(doc):
            ev = events(doc, cand)
            if ev is None or {ev[0], ev[1]} != {ea, eb}:
                continue
            rtype, label = event_label(cand[3]["relation"], ev[0] == ea)
            if rtype != instance["parameters"]["relation_type"]:
                raise Reject("the relation type differs from the record's")
            return {"labels": [label], "label_set": list(TEMPORAL_LABELS if rtype == "temporal" else CAUSAL_LABELS)}
        raise Reject("no explicit relation between the two events")

    def validate(self, rec, target):
        p = []
        if target["labels"][0] not in target["label_set"]:
            p.append("the label is not in the label set")
        for f in ("event_a", "event_b"):
            if rec["input"]["text"].count(rec["input"][f]) != 1:
                p.append(f"{f} does not occur exactly once in the text")
        return p


SAMPLERS = [DiscoursePairs(), EventPairs()]
GENERATORS = [ConnectiveRelation, ConnectiveEvents]
TASKS = {}          # the tasks' default (hybrid) routes need teacher labels; this module is a route
