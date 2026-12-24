"""Assertion status (#36): sem.assertion_status, how a text presents statements derived from it.

The catalogue's cue-rule route: statements are the bare content of single-cue sentences of a real
passage, made by code, so the construction label is known; a blind teacher labels them again and
must agree (the catalogue's "rule label agrees with the judge").

Rules (`classify`), on one sentence that has exactly one cue of the kinds below and none other
(no further negation, hedge, condition, conditional mood, attribution, quotation, question):

* attributed (tvrzení připsané jinému): "X uvedl/řekl/... , že Y." or "Y, řekl X." -> "Y."; the
  hearsay words prý / údajně -> the sentence without the word.
* possible (pouze možnost): one of možná, pravděpodobně, zřejmě, snad, nejspíš(e), patrně ->
  the sentence without it; "Je možné / pravděpodobné, že Y." and "Možná, že Y." -> "Y."
* conditional (pouze podmínka nebo předpoklad): "Pokud / Jestliže / Jestli X, (pak) Y." and
  "Y, pokud X." with Y in the indicative -> "Y."
* denied (text to popírá): one negated verb of the short table of evaluation/injected.py (není,
  nebyl, nemá, nemůže, ...) -> the sentence with the affirmative form.
* asserted (text to tvrdí): a sentence with no cue at all -> the sentence itself.

The statement is a transform of its source span (`replace_spans`: the clause, the removed cue, a
capital and a final full stop), so validation recomputes it. "názor" (the author's evaluation) has
no cue rule: the teacher may give it to an asserted sentence; with label_from agreement (the
default) such an instance is skipped, with label_from verifier the teacher's label is the target.
Minimal pairs (a teacher editing one cue of a sentence) are not generated.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from .. import units
from ..answers import parse_json
from ..interfaces import Reject, Sampler, Skip, TeacherGenerator
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .injected import FLIP, NEG, NEGATIVE_WORDS

VERSION = "2"
STATUS = {"asserted": "text to tvrdí", "denied": "text to popírá", "possible": "pouze možnost",
          "conditional": "pouze podmínka nebo předpoklad", "opinion": "názor",
          "attributed": "tvrzení připsané jinému"}
LABEL_SET = list(STATUS.values())
LABEL_FROM = ("agreement", "verifier")
REASON = {"asserted": "Text to podává jako fakt, bez výhrad.",
          "denied": "Text to popírá („{cue}“).",
          "possible": "Text to uvádí jen jako možnost („{cue}“).",
          "conditional": "Text to uvádí jen pod podmínkou („{cue}“).",
          "attributed": "Text to připisuje někomu jinému („{cue}“)."}

SAY = (r"(?:řekl|řekla|řekli|řekly|uvedl|uvedla|uvedli|uvedly|prohlásil|prohlásila|prohlásili|dodal|dodala|"
       r"dodali|tvrdí|tvrdil|tvrdila|tvrdili|uvádí|uvádějí|říká|říkají|sdělil|sdělila|sdělili|oznámil|oznámila|"
       r"oznámili|napsal|napsala|napsali|upozornil|upozornila|upozornili|připomněl|připomněla|zdůraznil|"
       r"zdůraznila|konstatoval|konstatovala|informoval|informovala|potvrdil|potvrdila|vysvětlil|vysvětlila|"
       r"vysvětluje|dodává|upozorňuje|zdůrazňuje|konstatuje|sděluje|poznamenal|poznamenala|poznamenává|míní|"
       r"podotkl|podotkla|odhadl|odhadla|odpověděl|odpověděla)")
SAID_THAT = re.compile(rf"\b{SAY}\b(?:\s+[^\s,„“\"]+){{0,6}},?\s+že\s+")
SAID_AFTER = re.compile(rf"^(?P<y>[^„“\"]+?),\s+{SAY}\s+(?P<who>[^,„“\"]{{2,60}})\.$")
POSSIBLE = {"možná", "pravděpodobně", "zřejmě", "snad", "nejspíš", "nejspíše", "patrně"}
HEARSAY = {"prý", "údajně"}
POSSIBLE_THAT = re.compile(r"^(?:Možná|Je možné|Je pravděpodobné|Pravděpodobně|Zřejmě),?\s+že\s+")
COND_FIRST = re.compile(r"^(?P<cw>Pokud|Jestliže|Jestli)\s+(?P<c>[^,;:„“\"]+),\s*(?:(?:pak|tak)\s+)?"
                        r"(?P<y>[^,;:„“\"]+?)\s*\.$")
COND_AFTER = re.compile(r"^(?P<y>[^,;:„“\"]+?),\s*(?P<cw>pokud|jestliže|jestli)\s+(?P<c>[^,;:„“\"]+?)\s*\.$")
# cues that block a rule (any of them besides the rule's own one): the sentence is not used
OTHER_CUES = re.compile(
    r"\b(?:asi|údajně|prý|možná|pravděpodobně|zřejmě|snad|nejspíš\w*|patrně|pokud|jestliže|jestli|kdyby\w*|když|"
    r"by|bych|bys|bychom|byste|aby\w*|podle|domnívá\w*|domnív\w+|myslí\w*|myslím|věří|věřím|soudí|považuj\w*|"
    r"může|mohou|mohl\w*|lze|musí|plánuj\w*|očekáv\w*|předpoklád\w*|odhaduj\w*|hrozí|údajn\w*|"
    rf"{SAY}|že|ani|nikoli\w*|má být|mají být|mělo být|měl být|měla být|měly být|měli být)\b", re.I)
NE_WORD = re.compile(r"\b[Nn]e(?:\w{2,})?\b")
NOT_NEGATION = re.compile(r"^(?:nej\w*|nebo|neboť|než|nejen|neb|neděl\w*|nemocni\w*|nedávn\w*|nedaleko|"
                          r"nemovit\w*|nesmírn\w*|neustál\w*|nezávisl\w*|nezbytn\w*|nesčetn\w*|neznám\w*|"
                          r"německ\w*|německo|Německ\w*|Neděl\w*)$", re.I)
# negated modals ("nemůže", "nemusí", "nechce") are left out: their affirmative is a modal statement
NEGATED = {v for k, v in NEG.items() if not k.startswith(("může", "mohou", "mohl", "musí", "chce", "chtěl"))}
VERB_FIRST = re.compile(r"^(?:bude|budou|budeš|je|jsou|byl|byla|bylo|byli|byly|má|mají|může|mohou|musí|lze|"
                        r"se|si|by|bych|bys|bychom|byste|jsem|jsme|jsi|jste|mu|ho|jí|jim|\w+l[aoiy]?\s)\b", re.I)
# "zatím nebyl schválen" -> "zatím byl schválen" is not the plain affirmative
STILL = re.compile(r"\b(?:zatím|dosud|posud|ještě|vůbec|už|již|stále)\b", re.I)
BAD_SENTENCE = re.compile(r"[„“\"?!:;()\[\]]|\n")


# "není stará sto let, ale tisíce let": the affirmative of a contrasted negation is no statement
# (and intensifiers: "není zas tak velká")
CONTRAST = re.compile(r"\b(?:ale|nýbrž|však|sice|jen|jenom|pouze|než|teprve|ani|tak|příliš|moc|zas|zase|totiž|"
                      r"úplně|zcela|docela)\b", re.I)


# a clause that is no statement on its own: its subject is elsewhere (a verb or clitic first), it
# continues the discourse (a conjunction first), or it speaks in the first or second person
CONTINUES = re.compile(r"^(?:A|Ale|Takže|Tak|Pak|Pravda|Proto|Tedy|Však|Jenže|Přitom|Navíc|To|Ten|Ta|Tu|Ty|Tam|Tady|On|Ona|Ono|Oni|Ony)\b",
                       re.I)
PERSON = re.compile(r"\b(?:jsem|jsme|jsi|jste|já|my|vy|ty|mě|mne|mi|mně|nás|nám|vás|vám|náš\w*|naš\w*|můj|moj\w*|"
                    r"tvůj|tvoj\w*|váš|vaš\w*)\b", re.I)


def _bad_clause(y: str) -> bool:
    return bool(VERB_FIRST.match(y) or CONTINUES.match(y) or PERSON.search(y))


def _negations(s: str) -> list[re.Match]:
    return [m for m in NE_WORD.finditer(s) if not NOT_NEGATION.match(m.group())]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _clause(sentence: str, a: int, b: int) -> dict:
    """A clause [a, b) of the sentence as the statement: capitalized, with a full stop."""
    edits = []
    if sentence[a:a + 1] != _cap(sentence[a:a + 1]):
        edits.append([0, 1, _cap(sentence[a:a + 1])])
    edits.append([b - a, b - a, "."])
    return {"span": (a, b), "edits": edits}


def _without(sentence: str, m: re.Match) -> dict:
    """The sentence without the word m (and a comma right after it), recapitalized at the start."""
    a, b = m.span()
    if sentence[b:b + 1] == ",":
        b += 1
    if a == 0:
        while b < len(sentence) and sentence[b] == " ":
            b += 1
        nxt = sentence[b:b + 1]
        return {"span": (0, len(sentence)), "edits": [[0, b + 1, _cap(nxt)]] if nxt else [[0, b, ""]]}
    if sentence[a - 1:a] == " ":
        a -= 1
    return {"span": (0, len(sentence)), "edits": [[a, b, ""]]}


def classify(sentence: str) -> dict | None:
    """The construction of one sentence: {status, rule, cue, span (of the statement's source in
    the sentence), edits (replace_spans of that span)}, or None when the sentence is not used
    (several cues, a cue without a rule, quotations, questions)."""
    s = sentence
    if BAD_SENTENCE.search(s) or not s.endswith(".") or s.endswith("..") or not 5 <= len(words(s)) <= 45 or not s[:1].isupper():
        return None
    negs = _negations(s)
    neg_words = NEGATIVE_WORDS.findall(s)
    cues = [m for m in OTHER_CUES.finditer(s)]
    toks = [m for m in re.finditer(r"\w+", s)]
    poss = [m for m in toks if m.group().lower() in POSSIBLE]
    hear = [m for m in toks if m.group().lower() in HEARSAY]

    def only(allowed: set[int]) -> bool:
        """No cue other than those starting at the given offsets."""
        return not negs and not neg_words and all(m.start() in allowed for m in cues)

    # attributed: "X uvedl, že Y."
    m = SAID_THAT.search(s)
    if m:
        pre, y0 = s[:m.start()], m.end()
        y = s[y0:-1].rstrip()
        if ("," not in pre and len(words(pre)) <= 10 and len(words(y)) >= 3 and pre.strip() and not _bad_clause(y)
                and not re.search(r"\b(?:jsem|jsme|já|my)\b", pre, re.I)
                and all(c.start() >= y0 or c.start() == m.start() or s[c.start():c.end()] == "že"
                        for c in cues) and not _negations(pre)):
            return {"status": "attributed", "rule": "said_that", "cue": s[m.start():m.end()].strip(),
                    **_clause(s, y0, y0 + len(y))}
        return None
    m = SAID_AFTER.match(s)
    if m:
        y = m.group("y")
        if (len(words(y)) >= 4 and all(c.start() >= m.end("y") for c in cues) and not _bad_clause(y)
                and not re.match(r"(?:to|tak|mu|jí|jim|nám|na|o|v|ve|k|ke|s|se|z|ze|do|po|pro|za|právě|také|též|"
                                 r"rovněž|dále|už|již|jako)\b", m.group("who"), re.I)):
            return {"status": "attributed", "rule": "said_after", "cue": s[m.end("y"):-1].strip(", "),
                    **_clause(s, 0, m.end("y"))}
        return None
    # possible: "Je možné, že Y." / one hedge word
    m = POSSIBLE_THAT.match(s)
    if m:
        y = s[m.end():-1].rstrip()
        if len(words(y)) >= 3 and not _bad_clause(y) and only({c.start() for c in cues if c.start() < m.end()}):
            return {"status": "possible", "rule": "possible_that", "cue": s[:m.end()].strip(),
                    **_clause(s, m.end(), m.end() + len(y))}
        return None
    # the hedge, hearsay word or negation must be in the first clause (not in a relative clause)
    first_comma = s.find(",") if "," in s else len(s)
    if CONTINUES.match(s) or PERSON.search(s):
        return None                     # the rest of the rules keep the whole sentence: it must stand alone
    if len(poss) + len(hear) == 1:
        w = (poss or hear)[0]
        if only({w.start()}) and w.start() < first_comma:
            return {"status": "possible" if poss else "attributed", "rule": "hedge" if poss else "hearsay",
                    "cue": w.group(), **_without(s, w)}
        return None
    # conditional: "Pokud X, Y." / "Y, pokud X."
    for rx, rule in ((COND_FIRST, "condition_first"), (COND_AFTER, "condition_after")):
        m = rx.match(s)
        if m:
            y = m.group("y")
            ya, yb = m.span("y")
            # the condition may be negative; the statement (Y) may not, nor carry another cue
            if _bad_clause(y):
                return None                 # "Pokud se výpis ztratí, bude uložen ...": the subject is in the condition
            if (len(words(y)) >= 3 and not neg_words and not any(ya <= n.start() < yb for n in negs)
                    and all(c.start() == m.start("cw") for c in cues)):
                cue = f"{m.group('cw')} {m.group('c')}".strip()
                return {"status": "conditional", "rule": rule, "cue": cue, **_clause(s, m.start("y"), m.end("y"))}
            return None
    # denied: one negated verb of the table
    if len(negs) == 1 and negs[0].group().lower() in NEGATED and not neg_words and not cues \
            and not STILL.search(s) and not CONTRAST.search(s) and negs[0].start() < first_comma:
        w = negs[0]
        new = FLIP[w.group().lower()]
        new = _cap(new) if w.group()[:1].isupper() else new
        return {"status": "denied", "rule": "negated_verb", "cue": w.group(), "span": (0, len(s)),
                "edits": [[w.start(), w.end(), new]]}
    # "..., vyjmenovává dále." / "..., dodal.": a short final segment is a reporting tag of a verb
    # the list does not have
    if not negs and not neg_words and not cues and not ("," in s and len(words(s[s.rfind(",") + 1:])) <= 3):
        return {"status": "asserted", "rule": "no_cue", "cue": "", "span": (0, len(s)), "edits": []}
    return None


def statement(sentence: str, c: dict) -> str:
    a, b = c["span"]
    out, cur, text = [], 0, sentence[a:b]
    for s, e, rep in sorted(c["edits"], key=lambda x: x[0]):
        out += [text[cur:s], rep]
        cur = e
    return "".join(out + [text[cur:]])


class AssertionStatements(Sampler):
    """A passage of 1-6 sentences of one paragraph and n_statements of its sentences that a cue
    rule turns into statements (classify). Spec: `plain_share` (default 0.15) of instances whose
    statements are all asserted (the catalogue's edge case: plain facts must not be over-hedged);
    otherwise at least one statement has a cue. Asserted statements fill up the rest (about half
    of the instances have one)."""
    name = "assertion_statements"
    version = VERSION

    def check_spec(self, task, spec):
        if spec.get("label_from", "agreement") not in LABEL_FROM:
            raise SpecError(f"{task['id']}: label_from must be one of {', '.join(LABEL_FROM)}")

    def make(self, ctx, task, spec, doc, stratum):
        text = doc["text"]
        sents = units.sentence_spans(text)
        if not sents:
            return None
        found = [classify(text[a:b]) for a, b in sents]
        rng = ctx.rng(task["id"], "window", doc["id"])
        plain = rng.random() < float(spec.get("plain_share", 0.15))
        lo, hi = spec["length_words"]
        wins = []
        for i in range(len(sents)):
            for j in range(i, min(i + 6, len(sents))):
                a, b = sents[i][0], sents[j][1]
                if "\n\n" in text[a:b] or not lo <= len(words(text[a:b])) <= hi:
                    continue
                cued = [k for k in range(i, j + 1) if found[k] and found[k]["status"] != "asserted"]
                flat = [k for k in range(i, j + 1) if found[k] and found[k]["status"] == "asserted"]
                if (plain and flat and not cued) or (not plain and cued):
                    wins.append((i, j, cued, flat))
        if not wins:
            return None
        params = ctx.parameters(task, spec, doc)
        want = max(1, min(5, int(params.get("n_statements", 3))))
        # windows that give the wanted number of statements first
        full = [w for w in wins if len(w[2]) + len(w[3]) >= want]
        i, j, cued, flat = rng.choice(full or wins)
        rng.shuffle(cued)
        rng.shuffle(flat)
        keep_flat = 1 if (flat and cued and want > 1 and rng.random() < 0.5) else 0
        chosen = sorted((cued[:want - keep_flat] + flat[:want])[:want] if cued else flat[:want])
        a, b = sents[i][0], sents[j][1]
        if not ctx.text_ok(text[a:b], spec):
            return None
        params = ctx.parameters(task, spec, doc, n_statements=len(chosen))
        inp = {"text": text[a:b], "statements": {}}
        sources = [source_ref(doc, (a, b), "main", "text")]
        derived, items = [], {}
        for n, k in enumerate(chosen, 1):
            sa, sb = sents[k]
            c = found[k]
            sid = str(n)
            inp["statements"][sid] = statement(text[sa:sb], c)
            field = f"statements.{sid}"
            sources.append(source_ref(doc, (sa + c["span"][0], sa + c["span"][1]), "main", field))
            if c["edits"]:
                derived.append({"field": field, "kind": "transform", "transform": "replace_spans",
                                "params": {"edits": c["edits"], "recipe": {"rule": c["rule"], "cue": c["cue"]}}})
            items[sid] = {"status": c["status"], "rule": c["rule"], "cue": c["cue"], "sentence": [sa, sb]}
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources, sampler=self.info(),
                             seed=ctx.seed, derived=derived,
                             strata={**stratum, "construction": items,
                                     "label_from": spec.get("label_from", "agreement")})


PROMPT = """Decide for each numbered statement how the Czech text below presents it. The statements
were derived from the text (training data for Czech language models). Judge only from the text.

Statuses (the outermost operator wins: "According to the mayor the road may be finished" is
"attributed"; an opinion that the text attributes to someone is "attributed"):
- "asserted": the author states it as a plain fact, without hedging, condition or attribution.
- "denied": the text says that it is not so (it states the negation of the statement).
- "possible": the author presents it only as possible, probable or uncertain (možná,
  pravděpodobně, zřejmě, snad ...).
- "conditional": the text says it only under a condition or as a hypothesis (pokud, jestliže,
  kdyby ...).
- "opinion": it is an evaluation or opinion of the author of the text, not a checkable fact.
- "attributed": the text attributes it to someone else (X uvedl, že ...; podle X; prý; údajně).

TEXT:
<<<
{text}
>>>

STATEMENTS:
{statements}

JSON: {"labels": {"1": "asserted|denied|possible|conditional|opinion|attributed", ...}}"""


class AssertionStatusTeacher(TeacherGenerator):
    """The blind teacher labels every statement (it never sees the construction). label_from
    agreement (default, the catalogue's rule + judge agreement): the target is the construction,
    kept only when the teacher agrees on every statement (otherwise skipped, never retried towards
    it); verifier: the teacher's labels, with disagreement as a diagnostic."""
    name = "assertion_status_teacher"
    version = VERSION
    prompt_version = "assertion-1"
    max_output_tokens = 300
    checks = ("valid JSON; a known status for every statement id exactly once",
              "label_from agreement (default): every teacher label equals the cue rule's construction, otherwise "
              "the record is skipped",
              "the statements are recomputed from their source spans and recorded transforms (instance validation)",
              "the recorded constructions are the cue rules' for the source sentences")
    limitations = ("cue rules cover single-cue sentences only (one negated verb of a short table, one hedge word, "
                   "a verb of saying with že, a conditional pokud/jestliže clause)",
                   "no opinion construction: with label_from agreement, asserted sentences the teacher judges an "
                   "opinion are skipped", "no minimal pairs (a teacher editing one cue)",
                   "the teacher is the only judge; no second annotator")

    def prompt_template(self):
        return PROMPT

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("label_from", "agreement") not in LABEL_FROM:
            raise SpecError(f"{task['id']}: label_from must be one of {', '.join(LABEL_FROM)}")

    def request(self, inst):
        st = "\n".join(f"{k}. {v}" for k, v in inst["input"]["statements"].items())
        prompt = fill(PROMPT, text=inst["input"]["text"], statements=st)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        labels = d.get("labels")
        if not isinstance(labels, dict):
            raise Reject('"labels" must be an object from statement number to status')
        labels = {str(k).strip(): v for k, v in labels.items()}
        ids = list(inst["input"]["statements"])
        if sorted(labels) != sorted(ids):
            raise Reject(f"label every statement exactly once: {', '.join(ids)}")
        bad = [k for k, v in labels.items() if v not in STATUS]
        if bad:
            raise Reject(f"unknown status for statement(s) {', '.join(bad)}; use {', '.join(STATUS)}")
        return labels

    def combine(self, inst, values):
        got = values["main"]
        cons = {k: v["status"] for k, v in inst["strata"]["construction"].items()}
        agree = got == cons
        if inst["strata"].get("label_from", "agreement") == "agreement" and not agree:
            diff = [k for k in cons if got[k] != cons[k]]
            raise Skip(f"the teacher's labels differ from the cue rules for statement(s) {', '.join(diff)}")
        final = cons if inst["strata"].get("label_from", "agreement") == "agreement" else got
        t = {"per_item": {k: [STATUS[final[k]]] for k in inst["input"]["statements"]},
             "label_set": list(LABEL_SET), "construction": cons, "verifier": got}
        if len(cons) == 1 and agree:
            [(k, c)] = inst["strata"]["construction"].items()
            t["explanation"] = REASON[c["status"]].format(cue=c["cue"])
        return t

    def validate(self, rec, target):
        """The final per_item labels must be exactly those of the annotation label_from selects
        (agreement: the construction, which the verifier must equal; verifier: the teacher's),
        rebuilt here for every statement id; the construction must be the instance's and the
        recorded statements the cue rules' (with the pool)."""
        p = []
        items = rec["strata"].get("construction") or {}
        ids = sorted(rec["input"]["statements"])
        cons = {k: v["status"] for k, v in items.items()}
        if sorted(cons) != ids or any(v not in STATUS for v in cons.values()):
            p.append("the instance's construction does not give one known status per statement")
        if target.get("construction") != cons:
            p.append("the recorded construction is not the instance's")
        ver = target.get("verifier")
        if not isinstance(ver, dict) or sorted(ver) != ids or any(v not in STATUS for v in ver.values()):
            p.append("the verifier labels are not one known status per statement")
            ver = {}
        mode = rec["strata"].get("label_from", "agreement")
        if mode == "agreement" and ver != cons:
            p.append("label_from agreement: the teacher's labels are not the construction")
        chosen = cons if mode == "agreement" else ver
        want = {k: [STATUS[chosen[k]]] for k in ids if chosen.get(k) in STATUS}
        per_item = target.get("per_item")
        if not isinstance(per_item, dict) or sorted(per_item) != ids:
            p.append("not every statement is labelled exactly once")
        elif any(v not in ([s] for s in LABEL_SET) for v in per_item.values()):
            p.append("a label outside the label set")
        elif per_item != want:
            p.append(f"per_item is not the labels of the {'construction' if mode == 'agreement' else 'verifier'} "
                     "(label_from)")
        if target.get("label_set") != LABEL_SET:
            p.append("the label set is not the catalogue's")
        if self.pool is not None:
            for k, c in items.items():
                src = next((s for s in rec["sources"] if s["field"] == f"statements.{k}"), None)
                if src is None:
                    p.append(f"statement {k}: no source")
                    continue
                text = self.pool.get(src["doc_id"])["text"]
                again = classify(text[c["sentence"][0]:c["sentence"][1]])
                if again is None or again["status"] != c["status"] or \
                        statement(text[c["sentence"][0]:c["sentence"][1]], again) != rec["input"]["statements"][k]:
                    p.append(f"statement {k}: not the cue rule's statement of its sentence")
        return p


SAMPLERS = [AssertionStatements()]
GENERATORS = [AssertionStatusTeacher]
TASKS = {"sem.assertion_status": ("assertion_statements", "assertion_status_teacher")}
