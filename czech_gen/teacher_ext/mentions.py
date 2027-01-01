"""Mentions of an entity and quotations with a teacher (#34): ext.coreference, ext.quotations.

* ext.coreference (silver): passages where a person or organization name (two or three
  capitalized words, extract.candidate_entities) is referred to at least twice by the stem of
  its last word (capitalized words). Mode given_entity: the input names the most frequent such
  entity; when its first word is a common first name, in `absent_share` of the records the
  entity is a similar one the text does not mention (another first name with the same surname):
  the expected answer is empty. Mode clusters: every entity
  mentioned at least twice. One teacher call lists the mentions by numbered sentence; offsets
  are computed in code (anchor_located), the maximal mention wins (no nesting), clusters are
  numbered E1, E2, ... in order of first mention in code. include_pronouns / include_descriptions
  are checked against a closed list of Czech personal and possessive pronoun forms: reflexives are
  never mentions; without pronouns no listed pronoun form; without descriptions every mention
  contains a capitalized word or is a pronoun. PDT-C gold is not available.
* ext.quotations (hybrid): direct quotations are the spans between matching quotation marks
  („…“, »…«, "…"), found in code; the teacher decides for each such span whether it is speech
  (and who said it) or a quoted title or term, and lists indirect quotations (the content clause
  without "že"). The speaker is a verbatim mention in the quotation's sentence or the previous
  one, else null. Records in text order, fields per quote_type and with_speaker. Dialogue dashes
  of fiction are not handled.

Validation policy (#23/#26): the teacher's semantic decisions are trusted; mechanically
verifiable constraints reject. No judge pass.
"""

from __future__ import annotations

import re

from czech_bench.text import words

from ..anchor import anchor_located, find
from ..answers import parse_json
from ..interfaces import GenericSampler, Reject, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import fill
from .extract import _EDGE, _clean, _exact, _numbered, _request, _stem, candidate_entities

# personal and possessive pronoun forms (lower case) that can refer to a person or organization;
# reflexives (se, si, sebe, sobě, sebou, svůj, ...) are never mentions
PRONOUNS = set("""on ona ono oni ony jeho jemu jej ho mu něho němu něj ním něm její jí ji ní ně nich nim nimi jejich
ten ta to ti ty toho tomu tím tom té tu těch těm těmi tento tato toto tito tyto tohoto tomuto tímto této tuto
jenž jež jehož jemuž jímž níž nějž již jíž jichž jimž jimiž""".split())
REFLEXIVES = set("""se si sebe sobě sebou svůj svá své svou svého svému svém svým svoje svoji svých svými""".split())
# frequent verb forms the teacher marks for a dropped subject (never a mention)
VERBS = set("""je jsou byl byla bylo byli byly bude budou má mají měl měla měli stal stala stali stalo řekl řekla
uvedl uvedla napsal napsala získal získala odešel odešla zemřel zemřela narodil narodila""".split())
# capitalized words that open a salutation, a title or a place phrase, not a name
NOT_ENTITY = {"Drahá", "Drahý", "Milá", "Milý", "Vážený", "Vážená", "Svatý", "Svatá", "Na", "Pod", "Nad", "Sv"}
FIRST_NAMES = ("Jan", "Petr", "Pavel", "Tomáš", "Jiří", "Martin", "Josef", "Karel", "František", "Václav", "Jaroslav",
               "Miroslav", "Antonín", "Ladislav", "Eva", "Jana", "Marie", "Anna", "Lucie", "Hana", "Věra", "Alena")


def entity_counts(text: str) -> list[tuple[str, int]]:
    """Candidate entities with the number of capitalized words of the text that share the stem
    of their last word (at least four letters), most frequent first."""
    out = []
    for name in candidate_entities(text):
        last = name.split()[-1]
        if len(last) < 5 or name.split()[0] in NOT_ENTITY:
            continue
        st = _stem(last)
        out.append((name, sum(1 for w in words(text) if w[:1].isupper() and w.lower().startswith(st))))
    return sorted(out, key=lambda x: -x[1])


class CorefPassage(GenericSampler):
    """generic_text with an entity referred to at least twice (see the module docstring)."""
    name = "coref_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        ents = [(e, n) for e, n in entity_counts(text) if n >= spec.get("min_mentions", 2)]
        if not ents:
            return None
        p = dict(inst["parameters"])
        if p.get("mode", "given_entity") == "clusters":
            return make_instance(task_id=task["id"], parameters=p, input={"text": text}, sources=inst["sources"],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum)
        rng = ctx.rng(task["id"], "entity", doc["id"])
        entity, kind = ents[0][0], "present"
        first, rest = entity.split(" ", 1)
        if rng.random() < spec.get("absent_share", 0.08) and first in FIRST_NAMES:
            others = [f for f in FIRST_NAMES if f != first and f not in text and (f[-1] in "ae") == (first[-1] in "ae")]
            if not others:
                return None
            entity, kind = f"{rng.choice(others)} {rest}", "absent"
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "entity": entity},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "entity": kind},
                             derived=[{"field": "entity", "kind": "given", "rule": "frequent_name"}])


COREF_PROMPT = """{task}

Guidelines:
- Mentions are names and shortened names ("Karel Čapek", "Čapek"){descriptions}{pronouns}.
  Reflexive pronouns (se, si, sebe, svůj, své, ...) are never mentions. A mention is a noun
  phrase or a pronoun, never a verb: a dropped subject ("Pak odešel.") has no mention.
- Copy each mention exactly as written in the text (inflected form, spelling): the whole mention
  ("spisovatel Karel Čapek" is one mention, not two).
- The text is split into numbered sentences; the numbers in brackets are not part of the text.
  List every occurrence separately, in the order of the text, with the number of its sentence; if
  a string occurs more than once in one sentence, add "occurrence" (1 for its first occurrence in
  that sentence, 2 for the second, ...).
{empty}

TEXT:
<<<
{numbered}
>>>

JSON: {json}"""
COREF_TASK = {"given_entity": "List every mention of the entity „{entity}“ in the Czech text below.",
              "clusters": "Group the mentions of persons and organizations in the Czech text below into coreference "
                          "clusters: one cluster per entity that is mentioned at least twice."}
COREF_EMPTY = {"given_entity": "- If the text does not mention this very entity (only a similar one, e.g. another person "
                               "with the same surname), return an empty list.",
               "clusters": "- If no person or organization is mentioned twice, return an empty list."}
COREF_JSON = {"given_entity": '{"mentions": [{"text": "...", "sentence": 1}]}',
              "clusters": '{"clusters": [[{"text": "...", "sentence": 1}, {"text": "...", "sentence": 3}]]}'}


def _pronoun(m: str) -> bool:
    return m.lower() in PRONOUNS


class CorefTeacher(TeacherGenerator):
    name = "coref_teacher"
    version = "4"           # 4: shared anchoring of #150 (OCR hyphenation incl. "= ", ambiguous occurrences)
    prompt_version = "coref-2"
    max_output_tokens = 1500
    SUPPORTED = {"mode": ("given_entity", "clusters"), "include_pronouns": (True, False),
                 "include_descriptions": (True, False)}
    checks = ("valid JSON; every mention found verbatim at word boundaries in its numbered sentence (offsets in code; "
              "a repeated string needs its occurrence index)",
              "no nesting: a mention inside another is dropped (the maximal mention wins); one span in two clusters "
              "rejected",
              "reflexive pronouns and frequent verb forms (a dropped subject) rejected; with include_pronouns=false no pronoun form, with "
              "include_descriptions=false every mention is a pronoun or contains a name (a capitalized word not "
              "only at a sentence start)",
              "clusters: at least two mentions each (a cluster left with one after removing nested mentions is "
              "dropped), numbered E1, E2, ... by first mention in code")
    limitations = ("silver only: no PDT-C gold, no NameTag/UDPipe candidates, no judge pass; recall not checked",
                   "the entity is the most frequent capitalized name of the passage (a rough pattern)",
                   "pronouns are checked against a closed list of forms")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != CorefPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {CorefPassage.name} sampler")

    def prompt_template(self):
        return COREF_PROMPT + repr(COREF_TASK) + repr(COREF_EMPTY) + repr(COREF_JSON)

    def request(self, inst):
        p = inst["parameters"]
        mode = p.get("mode", "given_entity")
        _, numbered = _numbered(inst["input"]["text"])
        prompt = fill(COREF_PROMPT, task=COREF_TASK[mode].replace("{entity}", inst["input"].get("entity", "")),
                      descriptions=", descriptions (\"spisovatel\", \"ministerstvo\")"
                      if p.get("include_descriptions", True) else " (no descriptions such as \"spisovatel\")",
                      pronouns=" and personal or possessive pronouns (\"on\", \"jeho\", \"jí\")"
                      if p.get("include_pronouns", True) else "; no pronouns",
                      empty=COREF_EMPTY[mode], numbered=numbered, json=COREF_JSON[mode])
        return _request(prompt, self.max_output_tokens, self.temperature)

    @staticmethod
    def _named(text, sents, span, entity) -> bool:
        """A mention is a name when it has a capitalized word that is not the first word of its
        sentence, or whose form is written capitalized elsewhere mid-sentence or in the entity."""
        starts = {a + len(text[a:b]) - len(text[a:b].lstrip()) for a, b in sents}
        for m in re.finditer(r"\w+", span["text"]):
            w = m.group()
            if not w[:1].isupper():
                continue
            if span["start"] + m.start() not in starts:
                return True
            mid = [x for x in re.finditer(rf"\b{re.escape(w)}\b", text) if x.start() not in starts]
            if mid or w in entity.split():
                return True
        return False

    def _entries(self, items, n_sents, label):
        out, bad = [], []
        for e in items if isinstance(items, list) else [None]:
            if not (isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip(_EDGE)
                    and isinstance(e.get("sentence"), int) and 1 <= e["sentence"] <= n_sents
                    and (e.get("occurrence") is None or isinstance(e["occurrence"], int))):
                bad.append(e)
                continue
            out.append({"text": e["text"].strip(_EDGE), "label": label, "sentence": e["sentence"] - 1,
                        "occurrence": e.get("occurrence")})
        if bad:
            raise Reject(f"each mention needs a non-empty text and a sentence number 1-{n_sents}: {bad[:3]!r}")
        return out

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        p, text = inst["parameters"], inst["input"]["text"]
        sents, _ = _numbered(text)
        mode = p.get("mode", "given_entity")
        key = "mentions" if mode == "given_entity" else "clusters"
        if key not in d:          # a missing list is a broken reply, not a no-answer example
            raise Reject(f'"{key}" is missing (use [] when there is nothing to list)')
        if mode == "given_entity":
            ms = self._entries(d["mentions"], len(sents), "zmínka")
        else:
            cl = d["clusters"]
            if not isinstance(cl, list) or not all(isinstance(c, list) for c in cl):
                raise Reject('"clusters" must be a list of lists of mentions')
            small = [c for c in cl if len(c) < 2]
            if small:
                raise Reject("a cluster needs at least two mentions (an entity mentioned only once is not listed)")
            ms = [m for k, c in enumerate(cl) for m in self._entries(c, len(sents), f"#{k}")]
        problems = []
        for m in ms:
            low = m["text"].lower()
            if low in REFLEXIVES:
                problems.append(f"{m['text']!r} is a reflexive pronoun (never a mention)")
            elif low in VERBS:
                problems.append(f"{m['text']!r} is a verb: a dropped subject has no mention")
            elif not p.get("include_pronouns", True) and _pronoun(low):
                problems.append(f"{m['text']!r} is a pronoun; pronouns are not requested")
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        spans = anchor_located(text, sents, ms, allow_nested=False)
        if not p.get("include_descriptions", True):
            desc = [s["text"] for s in spans if not _pronoun(s["text"].lower())
                    and not self._named(text, sents, s, inst["input"].get("entity", ""))]
            if desc:
                raise Reject(f"{desc[0]!r} is a description; only names (and pronouns if requested) are requested")
        if mode == "clusters":
            first = {}
            for s in spans:
                first.setdefault(s["label"], s["start"])
            names = {lab: f"E{i}" for i, lab in enumerate(sorted(first, key=first.get), 1)}
            sizes = {}
            for s in spans:
                s["label"] = names[s["label"]]
                sizes[s["label"]] = sizes.get(s["label"], 0) + 1
            small = {lab for lab, n in sizes.items() if n < 2}
            if small:                         # a nested mention was dropped: the cluster no longer qualifies
                self.note("a cluster left with one mention after removing nested mentions is dropped")
                spans = [s for s in spans if s["label"] not in small]
                keep = [lab for lab in sorted(sizes, key=lambda x: int(x[1:])) if lab not in small]
                ren = {lab: f"E{i}" for i, lab in enumerate(keep, 1)}
                for s in spans:
                    s["label"] = ren[s["label"]]
            label_set = sorted({s["label"] for s in spans}, key=lambda x: int(x[1:]))
        else:
            label_set = ["zmínka"]
        return {"spans": spans, "label_set": label_set}

    def validate(self, rec, target):
        p = []
        if rec["parameters"].get("mode") == "given_entity" and any(s["label"] != "zmínka" for s in target["spans"]):
            p.append("given_entity spans are labelled zmínka")
        return p


# ============================================================================ ext.quotations

QUOTE_PAIRS = (("„", "“"), ("»", "«"), ("«", "»"), ('"', '"'), ("“", "”"))
REPORTING = ("řekl", "uvedl", "prohlásil", "tvrd", "podle", "dodal", "upozornil", "sdělil", "poznamenal", "oznámil",
             "zdůraznil", "vysvětlil", "odpověděl", "napsal", "pravil", "pravila", "míní", "domnív", "uvádí", "konstat")


def quoted_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of the text between matching quotation marks, the marks and surrounding
    whitespace excluded, in text order; a quotation does not run across a blank line (paragraph break). Nested marks of another
    pair stay inside the outer quotation."""
    out = []
    i = 0
    while i < len(text):
        pair = next((p for p in QUOTE_PAIRS if text.startswith(p[0], i)), None)
        if pair is None:
            i += 1
            continue
        j = text.find(pair[1], i + 1)
        para = text.find("\n\n", i + 1)
        if j < 0 or (0 <= para < j) or j == i + 1:
            i += 1
            continue
        inner = text[i + 1:j]
        if inner.strip():
            a = i + 1 + len(inner) - len(inner.lstrip())
            out.append((a, a + len(inner.strip())))
        i = j + 1
    return out


class QuotationPassage(GenericSampler):
    """generic_text; passages with quotation marks or a reporting verb preferred: a passage with
    neither is kept with probability `plain_share` (negatives: no quotation). With `unquoted_direct_share`
    in the spec, only that share of the direct-quotation instances takes a passage without quotation marks."""
    name = "quotation_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        quoted = bool(quoted_spans(text))
        verb = any(w.lower().startswith(REPORTING) for w in words(text))
        cue = "quoted" if quoted else "reporting" if verb else "plain"
        if cue == "plain" and ctx.u(task["id"], "cue", doc["id"]) >= spec.get("plain_share", 0.05):
            return None
        if (inst["parameters"].get("quote_type") == "direct" and not quoted
                and ctx.u(task["id"], "unquoted", doc["id"]) >= spec.get("unquoted_direct_share", 1.0)):
            return None
        return make_instance(task_id=task["id"], parameters=inst["parameters"], input=inst["input"],
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "cue": cue})


QUOTE_PROMPT = """Find the quotations in the Czech text below{who}.

The text is split into numbered sentences; the numbers in brackets are not part of the text.
{quoted}
Tasks:
{tasks}
- Copy every string exactly as written in the text (inflected form, spelling).
- A speaker ("mluvci") is the person or body to whom the text attributes the words, copied exactly
  as mentioned (a name, a description such as "Ministr financí", or a pronoun) in the
  quotation's sentence or the sentence before it; null if the text attributes the words to
  nobody there.
- Only words the text attributes to someone (said, written, claimed). Titles of works, names and
  terms in quotation marks are not quotations.

TEXT:
<<<
{numbered}
>>>

JSON: {json}"""
DIRECT_TASK = ('- For each quoted span [Q1], [Q2], ... decide whether it is a quotation of someone\'s words '
               '("speech": true) or a quoted title, name or term ("speech": false){spk}.')
INDIRECT_TASK = ("- List the indirect quotations: reported speech or thought (\"tvrdí, že ...\", \"podle ministra "
                 "...\"). \"citace\" is the reported content clause, copied exactly, without the conjunction \"že\" "
                 "and without the reporting verb; give the number of its sentence{spk}.")


class QuotationTeacher(TeacherGenerator):
    name = "quotation_teacher"
    version = "4"           # 4: overlapping quotations rejected (#66)
    prompt_version = "quotes-2"
    max_output_tokens = 1500
    SUPPORTED = {"quote_type": ("direct", "indirect", "both"), "with_speaker": (True, False)}
    checks = ("direct quotations are the spans between matching quotation marks (found in code, marks excluded); "
              "the teacher decides only speech vs. title or term, and the speaker",
              "indirect quotations: citace verbatim in its sentence (or running past it), not starting with \"že\", "
              "not inside a direct quotation",
              "a speaker is verbatim in the quotation's sentence or the previous one, not inside a quotation; a "
              "speaker named elsewhere becomes null (catalogue convention, a diagnostic note)",
              "with quote_type=indirect, words in quotation marks are never indirect quotations",
              "records in text order; fields per with_speaker; types per quote_type")
    limitations = ("dialogue dashes of fiction are not recognized as direct speech",
                   "no judge pass and no NameTag check of speakers; whether a span is speech and the boundaries of "
                   "indirect quotations are the teacher's")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != QuotationPassage.name:
            from ..sample import SpecError
            raise SpecError(f"{task['id']}: {self.name} needs the {QuotationPassage.name} sampler")

    def prompt_template(self):
        return QUOTE_PROMPT + DIRECT_TASK + INDIRECT_TASK

    def request(self, inst):
        p, text = inst["parameters"], inst["input"]["text"]
        qt, spk = p.get("quote_type", "both"), p.get("with_speaker", True)
        sents, numbered = _numbered(text)
        qs = quoted_spans(text) if qt in ("direct", "both") else []
        quoted = ("Quoted spans:\n" + "\n".join(f"[Q{i}] {text[a:b]}" for i, (a, b) in enumerate(qs, 1)) + "\n"
                  if qs else "")
        if qt == "indirect" and quoted_spans(text):
            quoted = ("Words in quotation marks are direct quotations: do not list them (only indirect ones are "
                      "requested); \"direct\" stays an empty list.\n")
        sp = ' and its "mluvci"' if spk else ""
        tasks = []
        if qs:
            tasks.append(DIRECT_TASK.replace("{spk}", sp))
        if qt in ("indirect", "both"):
            tasks.append(INDIRECT_TASK.replace("{spk}", sp))
        if not tasks:
            tasks.append("- There is no quoted span; return empty lists.")
        js = '{"direct": [{"id": "Q1", "speech": true' + (', "mluvci": "..."' if spk else "") + '}], ' \
             '"indirect": [{"citace": "...", "sentence": 1' + (', "mluvci": "..."' if spk else "") + "}]}"
        prompt = fill(QUOTE_PROMPT, who=" and who said them" if spk else "", quoted=quoted, tasks="\n".join(tasks),
                      numbered=numbered, json=js)
        return _request(prompt, self.max_output_tokens, self.temperature)

    @staticmethod
    def _sentence_of(sents, pos):
        return next((k for k, (a, b) in enumerate(sents) if a <= pos < b), len(sents) - 1)

    def _speaker(self, text, sents, k, mluvci, quotes):
        """The verbatim speaker mention in sentence k or k-1 outside quotations, else None (the
        catalogue convention: a speaker named farther away is not attributed)."""
        a = sents[k - 1][0] if k > 0 else sents[k][0]
        b = sents[k][1]
        occ = [(a + x, a + y) for x, y in find(text[a:b], mluvci)]
        occ = [o for o in occ if not any(qa <= o[0] < qb for qa, qb in quotes)]
        if not occ:
            self.note("a speaker outside the quotation's sentence and the one before is set to null")
            return None
        return text[occ[-1][0]:occ[-1][1]]

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        p, text = inst["parameters"], inst["input"]["text"]
        qt, spk = p.get("quote_type", "both"), p.get("with_speaker", True)
        sents, _ = _numbered(text)
        marks = quoted_spans(text)
        qs = marks if qt in ("direct", "both") else []
        problems, rows = [], []
        need = (["direct"] if qs else []) + (["indirect"] if qt in ("indirect", "both") else [])
        missing = [k for k in need if k not in d]
        if missing:               # a missing list is a broken reply, not a no-answer example
            raise Reject(f"missing {', '.join(repr(k) for k in missing)} (use [] when there is nothing to list)")
        direct = (d.get("direct") or []) if qs else []
        indirect = d.get("indirect") or []
        if not isinstance(direct, list) or not isinstance(indirect, list):
            raise Reject('"direct" and "indirect" must be lists')
        seen = set()
        for e in direct:
            if not isinstance(e, dict) or not isinstance(e.get("id"), str) or not re.fullmatch(r"Q\d+", e["id"]) \
                    or not 1 <= int(e["id"][1:]) <= len(qs) or not isinstance(e.get("speech"), bool):
                problems.append(f"each direct entry needs an id Q1-Q{len(qs)} and a boolean speech: {e!r}")
                continue
            if e["id"] in seen:
                problems.append(f"{e['id']} listed twice")
                continue
            seen.add(e["id"])
            if not e["speech"]:
                continue
            a, b = qs[int(e["id"][1:]) - 1]
            try:
                who = _clean(e.get("mluvci")) if spk else None
            except Reject as ex:
                problems.append(str(ex))
                continue
            who = self._speaker(text, sents, self._sentence_of(sents, a), who, marks) if who else None
            rows.append((a, {"citace": text[a:b], "mluvci": who, "typ": "přímá"}, b))
        if qs and len(seen) != len(qs) and not problems:
            problems.append(f"decide every quoted span: missing {sorted(set(f'Q{i}' for i in range(1, len(qs) + 1)) - seen)}")
        if qt in ("indirect", "both"):
            for e in indirect:
                if not isinstance(e, dict) or not isinstance(e.get("sentence"), int) \
                        or not 1 <= e["sentence"] <= len(sents):
                    problems.append(f"each indirect quotation needs a citace and a sentence 1-{len(sents)}: {e!r}")
                    continue
                try:
                    cit = _clean(e.get("citace"))
                    who = _clean(e.get("mluvci")) if spk else None
                except Reject as ex:
                    problems.append(str(ex))
                    continue
                if not cit:
                    problems.append("an indirect quotation without citace")
                    continue
                if re.match(r"(?i)že\b", cit):
                    problems.append(f"citace {cit[:40]!r} starts with „že“ (give the clause without the conjunction)")
                    continue
                k = e["sentence"] - 1
                a0 = sents[k][0]
                b0 = sents[k + 1][1] if k + 1 < len(sents) else len(text)
                occ = [(a0 + x, a0 + y) for x, y in find(text[a0:b0], cit) if a0 + x < sents[k][1]]
                if not occ:
                    problems.append(f"citace {cit[:60]!r} is not copied exactly from sentence {k + 1}")
                    continue
                a, b = occ[0]
                if any(qa <= a < qb for qa, qb in marks):
                    problems.append(f"citace {cit[:40]!r} lies inside a quoted span: that is a direct quotation")
                    continue
                who = self._speaker(text, sents, k, who, marks) if who else None
                rows.append((a, {"citace": text[a:b], "mluvci": who, "typ": "nepřímá"}, b))
        if problems:
            raise Reject("; ".join(dict.fromkeys(problems)))
        rows.sort(key=lambda r: (r[0], r[2]))
        over = [(x[1]["citace"], y[1]["citace"]) for x, y in zip(rows, rows[1:]) if y[0] < x[2]]
        if over:            # one quotation listed twice in overlapping parts (#66): not two quotations
            raise Reject(f"overlapping quotations {over[0][0][:40]!r} / {over[0][1][:40]!r}: list each quotation once")
        recs = [r[1] for r in rows]
        if len({(r["citace"], r["typ"]) for r in recs}) != len(recs):
            raise Reject("a quotation is listed twice")
        fields = {"citace": {"type": "str", "verbatim": True}}
        if spk:
            fields["mluvci"] = {"type": "str", "verbatim": True}
        else:
            recs = [{k: v for k, v in r.items() if k != "mluvci"} for r in recs]
        fields["typ"] = {"type": "enum", "enum": ["přímá", "nepřímá"]}
        recs = [{k: r[k] for k in fields} for r in recs]
        return {"fields": fields, "records": recs}

    def validate(self, rec, target):
        text = rec["input"]["text"]
        qt = rec["parameters"].get("quote_type", "both")
        p = [f"citace {r['citace'][:40]!r} not in the text" for r in target["records"] if r["citace"] not in text]
        allowed = {"direct": {"přímá"}, "indirect": {"nepřímá"}, "both": {"přímá", "nepřímá"}}[qt]
        p += [f"type {r['typ']} not requested" for r in target["records"] if r["typ"] not in allowed]
        return p


SAMPLERS = [CorefPassage(), QuotationPassage()]
GENERATORS = [CorefTeacher, QuotationTeacher]
