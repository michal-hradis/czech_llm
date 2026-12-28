"""ext.ner scope variants that need a teacher judgement (#136 section 3a).

Two semantic variants of ext.ner whose target is not derivable from the plain NER annotation:

* roles: included (label_set subset [osoba]). A person span also covers the function, office,
  occupation or rank written directly next to the name: before it ("starosta Karel Dlouhý",
  "pražského arcibiskupa Miloslava Vlka") or as an apposition right after it ("Jan Novák, ředitel
  školy"); academic titles between them, and next to the name, are inside too (titles: included).
  Kinship ("syn"), courtesy words ("pan", "paní") and evaluative words ("slavný") are not roles.
* organizations: no_parties (label_set subset [organizace]). Organizations other than political
  parties and movements; a party mention (also an abbreviation, "ODS", "KSČ", or a historical
  party, "mladočeská strana") is left out.

One teacher call annotates the mentions of the one requested type with the judgement attached to
each mention (the role phrase and its side, or party yes/no/organ), using the ner_teacher's
sentence numbering, occurrence and anchoring rules (anchor.anchor_located). Offsets are computed in
code. Checks beyond the NER ones:

* roles: no courtesy word or saint's epithet in the role ("pan", "p.", "sv."); the role phrase must stand verbatim directly before the name (only whitespace and
  academic titles between) or directly after it behind a comma or dash; at most 10 words, at least
  one lower-case word, no sentence end inside, no other person mention inside; the extended spans
  of two mentions must not overlap.
* no_parties: a mention with the word "strana" (any form) or a well-known party abbreviation that
  the teacher labels as not a party is a Reject (a lexicon cross-check; the teacher's "yes" without
  a lexicon hit is accepted and noted). A mention labelled "organ" (a party's body, club or youth
  wing: "ÚV KSČ", "poslanecký klub ODS") makes the instance ambiguous for the request: Skip.

The record keeps the contrasting annotation in `target.components` (never rendered): the name-only
person spans (roles), or all organization spans and the party spans (no_parties). The export
projects the contrasting request on the same input from it (czech_gen.present.export
`project_scope_contrast`: roles excluded, organizations all), so the two requests give distinct
targets for the same text.

Sampler ner_scope_passage: generic_text, but in `hint_share` of the documents the passage is taken
around a lexical hint (a role noun before a capitalized word, or a party word), so that the
variant decides the answer in most instances; the rest are ordinary passages (scope drawn uniformly).
`scopes` ({no_parties: w, roles: w}) gives, in order, the probability that a hinted document is
taken for that scope: party hints are rare and role hints common, so e.g. {no_parties: 1.0,
roles: 0.1} balances them. An answer without any
role (or party) equals the plain NER answer; such instances are kept in `plain_keep` of the documents
(default 1.0) and skipped after the call otherwise.
"""

from __future__ import annotations

import re

from .. import units
from ..anchor import anchor_located
from ..answers import parse_json
from ..interfaces import GenericSampler, Reject, Skip, TeacherGenerator
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, NER_DEFS, SYSTEM_JSON, fill
from ..titles import title_extent

# ----------------------------------------------------------------------------- lexical hints

ROLE_STEMS = (
    "starost", "místostarost", "primátor", "hejtman", "ministr", "premiér", "prezident", "viceprezident",
    "předsed", "místopředsed", "ředitel", "náměst", "tajemník", "kancléř", "poslan", "senátor", "radní",
    "zastupitel", "purkmistr", "rychtář", "král", "královn", "císař", "kníže", "knížet", "vévod", "hrab",
    "papež", "biskup", "arcibiskup", "kardinál", "farář", "kaplan", "kněz", "děkan", "opat", "převor",
    "generál", "plukovník", "major", "kapitán", "poručík", "velitel", "maršál", "admirál", "rektor",
    "profesor", "učitel", "lékař", "advokát", "soudce", "prokurátor", "notář", "architekt", "inženýr",
    "spisovatel", "básník", "malíř", "sochař", "skladatel", "herec", "herečk", "zpěvák", "zpěvačk",
    "režisér", "trenér", "mluvčí", "šéf", "velvyslanec", "konzul", "guvernér", "správce", "úředník",
    "redaktor", "šéfredaktor", "editor", "vedoucí", "jednatel", "majitel", "zakladatel", "předák",
    "sekretář", "komisař", "četník", "strážmistr", "hajný", "lesník", "mlynář", "sládek", "kupec",
    "obchodník", "továrník", "statkář", "rolník", "kantor", "vikář", "superintendent", "místodržitel",
    "náčelník", "starší", "princ", "princezn", "markrabě", "lantkrabě", "historik", "filozof", "vědec",
    "novinář", "fotograf", "kameraman", "producent", "hráč", "útočník", "obránce", "brankář", "kouč",
)
ROLE_HINT = re.compile(r"(?<![\w])(?i:" + "|".join(ROLE_STEMS) + r")\w*(?:\s+[a-zěščřžýáíéůúňťóď]\w*){0,3}\s+"
                       r"(?:[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][a-záčďéěíňóřšťúůýž]+)")
PARTY_ABBREV = ("ODS", "ČSSD", "KSČM", "KSČ", "KDU-ČSL", "KDU- ČSL", "TOP 09", "SPD", "SPOZ", "KDS", "SPR-RSČ",
                "NSDAP", "LSNS", "ČSNS", "HZDS", "SDKÚ", "SDKÚ-DS", "OĽaNO", "ANO 2011", "US-DEU", "CDU", "CSU",
                "ÚSVIT", "Piráti", "Pirátů", "Pirátská strana")
_ABBR = "|".join(re.escape(a) for a in sorted(set(PARTY_ABBREV), key=len, reverse=True))
# "strana" in any case form as a word, or a party abbreviation as a whole mention
STRONG_PARTY = re.compile(r"(?i:(?<![\w])stran(?:a|y|ě|u|ou|ám|ách|ami|o)?(?![\w]))|^(?:" + _ABBR + r")$")
# a party in the text: an adjective + "strana" ("Komunistické strany"), "politická strana / hnutí", or an
# abbreviation ("strana" alone is mostly "side": "na straně")
PARTY_HINT = re.compile(r"(?i:(?<![\w])(?:politick\w+ (?:stran|hnut)|(?:sociáln|křesťansk|komunistick|demokratick|"
                        r"lidov|národn|agrárn|republikánsk|liberáln|konzervativn|socialistick|zelen|dělnick|pokrokov|"
                        r"radikáln|katolick|svobodn|občansk|pirátsk)\w* stran[aěuyo]\w*|stran[aěuy]\w* zelených|"
                        r"sociáln\w+ demokrac|hnutí ANO|mladočech|staročech|(?:mlado|staro)česk\w* stran))|(?<![\w])(?:" + _ABBR + r")(?![\w])")


def role_hints(text: str) -> list[int]:
    return [m.start() for m in ROLE_HINT.finditer(text)]


def party_hints(text: str) -> list[int]:
    return [m.start() for m in PARTY_HINT.finditer(text)]


HINTS = {"roles": role_hints, "no_parties": party_hints}
SCOPES = {"roles": "osoba", "no_parties": "organizace"}


def scope_of(params: dict) -> str | None:
    if params.get("roles") == "included":
        return "roles"
    if params.get("organizations") == "no_parties":
        return "no_parties"
    return None


class NerScopePassage(GenericSampler):
    """A passage (around a role or party hint in `hint_share` of the documents) with the scope
    variant drawn from `scopes`: roles (persons with their roles) or no_parties (organizations
    other than political parties)."""
    name = "ner_scope_passage"
    version = "1"

    def check_spec(self, task, spec):
        bad = set(spec.get("scopes") or {}) - set(SCOPES)
        if not spec.get("scopes") or bad:
            raise SpecError(f"{task['id']}: ner_scope_passage needs scopes within {sorted(SCOPES)}")

    def make(self, ctx, task, spec, doc, stratum):
        tid = task["id"]
        names, ws = zip(*spec["scopes"].items())
        hinted = ctx.u(tid, "hinted", doc["id"]) < spec.get("hint_share", 0.85)
        if hinted:
            # the first scope (in config order) whose hint the document has, accepted with its weight:
            # party hints are rare and role hints common, so the weights balance the two
            scope = pos = None
            for name, w in zip(names, ws):
                found = HINTS[name](doc["text"])
                if found and ctx.u(tid, "accept", name, doc["id"]) < w:
                    scope, pos = name, found
                    break
            if scope is None:
                return None
            at = pos[int(ctx.u(tid, "hint", doc["id"]) * len(pos))]
            span = units.take(spec["unit"], doc["text"], at / max(1, len(doc["text"])), tuple(spec["length_words"]))
            if span is None or not any(span[0] <= p < span[1] for p in pos):
                return None
        else:
            scope = ctx.rng(tid, "scope", doc["id"]).choices(names, [1] * len(names))[0]
            span = units.take(spec["unit"], doc["text"], ctx.u(tid, "pos", doc["id"]), tuple(spec["length_words"]))
            if span is None:
                return None
        text = doc["text"][span[0]:span[1]]
        if not ctx.text_ok(text, spec):
            return None
        fixed = {"label_set": "subset", "allow_nested": False}
        if scope == "roles":
            fixed.update(roles="included", titles="included", organizations="all")
        else:
            fixed.update(organizations="no_parties", roles="excluded", titles="excluded")
        params = ctx.parameters(task, spec, doc, **fixed)
        return make_instance(task_id=tid, parameters=params, input={"text": text, "label_set": SCOPES[scope]},
                             sources=[source_ref(doc, span, "main", "text")], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "hinted": hinted,
                                     "keep_plain": ctx.u(tid, "plain", doc["id"]) < spec.get("plain_keep", 1.0)},
                             derived=[{"field": "label_set", "kind": "given", "rule": "ner_scope"}])


# ----------------------------------------------------------------------------- teacher

SCOPE_PROMPT = """Annotate {what} in the Czech text below.

{definition}

Guidelines:
- Every mention exactly as written in the text: inflected form, original spelling, OCR errors included.
  Copy the characters exactly; do not normalize, translate or correct them.
- The text is split into numbered sentences; the numbers in brackets are not part of the text. List
  every occurrence separately, in the order of the text, with the number of its sentence. The same
  string occurring again as such a mention is listed again.
- If a string occurs more than once in one sentence, add "occurrence" to each listed one: 1 for its
  first occurrence in that sentence, 2 for the second, and so on.
- Give only the outermost mention: in "Univerzita Karlova v Praze" do not list a part separately.
{extra}
- If the text contains no such mention, return an empty list.

TEXT:
<<<
{numbered}
>>>

JSON: {schema}"""

ROLES_EXTRA = """- "text" is the person's name only, as for named-entity annotation: titles and functions ("Dr.",
  "starosta", "král") are NOT part of "text" unless they are part of the name ("Karel IV." is a name).
- "role": the person's function, office, position, occupation, rank or noble or church title written
  DIRECTLY next to this mention, copied exactly from the text, or null. Either directly before the
  name ("starosta Karel Dlouhý" -> "starosta"; "pražského arcibiskupa Miloslava Vlka" -> "pražského
  arcibiskupa"; "ministr zahraničí Jan Lipavský" -> "ministr zahraničí"), possibly with academic titles
  between ("ředitel Ing. Jan Novák" -> "ředitel"), or as an apposition right after the name behind a
  comma or dash ("Jan Novák, ředitel základní školy, řekl" -> "ředitel základní školy").
  "role_position": "before" or "after" (null when role is null).
- The role is the whole noun phrase of the function with its modifiers ("americký prezident",
  "předseda fondu"), but no verb, no relative clause, no conjunction joining another phrase.
- NOT roles: kinship ("syn", "bratr", "manželka"), courtesy words ("pan", "paní", "slečna", "p."),
  saints' and religious epithets ("sv.", "svatý", "blahoslavená"), nationality alone ("Puertoričan"),
  descriptions and evaluations ("slavný", "známý", "muž neobyčejné síly"), plural group words
  ("básníci", "irských mnichů" before names), verbs and anything not adjacent to the name. A role mentioned elsewhere in the text is not attached
  to this mention: each mention gets only the role written next to it."""
ORGS_EXTRA = """- "party": "yes" if the mention names a political party or political movement itself (also by its
  abbreviation or a short name, historical parties included: "ODS", "KSČ", "mladočeská strana",
  "sociální demokracie", "Piráti" as the party); "organ" if it names a body, club, committee,
  faction or youth wing of a party ("ÚV KSČ", "poslanecký klub ODS", "Výkonná rada ODS", "Mladí
  konzervativci"); "no" for every other organization (governments, parliaments, ministries,
  companies, unions, churches, clubs, newspapers, schools, international organizations)."""
SCOPE_SPEC = {
    "roles": {"what": "the persons", "type": "osoba",
              "schema": '{"persons": [{"text": "...", "sentence": 1, "role": "..." or null, '
                        '"role_position": "before" or "after" or null}]}',
              "extra": ROLES_EXTRA, "key": "persons"},
    "no_parties": {"what": "the organizations", "type": "organizace",
                   "schema": '{"organizations": [{"text": "...", "sentence": 1, "party": "yes" or "no" or "organ"}]}',
                   "extra": ORGS_EXTRA, "key": "organizations"},
}
MAX_ROLE_WORDS = 10
NOT_ROLE_WORDS = {"kolega", "kolegy", "kolegu", "kolegovi", "kolegou", "kolego", "kolegyně", "kolegyni", "kolegyní",
                  "předchůdce", "předchůdci", "nástupce", "nástupci", "pan", "pana", "panu", "panem", "pane", "paní", "slečna", "slečny", "slečně", "slečnu", "p.", "pí.",
                  "sl.", "sv.", "svatý", "svatého", "svatému", "svatým", "svatá", "svaté", "svatou", "blahoslavený",
                  "blahoslaveného", "blahoslavená", "blahoslavené", "blahoslavenou"}
_DASH = r"\s*(?:,|–|—|-)\s*"


def _ws(s: str) -> str:
    return r"\s+".join(re.escape(p) for p in s.split())


class NerScopeTeacher(TeacherGenerator):
    """ext.ner roles=included / organizations=no_parties: the mentions of the requested type with
    the role phrase or party judgement attached (one call), anchored and checked in code."""
    name = "ner_scope_teacher"
    version = "1"
    prompt_version = "ner-scope-1"
    max_output_tokens = 2000
    # label_set, allow_nested, roles, organizations and titles are fixed by the sampler per scope
    SUPPORTED = {"dedup": ("types", "occurrences")}
    checks = ("valid JSON; every listed mention found verbatim in its numbered sentence (the ner_teacher's anchoring "
              "and occurrence rules)",
              "roles: the role phrase stands verbatim directly before the name (only whitespace and academic titles "
              "between) or after it behind a comma or dash; <= 10 words, a lower-case word, no sentence end, no "
              "other person inside; extended spans do not overlap; the span covers the titles next to the name",
              "no_parties: a mention with the word 'strana' or a known party abbreviation labelled not a party is "
              "rejected; a party organ ('ÚV KSČ') makes the instance ambiguous (skipped)")
    diagnostics = ("roles whose words contain no known role stem; parties without a lexicon hit (notes)",)
    limitations = ("the role and party judgements are the teacher's (one call, no second annotator); recall of "
                   "mentions is not checked",
                   "a role written apart from the name (another clause, a later sentence) is not attached")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        if spec.get("sampler") != NerScopePassage.name:
            raise SpecError(f"{task['id']}: {self.name} needs the {NerScopePassage.name} sampler")

    def prompt_template(self):
        return SCOPE_PROMPT + repr(SCOPE_SPEC) + repr(NER_DEFS)

    def _scope(self, inst) -> str:
        s = scope_of(inst["parameters"])
        if s is None or inst["input"].get("label_set") != SCOPES[s]:
            raise Skip("not a roles=included or organizations=no_parties instance with its type")
        return s

    def request(self, inst):
        sc = SCOPE_SPEC[self._scope(inst)]
        text = inst["input"]["text"]
        numbered = "\n".join(f"[{i}] {text[a:b]}" for i, (a, b) in enumerate(units.sentence_spans(text), 1))
        prompt = fill(SCOPE_PROMPT, what=sc["what"], definition=f"{sc['type']}: {NER_DEFS[sc['type']]}",
                      extra=sc["extra"], numbered=numbered, schema=sc["schema"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        scope = self._scope(inst)
        sc = SCOPE_SPEC[scope]
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        items = d.get(sc["key"])
        if not isinstance(items, list):
            raise Reject(f'"{sc["key"]}" must be a list')
        text = inst["input"]["text"]
        sents = units.sentence_spans(text)
        mentions, bad = [], []
        for e in items:
            ok = isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip() \
                and isinstance(e.get("sentence"), int) and not isinstance(e.get("sentence"), bool) \
                and 1 <= e["sentence"] <= len(sents)
            if ok and scope == "roles":
                role = e.get("role")
                ok = role is None or (isinstance(role, str) and (not role.strip() or
                                                                  e.get("role_position") in ("before", "after")))
                lab = ("osoba", role.strip() if isinstance(role, str) and role.strip() else "",
                       e.get("role_position") if isinstance(role, str) and role.strip() else "")
            elif ok:
                ok = e.get("party") in ("yes", "no", "organ")
                lab = ("organizace", e.get("party"))
            if not ok:
                bad.append(e)
                continue
            mentions.append({"text": e["text"].strip(), "label": lab, "sentence": e["sentence"] - 1,
                             "occurrence": e.get("occurrence")})
        if bad:
            want = ('a role (string or null) and role_position "before"/"after" with a role' if scope == "roles"
                    else 'party "yes", "no" or "organ"')
            raise Reject(f"each mention needs a non-empty text, a sentence number 1-{len(sents)} and {want}: "
                         f"{bad[:3]!r}")
        spans = anchor_located(text, sents, mentions, allow_nested=False)
        self._keep_plain = (inst.get("strata") or {}).get("keep_plain", True)
        return self._roles(text, spans) if scope == "roles" else self._orgs(spans)

    # -- roles
    def _roles(self, text: str, spans: list[dict]) -> dict:
        names = [{"start": s["start"], "end": s["end"], "text": s["text"], "label": "osoba"} for s in spans]
        out, problems, roles = [], [], []
        for s, n in zip(spans, names):
            _, role, side = s["label"]
            a, b = title_extent(text, s["start"], s["end"])
            if role:
                bad = [w for w in re.findall(r"[\w.]+", role) if w.lower() in NOT_ROLE_WORDS]
                if bad:
                    problems.append(f"role {role!r} of {s['text']!r}: courtesy words and epithets ({bad[0]!r}) are not "
                                    "roles; give only the function, office, occupation or rank, or null")
                    continue
                if len(role.split()) > MAX_ROLE_WORDS or re.search(r"[.!?;]\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]", role):
                    problems.append(f"role {role!r} of {s['text']!r}: a role has at most {MAX_ROLE_WORDS} words "
                                    "and no sentence end")
                    continue
                if side == "before":
                    m = re.search(r"(?<![\w])" + _ws(role) + r"\s+$", text[max(0, a - 400):a])
                    if not m:
                        problems.append(f"role {role!r} does not stand directly before {text[a:b]!r} (only spaces "
                                        "and academic titles may be between them)")
                        continue
                    a = a - (len(text[max(0, a - 400):a]) - m.start())
                else:
                    m = re.match(_DASH + _ws(role) + r"(?![\w])", text[b:b + 400])
                    if not m:
                        problems.append(f"role {role!r} does not follow {text[a:b]!r} directly behind a comma or dash")
                        continue
                    b = b + m.end()
                # a role is a common noun phrase: a lower-case word, or one capitalized only because it
                # starts the sentence ("Starosta Jan Novák")
                lower = re.search(r"(?<![\w])[a-zěščřžýáíéůúňťóď]", role)
                starts = side == "before" and re.search(r"(?:^|[.!?:]\s+|\n\s*)$", text[:a])   # a: the role's start
                if not lower and not (starts and any(w.lower().startswith(ROLE_STEMS) for w in role.split())):
                    problems.append(f"role {role!r} of {s['text']!r} is not a common noun phrase (no lower-case word)")
                    continue
                roles.append(role)
                if not any(w.lower().startswith(ROLE_STEMS) for w in re.findall(r"\w+", role)):
                    self.note(f"diagnostic: role without a known role stem: {role!r}")
            out.append({"start": a, "end": b, "text": text[a:b], "label": "osoba"})
        if problems:
            raise Reject("; ".join(problems[:5]))
        for x in out:
            others = [n for n in names if x["start"] <= n["start"] and n["end"] <= x["end"]]
            if len(others) > 1:
                raise Reject(f"the role of one person covers another person: {x['text']!r}")
        out.sort(key=lambda x: (x["start"], -x["end"]))
        for p, q in zip(out, out[1:]):
            if q["start"] < p["end"]:
                raise Reject(f"two persons with their roles overlap: {p['text']!r} and {q['text']!r}")
        if not roles and not self._keep_plain:
            raise Skip("no role next to a person beyond plain_keep (the plain answer equals the ner_teacher's)")
        return {"spans": out, "label_set": ["osoba"],
                "components": {"names": names, "roles": len(roles)}}

    # -- organizations
    def _orgs(self, spans: list[dict]) -> dict:
        organ = [s["text"] for s in spans if s["label"][1] == "organ"]
        if organ:
            raise Skip(f"a party organ or club ({organ[0]!r}): whether it is a party is ambiguous for the request")
        missed = [s["text"] for s in spans if s["label"][1] == "no" and STRONG_PARTY.search(s["text"])]
        if missed:
            raise Reject(f"these name political parties (the word 'strana' or a party abbreviation); label them "
                         f"party \"yes\", or \"organ\" for a party body: {missed[:5]!r}")
        for s in spans:
            if s["label"][1] == "yes" and not STRONG_PARTY.search(s["text"]) and not PARTY_HINT.search(s["text"]):
                self.note(f"diagnostic: party without a lexicon hit: {s['text']!r}")
        plain = [{"start": s["start"], "end": s["end"], "text": s["text"], "label": "organizace"} for s in spans]
        keep = [x for x, s in zip(plain, spans) if s["label"][1] == "no"]
        parties = [x for x, s in zip(plain, spans) if s["label"][1] == "yes"]
        if not parties and not self._keep_plain:
            raise Skip("no party mentioned beyond plain_keep (the plain answer equals the ner_teacher's)")
        return {"spans": keep, "label_set": ["organizace"], "components": {"all": plain, "parties": parties}}

    def validate(self, rec, target):
        p = []
        text = rec["input"]["text"]
        for s in target["spans"]:
            if text[s["start"]:s["end"]] != s["text"] or s["text"] != s["text"].strip():
                p.append(f"span {s['text']!r} is not the source at its offsets")
        return p


SAMPLERS = [NerScopePassage()]
GENERATORS = [NerScopeTeacher]
