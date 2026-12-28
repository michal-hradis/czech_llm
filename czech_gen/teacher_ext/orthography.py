"""hist.orthography_normalize with a teacher (#34): historical spelling -> current spelling, word by
word, keeping the vocabulary, word forms and syntax of the period (unlike hist.modernize).

The teacher rewrites the passage in current spelling. The code aligns its words to the input
words (runs of up to three words for split and merged words) and takes the teacher's changes as
edits on the input, so the layout is the input's. Each edit is typed by `edit_type`: the old form
rewritten into the new one letter by letter (length marks, case, the spelling correspondences of
`CORRESPONDENCES`: w/v, g/j, j/í, au/ou, ss/š, ...) or by word separation. These classes are a
diagnostic approximation of Czech orthography, not an oracle: a change they do not cover is typed
`other` and never silently removed.

Gates are structural: words added or removed (other than split or merged), a rewritten run of
more than three words, a change across a line break. Individual edits are never dropped.

Two policies for `other` edits:
* `orthography_teacher` (general): they stay in the target, with a note "suspected lexical
  change" (a diagnostic, not a verdict: the classes are incomplete).
* `orthography_teacher_conservative` (the conservative route; the task was dropped from the
  production mix after the 1 % check, docs/production.md): an answer with `other` edits is
  retried with the edits listed as suspected changes of the word or its form; a record whose
  answer still has them when the attempts are used up (the config allows one retry) is rejected,
  i.e. excluded from the production set. Its answers stay in the ledger for inspection. Some
  excluded edits may be valid spellings the classes do not cover: the exclusion is a production
  data-quality choice, not a judgement on every edit.

Old spellings left in a bratrsky target (w, final -au, consonant + j, ss) are a diagnostic note,
since such strings also occur in names and foreign material.
"""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

from czech_bench.text import words

from ..answers import plain_text
from ..det.common import apply_edits, check_text_edit
from ..det.correction import _norm_token
from ..interfaces import GenericSampler, Reject, TeacherGenerator
from ..schema import make_instance
from ..teacher_tasks import SYSTEM, fill

EDIT_TYPES = {"graph", "digraph", "quantity", "capitalization", "word_separation", "other"}
# spelling correspondences between older and current Czech orthography (lower case, old -> current);
# besides these a letter may only get another length mark (_same_letter)
CORRESPONDENCES = [("w", "v"), ("g", "j"), ("j", "í"), ("j", "i"), ("j", "ý"), ("y", "j"), ("y", "i"), ("i", "y"),
                   ("au", "ou"), ("ss", "š"), ("ſſ", "š"), ("sſ", "š"), ("ſs", "š"), ("cž", "č"), ("rž", "ř"), ("ſ", "s"), ("ß", "ss"), ("cz", "č"), ("rz", "ř"), ("ie", "í"),
                   ("ie", "ě"), ("th", "t"), ("ph", "f"), ("s", "z"), ("z", "s"), ("c", "k"), ("qu", "kv"),
                   ("x", "ks"), ("=", "-"), ("nn", "n"), ("ll", "l"), ("tt", "t"), ("mm", "m"), ("ff", "f"),
                   ("pp", "p"), ("rr", "r")]
MAX_RUN = 3                 # an aligned run of split or merged words has at most this many words a side
BRATRSKY_RATE = 0.03
_OLD = re.compile(r"[wW]|au$|[bcdfhklmnprstvzčďňřšťž]j$|ss", re.I)


def old_spellings(text: str) -> list[str]:
    """Words still showing the older orthography: w, a final -au, -j for -í after a consonant, ss."""
    return [w for w in words(text) if _OLD.search(w)]        # share of words with w- or a final -au that marks the older orthography

ORTHOGRAPHY_EN = {
    "bratrsky": "The text is in the older Czech orthography (\"bratrský pravopis\", used until about 1849). "
                "Its letters map to current spelling as follows: w -> v (\"wěc\" -> \"věc\"), au -> ou "
                "(\"kterau\" -> \"kterou\"), g -> j (\"gak\" -> \"jak\"), j -> í (\"prawdiwj\" -> "
                "\"pravdiví\", \"tjm\" -> \"tím\"), consonantal y -> j (\"ney\" -> \"nej\", \"kraygem\" "
                "-> \"krajem\"), ss / ſſ -> š (\"wssecko\" -> \"všecko\", \"nasse\" -> \"naše\"), "
                "cž -> č, rž -> ř, ſ -> s, ľ -> l, ou or au at the start of a word -> ú (\"ouřad\", \"auřad\" -> \"úřad\"), "
                "final -sť -> -st (\"radosť\" -> \"radost\"), y after c, s, z -> i where current spelling has i (\"Otcy\" -> \"Otci\", \"pokusyla\" -> \"pokusila\", \"mezy\" -> \"mezi\"), the conjunction y -> i, = at a line end -> -. Apply them to every word.",
    "19th_century": "The text is in 19th-century Czech orthography (e.g. s/z in prefixes and loanwords "
                    "such as \"sjednati\", \"analysa\", \"these\"; ie, older length marks).",
    "early_20th_century": "The text is in early 20th-century Czech orthography (e.g. s for z in loanwords "
                          "such as \"filosofie\", \"analysa\", \"president\"; older length marks).",
}
ORTHO_PROMPT = """Rewrite the historical Czech text below in current Czech spelling (orthography).

{orthography}

Change only how the words are written: letters, digraphs, length marks, capital letters and word
separation, as current spelling rules require. Keep everything else exactly as it is:
- the words themselves and their period forms and endings ("jest", "býti", "kterýž", "onano",
  "pravíc", old case endings), even when they sound archaic: this is not modernization;
- the word order, the punctuation and the line breaks;
- names of persons and places in their period form, except for the spelling of letters
  (Holomauc -> Holomouc);
- errors of the text that are not spelling (misprints, OCR errors): leave them as they are.
If the text is already in current spelling, return it unchanged.

Answer with the rewritten text only, with the same lines: no title, label, note or comment.

TEXT:
<<<
{text}
>>>"""


LENGTH = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "úů", "y": "ý"}
OLD_PRINT = {"ľ": "l", "ṡ": "š", "ċ": "č", "ż": "ž", "ṙ": "ř", "ṅ": "ň", "ŕ": "ř"}


def _same_letter(a: str, b: str) -> bool:
    """The same letter, or another length mark of the same vowel (a/á, u/ú/ů, ...), or an old
    print letter and its current form (ľ/l, ṡ/š, ċ/č). Háčeks of consonants are letters, not
    length marks: r/ř is not a spelling variant."""
    if a == b or OLD_PRINT.get(a) == b:
        return True
    return any(a in v + k and b in v + k for k, v in LENGTH.items())


def _matches(s: str, i: int, pat: str) -> bool:
    """s[i:] starts with pat up to vowel length marks and old print letters."""
    seg = s[i:i + len(pat)]
    return len(seg) == len(pat) and all(_same_letter(x, y) for x, y in zip(seg, pat))


def _corresponds(o: str, r: str) -> tuple[bool, bool]:
    """(o can be rewritten into r letter by letter with length marks and the spelling
    correspondences, a correspondence of more than one letter was used). Lower-case input."""
    memo: dict = {}

    def go(i: int, j: int) -> tuple[bool, bool] | None:
        if (i, j) in memo:
            return memo[(i, j)]
        if i == len(o) and j == len(r):
            return (True, False)
        res = None
        if i < len(o) and j < len(r) and _same_letter(o[i], r[j]):
            sub = go(i + 1, j + 1)
            if sub:
                res = sub
        if res is None:
            for a, b in CORRESPONDENCES:
                if _matches(o, i, a) and _matches(r, j, b):
                    sub = go(i + len(a), j + len(b))
                    if sub:
                        res = (True, sub[1] or len(a) > 1 or len(b) > 1)
                        break
        memo[(i, j)] = res
        return res

    got = go(0, 0)
    return (True, got[1]) if got else (False, False)


def edit_type(o: str, r: str) -> str | None:
    """The orthographic class of a change, or None if it is not orthographic."""
    o, r = _norm_token(o), _norm_token(r)
    if " " in o or " " in r:
        if o.replace(" ", "") == r.replace(" ", "") or \
                _corresponds(o.replace(" ", "").lower(), r.replace(" ", "").lower())[0]:
            return "word_separation"
        return None
    if o == r:
        return None
    if o.lower() == r.lower():
        return "capitalization"
    ok, multi = _corresponds(o.lower(), r.lower())
    if not ok:
        return None
    lo, lr = o.lower(), r.lower()
    if len(lo) == len(lr) and all(a == b or (a not in OLD_PRINT and _same_letter(a, b)) for a, b in zip(lo, lr)):
        return "quantity"                                   # vowel length marks only
    return "digraph" if multi else "graph"


def _keep_punct(orig: str, rep: str) -> str:
    """The replacement with the input's leading and trailing punctuation (quote style kept)."""
    lead, trail = re.match(r"^\W*", orig).group(), re.search(r"\W*$", orig).group()
    core = re.sub(r"\W*$", "", re.sub(r"^\W*", "", rep))
    return lead + core + trail if core else rep


def _runs(a: list[str], b: list[str]) -> list[tuple[list[int], list[int]]]:
    """Aligned runs of differing words, ([input word indices], [output word indices]). A replaced
    word is a 1:1 run; an inserted or deleted word joins the adjacent run whose letters it splits
    or merges (`_joined_close`), else it is a run with an empty side (an added or removed word)."""
    ops = []
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            continue
        n, m = op.src_end - op.src_start, op.dest_end - op.dest_start
        for k in range(min(n, m)):
            ops.append(([op.src_start + k], [op.dest_start + k]))
        if n > m:
            ops += [([op.src_start + k], []) for k in range(m, n)]
        elif m > n:
            ops += [([], [op.dest_start + k]) for k in range(n, m)]
    out: list[tuple[list[int], list[int]]] = []
    for ii, jj in ops:
        if ii and jj:
            out.append((ii, jj))
            continue
        prev = out[-1] if out else None
        if prev and prev[0] and prev[1] and _adjacent(prev, (ii, jj)) and \
                _joined_close([a[i] for i in prev[0] + ii], [b[j] for j in prev[1] + jj]):
            out[-1] = (prev[0] + ii, prev[1] + jj)
            continue
        out.append((ii, jj))
    # an insertion or deletion before the run it belongs to
    merged: list[tuple[list[int], list[int]]] = []
    for run in out:
        prev = merged[-1] if merged else None
        if prev and not (prev[0] and prev[1]) and run[0] and run[1] and _adjacent(prev, run) and \
                _joined_close([a[i] for i in prev[0] + run[0]], [b[j] for j in prev[1] + run[1]]):
            merged[-1] = (prev[0] + run[0], prev[1] + run[1])
            continue
        merged.append(run)
    return merged


def _adjacent(x, y) -> bool:
    """Run y follows run x directly on the side(s) where both have words."""
    return all(not p or not q or q[0] == p[-1] + 1 for p, q in ((x[0], y[0]), (x[1], y[1])))


def _joined_close(o: list[str], r: list[str]) -> bool:
    """The runs spell the same letters up to word separation: the joined forms are equal, or an
    orthographic class covers them, or they differ in at most a third of the letters."""
    jo, jr = "".join(o).lower(), "".join(r).lower()
    if jo == jr or _corresponds(jo, jr)[0]:
        return True
    return Levenshtein.distance(jo, jr) <= max(1, len(jo) // 3)


def orthographic_edits(src: str, out: str) -> tuple[list[dict], list[tuple[str, str]], int]:
    """(edits on src, changes of no orthographic class (typed other), number of changes). Reject
    on added or removed words, a rewritten run, or a change across a line break."""
    st = [(m.start(), m.end()) for m in re.finditer(r"\S+", src)]
    a = [_norm_token(src[s:e]) for s, e in st]
    raw = out.split()
    b = [_norm_token(t) for t in raw]
    edits, other = [], []
    for ii, jj in _runs(a, b):
        if not ii or not jj:
            words_ = " ".join(b[j] for j in jj) if jj else " ".join(a[i] for i in ii)
            raise Reject(f"words were {'added' if jj else 'removed'} ({words_[:80]!r}); keep every word "
                         "(only split or join words where current spelling requires it)")
        if max(len(ii), len(jj)) > MAX_RUN:
            raise Reject("a run of words was rewritten; change only the spelling of single words")
        pairs = [(ii, jj)]
        for ii, jj in pairs:
            s, e = st[ii[0]][0], st[ii[-1]][1]
            if "\n" in src[s:e]:
                raise Reject(f"{src[s:e]!r} spans a line break; keep the line breaks and change words within lines")
            rep = _keep_punct(src[s:e], " ".join(raw[j] for j in jj))
            if rep == src[s:e]:
                continue                      # only the punctuation (e.g. "=" for "-") differed: kept
            typ = edit_type(src[s:e], rep)
            if typ is None:
                typ = "other"
                other.append((src[s:e], rep))
            edits.append({"original": src[s:e], "replacement": rep, "start": s, "end": e, "type": typ})
    return edits, other, len(edits)


def orthography_of(doc: dict, text: str) -> str:
    """bratrsky when the passage shows the older orthography (w-, -au), else by period."""
    ws = words(text)
    marked = sum(1 for w in ws if re.match(r"[wW]", w) or re.search(r"au$", w))
    if marked / max(1, len(ws)) >= BRATRSKY_RATE:
        return "bratrsky"
    return "early_20th_century" if doc.get("period") == "1900-1944" else "19th_century"


class OrthographyPassage(GenericSampler):
    """generic_text; `orthography` follows from the passage (older orthography marks, else the
    period). A spec that configures orthography takes only passages of the configured values."""
    name = "orthography_passage"
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        value = orthography_of(doc, inst["input"]["text"])
        conf = (spec.get("parameters") or {}).get("orthography")
        if conf is not None:
            allowed = list(conf["choice"]) if isinstance(conf, dict) and "choice" in conf else [conf]
            if value not in allowed:
                return None
        params = {**inst["parameters"], "orthography": value}
        return make_instance(task_id=task["id"], parameters=params, input=inst["input"], sources=inst["sources"],
                             sampler=self.info(), seed=ctx.seed, strata=stratum)


class OrthographyTeacher(TeacherGenerator):
    name = "orthography_teacher"
    version = "7"
    conservative = False       # the conservative subclass retries, then excludes, answers with other edits
    prompt_version = "ortho-3"
    max_output_tokens = 800
    SUPPORTED = {"keep_archaic_forms": (True,)}
    checks = ("the rewritten words aligned to the input words; added or removed words (other than a split "
              "or merged word), a rewritten run of more than 3 words or a change across a line break "
              "reject the answer",
              "edits typed graph / digraph / quantity / capitalization / word_separation, else other; the "
              "target is the input with the teacher's edits (layout kept)")
    diagnostics = ("edits of no orthographic class (`other`): a note 'suspected lexical change', not a gate",
                   "old spellings left in a bratrsky target (w, final -au, consonant + j, ss): notes, not gates")
    limitations = ("silver: the teacher's normalization; an old spelling it keeps stays in the target",
                   "an `other` edit may be a change of the word or its form (kept, with a note)",
                   "the orthographic classes are an approximation (diagnostic typing, not an oracle)",
                   "the orthography parameter is inferred from the passage (w- and -au marks) and its period",
                   "OCR inputs keep their recognition errors (the task normalizes spelling only)")

    def prompt_template(self):
        return ORTHO_PROMPT + repr(ORTHOGRAPHY_EN)

    def request(self, inst):
        text = inst["input"]["text"]
        orth = inst["parameters"].get("orthography", "19th_century")
        prompt = fill(ORTHO_PROMPT, orthography=ORTHOGRAPHY_EN[orth], text=text)
        return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "max_output_tokens": self.budget(len(words(text)), 3.0), "temperature": self.temperature}

    def parse(self, inst, output):
        out, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        src = inst["input"]["text"]
        edits, other, changed = orthographic_edits(src, out)
        if other:
            listed = ", ".join(f"{o!r} -> {r!r}" for o, r in other[:12])
            if self.conservative:
                raise Reject(f"suspected changes of the word or its form (not covered by the spelling "
                             f"correspondences), {len(other)} of {changed} changed words: {listed}")
            self.note(f"diagnostic: suspected lexical change: {listed}")
        target = {"text": apply_edits(src, edits), "edits": edits}
        left = old_spellings(target["text"])
        if left and inst["parameters"].get("orthography") == "bratrsky":
            self.note(f"diagnostic: old spellings left: {', '.join(left[:10])}")
        return target

    def feedback(self, problems):
        listed = "\n".join(f"- {p}" for p in problems)
        return ("Some of your changes may change more than the spelling:\n" + listed +
                "\n\nThese are suspected changes of the word or its form. The task preserves the original "
                "vocabulary and grammatical forms: the same words with the same endings, the same word order and "
                "punctuation; only the way each word is written changes (letters, digraphs, length marks, "
                "capitals, word separation). Check each change listed above: if it replaces the word or its form, "
                "write the original word with only its spelling updated where current orthography requires it "
                "(e.g. \"jest\" stays \"jest\", \"swýho\" becomes \"svýho\", not \"svého\"); if it is a "
                "spelling change only, you may keep it. Keep all your other changes. Answer with the whole "
                "rewritten text only.")

    def validate(self, rec, target):
        src = rec["input"]["text"]
        p = check_text_edit(src, target, EDIT_TYPES)
        for e in target["edits"]:
            typ = edit_type(" ".join(e["original"].split()), e["replacement"]) or "other"
            if typ != e.get("type"):
                p.append(f"edit {e['original']!r} -> {e['replacement']!r} is typed {e.get('type')}, not {typ}")
            if "\n" in e["original"]:
                p.append(f"edit {e['original']!r} crosses a line break")
            if typ == "other" and self.conservative:
                p.append(f"edit {e['original']!r} -> {e['replacement']!r} changes the word or its form")
        return p


class ConservativeOrthographyTeacher(OrthographyTeacher):
    """The conservative route: an answer with `other` edits is
    retried (once, with the config's max_attempts: 2) and the record excluded if they remain."""
    name = "orthography_teacher_conservative"
    conservative = True
    checks = OrthographyTeacher.checks + (
        "conservative: an answer with `other` edits (suspected lexical changes) is retried with feedback; a "
        "record whose last answer still has them is rejected (excluded from production, kept in the ledger)",)
    limitations = OrthographyTeacher.limitations + (
        "conservative: records keeping an `other` edit after the retry are excluded, including some valid "
        "spellings the classes do not cover; a retry may leave a word in its old spelling",)


# ----------------------------------------------------------------------------- strict route (#34 repair)

VOWELS = "aeiouyáéíóúůýě"
# per orthography: the only rewritings of an old letter sequence (lower case, old -> current), a
# whitelist of the historical spelling rules; every other letter must stay as it is, except
# ů for ú / ó inside a word (STRICT_LENGTH). A vowel length change, i / y, s / z (bratrsky),
# c / k, j / i or a doubled consonant is not orthographic here and is typed `other`.
# A rule "^ou" applies only at the start of a word, "sť$" only at its end.
STRICT_RULES = {
    "bratrsky": [("w", "v"), ("g", "j"), ("j", "í"), ("au", "ou"), ("ss", "š"), ("ſſ", "š"), ("sſ", "š"),
                 ("ſs", "š"), ("ſ", "s"), ("ß", "ss"), ("cž", "č"), ("rž", "ř"), ("ie", "í"), ("=", "-"),
                 ("^ou", "ú"), ("^au", "ú"), ("sť$", "st"), ("uw$", "ův"), ("uv$", "ův"), ("cy", "ci"), ("cý", "cí"), ("sy", "si"), ("sý", "sí"), ("zy", "zi"), ("zý", "zí"),
                 ("^y$", "i")]
                + [(v + "y", v + "j") for v in VOWELS if v != "y"],
    "19th_century": [("ſ", "s"), ("=", "-"), ("th", "t"), ("ph", "f")]
                    + [(a + "s" + b, a + "z" + b) for a in VOWELS for b in VOWELS],
}
STRICT_RULES["early_20th_century"] = STRICT_RULES["19th_century"]
STRICT_LENGTH = {("ú", "ů"), ("ó", "ů"), ("ů", "ů")}


def _strict_corresponds(o: str, r: str, rules: list[tuple[str, str]]) -> tuple[bool, bool]:
    """(o rewrites into r letter by letter with only the orthography's rules, a rule was used).
    Lower-case input; old print letters (ľ, ṡ, ...) map to their current forms."""
    memo: dict = {}

    def go(i: int, j: int):
        if (i, j) in memo:
            return memo[(i, j)]
        if i == len(o) and j == len(r):
            return (True, False)
        res = None
        if i < len(o) and j < len(r) and (o[i] == r[j] or OLD_PRINT.get(o[i]) == r[j] or
                                          ((o[i], r[j]) in STRICT_LENGTH and 0 < j)):
            sub = go(i + 1, j + 1)
            if sub:
                res = (True, sub[1] or o[i] != r[j])
        if res is None:
            for a, b in rules:
                if a[:1] == "^":
                    if i != 0 or j != 0:
                        continue
                    a = a[1:]
                if a[-1:] == "$":
                    a, b = a[:-1], b
                    if i + len(a) != len(o) or j + len(b) != len(r):
                        continue
                if o.startswith(a, i) and r.startswith(b, j):
                    sub = go(i + len(a), j + len(b))
                    if sub:
                        res = (True, True)
                        break
        memo[(i, j)] = res
        return res

    got = go(0, 0)
    return (True, got[1]) if got else (False, False)


def strict_edit_type(o: str, r: str, orthography: str) -> str | None:
    """The orthographic class of a change under the orthography's whitelist (STRICT_RULES), or None."""
    rules = STRICT_RULES.get(orthography, STRICT_RULES["19th_century"])
    o, r = _norm_token(o), _norm_token(r)
    if " " in o or " " in r:
        jo, jr = o.replace(" ", ""), r.replace(" ", "")
        if jo.lower() == jr.lower() or _strict_corresponds(jo.lower(), jr.lower(), rules)[0]:
            return "word_separation"
        return None
    if o == r:
        return None
    if o.lower() == r.lower():
        return "capitalization"
    if o[:1].isupper() != r[:1].isupper() and o[1:].lower() == r[1:].lower():
        return "capitalization"
    ok, _ = _strict_corresponds(o.lower(), r.lower(), rules)
    if not ok:
        return None
    lo, lr = o.lower(), r.lower()
    if len(lo) == len(lr) and all(a == b or (a, b) in STRICT_LENGTH for a, b in zip(lo, lr)):
        return "quantity"
    return "digraph" if any(len(a.strip("^$")) > 1 or len(b) > 1 for a, b in rules
                            if a.strip("^$") in lo and b in lr) else "graph"


_LEFT = re.compile(r"[wſ]|au$|[aeouáéíóúůý]y$")
_LEX = None                 # the lexicon of left_unnormalized (MorfFlex; tests set a synthetic one)


def _lexicon():
    """MorfFlex (standard forms only, see lexres.STANDARD_VARIANTS), or None when not installed."""
    from .. import lexres
    if _LEX is not None:
        return _LEX
    if not lexres.morfflex_available():
        return None
    try:
        return lexres.morfflex()
    except ImportError:                    # the dictionary without ufal.morphodita (extra "morph")
        return None


def _standard(lex, w: str) -> bool:
    from ..lexres import STANDARD_VARIANTS, VAR
    return any(t[VAR] in STANDARD_VARIANTS for _, t in lex.analyze(w))


def rule_rewrites(w: str, rules: list[tuple[str, str]], cap: int = 64) -> set[str]:
    """Spellings of w with any of the rules applied at any of its positions (a bounded set)."""
    out = {w}
    for i in range(len(w)):
        new = set()
        for c in out:
            for a, b in rules:
                a0 = a.strip("^$")
                if (a[:1] == "^" and i) or (a[-1:] == "$" and i + len(a0) != len(c)):
                    continue
                if c.startswith(a0, i):
                    new.add(c[:i] + b + c[i + len(a0):])
        out |= new
        if len(out) > cap:
            break
    out.discard(w)
    return out


def left_old(text: str) -> list[str]:
    """Lower-case words of a bratrsky target that still show the old spelling (w, ſ, final -au,
    vowel + final y); capitalized words (names, possibly foreign) are not counted."""
    return [w for w in words(text) if w[:1].islower() and _LEFT.search(w)]


# bratrský spellings that are current words with another meaning: in a bratrský passage they are
# the old spelling (gest = jest, not "gesto"; gen = jen)
BRATRSKY_HOMOGRAPHS = {"gest": "jest", "gen": "jen", "Gest": "Jest", "Gen": "Jen"}


def left_unnormalized(text: str, orthography: str = "bratrsky") -> list[str] | None:
    """Words of a target that the lexicon does not know as standard forms while one of their
    rewrites by the orthography's rules is a known form (any variant) (geho -> jeho, gj -> jí, nenj -> není, Čtwrtek ->
    Čtvrtek; a capitalized word counts when its rewrite is a known form in either case), and the
    bratrský homographs (gest, gen): the teacher left them in the old spelling. None when no
    lexicon is installed (check not made)."""
    lex = _lexicon()
    if lex is None:
        return None
    rules = STRICT_RULES.get(orthography, STRICT_RULES["19th_century"])
    out = []
    for w in dict.fromkeys(words(text)):
        if orthography == "bratrsky" and w in BRATRSKY_HOMOGRAPHS:
            out.append(w)
            continue
        if len(w) < 2 or not w[:1].isalpha() or _standard(lex, w) or (w[:1].isupper() and _standard(lex, w.lower())):
            continue
        cands = rule_rewrites(w.lower(), rules)
        if w[:1].isupper():
            cands |= {c[:1].upper() + c[1:] for c in cands}
        if any(lex.analyze(c) for c in cands):        # any variant: pohnauti -> pohnouti (an archaic form)
            out.append(w)
    return out


class StrictOrthographyTeacher(ConservativeOrthographyTeacher):
    """The strict route (#34 repair of the route dropped after the 1 % check, docs/production.md):
    every change must be explained letter by letter by the whitelist of historical spelling rules of
    the passage's orthography (STRICT_RULES; character-level alignment by dynamic programming),
    otherwise it is `other`: retried with the changes listed, then the record is excluded. In a
    bratrsky passage a lower-case word still in the old spelling (w, ſ, final -au, vowel + y) is
    a gate too (incomplete normalization)."""
    name = "orthography_teacher_strict"
    version = "2"
    checks = ConservativeOrthographyTeacher.checks + (
        "strict: each change explained by the orthography's whitelist of rules (bratrsky: w>v, g>j, j>í, au>ou, "
        "ss/ſſ>š, ſ>s, cž>č, rž>ř, ie>í, vowel+y>vowel+j; 19th / early 20th century: intervocalic s>z, th>t, "
        "ph>f, ſ>s); ů for ú/ó inside a word is the only length change; anything else is retried, then excluded",
        "strict bratrsky: lower-case words left in the old spelling (w, ſ, final -au, vowel + y) are retried, "
        "then excluded",
        "strict bratrsky: lower-case words that MorfFlex does not know as standard forms while a rewrite by the "
        "rules is one (geho -> jeho, nenj -> není) are left in the old spelling: retried, then excluded")
    limitations = ConservativeOrthographyTeacher.limitations + (
        "strict: valid normalizations outside the whitelist (vowel length in loanwords: analysa > analýza; "
        "i/y after c, s, z) exclude the record; quality over coverage",)

    def parse(self, inst, output):
        out, notes = plain_text(output, source=inst["input"]["text"])
        for n in notes:
            self.note(n)
        src = inst["input"]["text"]
        orth = inst["parameters"].get("orthography", "19th_century")
        edits, _other, changed = orthographic_edits(src, out)
        bad = []
        for e in edits:
            typ = strict_edit_type(e["original"], e["replacement"], orth)
            e["type"] = typ or "other"
            if typ is None:
                bad.append((e["original"], e["replacement"]))
        problems = []
        if bad:
            listed = ", ".join(f"{o!r} -> {r!r}" for o, r in bad[:12])
            problems.append(f"suspected changes of the word or its form (not covered by the spelling rules of "
                            f"this orthography), {len(bad)} of {changed} changed words: {listed}")
        target = {"text": apply_edits(src, edits), "edits": edits}
        if orth == "bratrsky":
            left = list(dict.fromkeys(left_old(target["text"]) + (left_unnormalized(target["text"], orth) or [])))
            if left:
                problems.append(f"words still in the old spelling: {', '.join(left[:12])}")
        if problems:
            raise Reject("; ".join(problems))
        return target

    def feedback(self, problems):
        return super().feedback(problems) + (
            " Also make sure that every word in the old spelling is rewritten (w -> v, au -> ou, g -> j, j -> í, "
            "ſ -> s ...), names included, but only the spelling.")

    def validate(self, rec, target):
        src = rec["input"]["text"]
        orth = rec["parameters"].get("orthography", "19th_century")
        p = check_text_edit(src, target, EDIT_TYPES)
        for e in target["edits"]:
            typ = strict_edit_type(" ".join(e["original"].split()), e["replacement"], orth)
            if typ is None:
                p.append(f"edit {e['original']!r} -> {e['replacement']!r} is not covered by the spelling rules")
            elif typ != e.get("type"):
                p.append(f"edit {e['original']!r} -> {e['replacement']!r} is typed {e.get('type')}, not {typ}")
            if "\n" in e["original"]:
                p.append(f"edit {e['original']!r} crosses a line break")
        if orth == "bratrsky" and left_old(target["text"]):
            p.append("words left in the old spelling")
        return p


SAMPLERS = [OrthographyPassage()]
GENERATORS = [OrthographyTeacher, ConservativeOrthographyTeacher, StrictOrthographyTeacher]
