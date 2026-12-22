"""hist.orthography_normalize with a teacher (#34): historical spelling -> current spelling, word by
word, keeping the vocabulary, word forms and syntax of the period (unlike hist.modernize).

The teacher rewrites the passage in current spelling. The code aligns its words to the input
words and keeps a changed word only if the change is orthographic: the old form can be rewritten
into the new one letter by letter, each letter kept, given another length mark or case, or
replaced by a known spelling correspondence (w/v, g/j, j/í, y/j, au/ou, ss/š, ie/í, ſ/s, ß/ss,
cz/č, rz/ř, th/t, ph/f, s/z, c/k, = /-, doubled consonants; `CORRESPONDENCES`), or the forms
differ only in word separation. A change that is not orthographic (another word or word form, "jest" -> "je",
a corrected OCR error, changed punctuation) is dropped: the target keeps the input word there, as
the task requires. The target is the input with the kept edits, so the layout is the input's.
Every edit is typed (graph, digraph, quantity, capitalization, word_separation).

A passage whose answer adds or removes words, or whose changes are mostly not orthographic, is
rejected (with the reason, for the retry).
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

EDIT_TYPES = {"graph", "digraph", "quantity", "capitalization", "word_separation"}
# spelling correspondences between older and current Czech orthography (lower case, old -> current);
# besides these a letter may only get another length mark (_same_letter)
CORRESPONDENCES = [("w", "v"), ("g", "j"), ("j", "í"), ("j", "i"), ("j", "ý"), ("y", "j"), ("y", "i"), ("i", "y"),
                   ("au", "ou"), ("ss", "š"), ("ſſ", "š"), ("sſ", "š"), ("ſs", "š"), ("cž", "č"), ("rž", "ř"), ("ſ", "s"), ("ß", "ss"), ("cz", "č"), ("rz", "ř"), ("ie", "í"),
                   ("ie", "ě"), ("th", "t"), ("ph", "f"), ("s", "z"), ("z", "s"), ("c", "k"), ("qu", "kv"),
                   ("x", "ks"), ("=", "-"), ("nn", "n"), ("ll", "l"), ("tt", "t"), ("mm", "m"), ("ff", "f"),
                   ("pp", "p"), ("rr", "r")]
MAX_DROPPED = 0.25          # changed words that are not orthographic, at most this share of the changes
BRATRSKY_RATE = 0.03
MAX_LEFT = 2                # old spellings left in a bratrsky target (names such as Wagner pass):
LEFT_SHARE = 0.02           # at most max(2, 2 % of the words)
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
                "cž -> č, rž -> ř, ſ -> s, ľ -> l, = at a line end -> -. Apply them to every word.",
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


def orthographic_edits(src: str, out: str) -> tuple[list[dict], list[tuple[str, str]], int]:
    """(kept edits on src, dropped non-orthographic changes, number of changed words). Reject on
    added or removed words."""
    st = [(m.start(), m.end()) for m in re.finditer(r"\S+", src)]
    a = [_norm_token(src[s:e]) for s, e in st]
    raw = out.split()
    b = [_norm_token(t) for t in raw]
    edits, dropped, changed = [], [], 0
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            continue
        i1, i2, j1, j2 = op.src_start, op.src_end, op.dest_start, op.dest_end
        if op.tag in ("insert", "delete"):
            raise Reject(f"words were {'added' if op.tag == 'insert' else 'removed'} "
                         f"({' '.join((b[j1:j2] if op.tag == 'insert' else a[i1:i2]))[:80]!r}); keep every word")
        if i2 - i1 == j2 - j1:
            pairs = [([i], [j]) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif max(i2 - i1, j2 - j1) <= 2:
            pairs = [(list(range(i1, i2)), list(range(j1, j2)))]
        else:
            raise Reject("a run of words was rewritten; change only the spelling of single words")
        for ii, jj in pairs:
            o = " ".join(a[i] for i in ii)
            r = " ".join(b[j] for j in jj)
            changed += 1
            typ = edit_type(o, r)
            if typ is None:
                dropped.append((o, r))
                continue
            s, e = st[ii[0]][0], st[ii[-1]][1]
            if "\n" in src[s:e]:
                dropped.append((o, r))
                continue
            rep = _keep_punct(src[s:e], " ".join(raw[j] for j in jj))
            if rep == src[s:e]:
                continue                      # only the punctuation (e.g. "=" for "-") differed: kept
            typ = edit_type(src[s:e], rep)
            if typ is None:
                dropped.append((o, r))
                continue
            edits.append({"original": src[s:e], "replacement": rep, "start": s, "end": e, "type": typ})
    return edits, dropped, changed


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
    version = "4"
    prompt_version = "ortho-2"
    max_output_tokens = 800
    SUPPORTED = {"keep_archaic_forms": (True,)}
    checks = ("the rewritten words aligned to the input words; added or removed words, or a rewritten run "
              "of words, reject the answer",
              "a change is kept only if it is orthographic (letter by letter: length marks, case and the "
              "known spelling correspondences; or word separation); other changes are dropped (the input word stays)",
              "more than 25 % of the changes not orthographic rejects the answer",
              "bratrsky: more than max(2, 2 % of the words) still in the old spelling (w, final -au, consonant + j, ss) "
              "reject the answer",
              "edits typed graph / digraph / quantity / capitalization / word_separation; the target is the "
              "input with the kept edits (layout kept)")
    diagnostics = ("dropped non-orthographic changes; old spellings left within the allowance (notes, not gates)",)
    limitations = ("the orthography parameter is inferred from the passage (w- and -au marks) and its period",
                   "recall is the teacher's: an old spelling the teacher keeps stays in the target",
                   "the correspondences accept any change they cover, e.g. a changed vowel length "
                   "that is a different word form (rare)",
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
        edits, dropped, changed = orthographic_edits(src, out)
        if changed and len(dropped) > MAX_DROPPED * changed:
            listed = ", ".join(f"{o!r} -> {r!r}" for o, r in dropped[:8])
            raise Reject(f"{len(dropped)} of {changed} changed words are not spelling changes ({listed}); "
                         "change only how words are written, never the words or their forms")
        if dropped:
            self.note("dropped non-orthographic changes: " + ", ".join(f"{o}->{r}" for o, r in dropped[:10]))
        target = {"text": apply_edits(src, edits), "edits": edits}
        if inst["parameters"].get("orthography") == "bratrsky":
            left = old_spellings(target["text"])
            if len(left) > max(MAX_LEFT, round(LEFT_SHARE * len(words(src)))):
                raise Reject(f"these words are still in the old spelling: {', '.join(left[:12])}; write them in "
                             "current spelling too (change only the letters, keep the word and its form)")
            if left:
                self.note(f"diagnostic: old spellings left: {', '.join(left[:10])}")
        return target

    def validate(self, rec, target):
        src = rec["input"]["text"]
        p = check_text_edit(src, target, EDIT_TYPES)
        for e in target["edits"]:
            if edit_type(" ".join(e["original"].split()), e["replacement"]) != e.get("type"):
                p.append(f"edit {e['original']!r} -> {e['replacement']!r} is not an orthographic {e.get('type')} edit")
        return p


SAMPLERS = [OrthographyPassage()]
GENERATORS = [OrthographyTeacher]
