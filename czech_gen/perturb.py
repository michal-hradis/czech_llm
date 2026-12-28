"""Controlled perturbations of canonical targets and rendered answers (#36, shared with #28/#35).

A perturbation makes a *known* error: it is chosen on a canonical target (or on a rendered
answer, for format errors), recorded, and applied deterministically. Callers render the correct
and the perturbed target with the same renderer, so the error is exactly the difference between
the two answers, and `localize` turns that difference into typed error records anchored in the
flawed answer.

    ops = content_ops(ttype, target, ctx, rng, allowed)  # candidate content errors, in random order
    flawed = apply_ops(ttype, target, [op1, op2], ctx)
    fmts = format_ops(rendering, output, rng, bare)  # output-level format errors
    out = apply_format(text, fmt)
    errs = localize(correct, flawed_text, [(typ, single_flawed_text), ...])

Which op kinds may be used is the caller's decision, per task (`allowed`; see
czech_gen/evaluation/responses.py POLICY): a synthetic difference is not by itself an error, e.g.
dropping an item from an "at most N" list or swapping two sentences whose order is not unique.
The choosers themselves only refuse what is never an error for the target type (a same-grade
swap in a ranking, a swap in a non-unique order, a drop from a non-exhaustive list).

An op is a plain dict ({"kind", "typ", key fields}); keys are canonical ids, span offsets or
token indices, never list positions, so several ops chosen on the same target commute.

Error types (ERROR_TYPES, Czech, used as the `typ` enum of eval.response_errors):
    chybějící údaj       an item, label, span, boundary or field the answer should contain
    nadbytečný údaj      an item, span or boundary that does not belong in the answer
    chybná hodnota       a wrong label, value, number, lemma, tag or span boundary
    chybné pořadí        items in the wrong order
    chybný identifikátor a wrong item identifier
    chybný formát        the answer does not follow the requested output format
    neopravená chyba     a correction task: an error of the input left uncorrected
    nežádoucí změna      a correction task: a correct part of the input changed

Text-level helpers (`change_number`, `mutate_word`, `numbers`) are usable on their own, e.g. for
claim perturbations or the #28 deterministic tasks.
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

ERROR_TYPES = ["chybějící údaj", "nadbytečný údaj", "chybná hodnota", "chybné pořadí", "chybný identifikátor",
               "chybný formát", "neopravená chyba", "nežádoucí změna"]
MISSING, EXTRA, VALUE, ORDER, IDENT, FORMAT, UNFIXED, CHANGED = ERROR_TYPES

UPOS = ["NOUN", "PROPN", "ADJ", "PRON", "DET", "NUM", "VERB", "AUX", "ADV", "ADP", "CCONJ", "SCONJ", "PART",
        "INTJ"]
CONFUSABLE_UPOS = {"NOUN": ["PROPN", "ADJ"], "PROPN": ["NOUN"], "ADJ": ["NOUN", "DET", "ADV"], "DET": ["PRON", "ADJ"],
                   "PRON": ["DET"], "VERB": ["AUX", "NOUN"], "AUX": ["VERB"], "ADV": ["ADJ", "PART", "SCONJ"],
                   "ADP": ["ADV", "SCONJ"], "CCONJ": ["SCONJ", "PART"], "SCONJ": ["CCONJ", "ADV"],
                   "PART": ["ADV", "CCONJ"], "NUM": ["ADJ", "NOUN"], "INTJ": ["PART"]}
WORD_RE = re.compile(r"\w+", re.UNICODE)
DIACRITIC_SWAPS = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ů": "u", "ý": "y", "č": "c", "ď": "d",
                   "ě": "e", "ň": "n", "ř": "r", "š": "s", "ť": "t", "ž": "z"}
ADD_DIACRITIC = {"a": "á", "e": "é", "i": "í", "u": "ů", "y": "ý", "c": "č", "r": "ř", "s": "š", "z": "ž"}
PREAMBLES = ["Zde je odpověď:", "Odpověď:", "Výsledek:", "Jasně, tady je výsledek:"]
EPILOGUES = ["Doufám, že to pomůže.", "Pokud budete potřebovat něco dalšího, dejte vědět.",
             "(Výsledek je třeba ještě zkontrolovat.)"]


@dataclass
class Ctx:
    """What a perturbation may look at besides the target: the input text, the input items (in
    the id space of the target), the task's label set and its parameters, and the task's policy:
    `ordinal_gap` (labels: a wrong label is at least this many places from the correct one in
    the ordered label set), `grade_gap` (ranking: swapped passages differ by at least this many
    grades), `unique_order` (ordering: the order is the only correct one, so a swap is an
    error), `exhaustive` (text_list: every item is required, so a missing item is an error)."""
    source: str | None = None
    items: dict | None = None
    label_set: list | None = None
    params: dict = field(default_factory=dict)
    ordinal_gap: int = 1
    grade_gap: int = 1
    unique_order: bool = False
    exhaustive: bool = False


# ----------------------------------------------------------------------------- text helpers

def numbers(text: str) -> list[tuple[int, int]]:
    """Digit groups as (start, end)."""
    return [m.span() for m in re.finditer(r"\d+", text)]


LATEST_YEAR = 2026           # a changed year never passes this (nor the original, if later)


def change_number(value: str, rng: random.Random, avoid: str = "") -> str:
    """Another digit group of the same width that does not occur in `avoid` (e.g. the source),
    so the changed number is unsupported by it. A year (4 digits, 1000-2100) moves by a few years
    or a decade and stays a possible year: in 1000-max(year, LATEST_YEAR) (#66: a multiplied 1648
    gave 2472 or 824)."""
    year = len(value) == 4 and 1000 <= int(value) <= 2100
    for _ in range(20):
        if year:
            new = str(int(value) + rng.choice([-10, -3, -2, -1, 1, 2, 3, 10]))
            if not 1000 <= int(new) <= max(int(value), LATEST_YEAR):
                continue
        elif len(value) == 1:
            new = str(rng.choice([d for d in range(2, 10) if str(d) != value]))
        else:
            n = int(value)
            new = str(max(1, n + rng.choice([-1, 1]) * max(1, round(n * rng.choice([0.1, 0.2, 0.5])))))
        new = new.zfill(len(value)) if value.startswith("0") else new
        if new != value and not re.search(rf"(?<!\d){re.escape(new)}(?!\d)", avoid):
            return new
    return ""


def mutate_word(word: str, rng: random.Random) -> str:
    """A misspelling of a word (a diacritic removed or added, or a doubled letter): an error
    that a correct answer never contains."""
    cands = []
    for i, ch in enumerate(word):
        low = ch.lower()
        if low in DIACRITIC_SWAPS:
            rep = DIACRITIC_SWAPS[low]
            cands.append(word[:i] + (rep.upper() if ch.isupper() else rep) + word[i + 1:])
        elif low in ADD_DIACRITIC and i > 0:
            rep = ADD_DIACRITIC[low]
            cands.append(word[:i] + rep + word[i + 1:])
    if len(word) > 3:
        i = rng.randrange(1, len(word) - 1)
        if word[i].isalpha():
            cands.append(word[:i] + word[i] + word[i:])
    cands = [c for c in cands if c != word]
    return rng.choice(cands) if cands else ""


# ----------------------------------------------------------------------------- content ops

def content_ops(ttype: str, target: dict, ctx: Ctx, rng: random.Random,
                allowed: set[str] | None = None) -> list[dict]:
    """Candidate content errors for a target, shuffled, of the op kinds in `allowed` (None: all).
    Each op is applicable on its own; ops on different keys can be combined (`compatible`). A
    target the chooser cannot read (a missing field) gives no ops."""
    fn = _CHOOSERS.get(ttype)
    if fn is None or allowed is not None and not allowed:
        return []
    try:
        ops = fn(target, ctx, rng)
    except (KeyError, TypeError, ValueError, IndexError):
        return []
    ops = [op for op in ops if allowed is None or op["kind"] in allowed]
    rng.shuffle(ops)
    return ops


def compatible(ops: list[dict]) -> bool:
    keys = [k for op in ops for k in op.get("keys", [])]
    return len(keys) == len(set(keys))


def apply_ops(ttype: str, target: dict, ops: list[dict], ctx: Ctx) -> dict:
    t = copy.deepcopy(target)
    if ttype == "text_edit":                  # edits are re-applied once, in order
        for op in ops:
            _edit_op(t, op)
        from .det.common import apply_edits
        t["text"] = apply_edits(ctx.source or "", sorted(t.get("edits") or [], key=lambda e: e["start"]))
        return t
    if ttype == "text":                       # position-based: right to left
        for op in sorted(ops, key=lambda o: -o["start"]):
            t["text"] = t["text"][:op["start"]] + op["new"] + t["text"][op["end"]:]
        return t
    for op in ops:
        _APPLIERS[ttype](t, op, ctx)
    return t


def _pick(rng, seq, k=1):
    seq = list(seq)
    return rng.sample(seq, min(k, len(seq)))


# labels
def _wrong_labels(ls, cur, gap):
    """Labels other than the single current one, at least `gap` places from it (ordered sets)."""
    if len(cur) != 1 or cur[0] not in ls:
        return []                           # multi-label: replacing them is several errors at once
    i = ls.index(cur[0])
    return [x for j, x in enumerate(ls) if abs(j - i) >= gap]


def _labels_choose(t, ctx, rng):
    ls = list(t.get("label_set") or ctx.label_set or [])
    ops = []
    if t.get("per_item"):
        for iid in _pick(rng, t["per_item"], 3):
            others = _wrong_labels(ls, t["per_item"][iid], ctx.ordinal_gap)
            if others:
                ops.append({"kind": "relabel", "typ": VALUE, "item": iid, "label": rng.choice(others), "keys": [iid]})
    elif t.get("labels"):
        others = _wrong_labels(ls, t["labels"], ctx.ordinal_gap)
        if others:
            ops.append({"kind": "relabel", "typ": VALUE, "label": rng.choice(others), "keys": ["labels"]})
    return ops


def _labels_apply(t, op, ctx):
    if "item" in op:
        t["per_item"][op["item"]] = [op["label"]]
    else:
        t["labels"] = [op["label"]]


# ordering
def _ordering_choose(t, ctx, rng):
    order = t["order"]
    ops = []
    if len(order) >= 2 and ctx.unique_order:          # else another order may be as good
        i = rng.randrange(len(order) - 1)
        j = i + 1 if rng.random() < 0.6 else rng.randrange(len(order))
        if j != i:
            a, b = order[i], order[j]
            ops.append({"kind": "swap", "typ": ORDER, "a": a, "b": b, "keys": [a, b]})
    if len(order) >= 3:
        x = rng.choice(order)
        ops.append({"kind": "drop", "typ": MISSING, "id": x, "keys": [x]})
    return ops


def _ordering_apply(t, op, ctx):
    o = t["order"]
    if op["kind"] == "swap":
        i, j = o.index(op["a"]), o.index(op["b"])
        o[i], o[j] = o[j], o[i]
    else:
        o.remove(op["id"])


# ranking: only swaps of passages with different grades (same-grade order is a valid alternative)
def _ranking_choose(t, ctx, rng):
    r, g = t["ranked"], t.get("grades") or {}
    pairs = [(a, b) for i, a in enumerate(r) for b in r[i + 1:]
             if a in g and b in g and abs(g[a] - g[b]) >= max(1, ctx.grade_gap)]
    if not pairs:
        return []
    a, b = rng.choice(pairs)
    return [{"kind": "swap", "typ": ORDER, "a": a, "b": b, "keys": [a, b]}]


def _ranking_apply(t, op, ctx):
    r = t["ranked"]
    i, j = r.index(op["a"]), r.index(op["b"])
    r[i], r[j] = r[j], r[i]


# item selection
def _selection_choose(t, ctx, rng):
    sel = t.get("selected") or []
    items = list(ctx.items or [])
    ops = []
    if sel and items:
        others = [x for x in items if x not in sel]
        if others:
            ops.append({"kind": "wrong_id", "typ": IDENT, "old": sel[0], "new": rng.choice(others), "keys": ["sel"]})
    if not sel and items:
        ops.append({"kind": "spurious", "typ": EXTRA, "new": rng.choice(items), "keys": ["sel"]})
    return ops


def _selection_apply(t, op, ctx):
    if op["kind"] == "wrong_id":
        t["selected"] = [op["new"] if x == op["old"] else x for x in t["selected"]]
    else:
        t["selected"] = [op["new"]]


# spans
def _span_key(s):
    return f"span:{s.get('source_id')}:{s['start']}:{s['end']}"


def _spans_choose(t, ctx, rng):
    """A wrong label or a span cut short. No dropped or added spans: span annotations are rarely
    exhaustive, so a missing or an extra span is not a known error."""
    spans = t.get("spans") or []
    src = ctx.source or ""
    ls = t.get("label_set") if isinstance(t.get("label_set"), list) else None
    ops = []
    for s in _pick(rng, spans, 2):
        if ls and len(ls) > 1 and s.get("label") in ls:
            ops.append({"kind": "relabel", "typ": VALUE, "span": _span_key(s),
                        "label": rng.choice([x for x in ls if x != s["label"]]), "keys": [_span_key(s)]})
        words = [m for m in WORD_RE.finditer(src[s["start"]:s["end"]])]
        if len(words) >= 2:
            end = s["start"] + words[-2].end()
            ops.append({"kind": "truncate", "typ": VALUE, "span": _span_key(s), "end": end, "keys": [_span_key(s)]})
    return ops


def _spans_apply(t, op, ctx):
    spans = t["spans"]
    i = next(k for k, s in enumerate(spans) if _span_key(s) == op["span"])
    if op["kind"] == "relabel":
        spans[i] = {**spans[i], "label": op["label"]}
    else:
        s = spans[i]
        spans[i] = {**s, "end": op["end"], **({"text": (ctx.source or "")[s["start"]:op["end"]]} if "text" in s else {})}


# text_edit
def _text_edit_choose(t, ctx, rng):
    src = ctx.source or ""
    edits = t.get("edits")
    if edits is None:
        return []
    ops = []
    for e in _pick(rng, edits, 2):
        ops.append({"kind": "revert", "typ": UNFIXED, "start": e["start"], "keys": [f"e{e['start']}"]})
        bad = mutate_word(e["replacement"], rng) if e["replacement"] else ""
        if bad and bad != e.get("original", src[e["start"]:e["end"]]):
            ops.append({"kind": "wrong", "typ": VALUE, "start": e["start"], "new": bad, "keys": [f"e{e['start']}"]})
    covered = [(e["start"], e["end"]) for e in edits]
    free = [m for m in WORD_RE.finditer(src) if len(m.group()) >= 3 and not m.group().isdigit()
            and not any(a - 2 <= m.start() <= b + 1 or a - 1 <= m.end() <= b + 2 for a, b in covered)]
    for m in _pick(rng, free, 2):
        bad = mutate_word(m.group(), rng)
        if bad:
            ops.append({"kind": "spurious", "typ": CHANGED, "start": m.start(), "end": m.end(), "new": bad,
                        "original": m.group(),
                        "keys": [f"w{m.start()}"]})
    return ops


def _edit_op(t, op):
    edits = t["edits"]
    if op["kind"] == "spurious":
        edits.append({"original": op["original"], "replacement": op["new"], "start": op["start"], "end": op["end"]})
        edits.sort(key=lambda e: e["start"])
        return
    i = next(k for k, e in enumerate(edits) if e["start"] == op["start"])
    if op["kind"] == "revert":
        edits.pop(i)
    else:
        edits[i] = {**edits[i], "replacement": op["new"]}


# token annotation
def _tokens_choose(t, ctx, rng):
    toks = t["tokens"]
    idx = t.get("selected") or [i for i, x in enumerate(toks) if x.get("upos") != "PUNCT"]
    ops = []
    for i in _pick(rng, idx, 2):
        tok = toks[i]
        if tok.get("lemma"):
            new = tok["form"].lower() if tok["lemma"] != tok["form"].lower() else mutate_word(tok["lemma"], rng)
            if new and new != tok["lemma"]:
                ops.append({"kind": "lemma", "typ": VALUE, "i": i, "new": new, "keys": [f"t{i}l"]})
        if tok.get("upos") in CONFUSABLE_UPOS:
            ops.append({"kind": "upos", "typ": VALUE, "i": i, "new": rng.choice(CONFUSABLE_UPOS[tok["upos"]]),
                        "keys": [f"t{i}u"]})
        for k, v in (tok.get("feats") or {}).items():
            alts = [x for x in FEATURE_VALUES.get(k, []) if x != v]
            if alts:
                ops.append({"kind": "feat", "typ": VALUE, "i": i, "feat": k, "new": rng.choice(alts),
                            "keys": [f"t{i}f{k}"]})
    return ops


FEATURE_VALUES = {"Case": ["Nom", "Gen", "Dat", "Acc", "Voc", "Loc", "Ins"], "Number": ["Sing", "Plur"],
                  "Gender": ["Masc", "Fem", "Neut"], "Animacy": ["Anim", "Inan"], "Person": ["1", "2", "3"],
                  "Tense": ["Past", "Pres", "Fut"], "Aspect": ["Perf", "Imp"], "Mood": ["Ind", "Imp", "Cnd"],
                  "Voice": ["Act", "Pass"], "Degree": ["Pos", "Cmp", "Sup"], "Polarity": ["Pos", "Neg"]}


def _tokens_apply(t, op, ctx):
    tok = dict(t["tokens"][op["i"]])
    if op["kind"] == "lemma":
        tok["lemma"] = op["new"]
    elif op["kind"] == "upos":
        tok["upos"] = op["new"]
    else:
        tok["feats"] = {**(tok.get("feats") or {}), op["feat"]: op["new"]}
    t["tokens"][op["i"]] = tok


# text list
def _text_list_choose(t, ctx, rng):
    items = t["items"]
    ops = []
    if len(items) >= 2 and ctx.exhaustive:             # an "at most N" list may leave items out
        x = rng.choice(items)
        ops.append({"kind": "drop", "typ": MISSING, "item": x, "keys": [f"item:{x}"]})
    if items:
        x = rng.choice(items)
        ops.append({"kind": "duplicate", "typ": EXTRA, "item": x, "keys": [f"item:{x}"]})
    return ops


def _text_list_apply(t, op, ctx):
    if op["kind"] == "drop":
        t["items"].remove(op["item"])
    else:
        i = t["items"].index(op["item"])
        t["items"].insert(i + 1, op["item"])


# free text: a number of the source changed into one the source does not support
def _text_choose(t, ctx, rng):
    src, txt = ctx.source or "", t["text"]
    ops = []
    for a, b in numbers(txt):
        v = txt[a:b]
        if not re.search(rf"(?<!\d){v}(?!\d)", src):
            continue                            # only numbers the source states
        if (a == 0 or txt[a - 1] == "\n") and txt[b:b + 1] == ":":
            continue                            # not "1:" gap labels
        new = change_number(v, rng, avoid=src)
        if new:
            ops.append({"kind": "number", "typ": VALUE, "start": a, "end": b, "new": new, "keys": [f"n{a}"]})
    return _pick(rng, ops, 3)


# segmentation: a boundary removed or added
def _segmentation_choose(t, ctx, rng):
    segs = t.get("segments")
    if not segs:
        return []
    ops = []
    if len(segs) >= 2:
        i = rng.randrange(len(segs) - 1)
        ops.append({"kind": "merge", "typ": MISSING, "i": i, "keys": [f"s{i}", f"s{i + 1}"]})
    long = [i for i, s in enumerate(segs) if len(s.split()) >= 6]
    if long:
        i = rng.choice(long)
        ws = [m.start() for m in re.finditer(r" ", segs[i])][1:-1]
        if ws:
            ops.append({"kind": "split", "typ": EXTRA, "i": i, "at": rng.choice(ws), "keys": [f"s{i}"]})
    return ops


def _segmentation_apply(t, op, ctx):
    segs = t["segments"]
    if op["kind"] == "merge":
        t["_merges"] = t.get("_merges", []) + [op["i"]]
    else:
        t["_splits"] = t.get("_splits", []) + [(op["i"], op["at"])]
    # rebuild from the original segments with all recorded changes (ops commute)
    orig = t.setdefault("_orig", list(segs))
    pieces = []
    for i, s in enumerate(orig):
        cut = [at for j, at in t.get("_splits", []) if j == i]
        if cut:
            pieces.append([s[:cut[0]], s[cut[0] + 1:]])
        else:
            pieces.append([s])
    out = []
    for i, ps in enumerate(pieces):
        if out and (i - 1) in t.get("_merges", []):
            out[-1] = out[-1] + " " + ps[0]
            out.extend(ps[1:])
        else:
            out.extend(ps)
    t["segments"] = out


_CHOOSERS = {"labels": _labels_choose, "ordering": _ordering_choose, "ranking": _ranking_choose,
             "item_selection": _selection_choose, "spans": _spans_choose, "text_edit": _text_edit_choose,
             "token_annotation": _tokens_choose, "text_list": _text_list_choose, "text": _text_choose,
             "segmentation": _segmentation_choose}
_APPLIERS = {"labels": _labels_apply, "ordering": _ordering_apply, "ranking": _ranking_apply,
             "item_selection": _selection_apply, "spans": _spans_apply, "token_annotation": _tokens_apply,
             "text_list": _text_list_apply, "segmentation": _segmentation_apply}


def clean(target: dict) -> dict:
    """The target without the working fields of the appliers."""
    return {k: v for k, v in target.items() if not k.startswith("_")}


# ----------------------------------------------------------------------------- format ops

JSON_RENDERINGS = {"json", "json_ids", "json_array", "json_records", "json_offsets", "json_tokens", "json_wrapper",
                   "edit_json", "json_segments", "json_pairs", "json_object"}


# A format clause that explicitly asks for the answer alone: commentary around the answer breaks
# it. Only the selected format clause is read (not the core, where "vyber pouze osoby" restricts
# the content, not the output), and only these explicit wordings count.
BARE_RE = re.compile(r"nic (jiného|dalšího)|bez (komentář|vysvětlen)|"
                     r"^(Odpověz|Napiš|Vrať|Vypiš)( mi)? (pouze|jen|jenom|výhradně) "
                     r"(objektem|polem|identifikátor|názvem|označením|výsledek|výsledný|požadovan|zvolenou|"
                     r"pořadím|čísl|text)", re.I)


def bare_clause(clause: str | None) -> bool:
    """The format clause explicitly requires the answer without any other text."""
    return bool(clause and BARE_RE.search(clause.strip()))


def format_ops(rendering: str, output: str, rng: random.Random, bare: bool) -> list[dict]:
    """Output-level format errors: an unclosed JSON structure (JSON renderings), and only when
    `bare` (the selected format clause explicitly asks for the answer alone, `bare_clause`) a
    preamble or closing commentary."""
    ops = []
    if rendering in JSON_RENDERINGS and output.rstrip()[-1:] in "]}":
        ops.append({"kind": "unclosed", "typ": FORMAT})
    if bare:
        ops.append({"kind": "preamble", "typ": FORMAT, "text": rng.choice(PREAMBLES)})
        ops.append({"kind": "epilogue", "typ": FORMAT, "text": rng.choice(EPILOGUES)})
    rng.shuffle(ops)
    return ops


def apply_format(output: str, op: dict) -> str:
    return format_error(output, op)[0]


def format_error(output: str, op: dict) -> tuple[str, dict]:
    """The answer with a format error and its error record (as `localize` gives them)."""
    if op["kind"] == "unclosed":
        o = output.rstrip()
        rec = {"start": len(o) - 1, "end": len(o) - 1, "replacement": output[len(o) - 1:],
               "uryvek": None, "spravne": o[-1]}
        return o[:-1], {"typ": FORMAT, **rec}
    if op["kind"] == "preamble":
        add = f"{op['text']}\n"
        return add + output, {"typ": FORMAT, "start": 0, "end": len(add), "replacement": "",
                              "uryvek": op["text"], "spravne": None}
    add = f"\n\n{op['text']}"
    return output + add, {"typ": FORMAT, "start": len(output), "end": len(output) + len(add), "replacement": "",
                          "uryvek": op["text"], "spravne": None}


def with_format_error(output: str, errors: list[dict], op: dict) -> tuple[str, list[dict]]:
    """A format error added to an answer whose (content) errors are known: the error records
    shifted to the new answer, plus the format error. Raises Unlocalizable when it touches one."""
    new, rec = format_error(output, op)
    shift = rec["end"] - rec["start"] - len(rec["replacement"]) if op["kind"] == "preamble" else 0
    out = []
    for e in errors:
        e = {**e, "start": e["start"] + shift, "end": e["end"] + shift}
        lo, hi = max(e["start"], rec["start"]), min(e["end"], rec["end"])
        if lo < hi or (lo == hi and (e["start"] == e["end"] or rec["start"] == rec["end"])):
            raise Unlocalizable("the format error touches another error")
        out.append(e)
    out.append(rec)
    out.sort(key=lambda r: (r["uryvek"] is None, r["start"]))
    return new, out


# ----------------------------------------------------------------------------- localization

TOKEN_RE = re.compile(r"\w+|\s+|[^\w\s]", re.UNICODE)
TRIM = " \t\n,;"


def _tokens(s: str) -> list[tuple[int, int]]:
    return [m.span() for m in TOKEN_RE.finditer(s)]


def hunks(a: str, b: str) -> list[tuple[int, int, int, int]]:
    """Differing regions as (a_start, a_end, b_start, b_end), on word/punctuation tokens."""
    ta, tb = _tokens(a), _tokens(b)
    sa, sb = [a[x:y] for x, y in ta], [b[x:y] for x, y in tb]
    out = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        a0 = ta[i1][0] if i1 < len(ta) else len(a)
        a1 = ta[i2 - 1][1] if i2 > i1 else a0
        b0 = tb[j1][0] if j1 < len(tb) else len(b)
        b1 = tb[j2 - 1][1] if j2 > j1 else b0
        out.append((a0, a1, b0, b1))
    return out


def _span_of(hs):
    return (min(h[0] for h in hs), max(h[1] for h in hs), min(h[2] for h in hs), max(h[3] for h in hs))


class Unlocalizable(ValueError):
    """The errors cannot be told apart in the flawed answer (overlapping changes)."""


WHOLE_KINDS = {"drop"}      # ops that remove a whole item: the error has no place in the answer
JSON_TRIM = TRIM + '"[]{}'


def localize(correct: str, flawed: str, singles: list[tuple]) -> list[dict]:
    """Error records of a flawed answer: one per perturbation, in answer order (errors without a
    place in the answer, i.e. missing items, last).

    `singles`: (typ, answer with only this perturbation[, whole]) per perturbation; it tells which
    differing regions belong to which perturbation. `whole`: the op removed a whole item (the
    error has no place in the answer); otherwise a deletion is widened to its neighbouring
    words, so the record says where something is missing. Each record:
        typ, start, end       the region of the flawed answer (start == end: nothing there)
        replacement           what the correct answer has instead (apply to flawed -> correct)
        uryvek                the flawed region trimmed (null if empty), verbatim in the answer
        spravne               the correct text trimmed (null if empty)
    The region is widened to a whole JSON object or line when its text is not unique in the
    answer (a duplicated item may stay non-unique). Raises Unlocalizable if two perturbations
    touch the same region or a region is unexplained."""
    own, exact = [], []
    for typ, single, *rest in singles:
        hs = hunks(correct, single)
        if not hs:
            raise Unlocalizable(f"a {typ} perturbation does not change the answer")
        a0, a1, _, _ = _span_of(hs)
        own.append((typ, a0, a1, bool(rest and rest[0])))
        exact.append({(h[0], h[1], single[h[2]:h[3]]) for h in hs})
    groups: dict[int, list] = {}
    for h in hunks(correct, flawed):
        # the perturbation that makes exactly this change, else the one whose region it lies in
        owners = [k for k in range(len(own)) if (h[0], h[1], flawed[h[2]:h[3]]) in exact[k]]
        if len(owners) != 1:
            owners = [k for k, (_, a0, a1, _) in enumerate(own) if a0 < h[1] and h[0] < a1 or a0 < h[0] < a1]
        if len(owners) != 1:
            owners = [k for k, (_, a0, a1, _) in enumerate(own) if a0 <= h[1] and h[0] <= a1]
        if len(owners) != 1:
            raise Unlocalizable(f"a changed region has {len(owners)} perturbations")
        groups.setdefault(owners[0], []).append(h)
    if len(groups) != len(own):
        raise Unlocalizable("a perturbation is not visible in the combined answer")
    spans = sorted((_span_of(hs), k) for k, hs in groups.items())
    for (x, _), (y, _) in zip(spans, spans[1:]):
        if y[2] <= x[3]:
            raise Unlocalizable("two errors touch")
    json_like = flawed.lstrip()[:1] in "[{" or correct.lstrip()[:1] in "[{"
    trim = JSON_TRIM if json_like else TRIM
    out = []
    for (a0, a1, b0, b1), k in spans:
        typ, _, _, whole = own[k]
        if not flawed[b0:b1].strip(TRIM) and not whole and typ != FORMAT:     # nothing (or only spaces) there
            a0, a1, b0, b1 = _neighbours(correct, flawed, a0, a1, b0, b1)
        (a0, a1, b0, b1), widened = _unique(correct, flawed, a0, a1, b0, b1, trim)
        t = TRIM if widened else trim      # a whole JSON object or line keeps its brackets
        uryvek = _trim(flawed[b0:b1], t)
        spravne = _trim(correct[a0:a1], t)
        if uryvek is None and spravne is None:
            raise Unlocalizable("an error without text")
        out.append({"typ": typ, "start": b0, "end": b1, "replacement": correct[a0:a1],
                    "uryvek": uryvek, "spravne": spravne})
    out.sort(key=lambda r: r["start"])
    for x, y in zip(out, out[1:]):
        if y["start"] < x["end"] or (y["start"] == x["end"] and (x["start"] == x["end"] or y["start"] == y["end"])):
            raise Unlocalizable("widened errors overlap")
    out.sort(key=lambda r: (r["uryvek"] is None, r["start"]))
    return out


def _trim(text: str, chars: str) -> str | None:
    t = text.strip(chars)
    if not t:
        t = text.strip(TRIM)            # e.g. a missing "]": keep the bracket
    return t or None


def _neighbours(correct, flawed, a0, a1, b0, b1):
    """Widen an empty region by the word before and the word after it (same context on both
    sides), within the line."""
    for _ in range(2):                  # whitespace, then the word
        m = re.search(r"(\w+|[^\w\s]|[ \t]+)$", flawed[:b0])
        if m and correct[:a0].endswith(m.group()):
            b0 -= len(m.group())
            a0 -= len(m.group())
        m = re.match(r"(\w+|[^\w\s]|[ \t]+)", flawed[b1:])
        if m and correct[a1:].startswith(m.group()):
            b1 += len(m.group())
            a1 += len(m.group())
    return a0, a1, b0, b1


def _unique(correct, flawed, a0, a1, b0, b1, trim):
    """A region whose trimmed text occurs more than once in the answer, widened (with the same
    context on the correct side) to its enclosing JSON object or its line, whichever makes it
    unique; else left as it is."""
    u = _trim(flawed[b0:b1], trim)
    if u is None or flawed.count(u) == 1:
        return (a0, a1, b0, b1), False
    cands = []
    lo, hi = flawed.rfind("{", 0, b0 + 1), flawed.find("}", b1)
    if lo >= 0 and hi >= 0 and "}" not in flawed[lo + 1:b0] and "{" not in flawed[b1:hi]:
        cands.append((lo, hi + 1))
    ls = flawed.rfind("\n", 0, b0) + 1
    le = flawed.find("\n", b1)
    cands.append((ls, len(flawed) if le < 0 else le))
    for x0, x1 in cands:
        da, db = b0 - x0, x1 - b1
        if a0 - da < 0 or correct[a0 - da:a0] != flawed[x0:b0] or correct[a1:a1 + db] != flawed[b1:x1]:
            continue
        t = _trim(flawed[x0:x1], TRIM)
        if t and flawed.count(t) == 1:
            return (a0 - da, a1 + db, x0, x1), True
    return (a0, a1, b0, b1), False


def undo(flawed: str, errors: list[dict]) -> str:
    """The correct answer: every error region replaced by its correct text."""
    out, cur = [], 0
    for e in sorted(errors, key=lambda e: (e["start"], e["end"])):
        if e["start"] < cur:
            raise ValueError("overlapping error regions")
        out.append(flawed[cur:e["start"]])
        out.append(e["replacement"])
        cur = e["end"]
    out.append(flawed[cur:])
    return "".join(out)
