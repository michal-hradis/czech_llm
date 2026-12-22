"""Exact text-version comparison with known changes (#28): ext.text_diff.

Two versions of one passage: the original (whitespace normalized) and a revised version made by
recorded changes of words or sentences (the `text_version` transform, czech_gen.layout):
deletions, insertions, replacements and moves. Inserted and replacing material comes from
elsewhere in the same document, so it is real text of the same style; the changes are exact
textual differences, not claims about meaning (factual differences are sem.version_diff).

The target is the list of changes. It is the construction, and it is also what a plain diff of
the two unit sequences finds (difflib, a deletion and an insertion of the same units = a move):
a plan whose diff differs (an ambiguous change) gives no instance, so the answer is the minimal
diff and not a guess about which edit was made.
"""

from __future__ import annotations

import re

from czech_bench.text import looks_clean

from .. import units
from ..interfaces import LocalGenerator, Reject
from ..layout import apply_version_ops, diff_changes, version_units
from ..schema import make_instance, source_ref
from ..transforms import apply as apply_transform
from .common import DetSampler, apply_edits, clean_kind, rechecked

CHANGE_TYPES = ("delete", "insert", "replace", "move")
_WORD = re.compile(r"^[^\W\d_]{3,}$")
_FOREIGN = {"the", "and", "with", "from", "that", "this", "have", "were", "which", "when", "der", "die", "das",
            "und", "mit", "von", "für", "nicht", "eine", "einer", "des", "les", "une", "pour", "dans"}
MAX_SENTENCE_WORDS = 40
_CORE = re.compile(r"^(\W*)([^\W\d_]+)(\W*)$")


def planned_changes(us: list[str], ops: list) -> list[tuple]:
    """The changes of a plan in the form of diff_changes, in original order."""
    out = []
    for op in sorted(ops, key=lambda o: o[1]):
        kind, i = op[0], op[1]
        if kind == "delete":
            out.append((i, ("delete", " ".join(us[i:i + op[2]]))))
        elif kind == "replace":
            out.append((i, ("replace", " ".join(us[i:i + op[2]]), " ".join(op[3]))))
        elif kind == "insert":
            out.append((i, ("insert", " ".join(op[2]))))
        elif kind == "move":
            out.append((i, ("move", " ".join(us[i:i + op[2]]))))
    return [c for _i, c in out]


def version_edits(us: list[str], ops: list) -> list[dict]:
    """text_edit edits of the plan on the normalized original (units joined by single spaces):
    {start, end, replacement, type}; a move is a deletion and an insertion, both typed move."""
    starts, pos = [], 0
    for u in us:
        starts.append(pos)
        pos += len(u) + 1
    total = max(pos - 1, 0)

    def ins(p, new, typ):
        if p == len(us):
            return {"start": total, "end": total, "replacement": " " + " ".join(new), "type": typ}
        return {"start": starts[p], "end": starts[p], "replacement": " ".join(new) + " ", "type": typ}

    def dele(i, n, typ):
        a, b = starts[i], starts[i + n - 1] + len(us[i + n - 1])
        if i + n < len(us):
            b += 1                       # with the following space
        elif i > 0:
            a -= 1                       # at the end: with the preceding space
        return {"start": a, "end": b, "replacement": "", "type": typ}

    out = []
    for op in ops:
        kind, i = op[0], op[1]
        if kind == "delete":
            out.append(dele(i, op[2], "delete"))
        elif kind == "replace":
            a = starts[i]
            out.append({"start": a, "end": starts[i + op[2] - 1] + len(us[i + op[2] - 1]),
                        "replacement": " ".join(op[3]), "type": "replace"})
        elif kind == "insert":
            out.append(ins(i, op[2], "insert"))
        elif kind == "move":
            out.append(dele(i, op[2], "move"))
            out.append(ins(op[3], us[i:i + op[2]], "move"))
    norm = " ".join(us)
    out = [{"start": e["start"], "end": e["end"], "original": norm[e["start"]:e["end"]],
            "replacement": e["replacement"], "type": e["type"]} for e in out]
    return sorted(out, key=lambda e: (e["start"], e["end"]))


def _material_ok(w: str, lex: set[str] | None) -> bool:
    """A word that may be inserted or put in place of another: letters only, 4+ characters, a
    word form of the pool lexicon (when given), not a common foreign function word."""
    return bool(_WORD.match(w)) and len(w) >= 4 and w.lower() not in _FOREIGN and (lex is None or w.lower() in lex)


def prose_like(text: str) -> bool:
    """Running sentences, not a list of links or names: 2+ sentences of at most
    MAX_SENTENCE_WORDS words, the text ending like a sentence."""
    sents = units.sentence_spans(text)
    return len(sents) >= 2 and text.rstrip()[-1:] in ".!?…“\"" and \
        all(len(text[a:b].split()) <= MAX_SENTENCE_WORDS for a, b in sents)


def _plan(us: list[str], n: int, unit: str, pool_units: list[str], rng, lex: set[str] | None = None) -> list | None:
    """n changes at random, non-adjacent positions; material from pool_units (units of the
    document outside the passage)."""
    if not pool_units:
        return None
    ops, used = [], set()

    def free(lo, hi):
        return all(k not in used for k in range(lo, hi))

    for _ in range(n):
        for _try in range(30):
            kind = CHANGE_TYPES[int(rng.random() * len(CHANGE_TYPES))]
            span = 1 if unit == "sentence" else 1 + int(rng.random() * 3)
            i = int(rng.random() * len(us))
            if kind == "insert":
                if not free(i - 1, i + 1):
                    continue
                k = 1 if unit == "sentence" else 1 + int(rng.random() * 2)
                start = int(rng.random() * len(pool_units))
                new = pool_units[start:start + k]
                if unit == "word" and not all(_material_ok(w, lex) and w.islower() for w in new):
                    continue
                op, claim = ["insert", i, new], [(i - 1, i + 1)]
            elif kind == "replace":
                if unit == "word":
                    m = _CORE.match(us[i])
                    w = pool_units[int(rng.random() * len(pool_units))]
                    if not m or not _material_ok(w, lex) or w.lower() == m.group(2).lower() or not _WORD.match(m.group(2)):
                        continue
                    w = w.capitalize() if m.group(2)[0].isupper() else w.lower()
                    op = ["replace", i, 1, [m.group(1) + w + m.group(3)]]
                    span = 1
                else:
                    op = ["replace", i, 1, [pool_units[int(rng.random() * len(pool_units))]]]
                claim = [(i - 1, i + span + 1)]
            else:
                if i + span > len(us):
                    continue
                if unit == "word" and not all(_WORD.match(w) for w in us[i:i + span]):
                    continue           # whole words only: no sentence punctuation moved or deleted
                claim = [(i - 1, i + span + 1)]
                op = ["delete", i, span]
                if kind == "move":
                    p = int(rng.random() * (len(us) + 1))
                    if i - 2 <= p <= i + span + 2:
                        continue
                    claim.append((p - 1, p + 1))
                    op = ["move", i, span, p]
            if all(free(lo, hi) for lo, hi in claim):
                for lo, hi in claim:
                    used.update(range(lo, hi))
                ops.append(op)
                break
        else:
            return None
    return ops


class TextVersions(DetSampler):
    """ext.text_diff: a passage of clean text (normalized whitespace) and a revised version with
    n_changes recorded changes of words or sentences (unit). Plans whose difflib diff is not the
    construction are redrawn (up to 8 times), then the document gives no instance."""
    name = "text_versions"
    version = "1"
    SUPPORTED = {"unit": ("word", "sentence")}

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None:
            return None
        params = self.params(ctx, task, spec, doc)
        unit, n = params["unit"], int(params["n_changes"])
        lo, hi = spec["length_words"]
        if unit == "sentence":             # enough sentences for the changes and the gaps between them
            lo = min(max(lo, 120), hi)
        span = units.passage(doc["text"], ctx.u(task["id"], "pos", doc["id"]), (lo, hi))
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not looks_clean(raw) or not prose_like(raw) or not ctx.text_ok(raw, spec):
            return None
        try:
            us = version_units(raw, unit)
        except ValueError:
            return None
        if len(us) < (2 * n + 3 if unit == "sentence" else 4 * n + 4):
            return None
        rest = doc["text"][:span[0]] + "\n\n" + doc["text"][span[1]:]
        pool_units = [x for x in (version_units(rest, unit) if unit == "word" else
                                  [" ".join(rest[a:b].split()) for a, b in units.sentence_spans(rest)])
                      if x not in us and (unit == "word" or 4 <= len(x.split()) <= MAX_SENTENCE_WORDS)]
        rng = ctx.rng(task["id"], "plan", doc["id"])
        from .correction import lexicon
        lex = lexicon(ctx.pool)[0] if unit == "word" else None
        for _ in range(8):
            ops = _plan(us, n, unit, pool_units, rng, lex) if n else []
            if ops is None:
                continue
            try:                           # the revised text split again, as validation does
                new = version_units(" ".join(apply_version_ops(us, ops)), unit)
            except ValueError:
                continue
            if diff_changes(us, new) == planned_changes(us, ops):
                break
        else:
            return None
        tp_a = {"unit": unit, "ops": []}
        tp_b = {"unit": unit, "ops": ops, "recipe": {"material": "units of the same document outside the passage"}}
        return make_instance(task_id=task["id"], parameters=params,
                             input={"text": apply_transform("text_version", raw, tp_a),
                                    "revised": apply_transform("text_version", raw, tp_b)},
                             sources=[source_ref(doc, span, "main", "text"), source_ref(doc, span, "main", "revised")],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "text_version", "params": tp_a},
                                      {"field": "revised", "kind": "transform", "transform": "text_version",
                                       "params": tp_b}])


@rechecked
class VersionChanges(LocalGenerator):
    """text_edit on the original: text = the revised version, edits = the typed changes (delete,
    insert, replace; a move = a deletion and an insertion typed move)."""
    name = "version_changes"
    version = "1"
    method = "deterministic"
    tools = {"versions": "czech_gen.layout.text_version (recorded changes)", "diff": "difflib.SequenceMatcher"}

    def target(self, instance):
        d = next((x for x in instance.get("derived") or [] if x["field"] == "revised"), None)
        if d is None or d["transform"] != "text_version":
            raise Reject("the revised version is not a recorded text_version transform")
        us = version_units(instance["input"]["text"], d["params"]["unit"])
        return {"text": instance["input"]["revised"], "edits": version_edits(us, d["params"]["ops"])}

    def validate(self, rec, target):
        p = []
        if apply_edits(rec["input"]["text"], target["edits"]) != target["text"]:
            p.append("the edits do not give the revised version")
        unit = rec["parameters"]["unit"]
        a, b = version_units(rec["input"]["text"], unit), version_units(rec["input"]["revised"], unit)
        ops = next(x for x in rec["derived"] if x["field"] == "revised")["params"]["ops"]
        if diff_changes(a, b) != planned_changes(a, ops):
            p.append("the diff of the versions is not the recorded changes")
        if len(ops) != int(rec["parameters"]["n_changes"]):
            p.append("the number of changes differs from n_changes")
        return p


SAMPLERS = [TextVersions()]
GENERATORS = [VersionChanges]
TASKS = {"ext.text_diff": ("text_versions", "version_changes")}
