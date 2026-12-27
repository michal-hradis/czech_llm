"""Known factual errors injected into accepted teacher outputs (#36): sum.faithfulness_check,
sem.version_diff and tr.error_detect.

Each task reads an accepted record of an upstream teacher task of the same run (`from_task`)
and changes a few facts in a known way, so the answer is known without asking anyone:

* sum.faithfulness_check (from sum.abstractive): the source passage and its summary with 0-3
  errors: a changed number or date or a flipped negation (zkresleno), a sentence of another
  document's summary (přidáno), and, when the instruction asks for omissions, a removed summary
  sentence (vynecháno, quoted by the source sentence it summarizes);
* sem.version_diff (from hist.modernize): version A is the period passage, version B its
  modernization (a meaning-preserving rewrite) with 0-4 factual differences: a number or date,
  a negation, a certainty word (modality), a sentence of another document (added_fact) or a
  removed sentence (omitted_fact);
* tr.error_detect (from tr.translate, cs-en / cs-de): the teacher's translation is the source
  and the original Czech passage, the reference, is the translation to check, with 0-3 errors:
  a changed number that the source states, a flipped negation, an omitted sentence. The target
  is the original passage; the edits are the inverse of the corruption.

The changes are explicit, local and checked: a changed number never occurs in the other text, a
negation is flipped only in a short verb table (never "je" or "má", which are also pronouns) and
not in a sentence with a negative pronoun or "ani", a certainty word is added only to an
affirmative verb of the table. A quoted wording must be verbatim in its text and is used only
when it occurs once there, so the pairing of the versions is unambiguous. The edits are recorded
in the instance (`derived`); the generators recompute the input and the target from the upstream
text and the edits.

The upstream outputs are the teacher's, so these records are silver: a summary, modernization
or translation may already differ from its source, which the record would not list. Names and
places are not swapped: a swapped name usually needs another case form (a later teacher route).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from czech_bench.text import words

from .. import units
from ..det.common import check_text_edit, rechecked
from ..interfaces import LocalGenerator, Reject, Sampler
from ..perturb import change_number
from ..schema import make_instance, source_ref
from .claims import _generated

VERSION = "2"           # 2: changed years stay possible years; omissions bounded (#66)

MONTHS = {m for m in ("ledna února března dubna května června července srpna září října listopadu prosince "
                      "leden únor březen duben květen červen červenec srpen říjen listopad prosinec").split()}
# affirmative -> negated verb forms; "je" and "má" are left out (also pronouns: "vidím je", "má kniha")
NEG = {w: "ne" + w for w in ("jsou byl byla bylo byli byly bude budou mají měl měla mělo měli měly může mohou "
                             "mohl mohla mohlo mohli mohly musí chce chtěl chtěla chtěli lze bývá bývají").split()}
NEG["je"] = "není"                      # only from "není": "není" -> "je" (see FLIP)
FLIP = {**{k: v for k, v in NEG.items() if k != "je"}, **{v: k for k, v in NEG.items()}}
NEGATIVE_WORDS = re.compile(r"\b(?:nikdo|nikoho|nikomu|nikým|nikom|nic|ničeho|ničemu|ničím|nikdy|nikde|nikam|"
                            r"nijak|žádn\w*|ani)\b", re.I)
HEDGES = ("zřejmě", "pravděpodobně", "údajně", "asi", "možná")
HEDGE_RE = re.compile(r"\b(?:" + "|".join(HEDGES) + r"|snad|prý|patrně|nejspíš\w*|možná)\b", re.I)
MODAL_HOSTS = set("byl byla bylo byli byly bude budou jsou mají měl měla mělo měli měly".split())
WORD = re.compile(r"\w+")
CONTENT = re.compile(r"\w{4,}")

FAITHFUL_KINDS = ("number", "date", "negation", "added", "omitted")
DIFF_KINDS = ("number", "date", "negation", "modality", "added_fact", "omitted_fact")
TRANSLATION_KINDS = ("number", "negation", "omission")
# tr.error_detect: an omitted sentence has at most this many words and at most a third of the
# text's (#66: an unbounded omission could be most of the text)
MAX_OMITTED_WORDS = 30
TYP = {"number": "zkresleno", "date": "zkresleno", "negation": "zkresleno", "added": "přidáno",
       "omitted": "vynecháno"}


# ----------------------------------------------------------------------------- edit candidates
#
# An edit is {kind, start, end, new, ps, pe}: replace text[start:end] with `new`; [ps, pe) is the
# wording that quotes it (the changed word with a neighbour), in the original text. An added
# sentence has start = end = ps = pe (the insertion point) and new = " " + sentence; an omitted
# sentence removes [start, end) (with its separating space), its wording is the sentence [ps, pe).

def _content(s: str) -> set[str]:
    return {w.lower() for w in CONTENT.findall(s)}


def overlap(a: str, b: str) -> float:
    """Share of the content words (4+ letters) of `a` that occur in `b`."""
    ca = _content(a)
    return len(ca & _content(b)) / len(ca) if ca else 0.0


def _sentence_of(sents, pos):
    return next(((a, b) for a, b in sents if a <= pos < b), None)


def _next_word(text, end, limit):
    m = WORD.search(text, end, limit)
    if m is None or text[end:m.start()].strip(" ,.") or "\n" in text[end:m.start()]:
        return None
    return m


def _prev_word(text, start, limit):
    ms = [m for m in WORD.finditer(text, limit, start)]
    if not ms or text[ms[-1].end():start].strip() or "\n" in text[ms[-1].end():start]:
        return None
    return ms[-1]


def _case(src: str, new: str) -> str:
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


def number_edits(text: str, rng, avoid: str) -> list[dict]:
    """Digit groups that are whole numbers (not part of a decimal, a time or an identifier),
    changed into a number that occurs neither in the text nor in `avoid`; a date when followed
    by a month name or a year (4 digits, 1000-2100)."""
    sents, out = units.sentence_spans(text), []
    for m in re.finditer(r"\d+", text):
        s, e = m.span()
        before, after = text[s - 1:s], text[e:e + 2]
        if before and (before.isalnum() or before in "-/:" or (before in ".," and s > 1 and text[s - 2].isdigit())):
            continue
        if after and (after[0].isalnum() or after[0] in "-/:" or (after[0] in ".," and after[1:2].isdigit())):
            continue
        sent = _sentence_of(sents, s)
        if sent is None:
            continue
        nxt = _next_word(text, e, sent[1])
        is_year = len(m.group()) == 4 and 1000 <= int(m.group()) <= 2100
        kind = "date" if is_year or (nxt is not None and nxt.group().lower() in MONTHS) else "number"
        if nxt is not None and nxt.group().lower() in MONTHS and int(m.group()) <= 31:   # a day of a month
            days = [str(d) for d in range(1, 29) if str(d) != m.group()
                    and not re.search(rf"(?<!\d){d}(?!\d)", text + "\n" + avoid)]
            new = rng.choice(days) if days else ""
        else:
            new = change_number(m.group(), rng, avoid=text + "\n" + avoid)
        if not new:
            continue
        prv = _prev_word(text, s, sent[0])
        if nxt is not None and (kind == "number" or nxt.group().lower() in MONTHS):
            ps, pe = s, nxt.end()           # "25 milionů", "3. května"
        elif prv is not None:
            ps, pe = prv.start(), e         # "května 2019", "roce 2019"
        else:
            ps, pe = s, e
        out.append({"kind": kind, "start": s, "end": e, "new": new, "ps": ps, "pe": pe})
    return out


def negation_edits(text: str) -> list[dict]:
    sents, out = units.sentence_spans(text), []
    for m in WORD.finditer(text):
        w = m.group()
        new = FLIP.get(w.lower())
        sent = _sentence_of(sents, m.start())
        if new is None or sent is None or NEGATIVE_WORDS.search(text, sent[0], sent[1]):
            continue
        nxt = _next_word(text, m.end(), sent[1])
        if nxt is not None:
            ps, pe = m.start(), nxt.end()
        else:
            prv = _prev_word(text, m.start(), sent[0])
            if prv is None:
                continue
            ps, pe = prv.start(), m.end()
        out.append({"kind": "negation", "start": m.start(), "end": m.end(), "new": _case(w, new), "ps": ps, "pe": pe})
    return out


def modality_edits(text: str, rng) -> list[dict]:
    """A certainty word after an affirmative verb of MODAL_HOSTS ("byl zvolen" -> "byl zřejmě
    zvolen"), in a sentence without a certainty word or a negation."""
    sents, out = units.sentence_spans(text), []
    for m in WORD.finditer(text):
        if m.group().lower() not in MODAL_HOSTS:
            continue
        sent = _sentence_of(sents, m.start())
        if sent is None or HEDGE_RE.search(text, sent[0], sent[1]) or NEGATIVE_WORDS.search(text, sent[0], sent[1]):
            continue
        if any(w.lower() in FLIP and w.lower().startswith("ne") for w in WORD.findall(text[sent[0]:sent[1]])):
            continue
        nxt = _next_word(text, m.end(), sent[1])
        if nxt is None or text[m.end():nxt.start()] != " ":
            continue
        out.append({"kind": "modality", "start": m.start(), "end": m.end(),
                    "new": m.group() + " " + rng.choice(HEDGES), "ps": m.start(), "pe": nxt.end()})
    return out


def omission_edits(text: str, kind: str) -> list[dict]:
    """Removal of one whole sentence of a text with at least two; with its separating space."""
    sents = units.sentence_spans(text)
    if len(sents) < 2:
        return []
    out = []
    for i, (a, b) in enumerate(sents):
        if i > 0 and not text[sents[i - 1][1]:a].strip() and "\n" not in text[sents[i - 1][1]:a]:
            start, end = sents[i - 1][1], b
        elif i + 1 < len(sents) and not text[b:sents[i + 1][0]].strip() and "\n" not in text[b:sents[i + 1][0]]:
            start, end = a, sents[i + 1][0]
        else:
            continue
        out.append({"kind": kind, "start": start, "end": end, "new": "", "ps": a, "pe": b})
    return out


def addition_edits(text: str, sentence: str, kind: str) -> list[dict]:
    """Insertion of `sentence` after a sentence of the text (on the same line)."""
    sents = units.sentence_spans(text)
    out = []
    for i, (a, b) in enumerate(sents):
        if text[b:b + 1] not in ("", " ") or text[b - 1:b] not in ".!?":
            continue
        out.append({"kind": kind, "start": b, "end": b, "new": " " + sentence, "ps": b, "pe": b})
    return out


def apply(text: str, edits: list[dict]) -> tuple[str, list[tuple[int, int] | None]]:
    """The changed text and, per edit (in the given order), its wording's span in it (None for
    an omission)."""
    order = sorted(range(len(edits)), key=lambda i: (edits[i]["start"], edits[i]["end"]))
    out, cur, shift, spans = [], 0, 0, [None] * len(edits)
    for i in order:
        e = edits[i]
        if e["start"] < cur:
            raise ValueError("overlapping edits")
        out.append(text[cur:e["start"]])
        out.append(e["new"])
        cur = e["end"]
        delta = len(e["new"]) - (e["end"] - e["start"])
        if e["kind"] in ("added", "added_fact"):
            spans[i] = (e["start"] + shift + 1, e["start"] + shift + len(e["new"]))
        elif e["kind"] not in ("omitted", "omitted_fact", "omission"):
            spans[i] = (e["ps"] + shift, e["pe"] + shift + delta)
        shift += delta
    out.append(text[cur:])
    return "".join(out), spans


def _region(e):
    return min(e["start"], e["ps"]), max(e["end"], e["pe"])


def choose(cands: list[dict], n: int, rng, accept) -> list[dict] | None:
    """n edits of distinct kinds where possible, whose regions are a word apart, each accepted by
    `accept(chosen + [edit])` (the task's pairing check on the whole set); None if impossible."""
    cands = list(cands)
    rng.shuffle(cands)
    by_kind: dict[str, list] = {}
    for c in cands:
        by_kind.setdefault(c["kind"], []).append(c)
    kinds = list(by_kind)
    rng.shuffle(kinds)
    chosen: list[dict] = []
    for _round in range(n):
        for k in kinds + kinds:                 # prefer kinds not used yet
            if len(chosen) > _round:
                break
            if k in {c["kind"] for c in chosen} and len({c["kind"] for c in chosen}) < len(kinds):
                continue
            for c in by_kind[k]:
                a, b = _region(c)
                if any(a <= _region(o)[1] + 1 and _region(o)[0] <= b + 1 for o in chosen):
                    continue
                if accept(chosen + [c]):
                    chosen.append(c)
                    by_kind[k].remove(c)
                    break
    return chosen if len(chosen) == n else None


def _once(hay: str, needle: str) -> int | None:
    k = hay.find(needle)
    return k if needle and k >= 0 and hay.find(needle, k + 1) < 0 else None


def _plain(e: dict) -> dict:
    return {k: e[k] for k in ("kind", "start", "end", "new", "ps", "pe")}


# ----------------------------------------------------------------------------- faithfulness

FAITH_FIELDS = {"typ": {"type": "enum", "enum": ["zkresleno", "přidáno", "vynecháno"], "required": True},
                "uryvek": {"type": "str", "verbatim": True, "in": "summary"},
                "v_textu": {"type": "str", "verbatim": True, "in": "text"}}


def best_source_sentence(source: str, sentence: str, threshold: float = 0.5) -> str | None:
    """The source sentence an omitted summary sentence summarizes: the one sharing the largest
    share of its content words (at least `threshold`, and strictly more than any other)."""
    scored = sorted(((overlap(sentence, source[a:b]), source[a:b]) for a, b in units.sentence_spans(source)),
                    key=lambda x: -x[0])
    if not scored or scored[0][0] < threshold or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def faithfulness_records(source: str, summary: str, edits: list[dict]) -> tuple[str, list[dict]]:
    """The changed summary and its error records (summary order, omissions last), or Reject."""
    changed, spans = apply(summary, edits)
    recs, omitted = [], []
    for e, sp in zip(edits, spans):
        if e["kind"] == "omitted":
            quote = best_source_sentence(source, summary[e["ps"]:e["pe"]])
            if quote is None or _once(source, quote) is None:
                raise Reject("an omitted sentence has no unique source sentence")
            omitted.append((source.find(quote), {"typ": "vynecháno", "uryvek": None, "v_textu": quote}))
            continue
        wording = changed[sp[0]:sp[1]]
        if _once(changed, wording) is None:
            raise Reject(f"the changed wording {wording!r} is not unique in the summary")
        if e["kind"] == "added":
            recs.append((sp[0], {"typ": "přidáno", "uryvek": wording, "v_textu": None}))
            continue
        orig = summary[e["ps"]:e["pe"]]
        if _once(source, orig) is not None:
            recs.append((sp[0], {"typ": "zkresleno", "uryvek": wording, "v_textu": orig}))
        elif e["kind"] in ("number", "date") and _once(source, summary[e["start"]:e["end"]]) is not None \
                and _once(changed, e["new"]) is not None:
            recs.append((sp[0], {"typ": "zkresleno", "uryvek": e["new"], "v_textu": summary[e["start"]:e["end"]]}))
        else:
            raise Reject(f"{orig!r} does not occur once in the source")
    return changed, [r for _, r in sorted(recs, key=lambda x: x[0])] + [r for _, r in sorted(omitted, key=lambda x: x[0])]


def _upstream_pool(records: dict, task_id: str, field_of) -> list[tuple[dict, str, str]]:
    """Accepted records of `task_id` with their split component and generated text, sorted by
    record id (built once per record snapshot by `_FromTeacher._pool`)."""
    out = []
    for r in records.values():
        if r["task_id"] != task_id or r["validation"]["status"] != "accepted":
            continue
        src = next((s for s in r["sources"] if s["role"] == "main"), None)
        text = field_of(r)
        if src and text:
            out.append((r, src["component"], text))
    return sorted(out, key=lambda x: x[0]["record_id"])


def _added_sentence(rng, pool, component: str, against: str, tries: int = 40) -> tuple[dict, str] | None:
    """A declarative sentence (6-30 words) of another document's output (a record of another
    split component than `component`) that shares none of the numbers of `against` and under
    20 % of its content words; of a few drawn candidates the one closest to `against` (the most
    topical of the unsupported ones). Draws are bounded (`tries`), so the cost does not grow
    with the pool."""
    if not pool:
        return None
    nums = set(re.findall(r"\d+", against))
    best = None
    for _ in range(tries):
        rec, comp, text = pool[rng.randrange(len(pool))]
        if comp == component:
            continue
        sents = [text[a:b] for a, b in units.sentence_spans(text)]
        sents = [s for s in sents if 6 <= len(words(s)) <= 30 and s.endswith(".") and "\n" not in s
                 and s[:1].isupper()]
        if not sents:
            continue
        s = rng.choice(sents)
        ov = overlap(s, against)
        if ov < 0.2 and not set(re.findall(r"\d+", s)) & nums and (best is None or ov > best[0]):
            best = (ov, rec, s)
    return None if best is None else (best[1], best[2])


class _FromTeacher(Sampler):
    """A derived sampler over accepted upstream teacher records (`from_task`); reads the run's
    other records for added sentences."""
    needs_records = True
    UPSTREAM = ""

    def __init__(self):
        self.records = {}
        self._pool_cache = None             # (records snapshot, pool)

    def _pool(self, field_of) -> list[tuple[dict, str, str]]:
        """The upstream candidate pool, built once per record snapshot (the run assigns a new
        `records` mapping per task) instead of a scan per derived record."""
        if self._pool_cache is None or self._pool_cache[0] is not self.records \
                or self._pool_cache[1] != len(self.records):
            self._pool_cache = (self.records, len(self.records),
                                _upstream_pool(self.records, self.UPSTREAM, field_of))
        return self._pool_cache[2]

    def _added(self, ctx, task, rec, component, against, field_of):
        rng = ctx.rng(task["id"], "added", rec["record_id"])
        return _added_sentence(rng, self._pool(field_of), component, against)


def _added_source(pool, other: dict, field: str) -> dict:
    src = next(s for s in other["sources"] if s["role"] == "main")
    return source_ref(pool.get(src["doc_id"]), (src["start"], src["end"]), "context", field)


class SummaryWithErrors(_FromTeacher):
    """sum.faithfulness_check from an accepted Czech sum.abstractive record."""
    name = "summary_with_errors"
    version = VERSION
    UPSTREAM = "sum.abstractive"

    def make_derived(self, ctx, task, spec, rec, stratum):
        if (rec["parameters"].get("language_of_summary") or "cs") != "cs":
            return None
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        summary = (rec.get("target") or {}).get("text")
        if src is None or not summary:
            return None
        doc = ctx.pool.get(src["doc_id"])
        source = doc["text"][src["start"]:src["end"]]
        params = ctx.parameters(task, spec, doc)
        n = int(params.get("n_errors", 0))
        rng = ctx.rng(task["id"], "edits", rec["record_id"])
        kinds = set(FAITHFUL_KINDS) - (set() if params.get("check_omissions") in (True, "true") else {"omitted"})
        cands = [c for c in number_edits(summary, rng, source) + negation_edits(summary) +
                 omission_edits(summary, "omitted") if c["kind"] in kinds]
        added = None
        if n and "added" in kinds:          # no pool work for an error-free instance
            added = self._added(ctx, task, rec, src["component"], source + "\n" + summary,
                                lambda r: (r.get("target") or {}).get("text"))
            if added:
                cands += addition_edits(summary, added[1], "added")

        def ok(es):
            if sum(e["kind"] == "omitted" for e in es) and len(units.sentence_spans(summary)) - \
                    sum(e["kind"] == "omitted" for e in es) < 1:
                return False
            try:
                faithfulness_records(source, summary, es)
            except (Reject, ValueError):
                return False
            return True

        edits = choose(cands, n, rng, ok) if n else []
        if edits is None:
            return None
        changed, _ = apply(summary, edits)
        uses_added = any(e["kind"] == "added" for e in edits)
        sources = [source_ref(doc, (src["start"], src["end"]), "main", "text")]
        contexts = ["text"]
        extra = {}
        if uses_added:
            sources.append(_added_source(ctx.pool, added[0], "added_from"))
            contexts.append("added_from")
            extra["added_record"] = added[0]["record_id"]
        derived = [_generated(rec, "summary", contexts, original=summary, edits=[_plain(e) for e in edits], **extra)]
        return make_instance(task_id=task["id"], parameters=params, input={"text": source, "summary": changed},
                             sources=sources, sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


def _derivation(inst: dict, field: str) -> dict:
    d = next((d for d in inst.get("derived") or [] if d["field"] == field), None)
    if d is None or "edits" not in d:
        raise Reject(f"no recorded edits for {field}")
    return d


class _UpstreamGeneration(LocalGenerator):
    """A deterministic target over a teacher output: the record names the upstream generation."""
    method = "hybrid"

    def generation_for(self, inst):
        up = self.records.get(inst["strata"].get("from_record")) or {}
        g = up.get("generation") or {}
        return {**self.generation(), "model": g.get("model"), "upstream": {
            "record_id": up.get("record_id"), "task_id": up.get("task_id"),
            **{k: g.get(k) for k in ("method", "generator", "generator_version", "prompt_sha256", "model",
                                     "config_fingerprint", "teacher_profile")}}}

    def _upstream_text(self, inst, d, getter):
        up = self.records.get(inst["strata"].get("from_record"))
        if up is not None and getter(up) != d["original"]:
            raise Reject("the recorded original is not the upstream record's output")


class FaithfulnessErrors(_UpstreamGeneration):
    """The injected errors of the summary as records (typ, uryvek, v_textu)."""
    name = "faithfulness_errors"
    version = VERSION

    def target(self, inst):
        d = _derivation(inst, "summary")
        self._upstream_text(inst, d, lambda r: (r.get("target") or {}).get("text"))
        changed, recs = faithfulness_records(inst["input"]["text"], d["original"], d["edits"])
        if changed != inst["input"]["summary"]:
            raise Reject("the recorded edits do not give the summary")
        if not inst["parameters"].get("check_omissions") and any(r["typ"] == "vynecháno" for r in recs):
            raise Reject("an omission without check_omissions")
        return {"fields": FAITH_FIELDS, "records": recs}

    def validate(self, rec, target):
        p = []
        if len(target["records"]) != int(rec["parameters"].get("n_errors", 0)):
            p.append(f"{len(target['records'])} records, n_errors={rec['parameters'].get('n_errors')}")
        for r in target["records"]:
            if r["uryvek"] is not None and r["uryvek"] not in rec["input"]["summary"]:
                p.append(f"uryvek {r['uryvek']!r} not in the summary")
            if r["v_textu"] is not None and r["v_textu"] not in rec["input"]["text"]:
                p.append(f"v_textu {r['v_textu']!r} not in the text")
        return p


# ----------------------------------------------------------------------------- version differences

DIFF_FIELDS = {"A": {"type": "str", "verbatim": True, "in": "text_a"},
               "B": {"type": "str", "verbatim": True, "in": "text_b"}}


def version_records(a_text: str, b_text: str, edits: list[dict]) -> tuple[str, list[dict]]:
    """The changed version B and the difference records (in text order), or Reject. A wording of
    B that a change quotes must occur once in A (and once in B), so A's side is unambiguous; an
    omitted sentence is paired with A's sentence of the same index (both versions have as many)."""
    changed, spans = apply(b_text, edits)
    recs = []
    a_sents, b_sents = units.sentence_spans(a_text), units.sentence_spans(b_text)
    shift_of = sorted(edits, key=lambda e: e["start"])
    for e, sp in zip(edits, spans):
        if e["kind"] == "omitted_fact":
            if len(a_sents) != len(b_sents):
                raise Reject("the versions have different numbers of sentences")
            i = b_sents.index((e["ps"], e["pe"]))
            quote = a_text[slice(*a_sents[i])]
            if _once(a_text, quote) is None:
                raise Reject("the omitted sentence is not unique in A")
            if SequenceMatcher(None, quote.lower(), b_text[e["ps"]:e["pe"]].lower()).ratio() < 0.6:
                raise Reject("the sentences of the same index do not correspond")
            pos = e["start"] + sum(len(o["new"]) - (o["end"] - o["start"]) for o in shift_of if o["start"] < e["start"])
            recs.append((pos, {"A": quote, "B": None}))
            continue
        wording = changed[sp[0]:sp[1]]
        if _once(changed, wording) is None:
            raise Reject(f"the changed wording {wording!r} is not unique in B")
        if e["kind"] == "added_fact":
            recs.append((sp[0], {"A": None, "B": wording}))
            continue
        orig = b_text[e["ps"]:e["pe"]]
        if _once(a_text, orig) is None or _once(b_text, orig) is None:
            raise Reject(f"{orig!r} does not occur once in both versions")
        recs.append((sp[0], {"A": orig, "B": wording}))
    return changed, [r for _, r in sorted(recs, key=lambda x: x[0])]


class VersionWithEdits(_FromTeacher):
    """sem.version_diff from an accepted hist.modernize record: A the period passage, B the
    modernization with n_differences factual changes."""
    name = "version_with_edits"
    version = VERSION
    UPSTREAM = "hist.modernize"

    def make_derived(self, ctx, task, spec, rec, stratum):
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        b_text = (rec.get("target") or {}).get("text")
        if src is None or not b_text:
            return None
        doc = ctx.pool.get(src["doc_id"])
        a_text = doc["text"][src["start"]:src["end"]]
        if a_text == b_text:
            return None
        params = ctx.parameters(task, spec, doc)
        n = int(params.get("n_differences", 0))
        rng = ctx.rng(task["id"], "edits", rec["record_id"])
        cands = (number_edits(b_text, rng, a_text) + negation_edits(b_text) + modality_edits(b_text, rng) +
                 omission_edits(b_text, "omitted_fact"))
        added = None
        if n:                               # no pool work for an unchanged version
            added = self._added(ctx, task, rec, src["component"], a_text + "\n" + b_text,
                                lambda r: (r.get("target") or {}).get("text"))
        if added:
            cands += addition_edits(b_text, added[1], "added_fact")

        def ok(es):
            try:
                version_records(a_text, b_text, es)
            except (Reject, ValueError):
                return False
            return True

        edits = choose(cands, n, rng, ok) if n else []
        if edits is None:
            return None
        changed, _ = apply(b_text, edits)
        if edits:
            params["kinds"] = sorted({e["kind"] for e in edits}, key=DIFF_KINDS.index)
        else:
            params.pop("kinds", None)
        params["compare"] = "versions"
        sources = [source_ref(doc, (src["start"], src["end"]), "main", "text_a")]
        contexts, extra = ["text_a"], {}
        if any(e["kind"] == "added_fact" for e in edits):
            sources.append(_added_source(ctx.pool, added[0], "added_from"))
            contexts.append("added_from")
            extra["added_record"] = added[0]["record_id"]
        derived = [_generated(rec, "text_b", contexts, original=b_text, edits=[_plain(e) for e in edits], **extra)]
        return make_instance(task_id=task["id"], parameters=params, input={"text_a": a_text, "text_b": changed},
                             sources=sources, sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


class VersionDifferences(_UpstreamGeneration):
    """The injected differences as records {A, B}."""
    name = "version_differences"
    version = VERSION

    def target(self, inst):
        d = _derivation(inst, "text_b")
        self._upstream_text(inst, d, lambda r: (r.get("target") or {}).get("text"))
        changed, recs = version_records(inst["input"]["text_a"], d["original"], d["edits"])
        if changed != inst["input"]["text_b"]:
            raise Reject("the recorded edits do not give version B")
        return {"fields": DIFF_FIELDS, "records": recs}

    def validate(self, rec, target):
        p = []
        if len(target["records"]) != int(rec["parameters"].get("n_differences", 0)):
            p.append(f"{len(target['records'])} records, n_differences={rec['parameters'].get('n_differences')}")
        return p


# ----------------------------------------------------------------------------- translation errors

ERROR_TYPE_GROUPS = {"all": set(TRANSLATION_KINDS), "number": {"number"}, "negation": {"negation"},
                     "omission": {"omission"}}


def translation_edits(czech: str, translation: str, rng, kinds: set[str]) -> list[dict]:
    out = []
    if "number" in kinds:
        out += [e for e in number_edits(czech, rng, translation)
                if re.search(rf"(?<!\d){czech[e['start']:e['end']]}(?!\d)", translation)]
        for e in out:
            e["kind"] = "number"
    if "negation" in kinds:
        out += negation_edits(czech)
    if "omission" in kinds:
        n = len(WORD.findall(czech))
        out += [e for e in omission_edits(czech, "omission")
                if len(WORD.findall(czech, e["ps"], e["pe"])) <= min(MAX_OMITTED_WORDS, n // 3)]
    return out


def corrections(original: str, edits: list[dict]) -> tuple[str, list[dict]]:
    """The corrupted text and the inverse edits (offsets into it), typed by error. An omission is
    restored by an insertion anchored to the neighbouring word (the preceding one, or the
    following one at the start of the text)."""
    changed, _ = apply(original, edits)
    out, shift = [], 0
    for e in sorted(edits, key=lambda e: e["start"]):
        a = e["start"] + shift
        removed = original[e["start"]:e["end"]]
        if e["kind"] == "omission":
            prv = re.search(r"\S+$", changed[:a]) if a else None
            if prv is not None:
                w0 = prv.start()
                out.append({"start": w0, "end": a, "original": changed[w0:a],
                            "replacement": changed[w0:a] + removed, "type": "omission"})
            else:
                nxt = re.match(r"\S+", changed[a:])
                if nxt is None:
                    raise Reject("an omission without an anchoring word")
                out.append({"start": a, "end": a + nxt.end(), "original": nxt.group(),
                            "replacement": removed + nxt.group(), "type": "omission"})
        else:
            out.append({"start": a, "end": a + len(e["new"]), "original": e["new"], "replacement": removed,
                        "type": e["kind"]})
        shift += len(e["new"]) - (e["end"] - e["start"])
    for x, y in zip(out, out[1:]):
        if x["end"] >= y["start"]:
            raise Reject("corrections touch")
    return changed, out


class TranslationWithErrors(Sampler):
    """tr.error_detect from an accepted tr.translate record (cs-en, cs-de): the teacher's
    translation is the source, the original Czech passage with 0-3 errors the text to check."""
    name = "translation_with_errors"
    version = VERSION
    DIRECTIONS = {"cs-en", "cs-de"}

    def make_derived(self, ctx, task, spec, rec, stratum):
        if rec["parameters"].get("direction") not in self.DIRECTIONS:
            return None
        src = next((s for s in rec["sources"] if s["role"] == "main"), None)
        translation = (rec.get("target") or {}).get("text")
        if src is None or not translation:
            return None
        doc = ctx.pool.get(src["doc_id"])
        czech = doc["text"][src["start"]:src["end"]]
        params = ctx.parameters(task, spec, doc)
        n = int(params.get("n_errors", 0))
        kinds = ERROR_TYPE_GROUPS[params.get("error_types", "all")]
        rng = ctx.rng(task["id"], "edits", rec["record_id"])

        def ok(es):
            try:
                corrections(czech, es)
            except (Reject, ValueError):
                return False
            return True

        edits = choose(translation_edits(czech, translation, rng, kinds), n, rng, ok) if n else []
        if edits is None:
            return None
        sources = [source_ref(doc, (src["start"], src["end"]), "main", "text")]
        derived = [_generated(rec, "source", ["text"])]
        inp = {"source": translation, "text": czech}
        if edits:
            tp = {"edits": [[e["start"], e["end"], e["new"], e["kind"]] for e in sorted(edits, key=lambda e: e["start"])],
                  "recipe": {"rule": f"{self.name}-{self.version}", "kinds": sorted(kinds)}}
            inp["text"] = apply(czech, edits)[0]
            derived.append({"field": "text", "kind": "transform", "transform": "replace_spans", "params": tp})
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "from_record": rec["record_id"]}, derived=derived)


class TranslationCorrections(_UpstreamGeneration):
    """The original Czech passage; one typed edit per injected error (its inverse)."""
    name = "translation_corrections"
    version = VERSION

    def target(self, inst):
        s = next(s for s in inst["sources"] if s["field"] == "text")
        original = self.pool.get(s["doc_id"])["text"][s["start"]:s["end"]]
        d = next((d for d in inst.get("derived") or [] if d["field"] == "text"), None)
        edits = [{"kind": k, "start": a, "end": b, "new": new, "ps": a, "pe": b}
                 for a, b, new, k in (d["params"]["edits"] if d else [])]
        changed, out = corrections(original, edits)
        if changed != inst["input"]["text"]:
            raise Reject("the recorded edits do not give the text")
        return {"text": original, "edits": out}

    def validate(self, rec, target):
        p = check_text_edit(rec["input"]["text"], target, set(TRANSLATION_KINDS))
        if len(target["edits"]) != int(rec["parameters"].get("n_errors", 0)):
            p.append(f"{len(target['edits'])} edits, n_errors={rec['parameters'].get('n_errors')}")
        allowed = ERROR_TYPE_GROUPS.get(rec["parameters"].get("error_types", "all"), set())
        p += [f"edit type {e['type']} outside error_types" for e in target["edits"] if e["type"] not in allowed]
        return p


TranslationCorrections.SUPPORTED = {"error_types": tuple(ERROR_TYPE_GROUPS)}
VersionDifferences.SUPPORTED = {"compare": ("versions",)}

SAMPLERS = [SummaryWithErrors(), VersionWithEdits(), TranslationWithErrors()]
GENERATORS = [rechecked(FaithfulnessErrors), rechecked(VersionDifferences), rechecked(TranslationCorrections)]
TASKS = {"sum.faithfulness_check": ("summary_with_errors", "faithfulness_errors"),
         "sem.version_diff": ("version_with_edits", "version_differences"),
         "tr.error_detect": ("translation_with_errors", "translation_corrections")}
