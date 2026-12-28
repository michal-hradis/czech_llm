"""Open-ended writing with human-written targets (#137): gen.continue and gen.text_from_brief.

Every other task of the dataset maps an input to an output derived from it, so a student trained
on them copies or restates its input when asked to write (docs/experiments/137/report.md). These
two tasks take the target from real documents instead:

* gen.continue: a run of prose paragraphs is cut into a beginning (the input) and its
  continuation (the target): the next 1-2 sentences, the rest of the paragraph or the next one,
  or 150-450 words of whole paragraphs. With cut=mid_sentence the input stops inside a sentence.
* gen.text_from_brief: a document is split into its brief and the text the brief introduces: a
  news headline (and perex) and the article, a Wikipedia entry title and its lead, an entry title
  plus a section heading and the section, a web page title and the page text.

Only prose paragraphs are used: a line of at least 6 words with final punctuation and no markup;
headings, list items, navigation and short lines end a run. Optionally (`quality` in the spec)
every window of the used spans that a base language model scored (scripts/corpus_quality.py) must
lie inside the perplexity band of its source group: the quantiles `quality.quantiles` of all
scored windows of that group. Windows under 64 tokens (document ends, starting inside a word) are
ignored, and a span must overlap at least one usable window. The score file must carry a manifest
for the pool's dataset build and the scored text's hash, and the spec must name the scorer it
expects (`quality.scorer`: model, revision, window, max_windows), compared with the manifest; any
mismatch, or a scored document whose text is no longer the scored one, stops the run
(`QualityFileError`) instead of silently dropping documents (see `quality_ok`). That drops broken text and code (high perplexity) and boilerplate,
lists and repetition (low perplexity). Documents without scores are not used then.

The targets are verbatim source spans, so validation recomputes them from the sources. They are
one good answer among many; facts in them beyond the input are not inferable (see the catalogue
limitations).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from czech_bench.text import looks_clean, words

from .. import units
from ..interfaces import LocalGenerator, Reject, configured_values as values_or_default
from ..sample import SpecError
from ..schema import make_instance, source_ref
from .common import DetSampler, clean_kind, main_text
from .tool_annotation import data_path
from ..target_spans import avoided, check_avoid_spec

END_PUNCT = ".!?…"
CLOSERS = "\"“”»)’'"
LONG = (150, 450)
LENGTH_CLASSES = {"short": (40, 120), "medium": (121, 250), "long": (251, 450)}
WEB_COLLECTIONS = {"TenTen-cs-2017", "hplt", "CulturaX", "bubing-crawl-cz-20200901", "bubing-crawl-cz-20230224"}
SKIP_HEADINGS = {"odkazy", "reference", "externí odkazy", "literatura", "související články", "poznámky",
                 "galerie", "fotogalerie", "externí odkaz", "zdroje", "prameny", "bibliografie", "filmografie",
                 "diskografie", "dílo", "díla", "ocenění", "seznam", "obsah", "rodina", "výsledky", "statistiky",
                 "soupiska", "sestava"}
# a window this short (the end of a document, starting inside a word) has no usable perplexity
MIN_WINDOW_TOKENS = 64
TITLE_SEPARATORS = re.compile(r"\s+[|–—]\s+|\s+-\s+|\s+::\s+|\s+»\s+")


# ----------------------------------------------------------------------------- text units

def is_prose(line: str) -> bool:
    """A paragraph of running text: at least 6 words, final punctuation, no markup or tables."""
    s = line.strip()
    if len(words(s)) < 6 or re.search(r"[ \t]{2,}|\t", s):
        return False
    last = s[-1]
    if last not in END_PUNCT and not (last in CLOSERS and len(s) > 1 and s[-2] in END_PUNCT):
        return False
    return looks_clean(s, 0.7)


def is_heading(line: str, max_words: int = 12) -> bool:
    s = line.strip()
    n = len(words(s))
    if not 1 <= n <= max_words or s[-1] in END_PUNCT + ":;,":
        return False
    return s[0].isupper() and not re.search(r"[|{}<>_\\=]|https?:|www\.", s)


def lines(text: str) -> list[tuple[int, int]]:
    return units.line_spans(text)


def prose_runs(text: str, spans: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Maximal runs of consecutive prose lines."""
    runs, cur = [], []
    for a, b in spans:
        if is_prose(text[a:b]):
            cur.append((a, b))
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def n_words(text: str, a: int, b: int) -> int:
    return len(words(text[a:b]))


def balanced(s: str) -> bool:
    """Quotation marks and brackets are closed (the sentence splitter can cut inside a quote)."""
    return s.count("„") == s.count("“") and s.count("(") == s.count(")") and s.count('"') % 2 == 0 \
        and s.count("»") == s.count("«")


# ----------------------------------------------------------------------------- corpus quality

# fields of the score file's manifest that identify what was scored and how
PROVENANCE = ("dataset_version", "dataset_build_sha256", "split", "model", "revision", "window", "max_windows")


# the scorer settings a spec must state (`quality.scorer`), compared with the manifest
SCORER_KEYS = ("model", "revision", "window", "max_windows")


class QualityFileError(ValueError):
    """A score file without provenance, one computed for another dataset build or by another
    scorer than the spec expects, or one whose scored text differs from the pool's."""


def manifest_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.name.removesuffix(".jsonl.gz") + ".manifest.json")


@lru_cache(maxsize=2)
def _quality(path: str, q_lo: float, q_hi: float) -> tuple[dict, dict, dict]:
    """Windows and text hash per document, the perplexity band per source group (only groups
    with usable windows) and the file's manifest."""
    mp = manifest_path(path)
    if not mp.exists():
        raise QualityFileError(f"{path}: no manifest {mp.name} (scripts/corpus_quality.py writes it)")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    missing = [k for k in PROVENANCE if manifest.get(k) in (None, "")]
    if missing:
        raise QualityFileError(f"{mp}: no {', '.join(missing)}")
    docs, by_group = {}, {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("text_sha1"):
                raise QualityFileError(f"{path}: record {r['id']} has no text_sha1")
            g = group_of(r)
            ws = [(a, b, math.exp(nll / n) if n >= MIN_WINDOW_TOKENS else None) for a, b, n, nll in r["windows"]]
            docs[r["id"]] = (g, ws, r["text_sha1"])
            by_group.setdefault(g, []).extend(p for a, b, p in ws if p is not None)
    bands = {}
    for g, ps in by_group.items():
        if ps:                    # a group with no usable window has no band: its spans never pass
            ps.sort()
            bands[g] = (ps[int(q_lo * (len(ps) - 1))], ps[int(q_hi * (len(ps) - 1))])
    return docs, bands, manifest


def group_of(d: dict) -> str:
    return f"{d['source']}/{d.get('collection') or ''}" if d["source"] == "butlcc" else \
        f"{d['source']}/{d['text_origin']}"


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def check_quality_spec(task_id: str, spec: dict) -> dict | None:
    """The manifest of the spec's quality file, after checking that the spec names the scorer
    (`quality.scorer` with SCORER_KEYS) and that the manifest has the same values: a score file
    made by another model, revision or window setting is refused (QualityFileError, or
    SpecError for a spec without `scorer`). None without a configured quality file."""
    q = spec.get("quality")
    if not q:
        return None
    want = q.get("scorer")
    if not isinstance(want, dict) or any(want.get(k) in (None, "") for k in SCORER_KEYS):
        raise SpecError(f"{task_id}: quality.scorer must name {', '.join(SCORER_KEYS)} of the expected scorer")
    lo_q, hi_q = q.get("quantiles", [0.05, 0.85])
    path = str(data_path(q["file"]))
    manifest = _quality(path, float(lo_q), float(hi_q))[2]
    diff = [f"{k} {manifest.get(k)!r} (spec {want[k]!r})" for k in SCORER_KEYS if manifest.get(k) != want[k]]
    if diff:
        raise QualityFileError(f"{path}: scored with {', '.join(diff)}")
    return manifest


def quality_ok(spec: dict, doc: dict, spans: list[tuple[int, int]], ctx=None) -> bool:
    """Every span lies within the scored part of the document, is covered by at least one usable
    window (64 tokens or more), and every usable window overlapping it is inside the group's band.
    Fails closed (QualityFileError) when the provenance does not match: the spec's scorer
    (`check_quality_spec`); with a context, the pool's dataset version and build (a pool without
    a build hash is refused too); a scored document whose text is not the one scored (text_sha1
    of the full text: a source rule's cut keeps the original hash in doc["text_sha1"]). An
    unscored document is not used (False). True without a configured quality file."""
    q = spec.get("quality")
    if not q:
        return True
    manifest = check_quality_spec(spec.get("id", "task"), spec)
    lo_q, hi_q = q.get("quantiles", [0.05, 0.85])
    path = str(data_path(q["file"]))
    docs, bands, _ = _quality(path, float(lo_q), float(hi_q))
    if ctx is not None:
        pool = getattr(ctx, "pool", None)
        for key in ("dataset_build_sha256", "dataset_version"):
            want = getattr(pool, key, None)
            if want is None:
                raise QualityFileError(f"{path}: the pool has no {key}, the score file cannot be matched to it")
            if manifest[key] != want:
                raise QualityFileError(f"{path}: scored on {key} {manifest[key]}, the pool is {want}")
    entry = docs.get(doc["id"])
    if entry is None or not entry[1]:
        return False
    g, ws, sha = entry
    have = doc.get("text_sha1") if doc.get("source_rules") else _doc_sha1(doc["id"], doc["text"])
    if sha != have:
        raise QualityFileError(f"{path}: document {doc['id']} was scored as text_sha1 {sha[:12]}, the pool's "
                               f"text is {str(have)[:12]}")
    if g not in bands:
        return False
    lo, hi = bands[g]
    scored_end = ws[-1][1]
    for a, b in spans:
        if b > scored_end:
            return False
        usable = [p for wa, wb, p in ws if p is not None and wa < b and a < wb]
        if not usable or not all(lo <= p <= hi for p in usable):
            return False
    return True


@lru_cache(maxsize=65536)
def _doc_sha1(doc_id: str, text: str) -> str:
    return text_sha1(text)


# ----------------------------------------------------------------------------- gen.continue

def _sentences(text: str, a: int, b: int) -> list[tuple[int, int]]:
    return [s for s in units.sentence_spans(text, a, b) if a <= s[0] and s[1] <= b]


def _cont_ok(length: str, cut: str) -> bool:
    return not (length == "long" and cut == "mid_sentence")


def _weights(spec: dict, name: str, drawn: str) -> dict:
    v = (spec.get("parameters") or {}).get(name, drawn)
    if isinstance(v, dict) and "choice" in v:
        return {str(k): float(w) for k, w in v["choice"].items()}
    return {str(v): 1.0}


class ContinuationPrefix(DetSampler):
    """A beginning of a prose run and the original continuation of the requested length."""
    name = "continuation_prefix"
    version = "2"
    SUPPORTED = {"length": ("sentence", "paragraph", "long"), "cut": ("sentence_end", "mid_sentence")}

    def check_spec(self, task, spec):
        """Long continuations start at a paragraph, so never with cut=mid_sentence: every
        configured length and cut must have a compatible partner, else the run is refused. The
        quality file must match the spec's scorer (check_quality_spec)."""
        super().check_spec(task, spec)
        check_quality_spec(task["id"], spec)
        lengths = values_or_default(spec, task, "length") or ["paragraph"]
        cuts = values_or_default(spec, task, "cut") or ["sentence_end"]
        for l in lengths:
            if not any(_cont_ok(l, c) for c in cuts):
                raise SpecError(f"{task['id']}: length {l} cannot be generated with cut {cuts}")
        for c in cuts:
            if not any(_cont_ok(l, c) for l in lengths):
                raise SpecError(f"{task['id']}: cut {c} cannot be generated with length {lengths}")

    def make(self, ctx, task, spec, doc, stratum):
        if clean_kind(doc) is None or doc["source"] == "ud":     # UD news: headline merged into the text
            return None
        meta = doc.get("meta") or {}
        if meta.get("prose_fraction") is not None and meta["prose_fraction"] < 0.9:
            return None
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        text = doc["text"]
        rng = ctx.rng(task["id"], "cut", doc["id"])
        params.setdefault("cut", "sentence_end")
        if not _cont_ok(params["length"], params["cut"]):
            # drawn independently; an incompatible pair is drawn again from the configured
            # compatible pairs, weight w(length) * w(cut): the same as rejecting incompatible
            # draws, and never a value the spec does not configure (check_spec guarantees a pair)
            lw, cw = _weights(spec, "length", params["length"]), _weights(spec, "cut", params["cut"])
            pairs = [(l, c) for l in lw for c in cw if _cont_ok(l, c)]
            length, cut = rng.choices(pairs, [lw[l] * cw[c] for l, c in pairs])[0]
            params = {**params, "length": length, "cut": cut}
        lo, hi = spec["length_words"]
        options = []
        for run in prose_runs(text, lines(text)):
            options += self._cuts(text, run, params["length"], (lo, hi))
        if not options:
            return None
        rng.shuffle(options)
        for prefix_start, cut, cont_end, sent in options[:8]:
            pa, pb, ca = prefix_start, cut, cut
            if params.get("cut") == "mid_sentence":
                if sent is None:
                    continue
                ws = list(re.finditer(r"\S+", text[sent[0]:sent[1]]))
                if len(ws) < 8:
                    continue
                k = rng.randrange(int(len(ws) * 0.4), int(len(ws) * 0.7) + 1)
                pb = sent[0] + ws[k - 1].end()
                ca = sent[0] + ws[k].start()
            else:
                while ca < cont_end and text[ca].isspace():
                    ca += 1
                while pb > pa and text[pb - 1].isspace():
                    pb -= 1
            prefix, cont = text[pa:pb], text[ca:cont_end]
            if not lo <= len(words(prefix)) <= hi or not ctx.text_ok(prefix, spec):
                continue
            if not balanced(cont) or (params.get("cut") != "mid_sentence" and not balanced(prefix)):
                continue
            if not quality_ok(spec, doc, [(pa, cont_end)], ctx):
                continue
            return make_instance(task_id=task["id"], parameters=params, input={"text": prefix},
                                 sources=[source_ref(doc, (pa, pb), "main", "text"),
                                          source_ref(doc, (ca, cont_end), "reference", "continuation")],
                                 sampler=self.info(), seed=ctx.seed, strata=stratum)
        return None

    @staticmethod
    def _cuts(text, run, length, prefix_words):
        """(prefix start, cut, continuation end, first continued sentence) candidates in a run."""
        lo, hi = prefix_words
        out = []
        starts = [a for a, _ in run]

        def prefix_start(cut):
            """A paragraph start (latest with at least lo words) or, failing that, a sentence start
            of the first paragraph before the cut, with lo-hi words up to the cut."""
            best = None
            for a in reversed([s for s in starts if s < cut]):
                n = n_words(text, a, cut)
                if n >= lo:
                    best = a if n <= hi else None
                    break
            if best is not None:
                return best
            for pa, pb in run:
                if pa < cut <= pb or pb <= cut:
                    for sa, _ in _sentences(text, pa, pb):
                        if sa < cut and lo <= n_words(text, sa, cut) <= hi:
                            return sa
            return None

        for i, (a, b) in enumerate(run):
            sents = _sentences(text, a, b)
            if length == "long":
                total, end = 0, None
                for c, d in run[i:]:
                    total += n_words(text, c, d)
                    if total > LONG[1]:
                        break
                    if total >= LONG[0]:
                        end = d
                        break
                if end is not None and i > 0:
                    s = prefix_start(a)
                    if s is not None:
                        out.append((s, a, end, None))
                continue
            for j, (sa, sb) in enumerate(sents):
                if sa == a and i == 0:
                    continue                                    # nothing before the run's start
                if length == "sentence":
                    k = j + (2 if j + 1 < len(sents) and len(words(text[sa:sb])) < 12 else 1)
                    end = sents[k - 1][1]
                    if not 5 <= n_words(text, sa, end) <= 80:
                        continue
                else:                                           # paragraph: the rest of it, or the next one
                    end = b
                    if not 20 <= n_words(text, sa, end) <= 200:
                        continue
                s = prefix_start(sa)
                if s is not None:
                    out.append((s, sa, end, (sa, sb)))
        return out


class SourceContinuation(LocalGenerator):
    """The source text after the input: the reference span."""
    name = "source_continuation"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        return {"text": main_text(self.pool, instance, "continuation")}

    def validate(self, rec, target):
        p = []
        src = {s["field"]: s for s in rec["sources"]}
        main, ref = src["text"], src["continuation"]
        doc = self.pool.get(main["doc_id"])["text"]
        if ref["doc_id"] != main["doc_id"] or ref["start"] < main["end"] or doc[main["end"]:ref["start"]].strip():
            p.append("the continuation does not start right after the input")
        n = len(words(target["text"]))
        length = rec["parameters"].get("length")
        if length == "long" and not LONG[0] <= n <= LONG[1]:
            p.append(f"a long continuation of {n} words")
        if length == "sentence" and n > 80:
            p.append(f"a sentence continuation of {n} words")
        if length in ("sentence", "paragraph") and "\n" in target["text"].strip():
            p.append("a sentence or paragraph continuation spans several paragraphs")
        if target["text"].strip() and target["text"].strip() in rec["input"]["text"]:
            p.append("the continuation repeats the input")
        return p


# ----------------------------------------------------------------------------- gen.text_from_brief

def _content_stems(s: str) -> set[str]:
    return {w.lower()[:5] for w in words(s) if len(w) >= 5}


def repeats_title(target: str, title: str) -> bool:
    """The text opens with its own title (the instructions say not to repeat it)."""
    norm = lambda x: re.sub(r"\W+", " ", x).strip().lower()      # noqa: E731
    return norm(target[:len(title) + 40]).startswith(norm(title)[:max(12, int(len(norm(title)) * 0.8))])


def web_title(title: str | None) -> str | None:
    """The page title without the site name after a separator, if what remains is a title."""
    if not title:
        return None
    parts = [p.strip() for p in TITLE_SEPARATORS.split(title) if p.strip()]
    if not parts:
        return None
    t = parts[0]
    n = len(words(t))
    if not 3 <= n <= 15 or not looks_clean(t, 0.7) or t[-1] in ",;:":
        return None
    return t


def take_length(text: str, paras: list[tuple[int, int]], want: str) -> tuple[int, str] | None:
    """The end of the first paragraphs whose word count falls into the wanted length class, or
    into the largest class reachable below it; with the class name."""
    total, ends = 0, []
    for a, b in paras:
        total += n_words(text, a, b)
        if total > LENGTH_CLASSES["long"][1]:
            break
        ends.append((b, total))
    order = list(LENGTH_CLASSES)
    for cls in [want] + list(reversed(order[:order.index(want)])):
        lo, hi = LENGTH_CLASSES[cls]
        fit = [e for e, n in ends if lo <= n <= hi]
        if fit:
            return fit[-1], cls
    return None


def length_class(n: int) -> str | None:
    for k, (lo, hi) in LENGTH_CLASSES.items():
        if lo <= n <= hi:
            return k
    return None


class BriefFromDocument(DetSampler):
    """A document's brief and the text it introduces (see the module docstring)."""
    name = "brief_from_document"
    version = "2"
    SUPPORTED = {"text_type": ("news_article", "encyclopedia_lead", "encyclopedia_section", "web_article"),
                 "given": ("title", "title_lead"), "length": tuple(LENGTH_CLASSES)}

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        check_quality_spec(task["id"], spec)
        check_avoid_spec(task["id"], spec)

    def select(self, ctx, task, spec, doc):
        """(text_type, given, length class, brief fields, target span) of the document, or None:
        the target is balanced and inside the quality band, and does not overlap a target of the
        spec's `avoid_targets` runs (czech_gen.target_spans). Shared with the teacher-brief route
        (czech_gen/teacher_ext/briefs.py)."""
        if doc["text_origin"] != "born_digital":
            return None
        rng = ctx.rng(task["id"], "brief", doc["id"])
        want = rng.choice(list(LENGTH_CLASSES))
        if doc["source"] == "wikipedia":
            kind = "encyclopedia_lead" if rng.random() < 0.5 else "encyclopedia_section"
            made = self._wikipedia(doc, kind, want, rng) or \
                self._wikipedia(doc, "encyclopedia_section" if kind == "encyclopedia_lead" else "encyclopedia_lead",
                                want, rng)
        elif doc["source"] == "butlcc" and doc.get("collection") == "cs_media":
            made = self._news(ctx, task, spec, doc, want)
        elif doc["source"] == "butlcc" and doc.get("collection") in WEB_COLLECTIONS:
            made = self._web(doc, want)
        else:
            return None
        if made is None:
            return None
        target_span = made[4]
        if not balanced(doc["text"][target_span[0]:target_span[1]]) or avoided(spec, doc["id"], target_span) or \
                not quality_ok(spec, doc, [target_span], ctx):
            return None
        return made

    def make(self, ctx, task, spec, doc, stratum):
        made = self.select(ctx, task, spec, doc)
        if made is None:
            return None
        kind, given, cls, fields, target_span = made
        params = self.params(ctx, task, spec, doc, text_type=kind, given=given, length=cls)
        if params is None:
            return None
        inp, sources, derived = {}, [], []
        for name, value in fields.items():
            if isinstance(value, tuple):                      # an extracted span
                inp[name] = doc["text"][value[0]:value[1]]
                sources.append(source_ref(doc, value, "main" if name == "title" else "context", name))
            else:                                             # the catalogue title
                inp[name] = value
                derived.append({"field": name, "kind": "generated", "generator": "document_title",
                                "generator_version": "1", "method": "deterministic", "from": ["target"],
                                "rule": "the document's catalogue title" +
                                        (", without the site name after a separator"
                                         if value != (doc.get("title") or "").strip() else "")})
        lo, hi = spec["length_words"]
        if not all(lo <= len(words(v)) <= hi for v in inp.values()):
            return None
        sources.append(source_ref(doc, target_span, "reference" if any(isinstance(v, tuple) for v in fields.values())
                                  else "context", "target"))
        return make_instance(task_id=task["id"], parameters=params, input=inp, sources=sources,
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)

    # A generated title needs a source context, so a target span whose brief is entirely a
    # catalogue title has the role `context` (it is the primary source); with an extracted brief
    # the target is a `reference`.

    def _news(self, ctx, task, spec, doc, want):
        """The headline is the text's first line when the catalogue title starts with it;
        otherwise the catalogue title (site name removed) and the text from its start."""
        text = doc["text"]
        ls = lines(text)
        if len(ls) < 2:
            return None
        head = text[ls[0][0]:ls[0][1]]
        if is_heading(head, 20) and (doc.get("title") or "").startswith(head):
            title, rest = ls[0], ls[1:]
        else:
            title, rest = web_title(doc.get("title")), ls
            if title is None:
                return None
        given = ctx.parameters(task, spec, doc).get("given", "title")
        run = []
        for a, b in rest:
            if not is_prose(text[a:b]):
                break
            run.append((a, b))
        if given == "title_lead":
            if len(run) < 2 or not 12 <= n_words(text, *run[0]) <= 90:
                given, body = "title", run
            else:
                body = run[1:]
        else:
            body = run
        got = take_length(text, body, want) if body else None
        if got is None or repeats_title(text[body[0][0]:got[0]], title if isinstance(title, str)
                                        else text[title[0]:title[1]]):
            return None
        end, cls = got
        fields = {"title": title}
        if given == "title_lead":
            fields["lead"] = run[0]
        return "news_article", given, cls, fields, (body[0][0], end)

    def _wikipedia(self, doc, kind, want, rng):
        text = doc["text"]
        title = (doc.get("title") or "").strip()
        if not title or len(words(title)) > 12:
            return None
        ls = lines(text)
        if kind == "encyclopedia_lead":   # the lead names its subject first, as Wikipedia does
            lead = []
            for a, b in ls:
                if not is_prose(text[a:b]):
                    break
                lead.append((a, b))
            first = re.sub(r"\s*\(.*\)$", "", title).split()[0].lower()
            if not lead or first not in text[lead[0][0]:lead[0][0] + 200].lower():
                return None
            got = take_length(text, lead, want)
            if got is None:
                return None
            return kind, "title", got[1], {"title": title}, (lead[0][0], got[0])
        options = []
        for i, (a, b) in enumerate(ls[:-1]):
            h = text[a:b].strip()
            if not is_heading(h, 8) or h.lower() in SKIP_HEADINGS or i == 0:
                continue
            body = []
            for c, d in ls[i + 1:]:
                if not is_prose(text[c:d]):
                    break
                body.append((c, d))
            got = take_length(text, body, want) if body else None
            if got is not None and not repeats_title(text[body[0][0]:body[0][1]], h):
                options.append(((a, b), body[0][0], got))
        if not options:
            return None
        head, start, (end, cls) = options[rng.randrange(len(options))]
        return kind, "title", cls, {"title": title, "section": head}, (start, end)

    def _web(self, doc, want):
        meta = doc.get("meta") or {}
        if (meta.get("prose_fraction") or 0) < 0.9:
            return None
        title = web_title(doc.get("title"))
        if title is None:
            return None
        text = doc["text"]
        ls = lines(text)
        # the page repeats its title as a line, possibly after navigation lines: start after it
        k = next((i + 1 for i in range(min(6, len(ls))) if text[ls[i][0]:ls[i][1]].strip().startswith(title)), 0)
        start = next((i for i in range(k, min(k + 3, len(ls))) if is_prose(text[ls[i][0]:ls[i][1]])), None)
        if start is None:
            return None
        body = []
        for a, b in ls[start:]:
            if not is_prose(text[a:b]):
                break
            body.append((a, b))
        if not _content_stems(title) & _content_stems(" ".join(text[a:b] for a, b in body[:2])):
            return None
        if repeats_title(text[body[0][0]:body[0][1]], title):
            return None
        got = take_length(text, body, want)
        if got is None:
            return None
        return "web_article", "title", got[1], {"title": title}, (body[0][0], got[0])


class SourceText(LocalGenerator):
    """The source text the brief introduces."""
    name = "source_text"
    version = "1"
    method = "deterministic"

    def target(self, instance):
        return {"text": main_text(self.pool, instance, "target")}

    def validate(self, rec, target):
        p = []
        n = len(words(target["text"]))
        if length_class(n) != rec["parameters"].get("length"):
            p.append(f"{n} words is not length {rec['parameters'].get('length')}")
        first = target["text"].strip().split("\n", 1)[0].strip()
        if first == rec["input"]["title"].strip() or first == (rec["input"].get("section") or "").strip():
            p.append("the text repeats its title or heading as a line")
        if not balanced(target["text"]):
            p.append("unbalanced quotation marks or brackets")
        if rec["input"].get("lead") and rec["input"]["lead"].strip() in target["text"]:
            p.append("the text repeats the given perex")
        return p


SAMPLERS = [ContinuationPrefix(), BriefFromDocument()]
GENERATORS = [SourceContinuation, SourceText]
TASKS = {"gen.continue": ("continuation_prefix", "source_continuation"),
         "gen.text_from_brief": ("brief_from_document", "source_text")}
