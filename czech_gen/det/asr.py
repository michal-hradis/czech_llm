"""corr.asr_cleanup (#28): synthetic ASR-like noise on clean spoken transcriptions; the
transcription is the target.

Sources: the PDTSC dialogues of UD Czech-PDT (genre spoken; their text is the edited,
"reconstructed" transcription, with UD annotation) and the born-digital psp.cz stenographic
records (1993-, one speech after its speaker line; no annotation). BUT-LCC iDNES comments
(genre spoken) are written text with their own typos and missing diacritics, not a clean
reference, and are not used.

The noise (czech_gen.speech, a recorded plan; transform asr_view):

* **Recognition errors** (type recognition): real-word confusions that sound the same,
  checked against MorfFlex (the replacement must be a standard MorfFlex form that is not a
  spelling variant of the same form): i/y after b f l m p s v z (byli -> bili, výr -> vír),
  mě/mně, the prepositions s/z (and se/ze when UD marks them ADP), and the voicing of a final
  consonant (led -> let). A confusion between two forms of one lemma (dělali -> dělaly) depends on
  agreement: it is used only on a UD l-participle whose subject is expressed in the sentence, never
  on psp.cz text (no annotation), so the target is recoverable from the text. Capitalized words are
  never replaced.
* **Number words** (type number): a cardinal written as a word (tři .. devadesát, nominative or
  accusative form, not part of a compound number) is written in digits, as recognizers do.
* **Disfluencies**: hesitations (ehm, hm, eh, eee, em), the repetition of the next one or two
  words, and false starts (the beginning of the next word, "zá zákon"), inserted between two words
  that no punctuation separates (never at a sentence start). Lexical fillers (no, jako, prostě)
  are not inserted: the transcriptions use them as words, so their removal would not be defined.
* **Punctuation and case**: the input is lower case without punctuation.

Parameters (all of the target follows from them and the plan): `correct_words` (undo the
recognition and number substitutions), `remove_disfluencies` (drop the inserted disfluencies;
when they are kept, a false start is written "zá-" in punctuated text), `restore_punctuation`
(the original punctuation and capitals; otherwise the target stays lower case without
punctuation). At least one of them is true. Everything else is the transcription's own wording:
its colloquial or spoken forms are never standardized. `unchanged_share` of the records give the
clean transcription itself (punctuated, no noise; the edge case), with restore_punctuation true.
No unrecoverable cases are generated: substitutions whose correction the text does not determine
(agreement without an expressed subject) are not made.
"""

from __future__ import annotations

import re

from czech_bench import corrupt

from .. import lexres, units
from ..interfaces import LocalGenerator, Reject
from ..sample import SpecError
from ..schema import make_instance, source_ref
from ..speech import WORD, asr_view_t
from ..transforms import apply as apply_transform
from . import ud
from .agreement import passage_tokens
from .common import DetSampler, check_text_edit, configured_values, main_text, seed_of

HESITATIONS = ("ehm", "hm", "eh", "eee", "em")
NUM_WORDS = {"tři": "3", "čtyři": "4", "pět": "5", "šest": "6", "sedm": "7", "osm": "8", "devět": "9",
             "deset": "10", "jedenáct": "11", "dvanáct": "12", "třináct": "13", "čtrnáct": "14",
             "patnáct": "15", "šestnáct": "16", "sedmnáct": "17", "osmnáct": "18", "devatenáct": "19",
             "dvacet": "20", "třicet": "30", "čtyřicet": "40", "padesát": "50", "šedesát": "60",
             "sedmdesát": "70", "osmdesát": "80", "devadesát": "90"}
NUMBERISH = set(NUM_WORDS) | {"jedna", "jeden", "jedno", "dva", "dvě", "sto", "tisíc", "milion", "milionů", "set",
                              "stě", "sta", "tisíce", "miliony"}
AMBIGUOUS_CONS = set("bflmpsvz")
IY = {"i": "y", "y": "i", "í": "ý", "ý": "í"}
FINAL_VOICING = {"d": "t", "t": "d", "ď": "ť", "ť": "ď", "z": "s", "s": "z", "ž": "š", "š": "ž", "b": "p",
                 "p": "b", "v": "f", "f": "v", "g": "k", "k": "g"}
WHOLE = {"mě": "mně", "mně": "mě", "s": "z", "z": "s"}
ADP_WHOLE = {"se": "ze", "ze": "se"}
# a speech in a psp.cz record starts with the speaker line "Poslanec Jan Novák: ..."
SPEAKER = re.compile(r"(?m)^(?:Předsed|Místopředsed|Poslan|Ministr|Senátor|Prezident|Náměst|Guvernér|Veřejn|"
                     r"Zpravodaj|Člen|Paní|Pan|Generální|Vládní|Ombudsman|Zástup|Předseda|Hejtman|Primátor)"
                     r"[^\n:]{0,100}:[ \t]*")
SAFE = re.compile(r"[\w\s.,?!;:–-]+")
# a short word with a full stop followed by a lower-case word: an abbreviation ("č. 5", "tj. více")
ABBREV = re.compile(r"\b\w{1,4}\.\s+(\w)")
STANDARD_VARIANTS = lexres.STANDARD_VARIANTS

_LEX = None                 # tests set a synthetic lexicon (lexres.MorfFlex's analyze interface)


def lex():
    return _LEX or lexres.morfflex()


def _analyses(form: str) -> set[tuple[str, str]]:
    return {(lem, tag) for lem, tag in lex().analyze(form)
            if len(tag) >= 15 and tag[14] in STANDARD_VARIANTS and tag[0] not in "XF"}


def _case_like(new: str, old: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def spelling_neighbours(low: str) -> set[str]:
    """Forms that sound like `low` (lower case): one i/y swap after an ambiguous consonant, or the
    other voicing of the final consonant (h/ch included)."""
    out = set()
    for k in range(1, len(low)):
        if low[k] in IY and low[k - 1] in AMBIGUOUS_CONS:
            out.add(low[:k] + IY[low[k]] + low[k + 1:])
    if len(low) >= 3:
        if low.endswith("ch"):
            out.add(low[:-2] + "h")
        elif low[-1] == "h":
            out.add(low[:-1] + "ch")
        elif low[-1] in FINAL_VOICING and low[-2] not in FINAL_VOICING and low[-2] not in "hcčřj":
            out.add(low[:-1] + FINAL_VOICING[low[-1]])   # one final obstruent (no cluster)
    out.discard(low)
    return out


def confusions(form: str, tok: dict | None, subject: bool) -> list[str]:
    """Real-word homophones of a word (see the module doc). tok: its UD token, or None for text
    without annotation; subject: the token is an l-participle with an expressed subject."""
    low = form.lower()
    if not form.isalpha() or form[:1].isupper():
        return []
    if tok is not None and tok["upos"] in ("PROPN", "PUNCT", "X", "SYM"):
        return []
    if low in WHOLE:
        return [WHOLE[low]] if low not in ("s", "z") or tok is None or tok["upos"] == "ADP" else []
    if low in ADP_WHOLE:
        return [ADP_WHOLE[low]] if tok is not None and tok["upos"] == "ADP" else []
    if len(low) < 3:
        return []
    mine = _analyses(low)
    if not mine:
        return []
    out = []
    for alt in sorted(spelling_neighbours(low)):
        theirs = _analyses(alt)
        if not theirs or theirs & mine:
            continue                                  # not a word, or a spelling variant of the same form
        if {lem for lem, _ in theirs} & {lem for lem, _ in mine} and not subject:
            continue                                  # agreement confusions need an expressed subject
        out.append(alt)
    return out


def _participle_with_subject(t: dict, toks: list[dict]) -> bool:
    f = t.get("feats") or {}
    if f.get("VerbForm") != "Part" or f.get("Voice") == "Pass":
        return False
    head = t["i"] if t["udeprel"] not in ("aux", "cop") else t["h"]
    return head is not None and any(x["h"] == head and x["udeprel"] == "nsubj" and x["sent"] == t["sent"]
                                    for x in toks)


def speeches(text: str) -> list[tuple[int, int]]:
    """The body of each speech of a psp.cz record (after its speaker line, up to the next one)."""
    heads = list(SPEAKER.finditer(text))
    return [(m.end(), heads[k + 1].start() if k + 1 < len(heads) else len(text)) for k, m in enumerate(heads)]


def usable_text(t: str) -> bool:
    """Plain speech: letters and sentence punctuation only (no digits: the targets write numbers
    in words; no quotes, brackets or stage directions), no abbreviations or acronyms, no dash at
    either end, at least one sentence end."""
    if not SAFE.fullmatch(t) or any(c.isdigit() for c in t) or not re.search(r"[.?!]", t):
        return False
    if any(m.group(1).islower() for m in ABBREV.finditer(t)):
        return False
    if any(sum(c.isupper() for c in w) >= 2 for w in t.split()):
        return False
    return not re.match(r"\s*[-–]", t) and not re.search(r"\s[-–]\s*$", t)


class AsrNoise(DetSampler):
    """A clean spoken span (PDTSC sentences or psp.cz speech sentences, length_words) with a
    recorded ASR-like noise plan."""
    name = "asr_noise"
    version = "1"
    SUPPORTED = {"remove_disfluencies": (False, True), "restore_punctuation": (True, False),
                 "correct_words": (True, False)}
    PARAMS = ("remove_disfluencies", "restore_punctuation", "correct_words")

    def check_spec(self, task, spec):
        super().check_spec(task, spec)
        conf = [configured_values(spec, p) for p in self.PARAMS]
        if all(c is not None and {str(v).lower() for v in c} == {"false"} for c in conf):
            raise SpecError(f"{task['id']}: at least one of {self.PARAMS} must be true")

    # ---------------------------------------------------------------- spans
    def _span(self, ctx, task, spec, doc):
        lo, hi = spec["length_words"]
        u = ctx.u(task["id"], "pos", doc["id"])
        if doc["source"] == "ud":
            sents = ud.anchored_sentences(doc)
            if not sents:
                return None, None
            w = units_window([doc["text"][a:b] for (a, b), _ in sents], (lo, hi), u)
            if w is None:
                return None, None
            span = (sents[w[0]][0][0], sents[w[1] - 1][0][1])
            toks = passage_tokens(doc, span, sentences=ud.anchored_sentences)
            return (span, toks) if toks else (None, None)
        if doc["source"] == "psp" and doc["text_origin"] == "born_digital":
            cands = []
            for a, b in speeches(doc["text"]):
                ss = units.sentence_spans(doc["text"], a, b)
                ss = [(x, y) for x, y in ss if a <= x and y <= b]
                w = units_window([doc["text"][x:y] for x, y in ss], (lo, hi), u)
                if w:
                    cands.append((ss[w[0]][0], ss[w[1] - 1][1]))
            if not cands:
                return None, None
            return cands[int(u * len(cands))], None
        return None, None

    def make(self, ctx, task, spec, doc, stratum):
        span, toks = self._span(ctx, task, spec, doc)
        if span is None:
            return None
        raw = doc["text"][span[0]:span[1]]
        if not usable_text(raw):
            return None
        params = self.params(ctx, task, spec, doc)
        if not any(params.get(p) for p in self.PARAMS):
            return None
        rng = ctx.rng(task["id"], "asr", doc["id"])
        seed = seed_of(ctx, task["id"], "asr", doc["id"])
        src = source_ref(doc, span, "main", "text")
        recipe = {"rule": f"{self.name}-{self.version}", "seed": seed,
                  "lexicon": "synthetic" if _LEX is not None else lexres.provenance("morfflex"),
                  **({"ud": ud.version()} if toks else {})}
        unchanged = rng.random() < float(spec.get("unchanged_share", 0.08))
        if unchanged:
            if configured_values(spec, "restore_punctuation") == [False]:
                return None
            params["restore_punctuation"] = True
            plan = {"subs": [], "inserts": [], "words": "substituted", "disfluencies": True, "punctuation": True,
                    "recipe": recipe}
        else:
            subs, inserts = self.plan(raw, toks, rng, spec)
            plan = {"subs": subs, "inserts": inserts, "words": "substituted", "disfluencies": True,
                    "punctuation": False, "recipe": recipe}
        text = apply_transform("asr_view", raw, plan)
        return make_instance(task_id=task["id"], parameters=params, input={"text": text}, sources=[src],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "text", "kind": "transform", "transform": "asr_view",
                                       "params": plan}])

    # ---------------------------------------------------------------- noise plan
    def plan(self, raw: str, toks: list[dict] | None, rng, spec) -> tuple[list, list]:
        words = list(WORD.finditer(raw))
        by_start = {t["start"]: t for t in toks or []}
        lows = [m.group().lower() for m in words]
        cands = []                                       # (index, replacement, type)
        for k, m in enumerate(words):
            tok = by_start.get(m.start())
            if toks is not None and (tok is None or tok["end"] != m.end()):
                continue                                 # the word is not one UD token
            low = lows[k]
            if low in NUM_WORDS and (tok is None or tok["upos"] == "NUM") and \
                    (tok is None or (tok["feats"].get("Case") or "Nom") in ("Nom", "Acc")) and \
                    not any(0 <= j < len(lows) and (lows[j] in NUMBERISH or lows[j].isdigit()) for j in (k - 1, k + 1)) and \
                    not (k + 2 < len(lows) and lows[k + 1] == "a" and lows[k + 2] in NUMBERISH):
                cands.append((k, NUM_WORDS[low], "number"))
                continue
            subject = tok is not None and _participle_with_subject(tok, toks)
            for alt in confusions(m.group(), tok, subject):
                cands.append((k, _case_like(alt, m.group()), "recognition"))
        rng.shuffle(cands)
        n = len(words)
        rate_sub = float(rng.uniform(*spec.get("substitution_rate", [0.02, 0.08])))
        want = min(len(cands), max(0, round(n * rate_sub + rng.random() - 0.5)))
        chosen, used = [], set()
        for k, rep, kind in cands:
            if len(chosen) >= want:
                break
            if k in used:
                continue
            used.add(k)
            chosen.append([words[k].start(), words[k].end(), rep, kind])
        # disfluencies: before word k (k > 0) when only whitespace separates it from word k-1
        slots = [k for k in range(1, n) if not raw[words[k - 1].end():words[k].start()].strip()
                 and k not in used]
        rng.shuffle(slots)
        rate_dis = float(rng.uniform(*spec.get("disfluency_rate", [0.02, 0.08])))
        want = min(len(slots), max(0, round(n * rate_dis + rng.random() - 0.5)))
        inserts, near = [], set()
        for k in slots:
            if len(inserts) >= want:
                break
            if k in near:
                continue
            r = rng.random()
            w = words[k].group()
            if r < 0.45:
                tok, kind = rng.choice(HESITATIONS), "hesitation"
            elif r < 0.8:
                two = k + 1 < n and k + 1 not in used and not raw[words[k].end():words[k + 1].start()].strip() \
                    and rng.random() < 0.35
                tok = raw[words[k].start():words[k + 1].end()] if two else w
                tok, kind = " ".join(tok.split()), "repetition"
            else:
                frag = fragment(w)
                if not frag:
                    continue
                tok, kind = frag, "fragment"
            inserts.append([words[k].start(), tok, kind])
            near.update((k - 1, k, k + 1))
        return sorted(chosen), sorted(inserts)


def fragment(word: str) -> str | None:
    """The beginning of a word as a false start: up to its first vowel after a consonant onset
    (pro-, zá-), at least two letters and at least two letters shorter than the word."""
    if len(word) < 5 or not word.isalpha():
        return None
    m = re.match(r"[^aeiouyáéíóúůýě]*[aeiouyáéíóúůýě]", word.lower())
    if not m:
        return None
    k = max(2, m.end())
    return word[:k] if k <= len(word) - 2 else None


def units_window(texts: list[str], n_words: tuple[int, int], u: float):
    from czech_bench.text import window
    return window(texts, n_words, u, " ")


def word_edits(src: str, tgt: str) -> list[dict]:
    """corrupt.word_edits, with a deleted token taking its following space along (or the
    preceding one at the end), so that applying the edits gives tgt exactly."""
    out = []
    for e in corrupt.word_edits(src, tgt):
        if e["replacement"] == "":
            s, t = e["start"], e["end"]
            while t < len(src) and src[t].isspace():
                t += 1
            if t == e["end"]:
                while s > 0 and src[s - 1].isspace():
                    s -= 1
            e = {"original": src[s:t], "replacement": "", "start": s, "end": t}
        out.append(e)
    return out


class AsrTranscript(LocalGenerator):
    """The transcription view the parameters ask for (czech_gen.speech); edits are the word
    alignment of the input to it."""
    name = "asr_transcript"
    version = "1"
    method = "deterministic"
    tools = {"align": "czech_bench.corrupt.word_edits", "noise": "czech_gen.speech.asr_view"}

    def _plan(self, instance):
        d = next((d for d in instance.get("derived") or [] if d["field"] == "text"
                  and d.get("transform") == "asr_view"), None)
        if d is None:
            raise Reject("the input has no recorded asr_view plan")
        return d["params"]

    def target(self, instance):
        p = instance["parameters"]
        plan = self._plan(instance)
        raw = main_text(self.pool, instance)
        text = asr_view_t(raw, plan["subs"], plan["inserts"],
                          words="original" if p.get("correct_words", True) else "substituted",
                          disfluencies=not p.get("remove_disfluencies", False),
                          punctuation=bool(p.get("restore_punctuation", True)))
        return {"text": text, "edits": word_edits(instance["input"]["text"], text)}

    def validate(self, rec, target):
        problems = check_text_edit(rec["input"]["text"], target)
        plan = self._plan(rec)
        p = rec["parameters"]
        if not any(p.get(k) for k in AsrNoise.PARAMS):
            problems.append("no operation is requested")
        if plan["punctuation"] and (plan["subs"] or plan["inserts"]):
            problems.append("a punctuated input carries noise")
        if p.get("restore_punctuation") is False and target["text"] != target["text"].lower():
            problems.append("the target keeps capitals although punctuation and case are not restored")
        return problems


SAMPLERS = [AsrNoise()]
GENERATORS = [AsrTranscript]
TASKS = {"corr.asr_cleanup": ("asr_noise", "asr_transcript")}
