"""Deterministic corruptions of clean text with known references (#4 reference tasks).

* `ocr_noise`: character-level OCR confusions (ocr_noise_model of tasks/resources.yaml).
* `spelling_errors`: typical Czech spelling errors and typos, never producing a known word.
* `reflow`: narrow-column layout with line-end hyphenation and occasional word-boundary errors.

Every function takes a `random.Random` seeded from the case id, so a case is reproducible from
the benchmark spec alone. The confusion classes of the OCR model were chosen from the alignment of
the 123 semANT OCR excerpts with their Wikisource transcriptions in the v0.2 *train* split
(`czech-bench ocr-stats`): missing diacritics and dropped or doubled letters dominate; quotation
marks and s/z differences there are edition differences, not OCR errors, and are left out.
"""

from __future__ import annotations

import random
import re

from .text import strip_diacritics

# (clean, ocr, weight). Diacritics loss is the most frequent real error.
OCR_CONFUSIONS: list[tuple[str, str, float]] = [
    *[(c, strip_diacritics(c), 6.0) for c in "áíéěýůúčšžřťďň"],
    ("ě", "é", 1.0), ("ů", "ú", 1.0), ("i", "í", 1.5), ("a", "á", 1.0), ("e", "é", 1.0), ("y", "ý", 0.8),
    ("rn", "m", 2.0), ("m", "rn", 2.0), ("li", "h", 1.0), ("h", "li", 1.0), ("ni", "m", 0.7),
    ("c", "e", 1.5), ("e", "c", 1.5), ("n", "u", 1.5), ("u", "n", 1.5), ("l", "1", 1.0), ("i", "l", 1.2),
    ("l", "i", 1.2), ("t", "f", 0.8), ("f", "t", 0.5), ("o", "0", 0.4), ("O", "0", 0.4), ("I", "l", 0.6),
    ("cl", "d", 0.7), ("d", "cl", 0.7), ("k", "lc", 0.4), ("v", "y", 0.8), ("y", "v", 0.8), ("b", "h", 0.6),
    ("h", "b", 0.6), ("a", "s", 0.4), ("s", "a", 0.4), ("ř", "f", 0.6), ("š", "s", 1.0), ("č", "e", 0.6),
    ("ž", "z", 1.0), ("é", "c", 0.3), ("í", "f", 0.4),
]
# letter dropped / doubled, spurious punctuation, broken or glued words
OCR_OTHER = {"drop": 2.5, "double": 0.5, "spurious": 0.4, "split_word": 0.8, "merge_words": 0.8}
NOISE_LEVELS = {"light": 0.02, "medium": 0.05, "heavy": 0.10}     # target CER of the input


def ocr_noise(text: str, cer: float, rng: random.Random) -> str:
    """Corrupt `text` until roughly `cer` of its characters are affected. Line breaks and the
    line structure are kept; only letters inside words are changed."""
    chars = list(text)
    n_target = max(1, round(cer * len(text)))
    total_w = sum(w for _, _, w in OCR_CONFUSIONS) + sum(OCR_OTHER.values())
    done, tries, touched = 0, 0, set()
    while done < n_target and tries < 50 * n_target:
        tries += 1
        i = rng.randrange(len(chars))
        if i in touched or not chars[i].isalpha():
            continue
        x = rng.random() * total_w
        for clean, ocr, w in OCR_CONFUSIONS:
            x -= w
            if x < 0:
                L = len(clean)
                if "".join(chars[i:i + L]) == clean and not touched & set(range(i, i + L)):
                    chars[i] = ocr
                    for k in range(1, L):
                        chars[i + k] = ""
                    touched.update(range(i, i + L))
                    done += max(L, len(ocr))
                break
        else:
            kind = None
            for k, w in OCR_OTHER.items():
                x -= w
                if x < 0:
                    kind = k
                    break
            kind = kind or "drop"
            if kind == "drop" and i + 1 < len(chars) and chars[i + 1].isalpha():
                chars[i] = ""
            elif kind == "double":
                chars[i] = chars[i] * 2
            elif kind == "spurious":
                chars[i] = chars[i] + rng.choice([".", ",", "'", "’"])
            elif kind == "split_word" and i + 1 < len(chars) and chars[i + 1].isalpha():
                chars[i] = chars[i] + " "
            elif kind == "merge_words" and i + 1 < len(chars) and chars[i + 1] == " " \
                    and i + 2 < len(chars) and chars[i + 2].isalpha():
                chars[i + 1] = ""
                touched.add(i + 1)
            else:
                continue
            touched.add(i)
            done += 1
    return "".join(chars)


# ------------------------------------------------------------------------- spelling

# Rule-based Czech spelling errors: (pattern, replacement, error type). Applied to one word.
SPELLING_RULES: list[tuple[str, str, str]] = [
    (r"(?<=[bflmpsvz])y", "i", "i_y"), (r"(?<=[bflmpsvz])i", "y", "i_y"),
    (r"(?<=[bflmpsvz])ý", "í", "i_y"), (r"(?<=[bflmpsvz])í", "ý", "i_y"),
    (r"(?<=[hkrdtnc])y", "i", "i_y"), (r"(?<=[žščřcj])i", "y", "i_y"),
    (r"mně", "mě", "mne_me"), (r"mě", "mně", "mne_me"),
    (r"bě", "bje", "bje_be"), (r"vě", "vje", "bje_be"), (r"pě", "pje", "bje_be"),
    (r"(?<=\w)ů", "ú", "u_ring"), (r"^ú", "ů", "u_ring"),
    (r"^s(?=[bdghvzž])", "z", "prefix_s_z"), (r"^z(?=[kpstch])", "s", "prefix_s_z"),
    (r"nn", "n", "doubled"), (r"(?<=[aeiouáéíóúůy])n(?=[aeiouáéíóúůy])", "nn", "doubled"),
]
KEYBOARD_NEIGHBOURS = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "rzg", "z": "tuh", "u": "zij", "i": "uok", "o": "ipl",
    "p": "ol", "a": "qsy", "s": "adw", "d": "sfe", "f": "dgr", "g": "fht", "h": "gjz", "j": "hku", "k": "jli",
    "l": "kop", "y": "xas", "x": "ycs", "c": "xvd", "v": "cbf", "b": "vng", "n": "bmh", "m": "nj",
}


def _typo(w: str, rng: random.Random) -> str | None:
    if len(w) < 4:
        return None
    i = rng.randrange(1, len(w) - 1)
    kind = rng.choice(["swap", "drop", "neighbour", "double"])
    if kind == "swap" and w[i] != w[i + 1]:
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if kind == "drop":
        return w[:i] + w[i + 1:]
    if kind == "neighbour" and w[i].lower() in KEYBOARD_NEIGHBOURS:
        return w[:i] + rng.choice(KEYBOARD_NEIGHBOURS[w[i].lower()]) + w[i + 1:]
    if kind == "double":
        return w[:i] + w[i] + w[i:]
    return None


def corrupt_word(w: str, rng: random.Random, vocab: set[str] | None) -> tuple[str, str] | None:
    """A misspelling of w that is not itself a known word (vocab, case-folded), and its type."""
    cands: list[tuple[str, str]] = []
    lw = w.lower()
    for pat, rep, typ in SPELLING_RULES:
        for m in re.finditer(pat, lw):
            new = lw[:m.start()] + rep + lw[m.end():]
            cands.append((new, typ))
    t = _typo(lw, rng)
    if t:
        cands.append((t, "typo"))
    rng.shuffle(cands)
    for new, typ in cands:
        if new == lw or (vocab is not None and new in vocab):
            continue
        if w[:1].isupper():
            new = new[:1].upper() + new[1:]
        return new, typ
    return None


def spelling_errors(text: str, n: int, rng: random.Random, vocab: set[str] | None) -> tuple[str, list[dict]]:
    """Introduce n misspelled words. Returns (corrupted text, edits from corrupted to clean)."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\W\d_]{3,}", text)]
    rng.shuffle(spans)
    chosen: list[tuple[int, int, str, str]] = []
    for s, e in spans:
        if len(chosen) >= n:
            break
        w = text[s:e]
        if w.isupper() and len(w) > 1:          # acronyms
            continue
        c = corrupt_word(w, rng, vocab)
        if c:
            chosen.append((s, e, c[0], c[1]))
    chosen.sort()
    out, cur, edits, shift = [], 0, [], 0
    for s, e, new, typ in chosen:
        out.append(text[cur:s])
        out.append(new)
        start = s + shift
        edits.append({"original": new, "replacement": text[s:e], "start": start, "end": start + len(new), "type": typ})
        shift += len(new) - (e - s)
        cur = e
    out.append(text[cur:])
    return "".join(out), edits


# ------------------------------------------------------------------------- layout

def _hyphenator():
    import pyphen
    return pyphen.Pyphen(lang="cs_CZ")


def reflow(paragraphs: list[str], width: int, rng: random.Random, boundary_errors: int = 0,
           hyphenate: bool = True) -> str:
    """Lay paragraphs out in lines of about `width` characters, hyphenating words at line ends
    (Czech patterns; not with hyphenate=False), as in a printed column. Words with a real hyphen
    are never split.
    `boundary_errors` words are glued to their neighbour or split, as OCR does on tight
    typesetting. Paragraphs stay separated by a blank line."""
    hy = _hyphenator()
    out_pars = []
    for p in paragraphs:
        ws = p.split()
        if boundary_errors:
            idx = list(range(len(ws) - 1))
            rng.shuffle(idx)
            for i in sorted(idx[:boundary_errors], reverse=True):
                if not (ws[i].isalpha() and ws[i + 1].isalpha()):
                    continue
                if rng.random() < 0.5:
                    ws[i:i + 2] = [ws[i] + ws[i + 1]]
                elif len(ws[i]) >= 6:
                    k = rng.randrange(2, len(ws[i]) - 2)
                    ws[i:i + 1] = [ws[i][:k], ws[i][k:]]
        lines, cur = [], ""
        for w in ws:
            cand = (cur + " " + w) if cur else w
            if len(cand) <= width:
                cur = cand
                continue
            room = width - len(cur) - (2 if cur else 1)
            split = None
            if hyphenate and room >= 2 and "-" not in w and w.isalpha():
                for left, right in hy.iterate(w):
                    if len(left) <= room and len(left) >= 2 and len(right) >= 2:
                        split = (left, right)
                        break
            if split:
                lines.append(((cur + " ") if cur else "") + split[0] + "-")
                cur = split[1]
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        out_pars.append("\n".join(lines))
    return "\n\n".join(out_pars)


# ------------------------------------------------------------------------- edits

def word_edits(src: str, tgt: str) -> list[dict]:
    """Edits that turn src into tgt at whitespace-token granularity, with offsets into src.

    Each edit replaces whole source tokens: {original, replacement, start, end}. A pure insertion
    is attached to the neighbouring source token, so every edit has a non-empty original (the
    edit_list rendering cannot express insertions). Adjacent changed tokens form one edit."""
    from rapidfuzz.distance import Levenshtein
    toks_s = [(m.start(), m.end()) for m in re.finditer(r"\S+", src)]
    toks_t = [(m.start(), m.end()) for m in re.finditer(r"\S+", tgt)]
    a = [src[s:e] for s, e in toks_s]
    b = [tgt[s:e] for s, e in toks_t]
    if not a:
        return []
    ranges: list[list] = []                # [i1, i2, j1, j2, one_to_one]
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            continue
        i1, i2, j1, j2 = op.src_start, op.src_end, op.dest_start, op.dest_end
        if op.tag == "replace" and i2 - i1 == j2 - j1:      # one edit per substituted token
            ranges.extend([i1 + k, i1 + k + 1, j1 + k, j1 + k + 1, True] for k in range(i2 - i1))
            continue
        if i1 == i2:                        # insertion: take the previous (or next) token along
            if i1 > 0:
                i1, j1 = i1 - 1, j1 - 1
            else:
                i2, j2 = 1, j2 + 1
        ranges.append([i1, i2, j1, j2, False])
    merged: list[list] = []
    for r in ranges:                        # merge overlapping ranges, and touching ones when a
        if merged:                          # token was split, merged, inserted or deleted
            p = merged[-1]
            touching = r[0] <= p[1] and r[2] <= p[3] and not (r[4] and p[4])
            if r[0] < p[1] or r[2] < p[3] or touching:
                p[1], p[3], p[4] = max(p[1], r[1]), max(p[3], r[3]), False
                continue
        merged.append(list(r))
    ranges = [r[:4] for r in merged]
    edits = []
    for i1, i2, j1, j2 in ranges:
        s, e = toks_s[i1][0], toks_s[i2 - 1][1]
        rep = tgt[toks_t[j1][0]:toks_t[j2 - 1][1]] if j2 > j1 else ""
        edits.append({"original": src[s:e], "replacement": rep, "start": s, "end": e})
    return edits
