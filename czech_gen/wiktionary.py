"""The Czech Wiktionary as a lexical resource (#34): senses, usage examples, per-sense relations,
phrases and inflected forms of the Czech entries of the pinned pages-articles dump
(`lexres.RESOURCES["wiktionary"]`, CC BY-SA 4.0).

**Parsing** (`parse_page`, `entries`): only the `== čeština ==` section of main-namespace pages.
One entry per part-of-speech block (`=== podstatné jméno (1) ===`; homonym blocks are separate
entries with the same title and part of speech). Per entry:

* senses: the `# ` lines of `==== význam ====`, as plain text (links resolved, italics and
  `{{Upřesnění}}` kept as text, references removed) with the `{{Příznaky|cs|...}}` labels taken
  apart; a sense whose text still has an unknown template after cleaning is kept but marked
  unclean (`clean: False`), one that describes a grammatical form of another word (form pages:
  "genitiv množného čísla podstatného jména most") is marked `form: True`; `usable()` senses are
  clean and not forms;
* examples: the `#* {{Příklad|cs|...}}` lines under a sense, as plain text with the bold
  (`'''...'''`) spans, which mark the headword in the example;
* synonyms / antonyms: the `# ` lines of `==== synonyma ====` / `==== antonyma ====`, aligned
  with the senses by position (only when the numbers of lines and senses agree; `*` bullets only
  for an entry with one sense). `—` is "no item listed" (not "none exists"); items with a label
  (`{{Příznak2|hovor.}} ...`) are kept apart as `labelled` (a register or meaning shift), never
  as plain synonyms;
* phrases: titles linked from `fráze a idiomy`, `přísloví, ...` and `slovní spojení` lists;
* forms: the values of the inflection tables (`Substantivum (cs)`, `Adjektivum (cs)`, ...).

**Cache** (`index()`): the parsed entries, pickled under `generation/cache/` with the dump's
sha256 and the parser's FORMAT; the dump is checked against its manifest first
(`lexres.checked`), so a cache of another dump or parser version is rebuilt.

**Documents** (`documents()`): every entry with at least one clean sense becomes a resource
document for the SourcePool (`pool.SourcePool.add_resource_documents`): the entry rendered as
plain text (title, part of speech, numbered senses, each followed by its examples), with the
character spans of every definition and example in `doc["wiktionary"]`, so records quote it by
spans like any dataset document. The split of a document follows a hash of its title (test
~10 %, validation ~5 %, train the rest), so the test lemmas are never read by generation (the
pool reads train only) and stay available for evaluation.

Licence: CC BY-SA 4.0 (texts; `LICENSE`, on every document with `redistribution: allowed`, so
the texts may go to a hosted teacher); generated targets do not inherit it (project decision).
Provenance: every document names the resource, the dump version, URL and sha256 (`resource`),
the page URL and the `text_sha1` of its text; the pool refuses a document whose split, component
or licence is not what `document()` makes of its title (`check_document`), and records the
licences with the resource (`SourcePool.provenance()`).
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import html
import pickle
import re
from functools import lru_cache
from pathlib import Path

from czech_bench.text import strip_diacritics

from . import lexres

FORMAT = 2
SOURCE = "wiktionary"

# relation sections aligned with the senses
RELATIONS = {"synonyma": "synonyms", "antonyma": "antonyms"}
PHRASE_SECTIONS = ("fráze a idiomy", "přísloví, úsloví a pořekadla", "přísloví, rčení a pořekadla",
                   "přísloví, rčení, úsloví a pořekadla", "slovní spojení")
# part-of-speech headings of multiword expressions (pages whose title is the expression)
PHRASE_POS = ("idiom", "fráze", "přísloví", "rčení", "úsloví", "pořekadlo", "slovní spojení")
TABLES = ("Substantivum (cs)", "Adjektivum (cs)", "Sloveso (cs)", "Stupňování (cs)", "Zájmeno (cs)",
          "Zájmeno adj (cs)", "Číslovka (cs)", "Číslovka adj (cs)")
# labels of senses that are archaic or obsolete (zastaralé, archaické, dříve, staročeské)
ARCHAIC = ("zast.", "arch.", "dř.", "stč.", "zastar.", "poněk. zast.")
# the labels shown in a definition, written out (others are shown as Wiktionary abbreviates them)
LABEL_TEXT = {
    "přen.": "přeneseně", "zast.": "zastarale", "arch.": "archaicky", "kniž.": "knižně",
    "hovor.": "hovorově", "expr.": "expresivně", "ob.": "obecně česky", "nář.": "nářečně",
    "hanl.": "hanlivě", "zdrob.": "zdrobněle", "řidč.": "řidčeji", "slang.": "slangově",
    "vulg.": "vulgárně", "zř.": "zřídka", "dř.": "dříve", "bás.": "básnicky", "žert.": "žertovně",
    "iron.": "ironicky", "odb.": "odborně", "lid.": "lidově", "fam.": "familiárně", "zhrub.": "zhruběle",
    "poněk. zast.": "poněkud zastarale", "med.": "lékařství", "práv.": "právo", "náb.": "náboženství",
    "hist.": "historie", "sport.": "sport", "hud.": "hudba", "jaz.": "jazykověda", "chem.": "chemie",
    "fyz.": "fyzika", "mat.": "matematika", "bot.": "botanika", "zool.": "zoologie", "biol.": "biologie",
    "tech.": "technika", "infor.": "informatika", "ekon.": "ekonomie", "astr.": "astronomie",
    "voj.": "vojenství", "anat.": "anatomie", "gastr.": "gastronomie", "elektr.": "elektrotechnika",
    "pol.": "politika", "neol.": "neologismus", "dom.": "domácky", "okaz.": "příležitostně",
}
# a definition that describes a grammatical form of another word (form pages: "genitiv množného
# čísla podstatného jména most"), not a meaning
_FORM_DEF = re.compile(r"\b(?:nominativ|genitiv|dativ|akuzativ|vokativ|lokál|instrumentál|komparativ|superlativ|"
                       r"příčestí|přechodník|infinitiv|imperativ|osob[aye]|čísl[oa]|tvar|způsob[ua]?|čas[ua]?|"
                       r"stupeň|rod[ua]?)\b.*\b(?:podstatného jména|přídavného jména|adjektiva|substantiva|slovesa|"
                       r"zájmena|číslovky|příslovce|verba)\b", re.I)


# function words left out of the content stems of a definition or gloss
STOP = set("a i o u v ve k ke s se si z ze na do od po za pro při nad pod před mezi bez je jsou být byl "
           "nebo či ani že aby když jako jak co kdo který která které to ten ta tento tato něco někdo "
           "něčeho někoho něčím někým něčemu někomu něm něj svůj své svou jeho její jejich".split())
_STEM_WORD = re.compile(r"[^\W\d_]+")


def stems(text: str) -> set[str]:
    """Content-word stems: the first 4 letters of words of 3+ letters, without diacritics, lower
    case, stop words removed."""
    out = set()
    for w in _STEM_WORD.findall(text.lower()):
        if len(w) < 3 or w in STOP:
            continue
        out.add(strip_diacritics(w)[:4])
    return out


def gloss_overlap(a: str, b: str) -> float:
    """Content stems two definitions share, as a share of the smaller stem set (1.0 when one
    definition's content words are all in the other; 0.0 when either has none)."""
    sa, sb = stems(a), stems(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def is_form_definition(text: str) -> bool:
    return bool(_FORM_DEF.search(text))


def usable(sense: dict) -> bool:
    """A sense samplers may show as a meaning: clean markup, not a grammatical-form description."""
    return bool(sense.get("clean")) and not sense.get("form")

_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", re.S)
_LINK = re.compile(r"\[\[([^\[\]|]*)\|([^\[\]]*)\]\]|\[\[([^\[\]|]*)\]\]")
_H = re.compile(r"^(={2,5})\s*(.*?)\s*\1\s*$")


# ----------------------------------------------------------------------------- wiki markup

def split_params(s: str) -> list[str]:
    """Template parameters split on `|` outside nested [[...]] and {{...}}."""
    out, cur, depth = [], [], 0
    i = 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1
            cur.append(two)
            i += 2
            continue
        if two in ("]]", "}}") and depth:
            depth -= 1
            cur.append(two)
            i += 2
            continue
        if s[i] == "|" and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(s[i])
        i += 1
    out.append("".join(cur))
    return out


def templates(s: str) -> list[tuple[int, int, str, list[str]]]:
    """Top-level templates of s: (start, end, name, parameters)."""
    out, i = [], 0
    while True:
        a = s.find("{{", i)
        if a < 0:
            return out
        depth, j = 0, a
        while j < len(s):
            if s.startswith("{{", j):
                depth += 1
                j += 2
            elif s.startswith("}}", j):
                depth -= 1
                j += 2
                if depth == 0:
                    break
            else:
                j += 1
        if depth:
            return out
        parts = split_params(s[a + 2:j - 2])
        out.append((a, j, parts[0].strip(), parts[1:]))
        i = j


def plain(s: str) -> tuple[str, list[list[int]], bool]:
    """(plain text, bold spans in it, clean). Links resolve to their label, `{{Upřesnění|x}}` to
    "(x)", italics are dropped as markup, references and comments removed; any other template
    makes the text unclean (it is removed, and the caller decides)."""
    s = _REF.sub("", s)
    clean = True
    out, last = [], 0
    for a, b, name, params in templates(s):
        out.append(s[last:a])
        if name == "Upřesnění" and params:
            out.append("(" + ", ".join(p.strip() for p in params if p.strip()) + ")")
        elif name in ("Příznaky",):
            pass                                   # labels are taken apart by the caller
        else:
            clean = False
        last = b
    out.append(s[last:])
    s = "".join(out)
    for _ in range(3):
        s = _LINK.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(3), s)
    s = re.sub(r"<br\s*/?>", " ", s)
    s = re.sub(r"</?(?:sup|sub|small|span|nowiki|u|i|b)[^>]*>", "", s)
    s = html.unescape(s).replace("\xa0", " ")
    if "<" in s or "[[" in s or "{{" in s or "}}" in s or "]]" in s:
        clean = False
    # bold spans ('''x'''), then italics (''x'') as plain text
    text, bold, i = [], [], 0
    pos, start = 0, None
    parts = re.split(r"('''|'')", s)
    for p in parts:
        if p == "'''":
            if start is None:
                start = pos
            else:
                bold.append([start, pos])
                start = None
        elif p == "''":
            continue
        else:
            text.append(p)
            pos += len(p)
    t = "".join(text)
    # collapse whitespace, keeping the bold spans
    res, mapping = [], []
    prev_space = True
    for k, ch in enumerate(t):
        if ch.isspace():
            if not prev_space:
                res.append(" ")
                mapping.append(k)
            prev_space = True
        else:
            res.append(ch)
            mapping.append(k)
            prev_space = False
    while res and res[-1] == " ":
        res.pop()
        mapping.pop()
    new = "".join(res)

    def remap(x: int) -> int:
        for j, k in enumerate(mapping):
            if k >= x:
                return j
        return len(mapping)

    spans = []
    for a, b in bold:
        na, nb = remap(a), remap(b)
        while na < nb and new[na] == " ":
            na += 1
        while nb > na and new[nb - 1] == " ":
            nb -= 1
        if na < nb:
            spans.append([na, nb])
    return new, spans, clean


def _labels(line: str) -> tuple[list[str], str]:
    """The {{Příznaky|cs|...}} labels of a definition line and the line without them."""
    labels = []
    for a, b, name, params in templates(line):
        if name == "Příznaky":
            labels += [p.strip() for p in params[1:] if p.strip()]
    return labels, line


def _items(line: str) -> tuple[list[str], list[str]]:
    """(plain items, labelled items) of a relation line: links separated by commas; an item after
    a {{Příznak2|...}} label is labelled."""
    line = _REF.sub("", line)
    plain_items, labelled = [], []
    for chunk in re.split(r"[,;]", line):
        lab = "Příznak2" in chunk or "Příznaky" in chunk or "''" in chunk
        names = [m.group(1) or m.group(3) for m in _LINK.finditer(chunk)]
        names = [n.strip() for n in names if n and n.strip() and ":" not in n]
        if not names:
            continue
        # an item is the whole linked chunk ("[[rovná se]]" or "[[být]] [[pod]] ...")
        item = " ".join(n for n in names)
        (labelled if lab else plain_items).append(item)
    return plain_items, labelled


def _table_forms(block: str) -> list[str]:
    forms = []
    for a, b, name, params in templates(block):
        if name not in TABLES:
            continue
        for p in params:
            if "=" not in p:
                continue
            v = p.split("=", 1)[1]
            v = _LINK.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(3), v)
            v = re.sub(r"<[^>]+>|\{\{[^}]*\}\}", " ", v)
            for f in re.split(r"[/,]", v):
                f = f.strip()
                if f and re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+)*", f):
                    forms.append(f)
    return sorted(set(forms))


# ----------------------------------------------------------------------------- pages

def czech_section(text: str) -> str | None:
    m = re.search(r"^== *čeština *==\s*$(.*?)(?=^== *[^=]|\Z)", text, re.M | re.S)
    return m.group(1) if m else None


def parse_page(title: str, text: str) -> list[dict]:
    """The entries of a page's Czech section (see the module docstring)."""
    cs = czech_section(text)
    if cs is None:
        return []
    lines = cs.split("\n")
    # blocks: level-3 headings that are parts of speech (not výslovnost, dělení, etymologie, ...)
    blocks, cur = [], None
    for ln in lines:
        m = _H.match(ln)
        if m and len(m.group(1)) == 3:
            name = _REF.sub("", m.group(2)).strip()
            pos = re.sub(r"\s*\(\d+\)\s*$", "", name).strip()
            num = re.search(r"\((\d+)\)\s*$", name)
            if pos in ("výslovnost", "dělení", "etymologie", "varianty", "externí odkazy", "poznámky",
                       "homofony", "související", "synonyma", "antonyma", "výslovnost a dělení"):
                cur = None
                continue
            cur = {"pos": pos, "block": int(num.group(1)) if num else 0, "lines": []}
            blocks.append(cur)
            continue
        if cur is not None:
            cur["lines"].append(ln)
    out = []
    for b in blocks:
        e = _parse_block(title, b)
        if e is not None:
            out.append(e)
    return out


def _sections(lines: list[str]) -> dict[str, list[str]]:
    secs: dict[str, list[str]] = {}
    name = None
    for ln in lines:
        m = _H.match(ln)
        if m:
            name = re.sub(r"\s*\(\d+\)\s*$", "", m.group(2)).strip()
            secs.setdefault(name, [])
            continue
        if name is not None:
            secs[name].append(ln)
    return secs


def _parse_block(title: str, b: dict) -> dict | None:
    secs = _sections(b["lines"])
    senses = []
    for ln in secs.get("význam", []):
        if re.match(r"#\s*[^*:#]", ln) or ln.strip() == "#":
            raw = re.sub(r"^#\s*", "", ln)
            labels, _ = _labels(raw)
            text, _bold, clean = plain(raw)
            text = text.strip(" ;,")
            senses.append({"definition": text, "labels": labels, "clean": clean and bool(text),
                           "form": is_form_definition(text),
                           "examples": [], "synonyms": [], "antonyms": [], "labelled": {}})
        elif re.match(r"#\*", ln) and senses:
            for a, bb, name, params in templates(ln):
                if name != "Příklad" or len(params) < 2 or params[0].strip() != "cs":
                    continue
                t, bold, clean = plain(params[1])
                if clean and t:
                    senses[-1]["examples"].append({"text": t, "targets": bold})
    if not senses:
        return None
    forms = _table_forms("\n".join(b["lines"]))
    for s in senses:
        # an example without a bold headword: the one occurrence of the title or a table form
        s["examples"] = [ex for ex in (_with_target(ex, title, forms) for ex in s["examples"]) if ex]
    for sec, key in RELATIONS.items():
        rows = secs.get(sec, [])
        numbered = [ln for ln in rows if re.match(r"#(?![*:])", ln)]
        bullets = [ln for ln in rows if re.match(r"\*(?![*:])", ln)]
        if numbered and len(numbered) == len(senses):
            for s, ln in zip(senses, numbered):
                its, lab = _items(ln)
                s[key] = its
                if lab:
                    s["labelled"][key] = lab
        elif bullets and not numbered and len(senses) == 1:
            for ln in bullets:
                its, lab = _items(ln)
                senses[0][key] += its
                if lab:
                    senses[0]["labelled"].setdefault(key, []).extend(lab)
    phrases = []
    for sec in PHRASE_SECTIONS:
        for ln in secs.get(sec, []):
            if ln.startswith("*"):
                for m in _LINK.finditer(ln):
                    t = (m.group(1) or m.group(3) or "").strip()
                    if t and " " in t and ":" not in t:
                        phrases.append(t)
    return {"title": title, "pos": b["pos"], "block": b["block"], "senses": senses,
            "phrases": sorted(set(phrases)), "forms": forms}


def _with_target(ex: dict, title: str, forms: list[str]) -> dict | None:
    """The example with its headword spans: the bold spans, else the single whole-word
    occurrence of the title or one of its table forms (case-insensitive); None if neither."""
    if ex["targets"]:
        return ex
    cands = {title.lower(), *(f.lower() for f in forms)}
    hits = [m.span() for m in re.finditer(r"[^\W\d_]+(?:[ -][^\W\d_]+)*" if " " in title else r"[^\W\d_]+",
                                          ex["text"]) if m.group().lower() in cands]
    if " " in title:
        low = ex["text"].lower()
        hits = [(m.start(), m.end()) for f in cands if " " in f
                for m in re.finditer(r"(?<!\w)" + re.escape(f) + r"(?!\w)", low)]
    if len(hits) != 1:
        return None
    return {"text": ex["text"], "targets": [list(hits[0])]}


def iter_pages(path: Path):
    """(title, wikitext) of the main-namespace pages of a pages-articles dump (.xml.bz2 or .xml)."""
    from xml.etree.ElementTree import iterparse

    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "rb") as f:
        for _ev, el in iterparse(f):
            if not el.tag.endswith("}page") and el.tag != "page":
                continue
            ns = el.find("{*}ns")
            if ns is None:
                ns = el.find("ns")
            if ns is not None and ns.text == "0":
                t = el.find("{*}title")
                t = t if t is not None else el.find("title")
                x = el.find("{*}revision/{*}text")
                x = x if x is not None else el.find("revision/text")
                if t is not None and x is not None and x.text:
                    yield t.text, x.text
            el.clear()


def entries(path: Path) -> list[dict]:
    return [e for title, text in iter_pages(path) for e in parse_page(title, text)]


def dump_path() -> Path:
    return lexres.res_dir("wiktionary") / lexres.RESOURCES["wiktionary"]["file"]


def available() -> bool:
    return dump_path().exists()


@lru_cache(maxsize=None)
def index() -> dict:
    """{"entries": [...], "by_title": {title: [entry indices]}, "source_sha256": ...}; cached as
    a pickle that records the dump's sha256 and FORMAT (rebuilt for another dump or format)."""
    path = dump_path()
    want = lexres.checked("wiktionary", path)
    cache = lexres.CACHE_DIR / f"wiktionary-index-{want[:16]}-f{FORMAT}.pkl.gz"
    if cache.exists():
        try:
            with gzip.open(cache, "rb") as f:
                obj = pickle.load(f)
            if obj.get("source_sha256") == want and obj.get("format") == FORMAT:
                return obj
        except (OSError, EOFError, pickle.UnpicklingError, ValueError):
            pass
    es = entries(path)
    obj = build_index(es)
    obj.update(source_sha256=want, format=FORMAT)
    lexres.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".part")
    with gzip.open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cache)
    return obj


def build_index(es: list[dict]) -> dict:
    by_title: dict[str, list[int]] = {}
    for i, e in enumerate(es):
        by_title.setdefault(e["title"], []).append(i)
    return {"entries": es, "by_title": by_title}


# ----------------------------------------------------------------------------- documents

def split_of(title: str) -> str:
    """test ~10 %, validation ~5 %, train the rest, by a hash of the title."""
    h = int(hashlib.sha256(("wiktionary-split|" + title).encode()).hexdigest()[:8], 16) / 2**32
    return "test" if h < 0.10 else "validation" if h < 0.15 else "train"


def label_text(labels: list[str]) -> str:
    return ", ".join(LABEL_TEXT.get(x, x) for x in labels)


def definition_text(sense: dict) -> str:
    """The definition as shown: written-out labels in parentheses, then the definition."""
    lab = label_text(sense["labels"])
    return f"({lab}) {sense['definition']}" if lab else sense["definition"]


# the licence of the texts (definitions, examples): CC BY-SA allows redistribution, hence also
# sending them to a hosted teacher (`redistribution: allowed`, the field the hosted-inference
# filters read); verbatim reuse needs attribution and share-alike
LICENSE = {"id": "CC BY-SA 4.0", "name": "CC BY-SA 4.0", "redistribution": "allowed",
           "url": "https://creativecommons.org/licenses/by-sa/4.0/",
           "notes": "Wikislovník (cs.wiktionary.org) contributors, pages-articles dump; texts dual-licensed "
                    "GFDL; attribution and share-alike apply to verbatim text"}


def page_url(title: str) -> str:
    from urllib.parse import quote
    return "https://cs.wiktionary.org/wiki/" + quote(title.replace(" ", "_"))


def doc_id(entry: dict) -> str:
    b = f"/{entry['block']}" if entry["block"] else ""
    return f"wiktionary:{entry['title']}#{entry['pos']}{b}"


def render(entry: dict) -> tuple[str, dict]:
    """The document text of an entry and the spans of its parts:
    {"title": ..., "pos": ..., "senses": [{"definition": [a, b], "examples": [[a, b, [[ta, tb], ...]]],
    "labels", "clean", "synonyms", "antonyms", "labelled"}], "phrases", "forms"}."""
    parts = [entry["title"], f"({entry['pos']})"]
    text = f"{entry['title']} ({entry['pos']})\n"
    meta_senses = []
    for k, s in enumerate(entry["senses"], 1):
        d = definition_text(s)
        prefix = f"{k}. "
        a = len(text) + len(prefix)
        text += prefix + d + "\n"
        exs = []
        for ex in s["examples"]:
            pre = "   Příklad: "
            ea = len(text) + len(pre)
            text += pre + ex["text"] + "\n"
            exs.append([ea, ea + len(ex["text"]), [[ea + x, ea + y] for x, y in ex["targets"]]])
        meta_senses.append({"definition": [a, a + len(d)], "examples": exs, "labels": list(s["labels"]),
                            "clean": s["clean"], "form": s.get("form", False), "synonyms": list(s["synonyms"]), "antonyms": list(s["antonyms"]),
                            "labelled": dict(s["labelled"])})
    del parts
    meta = {"title": entry["title"], "pos": entry["pos"], "block": entry["block"], "senses": meta_senses,
            "phrases": list(entry["phrases"]), "forms": list(entry["forms"])}
    return text.rstrip("\n"), meta


def document(entry: dict, sha: str | None = None) -> dict | None:
    if not any(s["clean"] for s in entry["senses"]):
        return None
    text, meta = render(entry)
    from .schema import text_sha1
    return {"id": doc_id(entry), "text": text, "source": SOURCE, "component": f"wiktionary:{entry['title']}",
            "split": split_of(entry["title"]), "period": "2010+", "genre": "reference",
            "text_origin": "born_digital", "title": entry["title"],
            "url": page_url(entry["title"]), "license": dict(LICENSE),
            "resource": {"name": "wiktionary", "sha256": sha, "version": lexres.RESOURCES["wiktionary"]["version"],
                         "url": lexres.RESOURCES["wiktionary"]["url"]},
            "text_sha1": text_sha1(text), "wiktionary": meta}


def check_document(doc: dict) -> str | None:
    """A resource document is what document() makes of its title: the component and split
    follow the title (a held-out title group cannot be relabelled), the licence is the dump's."""
    title = (doc.get("wiktionary") or {}).get("title")
    if not title or doc.get("title") != title:
        return "no Wiktionary title"
    if doc.get("source") != SOURCE:
        return f"source {doc.get('source')!r} is not {SOURCE!r}"
    if doc.get("component") != f"wiktionary:{title}":
        return f"component {doc.get('component')!r} is not the title group wiktionary:{title}"
    if doc.get("split") != split_of(title):
        return f"split {doc.get('split')!r} is not the title's split {split_of(title)!r}"
    lic = doc.get("license") or {}
    if lic.get("id") != LICENSE["id"] or lic.get("redistribution") != LICENSE["redistribution"]:
        return f"licence {lic!r} is not the dump's ({LICENSE['id']}, {LICENSE['redistribution']})"
    return None


def documents(es: list[dict] | None = None, sha: str | None = None) -> list[dict]:
    """Resource documents of the entries (default: the installed dump's)."""
    if es is None:
        idx = index()
        es, sha = idx["entries"], idx["source_sha256"]
    out, seen = [], set()
    for e in es:
        d = document(e, sha)
        if d is None or d["id"] in seen:
            continue
        seen.add(d["id"])
        out.append(d)
    return out
