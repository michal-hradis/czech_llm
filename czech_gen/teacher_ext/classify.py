"""Topic classification and user-defined categories with a teacher (#34).

* cls.topic: one passage, a label set of 3-12 broad topics (always with "jiné"), one label
  (label_mode single) or all that apply (multi). The label set is drawn by the sampler from a
  topic inventory (TOPICS). A keyword hint (stems of each topic) only enriches the sets: in
  `hint_share` of the instances the hinted topics (all of them, so near-equal and multi-topic
  passages stay ambiguous as they are) are offered among random distractors; otherwise the set is
  random, independent of the hints, and passages without hint words are used too. In
  `escape_share` of the instances every hinted topic is left out ("jiné" controls). One teacher
  call; the labels come from the teacher, never from the hints.
* cls.custom_categories: 2-10 paragraphs of one document, 2-6 categories invented for the
  example (topics of the inventory, hinted ones preferred when there are any, plus random ones;
  or a content-type schema), with names only, definitions or definitions with exclusions; "jiné"
  always and "nelze rozhodnout" when uncertain_label offers it. One teacher call labels all the
  paragraphs at once, as the student does; the prompt shows the same information as the
  student's input (no source genre).

Checks are mechanical: schema, labels from the set, every item labelled once, single vs multi
label, "jiné" / "nelze rozhodnout" only alone. Label-order dependence is not a gate (it can be
measured on a small optional sample).

The label set is given text (derived kind `given`); the target keeps the label names only.
"""

from __future__ import annotations

import re

from czech_bench.text import letter_ratio, words

from .. import units
from ..answers import parse_json
from ..interfaces import GenericSampler, Reject, Sampler, TeacherGenerator
from ..schema import item_id, make_instance, source_ref
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill

OTHER = "jiné"
UNCERTAIN = "nelze rozhodnout"

# name: (definition, exclusion, keyword stems: a word whose lower-case form starts with a stem counts)
TOPICS = {
    "politika": ("vláda, parlament, strany, volby, státní správa", "ne místní samospráva obcí",
                 ("politi", "vlád", "parlament", "sněm", "poslan", "senát", "volb", "voleb", "minist", "prezident",
                  "stran", "koalic", "opozic", "zákon")),
    "místní samospráva": ("obecní a městská zastupitelstva, starostové, obecní rozpočty a stavby",
                          "ne celostátní politika",
                          ("obecní", "obce", "obec", "zastupitel", "starost", "radnic", "městsk", "purkmistr")),
    "hospodářství": ("obchod, průmysl, finance, ceny, firmy", "ne zemědělská produkce",
                     ("hospodář", "obchod", "průmysl", "firm", "podnik", "společnost", "trh", "cen", "bank",
                      "finan", "investic", "export", "dovoz", "korun", "zisk", "tržb", "výrob")),
    "zemědělství": ("pěstování plodin, chov zvířat, lesnictví, rolníci", "ne zahradnictví pro radost",
                    ("zeměděl", "rolník", "pole", "úrod", "obil", "pšenic", "dobytek", "dobytk", "chov", 
                     "les", "rolnick", "sklizn", "osev", "chmel")),
    "doprava": ("silnice, železnice, letectví, pošta a spoje", "ne cestování pro zábavu",
                ("doprav", "silnic", "železnic", "dráh", "vlak", "nádraž", "letiš", "letadl", "automobil",
                 "tramvaj", "autobus", "most", "dálnic", "pošt")),
    "školství": ("školy, učitelé, žáci, výuka", "ne vědecký výzkum",
                 ("škol", "učitel", "žák", "student", "výuk", "vyučov", "gymnázi", "univerzit", "vzdělá")),
    "zdravotnictví": ("nemoci, léčba, nemocnice, lékaři, epidemie", "ne sport a tělesná výchova",
                      ("nemoc", "lékař", "nemocnic", "léčb", "zdravot", "epidemi", "pacient", "chorob", "nákaz",
                       "očkov")),
    "kultura": ("umění, literatura, hudba, divadlo, film", "ne náboženské obřady",
                ("kultur", "umělec", "uměn", "divad", "hudb", "koncert", "film", "básn", "spisovatel", "román",
                 "malíř", "obraz", "výstav", "zpěv", "sbor", "opera", "kniha", "knih")),
    "sport": ("sportovní soutěže, kluby, sportovci", "ne finance sportovních klubů",
              ("sport", "zápas", "fotbal", "hokej", "turnaj", "mistrovstv", "olympi", "hráč", "branka", "gól", "liga",
               "závod", "tenis", "trenér", "sokol")),
    "náboženství": ("církve, víra, duchovní, svátky a obřady", "ne dějiny církevních staveb",
                    ("církev", "církv", "kostel", "fará", "farn", "kněz", "biskup", "nábožens", "bůh", "boží", "víra",
                     "věřící", "mše", "svat", "papež", "klášter")),
    "věda a technika": ("výzkum, objevy, technologie, počítače", "ne výuka ve školách",
                        ("vědec", "vědeck", "věda", "vědy", "výzkum", "objev", "technolog", "techni", "počítač", "softwar", "vynález", "fyzik",
                         "chemi", "biolog", "laborato", "program")),
    "právo a soudnictví": ("soudy, zákony v praxi, tresty, policie", "ne přijímání zákonů v parlamentu",
                           ("soud", "trest", "policie", "policist", "obžalov", "advokát", "práv", "vězen", "zločin",
                            "krádež", "vražd", "četník", "četnictv")),
    "armáda a válka": ("vojsko, války, bitvy, zbraně", "ne policie",
                       ("válk", "válč", "voják", "vojsk", "armád", "bitv", "zbra", "vojensk", "fronta", "pluk",
                        "generál", "útok")),
    "příroda a životní prostředí": ("krajina, rostliny, živočichové, počasí, ochrana přírody",
                                    "ne zemědělská produkce",
                                    ("přírod", "rostlin", "živočich", "pták", "ptác", "ryb", "krajin", "řek", "horsk", "pohoří",
                                     "počasí", "klima", "ekolog", "prostředí", "zvíř")),
    "dějiny": ("historické události a období, panovníci", "ne současné události",
               ("histori", "dějin", "král", "panovník", "století", "středově", "šlecht", "císař", "kníže")),
    "zeměpis a místa": ("obce, města, regiony, státy a jejich popis", "ne události, které se tam staly",
                        ("obyvatel", "oblast", "region", "území", "rozloh", "nadmořsk", "okres", "kraj", "vesnic",
                         "leží", "nachází")),
    "spolkový a společenský život": ("spolky, slavnosti, plesy, dobročinnost", "ne politické strany",
                                     ("spolk", "spolek", "slavnost", "ples", "zábav", "členov", "výbor", "schůz", "hasič",
                                      "dobročin", "oslav")),
    "osobnosti": ("životopisy a život jednotlivých lidí", "ne události, kterých se osoba jen účastní",
                  ("narodil", "zemřel", "životopis", "manžel", "dětství", "kariér", "rodin")),
}
CONTENT_TYPES = {
    "zpráva o události": ("co se kde stalo nebo stane", "ne obecný popis"),
    "oznámení nebo výzva": ("pozvánka, výzva, inzerát, úřední oznámení", "ne zpráva o tom, co se stalo"),
    "názor nebo hodnocení": ("autor hodnotí, kritizuje nebo doporučuje", "ne věcný popis"),
    "popis nebo výklad": ("vysvětluje, jak něco je nebo funguje", "ne jednotlivá událost"),
}
_SPLIT = re.compile(r",\s*(?![^()]*\))")


def topic_hits(text: str) -> dict[str, int]:
    """Topic -> the number of words of the text that start with one of its stems."""
    ws = [w.lower() for w in words(text)]
    out = {}
    for name, (_, _, stems) in TOPICS.items():
        n = sum(1 for w in ws if any(w.startswith(s) for s in stems))
        if n:
            out[name] = n
    return out


def label_names(given: str) -> list[str]:
    """The label names of a given label set ("a (definition), b, jiné")."""
    return [re.sub(r"\s*\(.*\)\s*$", "", x).strip() for x in _SPLIT.split(given) if x.strip()]


def describe(name: str, mode: str, table: dict) -> str:
    """A label with its definition (with_definitions) or definition and exclusion (with_exclusions)."""
    if name not in table or mode == "names_only":
        return name
    d, ex = table[name][0], table[name][1]
    return f"{name} ({d}; {ex})" if mode == "with_exclusions" else f"{name} ({d})"


def _norm_label(x: str, names: list[str]) -> str | None:
    x = re.sub(r"\s*\(.*\)\s*$", "", str(x)).strip().strip("„“\"'").lower()
    for n in names:
        if n.lower() == x:
            return n
    return None


def _labels(d: dict, key: str, names: list[str], multi: bool, alone: tuple) -> list[str]:
    got = d.get(key)
    if isinstance(got, str):
        got = [got]
    if not isinstance(got, list) or not got:
        raise Reject(f'"{key}" must be a non-empty list of labels')
    out, bad = [], []
    for x in got:
        n = _norm_label(x, names)
        if n is None:
            bad.append(str(x))
        elif n not in out:
            out.append(n)
    if bad:
        raise Reject(f"labels not in the label set: {', '.join(bad)} (use only: {', '.join(names)})")
    if not multi and len(out) != 1:
        raise Reject(f"exactly one label is required, {len(out)} given")
    for a in alone:
        if a in out and len(out) > 1:
            raise Reject(f"„{a}“ is used only alone")
    return sorted(out, key=names.index)


# ============================================================================ cls.topic

class TopicPassage(GenericSampler):
    """generic_text with a label set (see the module docstring)."""
    name = "topic_passage"
    version = "2"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        hits = topic_hits(text)
        hinted = sorted((t for t, n in hits.items() if n >= 2), key=lambda t: (-hits[t], t))
        rng = ctx.rng(task["id"], "labels", doc["id"])
        p = dict(inst["parameters"])
        size = p.get("label_set_size")
        size = int(size) if isinstance(size, int) else rng.randint(4, 8)
        r = rng.random()
        if r < spec.get("escape_share", 0.08) and hits:
            kind = "escape"                 # nothing the text mentions: jiné expected
            labels = [t for t in TOPICS if t not in hits]
            rng.shuffle(labels)
            labels = labels[:size - 1]
        elif hinted and r < spec.get("escape_share", 0.08) + spec.get("hint_share", 0.6):
            kind = "hinted"                 # every hinted topic, plus random distractors
            rest = [t for t in TOPICS if t not in hinted]
            rng.shuffle(rest)
            labels = hinted[:size - 2] + rest[:max(1, size - 1 - len(hinted[:size - 2]))]
        else:
            kind = "random"                 # independent of the hints
            labels = list(TOPICS)
            rng.shuffle(labels)
            labels = labels[:size - 1]
        if len(labels) < 2:
            return None
        rng.shuffle(labels)
        mode = p.get("definitions", "names_only")
        given = ", ".join([describe(t, mode, TOPICS) for t in labels] + [OTHER])
        p.update(label_set_size=len(labels) + 1, label_source="teacher")
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "label_set": given},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "label_hint": kind},
                             derived=[{"field": "label_set", "kind": "given", "rule": "topic_label_set"}])


TOPIC_PROMPT = """Classify the topic of the Czech text below.

Labels (with their meaning where given):
{labels}

{mode}
- Use the label names exactly as listed (without the explanation in brackets).
- Judge by what the text is mainly about, not by single words it mentions.
- "jiné" means that none of the other labels fits; use it only alone.

TEXT:
<<<
{text}
>>>

JSON: {"labels": ["..."]}"""
MODE_EN = {"single": "Choose exactly one label: the main topic of the text.",
           "multi": "Choose every label that fits: a topic the text substantially deals with (usually one or "
                    "two labels; a passing mention does not count)."}


class TopicTeacher(TeacherGenerator):
    name = "topic_teacher"
    version = "2"
    prompt_version = "topic-1"
    max_output_tokens = 200
    SUPPORTED = {"label_mode": ("single", "multi"), "label_source": ("teacher",),
                 "definitions": ("names_only", "with_definitions")}
    checks = ("labels from the given set; exactly one (single); jiné only alone",)
    diagnostics = ("an escape instance (every hinted topic left out) not labelled jiné (a note)",)
    limitations = ("no metadata-mapped labels (Wikipedia categories, rubrics) and no judge: one teacher call",
                   "hierarchical labels are not generated",
                   "the topic inventory is fixed (18 broad topics); the hint only enriches the label sets")

    def prompt_template(self):
        return TOPIC_PROMPT + repr(MODE_EN)

    def request(self, inst):
        items = _SPLIT.split(inst["input"]["label_set"])
        prompt = fill(TOPIC_PROMPT, labels="\n".join(f"- {x.strip()}" for x in items),
                      mode=MODE_EN[inst["parameters"].get("label_mode", "single")], text=inst["input"]["text"])
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        names = label_names(inst["input"]["label_set"])
        multi = inst["parameters"].get("label_mode") == "multi"
        labels = _labels(d, "labels", names, multi, (OTHER,))
        if inst.get("strata", {}).get("label_hint") == "escape" and labels != [OTHER]:
            self.note(f"diagnostic: escape instance labelled {', '.join(labels)}")
        return {"labels": labels, "label_set": names, "multi_label": multi, "per_item": None}

    def validate(self, rec, target):
        p = []
        names = label_names(rec["input"]["label_set"])
        if target["label_set"] != names or names[-1] != OTHER:
            p.append("the label set is not the given one ending with jiné")
        if any(x not in names for x in target["labels"]):
            p.append("a label outside the label set")
        if not target["multi_label"] and len(target["labels"]) != 1:
            p.append("single-label target with several labels")
        if OTHER in target["labels"] and len(target["labels"]) > 1:
            p.append("jiné combined with another label")
        return p


# ============================================================================ cls.custom_categories

class CategoryItems(Sampler):
    """n_items consecutive paragraphs (blocks) of one document, each `item_words` long, and a
    category set: topics hinted by the paragraphs (in `hint_share` of the instances, when there
    are any) plus random ones (2-6 categories), or the content-type schema (content_type_share).
    The categories are given text, described by the `definitions` parameter. Non-fiction genres
    only (a topic schema on fiction would give only jiné); the content-type schema only for news,
    periodicals, web and administrative texts."""
    name = "category_items"
    version = "3"

    GENRES = ("news", "periodical", "encyclopedic", "nonfiction", "administrative", "web", "scientific")
    EVENT_GENRES = ("news", "periodical", "web", "administrative")

    def make(self, ctx, task, spec, doc, stratum):
        if doc.get("genre") not in self.GENRES:
            return None                     # fiction: topic categories would give only jiné
        lo, hi = spec.get("item_words", [15, 150])
        blocks = [(a, b) for a, b in units.block_spans(doc["text"])
                  if lo <= len(words(doc["text"][a:b])) <= hi and letter_ratio(doc["text"][a:b]) >= 0.7]
        p = ctx.parameters(task, spec, doc)
        rng = ctx.rng(task["id"], "items", doc["id"])
        n = p.get("n_items")
        n = int(n) if isinstance(n, int) else rng.randint(3, 6)
        runs = [blocks[i:i + n] for i in range(len(blocks) - n + 1)
                if all(blocks[i + k + 1][0] - blocks[i + k][1] < 20 for k in range(n - 1))]   # consecutive
        runs = [r for r in runs if spec["length_words"][0] <= sum(len(words(doc["text"][a:b])) for a, b in r)
                <= spec["length_words"][1]]
        if not runs:
            return None
        run = runs[int(ctx.u(task["id"], "pos", doc["id"]) * len(runs))]
        texts = [doc["text"][a:b] for a, b in run]
        if len(set(texts)) != n or not all(ctx.text_ok(t, spec) for t in texts):
            return None
        mode = p.get("definitions", "names_only")
        if doc["genre"] in self.EVENT_GENRES and rng.random() < spec.get("content_type_share", 0.25):
            cats = list(CONTENT_TYPES)
            rng.shuffle(cats)
            cats = cats[:rng.randint(3, 4)]
            given = [describe(c, mode, CONTENT_TYPES) for c in cats]
            rule = "content_type_categories"
        else:
            hits: dict[str, int] = {}
            for t in texts:
                for k in (k for k, v in topic_hits(t).items() if v >= 2):
                    hits[k] = hits.get(k, 0) + 1
            # hinted topics enrich the set when there are any; a set without them is still valid
            # (the paragraphs then get jiné, or the teacher finds a fit the hints missed)
            hinted = sorted(hits, key=lambda k: (-hits[k], k))[:rng.randint(1, 3)] \
                if rng.random() < spec.get("hint_share", 0.75) else []
            rest = [t for t in TOPICS if t not in hinted]
            rng.shuffle(rest)
            k = rng.randint(max(2, len(hinted) + 1), 6)
            cats = hinted + rest[:k - len(hinted)]
            rng.shuffle(cats)
            given = [describe(c, mode, TOPICS) for c in cats]
            rule = "topic_categories"
        ids = [item_id(doc["id"], a, b) for a, b in run]
        p.update(n_items=n)
        return make_instance(task_id=task["id"], parameters=p,
                             input={"items": dict(zip(ids, texts)), "categories": ", ".join(given)},
                             sources=[source_ref(doc, s, "main", f"items.{i}") for i, s in zip(ids, run)],
                             sampler=self.info(), seed=ctx.seed, strata=stratum,
                             derived=[{"field": "categories", "kind": "given", "rule": rule}])


CATEGORY_PROMPT = """Assign each Czech passage below to the categories a user defined.

Categories (with their meaning where given):
{categories}

{mode}
- Use the category names exactly as listed (without the explanation in brackets).
- Decide each passage by what it is about; a passing mention does not count.
- "jiné": the passage fits none of the categories; use it only alone.{uncertain}

PASSAGES:
{passages}

Give the categories of every passage, by its number.
JSON: {"passages": {"1": ["..."], "2": ["..."]}}"""
CAT_MODE_EN = {True: "For each passage give every category that fits (one or more).",
               False: "For each passage give exactly one category: the one that fits best."}
UNCERTAIN_EN = ('\n- "nelze rozhodnout": only when the passage itself does not contain enough information to '
                "decide (e.g. a fragment, or it refers to something not shown); use it only alone.")


class CategoriesTeacher(TeacherGenerator):
    name = "categories_teacher"
    version = "3"
    prompt_version = "cat-2"
    max_output_tokens = 400
    SUPPORTED = {"definitions": ("names_only", "with_definitions", "with_exclusions")}
    checks = ("one call labels every passage (numbered as the student sees them); every passage labelled "
              "exactly once, labels from the set; exactly one unless multi_label; jiné and nelze rozhodnout "
              "only alone",)
    diagnostics = ("passages labelled jiné and nelze rozhodnout (counts in a note)",)
    limitations = ("no metadata-derived labels and no judge: one teacher call (the catalogue's judge for "
                   "disagreements is not run)",
                   "nelze rozhodnout is the teacher's decision, not judge-confirmed",
                   "the category sets are drawn from a topic inventory and a content-type schema, not from "
                   "application schemas")

    def prompt_template(self):
        return CATEGORY_PROMPT + repr(CAT_MODE_EN) + UNCERTAIN_EN

    def _names(self, inst):
        names = label_names(inst["input"]["categories"]) + [OTHER]
        if inst["parameters"].get("uncertain_label") == UNCERTAIN:
            names.append(UNCERTAIN)
        return names

    def request(self, inst):
        cats = _SPLIT.split(inst["input"]["categories"])
        passages = "\n\n".join(f"[{i}]\n{t}" for i, t in enumerate(inst["input"]["items"].values(), 1))
        prompt = fill(CATEGORY_PROMPT, categories="\n".join(f"- {x.strip()}" for x in cats),
                      mode=CAT_MODE_EN[bool(inst["parameters"].get("multi_label", True))],
                      uncertain=UNCERTAIN_EN if inst["parameters"].get("uncertain_label") == UNCERTAIN else "",
                      passages=passages)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT,
                "max_output_tokens": max(self.max_output_tokens, 60 * len(inst["input"]["items"])),
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        got = d.get("passages")
        keys = list(inst["input"]["items"])
        if not isinstance(got, dict):
            raise Reject('"passages" must be an object mapping each passage number to its categories')
        want = {str(i) for i in range(1, len(keys) + 1)}
        have = {str(k).strip("[] ") for k in got}
        if have != want:
            raise Reject(f"give the categories of passages 1-{len(keys)}, each exactly once "
                         f"(missing: {sorted(want - have, key=int)}, extra: {sorted(have - want)})")
        names = self._names(inst)
        multi = bool(inst["parameters"].get("multi_label", True))
        per, problems = {}, []
        for k, v in got.items():
            i = int(str(k).strip("[] "))
            try:
                per[keys[i - 1]] = _labels({"categories": v}, "categories", names, multi, (OTHER, UNCERTAIN))
            except Reject as e:
                problems.append(f"passage {i}: {e}")
        if problems:
            raise Reject("; ".join(problems))
        per = {k: per[k] for k in keys}
        other = sum(v == [OTHER] for v in per.values())
        unc = sum(v == [UNCERTAIN] for v in per.values())
        if other or unc:
            self.note(f"diagnostic: {other} passage(s) jiné, {unc} nelze rozhodnout")
        return {"per_item": per, "labels": None, "label_set": names, "multi_label": multi}

    def validate(self, rec, target):
        p = []
        names = self._names(rec)
        if set(target["per_item"]) != set(rec["input"]["items"]):
            p.append("not every passage labelled exactly once")
        for k, labs in target["per_item"].items():
            if not labs or any(x not in names for x in labs):
                p.append(f"{k}: labels outside the category set")
            if not target["multi_label"] and len(labs) != 1:
                p.append(f"{k}: several labels in a single-label record")
            if (OTHER in labs or UNCERTAIN in labs) and len(labs) > 1:
                p.append(f"{k}: jiné / nelze rozhodnout combined with another label")
        return p


SAMPLERS = [TopicPassage(), CategoryItems()]
GENERATORS = [TopicTeacher, CategoriesTeacher]
