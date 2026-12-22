"""Topic classification and user-defined categories with a teacher (#34).

* cls.topic: one passage, a label set of 3-12 broad topics (always with "jiné"), one label
  (label_mode single) or all that apply (multi). The label set is drawn by the sampler from a
  topic inventory (TOPICS), using a keyword hint (stems of each topic) so that the set usually
  contains the passage's topic plus distractors, one of them a near miss when there is one; in
  about 8 % of instances (escape_share) every hinted topic is left out, so "jiné" is expected.
  The teacher labels the passage twice, with the label set in two orders; the two answers must
  agree (multi: Jaccard >= 0.8, then the intersection), else the record is rejected (no judge).
* cls.custom_categories: 2-10 paragraphs of one document, 2-6 categories invented for the
  example (topics of the inventory hinted by the paragraphs plus distractors, or a content-type
  schema), with names only, definitions or definitions with exclusions; "jiné" always and
  "nelze rozhodnout" when uncertain_label offers it. One teacher call per paragraph and category
  order (three orders: as given, reversed, rotated): labels do not depend on neighbouring
  paragraphs. A paragraph's label set is the one at least two of the three answers give (the
  same set); a paragraph without such a majority rejects the record. The third order stands in
  for the catalogue's judge, which resolves disagreements of two runs.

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
    version = "1"

    def make(self, ctx, task, spec, doc, stratum):
        inst = super().make(ctx, task, spec, doc, stratum)
        if inst is None:
            return None
        text = inst["input"]["text"]
        hits = topic_hits(text)
        strong = sorted((t for t, n in hits.items() if n >= 2), key=lambda t: (-hits[t], t))
        if not strong:
            return None                     # no topic hint: the label set would be a blind guess
        rng = ctx.rng(task["id"], "labels", doc["id"])
        p = dict(inst["parameters"])
        size = p.get("label_set_size")
        size = int(size) if isinstance(size, int) else rng.randint(4, 8)
        escape = rng.random() < spec.get("escape_share", 0.08)
        top = hits[strong[0]]
        hinted = [t for t in strong if hits[t] * 2 >= top]
        if escape:
            chosen = []
            excluded = set(hits)            # nothing that the text mentions
        else:
            chosen = hinted[:2] if p.get("label_mode") == "multi" else hinted[:1]
            excluded = set(hinted) - set(chosen)    # near-equal hints would make the gold ambiguous
        near = [t for t in hits if t not in chosen and t not in excluded]
        rest = [t for t in TOPICS if t not in hits]
        rng.shuffle(near)
        rng.shuffle(rest)
        need = size - 1 - len(chosen)
        if need < 1:
            return None
        pool = near[:1] + rest if not escape else rest
        distract = pool[:need]
        if len(distract) < need:
            return None
        labels = chosen + distract
        rng.shuffle(labels)
        mode = p.get("definitions", "names_only")
        given = ", ".join([describe(t, mode, TOPICS) for t in labels] + [OTHER])
        p.update(label_set_size=len(labels) + 1, label_source="teacher")
        return make_instance(task_id=task["id"], parameters=p, input={"text": text, "label_set": given},
                             sources=inst["sources"], sampler=self.info(), seed=ctx.seed,
                             strata={**stratum, "label_hint": "escape" if escape else "topic"},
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
    version = "1"
    prompt_version = "topic-1"
    max_output_tokens = 200
    SUPPORTED = {"label_mode": ("single", "multi"), "label_source": ("teacher",),
                 "definitions": ("names_only", "with_definitions")}
    checks = ("the passage labelled twice, with the label set in two orders; labels from the set; exactly one "
              "(single); jiné only alone",
              "the two answers agree (single: the same label; multi: Jaccard >= 0.8, then the intersection)")
    diagnostics = ("an escape instance (every hinted topic left out) not labelled jiné (a note)",)
    limitations = ("no metadata-mapped labels (Wikipedia categories, rubrics) and no judge: agreement of one "
                   "teacher with itself under reordering, not of two teachers",
                   "hierarchical labels are not generated",
                   "the label set is drawn with a keyword hint; topics without hint words are not offered")

    def prompt_template(self):
        return TOPIC_PROMPT + repr(MODE_EN)

    def _prompt(self, inst, order):
        items = _SPLIT.split(inst["input"]["label_set"])
        if order == "b":
            items = items[:-1][::-1] + items[-1:]       # jiné stays last
        return fill(TOPIC_PROMPT, labels="\n".join(f"- {x.strip()}" for x in items),
                    mode=MODE_EN[inst["parameters"].get("label_mode", "single")], text=inst["input"]["text"])

    def requests(self, inst):
        return {o: {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                 {"role": "user", "content": self._prompt(inst, o)}],
                    "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature} for o in ("a", "b")}

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        names = label_names(inst["input"]["label_set"])
        return _labels(d, "labels", names, inst["parameters"].get("label_mode") == "multi", (OTHER,))

    def combine(self, inst, values):
        a, b = values["a"], values["b"]
        names = label_names(inst["input"]["label_set"])
        multi = inst["parameters"].get("label_mode") == "multi"
        if multi:
            j = len(set(a) & set(b)) / len(set(a) | set(b))
            labels = [x for x in names if x in a and x in b]
            if j < 0.8 or not labels:
                raise Reject(f"the two label orders disagree: {a} / {b}")
        else:
            if a != b:
                raise Reject(f"the two label orders disagree: {a[0]} / {b[0]}")
            labels = a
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
    category set: topics hinted by the paragraphs plus distractors (2-6 categories), or the
    content-type schema (content_type_share). The categories are given text, described by the
    `definitions` parameter. Non-fiction genres only, and topic categories only when at least half
    of the paragraphs have topic words (source genres are coarse: narrative texts are labelled
    nonfiction too); the content-type schema only for news, periodicals, web and administrative
    texts."""
    name = "category_items"
    version = "2"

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
            hinted_items = 0
            for t in texts:
                strong = [k for k, v in topic_hits(t).items() if v >= 2]
                hinted_items += bool(strong)
                for k in strong:
                    hits[k] = hits.get(k, 0) + 1
            if hinted_items * 2 < n:
                return None                 # mostly no topic words (narrative text labelled nonfiction)
            hinted = sorted(hits, key=lambda k: (-hits[k], k))[:rng.randint(1, 3)]
            if not hinted:
                return None
            rest = [t for t in TOPICS if t not in hits]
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


CATEGORY_PROMPT = """Assign the Czech passage below to the categories a user defined.

Categories (with their meaning where given):
{categories}

{mode}
- Use the category names exactly as listed (without the explanation in brackets).
- Decide from this passage alone, by what it is about; a passing mention does not count.
- "jiné": the passage fits none of the categories; use it only alone.{uncertain}

The passage is one of several paragraphs of a {source}.

PASSAGE:
<<<
{text}
>>>

JSON: {"categories": ["..."]}"""
CAT_MODE_EN = {True: "Give every category that fits (one or more).",
               False: "Give exactly one category: the one that fits best."}
UNCERTAIN_EN = ('\n- "nelze rozhodnout": only when the passage itself does not contain enough information to '
                "decide (e.g. a fragment, or it refers to something not shown); use it only alone.")


class CategoriesTeacher(TeacherGenerator):
    name = "categories_teacher"
    version = "2"
    prompt_version = "cat-1"
    max_output_tokens = 200
    SUPPORTED = {"definitions": ("names_only", "with_definitions", "with_exclusions")}
    checks = ("every passage labelled on its own three times, with the categories in three orders; labels "
              "from the set; exactly one unless multi_label; jiné and nelze rozhodnout only alone",
              "at least two of the three answers of every passage are the same set (else the record is "
              "rejected)")
    diagnostics = ("passages labelled jiné and nelze rozhodnout, passages decided 2:1 (counts in a note)",)
    limitations = ("no metadata-derived labels and no judge: a majority of one teacher under reordering; a "
                   "passage without a majority rejects the record, so records with many or borderline "
                   "passages are under-represented",
                   "nelze rozhodnout is the teacher's decision, not judge-confirmed",
                   "the category sets are drawn from a topic inventory with a keyword hint and a content-type "
                   "schema, not from application schemas")

    def prompt_template(self):
        return CATEGORY_PROMPT + repr(CAT_MODE_EN) + UNCERTAIN_EN

    def _names(self, inst):
        names = label_names(inst["input"]["categories"]) + [OTHER]
        if inst["parameters"].get("uncertain_label") == UNCERTAIN:
            names.append(UNCERTAIN)
        return names

    def requests(self, inst):
        cats = _SPLIT.split(inst["input"]["categories"])
        src = (inst["sources"][0].get("genre") or "document")
        out = {}
        for k, text in inst["input"]["items"].items():
            half = len(cats) // 2
            for o, order in (("a", cats), ("b", cats[::-1]), ("c", cats[half:] + cats[:half])):
                prompt = fill(CATEGORY_PROMPT, categories="\n".join(f"- {x.strip()}" for x in order),
                              mode=CAT_MODE_EN[bool(inst["parameters"].get("multi_label", True))],
                              uncertain=UNCERTAIN_EN if inst["parameters"].get("uncertain_label") == UNCERTAIN else "",
                              source=f"{src} text", text=text)
                out[f"{k}/{o}"] = {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                                {"role": "user", "content": prompt}],
                                   "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                                   "temperature": self.temperature}
        return out

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        return _labels(d, "categories", self._names(inst), bool(inst["parameters"].get("multi_label", True)),
                       (OTHER, UNCERTAIN))

    def combine(self, inst, values):
        per, bad, split = {}, [], 0
        for k in inst["input"]["items"]:
            answers = [values[f"{k}/{o}"] for o in "abc"]
            best = max(answers, key=answers.count)
            if answers.count(best) < 2:
                bad.append(" vs ".join("/".join(a) for a in answers))
            split += answers.count(best) == 2
            per[k] = best
        if bad:
            raise Reject(f"no majority of the three category orders on {len(bad)} passage(s): {'; '.join(bad)}")
        if split:
            self.note(f"diagnostic: {split} passage(s) decided 2:1")
        other = sum(v == [OTHER] for v in per.values())
        unc = sum(v == [UNCERTAIN] for v in per.values())
        if other or unc:
            self.note(f"diagnostic: {other} passage(s) jiné, {unc} nelze rozhodnout")
        return {"per_item": per, "labels": None, "label_set": self._names(inst),
                "multi_label": bool(inst["parameters"].get("multi_label", True))}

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
