"""Consolidating information about one entity across several sources (#14 C): sem.consolidate.

Route synthetic (deterministic, complete annotation). A small bundle of 2-5 sources (fixed ids
Z1.. / A.. / 1..) about a target entity and 0-1 sources about a similar but different entity is
drawn in code; every source is a key-value record or a short passage of template sentences
built from known facts. Two entity kinds:

* osoba: a person of the explicit declension table (rename.py); fields datum narození, místo
  narození, povolání, bydliště, datum úmrtí. Passages inflect the name and the places
  (narodila se v Českých Budějovicích; žil v Plzni) and write dates in words or digits.
* spolek: an association with an invented name (Pěvecký spolek Lumír); fields rok založení,
  sídlo, předseda, počet členů, činnost.

The bundle mixes on purpose: duplicated facts in other wording (12. března 1874 / 12. 3. 1874 /
1874-03-12; v Plzni / Plzeň), complementary fields from different sources, conflicting values
of a single-valued field (birth date and place, death date, founding year) in different
sources (0-2 fields), fields no source gives, and a distractor source
about another entity with a similar name (the same surname with another first name, a relative
of the other gender, another association of the same kind) with its own values.

The target has one record per field in schema order: údaj, hodnota (normalized: ISO dates,
places and names in the nominative, numbers in digits), zdroje (the ids of every target source
that gives the value, in input order) and stav: shoda (two or more sources agree), jeden zdroj,
rozpor (the sources disagree: one record per value, each with its own sources, no value is
chosen) or neuvedeno (no source gives it: hodnota null, no sources). Distractor sources are
never cited. When no source is about the entity (entity_present false), the answer is [].

The facts and their wording are recorded in the recipe; validation re-renders every source from
it (so the input is exactly what the facts say) and recomputes the target.
"""

from __future__ import annotations

from ..interfaces import LocalGenerator, Reject
from ..schema import make_instance, source_ref
from .common import DetSampler, seed_of
from .records import MONTHS
from .rename import FEMALE_OF, draw_person, family_of, full, surname

VERSION = "1"
STATES = ["shoda", "jeden zdroj", "rozpor", "neuvedeno"]
TARGET_FIELDS = {"údaj": {"type": "str"}, "hodnota": {"type": "str"}, "zdroje": {"type": "list"},
                 "stav": {"type": "enum", "enum": STATES}}

# town: nominative, the locative with its preposition
PLACES = [("Kolín", "v Kolíně"), ("Tábor", "v Táboře"), ("Plzeň", "v Plzni"), ("Písek", "v Písku"),
          ("Jihlava", "v Jihlavě"), ("Olomouc", "v Olomouci"), ("Brno", "v Brně"), ("Opava", "v Opavě"),
          ("Liberec", "v Liberci"), ("Hradec Králové", "v Hradci Králové"), ("Ústí nad Labem", "v Ústí nad Labem"),
          ("České Budějovice", "v Českých Budějovicích"), ("Pardubice", "v Pardubicích"), ("Zlín", "ve Zlíně"),
          ("Třebíč", "v Třebíči"), ("Kutná Hora", "v Kutné Hoře"), ("Litomyšl", "v Litomyšli"),
          ("Domažlice", "v Domažlicích"), ("Karlovy Vary", "v Karlových Varech"), ("Prostějov", "v Prostějově"),
          ("Znojmo", "ve Znojmě"), ("Beroun", "v Berouně"), ("Benešov", "v Benešově"), ("Chrudim", "v Chrudimi"),
          ("Klatovy", "v Klatovech"), ("Strakonice", "ve Strakonicích"), ("Rakovník", "v Rakovníku"),
          ("Nový Jičín", "v Novém Jičíně"), ("Mladá Boleslav", "v Mladé Boleslavi"), ("Jindřichův Hradec",
                                                                                   "v Jindřichově Hradci")]
OCCUPATIONS = [("učitel", "učitelka"), ("lékař", "lékařka"), ("právník", "právnička"), ("inženýr", "inženýrka"),
               ("úředník", "úřednice"), ("obchodník", "obchodnice"), ("malíř", "malířka"), ("novinář", "novinářka"),
               ("zahradník", "zahradnice"), ("lékárník", "lékárnice"), ("spisovatel", "spisovatelka"),
               ("architekt", "architektka"), ("knihovník", "knihovnice"), ("fotograf", "fotografka")]
# association type: nominative, genitive (Pěvecký spolek / Pěveckého spolku)
KINDS = [("Pěvecký spolek", "Pěveckého spolku"), ("Divadelní spolek", "Divadelního spolku"),
         ("Okrašlovací spolek", "Okrašlovacího spolku"), ("Čtenářský spolek", "Čtenářského spolku"),
         ("Hudební spolek", "Hudebního spolku"), ("Turistický spolek", "Turistického spolku")]
NAMES = ["Lumír", "Hlahol", "Tyl", "Svornost", "Vlastimil", "Beseda", "Slavoj", "Dalibor", "Záboj", "Lípa",
         "Vltavan", "Přátelství"]
# activity: nominative, dative, accusative
ACTIVITIES = [("sborový zpěv", "sborovému zpěvu", "sborový zpěv"),
              ("ochotnické divadlo", "ochotnickému divadlu", "ochotnické divadlo"),
              ("ochrana přírody", "ochraně přírody", "ochranu přírody"),
              ("výchova mládeže", "výchově mládeže", "výchovu mládeže"),
              ("péče o památky", "péči o památky", "péči o památky"),
              ("osvětová činnost", "osvětové činnosti", "osvětovou činnost"),
              ("pořádání přednášek", "pořádání přednášek", "pořádání přednášek"),
              ("turistika", "turistice", "turistiku")]

SCHEMAS = {"person": ["datum narození", "místo narození", "povolání", "bydliště", "datum úmrtí"],
           "association": ["rok založení", "sídlo", "předseda", "počet členů", "činnost"]}
KIND_OF_FIELD = {"datum narození": "date", "datum úmrtí": "date", "místo narození": "place", "bydliště": "place",
                 "povolání": "occupation", "rok založení": "year", "sídlo": "place", "předseda": "person",
                 "počet členů": "count", "činnost": "activity"}
# single-valued facts that cannot both be true: only these get conflicting values (an occupation,
# residence, chairman, membership or activity can change over time or have several values)
CONFLICTABLE = {"datum narození", "místo narození", "datum úmrtí", "rok založení"}
ID_STYLES = {"Z": lambda k: f"Z{k + 1}", "A": lambda k: "ABCDEFG"[k], "1": lambda k: str(k + 1)}


# ----------------------------------------------------------------------------- values

def draw_value(kind: str, rng, entity: dict, other=None):
    """A value of a field kind (JSON-serializable), different from `other` if given."""
    for _ in range(50):
        if kind == "date":
            v = [rng.randint(1820, 1950), rng.randint(1, 12), rng.randint(1, 28)]
        elif kind == "year":
            v = rng.randint(1850, 1935)
        elif kind == "place":
            v = rng.randrange(len(PLACES))
        elif kind == "occupation":
            v = rng.randrange(len(OCCUPATIONS))
        elif kind == "person":
            v = draw_person(rng, rng.random() < 0.3, set())
        elif kind == "count":
            v = rng.randint(12, 240)
        elif kind == "activity":
            v = rng.randrange(len(ACTIVITIES))
        else:
            raise ValueError(kind)
        if v != other:
            return v
    raise Reject("no other value")


def conflicting(kind: str, rng, v):
    """A different but plausible value of the same field (a nearby date or number, another place)."""
    if kind == "date":
        y, m, d = v
        choice = rng.randrange(3)
        if choice == 0:
            return [y + rng.choice([-2, -1, 1, 2]), m, d]
        if choice == 1:
            return [y, m, d + rng.choice([-3, -1, 1, 2]) if 4 <= d <= 25 else (d % 27) + 1]
        return [y, (m % 12) + 1, d]
    if kind in ("year", "count"):
        return v + rng.choice([-5, -2, -1, 1, 3, 10])
    return draw_value(kind, rng, {}, other=v)


def canonical(kind: str, v, female: bool = False) -> str:
    if kind == "date":
        return f"{v[0]:04d}-{v[1]:02d}-{v[2]:02d}"
    if kind in ("year", "count"):
        return str(v)
    if kind == "place":
        return PLACES[v][0]
    if kind == "occupation":
        return OCCUPATIONS[v][1 if female else 0]
    if kind == "person":
        return full(v, "nom")
    if kind == "activity":
        return ACTIVITIES[v][0]
    raise ValueError(kind)


def date_text(v, style: str) -> str:
    y, m, d = v
    if style == "long":
        return f"{d}. {MONTHS[m - 1]} {y}"
    if style == "numeric":
        return f"{d}. {m}. {y}"
    return f"{y:04d}-{m:02d}-{d:02d}"


# ----------------------------------------------------------------------------- rendering

def _g(female: bool, m: str, f: str) -> str:
    return f if female else m


def entity_name(ent: dict) -> str:
    return full(ent, "nom") if ent["kind"] == "person" else f"{KINDS[ent['type']][0]} {NAMES[ent['name']]}"


def render_record(ent: dict, facts: list) -> str:
    head = ("jméno: " if ent["kind"] == "person" else "název: ") + entity_name(ent)
    lines = [head]
    for field, v, style in facts:
        kind = KIND_OF_FIELD[field]
        if kind == "date":
            val = date_text(v, "iso" if style % 2 else "numeric")
        else:
            val = canonical(kind, v, ent.get("female", False))
        lines.append(f"{field}: {val}")
    return "\n".join(lines)


def render_passage(ent: dict, facts: list) -> str:
    """Template sentences, one or two facts each, in the order of the facts; the first sentence
    names the entity in full, later ones by the surname / "Spolek"."""
    out, named = [], False
    f = ent.get("female", False)
    by = {field: (v, style) for field, v, style in facts}

    def subj():
        nonlocal named
        if ent["kind"] == "person":
            s = surname(ent, "nom") if named else full(ent, "nom")
        else:
            s = "Spolek" if named else entity_name(ent)
        named = True
        return s

    done = set()
    for field, v, style in facts:
        if field in done:
            continue
        done.add(field)
        kind = KIND_OF_FIELD[field]
        if field == "datum narození" and "místo narození" in by and "místo narození" not in done:
            pv, _ = by["místo narození"]
            done.add("místo narození")
            out.append(f"{subj()} se {_g(f, 'narodil', 'narodila')} {date_text(v, 'long' if style % 2 else 'numeric')} "
                       f"{PLACES[pv][1]}.")
        elif field == "datum narození":
            out.append(f"{subj()} se {_g(f, 'narodil', 'narodila')} {date_text(v, 'long' if style % 2 else 'numeric')}.")
        elif field == "místo narození":
            if style % 2:
                out.append(f"{subj()} se {_g(f, 'narodil', 'narodila')} {PLACES[v][1]}.")
            else:
                who = full(ent, "gen") if not named else surname(ent, "gen")
                named = True
                out.append(f"Rodištěm {who} je {PLACES[v][0]}.")
        elif field == "povolání":
            occ = OCCUPATIONS[v][1 if f else 0]
            out.append(f"{subj()} {_g(f, 'pracoval', 'pracovala')} jako {occ}." if style % 2 else
                       f"{subj()} {_g(f, 'byl', 'byla')} povoláním {occ}.")
        elif field == "bydliště":
            out.append(f"{subj()} {_g(f, 'žil', 'žila') if style % 2 else _g(f, 'bydlel', 'bydlela')} {PLACES[v][1]}.")
        elif field == "datum úmrtí":
            out.append(f"{subj()} {_g(f, 'zemřel', 'zemřela')} {date_text(v, 'long' if style % 2 else 'numeric')}.")
        elif field == "rok založení":
            out.append(f"{subj()} byl založen roku {v}." if style % 2 else f"{subj()} vznikl v roce {v}.")
        elif field == "sídlo":
            out.append(f"{subj()} sídlil {PLACES[v][1]}." if style % 2 else
                       f"{subj()} měl sídlo {PLACES[v][1]}.")
        elif field == "předseda":
            fem = v["female"]
            out.append(f"V čele spolku {_g(fem, 'stál', 'stála')} {full(v, 'nom')}." if style % 2 else
                       f"{_g(fem, 'Předsedou spolku byl', 'Předsedkyní spolku byla')} {full(v, 'nom')}.")
        elif field == "počet členů":
            out.append(f"{subj()} měl {v} členů." if style % 2 else f"{subj()} sdružoval {v} členů.")
        elif field == "činnost":
            out.append(f"{subj()} se věnoval {ACTIVITIES[v][1]}." if style % 2 else
                       f"{subj()} se zaměřoval na {ACTIVITIES[v][2]}.")
        else:
            raise ValueError(kind)
    return " ".join(out)


def render_sources(recipe: dict) -> dict[str, str]:
    ents = {"target": recipe["entity"], "distractor": recipe.get("distractor")}
    out = {}
    for s in recipe["sources"]:
        ent = ents[s["about"]]
        out[s["id"]] = render_record(ent, s["facts"]) if s["format"] == "record" else render_passage(ent, s["facts"])
    return out


# ----------------------------------------------------------------------------- target

def consolidate(recipe: dict) -> list[dict]:
    ent = recipe["entity"]
    tsrc = [s for s in recipe["sources"] if s["about"] == "target"]
    if not tsrc:
        return []
    out = []
    for field in SCHEMAS[ent["kind"]]:
        kind = KIND_OF_FIELD[field]
        groups: dict[str, list[str]] = {}
        for s in tsrc:
            for f, v, _style in s["facts"]:
                if f == field:
                    groups.setdefault(canonical(kind, v, ent.get("female", False)), []).append(s["id"])
        if not groups:
            out.append({"údaj": field, "hodnota": None, "zdroje": [], "stav": "neuvedeno"})
        elif len(groups) == 1:
            (val, ids), = groups.items()
            out.append({"údaj": field, "hodnota": val, "zdroje": ids, "stav": "shoda" if len(ids) > 1 else "jeden zdroj"})
        else:
            for val, ids in groups.items():
                out.append({"údaj": field, "hodnota": val, "zdroje": ids, "stav": "rozpor"})
    return out


def _recipe(inst: dict) -> dict:
    d = next((d for d in inst.get("derived") or [] if d.get("field") == "entity"), None)
    r = ((d or {}).get("params") or {}).get("recipe")
    if not r:
        raise Reject("the instance has no recorded consolidation recipe")
    return r


# ----------------------------------------------------------------------------- sampler

def _entity(kind: str, rng) -> dict:
    if kind == "person":
        p = draw_person(rng, rng.random() < 0.5, set())
        return {"kind": "person", **p}
    return {"kind": "association", "type": rng.randrange(len(KINDS)), "name": rng.randrange(len(NAMES))}


def _distractor(ent: dict, rng) -> dict:
    if ent["kind"] == "person":
        if rng.random() < 0.5 and family_of(ent["last"]) in FEMALE_OF:
            fam = family_of(ent["last"])
            last = fam if ent["female"] else FEMALE_OF[fam]
            d = draw_person(rng, not ent["female"], set(), last=last)
        else:
            d = draw_person(rng, ent["female"], set(), {ent["first"]}, last=ent["last"])
        return {"kind": "person", **d}
    name = rng.choice([k for k in range(len(NAMES)) if k != ent["name"]])
    return {"kind": "association", "type": ent["type"], "name": name}


class ConsolidationBundle(DetSampler):
    """sem.consolidate, route synthetic: the bundle is drawn in code (module docstring); the
    sampled document is only the sampling unit."""
    name = "consolidation_bundle"
    version = VERSION
    SUPPORTED = {"entity_kind": ("person", "association"), "source_format": ("records", "passages", "mixed"),
                 "entity_present": (True, False)}

    def make(self, ctx, task, spec, doc, stratum):
        params = self.params(ctx, task, spec, doc)
        if params is None:
            return None
        rng = ctx.rng(task["id"], "consolidate", doc["id"])
        conf = spec.get("parameters") or {}
        if "entity_kind" not in conf:
            params["entity_kind"] = rng.choice(["person", "association"])
        if "source_format" not in conf:
            params["source_format"] = rng.choice(["records", "passages", "mixed", "mixed"])
        if "entity_present" not in conf:
            params["entity_present"] = rng.random() >= spec.get("absent_share", 0.05)
        kind = "person" if params["entity_kind"] == "person" else "association"
        ent = _entity(kind, rng)
        fields = SCHEMAS[kind]
        present = str(params["entity_present"]).lower() == "true"
        n_t = rng.randint(2, 4) if present else 0
        has_d = (not present) or rng.random() < spec.get("distractor_share", 0.6)
        dist = _distractor(ent, rng) if has_d else None
        truth = {}
        for f in fields:
            k = KIND_OF_FIELD[f]
            if f == "datum úmrtí":
                b = truth["datum narození"]
                truth[f] = [b[0] + rng.randint(35, 90), rng.randint(1, 12), rng.randint(1, 28)]
            else:
                truth[f] = draw_value(k, rng, {})
        sources = []
        n_conf = 0
        if present:
            missing = set(rng.sample(fields, rng.choice([0, 1, 1, 2])))
            given = [f for f in fields if f not in missing]
            per = {k: [] for k in range(n_t)}
            for f in given:
                m = rng.choice([1, 1, 2, 2, 3])
                for k in rng.sample(range(n_t), min(m, n_t)):
                    per[k].append(f)
            for k in range(n_t):          # every source says something
                if not per[k]:
                    per[k].append(rng.choice(given))
            holders = {f: [k for k in range(n_t) if f in per[k]] for f in given}
            want_conf = int(conf.get("conflicts", rng.choice([0, 1, 1, 2])))
            conflicts = {}
            able = [f for f in given if len(holders[f]) >= 2 and f in CONFLICTABLE]
            for f in rng.sample(able, k=min(want_conf, len(able))):
                hs = holders[f]
                cut = rng.randint(1, len(hs) - 1)
                conflicts[f] = (set(rng.sample(hs, cut)), conflicting(KIND_OF_FIELD[f], rng, truth[f]))
            n_conf = len(conflicts)
            for k in range(n_t):
                facts = []
                for f in fields:
                    if f not in per[k]:
                        continue
                    v = conflicts[f][1] if f in conflicts and k in conflicts[f][0] else truth[f]
                    facts.append([f, v, rng.randrange(2)])
                sources.append({"about": "target", "facts": facts})
        if dist is not None:
            dfacts = [[f, draw_value(KIND_OF_FIELD[f], rng, {}), rng.randrange(2)]
                      for f in sorted(rng.sample(fields, rng.randint(2, 4)), key=fields.index)]
            for fact in dfacts:
                if fact[0] == "datum úmrtí":
                    b = next((x[1] for x in dfacts if x[0] == "datum narození"), None)
                    if b:
                        fact[1] = [b[0] + rng.randint(35, 90), rng.randint(1, 12), rng.randint(1, 28)]
            sources.append({"about": "distractor", "facts": dfacts})
        if not sources:
            return None
        rng.shuffle(sources)
        style = rng.choice(sorted(ID_STYLES))
        fmt = params["source_format"]
        for k, s in enumerate(sources):
            s["id"] = ID_STYLES[style](k)
            s["format"] = {"records": "record", "passages": "passage"}.get(fmt) or rng.choice(["record", "passage"])
        if fmt == "mixed" and len({s["format"] for s in sources}) == 1 and len(sources) > 1:
            sources[0]["format"] = "record" if sources[0]["format"] == "passage" else "passage"
        recipe = {"rule": f"{self.name}-{self.version}", "entity": ent, "distractor": dist, "sources": sources,
                  "fields": fields}
        texts = render_sources(recipe)
        params.update({"n_sources": len(sources), "conflicts": n_conf, "distractor": dist is not None,
                       "entity_present": present})
        n_words = sum(len(t.split()) for t in texts.values())
        lo, hi = spec["length_words"]
        if not lo <= n_words <= hi:
            return None
        inp = {"entity": entity_name(ent), "fields": ", ".join(fields), "sources": texts}
        rule = ("a key-value record or template passage rendered from facts drawn in code (explicit tables of "
                "names, towns, occupations, associations); the sampled document is only the sampling unit")
        derived = [{"field": "entity", "kind": "given", "rule": "the target entity's name, nominative",
                    "params": {"recipe": recipe, "seed": seed_of(ctx, task["id"], doc["id"])}},
                   {"field": "fields", "kind": "given", "rule": "the schema of the entity kind"}]
        derived += [{"field": f"sources.{sid}", "kind": "generated", "method": "deterministic", "generator": self.name,
                     "generator_version": self.version, "from": ["sampling_unit"], "rule": rule} for sid in texts]
        anchor = (0, min(len(doc["text"]), 200))
        return make_instance(task_id=task["id"], parameters=params, input=inp,
                             sources=[source_ref(doc, anchor, "context", "sampling_unit")],
                             sampler=self.info(), seed=ctx.seed, strata=stratum, derived=derived)


class ConsolidateTarget(LocalGenerator):
    """records: one per field (údaj, hodnota, zdroje, stav), recomputed from the recipe."""
    name = "consolidate_target"
    version = VERSION
    method = "deterministic"
    tools = {"tables": "czech_gen.det.consolidate (towns, occupations, associations) and the rename.py name table"}

    def target(self, instance):
        return {"fields": TARGET_FIELDS, "records": consolidate(_recipe(instance)), "as_list": True}

    def validate(self, rec, target):
        try:
            r = _recipe(rec)
        except Reject as e:
            return [str(e)]
        p = []
        inp, par = rec["input"], rec["parameters"]
        if render_sources(r) != inp.get("sources"):
            p.append("the sources are not the rendering of the recipe's facts")
        if inp.get("entity") != entity_name(r["entity"]):
            p.append("the entity is not the recipe's")
        ids = list(inp.get("sources") or {})
        dist_ids = {s["id"] for s in r["sources"] if s["about"] == "distractor"}
        for x in target.get("records") or []:
            if x.get("stav") not in STATES:
                p.append(f"unknown state {x.get('stav')!r}")
            if any(i not in ids for i in x.get("zdroje") or []):
                p.append("a source id that is not in the input")
            if set(x.get("zdroje") or []) & dist_ids:
                p.append("a distractor source is cited")
            if (x.get("hodnota") is None) != (x.get("stav") == "neuvedeno"):
                p.append("a missing value must be neuvedeno and the other way round")
        if r.get("distractor") is not None and entity_name(r["distractor"]) == entity_name(r["entity"]):
            p.append("the distractor has the entity's name")
        present = any(s["about"] == "target" for s in r["sources"])
        if bool(par.get("entity_present")) != present:
            p.append("entity_present does not match the sources")
        return p


SAMPLERS = [ConsolidationBundle()]
GENERATORS = [ConsolidateTarget]
TASKS = {"sem.consolidate": ("consolidation_bundle", "consolidate_target")}
