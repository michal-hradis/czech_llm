"""Prompt structure variants of training examples (#138): re-export only, no new records.

    st = Structurer(presenter, cfg["structure"], seed)        # export config `structure:`
    ex = st.example(record, epoch)                            # one single-record example
    extra = st.extra(records, epoch)                          # combined and multi-turn examples

Every prod-export-v4 example is one Czech user turn: the instruction, then the input. The
presenter (compose.py) varies the wording; this module varies the structure around it:

* **Position** of the instruction: before the input, after it, or split (the core, the short
  task, before the input; the stated, format and empty-answer clauses after it). Instructions
  that point forward ("následující text", "below") are never put after the input, those that
  point back ("výše") never before it.
* **System message**: none, a generic one, one naming the catalogue task, or the instruction
  itself as the system message with only the input in the user turn.
* **English instruction** for Czech input (tasks/presentation/english.yaml, English cores in
  tasks/presentation/pools_en/): only for a listed subset of tasks and renderings whose English
  wording stays exact; a sentence states the answer language where the answer is new text.
* **Two requests in one message** (`extra`): two accepted records with the same displayed input
  text and the same source component(s) (so in the same split), of two different listed tasks,
  each instruction as the presenter composes it, with a clause that defines the combined answer
  (a heading per part). Never a pair that covers a reserved held-out composition
  (variation.yaml#heldout, its catalogue `composes`, widened by structure.yaml heldout_related).
* **Follow-up turns** (`extra`): the first turn is a presented record and its answer; the second
  asks for an exact derivative of the same canonical target and is answered by it:
    subset      ext.ner (all types, nested annotation) -> "jen osoby": the all -> subset projection
    correction  ext.ner: the first turn asks for some types, then "Ne, myslel jsem ...": another
                subset projection of the same annotation
    reformat    any record: the same target in another rendering, the request being the format
                clause of that rendering (gen.format_convert applied to the first answer)
  Only the last assistant turn is the training target in czech_train (earlier turns are prompt).

Every choice is stable_unit(seed, record, epoch, "structure", part): deterministic by seed. The
shares are in the export config and every example's meta["structure"] records the result.
"""

from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path

import yaml

from czech_corpus.utils import stable_hash, stable_unit

from ..heldout import compositions, training_problem
from .compose import PRESENTATION_DIR, Presenter, matches, source_meta, strip_private
from .register import match

STRUCTURE_FILE = PRESENTATION_DIR / "structure.yaml"
ENGLISH_FILE = PRESENTATION_DIR / "english.yaml"
ENGLISH_POOLS = PRESENTATION_DIR / "pools_en"
# a format clause that asks for nothing but its own answer cannot be part of a combined request
EXCLUSIVE = re.compile(r"\b(pouze|jen|jedin\w*|nic jiného|nic dalšího|nic víc|bez komentář\w*)\b", re.I)
TEXT_ONLY = [{"field": "text", "kind": "text"}]
CZECH_LETTERS_RE = re.compile(r"[áčďéěíňóřšťúůýž]", re.I)


def _yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_english_pools(root: Path = ENGLISH_POOLS) -> dict:
    out = {}
    for p in sorted(root.glob("*.yaml")) if root.exists() else []:
        d = _yaml(p)
        out[d["task_id"]] = d
    return out


def _draw(shares: dict, x: float) -> str:
    total = sum(shares.values())
    acc = 0.0
    for k, w in shares.items():
        acc += w / total
        if x < acc:
            return k
    return list(shares)[-1]


def direction_re(words: list[str]) -> re.Pattern:
    """Whole words or phrases; one ending with * is a prefix (every inflected form)."""
    alts = [re.escape(w[:-1]) + r"\w*" if w.endswith("*") else re.escape(w) for w in words]
    return re.compile(r"\b(" + "|".join(alts) + r")\b", re.I)


def heldout_combination(tasks, cat, related: dict | None = None) -> str | None:
    """The reserved held-out composition a set of tasks shown together would cover (None if
    none): every component of the composition, or a task related to it, is among `tasks`."""
    tasks = set(tasks)
    for comp in sorted(compositions(cat)):
        if comp in tasks:
            return comp
        parts = cat.task(comp).get("composes") or []
        if parts and all(({c} | set((related or {}).get(c) or [])) & tasks for c in parts):
            return comp
    return None


HELDOUT_PARTS = {"english", "position", "system", "combined_pairs", "combined_wording", "followup"}
EN_NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def _traits_english(rec: dict) -> dict | None:
    from czech_gen.teacher_ext.traits import english_input
    return english_input(rec)


# English inputs of tasks with more than one input field (english.yaml `inputs`): the English values of
# the fields and placeholders that the Czech input has in Czech (None: no English for this record)
ENGLISH_INPUTS = {"text_traits": _traits_english}


def english_fills(fills: dict, vals: dict) -> dict:
    """The presenter's placeholder values plus their English wordings (ret.query_generate's
    „tři dotazy“ is n_queries_en "three queries")."""
    out = dict(fills)
    n = vals.get("n_queries")
    if isinstance(n, int) and not isinstance(n, bool):
        out["n_queries_en"] = f"{EN_NUMBERS.get(n, n)} {'query' if n == 1 else 'queries'}"
    return out


class Structurer:
    def __init__(self, presenter: Presenter, config: dict | None, seed: int = 0, spec: dict | None = None,
                 english: dict | None = None, english_pools: dict | None = None):
        c = config or {}
        self.p, self.seed, self.cfg = presenter, seed, c
        self.spec = spec or _yaml(STRUCTURE_FILE)
        self.en = english or _yaml(ENGLISH_FILE)
        self.en_pools = english_pools if english_pools is not None else load_english_pools()
        self.position = c.get("position") or {"before": 1.0}
        self.system = c.get("system") or {"none": 1.0}
        self.english_share = float((c.get("english") or {}).get("share", 0.0))
        # training cores, or (evaluation of instruction generalization) only the held-out ones
        # held-out structure parts (evaluation only, never a training export; structure.yaml `heldout`):
        # english (the held-out English cores), position (held-out positions), system (held-out
        # system messages), combined_pairs (only the reserved task pairs), combined_wording and
        # followup (held-out announcement, answer-format and follow-up wording)
        self.heldout = set(c.get("heldout") or [])
        unknown = self.heldout - HELDOUT_PARTS
        if unknown:
            raise ValueError(f"structure.heldout: unknown parts {sorted(unknown)} (known: {sorted(HELDOUT_PARTS)})")
        if (c.get("english") or {}).get("cores", "training") == "heldout":
            self.heldout.add("english")
        self.english_heldout = "english" in self.heldout
        held_pos = set(self.spec.get("heldout", {}).get("positions") or [])
        if held_pos & set(self.position) and "position" not in self.heldout:
            raise ValueError(f"structure.position: {sorted(held_pos & set(self.position))} are held-out positions "
                             "(evaluation only: structure.heldout [position])")
        self.heldout_pairs = {tuple(sorted(x.split("+"))) for x in self.spec.get("heldout", {}).get("pairs") or []}
        comb = c.get("combined") or {}
        self.combined_share = float(comb.get("share", 0.0))
        self.combined_tasks = set(comb.get("tasks") or [])
        self.max_per_pair = comb.get("max_per_pair")        # combined examples per task pair (None: no cap)
        fu = c.get("followup") or {}
        self.followup = {k: float(v) for k, v in fu.items() if k not in ("reformat_types", "bullets_tasks")}
        self.reformat_types = set(fu.get("reformat_types") or [])
        self.bullets_tasks = set(fu.get("bullets_tasks") or ["sum.abstractive"])
        words = self.spec["direction_words"]
        self.forward, self.backward = (direction_re(words[k]) for k in ("forward", "backward"))

    def wording(self, section: str, part: str) -> str:
        """The section of structure.yaml (system, combined, followup) to draw wording from: its
        held-out counterpart (`heldout.<section>`) when that part is held out."""
        return self.spec["heldout"][section] if part in self.heldout else self.spec[section]

    @property
    def is_heldout(self) -> bool:
        """Renders any held-out part: never a training export."""
        return bool(self.heldout)

    def _u(self, rid: str, epoch: int, *part) -> float:
        return stable_unit(self.seed, rid, epoch, "structure", *part)

    def _pick(self, options: list, rid: str, epoch: int, *part):
        k = int(self._u(rid, epoch, *part) * len(options))
        return k, options[k]

    # -------------------------------------------------------------- single-record examples
    def example(self, rec: dict, epoch: int = 0, demos: list[dict] | None = None) -> dict | None:
        ex = self.p.example(rec, seed=self.seed, epoch=epoch, demos=demos, private=True)
        if ex is None:
            return None
        if ex["meta"].get("demonstration"):        # a worked example has its own fixed structure
            ex["meta"]["structure"] = {"kind": "single", "position": "before", "system": "none", "language": "cs"}
            return strip_private(ex)
        return strip_private(self.restructure(rec, ex, epoch))

    def restructure(self, rec: dict, ex: dict, epoch: int, english: bool = True, system: bool = True) -> dict:
        """The example `ex` (presenter, private) in a drawn position, system mode and language."""
        rid = rec["record_id"]
        task, constraints, block = ex["_task"], ex["_constraints"], ex["_block"]
        lang, en_meta = "cs", None
        if english and self.english_share and self._u(rid, epoch, "english") < self.english_share:
            got = self.english(rec, ex, epoch)
            if got:
                task, constraints, block, en_meta = got
                lang = "en"
        instruction = " ".join(x for x in (task, constraints) if x)
        position = _draw(self.position, self._u(rid, epoch, "position"))
        if not block.strip():
            position = "none"                       # every input is in the instruction
        elif position == "split" and not constraints:
            position = "before"
        if position == "after" and self.forward.search(instruction):
            position = "before"
        if position == "split" and (self.forward.search(constraints) or self.backward.search(task)):
            position = "before"
        if position == "split_reversed" and (not constraints or self.forward.search(task)
                                             or self.backward.search(constraints)):
            position = "before"
        if position == "before" and self.backward.search(instruction) and not self.forward.search(instruction):
            position = "after"
        mode = _draw(self.system, self._u(rid, epoch, "system")) if system else "none"
        if mode == "instruction" and not block.strip():
            mode = "none"
        if mode == "task" and lang == "en":
            mode = "generic"
        messages, variant = [], None
        if mode == "generic":
            sysw = self.wording("system", "system")
            variant, text = self._pick(sysw["generic_en" if lang == "en" else "generic"], rid, epoch, "sysvar")
            messages.append({"role": "system", "content": text})
        elif mode == "task":
            variant, text = self._pick(self.wording("system", "system")["task"], rid, epoch, "sysvar")
            messages.append({"role": "system", "content": text.format(name=self.p.cat.task(rec["task_id"])["name"])})
        if mode == "instruction":
            messages += [{"role": "system", "content": instruction}, {"role": "user", "content": block}]
            position = "system"
        else:
            if position == "none":
                content = instruction
            elif position == "after":
                content = f"{block}\n\n{instruction}"
            elif position == "split":
                content = f"{task}\n\n{block}\n\n{constraints}"
            elif position == "split_reversed":          # held out: the clauses before the input, the core after it
                content = f"{constraints}\n\n{block}\n\n{task}"
            else:
                content = f"{instruction}\n\n{block}"
            messages.append({"role": "user", "content": content})
        messages.append(ex["messages"][-1])
        ex["messages"] = messages
        m = ex["meta"]
        m["layout"]["position"] = position
        m["structure"] = {"kind": "single", "position": position, "system": mode, "language": lang}
        if variant is not None:
            m["structure"]["system_variant"] = variant
        if self.heldout:
            m["structure"]["heldout"] = sorted(self.heldout)
        if en_meta:
            m["core"] = en_meta.pop("core")
            m["format"] = en_meta.pop("format")
            m["stated"] = en_meta.pop("stated")
            m["register"] = "en"
            m["layout"]["labels"] = en_meta.pop("labels")
            m["structure"].update(en_meta)
        return ex

    # -------------------------------------------------------------- English instructions
    def english_cores(self, task_id: str) -> list[dict]:
        pool = self.en_pools.get(task_id)
        return [c for c in (pool or {}).get("cores") or [] if bool(c.get("heldout")) == self.english_heldout]

    def english(self, rec: dict, ex: dict, epoch: int):
        """(task, constraints, input block, meta) of an English instruction for the example, or
        None when the task or the drawn rendering has no exact English wording."""
        tid, rid = rec["task_id"], rec["record_id"]
        es = (self.en.get("tasks") or {}).get(tid)
        rendering = ex["meta"]["rendering"]
        fields = self.p._tspec(rec)["input"]
        if not es or rendering not in es["renderings"] or (fields != TEXT_ONLY and not es.get("inputs")):
            return None
        given = ENGLISH_INPUTS[es["inputs"]](rec) if es.get("inputs") else {}
        if given is None:
            return None
        ttype = self.p.cat.task(tid)["canonical_target"]["type"]
        fmt = self.en["renderings"].get(f"{ttype}.{rendering}")
        vals = self.p.values(rec)
        defaults = self.p._tspec(rec).get("core_defaults") or {}
        cat_defaults = {p["name"]: p.get("default") for p in self.p.cat.task(tid).get("parameters") or []}
        dvals = {**{k: cat_defaults.get(k) for k in defaults}, **vals}
        # a core without a condition on a core_defaults parameter presupposes its default (#136)
        cores = [c for c in self.english_cores(tid) if matches(c.get("when"), vals)
                 and all(k in (c.get("when") or {}) or matches({k: d}, dvals) for k, d in defaults.items())]
        if fmt is None or not cores:
            return None
        style = self.p._draw(self.p.styles, self._u(rid, epoch, "en_style"))
        of_style = [c for c in cores if c.get("style") == style] or cores
        core = of_style[int(self._u(rid, epoch, "en_core") * len(of_style))]
        parts, stated = [], []
        fills = None
        for i, st in enumerate(es.get("stated") or []):
            if not matches(st.get("when"), vals):
                continue
            k = int(self._u(rid, epoch, "en_stated", i) * len(st["text"]))
            stated.append(f"{i}.{k}")
            text = st["text"][k]
            if "{" in text:                 # a parameter or a given expression ({max_words}, {keep}, {n})
                fills = fills if fills is not None else english_fills(self.p.fill_values(rec, ex["_shown"], rendering), vals)
                text = Presenter.fill(text, fills)
                if text is None:
                    return None
            if text:
                parts.append(text)
        k = int(self._u(rid, epoch, "en_format") * len(fmt["clauses"]))
        clause = fmt["clauses"][k]
        if fmt.get("optional") and core.get("style") in ("terse", "user_request") and self._u(rid, epoch, "en_omit") < 0.5:
            clause = ""
        if clause:
            parts.append(clause)
        empty = self.p._tspec(rec).get("empty")
        empty_k = None
        if fmt.get("empty") and (empty is True or (isinstance(empty, dict) and matches(empty, vals))):
            empty_k, text = self._pick(fmt["empty"], rid, epoch, "en_empty")
            parts.append(text)
        lang_k = None
        if es.get("answer_language"):
            lang_k, text = self._pick(self.en["answer_language"], rid, epoch, "en_language")
            parts.append(text)
        blocks, labels = [], {}
        for i, f in enumerate(fields):
            value = given[f["field"]] if f["field"] in given else ex["_shown"]["input"].get(f["field"])
            if value is None:
                continue
            _, label = self._pick(self.en["labels"][f["kind"]], rid, epoch, "en_label", *([i] if i else []))
            labels[f["field"]] = label
            tag = self.p.spec.layouts["labels"][f["kind"]]["tag"]
            blocks.append(self.p._wrap(value, label, tag, ex["meta"]["layout"]["wrapper"], len(fields) > 1))
        task = core["text"]
        if "{" in task:                     # an input placeholder of the core ({question}), in English
            task = Presenter.fill(task, {**self.p.fill_values(rec, ex["_shown"], rendering), **given})
            if task is None:
                return None
        meta = {"core": {"id": core["id"], "style": core.get("style"), "origin": core.get("origin"), "language": "en"},
                "format": {"clause": k, "own": False, "omitted": not clause, "empty": empty_k},
                "stated": stated, "labels": labels, "answer_language": lang_k,
                "english_pool_version": str(self.en_pools[tid]["version"])}
        return task, " ".join(parts), "\n\n".join(blocks), meta

    # -------------------------------------------------------------- extra examples
    def extra(self, records: list[dict], epoch: int = 0) -> list[dict]:
        """Combined-request and follow-up examples of the records (deterministic order)."""
        out = []
        if self.combined_share:
            out += self.combined(records, epoch)
        if any(self.followup.values()):
            out += self.followups(records, epoch)
        return out

    def _alt(self, rec: dict, epoch: int, k: int = 0) -> dict | None:
        """Another presentation of a record than its single example (a part of an extra example)."""
        ex = self.p.example(rec, seed=stable_hash(self.seed, "structure", k) % 2**31, epoch=epoch, private=True)
        return None if ex is None or ex["meta"].get("demonstration") else ex

    @staticmethod
    def _sources(recs: list[dict]) -> list[dict]:
        out, seen = [], set()
        for r in recs:
            for s in r["sources"]:
                key = (s.get("doc_id"), s.get("component"))
                if key not in seen:
                    seen.add(key)
                    out.append(s)
        return source_meta(out)

    @staticmethod
    def _components(rec: dict) -> tuple:
        return tuple(sorted({str(s.get("component") or s.get("doc_id")) for s in rec["sources"]}))

    def _finish(self, ex: dict, recs: list[dict], record_id: str, structure: dict, epoch: int) -> dict:
        m = ex["meta"]
        if self.heldout:
            structure = {**structure, "heldout": sorted(self.heldout)}
        m.update(record_id=record_id, epoch=epoch, sources=self._sources(recs),
                 label_quality=recs[0]["generation"].get("label_quality"), structure=structure)
        if recs[0]["generation"].get("projection"):
            m["projection"] = recs[0]["generation"]["projection"]
        return strip_private(ex)

    # ---- two requests in one message
    def combinable(self, rec: dict) -> bool:
        return (rec["task_id"] in self.combined_tasks and self.p.supported(rec) and rec.get("target") is not None
                and self.p._tspec(rec)["input"] == TEXT_ONLY and isinstance(rec["input"].get("text"), str)
                and not training_problem(rec, self.p.cat))

    def combined(self, records: list[dict], epoch: int) -> list[dict]:
        groups: dict[tuple, list[dict]] = {}
        for r in records:
            if self.combinable(r):
                groups.setdefault((r["input"]["text"], self._components(r)), []).append(r)
        out, per_pair = [], {}
        related = self.spec.get("heldout_related") or {}
        for key in sorted(groups, key=lambda k: stable_hash(*k)):
            g = sorted(groups[key], key=lambda r: r["record_id"])
            # the reserved pairs (structure.yaml heldout.pairs) only in an evaluation of held-out
            # combinations, and then only they
            want_held = "combined_pairs" in self.heldout
            pairs = [(a, b) for i, a in enumerate(g) for b in g[i + 1:]
                     if a["task_id"] != b["task_id"]
                     and (tuple(sorted((a["task_id"], b["task_id"]))) in self.heldout_pairs) == want_held
                     and not heldout_combination([a["task_id"], b["task_id"]], self.p.cat, related)]
            if not pairs:
                continue
            gid = f"{pairs[0][0]['record_id']}|{len(g)}"
            if self._u(gid, epoch, "combined") >= self.combined_share:
                continue
            a, b = pairs[int(self._u(gid, epoch, "pair") * len(pairs))]
            pair = tuple(sorted((a["task_id"], b["task_id"])))
            if self.max_per_pair is not None and per_pair.get(pair, 0) >= self.max_per_pair:
                continue
            if self._u(gid, epoch, "order") < 0.5:
                a, b = b, a
            ex = self._combine(a, b, epoch)
            if ex is not None:
                out.append(ex)
                per_pair[pair] = per_pair.get(pair, 0) + 1
        return out

    def _combine(self, a: dict, b: dict, epoch: int) -> dict | None:
        parts, regs = [], set()
        for r in (a, b):
            # a presentation whose format clause does not exclude the other answer, in the form of
            # address of the other request (one per message), without a backward reference
            for k in range(8):
                ex = self._alt(r, epoch, k)
                if (ex is not None and ex["_block"].strip() and not ex["meta"]["format"]["own"]
                        and ex["messages"][-1]["content"].strip() and not EXCLUSIVE.search(ex["_format_clause"] or "")
                        and not self.backward.search(ex["_instruction"])
                        and len(regs | ({ex["meta"]["register"]} - {"neutral"})) <= 1):
                    parts.append(ex)
                    regs |= {ex["meta"]["register"]} - {"neutral"}
                    break
            else:
                return None
        ea, eb = parts
        reg = regs.pop() if regs else "informal"
        gid = f"{a['record_id']}+{b['record_id']}"
        sp = self.wording("combined", "combined_wording")
        v, var = self._pick(sp["variants"], gid, epoch, "variant")
        _, intro = self._pick(sp["intro"], gid, epoch, "intro")
        lines = ([intro] if intro else []) + [var["request"].format(n=i + 1) + e["_instruction"] for i, e in enumerate(parts)]
        lines.append(match(var["clause"], reg))
        content = "\n".join(lines) + "\n\n" + ea["_block"]
        answer = "\n\n".join(var["heading"].format(n=i + 1) + "\n" + e["messages"][-1]["content"]
                             for i, e in enumerate(parts))
        ex = {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": answer}],
              "meta": copy.deepcopy(ea["meta"])}
        ex["meta"]["layout"]["position"] = "before"
        return self._finish(ex, [a, b], gid, {
            "kind": "combined", "variant": v, "position": "before", "system": "none", "language": "cs",
            "parts": [{"record_id": r["record_id"], "task_id": r["task_id"], "rendering": e["meta"]["rendering"],
                       "core": e["meta"]["core"]} for r, e in zip((a, b), parts)]}, epoch)

    # ---- follow-up turns
    def _ner_ok(self, rec: dict) -> bool:
        t = rec.get("target") or {}
        return (rec["task_id"] == "ext.ner" and rec["parameters"].get("label_set") == "all" and t.get("allow_nested")
                and len(t.get("label_set") or []) >= 2 and all(x in self.spec["ner_plural"] for x in t["label_set"]))

    @staticmethod
    def shorter_children(records: list[dict]) -> dict[str, dict]:
        """record id -> an accepted rw.shorten record whose input is that record's answer
        (FollowupShorter, czech_gen/teacher_ext/shorten.py: `derived` names the record)."""
        out = {}
        for r in records:
            if r["task_id"] != "rw.shorten" or r.get("target") is None:
                continue
            for d in r.get("derived") or []:
                if d.get("field") == "text" and d.get("kind") == "generated" and d.get("record_id"):
                    if d["record_id"] not in out or r["record_id"] < out[d["record_id"]]["record_id"]:
                        out[d["record_id"]] = r
        return out

    def followups(self, records: list[dict], epoch: int) -> list[dict]:
        out = []
        children = self.shorter_children(records) if self.followup.get("shorter") else {}
        for rec in records:
            if rec.get("target") is None or rec["generation"].get("projection") or not self.p.supported(rec):
                continue
            kinds = {}
            if self._ner_ok(rec):
                kinds.update({k: self.followup.get(k, 0.0) for k in ("subset", "correction")})
            ttype = self.p.cat.task(rec["task_id"])["canonical_target"]["type"]
            if ttype in self.reformat_types:
                kinds["reformat"] = self.followup.get("reformat", 0.0)
            if rec["task_id"] in self.bullets_tasks and ttype == "text":
                kinds["bullets"] = self.followup.get("bullets", 0.0)
            if rec["record_id"] in children:
                kinds["shorter"] = self.followup.get("shorter", 0.0)
            x = self._u(rec["record_id"], epoch, "followup")
            acc = 0.0
            for kind, share in kinds.items():
                if acc <= x < acc + share:
                    ex = (self._shorter(rec, epoch, children[rec["record_id"]]) if kind == "shorter"
                          else getattr(self, f"_{kind}")(rec, epoch))
                    if ex is not None:
                        out.append(ex)
                    break
                acc += share
        return out

    def _types_pl(self, labels: list[str]) -> str:
        pl = [self.spec["ner_plural"][x] for x in labels]
        return pl[0] if len(pl) == 1 else ", ".join(pl[:-1]) + " a " + pl[-1]

    def _second_turn(self, ex1: dict, text: str, answer: str) -> list[dict]:
        return ex1["messages"] + [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]

    def _project(self, rec: dict, epoch: int, k: int, exclude: set | None = None, rendering: str | None = None):
        """A non-empty subset projection of an ext.ner record (another type set than `exclude`) and
        its answer in `rendering` (None: the projection only)."""
        from .export import project_subset
        for j in range(6):
            rng = random.Random(stable_hash(self.seed, rec["record_id"], epoch, "structure", "subset", k, j))
            proj = project_subset(rec, rng)
            if proj is None or not proj["target"]["spans"] or frozenset(proj["target"]["label_set"]) == exclude:
                continue
            if rendering is None:
                return proj, None
            shown = {"input": proj["input"], "target": proj["target"], "view": None, "items_field": None}
            out = self.p._output(proj, rendering, shown)
            if out is not None:
                return proj, out
        return None, None

    def _subset(self, rec: dict, epoch: int) -> dict | None:
        ex1 = self._alt(rec, epoch)
        if ex1 is None:
            return None
        r = ex1["meta"]["rendering"]
        proj, out2 = self._project(rec, epoch, 0, rendering=r)
        if proj is None or out2 == ex1["messages"][-1]["content"]:
            return None
        k, phrase = self._pick(self.wording("followup", "followup")["subset"], rec["record_id"], epoch, "phrase")
        text = match(phrase, ex1["meta"]["register"] if ex1["meta"]["register"] != "neutral" else "informal")
        ex = {"messages": self._second_turn(ex1, text.format(types_pl=self._types_pl(proj["target"]["label_set"])), out2),
              "meta": ex1["meta"]}
        return self._finish(ex, [rec], f"{rec['record_id']}~followup-subset", {
            "kind": "followup", "followup": "subset", "phrase": k, "position": ex1["meta"]["layout"]["position"],
            "system": "none", "language": "cs", "turns": 2,
            "answers": [{"record_id": rec["record_id"], "rendering": r},
                        {"record_id": proj["record_id"], "rendering": r, "label_set": proj["target"]["label_set"]}]}, epoch)

    def _correction(self, rec: dict, epoch: int) -> dict | None:
        first, _ = self._project(rec, epoch, 1)
        if first is None:
            return None
        ex1 = self._alt(first, epoch)
        if ex1 is None:
            return None
        r = ex1["meta"]["rendering"]
        proj, out2 = self._project(rec, epoch, 2, exclude=frozenset(first["target"]["label_set"]), rendering=r)
        if proj is None or out2 == ex1["messages"][-1]["content"]:
            return None
        k, phrase = self._pick(self.wording("followup", "followup")["correction"], rec["record_id"], epoch, "phrase")
        text = match(phrase, ex1["meta"]["register"] if ex1["meta"]["register"] != "neutral" else "informal")
        ex = {"messages": self._second_turn(ex1, text.format(types_pl=self._types_pl(proj["target"]["label_set"])), out2),
              "meta": ex1["meta"]}
        return self._finish(ex, [first], f"{rec['record_id']}~followup-correction", {
            "kind": "followup", "followup": "correction", "phrase": k, "position": ex1["meta"]["layout"]["position"],
            "system": "none", "language": "cs", "turns": 2,
            "answers": [{"record_id": first["record_id"], "rendering": r, "label_set": first["target"]["label_set"]},
                        {"record_id": proj["record_id"], "rendering": r, "label_set": proj["target"]["label_set"]}]}, epoch)

    def _first_text(self, rec: dict, epoch: int, renderings: tuple) -> dict | None:
        """A presentation of a text record in one of `renderings` (the first answer of a follow-up)."""
        for k in range(6):
            ex1 = self._alt(rec, epoch, k)
            if ex1 is not None and ex1["meta"]["rendering"] in renderings:
                return ex1
        return None

    def _reg(self, ex1: dict) -> str:
        return ex1["meta"]["register"] if ex1["meta"]["register"] != "neutral" else "informal"

    def _bullets(self, rec: dict, epoch: int) -> dict | None:
        """A summary, then „v bodech“: the same sentences as a dash list, one sentence a line (an
        exact restructuring; only answers whose sentence boundaries are unambiguous)."""
        from ..det.commands import sentences
        ex1 = self._first_text(rec, epoch, ("plain",))
        if ex1 is None:
            return None
        text = ex1["messages"][-1]["content"].strip()
        spans = sentences(text) if text == (rec["target"].get("text") or "").strip() else None
        if not spans or not 2 <= len(spans) <= 8:
            return None
        answer = "\n".join("- " + text[a:b].strip() for a, b in spans)
        k, phrase = self._pick(self.wording("followup", "followup")["bullets"], rec["record_id"], epoch, "phrase")
        ex = {"messages": self._second_turn(ex1, match(phrase, self._reg(ex1)), answer), "meta": ex1["meta"]}
        return self._finish(ex, [rec], f"{rec['record_id']}~followup-bullets", {
            "kind": "followup", "followup": "bullets", "phrase": k, "position": ex1["meta"]["layout"]["position"],
            "system": "none", "language": "cs", "turns": 2,
            "answers": [{"record_id": rec["record_id"], "rendering": "plain"},
                        {"record_id": rec["record_id"], "rendering": "bullets", "sentences": len(spans)}]}, epoch)

    def _shorter(self, rec: dict, epoch: int, child: dict) -> dict | None:
        """A summary, then „kratší“ (with or without the word limit): the answer is the rw.shorten
        record whose input is this summary (FollowupShorter), in the first turn's rendering."""
        ex1 = self._first_text(rec, epoch, ("plain", "json_wrapper"))
        if ex1 is None or " ".join((rec["target"].get("text") or "").split()) != " ".join(child["input"]["text"].split()):
            return None
        r = ex1["meta"]["rendering"]
        shown = {"input": child["input"], "target": child["target"], "view": None, "items_field": None}
        out2 = self.p._output(child, r, shown)
        if out2 is None or out2 == ex1["messages"][-1]["content"]:
            return None
        k, phrase = self._pick(self.wording("followup", "followup")["shorter"], rec["record_id"], epoch, "phrase")
        text = match(phrase, self._reg(ex1)).format(max_words=child["parameters"]["max_words"])
        ex = {"messages": self._second_turn(ex1, text, out2), "meta": ex1["meta"]}
        return self._finish(ex, [rec, child], f"{rec['record_id']}~followup-shorter", {
            "kind": "followup", "followup": "shorter", "phrase": k, "position": ex1["meta"]["layout"]["position"],
            "system": "none", "language": "cs", "turns": 2,
            "answers": [{"record_id": rec["record_id"], "rendering": r},
                        {"record_id": child["record_id"], "rendering": r,
                         "max_words": child["parameters"]["max_words"]}]}, epoch)

    def _reformat(self, rec: dict, epoch: int) -> dict | None:
        ex1 = self._alt(rec, epoch)
        if ex1 is None:
            return None
        r1 = ex1["meta"]["rendering"]
        ttype = self.p.cat.task(rec["task_id"])["canonical_target"]["type"]
        rid = rec["record_id"]
        reg = ex1["meta"]["register"] if ex1["meta"]["register"] != "neutral" else "informal"
        for r2 in sorted((r for r in self.p.offered(rec) if r != r1), key=lambda r: self._u(rid, epoch, "r2", r)):
            out2 = self.p._output(rec, r2, ex1["_shown"])
            if out2 is None or out2 == ex1["messages"][-1]["content"]:
                continue
            fmt = self.p.format_spec(rec, r2)          # parameter-dependent clauses (#136: ranking cutoffs)
            fills = self.p.fill_values(rec, ex1["_shown"], r2)
            clauses = [c for c in fmt["clauses"] if c and Presenter.fill_addressed(c, fills, reg)]
            if not clauses:
                continue
            ck = int(self._u(rid, epoch, "r2clause") * len(clauses))
            clause = Presenter.fill_addressed(clauses[ck], fills, reg)
            empty = self.p._tspec(rec).get("empty")
            if fmt.get("empty") and (empty is True or (isinstance(empty, dict) and matches(empty, self.p.values(rec)))):
                clause += " " + match(fmt["empty"][0], reg)
            k, lead = self._pick(self.wording("followup", "followup")["reformat"], rid, epoch, "phrase")
            ex = {"messages": self._second_turn(ex1, f"{match(lead, reg)} {clause}", out2), "meta": ex1["meta"]}
            return self._finish(ex, [rec], f"{rid}~followup-reformat", {
                "kind": "followup", "followup": "reformat", "phrase": k, "position": ex1["meta"]["layout"]["position"],
                "system": "none", "language": "cs", "turns": 2,
                "answers": [{"record_id": rid, "rendering": r1}, {"record_id": rid, "rendering": r2, "clause": ck}]}, epoch)
        return None


def count_keys(meta: dict) -> list[str]:
    """Manifest counters of an example's structure (export counts["structure"])."""
    s = meta.get("structure") or {"kind": "single", "position": (meta.get("layout") or {}).get("position"),
                                  "system": "none", "language": "cs"}
    keys = [f"kind:{s['kind']}" + (f":{s['followup']}" if s.get("followup") else ""),
            f"position:{s.get('position')}", f"system:{s.get('system')}", f"language:{s.get('language')}"]
    if s["kind"] == "combined":
        keys.append("pair:" + "+".join(sorted(p["task_id"] for p in s["parts"])))
    return keys


def structure_problems(cat=None, presenter: Presenter | None = None) -> list[str]:
    """Consistency of structure.yaml, english.yaml and the English pools with the presentation spec."""
    p = presenter or Presenter(cat)
    cat = p.cat
    spec, en, pools = _yaml(STRUCTURE_FILE), _yaml(ENGLISH_FILE), load_english_pools()
    errs = []
    for comp, rel in (spec.get("heldout_related") or {}).items():
        for t in [comp, *rel]:
            try:
                cat.task(t)
            except KeyError:
                errs.append(f"structure.yaml heldout_related: {t} not in the catalogue")
    for tid, es in (en.get("tasks") or {}).items():
        ts = p.spec.tasks.get(tid)
        if ts is None:
            errs.append(f"english.yaml {tid}: not presented")
            continue
        if ts["input"] != TEXT_ONLY and es.get("inputs") not in ENGLISH_INPUTS:
            errs.append(f"english.yaml {tid}: only single-text inputs, or inputs with an English form (ENGLISH_INPUTS)")
        for f in ts["input"]:
            if f["kind"] not in en["labels"]:
                errs.append(f"english.yaml {tid}: no English labels for input kind {f['kind']}")
        ttype = cat.task(tid)["canonical_target"]["type"]
        for r in es["renderings"]:
            if f"{ttype}.{r}" not in en["renderings"]:
                errs.append(f"english.yaml {tid}: no English clauses for {ttype}.{r}")
        cs = {(st["param"], json.dumps(st.get("when"), sort_keys=True)) for st in ts.get("stated") or []}
        ens = {(st["param"], json.dumps(st.get("when"), sort_keys=True)) for st in es.get("stated") or []}
        if cs != ens:
            errs.append(f"english.yaml {tid}: stated clauses differ from tasks.yaml ({sorted(cs ^ ens)})")
        if tid not in pools or not [c for c in pools[tid]["cores"] if not c.get("heldout")]:
            errs.append(f"english.yaml {tid}: no English cores in pools_en")
    return errs
