"""Instruction core pools (#24): offline generation, cheap checks, deduplication, batched judging,
assembly and report. docs/instructions.md

A core is the task part of an instruction, without the record's stated parameters, the output
format or the input (they are composed per example, czech_gen/present/compose.py). Pools are
per task, with cells: one per combination of the task's `partition` values
(tasks/presentation/tasks.yaml), because e.g. "split into sentences" and "split into paragraphs"
need different cores. A pool holds the catalogue seeds (tasks/presentation/seeds.yaml) and the
generated cores that passed

  * cheap checks: placeholders, length, no output-format or answer wording, no digits, Czech,
    no near-duplicate of an earlier core, no paraphrase of a held-out catalogue instruction;
  * a batched judge (a filter only: its verdicts decide, none of its text enters a pool):
    meaning matches the task and cell, natural Czech, no answer hint, no format, no stated
    parameter, generic for every input of the task.

Stages, each resumable (the #5 runner's output directories under --out):

    generate   requests per (task, cell, style) to the generator           -> DIR/generate/
    judge      batches of checked candidates to the judge                  -> DIR/judge/
    build      pools tasks/presentation/pools/<task>.yaml + report.md/.json
"""

from __future__ import annotations

import itertools
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from czech_corpus.utils import REPO_ROOT, stable_hash, stable_unit
from czech_tasks import catalogue as catmod

from ..answers import Reject, parse_json
from .compose import PRESENTATION_DIR, load_spec, matches, seed_cores
from .register import register

PLACEHOLDER = re.compile(r"\{(\w+)\}")
COMMAND_FRAME = re.compile(r"^(?:|.*[.:!?]\s)\{command\}(?:|\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ].*)$")
ENGLISH = re.compile(r"\b(the|and|please|of|with|which|translate|sentence|missing|instruction|output)\b", re.I)
CZECH_LETTERS = set("áčďéěíňóřšťúůýž")
FORMS = [                      # grammatical variety asked for, one per request (rotated)
    "Mix imperative forms (ty-form such as 'Oprav', and occasionally vy-form such as 'Opravte').",
    "Include some instructions that start with a short description of the input before the request.",
    "Include some instructions phrased as questions or as wishes ('Potřeboval bych...', 'Mohl bys...').",
    "Include some instructions in the infinitive or nominal style ('Úkol: ...', 'Doplnit ...').",
    "Vary the verbs and the order of the sentence parts; avoid starting several instructions with the same word.",
]
FORMS_EN = [                   # the same for English pools (#138)
    "Mix plain imperatives ('Correct ...') with polite requests ('Please ...', 'Could you ...').",
    "Include some instructions that start with a short description of the input before the request.",
    "Include some instructions phrased as questions or as wishes ('I need ...', 'Can you ...').",
    "Include some instructions in a nominal or heading style ('Task: ...').",
    "Vary the verbs and the order of the sentence parts; avoid starting several instructions with the same word.",
]
CZECH_WORD = re.compile(r"\b(textu|prosím|oprav|napiš|vypiš|shrň|který|která|jsou|nebo|také)\b", re.I)


def language(cfg: dict) -> str:
    """The language of a pool configuration's cores: cs (default) or en (#138: English
    instructions over Czech input, tasks/presentation/pools_en/)."""
    return cfg.get("language", "cs")


def pool_seeds(cfg: dict, cat, spec, task_id: str) -> list[dict]:
    """The catalogue seeds a pool starts from: the Czech seeds for a Czech pool, none for an
    English one (the catalogue's seeds are Czech)."""
    return seed_cores(cat, spec, task_id) if language(cfg) == "cs" else []


# ----------------------------------------------------------------------------- configuration

def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cells(spec_task: dict) -> list[dict]:
    """The cells of a task: every combination of its partition values ({} for no partition), then
    its `extra_cells` (#136: cells of a core_defaults parameter's other values, e.g. ret.rerank
    listwise with a cutoff; the partition cells keep their keys, so their stored answers stay valid)."""
    part = spec_task.get("partition") or {}
    keys = list(part)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(part[k] for k in keys))] + \
        [dict(c) for c in spec_task.get("extra_cells") or []]


def cell_key(cell: dict) -> str:
    return ",".join(f"{k}={str(v).lower()}" for k, v in cell.items()) or "-"


def cell_when(cell: dict) -> dict:
    return {k: [v] for k, v in cell.items()}


def target_of(cfg: dict, cat, task_id: str) -> int:
    """Training cores wanted for a task: its own `target`, else the target of its priority."""
    return cfg["tasks"][task_id].get("target") or cfg["targets"][cat.task(task_id)["priority"]]


def n_base_cells(spec_task: dict) -> int:
    """The partition cells a task's target is divided among; an extra cell gets the quota of a
    partition cell (so adding one leaves the quotas of the others, and their requests, as they are)."""
    return max(1, len(cells(spec_task)) - len(spec_task.get("extra_cells") or []))


def quota(cfg: dict, cat, task_id: str, n_cells: int, style: str) -> int:
    """Training cores wanted for one (cell, style)."""
    return max(2, math.ceil(target_of(cfg, cat, task_id) / n_cells * cfg["styles"][style]["share"]))


def judge_of(cfg: dict, task_id: str, cell: str | None = None) -> str:
    """The judge config of a task's cell: `judge_cells` of the task (cells added later, e.g. judged
    by a cheaper model), else the task's own `judge`, else the pool's."""
    t = cfg["tasks"][task_id]
    return (t.get("judge_cells") or {}).get(cell) or t.get("judge") or cfg["judge"]


# ----------------------------------------------------------------------------- generation

def _describe_cell(tcfg: dict, cell: dict) -> str:
    """The cell's meaning for the generator and judge: a whole-cell description
    (`cell_descriptions` by cell key, e.g. for an extra cell), else one per partition value."""
    if cell_key(cell) in (tcfg.get("cell_descriptions") or {}):
        return tcfg["cell_descriptions"][cell_key(cell)]
    out = []
    for k, v in cell.items():
        d = ((tcfg.get("cells") or {}).get(k) or {})
        desc = d.get(v, d.get(str(v)))
        out.append(desc or f"{k} = {v}")
    return "; ".join(out)


def _input_desc(spec_task: dict) -> str:
    kinds = {"text": "a text", "items": "a list of parts, each with an identifier",
             "candidates": "a list of passages, each with an identifier", "query": "a search query",
             "sentence": "the removed unit", "passages": "retrieved passages, each with an identifier",
             "history": "an earlier user message", "schema": "the description of a search interface",
             "summary": "a summary of the text", "text_a": "a first sentence or passage",
             "text_b": "a second sentence or passage", "translation_source": "the original (source) text",
             "translation": "its translation into Czech", "request": "a task request given to an assistant",
             "response": "the assistant's response to it",
             "claim": "a claim to verify", "premise": "a text", "hypothesis": "a statement about it",
             "statements": "statements taken from the text, each with an identifier",
             "sentences": "the numbered sentences of an assistant's answer, each citing a source",
             "text_va": "version A of a text", "text_vb": "version B of the same text",
             "version_a": "a first version of a text divided into numbered segments",
             "version_b": "a second version of the same text, divided differently",
             "source_sentences": "the numbered sentences of an original text",
             "translated_sentences": "the sentences of its translation, each with an identifier",
             "search_history": "the searches made so far and what they found",
             "feedback": "comments on the response", "requirements": "a list of requirements quoted from the request",
             "claims": "a list of claims, each with an identifier", "options": "candidate texts, each with a label",
             "notes": "terse notes", "classes": "the allowed categories with their definitions",
             "context": "the text before the passage", "senses": "numbered senses of the word",
             "entity_records": "candidate records, each with an identifier and a short description",
             "sources": "several sources, each with an identifier"}
    return ", ".join(kinds[f["kind"]] for f in spec_task["input"]) or "none (the data are stated after the instruction)"


def generation_prompt(cfg: dict, task_id: str, cell: dict, style: str, n: int, examples: list[str], form: str,
                      spec=None) -> str:
    spec = spec or load_spec(with_pools=False)
    tcfg = cfg["tasks"][task_id]
    st = spec.tasks[task_id]
    fixed = list(tcfg.get("fixed") or [])
    ph = tcfg.get("placeholders") or []
    en = language(cfg) == "en"
    lines = [
        "You write Czech instructions for training a Czech language model. Each instruction asks the model to do "
        "one task with an input that is shown separately (before or after the instruction).",
        "",
        f"Task: {tcfg['brief']}",
    ] if not en else [
        "You write English instructions for training a language model that works with Czech texts. Each "
        "instruction asks the model to do one task with a Czech input that is shown separately (before or after "
        "the instruction); the model's answer is Czech text.",
        "",
        f"Task: {tcfg['brief']}",
    ]
    if cell:
        lines.append(f"This variant: {_describe_cell(tcfg, cell)}. Every instruction must fit this variant.")
    lines += [
        f"The input: {_input_desc(st)}.",
        "",
        "Other sentences are appended to each instruction automatically: one that specifies the exact output "
        "format (and what to answer when there is nothing to find)"
        + (", one that states the language of the answer" if en else "")
        + (f", and sentences that state {', '.join(fixed)}" if fixed else "") + ". So the instructions must NOT:",
        "- say anything about the output format, layout, markup or what to answer when nothing is found;",
    ]
    if fixed:
        lines.append(f"- state or presuppose any particular choice of: {', '.join(fixed)};")
    lines += [
        "- contain digits, examples of input or answers, concrete words, names or any hint about the answer;",
        "- assume anything about the particular input beyond what the task and variant say.",
    ]
    if ph:
        lines.append(f"Placeholders: every instruction must contain {', '.join('{' + p + '}' for p in ph)} "
                     "exactly once; no other braces.")
    else:
        lines.append("No placeholders or braces.")
    lines += [
        "",
        f"Write {n} different instructions in natural, correct, contemporary {'English' if en else 'Czech'}. "
        f"Style: {cfg['styles'][style]['brief']}.",
        f"{form} Make them differ in wording and sentence structure, not just in synonyms; each must be "
        "a complete, self-contained instruction.",
    ]
    if examples:
        lines += ["", "Existing instructions for this task (for orientation; do not copy or closely paraphrase them):"]
        lines += [f"- {e}" for e in examples]
    lines += ["", 'Answer with a JSON object {"instructions": ["...", ...]} and nothing else.']
    return "\n".join(lines)


def _rev(cfg: dict, task_id: str) -> str:
    """Request-id prefix of a task's revision: raising `revision` of a task (after changing its
    brief) regenerates that task only; the other tasks' stored answers stay valid."""
    r = cfg["tasks"][task_id].get("revision")
    return f"r{r}." if r else ""


def _seed_examples(cfg: dict, task_id: str, seeds: list[dict], cell: dict, defaults: dict | None = None) -> list[str]:
    """Seeds shown to the generator: those that state nothing and fit the cell (a seed without a
    condition on a core_defaults parameter fits only its default values)."""
    ph = set(cfg["tasks"][task_id].get("placeholders") or [])
    return [s["text"] for s in seeds if not s.get("states") and not s.get("format")
            and not set(PLACEHOLDER.findall(s["text"])) - ph
            and (not s.get("when") or matches({k: v for k, v in s["when"].items() if k in cell}, cell))
            and all(k in (s.get("when") or {}) or matches({k: d}, cell) for k, d in (defaults or {}).items() if k in cell)]


def generation_requests(cfg: dict, cat=None, tasks: list[str] | None = None) -> list[dict]:
    cat = cat or catmod.load()
    spec = load_spec(with_pools=False)
    reqs = []
    for task_id in sorted(cfg["tasks"]):
        if tasks and task_id not in tasks:
            continue
        st = spec.tasks[task_id]
        cs = cells(st)
        seeds = [c for c in pool_seeds(cfg, cat, spec, task_id) if not c.get("heldout")]
        forms = FORMS_EN if language(cfg) == "en" else FORMS
        for cell in cs:
            ex = _seed_examples(cfg, task_id, seeds, cell, st.get("core_defaults"))
            for style in cfg["styles"]:
                need = math.ceil(quota(cfg, cat, task_id, n_base_cells(st), style) * cfg["oversample"])
                k = 0
                while need > 0:
                    n = min(cfg["per_request"], need)
                    form = forms[(stable_hash(task_id, cell_key(cell), style) + k) % len(forms)]
                    rid = f"gen|{task_id}|{cell_key(cell)}|{style}|{_rev(cfg, task_id)}{k}"
                    reqs.append({"id": rid, "messages": [{"role": "user", "content": generation_prompt(
                                     cfg, task_id, cell, style, n, ex, form, spec)}],
                                 "max_output_tokens": 3000, "temperature": 1.0, "seed": stable_hash(cfg["seed"], rid) % 2**31,
                                 "task_id": task_id, "cell": cell_key(cell), "style": style})
                    need -= n
                    k += 1
        extra = (cfg.get("extra_requests") or {}).get(task_id, 0)
        slots = [(cell, style) for cell in cs for style in cfg["styles"]]
        for j in range(extra):
            cell, style = slots[stable_hash(cfg["seed"], task_id, "extra", j) % len(slots)]
            ex = _seed_examples(cfg, task_id, seeds, cell, st.get("core_defaults"))
            form = forms[(stable_hash(task_id, "extra", j)) % len(forms)]
            rid = f"gen|{task_id}|{cell_key(cell)}|{style}|{_rev(cfg, task_id)}x{j}"
            reqs.append({"id": rid, "messages": [{"role": "user", "content": generation_prompt(
                             cfg, task_id, cell, style, cfg["per_request"], ex, form, spec)}],
                         "max_output_tokens": 3000, "temperature": 1.0, "seed": stable_hash(cfg["seed"], rid) % 2**31,
                         "task_id": task_id, "cell": cell_key(cell), "style": style})
    return reqs


# ----------------------------------------------------------------------------- cheap checks

def normalize(text: str) -> str:
    t = unicodedata.normalize("NFC", text).strip()
    t = re.sub(r"\s+", " ", t)
    return t


def trigrams(text: str) -> set[str]:
    t = re.sub(r"[^\w ]", "", normalize(text).lower())
    return {t[i:i + 3] for i in range(max(1, len(t) - 2))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


WORD = re.compile(r"[^\W\d_]+")


def lexicon_check(cfg: dict):
    """The build-stage word check (#136): a function returning the words of a core that MorfFlex
    does not know (misspelt or invented forms such as "Urč", "vyjmij", "Doplněte" that the judge
    lets through), or None when `checks.lexicon` is not configured. Needs the morph extra and the
    morfflex resource (`uv run --extra morph`, `czech-gen resources fetch morfflex`)."""
    lx = (cfg.get("checks") or {}).get("lexicon")
    if not lx:
        return None
    from ..lexres import morfflex
    m = morfflex()
    allow = {w.casefold() for w in lx.get("allow") or []}
    prefixes = tuple(w.casefold() for w in lx.get("allow_prefixes") or [])

    def unknown(text: str) -> list[str]:
        return [w for w in WORD.findall(PLACEHOLDER.sub(" ", text))
                if w.casefold() not in allow and not w.casefold().startswith(prefixes)
                and not m.analyze(w) and not m.analyze(w.lower())]
    return unknown


def cheap_problems(cfg: dict, task_id: str, text: str) -> list[str]:
    """Problems of one candidate core found without a model."""
    c = cfg["checks"]
    ph = set((cfg["tasks"][task_id].get("placeholders") or []))
    out = []
    found = PLACEHOLDER.findall(text)
    if sorted(found) != sorted(ph) or text.count("{") != len(ph) or text.count("}") != len(ph):
        out.append("placeholders")
    if register(text) == "mixed":
        out.append("mixed_address")
    words = len(text.split())
    if words < c["min_words"] or words > c["max_words"]:
        out.append("length")
    low = text.lower()
    if any((f in text) if f[:1].isupper() or f[:1] in "„\"<[" else (f in low) for f in c["forbidden"]):
        out.append("format_wording")
    if re.search(r"\d", PLACEHOLDER.sub("", text)):
        out.append("digits")
    bare = PLACEHOLDER.sub("", text)
    if language(cfg) == "en":
        if set(low) & CZECH_LETTERS or CZECH_WORD.search(bare) or (words >= 4 and not ENGLISH.search(bare)
                                                                   and not re.search(r"\b(a|an|all|any|it|to|this|in|is|here|for|me|my)\b", low)):
            out.append("not_english")
    elif ENGLISH.search(bare) or (words >= 6 and not (set(low) & CZECH_LETTERS)):
        out.append("not_czech")
    # {command} is a whole sentence (#136): it stands alone, after a finished sentence or a colon,
    # and is followed only by the end or by another sentence; a core ending with it is terminated
    if "command" in ph and not COMMAND_FRAME.match(text.strip()):
        out.append("command_frame")
    # ... and is written in the informal form of address: a formal frame would mix the two
    if "command" in ph and register(PLACEHOLDER.sub("", text)) in ("formal", "mixed"):
        out.append("command_register")
    # a core ending with {command} is terminated by the command
    if not re.search(r"[.?!]$", text.strip()) and not text.strip().endswith("{command}"):
        out.append("unterminated")
    return out


def parse_candidates(output: str | None) -> list[str]:
    try:
        value, _ = parse_json(output, dict)
    except Reject:
        return []
    items = value.get("instructions")
    return [normalize(x) for x in items if isinstance(x, str) and x.strip()] if isinstance(items, list) else []


def candidates(cfg: dict, generated: dict[str, dict], cat=None) -> tuple[list[dict], Counter]:
    """Checked, deduplicated candidates (in request order) and the counts of every rejection.
    A candidate is compared with the task's seeds and the candidates kept before it."""
    cat = cat or catmod.load()
    spec = load_spec(with_pools=False)
    th = cfg["checks"]
    out, stats = [], Counter()
    by_task: dict[str, list[tuple[str, set]]] = defaultdict(list)
    heldout: dict[str, list[set]] = defaultdict(list)
    for task_id in cfg["tasks"]:
        for s in pool_seeds(cfg, cat, spec, task_id):
            (heldout[task_id] if s.get("heldout") else by_task[task_id]).append(trigrams(s["text"]))
        for i, s in enumerate(cat.task(task_id)["instructions"]):
            if s.get("heldout"):
                heldout[task_id].append(trigrams(s["text"]))
    for rid in sorted(generated, key=_request_order):
        ans = generated[rid]
        _, task_id, cell, style, _k = rid.split("|")
        texts = parse_candidates(ans.get("output")) if ans.get("status") == "ok" else []
        if not texts:
            stats[(task_id, "request_failed")] += 1
        for t in texts:
            stats[(task_id, "candidates")] += 1
            probs = cheap_problems(cfg, task_id, t)
            tg = trigrams(t)
            if not probs and any(jaccard(tg, h) >= th["heldout_similarity"] for h in heldout[task_id]):
                probs.append("heldout_paraphrase")
            if not probs and any(jaccard(tg, x) >= th["near_duplicate"] for x in by_task[task_id]):
                probs.append("near_duplicate")
            for p in probs[:1]:
                stats[(task_id, p)] += 1
            if probs:
                continue
            by_task[task_id].append(tg)
            out.append({"id": f"g{stable_hash(task_id, t) % 16**8:08x}", "task_id": task_id, "cell": cell,
                        "style": style, "text": t, "request": rid})
    return out, stats


def _request_order(rid: str):
    p = rid.split("|")
    k = p[4].rsplit(".", 1)[-1]
    return (p[1], k.startswith("x"), p[2], p[3], int(k.lstrip("x")))


# ----------------------------------------------------------------------------- judging

JUDGE_CODES = {
    "meaning": "does not ask for exactly this task and variant (asks for something else, more, or less)",
    "unnatural": "not natural, grammatical contemporary {language} (or a calque, odd register, typo)",
    "hint": "contains an example, a concrete word or name, or a hint about the answer",
    "format": "specifies the output format, markup, layout or what to answer when nothing is found",
    "fixed": "states or presupposes a choice that a separate sentence states per input (listed below)",
    "specific": "assumes something about the input that does not hold for every input of the task",
}


def judge_prompt(cfg: dict, task_id: str, cell_desc: str, batch: list[dict]) -> str:
    tcfg = cfg["tasks"][task_id]
    fixed = ", ".join(tcfg.get("fixed") or []) or "nothing"
    lang = "English" if language(cfg) == "en" else "Czech"
    lines = [
        f"You check {lang} task instructions written for training a language model. Each instruction is the task "
        "part only: after it, separate sentences state the output format and per-input choices"
        + (" and the language of the answer" if lang == "English" else "") + ", and the input is "
        "shown separately" + (" (a Czech text)" if lang == "English" else "") + ".",
        "",
        f"Task: {tcfg['brief']}",
    ]
    if cell_desc:
        lines.append(f"Variant: {cell_desc}.")
    lines += [
        f"Choices stated separately (an instruction must not state them): {fixed}.",
        "",
        "Reject an instruction if any of these problems applies (use the codes):",
    ]
    lines += [f"- {k}: {v.format(language=lang)}" for k, v in JUDGE_CODES.items()]
    if tcfg.get("placeholders"):
        lines.append(f"Placeholders {', '.join('{' + p + '}' for p in tcfg['placeholders'])} are filled in later "
                     "(e.g. {to_lang} = 'do angličtiny'); judge the sentence with a typical value.")
    lines += ["", "Instructions:"]
    lines += [f"{c['id']}: {c['text']}" for c in batch]
    lines += ["", 'Answer with a JSON object {"verdicts": [{"id": "...", "ok": true|false, "problems": ["code", ...]}]} '
              "with one verdict per instruction, in the same order, and nothing else. Be strict: accept only "
              f"instructions a careful {lang} editor would accept for exactly this task."]
    return "\n".join(lines)


JUDGE_ROUNDS = (("judge", None), ("judge2", 8))     # a second round in small batches for the candidates
                                                    # of truncated or unparsable first-round answers


def judge_requests(cfg: dict, cands: list[dict], batch_size: int | None = None, prefix: str = "judge") -> list[dict]:
    spec = load_spec(with_pools=False)
    size = batch_size or cfg["judge_batch"]
    groups = defaultdict(list)
    for c in cands:
        groups[(c["task_id"], c["cell"])].append(c)
    reqs = []
    for (task_id, ck), cs in sorted(groups.items()):
        cell = next((x for x in cells(spec.tasks[task_id]) if cell_key(x) == ck), {})
        desc = _describe_cell(cfg["tasks"][task_id], cell) if cell else ""
        for i in range(0, len(cs), size):
            batch = cs[i:i + size]
            ids = ",".join(c["id"] for c in batch)
            reqs.append({"id": f"{prefix}|{task_id}|{ck}|{stable_hash(ids) % 16**8:08x}",
                         "messages": [{"role": "user", "content": judge_prompt(cfg, task_id, desc, batch)}],
                         "max_output_tokens": 4000, "temperature": 0.0, "ids": [c["id"] for c in batch]})
    return reqs


def verdicts(results: dict[str, dict], reqs: list[dict]) -> dict[str, dict]:
    """{core id: {ok, problems}} of every judged candidate (missing: not judged)."""
    out = {}
    for r in reqs:
        ans = results.get(r["id"]) or {}
        try:
            value, _ = parse_json(ans.get("output"), dict) if ans.get("status") == "ok" else (None, [])
        except Reject:
            value = None
        for v in (value or {}).get("verdicts") or []:
            if isinstance(v, dict) and v.get("id") in r["ids"]:
                probs = [p for p in v.get("problems") or [] if p in JUDGE_CODES]
                out[v["id"]] = {"ok": v.get("ok") is True and not probs, "problems": probs or
                                ([] if v.get("ok") is True else ["unspecified"])}
    return out


# ----------------------------------------------------------------------------- assembly

def build(cfg: dict, cands: list[dict], judged: dict[str, dict], stats: Counter, identity: dict,
          out_dir: Path = PRESENTATION_DIR / "pools", cat=None) -> dict:
    """Write the pools and the report; returns the report."""
    cat = cat or catmod.load()
    spec = load_spec(with_pools=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"version": cfg["version"], "generator": identity.get("generator"), "judge": identity.get("judge"),
              "tasks": {}}
    judges = identity.get("judges") or {}
    unknown_words = lexicon_check(cfg)
    for task_id in sorted(cfg["tasks"]):
        st = spec.tasks[task_id]
        cs = cells(st)
        seeds = pool_seeds(cfg, cat, spec, task_id)
        mine = [c for c in cands if c["task_id"] == task_id]
        judge_rej = Counter()
        cores = []
        per_cell_style = Counter()
        for c in mine:
            v = judged.get(c["id"])
            if v is None:
                judge_rej["not_judged"] += 1
                continue
            if not v["ok"]:
                judge_rej[v["problems"][0]] += 1
                continue
            if unknown_words and unknown_words(c["text"]):
                judge_rej["lexicon"] += 1        # after the judge, so that the judge batches stay as they are
                continue
            cap = math.ceil(quota(cfg, cat, task_id, n_base_cells(st), c["style"]) * cfg.get("cap_factor", 1.5))
            if per_cell_style[(c["cell"], c["style"])] >= cap:
                judge_rej["over_quota"] += 1
                continue
            per_cell_style[(c["cell"], c["style"])] += 1
            cell = next(x for x in cs if cell_key(x) == c["cell"])
            core = {"id": c["id"], "text": c["text"], "style": c["style"], "origin": "generated"}
            if cell:
                core["when"] = cell_when(cell)
            core["heldout"] = stable_unit(cfg["seed"], c["id"], "heldout") < cfg["heldout_share"]
            cores.append(core)
        pool = {"task_id": task_id, "version": cfg["version"], **({"language": "en"} if language(cfg) == "en" else {}),
                "generator": identity.get("generator"), "judge": judges.get(judge_of(cfg, task_id), identity.get("judge")),
                "cells": [cell_key(x) for x in cs], "cores": seeds + cores}
        if cfg["tasks"][task_id].get("judge_cells"):
            pool["cell_judges"] = {k: judges.get(j, {}) for k, j in cfg["tasks"][task_id]["judge_cells"].items()}
        with open(out_dir / f"{task_id}.yaml", "w", encoding="utf-8") as f:
            f.write(f"# Instruction cores of {task_id} (#24), generated by `czech-gen pools build`; do not edit.\n")
            yaml.safe_dump(pool, f, allow_unicode=True, sort_keys=False, width=1000)
        train = [c for c in seeds + cores if not c.get("heldout")]
        by_cell = Counter()
        for c in train:
            if not c.get("when"):
                for x in cs:
                    by_cell[cell_key(x)] += 0
            for x in cs:
                if matches({k: v for k, v in (c.get("when") or {}).items() if k in x}, x) and \
                        all(k in (c.get("when") or {}) or matches({k: d}, x)
                            for k, d in (st.get("core_defaults") or {}).items() if k in x):
                    by_cell[cell_key(x)] += 1
        report["tasks"][task_id] = {
            "priority": cat.task(task_id)["priority"], "target": target_of(cfg, cat, task_id),
            "judge": judges.get(judge_of(cfg, task_id), identity.get("judge") or {}).get("model"),
            "training_cores": len(train), "generated": len([c for c in cores if not c["heldout"]]),
            "seeds": len([s for s in seeds if not s.get("heldout")]),
            "heldout": len([c for c in seeds + cores if c.get("heldout")]),
            "by_cell": dict(by_cell), "by_style": dict(Counter(c.get("style") for c in train)),
            "candidates": stats[(task_id, "candidates")],
            "checks_rejected": {k: v for (t, k), v in sorted(stats.items()) if t == task_id and k != "candidates"},
            "judge_rejected": dict(judge_rej),
        }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    (out_dir / "report.md").write_text(report_md(report), encoding="utf-8")
    return report


def report_md(rep: dict) -> str:
    L = [f"# Instruction core pools, version {rep['version']}", "",
         "Generated by `czech-gen pools build` (#24, docs/instructions.md). Training cores exclude held-out "
         "cores; a core without a cell condition counts in every cell.", "",
         f"Generator: `{(rep.get('generator') or {}).get('model')}`; judge (filter only): "
         f"`{(rep.get('judge') or {}).get('model')}`.", "",
         "| task | prio | target | training | seeds | generated | held out | candidates | check rejects | judge rejects | min/max per cell |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for t, r in rep["tasks"].items():
        cr = sum(r["checks_rejected"].values())
        jr = sum(v for k, v in r["judge_rejected"].items())
        cellv = list(r["by_cell"].values()) or [0]
        L.append(f"| {t} | {r['priority']} | {r['target']} | {r['training_cores']} | {r['seeds']} | {r['generated']} | "
                 f"{r['heldout']} | {r['candidates']} | {cr} | {jr} | {min(cellv)}/{max(cellv)} |")
        for k in ("training_cores", "seeds", "generated", "heldout", "candidates"):
            tot[k] += r[k]
        tot["check"] += cr
        tot["judge"] += jr
    L.append(f"| **total** | | | {tot['training_cores']} | {tot['seeds']} | {tot['generated']} | {tot['heldout']} | "
             f"{tot['candidates']} | {tot['check']} | {tot['judge']} | |")
    reasons_c, reasons_j = Counter(), Counter()
    for r in rep["tasks"].values():
        reasons_c.update(r["checks_rejected"])
        reasons_j.update(r["judge_rejected"])
    L += ["", "Check rejections (first problem of a candidate): " +
          ", ".join(f"{k} {v}" for k, v in reasons_c.most_common()),
          "", "Judge rejections (first problem): " + ", ".join(f"{k} {v}" for k, v in reasons_j.most_common()),
          "", "## Cells", ""]
    for t, r in rep["tasks"].items():
        if len(r["by_cell"]) > 1:
            L.append(f"* `{t}`: " + ", ".join(f"{k} {v}" for k, v in r["by_cell"].items()))
    L += ["", "## Styles", ""]
    for t, r in rep["tasks"].items():
        L.append(f"* `{t}`: " + ", ".join(f"{k} {v}" for k, v in sorted(r["by_style"].items())))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- stages

def _endpoint(path: str):
    from czech_infer.config import load_config as load_ep
    return load_ep(REPO_ROOT / path)


def stage_generate(cfg: dict, out: Path, tasks: list[str] | None = None) -> dict:
    from ..teacher import run_requests
    reqs = generation_requests(cfg, tasks=tasks)
    res = run_requests(_endpoint(cfg["generator"]), reqs, out / "generate", "pools-generate")
    return {"requests": len(reqs), "ok": sum(1 for r in res.values() if r.get("status") == "ok")}


def _generated(cfg: dict, out: Path) -> dict[str, dict]:
    """Answers to the current generation requests (answers to requests of an earlier
    configuration, e.g. of a changed partition, are ignored)."""
    from czech_infer.store import read_results
    ids = {r["id"] for r in generation_requests(cfg)}
    return {k: v for k, v in read_results(out / "generate" / "results.jsonl").items() if k in ids}


def _judge_dir(cfg: dict, judge: str, prefix: str) -> str:
    """The run directory of a judge round: the pool judge's `prefix`, another judge's
    `prefix-<config stem>` (separate runner outputs, one endpoint each)."""
    return prefix if judge == cfg["judge"] else f"{prefix}-{Path(judge).stem}"


def _judge_rounds(cfg: dict, out: Path, cands: list[dict], send: bool) -> tuple[dict, int]:
    """Verdicts of every round: each round judges the candidates the earlier ones left without a
    verdict. send=False only reads the stored answers. Tasks with their own judge are judged in
    separate runner directories."""
    from czech_infer.store import read_results
    from ..teacher import run_requests
    v, n = {}, 0
    by_judge: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        by_judge[judge_of(cfg, c["task_id"], c["cell"])].append(c)
    for judge, mine in sorted(by_judge.items()):
        for prefix, size in JUDGE_ROUNDS:
            todo = [c for c in mine if c["id"] not in v]
            if not todo:
                break
            reqs = judge_requests(cfg, todo, size, prefix)
            n += len(reqs)
            d = out / _judge_dir(cfg, judge, prefix)
            if send:
                res = run_requests(_endpoint(judge), reqs, d, f"pools-{_judge_dir(cfg, judge, prefix)}")
            else:
                res = read_results(d / "results.jsonl") if (d / "results.jsonl").exists() else {}
            v.update(verdicts(res, reqs))
    return v, n


def stage_judge(cfg: dict, out: Path, tasks: list[str] | None = None) -> dict:
    """Judge the candidates (of `tasks` only, if given; stored verdicts are never asked again)."""
    cands, stats = candidates(cfg, _generated(cfg, out))
    cands = [c for c in cands if not tasks or c["task_id"] in tasks]
    v, n = _judge_rounds(cfg, out, cands, send=True)
    return {"candidates": len(cands), "judge_requests": n, "judged": len(v),
            "accepted": sum(1 for x in v.values() if x["ok"])}


def stage_build(cfg: dict, out: Path, pools_dir: Path | None = None) -> dict:
    cands, stats = candidates(cfg, _generated(cfg, out))
    v, _ = _judge_rounds(cfg, out, cands, send=False)
    ident = {}
    for k in ("generator", "judge"):
        ep = _endpoint(cfg[k])
        ident[k] = {"model": ep.model, "config": cfg[k], "config_fingerprint": ep.fingerprint()}
    ident["judges"] = {}
    for j in sorted({judge_of(cfg, t, c) for t in cfg["tasks"]
                     for c in [None, *(cfg["tasks"][t].get("judge_cells") or {})]}):
        ep = _endpoint(j)
        ident["judges"][j] = {"model": ep.model, "config": j, "config_fingerprint": ep.fingerprint()}
    rep = build(cfg, cands, v, stats, ident, pools_dir or PRESENTATION_DIR / cfg.get("pools_dir", "pools"))
    return {t: r["training_cores"] for t, r in rep["tasks"].items()}
