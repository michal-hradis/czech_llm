"""Render the task catalogue (tasks/) as Markdown: docs/task_catalogue.md (generated, do not edit)."""

from __future__ import annotations

import json
from collections import Counter

from .catalogue import PREFIXES, REPO_ROOT, Catalogue, summary

DOC_PATH = REPO_ROOT / "docs" / "task_catalogue.md"
PRIORITY = {1: "P1", 2: "P2", 3: "P3"}
FAMILY_ORDER = ["morphology", "correction", "extraction", "retrieval", "semantics", "discourse",
                "rewriting", "summarization", "classification", "translation", "generation",
                "composite"]


def _cell(s) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def _inline(v) -> str:
    if isinstance(v, (list, tuple)):
        return ", ".join(_inline(x) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_inline(x)}" for k, x in v.items())
    return str(v)


def _block(text: str, lang: str = "text") -> list[str]:
    fence = "```"
    while fence in text:
        fence += "`"
    return [f"{fence}{lang}", text, fence]


def _example_input(inp) -> str:
    if isinstance(inp, str):
        return inp
    if isinstance(inp, dict) and set(inp) == {"text"}:
        return inp["text"]
    return json.dumps(inp, ensure_ascii=False, indent=1)


def _task(t: dict, cat: Catalogue) -> list[str]:
    out = [f"### `{t['id']}` – {t['name']}", "", t["purpose"].strip(), ""]
    bm = t.get("benchmark") or {}
    bm_s = ("yes (" + ", ".join(bm.get("slices", [])) + ")") if bm.get("initial") else "no"
    ct = t["canonical_target"]
    reps = t["representations"]
    other = [r for r in reps["supported"] if r != reps["default"]]
    rows = [
        ("Priority / feasibility", f"{PRIORITY[t['priority']]} / {t['feasibility']}"),
        ("Inputs", "; ".join(f"`{i['name']}`: {i.get('description', '')}" for i in t["inputs"])),
        ("Canonical target", f"`{ct['type']}`" + (f" – {ct['notes'].strip()}" if ct.get("notes") else "")),
        ("Representations", f"**{reps['default']}** (default)" + (", " + ", ".join(other) if other else "")),
        ("Generation", f"**{t['generation']['method']}** – {t['generation']['description'].strip()}"),
        *[(f"Route `{name}`", f"**{r['method']}** – {r['description'].strip()}")
          for name, r in (t["generation"].get("routes") or {}).items()],
        ("Evaluation", ", ".join(t["validation"]["evaluation"]["approach"])
         + (f" – {t['validation']['evaluation']['notes']}" if t["validation"]["evaluation"].get("notes") else "")),
        ("Benchmark candidate", bm_s + (f" – {bm['notes']}" if bm.get("notes") else "")),
    ]
    if t.get("composes"):
        rows.insert(1, ("Composes", ", ".join(f"`{c}`" for c in t["composes"])))
    src = t.get("sources") or {}
    src_bits = []
    if src.get("resources"):
        src_bits.append("resources: " + ", ".join(f"`{r}`" for r in src["resources"]))
    if src.get("select"):
        src_bits.append("select: " + _inline(src["select"]))
    if src.get("unit"):
        src_bits.append(f"unit: {src['unit']}")
    if src.get("length_words"):
        src_bits.append("length: {}–{} words".format(*src["length_words"]))
    rows.insert(2, ("Sources", "; ".join(src_bits) + (f". {src['notes'].strip()}" if src.get("notes") else "")))
    out += ["| | |", "|---|---|"] + [f"| {k} | {_cell(v)} |" for k, v in rows] + [""]

    if t.get("parameters"):
        out.append("**Parameters:** " + "; ".join(
            f"`{p['name']}` ({_inline(p.get('values', ''))})"
            + (f" – {p['description']}" if p.get("description") else "") for p in t["parameters"]))
        out.append("")
    val = t["validation"]
    out.append("**Validation:** target – " + "; ".join(map(str, val.get("target", []))) +
               ". Format – " + "; ".join(map(str, val.get("format", []))) +
               ". Metric – " + "; ".join(map(str, val.get("metric", []))) + ".")
    out.append("")
    ec = t["edge_cases"]
    out.append(f"**Empty / no-change cases:** {ec['description'].strip()}"
               + (f" (share {ec['share']})" if ec.get("share") is not None else ""))
    out.append("")
    out.append("**Instruction seeds:**")
    out.append("")
    for i in t["instructions"]:
        tag = f" *({i.get('style')}{', held out' if i.get('heldout') else ''})*"
        out.append(f"- „{i['text']}“{tag}")
    out.append("")
    for n, ex in enumerate(t["examples"], 1):
        out.append(f"**Example {n}** (representation `{ex['representation']}`"
                   + (f"; {_inline(ex['parameters'])}" if ex.get("parameters") else "") + "):")
        out.append("")
        out += _block(_example_input(ex["input"]))
        out.append("")
        if ex.get("provenance"):
            out += [f"Source: {ex['provenance']}", ""]
        out.append("Output:")
        out.append("")
        out += _block(str(ex["output"]))
        out.append("")
    out.append(f"**Limitations:** {t['limitations'].strip()}")
    if t.get("related"):
        out.append("")
        out.append("Related: " + ", ".join(f"`{r}`" for r in t["related"]))
    out.append("")
    return out


def render(cat: Catalogue) -> str:
    s = summary(cat)
    fams = [f for f in FAMILY_ORDER if f in cat.families] + \
           [f for f in cat.families if f not in FAMILY_ORDER]
    out = ["# Task catalogue", "",
           "<!-- Generated by `uv run czech-tasks docs` from tasks/*.yaml. Do not edit by hand. -->", "",
           "Design, conventions and how to extend the catalogue: [tasks.md](tasks.md).", "",
           f"**{s['n_tasks']} tasks** in {len(fams)} families. "
           f"Benchmark candidates: **{s['benchmark_initial']} tasks**.", "",
           "| family | tasks | P1 | in benchmark |", "|---|---|---|---|"]
    for f in fams:
        ts = cat.families[f]["tasks"]
        out.append(f"| [{f}](#{f}) | {len(ts)} | {sum(t['priority'] == 1 for t in ts)} | "
                   f"{sum(bool(t['benchmark'].get('initial')) for t in ts)} |")
    out += ["", "Generation method: " + ", ".join(f"{k} {v}" for k, v in sorted(s["by_method"].items())) + ".",
            "Evaluation approach: " + ", ".join(f"{k} {v}" for k, v in sorted(s["by_evaluation"].items())) + ".",
            "Canonical target types: " + ", ".join(f"`{k}` {v}" for k, v in sorted(s["by_target_type"].items())) + ".",
            ""]

    out += ["## Benchmark candidates (#4)", "",
            "Candidates for a representative teacher-selection benchmark; #4 selects among them by "
            "importance, data availability and cost.", "",
            "| task | slices | target | default representation |", "|---|---|---|---|"]
    for f in fams:
        for t in cat.families[f]["tasks"]:
            bm = t["benchmark"]
            if bm.get("initial"):
                out.append(f"| `{t['id']}` | {', '.join(bm['slices'])} | `{t['canonical_target']['type']}` | "
                           f"{t['representations']['default']} |")
    sl = Counter(s["benchmark_slices"])
    out += ["", "Tasks per slice: " + ", ".join(f"{k} {v}" for k, v in sorted(sl.items())) + ".", ""]

    for f in fams:
        fam = cat.families[f]
        out += [f"## {f}", "", f"**{fam['title']}.**", ""] + _description(fam.get("description", "")) + ["",
                "| id | name | P | target | method | benchmark |", "|---|---|---|---|---|---|"]
        for t in fam["tasks"]:
            out.append(f"| [`{t['id']}`](#{t['id'].replace('.', '')}--{_anchor(t['name'])}) | {_cell(t['name'])} | "
                       f"{t['priority']} | `{t['canonical_target']['type']}` | {t['generation']['method']} | "
                       f"{'✓' if t['benchmark'].get('initial') else ''} |")
        out.append("")
        for t in fam["tasks"]:
            out += _task(t, cat)
    assert all(PREFIXES.get(t["id"].split(".")[0]) for t in cat.tasks)
    return "\n".join(out).rstrip() + "\n"


def _description(text: str) -> list[str]:
    """Family descriptions: Markdown as is; plain text with aligned (indented) lists fenced."""
    text = text.strip()
    lines = text.split("\n")
    markdown = any(l.lstrip().startswith(("* ", "- ")) for l in lines)
    if markdown or not any(l.startswith(" ") for l in lines):
        return [text]
    return _block(text)


def _anchor(name: str) -> str:
    import re
    s = name.lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")
