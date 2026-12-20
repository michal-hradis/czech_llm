"""Reference renderers: canonical target -> output representation (tasks/representations.yaml).

A renderer is a pure function of the canonical target, the source (task input) and optional
rendering options. Targets use the catalogue shorthand (spans/edits given by text) or explicit
offsets; `normalize_target` anchors them first.

`render(target_type, rendering, target, source=None, **opts)` returns the output string, or raises
`NotDetermined` when the rendering depends on a task-specific template that was not supplied
(e.g. the line template of `records.lines`). `matches(...)` compares a produced output with an
expected one: JSON renderings are compared after parsing, all others exactly (modulo trailing
whitespace).
"""

from __future__ import annotations

import json
from typing import Any

from .catalogue import find_occurrence

EMPTY = "Žádné"
UNCHANGED = "BEZ ZMĚN"
NO_ANSWER = "V textu není uvedeno."
JSON_RENDERINGS = {
    ("text", "json_wrapper"), ("text_list", "json_array"), ("text_edit", "edit_json"),
    ("spans", "json_records"), ("spans", "json_offsets"), ("token_annotation", "json_tokens"),
    ("labels", "json"), ("ordering", "json_ids"), ("ranking", "json_ids"),
    ("segmentation", "json_segments"), ("item_selection", "json_ids"), ("records", "json"),
    ("records", "json_object"), ("grounded_answer", "json"), ("alignment", "json_pairs"),
}


class NotDetermined(Exception):
    """The rendering needs a task-specific template or field that is not available."""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------------------- anchoring

def anchor_spans(spans: list[dict], sources: dict[str, str] | str) -> list[dict]:
    """Add start/end to spans given by text (+occurrence, +source_id). Sorted, deduplicated."""
    if isinstance(sources, str):
        sources = {"text": sources}
    out, seen = [], set()
    for s in spans:
        s = dict(s)
        if "start" not in s:
            sid = s.get("source_id")
            src = _pick_source(sources, sid)
            start = find_occurrence(src, s["text"], s.get("occurrence", 0))
            if start < 0:
                raise ValueError(f"span {s['text']!r} not found")
            s["start"], s["end"] = start, start + len(s["text"])
        key = (s.get("source_id"), s["start"], s["end"], s.get("label"))
        if key not in seen:
            seen.add(key)
            out.append(s)
    out.sort(key=lambda s: (str(s.get("source_id") or ""), s["start"], -s["end"]))
    return out


def anchor_edits(edits: list[dict], source: str) -> list[dict]:
    out, cursor = [], 0
    for e in edits:
        e = dict(e)
        if "start" not in e:
            start = find_occurrence(source, e["original"], e.get("occurrence", 0))
            if start < 0 or start < cursor:
                raise ValueError(f"edit {e['original']!r} not found in order")
            e["start"], e["end"] = start, start + len(e["original"])
        cursor = e["end"]
        out.append(e)
    return out


def _pick_source(sources: dict[str, str], sid) -> str:
    if sid is None:
        if "text" in sources:
            return sources["text"]
        return "\n".join(sources.values())
    for k, v in sources.items():
        if k == str(sid) or k.endswith("." + str(sid)):
            return v
    raise ValueError(f"unknown source id {sid!r}")


def _wrap(source: str, spans: list[dict], open_, close) -> str:
    """Insert markers around non-overlapping (or properly nested) spans."""
    inserts: list[tuple[int, int, str]] = []   # (pos, order, text)
    for i, s in enumerate(spans):
        inserts.append((s["start"], 1, open_(s)))
        inserts.append((s["end"], 0, close(s)))
    inserts.sort(key=lambda x: (x[0], x[1]))
    out, cur = [], 0
    for pos, _, txt in inserts:
        out.append(source[cur:pos])
        out.append(txt)
        cur = pos
    out.append(source[cur:])
    return "".join(out)


# ---------------------------------------------------------------------------- renderers

def _text(rendering, t, source, opts):
    if rendering == "plain":
        return t["text"]
    if rendering == "json_wrapper":
        return _dumps({"text": t["text"]})


def _text_list(rendering, t, source, opts):
    items = t["items"]
    if rendering == "json_array":
        return _dumps(items)
    if not items:
        return EMPTY
    if rendering == "bullets":
        return "\n".join(f"- {x}" for x in items)
    if rendering == "numbered":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    if rendering == "comma_separated":
        return ", ".join(items)


def _text_edit(rendering, t, source, opts):
    edits = t.get("edits")
    if rendering == "corrected_text":
        return t["text"]
    if rendering == "unchanged_marker":
        return UNCHANGED if t["text"] == source else t["text"]
    if edits is None:
        raise NotDetermined("rendering needs aligned edits")
    edits = anchor_edits(edits, source)
    if rendering == "edit_list":
        return "\n".join(f"{e['original']} → {e['replacement']}" for e in edits) or EMPTY
    if rendering == "edit_json":
        return _dumps([{"puvodni": e["original"], "oprava": e["replacement"], "start": e["start"]} for e in edits])
    if rendering == "inline_corrections":
        out, cur = [], 0
        for e in edits:
            out.append(source[cur:e["start"]])
            out.append(f'<opr puv="{e["original"]}">{e["replacement"]}</opr>')
            cur = e["end"]
        out.append(source[cur:])
        return "".join(out)
    if rendering == "flagged_spans":
        return _wrap(source, [e for e in edits if e["end"] > e["start"]],
                     lambda e: "<chyba>", lambda e: "</chyba>")


def _spans(rendering, t, source, opts):
    spans = anchor_spans(t.get("spans", []), opts.get("sources") or source)
    label_set = t.get("label_set")
    labelled = bool(label_set) and len(label_set) > 1 and not opts.get("unlabelled")
    if rendering == "span_list":
        if not spans:
            return EMPTY
        lines, seen = [], set()
        for s in spans:
            line = f"{s['label']}: {s['text']}" if labelled else s["text"]
            if line not in seen:
                seen.add(line)
                lines.append(line)
        return "\n".join(lines)
    if rendering == "grouped":
        if not spans:
            return EMPTY
        order = label_set or sorted({s.get("label") for s in spans})
        lines = []
        for lab in order:
            vals = []
            for s in spans:
                if s.get("label") == lab and s["text"] not in vals:
                    vals.append(s["text"])
            if vals:
                lines.append(f"{lab}: {'; '.join(vals)}")
        return "\n".join(lines)
    if rendering == "json_records":
        return _dumps([{"text": s["text"], "typ": s.get("label"), **(s.get("attrs") or {})} for s in spans])
    if rendering == "json_offsets":
        return _dumps([{"text": s["text"], "typ": s.get("label"), "start": s["start"], "end": s["end"]} for s in spans])
    if rendering == "inline_tags":
        return _wrap(source, spans, lambda s: f"<{s['label']}>", lambda s: f"</{s['label']}>")
    if rendering == "marked_source":
        return _wrap(source, spans, lambda s: "[[", lambda s: "]]")


_UD_NAMES: dict | None = None
_TOKEN_FIELD_NAMES = {"form": ("slovo", "slovo"), "lemma": ("základní tvar", "lemma")}


def ud_names() -> dict:
    global _UD_NAMES
    if _UD_NAMES is None:
        import yaml
        from .catalogue import TASKS_DIR
        with open(TASKS_DIR / "representations.yaml", encoding="utf-8") as f:
            _UD_NAMES = yaml.safe_load(f)["ud_czech_names"]
    return _UD_NAMES


def _ascii_key(name: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFD", name)
    return "".join(c for c in s if not unicodedata.combining(c)).replace(" ", "_")


def _field_name(field: str) -> str:
    """Czech display name of a token field (lemma, upos or a UD feature)."""
    if field in _TOKEN_FIELD_NAMES:
        return _TOKEN_FIELD_NAMES[field][0]
    return ud_names()["UPOS" if field == "upos" else field]["name"]


def _json_key(field: str) -> str:
    if field in _TOKEN_FIELD_NAMES:
        return _TOKEN_FIELD_NAMES[field][1]
    return _ascii_key(_field_name(field))


def _field_value(tok: dict, field: str, values: str = "czech"):
    if field in ("form", "lemma"):
        return tok.get(field)
    raw = tok.get("upos") if field == "upos" else (tok.get("feats") or {}).get(field)
    if raw is None or values == "ud":
        return raw
    return ud_names()["UPOS" if field == "upos" else field]["values"].get(raw, raw)


def anchor_tokens(tokens: list[dict], source: str) -> list[dict]:
    """Add start/end to tokens by finding their forms left to right in the source."""
    out, cur = [], 0
    for t in tokens:
        t = dict(t)
        if "start" not in t:
            pos = source.find(t["form"], cur)
            if pos < 0:
                raise ValueError(f"token {t['form']!r} not found after {cur}")
            t["start"], t["end"] = pos, pos + len(t["form"])
        cur = t["end"]
        out.append(t)
    return out


def _token_annotation(rendering, t, source, opts):
    toks = t["tokens"]
    sel = t.get("selected")
    chosen = [toks[i] for i in sel] if sel is not None else toks
    values = opts.get("values", "czech")
    if opts.get("fields"):
        fields = list(opts["fields"])
    elif opts.get("field"):
        fields = [opts["field"]]
    else:   # default: the features annotated on the chosen tokens, else lemma, else upos
        fields = []
        for x in chosen:
            for k in (x.get("feats") or {}):
                if k not in fields:
                    fields.append(k)
        if not fields:
            fields = ["lemma"] if any("lemma" in x for x in chosen) else ["upos"]
    words = [x for x in chosen if opts.get("keep_punct") or x.get("upos") != "PUNCT"]
    if rendering == "word_slash":
        return " ".join(f"{x['form']}/{_field_value(x, fields[0], values)}" for x in words)
    if rendering == "lemmatized_text":
        if source is None:
            raise NotDetermined("lemmatized_text needs the source")
        out, cur = [], 0
        for x in anchor_tokens(toks, source):
            out.append(source[cur:x["start"]])
            out.append(x["form"] if x.get("upos") == "PUNCT" else x.get("lemma"))
            cur = x["end"]
        out.append(source[cur:])
        return "".join(out)
    if rendering == "json_tokens":
        return _dumps([{"slovo": x["form"], **{_json_key(f): _field_value(x, f, values) for f in fields}}
                       for x in words])
    if rendering == "table":
        head = ["slovo"] + [_field_name(f) for f in fields]
        rows = [[x["form"]] + [str(_field_value(x, f, values)) for f in fields] for x in words]
        return _md_table(head, rows)
    if rendering == "tsv":
        return "\n".join("\t".join([x["form"]] + [str(_field_value(x, f, values)) for f in fields]) for x in words)
    if rendering == "selected_answer":
        if len(chosen) != 1:
            raise NotDetermined("selected_answer needs exactly one selected token")
        vals = [(_field_name(f), _field_value(chosen[0], f, values)) for f in fields]
        if len(vals) == 1:
            return str(vals[0][1])
        return "; ".join(f"{n}: {v}" for n, v in vals)


def _md_table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _labels(rendering, t, source, opts):
    per = t.get("per_item")
    labels = t.get("labels") or []
    if rendering == "label_only":
        return labels[0] if labels else opts.get("none_label", "jiné")
    if rendering == "label_list":
        return ", ".join(labels) if labels else opts.get("none_label", "jiné")
    if rendering == "per_item_lines":
        return "\n".join(f"{k}: {', '.join(v if isinstance(v, list) else [v])}" for k, v in (per or {}).items())
    if rendering == "json":
        if per is not None:
            return _dumps({str(k): v for k, v in per.items()})
        return _dumps({"kategorie": labels if t.get("multi_label") else (labels[0] if labels else None)})
    if rendering == "label_with_reason":
        if not t.get("explanation"):
            raise NotDetermined("label_with_reason needs an explanation in the target")
        return f"{', '.join(labels)}\n{t['explanation']}"


def _ordering(rendering, t, source, opts):
    order = [str(x) for x in t["order"]]
    items = _items(t, opts)
    if rendering == "id_sequence":
        return ", ".join(order)
    if rendering == "json_ids":
        return _dumps(order)
    if not items:
        raise NotDetermined("ordering text renderings need the items")
    if rendering == "reordered_text":
        return opts.get("joiner", " ").join(items[i] for i in order)
    if rendering == "renumbered_items":
        return "\n".join(f"{n}. {items[i]}" for n, i in enumerate(order, 1))
    if rendering == "tagged_items":
        return "\n".join(f"[{i}] {items[i]}" for i in order)


def _ranking(rendering, t, source, opts):
    ranked = [str(x) for x in t["ranked"]]
    if rendering == "id_list":
        return ", ".join(ranked) if ranked else "Žádná"
    if rendering == "json_ids":
        return _dumps(ranked)
    items = _items(t, opts)
    if rendering == "graded_lines":
        grades = t.get("grades")
        if grades is None:
            raise NotDetermined("graded_lines needs grades")
        order = list(items) if items else list(grades)
        return "\n".join(f"{i}: {grades[i]}" for i in order if i in grades)
    if rendering == "reordered_passages":
        if not items:
            raise NotDetermined("reordered_passages needs the candidate texts")
        return "\n\n".join(items[i] for i in ranked) if ranked else "Žádná"


def _items(t: dict, opts: dict) -> dict[str, str]:
    return {str(k): v for k, v in (t.get("items") or opts.get("items") or {}).items()}


def _segmentation(rendering, t, source, opts):
    segs = t.get("segments")
    if segs is None:
        raise NotDetermined("segments not given")
    if rendering == "line_per_segment":
        return "\n".join(s.strip() for s in segs)
    if rendering == "blank_line_separated":
        return "\n\n".join(s.strip() for s in segs)
    if rendering == "numbered_segments":
        return "\n".join(f"{i}. {s.strip()}" for i, s in enumerate(segs, 1))
    if rendering == "titled_segments":
        titles = t.get("titles")
        if not titles:
            raise NotDetermined("titles missing")
        return "\n\n".join(f"## {h}\n{s.strip()}" for h, s in zip(titles, segs))
    if rendering == "json_segments":
        titles = t.get("titles")
        labels = t.get("labels")
        recs = []
        for i, seg in enumerate(segs):
            r = {}
            if titles:
                r["nadpis"] = titles[i]
            if labels:
                r["typ"] = labels[i]
            r["text"] = seg.strip()
            recs.append(r)
        return _dumps(recs)
    if rendering == "separator_tag":
        if source is None:
            raise NotDetermined("separator_tag needs the source")
        out, cur = [], 0
        for k, seg in enumerate(segs):
            pos = source.find(seg.strip(), cur)
            if pos < 0:
                raise ValueError("segment not found in source")
            out.append(source[cur:pos])
            if k:
                out.append("<předěl/>")
            cur = pos
        out.append(source[cur:])
        return "".join(out)
    if rendering == "first_words":
        n = int(opts.get("n", 5))
        return "\n".join(" ".join(seg.split()[:n]) for seg in segs)


def _item_selection(rendering, t, source, opts):
    sel = [str(x) for x in t["selected"]]
    if rendering == "ids":
        return ", ".join(sel) if sel else "Žádný"
    if rendering == "json_ids":
        return _dumps(sel)
    items = _items(t, opts)
    if not items:
        raise NotDetermined("needs the item texts")
    if rendering == "quoted_items":
        return "\n".join(items[i] for i in sel) if sel else "Žádný"
    if rendering == "marked_items":
        return "\n".join(("*" if i in sel else "") + items[i] for i in items)


def _records(rendering, t, source, opts):
    recs = t["records"]
    keys = list((t.get("fields") or {}).keys()) or (list(recs[0].keys()) if recs else [])
    if rendering == "json":
        return _dumps([{k: r.get(k) for k in keys} for r in recs])
    if rendering == "json_object":
        return _dumps({k: (recs[0].get(k) if recs else None) for k in keys})
    fields = t.get("fields") or {}
    if rendering == "markdown_table":
        if not recs:
            return EMPTY
        head = [(fields.get(k) or {}).get("label", k) if isinstance(fields.get(k), dict) else k for k in keys]
        return _md_table(head, [["–" if r.get(k) is None else _cellv(r.get(k)) for k in keys] for r in recs])
    if rendering == "lines":
        if not recs:
            return EMPTY
        tmpl = opts.get("line_template")
        if tmpl is None:   # default "field: value; field: value", null fields omitted
            return "\n".join("; ".join(f"{k}: {_cellv(r[k])}" for k in keys if r.get(k) is not None) for r in recs)
        return "\n".join(tmpl.format(**{k: _cellv(v) for k, v in r.items()}) for r in recs)
    raise NotDetermined(rendering)


def _cellv(v) -> str:
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


def _grounded_answer(rendering, t, source, opts):
    ans = t.get("answer") if t.get("answerable") else None
    ev = [e["text"] for e in t.get("evidence") or []]
    if rendering == "answer_only":
        return ans if ans is not None else NO_ANSWER
    if rendering == "answer_with_quote":
        return f"{ans}\n„{ev[0]}“" if ans is not None else NO_ANSWER
    if rendering == "evidence_only":
        return ev[0] if ans is not None and ev else "Žádný"
    if rendering == "json":
        return _dumps({"odpoved": ans, "dukaz": ev if ans is not None else []})


def _alignment(rendering, t, source, opts):
    pairs = t["pairs"]
    if rendering == "json_pairs":
        return _dumps(pairs)
    if rendering == "pair_lines":
        sep = opts.get("separator", " = ")
        return "\n".join(f"{'-' if l is None else l}{sep}{'-' if r is None else r}" for l, r in pairs) or EMPTY
    raise NotDetermined(rendering)


RENDERERS = {
    "text": _text, "text_list": _text_list, "text_edit": _text_edit, "spans": _spans,
    "token_annotation": _token_annotation, "labels": _labels, "ordering": _ordering,
    "ranking": _ranking, "segmentation": _segmentation, "item_selection": _item_selection,
    "records": _records, "grounded_answer": _grounded_answer, "alignment": _alignment,
}


def render(target_type: str, rendering: str, target: dict, source: str | None = None, **opts) -> str:
    fn = RENDERERS[target_type]
    out = fn(rendering, target, source, opts)
    if out is None:
        raise NotDetermined(f"{target_type}.{rendering}")
    return out


def matches(target_type: str, rendering: str, produced: str, expected: str) -> bool:
    if (target_type, rendering) in JSON_RENDERINGS:
        try:
            return json.loads(produced) == json.loads(expected)
        except json.JSONDecodeError:
            return False
    return produced.rstrip() == str(expected).rstrip()


# ---------------------------------------------------------------------------- catalogue examples

def _input_items(inp) -> dict[str, str] | None:
    """The labelled items of an example input (items / candidates / sentences / passages ...)."""
    if not isinstance(inp, dict):
        return None
    for v in inp.values():
        if isinstance(v, dict) and v and all(isinstance(x, str) for x in v.values()):
            return v
    return None


def render_example(task: dict, example: dict) -> str:
    """Render a catalogue example's canonical target in the example's representation.

    Options come from the task (`representations.options.<rendering>`) and may be overridden by
    the example (`render_options`)."""
    from .catalogue import _example_sources, _primary_source
    rendering = example["representation"]
    opts = dict(((task.get("representations") or {}).get("options") or {}).get(rendering) or {})
    opts.update(example.get("render_options") or {})
    items = _input_items(example.get("input"))
    if items is not None:
        opts.setdefault("items", items)
    sources = _example_sources(example)
    if sources:
        opts.setdefault("sources", sources)
    return render(task["canonical_target"]["type"], rendering, example["target"],
                  _primary_source(example), **opts)
