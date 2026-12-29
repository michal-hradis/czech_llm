"""Reference renderers: canonical target -> output representation (tasks/representations.yaml).

A renderer is a pure function of the canonical target, the source (task input) and optional
rendering options. Targets use the catalogue shorthand (spans/edits given by text) or explicit
offsets; `normalize_target` anchors them first.

`render(target_type, rendering, target, source=None, **opts)` returns the output string, or raises
`NotDetermined` when the rendering is not applicable to this target: it would drop or change
information of the canonical target (e.g. one label for a per-item target, one JSON object for
several records, position-ordered markup of importance-ranked spans), or it needs data or a
template the target does not have. A format change never silently changes semantic content;
intentional projections (only the evidence, only ids) are separate renderings that the
instruction asks for explicitly. `applicability()` exposes the same decision without rendering. `matches(...)` compares a produced output with an
expected one: JSON renderings are compared after parsing, all others exactly (modulo trailing
whitespace).
"""

from __future__ import annotations

import json
import re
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
    ("verdict", "json"),
}


class NotDetermined(Exception):
    """The rendering is not applicable to this target (it would lose information, or it needs a
    field or template that is not available)."""


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


# ---------------------------------------------------------------------------- anchoring

def anchor_spans(spans: list[dict], sources: dict[str, str] | str, keep_order: bool = False,
                 source_order: list[str] | None = None) -> list[dict]:
    """Add start/end to spans given by text (+occurrence, +source_id) and deduplicate them.
    Spans are sorted by position unless keep_order (importance-ranked spans keep their order);
    spans of several sources by the order of the sources in `source_order` (the items as shown),
    else by source id."""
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
    if not keep_order:
        pos = {}
        for i, k in enumerate(source_order or []):         # "passages.k1" names source k1
            pos.setdefault(str(k), i)
            pos.setdefault(str(k).rsplit(".", 1)[-1], i)
        out.sort(key=lambda s: (pos.get(str(s.get("source_id")), len(pos)), str(s.get("source_id") or ""),
                                s["start"], -s["end"]))
    return out


TAG_NAME_RE = __import__("re").compile(r"^[^\W\d][\w-]*$")


def _overlaps(spans: list[dict]) -> tuple[bool, bool]:
    """(any crossing overlap, any nesting) among spans of one source."""
    crossing = nested = False
    ss = sorted(spans, key=lambda s: (s["start"], -s["end"]))
    for i, a in enumerate(ss):
        for b in ss[i + 1:]:
            if b["start"] >= a["end"]:
                break
            if b["end"] <= a["end"]:
                nested = True
            else:
                crossing = True
    return crossing, nested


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
    # At one position closing markers come first, inner spans (later start) close first and
    # outer spans (later end) open first, so nested spans sharing an end or a start stay nested.
    inserts: list[tuple[int, int, int, int, str]] = []   # (pos, kind, tie, index, text)
    for i, s in enumerate(spans):
        inserts.append((s["start"], 1, -s["end"], i, open_(s)))
        inserts.append((s["end"], 0, -s["start"], -i, close(s)))
    inserts.sort(key=lambda x: x[:4])
    out, cur = [], 0
    for pos, _, _, _, txt in inserts:
        out.append(source[cur:pos])
        out.append(txt)
        cur = pos
    out.append(source[cur:])
    return "".join(out)


def _single_lines(values, rendering: str, sep: str = "\n"):
    """Line-based renderings cannot carry values that contain the line separator."""
    if any(isinstance(v, str) and sep in v for v in values):
        what = "line breaks" if sep == "\n" else "blank lines"
        raise NotDetermined(f"{rendering} needs values without {what}")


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
    _single_lines(items, rendering)
    if rendering == "bullets":
        return "\n".join(f"- {x}" for x in items)
    if rendering == "numbered":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    if rendering == "comma_separated":
        return ", ".join(items)


CHANGE_LABELS = {"delete": "odstraněno", "insert": "vloženo", "replace": "nahrazeno", "move": "přesunuto"}


def _version_changes(edits: list[dict]) -> list[tuple]:
    """(label, original, new) of typed version changes (#28 ext.text_diff), in source order; a
    move (a deletion and an insertion typed move) is listed once, at its original position."""
    out = []
    for e in edits:
        typ = e.get("type")
        if typ not in CHANGE_LABELS:
            raise NotDetermined("change renderings need edits typed delete / insert / replace / move")
        old, new = e["original"].strip(), e["replacement"].strip()
        if typ == "move":
            if old:
                out.append((CHANGE_LABELS[typ], old, None))
            continue
        out.append((CHANGE_LABELS[typ], old or None, new or None))
    return out


def _text_edit(rendering, t, source, opts):
    edits = t.get("edits")
    if rendering == "corrected_text":
        return t["text"]
    if rendering == "unchanged_marker":
        return UNCHANGED if t["text"] == source else t["text"]
    if edits is None:
        raise NotDetermined("rendering needs aligned edits")
    edits = anchor_edits(edits, source)
    if rendering == "edit_list" and any("\n" in e["original"] or "\n" in e["replacement"] or not e["original"]
                                        for e in edits):
        raise NotDetermined("edit_list cannot express insertions or edits spanning line breaks")
    if rendering == "removed_list":
        if any(e["replacement"] or not e["original"].strip() for e in edits):
            raise NotDetermined("removed_list expresses deletions only")
        parts = [e["original"].strip() for e in edits]
        _single_lines(parts, rendering)
        return "\n".join(parts) or EMPTY
    if rendering == "edit_list":
        return "\n".join(f"{e['original']} → {e['replacement']}" for e in edits) or EMPTY
    if rendering in ("change_list", "change_json"):
        changes = _version_changes(edits)
        if rendering == "change_json":
            return _dumps([{"typ": typ, "puvodni": old, "nove": new} for typ, old, new in changes])
        lines = [f"{typ}: {old} → {new}" if typ == CHANGE_LABELS["replace"] else f"{typ}: {old or new}"
                 for typ, old, new in changes]
        _single_lines(lines, rendering)
        return "\n".join(lines) or EMPTY
    if rendering == "edit_json":
        return _dumps([{"puvodni": e["original"], "oprava": e["replacement"], "start": e["start"]} for e in edits])
    if rendering == "inline_corrections":
        if any('"' in e["original"] or "<" in e["original"] or "</opr>" in e["replacement"] for e in edits):
            raise NotDetermined('inline_corrections cannot mark an original containing " or <')
        out, cur = [], 0
        for e in edits:
            out.append(source[cur:e["start"]])
            out.append(f'<opr puv="{e["original"]}">{e["replacement"]}</opr>')
            cur = e["end"]
        out.append(source[cur:])
        return "".join(out)
    if rendering == "inline_edit_markup":
        from .inline_edits import MarkupError, mark_edits
        try:
            return mark_edits(source, edits)
        except MarkupError as e:
            raise NotDetermined(f"inline_edit_markup: {e}") from e
    if rendering == "flagged_spans":
        return _wrap(source, [e for e in edits if e["end"] > e["start"]],
                     lambda e: "<chyba>", lambda e: "</chyba>")


def _spans(rendering, t, source, opts):
    ranked = bool(t.get("ranked"))
    order = opts.get("items") or opts.get("sources")
    spans = anchor_spans(t.get("spans", []), opts.get("sources") or source or "", keep_order=ranked,
                         source_order=list(order) if isinstance(order, dict) else None)
    label_set = t.get("label_set")
    labelled = bool(label_set) and len(label_set) > 1 and not opts.get("unlabelled")
    multi_source = len({s.get("source_id") for s in spans}) > 1 or any(s.get("source_id") for s in spans)
    if rendering in ("inline_tags", "marked_source", "json_offsets"):
        if multi_source:
            raise NotDetermined(f"{rendering} needs spans of a single source text")
        if source is None:
            raise NotDetermined(f"{rendering} needs the source text")
    if rendering in ("inline_tags", "marked_source"):
        if ranked and len(spans) > 1:
            raise NotDetermined("markup in text order would lose the importance ranking of the spans")
        crossing, nested = _overlaps(spans)
        if crossing or (nested and not t.get("allow_nested")):
            raise NotDetermined("overlapping spans cannot be marked unambiguously")
        if rendering == "inline_tags":
            for sp in spans:
                if not sp.get("label"):
                    raise NotDetermined("inline_tags needs a label for every span")
                if not TAG_NAME_RE.match(sp["label"]):
                    raise NotDetermined(f"label {sp['label']!r} is not a valid tag name")
            return _wrap(source, spans, lambda s: f"<{s['label']}>", lambda s: f"</{s['label']}>")
        if nested:
            raise NotDetermined("nested spans cannot be marked with [[ ]]")
        return _wrap(source, spans, lambda s: "[[", lambda s: "]]")
    if rendering in ("span_list", "grouped"):
        _single_lines([s["text"] for s in spans], rendering)
    if rendering == "span_list":
        if not spans:
            return EMPTY
        if labelled and any(not s.get("label") for s in spans):
            raise NotDetermined("span_list with labels needs a label for every span")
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
        if any(not s.get("label") for s in spans):
            raise NotDetermined("grouped needs a label for every span")
        if ranked and len(spans) > 1:
            raise NotDetermined("grouping would lose the importance ranking of the spans")
        order = list(label_set or [])
        order += [lab for lab in dict.fromkeys(s["label"] for s in spans) if lab not in order]
        lines = []
        for lab in order:
            vals = []
            for s in spans:
                if s.get("label") == lab and s["text"] not in vals:
                    vals.append(s["text"])
            if vals:
                lines.append(f"{lab}: {'; '.join(vals)}")
        return "\n".join(lines)

    def rec(s, offsets):
        r = {"text": s["text"], "typ": s.get("label")}
        if s.get("source_id") is not None:
            r["zdroj"] = str(s["source_id"])
        if offsets:
            r["start"], r["end"] = s["start"], s["end"]
        r.update(s.get("attrs") or {})
        return r
    if rendering == "json_records":
        return _dumps([rec(s, False) for s in spans])
    if rendering == "json_offsets":
        return _dumps([rec(s, True) for s in spans])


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


NOT_APPLICABLE = "neurčuje se"     # a requested feature the word does not have (feats value None)


def _field_value(tok: dict, field: str, values: str = "czech"):
    if field in ("form", "lemma"):
        return tok.get(field)
    feats = tok.get("feats") or {}
    if field != "upos" and field in feats and feats[field] is None:
        return NOT_APPLICABLE
    raw = tok.get("upos") if field == "upos" else feats.get(field)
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
    if per is not None and len(per) == 1 and rendering in ("label_only", "label_list", "label_with_reason", "json_with_reason",
                                                          "json_app"):
        labels = list(per.values())[0]          # a single item: its id is implied
        labels = labels if isinstance(labels, list) else [labels]
        per = None
    if per is not None:
        if rendering not in ("per_item_lines", "json"):
            raise NotDetermined(f"{rendering} cannot express labels of several items")
        if rendering == "per_item_lines":
            return "\n".join(f"{k}: {', '.join(v if isinstance(v, list) else [v])}" for k, v in per.items())
        return _dumps({str(k): v for k, v in per.items()})
    if rendering == "per_item_lines":
        raise NotDetermined("per_item_lines needs per-item labels")
    if not labels:
        raise NotDetermined("the target has no label (an explicit none/other label is required)")
    if rendering == "label_only":
        if len(labels) > 1:
            raise NotDetermined("label_only cannot express several labels")
        return labels[0]
    if rendering == "label_list":
        return ", ".join(labels)
    if rendering == "json":
        multi = t.get("multi_label") or len(labels) > 1
        return _dumps({"kategorie": labels if multi else labels[0]})
    if rendering in ("label_with_reason", "json_with_reason", "json_app"):
        if not t.get("explanation"):
            raise NotDetermined(f"{rendering} needs an explanation in the target")
        multi = t.get("multi_label") or len(labels) > 1
        if rendering == "json_app":
            return _dumps({"reason": t["explanation"], **({"classes": labels} if multi else {"class": labels[0]})})
        if rendering == "json_with_reason":
            return _dumps({"zdůvodnění": t["explanation"], "kategorie": labels if multi else labels[0]})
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
    _single_lines(items.values(), rendering)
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
        _single_lines(items.values(), rendering, "\n\n")
        return "\n\n".join(items[i] for i in ranked) if ranked else "Žádná"


def _items(t: dict, opts: dict) -> dict[str, str]:
    return {str(k): v for k, v in (t.get("items") or opts.get("items") or {}).items()}


def _segmentation(rendering, t, source, opts):
    segs = t.get("segments")
    if segs is None:
        raise NotDetermined("segments not given")
    if rendering in ("line_per_segment", "numbered_segments") and any("\n" in x.strip() for x in segs):
        raise NotDetermined("segments contain line breaks; one line per segment would change them")
    if rendering in ("blank_line_separated", "titled_segments") and any("\n\n" in x.strip() for x in segs):
        raise NotDetermined("segments contain blank lines; blank-line separation would be ambiguous")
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
            # up to whitespace: a source line break may be a space in the segment (ocr_lines, #28)
            m = re.compile(r"\s+".join(re.escape(w) for w in seg.split())).search(source, cur) if seg.strip() else None
            if m is None:
                raise ValueError("segment not found in source")
            pos = m.start()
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
    _single_lines(items.values(), rendering)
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
        if t.get("as_list"):
            raise NotDetermined("the target is a list of records even when it has one (as_list)")
        if len(recs) > 1:
            raise NotDetermined("json_object cannot express several records")
        return _dumps({k: (recs[0].get(k) if recs else None) for k in keys})
    fields = t.get("fields") or {}
    if rendering == "markdown_table":
        if not recs:
            return EMPTY
        if any(isinstance(r.get(k), (dict, list)) and any(isinstance(x, (dict, list)) for x in (r.get(k) if isinstance(r.get(k), list) else [r.get(k)])) for r in recs for k in keys):
            raise NotDetermined("nested values cannot be put in a table")
        head = [(fields.get(k) or {}).get("label", k) if isinstance(fields.get(k), dict) else k for k in keys]
        return _md_table(head, [["–" if r.get(k) is None else _cellv(r.get(k)) for k in keys] for r in recs])
    if rendering == "lines":
        if not recs:
            return EMPTY
        tmpl = opts.get("line_template")
        if tmpl is not None:
            missing = [k for k in keys if "{" + k + "}" not in tmpl and k not in (opts.get("omits") or [])
                       and any(r.get(k) is not None for r in recs)]
            if missing:
                raise NotDetermined(f"line template drops fields with values: {missing}")
        if tmpl is None:   # default "field: value; field: value", null fields omitted
            return "\n".join("; ".join(f"{k}: {_cellv(r[k])}" for k in keys if r.get(k) is not None) for r in recs)
        return "\n".join(tmpl.format(**{k: _cellv(v) for k, v in r.items()}) for r in recs)
    if rendering == "prose":
        if not recs or not all(isinstance(fields.get(k), dict) and fields[k].get("phrase") for k in keys):
            raise NotDetermined("records.prose needs a sentence phrase for every field")
        return records_prose(fields, keys, recs)


def records_prose(fields: dict, keys: list[str], recs: list[dict]) -> str:
    """Records as fixed Czech sentences, one per record: the first field's phrase, a dash and the
    phrases of the other fields with a value ("„Máj“ – autor Karel Hynek Mácha, rok 1836.").
    Each field spec gives its `phrase` with {} for the value; missing values are omitted."""
    out = []
    for r in recs:
        if r.get(keys[0]) is None:
            raise NotDetermined("records.prose needs a value of the first field in every record")
        rest = [fields[k]["phrase"].format(_cellv(r[k])) for k in keys[1:] if r.get(k) is not None]
        out.append(fields[keys[0]]["phrase"].format(_cellv(r[keys[0]])) + (" – " + ", ".join(rest) if rest else "") + ".")
    return " ".join(out)


def _cellv(v) -> str:
    return ", ".join(map(str, v)) if isinstance(v, list) else str(v)


def _grounded_answer(rendering, t, source, opts):
    ans = t.get("answer") if t.get("answerable") else None
    ev = [e["text"] for e in t.get("evidence") or []]
    if rendering == "answer_only":
        return ans if ans is not None else NO_ANSWER
    if ans is not None and not ev and rendering in ("answer_with_quote", "evidence_only"):
        raise NotDetermined("the target has no evidence")
    if rendering in ("answer_with_quote", "evidence_only"):
        _single_lines(ev + ([ans] if rendering == "answer_with_quote" and ans else []), rendering)
    if rendering == "answer_with_quote":
        return "\n".join([ans] + [f"„{q}“" for q in ev]) if ans is not None else NO_ANSWER
    if rendering == "evidence_only":
        return "\n".join(ev) if ans is not None else "Žádný"
    if rendering == "json":
        return _dumps({"odpoved": ans, "dukaz": ev if ans is not None else []})


def _verdict(rendering, t, source, opts):
    verdict = t["verdict"]
    ev = t.get("evidence") or []
    single = len({str(e.get("source_id")) for e in ev}) <= 1 and opts.get("single_source", False)
    if rendering == "verdict_only":
        return verdict
    if rendering == "verdict_with_evidence":
        _single_lines([e["text"] for e in ev], rendering)
        lines = [verdict]
        for e in ev:
            sid = e.get("source_id")
            lines.append(f"„{e['text']}“" if sid is None or single else f"[{sid}] „{e['text']}“")
        return "\n".join(lines)
    if rendering == "evidence_sources":
        ids = list(dict.fromkeys(str(e["source_id"]) for e in ev if e.get("source_id") is not None))
        if ev and not ids:
            raise NotDetermined("evidence_sources needs source ids")
        return ", ".join(ids) if ids else "Žádný"
    if rendering == "json":
        return _dumps({"vyrok": verdict, "dukazy": [
            {"zdroj": None if e.get("source_id") is None else str(e["source_id"]), "text": e["text"]} for e in ev]})


def _alignment(rendering, t, source, opts):
    pairs = t["pairs"]
    if rendering == "json_pairs":
        return _dumps(pairs)
    if rendering == "side_by_side":
        raise NotDetermined("side_by_side needs the texts of both sides")
    if rendering == "pair_lines":
        sep = opts.get("separator", " = ")
        return "\n".join(f"{'-' if l is None else l}{sep}{'-' if r is None else r}" for l, r in pairs) or EMPTY
    raise NotDetermined(rendering)


RENDERERS = {
    "text": _text, "text_list": _text_list, "text_edit": _text_edit, "spans": _spans,
    "token_annotation": _token_annotation, "labels": _labels, "ordering": _ordering,
    "ranking": _ranking, "segmentation": _segmentation, "item_selection": _item_selection,
    "records": _records, "grounded_answer": _grounded_answer, "alignment": _alignment,
    "verdict": _verdict,
}


def render(target_type: str, rendering: str, target: dict, source: str | None = None, **opts) -> str:
    if target_type not in RENDERERS:
        raise ValueError(f"unknown target type {target_type!r}")
    out = RENDERERS[target_type](rendering, target, source, opts)
    if out is None:
        raise ValueError(f"unknown rendering {target_type}.{rendering}")
    return out


def applicability(target_type: str, rendering: str, target: dict, source: str | None = None,
                  **opts) -> str | None:
    """None if the rendering can express this target without loss, else the reason it cannot."""
    try:
        render(target_type, rendering, target, source, **opts)
    except NotDetermined as e:
        return str(e)
    return None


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


def render_example(task: dict, example: dict, rendering: str | None = None) -> str:
    """Render a catalogue example's canonical target in the example's representation (or in
    another `rendering` of the task).

    Options come from the task (`representations.options.<rendering>`); the example's own
    `render_options` apply only to the example's representation."""
    from .catalogue import _example_sources, _primary_source
    own = rendering is None or rendering == example["representation"]
    rendering = rendering or example["representation"]
    opts = dict(((task.get("representations") or {}).get("options") or {}).get(rendering) or {})
    if own:
        opts.update(example.get("render_options") or {})
    items = _input_items(example.get("input"))
    if items is not None:
        opts.setdefault("items", items)
    sources = _example_sources(example)
    if sources:
        opts.setdefault("sources", sources)
    return render(task["canonical_target"]["type"], rendering, example["target"],
                  _primary_source(example), **opts)
