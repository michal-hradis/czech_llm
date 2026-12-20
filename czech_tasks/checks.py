"""Format checks of an output in a given rendering (tasks/representations.yaml `checks`).

`check_output(target_type, rendering, output, source=..., items=..., label_set=...)` returns a list
of problems (empty = the output is well-formed for that rendering). These checks need no
reference target: they verify parseability and grounding in the input (verbatim spans, ids from the
candidates, unchanged source text around markup). They are used to validate teacher outputs (#7)
and to separate format errors from content errors in the benchmark (#4).
"""

from __future__ import annotations

import json
import re

from .render import EMPTY, NO_ANSWER, UNCHANGED

_EMPTY_MARKERS = {EMPTY, "Žádná", "Žádný", "[]", "{}", ""}
_TAG_RE = re.compile(r"</?([^\s<>/=\"]+)(?:\s+[^<>]*)?/?>")
_LINE_PREFIX_RE = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)")


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def strip_tags(text: str) -> str:
    """Remove XML-like markup; <opr puv="x">y</opr> is reverted to x."""
    text = re.sub(r'<opr puv="([^"]*)">.*?</opr>', r"\1", text, flags=re.S)
    return _TAG_RE.sub("", text)


def tags_balanced(text: str) -> bool:
    stack = []
    for m in _TAG_RE.finditer(text):
        tag, name = m.group(0), m.group(1)
        if tag.endswith("/>"):
            continue
        if tag.startswith("</"):
            if not stack or stack.pop() != name:
                return False
        else:
            stack.append(name)
    return not stack


def _parse_json(output: str, errs: list[str]):
    try:
        return json.loads(output)
    except json.JSONDecodeError as e:
        errs.append(f"invalid JSON: {e.msg}")
        return None


def _ids(output: str) -> list[str]:
    return [x.strip().strip("[]") for x in re.split(r"[,\n]", output) if x.strip()]


def _in(s: str, source: str | None) -> bool:
    return source is None or s in source or _ws(s) in _ws(source)


def check_output(target_type: str, rendering: str, output: str, *, source: str | None = None,
                 items: dict[str, str] | None = None, label_set: list[str] | None = None,
                 target_text: str | None = None) -> list[str]:
    errs: list[str] = []
    out = output.strip()
    ids = set(map(str, items)) if items else None

    if target_type in ("spans",):
        if rendering in ("inline_tags", "marked_source"):
            if rendering == "inline_tags" and not tags_balanced(out):
                errs.append("unbalanced tags")
            stripped = strip_tags(out) if rendering == "inline_tags" else out.replace("[[", "").replace("]]", "")
            if source is not None and _ws(stripped) != _ws(source):
                errs.append("removing the markup does not give the source text")
            if label_set and rendering == "inline_tags":
                for m in _TAG_RE.finditer(out):
                    if m.group(1) not in label_set:
                        errs.append(f"tag {m.group(1)!r} not in label set")
        elif rendering in ("span_list", "grouped"):
            if out in _EMPTY_MARKERS:
                return errs
            for line in out.split("\n"):
                label, value = (line.split(": ", 1) + [None])[:2] if ": " in line else (None, line)
                values = value.split("; ") if rendering == "grouped" and value is not None else [value]
                if value is None:
                    values = [line]
                if label is not None and label_set and label not in label_set:
                    if _in(line, source):      # the whole line is a verbatim span containing ": "
                        continue
                    errs.append(f"label {label!r} not in label set")
                for v in values:
                    if not _in(v, source):
                        errs.append(f"{v!r} is not verbatim in the source")
        elif rendering in ("json_records", "json_offsets"):
            data = _parse_json(out, errs)
            if isinstance(data, list):
                for r in data:
                    if not isinstance(r, dict) or "text" not in r:
                        errs.append("records need a 'text' key")
                        continue
                    if not _in(r["text"], source):
                        errs.append(f"{r['text']!r} is not verbatim in the source")
                    if rendering == "json_offsets" and source is not None:
                        if source[r.get("start", 0):r.get("end", 0)] != r["text"]:
                            errs.append(f"offsets of {r['text']!r} do not match the source")
                    if label_set and r.get("typ") not in label_set:
                        errs.append(f"type {r.get('typ')!r} not in label set")
            elif data is not None:
                errs.append("expected a JSON array")

    elif target_type == "text_edit":
        if rendering == "flagged_spans":
            if not tags_balanced(out):
                errs.append("unbalanced tags")
            if source is not None and _ws(strip_tags(out)) != _ws(source):
                errs.append("text outside the marks was changed")
        elif rendering == "inline_corrections":
            if not tags_balanced(out):
                errs.append("unbalanced tags")
            if source is not None and _ws(strip_tags(out)) != _ws(source):
                errs.append("reverting the corrections does not give the source")
        elif rendering == "edit_list":
            if out not in _EMPTY_MARKERS:
                for line in out.split("\n"):
                    if " → " not in line:
                        errs.append(f"line {line!r} is not 'původní → opravené'")
                    elif not _in(line.split(" → ", 1)[0], source):
                        errs.append(f"{line.split(' → ', 1)[0]!r} is not in the source")
        elif rendering == "edit_json":
            data = _parse_json(out, errs)
            for r in data or []:
                if source is not None and source[r.get("start", 0):r.get("start", 0) + len(r.get("puvodni", ""))] != r.get("puvodni"):
                    errs.append(f"edit {r.get('puvodni')!r} does not match the source at {r.get('start')}")
        elif rendering == "unchanged_marker":
            if not out:
                errs.append("empty output")
        elif rendering == "corrected_text":
            if not out:
                errs.append("empty output")
            elif source and not 0.5 <= len(out) / max(1, len(source)) <= 2.0:
                errs.append("length differs too much from the source")

    elif target_type in ("ordering", "ranking", "item_selection"):
        if rendering in ("id_sequence", "id_list", "ids", "json_ids"):
            if rendering == "json_ids":
                data = _parse_json(out, errs)
                got = [str(x) for x in data] if isinstance(data, list) else []
            else:
                got = [] if out in _EMPTY_MARKERS else _ids(out)
            if ids is not None:
                for g in got:
                    if g not in ids:
                        errs.append(f"unknown id {g!r}")
            if len(set(got)) != len(got):
                errs.append("duplicate ids")
            if target_type == "ordering" and ids is not None and set(got) != ids:
                errs.append("not a permutation of the input ids")
        elif rendering in ("reordered_text", "quoted_items", "reordered_passages", "renumbered_items",
                           "tagged_items", "marked_items") and items:
            if out not in _EMPTY_MARKERS:
                body = _ws(re.sub(r"(?m)^(\[[^\]]+\]\s*|\d+\.\s+|\*)", "", out))
                for k, v in items.items():
                    if rendering in ("reordered_text", "renumbered_items", "tagged_items", "marked_items") \
                            and _ws(v) not in body:
                        errs.append(f"item {k} is missing or was changed")

    elif target_type == "labels":
        if rendering in ("label_only", "label_list", "label_with_reason") and label_set:
            first = out.split("\n", 1)[0]
            labels = [first] if rendering != "label_list" else [x.strip() for x in first.split(",")]
            for lab in labels:
                if lab not in label_set:
                    errs.append(f"label {lab!r} not in label set")
        elif rendering == "per_item_lines":
            seen = []
            for line in out.split("\n"):
                if ": " not in line:
                    errs.append(f"line {line!r} is not 'id: label'")
                    continue
                k, v = line.split(": ", 1)
                seen.append(k.strip())
                if label_set:
                    for lab in (x.strip() for x in v.split(",")):
                        if lab not in label_set:
                            errs.append(f"label {lab!r} not in label set")
            if ids is not None and sorted(seen) != sorted(ids):
                errs.append("every item must be labelled exactly once")
        elif rendering == "json":
            _parse_json(out, errs)

    elif target_type == "segmentation":
        if rendering in ("line_per_segment", "blank_line_separated", "numbered_segments", "separator_tag",
                         "titled_segments"):
            body = out
            if rendering == "numbered_segments":
                body = re.sub(r"(?m)^\d+\.\s+", "", body)
            if rendering == "titled_segments":
                body = re.sub(r"(?m)^## .*$", "", body)
            body = body.replace("<předěl/>", "")
            if source is not None and re.sub(r"\s+", "", body) != re.sub(r"\s+", "", source):
                errs.append("segments do not reproduce the source text")
        elif rendering == "json_segments":
            data = _parse_json(out, errs)
            if isinstance(data, list) and source is not None:
                joined = "".join(r.get("text", "") for r in data if isinstance(r, dict))
                if re.sub(r"\s+", "", joined) != re.sub(r"\s+", "", source):
                    errs.append("segments do not reproduce the source text")

    elif target_type == "grounded_answer":
        if rendering == "answer_with_quote" and out != NO_ANSWER:
            quotes = re.findall(r"„([^“]+)“", out)
            if not quotes:
                errs.append("no quotation „…“ found")
            for q in quotes:
                if not _in(q, source):
                    errs.append(f"quotation {q[:40]!r} is not verbatim in the source")
        elif rendering == "evidence_only" and out not in _EMPTY_MARKERS:
            if not _in(out, source):
                errs.append("evidence is not verbatim in the source")
        elif rendering == "json":
            data = _parse_json(out, errs)
            if isinstance(data, dict):
                for q in data.get("dukaz") or []:
                    if not _in(q, source):
                        errs.append(f"evidence {q[:40]!r} is not verbatim in the source")

    elif target_type == "text_list":
        if rendering == "json_array":
            data = _parse_json(out, errs)
            if data is not None and not (isinstance(data, list) and all(isinstance(x, str) for x in data)):
                errs.append("expected a JSON array of strings")
        elif rendering in ("bullets", "numbered") and out not in _EMPTY_MARKERS:
            for line in out.split("\n"):
                if not _LINE_PREFIX_RE.match(line):
                    errs.append(f"line {line!r} has no list marker")

    elif target_type in ("records", "text", "alignment", "token_annotation"):
        if rendering in ("json", "json_object", "json_wrapper", "json_pairs", "json_tokens"):
            _parse_json(out, errs)
        elif target_type == "text" and not out:
            errs.append("empty output")
        if target_type == "text" and out.lower().startswith(("zde je", "jistě", "samozřejmě", "here is")):
            errs.append("conversational preamble")
    return errs


def check_example_output(task: dict, example: dict) -> list[str]:
    """Run check_output on a catalogue example's own output."""
    from .catalogue import _primary_source
    from .render import _input_items
    tgt = example.get("target") or {}
    label_set = tgt.get("label_set") or (task.get("canonical_target") or {}).get("label_set")
    if isinstance(label_set, str):
        label_set = None
    inp = example.get("input")
    source = _primary_source(example)
    if source is None and isinstance(inp, dict):   # several inputs: check against all of them
        parts = []
        for v in inp.values():
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, dict):
                parts.extend(x for x in v.values() if isinstance(x, str))
            elif isinstance(v, list):
                parts.extend(x for x in v if isinstance(x, str))
        source = "\n".join(parts) if parts else None
        multi = True
    else:
        multi = False
    ttype = task["canonical_target"]["type"]
    rendering = example["representation"]
    if multi and rendering in ("inline_tags", "marked_source", "flagged_spans", "inline_corrections",
                               "line_per_segment", "blank_line_separated", "numbered_segments",
                               "separator_tag", "titled_segments", "json_segments", "json_offsets"):
        source = None      # whole-source comparisons need a single source text
    return check_output(ttype, rendering, str(example["output"]), source=source,
                        items=_input_items(inp), label_set=label_set)
