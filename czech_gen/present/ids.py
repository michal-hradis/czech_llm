"""Displayed identifiers of items and candidates (#24).

A record keeps stable canonical item ids (e.g. "k14fbd2"); the student sees displayed ids drawn
per example from a scheme (A, B, … / 1, 2, … / a, b, … / 0, 1, … / arbitrary codes), assigned in
presentation order, so they carry no information about the answer. `remap_target` expresses a
canonical target in displayed ids; `canonical_answer` reads a rendered answer back into canonical
ids (the round trip the tests check).

When the presentation order of items changes (`shuffle`), order-dependent parts of the target
are re-derived: a ranking's order within a grade (ties) follows the presentation order, as in
the canonical target (ret.rerank: "within a grade in presentation order").
"""

from __future__ import annotations

import json
import random
import string

SCHEMES = ("upper", "lower", "num1", "num0", "code")
CODE_LETTERS = "ABCDEFGHJKLMNPRSTUVXZ"       # no I, O, Q, W, Y: not confusable with digits or Czech words


def display_ids(n: int, scheme: str, rng: random.Random) -> list[str]:
    if scheme == "upper":
        if n > 26:
            raise ValueError("too many items for letter ids")
        return list(string.ascii_uppercase[:n])
    if scheme == "lower":
        if n > 26:
            raise ValueError("too many items for letter ids")
        return list(string.ascii_lowercase[:n])
    if scheme == "num1":
        return [str(i) for i in range(1, n + 1)]
    if scheme == "num0":
        return [str(i) for i in range(n)]
    if scheme == "code":
        pool = [f"{a}{d}" for a in CODE_LETTERS for d in "23456789"]
        return rng.sample(pool, n)
    raise ValueError(f"unknown id scheme {scheme!r}")


class IdView:
    """Canonical ids <-> displayed ids, with the presentation order of the items."""

    def __init__(self, canonical_in_order: list[str], scheme: str, rng: random.Random):
        self.order = [str(c) for c in canonical_in_order]
        self.scheme = scheme
        shown = display_ids(len(self.order), scheme, rng)
        self.to_shown = dict(zip(self.order, shown))
        self.to_canonical = dict(zip(shown, self.order))

    def shown(self, cid) -> str:
        return self.to_shown[str(cid)]

    def items(self, items: dict) -> dict[str, str]:
        """{displayed id: text} in presentation order."""
        return {self.to_shown[c]: items[c] for c in self.order}


def remap_target(ttype: str, target: dict, view: IdView) -> dict:
    """The target with displayed ids, its item-keyed parts in presentation order."""
    t = json.loads(json.dumps(target))
    s = view.shown
    pos = {c: i for i, c in enumerate(view.order)}
    if ttype == "ordering":
        t["order"] = [s(x) for x in t["order"]]
        if t.get("items"):
            t["items"] = view.items({str(k): v for k, v in t["items"].items()})
    elif ttype == "ranking":
        ranked = [str(x) for x in t["ranked"]]
        grades = {str(k): v for k, v in (t.get("grades") or {}).items()}
        if grades and set(grades) >= set(ranked):     # ties follow the presentation order
            ranked = sorted(ranked, key=lambda c: (-grades[c], pos[c]))
        t["ranked"] = [s(x) for x in ranked]
        if t.get("grades") is not None:
            t["grades"] = {s(c): grades[c] for c in view.order if c in grades}
    elif ttype == "item_selection":
        t["selected"] = [s(x) for x in sorted((str(x) for x in t["selected"]), key=lambda c: pos.get(c, 0))]
    elif ttype == "labels":
        if t.get("per_item") is not None:
            per = {str(k): v for k, v in t["per_item"].items()}
            t["per_item"] = {s(c): per[c] for c in view.order if c in per}
    elif ttype == "records":                  # fields that name an item (a document id)
        idf = [k for k, v in (t.get("fields") or {}).items() if isinstance(v, dict) and v.get("type") == "id"]
        # fields listing items (cls.taxonomy_generate): ids in presentation order, records by their first item
        lists = [k for k, v in (t.get("fields") or {}).items() if isinstance(v, dict) and v.get("type") == "ids"]
        for r in t.get("records") or []:
            for k in idf:
                if r.get(k) is not None and str(r[k]) in view.to_shown:
                    r[k] = s(r[k])
            for k in lists:
                if isinstance(r.get(k), list):
                    r[k] = sorted((str(x) for x in r[k]), key=lambda c: pos.get(c, len(pos)))
        if lists:
            k0 = lists[0]
            first = lambda r: min((pos.get(c, len(pos)) for c in r.get(k0) or []), default=len(pos))
            t["records"] = sorted(t.get("records") or [], key=lambda r: (str(r.get("kategorie", "")).casefold() == "jiné",
                                                                          first(r)))
            for r in t["records"]:
                for k in lists:
                    if isinstance(r.get(k), list):
                        r[k] = [s(x) if x in view.to_shown else x for x in r[k]]
    elif ttype in ("spans", "verdict"):
        key = "spans" if ttype == "spans" else "evidence"
        for sp in t.get(key) or []:
            if sp.get("source_id") is not None and str(sp["source_id"]) in view.to_shown:
                sp["source_id"] = s(sp["source_id"])
    return t


def _split_ids(text: str) -> list[str]:
    return [x.strip().strip("[]()").strip() for x in text.replace("\n", ",").split(",") if x.strip()]


def canonical_answer(ttype: str, rendering: str, output: str, view: IdView, empty: tuple = ()) -> object:
    """The canonical ids of an id-based answer, for the round-trip check: a list (ordering,
    ranking, selection) or {id: labels} (per-item labels); None if the rendering is not
    id-based."""
    c = view.to_canonical
    if rendering in ("id_sequence", "id_list", "ids"):
        if output.strip() in empty:
            return []
        return [c[x] for x in _split_ids(output)]
    if rendering == "json_ids":
        return [c[str(x)] for x in json.loads(output)]
    if rendering == "per_item_lines":
        out = {}
        for line in output.splitlines():
            k, _, v = line.partition(":")
            out[c[k.strip()]] = [x.strip() for x in v.split(",")]
        return out
    if ttype == "labels" and rendering == "json":
        d = json.loads(output)
        if set(d) <= set(c):
            return {c[k]: (v if isinstance(v, list) else [v]) for k, v in d.items()}
        return None
    if rendering == "graded_lines":
        return {c[k.strip()]: int(v) for k, _, v in (line.partition(":") for line in output.splitlines())}
    return None
