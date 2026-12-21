"""Build the fixed benchmark cases from the spec (configs/benchmark.yaml).

A case is one model request with everything needed to score it:

    case_id, task_id, family, target_type, representation, variant ("main" | "format"), base_case_id
    parameters        semantic configuration of the task
    slices            benchmark slices (contemporary / historical / ocr / heldout_format ...)
    strata            period, period_group, source, text_origin, input_kind, ...
    documents         source documents: id, component, split, source, period
    input             task input (text, items ...), exactly as shown to the model
    target            canonical target (tasks/representations.yaml), never shown to the model
    check             keyword arguments of czech_tasks.checks.check_output (format compliance)
    instruction       {core, seed, heldout, format_clause}
    messages          the chat request (one user message)
    max_output_tokens a generous output limit for non-reasoning runs
    scoring           {approach: reference | judge, ...}

Documents come from the test split of the dataset version in the spec and from WMT (benchmark-only
in every split). Every random choice uses stable_unit(seed, task, document id, purpose), so the
same spec, dataset and catalogue always give the same cases.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

import yaml

from czech_corpus.utils import DATASET_DIR, RAW_DIR, REPO_ROOT, stable_hash, stable_unit
from czech_tasks import catalogue as catmod
from czech_tasks.render import render

from . import corrupt
from .text import (has_year, letter_ratio, looks_clean, mask_years, paragraphs, split_sentences, strip_diacritics,
                   window, words)

SPEC_PATH = REPO_ROOT / "configs" / "benchmark.yaml"
PERIOD_LABELS = {
    "pre1800": "před rokem 1800", "1800-1849": "1800–1849", "1850-1899": "1850–1899",
    "1900-1944": "1900–1944", "1945-1989": "1945–1989", "1990-2009": "1990–2009", "2010+": "od roku 2010",
}
PERIOD_ORDER = list(PERIOD_LABELS)
HISTORICAL = {"pre1800", "1800-1849", "1850-1899", "1900-1944"}
CONTEMPORARY = {"1990-2009", "2010+"}
LETTERS = "ABCDEFGHIJ"


def load_spec(path: Path = SPEC_PATH) -> dict:
    """The spec; `include: other.yaml` first takes all tasks of another spec (same directory)."""
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    if spec.get("include"):
        base = load_spec(Path(path).parent / spec["include"])
        spec["tasks"] = {**base["tasks"], **(spec.get("tasks") or {})}
        spec["included_spec_sha256"] = __import__("hashlib").sha256(
            (Path(path).parent / spec["include"]).read_bytes()).hexdigest()
    return spec


def period_group(period: str | None) -> str:
    if period in HISTORICAL:
        return "historical"
    if period in CONTEMPORARY:
        return "contemporary"
    if period == "1945-1989":
        return "1945-1989"
    return "unknown"


# ------------------------------------------------------------------------------ documents

def load_documents(dataset_version: str) -> list[dict]:
    """Test-split documents plus WMT documents of every split (benchmark-only source)."""
    root = DATASET_DIR / dataset_version
    docs = []
    for split in ("train", "validation", "test"):
        path = root / f"{split}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if split != "test" and '"source": "wmt"' not in line:
                    continue
                d = json.loads(line)
                if split == "test" or d["source"] == "wmt":
                    docs.append(d)
    return docs


def dataset_vocab(dataset_version: str, min_count: int, cache: Path | None = None) -> set[str]:
    """Case-folded word forms occurring at least min_count times in the training split (used to
    reject synthetic misspellings that are real words)."""
    if cache and cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return set(f.read().split("\n"))
    cnt: Counter = Counter()
    with gzip.open(DATASET_DIR / dataset_version / "train.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["text_origin"] != "ocr":
                cnt.update(w.lower() for w in words(d["text"]))
    vocab = {w for w, c in cnt.items() if c >= min_count}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, "wt", encoding="utf-8") as f:
            f.write("\n".join(sorted(vocab)))
    return vocab


def doc_ref(d: dict) -> dict:
    return {"id": d["id"], "component": d.get("component"), "split": d.get("split"),
            "source": d["source"], "period": d.get("period")}


def doc_strata(d: dict, **extra) -> dict:
    s = {"period": d.get("period"), "period_group": period_group(d.get("period")), "source": d["source"],
         "text_origin": d["text_origin"], "genre": d.get("genre")}
    s.update(extra)
    return s


def doc_slices(d: dict, synthetic_ocr: bool = False) -> list[str]:
    out = []
    pg = period_group(d.get("period"))
    if pg in ("historical", "contemporary"):
        out.append(pg)
    if d["text_origin"] == "ocr" or synthetic_ocr:
        out.append("ocr")
    return out


# ------------------------------------------------------------------------------ build context

class Ctx:
    def __init__(self, spec: dict, docs: list[dict], cat: catmod.Catalogue, vocab_fn: Callable[[int], set[str]]):
        self.spec = spec
        self.seed = spec.get("seed", 0)
        self.docs = docs
        self.cat = cat
        self._vocab_fn = vocab_fn
        self._vocab: dict[int, set[str]] = {}
        self.used_components: dict[str, Counter] = {}
        self.silver: list[dict] | None = None

    def vocab(self, min_count: int) -> set[str]:
        if min_count not in self._vocab:
            self._vocab[min_count] = self._vocab_fn(min_count)
        return self._vocab[min_count]

    def u(self, *parts) -> float:
        return stable_unit(self.seed, *parts)

    def rng(self, *parts) -> random.Random:
        return random.Random(stable_hash(self.seed, *parts))

    def ordered(self, task_id: str, docs: Iterable[dict]) -> list[dict]:
        return sorted(docs, key=lambda d: stable_unit(self.seed, task_id, "order", d["id"]))


def fill_quotas(ctx: Ctx, task_id: str, quotas: dict[str, int], candidates: Iterable[dict],
                stratum: Callable[[dict], str | None], make: Callable[[dict, str], dict | None]) -> list[dict]:
    """Go through the candidates in hash order and build cases until each stratum's quota is
    filled. One case per document, at most `max_per_component` (spec) per split component
    within a task, so that one long work cannot dominate a stratum."""
    left = dict(quotas)
    used = ctx.used_components.setdefault(task_id, Counter())
    cap = int(ctx.spec.get("max_per_component", 1))
    out = []
    for d in ctx.ordered(task_id, candidates):
        st = stratum(d)
        if st is None or left.get(st, 0) <= 0:
            continue
        comp = d.get("component") or d["id"]
        if used[comp] >= cap:
            continue
        case = make(d, st)
        if case is None:
            continue
        used[comp] += 1
        left[st] -= 1
        case.setdefault("strata", {})["stratum"] = st
        out.append(case)
        if all(v <= 0 for v in left.values()):
            break
    return out


# ------------------------------------------------------------------------------ prompts

def instruction_core(task: dict, ins_spec: dict, fill: dict | None = None) -> dict:
    if "text" in ins_spec:
        core, seed, heldout = ins_spec["text"], None, False
    else:
        seed = ins_spec["seed"]
        s = task["instructions"][seed]
        core, heldout = s["text"], bool(s.get("heldout"))
    if fill:
        core = core.format(**fill)
    if ins_spec.get("add"):
        core = core.rstrip() + " " + ins_spec["add"]
    return {"core": core, "seed": seed, "heldout": heldout}


def format_clause(cat: catmod.Catalogue, target_type: str, rendering: str, fill: dict | None = None) -> str:
    clause = cat.target_types()[target_type]["renderings"][rendering].get("format_clause") or ""
    if fill:
        for k, v in fill.items():
            clause = clause.replace("{" + k + "}", v)
    return clause


# input kinds of the silver tasks: (heading of the query, heading of the passages)
QUERY_INPUTS = {"query_items": ("Dotaz", "Pasáže"), "question_items": ("Otázka", "Pasáže"),
                "claim_items": ("Tvrzení", "Úryvky"), "query_text": ("Dotaz", None)}


def input_block(inp: dict, kind: str) -> str:
    if kind == "items":
        return "Úseky:\n" + "\n".join(f"[{k}] {v}" for k, v in inp["items"].items())
    if kind in QUERY_INPUTS:
        q, head = QUERY_INPUTS[kind]
        if head is None:
            return f"{q}: {inp['query']}\n\nText:\n{inp['text']}"
        return f"{q}: {inp['query']}\n\n{head}:\n" + "\n".join(f"[{k}] {v}" for k, v in inp["items"].items())
    return "Text:\n" + inp["text"]


def make_messages(instruction: dict, clause: str, block: str) -> list[dict]:
    head = instruction["core"] + ((" " + clause) if clause else "")
    return [{"role": "user", "content": f"{head}\n\n{block}"}]


# format clause placeholders used by the selected renderings
CLAUSE_FILL = {
    ("ordering", "id_sequence"): {"example": "C, A, B"},
    ("labels", "json"): {"json_shape": '{"kategorie": "..."}'},
    ("token_annotation", "word_slash"): {"field_name": "základní tvar", "example": "psy/pes"},
    ("token_annotation", "json_tokens"): {"json_keys": '"slovo" a "lemma"'},
    ("ranking", "id_list"): {"cutoff_clause": ""},
    ("spans", "inline_tags"): {"tag_examples": "<osoba>…</osoba>, <místo>…</místo> a podobně podle kategorie"},
    ("verdict", "verdict_with_evidence"): {"label_set": "podporováno, vyvráceno, nebo nedostatek informací"},
}
# placeholders that depend on the task, not only on the rendering
TASK_CLAUSE_FILL = {
    ("ext.ner", "span_list"): {"label_clause": " a před něj napiš kategorii a dvojtečku (např. „osoba: Karel Čapek“); "
                                               "pokud v textu žádná entita není, napiš „Žádné“"},
    ("ret.relevant_span_highlight", "span_list"): {"label_clause": ""},
}


def clause_fill(task_id: str, ttype: str, rendering: str) -> dict | None:
    f = {**CLAUSE_FILL.get((ttype, rendering), {}), **TASK_CLAUSE_FILL.get((task_id, rendering), {})}
    return f or None


def finish_case(ctx: Ctx, task: dict, tspec: dict, *, doc: dict | list[dict], inp: dict, target: dict,
                parameters: dict, strata: dict, slices: list[str], check: dict, input_kind: str = "text",
                ins_key: str | None = None, fill: dict | None = None,
                scoring: dict | None = None) -> dict:
    docs = doc if isinstance(doc, list) else [doc]
    ttype = task["canonical_target"]["type"]
    rep = tspec["representation"]
    ins_spec = tspec["instruction"][ins_key] if ins_key else tspec["instruction"]
    ins = instruction_core(task, ins_spec, fill)
    clause = format_clause(ctx.cat, ttype, rep, clause_fill(task["id"], ttype, rep))
    ins["format_clause"] = clause
    return {
        "task_id": task["id"], "family": catmod.PREFIXES[task["id"].split(".")[0]], "target_type": ttype,
        "representation": rep, "variant": "main", "base_case_id": None,
        "parameters": parameters, "slices": slices, "strata": strata,
        "documents": [doc_ref(d) for d in docs],     # (silver items carry refs already)
        "input": inp, "input_kind": input_kind, "target": target, "check": check,
        "instruction": ins, "messages": make_messages(ins, clause, input_block(inp, input_kind)),
        "max_output_tokens": None,              # set by output_budget() once the case is complete
        "scoring": scoring or {"approach": "reference"},
    }


# Output budgets are derived from the expected output in the case's own rendering. Measured on
# the bench-0.1 reference outputs, Czech text takes >= ~2.0 characters per token in the Qwen3.5
# and Gemma-4 tokenizers (JSON and markup about the same, single labels less but they are short);
# budgeting 1.2 characters per token plus 32 tokens leaves at least 1.6x headroom.
# `czech-bench check-budgets --tokenizer tokenizer.json` checks the budgets for a tokenizer.
CHARS_PER_TOKEN_BUDGET = 1.2
SUMMARY_BUDGET = 512


def _round16(n: float) -> int:
    return int(math.ceil(n / 16) * 16)


def output_budget(case: dict) -> int:
    """max_output_tokens for a non-reasoning run: generous for the expected output."""
    if case["scoring"]["approach"] == "judge":
        if case["task_id"] == "sum.abstractive":
            return SUMMARY_BUDGET
        hi = (case["scoring"].get("constraints") or {}).get("length_ratio", [1, 1.5])[1]
        return _round16(len(case["input"]["text"]) * hi / CHARS_PER_TOKEN_BUDGET + 32)
    ref = _round16(len(reference_output(case)) / CHARS_PER_TOKEN_BUDGET + 32)
    if case["scoring"]["approach"] == "silver":
        # a correct answer may differ from the silver one in length (more spans, a longer
        # answer or quotation): a span answer may list the whole text, the others get 256
        if case["target_type"] == "spans":
            return max(ref, _round16(len(case["input"]["text"]) / CHARS_PER_TOKEN_BUDGET + 32))
        return max(ref, 256)
    return ref


# ------------------------------------------------------------------------------ passages

def passage_lines(d: dict, rng_u: float, n_words: tuple[int, int]) -> str | None:
    """Consecutive lines (line breaks kept) with a word count in range."""
    lines = [x for x in d["text"].split("\n")]
    lines = [x.rstrip() for x in lines]
    w = window(lines, n_words, rng_u, "\n")
    if not w:
        return None
    p = "\n".join(lines[w[0]:w[1]]).strip()
    p = re.sub(r"\n{3,}", "\n\n", p)
    return p


def passage_paragraphs(d: dict, rng_u: float, n_words: tuple[int, int], single_line: bool = True) -> list[str] | None:
    """Consecutive paragraphs (blank-line separated; each a single line if single_line)."""
    pars = [p.strip() for p in paragraphs(d["text"])]
    w = window(pars, n_words, rng_u, "\n\n")
    if not w:
        return None
    out = pars[w[0]:w[1]]
    if single_line and any("\n" in p for p in out):
        return None
    return out


# ------------------------------------------------------------------------------ builders

def b_ocr_correct(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]
    shares = p["noise_shares"]
    levels = list(shares)

    def stratum(d):
        if d["source"] != "wikisource" or d["text_origin"] != "transcription":
            return None
        per = d.get("period")
        if per in ("pre1800", "1800-1849"):
            return "pre1850"
        return per if per in ("1850-1899", "1900-1944") else None

    def make(d, st):
        text = passage_lines(d, ctx.u(task["id"], d["id"], "start"), tuple(p["words"]))
        if not text or not looks_clean(text):
            return None
        x = ctx.u(task["id"], d["id"], "noise")
        level = levels[-1]
        for lv in levels:
            x -= shares[lv]
            if x < 0:
                level = lv
                break
        rng = ctx.rng(task["id"], d["id"], "corrupt")
        noisy = text if level == "clean" else corrupt.ocr_noise(text, corrupt.NOISE_LEVELS[level], rng)
        if level != "clean" and noisy == text:
            return None
        target = {"text": text, "edits": corrupt.word_edits(noisy, text)}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": noisy}, target=target,
                           parameters={"keep_line_breaks": True, "noise_level": level, "input_kind": "synthetic"},
                           strata=doc_strata(d, input_kind="synthetic_ocr", noise_level=level),
                           slices=doc_slices(d, synthetic_ocr=True), check={"source": noisy})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


CONTEMPORARY_CLEAN_SOURCES = {"wikipedia", "butlcc", "ud"}


def _contemporary_clean(d: dict) -> bool:
    """Edited contemporary text: Wikipedia, BUT-LCC news/web (not discussions), written UD."""
    if d.get("period") not in CONTEMPORARY or d["source"] not in CONTEMPORARY_CLEAN_SOURCES:
        return False
    if d["source"] == "butlcc" and ("discussion" in (d.get("meta") or {}).get("year_semantics", "")
                                    or d["text_origin"] != "born_digital"):
        return False
    return d["text_origin"] != "ocr" and d.get("genre") != "spoken"


def _historical_clean(d: dict) -> bool:
    return d["source"] == "wikisource" and d["text_origin"] == "transcription" and d.get("period") in HISTORICAL


def b_diacritics_restore(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]

    def stratum(d):
        if _contemporary_clean(d):
            return "contemporary"
        if _historical_clean(d):
            return "historical"
        return None

    def make(d, st):
        pars = passage_paragraphs(d, ctx.u(task["id"], d["id"], "start"), tuple(p["words"]))
        if not pars:
            return None
        text = "\n\n".join(pars)
        if not looks_clean(text):
            return None
        unchanged = ctx.u(task["id"], d["id"], "unchanged") < p["unchanged_share"]
        stripped = text if unchanged else strip_diacritics(text)
        if not unchanged and stripped == text:
            return None
        target = {"text": text, "edits": corrupt.word_edits(stripped, text)}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": stripped}, target=target,
                           parameters={"removal": "none" if unchanged else "full",
                                       "period": "historical" if st == "historical" else "contemporary"},
                           strata=doc_strata(d, input_kind="unchanged" if unchanged else "stripped"),
                           slices=doc_slices(d), check={"source": stripped})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def b_spelling_correct(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]
    vocab = ctx.vocab(p["vocab_min_count"])

    def make(d, st):
        pars = passage_paragraphs(d, ctx.u(task["id"], d["id"], "start"), tuple(p["words"]))
        if not pars:
            return None
        text = "\n\n".join(pars)
        if not looks_clean(text):
            return None
        rng = ctx.rng(task["id"], d["id"], "corrupt")
        clean = ctx.u(task["id"], d["id"], "clean") < p["clean_share"]
        n = 0 if clean else rng.randint(*p["errors"])
        noisy, inv = corrupt.spelling_errors(text, n, rng, vocab)
        if not clean and len(inv) < n:
            return None
        target = {"text": text, "edits": corrupt.word_edits(noisy, text)}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": noisy}, target=target,
                           parameters={"error_types": "all", "n_errors": len(inv)},
                           strata=doc_strata(d, input_kind="clean" if clean else "synthetic_errors",
                                             error_types=sorted({e["type"] for e in inv})),
                           slices=doc_slices(d), check={"source": noisy})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs,
                       lambda d: "contemporary" if _contemporary_clean(d) else None, make)


def b_whitespace_hyphenation(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]

    def stratum(d):
        if _contemporary_clean(d):
            return "contemporary"
        if _historical_clean(d):
            return "historical"
        return None

    def make(d, st):
        pars = passage_paragraphs(d, ctx.u(task["id"], d["id"], "start"), tuple(p["words"]))
        if not pars or len(pars) > 6:
            return None
        pars = [re.sub(r"\s+", " ", x) for x in pars]
        text = "\n\n".join(pars)
        if not looks_clean(text):
            return None
        rng = ctx.rng(task["id"], d["id"], "layout")
        unchanged = ctx.u(task["id"], d["id"], "unchanged") < p["unchanged_share"]
        if unchanged:
            noisy, width, nb = text, None, 0
        else:
            width = rng.randint(*p["width"])
            nb = rng.randint(*p["boundary_errors"])
            noisy = corrupt.reflow(pars, width, rng, nb)
            if "-\n" not in noisy:
                return None
        target = {"text": text, "edits": corrupt.word_edits(noisy, text)}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": noisy}, target=target,
                           parameters={"operations": "all", "keep_paragraphs": True},
                           strata=doc_strata(d, input_kind="unchanged" if unchanged else "reflowed",
                                             width=width, boundary_errors=nb),
                           slices=doc_slices(d), check={"source": noisy})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def _shuffle_ids(n: int, rng: random.Random) -> list[int]:
    """A permutation (presentation order -> original index) that is not the identity and keeps
    at most half of the items in place."""
    for _ in range(100):
        perm = list(range(n))
        rng.shuffle(perm)
        if perm != list(range(n)) and sum(a == b for a, b in zip(perm, range(n))) <= n // 2:
            return perm
    return list(reversed(range(n)))


def b_reorder(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]
    lo, hi = p["sentences"]
    wlo, whi = p["sentence_words"]

    def stratum(d):
        if _contemporary_clean(d) and d.get("genre") != "web":
            return "contemporary"
        if _historical_clean(d) and d.get("genre") in ("fiction", "nonfiction", "periodical", "news"):
            return "historical"
        return None

    def make(d, st):
        pars = [x.strip() for x in paragraphs(d["text"]) if "\n" not in x.strip()]
        rng = ctx.rng(task["id"], d["id"], "shuffle")
        cands = []
        for par in pars:
            sents = [s.strip() for s in split_sentences(par)]
            if lo <= len(sents) <= hi and all(wlo <= len(words(s)) <= whi and letter_ratio(s) >= 0.75 for s in sents) \
                    and looks_clean(par) and len(set(sents)) == len(sents):
                cands.append(sents)
        if not cands:
            return None
        sents = cands[int(ctx.u(task["id"], d["id"], "par") * len(cands))]
        perm = _shuffle_ids(len(sents), rng)          # perm[k] = original index shown at position k
        ids = LETTERS[:len(sents)]
        items = {ids[k]: sents[perm[k]] for k in range(len(sents))}
        order = [ids[perm.index(i)] for i in range(len(sents))]
        target = {"order": order, "items": items}
        return finish_case(ctx, task, tspec, doc=d, inp={"items": items}, target=target, input_kind="items",
                           parameters={"unit": "sentence", "n_items": len(sents), "id_style": "letters",
                                       "anchor_first": False},
                           strata=doc_strata(d, input_kind="sentences", n_items=len(sents)),
                           slices=doc_slices(d), check={"items": items})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


# --- UD

def read_conllu_sentences(path: Path) -> dict[str, dict]:
    """sent_id -> {text, tokens: [{form, lemma, upos}], mwt: bool}"""
    out, cur = {}, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id = "):
                cur = {"id": line.split("=", 1)[1].strip(), "text": None, "tokens": [], "mwt": False}
                out[cur["id"]] = cur
            elif line.startswith("# text = ") and cur is not None:
                cur["text"] = line.split("=", 1)[1].strip()
            elif line and not line.startswith("#") and cur is not None:
                cols = line.split("\t")
                if "-" in cols[0]:
                    cur["mwt"] = True
                elif "." not in cols[0]:
                    cur["tokens"].append({"form": cols[1], "lemma": cols[2], "upos": cols[3]})
    return out


def _one_word_per_token(anchored: list[dict], text: str) -> bool:
    """Every whitespace token of the text holds exactly one UD word (punctuation aside), so all
    renderings (lemmatized text, word/lemma pairs, JSON tokens) have the same evaluation units:
    "Praha," is one unit either way, "1990–2000" (three UD tokens) would not be."""
    from .parse import _is_punct
    for m in re.finditer(r"\S+", text):
        inside = [t for t in anchored if t["start"] >= m.start() and t["end"] <= m.end()
                  and t["upos"] != "PUNCT" and not _is_punct(t["form"])]
        if len(inside) != (0 if _is_punct(m.group()) else 1):
            return False
    return True


def b_lemmatize(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]
    cache: dict[Path, dict] = {}

    def stratum(d):
        if d["source"] != "ud" or d.get("genre") == "spoken" or not (d.get("meta") or {}).get("ud"):
            return None
        pg = period_group(d.get("period"))
        return pg if pg in ("contemporary", "1945-1989") else None

    def make(d, st):
        ud = d["meta"]["ud"]
        path = RAW_DIR / "ud" / ud["treebank"] / ud["file"]
        if path not in cache:
            cache[path] = read_conllu_sentences(path)
        sents = [cache[path].get(s) for s in ud["sent_ids"]]
        sents = [s for s in sents if s and s["text"]]
        rng = ctx.rng(task["id"], d["id"], "sent")
        starts = list(range(len(sents)))
        rng.shuffle(starts)
        for s0 in starts:
            n = rng.randint(*p["sentences"])
            chunk = sents[s0:s0 + n]
            if len(chunk) < n or any(s["mwt"] for s in chunk):
                continue
            nw = sum(1 for s in chunk for t in s["tokens"] if t["upos"] != "PUNCT")
            if not p["words"][0] <= nw <= p["words"][1]:
                continue
            text = " ".join(s["text"] for s in chunk)
            toks = [t for s in chunk for t in s["tokens"]]
            try:
                from czech_tasks.render import anchor_tokens
                anchored = anchor_tokens(toks, text)
            except ValueError:
                continue
            if not _one_word_per_token(anchored, text):
                continue
            if any(" " in t["lemma"] or not t["lemma"] or t["lemma"].startswith("&") for t in toks):
                continue                     # CAC placeholders (&cyear; for "#") and multiword lemmas
            if len(text.split()) != len(render("token_annotation", "lemmatized_text", {"tokens": toks}, text).split()):
                continue
            target = {"tokens": toks}
            return finish_case(ctx, task, tspec, doc=d, inp={"text": text}, target=target,
                               parameters={"mode": "all_words", "lemma_convention": "ud", "period": "contemporary"},
                               strata=doc_strata(d, input_kind="ud", treebank=ud["treebank"],
                                                 sent_ids=[s["id"] for s in chunk]),
                               slices=doc_slices(d), check={"source": text})
        return None
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def _language_period_ok(d: dict) -> bool:
    """Documents whose year dates the language of the text (cls.period_estimate notes)."""
    m = d.get("meta") or {}
    if d["source"] == "semant":
        # periodicals are first editions; before 1850 monographs too (reprints with modernized
        # spelling are a later phenomenon), which the sample needs for the oldest buckets
        first_edition = m.get("record_type") in ("periodicalitem", "periodicalvolume", "periodical") or \
            d.get("period") in ("pre1800", "1800-1849")
        return first_edition and "publication year" in (m.get("year_semantics") or "")
    if d["source"] == "psp":
        return True
    if d["source"] == "butlcc":
        return "news media" in (m.get("year_semantics") or "")
    if d["source"] == "wikipedia":
        return True
    return False


def b_period_estimate(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]
    labels = [PERIOD_LABELS[k] for k in PERIOD_ORDER]

    def stratum(d):
        if d.get("period") not in PERIOD_LABELS or not _language_period_ok(d):
            return None
        return d["period"]

    def make(d, st):
        u = ctx.u(task["id"], d["id"], "start")
        text = passage_lines(d, u, tuple(p["words"])) if d["text_origin"] == "ocr" else None
        if text is None:
            pars = passage_paragraphs(d, u, tuple(p["words"]), single_line=False)
            text = "\n\n".join(pars) if pars else None
        if not text or not looks_clean(text, 0.7):
            return None
        masked = mask_years(text)
        if has_year(masked):
            return None
        target = {"labels": [PERIOD_LABELS[st]], "label_set": labels}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": masked}, target=target,
                           parameters={"granularity": "period", "years_masked": True},
                           strata=doc_strata(d, input_kind=d["text_origin"]), slices=doc_slices(d),
                           check={"label_set": labels}, fill={"label_set": ", ".join(labels)})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def b_translate(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]

    def stratum(d):
        if d["source"] != "wmt" or "en" not in (d.get("variants") or {}):
            return None
        orig = (d.get("meta") or {}).get("original_language")
        return {"en": "en-cs", "cs": "cs-en"}.get(orig)

    def make(d, st):
        cs_lines = d["text"].split("\n")
        en_lines = d["variants"]["en"].split("\n")
        if len(cs_lines) != len(en_lines):
            return None
        src_lines, ref_lines = (en_lines, cs_lines) if st == "en-cs" else (cs_lines, en_lines)
        rng = ctx.rng(task["id"], d["id"], "lines")
        n = rng.randint(*p["lines"])
        if len(src_lines) < n:
            return None
        s0 = rng.randrange(0, len(src_lines) - n + 1)
        src = "\n".join(src_lines[s0:s0 + n]).strip()
        ref = "\n".join(ref_lines[s0:s0 + n]).strip()
        if not src or not ref or len(words(src)) < 20 or src.count("\n") != ref.count("\n"):
            return None
        target = {"text": ref}
        return finish_case(ctx, task, tspec, doc=d, inp={"text": src}, target=target, ins_key=st,
                           parameters={"direction": st, "style": "default", "preserve": ["structure"]},
                           strata=doc_strata(d, input_kind="wmt", direction=st, collection=d.get("collection")),
                           slices=["contemporary"], check={})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def b_summarize(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]

    def stratum(d):
        if d["source"] == "wikipedia":
            return "contemporary"
        if _historical_clean(d) and "\n\n" in d["text"]:
            return "historical"
        if d["source"] == "semant" and d.get("period") in HISTORICAL:
            return "ocr"
        return None

    def make(d, st):
        u = ctx.u(task["id"], d["id"], "start")
        if st == "ocr":
            text = passage_lines(d, u, tuple(p["words"]))
        else:
            pars = passage_paragraphs(d, u, tuple(p["words"]), single_line=False)
            text = "\n\n".join(pars) if pars else None
        if not text or not looks_clean(text, 0.7) or len(split_sentences(re.sub(r"\s+", " ", text))) < 6:
            return None
        return finish_case(ctx, task, tspec, doc=d, inp={"text": text}, target={"text": None},
                           parameters={"length": "3_sentences", "audience": "none", "language_of_summary": "cs"},
                           strata=doc_strata(d, input_kind=d["text_origin"]), slices=doc_slices(d), check={},
                           scoring={"approach": "judge", "judge": "summary_faithfulness",
                                    "constraints": {"sentences": p["sentences"], "language": "cs"}})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


def b_modernize(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    p = tspec["params"]

    def stratum(d):
        if not _historical_clean(d) or "\n\n" not in d["text"]:
            return None
        per = d.get("period")
        if per in ("pre1800", "1800-1849"):
            return "pre1850"
        return per if per in ("1850-1899", "1900-1944") else None

    def make(d, st):
        pars = passage_paragraphs(d, ctx.u(task["id"], d["id"], "start"), tuple(p["words"]))
        if not pars:
            return None
        text = "\n\n".join(pars)
        if not looks_clean(text):
            return None
        return finish_case(ctx, task, tspec, doc=d, inp={"text": text}, target={"text": None},
                           parameters={"degree": "light", "preserve": ["names", "numbers"]},
                           strata=doc_strata(d, input_kind="transcription"), slices=doc_slices(d), check={},
                           scoring={"approach": "judge", "judge": "modernization",
                                    "constraints": {"length_ratio": [0.7, 1.4], "numbers_kept": True}})
    return fill_quotas(ctx, task["id"], tspec["quotas"], ctx.docs, stratum, make)


SILVER_INPUT = {"ext.ner": "text", "ret.relevance_classify": "query_items", "ret.rerank": "query_items",
                "ret.relevant_span_highlight": "query_text", "ret.grounded_answer": "question_items",
                "sem.claim_verify": "claim_items"}


def silver_check(task_id: str, f: dict) -> dict:
    """check_output context of a silver case."""
    inp, t = f["input"], f["target"]
    if task_id == "ext.ner":
        return {"source": inp["text"], "label_set": t["label_set"]}
    if task_id == "ret.relevant_span_highlight":
        return {"source": inp["text"]}
    if task_id in ("ret.relevance_classify",):
        return {"items": inp["items"], "label_set": t["label_set"]}
    if task_id == "ret.rerank":                  # no cut-off: every candidate must be ranked
        return {"items": inp["items"], "n_selected": len(inp["items"])}
    if task_id == "ret.grounded_answer":
        return {"sources": inp["items"]}
    return {"sources": inp["items"], "label_set": t["label_set"], "evidence_required": ["podporováno", "vyvráceno"]}


def b_silver(ctx: Ctx, task: dict, tspec: dict) -> list[dict]:
    """Cases from frozen silver annotations (silver.py), in hash order per quota key."""
    from .silver import silver_dir
    path = silver_dir(ctx.spec["version"]) / "frozen.jsonl.gz"
    if ctx.silver is None:
        if not path.exists():
            raise FileNotFoundError(f"{path}: freeze the silver annotations first (czech-bench silver freeze)")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            ctx.silver = [json.loads(x) for x in f]
    key = tspec.get("quota_key", "stratum")
    left = dict(tspec["quotas"])
    out = []
    frozen = [f for f in ctx.silver if f["task_id"] == task["id"]]
    for f in sorted(frozen, key=lambda f: ctx.u(task["id"], "pick", f["item_id"])):
        k = f["stratum"] if key == "stratum" else f.get("kind")
        if left.get(k, 0) <= 0:
            continue
        left[k] -= 1
        tgt = dict(f["target"])
        if f.get("ignore"):
            tgt["ignore"] = f["ignore"]
        if f.get("ignore_spans"):
            tgt["ignore_spans"] = f["ignore_spans"]
        params = {k2: v for k2, v in {"kind": f.get("kind"), "n_items": len(f["input"].get("items") or {}) or None,
                                       "origin": f.get("candidate_origin") or f.get("passage_origin")}.items() if v}
        c = finish_case(ctx, task, tspec, doc=f["documents"], inp=f["input"], target=tgt,
                        input_kind=SILVER_INPUT[task["id"]], parameters=params,
                        strata={**f["strata"], "stratum_silver": f["stratum"]}, slices=f["slices"],
                        check=silver_check(task["id"], f),
                        scoring={"approach": "silver", "silver_item": f["item_id"], "annotation": f.get("annotation")})
        c["strata"]["stratum"] = k
        out.append(c)
    short = {k: v for k, v in left.items() if v > 0}
    if short:
        raise ValueError(f"{task['id']}: not enough frozen silver items for {short}")
    return out


BUILDERS = {
    "ocr_correct": b_ocr_correct, "diacritics_restore": b_diacritics_restore,
    "spelling_correct": b_spelling_correct, "whitespace_hyphenation": b_whitespace_hyphenation,
    "reorder": b_reorder, "lemmatize": b_lemmatize, "period_estimate": b_period_estimate,
    "translate": b_translate, "summarize": b_summarize, "modernize": b_modernize, "silver": b_silver,
}


# ------------------------------------------------------------------------------ format variants

def format_variant(ctx: Ctx, base: dict, rendering: str) -> dict:
    """The same canonical case in another rendering: same input, target and instruction core,
    the rendering's format clause (and input format)."""
    ttype = base["target_type"]
    heldout = {r.partition(".")[2] for r in ctx.cat.variation.get("heldout", {}).get("representations", [])
               if r.partition(".")[0] == ttype}
    v = json.loads(json.dumps(base))
    v["representation"] = rendering
    v["variant"] = "format"
    v["base_case_id"] = base["case_id"]
    v["case_id"] = f"{base['case_id']}@{rendering}"
    clause = format_clause(ctx.cat, ttype, rendering, clause_fill(base["task_id"], ttype, rendering))
    v["instruction"]["format_clause"] = clause
    v["messages"] = make_messages(v["instruction"], clause, input_block(v["input"], v["input_kind"]))
    v["slices"] = list(v["slices"]) + (["heldout_format"] if rendering in heldout else []) + ["format_robustness"]
    v["max_output_tokens"] = output_budget(v)
    return v


# ------------------------------------------------------------------------------ build

def rendering_applies(case: dict, rendering: str) -> bool:
    from czech_tasks.render import NotDetermined
    try:
        reference_output({**case, "representation": rendering})
    except NotDetermined:
        return False
    return True


def reference_output(case: dict) -> str | None:
    """The canonical target rendered in the case's rendering (the oracle answer)."""
    if case["scoring"]["approach"] == "judge":
        return None
    opts = {}
    if case["input_kind"] == "items" or case["input_kind"] in ("query_items",):
        opts["items"] = case["input"]["items"]
    if case["input_kind"] in ("question_items", "claim_items"):
        opts["sources"] = case["input"]["items"]
    if case["target_type"] == "token_annotation":
        opts["field"] = "lemma"
    return render(case["target_type"], case["representation"], case["target"], case["input"].get("text"), **opts)


def build_cases(spec: dict, docs: list[dict], cat: catmod.Catalogue | None = None,
                vocab_fn: Callable[[int], set[str]] | None = None) -> list[dict]:
    cat = cat or catmod.load()
    vocab_fn = vocab_fn or (lambda m: dataset_vocab(spec["dataset_version"], m))
    ctx = Ctx(spec, docs, cat, vocab_fn)
    out = []
    for task_id, tspec in spec["tasks"].items():
        task = cat.task(task_id)
        cases = BUILDERS[tspec["builder"]](ctx, task, tspec)
        cases.sort(key=lambda c: (c["strata"]["stratum"], c["documents"][0]["id"]))
        for i, c in enumerate(cases, 1):
            c["case_id"] = f"{task_id}/{i:04d}"
            c["benchmark_version"] = spec["version"]
            c["max_output_tokens"] = output_budget(c)
        out.extend(cases)
        fv = tspec.get("format_variants")
        if fv:
            # the first n cases (hash order) that every requested rendering can express losslessly
            base = [c for c in sorted(cases, key=lambda c: stable_unit(ctx.seed, task_id, "format", c["case_id"]))
                    if all(rendering_applies(c, r) for r in fv["representations"])][:fv["n"]]
            for b in sorted(base, key=lambda c: c["case_id"]):
                for r in fv["representations"]:
                    v = format_variant(ctx, b, r)
                    v["benchmark_version"] = spec["version"]
                    out.append(v)
    head = ["case_id", "benchmark_version", "task_id", "family", "target_type", "representation", "variant",
            "base_case_id"]
    return [{**{k: c[k] for k in head}, **{k: v for k, v in c.items() if k not in head}} for c in out]
