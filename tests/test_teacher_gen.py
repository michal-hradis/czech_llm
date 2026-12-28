"""Teacher-based canonical targets (#23): answer cleaning, anchoring, the retry ledger (valid,
rejected, truncated, failed, stale, resumed, raised attempt limit), multi-part jobs, derived
instances (generated queries -> relevance candidates, highlights), the rerank projection, and
rendering of the records in several formats without another teacher call. Mock teachers only."""

import json
import re
from pathlib import Path

import pytest

from czech_gen import units
from czech_gen.anchor import IdMap, anchor_located, anchor_mentions, occurrences
from czech_gen.answers import final_answer, parse_json, plain_text
from czech_gen.exclusions import Exclusions
from czech_gen.interfaces import Reject, TeacherGenerator
from czech_gen.pool import SourcePool
from czech_gen.render import applicable_renderings, check_rendered, render_target
from czech_gen.registry import GENERATORS
from czech_gen.run import Run
from czech_gen.sample import SpecError
from czech_gen.teacher_tasks import TranslateTeacher
from czech_gen.teacher import Ledger, resolve_settings
from czech_gen.validate import check_record
from czech_infer.config import load_config as load_endpoint
from czech_infer.store import request_sha256
from czech_tasks import catalogue as catmod

import gen_corpus

CAT = catmod.load()
MOCK_EP = str(Path(__file__).parent / "fixtures" / "gen" / "mock_teacher.yaml")
MOCK_FP = load_endpoint(MOCK_EP).fingerprint()


@pytest.fixture
def pool(tmp_path):
    excl = gen_corpus.write_dataset(tmp_path / "data")
    return SourcePool.from_dataset("vtest", Exclusions.load(excl), dataset_dir=tmp_path / "data" / "dataset")


def config(tasks: dict, **over) -> dict:
    cfg = {"name": "t23", "mode": "smoke", "dataset_version": "vtest", "splits": ["train"], "seed": 0,
           "teachers": {"mock": {"endpoint": MOCK_EP}}, "teacher": {"profile": "mock", "max_attempts": 3},
           "tasks": tasks}
    cfg.update(over)
    return cfg


NER = {"ext.ner": {"n": 3, "sampler": "generic_text", "generator": "ner_teacher", "length_words": [40, 160]}}


def _text_of(req: dict) -> str:
    content = req["messages"][1]["content"] if len(req["messages"]) > 1 else req["messages"][0]["content"]
    m = re.search(r"<<<\n(.*?)\n>>>", content, re.S)
    return m.group(1) if m else ""


class Mock:
    """A teacher: `respond(request, attempt) -> output | (status, output)`; records the calls."""

    def __init__(self, respond, model="mock-teacher", fingerprint=None):
        self.respond = respond
        self.calls = []
        self.model, self.fingerprint = model, fingerprint or MOCK_FP

    def __call__(self, profile, reqs):
        out = {}
        for r in reqs:
            self.calls.append(r)
            attempt = int(r["id"].rsplit("~a", 1)[1]) if "~a" in r["id"] else 1
            res = self.respond(r, attempt)
            status, output = res if isinstance(res, tuple) else ("ok", res)
            out[r["id"]] = {"id": r["id"], "status": status, "output": output,
                            "finish_reason": "length" if status == "truncated" else "stop",
                            "error": "HTTP 500" if status == "failed" else None,
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
                            "model": self.model, "provider": "mock", "config_fingerprint": self.fingerprint,
                            "response_model": "mock-teacher", "request_sha256": request_sha256(r)}
        return out


def numbered_sentences(block: str) -> list[str]:
    """The sentences of a numbered text block ("[1] ...\n[2] ..."); a sentence may span lines."""
    parts = re.split(r"(?m)^\[(\d+)\] ", block)
    return [parts[i + 1] for i in range(1, len(parts), 2)]


NAMES = (("Josef Novák", "osoba"), ("Karel Dvořák", "osoba"), ("U Zlatého lva", "místo"))


def ner_answer(block: str) -> str:
    """Every occurrence of the known names, located by sentence (and occurrence when repeated)."""
    ents = []
    for k, sent in enumerate(numbered_sentences(block), 1):
        for t, typ in NAMES:
            n = len(occurrences(sent, t))
            ents += [{"text": t, "typ": typ, "sentence": k, **({"occurrence": j} if n > 1 else {})}
                     for j in range(1, n + 1)]
    return json.dumps({"entities": ents}, ensure_ascii=False)


# ----------------------------------------------------------------------------- answers, anchoring

def test_answer_cleaning():
    assert final_answer("<think>hmm</think>\n\nVýsledek") == "Výsledek"
    assert final_answer("úvaha...</think>Výsledek") == "Výsledek"
    with pytest.raises(Reject, match="reasoning"):
        final_answer("<think>still thinking")
    assert final_answer("```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert parse_json('{"a": 1}') == ({"a": 1}, [])
    v, notes = parse_json('Here is the JSON:\n{"a": [1, 2]}\nHope it helps.')
    assert v == {"a": [1, 2]} and notes
    with pytest.raises(Reject, match="more than one"):
        parse_json('{"a": 1} {"b": 2}')
    with pytest.raises(Reject, match="not valid JSON"):
        parse_json("no json here")
    # an escape that decodes to a lone surrogate (seen in production, #9) is malformed, not a crash
    with pytest.raises(Reject, match="Unicode"):
        parse_json('{"event": "ředitele \\uD8b4\\uD834ofěňské akademie"}')
    with pytest.raises(Reject, match="Unicode"):
        parse_json('Výsledek: ["\\udc00"]', list)
    assert parse_json('{"e": "\\ud83d\\ude00"}') == ({"e": "😀"}, [])   # a proper pair is text
    assert plain_text("Shrnutí: Obec opravila most.") == ("Obec opravila most.", ["label 'Shrnutí' removed"])
    for bad in ("Here is the summary: Obec opravila most.", "Obec opravila most.\n\nPoznámka: zkráceno.",
                "## Shrnutí\nObec opravila most.", "- bod jedna\n- bod dva"):
        with pytest.raises(Reject):
            plain_text(bad)
    with pytest.raises(Reject, match="one paragraph"):
        plain_text("Řádek.\nDruhý.", allow_lines=False)


def test_anchoring_and_id_maps():
    src = "Novák a Nováková šli do Prahy. Univerzita Karlova v Praze. V Praze pršelo."
    assert occurrences(src, "Novák") == [(0, 5)]
    spans = anchor_mentions(src, [("Univerzita Karlova v Praze", "organizace"), ("Praze", "místo")])
    assert [(s["text"], s["label"]) for s in spans] == [("Univerzita Karlova v Praze", "organizace"), ("Praze", "místo")]
    assert all(src[s["start"]:s["end"]] == s["text"] for s in spans)
    nested = anchor_mentions(src, [("Univerzita Karlova v Praze", "organizace"), ("Praze", "místo")], allow_nested=True)
    assert len(nested) == 3
    with pytest.raises(Reject, match="different types"):
        anchor_mentions(src, [("Praze", "místo"), ("Praze", "organizace")])
    with pytest.raises(Reject, match="not found verbatim"):
        anchor_mentions(src, [("Praha", "místo")])
    with pytest.raises(Reject, match="overlap"):
        anchor_mentions("abc def ghi", [("abc def", None), ("def ghi", None)])
    m = IdMap(["kx", "ky", "kz"])
    assert m.shown("ky") == "2" and m.canonical([3, "[1]"]) == ["kz", "kx"]
    with pytest.raises(Reject, match="unknown item id"):
        m.canonical([4])
    with pytest.raises(Reject, match="more than once"):
        m.canonical([1, 1])


def test_teacher_settings_resolution():
    cfg = config({}, teachers={"a": {"endpoint": "x"}, "b": {"endpoint": "y"}}, teacher={"profile": "a"},
                 families={"ret": {"profile": "b", "max_attempts": 5}})
    assert resolve_settings(cfg, "ext.ner", {})["profile"] == "a"
    s = resolve_settings(cfg, "ret.rerank", {"teacher": {"max_output_tokens": 50}})
    assert s["profile"] == "b" and s["max_attempts"] == 5 and s["max_output_tokens"] == 50
    with pytest.raises(ValueError, match="unknown teacher profile"):
        resolve_settings(cfg, "ext.ner", {"teacher": "zzz"})
    with pytest.raises(ValueError, match="unknown teacher settings"):
        resolve_settings(cfg, "ext.ner", {"teacher": {"temprature": 1}})


# ----------------------------------------------------------------------------- the retry ledger

def test_valid_rejected_retry_and_exhausted(pool, tmp_path):
    run = Run(config(NER), pool, CAT)
    out = tmp_path / "run"
    insts_by_attempts = {}

    def respond(req, attempt):
        text = _text_of(req)
        iid = req["id"].split("~")[0]
        kind = insts_by_attempts.setdefault(iid, len(insts_by_attempts) % 3)
        if kind == 0:                                     # valid at once
            return ner_answer(text)
        if kind == 1:                                     # not verbatim first, corrected after feedback
            return ner_answer(text) if attempt > 1 else json.dumps({"entities": [{"text": "Josefa Nováka", "typ": "osoba", "sentence": 1}]})
        return "<think>thinking</think>not json"          # never valid
    mock = Mock(respond)
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    status = sorted(r["validation"]["status"] for r in recs)
    assert status == ["accepted", "accepted", "rejected"]
    assert rep["progress"]["ext.ner"] == {"accepted": 2, "rejected": 1}
    by = {r["validation"]["status"]: r for r in recs}
    rejected = next(r for r in recs if r["validation"]["status"] == "rejected")
    assert rejected["generation"]["attempts"] == 3 and "after 3 attempts" in rejected["validation"]["problems"][0]
    retried = [r for r in recs if r["generation"]["attempts"] == 2]
    assert len(retried) == 1 and retried[0]["validation"]["status"] == "accepted"
    fb = next(c for c in mock.calls if c["id"] == retried[0]["instance_id"] + "~a2")
    assert fb["messages"][-2]["content"].startswith('{"entities"') and "not found verbatim" in fb["messages"][-1]["content"]
    acc = by["accepted"]
    text = acc["input"]["text"]
    assert all(text[s["start"]:s["end"]] == s["text"] for s in acc["target"]["spans"])
    for s in acc["target"]["spans"]:                       # every occurrence is anchored
        assert len([x for x in acc["target"]["spans"] if x["text"] == s["text"]]) == text.count(s["text"])
    assert acc["generation"]["usage"]["cost"] > 0 and acc["generation"]["teacher_profile"] == "mock"
    # the ledger keeps final answers only, never the reasoning
    ledger = (out / "teacher" / "ledger.jsonl").read_text()
    assert "thinking" not in ledger
    # nothing left: a second run sends nothing
    with run.open(out, "again") as st:
        assert run.teacher_run(st, out / "teacher", send=mock)["rounds"] == []
        # every stored record passes the common validation
        for r in st.records().values():
            assert check_record(r, pool, CAT, run.generators["ext.ner"], run.expected_provenance()) == [] or \
                r["validation"]["status"] == "rejected"


@pytest.mark.parametrize("retry_temperature", [None, 0])
def test_retry_after_rejection_is_sampled_and_recorded(pool, tmp_path, retry_temperature):
    """#66: at temperature 0 a retry repeated the rejected answer byte for byte; a retry after a
    rejection samples (retry_temperature, seed = attempt), the first attempt is unchanged, and the
    sampling is in the ledger and the record. retry_temperature: 0 keeps greedy retries."""
    over = {} if retry_temperature is None else {"teacher": {"profile": "mock", "max_attempts": 3,
                                                             "retry_temperature": retry_temperature}}
    run = Run(config({"ext.ner": dict(NER["ext.ner"], n=1)}, **over), pool, CAT)
    out = tmp_path / "run"

    def respond(req, attempt):
        if attempt < 3:
            return json.dumps({"entities": [{"text": "Josefa Nováka", "typ": "osoba", "sentence": 1}]})
        return ner_answer(_text_of(req))
    mock = Mock(respond)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        rec = next(iter(st.records().values()))
    first, second, third = sorted(mock.calls, key=lambda c: c["id"])
    assert rec["validation"]["status"] == "accepted" and rec["generation"]["attempts"] == 3
    assert "seed" not in first and first["temperature"] == 0.0
    ledger = [json.loads(x) for x in (out / "teacher" / "ledger.jsonl").read_text().splitlines()]
    attempts = [e for e in ledger if e["type"] == "attempt"]
    if retry_temperature == 0:
        assert all("seed" not in c and c["temperature"] == 0.0 for c in (second, third))
        assert "retry_sampling" not in rec["generation"] and not any("sampling" in e for e in attempts)
        return
    assert (second["temperature"], second["seed"]) == (0.5, 2) and (third["temperature"], third["seed"]) == (0.5, 3)
    assert "not found verbatim" in second["messages"][-1]["content"]          # the reason is still stated
    assert [e.get("sampling") for e in attempts] == [None, {"temperature": 0.5, "seed": 2},
                                                     {"temperature": 0.5, "seed": 3}]
    assert rec["generation"]["retry_sampling"] == [{"part": "main", "attempt": 2, "temperature": 0.5, "seed": 2},
                                                   {"part": "main", "attempt": 3, "temperature": 0.5, "seed": 3}]


def test_truncated_failed_stale_and_resume(pool, tmp_path):
    run = Run(config(NER), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        first = run.teacher_requests(st, out / "req")["ext.ner"]
        reqs = [json.loads(x) for x in Path(first["file"]).read_text().splitlines()]
    assert len(reqs) == 3
    # the session stops here; a new one re-issues the outstanding attempts unchanged
    with run.open(out, "resume") as st:
        again = run.teacher_requests(st, out / "req")["ext.ner"]
        assert [json.loads(x) for x in Path(again["file"]).read_text().splitlines()] == reqs
        mock = Mock(lambda r, a: ner_answer(_text_of(r)))
        good = mock("mock", reqs[:1])
        trunc = {reqs[1]["id"]: {**Mock(lambda r, a: ("truncated", '{"entities": ['))("mock", [reqs[1]])[reqs[1]["id"]]}}
        failed = Mock(lambda r, a: ("failed", None))("mock", [reqs[2]])
        stale = Mock(lambda r, a: ner_answer(_text_of(r)))("mock", [dict(reqs[2], temperature=0.7)])
        rep = run.teacher_collect(st, {**good, **trunc, **stale})
        assert rep["ext.ner"] == {"answer:ok": 1, "answer:truncated": 1, "stale": 1, "accepted": 1}
        rep = run.teacher_collect(st, failed)
        assert rep["ext.ner"] == {"answer:failed": 1}
        nxt = run.teacher_requests(st, out / "req")["ext.ner"]
        retry = {json.loads(x)["id"]: json.loads(x) for x in Path(nxt["file"]).read_text().splitlines()}
        assert set(retry) == {reqs[1]["id"] + "~a2", reqs[2]["id"] + "~a2"}
        assert retry[reqs[1]["id"] + "~a2"]["max_output_tokens"] == 2 * reqs[1]["max_output_tokens"]
        assert retry[reqs[2]["id"] + "~a2"]["messages"] == reqs[2]["messages"]     # resent unchanged
        run.teacher_collect(st, Mock(lambda r, a: ner_answer(_text_of(r)))("mock", list(retry.values())))
        assert sorted(r["validation"]["status"] for r in st.records().values()) == ["accepted"] * 3
        assert run.teacher_requests(st, out / "req")["ext.ner"]["requests"] == 0


def test_raising_max_attempts_resumes_rejected_jobs(pool, tmp_path):
    out = tmp_path / "run"
    bad = Mock(lambda r, a: '{"entities": "none"}')
    run1 = Run(config(NER, teacher={"profile": "mock", "max_attempts": 1}), pool, CAT)
    with run1.open(out, "s") as st:
        run1.sample(st)
        run1.teacher_run(st, out / "teacher", send=bad)
        assert {r["validation"]["status"] for r in st.records().values()} == {"rejected"}
    run2 = Run(config(NER, teacher={"profile": "mock", "max_attempts": 2}), pool, CAT)
    with run2.open(out, "more") as st:
        run2.teacher_run(st, out / "teacher", send=Mock(lambda r, a: ner_answer(_text_of(r))))
        recs = st.records()
        assert {r["validation"]["status"] for r in recs.values()} == {"accepted"} and len(recs) == 3
        assert all(r["attempt"] == 2 and r["generation"]["attempts"] == 2 for r in recs.values())


def test_unhonoured_parameters_are_refused(pool):
    refused = [
        ("tr.translate", {"generator": "translate", "parameters": {"direction": {"choice": {"cs-en": 1, "en-cs": 1}}}}),
        ("tr.translate", {"generator": "translate"}),                       # no direction at all
        ("sum.abstractive", {"generator": "summary"}),                      # no length
        ("hist.modernize", {"generator": "modernize", "parameters": {"preserve": "quotations"}}),
        ("ret.relevant_span_highlight", {"generator": "highlight_teacher", "parameters": {"granularity": "clause"}}),
        ("ret.relevance_classify", {"generator": "relevance_grades", "parameters": {"criteria": "user_defined"}}),
        ("ext.ner", {"generator": "ner_teacher", "parameters": {"label_set": "subset"}}),   # needs ner_passage
    ]
    for tid, spec in refused:
        with pytest.raises(SpecError, match=tid):
            Run(config({tid: {"n": 1, "sampler": "generic_text", **spec}}), pool, CAT)


def test_skipped_without_a_request(pool, tmp_path):
    class AnyDirection(TranslateTeacher):       # the run refuses X -> cs; the generator still skips it
        SUPPORTED = {}
    tasks = {"tr.translate": {"n": 2, "sampler": "generic_text", "generator": "translate", "length_words": [20, 200],
                              "parameters": {"direction": "en-cs"}}}
    run = Run(config(tasks), pool, CAT, generators={**GENERATORS, "translate": AnyDirection})
    out = tmp_path / "run"
    mock = Mock(lambda r, a: "x")
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = list(st.records().values())
    assert mock.calls == [] and len(recs) == 2 and all(r["validation"]["status"] == "skipped" for r in recs)
    assert "only from Czech" in recs[0]["validation"]["problems"][0]


# ----------------------------------------------------------------------------- text tasks

def _first_sentence(text: str) -> str:
    return re.split(r"(?<=\.)\s", text.strip())[0]


def text_teacher(req, attempt):
    content = req["messages"][1]["content"]
    text = _text_of(req)
    if content.startswith("Summarize"):
        return _first_sentence(text)
    if content.startswith("Rewrite the historical"):
        return text.replace("Dne ", "Dne  ".strip() + " ", 1).replace(" a ", " i ", 1) if " a " in text else text + " Tak."
    if content.startswith("Translate the Czech text below into English"):
        return "\n\n".join(" ".join("The council of the village met and it was decided that the road is repaired."
                                    for _ in re.split(r"(?<=\.)\s", par)) for par in text.split("\n\n"))
    raise AssertionError(content[:80])


def test_text_tasks_and_renderings(pool, tmp_path):
    tasks = {"sum.abstractive": {"n": 2, "sampler": "generic_text", "generator": "summary", "length_words": [80, 200],
                                 "parameters": {"length": "one_sentence"}},
             "hist.modernize": {"n": 2, "sampler": "generic_text", "generator": "modernize", "length_words": [30, 200]},
             "tr.translate": {"n": 2, "sampler": "generic_text", "generator": "translate", "length_words": [20, 200],
                              "parameters": {"direction": "cs-en"}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", send=Mock(text_teacher))
        recs = list(st.records().values())
    assert rep["progress"] == {t: {"accepted": 2} for t in tasks}, rep
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        # several renderings of one record, no teacher call
        rends = [k for k, v in applicable_renderings(r, CAT).items() if v is None]
        assert len(rends) >= 2
        for k in rends:
            assert check_rendered(r, render_target(r, k, CAT), k, CAT) == []


def test_text_checks_and_diagnostics(pool, tmp_path):
    """Explicit, measurable requests are gates (sentence count, preserve=structure); semantic proxies
    (language id, numbers, length ratio) are diagnostic notes, not rejections (review of #26)."""
    tasks = {"sum.abstractive": {"n": 1, "sampler": "generic_text", "generator": "summary", "length_words": [80, 200],
                                 "parameters": {"length": "one_sentence"}},
             "tr.translate": {"n": 1, "sampler": "generic_text", "generator": "translate", "length_words": [20, 200],
                              "parameters": {"direction": "cs-de"}},
             "hist.modernize": {"n": 1, "sampler": "generic_text", "generator": "modernize",
                                "length_words": [30, 200]}}
    run = Run(config(tasks, teacher={"profile": "mock", "max_attempts": 1}), pool, CAT)
    out = tmp_path / "run"

    def respond(req, a):
        c = req["messages"][1]["content"]
        if c.startswith("Summarize"):
            return "Obec opravila 12 mostů. Pak slavila."           # two sentences, a number not in the text
        if c.startswith("Rewrite the historical"):
            return _text_of(req)                                    # unchanged: valid
        return "The village repaired the road."                    # not German by language id, much shorter
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        recs = {r["task_id"]: r for r in st.records().values()}
    s = recs["sum.abstractive"]
    assert s["validation"]["status"] == "rejected" and "2 sentences" in " ".join(s["validation"]["problems"])
    assert "numbers" not in " ".join(s["validation"]["problems"])
    assert s["validation"]["candidate"] == {"text": "Obec opravila 12 mostů. Pak slavila."}
    t = recs["tr.translate"]
    assert t["validation"]["status"] == "accepted", t["validation"]
    notes = " ".join(t["generation"]["notes"])
    assert "language id en, expected de" in notes and "length ratio" in notes
    m = recs["hist.modernize"]
    assert m["validation"]["status"] == "accepted" and "unchanged" in m["generation"]["notes"]


def test_requested_structure_is_a_gate(pool, tmp_path):
    """preserve=structure is asked for in the prompt and checked; without it, neither."""
    for preserve, status in ((["structure"], "rejected"), (["names"], "accepted")):
        tasks = {"tr.translate": {"n": 1, "sampler": "generic_text", "generator": "translate",
                                  "length_words": [20, 200],
                                  "parameters": {"direction": "cs-en", "preserve": preserve}}}
        run = Run(config(tasks, teacher={"profile": "mock", "max_attempts": 1}), pool, CAT)
        out = tmp_path / preserve[0]
        # one paragraph more than the source has, whatever it is
        mock = Mock(lambda req, a: "\n\n".join(["The village met."] * (len(_text_of(req).split("\n\n")) + 1)))
        with run.open(out, "s") as st:
            run.sample(st)
            run.teacher_run(st, out / "teacher", send=mock)
            (rec,) = st.records().values()
        assert rec["validation"]["status"] == status, rec["validation"]
        asked = "same paragraphs and line breaks" in mock.calls[0]["messages"][1]["content"]
        assert asked == (preserve == ["structure"])
        if status == "rejected":
            assert "paragraphs" in " ".join(rec["validation"]["problems"])


def test_rewrites_and_translations_are_kept_as_given():
    """A faithful rendering of the source can look like a label or a comment (review of #26):
    only unambiguous wrappers are removed from a rewrite or translation."""
    from czech_gen.answers import plain_text
    src = "Zde je návod k použití přístroje."
    assert plain_text("Here is a guide to using the device.", source=src) == \
        ("Here is a guide to using the device.", [])
    src = "Znění: obec byla založena roku 1250."
    assert plain_text("Text: The village was founded in 1250.", source=src)[0] == \
        "Text: The village was founded in 1250."
    assert plain_text("Poznámka: x\n\n- a\n- b", source="Poznámka: x\n\n- a\n- b")[0] == "Poznámka: x\n\n- a\n- b"
    assert plain_text("<think>hm</think>```\nThe text.\n```", source="Text.")[0] == "The text."
    # new text (a summary) is still cleaned
    assert plain_text("Shrnutí: Obec byla založena.")[0] == "Obec byla založena."
    with pytest.raises(Reject, match="comment"):
        plain_text("Here is the summary: obec byla založena.")


# ----------------------------------------------------------------------------- retrieval chain

RET = {"ret.query_generate": {"n": 6, "sampler": "generic_text", "generator": "query_teacher", "length_words": [50, 150],
                              "parameters": {"n_queries": 2, "style": "question"}},
       "ret.relevance_classify": {"n": 4, "from_task": "ret.query_generate", "sampler": "relevance_candidates",
                                  "generator": "relevance_grades", "length_words": [15, 150], "n_candidates": [3, 4]},
       "ret.rerank": {"n": 4, "from_task": "ret.relevance_classify", "sampler": "rerank_from_relevance",
                      "generator": "rank_from_grades"},
       "ret.relevant_span_highlight": {"n": 3, "from_task": "ret.query_generate", "sampler": "highlight_from_query",
                                       "generator": "highlight_teacher", "length_words": [50, 500]}}


class RetrievalTeacher:
    def __init__(self, bad_grade_for=None):
        self.answers = {}                                   # query -> answer sentence
        self.bad = bad_grade_for

    def __call__(self, req, attempt):
        c = req["messages"][1]["content"]
        if "realistic search" in c:
            sent = _first_sentence(_text_of(req))
            qs = [f"Co uvádí zpráva číslo {k} o události {len(self.answers)}?" for k in (1, 2)]
            for q in qs:
                self.answers[q] = sent
            return json.dumps({"queries": [{"query": q, "evidence": [sent]} for q in qs]}, ensure_ascii=False)
        q = re.search(r"QUERY: (.*)", c).group(1)
        if "Grade how relevant" in c:
            rel = self.answers[q] in _text_of(req) and q != self.bad
            return json.dumps({"label": "relevantní" if rel else "nerelevantní", "reason": "x"}, ensure_ascii=False)
        if "List the numbers" in c:
            nums = [int(n) for n, s in re.findall(r"^\[(\d+)\] (.*)$", c, re.M) if s == self.answers[q]]
            return json.dumps({"relevant": nums})                 # empty for a passage without the answer
        raise AssertionError(c[:60])


def test_retrieval_chain_derived_instances_and_projection(pool, tmp_path):
    run = Run(config(RET), pool, CAT)
    out = tmp_path / "run"
    teacher = RetrievalTeacher()
    mock = Mock(teacher)
    with run.open(out, "s") as st:
        rep = run.sample(st)                              # no upstream records yet
        assert rep["ret.relevance_classify"]["sampled"] == {"all": 0}
        run.teacher_run(st, out / "teacher", send=mock)
        rep = run.sample(st)                              # now from the accepted queries
        assert rep["ret.relevance_classify"]["new"] == 4 and rep["ret.relevant_span_highlight"]["new"] == 3
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)                                    # rerank instances from the graded records
        run.generate(st)
        recs = list(st.records().values())
    by_task = {}
    for r in recs:
        by_task.setdefault(r["task_id"], []).append(r)
    assert {t: sorted({r["validation"]["status"] for r in rs}) for t, rs in by_task.items()} == \
        {t: ["accepted"] for t in RET}, {t: [r["validation"] for r in rs if r["validation"]["status"] != "accepted"] for t, rs in by_task.items()}
    rel = by_task["ret.relevance_classify"][0]
    grade_calls = [c for c in mock.calls if c["id"].startswith(rel["instance_id"] + "#c:")]
    assert len(grade_calls) == len(rel["input"]["candidates"]) == len(rel["target"]["per_item"])
    assert rel["derived"][0]["kind"] == "generated" and rel["derived"][0]["model"] == "mock-teacher"
    assert set(rel["generation"]["requests"]) == {f"c:{k}" for k in rel["input"]["candidates"]}
    for r in recs:
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == [], r["task_id"]
        for k, why in applicable_renderings(r, CAT).items():
            if why is None:
                assert check_rendered(r, render_target(r, k, CAT), k, CAT) == []
    rr = by_task["ret.rerank"][0]
    up = next(r for r in recs if r["record_id"] == rr["strata"]["from_record"])
    assert rr["target"]["grades"] == {k: 2 if v == ["relevantní"] else 0 for k, v in up["target"]["per_item"].items()}
    assert rr["generation"]["method"] == "deterministic"
    assert not [c for c in mock.calls if "ret.rerank/" in c["id"]]        # no teacher call for the projection
    hl = by_task["ret.relevant_span_highlight"][0]
    assert all(hl["input"]["text"][s["start"]:s["end"]] == s["text"] for s in hl["target"]["spans"])
    # the projection names the graded record and the teacher that graded it
    assert rr["generation"]["upstream"]["record_id"] == up["record_id"]
    assert rr["generation"]["upstream"]["model"] == "mock-teacher"
    assert rr["generation"]["upstream"]["config_fingerprint"] == MOCK_FP


def test_rerank_with_a_cutoff(pool, tmp_path):
    """#136: a configured cutoff of the rerank projection (listwise only): relevant_only keeps the
    candidates graded >= 1, top_k the k best with k at a grade boundary (else no cutoff)."""
    from czech_gen.teacher_tasks import rerank_problems, top_k_values
    tasks = {**RET, "ret.rerank": {**RET["ret.rerank"],
                                   "parameters": {"cutoff": {"choice": {"relevant_only": 1, "top_k": 1}}}}}
    tasks.pop("ret.relevant_span_highlight")
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    mock = Mock(RetrievalTeacher())
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        run.sample(st)
        run.generate(st)
        recs = [r for r in st.records().values() if r["task_id"] == "ret.rerank"]
    assert recs and {r["validation"]["status"] for r in recs} == {"accepted"}
    for r in recs:
        p, t = r["parameters"], r["target"]
        assert rerank_problems(r, t) == []
        if p["cutoff"] == "relevant_only":
            assert t["ranked"] == [c for c in t["ranked"] if t["grades"][c] >= 1]
        elif p["cutoff"] == "top_k":
            assert p["k"] in top_k_values(t["grades"]) and len(t["ranked"]) == p["k"] == t["cutoff"]
        else:                                     # top_k without a grade boundary
            assert not top_k_values(t["grades"]) and len(t["ranked"]) == len(r["input"]["candidates"])


def test_positive_graded_irrelevant_is_the_teachers_call(pool, tmp_path):
    """A positive by construction is a sampling device, not proof: the teacher's grade stands,
    with a diagnostic note."""
    tasks = {k: RET[k] for k in ("ret.query_generate", "ret.relevance_classify")}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    teacher = RetrievalTeacher()
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
        run.sample(st)
        inst = next(i for i in st.instances() if i["task_id"] == "ret.relevance_classify")
        teacher.bad = inst["input"]["query"]
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
        rec = next(r for r in st.records().values() if r["instance_id"] == inst["instance_id"])
    assert rec["validation"]["status"] == "accepted"
    assert set(map(tuple, rec["target"]["per_item"].values())) == {("nerelevantní",)}
    assert any("graded 'nerelevantní'" in n for n in rec["generation"]["notes"])


def test_natural_queries_and_several_evidence_quotes(pool, tmp_path):
    """No universal length, punctuation or n-gram rules for lexical_overlap=allowed: a surname, an
    exact phrase of the passage, a question without '?'; evidence may be several quotes."""
    tasks = {"ret.query_generate": {"n": 1, "sampler": "generic_text", "generator": "query_teacher",
                                    "length_words": [50, 150], "parameters": {"n_queries": 3, "style": "mixed"}}}
    run = Run(config(tasks, teacher={"profile": "mock", "max_attempts": 1}), pool, CAT)
    out = tmp_path / "run"

    def respond(req, a):
        text = _text_of(req)
        ws = text.split()
        sents = re.split(r"(?<=[.!?])\s+", text)
        return json.dumps({"queries": [
            {"query": ws[0], "evidence": [sents[0]], "style": "keywords"},
            {"query": " ".join(ws[:6]), "evidence": [sents[0], sents[-1]], "style": "keywords"},
            {"query": "kdy se to stalo", "evidence": [" ".join(ws[1:4])], "style": "question"}]},
                          ensure_ascii=False)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        (rec,) = st.records().values()
    assert rec["validation"]["status"] == "accepted", rec["validation"]
    assert len(rec["target"]["items"]) == 3
    # the style of a mixed query is the teacher's, not guessed from punctuation
    from czech_gen.teacher_tasks import query_style
    assert query_style(rec, "kdy se to stalo") == "question"
    assert rec["target"]["styles"] == ["keywords", "keywords", "question"]


def test_query_style_comes_from_the_query_record(pool, tmp_path):
    """Relevance items take the query style of the upstream record (a question without '?' stays a
    question); a configured style keeps only queries of that style."""
    up = {**RET["ret.query_generate"], "parameters": {"n_queries": 2, "style": "question"}}
    tasks = {"ret.query_generate": up,
             "ret.relevance_classify": {**RET["ret.relevance_classify"], "parameters": {"query_style": "question"}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    teacher = RetrievalTeacher()

    def respond(req, attempt):          # questions without a question mark
        o = teacher(req, attempt)
        return o.replace("?", "") if "realistic search" in req["messages"][1]["content"] else o
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        rep = run.sample(st)
        insts = [i for i in st.instances() if i["task_id"] == "ret.relevance_classify"]
    assert insts, rep["ret.relevance_classify"]
    assert all(i["parameters"]["query_style"] == "question" and not i["input"]["query"].endswith("?")
               for i in insts)
    with pytest.raises(Reject, match="style"):           # mixed: the teacher must say which
        from czech_gen.teacher_tasks import QueryTeacher
        QueryTeacher(None).parse({"parameters": {"n_queries": 1, "style": "mixed"}, "input": {"text": "Obec."}},
                                 json.dumps({"queries": [{"query": "obec", "evidence": ["Obec."]}]}))


def test_highlight_negatives_and_empty_answers(pool, tmp_path):
    tasks = {"ret.query_generate": RET["ret.query_generate"],
             "ret.relevant_span_highlight": {**RET["ret.relevant_span_highlight"], "n": 4, "negative_share": 1.0,
                                             "parameters": {"max_spans": "one"}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    teacher = RetrievalTeacher()

    def respond(req, attempt):          # the teacher finds nothing relevant in these passages
        return json.dumps({"relevant": []}) if "List the numbers" in req["messages"][1]["content"] \
            else teacher(req, attempt)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(teacher))
        rep = run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        recs = [r for r in st.records().values() if r["task_id"] == "ret.relevant_span_highlight"]
    assert recs, rep["ret.relevant_span_highlight"]
    for r in recs:
        up = next(x for x in st.records().values() if x["record_id"] == r["strata"]["from_record"])
        assert r["strata"]["passage"] in ("hard_negative", "random_negative")
        assert r["sources"][1]["role"] == "context" and r["derived"][0]["from"] == ["query@context"]
        assert r["sources"][0]["doc_id"] != up["sources"][0]["doc_id"]          # another passage
        assert r["validation"]["status"] == "accepted", r["validation"]
        assert r["target"]["spans"] == []                                       # the teacher found none
        assert check_record(r, pool, CAT, run.generators[r["task_id"]], run.expected_provenance()) == []
        assert render_target(r, None, CAT).strip()                               # an explicit empty answer


def test_ledger_survives_a_cut_line(pool, tmp_path):
    run = Run(config(NER), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_requests(st, out / "req")
    path = out / "teacher" / "ledger.jsonl"
    path.write_bytes(path.read_bytes() + b'{"type": "attempt", "jo')
    with run.open(out, "again") as st:
        led = Ledger(st)
        assert len(led.by_request) == 3 and path.read_bytes().endswith(b"\n")


def test_teacher_run_through_the_runner(pool, tmp_path):
    """The real #5 runner with a mocked HTTP endpoint: a truncated answer is retried with a larger
    budget, results land in a resumable runner directory, and a second run sends nothing."""
    import httpx
    ep = tmp_path / "ep.yaml"
    ep.write_text("name: mock\nprovider: vllm\nbase_url: http://mock.invalid/v1\napi_key_env: null\n"
                  "model: test/model\ngeneration: {temperature: 0.0, max_tokens: request}\n"
                  "client: {concurrency: 2, max_retries: 0}\n")
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        text = re.search(r"<<<\n(.*?)\n>>>", body["messages"][1]["content"], re.S).group(1)
        first = body["max_tokens"] == 2000 and len(calls) == 1
        return httpx.Response(200, json={"id": "x", "model": "test/model", "choices": [{
            "index": 0, "finish_reason": "length" if first else "stop",
            "message": {"role": "assistant", "content": '{"entities": [' if first else ner_answer(text)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
    cfg = config(NER, teachers={"mock": {"endpoint": str(ep)}})
    run = Run(cfg, pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        rep = run.teacher_run(st, out / "teacher", transport=httpx.MockTransport(handler))
        recs = list(st.records().values())
    assert rep["progress"]["ext.ner"] == {"accepted": 3} and len(calls) == 4
    assert sorted(c["max_tokens"] for c in calls) == [2000, 2000, 2000, 4000]
    assert {r["generation"]["model"] for r in recs} == {"test/model"}
    assert all(r["generation"]["settings"]["model"] == "test/model" for r in recs)
    runs = list((out / "teacher" / "runs").iterdir())
    assert len(runs) == 1 and (runs[0] / "results.jsonl").exists()
    with run.open(out, "again") as st:
        assert run.teacher_run(st, out / "teacher", transport=httpx.MockTransport(handler))["rounds"] == []
    assert len(calls) == 4


def test_loose_anchoring_over_ocr_line_breaks():
    from czech_gen.anchor import find
    src = "zvýšen příděl cementu Ko-\nšické dráze a Shakes-\npearem\nv Praze"
    for m in ("Košické dráze", "Ko-šické dráze", "příděl cementu Košické"):
        (a, b), = find(src, m)
        assert src[a:b].replace("-\n", "").replace("\n", " ").replace("-", "") == m.replace("-", "")
    assert find(src, "Shakespearem") == find(src, "Shakes-pearem") == [(src.index("Shakes"), src.index("pearem") + 6)]
    assert find(src, "pearem v Praze") and not find(src, "Kosicke")
    spans = anchor_mentions(src, [("Shakespearem", "osoba")])
    assert spans[0]["text"] == "Shakes-\npearem"


def test_shared_normalization_is_reversible_and_not_fuzzy():
    """#66: one normalization for every verbatim anchor, with an offset map to the exact source."""
    from czech_gen.anchor import find, normalize, source_span
    src = "kupec p. Pach=\nner, z Wlassj⸗\nmi a Frýdek-\n  Místek, po\u00advodňo-\nvých  vod"
    norm, idx = normalize(src)
    assert norm == "kupec p. Pachner, z Wlassjmi a FrýdekMístek, povodňových vod"
    a = norm.index("Pachner")
    assert src[slice(*source_span(idx, a, a + 7))] == "Pach=\nner"
    assert "z Wlassj-mi a Frýdek-Místek" in normalize(src, "hyphen")[0]
    for m, want in (("Pachner", "Pach=\nner"), ("Pach=ner", "Pach=\nner"), ("Wlassjmi", "Wlassj⸗\nmi"),
                    ("Frýdek-Místek", "Frýdek-\n  Místek"), ("povodňových vod", "po\u00advodňo-\nvých  vod")):
        assert [src[x:y] for x, y in find(src, m)] == [want], m
    for wrong in ("Pachnér", "pachner", "Frýdek Místek", "Wlassjm", "povodnovych"):
        assert find(src, wrong) == [], wrong
    assert find("a - b", "a b") == [] and find("ab-\ncd", "ab cd") == []   # no hyphen without a line break


def test_glued_ocr_tokens_only_as_a_last_resort():
    from czech_gen.anchor import find
    src = "o lasagníchThe Graham Norton Show\nHezky. Praha :Návrat,c2007 vyd.; reklamy31.7.2011 - konec"
    for m in ("The Graham Norton Show", "2007", "31.7.2011"):
        (a, b), = find(src, m)
        assert src[a:b] == m
    assert find(src, "lasag") == [] and find(src, "Grah") == []   # inside a word: never a boundary
    assert find("Nováková a Novák", "Novák") == [(11, 16)]   # an exact match at word boundaries wins


def test_ner_occurrences_counted_per_entity_resolve_only_when_unambiguous():
    src = "Sídlo je v Praze 10, ne v Praze. Rusko a Rusko. Do Ruska jel. Rusko se bránilo."
    sents = units.sentence_spans(src)
    # per entity: "Praze" occurrence 1 means the standalone one (the first is inside "Praze 10")
    sp = anchor_located(src, sents, [{"text": "Praze 10", "label": "místo", "sentence": 0},
                                     {"text": "Praze", "label": "místo", "sentence": 0, "occurrence": 1}])
    assert [(s["start"], s["text"]) for s in sp] == [(11, "Praze 10"), (src.rindex("Praze."), "Praze")]
    sp = anchor_located(src, sents, [{"text": "Praze 10", "label": "místo", "sentence": 0},
                                     {"text": "Praze", "label": "místo", "sentence": 0}])
    assert [s["text"] for s in sp] == ["Praze 10", "Praze"]
    with pytest.raises(Reject, match="ambiguous"):      # with nesting both readings are possible
        anchor_located(src, sents, [{"text": "Praze 10", "label": "místo", "sentence": 0},
                                    {"text": "Praze", "label": "místo", "sentence": 0}], allow_nested=True)
    # numbered over the whole text: the 3rd "Rusko" is the one in sentence 4
    sp = anchor_located(src, sents, [{"text": "Rusko", "label": "místo", "sentence": 3, "occurrence": 3}])
    assert [s["start"] for s in sp] == [src.rindex("Rusko")]
    # the only occurrence in its sentence, listed once: the number does not matter
    one = "Byl v Rusku. Pak zase v Rusku."
    sp = anchor_located(one, units.sentence_spans(one), [{"text": "Rusku", "label": "místo", "sentence": 1,
                                                           "occurrence": 2}])
    assert [s["start"] for s in sp] == [one.rindex("Rusku")]
    with pytest.raises(Reject, match="no occurrence 3"):  # two in the sentence, 3rd globally elsewhere
        anchor_located(src, sents, [{"text": "Rusko", "label": "místo", "sentence": 1, "occurrence": 3}])


def test_span_across_a_line_break_is_kept_in_other_renderings(pool, tmp_path):
    run = Run(config({"ext.ner": dict(NER["ext.ner"], n=1, length_words=[110, 200])}), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        text = st.instances()[0]["input"]["text"]
        sents = units.sentence_spans(text)
        i = text.index("\n\n")                 # a "title" running over a paragraph break
        k = max(j for j, (a, _) in enumerate(sents) if a < i)
        before, after = text[:i].split()[-1].rstrip("."), text[i:].split()[0]
        answer = json.dumps({"entities": [{"text": f"{before}. {after}", "typ": "dílo", "sentence": k + 1}]},
                            ensure_ascii=False)
        run.teacher_run(st, out / "teacher", send=Mock(lambda r, a: answer))
        rec = next(iter(st.records().values()))
    assert rec["validation"]["status"] == "accepted", rec["validation"]
    assert "\n" in rec["target"]["spans"][0]["text"]
    app = applicable_renderings(rec, CAT)
    assert app["span_list"] is not None and app["json_records"] is None and app["inline_tags"] is None


# ----------------------------------------------------------------------------- review of #26

def test_ner_labels_only_the_listed_occurrences():
    src = "Četl jsem knihu Růže. Růže ve váze zvadla."
    sents = units.sentence_spans(src)
    spans = anchor_located(src, sents, [{"text": "Růže", "label": "dílo", "sentence": 0}])
    assert [(s["start"], s["text"], s["label"]) for s in spans] == [(16, "Růže", "dílo")]
    two = "Praha porazila Prahu B a Praha slavila."
    one = units.sentence_spans(two)
    with pytest.raises(Reject, match="ambiguous"):          # which "Praha"? not every occurrence
        anchor_located(two, one, [{"text": "Praha", "label": "organizace", "sentence": 0}])
    sp = anchor_located(two, one, [{"text": "Praha", "label": "organizace", "sentence": 0, "occurrence": 2}])
    assert [s["start"] for s in sp] == [two.rindex("Praha")]
    both = anchor_located(two, one, [{"text": "Praha", "label": "organizace", "sentence": 0}] * 2)
    assert [s["start"] for s in both] == [0, two.rindex("Praha")]
    with pytest.raises(Reject, match="not found"):
        anchor_located(src, sents, [{"text": "knihu Růže", "label": "dílo", "sentence": 1}])


def test_ner_label_subset(pool, tmp_path):
    tasks = {"ext.ner": dict(NER["ext.ner"], sampler="ner_passage", parameters={"label_set": "subset"})}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    seen = []

    def respond(req, attempt):
        content = req["messages"][1]["content"]
        seen.append(content)
        types = re.search(r'"typ": "([^"]*)"', content).group(1).split("|")
        ents = [e for e in json.loads(ner_answer(_text_of(req)))["entities"] if e["typ"] in types]
        if attempt == 1 and "datum" not in types:          # a type outside the subset: rejected, then fixed
            ents.append({"text": "1870", "typ": "datum", "sentence": 1})
        return json.dumps({"entities": ents}, ensure_ascii=False)
    with run.open(out, "s") as st:
        run.sample(st)
        insts = st.instances()
        run.teacher_run(st, out / "teacher", send=Mock(respond))
        recs = list(st.records().values())
    assert all(i["input"]["label_set"] and i["derived"] == [{"field": "label_set", "kind": "given",
                                                              "rule": "ner_label_subset"}] for i in insts)
    for r in recs:
        assert r["validation"]["status"] == "accepted", r["validation"]
        chosen = r["input"]["label_set"].split(", ")
        assert r["target"]["label_set"] == chosen and {s["label"] for s in r["target"]["spans"]} <= set(chosen)
        assert check_record(r, pool, CAT, run.generators["ext.ner"], run.expected_provenance()) == []
    assert any("annotate only these types" in c for c in seen)
    assert all("- produkt:" not in c for c, i in zip(seen, insts) if "produkt" not in i["input"]["label_set"])


def test_changed_teacher_does_not_reuse_answers(pool, tmp_path):
    out = tmp_path / "run"
    other = tmp_path / "other.yaml"
    other.write_text(Path(MOCK_EP).read_text().replace("temperature: 0.0", "temperature: 0.7"))
    cfg = config(NER, teachers={"mock": {"endpoint": MOCK_EP}, "warm": {"endpoint": str(other)}})
    run = Run(cfg, pool, CAT)
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(lambda r, a: ner_answer(_text_of(r))))
        first = set(st.records())
    # the same run directory with another teacher setting: new jobs, nothing reused or mixed
    run2 = Run(dict(cfg, teacher={"profile": "warm"}), pool, CAT)
    warm_fp = load_endpoint(str(other)).fingerprint()
    assert warm_fp != MOCK_FP and run2.teacher_identity["ext.ner"]["config_fingerprint"] == warm_fp
    mock = Mock(lambda r, a: ner_answer(_text_of(r)), fingerprint=warm_fp)
    with run2.open(out, "warm") as st:
        assert run2.teacher_progress(st)["ext.ner"] == {"open": 3}
        run2.teacher_run(st, out / "teacher", send=mock)
        recs = st.records()
    assert len(mock.calls) == 3 and len(recs) == 6 and first <= set(recs)
    assert {r["generation"]["config_fingerprint"] for r in recs.values()} == {MOCK_FP, warm_fp}


def test_answer_from_another_model_is_ignored(pool, tmp_path):
    run = Run(config(NER), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        reqs = run.teacher_requests(st, out / "req")["ext.ner"]
        reqs = [json.loads(x) for x in Path(reqs["file"]).read_text().splitlines()]
        good = lambda r, a: ner_answer(_text_of(r))
        wrong_model = Mock(good, model="someone-else")("mock", reqs[:1])
        wrong_config = Mock(good, fingerprint="0" * 16)("mock", reqs[1:2])
        rep = run.teacher_collect(st, {**wrong_model, **wrong_config})
        assert rep["ext.ner"] == {"wrong_teacher": 2, "no_answer_yet": 1} and not st.records()
        rep = run.teacher_collect(st, Mock(good)("mock", reqs))
        assert rep["ext.ner"] == {"answer:ok": 3, "accepted": 3}
        assert {r["generation"]["model"] for r in st.records().values()} == {"mock-teacher"}


def test_without_a_profile_the_first_answer_pins_the_teacher(pool, tmp_path):
    tasks = {k: RET[k] for k in ("ret.query_generate", "ret.relevance_classify")}
    run = Run(config(tasks, teachers={}, teacher={}), pool, CAT)
    teacher = RetrievalTeacher()
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(teacher, fingerprint="a" * 16))
        run.sample(st)
        batch = run.teacher_requests(st, out / "req")["ret.relevance_classify"]["file"]
        reqs = [json.loads(x) for x in Path(batch).read_text().splitlines()]
        one = reqs[0]["id"].split("#")[0]
        parts = [r for r in reqs if r["id"].startswith(one + "#")]
        rep = run.teacher_collect(st, Mock(teacher, fingerprint="b" * 16)("x", parts[:1]))
        assert rep["ret.relevance_classify"]["answer:ok"] == 1
        rep = run.teacher_collect(st, Mock(teacher, fingerprint="c" * 16)("x", parts[1:]))
        assert rep["ret.relevance_classify"] == {"wrong_teacher": len(parts) - 1,
                                                 "no_answer_yet": len(reqs) - len(parts)}


def test_derived_instances_follow_the_downstream_selection_and_mixture(pool, tmp_path):
    tasks = {"ret.query_generate": dict(RET["ret.query_generate"], n=10),
             "ret.relevance_classify": dict(RET["ret.relevance_classify"], n=6, select={"period": ["1850-1899"]}),
             "ret.relevant_span_highlight": dict(RET["ret.relevant_span_highlight"], n=4,
                                                 mixture={"by": "period_group", "weights": {"historical": 1,
                                                                                           "contemporary": 1}})}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
        run.teacher_run(st, out / "teacher", send=Mock(RetrievalTeacher()))
        rep = run.sample(st)
        insts = st.instances()
        periods = {r["instance_id"]: pool.get(r["sources"][0]["doc_id"])["period"]
                   for r in st.records().values() if r["task_id"] == "ret.query_generate"}
    assert len(set(periods.values())) == 2                       # the upstream has both periods
    rel = [i for i in insts if i["task_id"] == "ret.relevance_classify"]
    assert rel and all(pool.get(next(s for s in i["sources"] if s["field"] == "query@context")["doc_id"])["period"]
                       == "1850-1899" for i in rel)
    assert rep["ret.relevance_classify"]["not_in_selection"] > 0
    hl = [i for i in insts if i["task_id"] == "ret.relevant_span_highlight"]
    cells = [i["strata"]["cell"] for i in hl]
    assert sorted(cells) == ["contemporary", "contemporary", "historical", "historical"], cells


class EchoTeacher(TeacherGenerator):
    """A trivial teacher for the scaling test: the answer is the target text."""
    name = "echo"
    version = "1"
    prompt_version = "echo-1"

    def prompt_template(self):
        return "echo"

    def request(self, inst):
        return {"messages": [{"role": "user", "content": inst["input"]["text"]}], "max_output_tokens": 10}

    def parse(self, inst, output):
        return {"text": output}


def test_record_and_ledger_lookups_scale(tmp_path, monkeypatch):
    """20,000 jobs through issue, collect and progress: no scan of all records or ledger jobs per
    instance (store.records() is never copied inside the teacher steps)."""
    from czech_gen.schema import make_instance
    from czech_gen.store import RunStore
    from czech_gen.teacher import TeacherJobs
    import time
    n = 20000
    insts = [make_instance(task_id="sum.abstractive", parameters={}, input={"text": f"věta {i}"}, sources=[],
                           sampler={"name": "x", "version": "1"}, seed=0) for i in range(n)]
    st = RunStore(tmp_path / "run").open({"t": 1})
    with st.bulk():
        for i in insts:
            st.add_instance(i)
    monkeypatch.setattr(RunStore, "records", lambda self: (_ for _ in ()).throw(AssertionError("full copy")))
    jobs = TeacherJobs(EchoTeacher(), {}, {"run_fingerprint": "x"})
    t0 = time.time()
    with st.bulk():
        ledger = Ledger(st)
        reqs = jobs.issue(st, ledger, insts, "b1")
        answers = {r["id"]: {"status": "ok", "output": r["messages"][0]["content"], "model": "m",
                             "config_fingerprint": "f", "request_sha256": request_sha256(r)} for r in reqs}
        stats = jobs.collect(st, ledger, insts, answers)
    progress = jobs.progress(st, Ledger(st), insts)
    elapsed = time.time() - t0
    st.close()
    assert len(reqs) == n and stats["accepted"] == n and progress == {"accepted": n}
    assert elapsed < 120, elapsed


def test_summary_and_query_prompt_clarifications():
    """#66: max_50_words aims at about 45 words, still validated at 50 (no minimum); the query
    prompts show a concise exact evidence quote and ask for kept facts and standalone queries."""
    from czech_gen.rag.queries import QueryBundleTeacher
    from czech_gen.schema import make_instance
    from czech_gen.teacher_tasks import QueryTeacher, SummaryTeacher

    def inst(task, **params):
        return make_instance(task_id=task, parameters=params, input={"text": "Stavbu vedl Petr Parléř."},
                             sources=[], sampler={"name": "t", "version": "1"}, seed=0)
    gen = SummaryTeacher()
    p50 = gen.request(inst("sum.abstractive", length="max_50_words"))["messages"][1]["content"]
    p100 = gen.request(inst("sum.abstractive", length="max_100_words"))["messages"][1]["content"]
    assert "in at most 50 words (aim for about 45 words" in p50 and "in at most 100 words.\n" in p100
    rec = inst("sum.abstractive", length="max_50_words")
    assert gen.validate(rec, {"text": " ".join(["slovo"] * 49) + "."}) == []
    assert gen.validate(rec, {"text": "Krátké shrnutí."}) == []
    assert "51 words" in gen.validate(rec, {"text": " ".join(["slovo"] * 51) + "."})[0]
    for g in (QueryTeacher(), QueryBundleTeacher(None)):
        c = g.request(inst("ret.query_generate", n_queries=2, style="mixed"))["messages"][1]["content"]
        assert '"kdo vedl stavbu Karlova mostu" has the evidence ["Stavbu vedl' in c
        assert "never the query" in c and "do not reverse who did what to whom" in c


def test_gate_sentence_counter_ignores_dates_roman_numerals_and_name_abbreviations():
    """#66: false splits that rejected one-sentence summaries ("3. 9. 2011", "Karel IV.",
    "Fr. Mikurda"); real sentence ends still count."""
    from czech_gen.teacher_tasks import SummaryTeacher
    for text, n in (("TJ Sokol uspořádal 3. 9. 2011 Loučení s prázdninami a výlet.", 1),
                    ("Karel IV. Lucemburský založil univerzitu.", 1),
                    ("Zpívali Fr. Mikurda a Jos. Krkoška z Kyjova.", 1),
                    ("Smlouva z 12. 3. 1991 platí. Další den odešli.", 2),
                    ("Přišlo jich 10. Další den odešli.", 2),
                    ("Narodil se roku 1890. Zemřel v Praze.", 2)):
        assert units.count_sentences(text) == n, text
    gen = SummaryTeacher()
    rec = {"parameters": {"length": "one_sentence"}, "input": {"text": "x"}}
    assert gen.validate(rec, {"text": "TJ Sokol uspořádal 3. 9. 2011 Loučení s prázdninami."}) == []


def test_per_entity_occurrences_use_the_selected_longer_occurrence():
    """Review of #150: the occurrences of a longer mention that cover a shorter one are those the
    teacher selected, not every match of the longer string; ambiguous readings are a Reject."""
    def loc(src, ms, nested=False):
        return [(s["start"], s["text"]) for s in
                anchor_located(src, [(0, len(src))], [dict(m, label="místo", sentence=0) for m in ms],
                               allow_nested=nested)]
    src = "Praha 10 a Praha 10 a Praha"
    p1, p2, p3 = (m.start() for m in re.finditer("Praha", src))
    # the longer string repeats; only its 2nd occurrence is listed. "Praha" 1 is either the first
    # (per string, outside the listed one) or the last (skipping every "Praha 10"): ambiguous
    with pytest.raises(Reject, match="ambiguous"):
        loc(src, [{"text": "Praha 10", "occurrence": 2}, {"text": "Praha", "occurrence": 1}])
    with pytest.raises(Reject, match="ambiguous"):
        loc(src, [{"text": "Praha 10", "occurrence": 1}, {"text": "Praha", "occurrence": 2}])
    # "Praha" 2 per string lies inside the selected "Praha 10": per entity it is the last one
    assert loc(src, [{"text": "Praha 10", "occurrence": 2}, {"text": "Praha", "occurrence": 2}]) == \
        [(p2, "Praha 10"), (p3, "Praha")]
    # both "Praha 10" listed: the standalone "Praha" is the only reading, numbered or not
    both = [{"text": "Praha 10", "occurrence": 1}, {"text": "Praha 10", "occurrence": 2}]
    for extra in ({"text": "Praha"}, {"text": "Praha", "occurrence": 1}, {"text": "Praha", "occurrence": 3}):
        assert loc(src, both + [extra]) == [(p1, "Praha 10"), (p2, "Praha 10"), (p3, "Praha")], extra
    # a per-string pick outside every longer occurrence stays as it is
    assert loc("Praha a Praha 10 a Praha 10", [{"text": "Praha 10", "occurrence": 1},
                                               {"text": "Praha", "occurrence": 1}]) == [(0, "Praha"), (8, "Praha 10")]
    # nested: counted per entity at each level, outside the selected longer mentions
    nest = "Městská část Praha 10 a Praha 10 a Praha"
    sp = loc(nest, [{"text": "Městská část Praha 10"}, {"text": "Praha 10", "occurrence": 1},
                    {"text": "Praha", "occurrence": 1}])
    assert sp == [(0, "Městská část Praha 10"), (nest.index("a Praha 10") + 2, "Praha 10"), (nest.rindex("Praha"), "Praha")]
    # overlapping (crossing) mentions are still a Reject
    with pytest.raises(Reject, match="overlap"):
        loc("Nové Město nad Metují", [{"text": "Nové Město"}, {"text": "Město nad Metují"}])
    # OCR normalization: the longer mention spans a line-break hyphen
    ocr = "Frýdek-\nMístek a Frýdek-\nMístek a Frýdek"
    f = [m.start() for m in re.finditer("Frýdek", ocr)]
    with pytest.raises(Reject, match="ambiguous"):
        loc(ocr, [{"text": "Frýdek-Místek", "occurrence": 2}, {"text": "Frýdek", "occurrence": 1}])
    assert loc(ocr, [{"text": "Frýdek-Místek", "occurrence": 1}, {"text": "Frýdek-Místek", "occurrence": 2},
                     {"text": "Frýdek", "occurrence": 1}]) == \
        [(f[0], "Frýdek-\nMístek"), (f[1], "Frýdek-\nMístek"), (f[2], "Frýdek")]


@pytest.mark.parametrize("bad", [True, False, 0, -1, "2", 1.0, [1]])
def test_malformed_occurrence_numbers_are_rejected(bad):
    """Review of #150: an occurrence that is not a positive int is a Reject, also for a string
    that occurs once (no singleton fallback for malformed numbers)."""
    src = "Byl v Rusku. Pak zase v Rusku."
    with pytest.raises(Reject, match="positive integer"):
        anchor_located(src, units.sentence_spans(src),
                       [{"text": "Rusku", "label": "místo", "sentence": 1, "occurrence": bad}])


def test_singleton_fallback_only_for_document_level_numbers():
    src = "Byl v Rusku. Pak zase v Rusku."
    sents = units.sentence_spans(src)
    ok = anchor_located(src, sents, [{"text": "Rusku", "label": "místo", "sentence": 1, "occurrence": 2}])
    assert [s["start"] for s in ok] == [src.rindex("Rusku")]
    ok = anchor_located(src, sents, [{"text": "Rusku", "label": "místo", "sentence": 0, "occurrence": 2}])
    assert [s["start"] for s in ok] == [src.index("Rusku")]           # per entity, plausible: listed once
    for j in (3, 99):                                                 # beyond the string's count in the text
        with pytest.raises(Reject, match=f"no occurrence {j}"):
            anchor_located(src, sents, [{"text": "Rusku", "label": "místo", "sentence": 1, "occurrence": j}])


def _requests(run, st, out):
    f = run.teacher_requests(st, out / "req")["ext.ner"]
    return [json.loads(x) for x in Path(f["file"]).read_text().splitlines()] if f.get("file") else []


@pytest.mark.parametrize("legacy", [True, False])
def test_resume_keeps_the_retry_sampling_a_run_was_issued_with(pool, tmp_path, capsys, legacy):
    """Review of #150: a run whose retries were issued greedily (before retry_temperature
    existed, or with it set to 0) resumes unchanged under the new default: the outstanding retry
    is rebuilt byte for byte and later retries stay greedy; the pinned value is reported."""
    out = tmp_path / "run"
    wrong = json.dumps({"entities": [{"text": "Josefa Nováka", "typ": "osoba", "sentence": 1}]})
    reject = Mock(lambda r, a: wrong)
    greedy = config({"ext.ner": dict(NER["ext.ner"], n=1)},
                    teacher={"profile": "mock", "max_attempts": 4, "retry_temperature": 0})
    run1 = Run(greedy, pool, CAT)
    with run1.open(out, "s1") as st:
        run1.sample(st)
        first = _requests(run1, st, out)
        run1.teacher_collect(st, reject("mock", first))
        second = _requests(run1, st, out)                 # attempt 2 issued, never answered
    assert [r["id"].rsplit("~", 1)[-1] for r in second] == ["a2"] and "seed" not in second[0]
    led = out / "teacher" / "ledger.jsonl"
    if legacy:                                            # as written by the code before #66
        evs = [json.loads(x) for x in led.read_text().splitlines()]
        assert all(e.get("retry_temperature") == 0 for e in evs if e["type"] == "attempt")
        led.write_text("".join(json.dumps({k: v for k, v in e.items() if k != "retry_temperature"},
                                          ensure_ascii=False) + "\n" for e in evs))
    run2 = Run(config({"ext.ner": dict(NER["ext.ner"], n=1)}, teacher={"profile": "mock", "max_attempts": 4}),
               pool, CAT)                                 # the default retry_temperature 0.5
    with run2.open(out, "s2") as st:
        again = _requests(run2, st, out)
        assert again == second                            # the in-flight request is unchanged
        assert "keep retry_temperature 0.0" in capsys.readouterr().err
        run2.teacher_collect(st, reject("mock", again))
        third = _requests(run2, st, out)
        assert [r["id"].rsplit("~", 1)[-1] for r in third] == ["a3"]
        assert "seed" not in third[0] and third[0]["temperature"] == 0.0          # still greedy
        run2.teacher_collect(st, Mock(lambda r, a: ner_answer(_text_of(r)))("mock", third))
        rec = next(iter(st.records().values()))
    assert rec["validation"]["status"] == "accepted" and "retry_sampling" not in rec["generation"]


def test_in_flight_sampled_retries_keep_their_temperature(pool, tmp_path):
    """A job issued with retry_temperature 0.5 keeps it when the configuration changes to 0;
    the temperature and seed are part of the request (and its hash)."""
    out = tmp_path / "run"
    wrong = json.dumps({"entities": [{"text": "Josefa Nováka", "typ": "osoba", "sentence": 1}]})
    run1 = Run(config({"ext.ner": dict(NER["ext.ner"], n=1)}, teacher={"profile": "mock", "max_attempts": 4}),
               pool, CAT)
    with run1.open(out, "s1") as st:
        run1.sample(st)
        run1.teacher_collect(st, Mock(lambda r, a: wrong)("mock", _requests(run1, st, out)))
        second = _requests(run1, st, out)
    assert (second[0]["temperature"], second[0]["seed"]) == (0.5, 2)
    assert request_sha256(second[0]) != request_sha256(dict(second[0], temperature=0.0, seed=None))
    run2 = Run(config({"ext.ner": dict(NER["ext.ner"], n=1)},
                      teacher={"profile": "mock", "max_attempts": 4, "retry_temperature": 0}), pool, CAT)
    with run2.open(out, "s2") as st:
        assert _requests(run2, st, out) == second
        run2.teacher_collect(st, Mock(lambda r, a: wrong)("mock", second))
        third = _requests(run2, st, out)
        assert (third[0]["temperature"], third[0]["seed"]) == (0.5, 3)


def test_query_lexical_overlap_avoid_is_enforced():
    """#136: lexical_overlap=avoid asks n_queries + 3 and keeps the first n that share no index
    term with the passage (names and numbers excepted) and do not point at it."""
    from czech_gen.teacher_tasks import AVOID_EXTRA, QueryTeacher, shared_terms
    text = "Rudolf Welser zemřel roku 1873 v Praze. Jeho život byl spojen s armádou a s vojenskou službou."
    assert shared_terms("Kdy zemřel Rudolf Welser?", text) == ["zemrel"]
    assert shared_terms("V jakém roce 1873 skonal Welser?", text) == []          # names and numbers excepted
    # #136 review: a capital at the start of a sentence is not a name; inflection and the movable e
    t2 = ("Pohřeb se konal v obci. Zemřel v nemocnici. Spravedlnost Tvá jest věčná, a spravedlnost trvá. "
          "Hrob stojí u Hradce. Železnice vede kolem domu.")
    assert shared_terms("Kdy zemřel?", t2) == ["zemrel"]                       # "Zemřel" only starts a sentence
    assert shared_terms("pohřbu v obci", t2) == ["obci", "pohrbu"]             # pohřeb/pohřbu (movable e)
    assert shared_terms("hrobem", t2) == ["hrobem"] and shared_terms("domy", t2) == ["domy"]
    assert shared_terms("železničář", t2) == ["zeleznicar"]                    # a longer word starting with it
    assert shared_terms("spravedlnost", t2) == ["spravedlnost"]                # also written in lower case
    assert shared_terms("Kdo žije v Hradci?", t2) == []                         # a name inside a sentence
    assert shared_terms("Jaký je nejbližší hřbitov?", "Jaký byl? Byl to den.") == []   # function words
    g = QueryTeacher.__new__(QueryTeacher)
    g.note = lambda *a: None
    inst = {"parameters": {"n_queries": 2, "style": "question", "lexical_overlap": "avoid"},
            "input": {"text": text}}
    assert "Write 5 different" in g.request(inst)["messages"][1]["content"] and AVOID_EXTRA == 3
    ev = ["Rudolf Welser zemřel roku 1873 v Praze."]
    qs = [{"query": "Kdy zemřel Rudolf Welser?", "evidence": ev},            # shares "zemřel"
          {"query": "Kdy skonal tento šlechtic?", "evidence": ev},           # points at the passage
          {"query": "V kterém roce skonal Welser?", "evidence": ev},
          {"query": "Ve kterém městě Welser skonal?", "evidence": ev},
          {"query": "Kde Welser naposledy vydechl?", "evidence": ev}]
    out = g.parse(inst, json.dumps({"queries": qs}))
    assert out["items"] == ["V kterém roce skonal Welser?", "Ve kterém městě Welser skonal?"]
    with pytest.raises(Reject, match="1 of 3 queries avoid"):
        g.parse(inst, json.dumps({"queries": qs[:3]}))
    allowed = {**inst, "parameters": {**inst["parameters"], "lexical_overlap": "allowed"}}
    assert "Write 2 different" in g.request(allowed)["messages"][1]["content"]
    assert g.parse(allowed, json.dumps({"queries": qs[:2]}))["items"] == [q["query"] for q in qs[:2]]
    # the bundle route (production ret.query_generate) keeps the same queries, with their own evidence
    from czech_gen.rag.queries import QueryBundleTeacher
    b = QueryBundleTeacher.__new__(QueryBundleTeacher)
    b.note = lambda *a: None
    qs[3] = {**qs[3], "evidence": ["Jeho život byl spojen s armádou"]}
    out = b.parse(inst, json.dumps({"queries": qs, "combined": "x"}))
    assert out["items"] == ["V kterém roce skonal Welser?", "Ve kterém městě Welser skonal?"]
    assert out["evidence"][1] == [[text.index("Jeho"), text.index("Jeho") + len("Jeho život byl spojen s armádou")]]
    assert out["combined"] is None


def test_summary_and_modernize_gates_after_the_pilot():
    """#66 wave 2 (#142 pilot): a summary commenting on the text, letters of another script and
    letter-case glitches are rejected; so are the latter two in a modernization."""
    from czech_gen.teacher_tasks import ModernizeTeacher, SummaryTeacher
    s = SummaryTeacher(None)
    src = "Obec Lhota postavila v roce 1900 školu. Škola měla dvě třídy."
    rec = {"input": {"text": src}, "parameters": {"length": "one_sentence"}}
    assert s.validate(rec, {"text": "Obec Lhota postavila v roce 1900 dvoutřídní školu."}) == []
    assert any("comments on the text" in p for p in s.validate(rec, {"text": "Text popisuje stavbu školy v Lhotě."}))
    assert any("not Czech" in p for p in s.validate(rec, {"text": "Obec Lhota postavila školu кръžem."}))
    assert any("letter-case" in p for p in s.validate(rec, {"text": "Obec LhotaH postavila školu."}))
    m = ModernizeTeacher(None)
    assert m.validate({"input": {"text": "Obec jest malá."}, "parameters": {}}, {"text": "Obec je malá."}) == []
    assert m.validate({"input": {"text": "Obec jest malá."}, "parameters": {}}, {"text": "Obec je мала."})


def test_spaced_fraktur_hyphen_is_a_line_break_hyphen():
    """#66 wave 2: the teacher copies "Moraw=\\nského" as "Moraw= ského" (the line break as a
    space); "=" never hyphenates running text, so that copy anchors to the source span. A plain
    hyphen before a space ("dvou- a třípokojový") is left alone."""
    from czech_gen.anchor import find
    src = "Pán Moraw=\nského kraje, byty dvou- a třípokojové."
    a = src.index("Moraw")
    assert find(src, "Moraw= ského") == find(src, "Morawského") == [(a, a + len("Moraw=\nského"))]
    assert find(src, "dvou- a") == [(src.index("dvou"), src.index("dvou") + 7)]
    assert find(src, "dvou a") == []
