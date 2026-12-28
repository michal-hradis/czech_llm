"""The teacher route for morphology (#23, review of #26): teacher annotation of general corpus text
without manual annotation, next to the UD annotation route of #22, for the same tasks, canonical
targets and renderings. Route-specific eligibility and validation; mock teachers only."""

import json
import re

import pytest

from czech_gen.det import TASKS
from czech_gen.interfaces import Reject
from czech_gen.pool import matches
from czech_gen.render import applicable_renderings, render_target
from czech_gen.run import Run
from czech_gen.sample import SpecError, resolve_spec
from czech_gen.schema import generation_key
from czech_gen.validate import check_record
from czech_infer.config import load_config as load_endpoint
from czech_infer.store import request_sha256
from czech_tasks import catalogue as catmod

from test_gen_det import det_pool, run_tasks  # noqa: F401  (fixture)
from test_teacher_gen import MOCK_EP

CAT = catmod.load()
MORPH = ("morph.lemmatize", "morph.pos_tag", "morph.feature_identify")
FEATURE_VALUE = {"Case": "Nom", "Number": "Sing", "Gender": "Masc", "Animacy": "Inan", "Person": "3", "Tense": "Past",
                 "Aspect": "Perf", "Mood": "Ind", "Voice": "Act", "Degree": "Pos", "Polarity": "Pos"}


@pytest.fixture
def pool(det_pool):                                  # noqa: F811
    return det_pool


def teacher_tasks(**over) -> dict:
    spec = {"sampler": "morph_passage", "generator": "morph_teacher", "route": "teacher"}
    return {"morph.lemmatize": {"n": 3, **spec, "length_words": [5, 40], **over.get("lemmatize", {})},
            "morph.pos_tag": {"n": 2, **spec, "length_words": [5, 40], "parameters": {"mode": "selected"}},
            "morph.feature_identify": {"n": 2, **spec, "length_words": [4, 40], "sentences": [1, 1]}}


def config(tasks: dict) -> dict:
    return {"name": "morph-t", "mode": "smoke", "dataset_version": "vtest", "seed": 0, "tasks": tasks,
            "teachers": {"mock": {"endpoint": MOCK_EP}}, "teacher": {"profile": "mock"}}


def analyse(form: str, first: bool) -> tuple[str, str]:
    """A plausible (lemma, upos) by simple rules."""
    if not re.match(r"\w", form):
        return form, "PUNCT"
    if form.isdigit():
        return form, "NUM"
    if form[0].isupper() and not first:
        return form, "PROPN"
    return form.lower(), "NOUN"


class MorphMock:
    """Answers from the numbered tokens of the prompt; `break_first`: the first answer of every
    job is wrong in the given way."""

    def __init__(self, break_first=None, features=None):
        self.break_first = break_first
        self.features = features          # the "features" answer, if given
        self.calls = []

    def __call__(self, profile, reqs):
        out = {}
        fp = load_endpoint(MOCK_EP).fingerprint()
        for r in reqs:
            self.calls.append(r)
            c = r["messages"][1]["content"]
            toks = re.findall(r"^(\d+)\t(.+)$", c.split("TOKENS:", 1)[1], re.M)
            rows = []
            for i, form in toks:
                lemma, upos = analyse(form, i == "1")
                rows.append({"id": int(i), "upos": upos, **({"lemma": lemma} if "lemma" in c.split("TOKENS:")[1]
                                                             else {})})
            ans = {"tokens": rows}
            m = re.search(r'features of token (\d+) \("[^"]*"\): (.*?)\. Feature values', c)
            if m:
                req = re.findall(r"\b(" + "|".join(FEATURE_VALUE) + r")\b", m.group(2))
                if m.group(2).startswith("every feature"):
                    req = ["Case", "Number"]
                ans["features"] = self.features(req) if self.features else {f: FEATURE_VALUE[f] for f in req}
            if self.break_first and "~a" not in r["id"]:
                ans = self.break_first(ans)
            out[r["id"]] = {"id": r["id"], "status": "ok", "output": json.dumps(ans, ensure_ascii=False),
                            "finish_reason": "stop", "model": "mock-teacher", "config_fingerprint": fp,
                            "request_sha256": request_sha256(r), "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return out


def run_teacher(pool, tmp_path, tasks, mock):
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "teacher-run"
    with run.open(out, "s") as st:
        rep = run.sample(st)
        run.teacher_run(st, out / "teacher", send=mock)
        recs = dict(st.records())
    return run, rep, recs


def test_route_eligibility_in_the_spec_and_the_run(pool):
    default = resolve_spec(CAT, "morph.lemmatize", {"n": 1})
    teacher = resolve_spec(CAT, "morph.lemmatize", {"n": 1, "route": "teacher"})
    assert default["select"]["requires"] == ["ud_annotation"] and teacher["select"]["requires"] == []
    assert teacher["length_words"] == [5, 60]
    with pytest.raises(SpecError, match="unknown route"):
        resolve_spec(CAT, "morph.lemmatize", {"n": 1, "route": "udpipe"})
    spec = teacher_tasks()["morph.lemmatize"]
    with pytest.raises(SpecError, match="teacher route"):           # the teacher generator needs its route
        Run(config({"morph.lemmatize": {k: v for k, v in spec.items() if k != "route"}}), pool, CAT)
    s, g = TASKS["morph.lemmatize"]                                  # the annotation generator, not this route
    with pytest.raises(SpecError, match="default route"):
        Run(config({"morph.lemmatize": {"n": 1, "sampler": s, "generator": g, "route": "teacher"}}), pool, CAT)


def test_teacher_route_on_text_without_annotation(pool, tmp_path):
    mock = MorphMock()
    run, rep, recs = run_teacher(pool, tmp_path, teacher_tasks(), mock)
    by_task = {t: [r for r in recs.values() if r["task_id"] == t] for t in MORPH}
    default_select = {t: CAT.task(t)["sources"]["select"] for t in MORPH}
    for tid, rs in by_task.items():
        assert rs and all(r["validation"]["status"] == "accepted" for r in rs), (tid, rep[tid],
                                                                             [r["validation"] for r in rs])
        for r in rs:
            doc = pool.get(r["sources"][0]["doc_id"])
            # a document the gold-annotation route could not use
            assert doc["source"] != "ud" and not matches(doc, default_select[tid])
            g = r["generation"]
            assert g["method"] == "teacher" and g["route"] == "teacher" and g["label_quality"] == "silver"
            assert g["model"] == "mock-teacher"
            assert check_record(r, pool, CAT, run.generators[tid], run.expected_provenance()) == []
            ok = [k for k, why in applicable_renderings(r, CAT).items() if why is None]
            assert CAT.task(tid)["representations"]["default"] in ok
            for k in ok:
                assert render_target(r, k, CAT).strip(), (tid, k)
            text = r["input"]["text"]
            assert all(text[t["start"]:t["end"]] == t["form"] for t in r["target"]["tokens"])
    lem = by_task["morph.lemmatize"][0]
    assert lem["parameters"]["period"] in ("contemporary", "historical") and all("lemma" in t for t in lem["target"]["tokens"])
    fi = by_task["morph.feature_identify"][0]
    (k,) = fi["target"]["selected"]
    assert fi["target"]["tokens"][k]["form"] == fi["input"]["word"] and fi["target"]["tokens"][k]["feats"]
    # offsets never come from the teacher: the prompt numbers the code's tokens
    assert all("TOKENS:\n1\t" in c["messages"][1]["content"] for c in mock.calls)


def test_both_routes_give_the_same_canonical_target(pool, tmp_path):
    ud_tasks = {"morph.lemmatize": {"n": 1, "sampler": TASKS["morph.lemmatize"][0],
                                    "generator": TASKS["morph.lemmatize"][1], "length_words": [5, 60]},
                "morph.feature_identify": {"n": 1, "sampler": TASKS["morph.feature_identify"][0],
                                           "generator": TASKS["morph.feature_identify"][1], "length_words": [4, 40],
                                           "sentences": [1, 1]}}
    ud_run, _, _, ud_recs = run_tasks(pool, tmp_path, ud_tasks, name="ud-route")
    _, _, t_recs = run_teacher(pool, tmp_path, {k: v for k, v in teacher_tasks().items() if k in ud_tasks}, MorphMock())
    for tid in ud_tasks:
        a = next(r for r in ud_recs.values() if r["task_id"] == tid and r["validation"]["status"] == "accepted")
        b = next(r for r in t_recs.values() if r["task_id"] == tid and r["validation"]["status"] == "accepted")
        assert set(a["target"]) == set(b["target"])
        assert set(a["target"]["tokens"][0]) == set(b["target"]["tokens"][0])
        assert set(a["input"]) == set(b["input"]) and set(a["parameters"]) <= set(b["parameters"]) | {"period"}
        assert a["generation"]["method"] == "annotation" and "route" not in a["generation"]
        # the gold route's document is a UD document, and a gold record cannot claim the teacher route
        assert pool.get(a["sources"][0]["doc_id"])["source"] == "ud"
        relabelled = dict(a, generation={**a["generation"], "route": "teacher"})
        relabelled["record_id"] = f"{a['instance_id']}@{generation_key(relabelled['generation'])}"
        assert any("route's 'teacher'" in p for p in check_record(relabelled, pool, CAT))
        # and a teacher record cannot stand in for the gold route
        plain = dict(b, generation={k: v for k, v in b["generation"].items() if k != "route"})
        plain["record_id"] = f"{b['instance_id']}@{generation_key(plain['generation'])}"
        assert any("not allowed for a annotation task" in p for p in check_record(plain, pool, CAT))
        # an annotation record on a non-UD document is not eligible for the gold route
        fake = dict(b, generation=dict(a["generation"]))
        fake["record_id"] = f"{b['instance_id']}@{generation_key(fake['generation'])}"
        assert any("not eligible for the default route" in p for p in check_record(fake, pool, CAT))


@pytest.mark.parametrize("breaker,problem", [
    (lambda a: {**a, "tokens": a["tokens"][:-1]}, "exactly once"),
    (lambda a: {**a, "tokens": [dict(t, upos="WORD") for t in a["tokens"]]}, "is not a UD tag"),
    # malformed types are per-item rejections, never exceptions (review of #26)
    (lambda a: {**a, "tokens": [dict(t, upos=["NOUN"]) for t in a["tokens"]]}, "is not a UD tag"),
    (lambda a: {**a, "tokens": [dict(t, upos={"x": 1}) for t in a["tokens"]]}, "is not a UD tag"),
    (lambda a: {**a, "tokens": [dict(t, id=str(t["id"])) for t in a["tokens"]]}, "integer id"),
    (lambda a: {**a, "tokens": [dict(t, id=True) for t in a["tokens"]]}, "integer id"),
    (lambda a: {**a, "tokens": [dict(t, lemma="") for t in a["tokens"]]}, "non-empty string"),
    (lambda a: {**a, "tokens": [dict(t, lemma=["pes"]) for t in a["tokens"]]}, "non-empty string"),
    (lambda a: {**a, "tokens": "all"}, "must be a list"),
    (lambda a: ["not", "an", "object"], "not a JSON object"),
])
def test_bad_annotations_are_rejected_and_retried(pool, tmp_path, breaker, problem):
    tasks = {"morph.lemmatize": teacher_tasks()["morph.lemmatize"]}
    mock = MorphMock(break_first=breaker)
    run, _, recs = run_teacher(pool, tmp_path, tasks, mock)
    assert recs and all(r["validation"]["status"] == "accepted" and r["generation"]["attempts"] == 2
                        for r in recs.values())
    feedback = [c["messages"][-1]["content"] for c in mock.calls if "~a2" in c["id"]]
    assert feedback and all(problem in f for f in feedback), feedback[:1]


def test_unsupported_morphology_settings_are_refused(pool):
    with pytest.raises(SpecError, match="n_words"):
        Run(config({"morph.feature_identify": {**teacher_tasks()["morph.feature_identify"],
                                               "parameters": {"n_words": 2}}}), pool, CAT)


def test_teacher_linguistic_decisions_are_not_second_guessed(pool, tmp_path):
    """No plausibility heuristics: unusual but well-formed lemmas and tags are the teacher's call
    (assessed on the pilot sample, #8)."""
    tasks = {"morph.lemmatize": teacher_tasks()["morph.lemmatize"]}

    def odd(a):
        return {**a, "tokens": [dict(t, lemma="býti" if t["upos"] != "PUNCT" else t["lemma"], upos="X" if
                                     t["upos"] == "PUNCT" else t["upos"]) for t in a["tokens"]]}

    mock = MorphMock(break_first=odd)
    _, _, recs = run_teacher(pool, tmp_path, tasks, mock)
    assert recs and all(r["validation"]["status"] == "accepted" and r["generation"]["attempts"] == 1
                        for r in recs.values()), [r["validation"] for r in recs.values()]
    assert all(t["lemma"] == "býti" for r in recs.values() for t in r["target"]["tokens"] if t["upos"] != "X")


def test_features_may_not_apply(pool, tmp_path):
    tasks = {"morph.feature_identify": {**teacher_tasks()["morph.feature_identify"],
                                        "parameters": {"features": ["Case", "Tense"]}}}
    mock = MorphMock(features=lambda req: {f: (None if f == "Tense" else "Gen") for f in req})
    run, _, recs = run_teacher(pool, tmp_path, tasks, mock)
    assert recs
    for r in recs.values():
        assert r["validation"]["status"] == "accepted", r["validation"]
        (k,) = r["target"]["selected"]
        assert r["target"]["tokens"][k]["feats"] == {"Case": "Gen", "Tense": None}
        assert render_target(r, None, CAT).endswith("; čas: neurčuje se")
        assert "neurčuje se" in render_target(r, "json_tokens", CAT)
        assert check_record(r, pool, CAT, run.generators["morph.feature_identify"], run.expected_provenance()) == []


def test_features_nested_under_the_selected_token_are_accepted():
    """#66: {"12": {"Number": "Sing"}} (the selected token's id or form as a key) is the same
    answer; nesting under another key is still a missing feature."""
    from czech_gen.morph_teacher import MorphTeacher
    f = MorphTeacher._features
    assert f({"12": {"Number": "Sing"}}, ["Number"], keys=("12", "domy")) == {"Number": "Sing"}
    assert f({"domy": {"Number": "Plur", "Case": None}}, ["Number", "Case"], keys=("12", "domy")) == \
        {"Number": "Plur", "Case": None}
    assert f({"Number": "Sing"}, ["Number"], keys=("12", "domy")) == {"Number": "Sing"}
    for other in ({"13": {"Number": "Sing"}}, {"12": {"Number": "Sing"}, "Case": "Nom"}):
        with pytest.raises(Reject, match="missing"):
            f(other, ["Number"], keys=("12", "domy"))


def test_feature_values_outside_the_inventory_are_rejected(pool, tmp_path):
    tasks = {"morph.feature_identify": {**teacher_tasks()["morph.feature_identify"],
                                        "parameters": {"features": ["Case"]}}}
    mock = MorphMock(features=lambda req: {"Case": ["Gen"]})
    _, _, recs = run_teacher(pool, tmp_path, tasks, mock)
    assert recs and all(r["validation"]["status"] == "rejected" for r in recs.values())
    assert all("not a UD value" in " ".join(r["validation"]["problems"]) for r in recs.values())


def test_silver_route_is_measured_against_gold_on_ud_sentences(pool, tmp_path):
    """#8: the teacher route on UD sentences (sampled as by the gold route), compared with the
    treebank annotation. An oracle teacher answering with the gold, except a wrong UPOS for
    the first token of every sentence and a wrong case, gives exactly those errors."""
    from czech_gen.det.morphology import UdAnnotation
    from czech_gen.pilot import morph_agreement
    from czech_gen.store import read_instances, read_records
    spec = {"route": "teacher", "sampler": "ud_sentences", "generator": "morph_teacher"}
    tasks = {"morph.lemmatize": {"n": 2, **spec, "length_words": [5, 60],
                                 "parameters": {"mode": "all_words", "lemma_convention": "ud"}},
             "morph.pos_tag": {"n": 2, **spec, "length_words": [5, 60], "parameters": {"mode": "all_words"}},
             "morph.feature_identify": {"n": 2, **spec, "length_words": [4, 40], "sentences": [1, 1],
                                        "parameters": {"features": ["Case"]}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
    gold = {i["instance_id"]: UdAnnotation(pool).target(i) for i in read_instances(out)}
    assert gold
    fp = load_endpoint(MOCK_EP).fingerprint()

    def oracle(profile, reqs):
        res = {}
        for r in reqs:
            g = gold[r["id"].split("~")[0]]
            rows = [{"id": k + 1, "upos": ("X" if k == 0 else t["upos"]),
                     **({"lemma": t["lemma"]} if "lemma" in t else {})} for k, t in enumerate(g["tokens"])]
            ans = {"tokens": rows}
            if g.get("selected"):
                case = g["tokens"][g["selected"][0]]["feats"]["Case"]
                ans["features"] = {"Case": "Voc" if case != "Voc" else "Nom"}
            res[r["id"]] = {"id": r["id"], "status": "ok", "output": json.dumps(ans), "finish_reason": "stop",
                            "usage": {}, "model": "mock-teacher", "provider": "mock", "config_fingerprint": fp,
                            "response_model": "mock-teacher", "request_sha256": request_sha256(r)}
        return res
    with run.open(out, "t") as st:
        run.teacher_run(st, out / "teacher", send=oracle)
    recs = list(read_records(out).values())
    rep = morph_agreement(recs, pool)
    for tid in tasks:
        n_acc = rep[tid]["records"].get("accepted", 0)
        assert n_acc, rep[tid]
        assert rep[tid]["token_coverage"] == 1.0
        n_tok = sum(len(gold[r["instance_id"]]["tokens"]) for r in recs
                    if r["task_id"] == tid and r["validation"]["status"] == "accepted")
        assert rep[tid]["upos_accuracy"] == round(1 - n_acc / n_tok, 4)
    assert rep["morph.lemmatize"]["lemma_accuracy"] == 1.0
    fi = rep["morph.feature_identify"]
    assert fi["feature_accuracy"] == 0.0 and fi["words_with_all_features_right"] == 0.0


def test_untokenizable_ud_sentence_is_skipped_before_any_request(pool, tmp_path):
    """#8: ud_sentences may draw a sentence with two words in one whitespace token (Praha-Brno);
    the job is skipped instead of aborting the teacher run."""
    from czech_gen.morph_teacher import MorphTeacher
    from czech_gen.store import read_instances
    from czech_gen.teacher import job_state
    spec = {"route": "teacher", "sampler": "ud_sentences", "generator": "morph_teacher"}
    tasks = {"morph.pos_tag": {"n": 1, **spec, "length_words": [5, 60], "parameters": {"mode": "all_words"}}}
    run = Run(config(tasks), pool, CAT)
    out = tmp_path / "run"
    with run.open(out, "s") as st:
        run.sample(st)
    inst = next(iter(read_instances(out)))
    inst["input"]["text"] = "Vlak Praha-Brno " + inst["input"]["text"]
    state = job_state(MorphTeacher(), inst, ledger=None, settings={})
    assert state["parts"] == {} and "cannot be tokenized" in state["skip"]
