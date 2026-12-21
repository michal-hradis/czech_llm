"""Teacher path: instances -> runner requests (#5) -> canonical records.

`requests_for` writes one request per instance (id = instance_id) with the generator's prompt.
`collect` turns runner answers (`czech-infer export` records, or results.jsonl records of a run
directory) into records:

* an answer counts only if it answers the **current** request (`request_sha256`); an answer to
  an older prompt or input is `stale` and ignored;
* only `ok` answers are parsed; truncated and failed ones are left for a retry (no record);
* the parsed target is validated (generator and common checks): accepted or rejected.

Retries, adjudication and per-family teacher configuration are #23.
"""

from __future__ import annotations

from collections import Counter

from czech_infer.store import request_sha256

from .interfaces import Reject, Skip, TeacherGenerator
from .schema import make_record

ANSWER_FIELDS = ("model", "provider", "config_fingerprint", "settings", "response_model", "upstream_provider")


def requests_for(instances: list[dict], gen: TeacherGenerator) -> list[dict]:
    out = []
    for inst in instances:
        req = gen.request(inst)
        req["id"] = inst["instance_id"]
        req.setdefault("task_id", inst["task_id"])
        out.append(req)
    return out


def collect(instances: list[dict], answers: dict[str, dict], gen: TeacherGenerator, provenance: dict,
            check=None) -> tuple[list[dict], Counter]:
    """Records for the instances that have a usable answer, and counts of what happened.
    `check(record) -> problems` adds the common validation (validate.check_record)."""
    stats: Counter = Counter()
    out = []
    for inst in instances:
        ans = answers.get(inst["instance_id"])
        if ans is None:
            stats["no_answer"] += 1
            continue
        req = gen.request(inst)
        req["id"] = inst["instance_id"]
        req.setdefault("task_id", inst["task_id"])
        if ans.get("request_sha256") != request_sha256(req):
            stats["stale"] += 1
            continue
        if ans.get("status") != "ok" or not isinstance(ans.get("output"), str):
            stats[f"not_ok:{ans.get('status')}"] += 1
            continue
        generation = {**gen.generation(), **{k: ans.get(k) for k in ANSWER_FIELDS},
                      "request_sha256": ans["request_sha256"]}
        try:
            target = gen.parse(inst, ans["output"])
        except Reject as e:
            out.append(make_record(inst, target=None, generation=generation, status="rejected",
                                   problems=[f"parse: {e}"], provenance=provenance))
            stats["rejected"] += 1
            continue
        except Skip as e:
            out.append(make_record(inst, target=None, generation=generation, status="skipped",
                                   problems=[str(e)], provenance=provenance))
            stats["skipped"] += 1
            continue
        rec = make_record(inst, target=target, generation=generation, status="accepted", provenance=provenance)
        problems = (check(rec) if check else []) + gen.validate(rec, target)
        if problems:
            rec = make_record(inst, target=target, generation=generation, status="rejected", problems=problems,
                              provenance=provenance)
            stats["rejected"] += 1
        else:
            stats["accepted"] += 1
        out.append(rec)
    return out, stats
