"""ext.entity_link, route teacher_checked (#14 B): the gold identity of det/entity_link.py, kept
only when a teacher that answers the linking question without the gold agrees with it.

The teacher sees the passage, the mention and the candidate records and answers a candidate id,
"none" or "unclear". A malformed answer is rejected (and retried); an answer that differs from
the gold identity (including "unclear") skips the item: the label is never changed to the
teacher's choice, and a retry would only leak the expected answer.
"""

from __future__ import annotations

from ..answers import parse_json
from ..det.entity_link import VERSION, check_link, gold
from ..interfaces import Reject, Skip, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill

LINK_PROMPT = """Below is a Czech passage, a mention from it, and candidate records (an id and the
first sentence of an encyclopedia entry each). Decide which candidate the mention "{mention}"
refers to, judging by what the passage says (dates, places, occupations, events), not only by
the name. Candidates may share the name or surname with the mention. If none of the candidates
fits the passage, answer "none"; if the passage does not allow a decision, answer "unclear".

Passage:
{text}

Candidates:
{candidates}

Answer with a JSON object {"answer": "<candidate id>" | "none" | "unclear", "reason": "<one short sentence>"}."""


class EntityLinkChecked(TeacherGenerator):
    """The gold identity of EntityLinkGold, kept only when a teacher answering without it agrees
    (route teacher_checked)."""
    name = "entity_link_checked"
    version = VERSION
    prompt_version = "entity-link-check-1"
    route = "teacher_checked"
    max_output_tokens = 200
    checks = ("the teacher's answer equals the gold identity, or none for match=none",
              "the gold identity re-derived from the sources")
    limitations = ("keeps only contexts a teacher resolves, so harder cases are under-represented",
                   "the label is the article identity, not the teacher's choice")

    def prompt_template(self):
        return LINK_PROMPT

    def request(self, inst):
        cands = "\n".join(f"[{k}] {v}" for k, v in inst["input"]["candidates"].items())
        prompt = fill(LINK_PROMPT, mention=inst["input"]["mention"], text=inst["input"]["text"], candidates=cands)
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        ans = str(d.get("answer", "")).strip().strip("[]")
        if ans not in inst["input"]["candidates"] and ans not in ("none", "unclear"):
            raise Reject(f'"answer" must be a candidate id, "none" or "unclear", not {ans!r}')
        want = gold(inst) if inst["parameters"].get("match") == "present" else []
        got = [] if ans == "none" else [ans] if ans != "unclear" else None
        if got != want:
            raise Skip(f"the teacher's answer {ans!r} differs from the gold identity: context not shown sufficient")
        return {"selected": want, "position": None}

    def validate(self, rec, target):
        return check_link(self.pool, rec, target)

    def generation(self):
        return {**super().generation(), "label_quality": "gold identity, teacher-confirmed context"}


SAMPLERS: list = []
GENERATORS = [EntityLinkChecked]
