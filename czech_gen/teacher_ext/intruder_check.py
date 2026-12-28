"""seg.intruder, route judge_checked (#136): the deterministic hard intruder of
det/segmentation.py (`intruder_items` difficulty hard -> `inserted_item`), kept only when a
teacher confirms it is identifiable (the catalogue's judge filter).

Two independent questions to the teacher, neither showing the answer of the other:

* identify: the numbered sentences, "which one was inserted from another text?" (a number, or 0
  when it cannot be told). It must name the intruder.
* belongs: the passage with the intruder marked, "could the marked sentence belong here, by the
  same author about the same subject?" It must answer "no".

A disagreement skips the item (the label is never changed, and a retry would leak the answer); a
malformed answer is rejected and retried. A check of 83 hard items of all source classes
(configs/generation/w2s136_intruder_hard_check.yaml, scripts/intruder_judge.py) flagged 10; on
reading, 9 of those were indeed not identifiable (a sentence about the same subject from another
article) and none of 10 unflagged items read was.
"""

from __future__ import annotations

from ..answers import parse_json
from ..det.segmentation import InsertedItem
from ..interfaces import Reject, Skip, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill

IDENTIFY = """The numbered sentences below form one passage of a Czech text, except that exactly one
sentence (never the first) may have been inserted from a different text. Which sentence was
inserted? If you cannot tell with reasonable confidence, answer 0.

{numbered}

JSON: {"number": N}"""
BELONGS = """Below is a passage of a Czech text. One sentence is marked with >>> <<<. Could the marked
sentence belong to this passage at this place, written by the same author about the same subject
(yes), or is it clearly from a different text (no)? Answer unsure if you cannot decide.

{marked}

JSON: {"belongs": "yes" | "no" | "unsure"}"""


class IntruderChecked(TeacherGenerator):
    """The deterministic intruder target, kept when the teacher identifies the intruder blind and
    judges the marked intruder as not belonging (route judge_checked)."""
    name = "intruder_checked"
    version = "1"
    prompt_version = "intruder-check-1"
    route = "judge_checked"
    max_output_tokens = 60
    SUPPORTED = {"difficulty": ("hard",), "may_be_none": (False,), "unit": ("sentence",)}
    checks = ("blind identification names the intruder (not 0, not another sentence)",
              "the marked intruder is judged not to belong (not yes, not unsure)",
              "the inserted_item checks (one non-initial intruder, intruder_problems)")
    limitations = ("keeps only intruders the teacher resolves, so the hardest ones are under-represented",
                   "the label is the provenance of the sentence, never the teacher's choice")

    def prompt_template(self):
        return IDENTIFY + BELONGS

    def _gold(self, inst) -> tuple[list[str], int]:
        sel = InsertedItem(None).target(inst)["selected"]
        if len(sel) != 1:
            raise Skip("judge_checked needs an instance with one intruder")
        ids = list(inst["input"]["items"])
        return sel, ids.index(sel[0]) + 1

    def _req(self, prompt: str) -> dict:
        return {"messages": [{"role": "system", "content": SYSTEM_JSON}, {"role": "user", "content": prompt}],
                "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                "temperature": self.temperature}

    def requests(self, inst):
        _, pos = self._gold(inst)
        sents = list(inst["input"]["items"].values())
        numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sents, 1))
        marked = " ".join(f">>> {s} <<<" if i == pos else s for i, s in enumerate(sents, 1))
        return {"identify": self._req(fill(IDENTIFY, numbered=numbered)),
                "belongs": self._req(fill(BELONGS, marked=marked))}

    def parse_part(self, inst, part, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        if part == "identify":
            n = d.get("number")
            if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= len(inst["input"]["items"]):
                raise Reject(f'"number" must be an integer 0-{len(inst["input"]["items"])}')
            return n
        if d.get("belongs") not in ("yes", "no", "unsure"):
            raise Reject('"belongs" must be "yes", "no" or "unsure"')
        return d["belongs"]

    def combine(self, inst, values):
        sel, pos = self._gold(inst)
        if values["identify"] != pos:
            raise Skip(f"the teacher identified sentence {values['identify']}, the intruder is {pos}: not shown "
                       "identifiable")
        if values["belongs"] != "no":
            raise Skip(f"the teacher judged the marked intruder as belonging ({values['belongs']})")
        return {"selected": sel}

    def validate(self, rec, target):
        return InsertedItem(None).validate(rec, target)

    def generation(self):
        return {**super().generation(), "label_quality": "deterministic provenance, teacher-confirmed identifiable"}


SAMPLERS: list = []
GENERATORS = [IntruderChecked]
