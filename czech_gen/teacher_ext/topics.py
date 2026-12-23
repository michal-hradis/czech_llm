"""seg.topic_segment with teacher-written section headings (#34).

The sections are the known ones of `det.sections.TopicSections` (removed Wikisource section breaks
or the document changes of the synthetic variant): the teacher writes one short heading per given
section and never chooses a boundary. Records with titles=none or titles=original need no
request (their target is made directly, as `det.sections.TopicSegments` makes it).

Gates: exactly one heading per section, 1-8 words, one line, no final period, not all capitals,
no letters of another script, headings distinct. The catalogue's judge (titles faithful,
adjacent sections on different topics) is not run.
"""

from __future__ import annotations

from czech_bench.text import words

from ..answers import parse_json
from ..det.sections import TopicSegments, check_segments, topic_target
from ..interfaces import Reject, TeacherGenerator
from ..teacher_tasks import JSON_FORMAT, SYSTEM_JSON, fill
from .common import foreign_letters

TITLES_PROMPT = """The Czech text below is divided into {n} consecutive sections (numbered). Write a short
heading for each section, as an editor would give it in a table of contents.

Requirements:
- Exactly {n} headings, in the order of the sections, one for each section.
- Each heading 1-8 words, in contemporary standard Czech (also when the text is historical), without a
  final period, not in capital letters, without numbering.
- Say what that section is about, using only what the section says; the headings differ from each other.

SECTIONS:
{sections}

JSON: {"headings": ["...", "..."]}"""


def title_problems(titles: list, n: int, sections: list[str]) -> list[str]:
    p = []
    if len(titles) != n:
        p.append(f"{len(titles)} headings given, exactly {n} required (one per section)")
    for t in titles:
        if not isinstance(t, str) or not t.strip():
            p.append("an empty heading")
            continue
        nw = len(words(t))
        if not 1 <= nw <= 8:
            p.append(f"heading {t!r} has {nw} words; 1-8 are required")
        if "\n" in t.strip() or t.strip().endswith("."):
            p.append(f"heading {t!r}: one line without a final period")
        if t.isupper() and len(t) > 3:
            p.append(f"heading {t!r} is in capital letters")
        alien = foreign_letters(t, "".join(sections))
        if alien:
            p.append(f"heading {t!r} has letters of another script: {''.join(alien)}")
    if len({" ".join(str(t).casefold().split()) for t in titles}) != len(titles):
        p.append("two headings are the same")
    return p


class TopicTitlesTeacher(TeacherGenerator):
    name = "topic_titles_teacher"
    version = "1"
    prompt_version = "topic-titles-1"
    max_output_tokens = 300
    SUPPORTED = {"titles": ("generated", "none", "original")}
    checks = ("the sections are the recorded ones (the teacher only writes headings)",
              "exactly one heading per section, 1-8 words, one line, no final period, not all capitals, no "
              "letters of another script, all distinct",
              "titles=none / original: no request; the target is the recorded sections (and source headings)")
    diagnostics = ()
    limitations = ("heading fit and the topical difference of adjacent sections are not judged (no judge)",)

    def prompt_template(self):
        return TITLES_PROMPT

    def _sections(self, inst) -> list[str]:
        return topic_target(self.pool, inst)["segments"]

    def requests(self, inst):
        if inst["parameters"].get("titles") != "generated":
            return {}
        secs = self._sections(inst)
        body = "\n\n".join(f"[{k}]\n{s}" for k, s in enumerate(secs, 1))
        prompt = fill(TITLES_PROMPT, n=len(secs), sections=body)
        return {"main": {"messages": [{"role": "system", "content": SYSTEM_JSON},
                                      {"role": "user", "content": prompt}],
                         "response_format": JSON_FORMAT, "max_output_tokens": self.max_output_tokens,
                         "temperature": self.temperature}}

    def parse(self, inst, output):
        d, notes = parse_json(output)
        for n in notes:
            self.note(n)
        heads = d.get("headings")
        if not isinstance(heads, list):
            raise Reject('"headings" must be a list of strings')
        heads = [h.strip() if isinstance(h, str) else h for h in heads]
        secs = self._sections(inst)
        problems = title_problems(heads, len(secs), secs)
        if problems:
            raise Reject("; ".join(problems))
        return {"titles": heads}

    def combine(self, inst, values):
        target = topic_target(self.pool, inst)
        if not values:
            self.note("no teacher request: titles=" + str(inst["parameters"].get("titles")))
            return target
        return {**target, "titles": values["main"]["titles"]}

    def validate(self, rec, target):
        p = TopicSegments.validate(self, rec, target)
        again = topic_target(self.pool, rec)
        if again["segments"] != target["segments"]:
            p.append("the segments are not the recorded sections")
        if rec["parameters"].get("titles") == "generated":
            p += title_problems(target.get("titles") or [], len(target["segments"]), target["segments"])
        elif target.get("titles") != again["titles"]:
            p.append("the titles are not the recorded ones")
        return p


SAMPLERS = []
GENERATORS = [TopicTitlesTeacher]

__all__ = ["check_segments"]
