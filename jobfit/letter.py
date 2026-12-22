"""Draft a cover letter that only claims what the CV can back up.

Grounding rule: every skill the letter names must appear somewhere in the CV.
`ungrounded_skills()` is the check; the eval suite runs it on every letter and
the LLM writer falls back to the template writer when its draft fails it.
"""

from __future__ import annotations

import re

from .llm import LLMClient
from .schemas import Chunk, FitReport
from .skills import display, find_skills


NEGATION = re.compile(r"\b(not|never|no|haven't|have not|yet to|without|ramp up|learning)\b", re.IGNORECASE)


def ungrounded_skills(letter: str, cv: list[Chunk]) -> set[str]:
    """Skills the letter CLAIMS that the CV does not show.

    A sentence that names a missing skill is fine only if it is an honest
    admission ("I have not yet worked with Kubernetes") or the role title
    ("I am applying for the LLM Engineer position")."""
    cv_skills: set[str] = set()
    for chunk in cv:
        cv_skills |= set(find_skills(chunk.text))
    bad: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", letter):
        missing = set(find_skills(sentence, include_weak=False)) - cv_skills
        if missing and not NEGATION.search(sentence) and "applying for" not in sentence.lower():
            bad |= missing
    return bad


def _section_rank(section: str) -> int:
    section = section.lower()
    if section.startswith(("experience", "projects")):
        return 0
    return 2 if section.startswith("skills") else 1


def _short(text: str, limit: int = 160) -> str:
    text = text.strip().rstrip(".")
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


class TemplateLetterWriter:
    """Deterministic: picks the strongest evidence for the must-haves that are met."""

    def write(self, report: FitReport, cv: list[Chunk], name: str = "Shabnaz Ghaffari") -> str:
        met = [m for m in report.matches if m.status == "met"]
        met.sort(key=lambda m: (not m.requirement.must_have, -m.evidence[0].score))
        sections = {c.id: c.section for c in cv}
        used: set[str] = set()
        lines = []
        for m in met:
            # Prefer a concrete work or project line over education or the plain skills list.
            fresh = [e for e in m.evidence if e.chunk_id not in used] or m.evidence
            ev = min(fresh, key=lambda e: _section_rank(sections.get(e.chunk_id, "")))
            if ev.chunk_id in used:
                continue
            used.add(ev.chunk_id)
            lines.append(f"- {display(m.requirement.skill)}: {_short(ev.text)}.")
            if len(lines) == 4:
                break
        gap_line = ""
        if report.gaps:
            gap_line = ("\nI have not worked with " + ", ".join(display(g) for g in report.gaps[:3]) +
                        " in production yet, and I would ramp up on them quickly.\n")
        return (
            f"Dear hiring team,\n\nI am applying for the {report.title or 'open'} position. "
            "Here is how my experience matches what you ask for:\n\n"
            + "\n".join(lines) + "\n" + gap_line +
            f"\nKind regards,\n{name}\n"
        )


SYSTEM = (
    "You write short, honest cover letters (max 180 words). Use ONLY the evidence "
    "given. Never name a technology that is not in the evidence. Mention the listed "
    "gaps honestly in one sentence. No flattery, no clichés."
)


class LLMLetterWriter:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.fallback = TemplateLetterWriter()

    def write(self, report: FitReport, cv: list[Chunk], name: str = "Shabnaz Ghaffari") -> str:
        evidence = "\n".join(
            f"- [{m.requirement.skill}] {m.evidence[0].text}" for m in report.matches if m.status == "met"
        )
        user = (f"Role: {report.title}\nEvidence from my CV:\n{evidence}\n"
                f"Gaps: {', '.join(report.gaps) or 'none'}\nSign as: {name}")
        draft = self.llm.complete(system=SYSTEM, user=user, max_tokens=600, tag="letter")
        if not draft.strip() or ungrounded_skills(draft, cv):
            return self.fallback.write(report, cv, name)
        return draft.strip() + "\n"
