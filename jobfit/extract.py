"""Turn a job ad into a list of requirements.

Two implementations with the same interface:
- RuleExtractor: offline, deterministic, uses the skill vocabulary. Runs in CI.
- LLMExtractor: asks Claude for structured JSON, validates it with Pydantic,
  and falls back to the rule extractor if the answer is unusable.
The eval suite measures both on the same golden set.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from pydantic import ValidationError

from .llm import LLMClient
from .schemas import JobRequirements, Requirement
from .skills import SKILLS, find_skills

NICE_MARKERS = re.compile(
    r"nice[ -]to[ -]have|bonus|a plus|is a plus|preferred|nice-to-haves|good to have|plus:|"
    r"preferenzial|gradit|apprezzat|costituisce titolo|è un plus|un plus|opzional|facoltativ|"
    r"souhaité|un atout|von vorteil|wünschenswert",
    re.IGNORECASE,
)
REQ_HEADING = re.compile(
    r"requirement|qualification|must|bring|looking for|who you are|about you|you have|profile|"
    r"skills|nice[ -]to[ -]have|bonus|requisiti|what you need|good fit|cosa cerchiamo|"
    r"competenze|chi cerchiamo|il candidato ideale|profil recherché|anforderungen",
    re.IGNORECASE,
)
REQ_WORDS = re.compile(
    r"experience|years|knowledge|familiar|proficien|strong|expert|hands-on|background|"
    r"ability|comfortable|understanding|track record|degree|fluent|esperienza|conoscenz|"
    r"anni|capacità|padronanza|laurea",
    re.IGNORECASE,
)
YEARS = re.compile(
    r"(\d{1,2})(?:\s*(?:-|–|to|a)\s*\d{1,2})?\s*\+?\s*(?:years|yrs|anni|ans|jahre)", re.IGNORECASE)


class Extractor(Protocol):
    def extract(self, ad: str) -> JobRequirements: ...


def _title(ad: str) -> str:
    for line in ad.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()[:120]
    return ""


class RuleExtractor:
    """Line by line: a line after a 'nice to have' heading, or a line that
    itself says 'a plus', gives optional requirements; everything else is a
    must-have."""

    def extract(self, ad: str) -> JobRequirements:
        found: dict[str, Requirement] = {}
        in_nice_block = False
        title = _title(ad)
        seen_title = False
        has_req_heading = any(
            (ln.strip().endswith(":") or ln.strip().startswith("#") or len(ln.split()) <= 6)
            and REQ_HEADING.search(ln) for ln in ad.splitlines() if ln.strip())
        in_req_block = False
        unread: list[str] = []
        lines_read = 0
        for line in ad.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not seen_title and stripped.lstrip("#").strip()[:120] == title:
                seen_title = True  # the title is metadata, not a requirement
                continue
            is_heading = stripped.endswith(":") or stripped.startswith("#") or (
                len(stripped.split()) <= 6 and bool(REQ_HEADING.search(stripped)) and not find_skills(stripped))
            if is_heading:
                in_nice_block = bool(NICE_MARKERS.search(stripped))
                in_req_block = bool(REQ_HEADING.search(stripped))
                continue
            # "(AWS is a plus)" makes AWS optional, not the whole line.
            outside = re.sub(r"\([^)]*\)", "", stripped)
            optional = in_nice_block or bool(NICE_MARKERS.search(outside))
            optional_inside = {sk for part in re.findall(r"\(([^)]*)\)", stripped)
                               if NICE_MARKERS.search(part) for sk in find_skills(part, include_weak=False)}
            skills_here = find_skills(stripped, include_weak=False)
            is_req_line = (in_req_block if has_req_heading else bool(REQ_WORDS.search(stripped)))
            if is_req_line and len(stripped.split()) >= 3:
                if skills_here or YEARS.search(stripped):
                    lines_read += 1
                elif not optional:
                    unread.append(stripped[:160])
            for skill in skills_here:
                opt = optional or skill in optional_inside
                if skill in found:
                    # Seen as a must-have anywhere -> stays a must-have.
                    if not opt:
                        found[skill].must_have = True
                    continue
                found[skill] = Requirement(skill=skill, must_have=not opt, quote=stripped[:200])
        years = [int(y) for y in YEARS.findall(ad)]
        return JobRequirements(
            title=title,
            min_years=min(years) if years else None,
            requirements=list(found.values()),
            unread=unread,
            lines_read=lines_read,
        )


SYSTEM = (
    "You extract hiring requirements from job ads. Answer with JSON only, no prose. "
    "Use only these canonical skill names: " + ", ".join(SKILLS) + ". "
    "Skip anything that is not on that list. must_have is false for items under "
    "'nice to have', 'bonus' or 'a plus'. quote is the exact phrase from the ad. "
    'Schema: {"title": str, "min_years": int|null, "requirements": '
    '[{"skill": str, "must_have": bool, "quote": str}]}'
)


class LLMExtractor:
    def __init__(self, llm: LLMClient, fallback: Extractor | None = None) -> None:
        self.llm = llm
        self.fallback = fallback or RuleExtractor()

    def extract(self, ad: str) -> JobRequirements:
        raw = self.llm.complete(system=SYSTEM, user=ad, max_tokens=1500, tag="extract")
        try:
            data = json.loads(_strip_fences(raw))
            result = JobRequirements.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            return self.fallback.extract(ad)
        # Drop anything outside the vocabulary: the model must not invent skills.
        result.requirements = [r for r in result.requirements if r.skill in SKILLS]
        return result


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()
