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
    r"nice[ -]to[ -]have|bonus|a plus|is a plus|preferred|nice-to-haves|good to have|plus:",
    re.IGNORECASE,
)
YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:years|yrs|anni)", re.IGNORECASE)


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
        for line in ad.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not seen_title and stripped.lstrip("#").strip()[:120] == title:
                seen_title = True  # the title is metadata, not a requirement
                continue
            is_heading = stripped.endswith(":") or stripped.startswith("#")
            if is_heading:
                in_nice_block = bool(NICE_MARKERS.search(stripped))
                continue
            optional = in_nice_block or bool(NICE_MARKERS.search(stripped))
            for skill in find_skills(stripped, include_weak=False):
                if skill in found:
                    # Seen as a must-have anywhere -> stays a must-have.
                    if not optional:
                        found[skill].must_have = True
                    continue
                found[skill] = Requirement(skill=skill, must_have=not optional, quote=stripped[:200])
        years = [int(y) for y in YEARS.findall(ad)]
        return JobRequirements(
            title=title,
            min_years=min(years) if years else None,
            requirements=list(found.values()),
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
