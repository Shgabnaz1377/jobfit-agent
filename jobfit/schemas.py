"""Typed data that flows through the pipeline.

Every stage takes and returns Pydantic models, so a bad LLM answer fails
validation instead of silently travelling downstream.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Requirement(BaseModel):
    """One thing the job ad asks for."""

    skill: str = Field(description="Canonical skill name, e.g. 'python', 'rag', 'kubernetes'.")
    must_have: bool = True
    quote: str = Field(default="", description="The words in the ad this came from.")
    production: bool = Field(default=False,
                             description="The ad asks for it in production / shipped / years, not just familiarity.")
    deep: bool = Field(default=False, description='Asked for in depth: deep, expert, extensive hands-on.')
    years: int | None = Field(default=None, description="'2+ years with Node.js' -> 2, on that skill only.")
    any_of: int | None = Field(default=None,
                               description="Same number = alternatives from one line ('Java, Python or Go'): one is enough.")
    alone: bool = Field(default=True, description="Also asked for on its own, outside any list of alternatives.")


class JobRequirements(BaseModel):
    title: str = ""
    min_years: int | None = None
    requirements: list[Requirement] = Field(default_factory=list)
    unread: list[str] = Field(default_factory=list,
                              description="Requirement lines that name no skill the vocabulary knows.")
    lines_read: int = 0
    senior: bool = Field(default=False, description="Title says senior, staff, lead or principal.")
    core: list[str] = Field(default_factory=list, description="Skills named in the job title: the heart of the role.")
    tool_lines: list[list[str]] = Field(default_factory=list,
                                        description="Named technologies per must-have line (open vocabulary).")
    max_years: float | None = Field(default=None, description="Entry-level ceiling: 'up to 18 months' -> 1.5.")
    role_years: list[tuple[int, str]] = Field(default_factory=list,
                                              description="'3+ years in technical support' -> (3, 'technical support').")
    languages: list[str] = Field(default_factory=list, description="Human languages the ad requires, e.g. 'german'.")

    def skills(self) -> set[str]:
        return {r.skill for r in self.requirements}


class Chunk(BaseModel):
    """A small piece of the CV, the unit that retrieval returns."""

    id: str
    section: str
    text: str


class Evidence(BaseModel):
    chunk_id: str
    text: str
    score: float


class RequirementMatch(BaseModel):
    requirement: Requirement
    status: Literal["met", "partial", "missing"]
    evidence: list[Evidence] = Field(default_factory=list)
    note: str = ""


class FitReport(BaseModel):
    title: str
    score: float = Field(ge=0, le=100, description="0-100, must-haves weigh double.")
    matches: list[RequirementMatch]
    gaps: list[str]
    letter: str = ""
    years_note: str = ""
    verdict: Literal["high", "medium", "low", "unclear"] = "unclear"
    verdict_reason: str = ""
    coverage: float = Field(default=1.0, ge=0, le=1,
                            description="Share of requirement lines the extractor understood.")
    unread: list[str] = Field(default_factory=list)
    unknown_tools: list[str] = Field(default_factory=list,
                                     description="Must-have lines whose named tools the CV never mentions.")
