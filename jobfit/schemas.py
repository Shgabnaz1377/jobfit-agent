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


class JobRequirements(BaseModel):
    title: str = ""
    min_years: int | None = None
    requirements: list[Requirement] = Field(default_factory=list)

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


class FitReport(BaseModel):
    title: str
    score: float = Field(ge=0, le=100, description="0-100, must-haves weigh double.")
    matches: list[RequirementMatch]
    gaps: list[str]
    letter: str = ""
    years_note: str = ""
