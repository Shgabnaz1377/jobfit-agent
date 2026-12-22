"""The tools the agent (and the MCP server) can call. Plain functions with
JSON-friendly inputs and outputs, so both front ends share one implementation."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from .apply import SAMPLE_FORM, ApplyAgent, FormField, Profile
from .pipeline import JobFit

# The public demo profile: only facts already public on the website. Point
# JOBFIT_PROFILE at your own JSON file to use real ones; it never leaves your machine.
DEMO_PROFILE = Profile(
    full_name="Shabnaz Ghaffari", email="hi@shabnazghaffari.com", city="Vicenza, Italy",
    website="https://shabnazghaffari.com", linkedin="https://linkedin.com/in/shabnaz-ghaffari",
    github="https://github.com/Shgabnaz1377", work_authorization="Yes", needs_sponsorship="No",
    languages="Italian, English, French, Persian",
    years={"total": 3, "python": 3, "django": 2, "vue": 2, "docker": 2, "postgresql": 3},
    cv_file="CV_Shabnaz_Ghaffari_EN.pdf",
)


def load_profile() -> Profile:
    path = os.environ.get("JOBFIT_PROFILE")
    return Profile.model_validate(json.loads(Path(path).read_text())) if path else DEMO_PROFILE


@lru_cache(maxsize=1)
def _offline() -> JobFit:
    return JobFit(use_llm=False)


def search_cv(query: str, k: int = 3, jobfit: JobFit | None = None) -> list[dict[str, Any]]:
    """Find the CV passages that best match a skill or a phrase."""
    jf = jobfit or _offline()
    return [e.model_dump() for e in jf.retriever.search(query, k=k)]


def score_fit(ad: str, jobfit: JobFit | None = None) -> dict[str, Any]:
    """Extract the ad's requirements and score how well the CV meets them."""
    jf = jobfit or _offline()
    report = jf.analyze(ad, with_letter=False)
    return {
        "title": report.title,
        "score": report.score,
        "verdict": report.verdict,
        "verdict_reason": report.verdict_reason,
        "tools_cv_never_mentions": report.unknown_tools,
        "coverage": report.coverage,
        "gaps": report.gaps,
        "years_note": report.years_note,
        "matches": [
            {"skill": m.requirement.skill, "must_have": m.requirement.must_have, "status": m.status,
             "evidence": m.evidence[0].text if m.evidence else ""}
            for m in report.matches
        ],
    }


def draft_letter(ad: str, jobfit: JobFit | None = None) -> str:
    """Draft a cover letter grounded in CV evidence. It is a draft: a person reviews it before it goes anywhere."""
    jf = jobfit or _offline()
    return jf.analyze(ad).letter


def plan_application(ad: str, form: list[dict] | None = None, company: str = "",
                     jobfit: JobFit | None = None) -> dict[str, Any]:
    """Plan how to fill a job application form: for each field, the value and its source, or why a
    person must answer it. Protected questions (nationality, birth date...) are never filled. Nothing is submitted."""
    jf = jobfit or _offline()
    fields = [FormField.model_validate(f) for f in form] if form else SAMPLE_FORM
    return ApplyAgent(jf, load_profile()).plan(ad, fields, company=company).model_dump()


TOOL_SPECS = [
    {
        "name": "search_cv",
        "description": search_cv.__doc__,
        "input_schema": {"type": "object", "properties": {
            "query": {"type": "string"}, "k": {"type": "integer", "default": 3}}, "required": ["query"]},
    },
    {
        "name": "score_fit",
        "description": score_fit.__doc__,
        "input_schema": {"type": "object", "properties": {"ad": {"type": "string"}}, "required": ["ad"]},
    },
    {
        "name": "draft_letter",
        "description": draft_letter.__doc__,
        "input_schema": {"type": "object", "properties": {"ad": {"type": "string"}}, "required": ["ad"]},
    },
    {
        "name": "plan_application",
        "description": plan_application.__doc__,
        "input_schema": {"type": "object", "properties": {
            "ad": {"type": "string"},
            "company": {"type": "string"},
            "form": {"type": "array", "description": "Fields: {id, label, type, options, required}. Omit for a typical form.",
                     "items": {"type": "object"}}},
            "required": ["ad"]},
    },
]
