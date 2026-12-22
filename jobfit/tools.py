"""The tools the agent (and the MCP server) can call. Plain functions with
JSON-friendly inputs and outputs, so both front ends share one implementation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .pipeline import JobFit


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
]
