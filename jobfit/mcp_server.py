"""Expose the JobFit tools over the Model Context Protocol (stdio).

Add to Claude Desktop's config:
  {"mcpServers": {"jobfit": {"command": "python", "args": ["-m", "jobfit.mcp_server"]}}}
Then ask Claude: "score this job ad against my CV".
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from . import tools

server = MCPServer("jobfit", instructions="Score job ads against a CV, draft grounded cover letters and plan application forms.")


@server.tool()
def search_cv(query: str, k: int = 3) -> list[dict]:
    """Find the CV passages that best match a skill or a phrase."""
    return tools.search_cv(query, k)


@server.tool()
def score_fit(ad: str) -> dict:
    """Extract the ad's requirements and score how well the CV meets them (0-100)."""
    return tools.score_fit(ad)


@server.tool()
def draft_letter(ad: str) -> str:
    """Draft a cover letter that only uses CV evidence. A person reviews it before sending."""
    return tools.draft_letter(ad)


@server.tool()
def plan_application(ad: str, form: list[dict] | None = None, company: str = "") -> dict:
    """Plan a job application form: value and source per field, or why a person must answer.
    Never fills protected questions such as nationality. Never submits."""
    return tools.plan_application(ad, form, company)


if __name__ == "__main__":
    server.run()
