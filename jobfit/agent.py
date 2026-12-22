"""A small tool-using agent on the Anthropic Messages API.

Loop: send the conversation + tool specs -> if the model asks for tools, run
them and send the results back -> stop when it answers in text, or after
MAX_STEPS (a hard budget so a confused model cannot loop forever).

Safety by design: the tools can only read the CV and draft text. Nothing here
can send an email or submit an application; a person does that.
"""

from __future__ import annotations

import json
from typing import Any

from . import tools
from .llm import AnthropicClient

MAX_STEPS = 6
SYSTEM = (
    "You help a job seeker decide whether to apply and how. Use the tools to look at "
    "real evidence in their CV before you answer. Be concise and honest about gaps."
)

REGISTRY = {"search_cv": tools.search_cv, "score_fit": tools.score_fit, "draft_letter": tools.draft_letter,
            "plan_application": tools.plan_application}


def run_tool(name: str, args: dict[str, Any]) -> str:
    if name not in REGISTRY:
        return json.dumps({"error": f"unknown tool {name}"})
    try:
        return json.dumps(REGISTRY[name](**args), ensure_ascii=False)
    except TypeError as exc:  # bad arguments from the model
        return json.dumps({"error": str(exc)})


def run_agent(question: str, client: AnthropicClient | None = None, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    client = client or AnthropicClient()
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    calls: list[str] = []
    for _ in range(max_steps):
        response = client.create(tag="agent", system=SYSTEM, max_tokens=1500,
                                 tools=tools.TOOL_SPECS, messages=messages)
        messages.append({"role": "assistant", "content": response.content})
        uses = [b for b in response.content if getattr(b, "type", "") == "tool_use"]
        if not uses:
            text = "".join(getattr(b, "text", "") for b in response.content)
            return {"answer": text, "tool_calls": calls, "steps": len(calls)}
        results = []
        for use in uses:
            calls.append(use.name)
            results.append({"type": "tool_result", "tool_use_id": use.id, "content": run_tool(use.name, use.input)})
        messages.append({"role": "user", "content": results})
    return {"answer": "Stopped: step budget reached.", "tool_calls": calls, "steps": len(calls)}
