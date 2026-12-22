"""The one place that talks to a model provider.

Every call is traced (tag, model, tokens, latency) to traces/llm.jsonl, so
cost and speed can be measured instead of guessed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = os.environ.get("JOBFIT_MODEL", "claude-sonnet-5-6")
TRACE_FILE = Path(os.environ.get("JOBFIT_TRACE_FILE", "traces/llm.jsonl"))


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 1024, tag: str = "") -> str: ...


def trace(record: dict[str, Any]) -> None:
    TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


class AnthropicClient:
    """Thin wrapper over the Anthropic Messages API."""

    def __init__(self, model: str = DEFAULT_MODEL, client: Any | None = None) -> None:
        if client is None:
            import anthropic  # imported lazily: the offline path needs no SDK or key

            client = anthropic.Anthropic()
        self.client = client
        self.model = model

    def create(self, tag: str = "", **kwargs: Any) -> Any:
        start = time.perf_counter()
        response = self.client.messages.create(model=self.model, **kwargs)
        usage = getattr(response, "usage", None)
        trace({
            "tag": tag,
            "model": self.model,
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "latency_ms": round((time.perf_counter() - start) * 1000),
        })
        return response

    def complete(self, system: str, user: str, max_tokens: int = 1024, tag: str = "") -> str:
        response = self.create(
            tag=tag,
            system=system,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(getattr(b, "text", "") for b in response.content)


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
