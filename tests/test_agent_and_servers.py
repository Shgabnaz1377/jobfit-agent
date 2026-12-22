import asyncio
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from jobfit.agent import run_agent


class FakeAnthropic:
    """Plays a scripted conversation: first asks for a tool, then answers."""

    def __init__(self):
        self.calls = []

    def create(self, tag="", **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return NS(content=[NS(type="tool_use", id="t1", name="search_cv", input={"query": "celery"})])
        tool_result = kwargs["messages"][-1]["content"][0]
        assert tool_result["type"] == "tool_result" and "Celery" in tool_result["content"]
        return NS(content=[NS(type="text", text="Yes: Celery and Redis at Innova.")])


def test_agent_loop_runs_tools_and_stops():
    fake = FakeAnthropic()
    result = run_agent("Do I know Celery?", client=fake)
    assert result["tool_calls"] == ["search_cv"]
    assert result["answer"].startswith("Yes")


def test_agent_step_budget():
    class Looper:
        def create(self, tag="", **kwargs):
            return NS(content=[NS(type="tool_use", id="x", name="search_cv", input={"query": "python"})])

    result = run_agent("loop", client=Looper(), max_steps=3)
    assert result["steps"] == 3 and "budget" in result["answer"]


def test_mcp_server_exposes_tools():
    from jobfit.mcp_server import server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"search_cv", "score_fit", "draft_letter", "plan_application"}
    out = asyncio.run(server.call_tool("score_fit", {"ad": "Backend Engineer\nRequirements:\n- Python and Celery\n"}))
    assert not out.is_error


def test_api_analyze():
    from jobfit.api import app

    client = TestClient(app)
    assert client.get("/api/health").json()["ok"]
    res = client.post("/api/analyze", json={"ad": "Backend Engineer\nRequirements:\n- Python, FastAPI and Redis\n"})
    assert res.status_code == 200 and res.json()["score"] > 50
    assert client.get("/").status_code == 200


def test_eval_gates_pass():
    import sys

    from evals.run import main

    sys.argv = ["evals.run"]
    assert main() == 0
