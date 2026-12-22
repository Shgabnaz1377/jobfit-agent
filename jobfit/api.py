"""HTTP API + a one-page UI.  Run: uvicorn jobfit.api:app --reload"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .pipeline import JobFit
from .schemas import FitReport

app = FastAPI(title="JobFit Agent", version="0.1.0")
_jobfit: JobFit | None = None


def jobfit() -> JobFit:
    global _jobfit
    if _jobfit is None:
        _jobfit = JobFit()
    return _jobfit


class AnalyzeIn(BaseModel):
    ad: str = Field(min_length=20, max_length=20_000)


@app.post("/api/analyze", response_model=FitReport)
def analyze(body: AnalyzeIn) -> FitReport:
    return jobfit().analyze(body.ad)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "mode": jobfit().mode, "cv_chunks": len(jobfit().cv)}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
