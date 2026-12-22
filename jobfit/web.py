"""Entry point for the browser demo (Pyodide). Same pipeline, JSON in and out.

The demo page loads this package into WebAssembly Python and calls
analyze_json(); nothing is sent to a server.
"""

from __future__ import annotations

import json
import time

from .letter import ungrounded_skills
from .pipeline import JobFit
from .skills import aliases, display

_cache: dict[str, JobFit] = {}


def analyze_json(ad: str, cv_markdown: str) -> str:
    start = time.perf_counter()
    jf = _cache.get(cv_markdown)
    if jf is None:
        jf = JobFit(use_llm=False, cv_markdown=cv_markdown)
        _cache.clear()
        _cache[cv_markdown] = jf
    report = jf.analyze(ad)
    out = report.model_dump()
    for m in out["matches"]:
        skill = m["requirement"]["skill"]
        m["label"] = display(skill)
        m["aliases"] = aliases(skill)
    out["gap_labels"] = [display(g) for g in report.gaps]
    out["ungrounded"] = sorted(ungrounded_skills(report.letter, jf.cv))
    out["cv_chunks"] = len(jf.cv)
    out["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return json.dumps(out, ensure_ascii=False)


def plan_json(ad: str, cv_markdown: str, company: str = "") -> str:
    """The apply agent on a typical application form, with the public demo profile."""
    from .apply import SAMPLE_FORM, ApplyAgent
    from .tools import DEMO_PROFILE

    start = time.perf_counter()
    jf = _cache.get(cv_markdown) or JobFit(use_llm=False, cv_markdown=cv_markdown)
    _cache.clear()
    _cache[cv_markdown] = jf
    plan = ApplyAgent(jf, DEMO_PROFILE).plan(ad, SAMPLE_FORM, company=company)
    out = plan.model_dump()
    out["fields"] = [f.model_dump() for f in SAMPLE_FORM]
    out["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return json.dumps(out, ensure_ascii=False)
