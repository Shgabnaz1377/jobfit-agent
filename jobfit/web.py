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
