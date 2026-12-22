"""Find jobs on company boards and rank them with JobFit.

Uses the public posting APIs of the three most common applicant tracking systems:
  Greenhouse  https://boards-api.greenhouse.io/v1/boards/<board>/jobs?content=true
  Lever       https://api.lever.co/v0/postings/<company>?mode=json
  Ashby       https://api.ashbyhq.com/posting-api/job-board/<org>
No login, no scraping. Each posting becomes a Job with its full text, which is
scored, and the ranked list is what `jobfit run` applies to.
"""

from __future__ import annotations

import html
import json
import logging
import re
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .pipeline import JobFit

log = logging.getLogger(__name__)

Fetch = Callable[[str], object]


def _fetch_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "jobfit-agent (+https://github.com/Shgabnaz1377/jobfit-agent)"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _text(fragment: str) -> str:
    fragment = html.unescape(fragment or "")
    fragment = re.sub(r"<li[^>]*>", "\n- ", fragment)
    fragment = re.sub(r"<(br|/p|/h\d|/div|/ul)[^>]*>", "\n", fragment)
    return re.sub(r"\n{2,}", "\n", re.sub(r"<[^>]+>", "", fragment)).strip()


@dataclass
class Job:
    source: str
    company: str
    title: str
    location: str
    url: str
    text: str
    verdict: str = ""
    score: float = 0
    reason: str = ""
    gaps: list[str] = field(default_factory=list)


def greenhouse(board: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true")
    return [Job("greenhouse", board, j["title"], (j.get("location") or {}).get("name", ""), j["absolute_url"],
                _text(j.get("content", ""))) for j in data.get("jobs", [])]


def lever(company: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://api.lever.co/v0/postings/{company}?mode=json")
    out = []
    for j in data:
        lists = "\n".join(f"{x.get('text', '')}\n{_text(x.get('content', ''))}" for x in j.get("lists", []))
        out.append(Job("lever", company, j["text"], (j.get("categories") or {}).get("location", ""),
                       j["hostedUrl"] + "/apply", f"{j.get('descriptionPlain', '')}\n{lists}"))
    return out


def ashby(org: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://api.ashbyhq.com/posting-api/job-board/{org}")
    return [Job("ashby", org, j["title"], j.get("location", ""), j.get("applyUrl") or j["jobUrl"],
                j.get("descriptionPlain") or _text(j.get("descriptionHtml", ""))) for j in data.get("jobs", [])]


SOURCES = {"greenhouse": greenhouse, "lever": lever, "ashby": ashby}


def find(boards: dict[str, list[str]], jf: JobFit, title: str = "", location: str = "",
         skip: tuple[str, ...] = ("low",), fetch: Fetch = _fetch_json) -> list[Job]:
    """Collect postings from {"greenhouse": [...], "lever": [...], "ashby": [...]}, keep those whose
    title and location match the regexes, score them, drop verdicts in `skip`, best first."""
    t_re, l_re = re.compile(title or ".", re.IGNORECASE), re.compile(location or ".", re.IGNORECASE)
    jobs: list[Job] = []
    for kind, names in boards.items():
        for name in names:
            try:
                jobs += [j for j in SOURCES[kind](name, fetch) if t_re.search(j.title) and l_re.search(j.location)]
            except Exception as e:  # noqa: BLE001 - one dead board must not stop the search
                log.warning("board %s/%s failed: %s", kind, name, e)
    rank = {"high": 0, "medium": 1, "unclear": 2, "low": 3}
    for j in jobs:
        r = jf.analyze(f"{j.title}\n{j.text}", with_letter=False)
        j.verdict, j.score, j.reason, j.gaps = r.verdict, r.score, r.verdict_reason, r.gaps
    jobs = [j for j in jobs if j.verdict not in skip]
    return sorted(jobs, key=lambda j: (rank[j.verdict], -j.score))


def to_dicts(jobs: list[Job]) -> list[dict]:
    return [asdict(j) for j in jobs]
