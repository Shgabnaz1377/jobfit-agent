"""`jobfit daily`: one run a day, from new ads to a report you read with your coffee.

1. Search the boards in the config and score every ad against the CV.
2. Drop jobs already seen on an earlier day, and companies already applied to
   (JobFit's log plus every history file in the config, so a second tool that
   applies for you can share the same log).
3. Apply: "high" fits are submitted only with --submit and only when every
   required field has a sourced answer; everything else is filled and left for you.
4. Write reports/<date>.md and reports/<date>.html next to the config: applied,
   waiting for you (with the questions and CV drafts), skipped and why, new fits.

A lock file stops two runs (for example cron and a manual run) from applying at
the same time. Reports stay next to your config; nothing is published.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .find import Job

SECTIONS = (
    ("applied", "Applied today"),
    ("needs_you", "Waiting for you"),
    ("filled", "Filled, not sent (review and press submit)"),
    ("skipped", "Skipped by the agent"),
    ("failed", "Could not open or fill"),
)


@dataclass
class DailyResult:
    date: str
    found: int = 0
    new: list[Job] = field(default_factory=list)
    already: list[Job] = field(default_factory=list)
    results: list[Any] = field(default_factory=list)  # ApplyResult
    not_eligible: list[tuple[Job, str]] = field(default_factory=list)


# "Remote - US", "Remote (United States)": remote, but not from where you can work.
ELSEWHERE = re.compile(r"\b(us|usa|u\.s\.|united states|canada|latam|latin america|brazil|mexico|india|apac|"
                       r"australia|americas|north america|singapore|japan|pacific|eastern time|argentina|colombia|chile|peru|"
                       r"south africa|nigeria|kenya|philippines|vietnam|indonesia|pakistan|china|korea|"
                       r"san francisco|bay area|san mateo|new york|nyc|seattle|austin|boston|chicago|toronto|"
                       r"vancouver|montreal|los angeles|denver|atlanta)\b",
                       re.IGNORECASE)
EUROPE = re.compile(r"europe|emea|\beu\b|\beea\b", re.IGNORECASE)
# "must be legally eligible to work in France, Belgium, or Spain", "right to work in the U.K."
ELIGIBLE = re.compile(r"(eligib\w*|authori[sz]ed|right|permitted|allowed|able)\s+to\s+(legally\s+)?work\s+"
                      r"(in|from)\s+(?P<where>[^;\n]{2,80})", re.IGNORECASE)


def permit_gap(job: Job, authorized_in: list[str]) -> str:
    """Why you could not take this job with the work permits in the profile, or "" when nothing says so.
    Only explicit statements count; "eligible to work in the EU" is left for you to judge."""
    if not authorized_in:
        return ""
    from .apply import PLACES

    allowed = [a.lower() for a in authorized_in]

    def ok(text: str) -> bool:
        return any(a in text.lower() for a in allowed)

    if ELSEWHERE.search(job.location) and not (ok(job.location) or EUROPE.search(job.location)):
        return f"located in {job.location}"
    for m in ELIGIBLE.finditer(job.text):
        where = re.split(r"\.\s+(?=[A-Z])|\.$", m.group("where"))[0]  # this sentence only; keeps "U.K."
        named = PLACES.findall(where)
        if named and not ok(where):
            return f"asks for the right to work in {', '.join(dict.fromkeys(n for n in named))}"
    return ""


@contextmanager
def lock(path: Path, stale_after: float = 6 * 3600):
    """One run at a time. A lock older than `stale_after` seconds is from a crashed run."""
    if path.exists() and time.time() - path.stat().st_mtime < stale_after:
        raise RuntimeError(f"another run holds {path}; delete it if that run crashed")
    path.write_text(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def load_seen(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pick(jobs: Iterable[Job], seen: dict[str, str], done, verdicts: tuple[str, ...],
         limit: int) -> tuple[list[Job], list[Job], list[Job]]:
    """-> (new jobs, already applied/handled, jobs to apply to now).
    Use `later()` for the fits that did not fit under `limit`."""
    new = [j for j in jobs if j.url not in seen]
    already = [j for j in new if done(j.company, j.url)]
    todo = [j for j in new if j not in already and j.verdict in verdicts]
    todo.sort(key=lambda j: (j.verdict != "high", -j.score))
    one_each, companies = [], set()
    for j in todo:  # the best job per company only: one application per company
        if j.company.lower() not in companies:
            companies.add(j.company.lower())
            one_each.append(j)
    return new, already, one_each[:limit]


def later(new: list[Job], already: list[Job], todo: list[Job], verdicts: tuple[str, ...]) -> list[Job]:
    """Good fits not tried today (over the limit): keep them unseen so the next run tries them."""
    tried = {j.company.lower() for j in todo}
    return [j for j in new if j not in already and j.verdict in verdicts and j.company.lower() not in tried]


def report_markdown(day: DailyResult) -> str:
    out = [f"# JobFit daily, {day.date}", "",
           (f"{day.found} matching ads on your boards, {len(day.new)} new since the last run, "
            f"{len(day.already)} at companies you already applied to or handled (left alone)."), ""]
    if not day.found:
        out += [("**No ads came back.** Either nothing new matches, or the job boards could not be reached "
                 "from this machine (the run output names each board that failed)."), ""]
    if day.not_eligible:
        out += ["## Not applied: outside where you can work", ""]
        out += [f"- **{j.company}**: [{j.title}]({j.url}) · {why}" for j, why in day.not_eligible[:15]]
        out.append("")
    for status, heading in SECTIONS:
        rows = [r for r in day.results if r.status == status]
        if not rows:
            continue
        out += [f"## {heading} ({len(rows)})", ""]
        for r in rows:
            out.append(f"- **{r.company}**: [{r.title}]({r.url}) · {r.verdict} {r.score:.0f}/100 · {r.reason}")
            out += [f"  - needs you: {n}" for n in r.needs_you]
            out += [f"  - draft for \"{d['label'][:80]}\": {d['value']}"
                    for d in r.decisions if d.get("action") == "ask" and d.get("value")]
        out.append("")
    applied_to = {r.url for r in day.results}
    rest = [j for j in day.new if j.url not in applied_to and j not in day.already]
    if rest:
        out += [f"## Other new ads ({len(rest)})", ""]
        for j in rest:
            out.append(f"- {j.verdict} {j.score:.0f} · **{j.company}**: [{j.title}]({j.url}) · {j.reason}")
            if j.verdict == "unclear":
                # The lines it could not read: what a person (or an LLM) should judge.
                out += [f"  - not understood: {line}" for line in j.unread]
    return "\n".join(out) + "\n"


def report_html(md: str) -> str:
    """A tiny Markdown subset (headings, bullets, bold, links) into a readable page."""
    import re

    body = []
    for line in md.splitlines():
        text = html.escape(line.lstrip("- ").lstrip("# "))
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"\[(.+?)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', text)
        if line.startswith("# "):
            body.append(f"<h1>{text}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{text}</h2>")
        elif line.startswith("  - "):
            body.append(f'<li class="sub">{text}</li>')
        elif line.startswith("- "):
            body.append(f"<li>{text}</li>")
        elif line:
            body.append(f"<p>{text}</p>")
    style = ("body{font:15px/1.5 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 16px;"
             "color:#1b2130}h2{margin-top:28px;border-bottom:1px solid #dde;padding-bottom:4px}"
             "li{margin:6px 0;list-style:none}li.sub{margin-left:22px;color:#556;font-size:.92em}a{color:#3949c9}")
    return f"<!doctype html><meta charset=utf-8><title>JobFit daily</title><style>{style}</style>" + "\n".join(body)


def run_daily(cfg: dict, base: Path, jf, *, submit: bool = False, limit: int = 10,
              include_unclear: bool = False, show: bool = False, finder=None, applier=None) -> DailyResult:
    from .find import find
    from .history import History

    day = DailyResult(date=time.strftime("%Y-%m-%d"))
    log = base / cfg.get("log", "applications.jsonl")
    seen_path = base / cfg.get("seen", "seen.json")
    with lock(base / "jobfit.lock"):
        jobs = (finder or find)(cfg.get("boards", {}), jf, cfg.get("title", ""), cfg.get("location", ""))
        day.found = len(jobs)
        history = History.load([log, *(base / h for h in cfg.get("history", []))])
        for name in cfg.get("skip_companies", []):
            history.add(name)
        seen = load_seen(seen_path)
        verdicts = ("high", "medium", "unclear") if include_unclear else ("high", "medium")
        authorized = (cfg.get("profile") or {}).get("authorized_in", [])
        day.not_eligible = [(j, why) for j in jobs if (why := permit_gap(j, authorized))]
        blocked = {j.url for j, _ in day.not_eligible}
        day.new, day.already, todo = pick([j for j in jobs if j.url not in blocked], seen, history.done,
                                          verdicts, limit)
        if todo:
            runner = applier or _browser(cfg, base, jf, log, show)
            with runner:
                for j in todo:
                    # Only a strong fit is ever sent without you; the rest wait in the report.
                    r = runner.apply(j.url, f"{j.title}\n{j.text}", company=j.company,
                                     submit=submit and j.verdict == "high", location=j.location)
                    history.add(j.company, j.url, r.status)
                    day.results.append(r)
        # A job is "seen" once it was judged or tried. Fits over the limit and pages that failed to
        # open stay unseen, so tomorrow's run tries them again instead of dropping them for good.
        retry = {j.url for j in later(day.new, day.already, todo, verdicts)}
        retry |= {r.url for r in day.results if r.status == "failed"}
        seen.update({j.url: day.date for j in day.new if j.url not in retry})
        seen_path.write_text(json.dumps(seen, indent=0), encoding="utf-8")
        reports = base / cfg.get("reports", "reports")
        reports.mkdir(exist_ok=True)
        md = report_markdown(day)
        (reports / f"{day.date}.md").write_text(md, encoding="utf-8-sig")  # BOM: Windows tools read it as UTF-8
        (reports / f"{day.date}.html").write_text(report_html(md), encoding="utf-8")
    return day


def _browser(cfg: dict, base: Path, jf, log: Path, show: bool):
    from .apply import Profile
    from .browser import BrowserApplier

    return BrowserApplier(jf, Profile.model_validate(cfg["profile"]), base / cfg["cv_en"],
                          base / cfg["cv_it"] if cfg.get("cv_it") else None, log_path=log,
                          headless=not show, executable_path=cfg.get("chrome"),
                          user_data_dir=base / cfg["browser_profile"] if cfg.get("browser_profile") else None)
