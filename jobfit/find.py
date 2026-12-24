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
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .pipeline import JobFit

log = logging.getLogger(__name__)

Fetch = Callable[[str], object]


# Cloudflare in front of some boards (Ashby) answers 403 to Python's own User-Agent.
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0 Safari/537.36")


def wait_for_network(host: str = "api.ashbyhq.com", tries: int = 20, delay: float = 30) -> bool:
    """A scheduled run right after the computer wakes can start before Wi-Fi or DNS is back.
    Wait (up to tries x delay seconds) until the host resolves, instead of failing every board."""
    import socket

    for i in range(tries):
        try:
            socket.getaddrinfo(host, 443)
            return True
        except OSError:
            if i < tries - 1:
                log.warning("no network yet (%s does not resolve); retrying in %.0fs", host, delay)
                time.sleep(delay)
    return False


def _urllib_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


class BrowserFetch:
    """Fetch JSON through Chrome. Chrome follows the computer's own proxy / VPN / PAC settings,
    which Python's urllib does not, so on office or VPN networks this works when urllib cannot
    even resolve the host name."""

    def __init__(self, executable_path: str | None = None) -> None:
        self.executable_path, self._pw, self._browser, self._page = executable_path, None, None, None

    def __call__(self, url: str) -> object:
        if self._page is None:
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            kw = {"executable_path": self.executable_path} if self.executable_path else {"channel": "chrome"}
            self._browser = self._pw.chromium.launch(headless=True, **kw)
            self._page = self._browser.new_page()
        resp = self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
        if resp is None or not resp.ok:
            raise OSError(f"HTTP {resp.status if resp else '?'} for {url}")
        return json.loads(resp.text())

    def close(self) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()
        self._pw = self._browser = self._page = None


class AutoFetch:
    """Python first; after the first network-level failure (DNS, refused, proxy) every
    later request goes through Chrome. An HTTP error such as 404 is a dead board, not
    a network problem, and does not switch."""

    def __init__(self, executable_path: str | None = None) -> None:
        self.browser: BrowserFetch | None = None
        self.executable_path = executable_path

    def __call__(self, url: str) -> object:
        if self.browser is None:
            try:
                return _urllib_json(url)
            except urllib.error.HTTPError as e:
                if e.code not in (401, 403, 429):
                    raise  # 404: a dead board, not a blocked client
                log.warning("%s refused Python (HTTP %s); using Chrome for the boards", url, e.code)
                self.browser = BrowserFetch(self.executable_path)
            except OSError as e:  # URLError, getaddrinfo, timeouts
                log.warning("Python could not reach %s (%s); using Chrome for the boards", url, e)
                self.browser = BrowserFetch(self.executable_path)
        return self.browser(url)

    def close(self) -> None:
        if self.browser:
            self.browser.close()


def _fetch_json(url: str) -> object:
    return _urllib_json(url)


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
    unread: list[str] = field(default_factory=list)


def greenhouse(board: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true")
    return [Job("greenhouse", board, j["title"], (j.get("location") or {}).get("name", ""), j["absolute_url"],
                _text(j.get("content", ""))) for j in data.get("jobs", [])]


def _places(*names: object) -> str:
    """'Remote · Milan, Italy': every place a posting names, once, so a location filter sees a second
    office or the remote flag and not only the first location."""
    out: list[str] = []
    for n in names:
        if isinstance(n, str) and n.strip() and n.strip().lower() not in (o.lower() for o in out):
            out.append(n.strip())
    return " · ".join(out)


def _country(address: object) -> str:
    return ((address or {}).get("postalAddress") or {}).get("addressCountry", "") if isinstance(address, dict) else ""


def lever(company: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://api.lever.co/v0/postings/{company}?mode=json")
    out = []
    for j in data:
        lists = "\n".join(f"{x.get('text', '')}\n{_text(x.get('content', ''))}" for x in j.get("lists", []))
        cats = j.get("categories") or {}
        where = _places(cats.get("location", ""), *(cats.get("allLocations") or []),
                        "Remote" if j.get("workplaceType") == "remote" else "")
        out.append(Job("lever", company, j["text"], where,
                       j["hostedUrl"] + "/apply", f"{j.get('descriptionPlain', '')}\n{lists}"))
    return out


def ashby(org: str, fetch: Fetch = _fetch_json) -> list[Job]:
    data = fetch(f"https://api.ashbyhq.com/posting-api/job-board/{org}")
    out = []
    for j in data.get("jobs", []):
        if j.get("isListed") is False:
            continue
        second = j.get("secondaryLocations") or []
        where = _places(j.get("location", ""), _country(j.get("address")),
                        *(x.get("location", "") for x in second if isinstance(x, dict)),
                        *(_country(x.get("address")) for x in second if isinstance(x, dict)),
                        "Remote" if j.get("isRemote") or j.get("workplaceType") == "Remote" else "")
        out.append(Job("ashby", org, j["title"], where, j.get("applyUrl") or j["jobUrl"],
                       j.get("descriptionPlain") or _text(j.get("descriptionHtml", ""))))
    return out


SOURCES = {"greenhouse": greenhouse, "lever": lever, "ashby": ashby}


def find(boards: dict[str, list[str]], jf: JobFit, title: str = "", location: str = "",
         skip: tuple[str, ...] = ("low",), fetch: Fetch | None = None) -> list[Job]:
    """Collect postings from {"greenhouse": [...], "lever": [...], "ashby": [...]}, keep those whose
    title and location match the regexes, score them, drop verdicts in `skip`, best first."""
    t_re, l_re = re.compile(title or ".", re.IGNORECASE), re.compile(location or ".", re.IGNORECASE)
    jobs: list[Job] = []
    own = fetch is None
    if own:
        wait_for_network()
    fetch = fetch or AutoFetch()
    try:
        jobs = _collect(boards, fetch, t_re, l_re)
    finally:
        if own:
            fetch.close()
    rank = {"high": 0, "medium": 1, "unclear": 2, "low": 3}
    for j in jobs:
        r = jf.analyze(f"{j.title}\n{j.text}", with_letter=False)
        j.verdict, j.score, j.reason, j.gaps = r.verdict, r.score, r.verdict_reason, r.gaps
        j.unread = list(getattr(r, "unread", []))[:6]
    jobs = [j for j in jobs if j.verdict not in skip]
    return sorted(jobs, key=lambda j: (rank[j.verdict], -j.score))


def _collect(boards, fetch, t_re, l_re) -> list[Job]:
    jobs: list[Job] = []
    for kind, names in boards.items():
        for name in names:
            try:
                jobs += [j for j in SOURCES[kind](name, fetch) if t_re.search(j.title) and l_re.search(j.location)]
            except Exception as e:  # noqa: BLE001 - one dead board must not stop the search
                log.warning("board %s/%s failed: %s", kind, name, e)
    return jobs


def to_dicts(jobs: list[Job]) -> list[dict]:
    return [asdict(j) for j in jobs]
