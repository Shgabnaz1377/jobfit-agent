"""Never apply twice: companies and URLs already handled, from any log you keep.

Reads, in any mix:
  applications.jsonl            JobFit's own log (url, company, status)
  history.txt                   "date|Company|status|note" lines
  anything.csv                  a "company" column (and "status", "url" if present)
  companies.txt                 one company name per line
A company counts as done for any status except closed / failed / expired.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

NOT_DONE = {"closed", "failed", "expired", "error", "info", "note"}  # info / note lines are not applications
_SUFFIX = re.compile(r"\b(s\.?r\.?l|s\.?p\.?a|inc|ltd|llc|gmbh|ag|bv|sas|sa|plc|group|italia|technologies|"
                     r"technology|labs|hq|io|ai)\b\.?", re.IGNORECASE)


def norm(name: str) -> str:
    """'Prima Assicurazioni S.p.A.' -> 'primaassicurazioni'; board slug 'prima' still matches it."""
    name = re.sub(r"\(.*?\)", "", name or "")
    return re.sub(r"[^a-z0-9]", "", _SUFFIX.sub("", name.lower()))


class History:
    def __init__(self) -> None:
        self.companies: set[str] = set()
        self.urls: set[str] = set()

    def add(self, company: str = "", url: str = "", status: str = "applied") -> None:
        if (status or "").strip().lower() in NOT_DONE:
            return
        # "Acme / Globex", "Acme, Globex", "Acme BI Engineer + Globex ...": one line, several companies.
        for part in re.split(r"\s+/\s+|,\s+|\s+\+\s+", company or ""):
            if (n := norm(part)) and len(n) >= 3:
                self.companies.add(n)
        if url:
            self.urls.add(url.split("?")[0].rstrip("/"))

    def done(self, company: str = "", url: str = "") -> bool:
        if url and url.split("?")[0].rstrip("/") in self.urls:
            return True
        n = norm(company)
        if len(n) < 3:
            return False
        return any(n == c or (min(len(n), len(c)) >= 4 and (c.startswith(n) or n.startswith(c)))
                   for c in self.companies)

    @classmethod
    def load(cls, paths: list[str | Path]) -> History:
        h = cls()
        for p in map(Path, paths):
            if not p.exists():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            if p.suffix == ".jsonl":
                for line in filter(str.strip, text.splitlines()):
                    d = json.loads(line)
                    h.add(d.get("company", ""), d.get("url", ""), d.get("status", "applied"))
            elif p.suffix == ".csv":
                for row in csv.DictReader(text.splitlines()):
                    row = {k.strip().lower(): (v or "") for k, v in row.items() if k}
                    h.add(row.get("company", ""), row.get("url", ""), row.get("status", "applied"))
            else:
                for line in filter(str.strip, text.splitlines()):
                    parts = [x.strip() for x in line.split("|")]
                    if len(parts) >= 3:
                        h.add(parts[1], status=parts[2])
                    else:
                        h.add(parts[0])
        return h
