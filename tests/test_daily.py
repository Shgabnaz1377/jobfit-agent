from dataclasses import dataclass, field

from jobfit.daily import run_daily
from jobfit.find import Job
from jobfit.pipeline import JobFit


@dataclass
class FakeResult:
    url: str
    status: str
    company: str
    title: str = "Engineer"
    verdict: str = "high"
    score: float = 80
    reason: str = "ok"
    needs_you: list = field(default_factory=list)
    decisions: list = field(default_factory=list)


class FakeApplier:
    def __init__(self):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply(self, url, ad, company="", submit=False, location=""):
        self.calls.append((url, submit))
        return FakeResult(url, "applied" if submit else "needs_you", company,
                          needs_you=["Salary expectations"] if not submit else [],
                          decisions=[{"action": "ask", "label": "Why us?", "value": "Built X."}])


def job(company, url, verdict, score=70):
    return Job("ashby", company, f"{company} engineer", "Remote", url, "Python", verdict, score, "r")


def test_daily_applies_once_per_company_skips_history_and_seen(tmp_path):
    (tmp_path / "old.csv").write_text("company,status\nOldCo,applied\n")
    cfg = {"history": ["old.csv"], "log": "log.jsonl"}
    jobs = [job("Acme", "https://x/a1", "high", 90), job("Acme", "https://x/a2", "high", 80),
            job("OldCo", "https://x/o", "high"), job("Beta", "https://x/b", "medium"),
            job("Gamma", "https://x/g", "low")]
    fake = FakeApplier()
    jf = JobFit(use_llm=False)
    day = run_daily(cfg, tmp_path, jf, submit=True, finder=lambda *a: jobs, applier=fake)
    # best Acme job sent (high), Beta only filled (medium never sent alone), OldCo and the low left alone
    assert fake.calls == [("https://x/a1", True), ("https://x/b", False)]
    assert [j.company for j in day.already] == ["OldCo"]
    md = (tmp_path / "reports" / f"{day.date}.md").read_text()
    assert "Applied today (1)" in md and "Waiting for you (1)" in md and "Salary expectations" in md
    assert "Built X." in md and (tmp_path / "reports" / f"{day.date}.html").exists()
    # second run the same day: every ad has been seen, nothing applied twice
    fake2 = FakeApplier()
    day2 = run_daily(cfg, tmp_path, jf, submit=True, finder=lambda *a: jobs, applier=fake2)
    assert fake2.calls == [] and day2.new == []
    assert not (tmp_path / "jobfit.lock").exists()
