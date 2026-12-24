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



def test_daily_leaves_jobs_outside_your_work_permit(tmp_path):
    """'Remote - US' passes a 'remote' location filter, and 'must be legally eligible to work in France,
    Belgium, or Spain' rules the job out for a permit in Italy: neither is applied to; both are reported."""
    from jobfit.daily import permit_gap

    us = Job("ashby", "A", "Engineer", "Remote - United States", "u1", "Python", "high", 90, "r")
    fr = Job("ashby", "B", "Engineer", "Anywhere in France", "u2",
             "Location: You must be legally eligible to work in France, Belgium, or Spain.", "high", 90, "r")
    eu = Job("ashby", "C", "Engineer", "Remote - Europe or US", "u3", "Eligible to work in the EU.", "high", 90, "r")
    it = Job("ashby", "D", "Engineer", "Milan, Italy", "u4", "Right to work in Italy. We have an office in London.",
             "high", 90, "r")
    uk = Job("ashby", "E", "Engineer", "London", "u5", "Applicants must be authorised to work in the U.K. to apply.")
    assert "U.K." in permit_gap(uk, ["Italy"])
    assert permit_gap(us, ["Italy"]) and permit_gap(fr, ["Italy"])
    assert not permit_gap(eu, ["Italy"]) and not permit_gap(it, ["Italy"]) and not permit_gap(us, [])
    applier = FakeApplier()
    cfg = {"boards": {}, "profile": {"authorized_in": ["Italy"]}}
    day = run_daily(cfg, tmp_path, JobFit(use_llm=False), submit=True, finder=lambda *a: [us, fr, eu, it], applier=applier)
    assert [u for u, _ in applier.calls] == ["u3", "u4"]
    md = (tmp_path / "reports" / f"{day.date}.md").read_text()
    assert "outside where you can work" in md and "France" in md



def test_history_lines_naming_several_companies(tmp_path):
    from jobfit.history import History

    log = tmp_path / "log.txt"
    log.write_text("2026-01-02|Acme / Globex / Initech|skip|x\n2026-01-02|Umbrella, Hooli|hold|x\n"
                   "2026-01-03|Vandelay BI Engineer + Stark Industries Data Scientist|hold|x\n"
                   "2026-01-03|Wonka|info|board checked, nothing applied\n")
    h = History.load([log])
    for company in ("Globex", "Initech", "Hooli", "Stark Industries", "Acme", "Vandelay"):
        assert h.done(company), company
    assert not h.done("Wonka")


def test_daily_keeps_fits_over_the_limit_and_failed_pages_for_the_next_run(tmp_path):
    class Failing(FakeApplier):
        def apply(self, url, ad, company="", submit=False, location=""):
            self.calls.append((url, submit))
            return FakeResult(url, "failed" if company == "A" else "needs_you", company)

    jobs = [job("A", "https://x/a", "high", 90), job("B", "https://x/b", "medium", 80),
            job("C", "https://x/c", "medium", 70), job("D", "https://x/d", "low")]
    jf = JobFit(use_llm=False)
    first = Failing()
    run_daily({}, tmp_path, jf, limit=2, finder=lambda *a: jobs, applier=first)
    assert [u for u, _ in first.calls] == ["https://x/a", "https://x/b"]
    second = Failing()
    run_daily({}, tmp_path, jf, limit=2, finder=lambda *a: jobs, applier=second)
    # A failed to open and C did not fit under the limit: both are tried again; B and the low D are not
    assert [u for u, _ in second.calls] == ["https://x/a", "https://x/c"]
