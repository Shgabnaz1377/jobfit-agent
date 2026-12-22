import json
import shutil
from pathlib import Path

import pytest

from jobfit.apply import Profile
from jobfit.find import find
from jobfit.pipeline import JobFit

FORMS = Path(__file__).parent / "fixtures" / "forms"
CHROME = shutil.which("google-chrome") or shutil.which("chrome")
AD = "Backend Engineer\nRequirements:\n- Python and Django\n- Docker and PostgreSQL\n"
JF = JobFit(use_llm=False)


def profile(**years):
    return Profile(full_name="Ada Lovelace", email="ada@example.com", work_authorization="Yes",
                   years={"python": 3, **years})


@pytest.fixture
def applier(tmp_path):
    pytest.importorskip("playwright")
    if not CHROME:
        pytest.skip("Chrome not installed")
    from jobfit.browser import BrowserApplier

    cv = tmp_path / "cv.pdf"
    cv.write_bytes(b"%PDF-1.4 test")

    def make(p):
        return BrowserApplier(JF, p, cv_en=cv, log_path=tmp_path / "log.jsonl", executable_path=CHROME)
    return make


def test_listing_to_form_dry_run_stops_on_unknown_number(applier, tmp_path):
    with applier(profile()) as run:
        r = run.apply((FORMS / "listing.html").as_uri(), AD)
    assert r.status == "needs_you"
    assert any("Kubernetes" in n for n in r.needs_you)  # never guessed
    by = {d["label"]: d for d in r.decisions}
    assert by["Email"]["source"] == "profile: email"
    assert by["Resume/CV"]["action"] == "attach"
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert log[0]["status"] == "needs_you"


def test_submit_only_when_everything_is_answered(applier):
    with applier(profile(kubernetes=3)) as run:
        dry = run.apply((FORMS / "form.html").as_uri(), AD)
        real = run.apply((FORMS / "form.html").as_uri(), AD, submit=True)
    assert dry.status == "filled"
    assert real.status == "applied"


def test_required_nationality_skips_the_job(applier):
    with applier(profile()) as run:
        r = run.apply((FORMS / "nationality.html").as_uri(), AD)
    assert r.status == "skipped" and "protected" in r.reason and not r.decisions


def test_captcha_goes_to_a_person(applier):
    with applier(profile()) as run:
        r = run.apply((FORMS / "captcha.html").as_uri(), AD)
    assert r.status == "needs_you" and "CAPTCHA" in r.reason


def test_find_ranks_and_drops_low():
    def fake(url):
        if "greenhouse" in url:
            return {"jobs": [
                {"title": "Backend Engineer", "location": {"name": "Remote, Europe"}, "absolute_url": "https://x/1",
                 "content": "&lt;ul&gt;&lt;li&gt;Python and Django&lt;/li&gt;&lt;li&gt;Docker and PostgreSQL&lt;/li&gt;"
                            "&lt;li&gt;REST APIs&lt;/li&gt;&lt;/ul&gt;"},
                {"title": "Java Engineer", "location": {"name": "Remote, Europe"}, "absolute_url": "https://x/2",
                 "content": "Requirements:\n- 3 years of Java\n- Docker\n- PostgreSQL"},
                {"title": "Office Manager", "location": {"name": "Milan"}, "absolute_url": "https://x/3", "content": ""},
            ]}
        return {"jobs": []}

    jobs = find({"greenhouse": ["acme"], "ashby": ["none"]}, JF, title="engineer", location="europe", fetch=fake)
    assert [j.title for j in jobs] == ["Backend Engineer"] and jobs[0].verdict == "high"
