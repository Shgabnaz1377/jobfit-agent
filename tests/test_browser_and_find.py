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


def test_history_skips_companies_and_urls_from_any_log(tmp_path):
    from jobfit.history import History

    (tmp_path / "h.txt").write_text("2026-12-21|Prima Assicurazioni S.p.A.|applied|form\n"
                                    "2026-12-21|TMC|closed|expired\n")
    (tmp_path / "a.csv").write_text("company,url,status\nMollie,https://x/9,skipped\n")
    (tmp_path / "log.jsonl").write_text(json.dumps({"company": "acme", "url": "https://y/1", "status": "applied"}) + "\n")
    h = History.load([tmp_path / "h.txt", tmp_path / "a.csv", tmp_path / "log.jsonl", tmp_path / "missing.txt"])
    assert h.done("prima") and h.done("mollie") and h.done(url="https://y/1/")
    assert not h.done("tmc")  # closed ads may come back
    assert not h.done("primer") and not h.done("ab")


REAL = Path(__file__).parent / "fixtures" / "real_forms"


def _decisions(name):
    from jobfit.browser import BrowserApplier, required_protected

    fields = json.loads((REAL / f"{name}.json").read_text())
    ba = BrowserApplier(JF, profile(), cv_en=FORMS / "form.html", log_path=Path("/dev/null"))
    rep = JF.analyze(AD)
    decided = {f["label"]: ba._decide(f, rep, FORMS / "form.html") for f in fields}
    return required_protected(fields), _Prefix(decided)


class _Prefix(dict):
    def __getitem__(self, start):
        return next(v for k, v in self.items() if k.startswith(start))


def test_real_greenhouse_form_with_required_citizenship_is_skipped():
    protected, _ = _decisions("elastic-aiobs")
    assert protected and "citizenship" in protected[0]


def test_real_forms_consent_and_protected_questions():
    protected, d = _decisions("monzo-backend3")
    assert not protected
    assert d["Keeping your data safe is really importan"].value == "Yes"           # privacy: agree
    assert d["By checking this box, I consent to Monzo "].action == "refuse"      # demographics: no
    assert d["How would you describe your gender ident"].action == "refuse"
    assert d["Do you consider yourself to be neurodiver"].action == "refuse"
    assert d["What's the most interesting project you'"].action == "ask"         # never invented
    _, d = _decisions("pigment-growth")
    assert d["Yes, Pigment can contact me about future"].action == "refuse"       # talent pool: no
    assert d["He/him"].action != "fill"  # pronoun choice is left to the person
    _, d = _decisions("photoroom-ml")
    assert d["Data Consent"].value == "I agree"


def test_searchable_dropdowns_pick_a_real_option_and_extra_consent_stays_off(applier):
    p = profile()
    p.country = "Italy"
    with applier(p) as run:
        r = run.apply((FORMS / "combobox.html").as_uri(), AD)
    by = {d["label"]: d for d in r.decisions}
    assert by["Country"]["action"] == "fill" and by["Country"]["value"] == "Italy"
    assert by["Please confirm you have read our Privacy Notice"]["action"] == "fill"
    assert by["I consent to the processing of my demographic data"]["action"] == "refuse"
    assert "Country" not in " ".join(r.needs_you)
    assert len([d for d in r.decisions if d["label"] == "Country"]) == 1  # hidden mirror input ignored


def test_board_fetch_falls_back_to_chrome_when_python_cannot_resolve(monkeypatch):
    import urllib.error

    from jobfit import find as F

    calls = []

    def no_dns(url):
        calls.append(("python", url))
        raise urllib.error.URLError(OSError(11001, "getaddrinfo failed"))

    class FakeChrome:
        def __init__(self, *a):
            pass

        def __call__(self, url):
            calls.append(("chrome", url))
            return {"jobs": []}

        def close(self):
            pass

    monkeypatch.setattr(F, "_urllib_json", no_dns)
    monkeypatch.setattr(F, "BrowserFetch", FakeChrome)
    auto = F.AutoFetch()
    assert auto("https://a/1") == {"jobs": []} and auto("https://a/2") == {"jobs": []}
    assert calls == [("python", "https://a/1"), ("chrome", "https://a/1"), ("chrome", "https://a/2")]


def test_board_fetch_uses_chrome_after_403_and_waits_for_dns(monkeypatch):
    """24 Dec on the PC: Ashby (behind Cloudflare) answered 403 to Python, and at 09:00, right after
    the computer woke, nothing resolved for a while."""
    import socket
    import urllib.error

    from jobfit import find as F

    def forbidden(url):
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    class FakeChrome:
        def __init__(self, *a):
            pass

        def __call__(self, url):
            return {"jobs": []}

        def close(self):
            pass

    monkeypatch.setattr(F, "_urllib_json", forbidden)
    monkeypatch.setattr(F, "BrowserFetch", FakeChrome)
    assert F.AutoFetch()("https://a/1") == {"jobs": []}

    def dead(url):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(F, "_urllib_json", dead)
    with pytest.raises(urllib.error.HTTPError):
        F.AutoFetch()("https://a/2")  # a dead board stays an error

    tries = []

    def flaky(host, port):
        tries.append(host)
        if len(tries) < 3:
            raise socket.gaierror(11001, "getaddrinfo failed")
        return []

    monkeypatch.setattr(socket, "getaddrinfo", flaky)
    assert F.wait_for_network(tries=5, delay=0) and len(tries) == 3


def test_browser_fetch_reads_json_with_real_chrome(tmp_path):
    import http.server
    import threading

    from jobfit.find import BrowserFetch

    (tmp_path / "jobs.json").write_text('{"jobs": [{"title": "Engineer"}]}')
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(tmp_path), **k)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not CHROME:
        pytest.skip("needs Chrome")
    bf = BrowserFetch(executable_path=CHROME)
    try:
        assert bf(f"http://127.0.0.1:{srv.server_port}/jobs.json") == {"jobs": [{"title": "Engineer"}]}
    finally:
        bf.close()
        srv.shutdown()


def test_real_form_temporal_ashby_names_and_company_names_in_labels():
    """Temporal (Ashby): 'Preferred First & Last Name' is the full name, and 'How did you hear
    about Temporal?' must not match 'ral' (Italian for salary) inside 'Temporal'."""
    from jobfit.apply import ApplyAgent, FormField

    agent = ApplyAgent(JF, profile().model_copy(update={"salary": "40000", "city": "Padova, Italy"}))
    rep = JF.analyze(AD)
    fields = json.loads((Path(__file__).parent / "fixtures" / "real_forms" / "temporal-sdk.json").read_text())
    by = {f["label"][:30]: f for f in fields}

    def dec(prefix):
        f = next(v for k, v in by.items() if k.startswith(prefix))
        from jobfit.browser import KIND_TO_TYPE

        return agent.decide(FormField(id=f["id"], label=f["label"], type=KIND_TO_TYPE.get(f["kind"], f["kind"]),
                                      options=f["options"], required=f["required"]), rep)

    assert dec("Preferred First").value == "Ada Lovelace"
    assert dec("How did you hear").action == "ask"
    assert dec("Preferred Pronouns").action != "fill"
    auth = dec("Are you legally")
    assert auth.action == "fill" and auth.value.startswith("Yes, and I will not require")
    assert agent.decide(FormField(id="n", label="Nome e cognome"), rep).value == "Ada Lovelace"


def test_real_form_musixmatch_lever_custom_questions():
    """Musixmatch (Lever): yes/no and preference questions get no CV draft and no salary number."""
    from jobfit.apply import ApplyAgent, FormField
    from jobfit.browser import KIND_TO_TYPE

    agent = ApplyAgent(JF, profile().model_copy(update={"salary": "40000"}))
    rep = JF.analyze(AD)
    fields = json.loads((Path(__file__).parent / "fixtures" / "real_forms" / "musixmatch-backend.json").read_text())
    dec = {f["label"]: agent.decide(FormField(id=f["id"], label=f["label"], type=KIND_TO_TYPE.get(f["kind"], f["kind"]),
                                              options=f["options"], required=f["required"]), rep) for f in fields}
    salary = dec["Is the salary range in line with your expectations?"]
    assert salary.action == "ask" and not salary.value
    assert not dec["What matters most to you in your next role?"].value
    assert dec["Are you eligible to work in Italy?"].value == "Yes"


def test_lever_custom_question_labels_are_read_from_the_card(applier):
    with applier(profile()) as run:
        r = run.apply((FORMS / "lever_cards.html").as_uri(), AD)
    labels = [d["label"] for d in r.decisions]
    assert "Is the salary range in line with your expectations?" in labels
    assert "Which working setup do you prefer?" in labels
    by = {d["label"]: d for d in r.decisions}
    assert by["Are you eligible to work in Italy?"]["value"] == "Yes"
    assert by["Is the salary range in line with your expectations?"]["action"] == "ask"


def test_real_form_sentry_race_conditions_and_required_pronouns():
    """Sentry (Ashby): 'race conditions' is not a question about race; a required pronouns field
    is never filled and leaves the application for the person, but does not skip the job."""
    from jobfit.apply import ApplyAgent, FormField
    from jobfit.browser import KIND_TO_TYPE, required_protected

    fields = json.loads((Path(__file__).parent / "fixtures" / "real_forms" / "sentry-size.json").read_text())
    agent = ApplyAgent(JF, profile())
    rep = JF.analyze(AD)
    pipeline_q = next(f for f in fields if f["label"].startswith("Describe a time"))
    d = agent.decide(FormField(id="x", label=pipeline_q["label"], type="textarea", required=True), rep)
    assert "Protected" not in d.reason
    pron = next(f for f in fields if f["label"] == "Pronouns")
    assert agent.decide(FormField(id="p", label="Pronouns", type=KIND_TO_TYPE.get(pron["kind"], pron["kind"]),
                                  required=True), rep).action != "fill"
    assert required_protected(fields) == []
    assert required_protected([{"label": "Nationality", "required": True}]) == ["Nationality"]
    assert not agent.decide(FormField(id="t", label="Experience with tracing infrastructure (OpenTelemetry)"),
                            rep).reason.startswith("Protected")


def test_real_form_figma_work_permit_depends_on_the_job_country():
    """Figma London (Greenhouse): 'authorized to work in the country for which you applied' must
    not be answered Yes from an Italian permit. Same question for a Milan job is answered."""
    from jobfit.apply import ApplyAgent, FormField

    agent = ApplyAgent(JF, profile().model_copy(update={"authorized_in": ["Italy"], "city": "Padova, Italy"}))
    rep = JF.analyze(AD)
    q = FormField(id="a", label="Are you authorized to work in the country for which you applied?", type="select",
                  options=["Yes", "No"], required=True)
    agent.job_location = "London, United Kingdom"
    assert agent.decide(q, rep).action == "ask"
    agent.job_location = "Milan, Italy"
    assert agent.decide(q, rep).value == "Yes"
    agent.job_location = ""
    assert agent.decide(q, rep).action == "ask"  # unknown country: never guessed
    uk = FormField(id="b", label="Do you have the right to work in the UK?", type="select", options=["Yes", "No"])
    agent.job_location = "Remote"
    assert agent.decide(uk, rep).action == "ask"
    fields = json.loads((Path(__file__).parent / "fixtures" / "real_forms" / "figma-ai-product.json").read_text())
    from jobfit.browser import required_protected

    assert required_protected(fields) == []  # gender / veteran are optional there



def test_real_form_deliveroo_programming_languages_and_uk_sponsorship():
    """Deliveroo (Greenhouse): 'Which programming languages have you used...' was filled with the
    spoken languages; 'visa sponsorship to work in the United Kingdom' was answered from an Italian
    permit. Required race question: the job is skipped by rule."""
    from jobfit.apply import ApplyAgent, FormField
    from jobfit.browser import KIND_TO_TYPE, required_protected

    fields = json.loads((Path(__file__).parent / "fixtures" / "real_forms" / "deliveroo-bi.json").read_text())
    assert required_protected(fields)
    agent = ApplyAgent(JF, profile().model_copy(update={"authorized_in": ["Italy"], "languages": "Italian, English"}))
    rep = JF.analyze(AD)
    by_label = {f["label"][:20]: agent.decide(FormField(id=f["id"], label=f["label"], options=f["options"],
                                                         type=KIND_TO_TYPE.get(f["kind"], f["kind"]),
                                                         required=f["required"]), rep) for f in fields}
    prog = by_label["Which programming la"]
    assert "Italian" not in (prog.value or "") and prog.action == "ask"
    assert by_label["Do you require visa "].action == "ask"
    spoken = agent.decide(FormField(id="x", label="Which languages do you speak?"), rep)
    assert spoken.action == "fill" and "Italian" in spoken.value


def test_boards_read_second_offices_remote_flag_and_hidden_postings():
    """A job in 'New York' with a second office in Milan, or flagged remote, must reach the location
    filter with those places; an unlisted Ashby posting is not offered."""
    from jobfit.find import ashby, lever

    milan = {"postalAddress": {"addressCountry": "Italy"}}
    data = {"jobs": [
        {"title": "AI Engineer", "location": "New York", "jobUrl": "u1", "descriptionPlain": "x",
         "secondaryLocations": [{"location": "Milan", "address": milan}]},
        {"title": "Data Engineer", "location": "Berlin", "isRemote": True, "jobUrl": "u2", "descriptionPlain": "x"},
        {"title": "Hidden", "location": "Remote", "isListed": False, "jobUrl": "u3", "descriptionPlain": "x"}]}
    jobs = ashby("acme", lambda url: data)
    assert [j.location for j in jobs] == ["New York · Milan · Italy", "Berlin · Remote"]
    lev = [{"text": "ML Engineer", "hostedUrl": "h", "workplaceType": "remote",
            "categories": {"location": "London", "allLocations": ["London", "Rome"]}}]
    assert lever("acme", lambda url: lev)[0].location == "London · Rome · Remote"


def test_an_error_after_pressing_submit_is_never_failed(applier, monkeypatch):
    """Failed jobs are tried again the next day, so an error once submit was pressed must go to a
    person to check, or the same application could be sent twice."""
    import jobfit.browser as b

    class Boom:
        def search(self, text):
            raise RuntimeError("page went away")

    monkeypatch.setattr(b, "SUCCESS_TEXT", Boom())
    with applier(profile(kubernetes=3)) as run:
        r = run.apply((FORMS / "form.html").as_uri(), AD, submit=True)
    assert r.status == "needs_you" and "after pressing submit" in r.reason
    assert any("Check whether it was sent" in n for n in r.needs_you)
