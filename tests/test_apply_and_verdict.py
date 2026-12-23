from jobfit.apply import SAMPLE_FORM, ApplyAgent, FormField, Profile
from jobfit.pipeline import JobFit

JF = JobFit(use_llm=False)
AD = "Backend Engineer\nRequirements:\n- 3+ years of Python and Django\n- Docker and PostgreSQL\n- REST APIs\n"
PROFILE = Profile(full_name="Ada Lovelace", email="ada@example.com", work_authorization="Yes",
                  years={"python": 3, "total": 3})


def plan(form=SAMPLE_FORM):
    return ApplyAgent(JF, PROFILE).plan(AD, form)


def by_id(p):
    return {d.field_id: d for d in p.decisions}


def test_protected_questions_are_never_filled():
    d = by_id(plan())
    assert d["nationality"].action == "refuse" and d["nationality"].value == ""
    assert d["dob"].action == "refuse"
    required = [FormField(id="n", label="Cittadinanza / Nationality", required=True)]
    only = plan(required).decisions[0]
    assert only.action == "ask" and only.value == ""


def test_numbers_come_only_from_the_profile():
    d = by_id(plan())
    assert d["py_years"].value == "3" and d["py_years"].source == "profile: years.python"
    assert d["k8s_years"].action == "ask"  # not in the profile -> never guessed


def test_yes_needs_cv_proof_and_captcha_goes_to_a_person():
    d = by_id(plan())
    assert d["rag"].action == "fill" and d["rag"].source.startswith("CV line")
    assert d["java"].action == "ask"
    assert d["captcha"].action == "ask"
    assert plan().ready is False  # the captcha is required


def test_letter_field_uses_the_grounded_letter():
    p = plan()
    assert by_id(p)["why"].action == "fill" and p.letter_grounded


def test_verdicts():
    java = JF.analyze("Backend Engineer\nRequirements:\n- 3+ years of Java\n- Docker and PostgreSQL\n- REST APIs\n")
    assert java.verdict == "low" and "java" in java.verdict_reason.lower()
    py = JF.analyze(AD)
    assert py.verdict == "high"
    vague = JF.analyze("Associate\nRequirements:\n- Great at closing deals\n- Strong negotiation track record\n"
                       "- Experience managing quotas\n- Python\n")
    assert vague.verdict == "unclear" and vague.unread


def test_a_plus_in_parentheses_only_marks_that_skill_optional():
    reqs = JF.extractor.extract("Engineer\nRequirements:\n- 3 years with Java and cloud platforms (AWS is a plus)\n")
    must = {r.skill: r.must_have for r in reqs.requirements}
    assert must["java"] is True


def test_a_plus_only_covers_its_own_sentence():
    """Cohere ML Ops (batch 12): 'Enough Linux and Kubernetes to debug production systems. Experience
    operating a GPU cluster is a plus.' made Kubernetes optional too."""
    reqs = JF.extractor.extract("Engineer\nRequirements:\n- Enough Linux and Kubernetes to debug production "
                                "systems. Experience operating a GPU cluster is a plus.\n"
                                "- 2+ years with Python, ideally with Django or FastAPI\n"
                                "- Experience with e.g. Docker. Terraform is a plus.\n")
    must = {r.skill: r.must_have for r in reqs.requirements}
    assert must["kubernetes"] and must["linux"] and not must["gpu"]
    assert must["python"] and not must["django"] and not must["fastapi"]
    assert must["docker"] and not must["terraform"]
    whole = JF.extractor.extract("Engineer\nRequirements:\n- Kubernetes is a plus.\n")
    assert not whole.requirements[0].must_have


def test_italian_nice_to_have_and_year_ranges():
    it = JF.extractor.extract("Python Engineer\nRequisiti\n- Almeno 3 anni con Python e Django\n"
                              "- Costituisce titolo preferenziale la conoscenza di Flask\n")
    must = {r.skill: r.must_have for r in it.requirements}
    assert must["python"] and not must["flask"] and it.min_years == 3
    en = JF.extractor.extract("Data Engineer\nRequirements\n- Minimum 3-5 years with ETL, Pandas and NumPy\n")
    assert en.min_years == 3 and {"etl", "pandas", "numpy"} <= en.skills()


def test_project_only_proof_is_partial_when_production_is_asked():
    r = JF.analyze("AI Engineer\nRequirements:\n- Shipped production LLM agents used by real users\n"
                   "- Python and Docker\n- PostgreSQL\n")
    llm = next(m for m in r.matches if m.requirement.skill == "llm")
    assert llm.status == "partial" and "project" in llm.note


def test_senior_titles_and_big_year_gaps_are_low():
    assert JF.analyze("Senior Backend Engineer\nRequirements:\n- Python, Django, Docker\n").verdict == "low"
    assert JF.analyze("Backend Engineer\nRequirements:\n- 6+ years with Python, Django and Docker\n").verdict == "low"


def test_core_skill_from_the_title():
    r = JF.analyze("Machine Learning Engineer\nRequirements:\n- 3+ years shipping ML models in production\n"
                   "- Python and SQL\n- Docker\n")
    assert r.verdict in ("medium", "low") and "core" in r.verdict_reason.lower() or r.verdict == "low"


def test_framework_swap_blocks_high():
    from jobfit.pipeline import JobFit
    ad = ("AI Engineer\nRequirements:\n- Python in production\n- LLMs and RAG\n- React for internal tools\n"
          "- PostgreSQL\n- Docker\n")
    r = JobFit(use_llm=False).analyze(ad, with_letter=False)
    assert r.verdict == "medium" and "react" in r.verdict_reason


def test_few_skills_none_proven_is_low_not_unclear():
    from jobfit.pipeline import JobFit
    ad = "Forward Deployed Engineer\nRequirements:\n- Deep Rust experience\n- Kafka at scale\n"
    r = JobFit(use_llm=False).analyze(ad, with_letter=False)
    assert r.verdict == "low"


def _verdict(ad):
    from jobfit.pipeline import JobFit
    return JobFit(use_llm=False).analyze(ad, with_letter=False)


def test_any_one_language_from_a_list_is_enough():
    ad = ("Support Engineer\nRequirements:\n- Basic coding in one or more languages: Java, Python, Ruby, Go\n"
          "- Linux troubleshooting\n- Docker\n- PostgreSQL\n")
    assert "Main language" not in _verdict(ad).verdict_reason


def test_required_human_language_not_in_cv_is_low():
    ad = ("AI Engineer\nRequirements:\n- Python, RAG and LLMs\n- Docker\n- PostgreSQL\n"
          "- Business fluency in German and English (must)\n")
    r = _verdict(ad)
    assert r.verdict == "low" and "German" in r.verdict_reason


def test_years_in_a_tool_the_cv_lacks_is_low():
    ad = ("Backend Engineer\nRequirements:\n- At least four years with TypeScript and Node.js\n- Docker\n"
          "- PostgreSQL\n- REST APIs\n")
    r = _verdict(ad)
    assert r.verdict == "low" and "4+ years" in r.verdict_reason


def test_open_vocabulary_names_tools_without_a_skill_list():
    from jobfit.terms import TermIndex, named_terms

    assert {"buildkite"} <= named_terms("- CI/CD pipelines, preferably Buildkite")
    assert "kubernetes" in named_terms("Experience with k8s and Helm")  # alias from GitHub topics
    assert not named_terms("- Strong communication skills in English, based in London")
    idx = TermIndex("Docker, PostgreSQL, Python")
    assert idx.status("docker") == "met" and idx.status("bazel") == "missing"
    r = _verdict("Infra Engineer\nRequirements:\n- Python\n- Docker\n- PostgreSQL\n- Bazel rules and Buildkite\n"
                 "- Salesforce and Marketo\n")
    assert any("bazel" in t or "starlark" in t for t in r.unknown_tools)


def test_open_questions_get_a_cv_draft_never_sent_and_own_answers_are_used():
    from jobfit.apply import ApplyAgent, FormField, Profile
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    agent = ApplyAgent(jf, Profile(full_name="Ada Lovelace", answers={"US person": "No"}))
    rep = jf.analyze("Backend Engineer\nRequirements:\n- Python\n- Django\n- PostgreSQL\n")
    d = agent.decide(FormField(id="q", label="Tell us about an AI feature you shipped to production",
                               type="textarea", required=True), rep)
    assert d.action == "ask" and d.value and d.source.startswith("draft from CV lines")
    us = agent.decide(FormField(id="u", label="Are you a US person?", type="select", options=["Yes", "No"]), rep)
    assert us.action == "fill" and us.value == "No"
    nat = Profile(full_name="A B", answers={"nationality": "X"})
    assert ApplyAgent(jf, nat).decide(FormField(id="n", label="Nationality"), rep).action == "refuse"


def test_general_years_do_not_bind_to_a_skill_and_frameworks_prove_their_language():
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    r = jf.extractor.extract("SE\nRequirements:\n- 3+ years of software engineering experience, with TypeScript\n"
                             "- 2+ years of Node.js\n")
    years = {q.skill: q.years for q in r.requirements}
    assert years.get("typescript") is None and years.get("node.js") == 2
    rep = jf.analyze("SE\nRequirements:\n- JavaScript in production\n- SQL\n- Python\n", with_letter=False)
    assert {m.requirement.skill: m.status for m in rep.matches}["javascript"] == "met"  # Vue 3 at work


def test_deep_ask_with_only_a_related_skill_is_low_and_bracketed_preference_keeps_the_skill():
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    ad = ("Site Reliability Engineer\nRequirements\n- Deep hands-on experience with Kubernetes in production (EKS preferred)\n"
          "- Terraform\n- Linux\n- AWS\n")
    k8s = next(q for q in jf.extractor.extract(ad).requirements if q.skill == "kubernetes")
    assert k8s.must_have and k8s.deep
    assert jf.analyze(ad, with_letter=False).verdict == "low"


def test_years_in_a_kind_of_work_the_cv_never_shows_is_low():
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    ad = ("GTM Engineer\nWho you are\n- 3+ years in a technical GTM, RevOps, or growth engineering role\n"
          "- Solid SQL and Python, comfortable with REST APIs\n- Hands-on with LLM applications\n")
    r = jf.analyze(ad, with_letter=False)
    assert r.verdict == "low" and "GTM" in r.verdict_reason
    # Years of a kind of work the CV does show are not a gap.
    ok = jf.analyze("Backend Engineer\nRequirements\n- 2+ years of experience as a backend engineer\n- Python\n"
                    "- Django\n- PostgreSQL\n", with_letter=False)
    assert "no work of that kind" not in ok.verdict_reason


def test_languages_given_as_examples_do_not_block():
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    reqs = jf.extractor.extract("SE\nRequirements\n- Experience with a language such as Java or Go\n- Python\n")
    assert all(not q.must_have for q in reqs.requirements if q.skill in ("java", "go"))


def test_proven_expertise_asks_and_languages_like_examples():
    from jobfit.pipeline import JobFit

    jf = JobFit(use_llm=False)
    reqs = jf.extractor.extract("SE\nRequired:\n- Proven expertise in building observability systems\n"
                                "- Ability to write code (in programming languages like Go, Java, C/C++ etc.)\n- SQL\n")
    by = {q.skill: q for q in reqs.requirements}
    assert by["observability"].deep
    assert not by["go"].must_have and not by["java"].must_have


def test_title_naming_other_work_is_low_without_that_work_in_the_cv():
    """Percona 'PostgreSQL Support Engineer', Offchain 'Site Reliability Engineer', Harvey 'Legal ...':
    the skills overlap, but the job is a different kind of work from the CV's."""
    ad = ("{title}\nRequirements:\n- 3+ years with Python and PostgreSQL\n- Docker and CI/CD\n"
          "- Experience with Django\n")
    for title in ("Technical Support Engineer", "Site Reliability Engineer", "GTM Engineer"):
        assert JF.analyze(ad.format(title=title)).verdict == "low", title
    assert JF.analyze(ad.format(title="Backend Engineer")).verdict != "low"


def test_team_stack_list_and_new_grad():
    """Deliveroo (batch 13): '(we use Go, Ruby/Rails, Python, Scala, and Rust)' is the team's stack,
    not five must-have languages; a 'New Grad' title is for about a year of experience at most."""
    stack = JF.analyze("Software Engineer\nRequirements:\n- Significant experience building web-based "
                       "applications (we use Go, Ruby/Rails, Python, Scala, and Rust).\n"
                       "- Practical experience with PostgreSQL and Redis\n- Docker and CI/CD\n")
    assert "language you don't use" not in stack.verdict_reason
    grad = JF.extractor.extract("Software Engineer, New Grad\nRequirements:\n- Python and PostgreSQL\n")
    assert grad.max_years == 1
    assert JF.extractor.extract("Backend Engineer\nRequirements:\n- Python\n").max_years is None


def test_languages_named_in_their_own_language_and_bracket_only_markers():
    """Doctolib Berlin (batch 14): 'Fließendes Deutsch (C1)' is a German requirement. Dust (batch 14):
    'TypeScript, Rust (not a requirement; ...)' makes the whole line optional."""
    de = JF.extractor.extract("Engineer\nAnforderungen:\n- Fließendes Deutsch (C1) und Englisch (mind. B2)\n")
    assert "german" in de.languages
    it = JF.extractor.extract("Sviluppatore\nRequisiti:\n- Ottima conoscenza dell'inglese, richiesto\n")
    assert "english" in it.languages
    dust = JF.extractor.extract("Engineer\nStack:\n- Programming languages: TypeScript, Rust (not a requirement; "
                                "we're open to other languages).\n")
    assert not any(r.must_have for r in dust.requirements)


def test_preview_false_highs_from_the_real_boards():
    """Found by running the next day's search ahead of time (23 Dec): both would have been sent
    without the person. Satispay: 'Deep expertise in Java and Spring Boot, with ... dependencies like
    banking APIs' made Java one of several alternatives because of 'like'. Supabase FinOps: cloud cost work."""
    from pathlib import Path

    ads = Path(__file__).parent / "fixtures" / "ads"
    sat = JF.analyze((ads / "satispay-core-swe3.txt").read_text())
    assert sat.verdict == "low" and "java" in sat.verdict_reason.lower()
    assert JF.analyze((ads / "supabase-finops.txt").read_text()).verdict == "low"
    reqs = JF.extractor.extract("Engineer\nRequirements:\n- Experience with orchestration tools such as Airflow or dbt\n")
    assert all(r.any_of for r in reqs.requirements)
    assert JF.extractor.extract("Director of Engineering\nRequirements:\n- Python\n").senior


def test_manager_recruiter_and_business_developer_titles():
    """From the dry run of the daily search: 'Engineering Manager', 'Talent Recruiter' and 'Inside
    Business Developer' passed the 'engineer|developer' title filter and were not called low."""
    ad = "{t}\nRequirements:\n- 3+ years with Python and Django\n- PostgreSQL, Docker and CI/CD\n"
    for t in ("Engineering Manager - Infrastructure", "Talent Recruiter, Research & Engineering",
              "Inside Business Developer B2B - Milano"):
        assert JF.analyze(ad.format(t=t)).verdict == "low", t
    assert JF.analyze(ad.format(t="Full Stack Developer")).verdict == "high"
