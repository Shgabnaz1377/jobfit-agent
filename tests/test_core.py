from jobfit.cv import chunk_markdown
from jobfit.extract import LLMExtractor, RuleExtractor
from jobfit.letter import LLMLetterWriter, TemplateLetterWriter, ungrounded_skills
from jobfit.pipeline import JobFit
from jobfit.schemas import Chunk

AD = """Python AI Engineer
Requirements:
- 3+ years with Python and FastAPI
- LLM-powered features with RAG
Nice to have:
- Kubernetes
"""


def test_chunker_keeps_sections():
    chunks = chunk_markdown("# Name\n\n## Skills\n\n- Python, Django and PostgreSQL\n- Docker and Terraform on GCP\n")
    assert [c.section for c in chunks] == ["Skills", "Skills"]
    assert chunks[0].id.startswith("cv:skills:")


def test_rule_extractor_splits_must_and_nice():
    reqs = RuleExtractor().extract(AD)
    got = {r.skill: r.must_have for r in reqs.requirements}
    assert got["python"] and got["fastapi"] and got["llm"] and got["rag"]
    assert got["kubernetes"] is False
    assert reqs.min_years == 3
    assert reqs.title == "Python AI Engineer"


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def complete(self, system, user, max_tokens=1024, tag=""):
        return self.answer


def test_llm_extractor_drops_invented_skills_and_falls_back_on_bad_json():
    good = FakeLLM('```json\n{"title": "X", "min_years": 2, "requirements": ['
                   '{"skill": "python", "must_have": true, "quote": "Python"},'
                   '{"skill": "quantum-blockchain", "must_have": true, "quote": "?"}]}\n```')
    reqs = LLMExtractor(good).extract(AD)
    assert [r.skill for r in reqs.requirements] == ["python"]
    broken = LLMExtractor(FakeLLM("sorry, I can't")).extract(AD)
    assert "fastapi" in broken.skills()  # came from the rule fallback


def test_retriever_finds_concrete_evidence():
    jf = JobFit(use_llm=False)
    hits = jf.retriever.search("celery", k=3)
    assert any("Celery" in h.text for h in hits)


def test_grounding_check_blocks_false_claims_but_allows_honest_gaps():
    cv = [Chunk(id="c:0", section="Skills", text="Python, Django and Docker.")]
    assert ungrounded_skills("I built production systems with Kubernetes.", cv) == {"kubernetes"}
    assert ungrounded_skills("I have not yet worked with Kubernetes.", cv) == set()
    assert ungrounded_skills("I used Python and Docker daily.", cv) == set()


def test_report_and_template_letter_are_grounded():
    jf = JobFit(use_llm=False)
    report = jf.analyze(AD)
    assert 0 <= report.score <= 100
    assert "kubernetes" not in report.gaps  # nice-to-have, not a gap
    assert not ungrounded_skills(report.letter, jf.cv)


def test_llm_letter_with_invented_skill_falls_back_to_template():
    jf = JobFit(use_llm=False)
    report = jf.analyze(AD, with_letter=False)
    letter = LLMLetterWriter(FakeLLM("I am a Kubernetes and PyTorch expert.")).write(report, jf.cv)
    assert letter == TemplateLetterWriter().write(report, jf.cv)
