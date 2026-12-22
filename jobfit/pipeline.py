"""analyze(): job ad text in, FitReport (with letter) out."""

from __future__ import annotations

from pathlib import Path

from . import llm as llm_mod
from .cv import chunk_markdown, load_cv
from .extract import LLMExtractor, RuleExtractor
from .letter import LLMLetterWriter, TemplateLetterWriter
from .retrieve import HybridRetriever
from .schemas import FitReport
from .score import build_report

DEFAULT_CV = Path(__file__).resolve().parent.parent / "data" / "cv" / "shabnaz.md"
CV_YEARS = 3


class JobFit:
    def __init__(self, cv_path: str | Path = DEFAULT_CV, use_llm: bool | None = None, llm=None,
                 cv_markdown: str | None = None) -> None:
        self.cv = chunk_markdown(cv_markdown, prefix="cv") if cv_markdown else load_cv(cv_path)
        self.retriever = HybridRetriever(self.cv)
        if use_llm is None:
            use_llm = llm is not None or llm_mod.available()
        if use_llm:
            client = llm or llm_mod.AnthropicClient()
            self.extractor = LLMExtractor(client)
            self.writer = LLMLetterWriter(client)
        else:
            self.extractor = RuleExtractor()
            self.writer = TemplateLetterWriter()
        self.mode = "llm" if use_llm else "offline"

    def analyze(self, ad: str, with_letter: bool = True) -> FitReport:
        reqs = self.extractor.extract(ad)
        report = build_report(reqs, self.retriever, cv_years=CV_YEARS)
        if with_letter:
            report.letter = self.writer.write(report, self.cv)
        return report
