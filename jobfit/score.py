"""Match each requirement to CV evidence and compute a fit score.

met      = a retrieved chunk literally mentions the skill (or an alias)
partial  = the skill is not named, but a closely related one is (skills.RELATED)
missing  = nothing relevant
Score: met = 1, partial = 0.5; must-haves count double. 0-100.
If the ad asks for more years than the CV has, the score is multiplied by 0.7.
"""

from __future__ import annotations

from .cv import section_rank
from .retrieve import HybridRetriever
from .schemas import FitReport, JobRequirements, RequirementMatch
from .skills import RELATED, find_skills

YEARS_PENALTY = 0.7
# A must-have in one of these that the CV lacks is a hard blocker: nobody is hired
# to write Java every day on the strength of Python.
MAIN_LANGUAGES = {"java", "kotlin", "c#/.net", "go", "rust", "c++", "scala", "php", "ruby",
                  "node.js", "typescript"}
MIN_COVERAGE = 0.5


SENIOR_YEARS = 5


def verdict(score: float, matches: list[RequirementMatch], coverage: float,
            years_note: str = "", reqs: JobRequirements | None = None,
            cv_years: int | None = None) -> tuple[str, str]:
    """Turn the numbers into a decision, and say why. 'unclear' is a real answer."""
    must = [m for m in matches if m.requirement.must_have]
    if reqs is not None and cv_years is not None:
        if reqs.senior and cv_years < SENIOR_YEARS:
            return "low", f"Senior role; the CV shows {cv_years} years"
        if reqs.min_years is not None and reqs.min_years - cv_years >= 2:
            return "low", f"Asks for {reqs.min_years}+ years; the CV shows {cv_years}"
    blockers = [m.requirement.skill for m in must
                if m.status == "missing" and m.requirement.skill in MAIN_LANGUAGES]
    if blockers:
        return "low", f"Main language you don't use: {', '.join(blockers)}"
    if reqs is not None and reqs.core:
        core = [m for m in matches if m.requirement.skill in reqs.core]
        if any(m.status == "missing" for m in core):
            return "low", "The skill in the job title is not in the CV"
        weak_core = [m.requirement.skill for m in core if m.status != "met"]
    else:
        weak_core = []
    if len(matches) < 3 or coverage < MIN_COVERAGE:
        return "unclear", (f"I understood only {round(coverage * 100)}% of the requirement lines"
                           if coverage < MIN_COVERAGE else "The ad names fewer than 3 skills I know")
    gaps = [m for m in must if m.status != "met"]
    if score >= 70 and len(gaps) <= 2 and not weak_core:
        return "high", "Most must-haves have proof in the CV"
    if weak_core and score >= 45:
        return "medium", f"The core skill ({', '.join(weak_core)}) has no proof from a job yet"
    if score >= 45:
        if years_note and not gaps:
            return "medium", years_note
        return "medium", f"{len(gaps)} must-have(s) without full proof"
    return "low", "Most must-haves are missing"


def match_requirements(reqs: JobRequirements, retriever: HybridRetriever, k: int = 5) -> list[RequirementMatch]:
    matches = []
    for req in reqs.requirements:
        evidence = retriever.search(req.skill, k=k)
        literal = [e for e in evidence if req.skill in find_skills(e.text)]
        # Show the strongest kind of proof first: a work or project line beats the skills list.
        sections = {c.id: c.section for c in retriever.chunks}
        literal.sort(key=lambda e: (section_rank(sections.get(e.chunk_id, "")), -e.score))
        at_work = [e for e in literal if sections.get(e.chunk_id, "").lower().startswith("experience")]
        if literal and req.production and not at_work:
            # Asked for in production; the CV only shows it in a project or the skills list.
            matches.append(RequirementMatch(
                requirement=req, status="partial", evidence=literal,
                note="Only in a project or skills list, not in a job. The ad asks for production experience."))
        elif literal:
            matches.append(RequirementMatch(requirement=req, status="met", evidence=at_work or literal))
        elif related := _related_evidence(req.skill, retriever):
            matches.append(RequirementMatch(requirement=req, status="partial", evidence=related))
        else:
            matches.append(RequirementMatch(requirement=req, status="missing"))
    return matches


def _related_evidence(skill: str, retriever: HybridRetriever) -> list:
    for other in RELATED.get(skill, []):
        hits = [e for e in retriever.search(other, k=3) if other in find_skills(e.text)]
        if hits:
            return hits[:1]
    return []


def fit_score(matches: list[RequirementMatch]) -> float:
    value = {"met": 1.0, "partial": 0.5, "missing": 0.0}
    total = got = 0.0
    for m in matches:
        weight = 2.0 if m.requirement.must_have else 1.0
        total += weight
        got += weight * value[m.status]
    return round(100 * got / total, 1) if total else 0.0


def build_report(reqs: JobRequirements, retriever: HybridRetriever, cv_years: int | None = None) -> FitReport:
    matches = match_requirements(reqs, retriever)
    # A must-have that is only partly covered is still a gap worth naming honestly.
    gaps = [m.requirement.skill for m in matches if m.status != "met" and m.requirement.must_have]
    score = fit_score(matches)
    years_note = ""
    if reqs.min_years is not None and cv_years is not None and cv_years < reqs.min_years:
        years_note = f"The ad asks for {reqs.min_years}+ years; the CV shows {cv_years}."
        score = round(score * YEARS_PENALTY, 1)
    total_lines = reqs.lines_read + len(reqs.unread)
    coverage = round(reqs.lines_read / total_lines, 2) if total_lines else 1.0
    v, why = verdict(score, matches, coverage, years_note, reqs, cv_years)
    return FitReport(title=reqs.title, score=score, matches=matches, gaps=gaps, years_note=years_note,
                     verdict=v, verdict_reason=why, coverage=coverage, unread=reqs.unread[:8])
