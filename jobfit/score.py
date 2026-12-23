"""Match each requirement to CV evidence and compute a fit score.

met      = a retrieved chunk literally mentions the skill (or an alias)
partial  = the skill is not named, but a closely related one is (skills.RELATED)
missing  = nothing relevant
Score: met = 1, partial = 0.5; must-haves count double. 0-100.
If the ad asks for more years than the CV has, the score is multiplied by 0.7.
"""

from __future__ import annotations

import re

from .cv import section_rank
from .extract import HUMAN_LANGUAGES
from .retrieve import HybridRetriever
from .schemas import FitReport, JobRequirements, RequirementMatch
from .skills import RELATED, find_skills
from .terms import TermIndex

YEARS_PENALTY = 0.7
# A must-have in one of these that the CV lacks is a hard blocker: nobody is hired
# to write Java every day on the strength of Python.
MAIN_LANGUAGES = {
    "c",
    "java",
    "kotlin",
    "c#/.net",
    "go",
    "rust",
    "c++",
    "scala",
    "php",
    "ruby",
    "node.js",
    "typescript",
}
MIN_COVERAGE = 0.5
# Swapping one of these for a sibling is real ramp-up time, so a related-only match blocks "high".
FRAMEWORKS = {"react", "vue", "angular", "django", "fastapi", "flask", "node.js", "pytorch", "spark"}
# Years in one named tool can't be claimed from a sibling; years in a broad field (ML) partly can.
SPECIFIC = FRAMEWORKS | MAIN_LANGUAGES


SENIOR_YEARS = 5

# Words that say nothing about the kind of work ("5+ years of professional software engineering").
GENERIC_WORK = {
    "software", "engineering", "engineer", "engineers", "development", "developer", "developers", "technical",
    "technology", "role", "roles", "environment", "environments", "fastpaced", "paced", "industry",
    "experience", "professional", "production", "systems", "system", "handson", "similar", "related", "field",
    "fields", "relevant", "building", "complex", "large", "growing", "designing", "maintaining", "equivalent",
    "b2b", "deeply", "startup", "startups", "highgrowth", "team", "teams", "company", "companies", "product",
    "products", "high", "growth", "scale", "work", "fulltime", "commercial", "strong", "understanding",
    "focus", "with", "userfacing", "highperforming", "and", "the", "in", "of", "as", "to", "at", "on", "your",
    "our", "or", "an", "a",
}


# Job titles that name a different kind of work from building software, with what in a CV would show
# that work. "Technical Support Engineer" or "Site Reliability Engineer" asks for that job, whatever
# the skill list says.
OTHER_WORK = [
    ("technical support", re.compile(r"\bsupport\b", re.IGNORECASE),
     re.compile(r"(technical|customer|it|product) support|support engineer|help ?desk", re.IGNORECASE)),
    ("sales / go-to-market", re.compile(r"\b(sales|gtm|go[- ]to[- ]market|marketing|value engineer|account (executive|manager)|"
                r"business develop\w*)\b", re.IGNORECASE),
     re.compile(r"\b(sales|gtm|go[- ]to[- ]market|marketing|account (executive|manager)|pre-?sales)\b", re.IGNORECASE)),
    ("developer relations", re.compile(r"developer relations|devrel|advocate|evangelist", re.IGNORECASE),
     re.compile(r"developer relations|devrel|advocate|evangelist|conference talks?", re.IGNORECASE)),
    ("security", re.compile(r"security (engineer|analyst|researcher)|offensive|\bgrc\b|appsec|application security", re.IGNORECASE),
     re.compile(r"security (engineer|analyst|research)|penetration|pentest|\bsoc\b|appsec", re.IGNORECASE)),
    ("site reliability", re.compile(r"site reliability|\bsre\b|reliability engineer", re.IGNORECASE),
     re.compile(r"site reliability|\bsre\b|on-?call", re.IGNORECASE)),
    ("product management", re.compile(r"product manager|product owner", re.IGNORECASE),
     re.compile(r"product manager|product owner", re.IGNORECASE)),
    ("recruiting", re.compile(r"recruit|talent (partner|acquisition)", re.IGNORECASE),
     re.compile(r"recruit|talent acquisition", re.IGNORECASE)),
    ("FinOps / cloud cost", re.compile(r"finops|cloud cost", re.IGNORECASE),
     re.compile(r"finops|cloud cost|cost optimi[sz]ation", re.IGNORECASE)),
    ("legal", re.compile(r"\blegal\b", re.IGNORECASE), re.compile(r"\b(legal|law|lawyer|paralegal)\b", re.IGNORECASE)),
]


def other_work(reqs: JobRequirements, cv_text: str) -> str | None:
    """The kind of work the job title names, when the CV shows none of it."""
    for name, title_re, cv_re in OTHER_WORK:
        if title_re.search(reqs.title or "") and not cv_re.search(cv_text):
            return name
    return None


def role_gaps(reqs: JobRequirements, cv_text: str) -> list[str]:
    """'3+ years in technical GTM' when the CV never mentions GTM -> a gap no skill list shows."""
    cv = cv_text.lower().replace("-", "")
    out = []
    for n, phrase in reqs.role_years:
        words = [
            w
            for w in re.findall(r"[a-z][a-z/+#.]+", phrase.lower().replace("-", ""))
            if w not in GENERIC_WORK and len(w) > 2
        ]
        if n >= 2 and words and not any(re.search(r"\b" + re.escape(w[:6]), cv) for w in words):
            out.append(f"{n}+ years in {phrase}")
    return out


def verdict(
    score: float,
    matches: list[RequirementMatch],
    coverage: float,
    years_note: str = "",
    reqs: JobRequirements | None = None,
    cv_years: int | None = None,
    cv_languages: set[str] | None = None,
    cv_text: str = "",
) -> tuple[str, str]:
    """Turn the numbers into a decision, and say why. 'unclear' is a real answer."""
    must = _resolve_any_of([m for m in matches if m.requirement.must_have])
    if reqs is not None and reqs.languages and cv_languages is not None:
        lacking = [lang for lang in reqs.languages if lang not in cv_languages]
        if lacking:
            return "low", f"Requires {', '.join(lang.title() for lang in lacking)}, which the CV does not list"
    if reqs is not None and cv_years is not None:
        if reqs.max_years is not None and cv_years > reqs.max_years:
            return "low", f"Entry-level: up to {reqs.max_years:g} years of experience; the CV shows {cv_years}"
        if reqs.senior and cv_years < SENIOR_YEARS:
            return "low", f"Senior role; the CV shows {cv_years} years"
        if reqs.min_years is not None and reqs.min_years - cv_years >= 2:
            return "low", f"Asks for {reqs.min_years}+ years; the CV shows {cv_years}"
    if reqs is not None and cv_text and (domains := role_gaps(reqs, cv_text)):
        return "low", f"Asks for {domains[0]}; the CV shows no work of that kind"
    if reqs is not None and cv_text and (kind := other_work(reqs, cv_text)):
        return "low", f"A {kind} role; the CV shows no work of that kind"
    blockers = [m.requirement.skill for m in must if m.status == "missing" and m.requirement.skill in MAIN_LANGUAGES]
    if blockers:
        return "low", f"Main language you don't use: {', '.join(blockers)}"
    years_gaps = [
        f"{m.requirement.years}+ years of {m.requirement.skill}"
        for m in must
        if m.requirement.years
        and m.requirement.years >= 2
        and (m.status == "missing" or (m.status == "partial" and m.requirement.skill in SPECIFIC))
    ]
    if years_gaps:
        return "low", f"Asks for {', '.join(years_gaps)}; the CV shows none"
    # "Deep hands-on Kubernetes" with only Docker in the CV is not a gap to learn on the job.
    shallow = [
        m.requirement.skill
        for m in must
        if m.requirement.deep and m.status != "met"
    ]
    if shallow:
        return "low", f"Asks for deep experience in {', '.join(shallow)}; the CV shows none"
    if reqs is not None and reqs.core:
        core = [m for m in matches if m.requirement.skill in reqs.core]
        if any(m.status == "missing" for m in core):
            return "low", "The skill in the job title is not in the CV"
        weak_core = [m.requirement.skill for m in core if m.status != "met"]
        if lang := [sk for sk in weak_core if sk in MAIN_LANGUAGES]:
            return "low", f"The job is in {', '.join(lang)}, which the CV shows no work in"
    else:
        weak_core = []
    if 0 < len(matches) < 3 and coverage >= MIN_COVERAGE and not any(m.status == "met" for m in matches):
        return "low", "None of the few skills it names has proof in the CV"
    must_gaps = [m for m in must if m.status != "met"]
    if weak_core and len(must_gaps) >= 3:
        return "low", (
            f"The core skill ({', '.join(weak_core)}) has no proof from a job, and {len(must_gaps)} must-haves are open"
        )
    if len(matches) < 3 or coverage < MIN_COVERAGE:
        return "unclear", (
            f"I understood only {round(coverage * 100)}% of the requirement lines"
            if coverage < MIN_COVERAGE
            else "The ad names fewer than 3 skills I know"
        )
    gaps = [m for m in must if m.status != "met"]
    swaps = [m.requirement.skill for m in gaps if m.status == "partial" and m.requirement.skill in FRAMEWORKS]
    unproven = [m.requirement.skill for m in gaps if m.requirement.production]
    proven = sum(m.status == "met" for m in must)
    if score >= 70 and len(gaps) <= 2 and proven < 3 and not weak_core and not swaps and not unproven:
        return "medium", f"Only {proven} must-have(s) to check; too little to call it a strong fit"
    if score >= 70 and len(gaps) <= 2 and not weak_core and not swaps and not unproven:
        return "high", "Most must-haves have proof in the CV"
    if swaps and score >= 45:
        return "medium", f"Asks for {', '.join(swaps)}; the CV shows only a related framework"
    if unproven and score >= 70 and len(gaps) <= 2 and not weak_core:
        return "medium", f"Asks for {', '.join(unproven)} in production; the CV shows it only in projects"
    if weak_core and score >= 45:
        return "medium", f"The core skill ({', '.join(weak_core)}) has no proof from a job yet"
    if score >= 45:
        if years_note and not gaps:
            return "medium", years_note
        return "medium", f"{len(gaps)} must-have(s) without full proof"
    return "low", "Most must-haves are missing"


def _resolve_any_of(must: list[RequirementMatch]) -> list[RequirementMatch]:
    """'Java, Python or Go': one alternative stands for the whole list. That is a met one if
    there is one; else one the ad also asks for on its own; else the closest. The rest are not gaps."""
    rank = {"met": 0, "partial": 1, "missing": 2}
    groups: dict[int, list[RequirementMatch]] = {}
    for m in must:
        if m.requirement.any_of is not None:
            groups.setdefault(m.requirement.any_of, []).append(m)
    drop = set()
    for members in groups.values():
        best = min(members, key=lambda m: (rank[m.status] > 0, not m.requirement.alone, rank[m.status]))
        drop |= {id(m) for m in members if m is not best and not (m.requirement.alone and best.status != "met")}
    return [m for m in must if id(m) not in drop]


# Work with a framework is work in its language: Vue at a job is JavaScript at a job,
# PostgreSQL is SQL. Used only as proof for the language, never the other way round.
IMPLIED_BY: dict[str, list[str]] = {
    "javascript": ["vue", "react", "nuxt", "angular", "node.js", "next.js", "svelte"],
    "python": ["django", "fastapi", "flask", "pytorch", "pandas"],
    "sql": ["postgresql", "mysql"],
}


def match_requirements(reqs: JobRequirements, retriever: HybridRetriever, k: int = 5) -> list[RequirementMatch]:
    matches = []
    sections = {c.id: c.section for c in retriever.chunks}
    for req in reqs.requirements:
        evidence = retriever.search(req.skill, k=k)
        literal = [e for e in evidence if req.skill in find_skills(e.text)]
        for parent in IMPLIED_BY.get(req.skill, []):
            literal += [
                e
                for e in retriever.search(parent, k=k)
                if parent in find_skills(e.text) and e.chunk_id not in {x.chunk_id for x in literal}
            ]
        # Show the strongest kind of proof first: a work or project line beats the skills list.
        literal.sort(key=lambda e: (section_rank(sections.get(e.chunk_id, "")), -e.score))
        at_work = [e for e in literal if sections.get(e.chunk_id, "").lower().startswith("experience")]
        if literal and req.production and not at_work:
            # Asked for in production; the CV only shows it in a project or the skills list.
            matches.append(
                RequirementMatch(
                    requirement=req,
                    status="partial",
                    evidence=literal,
                    note="Only in a project or skills list, not in a job. The ad asks for production experience.",
                )
            )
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
    cv_text = " ".join(c.text for c in retriever.chunks).lower()
    cv_languages = {lang for lang in HUMAN_LANGUAGES if re.search(rf"\b{lang}\b", cv_text)}
    v, why = verdict(score, matches, coverage, years_note, reqs, cv_years, cv_languages, cv_text)
    index = TermIndex(cv_text)
    unknown = [", ".join(line) for line in reqs.tool_lines if all(index.status(t) == "missing" for t in line)]
    # Shown to the person, but it does not change the verdict: on a fresh batch (batch 8) it fixed
    # nothing and broke one ad, so it stays an explanation, not a rule.
    return FitReport(
        title=reqs.title,
        score=score,
        matches=matches,
        gaps=gaps,
        years_note=years_note,
        verdict=v,
        verdict_reason=why,
        coverage=coverage,
        unread=reqs.unread[:8],
        unknown_tools=unknown[:8],
    )
