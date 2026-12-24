"""Turn a job ad into a list of requirements.

Two implementations with the same interface:
- RuleExtractor: offline, deterministic, uses the skill vocabulary. Runs in CI.
- LLMExtractor: asks Claude for structured JSON, validates it with Pydantic,
  and falls back to the rule extractor if the answer is unusable.
The eval suite measures both on the same golden set.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

from pydantic import ValidationError

from .llm import LLMClient
from .schemas import JobRequirements, Requirement
from .skills import SKILLS, find_skills
from .terms import named_terms

NICE_MARKERS = re.compile(
    r"nice[ -]to[ -]have|bonus|a plus|is a plus|preferred|nice-to-haves|good to have|plus:|"
    r"preferenzial|gradit|apprezzat|costituisce titolo|è un plus|un plus|opzional|facoltativ|"
    r"souhaité|un atout|von vorteil|wünschenswert|not required|helpful|even better|beneficial|"
    r"not mandatory|not a requirement|ideally|desirable|(do not|don't|no) (expect|need) (any )?prior knowledge|"
    r"get up to speed|we will (teach|train) you",
    re.IGNORECASE,
)
GENERAL_YEARS = re.compile(
    r"\d+\+?\s*(?:-\s*\d+\s*)?years?\W+(?:of\W+)?(?:professional|software|engineering|industry|work|"
    r"commercial|relevant|hands-on|technical|development|backend|frontend|production)",
    re.IGNORECASE,
)
DEEP = re.compile(r"\b(deep|expert|extensive|in-depth|advanced) (hands-on |knowledge|experience|expertise|understanding|"
                  r"proficiency)|\b(proven|strong|deep) expertise in|\bmastery\b", re.IGNORECASE)
# "3+ years in technical GTM", "3+ years of experience providing developer support": years in a
# kind of work. Whether the CV shows that kind of work is checked when scoring.
ROLE_YEARS = re.compile(
    r"(\d+)\s*\+?\s*(?:-\s*\d+\s*)?years?(?:'| of)?\s*(?:of\s+)?"
    r"(?:(?:professional|relevant|industry|hands-on|proven|work)\s+)?(?:experience\s+)?"
    r"(?:in|as|of|with|providing|building|doing|working (?:in|as|on))\s+(?:an?\s+|the\s+)?([^.,;:()\n]{3,60})",
    re.IGNORECASE,
)
# "Experience with a language such as Java or Go": the languages are examples, not demands.
LANGUAGE_EXAMPLES = re.compile(
    r"\b(an?|any|one|another|other|in) ((compiled|typed|strongly typed|backend|modern|general[- ]purpose|"
    r"programming|object[- ]oriented|similar|lower[- ]level|systems) )*languages?\s*,?\s*\(?(such as|like|e\.?g\.?|for example)"
    # "(we use Go, Ruby/Rails, Python, Scala, and Rust)" describes the team's stack, not five musts.
    r"|\((we|our teams?|the team) (mostly |mainly )?(use|uses|work with|build with)\b|\bour stack\b",
    re.IGNORECASE,
)
REQ_HEADING = re.compile(
    r"good fit|great fit|requirement|qualification|must|bring|looking for|who you are|about you|you have|profile|"
    r"skills|nice[ -]to[ -]have|bonus|requisiti|what you need|good fit|cosa cerchiamo|"
    r"competenze|chi cerchiamo|il candidato ideale|profil recherché|anforderungen",
    re.IGNORECASE,
)
# Lines about character and teamwork matter, but no CV bullet can prove them, so they
# do not count as requirement lines the extractor failed to read.
SOFT = re.compile(
    r"communicat|collaborat|team ?player|teamwork|english|italian|french|german|curios|willing|eager|"
    r"ownership|proactive|problem[- ]solv|autonom|independent|ambigu|passion|humble|kind\b|async|"
    r"time ?zones|mindset|attention to detail|care (about|that)|enjoy|motivat|listening|"
    # generic engineering or education lines: read, but not a skill to prove
    r"degree|bachelor|master'?s|ph\.?d|clean,? (maintainable|readable)|business (requirements|needs)|"
    r"debug|ai[- ]?(assisted|tool)|building with ai|public github|work we can look at|portfolio|"
    r"messy|manual process",
    re.IGNORECASE,
)
REQ_WORDS = re.compile(
    r"experience|years|knowledge|familiar|proficien|strong|expert|hands-on|background|"
    r"ability|comfortable|understanding|track record|degree|fluent|esperienza|conoscenz|"
    r"anni|capacità|padronanza|laurea",
    re.IGNORECASE,
)
PRODUCTION = re.compile(
    r"in production|production[- ](grade|ready|systems?|software|models?|ml|agents?)|shipped|"
    r"operat(ed|ing)|deploy(ed|ing) and (maintain|operat)|expertise in|expert |deep (knowledge|expertise)|"
    r"\d+\s*\+?\)?\s*(years|anni)|track record|in produzione",
    re.IGNORECASE,
)
SENIOR = re.compile(r"\b(senior|sr\.?|staff|lead|leader|principal|head of|expert|director|vp|vice president|"
                    r"(engineering|development|technical) manager|manager\b,?(\s+\w+)?\s+engineering)\b",
                    re.IGNORECASE)
YEARS = re.compile(
    r"\(?(\d{1,2})(?:\s*(?:-|–|to|a)\s*\d{1,2})?\s*\+?\)?\s*(?:years|yrs|anni|ans|jahre)", re.IGNORECASE)


NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10}
_WORD_YEARS = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b(?=\s*\+?\s*(?:\(\d+\+?\)\s*)?(?:years|yrs))",
                         re.IGNORECASE)
# "one or more languages: Java, Python, Go", "in Go, Java or C++": any one of them is enough.
# Markers that offer examples for what follows them ("tools such as Airflow or dbt").
EXAMPLES_MARKER = re.compile(r"\b(such as|like|e\.g\.|for example|including)\b", re.IGNORECASE)
ALTERNATIVES = re.compile(r"\bor\b|and/or|one of|any of|at least one|one or more", re.IGNORECASE)
ANY_OF = re.compile(r"one or more|one of|at least one|any (of|modern)|such as|e\.g\.|like\b|\bor\b|and/or|etc",
                    re.IGNORECASE)
HUMAN_LANGUAGES = ("german", "french", "spanish", "dutch", "italian", "english", "portuguese", "polish",
                   "swedish", "danish", "norwegian", "finnish", "japanese", "mandarin", "arabic", "turkish")
LANG_REQUIRED = re.compile(r"fluen|native|proficien|business|level|written and spoken|spoken and written|"
                           r"\bmust\b|required|\b[bc][12]\b|language skills|skills in|fließend|fliessend|courant|"
                           r"richiest|obligatoire|erforderlich|requerido", re.IGNORECASE)
# The same languages as their own speakers write them ("Fließendes Deutsch (C1)").
NATIVE_NAMES = {"german": r"deutsch", "english": r"englisch|anglais|inglese|ingl[eé]s", "french": r"fran[cç]ais|franz[öo]sisch|francese",
                "italian": r"italiano|italienisch|italien\b", "spanish": r"espa[nñ]ol|spanisch|spagnolo|espagnol",
                "dutch": r"nederlands|niederl[äa]ndisch", "portuguese": r"portugu[eê]s", "polish": r"polski|polnisch"}


# "professionals with up to 18 months of experience", "no more than 2 years": an entry-level ceiling.
MAX_EXPERIENCE = re.compile(r"(?:up to|no more than|maximum of|max\.?|at most|less than)\s+(\d{1,2})\s*"
                            r"(months?|years?)\s+(?:of\s+)?(?:professional\s+)?experience", re.IGNORECASE)


def _numbers_as_digits(text: str) -> str:
    return _WORD_YEARS.sub(lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text)


NEW_GRAD = re.compile(r"\bnew[- ]grad|\b(recent )?graduates?\b(?! (program|scheme) manager)|\bneolaureat", re.IGNORECASE)
GRADUATED_RECENTLY = re.compile(r"graduated (within|in) the (last|past) (year|\d+ months|12 months)|"
                                r"graduat(ed|ing) (in|by) (20\d\d)", re.IGNORECASE)

# Sentence ends, and ", ideally/preferably ..." tails, inside one requirement line.
CLAUSE_SPLIT = re.compile(r"(?<=[a-z0-9)][.;!?])\s+(?=[A-Z])|,\s*(?=(?i:ideally|preferably)\b)")


class Extractor(Protocol):
    def extract(self, ad: str) -> JobRequirements: ...


def _title(ad: str) -> str:
    for line in ad.splitlines():
        if line.strip():
            return line.strip().lstrip("#").strip()[:120]
    return ""


class RuleExtractor:
    """Line by line: a line after a 'nice to have' heading, or a line that
    itself says 'a plus', gives optional requirements; everything else is a
    must-have."""

    def extract(self, ad: str) -> JobRequirements:
        ad = _numbers_as_digits(ad)
        found: dict[str, Requirement] = {}
        languages: list[str] = []
        tool_lines: list[list[str]] = []
        group = 0
        in_nice_block = False
        title = _title(ad)
        seen_title = False
        has_req_heading = any(
            (ln.strip().endswith(":") or ln.strip().startswith("#") or len(ln.split()) <= 6)
            and REQ_HEADING.search(ln) for ln in ad.splitlines() if ln.strip())
        in_req_block = False
        unread: list[str] = []
        role_years: list[tuple[int, str]] = []
        lines_read = 0
        for line in ad.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not seen_title and stripped.lstrip("#").strip()[:120] == title:
                seen_title = True  # the title is metadata, not a requirement
                continue
            is_heading = stripped.endswith(":") or stripped.startswith("#") or (
                len(stripped.split()) <= 6 and bool(REQ_HEADING.search(stripped)) and not find_skills(stripped))
            if is_heading:
                in_nice_block = bool(NICE_MARKERS.search(stripped))
                in_req_block = bool(REQ_HEADING.search(stripped))
                continue
            # "(AWS is a plus)" makes AWS optional, not the whole line.
            outside = re.sub(r"\([^)]*\)", "", stripped)
            # "Linux and Kubernetes to debug production. A GPU cluster is a plus." -> only the GPU part is
            # optional: a marker counts for its own sentence (or the ", ideally ..." tail), not the whole line.
            parts = [p for p in CLAUSE_SPLIT.split(outside) if p.strip()]
            nice_parts = [p for p in parts if NICE_MARKERS.search(p)]
            split_marker = 0 < len(nice_parts) < len(parts)
            optional = in_nice_block or (bool(nice_parts) and not split_marker) or any(
                NICE_MARKERS.search(part) and not find_skills(part, include_weak=False)
                for part in re.findall(r"\(([^)]*)\)", stripped))  # "TypeScript, Rust (not a requirement)"
            # "(EKS preferred)" makes EKS optional, but not a skill also named outside the brackets.
            nice_text = [part for part in re.findall(r"\(([^)]*)\)", stripped) if NICE_MARKERS.search(part)]
            plain_text = re.sub(r"\([^)]*\)", "", outside)
            if split_marker:
                nice_text += nice_parts
                plain_text = " ".join(p for p in parts if not NICE_MARKERS.search(p))
            optional_inside = {sk for part in nice_text for sk in find_skills(part, include_weak=False)
                               } - set(find_skills(plain_text, include_weak=False))
            skills_here = find_skills(stripped, include_weak=False)
            if LANGUAGE_EXAMPLES.search(stripped):
                from .score import MAIN_LANGUAGES

                optional_inside |= {sk for sk in skills_here if sk in MAIN_LANGUAGES}
            if not optional and (named := named_terms(stripped) - {lang for lang in HUMAN_LANGUAGES}):
                tool_lines.append(sorted(named))
            if not optional and LANG_REQUIRED.search(stripped):
                languages += [lang for lang in HUMAN_LANGUAGES
                              if (re.search(rf"\b{lang}\b", stripped, re.IGNORECASE)
                                  or (lang in NATIVE_NAMES and re.search(rf"\b({NATIVE_NAMES[lang]})", stripped,
                                                                         re.IGNORECASE)))
                              and lang not in languages]
            line_years = [int(y) for y in YEARS.findall(stripped) if int(y) <= 15]
            if not optional:
                role_years += [(int(n), phrase.strip()) for n, phrase in ROLE_YEARS.findall(stripped) if int(n) <= 15]
            # "3+ years of Python" binds to Python; "3+ years of software engineering, with TypeScript"
            # is a general number, already counted in min_years.
            per_skill_years = (max(line_years) if line_years and 0 < len(skills_here) <= 3
                               and not GENERAL_YEARS.search(stripped) else None)
            any_of = None
            group_skills = set(skills_here)
            if (ex := EXAMPLES_MARKER.search(stripped)) and not ALTERNATIVES.search(stripped[:ex.start()]):
                # "Java and Spring Boot, with ... dependencies like banking APIs": "like" offers
                # alternatives for what follows it, not for Java named before it.
                group_skills = set(find_skills(stripped[ex.start():], include_weak=False))
            if len(group_skills) >= 2 and ANY_OF.search(stripped):
                group += 1
                any_of = group
            line_group = any_of
            is_req_line = (in_req_block if has_req_heading else bool(REQ_WORDS.search(stripped)))
            if is_req_line and len(stripped.split()) >= 3:
                if skills_here or YEARS.search(stripped):
                    lines_read += 1
                elif not optional and not SOFT.search(stripped):
                    unread.append(stripped[:160])
            if PRODUCTION.search(stripped):
                # "shipped production LLM agent systems": weak aliases count for depth.
                for skill in find_skills(stripped):
                    if skill in found:
                        found[skill].production = True
            for skill in skills_here:
                opt = optional or skill in optional_inside
                any_of = line_group if skill in group_skills else None
                if skill in found:
                    # Seen as a must-have anywhere -> stays a must-have.
                    if not opt:
                        req = found[skill]
                        req.must_have = True
                        req.production |= bool(PRODUCTION.search(stripped))
                        req.deep |= bool(DEEP.search(stripped))
                        if per_skill_years and (req.years or 0) < per_skill_years:
                            req.years = per_skill_years
                        if any_of is None:
                            req.alone = True  # asked for on its own somewhere -> required
                        elif req.any_of is None:
                            req.any_of = any_of
                    continue
                found[skill] = Requirement(skill=skill, must_have=not opt, quote=stripped[:200],
                                           production=bool(PRODUCTION.search(stripped)),
                                           deep=not opt and bool(DEEP.search(stripped)),
                                           years=None if opt else per_skill_years, any_of=any_of,
                                           alone=any_of is None)
        # The headline number is the largest one ("5+ years, including 3 at senior level" -> 5);
        # a range counts by its lower bound ("3-5 years" -> 3).
        years = [int(y) for y in YEARS.findall(MAX_EXPERIENCE.sub("", ad)) if int(y) <= 15]
        ceilings = [int(n) / (12 if unit.lower().startswith("month") else 1) for n, unit in MAX_EXPERIENCE.findall(ad)]
        if NEW_GRAD.search(title) or GRADUATED_RECENTLY.search(ad):
            ceilings.append(1)  # a new-grad role is for people with about a year of work at most
        return JobRequirements(
            title=title,
            min_years=max(years) if years else None,
            senior=bool(SENIOR.search(title)),
            core=[sk for sk in find_skills(title) if sk in found],
            requirements=list(found.values()),
            unread=unread,
            lines_read=lines_read,
            languages=languages,
            tool_lines=tool_lines,
            max_years=min(ceilings) if ceilings else None,
            role_years=role_years,
        )


SYSTEM = (
    "You extract hiring requirements from job ads. Answer with JSON only, no prose. "
    "Use only these canonical skill names: " + ", ".join(SKILLS) + ". "
    "Skip anything that is not on that list. must_have is false for items under "
    "'nice to have', 'bonus' or 'a plus'. quote is the exact phrase from the ad. "
    'Schema: {"title": str, "min_years": int|null, "requirements": '
    '[{"skill": str, "must_have": bool, "quote": str}]}'
)


class LLMExtractor:
    def __init__(self, llm: LLMClient, fallback: Extractor | None = None) -> None:
        self.llm = llm
        self.fallback = fallback or RuleExtractor()

    def extract(self, ad: str) -> JobRequirements:
        raw = self.llm.complete(system=SYSTEM, user=ad, max_tokens=1500, tag="extract")
        try:
            data = json.loads(_strip_fences(raw))
            result = JobRequirements.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            return self.fallback.extract(ad)
        # Drop anything outside the vocabulary: the model must not invent skills.
        result.requirements = [r for r in result.requirements if r.skill in SKILLS]
        return result


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()
