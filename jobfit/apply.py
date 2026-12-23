"""The apply agent: fill an application form only with facts that can be proven.

Given a form (a list of fields) and a job ad, it decides for every field:

  fill     - a value, with the exact source it came from (profile fact, CV line, letter)
  attach   - a file (the CV)
  ask      - a person must answer: unknown question, a number not in the profile, a CAPTCHA
  refuse   - a protected question (nationality, birth date, ...). Left empty on purpose.

Two rules are structural, not prompts:
  1. Protected questions are checked first, and the Profile model has no field
     for them, so there is no value that could leak into the form.
  2. Numbers (years, salary) come only from the profile. A skill that is not in
     `years` is sent to the person instead of being guessed.

The form is never submitted from here. `ready` only says whether every
required field has an answer; submitting stays a human (or jobpilot) step.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from .cv import section_rank
from .letter import ungrounded_skills
from .pipeline import JobFit
from .schemas import FitReport
from .skills import display, find_skills

Action = Literal["fill", "attach", "ask", "refuse"]

PROTECTED = re.compile(
    r"nationalit|citizenship|cittadinanza|nazionalit|passport|country of (birth|origin)|"
    r"place of birth|luogo di nascita|date of birth|birth ?date|data di nascita|\bage\b|"
    r"gender|sesso|ethnic|\brac(e|ial)\b(?!\s+condition)|religio|marital|pregnan|disabilit|sexual orientation|veteran|"
    r"transgender|neurodiver|hispanic|latin[oa]|pronoun",
    re.IGNORECASE,
)
HUMAN_ONLY = re.compile(r"captcha|are you (a )?human|verification code|one[- ]time code|otp",
                        re.IGNORECASE)
LETTER = re.compile(r"cover letter|why (do you want|are you interested|this role|us)|motivation|"
                    r"lettera di presentazione|tell us about yourself|why should we|what attracted you|"
                    r"why do you want to (join|work)",
                    re.IGNORECASE)
YEARS_Q = re.compile(r"how many years|years of (professional )?experience|anni di esperienza",
                     re.IGNORECASE)
YES_NO_Q = re.compile(r"^(do|have|are|can) you|experience (with|in)\b", re.IGNORECASE)


class Profile(BaseModel):
    """Facts the person chose to share. There is deliberately no nationality,
    birth date or gender field."""

    full_name: str
    email: str = ""
    phone: str = ""
    city: str = ""
    website: str = ""
    linkedin: str = ""
    github: str = ""
    work_authorization: str = ""
    needs_sponsorship: str = ""
    start_date: str = ""
    salary: str = ""
    languages: str = ""
    country: str = ""
    current_company: str = ""
    years: dict[str, float] = Field(default_factory=dict, description="Years per skill; total under 'total'.")
    answers: dict[str, str] = Field(default_factory=dict,
                                    description="Your own answers: regex on the question -> answer, "
                                                "e.g. {'US person': 'No', 'like to be based': 'Remote from Italy'}.")
    cv_file: str = "CV.pdf"
    authorized_in: list[str] = Field(
        default_factory=list,
        description="Where you may work, e.g. ['Italy']. When set, work-permit and sponsorship questions are "
                    "only answered for jobs located there; anywhere else they are left for you.")


# Places a form or a job location can name, to tell "authorized to work in the UK" from Italy.
PLACES = re.compile(
    r"united kingdom|\buk\b|\bu\.k\.|england|london|united states|\bus\b|\busa\b|canada|germany|france|spain|portugal|"
    r"netherlands|ireland|switzerland|sweden|denmark|norway|finland|poland|austria|belgium|italy|italia|"
    r"berlin|munich|paris|madrid|barcelona|lisbon|amsterdam|dublin|zurich|stockholm|copenhagen|warsaw|vienna|"
    r"milan|milano|rome|roma|turin|torino|bologna|padova|singapore|india|australia|brazil|mexico",
    re.IGNORECASE,
)


class FormField(BaseModel):
    id: str
    label: str
    type: Literal["text", "email", "tel", "url", "number", "textarea", "select", "checkbox", "file",
                  "captcha"] = "text"
    options: list[str] = Field(default_factory=list)
    required: bool = False


class Decision(BaseModel):
    field_id: str
    label: str
    action: Action
    value: str = ""
    source: str = ""
    reason: str = ""


class ApplicationPlan(BaseModel):
    company: str = ""
    title: str = ""
    verdict: str = ""
    score: float = 0
    decisions: list[Decision]
    ready: bool = Field(description="Every required field has a value. Submitting is still not done here.")
    ask: list[str] = Field(default_factory=list, description="What the person must do.")
    letter_grounded: bool = True


# label keywords -> (profile attribute, human name of the source)
PROFILE_FIELDS: list[tuple[str, str]] = [
    (r"first (&|and) last name|full name|nome e cognome", "full_name"),
    (r"first name|\bnome\b", "first_name"),
    (r"last name|surname|family name|cognome", "last_name"),
    (r"full name|^name$|your name|nome e cognome", "full_name"),
    (r"e-?mail", "email"),
    (r"phone|telefono|mobile|cellulare", "phone"),
    (r"linkedin", "linkedin"),
    (r"github", "github"),
    (r"website|portfolio|personal site|sito", "website"),
    (r"sponsor", "needs_sponsorship"),
    (r"authori[sz]ed to work|right to work|work permit|eligible to work|autorizzat", "work_authorization"),
    (r"start date|notice period|available to start|when can you start|disponibilit", "start_date"),
    (r"salary|compensation|\bral\b|retribuzione", "salary"),
    (r"^country\b|country of residence|^paese", "country"),
    (r"current (company|employer)|azienda attuale", "current_company"),
    (r"city|location|where are you based|città|residenza", "city"),
    (r"(?<!programming )(?<!coding )languages?\b(?! (have you|do you) (used|use|code|program|build))(?!.*\b(production|software|code|coding|framework))|lingue", "languages"),
]


def _pick(value: str, options: list[str]) -> str | None:
    if not options:
        return value
    low = value.lower()
    for o in options:
        if o.lower() == low or (low and low in o.lower()) or (o.lower() and o.lower() in low):
            return o
    return None


# A CV can seed an answer about work done; it cannot say what someone wants or prefers.
ABOUT_WORK = re.compile(r"project|experience|built|build|shipped|ship|worked on|tell us about|describe|example|"
                        r"challeng|achievement|proud|accomplish|feature|decision|problem you", re.IGNORECASE)
YES_NO = re.compile(r"\s*(is|are|do|does|did|will|would|can|could|have|has|were|was)\b", re.IGNORECASE)


class ApplyAgent:
    def __init__(self, jobfit: JobFit, profile: Profile) -> None:
        self.jf = jobfit
        self.profile = profile

    def plan(self, ad: str, form: list[FormField], company: str = "",
             report: FitReport | None = None) -> ApplicationPlan:
        report = report or self.jf.analyze(ad, with_letter=True)
        decisions = [self.decide(f, report) for f in form]
        missing = [d for d, f in zip(decisions, form) if f.required and d.action in ("ask", "refuse")]
        ask = [f"{d.label}: {d.reason}" for d in decisions if d.action == "ask"]
        return ApplicationPlan(
            company=company, title=report.title, verdict=report.verdict, score=report.score,
            decisions=decisions, ready=not missing, ask=ask,
            letter_grounded=not ungrounded_skills(report.letter, self.jf.cv),
        )

    # One field -> one decision. Order matters: protected and human-only checks come first.
    def decide(self, f: FormField, report: FitReport) -> Decision:
        base = {"field_id": f.id, "label": f.label}
        if PROTECTED.search(f.label):
            return Decision(**base, action="ask" if f.required else "refuse",
                            reason="Protected personal question. Never filled automatically; "
                                   "you decide whether to answer.")
        if f.type == "captcha" or HUMAN_ONLY.search(f.label):
            return Decision(**base, action="ask", reason="Only a person can do this step.")
        for pattern, answer in self.profile.answers.items():
            if re.search(pattern, f.label, re.IGNORECASE):
                chosen = _pick(answer, f.options)
                if chosen is not None:
                    return Decision(**base, action="fill", value=chosen, source=f"profile: your answer for '{pattern}'")
        if f.type == "file":
            if re.search(r"cv|resume|curriculum", f.label, re.IGNORECASE):
                return Decision(**base, action="attach", value=self.profile.cv_file, source="profile: cv_file")
            return Decision(**base, action="ask", reason="Unknown file requested.")
        if LETTER.search(f.label):
            if not report.letter:
                return Decision(**base, action="ask", reason="No letter available.")
            return Decision(**base, action="fill", value=report.letter,
                            source="letter, checked: every skill it names is in the CV")
        if YEARS_Q.search(f.label):
            return self._years(f, base)
        if (hit := self._profile(f, base)) is not None:
            return hit
        if YES_NO_Q.search(f.label) and (skills := find_skills(f.label, include_weak=False)):
            return self._has_skill(f, base, next(iter(skills)))
        if (f.type == "textarea" or len(f.label.split()) >= 7) and ABOUT_WORK.search(f.label) \
                and not YES_NO.match(f.label):
            return self._draft(f, base)
        return Decision(**base, action="ask", reason="Question not covered by the profile or the CV.")

    def _draft(self, f: FormField, base: dict) -> Decision:
        """Open questions are never sent on their own. A draft built only from CV lines goes
        into the log, so the person edits instead of starting from a blank box."""
        sections = {c.id: c.section for c in self.jf.cv}
        hits = [e for e in self.jf.retriever.search(f.label, k=6, expand=True)
                if section_rank(sections.get(e.chunk_id, "")) <= 1 and len(e.text) > 40][:2]
        if not hits:
            return Decision(**base, action="ask", reason="Open question, and no CV line fits it. Write it yourself.")
        draft = " ".join(re.sub(r"^[-*•]\s*", "", e.text.strip()).rstrip(".") + "." for e in hits)
        return Decision(**base, action="ask", value=draft,
                        source="draft from CV lines " + ", ".join(e.chunk_id for e in hits),
                        reason="Open question: a draft from your CV is ready. Review it before it is sent.")

    job_location: str = ""  # set by the caller for each job

    def _authorized_here(self, label: str) -> bool | None:
        """True / False when the place is known, None when neither the question nor the job says."""
        allowed = [a.lower() for a in self.profile.authorized_in]
        for text in (label, self.job_location):
            named = {m.lower() for m in PLACES.findall(text or "")}
            if named:
                return any(a in text.lower() for a in allowed)
        return None

    def _profile(self, f: FormField, base: dict) -> Decision | None:
        p = self.profile
        if re.search(r"pronounc|twitter|\bx\.com", f.label, re.IGNORECASE):
            return None  # "spell your name as it's pronounced" is not the name field
        for pattern, attr in PROFILE_FIELDS:
            if not re.search(pattern, f.label, re.IGNORECASE):
                continue
            if attr == "salary" and re.search(r"in line with|match(es)? your|acceptable|ok with|fine with", f.label,
                                                 re.IGNORECASE):
                break  # "Is the salary range in line with your expectations?" is a yes/no for you
            if attr in ("work_authorization", "needs_sponsorship") and p.authorized_in:
                here = self._authorized_here(f.label)
                if not here:
                    named = PLACES.search(f.label)
                    where = named.group(0) if named else self.job_location or "another country"
                    return Decision(**base, action="ask", reason=(
                        f"Your profile covers work in {', '.join(p.authorized_in)}; this asks about {where}. "
                        "Answer it yourself." if here is False else
                        "The form does not say which country; answer it yourself."))
            if attr == "first_name":
                value = p.full_name.split()[0]
            elif attr == "last_name":
                value = " ".join(p.full_name.split()[1:])
            else:
                value = str(getattr(p, attr) or "")
            if not value:
                return Decision(**base, action="ask", reason=f"'{attr}' is empty in the profile.")
            chosen = _pick(value, f.options)
            if chosen is None:
                return Decision(**base, action="ask",
                                reason=f"Profile says '{value}', which is not one of the options.")
            return Decision(**base, action="fill", value=chosen, source=f"profile: {attr}")
        return None

    def _years(self, f: FormField, base: dict) -> Decision:
        skills = list(find_skills(f.label, include_weak=False))
        key = skills[0] if skills else "total"
        if key not in self.profile.years:
            return Decision(**base, action="ask",
                            reason=f"No number for {display(key)} in the profile. Numbers are never guessed.")
        years = self.profile.years[key]
        value = f"{years:g}"
        chosen = _pick(value, f.options) if f.options else value
        if chosen is None:
            return Decision(**base, action="ask", reason=f"{value} years does not fit the options.")
        return Decision(**base, action="fill", value=chosen, source=f"profile: years.{key}")

    def _has_skill(self, f: FormField, base: dict, skill: str) -> Decision:
        evidence = [e for e in self.jf.retriever.search(skill, k=5) if skill in find_skills(e.text)]
        sections = {c.id: c.section for c in self.jf.cv}
        evidence.sort(key=lambda e: (section_rank(sections.get(e.chunk_id, "")), -e.score))
        if not evidence:
            return Decision(**base, action="ask",
                            reason=f"The CV has no proof of {display(skill)}. Answer it yourself.")
        yes = _pick("Yes", f.options) if f.options else "Yes"
        if yes is None:
            return Decision(**base, action="ask", reason="No 'Yes' option to choose.")
        return Decision(**base, action="fill", value=yes, source=f"CV line {evidence[0].chunk_id}",
                        reason=evidence[0].text[:140])


# A typical form, used by the demo and the tests. Mirrors what Greenhouse,
# Lever and Ashby forms ask most often.
SAMPLE_FORM: list[FormField] = [
    FormField(id="first", label="First name", required=True),
    FormField(id="last", label="Last name", required=True),
    FormField(id="email", label="Email", type="email", required=True),
    FormField(id="cv", label="Resume/CV", type="file", required=True),
    FormField(id="linkedin", label="LinkedIn profile", type="url"),
    FormField(id="github", label="GitHub", type="url"),
    FormField(id="auth", label="Are you authorized to work in the EU?", type="select",
              options=["Yes", "No"], required=True),
    FormField(id="sponsor", label="Will you require visa sponsorship?", type="select", options=["Yes", "No"]),
    FormField(id="nationality", label="Nationality", required=False),
    FormField(id="py_years", label="How many years of experience do you have with Python?", type="number",
              required=True),
    FormField(id="k8s_years", label="How many years of experience do you have with Kubernetes?", type="number"),
    FormField(id="rag", label="Do you have experience with RAG?", type="select", options=["Yes", "No"]),
    FormField(id="java", label="Do you have experience with Java?", type="select", options=["Yes", "No"]),
    FormField(id="why", label="Why do you want to work with us?", type="textarea", required=True),
    FormField(id="start", label="When can you start?"),
    FormField(id="dob", label="Date of birth"),
    FormField(id="captcha", label="Please verify you are human", type="captcha", required=True),
]
