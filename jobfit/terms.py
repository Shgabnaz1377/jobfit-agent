"""Open-vocabulary check: named technologies the ad asks for that the CV never mentions.

The skill vocabulary (skills.py) knows ~150 skills well. Real ads keep naming tools it has
never seen (Bazel, Buildkite, Salesforce, Marketo...). This module needs no list of skills:
a word counts as a named technology if it is written like one (capitalised mid-sentence,
or with digits / ++ / # / .js / camelCase) and is not a common word. Aliases and "related"
links come from GitHub's open topic list (tech_terms.py), so 'k8s' finds Kubernetes and a CV
with Docker is 'related' to an ad asking for containers.
"""

from __future__ import annotations

import re

from .tech_terms import TERMS

NAME_TO_TOPIC: dict[str, str] = {}
for _topic, (_names, _related) in TERMS.items():
    for _n in _names:
        NAME_TO_TOPIC.setdefault(_n, _topic)

# Capitalised words that are not technologies.
COMMON = {w.lower() for w in ["I", "We", "You", "Our", "Your", "The", "A", "An", "And", "Or", "In", "On", "For", "With", "To", "Of", "As", "At", "By", "From", "If", "It", "This", "That", "These", "Those", "Experience", "Strong", "Solid", "Good", "Excellent", "Ability", "Knowledge", "Understanding", "Familiarity", "Proficiency", "Proficient", "Bonus", "Nice", "Plus", "Must", "Requirements", "Required", "Preferred", "Bachelor", "Bachelors", "Master", "Masters", "Degree", "PhD", "MSc", "BSc", "English", "French", "German", "Italian", "Spanish", "Portuguese", "Dutch", "Europe", "European", "EU", "EMEA", "US", "UK", "USA", "Remote", "Hybrid", "AI", "ML", "LLM", "LLMs", "API", "APIs", "Hands", "Build", "Built", "Building", "Previous", "Proven", "Prior", "Working", "Comfortable", "Deep", "Demonstrated", "Expert", "Expertise", "Track", "Ideally", "Some", "Basic", "Any", "Other", "Have", "Has", "Are", "Is", "Be", "Can", "Will", "Who", "What", "When", "Where", "How", "Why", "Computer", "Science", "Engineering", "Software", "Data", "Mathematics", "Physics", "Statistics", "Business", "Product", "Design", "Engineer", "Engineers", "Senior", "Junior", "Lead", "Staff", "Principal", "Team", "Teams", "Company", "Customer", "Customers", "Users", "Cloud", "Web", "Open", "Source", "You're", "You've", "We're", "GenAI", "Gen", "Machine", "Learning", "STEM", "Agile", "Scrum", "Git", "Familiar", "Fluent", "Fluency", "Native", "Monday", "Friday", "January", "December", "Experience", "Experienced", "Knowledgeable", "Exposure", "Understanding", "Ownership", "Ph.D", "MBA", "PQE", "CS", "Proof", "Concept", "London", "Berlin", "Paris", "Munich", "Madrid", "Barcelona", "Lisbon", "Amsterdam", "Dublin", "Milan", "Rome", "Zurich", "Stockholm", "Copenhagen", "Warsaw", "Prague", "Vienna", "Brussels", "Italy", "Germany", "France", "Spain", "Portugal", "Netherlands", "Ireland", "Switzerland", "Sweden", "Denmark", "Poland", "Austria", "Belgium", "England", "Wales", "Scotland", "America", "Americas", "APAC", "LATAM", "DACH", "Nordics", "Iberia", "Benelux"]}

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-/]*[A-Za-z0-9+#]|[A-Z]")


def named_terms(line: str) -> set[str]:
    """Technologies named in one line, as topics ('Kubernetes' and 'k8s' -> 'kubernetes')."""
    out: set[str] = set()
    words = [part for tok in _TOKEN.findall(line) for part in tok.split("/") if part]
    for i, word in enumerate(words):
        w = word.strip(".-")
        low = w.lower()
        special = bool(re.search(r"[a-z][A-Z]|\.js$|\+\+|#|\d", w))
        # A capitalised first word is only a name if GitHub's topic list knows it.
        capital = w[:1].isupper() and (i > 0 or low in NAME_TO_TOPIC) and low not in COMMON
        if not (special or capital) or low in COMMON:
            continue
        if w.isupper() and len(w) <= 4 and low not in NAME_TO_TOPIC:
            continue  # unexplained acronyms (SDLC, RCA, PoV) are too noisy
        out.add(NAME_TO_TOPIC.get(low, low))
    return out


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9+#. ]", " ", text.lower()) + " "


class TermIndex:
    """Which named technologies the CV shows, directly or through a related topic."""

    def __init__(self, cv_text: str) -> None:
        self.cv = _norm(cv_text)

    def _has(self, topic: str) -> bool:
        names = TERMS.get(topic, ([topic], []))[0] or [topic]
        return any(f" {n} " in self.cv for n in [topic, *names])

    def status(self, topic: str) -> str:
        if self._has(topic):
            return "met"
        if any(self._has(r) for r in TERMS.get(topic, ([], []))[1]):
            return "related"
        return "missing"
