"""A small skill vocabulary: canonical name -> the ways people write it.

Used by the offline extractor, by retrieval (to expand a query) and by the
grounding check on letters. Keeping one vocabulary means the three agree.
"""

from __future__ import annotations

import re
from functools import cache

SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "typescript": ["typescript", "type script"],
    "javascript": ["javascript"],
    "node.js": ["node.js", "nodejs", "node"],
    "java": ["java"],
    "kotlin": ["kotlin"],
    "c#/.net": ["c#", r"\.net\b", "dotnet"],
    "rust": ["rust"],
    "c++": [r"c\+\+"],
    # Plain C: only where it clearly means the language ("C programming", "in C", "C, Go").
    "c": [r"(?-i:C)(?=\s+(?:programming|language|developer|code|codebase)\b)", r"(?<=\bin )(?-i:C)\b(?![+#])",
          r"(?-i:C)(?=,\s*(?:Golang|Go|Rust|C\+\+|Python|Java))"],
    "scala": ["scala"],
    "php": ["php", "laravel"],
    "ruby": ["ruby", "rails"],
    "go": ["golang", r"(?-i:Go)(?=\s*[,/).]|\s*$|\s+(?:and|or)\s)", r"(?<=in )(?-i:Go)\b",
           r"(?-i:Go)(?=\s+(?:backend|services?|developer|engineer|code|microservices|programming))"],
    "git": ["git", "version control"],
    "data structures": ["data structures", "algorithms"],
    "django": ["django", "drf", "django rest framework"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "vue": ["vue", "vue.js", "vue 3", "nuxt"],
    "react": ["react", "react.js", "next.js"],
    "angular": ["angular"],
    "postgresql": ["postgresql", "postgres", "pgvector"],
    "redis": ["redis"],
    "celery": ["celery", "task queue", "message queue", "queues"],
    "docker": ["docker", "container", "containers", "containerized"],
    "kubernetes": ["kubernetes", "k8s", "helm", "gke", "eks", "aks"],
    "terraform": ["terraform", "infrastructure as code", "iac"],
    "ci/cd": ["ci/cd", "ci", "github actions", "gitlab ci", "continuous integration"],
    "cloud": ["aws", "gcp", "google cloud", "azure", "cloud run", "lambda", "cloud"],
    "llm": ["llm", "llms", "large language model", "large language models", "gpt", "claude",
            "openai", "anthropic", "gemini", "generative ai", "genai", "gen ai"],
    "rag": ["rag", "retrieval-augmented generation", "retrieval augmented generation", "retrieval"],
    "embeddings": ["embedding", "embeddings", "vector database", "vector databases",
                   "vector db", "vector search", "semantic search"],
    "agents": ["agent", "agents", "agentic", "agent loop", "agent harness", "the whole agent", "agent behaviour",
               "agent behavior", "agent patterns", "agent frameworks", "tool use",
               "tool calling", "function calling"],
    "mcp": ["mcp", "model context protocol"],
    "evals": ["eval", "evals", "evaluation", "evaluations", "llm-as-judge", "llm as a judge",
              "benchmark", "benchmarks", "benchmarking"],
    "observability": ["observability", "monitoring", "tracing", "traces", "logging", "metrics",
                      "datadog", "prometheus", "grafana", "opentelemetry"],
    "on-call": ["on-call", "on call", "incident response", "postmortems", "sre", "slos"],
    "auth": ["oauth", "sso", "scim", "rbac", "authentication", "authorization", "permissioning"],
    "kafka": ["kafka", "kafka streams", "event streaming"],
    "spark": ["spark", "pyspark", "databricks"],
    "flink": ["flink"],
    "airflow": ["airflow", "dagster", "prefect"],
    "dbt": ["dbt", "sqlmesh"],
    "data warehouse": ["snowflake", "bigquery", "redshift", "clickhouse", "data warehouse", "warehouses"],
    "data lake": ["iceberg", "delta lake", "duckdb", "object storage", "s3"],
    "mongodb": ["mongodb", "nosql", "dynamodb"],
    "graphql": ["graphql"],
    "gpu": ["gpu", "cuda"],
    "computer vision": ["computer vision", "vision models", "vlms", "vlm", "image models", "opencv"],
    "mlops": ["mlops", "model deployment", "drift detection", "model monitoring"],
    "sales engineering": ["pre-sales", "presales", "sales engineering", "solutions engineering", "account executives"],
    "prompt engineering": ["prompt engineering", "prompting", "prompts"],
    "fine-tuning": ["fine-tuning", "fine tuning", "finetuning", "lora", "qlora", "post-training"],
    "pytorch": ["pytorch", "torch"],
    "hugging face": ["hugging face", "huggingface", "transformers"],
    "nlp": ["nlp", "natural language processing"],
    "machine learning": ["machine learning", "ml", "scikit-learn", "sklearn", "apprendimento automatico"],
    "build systems": ["bazel", "buildkite", "monorepo build", "build system", "build systems"],
    "marketing": ["marketing operations", "marketing ops", "marketing automation", "marketo", "hubspot",
                  "salesforce", "campaign ops"],
    "developer relations": ["developer relations", "devrel", "developer advocacy", "developer advocate",
                            "on camera", "speak at a conference", "video content"],
    "sql": ["sql", "relational database", "relational databases", "rdbms", "database queries", "relational"],
    "backend": ["backend", "back-end", "back end", "server-side"],
    "oop": ["object-oriented", "object oriented", "oop"],
    "kernel": ["kernel", "low level system", "low-level system", "virtualization", "virtualisation", "hypervisor"],
    "mysql": ["mysql", "mariadb"],
    "data modeling": ["data modeling", "data modelling", "data models", "dimensional model", "schema design"],
    "spreadsheets": ["spreadsheets", "spreadsheet", "excel", "google sheets"],
    "high availability": ["high availability", "replication", "failover"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines", "data-collection pipelines", "pipelines"],
    "pandas": ["pandas", "polars"],
    "gradient boosting": ["xgboost", "lightgbm", "catboost", "boosted decision trees", "gradient boosting"],
    "statistics": ["statistics", "statistical modelling", "statistical modeling", "a/b tests", "experimental design",
                   "statistical analysis", "statistical and data analysis", "a/b testing"],
    "data analysis": ["data analysis", "analyze experiment", "analyse data", "analyzing data", "analytical sql"],
    "frontend": ["frontend technologies", "front-end technologies", "frontend frameworks", "front-end frameworks",
                 "responsive design", "browser fundamentals", "frontend engineering", "front-end engineering",
                 "front-end components", "frontend development", "front-end development"],
    "webhooks": ["webhooks", "webhook"],
    "numpy": ["numpy"],
    "rest api": ["restful", "rest api", "rest apis", "apis", "api"],
    "microservices": ["microservice", "microservices", "distributed systems"],
    "linux": ["linux", "bash", "shell"],
    "testing": ["pytest", "unit tests", "testing", "test automation", "tests", "automated tests",
                "regression tests", "integration tests"],
    "english": ["english"],
    "italian": ["italian", "italiano"],
}

# Phrases that are too generic to count as a skill on their own when they are
# the only match (e.g. "api" in "an API-first company").
WEAK_ALIASES = {"api", "apis", "ci", "cloud", "tests", "testing", "queues", "container",
                "retrieval", "metrics", "logging", "prompts", "agent", "node", "evaluation", "evaluations", "s3",
                "warehouses", "rails", "authentication", "authorization", "pipelines"}


@cache
def _pattern(alias: str) -> re.Pattern[str]:
    # Aliases that already contain regex syntax are used as is.
    if any(ch in alias for ch in "\\(?"):
        return re.compile(r"(?<![\w-])" + alias, re.IGNORECASE)
    # A hyphen may follow ("LLM-powered") but not precede ("non-llm").
    return re.compile(r"(?<![\w-])" + re.escape(alias) + r"(?!\w)", re.IGNORECASE)


def find_skills(text: str, include_weak: bool = True) -> dict[str, str]:
    """Return {canonical skill: first matching alias} found in text."""
    found: dict[str, str] = {}
    for skill, aliases in SKILLS.items():
        for alias in aliases:
            if not include_weak and alias in WEAK_ALIASES:
                continue
            if _pattern(alias).search(text):
                found[skill] = alias
                break
    return found


def aliases(skill: str) -> list[str]:
    return SKILLS.get(skill, [skill])


# When the exact skill is missing, these nearby skills count as partial
# evidence ("has Docker, not Kubernetes yet"). Explainable on purpose.
RELATED: dict[str, list[str]] = {
    "llm": ["nlp", "machine learning"],
    "rag": ["embeddings", "llm", "nlp"],
    "embeddings": ["nlp", "machine learning"],
    "agents": ["llm"],
    "mcp": ["agents", "rest api"],
    "evals": ["testing", "machine learning"],
    "fine-tuning": ["machine learning", "pytorch", "hugging face"],
    "pytorch": ["machine learning"],
    "hugging face": ["machine learning", "nlp"],
    "kubernetes": ["docker"],
    "etl": ["airflow", "celery"],
    "node.js": ["javascript", "typescript"],
    "kotlin": ["java"],
    "airflow": ["celery"],
    "data warehouse": ["postgresql", "sql"],
    "mlops": ["machine learning", "ci/cd"],
    "gradient boosting": ["machine learning"],
    "git": ["ci/cd"],
    "angular": ["vue", "typescript"],
    "observability": ["celery"],
    "flask": ["django", "fastapi"],
    "fastapi": ["django", "flask"],
    "django": ["fastapi", "flask"],
    "react": ["vue"],
    "vue": ["react"],
    "typescript": ["javascript"],
    "sql": ["postgresql"],
    "postgresql": ["sql"],
    "mysql": ["postgresql", "sql"],
    "data modeling": ["postgresql", "sql"],
}

_DISPLAY = {"llm": "LLMs", "rag": "RAG", "mcp": "MCP", "nlp": "NLP", "ci/cd": "CI/CD",
            "postgresql": "PostgreSQL", "fastapi": "FastAPI", "pytorch": "PyTorch",
            "typescript": "TypeScript", "javascript": "JavaScript", "rest api": "REST APIs",
            "sql": "SQL", "vue": "Vue", "evals": "evaluations (evals)", "node.js": "Node.js",
            "c#/.net": "C#/.NET", "c++": "C++", "c": "C", "oop": "object-oriented programming", "backend": "back-end", "mongodb": "MongoDB/NoSQL", "graphql": "GraphQL",
            "gpu": "GPU training", "mlops": "MLOps", "dbt": "dbt", "auth": "auth (OAuth/SSO/RBAC)",
            "on-call": "on-call / SRE", "etl": "ETL / data pipelines",
            "numpy": "NumPy"}


def display(skill: str) -> str:
    return _DISPLAY.get(skill, skill[:1].upper() + skill[1:])
