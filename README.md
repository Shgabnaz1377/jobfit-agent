# JobFit Agent

**[Live demo](https://shgabnaz1377.github.io/jobfit-agent/)**: paste any job ad and any CV; the real Python package runs in your browser through WebAssembly (Pyodide), nothing is uploaded.

An LLM agent that reads a job ad, finds evidence in a CV with hybrid retrieval,
gives an honest verdict (high / medium / low, or **unclear** when it understood too
little), drafts a cover letter that **only claims what the CV can prove**, and plans
an application form field by field with the **source of every answer**.
Built eval-first: every change runs against a golden set in CI, and the build
fails if quality drops.

```
$ jobfit analyze examples/ai_engineer.txt --offline
AI Engineer
Fit score: 72.2/100
  ~ llm                (must)     ✓ = evidence found
  ✓ python             (must)     ~ = only a related skill found
  ✓ fastapi            (must)     ✗ = nothing found
  ...
```

## How it works

```mermaid
flowchart LR
  A[Job ad] --> B[Extract requirements<br/>rules or Claude + Pydantic]
  B --> C[Hybrid retrieval<br/>BM25 + vectors over CV chunks]
  C --> D[Match + score<br/>met / partial / missing]
  D --> E[Draft letter]
  E --> F{Grounding check}
  F -- passes --> G[Report + letter<br/>a person reviews it]
  F -- invents a skill --> H[Template fallback]
  H --> G
```

| Step | File | What it does |
| --- | --- | --- |
| Extract | `jobfit/extract.py` | Rule-based extractor (offline, deterministic) or Claude returning JSON that is validated with Pydantic; skills outside the vocabulary are dropped, bad JSON falls back to rules. |
| Chunk | `jobfit/cv.py` | One chunk per CV bullet, labelled with its section. |
| Retrieve | `jobfit/retrieve.py` | BM25 + hashed character-n-gram vectors, min-max normalised and mixed (alpha 0.6). The section heading is indexed with each chunk (contextual chunks); queries are expanded with skill aliases. |
| Score | `jobfit/score.py` | `met` if a chunk names the skill, `partial` if it names a related one (Docker for Kubernetes), else `missing`. Must-haves weigh double; asking for more years than the CV has multiplies the score by 0.7. |
| Letter | `jobfit/letter.py` | Template writer or Claude. `ungrounded_skills()` rejects any sentence that claims a skill the CV does not show, unless it is an honest "I have not worked with X". |
| Verdict | `jobfit/score.py` | `unclear` if fewer than half of the requirement lines were understood or fewer than 3 skills were found; `low` if a must-have main language (Java, Go, Node.js…) is missing; then score and number of must-have gaps. The lines it could not read are returned, not hidden. |
| Apply | `jobfit/apply.py` | For each form field: `fill` (with its source: profile fact, CV line or the grounded letter), `attach`, `ask` a person, or `refuse`. Protected questions (nationality, birth date, gender…) are checked first and the profile model has no field for them; numbers come only from the profile; CAPTCHAs go to a person. It never submits. |
| Agent | `jobfit/agent.py` | Tool-use loop on the Anthropic Messages API with a hard step budget. Tools can read and draft; nothing can send or submit. |
| MCP | `jobfit/mcp_server.py` | The same four tools (`search_cv`, `score_fit`, `draft_letter`, `plan_application`) over the Model Context Protocol, for Claude Desktop. |
| API + UI | `jobfit/api.py` | FastAPI `POST /api/analyze` and a one-page UI at `/`. |
| Browser demo | `jobfit/web.py`, `web/` | The same package loaded into Pyodide; `web/build.py` assembles the static site and CI deploys it to GitHub Pages with the latest eval numbers. |
| Tracing | `jobfit/llm.py` | Every model call logs tag, model, tokens and latency to `traces/llm.jsonl`. |

## Evals

`python -m evals.run` (offline mode, the one CI runs):

| Metric | Value | Gate |
| --- | --- | --- |
| Requirement extraction F1 (12 labelled ads) | 1.00 | ≥ 0.80 |
| Extraction F1 on 6 **held-out** ads | 0.98 | reported |
| Must-have vs nice-to-have accuracy | 1.00 | reported |
| Retrieval recall@3 (16 natural-language queries) | 0.84 | ≥ 0.80 |
| Retrieval MRR | 0.83 | reported |
| Ranking: every "good fit" ad scores above every "poor fit" ad | 1.00 | ≥ 0.85 |
| Letters with zero ungrounded claims | 1.00 | = 1.00 |

How the numbers moved while building it (same golden set):

| Change | Retrieval recall@3 | Ranking | Grounded letters |
| --- | --- | --- | --- |
| First version | 0.67 | 0.63 | 0.08 |
| Section headings indexed with chunks, light stemming, alias expansion | 0.84 | | |
| Years-of-experience penalty, and one ad relabelled "poor fit" because the CV shows no agent work yet | | 0.89 | |
| Grounding check reads sentences, allows honest "I have not…" | | | 1.00 |

The 12 main ads were written for this eval, modelled on real AI-engineer postings
(December 2026), and the extractor's vocabulary was tuned on them, so their 1.00
is optimistic. The 6 held-out ads were written afterwards and not tuned on; they
are the honest number. Fit labels ("good" / "poor") describe the CV in
`data/cv/` as it is today.

## From search to a filled application

The same rules, driving a real browser:

```bash
pip install -e ".[browser]"          # uses your installed Google Chrome
cp examples/jobfit.example.json jobfit.json   # your facts, CV files, boards to search
jobfit find                          # Greenhouse / Lever / Ashby boards -> ranked queue.json
jobfit apply https://jobs.ashbyhq.com/acme/123/application   # fill one form, stop before submit
jobfit run --limit 5                 # fill every high/medium fit not done yet (dry run)
jobfit run --limit 5 --submit        # submit the ones where every required field is answered
```

| Situation | What it does |
| --- | --- |
| Field it can answer | Fills it from a profile fact, a CV line or the grounded letter, and logs the source |
| CV upload | Italian ad -> Italian CV, otherwise English |
| "Years of X" not in the profile | Leaves it, reports "needs you". Never guesses a number |
| Form **requires** nationality, citizenship, birth date, ethnicity... | Skips the whole job, logs why |
| Form requires pronouns or gender | Never filled; the job waits for you ("needs you") |
| "Authorized to work in the country you applied for?" | Answered only if the job is in a place listed in `authorized_in`; otherwise left for you |
| CAPTCHA, login, e-mailed code | Stops, reports "needs you" with the link |
| Anything required still open | Does not submit, even with `--submit` |
| Searchable dropdowns (Greenhouse, Ashby) | Types the answer and picks a real option; no match -> "needs you" |
| Optional extra consent (talent pool, demographics, marketing) | Left unticked; the privacy consent for the application itself is given |
| Company already applied to | Skipped: reads JobFit's log plus any history files you list (`history` in the config: CSV, `date\|Company\|status` lines, or names) |
| A long open question ("tell us about an ML feature you shipped") | Never sent. A draft made only from your CV's work and project lines is saved in the log for you to edit |
| A question only you can answer ("are you a US person?") | Add it once to `profile.answers` (pattern -> answer); it is used every time after that. Protected questions are still refused |

### Every day, by itself

```bash
jobfit daily --submit --limit 10     # new ads only -> apply -> reports/2026-12-22.md and .html
# cron, every morning at 9:00:  0 9 * * *  cd ~/jobs && jobfit daily --submit >> daily.log 2>&1
```

With `"authorized_in": ["Italy"]` in the profile, the daily run does not apply to jobs
located elsewhere ("Remote - US") or whose ad says "must be eligible to work in France" or "the
U.K."; they are listed in the report instead. "Eligible to work in the EU" is left for you to judge.

- Only ads not seen on an earlier day (`seen.json`), one application per company, best fit first.
- Only a **high** fit is ever sent without you, and only when every required field has a
  sourced answer. Medium fits are filled and listed under "Waiting for you".
- Companies in the log or in any `history` file are never applied to again, so another tool
  that applies for you can share the same files. A lock file stops two runs overlapping.
- The report lists what was sent, what needs you (questions, CV drafts for open answers),
  what was skipped and why, and the other new ads with their verdicts. It stays next to
  your config; nothing is published.

Checked on nine real forms (Elastic, Monzo, Figma, Deliveroo on Greenhouse; Pigment, Musixmatch on Lever;
Photoroom, Temporal, Sentry on Ashby), reading fields only. Sentry showed that "race
conditions" (and "tracing") matched the protected-question list; fixed. Figma (London) showed that
a work-permit "Yes" for Italy was being given for a UK job; now it depends on the job's country.
Deliveroo showed "Which programming languages have you used..." being answered with the spoken
languages; fixed (it now gets a draft from the CV for you to review). A required pronouns
field is never filled and leaves the job for you; only required questions about origin
(nationality, citizenship, birth date, ethnicity...) skip the job. They found: Lever's custom questions
hide the question text in a card label; 'ral' (Italian for salary) matched inside 'Temporal';
'Preferred First & Last Name' was read as the last name; yes/no questions and questions
about what you want got CV drafts. All fixed and tested. Elastic was skipped because a required question asks for
citizenship. The field lists are in `tests/fixtures/real_forms/`.

Every attempt is one line in `applications.jsonl` (status, and per field: action,
value, source), so any answer can be traced. Tested in CI on local forms with Chrome:
listing -> form, dry run, real submit, required-nationality skip, CAPTCHA.

## Real job ads: where it is wrong

182 real postings from 22-23 December 2026 (Ashby, Greenhouse and Lever boards: ElevenLabs,
Supabase, LangChain, Cohere, Mollie, GitLab, Adyen, Figma, Neo4j, Elastic, Stripe,
Celonis, MongoDB, Canonical, SumUp, Monzo, Dataiku, Vercel, Pigment, Palantir, Granola, Baseten, Quantexa, Wayve, n8n, Resend, Writer, Deliveroo, GoCardless, Intercom, Mollie, Satispay, Alan and others), each
labelled high / medium / low fit for the CV by a person **before** the tool ran on
it. Requirement lines are in `evals/golden/jobs_real.jsonl`.

The method: fix on one batch, then measure on a **new batch the code has never
seen**, once. Each row below is that first, untuned run.

| Batch (first run, before any fix for it) | Ads | Same verdict as the person | "Unclear" | Badly wrong (high vs low) |
| --- | --- | --- | --- | --- |
| Dev batch, first version | 14 | 3 (21%) | 4 | 1 |
| Fresh batch 1, after senior / production rules | 13 | 8 (62%) | 2 | 1 |
| Fresh batch 2, after the core-skill rule | 10 | 5 (50%) | 3 | 0 |
| Fresh batch 3, after soft-skill and vocabulary fixes | 10 | 7 (70%) | 2 | 0 |
| Fresh batch 4, after framework-swap and few-skills rules | 12 | 4 (33%) | 2 | 0 |
| Fresh batch 5, after language, any-of and years-per-tool rules | 7 | 2 (29%) | 2 | 0 |
| Fresh batch 6, after the batch 5 fixes | 10 | 6 (60%) | 2 | 1 |
| Fresh batch 7 (small startups on Lever / Ashby), after the batch 6 fixes | 8 | 2 (25%) | 2 | 1 |
| Fresh batch 8 (Ashby), no rule changes, used for the A/B below | 10 | 4 (40%) | 4 | 0 |
| Fresh batch 9 (Ashby, Greenhouse, Lever; many senior roles, so easier) | 17 | 12 (71%) | 2 | 0 |
| Fresh batch 10 (non-senior titles only, Greenhouse / Ashby), after the batch 9 fixes | 14 | 7 (50%) | 3 | 0 |
| Fresh batch 11 (non-senior, Greenhouse / Ashby / Lever), after the batch 10 fixes | 14 | 10 (71%) | 1 | 0 |
| Fresh batch 12 (non-senior, Ashby: AI start-ups, many sales / support / platform roles), after the batch 11 fixes | 15 | 7 (47%) | 3 | 0 |
| Fresh batch 13 (non-senior, Greenhouse: Deliveroo, GoCardless, Intercom...), after the batch 12 fixes | 14 | 8 (57%) | 3 | 0 |
| Fresh batch 14 (non-senior, Ashby: Dust, Supabase, Mollie and Satispay in Milan, Alan...), after the batch 13 fixes | 14 | 6 (43%) | 4 | 0 |

All 182 with today's code (it has seen all of them, so this is optimistic):
74% same verdict, 13% unclear, 0% badly wrong.

**What matters for sending on its own:** across all 182 ads, it called 13 "high". The
person rated 4 of those high, 9 medium and **none low**. So an unattended "high" has so far
never been a job the person would not apply to, but it is generous: most are only medium.
Of the person's low ratings, none was called high.

Fixes from batch 12: "Linux and Kubernetes to debug production systems. A GPU cluster is a plus."
made Kubernetes optional as well; a "plus" / "ideally" now only covers its own sentence or the
", ideally ..." tail. No other verdict among the 139 older ads changed. A job title that names
another kind of work (technical support, sales / GTM, developer relations, security, site
reliability, legal) now gives "low" when the CV shows none of that work, even if the skills
overlap: 5 verdicts moved to the person's "low", none moved away from it (this was found on ads
it had seen, so the next batch will tell if it holds). It held on batch 13: it fired once
(Intercom "Technical Support Engineer") and was right.

Fixes from batch 13: "(we use Go, Ruby/Rails, Python, Scala, and Rust)" describes the team's stack,
so it no longer means "you lack four main languages"; a "New Grad" title (or "graduated within
the last year") now caps the experience at about one year, so a CV with three years gets "low".
No older verdict changed.

Fixes from batch 14: the job-title rule held again (it fired on three pre-sales / developer
relations ads, all right). "Fließendes Deutsch (C1)" is now read as requiring German (languages
are also recognised by their own names: Deutsch, français, italiano, español...); "TypeScript, Rust
(not a requirement)" no longer makes Rust a must-have. One older verdict moved, to the person's. Batch 12 also shows the
limit of rules: sales (GTM), solutions and platform roles written as prose stay "unclear" or
"medium" where a person says low; that needs reading the meaning, not more keywords.

A dry run of the next day's search (65 real boards, 41 matching ads, scored in the browser demo
with the same code) found two "high" calls that would have been sent without the person:
Satispay "Software Engineer III, Backend" ("Deep expertise in Java and Spring Boot, with ...
dependencies like banking APIs": the word "like" made Java one alternative among several) and
Supabase "FinOps Engineer" (cloud cost work). Both fixed: "like / such as / e.g." now only offers
alternatives for what follows it; FinOps joins the other-work titles; "Director" and "VP" titles
count as senior. No verdict on the labelled ads changed.

Fixes from batch 9: "3+ years of software engineering, with TypeScript" no longer means 3 years
of TypeScript; "(EKS preferred)" no longer makes Kubernetes optional; Vue at a job now proves
JavaScript and PostgreSQL proves SQL; "deep hands-on X" with only a related skill is low.
Fixes from batch 10: "3+ years in technical GTM" or "in developer support" is checked against
the kinds of work the CV shows, not only its skills; "a language such as Java or Go" lists
examples, so it no longer blocks.
Fixes from batch 11: "proven expertise in X", "advanced proficiency", "mastery" count as deep
asks, and a deep ask the CV only shows in a project is low. Tried and dropped: a "performance
tuning" skill, which turned two PostgreSQL DBA ads the person rated low into "high".

The first runs did **not** improve steadily: batches 4 and 5 came from bigger companies
(Elastic, Stripe, Canonical) whose ads have patterns earlier batches never showed, and
batch 6 recovered to 60%. Each batch still finds new ways to be wrong (batch 6: a
"new grads, up to 18 months" ceiling, "relational databases" not read as SQL); that
is the honest state. Batch 7 (startup ads written as prose, plus Bazel, marketing-ops
and developer-relations roles the vocabulary did not know) dropped to 25%.

**A different approach, tested honestly (batch 8).** Instead of more word rules, an
open-vocabulary check: any product-like name in a must-have line (capitalised, camelCase,
`.js`, `++`...), mapped through 1,789 technology names and aliases from GitHub's topic
list and Linguist, and looked up in the CV. Rule: two or more must-have lines whose tools
the CV never mentions block "high", half or more make it "low". On the 84 ads it had
seen it moved 77% to 80%. On batch 8, labelled first and never seen: rules alone 4/10,
rules plus the check 4/10, and it turned one correct-ish "unclear" into a wrong "low".
**So the check does not decide anything.** It stays as information: reports list
"tools the ad names that your CV never mentions" (`unknown_tools`), which is useful to
read, but the verdict ignores it. (A small local embedding model was the other option;
the model hosts are not reachable from this build environment, so it was not tried.)

**Where the rules stop:** after seven rounds the first-run score on unseen ads swings
between 25% and 70% and is not trending up. Each fix is real, but the next batch
always brings words the vocabulary has never seen. The next step is LLM extraction
(`--llm`, already built and unit-tested) measured on these same 182 ads, not more rules.

What changed between batches, and why:

- **A Java job scored 100** (dev batch): Java was not in the vocabulary. Larger
  vocabulary, a "main language you don't use" blocker, and an `unclear` verdict when
  too few requirement lines were understood.
- **Too optimistic on senior AI roles** (dev batch): a side project counted like years
  of work. Now a requirement asked "in production" / "shipped" / "N years" is only
  `partial` when the proof is a project or the skills list, not a job; senior titles
  and asks of 2+ years more than the CV are `low`.
- **"Machine Learning Engineer" rated high** (batch 1): the skill in the job title
  had no proof from a job. The title's skill is now the core: missing makes the
  verdict `low`, project-only caps it at `medium`.
- **Plain-language ads read as "unclear"** (batch 2): lines about communication or
  teamwork were counted as unread requirements. They no longer count; degree, clean-code
  and "debug" lines neither.
- **React asked, Vue shown, rated high** (batch 3): a framework found only through a
  sibling now blocks `high`. So does a must-have asked "in production" that the CV shows
  only in projects, and `high` needs at least 3 proven must-haves.
- **"Native German" ignored** (batch 4): required human languages are now read and
  checked against the CV's language list.
- **"2+ years with Node.js" rated medium** (batch 4): years asked for one named tool
  the CV does not show make it `low`; "at least four years" (in words) is read.
- **"Java, Python, Ruby, Go etc." blocked as Java** (batch 4-5): a list of alternatives
  is one requirement, met if any one is; "we do not expect prior knowledge" lists are
  optional; plain C is a language.
- **"Up to 18 months of experience" rated unclear** (batch 6): an entry-level ceiling
  below the CV's years is now `low`; "relational databases", back-end and
  object-oriented programming are read.

What is left, honestly: on ads it has never seen, it agrees with the person about
1 time in 2 (25% to 70% per batch). Ads that are about the person rather than
skills (developer relations, "lead cross-team initiatives") still get "unclear" or
are judged one step too kindly. Many fresh ads were senior roles, which are easy
to call "low", so the per-batch numbers flatter it a little. Use it as a fast first
filter with reasons, not as the decision.

## What does not work yet

- **Synonyms outside the vocabulary.** "teaching and mentoring" does not find "Taught Python"; "models call our internal tools" is not recognised as agents. A hosted embedding model behind the `Embedder` protocol should fix the first; the retrieval eval will show if it does.
- **LLM mode has no published eval numbers yet.** It is covered by unit tests with fake clients; `python -m evals.run --llm` runs it with an `ANTHROPIC_API_KEY`.
- **Fit labels are one person's judgement** on 182 ads. Small sample, read the numbers as a regression alarm, not a benchmark.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                       # 32 tests, 4 drive Chrome
python -m evals.run             # evals + gates
jobfit analyze examples/ai_engineer.txt --offline
uvicorn jobfit.api:app          # http://localhost:8000
export ANTHROPIC_API_KEY=...    # optional: Claude for extraction, letters and the agent
jobfit agent "Should I apply to this? $(cat examples/ai_engineer.txt)"
```

Claude Desktop (MCP):

```json
{"mcpServers": {"jobfit": {"command": "python", "args": ["-m", "jobfit.mcp_server"]}}}
```

Docker: `docker build -t jobfit . && docker run -p 8000:8000 jobfit`

## Data credits

`jobfit/tech_terms.py` is built by `tools/build_terms.py` from GitHub Explore topics
(CC-BY-4.0) and GitHub Linguist's language list (MIT).

## Stack

Python 3.11+, Pydantic, NumPy, FastAPI, Anthropic SDK, MCP Python SDK 2.x, pytest, GitHub Actions.

MIT licence. By [Shabnaz Ghaffari](https://www.shabnazghaffari.com).
