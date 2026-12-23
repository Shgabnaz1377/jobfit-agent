"""Run every eval and print one table. Exit code 1 if a gate fails.

  python -m evals.run            # offline (rule extractor, template letters)
  python -m evals.run --llm      # same golden set through Claude (needs ANTHROPIC_API_KEY)

Metrics
- extraction: precision / recall / F1 of the skill set vs. hand labels,
  must-have accuracy on correctly found skills, min-years exact match
  (holdout_*: the same on 6 ads written AFTER the extractor was tuned, so they
  show how it does on text it has not been fitted to)
- retrieval: recall@3 and MRR on natural-language queries
- scoring: pairwise ranking accuracy, i.e. does every "high fit" ad score above every "low fit" ad
- letters: share of letters with zero ungrounded skills (must be 100%)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from jobfit.letter import ungrounded_skills
from jobfit.pipeline import JobFit

HERE = Path(__file__).parent
GATES = {"extraction_f1": 0.80, "retrieval_recall@3": 0.80, "ranking_accuracy": 0.85, "letters_grounded": 1.0}


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / "golden" / name).read_text().splitlines() if line.strip()]


def eval_extraction(jf: JobFit, jobs: list[dict]) -> tuple[dict, list[dict]]:
    tp = fp = fn = must_ok = must_n = years_ok = 0
    rows = []
    for job in jobs:
        reqs = jf.extractor.extract(job["ad"])
        got = {r.skill: r.must_have for r in reqs.requirements}
        expected = {s: True for s in job["must"]} | {s: False for s in job["nice"]}
        hit = set(got) & set(expected)
        tp += len(hit)
        fp += len(set(got) - set(expected))
        fn += len(set(expected) - set(got))
        must_n += len(hit)
        must_ok += sum(got[s] == expected[s] for s in hit)
        years_ok += reqs.min_years == job["min_years"]
        rows.append({"id": job["id"], "missed": sorted(set(expected) - set(got)), "extra": sorted(set(got) - set(expected))})
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return {
        "extraction_precision": round(p, 3),
        "extraction_recall": round(r, 3),
        "extraction_f1": round(2 * p * r / (p + r), 3) if p + r else 0,
        "must_have_accuracy": round(must_ok / must_n, 3) if must_n else 0,
        "min_years_accuracy": round(years_ok / len(jobs), 3),
    }, rows


def eval_retrieval(jf: JobFit, queries: list[dict], k: int = 3) -> dict:
    recall = mrr = 0.0
    for q in queries:
        ids = [e.chunk_id for e in jf.retriever.search(q["query"], k=10)]
        relevant = set(q["relevant"])
        recall += len(relevant & set(ids[:k])) / len(relevant)
        mrr += next((1 / (i + 1) for i, cid in enumerate(ids) if cid in relevant), 0.0)
    return {f"retrieval_recall@{k}": round(recall / len(queries), 3), "retrieval_mrr": round(mrr / len(queries), 3)}


def eval_scoring_and_letters(jf: JobFit, jobs: list[dict]) -> tuple[dict, dict]:
    scores, grounded = {}, 0
    for job in jobs:
        report = jf.analyze(job["ad"])
        scores[job["id"]] = (job["fit"], report.score)
        grounded += not ungrounded_skills(report.letter, jf.cv)
    high = [s for f, s in scores.values() if f == "high"]
    low = [s for f, s in scores.values() if f == "low"]
    pairs = [(h, lo) for h in high for lo in low]
    ranking = sum(h > lo for h, lo in pairs) / len(pairs)
    return ({"ranking_accuracy": round(ranking, 3), "letters_grounded": round(grounded / len(jobs), 3)},
            {k: v[1] for k, v in scores.items()})


ORDER = {"low": 0, "medium": 1, "high": 2}


def eval_real(jf: JobFit, ads: list[dict]) -> tuple[dict, list[dict]]:
    """Real ads with a human verdict. Reported, not gated: the point is to see
    where the tool is wrong, not to tune it until it agrees."""
    rows, exact, bad, unclear = [], 0, 0, 0
    for a in ads:
        r = jf.analyze(a["ad"], with_letter=False)
        rows.append({"id": a["id"], "round": a.get("round", ""), "human": a["human"], "tool": r.verdict,
                     "score": r.score})
        if r.verdict == "unclear":
            unclear += 1
        elif r.verdict == a["human"]:
            exact += 1
        elif abs(ORDER[r.verdict] - ORDER[a["human"]]) == 2:
            bad += 1  # said high where a human says low, or the reverse
    n = len(ads)
    # What an unattended run would send: of the ads called "high", how many the person rated low.
    highs = [r for r in rows if r["tool"] == "high"]
    return {"real_exact_agreement": round(exact / n, 3), "real_unclear": round(unclear / n, 3),
            "real_off_by_two": round(bad / n, 3), "real_high_count": len(highs),
            "real_high_but_low": sum(r["human"] == "low" for r in highs)}, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    jf = JobFit(use_llm=args.llm)
    jobs, queries = load("jobs.jsonl"), load("retrieval.jsonl")
    start = time.perf_counter()
    metrics, misses = eval_extraction(jf, jobs)
    metrics |= eval_retrieval(jf, queries)
    more, per_job = eval_scoring_and_letters(jf, jobs)
    metrics |= more
    holdout, holdout_rows = eval_extraction(jf, load("jobs_holdout.jsonl"))
    metrics |= {f"holdout_{k}": v for k, v in holdout.items() if k.startswith("extraction_f1") or k == "must_have_accuracy"}
    misses += holdout_rows
    real, real_rows = eval_real(jf, load("jobs_real.jsonl"))
    metrics |= real
    metrics["seconds"] = round(time.perf_counter() - start, 2)

    print(f"mode: {jf.mode} | {len(jobs)} job ads, {len(queries)} retrieval queries\n")
    print(f"{'metric':<24}{'value':>8}  gate")
    failed = []
    for name, value in metrics.items():
        gate = GATES.get(name)
        mark = "" if gate is None else ("pass" if value >= gate else "FAIL")
        if mark == "FAIL":
            failed.append(name)
        print(f"{name:<24}{value:>8}  {'' if gate is None else f'>= {gate} {mark}'}")
    print("\nfit score per ad:", per_job)
    print("real ads (human vs tool):", [(r["id"], r["human"], r["tool"]) for r in real_rows])
    print("extraction misses:", [m for m in misses if m["missed"] or m["extra"]])

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"{jf.mode}.json").write_text(json.dumps({"metrics": metrics, "per_job": per_job, "misses": misses, "real": real_rows}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
