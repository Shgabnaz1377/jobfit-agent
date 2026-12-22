"""jobfit analyze AD.txt | jobfit agent "question" """

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobfit")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="score a job ad (file path or - for stdin)")
    a.add_argument("ad")
    a.add_argument("--offline", action="store_true", help="never call an LLM")
    g = sub.add_parser("agent", help="ask the tool-using agent (needs ANTHROPIC_API_KEY)")
    g.add_argument("question")
    args = parser.parse_args(argv)

    if args.cmd == "analyze":
        from .pipeline import JobFit

        ad = sys.stdin.read() if args.ad == "-" else Path(args.ad).read_text(encoding="utf-8")
        report = JobFit(use_llm=False if args.offline else None).analyze(ad)
        print(f"{report.title}\nFit score: {report.score}/100")
        for m in report.matches:
            flag = {"met": "✓", "partial": "~", "missing": "✗"}[m.status]
            req = "must" if m.requirement.must_have else "nice"
            print(f"  {flag} {m.requirement.skill:<18} ({req})")
        if report.years_note:
            print("Note:", report.years_note)
        print("\n" + report.letter)
    else:
        from .agent import run_agent

        result = run_agent(args.question)
        print(result["answer"], f"\n[tools: {', '.join(result['tool_calls']) or 'none'}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
