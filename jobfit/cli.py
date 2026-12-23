"""jobfit analyze AD.txt | agent "question" | find | apply URL | run

find / apply / run read a JSON config (see examples/jobfit.example.json):
profile facts, CV files, the boards to search, title and location filters.
"""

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
    for name, text in (("find", "search company boards and rank the jobs"),
                       ("apply", "fill one application in Chrome (dry run unless --submit)"),
                       ("run", "find, then fill every good fit not applied to yet"),
                       ("daily", "once a day: new ads only, apply, write reports/<date>.md")):
        c = sub.add_parser(name, help=text)
        c.add_argument("--config", default="jobfit.json")
        if name == "apply":
            c.add_argument("url")
            c.add_argument("--ad", help="job ad text file; default: read it from the page")
        if name in ("apply", "run", "daily"):
            c.add_argument("--submit", action="store_true", help="press submit when every required field is answered")
            c.add_argument("--show", action="store_true", help="show the browser window")
        if name in ("run", "daily"):
            c.add_argument("--limit", type=int, default=10)
            c.add_argument("--include-unclear", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "daily":
        return _daily(args)
    if args.cmd in ("find", "apply", "run"):
        return _flow(args)

    if args.cmd == "analyze":
        from .pipeline import JobFit

        ad = sys.stdin.read() if args.ad == "-" else Path(args.ad).read_text(encoding="utf-8")
        report = JobFit(use_llm=False if args.offline else None).analyze(ad)
        print(f"{report.title}\nFit score: {report.score}/100  verdict: {report.verdict} ({report.verdict_reason})")
        for m in report.matches:
            flag = {"met": "✓", "partial": "~", "missing": "✗"}[m.status]
            req = "must" if m.requirement.must_have else "nice"
            print(f"  {flag} {m.requirement.skill:<18} ({req})")
        if report.years_note:
            print("Note:", report.years_note)
        if report.unknown_tools:
            print("CV never mentions:", "; ".join(report.unknown_tools))
        print("\n" + report.letter)
    else:
        from .agent import run_agent

        result = run_agent(args.question)
        print(result["answer"], f"\n[tools: {', '.join(result['tool_calls']) or 'none'}]")
    return 0


def _daily(args) -> int:
    import json

    from .daily import run_daily
    from .pipeline import JobFit

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base = Path(args.config).resolve().parent
    cv_md = (base / cfg["cv_markdown"]).read_text(encoding="utf-8") if cfg.get("cv_markdown") else None
    day = run_daily(cfg, base, JobFit(use_llm=False, cv_markdown=cv_md), submit=args.submit,
                    limit=args.limit, include_unclear=args.include_unclear, show=args.show)
    counts = {s: sum(r.status == s for r in day.results) for s in ("applied", "needs_you", "filled", "skipped")}
    print(f"{day.found} ads, {len(day.new)} new, {len(day.already)} already applied. " +
          ", ".join(f"{k}: {v}" for k, v in counts.items()))
    print(f"report: {base / cfg.get('reports', 'reports') / (day.date + '.md')}")
    return 0


def _flow(args) -> int:
    import json

    from .apply import Profile
    from .find import find, to_dicts
    from .pipeline import JobFit

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    base = Path(args.config).resolve().parent
    cv_md = (base / cfg["cv_markdown"]).read_text(encoding="utf-8") if cfg.get("cv_markdown") else None
    jf = JobFit(use_llm=False, cv_markdown=cv_md)
    log = base / cfg.get("log", "applications.jsonl")

    if args.cmd == "find" or args.cmd == "run":
        jobs = find(cfg.get("boards", {}), jf, cfg.get("title", ""), cfg.get("location", ""))
        (base / "queue.json").write_text(json.dumps(to_dicts(jobs), ensure_ascii=False, indent=1))
        for j in jobs:
            print(f"{j.verdict:8} {j.score:5.1f}  {j.company:<14} {j.title[:60]}  {j.url}")
        print(f"{len(jobs)} jobs worth a look, saved to queue.json")
        if args.cmd == "find":
            return 0

    from .browser import BrowserApplier

    runner = BrowserApplier(jf, Profile.model_validate(cfg["profile"]), base / cfg["cv_en"],
                            base / cfg["cv_it"] if cfg.get("cv_it") else None, log_path=log,
                            headless=not args.show, executable_path=cfg.get("chrome"),
                            user_data_dir=base / cfg["browser_profile"] if cfg.get("browser_profile") else None)
    from .history import History

    history = History.load([log, *(base / h for h in cfg.get("history", []))])
    for name in cfg.get("skip_companies", []):
        history.add(name)
    with runner:
        if args.cmd == "apply":
            ad = Path(args.ad).read_text(encoding="utf-8") if args.ad else ""
            if not ad:
                page = runner.ctx.new_page()
                page.goto(args.url, wait_until="domcontentloaded")
                ad = page.inner_text("body")
                page.close()
            if history.done(url=args.url):
                print("already applied to this URL; nothing done")
                return 0
            results = [runner.apply(args.url, ad, submit=args.submit)]
        else:
            ok = ("high", "medium", "unclear") if args.include_unclear else ("high", "medium")
            already = [j for j in jobs if history.done(j.company, j.url)]
            for j in already:
                print(f"already  {j.company:<14} {j.title[:60]}  (applied or handled before, skipped)")
            todo = [j for j in jobs if j not in already and j.verdict in ok][: args.limit]
            results = [runner.apply(j.url, f"{j.title}\n{j.text}", company=j.company, submit=args.submit,
                                    location=j.location) for j in todo]
    for r in results:
        print(f"{r.status:9} {r.company:<14} {r.title[:50]:<50} {r.reason}")
        for n in r.needs_you:
            print(f"          needs you: {n}")
        for d in r.decisions:
            if d["action"] == "ask" and d["value"]:
                print(f"          draft for '{d['label'][:50]}': {d['value'][:120]}...")
    print(f"log: {log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
