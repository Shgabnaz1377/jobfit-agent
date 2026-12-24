"""Assemble the static demo into _site/: page + the jobfit package + data. Run from the repo root."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(ROOT / "web", OUT, ignore=shutil.ignore_patterns("build.py"))

files = []
for src in sorted((ROOT / "jobfit").glob("*.py")):
    if src.name in {"api.py", "mcp_server.py", "cli.py"}:  # need servers/SDKs the browser does not have
        continue
    dest = OUT / "py" / "jobfit" / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)
    files.append(f"jobfit/{src.name}")
(OUT / "manifest.json").write_text(json.dumps(files))
shutil.copy(ROOT / "data" / "cv" / "shabnaz.md", OUT / "cv.md")

labels = {"j01": "AI Engineer", "j08": "AI Engineer, Milan", "j02": "Agentic platform", "j03": "Full-stack Python/Vue",
          "j05": "LLM post-training", "j04": "Edge AI (Go)"}
jobs = {j["id"]: j for j in map(json.loads, (ROOT / "evals" / "golden" / "jobs.jsonl").read_text().splitlines())}
samples = [{"label": "AI Engineer (example)", "ad": (ROOT / "examples" / "ai_engineer.txt").read_text()}]
samples += [{"label": label, "ad": jobs[jid]["ad"]} for jid, label in labels.items()]
real = {j["id"]: j for j in map(json.loads, (ROOT / "evals" / "golden" / "jobs_real.jsonl").read_text().splitlines())}
real_pick = [("elevenlabs", "ElevenLabs · Full-stack"), ("supabase-platform", "Supabase · AI Platform"),
             ("langchain", "LangChain · Infra"), ("camunda", "Camunda · Java"), ("n8n", "n8n · Sales eng.")]
samples = [{"label": label, "ad": real[rid]["ad"], "company": real[rid]["company"], "real": True}
           for rid, label in real_pick] + samples
(OUT / "samples.json").write_text(json.dumps(samples, ensure_ascii=False))

results = ROOT / "evals" / "results" / "offline.json"
if results.exists():
    shutil.copy(results, OUT / "evals.json")
# Cache-busting: GitHub Pages caches for 10 minutes, so stamp assets with a content hash.
import hashlib

stamp = hashlib.sha1(b"".join(p.read_bytes() for p in sorted(OUT.rglob("*")) if p.is_file())).hexdigest()[:10]
index = OUT / "index.html"
index.write_text(index.read_text().replace('src="app.js"', f'src="app.js?v={stamp}"').replace('href="style.css"', f'href="style.css?v={stamp}"'))
app = OUT / "app.js"
app.write_text(app.read_text().replace("const ASSET_VERSION = '';", f"const ASSET_VERSION = '?v={stamp}';"))
print(f"built {OUT} with {len(files)} python files")
