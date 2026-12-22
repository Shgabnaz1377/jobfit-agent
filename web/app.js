// JobFit Agent demo: loads the real Python package into Pyodide and calls jobfit.web.analyze_json.
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
let py = null, analyze = null, defaultCv = '';
const ASSET_VERSION = '';

async function boot() {
  const t0 = performance.now();
  const [manifest, samples, cv, evals] = await Promise.all([
    fetch('manifest.json' + ASSET_VERSION).then(r => r.json()),
    fetch('samples.json' + ASSET_VERSION).then(r => r.json()),
    fetch('cv.md' + ASSET_VERSION).then(r => r.text()),
    fetch('evals.json' + ASSET_VERSION).then(r => r.ok ? r.json() : null).catch(() => null),
  ]);
  defaultCv = cv; $('cv').value = cv;
  renderSamples(samples);
  if (evals) renderStats(evals.metrics);

  py = await loadPyodide();
  await py.loadPackage(['numpy', 'pydantic']);
  py.FS.mkdirTree('/home/pyodide/jobfit');
  for (const path of manifest) {
    const src = await fetch('py/' + path + ASSET_VERSION).then(r => r.text());
    py.FS.writeFile('/home/pyodide/' + path, src);
  }
  py.runPython('import sys; sys.path.insert(0, "/home/pyodide")');
  analyze = py.pyimport('jobfit.web').analyze_json;
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  $('runtime').classList.add('ready');
  const pyver = py.runPython('import sys; sys.version.split()[0]');
  $('runtime-text').textContent = `Python ${pyver} running in your browser via WebAssembly · ready in ${secs}s`;
  $('go').disabled = false;
}

function renderSamples(samples) {
  const box = $('samples');
  samples.forEach((s, i) => {
    const b = el('button', 'chip', s.label); b.type = 'button';
    b.addEventListener('click', () => { $('ad').value = s.ad; if (analyze) run(); });
    box.append(b);
    if (i === 0) $('ad').value = s.ad;
  });
}

function renderStats(m) {
  const items = [
    ['extraction_f1', 'Requirement extraction F1', 0.8],
    ['holdout_extraction_f1', 'F1 on held-out ads', null],
    ['retrieval_recall@3', 'Retrieval recall@3', 0.8],
    ['ranking_accuracy', 'Good-fit ads ranked above poor-fit', 0.85],
    ['letters_grounded', 'Letters with zero invented claims', 1.0],
    ['retrieval_mrr', 'Retrieval MRR', null],
    ['must_have_accuracy', 'Must-have vs nice-to-have', null],
    ['min_years_accuracy', 'Years of experience read right', null],
  ];
  const box = $('stats');
  for (const [k, label, gate] of items) {
    if (m[k] === undefined) continue;
    const s = el('div', 'stat');
    s.append(el('b', '', Math.round(m[k] * 100) + '%'), el('span', '', label));
    if (gate !== null) s.append(el('i', '', ` · CI gate ≥ ${Math.round(gate * 100)}%`));
    box.append(s);
  }
}

function highlight(text, aliases) {
  const frag = document.createDocumentFragment();
  const words = aliases.filter(a => /^[\w .+#/-]+$/.test(a)).sort((a, b) => b.length - a.length);
  if (!words.length) { frag.append(text); return frag; }
  const re = new RegExp('(' + words.map(w => w.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')).join('|') + ')', 'gi');
  let last = 0;
  for (const m of text.matchAll(re)) {
    frag.append(text.slice(last, m.index), el('mark', '', m[0]));
    last = m.index + m[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

function run() {
  const ad = $('ad').value.trim(), cv = $('cv').value.trim();
  if (ad.length < 20 || cv.length < 20) return;
  const r = JSON.parse(analyze(ad, cv));
  $('result').classList.remove('hidden');
  $('r-title').textContent = r.title || 'Result';

  const score = Math.round(r.score);
  const color = score >= 75 ? 'var(--ok)' : score >= 55 ? 'var(--mid)' : 'var(--bad)';
  const bar = $('gauge-bar');
  bar.style.stroke = color;
  bar.style.strokeDashoffset = 326.7;
  setTimeout(() => { bar.style.strokeDashoffset = 326.7 * (1 - r.score / 100); }, 30);
  countUp($('score'), score);

  $('r-verdict').textContent = score >= 75 ? 'Strong fit: apply, and lead with the evidence below.'
    : score >= 55 ? 'Partial fit: apply if the gaps are learnable, and say so honestly.'
    : 'Weak fit for now: the gaps are on must-haves.';
  $('r-years').textContent = r.years_note || '';
  const n = (s) => r.matches.filter(m => m.status === s).length;
  const counts = $('r-counts'); counts.replaceChildren();
  counts.append(el('span', 'count', `✓ ${n('met')} met`), el('span', 'count', `~ ${n('partial')} partial`), el('span', 'count', `✗ ${n('missing')} missing`));
  if (r.gap_labels.length) counts.append(el('span', 'count', 'Gaps: ' + r.gap_labels.join(', ')));
  $('r-meta').textContent = `Analysed in ${r.ms} ms inside this tab · ${r.cv_chunks} CV passages indexed · ${r.matches.length} requirements found`;

  const list = $('r-reqs'); list.replaceChildren();
  const order = { met: 0, partial: 1, missing: 2 };
  r.matches.sort((a, b) => (b.requirement.must_have - a.requirement.must_have) || (order[a.status] - order[b.status]));
  r.matches.forEach((m, i) => {
    const li = el('li', 'req ' + m.status); li.style.animationDelay = (i * 40) + 'ms';
    const top = el('div', 'req-top');
    const name = el('span', 'req-name', m.label);
    name.append(el('span', 'req-kind', m.requirement.must_have ? 'must-have' : 'nice to have'));
    top.append(name, el('span', 'status', m.status));
    li.append(top);
    if (m.evidence.length) {
      const p = el('p', 'ev');
      p.append(m.status === 'partial' ? 'Related: ' : '“', highlight(m.evidence[0].text, m.aliases), m.status === 'partial' ? '' : '”');
      li.append(p);
    } else {
      li.append(el('p', 'ev', 'No evidence in the CV.'));
    }
    list.append(li);
  });

  $('r-letter').textContent = r.letter;
  const g = $('r-grounded');
  g.className = 'badge ' + (r.ungrounded.length ? 'bad' : 'ok');
  g.textContent = r.ungrounded.length ? 'Ungrounded: ' + r.ungrounded.join(', ') : '✓ 0 invented claims';
  $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function countUp(node, to) {
  const start = performance.now();
  const step = (t) => { const k = Math.min((t - start) / 900, 1); node.textContent = Math.round(to * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
  setTimeout(() => { node.textContent = to; }, 1000); // background tabs pause animation frames
}

$('go').addEventListener('click', run);
$('reset-cv').addEventListener('click', () => { $('cv').value = defaultCv; });
$('copy').addEventListener('click', () => navigator.clipboard.writeText($('r-letter').textContent));
boot().catch(err => { $('runtime-text').textContent = 'Could not start Python in this browser: ' + err.message; console.error(err); });
