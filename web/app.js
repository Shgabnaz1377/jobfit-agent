// JobFit Agent demo: loads the real Python package into Pyodide and calls jobfit.web.
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
let py = null, analyze = null, planApply = null, defaultCv = '', company = '';
const ASSET_VERSION = '';
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

function bootStage(text, pct) { $('runtime-text').textContent = text; $('bootbar').style.width = pct + '%'; }

async function boot() {
  const t0 = performance.now();
  bootStage('Fetching the demo…', 8);
  const [manifest, samples, cv, evals] = await Promise.all([
    fetch('manifest.json' + ASSET_VERSION).then(r => r.json()),
    fetch('samples.json' + ASSET_VERSION).then(r => r.json()),
    fetch('cv.md' + ASSET_VERSION).then(r => r.text()),
    fetch('evals.json' + ASSET_VERSION).then(r => r.ok ? r.json() : null).catch(() => null),
  ]);
  defaultCv = cv; $('cv').value = cv;
  renderSamples(samples);
  if (evals) { renderStats(evals.metrics); renderReal(evals.metrics); }

  bootStage('Downloading Python (WebAssembly)…', 25);
  py = await loadPyodide();
  bootStage('Installing NumPy and Pydantic…', 60);
  await py.loadPackage(['numpy', 'pydantic']);
  bootStage('Loading the JobFit package…', 85);
  py.FS.mkdirTree('/home/pyodide/jobfit');
  await Promise.all(manifest.map(async (path) => {
    const src = await fetch('py/' + path + ASSET_VERSION).then(r => r.text());
    py.FS.writeFile('/home/pyodide/' + path, src);
  }));
  py.runPython('import sys; sys.path.insert(0, "/home/pyodide")');
  const web = py.pyimport('jobfit.web');
  analyze = web.analyze_json; planApply = web.plan_json;
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  $('runtime').classList.add('ready');
  const pyver = py.runPython('import sys; sys.version.split()[0]');
  $('runtime-text').textContent = `Python ${pyver} running in your browser via WebAssembly · ready in ${secs}s`;
  $('go').disabled = false;
}

function renderSamples(samples) {
  let first = true;
  samples.forEach((s) => {
    const b = el('button', 'chip' + (s.real ? ' real' : ''), s.label); b.type = 'button';
    b.addEventListener('click', () => {
      document.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
      b.classList.add('active');
      $('ad').value = s.ad; company = s.company || ''; updateCount();
      if (analyze) run();
    });
    $(s.real ? 'samples-real' : 'samples').append(b);
    if (first && s.real) { $('ad').value = s.ad; company = s.company || ''; b.classList.add('active'); first = false; }
  });
  updateCount();
}

function updateCount() { const n = $('ad').value.trim().split(/\s+/).filter(Boolean).length; $('ad-count').textContent = n ? n + ' words' : ''; }

function stat(value, label, extra, cls) {
  const s = el('div', 'stat' + (cls ? ' ' + cls : ''));
  s.append(el('b', '', value), el('span', '', label));
  if (extra) s.append(el('i', '', extra));
  return s;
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
  for (const [k, label, gate] of items) {
    if (m[k] === undefined) continue;
    $('stats').append(stat(Math.round(m[k] * 100) + '%', label, gate !== null ? ` · CI gate ≥ ${Math.round(gate * 100)}%` : ''));
  }
}

function renderReal(m) {
  if (m.real_exact_agreement === undefined) return;
  const pct = (k) => Math.round(m[k] * 100) + '%';
  const box = $('real-stats');
  box.append(
    stat(pct('real_exact_agreement'), 'Same verdict as the person (168 real ads)', '', 'warn'),
    stat(pct('real_unclear'), 'Answered “unclear” instead of guessing'),
    m.real_high_count !== undefined
      ? stat(`${m.real_high_but_low} of ${m.real_high_count}`,
        '“High” calls the person rated low (only “high” is sent without you)', ` · ${pct('real_off_by_two')} badly wrong overall`, 'warn')
      : stat(pct('real_off_by_two'), 'Badly wrong (said high, person said low)', '', 'warn'),
    stat('0%', 'Protected fields filled by the apply agent', ' · enforced in code'),
  );
}

function highlight(text, aliases) {
  const frag = document.createDocumentFragment();
  const words = aliases.filter(a => /^[\w .+#/-]+$/.test(a)).sort((a, b) => b.length - a.length);
  if (!words.length) { frag.append(text); return frag; }
  const re = new RegExp('(?<![\\w-])(' + words.map(w => w.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')).join('|') + ')(?!\\w)', 'gi');
  let last = 0;
  for (const m of text.matchAll(re)) {
    frag.append(text.slice(last, m.index), el('mark', '', m[0]));
    last = m.index + m[0].length;
  }
  frag.append(text.slice(last));
  return frag;
}

const VERDICT_TEXT = {
  high: 'Strong fit: apply, and lead with the proof below.',
  medium: 'Partial fit: apply if the gaps are learnable, and say so honestly.',
  low: 'Weak fit for now: the gaps are on must-haves.',
  unclear: "I can't judge this one well. Read the ad yourself.",
};

function run() {
  const ad = $('ad').value.trim(), cv = $('cv').value.trim();
  if (ad.length < 20 || cv.length < 20) return;
  const r = JSON.parse(analyze(ad, cv));
  $('result').classList.remove('hidden');
  $('r-title').textContent = r.title || 'Result';

  const score = Math.round(r.score);
  const color = { high: 'var(--ok)', medium: 'var(--mid)', low: 'var(--bad)', unclear: 'var(--mute)' }[r.verdict];
  const bar = $('gauge-bar');
  bar.style.stroke = color;
  bar.style.strokeDashoffset = 326.7;
  setTimeout(() => { bar.style.strokeDashoffset = 326.7 * (1 - r.score / 100); }, 30);
  countUp($('score'), score);

  const pill = $('r-pill'); pill.className = 'pill ' + r.verdict; pill.textContent = r.verdict;
  $('r-verdict').textContent = `${VERDICT_TEXT[r.verdict]} ${r.verdict_reason ? '(' + r.verdict_reason + (r.verdict_reason.endsWith('.') ? '' : '.') + ')' : ''} ${r.years_note && !r.verdict_reason.includes('years') ? r.years_note : ''}`.trim();
  const n = (s) => r.matches.filter(m => m.status === s).length;
  const counts = $('r-counts'); counts.replaceChildren();
  counts.append(el('span', 'count', `✓ ${n('met')} met`), el('span', 'count', `~ ${n('partial')} partial`), el('span', 'count', `✗ ${n('missing')} missing`));
  if (r.gap_labels.length) counts.append(el('span', 'count', 'Gaps: ' + r.gap_labels.join(', ')));
  const cov = Math.round(r.coverage * 100);
  $('cov-num').textContent = cov + '%';
  $('cov-bar').style.width = '0'; setTimeout(() => { $('cov-bar').style.width = cov + '%'; }, 30);
  $('r-meta').textContent = `Analysed in ${r.ms} ms inside this tab · ${r.cv_chunks} CV passages indexed · ${r.matches.length} requirements found`;

  const list = $('r-reqs'); list.replaceChildren();
  const order = { met: 0, partial: 1, missing: 2 };
  r.matches.sort((a, b) => (b.requirement.must_have - a.requirement.must_have) || (order[a.status] - order[b.status]));
  r.matches.forEach((m, i) => {
    const li = el('li', 'req ' + m.status); li.style.animationDelay = (i * 35) + 'ms';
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
      li.append(el('p', 'ev', 'No proof in the CV.'));
    }
    list.append(li);
  });
  const unread = $('r-unread'); unread.replaceChildren();
  r.unread.forEach(u => unread.append(el('li', '', u)));
  $('r-unread-n').textContent = r.unread.length;
  $('r-unread-box').classList.toggle('hidden', !r.unread.length);
  const tools = $('r-tools'); tools.replaceChildren();
  (r.unknown_tools || []).forEach(t => tools.append(el('li', '', t)));
  $('r-tools-n').textContent = (r.unknown_tools || []).length;
  $('r-tools-box').classList.toggle('hidden', !(r.unknown_tools || []).length);

  $('r-letter').textContent = r.letter;
  const g = $('r-grounded');
  g.className = 'badge ' + (r.ungrounded.length ? 'bad' : 'ok');
  g.textContent = r.ungrounded.length ? 'Ungrounded: ' + r.ungrounded.join(', ') : '✓ 0 invented claims';
  $('tb-letter').textContent = r.ungrounded.length ? '!' : '✓';
  resetApply();
  $('result').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ---- apply agent ----
const ACTION_TAG = { fill: 'filled · ', attach: 'attached · ', ask: 'needs you', refuse: 'left empty on purpose' };
let applying = false;

function resetApply() {
  $('mockform').replaceChildren(); $('agentlog').replaceChildren(); $('apply-sum').replaceChildren();
  $('run-apply').textContent = '▶ Fill the form';
}

async function runApply() {
  if (applying || !planApply) return;
  applying = true; resetApply();
  const plan = JSON.parse(planApply($('ad').value.trim(), $('cv').value.trim(), company));
  const form = $('mockform');
  const boxes = {};
  for (const f of plan.fields) {
    const wrap = el('div', 'ff');
    const lab = el('label', '', f.label);
    if (f.required) lab.append(el('i', '', ' *'));
    const box = el('div', 'box empty', f.type === 'file' ? 'No file chosen' : f.type === 'captcha' ? '☐ I am human' : f.options.length ? 'Select…' : '');
    wrap.append(lab, box);
    form.append(wrap);
    boxes[f.id] = { wrap, box };
  }
  const log = $('agentlog');
  for (const d of plan.decisions) {
    const { wrap, box } = boxes[d.field_id];
    wrap.classList.add('active');
    wrap.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    await sleep(160);
    if (d.action === 'fill' || d.action === 'attach') {
      box.classList.remove('empty'); box.textContent = '';
      const text = d.action === 'attach' ? '📎 ' + d.value : d.value;
      const step = Math.max(1, Math.ceil(text.length / 30));
      for (let i = 0; i < text.length; i += step) { box.textContent = text.slice(0, i + step); await sleep(12); }
    } else if (d.action === 'refuse') {
      box.textContent = '—';
    }
    wrap.classList.remove('active'); wrap.classList.add(d.action);
    wrap.append(el('span', 'tag', (ACTION_TAG[d.action] || '') + (d.action === 'fill' || d.action === 'attach' ? d.source : '')));
    const li = el('li', d.action, `${d.action.toUpperCase().padEnd(6)} ${d.label}`);
    li.append(el('small', '', d.action === 'fill' || d.action === 'attach' ? `source: ${d.source}${d.reason ? ' — “' + d.reason + '”' : ''}` : d.reason));
    log.append(li); log.scrollTop = log.scrollHeight;
  }
  const sum = $('apply-sum');
  const filled = plan.decisions.filter(d => d.action === 'fill' || d.action === 'attach').length;
  const head = el('div');
  head.append(`${filled} of ${plan.decisions.length} fields filled from sourced facts in ${plan.ms} ms. Ready to submit: `,
    el('b', plan.ready ? 'yes' : 'no', plan.ready ? 'yes' : 'no, a person must finish'));
  sum.append(head);
  if (plan.ask.length) { const ul = el('ul'); plan.ask.forEach(a => ul.append(el('li', '', a))); sum.append(ul); }
  $('run-apply').textContent = '↻ Run again';
  applying = false;
}

function countUp(node, to) {
  const start = performance.now();
  const step = (t) => { const k = Math.min((t - start) / 900, 1); node.textContent = Math.round(to * (1 - Math.pow(1 - k, 3))); if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
  setTimeout(() => { node.textContent = to; }, 1000); // background tabs pause animation frames
}

document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === t));
  document.querySelectorAll('.tabpane').forEach(p => p.classList.toggle('hidden', p.id !== t.dataset.tab));
  if (t.dataset.tab === 't-apply' && !$('agentlog').children.length) runApply();
}));
$('run-apply').addEventListener('click', runApply);
$('go').addEventListener('click', run);
$('ad').addEventListener('input', () => { company = ''; updateCount(); });
document.addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && !$('go').disabled) run(); });
$('reset-cv').addEventListener('click', () => { $('cv').value = defaultCv; });
$('copy').addEventListener('click', () => navigator.clipboard.writeText($('r-letter').textContent));
boot().catch(err => { $('runtime-text').textContent = 'Could not start Python in this browser: ' + err.message; console.error(err); });
