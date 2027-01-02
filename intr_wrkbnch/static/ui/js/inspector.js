// Floating inspectors: one window per selected object (UI_SPEC "Inspector"). Talks to the rest of the UI only via store.js.
import {addToQueue} from './queue.js';
import {api, post, del, runTool, toggleEdit, removeEdit} from './api.js';
import {store, parseId, editClass, stackWhere, stackSite, loadArtifacts, poll, PLE, layerItems, kindOk, stepsText, hasUnits, isDit, modelSide, pointActions, trainedOn, unitOf} from './store.js';
import {esc, toast, confirmDialog} from './ui.js';
import {md, renderResult, toolForm, collectForm, darkLayout} from './render.js';
import {mountMatrix, mountSphere} from './rotview.js';
import {weightView} from './wview.js';
import {outputView} from './outview.js';
import {buildUnit, buildTime} from './unet.js';
import {buildPart} from './parts.js';
import {buildImgUnit, buildLatent} from './imgvae.js';
import {buildFileBlock, buildFileInfo} from './modelfile.js';
import {buildTutorialPanel, buildLearnPanel, lessonButtons} from './tutorial.js';
import {openVae} from './vae.js';
import {canPad} from './latentpad.js';

const MAX_WINDOWS = 3, WIDTH = 440, TENSOR_N = 16, TENSOR_BIG = 48;
const CLASS_LABEL = {steer: 'steering', modified: 'values replaced', ablate: 'removal / suppression'};
const wins = [];
let root, focused = null, zTop = 1;
let clickedIn = null;                                  // the window the current click happened in: a link there keeps it enlarged

const st = () => store.state;
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const val = v => Array.isArray(v) && v.length > 12 ? `<details><summary>${v.length} items</summary><code>${esc(JSON.stringify(v))}</code></details>` : v !== null && typeof v === 'object' ? `<code>${esc(JSON.stringify(v))}</code>`
  : typeof v === 'number' && !Number.isInteger(v) ? esc(+v.toPrecision(6)) : esc(v);
const kv = rows => `<table class="insp-kv">${rows.filter(r => r[1] !== undefined && r[1] !== null).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${v}</td></tr>`).join('')}</table>`;
const shapeOf = s => `[${s.join(' × ')}]`;
const only = (tool, inputs) => Object.fromEntries(Object.entries(inputs || {}).filter(([k]) => k in (st().tools[tool]?.schema?.properties || {})));

// ---------------------------------------------------------------- windows

function makeWin() {
  const e = el('section', 'insp');
  e.setAttribute('role', 'dialog'); e.tabIndex = -1;
  e.innerHTML = `<header class="insp-head" tabindex="0"><span class="insp-title"></span><span class="insp-btns">
    <button class="icon" data-a="pin" aria-pressed="false" aria-label="Pin inspector" title="Pin: keep this window open">pin</button>
    <button class="icon" data-a="min" aria-pressed="false" aria-label="Minimise inspector" title="Minimise">–</button>
    <button class="icon" data-a="big" aria-pressed="false" aria-label="Expand inspector" title="Expand for large plots">⤢</button>
    <button class="icon" data-a="close" aria-label="Close inspector (Esc)" title="Close (Esc)">×</button></span></header><div class="insp-body scroll"></div>`;
  const w = {el: e, head: e.firstElementChild, body: e.lastElementChild, title: e.querySelector('.insp-title'), key: null, pinned: false, token: 0, run: null, spec: {}, tensorReload: []};
  e.addEventListener('pointerdown', () => focusWin(w), true);
  e.addEventListener('focusin', () => focusWin(w));
  e.addEventListener('click', () => { clickedIn = w; setTimeout(() => { clickedIn = null; }); }, true);
  e.addEventListener('click', ev => {
    const a = ev.target.closest('[data-a]')?.dataset.a;
    if (a === 'close') closeWin(w);
    if (a === 'pin') { w.pinned = !w.pinned; ev.target.setAttribute('aria-pressed', w.pinned); e.classList.toggle('pinned', w.pinned); }
    if (a === 'min') { const on = e.classList.toggle('min'); ev.target.setAttribute('aria-pressed', on); }
    if (a === 'big') {
      const on = e.classList.toggle('big'); ev.target.setAttribute('aria-pressed', on);
      ev.target.setAttribute('aria-label', on ? 'Restore inspector size' : 'Expand inspector');
      w.tensorReload.forEach(f => f());
      requestAnimationFrame(() => e.querySelectorAll('.js-plotly-plot').forEach(p => Plotly.Plots.resize(p)));
    }
  });
  dragSetup(w);
  root.append(e); wins.push(w);
  return w;
}

function dragSetup(w) {
  const {head, el: e} = w;
  const moveTo = (l, t) => {
    e.style.left = Math.max(-WIDTH + 80, Math.min(innerWidth - 80, l)) + 'px';
    e.style.top = Math.max(0, Math.min(innerHeight - 40, t)) + 'px';
  };
  head.addEventListener('pointerdown', ev => {
    if (ev.target.closest('button') || e.classList.contains('big')) return;
    const dx = ev.clientX - e.offsetLeft, dy = ev.clientY - e.offsetTop;
    head.setPointerCapture(ev.pointerId);
    const move = m => moveTo(m.clientX - dx, m.clientY - dy);
    const up = () => { head.removeEventListener('pointermove', move); head.removeEventListener('pointerup', up); };
    head.addEventListener('pointermove', move); head.addEventListener('pointerup', up);
  });
  head.addEventListener('keydown', ev => {          // keyboard move: arrows on the focused header
    const d = {ArrowLeft: [-16, 0], ArrowRight: [16, 0], ArrowUp: [0, -16], ArrowDown: [0, 16]}[ev.key];
    if (d && ev.target === head) { ev.preventDefault(); moveTo(e.offsetLeft + d[0], e.offsetTop + d[1]); }
  });
}

function focusWin(w) {
  if (focused === w) return;
  focused = w; w.el.style.zIndex = ++zTop;
  wins.forEach(x => x.el.classList.toggle('focused', x === w));
}

function closeWin(w) {
  w.token++; w.el.remove();
  wins.splice(wins.indexOf(w), 1);
  if (focused === w) { focused = null; const next = wins.at(-1); if (next) { focusWin(next); next.el.focus(); } }
}

/** Place near the object (never covering it when avoidable), else dock at the right of the scene. */
const underBar = () => document.querySelector('#scene .sc-ctl')?.getBoundingClientRect().bottom ?? 0;      // a window never opens over the toolbar (its layer slider, Back)
function place(w) {
  const sc = document.getElementById('scene')?.getBoundingClientRect() ?? {left: 0, top: 0, right: innerWidth, bottom: innerHeight};
  const area = {l: sc.left + 4, t: Math.max(sc.top, underBar()) + 4, r: sc.right - 4, b: Math.min(sc.bottom, innerHeight) - 4};
  const est = Math.min(380, area.b - area.t), rect = store.partAnchor?.(w.key) ?? store.anchorOf?.(w.key) ?? null;
  const clampT = t => Math.max(area.t, Math.min(t, area.b - est));
  let pos = null;
  if (rect && !w.el.classList.contains('big')) {       // free space is the top-left / bottom-right corner: take the one farther from the object
    const top = Math.max(area.t, sc.top + 60), m = 12;
    const corners = [[area.l + m, top], [area.r - WIDTH - m, Math.max(top, area.b - est - m)]]
      .map(([l, t]) => ({l, t, ok: l >= area.l && l + WIDTH <= area.r && t + est <= area.b &&
        (l + WIDTH < rect.left || l > rect.right || t + est < rect.top || t > rect.bottom),
        d: Math.hypot(l + WIDTH / 2 - (rect.left + rect.right) / 2, t + est / 2 - (rect.top + rect.bottom) / 2)}))
      .filter(c => c.ok).sort((a, b) => b.d - a.d);
    if (corners.length) pos = [corners[0].l, corners[0].t, true];
  }
  if (!pos && rect) {
    const cands = [[rect.right + 14, clampT(rect.top - 8), rect.right + 14 + WIDTH <= area.r],
                   [rect.left - 14 - WIDTH, clampT(rect.top - 8), rect.left - 14 - WIDTH >= area.l],
                   [Math.max(area.l, Math.min(rect.left, area.r - WIDTH)), rect.bottom + 14, rect.bottom + 14 + est <= area.b],
                   [Math.max(area.l, Math.min(rect.left, area.r - WIDTH)), rect.top - 14 - est, rect.top - 14 - est >= area.t]];
    pos = cands.find(c => c[2]);
  }
  const [l, t] = pos ?? [area.r - WIDTH - 8, area.t + 8 + 28 * Math.max(0, wins.indexOf(w))];
  const top = Math.max(area.t, t);
  w.el.style.left = Math.max(area.l - 4, Math.min(l, innerWidth - WIDTH - 4)) + 'px';
  w.el.style.top = top + 'px';
  w.el.style.maxHeight = `${Math.max(220, innerHeight - top - 12)}px`;
}

/** A weight / neuron picture needs height: a window placed low moves up, but not over the object it belongs to. */
function makeRoom(w) {
  if (w.el.classList.contains('big') || innerWidth <= 760 || !w.body.querySelector('.insp-tensor, .ov')) return;
  const sc = document.getElementById('scene')?.getBoundingClientRect() ?? {top: 0, bottom: innerHeight}, l = w.el.offsetLeft, t = w.el.offsetTop, bottom = Math.min(sc.bottom, innerHeight) - 12;
  const rect = store.partAnchor?.(w.key) ?? store.anchorOf?.(w.key) ?? null, beside = !rect || l + WIDTH < rect.left || l > rect.right;
  let top = Math.max(sc.top + 12, underBar() + 4, bottom - 720);
  if (!beside && rect.bottom + 12 <= t) top = Math.max(top, rect.bottom + 12);
  if (top >= t) return;
  w.el.style.top = `${top}px`; w.el.style.maxHeight = `${bottom - top}px`;
}

/** Open (or reuse) the window for an object key. spec = {inputs, note} for tool forms. */
function open(key, spec) {
  let w = wins.find(x => x.key === key);
  if (w) { if (spec) { w.spec = spec; build(w); } focusWin(w); return w; }
  w = wins.find(x => !x.pinned);
  if (!w) { if (wins.length >= MAX_WINDOWS) closeWin(wins[0]); w = makeWin(); }
  const stay = w.key?.startsWith('mod:') && key.startsWith('mod:') && w.key.split(':')[2] === key.split(':')[2];      // the same part of another layer: the window stays where it is (the scene has made room for it there)
  w.key = key; w.spec = spec || {}; w.el.dataset.key = key;
  const keepBig = clickedIn === w && w.el.classList.contains('big');     // opened from inside this window (not from the scene or the library)
  w.el.classList.remove('min');
  w.el.classList.toggle('big', keepBig);
  w.el.querySelector('[data-a=min]').setAttribute('aria-pressed', 'false');
  w.el.querySelector('[data-a=big]').setAttribute('aria-pressed', keepBig);
  w.el.querySelector('[data-a=big]').setAttribute('aria-label', keepBig ? 'Restore inspector size' : 'Expand inspector');
  if (!stay) place(w); build(w); makeRoom(w); focusWin(w);
  return w;
}

export function runFocused() {
  const w = wins.includes(focused) ? focused : wins.at(-1);
  if (!w) return toast('Open an inspector first: click an object in the scene or the library.');
  if (!w.run) return toast('Pick an action in the focused inspector first.');
  w.run();
}

// ---------------------------------------------------------------- content

const setTitle = (w, text, tag = '') => { w.title.innerHTML = `${esc(text)} ${tag}`; w.el.setAttribute('aria-label', text); };
const section = (w, title, cls = '') => { const s = el('section', `insp-sec ${cls}`, `<h4>${esc(title)}</h4>`); w.body.append(s); return s; };

async function build(w) {
  const t = ++w.token, key = w.key, p = parseId(key) || {};
  w.run = null; w.refresh = null; w.focusNeuron = null; w.tensorReload = []; w.body.replaceChildren();
  const live = () => w.token === t;
  try {
    if (p.kind === 'mod' && st().structure?.kind === 'unet') buildUnit(w, p, {section, setTitle, kv, actions, openAction, weightView});
    else if (p.kind === 'timeemb' && st().structure?.kind === 'unet') buildTime(w, {section, setTitle, weightView});
    else if (p.kind === 'mod' && st().structure?.kind === 'image_vae') buildImgUnit(w, p, {section, setTitle, kv, actions, openAction, weightView});
    else if (p.kind === 'latent' && st().structure?.kind === 'image_vae') buildLatent(w, +key.split(':')[1], {section, setTitle, kv, actions});
    else if (['mod', 'resid'].includes(p.kind) && st().structure?.kind === 'file') buildFileBlock(w, p, {section, setTitle, kv, weightView});
    else if (['mod', 'resid', 'embed', 'unembed', 'final_norm'].includes(p.kind)) buildModel(w, p);
    else if (p.kind === 'model' && st().model?.kind === 'file' && st().structure?.kind === 'file') buildFileInfo(w, {section, setTitle, kv, actions, weightView});
    else if (p.kind === 'vis' || p.kind === 'vproj') buildVision(w, key);
    else if (p.kind === 'iv') buildIv(w, p.id);
    else if (p.kind === 'part') await buildPart(w, p, {section, setTitle, kv, actions, weightView}, live);
    else if (p.kind === 'art') buildArt(w, p.id);
    else if (p.kind === 'tool') buildTool(w, p.name);
    else if (p.kind === 'model') buildModelInfo(w);
    else if (p.kind === 'run') await buildRun(w, p.id, live);
    else if (p.kind === 'diff') await buildDiff(w, key, live);
    else if (p.kind === 'guide') { setTitle(w, 'Guide'); w.body.innerHTML = md(st().help.guide || 'No guide yet.'); }
    else if (p.kind === 'tutorial') { setTitle(w, 'Tutorial: watch a lesson replay'); buildTutorialPanel(w.body); }
    else if (p.kind === 'learning') buildLearning(w);
    else if (p.kind === 'lesson') buildLesson(w, key.slice(7));
    else if (p.kind === 'dataset') buildDataset(w, key.slice(8));
    else { setTitle(w, key); w.body.innerHTML = '<p class="muted">Nothing to show for this object.</p>'; }
  } catch (e) { if (live()) w.body.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}

// ---- actions + tool forms

function showJob(out, j) {
  const pct = Math.round((j.progress || 0) * 100);
  out.innerHTML = `<div class="insp-job"><div><b>${esc(j.status)}</b>${j.desc ? ` · ${esc(j.desc)}` : ''} · ${pct}%${j.eta ? ` · ETA ~${Math.round(j.eta)}s (estimate)` : ''}</div>
    <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><div style="width:${pct}%"></div></div>
    <pre class="rx-text">${esc((j.log || []).slice(-6).join('\n'))}</pre></div>`;
}

/** Show a tool's form (+ help, note) inside pane and wire Run. Sets w.run so the transport button / Ctrl+Enter runs it. */
function openAction(w, pane, {tool: name, inputs, note}) {
  const tool = st().tools[name], mine = pane._run = (pane._run || 0) + 1;
  pane.replaceChildren();
  if (!tool) { pane.innerHTML = `<p class="err">Tool ${esc(name)} is not loaded on the server.</p>`; w.run = null; return; }
  const form = toolForm(tool, only(name, inputs)), out = el('div', 'insp-out'), status = el('span', 'muted insp-status');
  out.dataset.tour = 'result';
  const run = el('button', 'primary', 'Run'); run.type = 'button'; run.dataset.tour = 'run';
  const helpText = st().help.tools?.[name];
  pane.append(el('div', 'insp-tool', `<b>${esc(tool.title)}</b> <span class="faint">${esc(tool.group)}</span>
    <p class="muted">${esc(tool.desc)}${tool.long ? ' (runs as a background job)' : ''}</p>`));
  if (note) pane.append(el('div', 'insp-note', esc(note)));
  if (helpText) pane.append(el('details', 'insp-help', `<summary>What is this and how do I read the result?</summary>${md(helpText)}`));
  const qb = el('button', '', 'Add to queue'); qb.type = 'button'; qb.title = 'Put this run in the queue instead of running it now (top bar: Queue)';
  qb.onclick = async () => { await form.ready; addToQueue(name, collectForm(form, tool)); };
  const bar = el('div', 'insp-runbar'); bar.append(run, qb, status);
  pane.append(form, bar, out);

  const go = async () => {
    if (run.disabled) return;
    run.disabled = true; status.textContent = 'running…'; out.replaceChildren();
    await form.ready;
    const alive = () => pane._run === mine;
    try {
      const res = await runTool(name, collectForm(form, tool), j => { if (alive()) { status.textContent = j.status; showJob(out, j); } });
      if (!alive()) return;
      status.textContent = `done${res.run_id ? ` · run #${res.run_id}` : ''}`;
      renderResult(res, out);
      if (res.artifacts?.length) loadArtifacts().catch(() => {});
    } catch (e) {
      if (!alive()) return;
      status.textContent = 'failed';
      renderResult({...(e.result || {}), error: e.message}, out);
    } finally { run.disabled = false; poll(); }
  };
  run.onclick = go;
  form.onsubmit = ev => { ev.preventDefault(); go(); };
  w.run = go;
}

/** Actions section: one button per {tool, inputs, label, note}; picking one opens its form below.
 *  list may be a function: then the buttons follow new and deleted artifacts (the open form stays). */
function actions(w, list) {
  const sec = section(w, 'Actions'), row = el('div', 'insp-actions'), pane = el('div', 'insp-pane');
  let shown = null;
  const draw = () => {
    let avail = (typeof list === 'function' ? list() : list).filter(a => st().tools[a.tool] && kindOk(st().tools[a.tool]));
    const picture = modelSide() === 'picture', name = a => a.label || st().tools[a.tool].title;
    if (picture) avail = avail.filter((a, i) => avail.findIndex(b => name(b) === name(a)) === i);       // a point action stands in for the plain one
    const key = JSON.stringify(avail), fold = picture && avail.length > 10 ? a => a.group || (a.tool.startsWith('stack_') ? 'Stack edits' : null) : () => null, folds = new Map();
    if (key === shown) return;
    const on = row.querySelector('[aria-pressed="true"]')?.textContent;
    shown = key; row.replaceChildren();
    if (!avail.length) row.append(el('p', 'muted', 'No tools available for this object.'));
    for (const a of avail) {
      const b = el('button', '', esc(name(a))); b.type = 'button'; b.setAttribute('aria-pressed', b.textContent === on);
      const g = fold(a);
      if (g && !folds.has(g)) { const d = el('details', 'insp-fold', `<summary>${esc(g)}</summary>`); folds.set(g, d); }
      b.onclick = () => { row.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b)); openAction(w, pane, a); pane.querySelector('input,select,textarea,button')?.focus?.(); };
      (g ? folds.get(g) : row).append(b);
      if (g && b.textContent === on) folds.get(g).open = true;
    }
    row.append(...folds.values());
  };
  draw(); sec.append(row, pane);
  if (typeof list === 'function') { const off = store.on('artifacts', () => (sec.isConnected ? draw() : off())); }
}

function buildTool(w, name) {
  const tool = st().tools[name];
  setTitle(w, tool ? tool.title : `Tool ${name}`);
  if (!tool) { w.body.innerHTML = `<p class="err">Tool ${esc(name)} is not loaded on the server.</p>`; return; }
  openAction(w, w.body.appendChild(el('div', 'insp-pane')), {tool: name, ...w.spec});
}

function buildDataset(w, name) {
  setTitle(w, `Dataset · ${name}`);
  w.body.innerHTML = '<p class="muted">Preview rows of this dataset. Press Run to load them.</p>';
  openAction(w, w.body.appendChild(el('div', 'insp-pane')), {tool: 'dataset_preview', inputs: {name}});
}

// ---- model objects: facts, tensor, actions

function findModule(L, path) {
  const mods = st().structure?.layers?.[L]?.modules || [];
  if (path === PLE) return layerItems(mods).find(m => m.name === PLE) ?? null;
  for (const m of mods) {
    if (m.name === path) return m;
    const c = (m.children || []).find(x => x.name === path);
    if (c) return {...c, children: []};
  }
  return null;
}

function tensorView(name, shape, w) {
  const box = el('div', 'insp-tensor');
  const size = () => w.el.classList.contains('big') ? TENSOR_BIG : TENSOR_N;
  const rows = shape.length === 2 ? shape[0] : 1, cols = shape.length === 2 ? shape[1] : shape.reduce((a, b) => a * b, 1);
  box.innerHTML = `<div class="insp-tctl"><label>row offset <input type="number" class="r0" min="0" max="${rows - 1}" step="${TENSOR_N}" value="0"></label>
    <label>col offset <input type="number" class="c0" min="0" max="${cols - 1}" step="${TENSOR_N}" value="0"></label>
    <button type="button" class="show">Show slice</button></div>
    <div class="insp-hm-wrap"></div><div class="insp-readout muted" aria-live="polite">hover or focus a cell for its exact value</div>
    <div class="insp-stats muted"></div><p class="insp-ro"><span class="tag">read-only</span> stored weights; LoRA/stack not merged. Weights cannot be edited here: change behaviour with stack edits or LoRAs.</p>`;
  const wrap = box.querySelector('.insp-hm-wrap'), readout = box.querySelector('.insp-readout'), stats = box.querySelector('.insp-stats');
  const num = c => Math.max(0, Math.min(+box.querySelector(c).value || 0, (c === '.r0' ? rows : cols) - 1));
  let vals = [], cur = null;

  const show = (r, c) => {
    cur = [r, c];
    wrap.querySelectorAll('.cur').forEach(x => x.classList.remove('cur'));
    const d = wrap.querySelector(`[data-r="${r}"][data-c="${c}"]`); d?.classList.add('cur');
    readout.textContent = `[row ${box.dataset.r0 * 1 + r}, col ${box.dataset.c0 * 1 + c}] = ${vals[r][c]}`;
  };
  async function load() {
    wrap.innerHTML = '<span class="muted">loading…</span>';
    try {
      const q = new URLSearchParams({name, r0: num('.r0'), c0: num('.c0'), rows: size(), cols: size()});
      const d = await api(`/api/model/tensor?${q}`);
      vals = d.values; box.dataset.r0 = d.r0; box.dataset.c0 = d.c0;
      const mx = Math.max(...vals.flat().map(Math.abs)) || 1, n = vals[0]?.length || 1;
      const g = el('div', 'insp-hm'); g.style.gridTemplateColumns = `repeat(${n}, 1fr)`; g.tabIndex = 0;
      g.setAttribute('role', 'img'); g.setAttribute('aria-label', `Heatmap of ${vals.length} by ${n} weights of ${name}; arrow keys move, value is read out below`);
      vals.forEach((row, r) => row.forEach((v, c) => {
        const a = Math.round(Math.abs(v) / mx * 100), cell = el('i');
        cell.dataset.r = r; cell.dataset.c = c; cell.title = `[${d.r0 + r}, ${d.c0 + c}] = ${v}`;
        cell.style.background = `color-mix(in srgb, var(${v >= 0 ? '--accent' : '--text'}) ${a}%, transparent)`;
        g.append(cell);
      }));
      g.onmouseover = ev => { const i = ev.target.closest('i'); if (i) show(+i.dataset.r, +i.dataset.c); };
      g.onkeydown = ev => {
        const dd = {ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0]}[ev.key];
        if (!dd) return; ev.preventDefault();
        const [r, c] = cur || [0, 0];
        show(Math.max(0, Math.min(vals.length - 1, r + dd[0])), Math.max(0, Math.min(n - 1, c + dd[1])));
      };
      g.onfocus = () => show(...(cur || [0, 0]));
      wrap.replaceChildren(g, el('p', 'faint insp-legend', `cyan = positive, white = negative; shade = |value| / ${+mx.toPrecision(3)} (max of this slice)`));
      cur = null; readout.textContent = 'hover or focus a cell for its exact value';
      const s = d.stats;
      stats.innerHTML = `whole tensor ${shapeOf(d.shape)} ${esc(d.dtype)}: mean ${s.mean.toPrecision(4)} · std ${s.std.toPrecision(4)} · min ${s.min.toPrecision(4)} · max ${s.max.toPrecision(4)} · norm ${s.norm.toPrecision(4)}`;
      box.querySelector('.insp-ro').title = d.note; box.querySelector('.show').textContent = `Show ${vals.length}×${n} slice`;
    } catch (e) { wrap.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }
  w.tensorReload.push(load);
  box.querySelector('.show').onclick = load;
  box.querySelectorAll('input').forEach(i => i.addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); ev.stopPropagation(); load(); } }));
  load();
  return box;
}

// a VAE on one point (output = input; the form can point it at a later one)
const trainVae = (inputs, label) => ({tool: 'train_vae', label, inputs: {out_site: 'same', ...inputs}});

/** A transformer block of a picture model: the point actions of (L, site) replace the plain ones of the same tools. */
function atPoint(L, site, list) {
  const own = site ? pointActions(L, site) : [], names = new Set(own.map(a => a.tool));
  const no = isDit(st().structure) ? 'neuron_attribution' : null;        // it needs gradients, which a compressed transformer has none of
  return [...own, ...list.filter(a => a.tool !== no && (!names.has(a.tool) || a.tool === 'stack_add'))];
}

const KIND_ACTIONS = L => ({
  attn: [{tool: 'attention', inputs: {layer: L}}, {tool: 'head_ablation_scan', inputs: {layers: String(L)}},
         {tool: 'stack_add', label: 'Stack: ablate heads', inputs: {kind: 'ablate_heads', layers: String(L), site: 'attn_heads'}},
         {tool: 'stack_bypass', label: 'Stack: skip attention', inputs: {layers: String(L), part: 'attn'}}, trainVae({layer: L, in_site: 'attn_out'}),
         {tool: 'word_maps', inputs: {layers: String(L)}}, {tool: 'frame_maps', inputs: {blocks: String(L)}}, {tool: 'dit_block_scan'}],
  // a video block's second attention reads the prompt: its own site, no head or bypass edits (those are the first attention's)
  cross: [{tool: 'stack_add', label: 'Stack: scale what the prompt adds', inputs: {kind: 'scale', layers: String(L), site: 'cross_out'}},
          {tool: 'word_maps', inputs: {layers: String(L)}}, {tool: 'dit_block_scan'}],
  mlp: [{tool: 'neuron_attribution', inputs: {layers: String(L)}}, {tool: 'train_transcoder', inputs: {layer: L}}, trainVae({layer: L, in_site: 'mlp_out'}),
        {tool: 'stack_add', label: 'Stack: zero neurons', inputs: {kind: 'zero', layers: String(L), site: 'mlp_neurons'}},
        {tool: 'stack_bypass', label: st().structure?.layers?.some(l => l.modules.some(x => x.moe)) ? 'Stack: skip MLP / MoE' : 'Stack: skip MLP', inputs: {layers: String(L), part: 'mlp'}}, {tool: 'dit_block_scan'}],
});

// router scores (tokens x experts) for the MoE block of layer L: prompt, token picker, and the score matrix. Shown only in the router's / MoE block's own inspector.
function routingSection(w, L, mi) {
  const sec = section(w, 'Routing');
  const E = mi.num_experts;
  const render = () => {
    const mv = st().moe, d = mv.data, R = d?.layers?.[L];
    sec.querySelector('.rt-body')?.remove();
    const body = el('div', 'rt-body');
    body.innerHTML = `<label>prompt <input type="text" class="rp" value="${esc(mv.prompt)}" size="30"></label>` + (!d ? ' <span class="muted">routing…</span>' : !R ? ' <span class="muted">this layer has no routing data</span>'
      : ` <label>token <select class="rt">${d.tokens.map((t, i) => `<option value="${i}"${i === (mv.tok < 0 ? d.tokens.length - 1 : mv.tok) ? ' selected' : ''}>${i}: ${esc(JSON.stringify(t))}</option>`).join('')}</select></label>`);
    if (R?.probs) {
      const t = mv.tok < 0 ? R.probs.length - 1 : mv.tok, mx = Math.max(...R.probs.flat(), 1e-9), num = E <= 16;
      const th = `<tr><th></th>${Array.from({length: E}, (_, e) => `<th>${E > 64 && e % 8 ? '' : 'E' + e}</th>`).join('')}</tr>`;
      const rows = R.probs.map((r, i) => `<tr data-t="${i}"${i === t ? ' class="sel"' : ''}><th title="token ${i}">${esc(JSON.stringify(d.tokens[i]))}</th>${r.map((p, e) =>
        `<td class="${R.idx[i].includes(e) ? 'pick' : ''}" title="token ${i} → E${e}: ${p}" style="background:rgba(90,169,255,${(.08 + .92 * p / mx).toFixed(2)})">${num ? Math.round(p * 100) : ''}</td>`).join('')}</tr>`).join('');
      body.insertAdjacentHTML('beforeend', `<p class="muted rt-n">The router's softmax over ${E} experts for every prompt token${num ? ' (%)' : ''}. Outlined = the ${mi.top_k ?? ''} chosen. Click a row to pick that token (the 3D view follows).</p><div class="rt-scroll"><table class="mm">${th}${rows}</table></div>`);
    }
    sec.append(body);
    body.querySelector('.rp').onchange = e => { mv.prompt = e.target.value; mv.tok = -1; mv.data = null; store.emit('moe', mv); };
    const sel = body.querySelector('.rt'); if (sel) sel.onchange = e => { mv.tok = +e.target.value; store.emit('moe', mv); };
    body.querySelectorAll('tr[data-t]').forEach(tr => tr.onclick = () => { mv.tok = +tr.dataset.t; store.emit('moe', mv); });
  };
  render();
  const off = store.on('moe', () => { if (!sec.isConnected) return off(); render(); });
}

let viewPref = 'w';                                   // weights | output, kept when another component is opened

/** The stored tensors of module m and, where outSite = [site, unit word, heading] is given, the "Weights | Output" switch with the output view of block L. */
function weightsOrOutput(w, m, full, L, outSite) {
  const vis = outSite?.[0].startsWith('vis_') || outSite?.[0] === 'proj_out';
  const tog = outSite ? section(w, 'View', 'ov-toggle') : null;
  const tensorSecs = Object.entries(m.params || {}).map(([k, shape]) => { const sec = section(w, `Tensor · ${k}`); sec.append(weightView(`${full}.${k}`, shape, w)); return sec; });
  if (!tensorSecs.length && (outSite ? m.kind !== 'group' : isDit(st().structure) && (m.kind === 'attn' || m.kind === 'mlp'))) {                 // an attention / MLP block holds no numbers itself: its weight matrices, the first one open
    const parts = (m.children || []).filter(c => c.params?.weight?.length === 2);
    if (parts.length) {
      const sec = section(w, 'Weight matrices');
      sec.innerHTML += `<div class="ov-seg wm-pick" role="group" aria-label="Which weight matrix">${parts.map((c, i) => `<button type="button" data-i="${i}">${esc(c.name.slice(c.name.indexOf('.') + 1))}</button>`).join('')}</div><p class="faint">pick the matrix to look at</p><div></div>`;
      const btns = [...sec.querySelectorAll('.wm-pick button')], box = sec.lastElementChild;
      const pick = i => { btns.forEach((b, k) => { b.classList.toggle('on', k === i); b.setAttribute('aria-pressed', String(k === i)); }); box.replaceChildren(weightView(`${isDit(st().structure) ? `model.layers.${L}.${parts[i].name}` : parts[i].name.startsWith(`${m.name}.`) && full.endsWith(m.name) ? full.slice(0, -m.name.length) + parts[i].name : `${full}.${parts[i].name}`}.weight`, parts[i].params.weight, w)); };
      btns.forEach((b, i) => { b.onclick = () => pick(i); }); pick(0); tensorSecs.push(sec);
    }
  }
  if (!outSite) return;
  const osec = section(w, `Output · ${outSite[2]}`); let ov = null;
  tog.innerHTML = '<div class="ov-seg" role="group" aria-label="What to show"><button type="button" data-v="w">Weights</button><button type="button" data-v="o">Output</button></div>'
    + `<span class="faint ov-note"> weights = the stored numbers · output = what it produced for ${vis ? 'the current picture' : 'a prompt'}; pick units there and scale or switch them off</span>`;
  const show = v => {
    viewPref = v; tog.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.v === v));
    tensorSecs.forEach(x => { x.hidden = v === 'o'; }); osec.hidden = v === 'w';
    if (v === 'o' && !ov) { ov = outputView(L, outSite[0], outSite[1], w); osec.append(ov); }
  };
  tog.querySelectorAll('button').forEach(b => { b.onclick = () => show(b.dataset.v); });
  if (outSite[0].endsWith('mlp_neurons')) w.focusNeuron = n => { show('o'); ov.focusUnit(n); w.body.scrollTop += osec.getBoundingClientRect().top - w.body.getBoundingClientRect().top - 8; };
  show(!tensorSecs.length ? 'o' : viewPref);
}

/** "Switch this MLP off" by the facts: the same prefilled Stack form as under Actions; once it is on the Stack, the way back. */
function offSwitch(w, sec, L, part) {
  const what = part === 'mlp' ? 'MLP' : 'attention', row = el('div', 'insp-actions');
  sec.append(row);
  let busy = false;
  const mine = i => i.kind === 'bypass' && +i.layer === L && i.params?.part === part;
  const switchOff = async () => {                     // at once: a switched-off edit of this part is turned on again, else a new one is added
    busy = true; draw();
    try { const old = st().stack.find(mine); if (old) await toggleEdit(old.id); else await runTool('stack_bypass', {layers: String(L), part}); await poll(); }
    catch (e) { toast(e.message, 'err'); }
    busy = false; if (row.isConnected) draw();
  };
  const draw = () => {
    const iv = st().stack.find(i => i.enabled && mine(i));
    const b = el('button', iv ? '' : 'primary', busy ? 'switching off…' : iv ? 'Switch it on again' : `Switch this ${what} off`); b.type = 'button'; b.disabled = busy;
    b.onclick = iv ? () => toggleEdit(iv.id).then(poll).catch(e => toast(e.message, 'err')) : switchOff;
    row.replaceChildren(...(iv && !busy ? [el('span', '', `This ${what} is switched off (edit #${iv.id} on the Stack).`)] : []), b);
  };
  draw();
  const off = store.on('stack', () => { if (!row.isConnected) return off(); draw(); });
}

function buildModel(w, p) {
  const s = st().structure, L = p.layer;
  let m = null, title = '';
  if (p.kind === 'resid') title = `L${L} · residual stream`;
  else if (p.kind === 'mod') { m = findModule(L, p.path); title = `L${L} · ${p.path}${m ? ` · ${m.type}` : ''}`; }
  else { m = s?.[p.kind]; title = m ? `${p.kind === 'final_norm' ? 'final norm' : p.kind} · ${m.type}` : p.kind; }
  setTitle(w, title);
  if (!s) { w.body.innerHTML = '<p class="muted">No model structure yet: load a model first.</p>'; return; }
  const facts = section(w, 'Facts');
  if (p.kind === 'resid') {
    facts.insertAdjacentHTML('beforeend', kv([['layer', L], ['d_model', s.residual_stream.d_model], ['role', esc(s.residual_stream.note)]]) +
      '<h5>Sites</h5>' + kv(Object.entries(s.sites).map(([k, v]) => [k, esc(v)])));
    return actions(w, () => atPoint(L, 'resid_post', [{tool: 'logit_lens'}, {tool: 'layer_stats'}, {tool: 'make_direction', inputs: {layer: L}},
      {tool: 'steer_sweep', inputs: {layers: String(L)}}, {tool: 'collect_activations', inputs: {layer: L}},
      trainVae({layer: L, in_site: 'resid_post'}),
      {tool: 'dit_step_lens'}, {tool: 'word_maps', inputs: {layers: String(L)}}, {tool: 'frame_maps', inputs: {blocks: String(L)}}, {tool: 'dit_block_scan'},
      {tool: 'stack_add', label: 'Stack: add here', inputs: {layers: String(L), site: 'resid_post'}},
      {tool: 'stack_bypass', label: 'Stack: skip this layer', inputs: {layers: String(L), part: 'block'}},
      ...(st().model?.vlm ? [{tool: 'image_lens', label: 'Image lens (this layer)', inputs: {site: 'resid_post', layer: L}}, {tool: 'image_attention', label: 'Image attention (this layer)', inputs: {layer: L}}] : [])]));
  }
  if (!m) { facts.insertAdjacentHTML('beforeend', `<p class="muted">Module ${esc(p.path)} not found in layer ${L} of the measured structure.</p>`); return; }
  const full = p.kind !== 'mod' ? m.name : m.kind === 'group' ? `model.layers.${L} · ${m.children.map(c => c.name).join(', ')}` : `model.layers.${L}.${p.path}`;
  const heads = m.kind === 'attn' ? [['heads', `${s.model.n_heads}${s.model.n_kv_heads ? ` (${s.model.n_kv_heads} KV)` : ''}, head_dim ${s.head_dim}`]] : [];
  facts.insertAdjacentHTML('beforeend', kv([['module', `<code>${esc(full)}</code>`], ['type', esc(m.type)], ['kind', esc(m.kind)],
    ['ran in forward pass', m.ran === undefined ? undefined : m.ran ? 'yes' : 'no'], ...heads,
    ...Object.entries(m.params || {}).map(([k, v]) => [k, shapeOf(v)])]));
  if (p.kind === 'mod' && !p.path.includes('.') && ['attn', 'mlp'].includes(m.kind) && st().tools.stack_bypass) offSwitch(w, facts, L, m.kind);
  if (m.children?.length) {
    const ch = el('div', 'insp-children');
    for (const c of m.children) {
      const b = el('button', 'link', `${esc(c.name.slice(isDit(s) ? c.name.indexOf('.') + 1 : c.name.lastIndexOf('.') + 1))} <span class="faint">${esc(Object.values(c.params || {}).map(shapeOf).join(' '))}</span>`);
      b.type = 'button'; b.onclick = () => store.select(`mod:${L}:${c.name}`); ch.append(b);
    }
    section(w, m.kind === 'group' ? 'Parts (real modules)' : 'Children').append(ch);
  }
  const moeOwner = p.kind === 'mod' ? (s.layers?.[L]?.modules || []).find(x => x.moe && (p.path === x.name || p.path === `${x.name}.${x.moe.router}` || p.path === `${x.name}.${x.moe.experts}`)) : null;
  if (moeOwner && p.path !== `${moeOwner.name}.${moeOwner.moe.experts}`) routingSection(w, L, moeOwner.moe);
  // what this component produced for a prompt can replace its weights here: MLP parts -> the neurons (input of down_proj), attention parts -> head outputs
  const outSite = moeOwner && p.path === `${moeOwner.name}.${moeOwner.moe.experts}` ? ['expert_neurons', 'neuron', "one expert's neurons (the values that go into its down projection)"]
    : p.kind !== 'mod' || moeOwner ? null : (m.kind === 'mlp' || /(^|\.)mlp\.(gate|up|down)_proj$/.test(p.path)) ? ['mlp_neurons', 'neuron', 'MLP neurons (the values that go into down_proj)']
    : (m.kind === 'attn' || /(^|\.)o_proj$/.test(p.path)) ? ['attn_heads', 'head dim', 'attention head outputs (the values that go into o_proj)'] : null;
  weightsOrOutput(w, m, full, L, isDit(s) ? null : outSite);       // the output view runs a text prompt
  if (p.kind !== 'mod' || m.kind === 'group') return;
  if (moeOwner) {                                    // training buttons for the router / the picked expert / the whole MoE block
    const sub = p.path.slice(moeOwner.name.length + 1), e = st().expertHint;
    const train = (label, targets) => ({tool: 'train_moe', label, inputs: {targets}});
    const list = sub === moeOwner.moe.router ? [train('Train this router', `router:${L}`)]
      : sub ? [...(e == null ? [] : [train(`Train expert ${e}`, `experts:${L}/${e}`)]), train('Train all experts here', `experts:${L}`)]
      : [train('Train router', `router:${L}`), train('Train experts', `experts:${L}`)];
    if (sub) return actions(w, list);
    return actions(w, [...list, ...(KIND_ACTIONS(L)[m.kind] || [])]);
  }
  actions(w, () => atPoint(L, {attn: 'attn_out', mlp: 'mlp_out'}[m.kind], KIND_ACTIONS(L)[s.model?.cross && m.name === 'attn2' ? 'cross' : m.kind] || (m.kind === 'proj' || m.kind === 'norm'
    ? [{tool: 'weight_direction', inputs: modelSide() === 'picture' ? {layers: String(L)} : {}}, {tool: 'weight_compare', inputs: {layers: String(L)}}] : [])));
}

/** Vision-language models: a vision-encoder block (or one of its modules) or the projector, by real parameter name. Facts + stored weights; a block's MLP
 *  and attention parts can also show what they produced for the current picture (output view). */
function buildVision(w, key) {
  const v = st().structure?.vision, [kind, a, ...rest] = key.split(':'), proj = kind === 'vproj';
  const path = proj ? [a, ...rest].filter(x => x !== undefined && x !== '').join(':') : rest.join(':'), vl = proj ? null : +a;
  if (!v) { setTitle(w, 'Vision'); w.body.innerHTML = '<p class="muted">This model has no vision encoder.</p>'; return; }
  const kids = proj ? v.projector.children || [] : v.modules;
  const find = (list, name) => { for (const c of list) { if (c.name === name) return c; const h = (c.children || []).find(x => x.name === name); if (h) return h; } return null; };
  let m, full;
  if (proj) { m = path ? find(kids, path) : v.projector; full = path ? `${v.projector.name}.${path}` : v.projector.name; }
  else { m = path ? find(kids, path) : {type: `${v.type} block`, kind: 'layer', params: {}, children: kids}; full = `${v.layers_path}.${vl}${path ? '.' + path : ''}`; }
  setTitle(w, proj ? `projector${path ? ' · ' + path : ''}${m ? ' · ' + m.type : ''}` : `vision block ${vl}${path ? ' · ' + path : ''}${m ? ' · ' + m.type : ''}`);
  const facts = section(w, 'Facts');
  if (!m) { facts.insertAdjacentHTML('beforeend', `<p class="muted">Module ${esc(path)} not found in the vision structure.</p>`); return; }
  const img = st().model?.image, fl = v.feature_layers;
  facts.insertAdjacentHTML('beforeend', kv([['module', `<code>${esc(full)}</code>`], ['type', esc(m.type)],
    ...(proj && !path ? [['role', 'maps the vision features into the language model\'s embedding space; its output replaces the image tokens']] : []),
    ...(!proj && !path ? [['role', `block ${vl} of ${v.n_layers} in the ${esc(v.type)} vision encoder (width ${v.d})${fl?.includes(vl + 1) ? ' · its output is read by the projector' : ''}`]] : []),
    ...(fl && proj && !path ? [['reads encoder output', `after block ${fl.map(f => f - 1).join(', ')} (hidden state ${fl.join(', ')})`]] : []),
    ...(img ? [['image', esc(img)]] : []),
    ...Object.entries(m.params || {}).map(([k, sh]) => [k, shapeOf(sh)])]));
  if (m.children?.length) {
    const ch = el('div', 'insp-children');
    for (const c of m.children) {
      const nm = c.name.slice(c.name.lastIndexOf('.') + 1), id = proj ? `vproj:${c.name}` : `vis:${vl}:${c.name}`;
      const b = el('button', 'link', `${esc(nm)} <span class="faint">${esc(Object.values(c.params || {}).map(shapeOf).join(' '))}</span>`);
      b.type = 'button'; b.onclick = () => store.select(id); ch.append(b);
    }
    section(w, 'Children').append(ch);
  }
  // MLP parts (CLIP / SigLIP / InternVL fc1 fc2, Qwen-VL fc1 fc2 / gate up down / linear_fc1 linear_fc2, Gemma 4 gate up down) -> its neurons; the attention
  // module and its output projection (out_proj, projection_layer, proj, o_proj) -> its head outputs
  const outSite = proj ? ['proj_out', 'dim', 'what the projector hands to the language model (one residual vector per image token)'] : /^mlp(\.((gate|up|down)_proj|(linear_)?fc[12]))?$/.test(path) ? ['vis_mlp_neurons', 'neuron', 'MLP neurons (the values that go into the down projection)']
    : /^(self_attn|attention|attn)(\.(o_proj|out_proj|projection_layer|proj))?$/.test(path) ? ['vis_attn_heads', 'head dim', 'attention head outputs (the values that go into the output projection)'] : null;
  weightsOrOutput(w, m, full, proj ? 0 : vl, outSite);
  visionTrainActions(w, proj, vl, path);
}

/** Train SAE / transcoder buttons for a vision-encoder block (or the projector): the dictionaries are trained on the image PATCHES of an image dataset,
 *  so the forms are prefilled with the vision site + block index and the first image dataset (the data of 'Add image dataset' appears there). */
function visionTrainActions(w, proj, vl, path) {
  const shown = w.body.lastElementChild;                       // gone once this window shows something else: a late answer must not add another block's buttons
  api('/api/choices/datasets:images').catch(() => []).then(ds => {
    if (!shown?.isConnected) return;
    const dataset = ds[0]?.value, base = dataset ? {dataset} : {};
    const isMlp = /mlp|feed_forward|fc[12]/.test(path), isAttn = /attn|attention/.test(path);
    const collect = (site, label) => ({tool: 'collect_activations', label, inputs: {...base, site, layer: proj ? 0 : vl},
      note: `Runs only the vision encoder on every picture and stores its per-patch vectors at ${site}${proj ? '' : `, block ${vl}`}; then Train SAE on that acts artifact.`});
    const list = [];
    if (proj) list.push(collect('proj_out', 'Collect patch activations (projector)'));
    else if (isMlp) list.push(collect('vis_mlp_out', `Collect MLP-out patches (block ${vl}) for an SAE`),
      {tool: 'train_transcoder', label: `Train transcoder (block ${vl} MLP)`, inputs: {...base, layer: vl, in_site: 'vis_mlp_in', out_site: 'vis_mlp_out', n_texts: 1500},
        note: 'Reads the MLP input (after the norm) of this vision block and predicts its output, on image patches. Leave confirm off first for an estimate.'});
    else if (isAttn) list.push(collect('vis_attn_out', `Collect attention-out patches (block ${vl}) for an SAE`));
    else list.push(collect('vis_resid_post', `Collect residual patches (block ${vl}) for an SAE`),
      {tool: 'train_transcoder', label: `Train transcoder (block ${vl} MLP)`, inputs: {...base, layer: vl, in_site: 'vis_mlp_in', out_site: 'vis_mlp_out', n_texts: 1500},
        note: 'Reads the MLP input (after the norm) of this vision block and predicts its output, on image patches. Leave confirm off first for an estimate.'});
    const vsite = proj ? 'proj_out' : isMlp ? 'vis_mlp_out' : isAttn ? 'vis_attn_out' : 'vis_resid_post';
    list.push(trainVae({...base, layer: proj ? 0 : vl, in_site: vsite, n_texts: 1500}, proj ? 'Train VAE (projector)' : `Train VAE (block ${vl})`));
    list.push({tool: 'stack_add', label: proj ? 'Stack: edit the projector output' : `Stack: add at vision block ${vl}`, inputs: proj ? {site: 'proj_out', layers: '0', positions: 'all'} : {site: vsite, layers: String(vl), positions: 'all'},
        note: 'Applies to every image patch (positions all). The edit is added to the Stack and changes later image runs.'},
      {tool: 'patch_activations', label: proj ? 'Patch activations (projector)' : `Patch activations (block ${vl})`, inputs: proj ? {site: 'proj_out'} : {site: vsite, layer: vl}},
      ...(proj ? [{tool: 'image_lens', label: 'Image lens (projector output)', inputs: {site: 'proj_out'}}] : []),
      {tool: 'patch_trajectory', label: 'Patch trajectories', inputs: {}},
      {tool: 'image_attention', label: 'Image attention (language-model side)', inputs: {}});
    list.push({tool: 'train_sae', label: 'Train SAE (on the collected patches)', inputs: {}, note: 'Pick the acts artifact collected above (vision acts are listed with the others).'},
      {tool: 'dataset_images', label: 'Add image dataset', inputs: {}},
      {tool: 'transcoder_features', label: 'Browse transcoder features (top images)', inputs: base}, {tool: 'feature_browser', label: 'Browse SAE features (top images)', inputs: {}});
    actions(w, list);
  });
}

function buildModelInfo(w) {
  const m = st().model;
  setTitle(w, m?.loaded ? `Model · ${m.source}` : 'Model');
  const f = section(w, 'Facts');
  f.insertAdjacentHTML('beforeend', m?.loaded
    ? kv([['source', esc(m.source)], ['class', esc(m.class)], ['device', esc(m.device)], ['dtype', esc(m.dtype)], ['layers', m.n_layers], ['d_model', m.d_model],
          ['heads', ['unet', 'image_vae'].includes(m.kind) ? null : m.kind === 'dit' ? m.n_heads : `${m.n_heads} (${m.n_kv_heads} KV)`], ['vocab', m.vocab], ['text encoder', m.text_encoder ? esc(m.text_encoder) : null], ['VAE', m.vae ? esc(m.vae) : null], ['parameters', m.params_M == null && m.kind === 'dit' ? null : `${m.params_M} M`]])
    : '<p class="muted">No model loaded. Use "Load model" below.</p>');
  actions(w, [{tool: 'model_info'}, {tool: 'load_model'}, {tool: 'generate'}, {tool: 'safety_eval'}, {tool: 'text_to_image'}, {tool: 'text_to_video'}]);
}

// ---- stack edits

const TXT = v => Array.isArray(v) ? v.join(',') : v === null || v === undefined ? '' : String(v);
/** Editable fields per kind, mapped onto stack_add's schema. null = this kind cannot be re-created faithfully. */
function draftFields(iv) {
  const p = iv.params || {}, dir = p.direction, okDir = typeof dir === 'string' && dir && dir !== 'random' && dir !== 'paste';
  const common = [['layers', String(iv.layer)], ['positions', TXT(iv.positions)], ['label', iv.label || ''], ...(st().structure?.kind === 'unet' || isDit(st().structure) ? [['steps', stepsText(iv.steps)]] : [])];
  const by = {
    add: okDir && [['direction', dir], ['coef', TXT(p.coef)]],
    set_proj: okDir && [['direction', dir], ['value', TXT(p.value)]],
    ablate_dir: okDir && [['direction', dir]],
    scale: [p.factors ? ['factors', TXT(p.factors)] : ['factor', TXT(p.factor)], ['dims', TXT(p.dims)]],
    expert_scale: [['expert', TXT(p.expert)], p.factors ? ['factors', TXT(p.factors)] : ['factor', TXT(p.factor)], ['dims', TXT(p.dims)]],
    zero: [['dims', TXT(p.dims)]],
    set_dims: [['dims', TXT(p.dims)], ['dim_values', TXT(p.values)]],
    ablate_heads: iv.site === 'attn_heads' && [['heads', TXT(p.heads)]],
  }[iv.kind];
  return by ? [...common, ...by] : null;
}

const summary = iv => ['expert', 'direction', 'coef', 'value', 'factor', 'factors', 'dims', 'heads', 'values', 'weight', 'feature']
  .filter(k => iv.params?.[k] !== undefined && iv.params[k] !== null).map(k => `${k} ${TXT(iv.params[k])}`).join(', ');

function ivIdentity(iv) {
  const cls = editClass(iv), pos = TXT(iv.positions);
  return `<p class="insp-ident"><span class="tag ${cls}">${esc(iv.kind)} · ${CLASS_LABEL[cls]}</span> ${esc(summary(iv)) || 'no value params'}
    <br>where: <b>${stackWhere(iv)} · ${esc(stackSite(iv))} · positions ${esc(pos)}</b> · type: <b>in-place</b> ·
    <span class="tag ${iv.enabled ? 'ok' : ''}">${iv.enabled ? 'applied' : 'off'}</span></p>`;
}

function buildIv(w, id) {
  const iv0 = st().stack.find(i => i.id === id);
  setTitle(w, `Edit #${id}${iv0 ? ` · ${iv0.label}` : ''}`);
  const f = section(w, 'Facts'), ident = el('div'), form = el('div', 'insp-draft'), foot = el('div', 'insp-actions');
  const tog = el('button', '', 'Disable'), rem = el('button', 'danger', 'Remove');
  const apply = el('button', 'primary', 'Apply draft'), reset = el('button', '', 'Reset');
  [tog, rem, apply, reset].forEach(b => { b.type = 'button'; });
  foot.append(tog, rem);
  f.append(ident, form, foot);
  const norm = x => String(x).trim().replace(/\s*,\s*/g, ',');
  const same = (a, b) => norm(a) === norm(b) || (norm(a) !== '' && norm(b) !== '' && Number.isFinite(+a) && Number.isFinite(+b) && +a === +b);
  const dirty = () => [...form.querySelectorAll('[data-live]')].filter(i => !same(i.value, i.dataset.live));
  const mark = () => {
    form.querySelectorAll('[data-live]').forEach(i => { const d = !same(i.value, i.dataset.live); i.classList.toggle('draft', d); i.parentElement.querySelector('.tag').hidden = !d; });
    apply.disabled = reset.disabled = !dirty().length;
  };
  let live = null;
  const fill = iv => {
    live = iv; form.replaceChildren();
    const fields = draftFields(iv);
    if (!fields) { form.innerHTML = `<p class="muted">Params are shown read-only: this edit (${esc(iv.kind)}${iv.params?.direction === 'random' || iv.params?.direction === 'paste' ? ', direction ' + esc(iv.params.direction) : ''}) cannot be re-created faithfully from its description, so it can only be toggled or removed.</p><div class="rx-scroll">${kv([['params', val(iv.params)]])}</div>`; return; }
    form.append(el('p', 'faint', 'Values below are the live edit. Changing one makes a draft; nothing changes on the stack until you press Apply.'));
    for (const [k, v] of fields) {
      const row = el('label', 'tf-row insp-draft-row', `<span class="tf-name">${esc(k)} <span class="tag modified" hidden>draft</span></span><input type="text" name="${esc(k)}" data-live="${esc(v)}" value="${esc(v)}">`);
      row.querySelector('input').addEventListener('input', mark); form.append(row);
    }
    const bar = el('div', 'insp-actions'); bar.append(apply, reset); form.append(bar);
    mark();
  };
  reset.onclick = () => fill(live);
  apply.onclick = async () => {
    const changes = dirty().map(i => `${i.name}: ${i.dataset.live || '(blank)'} → ${i.value || '(blank)'}`);
    if (!await confirmDialog(`Apply changes to edit #${id}?`, `${changes.join('; ')}. A new edit is added with these values (enabled, at the end of the stack); only after the server confirms it, edit #${id} is removed.`, 'Apply', false)) return;
    const inputs = {kind: live.kind, site: live.site, ...(live.part ? {part: live.part} : {})};
    form.querySelectorAll('[data-live]').forEach(i => { inputs[i.name] = i.value; });
    apply.disabled = true;
    try {
      const res = await runTool('stack_add', inputs);
      const added = (res.data || []).map(d => d.id).filter(x => x !== undefined);
      if (added.length !== 1) throw new Error(`expected exactly one new edit from the server, got ${added.length}; old edit #${id} was kept`);
      try { await removeEdit(id); } catch (e) { toast(`New edit #${added[0]} added, but removing #${id} failed: ${e.message}`, 'error'); }
      await poll(); toast(`Edit #${id} replaced by #${added[0]} (server confirmed)`, 'ok');
      store.select(`iv:${added[0]}`);
    } catch (e) { toast(`Not applied: ${e.message}`, 'error'); mark(); }
  };
  tog.onclick = async () => { try { await toggleEdit(id); await poll(); } catch (e) { toast(e.message, 'error'); } };
  rem.onclick = async () => {
    if (!await confirmDialog(`Remove edit #${id}?`, 'It is taken off the intervention stack. Runs after this no longer include it.', 'Remove')) return;
    try { await removeEdit(id); toast('Edit removed', 'ok'); await poll(); closeWin(w); } catch (e) { toast(e.message, 'error'); }
  };
  w.refresh = () => {
    const iv = st().stack.find(i => i.id === id);
    foot.hidden = form.hidden = !iv;
    if (!iv) { ident.innerHTML = '<p class="muted">This edit is no longer on the stack (removed, replaced or the stack was cleared).</p>'; return; }
    ident.innerHTML = ivIdentity(iv); tog.textContent = iv.enabled ? 'Disable' : 'Enable';
    if (!live || (!dirty().length && JSON.stringify(iv) !== JSON.stringify(live))) fill(iv);
  };
  w.refresh();
  actions(w, [{tool: 'edit_effect'}, {tool: 'generate', inputs: {compare_base: true}}, {tool: 'stack_save'}]);
}

// ---- artifacts

const SITE_ORDER = ['resid_pre', 'attn_heads', 'attn_out', 'mlp_in', 'mlp_neurons', 'mlp_out', 'resid_post'];
/** For feature_graph: the nearest SAE/transcoder that reads LATER than this one (the server requires src before dst). */
function laterDict(a) {
  const at = x => { const m = x.meta || {}; return [+m.layer, SITE_ORDER.indexOf(x.type === 'transcoder' ? m.in_site || 'mlp_in' : m.site || 'resid_post')]; };
  const [L, si] = at(a), arts = store.state.artifacts || {};
  return [...(arts.sae || []), ...(arts.transcoder || [])].filter(x => x.id !== a.id && x.meta?.layer != null)
    .filter(x => { const [l2, s2] = at(x); return l2 > L || (l2 === L && s2 > si); })
    .sort((x, y) => at(x)[0] - at(y)[0] || at(x)[1] - at(y)[1])[0];
}
const graphAction = a => { const d = laterDict(a); return d ? {tool: 'feature_graph', inputs: {src_sae: a.id, dst_sae: d.id}}
  : {tool: 'feature_graph', inputs: {src_sae: a.id}, note: 'No SAE or transcoder exists at a later layer yet: train one after this layer to use as the target.'}; };

const ART_ACTIONS = a => {
  const id = a.id, m = a.meta || {}, ref = String(id), data = trainedOn(a);
  switch (a.type) {
    case 'model': return [{tool: 'load_model', label: 'Load this model', inputs: {source: a.path}}];
    case 'moe_patch': return [{tool: 'stack_moe_patch', label: 'Apply (add to Stack)', inputs: {artifact: id}}, {tool: 'moe_bake', label: 'Save as model', inputs: {artifact: id}}];
    case 'sae': return [{tool: 'feature_browser', inputs: {sae: id, acts: m.acts_artifact}}, {tool: 'feature_search', inputs: {sae: id}},
                        {tool: 'sae_overview', inputs: {sae: id, acts: m.acts_artifact}}, {tool: 'sae_feature_report', inputs: {sae: id, ...data}}, graphAction(a)];
    case 'transcoder': return [{tool: 'transcoder_features', inputs: {transcoder: id, ...data}}, graphAction(a)];
    case 'vae': return [{tool: 'vae_trajectory', inputs: {vae: id}}, {tool: 'stack_vae', inputs: {vae: id}},
      ...(modelSide() === 'picture' && m.out_layer === m.layer && m.out_site === m.in_site ? [{tool: 'vae_steer', inputs: {vae: id}}, {tool: 'latent_map', inputs: {vae: id}}] : []),
                        {tool: 'vae_size_sweep', inputs: {layer: m.layer, in_site: m.in_site, out_layer: m.out_layer != null && m.out_layer != m.layer ? m.out_layer : -1,
                          out_site: m.out_site === m.in_site && !(m.out_layer >= 0 && m.out_layer != m.layer) ? 'same' : m.out_site, dataset: m.dataset}}];
    case 'clt': { const ls = a.meta?.layers || [];
      return [{tool: 'clt_features', inputs: {clt: id}}, {tool: 'clt_feature_report', inputs: {clt: id, ...data}}, {tool: 'clt_graph', inputs: {clt: id, ...(ls.length > 1 ? {src_layer: ls[0], dst_layer: ls.at(-1)} : {})}}]; }
    case 'crosscoder': return [{tool: 'crosscoder_features', inputs: {crosscoder: id}}];
    case 'lora': return [{tool: 'lora_apply', label: 'Apply LoRA', inputs: {action: 'apply', lora: id}},
                         ...(store.state.activeLoras.includes(id) ? [{tool: 'lora_apply', label: 'Switch on', inputs: {action: 'enable', lora: id}},
                                                                     {tool: 'lora_apply', label: 'Switch off', inputs: {action: 'disable', lora: id}},
                                                                     {tool: 'lora_apply', label: 'Set strength', inputs: {action: 'strength', lora: id}}] : []),
                         {tool: 'lora_apply', label: 'Remove LoRA', inputs: {action: 'remove', lora: id}},
                         {tool: 'lora_compare', inputs: {loras: ref}},
                         ...(modelSide() === 'picture' ? [] : [{tool: 'weight_compare', inputs: {directions: `lora:${id}\nrandom:0`}}])];       // no LoRA directions on a picture model
    case 'vector': return [{tool: 'direction_tokens', inputs: {direction: `vector:${id}`}}, {tool: 'steer_sweep', inputs: {direction: `vector:${id}`, ...(modelSide() === 'picture' && m.layer !== undefined ? {layers: String(m.layer)} : {})}},
                           {tool: 'stack_add', inputs: {direction: `vector:${id}`, layers: m.layer === undefined ? undefined : String(m.layer)}}];
    case 'acts': return [{tool: 'train_sae', inputs: {acts: id}}, {tool: 'sae_overview', inputs: {acts: id}}];
    case 'stack': return [{tool: 'stack_load', inputs: {stack: id}}];
    case 'snapshot': return [{tool: 'compare_snapshots', inputs: {snapshot_a: id}}, ...(m.picture ? [] : [{tool: 'activation_pca_3d', inputs: {snapshot: id}}])];
    case 'graph': return [{tool: 'graph_view', inputs: {graph: id}}, {tool: 'graph_edit', inputs: {graph: id}}];
    case 'wdir': return [{tool: 'weight_compare', inputs: {directions: `wdir:${id}\nrandom:0`}}];
    default: return [];
  }
};

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// ---- rotation artifact: the detail box for one fitted layer (opened by clicking a tile in the scene or picking a layer here)
function rotationDetail(w, a) {
  const sec = section(w, 'Rotation detail', 'rot-detail'), layers = (a.meta?.layers || []).map(Number);
  if (!layers.length) { sec.append(el('p', 'muted', 'This rotation has no fitted layers.')); return; }
  const ui = el('div', 'rot-ui'), out = el('div', 'rot-out'), name = l => (a.model === st().model?.source && unitOf(l)?.label) || l;      // a UNet's layers are named units
  ui.innerHTML = `<label>layer <select class="rot-layer">${layers.map(l => `<option value="${l}">${esc(name(l))}</option>`).join('')}</select></label>
    <label>show <select class="rot-kind"><option value="abs">|R − I|</option><option value="rmi">R − I (signed)</option><option value="r">R (signed)</option></select></label>
    <label>block <select class="rot-block"><option>16</option><option selected>8</option><option>4</option><option>2</option></select></label>`;
  const ex = el('div', 'rv-ex');
  sec.append(ui, ex, out);
  const selL = ui.querySelector('.rot-layer'), selK = ui.querySelector('.rot-kind'), selB = ui.querySelector('.rot-block');
  let data = null, seq = 0, offSel = null;
  // expanded form (the inspector's ⤢ big mode): the full matrix on a zoomable canvas + the sphere view of the selected layer's planes
  let mat = null, sph = null, sphData = null;
  const isBig = () => w.el.classList.contains('big');
  const bigBtn = () => w.el.querySelector('[data-a="big"]');
  async function expanded() {
    if (!isBig()) {
      mat?.destroy(); sph?.destroy(); mat = sph = null;
      ex.innerHTML = '<p class="muted">The full matrix and the rotation spheres open in the expanded form. <button type="button" class="rv-open">Expand ⤢</button></p>';
      ex.querySelector('.rv-open').onclick = () => bigBtn().click();
      return;
    }
    if (mat) { mat.setLayer(+selL.value); showSph(); return; }
    ex.innerHTML = '<div class="rv-grid"><div class="rv-mat"><h5>Full matrix R</h5><div class="rv-mh"></div></div><div class="rv-sph"><h5>Rotation planes (sphere view)</h5><div class="rv-sh"></div></div></div>';
    mat = mountMatrix(ex.querySelector('.rv-mh'), a.id, layers); mat.setLayer(+selL.value);
    ex.querySelector('.rv-mh').addEventListener('rv-layer', e => { selL.value = e.detail; store.set('rotSel', {id: a.id, layer: e.detail}); draw(); showSph(); });
    sph = mountSphere(ex.querySelector('.rv-sh'));
    try { sphData ??= await api(`/api/artifacts/${a.id}/rotation/spheres`); } catch (e) { sphData = {missing: true}; }
    showSph();
  }
  function showSph() {
    const host = ex.querySelector('.rv-sh'); if (!host || !sph) return;
    host.querySelector('.rv-miss')?.remove();
    const ld = sphData?.layers?.[selL.value];
    if (ld) { sph.set(ld, {samples: sphData.samples}); return; }
    sph.set(null);
    const box = el('div', 'rv-miss', `<p class="muted">${sphData?.missing ? 'The rotation planes of this artifact have not been computed yet.' : `Layer ${selL.value} has no planes.`}</p><button type="button">Compute planes and spheres</button> <span class="faint"></span>`);
    host.prepend(box);
    box.querySelector('button').onclick = async ev => {
      ev.target.disabled = true; const s = box.querySelector('span');
      try { await runTool('rotation_spheres', {rotation: a.id, recompute: true}, j => { s.textContent = `${j.status} ${j.progress != null ? Math.round(100 * j.progress) + '%' : ''}`; }); sphData = null; sphData = await api(`/api/artifacts/${a.id}/rotation/spheres`); store.emit?.('rotspheres', a.id); showSph(); }
      catch (e) { s.textContent = e.message; ev.target.disabled = false; }
    };
  }
  new MutationObserver((_, mo) => { if (!sec.isConnected) return mo.disconnect(); expanded(); }).observe(w.el, {attributes: true, attributeFilter: ['class']});
  const pct = x => `${(100 * x).toFixed(1)}%`, plot = (cls, tr, lay, h = 220) => { const d = el('div', `rot-plot ${cls}`); d.style.height = `${h}px`; return [d, () => typeof Plotly !== 'undefined' && Plotly.newPlot(d, tr, darkLayout({margin: {l: 44, r: 10, t: 24, b: 34}, ...lay}), {responsive: true, displaylogo: false})]; };
  async function draw() {
    const l = +selL.value, mine = ++seq;
    out.innerHTML = '<p class="muted">loading…</p>';
    let hm;
    try { data ??= await api(`/api/artifacts/${a.id}/rotation`); hm = await api(`/api/artifacts/${a.id}/rotation/${l}?kind=${selK.value}&block=${selB.value}`); }
    catch (e) { out.innerHTML = `<p class="err">${esc(e.message)}</p>`; return; }
    if (mine !== seq) return;
    const picture = data.config?.picture, m = data.metrics.layers[l], P = data.metrics.patch?.layers?.[l], row = (n, s) => `<tr><td>${n}</td><td>${pct(s.match)}</td><td>${s.cos.toFixed(3)}</td><td>${(100 * s.rel_err).toFixed(1)}%</td><td>${s.r2.toFixed(3)}</td></tr>`;
    out.innerHTML = `<table class="rx rot-met"><tr><th>held-out (${m.n_heldout} rows, chance ${pct(m.chance)})</th><th>match</th><th>cosine</th><th>rel. error</th><th>R²</th></tr>
      ${row('fitted rotation', m.map)}${row('identity (no change)', m.identity)}${row('random rotation', m.random)}</table>
      <p>‖R − I‖ (0 = identity, 1 = unrelated) <b>${m.dist_identity.toFixed(3)}</b> · mean rotation angle <b>${m.mean_angle_deg.toFixed(1)}°</b> · scale s <b>${m.scale.toFixed(3)}</b> · fitted on ${m.n} rows (rank ${m.rank})${m.diff_next != null ? ` · distance to the next fitted layer's R: <b>${(+m.diff_next).toFixed(2)}</b>` : ''}</p>`;
    const grid = el('div', 'rot-grid'); out.append(grid);
    const [hd, hgo] = plot('hm', [{type: 'heatmap', z: hm.z, colorscale: selK.value === 'abs' ? 'Viridis' : 'RdBu', reversescale: selK.value !== 'abs', zmid: selK.value === 'abs' ? undefined : 0, colorbar: {thickness: 10}}],
      {title: {text: `layer ${l}: ${selK.options[selK.selectedIndex].text}, ${hm.n}×${hm.n} cells of ${selB.value}×${selB.value} (d = ${hm.d})`, font: {size: 12}}, yaxis: {autorange: 'reversed', scaleanchor: 'x'}}, 300);
    const [ad, ago] = plot('ang', [{type: 'bar', x: m.angle_hist.map((_, i) => (i + .5) * 5), y: m.angle_hist, marker: {color: '#338ced'}}],
      {title: {text: 'rotation angles (eigenvalues of R, 5° bins)', font: {size: 12}}, xaxis: {title: 'degrees'}, yaxis: {title: 'count'}});
    const xs = layers, line = (k, c, n) => ({type: 'scatter', mode: 'lines+markers', x: xs, y: xs.map(q => a.meta[k]?.[q]), name: n, line: {color: c}});
    const [md_, mgo] = plot('mol', [line('match', '#338ced', 'rotation'), line('identity', '#e76624', 'identity'), line('random', '#8a8f98', 'random')],
      {title: {text: 'held-out match % over layers (this layer marked)', font: {size: 12}}, xaxis: {title: 'layer'}, yaxis: {title: '%', range: [0, 105]}, legend: {orientation: 'h', y: -.3},
       shapes: [{type: 'line', x0: l, x1: l, y0: 0, y1: 1, yref: 'paper', line: {color: css('--accent'), dash: 'dot'}}]});
    grid.append(hd, ad, md_); hgo(); ago(); mgo();
    const dirs = (m.dirs || []).map((d, i) => `<tr><td>${i + 1}</td><td>${d.angle_deg.toFixed(0)}°</td><td>${(d.plus || []).map(t => `<code>${esc(JSON.stringify(t))}</code>`).join(' ')}</td><td>${(d.minus || []).map(t => `<code>${esc(JSON.stringify(t))}</code>`).join(' ')}</td></tr>`).join('');
    if (!picture) out.insertAdjacentHTML('beforeend', `<h5>Most rotated directions, decoded through the unembedding</h5><div class="rx-scroll"><table class="rx"><tr><th>#</th><th>angle</th><th>+ end tokens</th><th>− end tokens</th></tr>${dirs}</table></div>`);
    const pc = m.patch_change;
    out.insertAdjacentHTML('beforeend', picture ? `<h5>Patch test</h5>` + (pc ? `<p>Change of B's prediction when A's activations replace B's here (0 = none): <b>${(+pc.mapped).toPrecision(3)}</b> with the fitted map, <b>${(+pc.identity).toPrecision(3)}</b> as they are.</p>` : '<p class="muted">not run for this layer.</p>')
      : P ? `<h5>Patch test</h5><p>Mapped A's subject-token state into B on a different-subject prompt: B answered with A's answer in <b>${P.mapped_pct.toFixed(1)}%</b> of ${data.metrics.patch.n_pairs} pairs with the fitted map vs <b>${P.identity_pct.toFixed(1)}%</b> with no map (P(answer) ${P.p_mapped.toFixed(3)} vs ${P.p_identity.toFixed(3)}). ${esc(data.metrics.patch_note || '')}</p>` : '<h5>Patch test</h5><p class="muted">not run for this layer.</p>');
    const cmp = el('div', 'rot-cmp'); cmp.innerHTML = `<h5>Compare two layers</h5><label>R<sub>l</sub>ᵀ R<sub>k</sub>, l = <select class="ca">${layers.map(x => `<option value="${x}">${esc(name(x))}</option>`).join('')}</select> k = <select class="cb">${layers.map((x, i) => `<option value="${x}" ${i === layers.length - 1 ? 'selected' : ''}>${esc(name(x))}</option>`).join('')}</select></label> <button type="button">Compare</button><div class="cres"></div>`;
    out.append(cmp);
    cmp.querySelector('button').onclick = async () => {
      const A = cmp.querySelector('.ca').value, B = cmp.querySelector('.cb').value, res = cmp.querySelector('.cres'); res.textContent = 'loading…';
      if (picture && unitOf(+A)?.ch_out !== unitOf(+B)?.ch_out) return void (res.textContent = 'These two layers differ in width: their rotations cannot be compared.');
      try {
        const c = await api(`/api/artifacts/${a.id}/rotation/compare?a=${A}&b=${B}&block=${selB.value}`);
        res.innerHTML = `<p>‖R<sub>${A}</sub>ᵀR<sub>${B}</sub> − I‖ = <b>${c.dist_identity.toFixed(3)}</b> (0 = the two layers rotate the same way; large = they rotate differently)</p>`;
        const [cd, cgo] = plot('cmp', [{type: 'heatmap', z: c.z, colorscale: 'RdBu', reversescale: true, zmid: 0, colorbar: {thickness: 10}}], {yaxis: {autorange: 'reversed', scaleanchor: 'x'}}, 300);
        res.append(cd); cgo();
      } catch (e) { res.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    };
  }
  const follow = () => {
    const r = store.state.rotSel;
    if (r?.id === a.id && layers.includes(r.layer) && +selL.value !== r.layer) { selL.value = r.layer; draw(); if (isBig()) { mat?.setLayer(r.layer); showSph(); } }
    if (r?.id === a.id && r.expand) { store.state.rotSel = {id: r.id, layer: r.layer}; if (!isBig()) bigBtn()?.click(); }
  };
  offSel = store.on('rotSel', () => { if (!sec.isConnected) return offSel(); follow(); });
  [selL, selK, selB].forEach(s => s.onchange = () => { if (s === selL) { store.set('rotSel', {id: a.id, layer: +selL.value}); if (isBig()) { mat?.setLayer(+selL.value); showSph(); } } draw(); });
  const r0 = store.state.rotSel; if (r0?.id === a.id && layers.includes(r0.layer)) selL.value = r0.layer;
  draw(); expanded();
  if (r0?.id === a.id && r0.expand) setTimeout(follow);         // opened by a click on a sphere in the scene: go straight to the expanded form
}

function buildArt(w, id) {
  const a = Object.values(st().artifacts).flat().find(x => x.id === id);
  if (!a) { setTitle(w, `Artifact #${id}`); w.body.innerHTML = '<p class="muted">Artifact not found (deleted, or the library has not loaded).</p>'; return; }
  setTitle(w, `#${a.id} ${a.name}`, `<span class="tag accent">${esc(a.type)}</span>`);
  const f = section(w, 'Facts');
  f.insertAdjacentHTML('beforeend', kv([['id', a.id], ['type', esc(a.type)], ['name', esc(a.name)], ['model', esc(a.model)],
    ['created', a.created ? esc(new Date(a.created * 1000).toLocaleString()) : undefined], ['path', `<code>${esc(a.path)}</code>`]]) +
    '<h5>Metadata</h5>' + kv(Object.entries(a.meta || {}).map(([k, v]) => [k, val(v)])));
  const bar = el('div', 'insp-actions'), dl = el('a', 'btn', 'Download'), rm = el('button', 'danger', 'Delete');
  dl.href = `/api/artifacts/${a.id}/download`; dl.setAttribute('download', '');
  rm.type = 'button';
  rm.onclick = async () => {
    if (!await confirmDialog(`Delete artifact #${a.id}?`, `${a.type} "${a.name}" is removed from disk. This cannot be undone.`, 'Delete')) return;
    try { await del(`/api/artifacts/${a.id}`); await loadArtifacts(); toast(`Artifact #${a.id} deleted`, 'ok'); closeWin(w); } catch (e) { toast(e.message, 'error'); }
  };
  bar.append(dl, rm);
  if (a.type === 'vae') { const solo = el('button', 'primary', 'Open on its own'); solo.type = 'button'; solo.onclick = () => openVae(a.id); bar.prepend(solo); }
  if (a.type === 'vae' && canPad(a.meta)) { const lp = el('button', '', 'Latent pad'); lp.type = 'button'; lp.onclick = () => openVae(a.id, {pad: true}); bar.prepend(lp); }
  const unitSet = ['trajectory', 'rotation'].includes(a.type) && hasUnits(st().structure);      // a UNet's 3D view draws no lines or tiles: the window does
  if (['transcoder', 'sae', 'vae', 'crosscoder', 'graph', 'trajectory', 'rotation'].includes(a.type) && !unitSet) {       // in the 3D scene or not (same as the library eye)
    const vis = el('button', '', ''); vis.type = 'button';
    const label = () => { if (!vis.isConnected && vis.dataset.done) return off(); vis.dataset.done = '1'; vis.textContent = store.isShown(a) ? 'Hide from scene' : 'Show in scene'; };
    const off = store.on('overlays', label);
    vis.onclick = () => { store.toggleShown(a.id); label(); };
    setTimeout(label); bar.prepend(vis);           // after the scene's own selection handler (selecting shows it)
  }
  f.append(bar);
  if (a.type === 'vae') f.append(el('p', 'muted', 'Latents of a VAE are not readable features. To find those, train an SAE.'));
  if (a.type === 'rotation') rotationDetail(w, a);
  if (a.type === 'trajectory' && modelSide() === 'picture') pictureSet(w, a);
  actions(w, ART_ACTIONS(a));
}

/** The paths of a saved set from a picture model (through the layers or the denoising steps), as 3D plots. */
async function pictureSet(w, a) {
  const sec = section(w, 'Paths'), set = await api(`/api/artifacts/${a.id}/trajectory`).catch(() => null);
  const plots = (set?.items || []).filter(i => i.data?.picture).map(({name, data: d}) => ({
    data: d.paths.map(p => { const color = d.colors[p.prompt % d.colors.length], [x, y, z] = [0, 1, 2].map(i => p.pcs.map(c => c[i]));
      return {type: 'scatter3d', mode: 'lines+markers', name: d.prompts[p.prompt] + (p.stack ? ' [stack]' : ''), x, y, z, text: d.ticks,
        line: {color, width: 4, ...(p.stack ? {dash: 'dash'} : {})}, marker: {size: 3, color}}; }),
    layout: {title: {text: `${name}: ${d.ticks[0]} to ${d.ticks.at(-1)}`, font: {size: 13}}, height: 340, margin: {l: 0, r: 0, t: 40, b: 0}, showlegend: true, legend: {orientation: 'h'}},
  }));
  if (!plots.length) return sec.remove();
  renderResult({plots}, sec.appendChild(el('div')));
}

// ---- runs

async function pollJob(id, onJob) {
  for (;;) {
    const j = await api(`/api/jobs/${id}`); onJob(j);
    if (j.status !== 'running') { const run = await api(`/api/runs/${j.run_id}`); return run.result || {}; }
    await new Promise(ok => setTimeout(ok, 800));
  }
}

async function buildRun(w, id, live) {
  setTitle(w, `Run #${id}`);
  w.body.innerHTML = '<p class="muted">loading…</p>';
  const r = await api(`/api/runs/${id}`);
  if (!live()) return;
  setTitle(w, `Run #${id} · ${r.tool}`);
  w.body.replaceChildren();
  const f = section(w, 'Facts');
  f.insertAdjacentHTML('beforeend', kv([['tool', esc(r.tool)], ['status', `<span class="tag ${r.status === 'done' ? 'ok' : ''}">${esc(r.status)}</span>`], ['model', esc(r.model)],
    ['seconds', r.seconds === undefined ? undefined : (+r.seconds).toFixed(1)], ['summary', esc(r.summary)]]) +
    `<details open><summary>inputs</summary><pre class="rx-text">${esc(JSON.stringify(r.inputs, null, 1))}</pre></details>
     <details><summary>stack at run time (${r.stack?.length || 0})</summary><pre class="rx-text">${esc(JSON.stringify(r.stack, null, 1))}</pre></details>`);
  const bar = el('div', 'insp-actions'), rep = el('button', '', 'Replay (same inputs, current stack)'), opn = el('button', '', 'Open in tool');
  rep.type = opn.type = 'button';
  opn.onclick = () => store.emit('openTool', {name: r.tool, inputs: r.inputs, note: `Inputs copied from run #${id}.`});
  bar.append(rep, opn); f.append(bar);
  const drawable = r.status === 'done' && (((r.tool === 'layer_trajectory_3d' || r.tool === 'patch_trajectory') && r.result?.data?.paths) || (r.tool === 'logit_lens' && r.result?.data?.last_top));
  if (drawable) {      // draw / hide its lines above the layers in the 3D view (the scene's overlay list is the other control for this)
    const tr = el('button', '', ''), sv = el('button', '', 'Save as trajectory set'); tr.type = sv.type = 'button';
    const lab = () => { if (!tr.isConnected) return off(); tr.textContent = store.overlayOf('run', +id) ? 'Hide from 3D view' : 'Show in 3D view (above the layers)'; };
    const off = store.on('overlays', lab);
    tr.onclick = () => store.overlayToggle('run', +id); lab(); if (!hasUnits(st().structure)) bar.append(tr);
    sv.title = "Copy this run's lines into a saved trajectory artifact so they survive run-log cleanup";
    sv.onclick = async () => { sv.disabled = true; try { await store.saveTrajectorySet([+id]); } catch (e) { toast(e.message, 'error'); } finally { sv.disabled = false; } };
    bar.append(sv);
  }
  const out = section(w, 'Result').appendChild(el('div'));
  renderResult({run_id: r.id, tool: r.tool, ...(r.result || {})}, out);
  rep.onclick = async () => {
    rep.disabled = true; out.innerHTML = '<p class="muted">replaying…</p>';
    try {
      const res = await post(`/api/runs/${id}/replay`);
      const result = res.job ? await pollJob(res.job, j => showJob(out, j)) : res;
      renderResult(result, out);
    } catch (e) { out.innerHTML = `<p class="err">${esc(e.message)}</p>`; } finally { rep.disabled = false; poll(); }
  };
}

async function buildDiff(w, key, live) {
  const [, a, b] = key.split(':');
  setTitle(w, `Diff #${a} vs #${b}`);
  w.body.innerHTML = '<p class="muted">loading…</p>';
  const [ra, rb] = await Promise.all([api(`/api/runs/${a}`), api(`/api/runs/${b}`)]);
  if (!live()) return;
  w.body.replaceChildren();
  const keys = [...new Set([...Object.keys(ra.inputs), ...Object.keys(rb.inputs)])];
  const same = k => JSON.stringify(ra.inputs[k]) === JSON.stringify(rb.inputs[k]);
  const row = k => `<tr class="${same(k) ? '' : 'changed'}"><th>${esc(k)}${same(k) ? '' : ' <span class="tag modified">changed</span>'}</th><td>${val(ra.inputs[k])}</td><td>${val(rb.inputs[k])}</td></tr>`;
  const f = section(w, 'Inputs');
  f.innerHTML += `<div class="rx-scroll"><table class="insp-kv insp-diff"><tr><th></th><th>#${ra.id} ${esc(ra.tool)}</th><th>#${rb.id} ${esc(rb.tool)}</th></tr>
    ${keys.map(row).join('') || '<tr><td colspan="3">no inputs</td></tr>'}
    <tr><th>stack</th><td>${ra.stack?.length || 0} edit(s)</td><td>${rb.stack?.length || 0} edit(s)</td></tr>
    <tr><th>summary</th><td>${esc(ra.summary)}</td><td>${esc(rb.summary)}</td></tr></table></div>`;
  const two = section(w, 'Results').appendChild(el('div', 'insp-two'));
  for (const r of [ra, rb]) { const c = two.appendChild(el('div')); c.append(el('h5', '', `#${r.id}`)); const o = c.appendChild(el('div')); renderResult(r.result || {}, o); }
}

// ---- guide / learning

function buildLearning(w) {
  setTitle(w, 'Learn: do a lesson step by step');
  buildLearnPanel(w.body);
}

function buildLesson(w, id) {
  const l = (st().help.lessons || []).find(x => x.id === id);
  if (!l) { setTitle(w, `Lesson ${id}`); w.body.innerHTML = '<p class="err">Lesson not found.</p>'; return; }
  setTitle(w, l.title);
  const back = el('button', 'link', '← all lessons'); back.type = 'button'; back.onclick = () => store.select('learning');
  w.body.append(back, el('p', 'faint', esc(l.time || '')), lessonButtons(l.id), el('div', '', md(l.intro)));
  l.steps.forEach((s, i) => {
    const d = el('div', 'insp-step', `<h5>Step ${i + 1}: ${esc(s.title)} <span class="faint">(tool <code>${esc(s.tool)}</code>)</span></h5><p>${esc(s.why || '')}</p>
      <details><summary>inputs</summary><pre class="rx-text">${esc(JSON.stringify(s.inputs, null, 1))}</pre></details>
      <p><b>Look for:</b> ${esc(s.look_for || '')}</p>${s.fields ? `<details><summary>why these values</summary><table class="insp-kv">${Object.entries(s.fields).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join('')}</table></details>` : ''}`);
    const b = el('button', 'primary', 'Open with these inputs'); b.type = 'button';
    b.onclick = () => store.emit('openTool', {name: s.tool, inputs: s.inputs, note: `Filled from lesson "${l.title}", step ${i + 1}. Check the values, then press Run.`});
    d.append(b); w.body.append(d);
  });
  w.body.append(el('h4', '', 'Takeaways'), el('div', '', md(l.takeaways || '')));
}

// ---------------------------------------------------------------- init

export function initInspector(container) {
  root = container;
  store.on('selection', id => { if (id) open(id); });
  store.on('openTool', ({name, inputs, note}) => open(`tool:${name}`, {inputs, note}));
  let wasUnits = false;
  let wasFile = '';                                                          // 'source|part' of the view-only file shown last
  store.on('structure', st => {
    const isFile = st?.kind === 'file' ? `${st.model?.source}|${st.part}` : '';
    if (isFile !== wasFile) {                                                // to, from or between files: block windows and tools of the other kind go
      for (const w of wins.filter(w => /^(mod|resid|embed|unembed|final_norm|vis|vproj):?/.test(w.key) || (w.key?.startsWith('tool:') && !kindOk(store.state.tools[w.key.slice(5)])))) closeWin(w);
      wasFile = isFile;
      wins.filter(w => w.key === 'model').forEach(build);
    }
    if (wasUnits !== (hasUnits(st) && st.kind)) for (const w of wins.filter(w => /^(mod|resid):\d+/.test(w.key))) closeWin(w);      // text layers, UNet units and image VAE blocks share ids
    wasUnits = hasUnits(st) && st.kind;
    wins.filter(w => w.key?.startsWith('part:')).forEach(closeWin);            // the parts of the model before
    if (st?.kind !== 'image_vae') wins.filter(w => w.key?.startsWith('latent:')).forEach(closeWin);
    const nVis = st?.vision?.n_layers | 0, nL = st?.layers?.length | 0;
    for (const w of wins.filter(w => /^(vis|vproj)/.test(w.key) && !nVis)) closeWin(w);                      // the new model has no vision encoder: its vision windows have nothing to show
    for (const w of wins.filter(w => /^(mod|resid):\d+/.test(w.key) && +w.key.split(':')[1] >= nL)) closeWin(w);     // a layer the new model does not have
    wins.filter(w => /^(mod|resid|embed|unembed|final_norm|vis|vproj)/.test(w.key)).forEach(build);
  });
  store.on('stack', () => wins.forEach(w => w.key?.startsWith('iv:') && w.refresh?.()));
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || e.defaultPrevented || !focused || document.querySelector('.dialog-back')) return;
    const a = document.activeElement;
    if (a && a !== document.body && !focused.el.contains(a)) return;
    e.preventDefault(); closeWin(focused);
  });
}
