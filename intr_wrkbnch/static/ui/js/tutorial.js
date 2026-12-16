// Tutorial (automatic replay with a fake cursor, typed inputs, field bubbles and cached runs) and Learn (interactive
// spotlight coach marks that wait for the user's real clicks). Both play the lessons served by /api/help (intr_wrkbnch/lessons.py).
// Targets are found through data-tour attributes (render.js, inspector.js, panels.js, index.html), never fragile selectors.
// Tutorial NEVER submits a run: a shield blocks the mouse and Ctrl+Enter is swallowed while it plays.
import {api} from './api.js';
import {store, poll, loadArtifacts} from './store.js';
import {$, esc, toast} from './ui.js';
import {md} from './render.js';

const q = (s, r = document) => r.querySelector(s);
const sleep = ms => new Promise(ok => setTimeout(ok, ms));
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const lessonsNow = () => store.state.help.lessons || [];
const toolTitle = n => store.state.tools[n]?.title || n;
const mk = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const valText = v => v === null || v === undefined ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v);
const CANCEL = Symbol('cancel');

const played = new Set();            // lesson ids whose Tutorial has finished (button then says Replay)
let active = null;                   // the running player ({kind, stop()})
const idMap = {};                    // Learn session: 'vector:3' (our run) -> id of the artifact the user's own run made

// ---------------------------------------------------------------- finding things
const T = {
  row: n => q(`[data-tour="tool:${n}"]`),
  win: n => q(`.insp[data-key="tool:${n}"]`),
  form: n => q(`.insp[data-key="tool:${n}"] form.tf`),
  fieldRow: (n, f) => q(`.insp[data-key="tool:${n}"] [data-tour="field:${f}"]`),
  ctrl: (n, f) => T.form(n)?.elements.namedItem(f) || null,
  run: n => q(`.insp[data-key="tool:${n}"] [data-tour="run"]`),
  out: n => q(`.insp[data-key="tool:${n}"] [data-tour="result"]`),
};

/** Make the tool's row in the library visible (expand the rail, clear the filter, open the Tools section, scroll). */
function showLibraryRow(name) {
  if ($('app').classList.contains('right-collapsed')) $('toggle-right').click();
  const f = $('lib-filter');
  if (f && f.value) { f.value = ''; f.dispatchEvent(new Event('input', {bubbles: true})); }
  let row = T.row(name);
  if (!row) { q('[data-tour="sec:tools"]')?.click(); row = T.row(name); }
  row?.scrollIntoView({block: 'center'});
  return row;
}

function sameVal(ctrl, want) {
  if (ctrl.type === 'checkbox') return ctrl.checked === !!want;
  const a = String(ctrl.value).trim().replace(/\r\n/g, '\n'), b = valText(want).trim();
  if (a === b) return true;
  const na = Number(a), nb = Number(b);
  return a !== '' && b !== '' && Number.isFinite(na) && na === nb;
}

function setCtrl(ctrl, v) {
  if (ctrl.type === 'checkbox') ctrl.checked = !!v; else ctrl.value = valText(v);
  ctrl.dispatchEvent(new Event('input', {bubbles: true}));
  ctrl.dispatchEvent(new Event('change', {bubbles: true}));
}

/** Put node next to rect (never over `avoid` when it can help): tries the sides in order, then clamps into the viewport. */
function placeNear(node, rect, sides = ['right', 'left', 'below', 'above'], gap = 12) {
  const w = node.offsetWidth, h = node.offsetHeight, vw = innerWidth, vh = innerHeight;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  const cand = {
    right: [rect.right + gap, rect.top, rect.right + gap + w <= vw - 4],
    left: [rect.left - gap - w, rect.top, rect.left - gap - w >= 4],
    below: [rect.left, rect.bottom + gap, rect.bottom + gap + h <= vh - 4],
    above: [rect.left, rect.top - gap - h, rect.top - gap - h >= 4],
  };
  const pick = sides.map(s => cand[s]).find(c => c[2]) || cand[sides[0]];
  node.style.left = clamp(pick[0], 4, Math.max(4, vw - w - 4)) + 'px';
  node.style.top = clamp(pick[1], 4, Math.max(4, vh - h - 4)) + 'px';
}

function stopActive() { if (active) active.stop(); }

// ---------------------------------------------------------------- lesson lists (called from inspector.js)
const cachedCount = l => l.steps.filter(s => s.cached_run != null).length;

export function buildTutorialPanel(body) {
  body.innerHTML = `<p class="muted">A Tutorial replays a lesson for you: a pointer opens each tool, types every value (a bubble beside the field says
    why that value) and then shows the result of an earlier recorded run. Nothing is run. To try it yourself with spotlights, use <b>Learn</b>.</p>`;
  const ls = lessonsNow();
  if (!ls.length) body.append(mk('p', 'muted', 'No lessons available.'));
  for (const l of ls) {
    const row = mk('div', 'tour-lesson', `<div class="tour-lesson-t"><b>${esc(l.title)}</b>
      <span class="faint">${esc(l.time || '')} · ${l.steps.length} steps · ${cachedCount(l)} with a recorded run</span></div>`);
    const b = mk('button', 'primary', played.has(l.id) ? 'Replay' : 'Play'); b.type = 'button';
    b.setAttribute('aria-label', `${b.textContent} tutorial: ${l.title}`);
    b.onclick = () => startTutorial(l.id, b);
    row.append(b); body.append(row);
  }
  const ref = mk('button', 'link', 'Reference: written guide'); ref.type = 'button'; ref.onclick = () => store.select('guide');
  body.append(mk('h5', '', 'Reference'), ref);
}

export function buildLearnPanel(body) {
  body.innerHTML = `<p class="muted">Learn walks you through a lesson on the real workbench: the page dims except what to click, a popup says what to enter and why,
    and it waits for you. Your runs are real. Ids such as <code>stack:30</code> come from our runs; if you make the earlier step yourself, Learn swaps in the id your run printed.</p>`;
  const ls = lessonsNow();
  if (!ls.length) body.append(mk('p', 'muted', 'No lessons available.'));
  for (const l of ls) {
    const row = mk('div', 'tour-lesson', `<div class="tour-lesson-t"><b>${esc(l.title)}</b> <span class="faint">${esc(l.time || '')} · ${l.steps.length} steps</span></div>`);
    const go = mk('button', 'primary', 'Start'); go.type = 'button'; go.setAttribute('aria-label', `Start learning: ${l.title}`);
    go.onclick = () => startLearn(l.id, go);
    const rd = mk('button', '', 'Read'); rd.type = 'button'; rd.title = 'Read the lesson text and every step with its inputs';
    rd.onclick = () => store.select(`lesson:${l.id}`);
    row.append(go, rd); body.append(row);
  }
}

/** Buttons for the top of the lesson page. */
export function lessonButtons(id) {
  const box = mk('div', 'tour-lesson-btns');
  const t = mk('button', '', 'Play tutorial'), l = mk('button', 'primary', 'Learn: start');
  t.type = l.type = 'button';
  t.onclick = () => startTutorial(id, t); l.onclick = () => startLearn(id, l);
  box.append(t, l); return box;
}

// ================================================================ TUTORIAL (automatic replay)
function startTutorial(lessonId, opener) {
  const lesson = lessonsNow().find(l => l.id === lessonId);
  if (!lesson) return toast('Lesson not found', 'error');
  stopActive();
  const steps = lesson.steps, opened = opener || document.activeElement;
  const R = {kind: 'tutorial', gen: 0, i: 0, paused: false, speed: 1, stopped: false, ended: false};

  const shield = mk('div', 'tour-shield');
  const cursor = mk('div', 'tour-cursor', '<svg width="22" height="26" viewBox="0 0 22 26" aria-hidden="true"><path d="M2 1l16 12-7 1.5L8 22z" fill="#fff" stroke="#0b0f17" stroke-width="1.6" stroke-linejoin="round"/></svg>');
  const bubble = mk('div', 'tour-bubble'); bubble.setAttribute('role', 'status'); bubble.setAttribute('aria-live', 'polite'); bubble.hidden = true;
  const bar = mk('div', 'tour-bar'); bar.setAttribute('role', 'region'); bar.setAttribute('aria-label', 'Tutorial player');
  bar.innerHTML = `<div class="tour-cap" aria-live="polite"></div><div class="tour-ctl">
    <button type="button" data-a="prev" aria-label="Previous step">&laquo; Prev</button><button type="button" data-a="pause" aria-pressed="false">Pause</button>
    <button type="button" data-a="next" aria-label="Next step">Next &raquo;</button><button type="button" data-a="speed" aria-label="Speed">1x</button>
    <button type="button" data-a="stop" class="danger">Stop (Esc)</button></div>`;
  const cap = q('.tour-cap', bar);
  document.body.append(shield, cursor, bubble, bar);
  cursor.style.transform = `translate(${innerWidth / 2}px, ${innerHeight * 0.6}px)`;
  let hlEl = null, cx = innerWidth / 2, cy = innerHeight * 0.6;

  const setDur = () => document.documentElement.style.setProperty('--tour-dur', reduced() ? '0ms' : `${Math.round(650 / R.speed)}ms`);
  setDur();
  const caption = (title, lines) => { cap.innerHTML = `<div class="tour-cap-t">${esc(title)}</div>${lines.filter(Boolean).map(x => `<div class="tour-cap-l">${x}</div>`).join('')}`; };
  const hl = e => { hlEl?.classList.remove('tour-hl'); hlEl = e || null; hlEl?.classList.add('tour-hl'); };
  const hideBubble = () => { bubble.hidden = true; };
  const showBubble = (rowEl, name, value, text) => {
    bubble.innerHTML = `<div class="tour-bubble-h"><code>${esc(name)}</code> = <code>${esc(valText(value))}</code></div><div>${esc(text || 'No explanation written for this field yet.')}</div>`;
    bubble.hidden = false;
    const win = rowEl.closest('.insp')?.getBoundingClientRect(), rr = rowEl.getBoundingClientRect();
    placeNear(bubble, win ? {left: win.left, right: win.right, top: rr.top, bottom: rr.bottom} : rr, ['left', 'right', 'below', 'above']);
    dodge(bubble.getBoundingClientRect(), rr);
  };
  // the caption bar never sits on the bubble or the field being typed: bottom, else top, else bottom-left / top-left
  const hit = (a, b, m = 8) => a.left < b.right + m && b.left < a.right + m && a.top < b.bottom + m && b.top < a.bottom + m;
  const dodge = (...rects) => {
    const sc = document.querySelector('.scene')?.getBoundingClientRect();
    for (const pos of ['', 'bl', 'tl', 'top']) {         // bottom centre, then the 3D view's own corners (nothing to read there)
      bar.className = 'tour-bar' + (pos ? ' at-' + pos : '');
      bar.style.left = pos === 'bl' || pos === 'tl' ? `${(sc?.left ?? 0) + 12}px` : '';
      const br = bar.getBoundingClientRect();
      if (!rects.some(r => hit(br, r))) return;
    }
    bar.className = 'tour-bar at-top';
  };

  async function wait(ms, my) {
    let t = 0;
    while (t < ms) {
      await sleep(40);
      if (my !== R.gen || R.stopped) throw CANCEL;
      if (!R.paused) t += 40 * R.speed;
    }
  }
  async function moveTo(elm, my, inside = false) {
    if (!elm) return;
    const r = elm.getBoundingClientRect();
    cx = inside ? r.left + Math.min(40, r.width / 2) : r.left + r.width / 2; cy = r.top + r.height / 2;
    cursor.style.transform = `translate(${cx}px, ${cy}px)`;
    hl(elm);
    await wait(reduced() ? 80 : 650 + 150, my);
  }
  async function click(my) {
    const rp = mk('div', 'tour-ripple'); rp.style.left = cx + 'px'; rp.style.top = cy + 'px'; document.body.append(rp);
    cursor.classList.add('press'); setTimeout(() => { rp.remove(); }, 600);
    try { await wait(220, my); } finally { cursor.classList.remove('press'); }
  }
  async function typeInto(ctrl, value, my) {
    if (ctrl.type === 'checkbox' || ctrl.tagName === 'SELECT') { await wait(350, my); setCtrl(ctrl, value); return; }
    const text = valText(value);
    ctrl.value = '';
    const per = reduced() ? 0 : Math.min(45, 2200 / Math.max(1, text.length));
    for (let k = 1; k <= text.length; k++) {
      ctrl.value = text.slice(0, k);
      ctrl.dispatchEvent(new Event('input', {bubbles: true}));
      if (per) await wait(per, my);
    }
    setCtrl(ctrl, text);
  }

  async function playStep(i, my) {
    const s = steps[i], tool = s.tool, head = `Step ${i + 1} of ${steps.length}: ${s.title}`;
    const base = [s.why && `<b>Why:</b> ${esc(s.why)}`, s.look_for && `<b>Look for:</b> ${esc(s.look_for)}`];
    caption(head, [`Opening <b>${esc(toolTitle(tool))}</b>…`, ...base]);
    if (!store.state.tools[tool]) { caption(head, [`Tool ${esc(tool)} is not loaded on the server, skipping.`]); await wait(2200, my); return; }
    const row = showLibraryRow(tool);
    await wait(150, my);
    if (row) { await moveTo(T.row(tool) || row, my); await click(my); }
    store.select(`tool:${tool}`);
    store.emit('openTool', {name: tool, inputs: {}, note: `Tutorial: ${lesson.title}, step ${i + 1}. Nothing is run in Tutorial mode.`});
    await wait(300, my);
    const form = T.form(tool);
    if (!form) { caption(head, ['The tool form did not open.']); await wait(2200, my); return; }
    await form.ready;
    caption(head, ['Typing the inputs. The bubble says why each value is chosen.', ...base]);
    for (const [name, value] of Object.entries(s.inputs)) {
      const ctrl = form.elements.namedItem(name), rowEl = T.fieldRow(tool, name);
      if (!ctrl || !rowEl) continue;
      rowEl.scrollIntoView({block: 'nearest'});
      await wait(120, my);
      await moveTo(ctrl, my, true);
      showBubble(rowEl, name, value, s.fields?.[name]);
      await click(my);
      await typeInto(ctrl, value, my);
      await wait(Math.max(1500, 800 + (s.fields?.[name]?.length || 0) * 30), my);
    }
    hideBubble();
    const btn = T.run(tool);
    caption(head, ['The Run button is <b>not</b> pressed in Tutorial mode.', ...base]);
    if (btn) { btn.scrollIntoView({block: 'nearest'}); await moveTo(btn, my); await wait(600, my); }
    if (s.cached_run != null) {
      caption(head, [`Cached result from run #${s.cached_run} (recorded earlier).`, ...base]);
      hl(null); store.select(`run:${s.cached_run}`);
      await wait(Math.max(5000, 2500 + ((s.look_for || '').length + (s.why || '').length) * 25), my);
    } else {
      caption(head, ['No recorded run for this step — run it yourself in Learn mode.', ...base]);
      hl(null);
      await wait(4000, my);
    }
  }

  async function showEnd(my) {
    hl(null); hideBubble(); R.ended = true;
    played.add(lesson.id);
    cap.innerHTML = `<div class="tour-cap-t">Done: ${esc(lesson.title)}</div><div class="tour-cap-l"><b>Takeaways</b></div>${md(lesson.takeaways || '')}
      <div class="tour-cap-l"><button type="button" data-a="replay" class="primary">Replay</button></div>`;
    for (;;) { await sleep(100); if (my !== R.gen || R.stopped) throw CANCEL; }
  }

  async function mainLoop() {
    while (!R.stopped) {
      const my = R.gen;
      try {
        R.ended = false;
        if (R.i >= steps.length) await showEnd(my);
        else { await playStep(R.i, my); if (my === R.gen) R.i++; }
      } catch (e) { if (e !== CANCEL) { console.error(e); toast(`Tutorial error: ${e.message}`, 'error'); stop(); return; } }
    }
  }
  const jump = i => { R.i = Math.max(0, Math.min(steps.length, i)); R.gen++; hideBubble(); };

  function stop() {
    if (R.stopped) return;
    R.stopped = true; R.gen++;
    document.removeEventListener('keydown', onKey, true);
    [shield, cursor, bubble, bar].forEach(n => n.remove());
    hl(null); document.querySelectorAll('.tour-ripple').forEach(n => n.remove());
    if (active === R) active = null;
    if (opened?.isConnected) opened.focus?.();
  }
  R.stop = stop;
  function onKey(e) {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); stop(); }
    else if (e.key === 'Enter' && e.ctrlKey) { e.preventDefault(); e.stopPropagation(); }      // never run anything from here
  }
  document.addEventListener('keydown', onKey, true);
  bar.addEventListener('click', e => {
    const a = e.target.closest('[data-a]')?.dataset.a;
    if (a === 'stop') stop();
    else if (a === 'pause') { R.paused = !R.paused; e.target.textContent = R.paused ? 'Resume' : 'Pause'; e.target.setAttribute('aria-pressed', String(R.paused)); }
    else if (a === 'prev') jump(R.ended ? steps.length - 1 : R.i - 1);
    else if (a === 'next') jump(R.i + 1);
    else if (a === 'replay') jump(0);
    else if (a === 'speed') { R.speed = R.speed === 1 ? 2 : 1; e.target.textContent = `${R.speed}x`; setDur(); }
  });
  active = R;
  q('[data-a="pause"]', bar).focus();
  mainLoop();
}

// ================================================================ LEARN (interactive coach marks)
const ID_TYPES = 'vector|stack|lora|sae|crosscoder|transcoder|acts|graph|clt|snapshot|moe_patch';
const ID_FIELDS = {stack: 'stack', crosscoder: 'crosscoder', lora: 'lora', loras: 'lora', clt: 'clt', sae: 'sae', acts: 'acts', artifact: 'moe_patch'};

function producedKeys() {
  const s = new Set();
  for (const l of lessonsNow()) for (const st of l.steps) if (st.produces) s.add(`${st.produces.type}:${st.produces.id}`);
  return s;
}

/** Inputs of a step with ids from our runs replaced by the ids this session's own runs produced; notes explain each. */
function resolveInputs(step) {
  const notes = {}, warn = {}, all = new Set(Object.values(store.state.artifacts).flat().map(a => a.id)), made = producedKeys();
  const add = (map, k, t) => { (map[k] ??= []).push(t); };
  const one = (k, type, n) => {
    const key = `${type}:${n}`;
    if (idMap[key] !== undefined) { add(notes, k, `#${idMap[key]} from your own run replaces #${n} from our runs.`); return idMap[key]; }
    if (!all.has(+n)) add(warn, k, `#${n} is an id from our runs and does not exist in your library. Use the id your own run printed.`);
    else if (made.has(key)) add(warn, k, `#${n} is from our runs; it exists here but may not be the object you made. Use the id your own run printed if you made one.`);
    return n;
  };
  const out = {};
  for (const [k, v] of Object.entries(step.inputs)) {
    if (typeof v === 'string' && ID_FIELDS[k] === 'lora' && /^[\d,\s]+$/.test(v)) out[k] = v.split(',').map(x => x.trim()).filter(Boolean).map(n => one(k, 'lora', n)).join(',');
    else if (typeof v === 'string') out[k] = v.replace(new RegExp(`\\b(${ID_TYPES}):(\\d+)\\b`, 'g'), (m, t, n) => `${t}:${one(k, t, n)}`);
    else if (typeof v === 'number' && ID_FIELDS[k]) out[k] = Number(one(k, ID_FIELDS[k], v));
    else out[k] = v;
  }
  return {inputs: out, notes, warn};
}

async function recordProduced(step, runId) {
  if (!step.produces) return;
  try {
    await loadArtifacts();
    const run = await api(`/api/runs/${runId}`);
    const all = Object.values(store.state.artifacts).flat();
    const made = (run.result?.artifacts || []).map(Number).find(id => all.find(a => a.id === id)?.type === step.produces.type);
    if (made !== undefined) idMap[`${step.produces.type}:${step.produces.id}`] = made;
  } catch (e) { console.warn('recordProduced', e); }
}

function startLearn(lessonId, opener) {
  const lesson = lessonsNow().find(l => l.id === lessonId);
  if (!lesson) return toast('Lesson not found', 'error');
  stopActive();
  const steps = lesson.steps, opened = opener || document.activeElement;
  const plan = [];
  steps.forEach((s, i) => {
    plan.push({i, ph: 'open'});
    Object.keys(s.inputs).forEach(name => plan.push({i, ph: 'field', name}));
    plan.push({i, ph: 'run'}, {i, ph: 'result'});
  });
  const L = {kind: 'learn', p: -1, stopped: false, res: {}, runIds: {}, ticks: 0};

  const spot = mk('div', 'tour-spot'); spot.hidden = true;
  const pop = mk('div', 'tour-pop'); pop.setAttribute('role', 'dialog'); pop.setAttribute('aria-label', `Learn: ${lesson.title}`);
  pop.innerHTML = `<div class="tour-pop-head"><span class="tour-pop-step faint"></span><button type="button" class="link" data-a="exit">Exit (Esc)</button></div>
    <h4 class="tour-pop-title"></h4><div class="tour-pop-body" aria-live="polite"></div><div class="tour-pop-foot"></div>`;
  document.body.append(spot, pop);
  const stepEl = q('.tour-pop-step', pop), titleEl = q('.tour-pop-title', pop), bodyEl = q('.tour-pop-body', pop), foot = q('.tour-pop-foot', pop);

  const resFor = i => (L.res[i] ??= resolveInputs(steps[i]));
  let lastKey = '';

  function render(title, html, buttons) {
    const ph = plan[L.p];
    stepEl.textContent = ph ? `Step ${ph.i + 1} of ${steps.length}` : lesson.title;
    titleEl.textContent = title;
    const key = title + html + buttons.map(b => b.label).join('|');
    if (key !== lastKey) {            // do not rebuild when nothing changed (keeps focus on the popup buttons)
      lastKey = key; bodyEl.innerHTML = html; foot.replaceChildren();
      for (const b of buttons) {
        const e = mk('button', b.cls || '', esc(b.label)); e.type = 'button'; e.disabled = !!b.disabled; e.onclick = b.fn; foot.append(e);
      }
    }
  }
  const back = () => ({label: 'Back', fn: () => go(L.p - 1), disabled: L.p <= 0});
  const warnHtml = k => {
    const r = resFor(plan[L.p].i);
    return [...(r.notes[k] || []).map(t => `<p class="tour-note">${esc(t)}</p>`), ...(r.warn[k] || []).map(t => `<p class="tour-warn">${esc(t)}</p>`)].join('');
  };

  function enter() {
    const ph = plan[L.p], s = steps[ph.i], tool = s.tool;
    L.eqSince = 0; L.armed = false; L.clicked = false; L.opened = false; L.error = '';
    if (ph.ph === 'open') { resFor(ph.i); L.res[ph.i] = resolveInputs(s); showLibraryRow(tool); }
    if (ph.ph === 'run') {
      L.baseRun = Math.max(0, ...store.state.runs.map(r => r.id));
      L.baseJobs = new Set(store.state.jobs.map(j => j.id));
    }
    if (ph.ph === 'field') {
      const c = T.ctrl(tool, ph.name), want = resFor(ph.i).inputs[ph.name];
      L.armed = !(c && sameVal(c, want));
      c?.closest('[data-tour]')?.scrollIntoView({block: 'nearest'});
    }
    if (ph.ph === 'run') T.run(tool)?.scrollIntoView({block: 'nearest'});
    paint();
  }

  /** Popup text + buttons for the current phase (called on every phase change and whenever something it shows changes). */
  function paint() {
    const ph = plan[L.p];
    if (!ph) return;
    const s = steps[ph.i], tool = s.tool, name = toolTitle(tool), r = resFor(ph.i), formGone = ph.ph !== 'open' && ph.ph !== 'result' && !T.win(tool);
    if (formGone) {
      return render(`Open ${name} again`, `<p>The tool form was closed. Click <b>${esc(name)}</b> in the Tools list to bring it back.</p>`,
        [back(), {label: 'Open it for me', cls: 'primary', fn: () => openTool(tool)}]);
    }
    if (ph.ph === 'open') {
      return render(`Open ${name}`, `<p>Click <b>${esc(name)}</b> in the Tools list to open its form.</p><p>${esc(s.why || '')}</p>`,
        [back(), {label: 'Open it for me', fn: () => openTool(tool)}, {label: 'Next', cls: 'primary', fn: () => go(L.p + 1), disabled: !T.form(tool)}]);
    }
    if (ph.ph === 'field') {
      const want = r.inputs[ph.name], c = T.ctrl(tool, ph.name), isBool = typeof want === 'boolean';
      const already = c && sameVal(c, want) && !L.armed;
      const what = isBool ? `<b>${want ? 'Tick' : 'Untick'}</b> <code>${esc(ph.name)}</code>` : `Set <code>${esc(ph.name)}</code> to <code class="tour-val">${esc(valText(want))}</code>`;
      return render(`${ph.name}`, `<p>${what}.${already ? ' It already has this value; press Next.' : ''}</p><p>${esc(s.fields?.[ph.name] || 'No explanation written for this field yet.')}</p>${warnHtml(ph.name)}`,
        [back(), {label: 'Fill it for me', fn: () => { const cc = T.ctrl(tool, ph.name); if (cc) setCtrl(cc, want); }},
         {label: 'Next', cls: 'primary', fn: () => go(L.p + 1)}]);
    }
    if (ph.ph === 'run') {
      const long = store.state.tools[tool]?.long;
      const st = L.status ? `<p><b>${esc(L.status)}</b></p>` : '';
      return render(L.error ? 'Run failed' : 'Run it', `${L.error ? `<p class="tour-warn">${esc(L.error)}</p><p>Fix the inputs and press Run again.</p>` : `<p>Press <b>Run</b>. This is a real run.${long ? ' It runs as a background job: watch Jobs in the left panel.' : ''}</p>`}${st}`,
        [back(), {label: 'Skip run', fn: () => go(plan.findIndex((x, k) => k > L.p && x.ph === 'open') >= 0 ? plan.findIndex((x, k) => k > L.p && x.ph === 'open') : plan.length)}]);
    }
    const last = ph.i === steps.length - 1;
    return render('Result', `<p>Done${L.runIds[ph.i] ? `: run #${L.runIds[ph.i]}` : ''}.</p><p><b>Look for:</b> ${esc(s.look_for || '')}</p>`,
      [back(), {label: last ? 'Finish' : 'Next step', cls: 'primary', fn: () => go(L.p + 1)}]);
  }

  function openTool(tool) { store.select(`tool:${tool}`); store.emit('openTool', {name: tool, inputs: {}, note: `Learn: ${lesson.title}. Enter the values the popup asks for, then press Run.`}); L.opened = true; }

  function go(p) {
    if (L.stopped) return;
    if (p >= plan.length) return finish();
    L.p = Math.max(0, p); lastKey = ''; L.status = '';
    enter();
  }

  function finish() {
    L.p = plan.length; lastKey = '';
    stepEl.textContent = lesson.title; titleEl.textContent = 'Lesson complete';
    bodyEl.innerHTML = `<p><b>Takeaways</b></p>${md(lesson.takeaways || '')}`;
    foot.replaceChildren(); const b = mk('button', 'primary', 'Done'); b.type = 'button'; b.onclick = stop; foot.append(b); b.focus();
    lastKey = 'finish';
  }

  // what to highlight / where to put the popup, re-evaluated every frame (rows re-render, windows move, results arrive)
  function targets() {
    const ph = plan[L.p];
    if (!ph) return null;
    const tool = steps[ph.i].tool, win = T.win(tool);
    if (ph.ph === 'open') return {hl: T.row(tool), anchor: T.row(tool), sides: ['left', 'right', 'below', 'above']};
    if (!win) return {hl: T.row(tool), anchor: T.row(tool), sides: ['left', 'right', 'below', 'above']};
    if (ph.ph === 'field') return {hl: T.fieldRow(tool, ph.name), anchor: win, sides: ['left', 'right', 'below', 'above']};
    if (ph.ph === 'run') return {hl: L.clicked ? T.out(tool) : T.run(tool), anchor: win, sides: ['left', 'right', 'below', 'above']};
    return {hl: T.out(tool), anchor: win, sides: ['left', 'right', 'below', 'above']};
  }
  let raf = 0;
  function frame() {
    if (L.stopped) return;
    const t = targets();
    if (t?.hl && t.hl.isConnected) {
      const r = t.hl.getBoundingClientRect(), pad = 4;
      spot.hidden = false;
      Object.assign(spot.style, {left: r.left - pad + 'px', top: r.top - pad + 'px', width: r.width + 2 * pad + 'px', height: r.height + 2 * pad + 'px'});
      const a = (t.anchor || t.hl).getBoundingClientRect();
      placeNear(pop, {left: a.left, right: a.right, top: Math.max(r.top, 8), bottom: r.bottom}, t.sides);
      pop.classList.remove('center');
    } else if (plan[L.p]) {
      spot.hidden = true; pop.classList.add('center');
      pop.style.left = Math.max(4, (innerWidth - pop.offsetWidth) / 2) + 'px'; pop.style.top = Math.max(4, innerHeight * 0.25) + 'px';
    } else { spot.hidden = true; pop.classList.add('center'); pop.style.left = Math.max(4, (innerWidth - pop.offsetWidth) / 2) + 'px'; pop.style.top = '20vh'; }
    raf = requestAnimationFrame(frame);
  }

  // phase completion, polled (cheap) + selection events
  function check() {
    if (L.stopped || !plan[L.p]) return;
    const ph = plan[L.p], s = steps[ph.i], tool = s.tool;
    L.ticks++;
    if (ph.ph === 'open') {
      if (!T.row(tool)) showLibraryRow(tool);
      if (L.opened && T.form(tool)) go(L.p + 1);
      else paint();
    } else if (ph.ph === 'field') {
      const c = T.ctrl(tool, ph.name), want = resFor(ph.i).inputs[ph.name];
      if (!c) { paint(); return; }
      if (!sameVal(c, want)) { L.armed = true; L.eqSince = 0; }
      else if (L.armed) { L.eqSince ||= Date.now(); if (Date.now() - L.eqSince > 600) go(L.p + 1); }
      paint();
    } else if (ph.ph === 'run') {
      if (L.ticks % 4 === 0 || L.clicked) poll();
      const job = store.state.jobs.find(j => j.tool === tool && !L.baseJobs.has(j.id));
      const run = store.state.runs.filter(r => r.tool === tool && r.id > L.baseRun).sort((a, b) => b.id - a.id)[0];
      const runId = run?.id ?? job?.run_id, status = run?.status ?? job?.status;
      if (job || run) {
        if (status && status !== 'running') {
          if (status === 'done' && !(job && job.status === 'error')) {
            L.runIds[ph.i] = runId; recordProduced(s, runId); go(L.p + 1); return;
          }
          L.error = `Run ${runId ?? ''} ended with status ${status}${run?.summary ? `: ${run.summary}` : ''}.`;
          L.baseRun = Math.max(L.baseRun, runId ?? 0); L.baseJobs = new Set(store.state.jobs.map(j => j.id)); L.clicked = false; L.status = '';
        } else {
          const pct = Math.round((job?.progress || 0) * 100);
          L.status = `running… ${pct}%${job?.desc ? ' · ' + job.desc : ''}`; L.clicked = true;
        }
      }
      paint();
    }
  }
  function onSel(id) {
    const ph = plan[L.p];
    if (ph?.ph === 'open' && id === `tool:${steps[ph.i].tool}`) {
      store.emit('openTool', {name: steps[ph.i].tool, inputs: {}, note: `Learn: ${lesson.title}. Enter the values the popup asks for, then press Run.`});
      L.opened = true;
    }
  }
  const offSel = store.on('selection', onSel);
  const onClick = e => { if (plan[L.p]?.ph === 'run' && e.target.closest?.('[data-tour="run"]')) { L.clicked = true; setTimeout(poll, 500); } };
  document.addEventListener('click', onClick, true);
  const timer = setInterval(check, 250);

  function stop() {
    if (L.stopped) return;
    L.stopped = true; clearInterval(timer); cancelAnimationFrame(raf); offSel();
    document.removeEventListener('click', onClick, true); document.removeEventListener('keydown', onKey, true);
    spot.remove(); pop.remove();
    if (active === L) active = null;
    if (opened?.isConnected) opened.focus?.();
  }
  L.stop = stop;
  function onKey(e) {
    if (e.key === 'Escape' && !document.querySelector('.dialog-back')) { e.preventDefault(); e.stopPropagation(); stop(); }
  }
  document.addEventListener('keydown', onKey, true);
  q('[data-a="exit"]', pop).onclick = stop;
  active = L;
  frame();
  go(0);
}
