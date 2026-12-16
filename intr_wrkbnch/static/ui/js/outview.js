// "Output" view of a component, the counterpart of the weight view (wview.js): instead of the weights it shows what the component produced for a
// prompt, one cell per unit (MLP neuron / attention-head dimension / residual dim) for one token, the last token, or the largest over all tokens.
// Click or drag over cells to pick units, or let the slider pick everything above a size; "Add to Stack" then scales the picked units (x0 = switch
// them off, the same as neuron ablation) on that component's site, or, inverted, everything EXCEPT them. The edit is a removable Stack item, and the
// picture is re-read with the Stack applied so the effect shows up right here.
import {api, runTool} from './api.js';
import {store, poll} from './store.js';
import {esc, toast} from './ui.js';
import {decode} from './wview.js';

const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const fmt = v => (Math.abs(v) >= 100 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(2) : (+v.toPrecision(3)).toString());

/** site: mlp_neurons | attn_heads | attn_out | mlp_out;  unit: what one cell is called ("neuron", "head dim", "dim"). */
export function outputView(layer, site, unit, w) {
  const hd = store.state.structure?.head_dim || 0;
  const box = el('div', 'insp-tensor ov');
  box.innerHTML = `
    <div class="wv-ctl">
      <label>prompt <input type="text" class="ov-prompt" size="26"></label>
      <label>token <select class="ov-tok"></select></label>
      <label title="Read the output with the Stack's edits applied, so a change shows up here"><input type="checkbox" class="ov-stack" checked> with the Stack</label>
      <button type="button" class="ov-reload">read again</button>
    </div>
    <div class="wv-ctl"><label class="wv-thr">pick every ${unit} with |value| ≥ <input type="range" class="ov-thr" min="0" max="100" step="0.5" value="0"> <b class="ov-thrv">off</b></label>
      <button type="button" class="ov-clear">clear picks</button></div>
    <div class="wv-stage"><canvas class="wv-cv ov-cv"></canvas><span class="wv-loading muted">reading…</span></div>
    <div class="insp-readout muted ov-read" aria-live="polite">click a cell, or drag across several, to pick ${unit}s</div>
    <div class="wv-sel ov-act">
      <span class="ov-count"><b>0</b> picked</span> ·
      multiply by <input type="number" step="any" class="nf ov-factor" value="0" title="0 = switch them off (ablation); 0.5 = halve; 2 = double"> ·
      <select class="ov-pos"><option value="all">all positions</option><option value="last">last position only</option></select>
      <label><input type="checkbox" class="ov-inv"> all <i>except</i> the picks</label>
      <button type="button" class="ov-add">Add to Stack</button>
    </div>
    <div class="insp-stats muted ov-meta"></div>`;
  const cv = box.querySelector('.ov-cv'), ctx = cv.getContext('2d'), load = box.querySelector('.wv-loading'), read = box.querySelector('.ov-read'),
    promptIn = box.querySelector('.ov-prompt'), tokSel = box.querySelector('.ov-tok'), stackCk = box.querySelector('.ov-stack'),
    thr = box.querySelector('.ov-thr'), thrV = box.querySelector('.ov-thrv'), countEl = box.querySelector('.ov-count b'),
    meta = box.querySelector('.ov-meta'), invCk = box.querySelector('.ov-inv');
  promptIn.value = store.state.moe?.prompt || 'The capital of France is';
  let D = null, vals = null, view = null, pick = new Set(), cols = 64, rows = 0, cs = 8, req = 0, painting = null;
  const big = () => w.el.classList.contains('big');

  const stacked = () => {                                       // units already scaled / zeroed on this site by a Stack item
    const s = new Map();
    for (const iv of store.state.stack || []) {
      if (!iv.enabled || iv.layer !== layer || iv.site !== site || !['scale', 'zero'].includes(iv.kind)) continue;
      const f = iv.kind === 'zero' ? 0 : iv.params?.factor;
      for (const d of iv.params?.dims || []) s.set(d, f);
    }
    return s;
  };

  function pickView() {                                         // the n values drawn: one token, or the signed largest over all tokens
    const {T, n} = D, t = tokSel.value;
    if (t === 'max') {
      view = new Float32Array(n);
      for (let j = 0; j < n; j++) { let b = 0; for (let i = 0; i < T; i++) { const v = vals[i * n + j]; if (Math.abs(v) > Math.abs(b)) b = v; } view[j] = b; }
    } else view = vals.subarray((t === 'last' ? T - 1 : +t) * n, ((t === 'last' ? T - 1 : +t) + 1) * n);
  }
  const vmax = () => { let m = 1e-9; for (let i = 0; i < view.length; i++) m = Math.max(m, Math.abs(view[i])); return m; };
  const thrAbs = () => (+thr.value / 100) * vmax();

  function draw() {
    if (!view) return;
    const n = D.n, mx = vmax(), on = stacked();
    cols = site === 'attn_heads' && hd && n % hd === 0 ? hd : 64; rows = Math.ceil(n / cols);
    const room = Math.max(260, Math.min(box.clientWidth || 400, big() ? 1100 : 560));
    cs = Math.max(cols > 64 ? 4 : 2, Math.min(14, Math.floor(room / cols)));        // head dims: 128 columns, so let it scroll sideways rather than shrink below 4 px
    cv.width = cols * cs; cv.height = rows * cs; cv.style.width = `${cv.width}px`; cv.style.height = `${cv.height}px`;
    ctx.fillStyle = '#0c0d10'; ctx.fillRect(0, 0, cv.width, cv.height);
    for (let i = 0; i < n; i++) {
      const v = view[i], t = Math.pow(Math.abs(v) / mx, 0.5), [r, g, b] = v >= 0 ? [90, 215, 255] : [255, 165, 70];
      ctx.fillStyle = `rgb(${24 + (r - 24) * t | 0},${26 + (g - 26) * t | 0},${32 + (b - 32) * t | 0})`;
      const x = (i % cols) * cs, y = Math.floor(i / cols) * cs;
      ctx.fillRect(x, y, cs, cs);
      if (on.has(i)) { ctx.strokeStyle = '#5aa9ff'; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, cs - 1, cs - 1); }
    }
    if (cs >= 3) { ctx.fillStyle = 'rgba(0,0,0,.28)'; for (let i = 0; i < n; i++) { const x = (i % cols) * cs, y = Math.floor(i / cols) * cs; ctx.fillRect(x + cs - 1, y, 1, cs); ctx.fillRect(x, y + cs - 1, cs, 1); } }
    if (site === 'attn_heads' && hd) { ctx.strokeStyle = 'rgba(255,255,255,.25)'; for (let h = 1; h < rows; h++) { ctx.beginPath(); ctx.moveTo(0, h * cs + .5); ctx.lineTo(cv.width, h * cs + .5); ctx.stroke(); } }
    for (const i of pick) {                                      // the picks: a pink wash and a white frame
      const x = (i % cols) * cs, y = Math.floor(i / cols) * cs;
      ctx.fillStyle = 'rgba(242,166,200,.55)'; ctx.fillRect(x, y, cs, cs);
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, cs - 1, cs - 1);
    }
    const nPick = pick.size; countEl.textContent = nPick;
    thrV.textContent = +thr.value ? `${fmt(thrAbs())} (${nPick} picked)` : 'off';
    const t = tokSel.value, tl = t === 'max' ? 'largest over all tokens' : `token ${t === 'last' ? D.T - 1 : t} “${(D.tokens[t === 'last' ? D.T - 1 : +t] || '').replace(/\n/g, '⏎')}”`;
    meta.innerHTML = `L${layer} ${esc(site)} · ${n} ${unit}s · ${esc(tl)} · largest |value| ${fmt(mx)}${on.size ? ` · <span style="color:#5aa9ff">${on.size} already scaled by the Stack (blue frame)</span>` : ''}`;
  }

  async function fetchOut() {
    const my = ++req; load.hidden = false;
    try {
      const q = new URLSearchParams({layer, site, prompt: promptIn.value, use_stack: stackCk.checked});
      const d = await api(`/api/model/site_out?${q}`);
      if (my !== req) return;
      D = d; vals = decode(d.b64, d.T * d.n);
      const keep = tokSel.value;
      tokSel.innerHTML = `<option value="last">last</option><option value="max">largest over all</option>` + d.tokens.map((t, i) => `<option value="${i}">${i}: ${esc(t.replace(/\n/g, '⏎'))}</option>`).join('');
      tokSel.value = [...tokSel.options].some(o => o.value === keep) ? keep : 'last';
      pick = new Set([...pick].filter(i => i < d.n)); pickView(); draw();
    } catch (e) { if (my === req) box.querySelector('.wv-stage').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    load.hidden = true;
  }

  const cellAt = e => { const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) * cv.width / r.width, y = (e.clientY - r.top) * cv.height / r.height;
    const i = Math.floor(y / cs) * cols + Math.floor(x / cs); return x >= 0 && y >= 0 && i >= 0 && i < D.n && Math.floor(x / cs) < cols ? i : -1; };
  cv.addEventListener('pointerdown', e => { if (!view) return; const i = cellAt(e); if (i < 0) return; cv.setPointerCapture(e.pointerId); painting = !pick.has(i); thr.value = 0; paint(i); });
  cv.addEventListener('pointermove', e => {
    if (!view) return; const i = cellAt(e);
    if (i < 0) { read.textContent = `click a cell, or drag across several, to pick ${unit}s`; return; }
    const lab = site === 'attn_heads' && hd ? `head H${Math.floor(i / hd)}, dim ${i % hd}` : `${unit} #${i}`;
    read.textContent = `${lab} = ${fmt(view[i])}${pick.has(i) ? ' · picked' : ''}`;
    if (painting !== null) paint(i);
  });
  const stop = () => { painting = null; };
  cv.addEventListener('pointerup', stop); cv.addEventListener('pointercancel', stop);
  function paint(i) { if (painting) pick.add(i); else pick.delete(i); draw(); }

  thr.addEventListener('input', () => { if (!view) return; const t = thrAbs(); pick = new Set(); if (+thr.value) for (let i = 0; i < view.length; i++) if (Math.abs(view[i]) >= t) pick.add(i); draw(); });
  box.querySelector('.ov-clear').onclick = () => { pick = new Set(); thr.value = 0; draw(); };
  tokSel.onchange = () => { if (D) { pickView(); if (+thr.value) thr.dispatchEvent(new Event('input')); else draw(); } };
  stackCk.onchange = fetchOut; box.querySelector('.ov-reload').onclick = fetchOut;
  promptIn.addEventListener('keydown', e => { if (e.key === 'Enter') fetchOut(); });
  promptIn.addEventListener('change', fetchOut);

  box.querySelector('.ov-add').onclick = async () => {
    if (!D) return;
    const inv = invCk.checked, ids = inv ? [...Array(D.n).keys()].filter(i => !pick.has(i)) : [...pick].sort((a, b) => a - b);
    if (!pick.size) return toast(`pick at least one ${unit} first`, 'err');
    if (!ids.length) return toast('nothing left to change', 'err');
    const f = parseFloat(box.querySelector('.ov-factor').value);
    if (!Number.isFinite(f)) return toast('the factor is not a number', 'err');
    try {
      const r = await runTool('stack_add', {kind: 'scale', layers: String(layer), site, positions: box.querySelector('.ov-pos').value, dims: ids.join(','), factor: f,
        label: `L${layer} ${unit}s ×${f}${inv ? ` (all but ${pick.size})` : ` (${ids.length})`}`});
      toast(r.text || `added: ${ids.length} ${unit}s × ${f}`); pick = new Set(); thr.value = 0; poll(); setTimeout(fetchOut, 400);
    } catch (e) { toast(e.message, 'err'); }
  };
  const off = store.on('stack', () => { if (!box.isConnected) return off(); if (view) draw(); });

  fetchOut();
  return box;
}
