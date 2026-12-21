// Weight viewer for the inspector: the WHOLE matrix as one image (block-AVERAGED to <= 512 px, so zoomed out is a blur of zoomed in; one fixed colour scale per tensor),
// wheel-zoom / drag-pan down to single weights, a "show only |w| >= x" slider, attention-head split lines for q/k/v/o, and click-a-weight to
// change it. Changes are collected as pending edits and only "Confirm changes" puts them on the Stack as ONE weight-edit item (a hook that adds
// delta * input[col] to output[row]); the stored weights are never modified.
import {api, runTool} from './api.js';
import {store, poll} from './store.js';
import {esc, toast, confirmDialog} from './ui.js';

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

function f16(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 5.960464477539063e-8;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * Math.pow(2, e - 15);
}
export function decode(b64, n) {
  const bin = atob(b64), dv = new DataView(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) dv.setUint8(i, bin.charCodeAt(i));
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = f16(dv.getUint16(i * 2, true));
  return out;
}

/** {axis: 'rows'|'cols', count, size} when this tensor is split into attention heads (q/k/v: output rows; o: input columns). */
const visPath = () => store.state.structure?.vision?.layers_path || null;                 // real path of the vision-encoder blocks (VLMs only)
const isVisName = name => { const lp = visPath(); return !!lp && (name === lp || name.startsWith(lp + '.')); };
const normName = n => String(n).replace(/\blanguage_model\./, '');                         // LLaVA: real model.language_model.layers.N == the UI's model.layers.N
function headLayout(name, shape) {
  const s = store.state.structure, m = s?.model, hd = s?.head_dim;
  if (shape.length === 2 && isVisName(name)) {                                           // vision encoder: its own head count, head_dim = width / heads
    const v = s.vision, nh = v.n_heads, d = v.d;
    if (!nh || !d || d % nh) return null;
    const vhd = d / nh, rows = /(^|\.)(q_proj|k_proj|v_proj|query|key|value)\.weight$/.test(name), cols = /(^|\.)(out_proj|o_proj)\.weight$/.test(name);
    if (!rows && !cols) return null;
    const total = rows ? shape[0] : shape[1];
    return nh * vhd === total ? {axis: rows ? 'rows' : 'cols', count: nh, size: vhd} : null;
  }
  if (!m || !hd || shape.length !== 2) return null;
  const q = name.endsWith('q_proj.weight') && ['rows', m.n_heads], kv = /[kv]_proj\.weight$/.test(name) && ['rows', m.n_kv_heads],
    o = name.endsWith('o_proj.weight') && ['cols', m.n_heads], pick = q || kv || o;
  if (!pick) return null;
  const [axis, count] = pick, total = axis === 'rows' ? shape[0] : shape[1];
  return count * hd === total ? {axis, count, size: hd} : null;
}

export function weightView(name, shape, w) {
  // fused mixture-of-experts weights are (experts, out, in): show one expert's matrix at a time, chosen from a dropdown
  const E = shape.length === 3 ? shape[0] : 0;
  let expert = E ? Math.min(E - 1, Math.max(0, +(store.state.expertHint ?? 0) || 0)) : -1;
  if (E) shape = shape.slice(1);
  let R, C;
  if (shape.length === 2) [R, C] = shape;
  else { const n = shape.reduce((a, b) => a * b, 1); let A = Math.floor(Math.sqrt(n)); while (n % A) A--; R = A; C = n / A; }   // a vector is shown as the squarest A x B grid
  const asGrid = shape.length !== 2;
  const editable = shape.length === 2 && name.endsWith('.weight') && !E;
  const heads = headLayout(name, shape);
  const box = el('div', 'insp-tensor wv');
  box.innerHTML = `
    <div class="wv-ctl">
      <label class="wv-thr">show only |w| ≥ <input type="range" class="thr" min="0" max="100" step="0.5" value="0"> <b class="thrv"></b></label>
      ${E ? `<label>${E} experts <select class="exp">${[...Array(E).keys()].map(i => `<option value="${i}"${i === expert ? ' selected' : ''}>E${i}</option>`).join('')}</select></label>` : ''}
      ${heads ? `<label>${heads.count} heads <select class="head"><option value="">all</option>${[...Array(heads.count).keys()].map(i => `<option value="${i}">H${i}</option>`).join('')}</select></label>` : ''}
      <button type="button" class="reset">whole matrix</button>
    </div>
    ${editable ? `<div class="wv-prune"><span class="muted">Turn this slider into an edit:</span> <label><input type="checkbox" class="inv"> invert (zero the weights ≥ the value, keep only the small ones)</label>
      <button type="button" class="prune">Confirm weight limit</button> <span class="wv-pscope faint"></span></div>` : ''}
    <div class="wv-stage"><canvas class="wv-cv"></canvas><span class="wv-loading muted">loading…</span></div>
    <div class="insp-readout muted wv-read" aria-live="polite">scroll to zoom · drag to move · click a weight to select it (zoom in until a pixel is one weight)</div>
    <div class="wv-sel" hidden></div><div class="wv-pend" hidden></div>
    <div class="insp-stats muted wv-meta"></div>
    <p class="insp-ro"><span class="tag">${editable ? 'edits go to the Stack' : 'read-only'}</span> ${editable
      ? 'Changing a weight adds it to a list of pending edits; "Confirm changes" puts the list on the Stack as one removable item. The stored weights are never rewritten.'
      : (E ? 'Fused expert weights are read-only here for now.' : 'This tensor cannot be edited here.')}</p>`;
  const cv = box.querySelector('.wv-cv'), ctx = cv.getContext('2d'), load = box.querySelector('.wv-loading'), read = box.querySelector('.wv-read'),
    thrIn = box.querySelector('.thr'), thrV = box.querySelector('.thrv'), meta = box.querySelector('.wv-meta'),
    selBox = box.querySelector('.wv-sel'), pendBox = box.querySelector('.wv-pend');
  let gmax = 0;                                                  // |w| max of the whole tensor (from the server), so the slider means the same at every zoom
  const thrAbs = () => (+thrIn.value / 100) * gmax;
  let reg = {r0: 0, c0: 0, rows: R, cols: C}, D = null, sel = null, tok = 0, timer = 0;
  const pending = new Map();                                  // "r,c" -> {r, c, cur, val}
  const off = document.createElement('canvas');
  const big = () => w.el.classList.contains('big');
  const maxW = () => Math.max(260, Math.min(box.clientWidth || 400, big() ? 1100 : 560));
  const maxH = () => big() ? Math.round(innerHeight * 0.62) : 420;

  function stacked() {                                        // weight edits already on the Stack for this tensor
    const out = [];
    for (const iv of store.state.stack || []) if (iv.kind === 'weight_edit' && normName(iv.params?.param) === normName(name)) for (const [r, c, d] of iv.params.edits || []) out.push([r, c, d, iv.enabled]);
    return out;
  }

  async function fetchRegion() {
    const my = ++tok; load.hidden = false;
    try {
      const q = new URLSearchParams({name, r0: reg.r0, c0: reg.c0, rows: reg.rows, cols: reg.cols, maxpx: 512, mode: 'mean', thr: thrAbs(), ...(E ? {expert} : {})});
      const d = await api(`/api/model/tensor_img?${q}`);
      if (my !== tok) return;
      gmax = d.gmax;
      const n = d.h * d.w;
      D = {...d, vals: decode(d.b64, n), mag: decode(d.mag, n), frac: d.frac ? Uint8Array.from(atob(d.frac), ch => ch.charCodeAt(0)) : null}; reg = {r0: d.r0, c0: d.c0, rows: d.rows, cols: d.cols};
      draw();
      if ((D.fy > 1 || D.fx > 1) && Math.abs(thrAbs() - D.thr) > 1e-9 * (gmax || 1)) refetch();      // the slider moved while this was loading (or gmax was unknown)
    } catch (e) { if (my === tok) box.querySelector('.wv-stage').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    load.hidden = true;
  }
  box.querySelector('.exp')?.addEventListener('change', e => { expert = +e.target.value; sel = null; reg = {r0: 0, c0: 0, rows: R, cols: C}; fetchRegion(); });
  const refetch = () => { clearTimeout(timer); timer = setTimeout(fetchRegion, 90); };

  const geom = () => {
    const sx0 = maxW() / D.w, sy0 = maxH() / D.h, s = Math.min(sx0, sy0), aniso = D.fy !== D.fx, sx = aniso ? sx0 : s, sy = aniso ? sy0 : (D.h < 8 ? Math.max(s, 24 / D.h) : s);
    return {sx, sy, W: Math.max(1, Math.round(D.w * sx)), H: Math.max(1, Math.round(D.h * sy))};
  };

  function draw() {
    if (!D) return;
    const {sx, sy, W, H} = geom(), blocks = D.fy > 1 || D.fx > 1, scale = D.scale || D.gmax || 1;
    const useFrac = blocks && thrAbs() > 0 && D.frac && Math.abs(thrAbs() - D.thr) <= 1e-9 * (gmax || 1);   // the server's per-block fraction matches the slider
    const thr = blocks && !useFrac ? 0 : thrAbs();             // blocks wait for their fraction from the server instead of guessing from the block mean
    const lo = blocks ? D.blo : 0, span = Math.max(1e-30, (blocks ? D.bhi : scale) - lo);       // brightness scale of the whole tensor AT THIS FACTOR (factor 1: 0..99.9th pct of |w|)
    const fmed = D.fmed ?? 0, fspan = Math.max(1e-9, (D.fhi ?? 1) - fmed);
    off.width = D.w; off.height = D.h;
    const octx = off.getContext('2d'), img = octx.createImageData(D.w, D.h), px = img.data;
    let shown = 0;
    for (let i = 0; i < D.vals.length; i++) {
      const v = D.vals[i], m = D.mag[i], o = i * 4;
      let t;
      if (thr > 0) {                                      // highlight: a single weight is lit or not; a block's brightness = its share of weights >= thr, typical share dim, outliers bright
        if (blocks) {
          const fr = D.frac[i] / 255;
          if (fr <= 0) { px[o + 3] = 0; continue; }
          t = .2 + .8 * Math.max(0, Math.min(1, (fr - fmed) / fspan));
        } else { if (m < thr) { px[o + 3] = 0; continue; } t = Math.max(.3, Math.sqrt(Math.max(0, Math.min(1, (m - lo) / span)))); }   // kept weights keep their size-brightness (t = 1 for all of them saturated the map); floor so small kept ones stay visible
      } else t = Math.sqrt(Math.max(0, Math.min(1, (m - lo) / span)));
      shown++;
      const q = m > 0 ? .5 + .5 * v / m : .5;            // hue: 1 = block all positive, 0 = all negative, in between = mixed signs (blur towards neutral)
      const r = 255 + (90 - 255) * q, g = 165 + (215 - 165) * q, b = 70 + (255 - 70) * q;
      px[o] = 20 + (r - 20) * t; px[o + 1] = 22 + (g - 22) * t; px[o + 2] = 30 + (b - 30) * t; px[o + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    cv.width = W; cv.height = H; cv.style.width = `${W}px`; cv.style.height = `${H}px`;
    ctx.imageSmoothingEnabled = false; ctx.fillStyle = css('--bg') || '#10131a'; ctx.fillRect(0, 0, W, H);
    ctx.drawImage(off, 0, 0, W, H);
    if (thr > 0 && Math.min(sx, sy) < 4 && shown < .03 * D.vals.length) {   // only when the lit weights are sparse: on a dense selection the additive halo turned the whole map white      // few single pixels on black were nearly invisible: thicken each one by a pixel all round, additively
      ctx.save(); ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = .55;
      for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) ctx.drawImage(off, dx, dy, W, H);
      ctx.restore();
    }
    // head split lines
    if (heads) {
      ctx.strokeStyle = 'rgba(255,255,255,.55)'; ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.font = '10px sans-serif'; ctx.lineWidth = 1;
      for (let h = 0; h < heads.count; h++) {
        const start = h * heads.size, end = start + heads.size;
        if (heads.axis === 'rows') {
          const y = (start - reg.r0) / D.fy * sy;
          if (h && y > 0 && y < H) { ctx.beginPath(); ctx.moveTo(0, y + .5); ctx.lineTo(W, y + .5); ctx.stroke(); }
          const yc = ((start + end) / 2 - reg.r0) / D.fy * sy; if (yc > 6 && yc < H - 4) ctx.fillText(`H${h}`, 3, yc + 3);
        } else {
          const x = (start - reg.c0) / D.fx * sx;
          if (h && x > 0 && x < W) { ctx.beginPath(); ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, H); ctx.stroke(); }
          const xc = ((start + end) / 2 - reg.c0) / D.fx * sx; if (xc > 8 && xc < W - 8) ctx.fillText(`H${h}`, xc - 6, 11);
        }
      }
    }
    // markers: stacked edits (blue), pending edits (orange), selection (white)
    const mark = (r, c, col, lw) => {
      if (D.fy !== 1 || D.fx !== 1) return;
      const x = (c - reg.c0) * sx, y = (r - reg.r0) * sy;
      if (x < -sx || y < -sy || x > W || y > H) return;
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x - 1, y - 1, Math.max(sx, 4) + 2, Math.max(sy, 4) + 2);
    };
    stacked().forEach(([r, c, , en]) => mark(r, c, en ? '#5aa9ff' : '#667', 2));
    pending.forEach(p => mark(p.r, p.c, '#ffb347', 2));
    if (sel) mark(sel.r, sel.c, '#fff', 2);
    const nW = D.n_tot || D.rows * D.cols;
    thrV.textContent = thrAbs() ? (!blocks || useFrac ? `${+thrAbs().toPrecision(3)} (${(blocks ? D.n_ge : shown).toLocaleString()} of ${nW.toLocaleString()} weights, ${(100 * (blocks ? D.n_ge : shown) / nW).toPrecision(3)}%)` : `${+thrAbs().toPrecision(3)} (updating…)`)
      : `off (full brightness = ${+(blocks ? D.bhi : scale).toPrecision(3)}${blocks ? ' block mean |w|' : ''}, max |w| ${+gmax.toPrecision(3)})`;
    meta.innerHTML = `${esc(name)} · ${asGrid ? `[${shape.join('×')}] viewed as ${R}×${C} (row-major)` : `${R}×${C}`} ${esc(D.dtype)} · showing rows ${reg.r0}–${reg.r0 + reg.rows - 1}, cols ${reg.c0}–${reg.c0 + reg.cols - 1} · `
      + (D.fy === 1 && D.fx === 1 ? 'one pixel = one weight' : `one pixel = the average of a ${D.fy}×${D.fx} block (scroll to zoom in)`);
  }

  const cell = ev => {                                        // pointer -> weight indices
    const b = cv.getBoundingClientRect(), {sx, sy} = geom();
    const ix = Math.floor((ev.clientX - b.left) * (cv.width / b.width) / sx), iy = Math.floor((ev.clientY - b.top) * (cv.height / b.height) / sy);
    return {ix, iy, r: reg.r0 + iy * D.fy, c: reg.c0 + ix * D.fx, v: D.vals[iy * D.w + ix]};
  };

  // wheel = zoom around the cursor, drag = pan, double-click = whole matrix
  cv.addEventListener('wheel', ev => {
    if (!D) return; ev.preventDefault();
    const p = cell(ev), k = ev.deltaY < 0 ? 0.6 : 1 / 0.6;
    const nr = Math.max(Math.min(8, R), Math.min(R, Math.round(reg.rows * k))), nc = Math.max(Math.min(8, C), Math.min(C, Math.round(reg.cols * k)));
    const fr = (p.r - reg.r0) / reg.rows, fc = (p.c - reg.c0) / reg.cols;
    reg = {rows: nr, cols: nc, r0: Math.max(0, Math.min(R - nr, Math.round(p.r - fr * nr))), c0: Math.max(0, Math.min(C - nc, Math.round(p.c - fc * nc)))};
    refetch();
  }, {passive: false});
  let drag = null;
  cv.addEventListener('pointerdown', ev => { drag = {x: ev.clientX, y: ev.clientY, r0: reg.r0, c0: reg.c0, moved: false}; cv.setPointerCapture(ev.pointerId); });
  cv.addEventListener('pointermove', ev => {
    if (!D) return;
    if (drag) {
      const {sx, sy} = geom(), b = cv.getBoundingClientRect(), dx = (ev.clientX - drag.x) * (cv.width / b.width) / sx * D.fx, dy = (ev.clientY - drag.y) * (cv.height / b.height) / sy * D.fy;
      if (Math.abs(ev.clientX - drag.x) + Math.abs(ev.clientY - drag.y) > 4) drag.moved = true;
      if (drag.moved) { reg = {...reg, r0: Math.max(0, Math.min(R - reg.rows, Math.round(drag.r0 - dy))), c0: Math.max(0, Math.min(C - reg.cols, Math.round(drag.c0 - dx)))}; refetch(); }
      return;
    }
    const p = cell(ev);
    if (p.v !== undefined && p.iy >= 0 && p.iy < D.h && p.ix >= 0 && p.ix < D.w)
      read.textContent = (D.fy === 1 && D.fx === 1) ? `[row ${p.r}, col ${p.c}] = ${p.v}` : `block at [row ${p.r}.., col ${p.c}..] mean w = ${p.v}, mean |w| = ${D.mag[p.iy * D.w + p.ix]}  (zoom in to see single weights)`;
  });
  cv.addEventListener('pointerup', ev => {
    const d = drag; drag = null;
    if (!d || d.moved || !D) return;
    const p = cell(ev);
    if (p.v === undefined || p.iy < 0 || p.iy >= D.h || p.ix < 0 || p.ix >= D.w) return;
    if (D.fy !== 1 || D.fx !== 1) {                                          // a block: zoom into it
      const n = 48; reg = {rows: Math.min(R, n), cols: Math.min(C, n), r0: Math.max(0, Math.min(R - n, p.r - n / 2)), c0: Math.max(0, Math.min(C - n, p.c - n / 2))};
      refetch(); return;
    }
    sel = {r: p.r, c: p.c, v: p.v}; showSel(); draw();
  });
  cv.addEventListener('dblclick', () => { reg = {r0: 0, c0: 0, rows: R, cols: C}; refetch(); });
  box.querySelector('.reset').onclick = () => { reg = {r0: 0, c0: 0, rows: R, cols: C}; box.querySelector('.head') && (box.querySelector('.head').value = ''); refetch(); };
  thrIn.addEventListener('input', () => { draw(); if (D && (D.fy > 1 || D.fx > 1)) refetch(); });      // blocks need the server's per-block fraction for the new threshold
  const hs = box.querySelector('.head');
  if (hs) hs.onchange = () => {
    if (hs.value === '') { reg = {r0: 0, c0: 0, rows: R, cols: C}; }
    else { const h = +hs.value; reg = heads.axis === 'rows' ? {r0: h * heads.size, c0: 0, rows: heads.size, cols: C} : {r0: 0, c0: h * heads.size, rows: R, cols: heads.size}; }
    refetch();
  };

  // ---- change a weight -> pending list -> confirm -> Stack
  // MLP weights: a row of gate/up_proj or a column of down_proj IS one neuron, so offer neuron-level Stack edits too
  const mlpM = isVisName(name) ? null : name.match(/\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$/);
  function neuronBox() {
    if (!mlpM || !sel) return '';
    const L = mlpM[1], N = mlpM[2] === 'down' ? sel.c : sel.r;
    return `<div class="wv-neuron">neuron <b>L${L}#${N}</b> (the whole unit, not this one weight): <button type="button" data-n="zero">zero</button> <button type="button" data-n="scale">scale ×</button><input type="number" step="any" class="nf" value="2"> <button type="button" data-n="set">set to</button><input type="number" step="any" class="nvv" value="0"> <span class="faint">→ added to the Stack (mlp_neurons)</span></div>`;
  }
  function wireNeuron() {
    const L = mlpM?.[1]; if (!L || !sel) return;
    const N = mlpM[2] === 'down' ? sel.c : sel.r;
    selBox.querySelectorAll('[data-n]').forEach(b => b.onclick = async () => {
      const k = b.dataset.n, inp = {layers: L, site: 'mlp_neurons', dims: String(N)};
      if (k === 'zero') inp.kind = 'zero';
      else if (k === 'scale') { inp.kind = 'scale'; inp.factor = parseFloat(selBox.querySelector('.nf').value); }
      else { inp.kind = 'set_dims'; inp.dim_values = String(parseFloat(selBox.querySelector('.nvv').value)); }
      const ok = await confirmDialog('Confirm neuron change', `${k === 'zero' ? 'Zero' : k === 'scale' ? `Scale by ${inp.factor}` : `Set to ${inp.dim_values}`} neuron L${L}#${N} (MLP, all positions) and add it to the Stack?`, 'Add to stack', false);
      if (!ok) return;
      try { await runTool('stack_add', inp); toast(`added neuron edit L${L}#${N} to the stack`); poll(); } catch (e) { toast(e.message, 'err'); }
    });
  }
  function showSel() {
    if (!sel) { selBox.hidden = true; return; }
    if (!editable) { selBox.hidden = false; selBox.innerHTML = `<b>[${sel.r}, ${sel.c}]</b> = ${sel.v}`; return; }
    const key = `${sel.r},${sel.c}`, cur = pending.get(key)?.val ?? sel.v;
    selBox.hidden = false;
    selBox.innerHTML = `<b>[row ${sel.r}, col ${sel.c}]</b> now <code>${sel.v}</code> → new value <input type="number" step="any" class="nv" value="${cur}"> <button type="button" class="addp">Add to pending</button>`;
    selBox.querySelector('.addp').onclick = () => {
      const nv = parseFloat(selBox.querySelector('.nv').value);
      if (isNaN(nv)) return toast('type a number', 'err');
      if (nv === sel.v) pending.delete(key); else pending.set(key, {r: sel.r, c: sel.c, cur: sel.v, val: nv});
      renderPending(); draw();
    };
    selBox.insertAdjacentHTML('beforeend', neuronBox()); wireNeuron();
    selBox.querySelector('.nv').addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); selBox.querySelector('.addp').click(); } });
  }
  function renderPending() {
    pendBox.hidden = !pending.size;
    if (!pending.size) return;
    pendBox.innerHTML = `<b>${pending.size} pending change(s)</b> <span class="faint">(not applied yet)</span><ul>${[...pending.values()].map(p =>
      `<li>[${p.r}, ${p.c}] ${p.cur} → ${p.val} <span class="faint">(Δ ${+(p.val - p.cur).toPrecision(4)})</span> <button type="button" class="link" data-k="${p.r},${p.c}">×</button></li>`).join('')}</ul>
      <button type="button" class="ok">Confirm changes</button> <button type="button" class="no">Discard</button>`;
    pendBox.querySelectorAll('[data-k]').forEach(b => b.onclick = () => { pending.delete(b.dataset.k); renderPending(); draw(); });
    pendBox.querySelector('.no').onclick = () => { pending.clear(); renderPending(); draw(); };
    pendBox.querySelector('.ok').onclick = async () => {
      const list = [...pending.values()];
      const ok = await confirmDialog('Confirm weight changes', `Add ${list.length} weight change(s) to ${name} to the Stack? The stored weights are not modified; you can switch the item off or remove it from the Stack at any time.`, 'Add to stack', false);
      if (!ok) return;
      try {
        await runTool('stack_weight_edit', {param: name, edits: list.map(p => `${p.r},${p.c},${p.val - p.cur}`).join('; ')});
        toast(`added ${list.length} weight change(s) to the stack`);
        pending.clear(); renderPending(); poll(); setTimeout(draw, 400);
      } catch (e) { toast(e.message, 'err'); }
    };
  }

  // ---- confirm the slider as an edit: zero (or keep only) the weights below the value, for the whole tensor or the chosen head block
  const pb = box.querySelector('.prune');
  if (pb) {
    const scopeEl = box.querySelector('.wv-pscope'), invEl = box.querySelector('.inv');
    const scope = () => {
      const h = hs && hs.value !== '' ? +hs.value : null;
      if (h === null || !heads) return {rows: '', cols: '', text: 'whole tensor'};
      const a = h * heads.size, b = a + heads.size;
      return heads.axis === 'rows' ? {rows: `${a}-${b}`, cols: '', text: `head H${h} only (rows ${a}-${b})`} : {rows: '', cols: `${a}-${b}`, text: `head H${h} only (columns ${a}-${b})`};
    };
    const refreshScope = () => { const t = thrAbs(); scopeEl.textContent = `${scope().text} · |w| ${invEl.checked ? '≥' : '<'} ${+t.toPrecision(3)}`; };
    thrIn.addEventListener('input', refreshScope); invEl.addEventListener('change', refreshScope); if (hs) hs.addEventListener('change', refreshScope); refreshScope();
    pb.onclick = async () => {
      const thr = thrAbs(), sc = scope();
      if (!(thr > 0)) return toast('move the slider above 0 first', 'err');
      const ok = await confirmDialog('Confirm weight limit', `Zero every weight in ${name} (${sc.text}) with |w| ${invEl.checked ? '≥' : '<'} ${+thr.toPrecision(3)} and add that to the Stack? The stored weights are not modified; switch it off or remove it from the Stack any time.`, 'Add to stack', false);
      if (!ok) return;
      try {
        const r = await runTool('stack_weight_mask', {param: name, threshold: thr, invert: invEl.checked, rows: sc.rows, cols: sc.cols});
        toast(r.text || 'added the weight limit to the stack'); poll();
      } catch (e) { toast(e.message, 'err'); }
    };
  }

  w.tensorReload.push(() => { if (D) draw(); });
  new ResizeObserver(() => { if (D) draw(); }).observe(box);
  const hh = store.state.headHint;                               // opened from a head box in the 3D scene: start on that head
  if (hs && hh && name.includes(`.layers.${hh.layer}.`)) { hs.value = String(hh.head); store.state.headHint = null; hs.onchange(); } else fetchRegion();
  return box;
}
