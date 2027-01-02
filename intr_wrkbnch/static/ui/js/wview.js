// Weight viewer for the inspector: the WHOLE matrix as one image (block-AVERAGED to <= 512 px, so zoomed out is a blur of zoomed in; one fixed colour scale per tensor),
// a fixed picture frame with axis names and row / column strength strips, wheel / button zoom and drag-pan down to single weights, a "where to look" list, a "show only |w| >= x" slider, attention-head split lines for q/k/v/o, and click-a-weight to
// change it. Changes are collected as pending edits and only "Confirm changes" puts them on the Stack as ONE weight-edit item (a hook that adds
// delta * input[col] to output[row]); the stored weights are never modified.
import {api, runTool} from './api.js';
import {store, poll, isDit} from './store.js';
import {esc, toast, confirmDialog} from './ui.js';
import {room, fitSide, onResize, colorKey, writesToward} from './viewkit.js';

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
const unwrap = n => n.replace(/\.linear\.weight$/, '.weight');                             // Gemma 4's vision tower wraps each linear layer: q_proj.linear.weight is q_proj's weight
function headLayout(name, shape) {
  if (name.startsWith('part:')) return null;                              // text encoder / VAE: not the model's head count
  const s = store.state.structure, m = s?.model, hd = s?.head_dim;
  if (shape.length === 2 && isVisName(name)) {                                           // vision encoder: its own head count, head_dim = width / heads
    const v = s.vision, nh = v.n_heads, d = v.d;
    if (!nh || !d || d % nh) return null;
    const vhd = d / nh, rows = /(^|\.)(q_proj|k_proj|v_proj|query|key|value)\.weight$/.test(unwrap(name)), cols = /(^|\.)(out_proj|o_proj)\.weight$/.test(unwrap(name));
    if (!rows && !cols) return null;
    const total = rows ? shape[0] : shape[1];                                            // (a different head count, e.g. shared keys, shows no head lines)
    return nh * vhd === total ? {axis: rows ? 'rows' : 'cols', count: nh, size: vhd} : null;
  }
  if (!m || !hd || shape.length !== 2) return null;
  const dit = isDit(s);                                                                  // diffusers names: to_q / to_k / to_v, to_out.0
  const q = (name.endsWith('q_proj.weight') || (dit && /\.to_q\.weight$/.test(name))) && ['rows', m.n_heads] || (dit && /\.proj\.qkv\.weight$/.test(name) && ['rows', 3 * m.n_heads]), kv = (/[kv]_proj\.weight$/.test(name) && ['rows', m.n_kv_heads]) || (dit && /\.to_[kv]\.weight$/.test(name) && ['rows', m.n_heads]),
    o = (name.endsWith('o_proj.weight') || (dit && /\.(to_out(\.0)?|proj\.o)\.weight$/.test(name))) && ['cols', m.n_heads], pick = q || kv || o;
  if (!pick) return null;
  const [axis, count] = pick, total = axis === 'rows' ? shape[0] : shape[1];
  return count * hd === total ? {axis, count, size: hd} : null;
}

/** What the rows and columns of a tensor mean, from its name: [row axis, column axis, row word, column word]. */
function axisNames(name, asGrid) {
  const n = unwrap(normName(name)).replace(/\.weight$/, ''), leaf = n.slice(n.lastIndexOf('.') + 1), mlp = /(^|\.)(mlp|feed_forward|experts|shared_experts?|block_sparse_moe)(\.|$)/.test(n);
  if (asGrid) return ['grid row', 'grid column', 'row', 'column'];
  if (isDit(store.state.structure)) {
    if (/(^|\.)(to_[qkv]|proj\.qkv)$/.test(n)) return ['head × dim', 'reads residual dim', 'head×dim', 'dim'];
    if (/(^|\.)(to_out(\.0)?|proj\.o)$/.test(n)) return ['writes to residual dim', 'head × dim', 'dim', 'head×dim'];
    if (/(img_mlp\.out|proj\.ffn_down)$/.test(n)) return ['writes to residual dim', 'neuron', 'dim', 'neuron'];
  }
  if (leaf === 'down_proj' || (mlp && /^(w2|fc2)$/.test(leaf))) return ['writes to residual dim', 'neuron', 'dim', 'neuron'];
  if (leaf === 'gate_up_proj') return ['neuron (gate, then up)', 'reads residual dim', 'neuron', 'dim'];
  if (/^(gate_proj|up_proj)$/.test(leaf) || (mlp && /^(w1|w3|fc1)$/.test(leaf))) return ['neuron', 'reads residual dim', 'neuron', 'dim'];
  if (/^(q_proj|k_proj|v_proj|query|key|value)$/.test(leaf)) return ['head × dim', 'reads residual dim', 'head×dim', 'dim'];
  if (/^(o_proj|out_proj)$/.test(leaf)) return ['writes to residual dim', 'head × dim', 'dim', 'head×dim'];
  if (/^(embed_tokens\w*|lm_head|wte|word_embeddings)$/.test(leaf)) return ['token', 'residual dim', 'token', 'dim'];
  return ['row (output)', 'column (input)', 'row', 'column'];
}

const num = v => +(+v).toPrecision(4);
let uid = 0;                                                  // radio groups of different views must not share a name

export function weightView(name, shape, w) {
  // fused mixture-of-experts weights are (experts, out, in): show one expert's matrix at a time, chosen from a dropdown
  const file = store.state.structure?.kind === 'file';                // a view-only file: nothing can be edited
  const E = shape.length === 3 && !file ? shape[0] : 0;
  let expert = E ? Math.min(E - 1, Math.max(0, +(store.state.expertHint ?? 0) || 0)) : -1;
  if (E) shape = shape.slice(1);
  let R, C;
  const dims = shape.slice(); while (file && dims.length > 2 && dims[0] === 1) dims.shift();      // a file's 3-D+ weight (a convolution): first axis x the rest, as the server cuts it
  if (shape.length === 2) [R, C] = shape;
  else if (file && dims.length > 2) { R = dims[0]; C = dims.slice(1).reduce((a, b) => a * b, 1); }
  else { const n = shape.reduce((a, b) => a * b, 1); let A = Math.floor(Math.sqrt(n)); while (n % A) A--; R = A; C = n / A; }   // a vector is shown as the squarest A x B grid
  const asGrid = file ? dims.length < 2 : shape.length !== 2;
  const editable = !file && shape.length === 2 && name.endsWith('.weight') && !E && !name.startsWith('part:');      // no weight edits on the parts
  const heads = headLayout(name, shape), trio = !!heads && /\.proj\.qkv\.weight$/.test(name), nHead = heads && (trio ? heads.count / 3 : heads.count);
  const headName = h => (trio ? `${'qkv'[Math.floor(h / nHead)]} H${h % nHead}` : `H${h}`);       // one matrix for q, k and v: all heads of q, then of k, then of v
  const [yName, xName, yWord, xWord] = file && !asGrid ? ['row (output)', 'column (input)', 'row', 'column'] : axisNames(name, asGrid), zname = `wvz${++uid}`;
  const box = el('div', 'insp-tensor wv');
  box.innerHTML = `
    <div class="vk-cols">
      <div class="vk-main">
        <div class="wv-ctl">
          ${E ? `<label>${E} experts <select class="exp">${[...Array(E).keys()].map(i => `<option value="${i}"${i === expert ? ' selected' : ''}>E${i}</option>`).join('')}</select></label>` : ''}
          ${heads ? `<label>${nHead} heads${trio ? ' each for q, k, v' : ''} <select class="head"><option value="">all</option>${[...Array(heads.count).keys()].map(i => `<option value="${i}">${headName(i)}</option>`).join('')}</select></label>` : ''}
          <button type="button" class="zin" aria-label="Zoom in">zoom in</button><button type="button" class="zout" aria-label="Zoom out">zoom out</button><button type="button" class="reset">whole matrix</button>
        </div>
        <div class="wv-ctl"><label class="wv-thr">show only |w| ≥ <input type="range" class="thr" min="0" max="100" step="0.5" value="0"> <b class="thrv">off</b></label></div>
        <div class="wv-stage">
          <div class="wv-frame">
            <div class="wv-ay"><span class="wv-r0"></span><span class="wv-aname">${esc(yName)} (0-${R - 1})</span><span class="wv-r1"></span></div>
            <canvas class="wv-cv"></canvas>
            <span></span><div class="wv-ax"><span class="wv-c0"></span><span class="wv-aname">${esc(xName)} (0-${C - 1})</span><span class="wv-c1"></span></div>
          </div>
          <span class="wv-loading muted">loading…</span>
        </div>
        <div class="vk-key"></div>
        <div class="insp-readout muted wv-read" aria-live="polite">scroll to zoom · drag to move · click to zoom in or select</div>
      </div>
      <div class="vk-side scroll">
        <div class="vk-card wv-sel" hidden></div>
        <div class="vk-card wv-pend" hidden></div>
        <div class="vk-card"><h5>Where to look</h5><div class="wv-top"><span class="faint">reading…</span></div></div>
        ${editable ? `<details class="vk-card wv-zero"><summary>Zero weights by size</summary>
          <p class="muted">The value is the slider under “show only”.</p>
          <label><input type="radio" name="${zname}" value="below" checked> zero the weights below the value</label>
          <label><input type="radio" name="${zname}" value="above"> zero the weights at or above it</label>
          <p class="wv-pscope muted"></p>
          <button type="button" class="prune" disabled>Add to Stack</button></details>` : ''}
      </div>
    </div>
    <div class="insp-stats muted wv-meta"></div>
    <p class="insp-ro"><span class="tag">${editable ? 'edits go to the Stack' : 'read-only'}</span> ${editable
      ? 'Changing a weight adds it to a list of pending edits; "Confirm changes" puts the list on the Stack as one removable item. The stored weights are never rewritten.'
      : (file ? 'The stored weights of a view-only file.' : E ? 'Fused expert weights are read-only here for now.' : 'This tensor cannot be edited here.')}</p>`;
  const q = s => box.querySelector(s);
  const cv = q('.wv-cv'), ctx = cv.getContext('2d'), load = q('.wv-loading'), read = q('.wv-read'), main = q('.vk-main'), side = q('.vk-side'), stage = q('.wv-stage'),
    thrIn = q('.thr'), thrV = q('.thrv'), meta = q('.wv-meta'), selBox = q('.wv-sel'), pendBox = q('.wv-pend'), topBox = q('.wv-top'), keyBox = q('.vk-key'), hs = q('.head');
  let gmax = 0;                                                  // |w| max of the whole tensor (from the server), so the slider means the same at every zoom
  const thrAbs = () => (+thrIn.value / 100) * gmax;
  const whole = () => ({r0: 0, c0: 0, rows: R, cols: C});
  let reg = whole(), D = null, sel = null, tok = 0, timer = 0, top = null, flash = null, maxpx = 0;
  const GUT = 14;                                             // strength strips along the top and the left of the picture
  let FW = 300, FH = 280, PW = FW - GUT, PH = FH - GUT, strips = null;
  const pending = new Map();                                  // "r,c" -> {r, c, cur, val}
  const off = document.createElement('canvas'), offR = document.createElement('canvas'), offC = document.createElement('canvas');

  function layout() {                                         // one frame size for every zoom level
    const {W, H} = room(w, main, stage, 300);
    FW = Math.max(160, W - 36); FH = Math.max(140, H - 18); PW = FW - GUT; PH = FH - GUT;
  }
  const wantPx = () => Math.max(128, Math.min(768, Math.ceil(Math.max(PW, PH) / 64) * 64));

  function stacked() {                                        // weight edits already on the Stack for this tensor
    const out = [];
    for (const iv of (!file && store.state.stack) || []) if (iv.kind === 'weight_edit' && normName(iv.params?.param) === normName(name)) for (const [r, c, d] of iv.params.edits || []) out.push([r, c, d, iv.enabled]);
    return out;
  }

  const fail = e => { if (file && !D) box.classList.add('wv-failed'); load.hidden = false; load.classList.add('err'); load.textContent = e.message; };
  async function fetchRegion() {
    const my = ++tok; load.hidden = false; load.classList.remove('err'); load.textContent = 'loading…';
    layout(); maxpx = wantPx();
    try {
      const qs = new URLSearchParams({name, r0: reg.r0, c0: reg.c0, rows: reg.rows, cols: reg.cols, maxpx, mode: 'mean', thr: thrAbs(), ...(E ? {expert} : {})});
      const d = await api(`/api/model/tensor_img?${qs}`);
      if (my !== tok) return;
      gmax = d.gmax;
      const n = d.h * d.w;
      D = {...d, vals: decode(d.b64, n), mag: decode(d.mag, n), frac: d.frac ? Uint8Array.from(atob(d.frac), ch => ch.charCodeAt(0)) : null}; reg = {r0: d.r0, c0: d.c0, rows: d.rows, cols: d.cols};
      strips = null; load.hidden = true; draw(); fitSide(w, main, side);
      if ((D.fy > 1 || D.fx > 1) && Math.abs(thrAbs() - D.thr) > 1e-9 * (gmax || 1)) refetch();      // the slider moved while this was loading (or gmax was unknown)
    } catch (e) { if (my === tok) fail(e); }
  }
  const refetch = () => { clearTimeout(timer); timer = setTimeout(fetchRegion, 90); };

  // mean |w| of each visible row / column, stretched min..max so that the strong ones stand out of the noise
  function makeStrips() {
    const {h, w: W, mag} = D, rm = new Float32Array(h), cm = new Float32Array(W);
    for (let i = 0; i < h; i++) for (let j = 0; j < W; j++) { const m = mag[i * W + j]; rm[i] += m / W; cm[j] += m / h; }
    const paint = (cvs, arr, cw, ch) => {
      let lo = Infinity, hi = -Infinity; for (const v of arr) { if (v < lo) lo = v; if (v > hi) hi = v; }
      cvs.width = cw; cvs.height = ch;
      const c2 = cvs.getContext('2d'), img = c2.createImageData(cw, ch);
      arr.forEach((v, i) => { const t = hi > lo ? (v - lo) / (hi - lo) : 0; img.data.set([26 + 217 * t, 26 + 214 * t, 30 + 204 * t, 255], i * 4); });
      c2.putImageData(img, 0, 0);
    };
    paint(offR, rm, 1, h); paint(offC, cm, W, 1);
    strips = {rows: rm, cols: cm};
  }

  function draw() {
    if (!D) return;
    layout();
    const sx = PW / D.w, sy = PH / D.h, blocks = D.fy > 1 || D.fx > 1, scale = D.scale || D.gmax || 1;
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
      const k = m > 0 ? .5 + .5 * v / m : .5;            // hue: 1 = block all positive, 0 = all negative, in between = mixed signs (blur towards neutral)
      const r = 255 + (90 - 255) * k, g = 165 + (215 - 165) * k, b = 70 + (255 - 70) * k;
      px[o] = 20 + (r - 20) * t; px[o + 1] = 22 + (g - 22) * t; px[o + 2] = 30 + (b - 30) * t; px[o + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    cv.width = FW; cv.height = FH; cv.style.width = `${FW}px`; cv.style.height = `${FH}px`;
    ctx.fillStyle = css('--bg') || '#10131a'; ctx.fillRect(0, 0, FW, FH);
    ctx.imageSmoothingEnabled = D.w > PW || D.h > PH;          // shrinking with nearest-neighbour would drop whole rows
    ctx.drawImage(off, GUT, GUT, PW, PH);
    if (thr > 0 && Math.min(sx, sy) < 4 && shown < .01 * D.vals.length) {     // a few lit cells of 1-2 px were nearly invisible: draw each as a dot of at least 4 px at full strength
      ctx.save(); ctx.beginPath(); ctx.rect(GUT, GUT, PW, PH); ctx.clip();
      const dw = Math.max(4, sx), dh = Math.max(4, sy);
      for (let i = 0; i < D.vals.length; i++) {
        const o = i * 4; if (!px[o + 3]) continue;
        const mx = Math.max(px[o], px[o + 1], px[o + 2], 1), u = 255 / mx;
        ctx.fillStyle = `rgb(${px[o] * u | 0},${px[o + 1] * u | 0},${px[o + 2] * u | 0})`;
        ctx.fillRect(GUT + (i % D.w + .5) * sx - dw / 2, GUT + (Math.floor(i / D.w) + .5) * sy - dh / 2, dw, dh);
      }
      ctx.restore();
    }
    if (!strips) makeStrips();
    ctx.imageSmoothingEnabled = D.w > PW || D.h > PH;
    ctx.drawImage(offC, GUT, 0, PW, GUT - 2); ctx.drawImage(offR, 0, GUT, GUT - 2, PH);
    ctx.save(); ctx.translate(GUT, GUT);
    ctx.beginPath(); ctx.rect(0, 0, PW, PH); ctx.clip();
    const wx = sx / D.fx, wy = sy / D.fy;                     // screen px per weight
    // head split lines
    if (heads) {
      ctx.strokeStyle = 'rgba(255,255,255,.55)'; ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.font = '10px sans-serif'; ctx.lineWidth = 1;
      for (let h = 0; h < heads.count; h++) {
        const start = h * heads.size, end = start + heads.size;
        if (heads.axis === 'rows') {
          const y = (start - reg.r0) * wy;
          if (h && y > 0 && y < PH) { ctx.beginPath(); ctx.moveTo(0, y + .5); ctx.lineTo(PW, y + .5); ctx.stroke(); }
          const yc = ((start + end) / 2 - reg.r0) * wy; if (yc > 6 && yc < PH - 4 && h % Math.ceil(11 / (heads.size * wy)) === 0) ctx.fillText(headName(h), 3, yc + 3);
        } else {
          const x = (start - reg.c0) * wx;
          if (h && x > 0 && x < PW) { ctx.beginPath(); ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, PH); ctx.stroke(); }
          const xc = ((start + end) / 2 - reg.c0) * wx; if (xc > 8 && xc < PW - 8) ctx.fillText(headName(h), xc - 6, 11);
        }
      }
    }
    // markers: stacked edits (blue), pending edits (orange), selection (white), a row / column picked from a list (green)
    const mark = (r, c, col, lw) => {
      const x = (c - reg.c0) * wx, y = (r - reg.r0) * wy, bw = Math.max(wx, 5), bh = Math.max(wy, 5);
      if (x < -bw || y < -bh || x > PW || y > PH) return;
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x - (bw - wx) / 2, y - (bh - wy) / 2, bw, bh);
    };
    stacked().forEach(([r, c, , en]) => mark(r, c, en ? '#5aa9ff' : '#667', 2));
    pending.forEach(p => mark(p.r, p.c, '#ffb347', 2));
    if (sel) mark(sel.r, sel.c, '#fff', 2);
    if (flash) {
      ctx.strokeStyle = '#9fd27a'; ctx.lineWidth = 2;
      if (flash.axis === 'rows') ctx.strokeRect(1, (flash.i - reg.r0) * wy - 1, PW - 2, Math.max(wy, 3) + 2);
      else ctx.strokeRect((flash.i - reg.c0) * wx - 1, 1, Math.max(wx, 3) + 2, PH - 2);
    }
    ctx.restore();
    q('.wv-r0').textContent = reg.r0; q('.wv-r1').textContent = reg.r0 + reg.rows - 1; q('.wv-c0').textContent = reg.c0; q('.wv-c1').textContent = reg.c0 + reg.cols - 1;
    q('.wv-ax').style.width = `${FW}px`; q('.wv-ay').style.height = `${FH}px`;
    const nW = D.n_tot || D.rows * D.cols;
    thrV.textContent = thrAbs() ? (!blocks || useFrac ? `${+thrAbs().toPrecision(3)} (${(blocks ? D.n_ge : shown).toLocaleString('en-US')} of ${nW.toLocaleString('en-US')} shown)` : `${+thrAbs().toPrecision(3)} (updating…)`) : 'off';
    const end = +(blocks ? D.bhi : scale).toPrecision(3);
    keyBox.innerHTML = thr > 0 && blocks ? `<span class="faint">lit = the block holds weights ≥ the value${sx * sy < 16 ? ' (drawn larger than they are)' : ''} · zoom in to see each one's sign</span>` : colorKey(`−${end}`, `+${end}`, [blocks ? 'block mean |w|' : '', gmax > (blocks ? D.bhi : scale) ? `clipped, max |w| ${+gmax.toPrecision(3)}` : ''].filter(Boolean).join(' · '));
    meta.innerHTML = `${esc(name)} · ${asGrid ? `[${shape.join('×')}] viewed as ${R}×${C} (row-major)` : `${R}×${C}`} ${esc(D.dtype)} · showing rows ${reg.r0}–${reg.r0 + reg.rows - 1}, cols ${reg.c0}–${reg.c0 + reg.cols - 1} · `
      + (!blocks ? 'one cell = one weight' : `one cell = the average of a ${D.fy}×${D.fx} block`);
  }

  const at = ev => {                                          // pointer -> picture pixels, weight indices, or a strength strip
    const b = cv.getBoundingClientRect(), x = (ev.clientX - b.left - cv.clientLeft) * cv.width / cv.clientWidth - GUT, y = (ev.clientY - b.top - cv.clientTop) * cv.height / cv.clientHeight - GUT;
    const ix = Math.floor(x / PW * D.w), iy = Math.floor(y / PH * D.h), inX = ix >= 0 && ix < D.w, inY = iy >= 0 && iy < D.h;
    return {x, y, ix, iy, r: reg.r0 + iy * D.fy, c: reg.c0 + ix * D.fx, v: inX && inY ? D.vals[iy * D.w + ix] : undefined, inside: inX && inY,
      strip: y < 0 && inX ? 'cols' : x < 0 && inY ? 'rows' : null};
  };

  // ---- moving around
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function show(rows, cols, r, c, fy = .5, fx = .5) {        // rows x cols with weight (r, c) at fraction (fy, fx) of the frame
    rows = clamp(Math.round(rows), Math.min(8, R), R); cols = clamp(Math.round(cols), Math.min(8, C), C);
    reg = {rows, cols, r0: clamp(Math.round(r - fy * rows), 0, R - rows), c0: clamp(Math.round(c - fx * cols), 0, C - cols)};
    refetch();
  }
  function zoom(Z, fx = .5, fy = .5) {                       // Z > 1 = in: the axis with the narrower cells shrinks faster, until the cells are square
    let rows = reg.rows / Z, cols = reg.cols / Z;
    if (Z > 1) {
      const a = PW / reg.cols, b = PH / reg.rows, m = Math.min(a, b), t = m * Z, g = Math.pow(Z, .3);
      cols = PW / (a === m ? t : Math.max(a * g, t)); rows = PH / (b === m ? t : Math.max(b * g, t));
      cols = Math.min(cols, reg.cols); rows = Math.min(rows, reg.rows);
    }
    show(rows, cols, reg.r0 + fy * reg.rows, reg.c0 + fx * reg.cols, fy, fx);
  }
  const reset = () => { reg = whole(); if (hs) { hs.value = ''; refreshScope(); } refetch(); };
  function flashLine(axis, i) {                              // zoom one row / column in and light it up for a moment
    flash = {axis, i};
    if (axis === 'rows') show(Math.min(R, PH / 14), reg.cols, i, reg.c0 + reg.cols / 2);
    else show(reg.rows, Math.min(C, PW / 14), reg.r0 + reg.rows / 2, i);
    const f = flash; setTimeout(() => { if (flash === f) { flash = null; draw(); } }, 2500);
    draw();
  }
  function goWeight(r, c, v) { sel = {r, c, v}; flash = null; show(PH / 16, PW / 16, r + .5, c + .5); showSel(); draw(); }

  cv.addEventListener('wheel', ev => {
    if (!D) return; ev.preventDefault();
    const p = at(ev);
    zoom(ev.deltaY < 0 ? 1 / .6 : .6, clamp(p.x / PW, 0, 1), clamp(p.y / PH, 0, 1));
  }, {passive: false});
  let drag = null;
  cv.addEventListener('pointerdown', ev => { drag = {x: ev.clientX, y: ev.clientY, r0: reg.r0, c0: reg.c0, moved: false}; cv.setPointerCapture(ev.pointerId); });
  cv.addEventListener('pointermove', ev => {
    if (!D) return;
    if (drag) {
      const dx = (ev.clientX - drag.x) / PW * reg.cols, dy = (ev.clientY - drag.y) / PH * reg.rows;
      if (Math.abs(ev.clientX - drag.x) + Math.abs(ev.clientY - drag.y) > 4) drag.moved = true;
      if (drag.moved) { reg = {...reg, r0: clamp(Math.round(drag.r0 - dy), 0, R - reg.rows), c0: clamp(Math.round(drag.c0 - dx), 0, C - reg.cols)}; refetch(); }
      return;
    }
    const p = at(ev);
    cv.style.cursor = p.strip ? 'pointer' : '';
    if (p.strip && strips) {
      const rows = p.strip === 'rows', i = rows ? p.r : p.c, f = rows ? D.fy : D.fx, n = rows ? R : C;
      read.textContent = `${rows ? yWord : xWord}${f > 1 ? `s ${i}–${Math.min(n, i + f) - 1}` : ` ${i}`}: mean |w| = ${num(strips[p.strip][rows ? p.iy : p.ix])}`;
    } else if (p.inside)
      read.textContent = (D.fy === 1 && D.fx === 1) ? `[${cellName(p.r, p.c)}] = ${p.v}` : `block at [${yWord} ${p.r}, ${xWord} ${p.c}]: mean w = ${num(p.v)}, mean |w| = ${num(D.mag[p.iy * D.w + p.ix])}`;
  });
  cv.addEventListener('pointerup', ev => {
    const d = drag; drag = null;
    if (!d || d.moved || !D) return;
    const p = at(ev);
    if (p.strip) return flashLine(p.strip, p.strip === 'rows' ? Math.min(R - 1, p.r + (D.fy >> 1)) : Math.min(C - 1, p.c + (D.fx >> 1)));
    if (!p.inside) return;
    if (D.fy !== 1 || D.fx !== 1) return show(48, 48 * PW / PH, p.r + D.fy / 2, p.c + D.fx / 2);     // a block: zoom into it, cells roughly square
    sel = {r: p.r, c: p.c, v: p.v}; showSel(); draw(); side.scrollTop = 0;
  });
  cv.addEventListener('pointercancel', () => { drag = null; });
  cv.addEventListener('dblclick', reset);
  q('.zin').onclick = () => zoom(1 / .6); q('.zout').onclick = () => zoom(.6); q('.reset').onclick = reset;
  thrIn.addEventListener('input', () => { draw(); if (D && (D.fy > 1 || D.fx > 1)) refetch(); });      // blocks need the server's per-block fraction for the new threshold
  if (hs) hs.onchange = () => {
    if (hs.value === '') { reg = whole(); }
    else { const h = +hs.value; reg = heads.axis === 'rows' ? {r0: h * heads.size, c0: 0, rows: heads.size, cols: C} : {r0: 0, c0: h * heads.size, rows: R, cols: heads.size}; }
    refetch();
  };
  if (E) {                                                    // the picked expert is shared with the layer's other expert views (weights and output)
    const layer = +(/\.layers?\.(\d+)\./.exec(name)?.[1] ?? -1), pickExpert = v => { expert = v; sel = null; flash = null; showSel(); reg = whole(); fetchRegion(); fetchTop(); };
    q('.exp').addEventListener('change', e => { pickExpert(+e.target.value); store.state.expertHint = expert; store.emit('expert', {layer, expert}); });
    const offExp = store.on('expert', x => {
      if (!box.isConnected) return offExp();
      if (x.layer === layer && x.expert !== expert && x.expert < E) { q('.exp').value = x.expert; pickExpert(x.expert); }
    });
  }

  // ---- where to look: the largest weights, rows and columns of the whole tensor
  const axisLabel = (axis, i) => (heads && heads.axis === axis ? `${headName(Math.floor(i / heads.size))}·${i % heads.size}` : `${axis === 'rows' ? yWord : xWord} ${i}`);
  const cellName = (r, c) => (asGrid ? `dim ${r * C + c}` : `${axisLabel('rows', r)}, ${axisLabel('cols', c)}`);      // a vector folded into a grid: its own index, not the grid's row / column
  let topReq = 0;
  async function fetchTop() {
    const my = ++topReq; top = null; topBox.innerHTML = '<span class="faint">reading…</span>';
    try {
      const d = await api(`/api/model/tensor_top?${new URLSearchParams({name, k: 8, ...(E ? {expert} : {})})}`);
      if (my !== topReq) return;
      top = d;
      const line = (axis, list, median) => list.map(([i, v]) => `<button type="button" class="vk-item" data-axis="${axis}" data-i="${i}" title="norm ${num(v)}"><span>${esc(axisLabel(axis, i))}</span><code>${median > 0 ? `${(v / median).toPrecision(3)}× median` : num(v)}</code></button>`).join('');
      topBox.innerHTML = `<div class="vk-lab">largest ${asGrid ? 'values' : 'weights'}</div>${d.weights.map(([r, c, v], k) => `<button type="button" class="vk-item" data-k="${k}"><span>${esc(cellName(r, c))}</span><code>${num(v)}</code></button>`).join('')}${asGrid ? '' : `
        <div class="vk-lab">strongest rows (${esc(yName)})</div>${line('rows', d.rows, d.row_median)}
        <div class="vk-lab">strongest columns (${esc(xName)})</div>${line('cols', d.cols, d.col_median)}`}`;
      topBox.querySelectorAll('[data-k]').forEach(b => { b.onclick = () => goWeight(...d.weights[+b.dataset.k]); });
      topBox.querySelectorAll('[data-axis]').forEach(b => { b.onclick = () => flashLine(b.dataset.axis, +b.dataset.i); });
      if (sel) showSel();
    } catch (e) { if (my === topReq) topBox.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  }

  // ---- change a weight -> pending list -> confirm -> Stack
  // MLP weights: a row of gate/up_proj or a column of down_proj IS one neuron, so offer neuron-level Stack edits too
  // vision blocks: the same box on site vis_mlp_neurons (block number after the encoder's layers path), without the token lists
  const vm = isVisName(name) ? unwrap(name).slice(visPath().length + 1).match(/^(\d+)\.mlp\.((gate|up|down)_proj|(linear_)?fc[12])\.weight$/) : null;
  const mlpM = file ? null : vm ? [vm[0], vm[1], vm[3] || (vm[2].endsWith('2') ? 'down' : 'up')] : isVisName(name) ? null : name.match(/\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$/);
  const site = vm ? 'vis_mlp_neurons' : 'mlp_neurons', tag = vm ? 'V' : 'L';
  function neuronBox() {
    if (!mlpM || !sel) return '';
    const L = mlpM[1], N = mlpM[2] === 'down' ? sel.c : sel.r;
    return `<div class="wv-neuron"><h5>neuron ${tag}${L}#${N}</h5>${vm || isDit(store.state.structure) ? '' : '<div class="wv-writes"></div>'}
      <p class="faint">Edit the whole unit, not this one weight (added to the Stack):</p>
      <div class="vk-row"><button type="button" data-n="zero">zero</button></div>
      <div class="vk-row"><button type="button" data-n="scale">scale ×</button><input type="number" step="any" class="nf" value="2"></div>
      <div class="vk-row"><button type="button" data-n="set">set to</button><input type="number" step="any" class="nvv" value="0"></div>
      ${w.focusNeuron ? '<div class="vk-row"><button type="button" class="see">see this neuron\'s output</button></div>' : ''}</div>`;
  }
  function wireNeuron() {
    const L = mlpM?.[1]; if (!L || !sel) return;
    const N = mlpM[2] === 'down' ? sel.c : sel.r;
    if (!vm && !isDit(store.state.structure)) writesToward(selBox.querySelector('.wv-writes'), +L, N);
    selBox.querySelector('.see')?.addEventListener('click', () => w.focusNeuron?.(N));
    selBox.querySelectorAll('[data-n]').forEach(b => b.onclick = async () => {
      const k = b.dataset.n, inp = {layers: L, site, dims: String(N)};
      if (k === 'zero') inp.kind = 'zero';
      else if (k === 'scale') { inp.kind = 'scale'; inp.factor = parseFloat(selBox.querySelector('.nf').value); }
      else { inp.kind = 'set_dims'; inp.dim_values = String(parseFloat(selBox.querySelector('.nvv').value)); }
      const ok = await confirmDialog('Confirm neuron change', `${k === 'zero' ? 'Zero' : k === 'scale' ? `Scale by ${inp.factor}` : `Set to ${inp.dim_values}`} neuron ${tag}${L}#${N} (MLP, all ${vm ? 'patches' : 'positions'}) and add it to the Stack?`, 'Add to stack', false);
      if (!ok) return;
      try { await runTool('stack_add', inp); toast(`added neuron edit ${tag}${L}#${N} to the stack`); poll(); } catch (e) { toast(e.message, 'err'); }
    });
  }
  function showSel() {
    if (!sel) { selBox.hidden = true; return; }
    const key = `${sel.r},${sel.c}`, cur = pending.get(key)?.val ?? sel.v;
    const rel = top?.mean_abs > 0 ? `<div class="muted">${(Math.abs(sel.v) / top.mean_abs).toPrecision(3)}× the tensor's mean |w|</div>` : '';
    selBox.hidden = false;
    selBox.innerHTML = `<h5>${esc(cellName(sel.r, sel.c))}</h5><div><code class="vk-val">${num(sel.v)}</code> <span class="faint">[row ${sel.r}, col ${sel.c}]</span></div>${rel}`
      + (editable ? `<div class="vk-row"><label>new value <input type="number" step="any" class="nv" value="${cur}"></label> <button type="button" class="addp">Add to pending</button></div>` : '') + neuronBox();
    wireNeuron();
    if (!editable) return;
    selBox.querySelector('.addp').onclick = () => {
      const nv = parseFloat(selBox.querySelector('.nv').value);
      if (isNaN(nv)) return toast('type a number', 'err');
      if (nv === sel.v) { if (!pending.delete(key)) toast('that is already the value: type a different number first'); } else pending.set(key, {r: sel.r, c: sel.c, cur: sel.v, val: nv});
      renderPending(); draw();
    };
    selBox.querySelector('.nv').addEventListener('keydown', ev => { if (ev.key === 'Enter') { ev.preventDefault(); selBox.querySelector('.addp').click(); } });
  }
  function renderPending() {
    pendBox.hidden = !pending.size;
    if (!pending.size) return;
    pendBox.innerHTML = `<b>${pending.size} pending change(s)</b> <span class="faint">(not applied yet)</span><ul>${[...pending.values()].map(p =>
      `<li>[${p.r}, ${p.c}] ${num(p.cur)} → ${p.val} <span class="faint">(Δ ${+(p.val - p.cur).toPrecision(4)})</span> <button type="button" class="link" data-k="${p.r},${p.c}">×</button></li>`).join('')}</ul>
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

  // ---- the slider as an edit: zero the weights below (or at and above) the value, for the whole tensor or the chosen head block
  const zero = q('.wv-zero');
  let refreshScope = () => {};
  if (zero) {
    const scopeEl = zero.querySelector('.wv-pscope'), pb = zero.querySelector('.prune'), above = () => zero.querySelector('input:checked').value === 'above';
    const scope = () => {
      const h = hs && hs.value !== '' ? +hs.value : null;
      if (h === null || !heads) return {rows: '', cols: '', text: 'whole tensor', reg: whole()};
      const a = h * heads.size, b = a + heads.size;
      return heads.axis === 'rows' ? {rows: `${a}-${b}`, cols: '', text: `head ${headName(h)} only (rows ${a}-${b})`, reg: {r0: a, c0: 0, rows: heads.size, cols: C}}
        : {rows: '', cols: `${a}-${b}`, text: `head ${headName(h)} only (columns ${a}-${b})`, reg: {r0: 0, c0: a, rows: R, cols: heads.size}};
    };
    let ct = 0, cn = 0;
    refreshScope = () => {
      const t = thrAbs(), sc = scope(), my = ++cn, inv = above();
      pb.disabled = !(t > 0); clearTimeout(ct);
      if (!(t > 0)) { scopeEl.textContent = `${sc.text} · move the slider above 0 first`; return; }
      scopeEl.textContent = `${sc.text} · counting…`;
      if (!zero.open) return;
      ct = setTimeout(async () => {                              // exact count over the whole scope: one small picture of it with this threshold
        try {
          const d = await api(`/api/model/tensor_img?${new URLSearchParams({name, ...sc.reg, maxpx: 16, mode: 'mean', thr: t})}`);
          if (my !== cn) return;
          const n = inv ? d.n_ge : d.n_tot - d.n_ge;
          scopeEl.textContent = `${sc.text} · ${n.toLocaleString()} of ${d.n_tot.toLocaleString()} weights (${n && n < d.n_tot && 100 * n / d.n_tot > 99.9 ? '>99.9' : +(100 * n / d.n_tot).toPrecision(3)}%) have |w| ${inv ? '≥' : '<'} ${+t.toPrecision(3)}`;
        } catch (e) { if (my === cn) scopeEl.textContent = e.message; }
      }, 300);
    };
    thrIn.addEventListener('input', refreshScope); zero.addEventListener('change', refreshScope); zero.addEventListener('toggle', refreshScope); hs?.addEventListener('change', refreshScope); refreshScope();
    pb.onclick = async () => {
      const thr = thrAbs(), sc = scope(), inv = above();
      if (!(thr > 0)) return toast('move the slider above 0 first', 'err');
      const ok = await confirmDialog('Confirm weight limit', `Zero every weight in ${name} (${sc.text}) with |w| ${inv ? '≥' : '<'} ${+thr.toPrecision(3)} and add that to the Stack? The stored weights are not modified; switch it off or remove it from the Stack any time.`, 'Add to stack', false);
      if (!ok) return;
      try {
        const r = await runTool('stack_weight_mask', {param: name, threshold: thr, invert: inv, rows: sc.rows, cols: sc.cols});
        toast(r.text || 'added the weight limit to the stack'); poll();
      } catch (e) { toast(e.message, 'err'); }
    };
  }

  const relayout = () => {
    if (!D) return;
    draw(); fitSide(w, main, side); draw();
    if (wantPx() !== maxpx) refetch();
  };
  w.tensorReload.push(relayout);
  onResize(box, w, relayout);
  const hh = store.state.headHint;                               // opened from a head box in the 3D scene: start on that head
  if (hs && hh && name.includes(`.layers.${hh.layer}.`)) { hs.value = String(hh.head); store.state.headHint = null; hs.onchange(); refreshScope(); } else refetch();
  fetchTop();
  return box;
}
