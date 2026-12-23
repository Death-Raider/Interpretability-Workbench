// "Output" view of a component, the counterpart of the weight view (wview.js): instead of the weights it shows what the component produced for a
// prompt, one cell per unit (MLP neuron / attention-head dimension / residual dim) for one token, the last token, or the largest over all tokens.
// Next to the picture: a card about one unit (its value at every token, the tokens an MLP neuron writes toward / against), the strongest units, and
// the edit box. Click a cell to pick / unpick it, drag a box to pick, right-click or right-drag to unpick (with one row per head, a head's name stands
// for the whole head), or let the slider pick everything above a size; "Add to Stack" then scales the picked units
// (x0 = switch them off, the same as neuron ablation) on that component's site, or, inverted, everything EXCEPT them. The edit is a removable Stack
// item, and the picture is re-read with the Stack applied so the effect shows up right here.
// "Add to pattern" instead keeps the picks here with their multiplier (filled cells); picks with other multipliers can follow, and "Add to Stack"
// then makes ONE item with a factor per unit (params factors). The pattern lives in this view, i.e. it belongs to one layer and site.
// expert_neurons (mixture of experts): the hidden neurons of ONE expert, picked here (shared with the weight view); the tokens the router really sent to it
// are marked with their routing weight, and Add to Stack makes expert_scale items.
// Vision-encoder blocks (vis_mlp_neurons / vis_attn_heads, vision-language models) use the same view for the active IMAGE: a patch choice instead of the prompt
// and token, and in the unit card where in the picture the unit is active (patchpic.js) instead of the per-token bars.
import {api, runTool} from './api.js';
import {store, poll} from './store.js';
import {esc, toast} from './ui.js';
import {decode} from './wview.js';
import {room, fitSide, onResize, colorKey, writesToward} from './viewkit.js';
import {patchPic} from './patchpic.js';

const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const fmt = v => (Math.abs(v) >= 100 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(2) : (+v.toPrecision(3)).toString());
const tokText = t => String(t ?? '').replace(/\n/g, '⏎');

/** site: mlp_neurons | attn_heads | attn_out | mlp_out | expert_neurons, vis_mlp_neurons | vis_attn_heads (layer = vision block), or proj_out (the projector, layer 0);  unit: what one cell is called ("neuron", "head dim", "dim"). */
export function outputView(layer, site, unit, w) {
  const proj = site === 'proj_out', vis = proj || site.startsWith('vis_'), neurons = site === 'mlp_neurons', moe = site === 'expert_neurons';
  const E = moe ? (store.state.structure?.layers?.[layer]?.modules || []).find(x => x.moe)?.moe.num_experts || 1 : 0;
  let expert = moe ? Math.max(0, Math.min(E - 1, +(store.state.expertHint ?? 0) || 0)) : -1;
  const atName = () => (proj ? 'projector' : moe ? `L${layer}·E${expert}` : `${vis ? 'V' : 'L'}${layer}`);
  let hd = (vis ? store.state.structure?.vision?.head_dim : store.state.structure?.head_dim) || 0;
  const box = el('div', 'insp-tensor ov');
  box.innerHTML = `
    <div class="wv-ctl">
      ${vis ? '<label>patch <select class="ov-patch"><option value="max">strongest over all patches</option><option value="mean">average over all patches</option></select></label>'
        : `${moe ? `<label>expert <select class="ov-exp">${[...Array(E).keys()].map(i => `<option value="${i}"${i === expert ? ' selected' : ''}>E${i}</option>`).join('')}</select></label>` : ''}<label>prompt <input type="text" class="ov-prompt" size="26"></label>
      <label>token <select class="ov-tok"></select></label>`}
      <label title="Read the output with the Stack's edits applied, so a change shows up here"><input type="checkbox" class="ov-stack" checked> with the Stack</label>
      <button type="button" class="ov-reload">read again</button>
      ${vis ? '<span class="muted ov-img"></span>' : ''}
    </div>
    ${moe ? '<div class="insp-readout muted ov-sent" aria-live="polite"></div>' : ''}
    <div class="vk-cols">
      <div class="vk-main">
        <div class="wv-ctl"><label class="wv-thr">pick every ${unit} with |value| ≥ <input type="range" class="ov-thr" min="0" max="100" step="0.5" value="0"> <b class="ov-thrv">off</b></label></div>
        <div class="wv-stage"><canvas class="wv-cv ov-cv"></canvas><span class="wv-loading muted">reading…</span></div>
        <div class="vk-key"></div>
        <div class="vk-row ov-picks"><span class="ov-count"><b>0</b> picked</span><button type="button" class="ov-unpick" disabled>clear</button></div>
        <div class="insp-readout muted ov-read" aria-live="polite"></div>
      </div>
      <div class="vk-side scroll">
        <div class="vk-card ov-card" hidden></div>
        <div class="vk-card"><h5>Strongest ${unit}s</h5><div class="ov-top"></div></div>
        <div class="vk-card ov-act off">
          <div class="vk-row"><span class="ov-count"><b>0</b> picked</span> · <label>multiply by <input type="number" step="any" class="nf ov-factor" value="0" title="0 = switch them off (ablation); 0.5 = halve; 2 = double"></label></div>
          <div class="vk-row"><button type="button" data-f="0">off (×0)</button><button type="button" data-f="0.5">half</button><button type="button" data-f="2">double</button></div>
          <div class="vk-row"><select class="ov-pos">${vis ? '<option value="all">all patches</option>' : '<option value="all">all positions</option><option value="last">last position only</option>'}</select>
            <label><input type="checkbox" class="ov-inv"> all <i>except</i> the picks</label></div>
          <div class="vk-row"><button type="button" class="ov-add primary">Add to Stack</button><button type="button" class="ov-patadd" title="Keep these picks with this multiplier, then pick more with another one; Add to Stack makes one item of all of them">Add to pattern</button><button type="button" class="ov-clear">clear picks</button></div>
          <div class="ov-pat" hidden>
            <div class="vk-row ov-patline"><span><span class="ov-pattext"></span>&nbsp;· <button type="button" class="link ov-patclear">clear</button></span></div>
            <div class="vk-row"><input type="text" class="ov-patname" size="18" placeholder="name (optional)" aria-label="pattern name"><button type="button" class="ov-patsave" title="Save the pattern as a saved stack; the Stack is not changed">save</button></div>
          </div>
        </div>
      </div>
    </div>
    <div class="insp-stats muted ov-meta"></div>`;
  const q = s => box.querySelector(s);
  const cv = q('.ov-cv'), ctx = cv.getContext('2d'), load = q('.wv-loading'), read = q('.ov-read'), main = q('.vk-main'), side = q('.vk-side'), stage = q('.wv-stage'),
    promptIn = q('.ov-prompt'), tokSel = q('.ov-tok'), patchSel = q('.ov-patch'), posSel = q('.ov-pos'), stackCk = q('.ov-stack'), thr = q('.ov-thr'), thrV = q('.ov-thrv'), countEls = box.querySelectorAll('.ov-count b'), unpick = q('.ov-unpick'),
    meta = q('.ov-meta'), invCk = q('.ov-inv'), card = q('.ov-card'), topBox = q('.ov-top'), act = q('.ov-act'), keyBox = q('.vk-key'), patBox = q('.ov-pat'), patText = q('.ov-pattext'), patName = q('.ov-patname');
  const pat = new Map();                                        // the pattern: unit -> multiplier
  let saving = false;
  if (!vis) promptIn.value = store.state.moe?.prompt || 'The capital of France is';
  const maps = new Map();                                       // vision: unit -> its map over the patches, for what the grid shows now
  let mapTimer = 0, askedImage = null;
  const pic = vis ? patchPic((r, c) => choosePatch(`${r},${c}`)) : null;
  let D = null, vals = null, view = null, pick = new Set(), req = 0, drag = null, adding = false, G = null, top = [], focus = -1, chosen = false, hover = -1;

  const stacked = () => {                                       // units already scaled / zeroed on this site by a Stack item
    const s = new Map();
    for (const iv of store.state.stack || []) {
      if (!iv.enabled || iv.layer !== layer) continue;
      if (moe ? iv.kind !== 'expert_scale' || iv.params?.expert !== expert : iv.site !== site || !['scale', 'zero'].includes(iv.kind)) continue;
      const fs = iv.kind === 'zero' ? null : iv.params?.factors, one = iv.kind === 'zero' ? 0 : iv.params?.factor;
      const dims = iv.params?.dims || (moe && D ? [...Array(D.n).keys()] : []);                   // an expert item without dims = all its neurons
      dims.forEach((d, k) => s.set(d, (s.get(d) ?? 1) * (fs ? fs[k] : one)));                     // several items on one unit multiply
    }
    return s;
  };
  const stackKind = f => (f === 0 ? 'off' : Math.abs(f) < 1 ? 'low' : f === 1 ? null : 'up');   // off / reduced / boosted or flipped
  const stackColor = k => {                                     // the Stack tags' and 3D scene's colours (tokens.css); off = light grey
    const v = {low: '--ablate', up: '--modified'}[k];
    return v ? getComputedStyle(document.documentElement).getPropertyValue(v).trim() : '#e6e6e6';
  };
  const stackText = (on, i) => (on.has(i) && on.get(i) !== 1 ? ` · Stack ×${fmt(on.get(i))}` : '') + (pat.has(i) ? ` · pattern ×${fmt(pat.get(i))}` : '');
  function stackKey(on) {                                       // "on the Stack: 630 off (×0) · 697 reduced · 12 boosted"
    const parts = [['off', 'off (×0)'], ['low', 'reduced'], ['up', 'boosted']].map(([kind, name]) => {
      const k = [...on].filter(([i, f]) => i < D.n && stackKind(f) === kind).length;
      return k ? `<span style="color:${stackColor(kind)}">${k} ${name}</span>` : '';
    }).filter(Boolean);
    return parts.length ? ` · on the Stack: ${parts.join(' · ')}` : '';
  }
  const headed = () => (site === 'attn_heads' || site === 'vis_attn_heads') && hd > 0 && D.n % hd === 0;
  const hint = () => `click = pick one ${unit} · drag = pick a box · right-drag = unpick${D && headed() ? " · click a head's name = pick the whole head" : ''}`;
  const uname = i => (headed() ? `H${Math.floor(i / hd)}·${i % hd}` : `#${i}`);
  const patchText = () => (Array.isArray(D.patch) ? `at patch (${D.patch.join(',')})` : D.patch === 'mean' ? 'average over all patches' : 'strongest over all patches');
  const tokAt = () => (tokSel.value === 'max' ? -1 : tokSel.value === 'last' ? D.T - 1 : +tokSel.value);

  function pickView() {                                         // the n values drawn: one token, or the signed largest over all tokens
    const {T, n} = D, t = vis ? 0 : tokAt();                    // vision: the server already picked the patch(es), T = 1
    if (t < 0) {
      view = new Float32Array(n);
      for (let j = 0; j < n; j++) { let b = 0; for (let i = 0; i < T; i++) { const v = vals[i * n + j]; if (Math.abs(v) > Math.abs(b)) b = v; } view[j] = b; }
    } else view = vals.subarray(t * n, (t + 1) * n);
    top = Array.from({length: n}, (_, i) => i).sort((a, b) => Math.abs(view[b]) - Math.abs(view[a])).slice(0, 12);
    if (!chosen || focus < 0 || focus >= n) focus = top[0] ?? -1;   // nothing chosen yet: the strongest unit
  }
  const vmax = () => Math.max(1e-9, Math.abs(view[top[0]] ?? 0));
  const thrAbs = () => (+thr.value / 100) * vmax();
  function clip() {                                             // brightness = the 99.5th percentile of |value|: one outlier must not turn the rest black
    const a = Float32Array.from(view, Math.abs).sort(), p = a[Math.floor(.995 * (a.length - 1))];
    return p > 0 ? p : vmax();
  }

  function geom() {
    const n = D.n, {W, H} = room(w, main, stage), wide = Math.max(200, W - 2);
    if (headed()) {                                             // one row per head, cells stretched to fill
      const rows = n / hd, L = 30, ch = Math.max(3, Math.min(48, H / rows));
      return {L, cols: hd, rows, cw: (wide - L) / hd, ch, W: wide, H: Math.round(rows * ch)};
    }
    let cols = 1, cs = 0;                                       // the column count that gives the largest cells that fit
    for (let c = 1; c <= Math.min(n, wide); c++) { const s = Math.floor(Math.min(wide / c, H / Math.ceil(n / c))); if (s >= cs) { cs = s; cols = c; } }
    if (cs < 1) { cs = Math.sqrt(wide * H / n) * .98; cols = Math.max(1, Math.floor(wide / cs)); }
    cs = Math.min(cs, 28);
    const rows = Math.ceil(n / cols);
    return {L: 0, cols, rows, cw: cs, ch: cs, W: Math.ceil(cols * cs), H: Math.ceil(rows * cs)};
  }
  function cellRect(i) {
    const c = i % G.cols, r = Math.floor(i / G.cols), x = Math.round(G.L + c * G.cw), y = Math.round(r * G.ch);
    return [x, y, Math.max(1, Math.round(G.L + (c + 1) * G.cw) - x), Math.max(1, Math.round((r + 1) * G.ch) - y)];
  }

  function draw() {
    if (!view) return;
    G = geom();
    const n = D.n, p = clip(), on = stacked();
    cv.width = G.W; cv.height = G.H; cv.style.width = `${G.W}px`; cv.style.height = `${G.H}px`;
    ctx.fillStyle = '#0c0d10'; ctx.fillRect(0, 0, G.W, G.H);
    for (let i = 0; i < n; i++) {
      const v = view[i], t = Math.sqrt(Math.min(1, Math.abs(v) / p)), [r, g, b] = v >= 0 ? [90, 215, 255] : [255, 165, 70];
      ctx.fillStyle = `rgb(${24 + (r - 24) * t | 0},${26 + (g - 26) * t | 0},${32 + (b - 32) * t | 0})`;
      const [x, y, cw, ch] = cellRect(i);
      ctx.fillRect(x, y, cw >= 4 ? cw - 1 : cw, ch >= 4 ? ch - 1 : ch);
    }
    const frame = (i, col, lw, grow = 0) => {                   // tiny cells still get a visible frame
      const [x, y, cw, ch] = cellRect(i), bw = Math.max(cw, grow), bh = Math.max(ch, grow);
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.strokeRect(x - (bw - cw) / 2 + .5, y - (bh - ch) / 2 + .5, Math.max(1, bw - 1), Math.max(1, bh - 1));
    };
    const col = {off: stackColor('off'), low: stackColor('low'), up: stackColor('up')};
    ctx.globalAlpha = .6;                                       // the pattern: filled, see-through cells in the Stack's colours
    for (const [i, f] of pat) if (i < n) { ctx.fillStyle = col[stackKind(f)]; ctx.fillRect(...cellRect(i)); }
    ctx.globalAlpha = 1;
    for (const [i, f] of on) if (i < n && stackKind(f)) frame(i, col[stackKind(f)], 1);
    for (const i of pick) { const [x, y, cw, ch] = cellRect(i); ctx.fillStyle = '#ff5fa8'; ctx.fillRect(x, y, cw, ch); if (cw >= 8 && ch >= 8) frame(i, '#fff', 2); }   // small cells: a frame would turn them white
    if (headed()) {
      ctx.fillStyle = 'rgba(255,255,255,.75)'; ctx.font = '10px sans-serif'; ctx.textBaseline = 'middle';
      const every = Math.max(1, Math.ceil(11 / G.ch));
      ctx.strokeStyle = 'rgba(255,255,255,.25)'; ctx.lineWidth = 1;
      for (let h = 0; h < G.rows; h++) {
        if (h % every === 0) ctx.fillText(`H${h}`, 2, (h + .5) * G.ch);
        if (h) { ctx.beginPath(); ctx.moveTo(G.L, Math.round(h * G.ch) + .5); ctx.lineTo(G.W, Math.round(h * G.ch) + .5); ctx.stroke(); }
      }
    }
    if (focus >= 0) frame(focus, '#9fd27a', 2, 8);
    if (hover >= 0) frame(hover, '#fff', 2, 10);
  }

  function listTop() {
    const mx = vmax();
    topBox.innerHTML = top.map(i => `<button type="button" class="vk-item${i === focus ? ' on' : ''}" data-i="${i}"><span>${uname(i)}</span><code>${fmt(view[i])}</code><span class="vk-meter"><i class="${view[i] < 0 ? 'neg' : ''}" style="width:${(100 * Math.abs(view[i]) / mx).toFixed(1)}%"></i></span></button>`).join('');
    topBox.querySelectorAll('[data-i]').forEach(b => {
      const i = +b.dataset.i;
      b.onmouseenter = () => { hover = i; draw(); read.textContent = `${unit} ${uname(i)} = ${fmt(view[i])}${stackText(stacked(), i)}`; };
      b.onmouseleave = () => { hover = -1; draw(); };
      b.onclick = () => setFocus(i);
    });
  }

  function showMap(u) {                                         // the unit's value at every patch: kept per unit, asked for once the choice has settled
    const my = req, chosenAt = Array.isArray(D.patch) ? D.patch : null, put = (m, msg) => pic.show(m, chosenAt, D.image_version, msg);
    put(maps.get(u) || null);
    clearTimeout(mapTimer);
    if (maps.has(u)) return;
    mapTimer = setTimeout(async () => {
      try {
        const m = await api(`/api/model/vis_unit_map?${new URLSearchParams({layer, site, unit: u, use_stack: D.use_stack})}`);
        if (my !== req) return;
        maps.set(u, m); if (focus === u) put(m);
      } catch (e) { if (my === req && focus === u) put(null, e.message); }
    }, 120);
  }
  function choosePatch(v) {                                     // vision: show the neuron grid of one patch ("r,c")
    let o = patchSel.querySelector('option[data-one]');
    if (!o) { o = el('option'); o.dataset.one = '1'; patchSel.append(o); }
    o.value = v; o.textContent = `patch (${v})`; patchSel.value = v; fetchOut();
  }
  function showCard() {
    card.hidden = focus < 0;
    if (focus < 0) return;
    if (vis) {
      card.innerHTML = `<h5>${unit} ${uname(focus)}</h5><div><code class="vk-val">${fmt(view[focus])}</code> <span class="faint">${patchText()}</span></div><span class="vk-lab">where in the picture it is active</span>`;
      card.append(pic.el); showMap(focus);
      return;
    }
    const {T, n} = D, t = tokAt(), v = view[focus], series = Array.from({length: T}, (_, i) => vals[i * n + focus]), mx = Math.max(1e-9, ...series.map(Math.abs));
    const bars = series.map((x, i) => `<button type="button" class="vk-col${i === t ? ' on' : ''}" data-t="${i}" title="token ${i} “${esc(tokText(D.tokens[i]))}”: ${fmt(x)}${moe ? ` · ${sentText(i)}` : ''}">
      <span class="vk-plot"><i class="${x < 0 ? 'neg' : ''}" style="height:${(50 * Math.abs(x) / mx).toFixed(1)}%"></i></span><span class="vk-word">${moe && D.routed[i] != null ? '● ' : ''}${esc(tokText(D.tokens[i]))}</span></button>`).join('');
    card.innerHTML = `<h5>${unit} ${uname(focus)}</h5><div><code class="vk-val">${fmt(v)}</code> <span class="faint">${t < 0 ? 'largest over all tokens' : `at token ${t}`}</span></div>
      <div class="vk-strip scroll">${bars}</div>
      ${neurons ? `${v < 0 ? '<p class="muted vk-flip">Its value is negative here, so it currently pushes the other way.</p>' : ''}<div class="ov-writes"></div>` : ''}`;
    card.querySelectorAll('[data-t]').forEach(b => { b.onclick = () => { tokSel.value = b.dataset.t; tokSel.onchange(); }; });
    const strip = card.querySelector('.vk-strip'), cur = strip.querySelector('.on');
    if (cur) strip.scrollLeft = cur.offsetLeft - strip.offsetLeft - strip.clientWidth / 2;
    if (neurons) writesToward(card.querySelector('.ov-writes'), layer, focus);
  }

  const sentText = i => (D.routed[i] != null ? `sent here, routing weight ${D.routed[i].toFixed(2)}` : 'not sent here');
  function showSent() {                                         // experts: was the shown token really sent to this one?
    const t = tokAt(), sent = D.routed.map((r, i) => (r != null ? i : null)).filter(i => i != null);
    q('.ov-sent').textContent = t < 0 ? `Largest over all tokens, also ones not sent here. Sent to E${expert} (●): ${sent.length ? `token${sent.length > 1 ? 's' : ''} ${sent.join(', ')}` : 'none of them'}.`
      : D.routed[t] != null ? `Token ${t} was sent to E${expert} with routing weight ${D.routed[t].toFixed(2)} (● in the token list).`
      : `Token ${t} is not sent here: this is what the expert would compute.`;
  }
  function patSummary(m, max = 5) {                             // units per multiplier, off first, then ascending: "184 off, 150 ×0.5"
    const count = new Map();
    for (const f of m.values()) count.set(f, (count.get(f) || 0) + 1);
    const all = [...count].sort(([a], [b]) => (b === 0) - (a === 0) || a - b).map(([f, k]) => `${k} ${f === 0 ? 'off' : `×${fmt(f)}`}`);
    return all.length > max ? [...all.slice(0, max), `+${all.length - max} more groups`].join(', ') : all.join(', ');
  }
  function showPattern() {
    patBox.hidden = !pat.size;
    if (!pat.size || !D) return;
    patText.textContent = `Pattern: ${patSummary(pat).replaceAll(', ', ' · ')}`;
    patText.title = patSummary(pat, Infinity);
  }
  function edits() {                                            // picks changed: counts, the edit box and the key under the picture
    const nPick = pick.size; countEls.forEach(c => { c.textContent = nPick; });
    unpick.disabled = !nPick;
    const any = nPick || pat.size;                              // a pattern alone can be added, placed and saved
    act.classList.toggle('off', !any);
    act.querySelectorAll('input,select,button').forEach(x => {
      x.disabled = x.matches('.ov-pos, .ov-patclear, .ov-patname') ? !any : x.matches('.ov-add') ? !any || adding : x.matches('.ov-patsave') ? !any || saving : !nPick;
    });
    showPattern();
    thrV.textContent = view && +thr.value ? `${fmt(thrAbs())} (${nPick} picked)` : 'off';
  }
  function refresh() {
    if (!view) return;
    const t = vis ? 0 : tokAt(), tl = vis ? patchText() : t < 0 ? 'largest over all tokens' : `token ${t} “${tokText(D.tokens[t])}”`, on = stacked(), p = clip(), mx = vmax();
    keyBox.innerHTML = colorKey(`−${fmt(p)}`, `+${fmt(p)}`, mx > p ? `clipped, max ${fmt(mx)}` : '');
    meta.innerHTML = `${atName()} ${esc(site)} · ${D.n} ${unit}s · ${esc(tl)} · largest |value| ${fmt(mx)}${stackKey(on)}`;
    if (moe) showSent();
    edits(); listTop(); showCard(); draw(); fitSide(w, main, side); draw();
  }
  function setFocus(i) {
    focus = i; chosen = true;
    if (!view) return;
    topBox.querySelectorAll('[data-i]').forEach(b => b.classList.toggle('on', +b.dataset.i === i));
    showCard(); draw();
  }
  box.focusUnit = setFocus;                                     // the weight view's "see this neuron's output"

  async function fetchVis() {
    const my = ++req; endDrag(); load.hidden = false; load.classList.remove('err'); load.textContent = D ? 'reading…' : 'reading… the vision encoder runs once, this can take a while';
    askedImage = store.state.model?.image_version ?? null;
    const use_stack = stackCk.checked;
    try {
      const d = await api(`/api/model/vis_site_out?${new URLSearchParams({layer, site, patch: patchSel.value, use_stack})}`);
      if (my !== req) return;
      D = {...d, T: 1, use_stack}; vals = decode(d.b64, d.n); hd = d.head_dim || 0; maps.clear();
      q('.ov-img').textContent = `image: ${d.image}${d.grid_note ? ` · ${d.grid_note}` : ''}`;
      const one = posSel.value === 'one';
      posSel.querySelector('[value=one]')?.remove();
      if (d.position != null) { const o = el('option'); o.value = 'one'; o.textContent = `patch (${d.patch.join(',')}) only`; posSel.append(o); if (one) posSel.value = 'one'; }
      pick = new Set([...pick].filter(i => i < d.n)); for (const i of pat.keys()) if (i >= d.n) pat.delete(i);
      pickView(); load.hidden = true; read.textContent = hint(); refresh();
    } catch (e) {
      if (my !== req) return;
      D = view = null; pick = new Set(); ctx.clearRect(0, 0, cv.width, cv.height); card.hidden = true; topBox.innerHTML = meta.innerHTML = keyBox.innerHTML = ''; q('.ov-img').textContent = '';
      load.hidden = false; load.classList.add('err'); edits();
      load.textContent = store.state.model?.image ? e.message : 'No image is set, so the vision encoder has nothing to look at. Set one (tool set_image), then press “read again”.';
    }
  }

  async function fetchOut() {
    if (vis) return fetchVis();
    const my = ++req; endDrag(); load.hidden = false; load.classList.remove('err'); load.textContent = 'reading…';
    try {
      const qs = new URLSearchParams({layer, ...(moe ? {expert} : {site}), prompt: promptIn.value, use_stack: stackCk.checked});
      const d = await api(`/api/model/${moe ? 'moe_expert_act' : 'site_out'}?${qs}`);
      if (my !== req) return;
      D = d; vals = decode(d.b64, d.T * d.n);
      const keep = tokSel.value;
      tokSel.innerHTML = `<option value="last">last</option><option value="max">largest over all</option>` + d.tokens.map((t, i) => `<option value="${i}">${i}: ${esc(tokText(t))}${moe && d.routed[i] != null ? ` ● sent ${d.routed[i].toFixed(2)}` : ''}</option>`).join('');
      tokSel.value = [...tokSel.options].some(o => o.value === keep) ? keep : 'last';
      pick = new Set([...pick].filter(i => i < d.n)); pickView(); load.hidden = true; read.textContent = hint(); refresh();
    } catch (e) { if (my === req) { load.hidden = false; load.classList.add('err'); load.textContent = e.message; if (moe) q('.ov-sent').textContent = ''; } }
  }

  // Picking: a press and release on one cell toggles it, a drag takes the box of cells between the two ends; the right button unpicks.
  const sel = el('div', 'ov-box'); sel.hidden = true; stage.append(sel);
  function hit(e, clamp) {                                      // {c, r, label} under the pointer; clamp: the nearest one when it is outside
    if (!G || !view) return null;
    const b = cv.getBoundingClientRect(), x = (e.clientX - b.left - cv.clientLeft) * cv.width / cv.clientWidth, y = (e.clientY - b.top - cv.clientTop) * cv.height / cv.clientHeight;
    const c = Math.floor((x - G.L) / G.cw), r = Math.floor(y / G.ch), label = headed() && x < G.L;
    if (!clamp && (x < 0 || y < 0 || r >= G.rows || (!label && (c < 0 || c >= G.cols || r * G.cols + c >= D.n)))) return null;
    return {c: Math.max(0, Math.min(G.cols - 1, c)), r: Math.max(0, Math.min(G.rows - 1, r)), label};
  }
  function span(d) {                                            // the box's first/last column and row; started on a head's name: whole rows
    return [d.label ? 0 : Math.min(d.c0, d.c1), d.label ? G.cols - 1 : Math.max(d.c0, d.c1), Math.min(d.r0, d.r1), Math.max(d.r0, d.r1)];
  }
  function outline() {                                          // an element over the canvas, so dragging never redraws the grid
    const [c0, c1, r0, r1] = span(drag), k = cv.clientWidth / cv.width;
    const x = drag.label ? 0 : Math.round(G.L + c0 * G.cw), y = Math.round(r0 * G.ch);
    Object.assign(sel.style, {left: `${cv.offsetLeft + cv.clientLeft + x * k}px`, top: `${cv.offsetTop + cv.clientTop + y * k}px`,
      width: `${Math.max(3, (Math.round(G.L + (c1 + 1) * G.cw) - x) * k)}px`, height: `${Math.max(3, (Math.round((r1 + 1) * G.ch) - y) * k)}px`});
    sel.classList.toggle('rm', drag.rm); sel.hidden = false;
  }
  const onEsc = e => {                                          // Esc drops the box only, the window under it stays
    if (!box.isConnected) return endDrag();
    if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); endDrag(); }
  };
  function endDrag() { if (!drag) return; drag = null; sel.hidden = true; read.textContent = hint(); window.removeEventListener('keydown', onEsc, true); }
  const noMenu = e => e.preventDefault();
  function release() {
    const d = drag, one = d.r0 === d.r1 && (d.label || d.c0 === d.c1), [c0, c1, r0, r1] = span(d), ids = [];
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) { const i = r * G.cols + c; if (i < D.n) ids.push(i); }
    const add = !d.rm && !(one && ids.every(i => pick.has(i)));   // a single cell or head toggles, a box only adds
    endDrag();
    if (d.rm) { window.addEventListener('contextmenu', noMenu, true); setTimeout(() => window.removeEventListener('contextmenu', noMenu, true), 100); }   // released outside the canvas
    const before = pick.size;
    for (const i of ids) if (add) pick.add(i); else pick.delete(i);
    read.textContent = `${add ? 'picked' : 'unpicked'} ${Math.abs(pick.size - before)} ${unit}s`;
    thr.value = 0; edits();
    if (one && !d.label && ids.length) setFocus(ids[0]); else draw();
  }
  cv.addEventListener('contextmenu', noMenu);
  cv.addEventListener('pointerdown', e => {
    const mouse = e.pointerType === 'mouse';
    if (drag || (mouse && e.button !== 0 && e.button !== 2)) return;
    const h = hit(e); if (!h) return;
    cv.setPointerCapture(e.pointerId);
    drag = {id: e.pointerId, rm: mouse && e.button === 2, label: h.label, r0: h.r, c0: h.c, r1: h.r, c1: h.c};
    window.addEventListener('keydown', onEsc, true); outline();
  });
  cv.addEventListener('pointermove', e => {
    if (!view) return;
    if (drag) {
      if (e.pointerId !== drag.id) return;
      const h = hit(e, true); drag.r1 = h.r; drag.c1 = h.c; outline();
      const [c0, c1, r0, r1] = span(drag);
      read.textContent = `${drag.rm ? 'unpick' : 'pick'} ${drag.label ? `${r1 - r0 + 1} head(s)` : `a box of ${r1 - r0 + 1} × ${c1 - c0 + 1}`} · Esc cancels`;
      return;
    }
    const h = hit(e);
    cv.style.cursor = h?.label ? 'pointer' : '';
    if (!h) { read.textContent = hint(); return; }
    if (h.label) {
      let all = true; for (let i = h.r * hd; all && i < (h.r + 1) * hd; i++) all = pick.has(i);
      read.textContent = `head H${h.r}: click to ${all ? 'unpick' : 'pick'} all ${hd} dims`; return;
    }
    const i = h.r * G.cols + h.c;
    read.textContent = `${unit} ${uname(i)} = ${fmt(view[i])}${stackText(stacked(), i)}${pick.has(i) ? ' · picked' : ''}`;
  });
  cv.addEventListener('pointerup', e => {
    if (!drag || e.pointerId !== drag.id) return;
    const h = hit(e, true); if (!h) return endDrag();
    drag.r1 = h.r; drag.c1 = h.c; release();
  });
  cv.addEventListener('pointercancel', endDrag);
  cv.addEventListener('lostpointercapture', endDrag);           // after pointerup there is nothing left to drop

  thr.addEventListener('input', () => { if (!view) return; const t = thrAbs(); pick = new Set(); if (+thr.value) for (let i = 0; i < view.length; i++) if (Math.abs(view[i]) >= t) pick.add(i); edits(); draw(); });
  q('.ov-clear').onclick = unpick.onclick = () => { pick = new Set(); thr.value = 0; read.textContent = hint(); edits(); draw(); };
  act.querySelectorAll('[data-f]').forEach(b => { b.onclick = () => { q('.ov-factor').value = b.dataset.f; }; });
  stackCk.onchange = fetchOut; q('.ov-reload').onclick = fetchOut;
  if (vis) {
    patchSel.onchange = fetchOut;
    const offImg = store.on('model', m => {                     // another picture: its grid may differ, so a chosen patch goes
      if (!box.isConnected) return offImg();
      if ((m?.image_version ?? null) === askedImage) return;
      patchSel.querySelector('option[data-one]')?.remove(); if (patchSel.selectedIndex < 0) patchSel.value = 'max';
      fetchOut();
    });
  } else {
    tokSel.onchange = () => { if (D) { pickView(); if (+thr.value) thr.dispatchEvent(new Event('input')); refresh(); } };
    promptIn.addEventListener('keydown', e => { if (e.key === 'Enter') fetchOut(); });
    promptIn.addEventListener('change', fetchOut);
  }

  const openIds = () => (!pick.size ? [] : invCk.checked ? [...Array(D.n).keys()].filter(i => !pick.has(i)) : [...pick].sort((a, b) => a - b));
  const factorIn = () => { const f = parseFloat(q('.ov-factor').value); if (Number.isFinite(f)) return f; toast('the factor is not a number', 'err'); return null; };
  const where = () => { const one = posSel.value === 'one'; return {positions: one ? String(D.position) : posSel.value, note: one ? ` patch (${D.patch.join(',')})` : ''}; };   // vision: "one" = only the patch the grid shows
  const patInputs = (m, note) => {                             // a pattern as stack_add inputs
    const ids = [...m.keys()].sort((a, b) => a - b);
    return {dims: ids.join(','), factors: ids.map(i => m.get(i)).join(','), label: patName.value.trim() || `${atName()} ${unit}s: ${patSummary(m)}${note}`};
  };
  q('.ov-patadd').onclick = () => {
    if (!D || !pick.size) return;
    const f = factorIn(), ids = openIds();
    if (f == null) return;
    if (!ids.length) return toast('nothing left to change', 'err');
    for (const i of ids) if (f === 1) pat.delete(i); else pat.set(i, f);   // ×1 = unchanged: takes the unit out again
    pick = new Set(); thr.value = 0; read.textContent = hint(); edits(); draw();
  };
  q('.ov-patclear').onclick = () => { pat.clear(); edits(); draw(); };
  q('.ov-patsave').onclick = async () => {
    if (!D || !pat.size || saving) return;
    const w0 = where(), inp = patInputs(pat, w0.note);
    saving = true; edits();
    try {
      const r = await runTool('stack_save', {name: patName.value.trim() || inp.label, safety_eval: false,
        pattern: JSON.stringify({...(moe ? {kind: 'expert_scale', expert} : {site}), layers: String(layer), positions: w0.positions, ...inp})});
      toast(r.text || 'pattern saved');
    } catch (e) { toast(e.message, 'err'); }
    finally { saving = false; edits(); }
  };

  const addBtn = q('.ov-add');
  addBtn.onclick = async () => {
    if (!D || adding) return;
    const inv = invCk.checked, ids = openIds();
    if (!pick.size && !pat.size) return toast(`pick at least one ${unit} first`, 'err');
    if (pick.size && !ids.length) return toast('nothing left to change', 'err');
    const f = pick.size ? factorIn() : 1;
    if (f == null) return;
    const patSent = [...pat], merged = new Map(pat);
    if (patSent.length) for (const i of ids) merged.set(i, f);   // open picks come last: they win
    const sent = [...pick], label0 = addBtn.textContent, e0 = expert;        // the picks as they are now: they may change while the model is busy
    adding = true; addBtn.disabled = true; addBtn.textContent = 'adding…';
    try {
      const w0 = where(), edit = patSent.length ? patInputs(merged, w0.note)
        : {dims: ids.join(','), factor: f, label: `${atName()} ${unit}s ×${f}${inv ? ` (all but ${pick.size})` : ` (${ids.length})`}${w0.note}`};
      const r = await runTool('stack_add', {...(moe ? {kind: 'expert_scale', expert} : {kind: 'scale', site}), layers: String(layer), positions: w0.positions, ...edit});
      toast(r.text || `added: ${patSent.length ? merged.size : ids.length} ${unit}s`);
      if (expert === e0) {                                      // another expert's picks are not the ones just sent
        for (const i of sent) pick.delete(i);
        for (const [i, v] of patSent) if (pat.get(i) === v) pat.delete(i);
        if (patSent.length && !pat.size) patName.value = '';
      }
      if (!pick.size) thr.value = 0;
      edits(); draw(); poll(); setTimeout(fetchOut, 400);
    } catch (e) { toast(e.message, 'err'); }
    finally { adding = false; addBtn.textContent = label0; edits(); }
  };
  if (moe) {
    const expSel = q('.ov-exp');
    const switchTo = v => {                                     // picks and the pattern belong to one expert
      expert = v; expSel.value = v; pick = new Set(); pat.clear(); patName.value = ''; thr.value = 0; chosen = false; edits(); fetchOut();
    };
    expSel.onchange = () => { switchTo(+expSel.value); store.state.expertHint = expert; store.emit('expert', {layer, expert}); };
    const offExp = store.on('expert', x => { if (!box.isConnected) return offExp(); if (x.layer === layer && x.expert !== expert && x.expert < E) switchTo(x.expert); });
    const offSel = store.on('selection', () => {                // an expert box clicked in the 3D view
      if (!box.isConnected) return offSel();
      const h = store.state.expertHint, p = String(store.state.selection || '');
      if (h != null && +h !== expert && +h < E && p.startsWith(`mod:${layer}:`)) switchTo(+h);
    });
  }
  const off = store.on('stack', () => { if (!box.isConnected) return off(); refresh(); });
  const offLora = store.on('activeLoras', () => { if (!box.isConnected) return offLora(); refresh(); });
  const relayout = () => { if (view) { draw(); fitSide(w, main, side); draw(); } };
  w.tensorReload.push(relayout);
  onResize(box, w, relayout);

  edits(); fetchOut();
  return box;
}
