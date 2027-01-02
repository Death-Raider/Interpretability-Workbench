// The Latent pad (docs/VAE.md): a square map of one prompt's next word while its VAE latent is moved. Every cell comes precomputed from the
// latent_map tool, so hovering asks nothing of the model; a click pins a spot and latent_pick writes there. Used beside the 3D VAE (vae.js)
// and as the result view of the tool (render.js). On image models (data.kind latent_map_picture) every cell is a picture: the same pad, with
// the pictures in the cells, how much each changed in place of damage, and latent_pick's two actions on a pinned spot.
import {api, runTool} from './api.js';
import {store, poll} from './store.js';
import {esc, toast} from './ui.js';
import {colorKey} from './viewkit.js';

const HUES = ['#9fd27a', '#f2a6c8', '#6d86e0', '#f3c46d', '#6fc0cc', '#b79be8'], OTHER = '#6b675f';
const METHODS = {latent: 'VAE latent', plain: 'Plain vector'};
const BG = [22, 21, 20];

/** Only a VAE that reads and writes the same point of a text layer can be steered. c: its cfg / metadata. */
export const canPad = c => !!c && !c.modality && c.layer != null && (!c.out_site || c.out_site === 'same' || c.out_site === c.in_site)
  && (c.out_layer == null || c.out_layer < 0 || c.out_layer === c.layer);

const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
const mix = (a, b, k) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(',')})`;
const word = s => { const t = s.replace(/\n/g, '↵').trim(); return !t ? '␣' : /[\p{L}\p{N}]/u.test(t) ? t : `“${t}”`; };
const signed = (v, d = 1) => `${v > 0 ? '+' : v < 0 ? '−' : '±'}${Math.abs(v).toFixed(d)}`;
const pct = p => p >= .095 ? `${Math.round(p * 100)}%` : `${(p * 100).toFixed(1)}%`;

/** The pad of one latent_map result. onMove(values | null): the latent move at the shown spot, each in -1..1. */
export function mountPad(host, res, {onMove} = {}) {
  const d = res.data, n = d.grid, mid = (n - 1) / 2, step = d.values[1] - d.values[0], span = d.range + step / 2;
  const pic = d.kind === 'latent_map_picture';
  const root = document.createElement('div');
  root.className = 'lp';
  const colours = pic ? [['picture', 'picture'], ['change', 'change']] : [['word', 'next word'], ...(d.target ? [['target', esc(d.target)]] : []), ['damage', 'damage']];
  if (pic) root.classList.add('lp-pic');
  root.innerHTML = `<div class="lp-grid">
    <div class="lp-top">
      <div class="lp-seg lp-method" role="group" aria-label="How the change is made" title="Both change the activation by the same amount at every cell">
        ${Object.entries(METHODS).map(([k, t]) => `<button type="button" data-m="${k}">${t}</button>`).join('')}</div>
      <div class="lp-seg lp-colour" role="group" aria-label="Cell colour"><span>${pic ? 'cells' : 'colour'}</span>${colours.map(([k, t]) => `<button type="button" data-c="${k}">${t}</button>`).join('')}</div>
    </div>
    <div class="lp-left"><div class="lp-board">
      <div class="lp-y" title="y: ${esc(d.y_name)}, in standard deviations"><span>−${d.range}σ</span><b>y · ${esc(d.y_name)}</b><span>+${d.range}σ</span></div>
      <div class="lp-pad" tabindex="0" role="application" aria-label="Latent pad. Arrow keys move, Enter writes there, Escape returns to the centre.">
        <canvas></canvas><div class="lp-handle" aria-hidden="true"></div></div>
      <div class="lp-x"><span title="${esc(d.x_ends[0])}">◂ like “${esc(d.x_ends[0])}”</span><span title="${esc(d.x_ends[1])}">like “${esc(d.x_ends[1])}” ▸</span></div>
      <div class="lp-key"></div>
    </div>
    <div class="lp-strip"><header><b>How the latent moves here</b><span>${d.latent} numbers</span></header><canvas></canvas></div></div>
    <div class="lp-right"><div class="lp-read" aria-live="polite"></div><div class="lp-pin"></div></div>
  </div>`;
  host.replaceChildren(root);
  if (pic) root.querySelector('.lp-pad').setAttribute('aria-label', 'Latent pad of pictures. Arrow keys move, Enter pins, Escape returns to the centre.');
  const pad = root.querySelector('.lp-pad'), canvas = pad.querySelector('canvas'), handle = pad.querySelector('.lp-handle');
  const read = root.querySelector('.lp-read'), pinBox = root.querySelector('.lp-pin'), strip = root.querySelector('.lp-strip canvas');

  // ---- the numbers behind the colours: one scale for both methods, so that switching compares like with like
  const every = f => Object.values(d.methods).flatMap(m => m[f].flat());
  const maxKl = pic ? 0 : Math.max(1e-6, ...every('kl')), maxChange = pic ? Math.max(1e-6, ...every('change')) : 0;
  const maxScore = d.target ? Math.max(1e-6, ...every('score').map(v => Math.abs(v - d.base.score))) : 1;
  const counts = new Map();
  if (!pic) Object.values(d.methods).forEach(m => m.top.flat().forEach(c => counts.set(c[0][0], (counts.get(c[0][0]) || 0) + 1)));
  const hue = new Map([...counts].sort((a, b) => b[1] - a[1]).slice(0, HUES.length).map(([w], i) => [w, HUES[i]]));
  const add = d.axes.latent, moveAt = (m, i, j) => m === 'plain' ? d.methods.plain.move[j][i]
    : add.x.map((v, k) => d.values[i] * v + d.values[j] * add.y[k]);
  const maxMove = Math.max(1e-6, ...Object.keys(METHODS).flatMap(m => [[0, 0], [n - 1, 0], [0, n - 1], [n - 1, n - 1], [mid, mid]]
    .flatMap(([i, j]) => m === 'plain' && pic ? [0] : moveAt(m, i, j).map(Math.abs))), ...(pic ? [] : d.methods.plain.move.flat(2).map(Math.abs)));

  // the pictures of the cells: loaded once, the pad is drawn again as they arrive
  let due = 0;
  const load = src => { const im = new Image(); im.onload = () => { due ||= requestAnimationFrame(() => { due = 0; draw(); }); }; im.src = src; return im; };
  const thumbs = pic && Object.fromEntries(Object.entries(d.methods).map(([k, m]) => [k, m.pictures.map(r => r.map(load))]));

  let method = 'latent', colour = pic ? 'picture' : 'word', hover = null, pin = null, S = 0;
  const handleAt = {i: mid, j: mid};                 // the handle's cell: the pinned spot, or where the keyboard / a drag took it
  const spot = () => hover || handleAt;
  const done = new Map();                            // method|i|j -> generation, so switching back costs nothing
  const added = new Map();                           // method|i|j -> the Stack edit made from that spot
  const px = v => (v + span) / (2 * span) * S, py = v => S - px(v);

  const ramp = k => k < .6 ? mix(BG, [243, 196, 109], k / .6) : mix([243, 196, 109], [255, 96, 115], (k - .6) / .4);
  function cellColour(i, j) {
    const m = d.methods[method];
    if (pic) return ramp(Math.sqrt(m.change[j][i] / maxChange));
    if (colour === 'damage') { const k = Math.sqrt(m.kl[j][i] / maxKl); return k < .6 ? mix(BG, [243, 196, 109], k / .6) : mix([243, 196, 109], [255, 96, 115], (k - .6) / .4); }
    if (colour === 'target') { const v = (m.score[j][i] - d.base.score) / maxScore; return mix(BG, v < 0 ? [255, 165, 70] : [90, 215, 255], Math.sqrt(Math.min(1, Math.abs(v)))); }
    const [w, p] = m.top[j][i][0];
    return mix(BG, rgb(hue.get(w) || OTHER), .22 + .6 * Math.sqrt(p));
  }

  function draw() {
    const W = pad.clientWidth; if (!W) return;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    S = W; canvas.width = canvas.height = Math.round(W * dpr);
    const g = canvas.getContext('2d'), c = S / n, gap = Math.min(2, c * .06), r = Math.min(6, c * .18);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const box = (i, j, grow = 0) => { g.beginPath(); g.roundRect(i * c + gap / 2 - grow, (n - 1 - j) * c + gap / 2 - grow, c - gap + 2 * grow, c - gap + 2 * grow, r); };
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      g.fillStyle = cellColour(i, j); box(i, j); g.fill();
      const im = colour === 'picture' && thumbs[method][j][i];
      if (im && im.complete && im.naturalWidth) { g.save(); g.clip(); g.drawImage(im, i * c + gap / 2, (n - 1 - j) * c + gap / 2, c - gap, c - gap); g.restore(); }
    }
    // the axes through "no change"
    g.strokeStyle = 'rgba(243,240,234,.16)'; g.lineWidth = 1; g.setLineDash([2, 4]);
    g.beginPath(); g.moveTo(0, S / 2); g.lineTo(S, S / 2); g.moveTo(S / 2, 0); g.lineTo(S / 2, S); g.stroke(); g.setLineDash([]);
    // where the latents of real tokens lie
    g.fillStyle = 'rgba(255,255,255,.5)';
    if (colour !== 'picture') for (const [x, y] of d.cloud[method]) if (Math.abs(x) < span && Math.abs(y) < span) { g.beginPath(); g.arc(px(x), py(y), 1.1, 0, 7); g.fill(); }
    if (colour === 'word') labels(g, c);
    // the prompt's own last token: the centre
    g.strokeStyle = '#f3f0ea'; g.lineWidth = 1.5; g.beginPath(); g.arc(S / 2, S / 2, 5, 0, 7); g.stroke();
    g.fillStyle = '#f3f0ea'; g.beginPath(); g.arc(S / 2, S / 2, 2, 0, 7); g.fill();
    // the steer: an arrow from no change to the shown spot
    const s = spot(), x = (s.i + .5) * c, y = (n - .5 - s.j) * c, len = Math.hypot(x - S / 2, y - S / 2);
    if (len > 12 && colour !== 'picture') {
      const a = Math.atan2(y - S / 2, x - S / 2), end = [x - 9 * Math.cos(a), y - 9 * Math.sin(a)];
      for (const [col, w] of [['rgba(0,0,0,.55)', 4.5], ['#f3f0ea', 2]]) {
        g.strokeStyle = col; g.lineWidth = w; g.lineCap = 'round'; g.beginPath(); g.moveTo(S / 2, S / 2); g.lineTo(...end);
        for (const da of [2.6, -2.6]) { g.moveTo(...end); g.lineTo(end[0] + 7 * Math.cos(a + da), end[1] + 7 * Math.sin(a + da)); }
        g.stroke();
      }
    }
    if (hover) { g.strokeStyle = '#fff'; g.lineWidth = 2; box(hover.i, hover.j, 1); g.stroke(); }
    Object.assign(handle.style, {left: `${(handleAt.i + .5) / n * 100}%`, top: `${(n - .5 - handleAt.j) / n * 100}%`});
    handle.classList.toggle('pinned', !!pin);
    pad.toggleAttribute('data-moved', !!pin || [spot(), handleAt].some(c => c.i !== mid || c.j !== mid));
  }

  /** The word on the middle cell of each connected region of one next word (largest region of each coloured word). */
  function labels(g, c) {
    const top = d.methods[method].top, seen = new Set(), best = new Map();
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const w = top[j][i][0][0];
      if (seen.has(j * n + i) || !hue.has(w)) continue;
      const region = [], todo = [[i, j]]; seen.add(j * n + i);
      while (todo.length) {
        const [a, b] = todo.pop(); region.push([a, b]);
        for (const [u, v] of [[a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]]) if (u >= 0 && v >= 0 && u < n && v < n && !seen.has(v * n + u) && top[v][u][0][0] === w) { seen.add(v * n + u); todo.push([u, v]); }
      }
      if (region.length > (best.get(w)?.length || 0)) best.set(w, region);
    }
    g.font = `600 ${Math.max(11, Math.min(13, c * .36))}px ${getComputedStyle(root).fontFamily}`; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.lineJoin = 'round'; g.lineWidth = 3.5; g.strokeStyle = 'rgba(10,10,10,.8)'; g.fillStyle = '#f3f0ea';
    const placed = [[S / 2, S / 2, 24]];
    for (const [w, region] of [...best].sort((a, b) => b[1].length - a[1].length)) {
      if (region.length < 2 && best.size > 1) continue;
      const mx = region.reduce((s, p) => s + p[0], 0) / region.length, my = region.reduce((s, p) => s + p[1], 0) / region.length;
      const text = word(d.words[w]), half = g.measureText(text).width / 2 + 3;
      for (const [a, b] of [...region].sort((p, q) => Math.hypot(p[0] - mx, p[1] - my) - Math.hypot(q[0] - mx, q[1] - my))) {
        const x = Math.max(half, Math.min(S - half, (a + .5) * c)), y = (n - .5 - b) * c;
        if (placed.some(([u, v, h]) => Math.abs(u - x) < h + half && Math.abs(v - y) < 16)) continue;
        g.strokeText(text, x, y); g.fillText(text, x, y); placed.push([x, y, half]); break;
      }
    }
  }

  function key() {
    const el = root.querySelector('.lp-key');
    if (colour === 'picture') el.innerHTML = '<span>every cell is the picture at that spot · the ring = no change</span>';
    else if (colour === 'change') el.innerHTML = `<span>0</span><i class="lp-ramp"></i><span>${maxChange.toFixed(3)} change of the picture (RMS, pixels 0–1)</span>`;
    else if (colour === 'damage') el.innerHTML = `<span>0</span><i class="lp-ramp"></i><span>${maxKl.toFixed(2)} nats of damage (next-word KL)</span>`;
    else if (colour === 'target') el.innerHTML = `${colorKey(signed(-maxScore), signed(maxScore))}<span>change in ${esc(scoreName())}</span>`;
    else el.innerHTML = [...hue].filter(([w]) => d.methods[method].top.some(r => r.some(c => c[0][0] === w))).map(([w, h]) => `<span class="lp-chip"><i style="background:${h}"></i>${esc(word(d.words[w]))}</span>`).join('')
      + '<span class="lp-chip faint"><i class="lp-dot"></i>real tokens</span>';
  }
  const scoreName = () => `log P(“${d.target}”)${d.foil ? ` − log P(“${d.foil}”)` : ''}`;

  /** Is the spot further from every real token than about one and a half cells? */
  const outside = (x, y) => !d.cloud[method].some(([a, b]) => Math.hypot(a - x, b - y) < 1.5 * step);

  function picReadout() {
    const {i, j} = spot(), x = d.values[i], y = d.values[j], centre = i === mid && j === mid, change = d.methods[method].change[j][i];
    const other = method === 'latent' ? 'plain' : 'latent', o = d.methods[other];
    const where = centre ? 'no change' : `x ${signed(x)} · y ${signed(y)}σ`;
    read.innerHTML = `<div class="lp-spot"><b>${where}</b>${!centre && outside(x, y) ? '<span class="tag ablate" title="no place of the prompts has a latent near this spot">outside real places</span>' : ''}</div>
      <div class="lp-shot"><img class="lp-big" alt="the picture at ${esc(where)}" src="${d.methods[method].pictures[j][i]}">
      <div><div class="lp-facts"><div><span>picture changed</span><b>${change.toFixed(3)}</b><i class="lp-meter"><i style="width:${Math.sqrt(change / maxChange) * 100}%"></i></i></div></div>
      <button type="button" class="lp-other" data-other="${other}" ${centre ? 'disabled' : ''}><img alt="" src="${o.pictures[j][i]}"><span>${METHODS[other]} here</span><span>changed ${o.change[j][i].toFixed(3)}</span></button></div></div>`;
    moves(i, j);
  }

  function readout() {
    if (pic) return picReadout();
    const {i, j} = spot(), m = d.methods[method], x = d.values[i], y = d.values[j], top = m.top[j][i], centre = i === mid && j === mid;
    const scale = Math.max(...top.map(t => t[1]), ...top.map(t => d.base_p[t[0]]), .01);
    const bars = top.map(([w, p]) => {
      const p0 = d.base_p[w], delta = (p - p0) * 100, moved = Math.abs(delta) >= .5;
      return `<div class="lp-w"><span class="lp-wn" title="${esc(JSON.stringify(d.words[w]))}">${esc(word(d.words[w]))}</span>
        <span class="lp-track"><i style="width:${p / scale * 100}%;background:${hue.get(w) || OTHER}"></i><u style="left:${p0 / scale * 100}%" title="without the edit: ${pct(p0)}"></u></span>
        <span class="lp-p">${pct(p)}</span><span class="lp-d ${moved ? delta > 0 ? 'up' : 'down' : ''}">${centre ? '' : signed(delta, 0)}</span></div>`;
    }).join('');
    const other = method === 'latent' ? 'plain' : 'latent', o = d.methods[other], ot = o.top[j][i][0];
    read.innerHTML = `<div class="lp-spot"><b>${centre ? 'no change' : `x ${signed(x)} · y ${signed(y)}σ`}</b>${!centre && outside(x, y) ? '<span class="tag ablate" title="no token of the texts has a latent near this spot">outside real tokens</span>' : ''}</div>
      <h6>Next word <span>${centre ? 'unedited' : 'change vs no edit'}</span></h6><div>${bars}</div>
      <div class="lp-facts"><div><span>damage</span><b>${m.kl[j][i].toFixed(2)}</b><small>nats</small><i class="lp-meter"><i style="width:${Math.sqrt(m.kl[j][i] / maxKl) * 100}%"></i></i></div>
      ${d.target ? `<div title="${esc(scoreName())}"><span>${esc(d.target)}${d.foil ? ` vs ${esc(d.foil)}` : ''}</span><b>${signed(m.score[j][i] - d.base.score, 2)}</b><small>log p</small></div>` : ''}</div>
      <button type="button" class="lp-other" data-other="${other}" ${centre ? 'disabled' : ''}><span>${METHODS[other]} here</span><b>${esc(word(d.words[ot[0]]))} ${pct(ot[1])}</b><span>damage ${o.kl[j][i].toFixed(2)}</span></button>`;
    moves(i, j);
  }

  function moves(i, j) {
    const box = strip.parentElement; box.hidden = pic && method === 'plain';       // pictures: the plain edit's move in the latent is not measured
    if (box.hidden) return;
    const v = moveAt(method, i, j).map(x => Math.max(-1, Math.min(1, x / maxMove)));
    const W = strip.clientWidth, H = strip.clientHeight; if (W && H) {
      const dpr = Math.min(devicePixelRatio || 1, 2); strip.width = W * dpr; strip.height = H * dpr;
      const g = strip.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
      const bw = W / v.length, half = H / 2;
      g.fillStyle = 'rgba(243,240,234,.18)'; g.fillRect(0, half, W, 1);
      v.forEach((x, k) => { g.fillStyle = x < 0 ? '#ffa546' : '#5ad7ff'; const h = Math.abs(x) * (half - 1); g.fillRect(k * bw + bw * .12, x < 0 ? half : half - h, Math.max(1, bw * .76), h); });
    }
    onMove?.(i === mid && j === mid ? null : v);
  }

  function pinned() {
    if (!pin) {
      pinBox.innerHTML = `<p class="lp-hint">Hover to look. Click or drag to pin a spot${pic ? '' : ' and write from it'}. Arrow keys move, Enter ${pic ? 'pins' : 'writes'}, Esc goes back.</p>`;
      return;
    }
    const at = `${method}|${pin.i}|${pin.j}`, got = done.get(at), centre = pin.i === mid && pin.j === mid;
    const add = `<button type="button" class="primary" data-add ${centre ? 'disabled title="the centre is no change"' : added.has(at) ? 'disabled' : ''}>${added.has(at) ? `In the Stack (#${added.get(at)})` : 'Add to Stack'}</button>`;
    const head = `<h6>Pinned <span>x ${signed(d.values[pin.i])} · y ${signed(d.values[pin.j])}σ · ${METHODS[method]}</span></h6>`;
    if (pic) {
      pinBox.innerHTML = `${head}${!got ? '' : got === 'wait' ? '<p class="lp-hint lp-wait">drawing…</p>' : got.error ? `<p class="err">${esc(got.error)}</p>`
        : `<figure class="lp-pair"><img alt="unedited, then with this edit" src="${got.src}"><figcaption><span>no edit</span><span>this spot · changed ${got.change.toFixed(3)}</span></figcaption></figure>`}
        <div class="lp-btns">${add}<button type="button" data-draw ${got && !got.error ? 'disabled' : ''}>Compare with no edit</button><button type="button" data-clear>Clear</button></div>`;
      return;
    }
    const text = t => `<p class="lp-text">${esc(d.prompt)}<mark>${esc(t)}</mark></p>`;
    pinBox.innerHTML = `${head}
      ${!got ? '<p class="lp-hint lp-wait">writing…</p>' : got.error ? `<p class="err">${esc(got.error)}</p>`
        : `<div class="lp-gen"><small>with this edit</small>${text(got.generation)}</div>${centre ? '' : `<div class="lp-gen base"><small>without it</small>${text(got.unedited)}</div>`}`}
      <div class="lp-btns">${add}<button type="button" data-clear>Clear</button></div>`;
  }

  const spec = (i, j, what) => ({run: res.run_id, x: d.values[i], y: d.values[j], method, what});
  async function generate() {
    const {i, j} = pin, at = `${method}|${i}|${j}`;
    if (done.get(at) && !done.get(at).error) return;
    done.delete(at); pinned();
    try { done.set(at, (await runTool('latent_pick', spec(i, j, 'generate'))).data); }
    catch (e) { done.set(at, {error: e.message}); }
    if (root.isConnected) pinned();
    poll();
  }
  /** Pictures: drawn again at full size only when asked (a picture takes seconds). */
  async function compare() {
    const {i, j} = pin, at = `${method}|${i}|${j}`;
    done.set(at, 'wait'); pinned();
    try { const r = await runTool('latent_pick', spec(i, j, 'generate')); done.set(at, {src: r.plots[0].data[0].source, change: r.data.change}); }
    catch (e) { done.set(at, {error: e.message}); }
    if (root.isConnected) pinned();
    poll();
  }
  function setPin() { pin = {...handleAt}; hover = null; all(); if (!pic) generate(); }
  function clear() { pin = null; hover = null; handleAt.i = handleAt.j = mid; all(); }

  function all() { draw(); readout(); pinned(); }
  function show() { draw(); readout(); }
  function setMethod(m) {
    method = m;
    root.querySelectorAll('[data-m]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.m === m)));
    key(); all();
    if (pin && !pic) generate();                       // the same spot, the other way
  }
  function setColour(c) {
    colour = c;
    root.querySelectorAll('[data-c]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.c === c)));
    key(); draw();
  }

  root.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.m) setMethod(b.dataset.m);
    else if (b.dataset.c) setColour(b.dataset.c);
    else if (b.dataset.other) setMethod(b.dataset.other);
    else if ('draw' in b.dataset) compare();
    else if ('clear' in b.dataset) { added.clear(); clear(); }
    else if ('add' in b.dataset) {
      b.disabled = true;
      const at = `${method}|${pin.i}|${pin.j}`;
      runTool('latent_pick', spec(pin.i, pin.j, 'add to Stack'))
        .then(r => { added.set(at, r.data.added); toast(`Added to the Stack as edit #${r.data.added}`, 'ok'); })
        .catch(err => toast(err.message, 'error')).finally(() => { if (root.isConnected) pinned(); poll(); });
    }
  });

  const cellAt = e => {
    const r = pad.getBoundingClientRect(), f = v => Math.max(0, Math.min(n - 1, Math.floor(v * n)));
    return {i: f((e.clientX - r.left) / r.width), j: f(1 - (e.clientY - r.top) / r.height)};
  };
  let down = false;
  pad.addEventListener('pointerdown', e => {
    if (e.button || !e.isPrimary) return;
    e.preventDefault(); pad.focus({preventScroll: true}); pad.setPointerCapture(e.pointerId);
    down = true; Object.assign(handleAt, cellAt(e)); hover = cellAt(e); show();
  });
  pad.addEventListener('pointermove', e => {
    if (!down && e.pointerType === 'touch') return;
    const c = cellAt(e);
    if (down) Object.assign(handleAt, c);
    if (hover?.i === c.i && hover?.j === c.j) return;
    hover = c; show();
  });
  pad.addEventListener('pointerup', () => { if (down) { down = false; setPin(); } });
  pad.addEventListener('pointercancel', () => { down = false; hover = null; if (pin) Object.assign(handleAt, pin); show(); });
  // leaving the pad keeps the spot (so the switch above compares the two methods right there); a pinned spot comes back
  pad.addEventListener('pointerleave', () => { if (!down && hover && pin) { hover = null; show(); } });
  pad.addEventListener('keydown', e => {
    const move = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1]}[e.key];
    if (move) { handleAt.i = Math.max(0, Math.min(n - 1, handleAt.i + move[0])); handleAt.j = Math.max(0, Math.min(n - 1, handleAt.j + move[1])); hover = null; show(); }
    else if (e.key === 'Enter' && !e.ctrlKey) setPin();
    else if (e.key === 'Escape' && pad.hasAttribute('data-moved')) clear();
    else return;
    e.preventDefault(); e.stopPropagation();
  });

  let last = 0;
  new ResizeObserver(() => { if (root.clientWidth && root.clientWidth !== last) { last = root.clientWidth; draw(); readout(); } }).observe(root);
  setColour(colour); setMethod('latent');
}

/** The result view of latent_map in a tool window or a run from History. */
export function padResult(res, el) {
  const pic = res.data.kind === 'latent_map_picture';                // the VAE's own 3D view is a text layer's
  el.innerHTML = `<p class="faint rx-meta">run #${esc(res.run_id)}</p>${pic ? '' : '<p class="lp-open"><button type="button">Open beside the VAE in 3D</button></p>'}<div></div>
    <details><summary>summary as text</summary><pre class="rx-text">${esc(res.text)}</pre></details>`;
  const open = el.querySelector('.lp-open button'); if (open) open.onclick = () => store.emit('latentPad', res);
  mountPad(el.querySelector(':scope > div'), res);
}

/** The panel beside the 3D VAE: what to map, then the pad. */
export function mountPanel(host, {aid, result, onMove, onBack}) {
  const d = result?.data;
  host.innerHTML = `<form class="lp-form" autocomplete="off">
      <div class="lp-row"><button type="button" class="lp-back" title="Back to the VAE's facts">‹ Facts</button>
        <label class="lp-prompt"><span class="sr-only">Prompt</span><input name="prompt" value="${esc(d?.prompt ?? (store.state.model?.image ? '<image> This picture shows' : 'I think the weather today is'))}" placeholder="prompt"></label>
        <button type="submit" class="primary">Map</button></div>
      <div class="lp-row">
        <label title="left = side b, right = side a"><span>x axis</span><select name="contrast"></select></label>
        <label><span>y axis</span><select name="y_contrast"><option value="">strongest variation</option></select></label>
        <label class="short"><span>target</span><input name="target" value="${esc(d?.target ?? '')}" placeholder="word"></label>
        <label class="short"><span>foil</span><input name="foil" value="${esc(d?.foil ?? '')}" placeholder="word"></label></div>
      <details><summary>more</summary><div class="lp-row">
        <label class="short"><span>positions</span><input name="positions" value="${esc(d?.positions ?? (store.state.structure?.vision ? 'text' : 'all'))}" title="all | last | 3,4,-1; with a picture also text (only the words) or image"></label>
        <label class="short"><span>grid</span><input name="grid" type="number" min="5" max="21" step="2" value="${d?.grid ?? 11}"></label>
        <label class="short"><span>range</span><input name="range" type="number" min="0.5" max="20" step="0.5" value="${d?.range ?? 4}"></label></div></details>
    </form><div class="lp-out"></div>`;
  const form = host.querySelector('form'), out = host.querySelector('.lp-out'), go = form.querySelector('[type=submit]');
  host.querySelector('.lp-back').onclick = onBack;
  let want = 0;
  async function map() {
    const inputs = {vae: aid, ...Object.fromEntries(new FormData(form))}, mine = ++want;
    go.disabled = true; onMove?.(null);
    const wait = j => {
      if (mine !== want) return;
      out.innerHTML = `<div class="lp-busy"><p>${j ? `mapping… ${esc(j.desc || '')}` : 'mapping…'}</p><div class="bar"><div style="width:${Math.round((j?.progress || 0) * 100)}%"></div></div></div>`;
    };
    wait();
    try { const res = await runTool('latent_map', inputs, wait); if (mine === want && host.isConnected) show(res); }
    catch (e) { if (mine === want) out.innerHTML = `<p class="err">${esc(e.message)}</p>`; }
    finally { go.disabled = false; poll(); }
  }
  function show(res) {
    mountPad(out, res, {onMove});
    if (innerWidth <= 760) host.scrollTop += out.getBoundingClientRect().top - host.getBoundingClientRect().top - 6;     // a phone: the pad, not the form
  }
  form.onsubmit = e => { e.preventDefault(); map(); };
  api('/api/choices/datasets:contrast').then(list => {
    const opts = list.map(o => `<option value="${esc(o.value)}">${esc(o.value)}</option>`).join('');
    const x = form.elements.contrast, y = form.elements.y_contrast;
    x.innerHTML = opts; y.insertAdjacentHTML('beforeend', opts);
    x.value = d && list.some(o => o.value === d.x_name) ? d.x_name : 'contrast_sentiment';
    if (d && list.some(o => o.value === d.y_name)) y.value = d.y_name;
    if (result) show(result); else map();
  }).catch(e => { out.innerHTML = `<p class="err">${esc(e.message)}</p>`; });
}
