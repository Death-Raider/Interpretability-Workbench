// Shared by the weight view (wview.js) and the neuron view (outview.js): the two-column layout of an enlarged window, the colour key and the
// "writes toward / against" token lists of one MLP neuron.
import {api} from './api.js';
import {store} from './store.js';
import {esc} from './ui.js';

export const isBig = w => w.el.classList.contains('big') && innerWidth > 760;       // phones stay in one column

/** Room for the picture. main = the left column, stage = the part of it that holds the picture. Small window: its width, at most `small` px high.
 *  Enlarged: also everything down to the bottom of the panel (or one full panel height, when the view starts too far down for that). */
export function room(w, main, stage, small = 300) {
  const big = isBig(w), W = main.clientWidth || 330;
  if (!big) return {big, W, H: small};
  const m = main.getBoundingClientRect(), s = stage.getBoundingClientRect(), b = w.body.getBoundingClientRect(), bh = w.body.clientHeight || innerHeight - 130;
  const above = s.top - m.top, below = m.bottom - s.bottom;
  let H = bh - (s.top - b.top + w.body.scrollTop) - below - 14;
  if (H < bh * .38) H = bh - above - below - 20;
  return {big, W, H: Math.max(240, Math.floor(H))};
}

/** The side column is as tall as the picture column and scrolls by itself. */
export function fitSide(w, main, side) {
  side.style.maxHeight = isBig(w) ? `${Math.max(main.offsetHeight, Math.min(w.body.clientHeight - 16, 420))}px` : '';
}

/** Call fn when the view's width, the panel's height or the enlarged state changes. */
export function onResize(box, w, fn) {
  let last = '', raf = 0;
  const ro = new ResizeObserver(() => {
    if (!box.isConnected) return ro.disconnect();
    const k = `${box.clientWidth}|${isBig(w) ? w.body.clientHeight : 0}|${isBig(w)}`;
    if (k === last) return;
    last = k; cancelAnimationFrame(raf); raf = requestAnimationFrame(fn);
  });
  ro.observe(box); ro.observe(w.body);
}

/** n little-endian float32 values from base64. */
export function decodeF32(b64, n) {
  const bin = atob(b64), dv = new DataView(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) dv.setUint8(i, bin.charCodeAt(i));
  return Float32Array.from({length: n}, (_, i) => dv.getFloat32(i * 4, true));
}

/** Gradient bar: orange = negative, dark = 0, blue = positive. lo / hi are the texts at its ends. */
export const colorKey = (lo, hi, note = '') => `<span class="vk-end">${esc(lo)}</span><span class="vk-bar" title="orange = negative, dark = 0, blue = positive"></span><span class="vk-end">${esc(hi)}</span>${note ? `<span class="faint vk-note" title="${esc(note)}">${esc(note)}</span>` : ''}`;

const UT = new Map();                                        // one request per model + neuron
function unitTokens(layer, unit) {
  const key = `${store.state.model?.source}|${JSON.stringify(store.state.activeLoras || [])}|${layer}|${unit}`;
  if (!UT.has(key)) {
    if (UT.size > 500) UT.clear();
    UT.set(key, api(`/api/model/unit_tokens?layer=${layer}&site=mlp_neurons&unit=${unit}&k=8`).catch(e => { UT.delete(key); throw e; }));
  }
  return UT.get(key);
}

/** Fill host with the tokens MLP neuron `unit` of `layer` writes toward / against. An answer for a neuron the host no longer shows is dropped. */
export function writesToward(host, layer, unit) {
  const key = `${layer}:${unit}`;
  host.dataset.unit = key; host.innerHTML = '<span class="faint">reading tokens…</span>';
  const chips = list => list.map(x => `<span class="vk-tok" title="score ${+(+x.v).toPrecision(4)}">${esc(x.t)}</span>`).join('');
  unitTokens(layer, unit).then(d => {
    if (host.dataset.unit !== key) return;
    host.innerHTML = `<div class="vk-toks" title="${esc(d.note || '')}"><span class="vk-lab">writes toward</span>${chips(d.top)}</div><div class="vk-toks"><span class="vk-lab">writes against</span>${chips(d.bottom)}</div>`;
  }).catch(e => { if (host.dataset.unit === key) host.innerHTML = `<span class="err">${esc(e.message)}</span>`; });
}
