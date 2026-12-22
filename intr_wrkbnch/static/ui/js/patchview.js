// The "show" box at the start of every result-table row that names a picture and a patch (or a block of patches): clicking it pops up a small
// view of that picture, as the vision encoder sees it, with the patch outlined and its size in pixels noted.
//
// Which tables get the box:
//  - tables carrying a server hint, table.patch_show = {dataset, grid:[R,C], patch_px, image_px, image_col, row_col, col_col,
//    grids?: {picture: [R,C]} when every picture has its own grid}
//    (feature_browser / transcoder_features on vision dictionaries: the picture is served by /api/dataset/image);
//  - vision tools on the CURRENT image, recognised by their column names: "patch (row, col)" cells like "(3, 5)" (patch_activations,
//    image_lens, image_attention, patch_trajectory) and "block row" / "block col" / "patches (rows, cols)" cells like "patches (0-2, 3-5)" (occlusion_scan).
// For the current image the box also announces the patch to the 3D scene: window event 'wb:showpatch'.
import {store} from './store.js';
import {esc} from './ui.js';

const fmtPx = v => (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1));

/** -> {at(row) -> {src, r0, c0, r1, c1, title, current} | null, grid:[R,C], patchPx, imagePx} for a table, or null when it has no picture + patch columns. */
export function patchSpec(t, r) {
  const mdl = store.state.model || {}, vis = mdl.vision || store.state.structure?.vision || {};
  const ps = t.patch_show;
  if (ps?.grid && ps.dataset) {
    const q = f => `/api/dataset/image?name=${encodeURIComponent(ps.dataset)}&file=${encodeURIComponent(f)}&maxpx=320`;
    return {grid: ps.grid, patchPx: ps.patch_px, imagePx: ps.image_px, at: row => {
      const rr = +row[ps.row_col], cc = +row[ps.col_col], f = row[ps.image_col];
      return Number.isInteger(rr) && Number.isInteger(cc) && f ? {src: q(f), r0: rr, c0: cc, r1: rr, c1: cc, grid: ps.grids?.[f], title: String(f), current: false} : null;
    }};
  }
  const cols = (t.columns || []).map(c => String(c).toLowerCase());
  const g = r?.data?.grid || (r?.data?.patch_grid ? [r.data.patch_grid.rows, r.data.patch_grid.cols] : null);
  if (!g || !g[0] || !g[1] || !mdl.vlm) return null;
  const imagePx = vis.image_size || null, ps0 = vis.patch_size || null;
  // the encoder's own patch size when its grid is this grid (27 x 14 = 378 of a 384 px input); a merged / resampled grid: input size / columns
  const patchPx = ps0 && imagePx && Math.floor(imagePx / ps0) === g[1] ? ps0 : imagePx ? imagePx / g[1] : null;
  const src = `/api/model/image?maxpx=320&v=${mdl.image_version ?? 0}`, title = mdl.image ? String(mdl.image) : 'current image';
  const pi = cols.indexOf('patch (row, col)');
  if (pi >= 0) return {grid: g, patchPx, imagePx, at: row => {
    const m = String(row[pi]).match(/\(\s*(\d+)(?:-(\d+))?\s*,\s*(\d+)(?:-(\d+))?\s*\)/);      // "(3, 5)", or a box "(0-2, 3-5)"
    return m ? {src, r0: +m[1], r1: +(m[2] ?? m[1]), c0: +m[3], c1: +(m[4] ?? m[3]), title, current: true} : null;
  }};
  const bi = cols.indexOf('patches (rows, cols)');
  if (bi >= 0) return {grid: g, patchPx, imagePx, at: row => {
    const m = String(row[bi]).match(/\(\s*(\d+)\s*-\s*(\d+)\s*,\s*(\d+)\s*-\s*(\d+)\s*\)/);
    return m ? {src, r0: +m[1], r1: +m[2], c0: +m[3], c1: +m[4], title, current: true} : null;
  }};
  return null;
}

let pop = null;
const close = () => { if (pop) { pop.remove(); pop = null; document.removeEventListener('keydown', onKey, true); } };
const onKey = e => { if (e.key === 'Escape') { e.stopImmediatePropagation(); e.preventDefault(); close(); } };   // Esc closes only the popup, not the tool window under it

// "path": the patch_trajectory tool, prefilled with this patch (or block), counted in the grid of this table
const openPath = (hit, R, C) => {
  const span = (a, b) => (a === b ? String(a) : `${a}-${b}`);
  close();
  store.emit('openTool', {name: 'patch_trajectory', inputs: {patches: `${span(hit.r0, hit.r1)},${span(hit.c0, hit.c1)}`, grid: `${R},${C}`},
    note: 'Filled with the patch you picked. Check the prompt, then press Run.'});
};

/** Pop the picture up next to the clicked box, the patch / block outlined. */
export function showPatch(spec, hit, anchor) {
  close();
  const [R, C] = hit.grid || spec.grid, nr = hit.r1 - hit.r0 + 1, nc = hit.c1 - hit.c0 + 1;
  const pct = (a, n) => `${(100 * a / n).toFixed(3)}%`;
  const one = nr === 1 && nc === 1;
  const px = spec.patchPx ? `patch = ${fmtPx(spec.patchPx)} px of the ${spec.imagePx ? `${spec.imagePx} px input` : 'resized picture'}, grid ${R}×${C}` : `grid ${R}×${C}`;
  const where = one ? `patch (row ${hit.r0}, col ${hit.c0})` : `block rows ${hit.r0}-${hit.r1}, cols ${hit.c0}-${hit.c1} (${nr}×${nc} patches)`;
  const box = spec.patchPx ? ` · pixels x ${fmtPx(hit.c0 * spec.patchPx)}-${fmtPx((hit.c1 + 1) * spec.patchPx)}, y ${fmtPx(hit.r0 * spec.patchPx)}-${fmtPx((hit.r1 + 1) * spec.patchPx)}` : '';
  pop = document.createElement('div');
  pop.className = 'pv-pop'; pop.setAttribute('role', 'dialog');
  pop.innerHTML = `<div class="pv-head"><span class="pv-title">${esc(hit.title)}</span><button type="button" class="pv-x" title="Close (Esc)">×</button></div>
    <div class="pv-img"><img alt="${esc(hit.title)}" draggable="false"><div class="pv-grid" style="background-size:${100 / C}% 100%, 100% ${100 / R}%"></div>
    <div class="pv-box" style="left:${pct(hit.c0, C)};top:${pct(hit.r0, R)};width:${pct(nc, C)};height:${pct(nr, R)}"></div></div>
    <div class="pv-cap"><b>${esc(where)}</b><br>${esc(px)}${esc(box)}${hit.current && store.state.tools?.patch_trajectory
      ? '<br><button type="button" class="pv-path" title="Follow this patch through the vision blocks and the language model">path</button>' : ''}</div>`;
  const path = pop.querySelector('.pv-path');
  if (path) path.onclick = () => openPath(hit, R, C);
  const img = pop.querySelector('img');
  img.onerror = () => { pop.querySelector('.pv-cap').insertAdjacentHTML('afterbegin', '<span class="err">the picture could not be loaded</span><br>'); };
  img.src = hit.src;
  document.body.append(pop);
  pop.querySelector('.pv-x').onclick = close;
  document.addEventListener('keydown', onKey, true);
  const a = anchor.getBoundingClientRect();                                                // beside the box, kept inside the window
  const place = () => {                                                                    // again once the picture has loaded (its height was 0 before)
    const w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, a.right + 8))}px`;
    pop.style.top = `${Math.max(8, Math.min(innerHeight - h - 8, a.top - 8))}px`;
  };
  place();
  img.addEventListener('load', place, {once: true});
  const head = pop.querySelector('.pv-head');                                              // drag by the title bar
  head.onpointerdown = e => {
    if (e.target.closest('button')) return;
    const dx = e.clientX - pop.offsetLeft, dy = e.clientY - pop.offsetTop;
    head.setPointerCapture(e.pointerId);
    head.onpointermove = m => { pop.style.left = `${m.clientX - dx}px`; pop.style.top = `${m.clientY - dy}px`; };
    head.onpointerup = head.onpointercancel = () => { head.onpointermove = null; };
  };
  if (hit.current) {
    // the 3D scene can listen for this and flash the patch on its picture plane
    try { window.dispatchEvent(new CustomEvent('wb:showpatch', {detail: {r0: hit.r0, c0: hit.c0, r1: hit.r1, c1: hit.c1, grid: [R, C]}})); } catch { /* never block the popup */ }
  }
}
