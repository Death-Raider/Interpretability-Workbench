// The image VAE scene and its inspectors (docs/PLAN_1.3.1.md "View"). Shown instead of scene.js when structure.kind === 'image_vae'; built on the
// plates, camera and labels of unet.js, created when an image VAE is loaded and thrown away when it is not.
// One row along x, in execution order: input picture, encoder plates (face = resolution, thickness = channels), the latent as a grid of channel
// tiles, decoder plates, output picture. On a tall (phone) stage the pictures sit above the row and the latent hangs below it, so they stay big.
// (Not the small VAEs trained on a layer: those are vae.js.)
import * as THREE from '../vendor/three.module.js';
import {store, parseId, editClass, loadStructure} from './store.js';
import {api, runTool} from './api.js';
import {esc, toast} from './ui.js';
import {legendPanel} from './legend.js';
import {decode} from './wview.js';
import {decodeF32, colorKey} from './viewkit.js';
import {FILL, EDGE, MAP_RAMP, css, reduced, ramp, paint, diverging, bytes, stageKit, arrowFocus, buildParts, buildUnit, thickness, lineOf, corners, leafs, partLabel} from './unet.js';

const MS = 450, SEE = ['blocks', 'feature maps', 'weights'];
const HOME = new THREE.Vector3(-0.2, 0.15, 1).normalize();      // a little from the front-left: the plates show their faces, the latent grid stays almost flat
const OPEN_DIR = new THREE.Vector3(-0.45, 0.3, 1).normalize();
const HOT = ['#1b1a19', '#6a4a24', '#f3c46d', '#ff6b7d'];
const KEYS = [['wheel', 'zoom to the cursor'], ['drag', 'orbit'], ['right / middle drag, WASD QE', 'pan'], ['click a block', 'open it into its parts'], ['click a latent tile', 'look at that channel and edit it'],
  ['double-click', 'look at that spot closely'], ['arrows', 'move from part to part'], ['Home', 'the whole row'], ['Esc', 'close the last thing opened'], ['?', 'this panel']];

/** What the view has fetched; the channel inspector reads it. */
export const iview = {state: null, c: 0, h: 0, w: 0, z: null, mean: null, std: null, mx: 1, marks: null};
const changed = () => window.dispatchEvent(new CustomEvent('wb:imgvae'));

// ---------------------------------------------------------------- the latent edits

const ranges = (spec, n) => {                                     // '3,7-9' -> [3,7,8,9]; 'all' or '' -> every one
  if (!spec || spec.trim() === 'all') return [...Array(n).keys()];
  return spec.split(',').flatMap(p => { const [a, b = a] = p.trim().split('-').map(Number); return Array.from({length: b - a + 1}, (_, i) => a + i); }).filter(Number.isFinite);
};
/** -> {whole: Set of channels changed as a whole, regions: [{chans, rows, cols}], n: how many} */
function editMarks(edits, c, h, w) {
  const out = {whole: new Set(), regions: [], n: 0};
  for (const e of edits || []) {
    out.n++;
    const chans = ranges(e.channels, c);
    if (e.rows?.trim() || e.cols?.trim()) out.regions.push({chans: new Set(chans), rows: ranges(e.rows, h), cols: ranges(e.cols, w)});
    else chans.forEach(x => out.whole.add(x));
  }
  return out;
}
const isEdited = c => !!iview.marks && (iview.marks.whole.has(c) || iview.marks.regions.some(r => r.chans.has(c)));
const plane = (arr, c) => arr.subarray(c * iview.h * iview.w, (c + 1) * iview.h * iview.w);
const mapCanvas = c => { const v = plane(iview.z, c); return paint(iview.w, iview.h, i => diverging(v[i], iview.mx)); };
function stats(v) {
  let lo = Infinity, hi = -Infinity, s = 0, q = 0;
  for (const x of v) { lo = Math.min(lo, x); hi = Math.max(hi, x); s += x; q += x * x; }
  const mean = s / v.length;
  return {lo, hi, mean, std: Math.sqrt(Math.max(0, q / v.length - mean * mean)), rms: Math.sqrt(q / v.length)};
}
const num = x => +(+x).toPrecision(3);

/** Run latent_edit; the view re-reads the result by itself. */
async function editLatent(inputs, onText = () => {}) {
  try {
    await runTool('latent_edit', {add_to_last: true, ...inputs}, j => onText(`decoding… ${Math.round((j.progress || 0) * 100)}%`));
    return true;
  } catch (e) { toast(e.message, 'error'); return false; }
}
const undoEdits = onText => editLatent({mode: 'clear', add_to_last: false}, onText);

// ---------------------------------------------------------------- a unit's plates (also the VAE decoder unfolded beside a text-to-image model, parts.js)

export const vaeSide = S => res => Math.max(4.5, 17 * Math.sqrt(res / S));         // face = resolution
/** -> {t: total thickness, slabs: [{t, sIn, sOut, kind: a FILL/EDGE name, dx}]}; thickness = channels. */
export function unitSlabs(type, ch, sIn, sOut) {
  const samp = type === 'down' || type === 'up', t = samp ? 1.1 : thickness(ch), att = type === 'res+attn' ? .6 : 0;
  const kind = samp ? 'samp' : type === 'in' || type === 'out' ? 'io' : 'res';
  return {t: t + (att ? att + .14 : 0), slabs: att ? [{t, sIn, sOut, kind: 'res', dx: -(att + .14) / 2}, {t: att, sIn: sOut, sOut, kind: 'attn', dx: (t + .14) / 2}] : [{t, sIn, sOut, kind, dx: 0}]};
}

// ---------------------------------------------------------------- the view

export function initImgVae(el) {
  let view = null, sig = '';
  store.on('structure', s => {
    const next = s?.kind === 'image_vae' ? `${s.model?.source}|${s.layers.length}` : '';
    if (next === sig) return;
    sig = next; view?.destroy(); view = null;
    // after every other 'structure' listener: a UNet view that goes away has then given the shared buttons back
    if (next) queueMicrotask(() => { if (sig === next && !view) { try { view = createView(el); } catch (e) { console.error(e); toast(`3D view: ${e.message}`, 'error'); } } });
  });
}

function createView(el) {
  const st = store.state, S0 = st.structure, units = S0.layers.map(l => l.unit), n = units.length, meta = S0.image_vae;
  const split = meta.latent_after, nC = meta.latent.c;
  const abort = new AbortController(), sig = {signal: abort.signal}, offs = [], on = (ev, fn) => offs.push(store.on(ev, fn));
  const restore = ['btn-resid', 'btn-see'].map(id => { const b = document.getElementById(id); return b && {b, text: b.textContent, title: b.title, pressed: b.getAttribute('aria-pressed'), disabled: b.disabled}; }).filter(Boolean);
  const root = document.createElement('div');
  root.className = 'un-root iv-root';
  root.innerHTML = `
    <div class="sc-ctl" role="group" aria-label="Image VAE view controls">
      <button class="icon" data-act="reset" aria-label="Reset view" title="Reset view (Home)">⌂</button>
      <button data-act="legend" aria-pressed="false" title="What the plates, tiles and pictures mean, and the mouse and keys (?)">Legend</button>
      <button data-act="back" hidden aria-label="Back to the whole row" title="Back (Escape)">← Back</button>
      <span class="sc-read" aria-live="polite"></span>
    </div>
    <div class="un-tint" hidden></div>
    <div class="sc-note" role="status" hidden></div>
    <div class="sc-stage"><canvas aria-hidden="true"></canvas><div class="sc-labels"></div><div class="sc-tip" hidden></div></div>
    <div class="un-bar iv-bar" role="group" aria-label="Picture"></div>`;
  el.append(root); el.classList.add('unet-on');
  const stage = root.querySelector('.sc-stage'), canvas = stage.querySelector('canvas'), labelsEl = stage.querySelector('.sc-labels'), tip = stage.querySelector('.sc-tip');
  const bar = root.querySelector('.un-bar'), tintEl = root.querySelector('.un-tint'), read = root.querySelector('.sc-read'), backBtn = root.querySelector('[data-act=back]');
  const legend = legendPanel(root, root.querySelector('[data-act=legend]'), KEYS);

  const pick = [], visibleChain = o => { for (let x = o; x; x = x.parent) if (!x.visible) return false; return true; };
  const kit = stageKit({root, stage, canvas, labelsEl, tip, bar, signal: abort.signal, buildLabels: () => buildLabels(), pickables: () => pick.filter(visibleChain)});
  const {renderer, scene, camera, controls, cell, plate, face, ray, cast, hitPoint, requestRender, flyTo, userCam, label, labelsDirty} = kit;

  // ---------- the row
  const S = Math.max(...units.map(u => u.res_in ?? u.res), 1);
  const side = vaeSide(S);
  const nodes = units.map((u, i) => {
    const sOut = side(u.res), sIn = u.type === 'down' || u.type === 'up' ? side(u.res_in ?? u.res) : sOut;
    const {t, slabs} = unitSlabs(u.type, u.ch_out, sIn, sOut);
    const o = {id: `mod:${i}:`, i, u, s: Math.max(sIn, sOut), sIn, sOut, t, meshes: [], g: new THREE.Group()};
    for (const b of slabs) { const m = plate(b.t, b.sIn, b.sOut, FILL[b.kind], EDGE[b.kind]); m.position.x = b.dx; m.userData.node = o; o.g.add(m); o.meshes.push(m); pick.push(m); }
    scene.add(o.g); return o;
  });

  // ---------- the two pictures and the latent grid: sprites (they always face the camera), true pixels
  function board(px, py, mipmaps = false) {
    const c = document.createElement('canvas'); c.width = px; c.height = py;
    const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.NearestFilter; tex.anisotropy = 4;
    if (!mipmaps) { tex.generateMipmaps = false; tex.minFilter = THREE.LinearFilter; }
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, toneMapped: false})); scene.add(spr);
    return {spr, c, tex};
  }
  function picture() {
    const p = board(512, 512, true); p.spr.userData = {pic: p}; pick.push(p.spr); return p;
  }
  function drawPicture(p, img) {
    const g = p.c.getContext('2d'); p.img = img;
    g.fillStyle = '#131312'; g.fillRect(0, 0, 512, 512);
    g.imageSmoothingEnabled = !!img && img.width > 512; g.imageSmoothingQuality = 'high';
    if (img) g.drawImage(img, 6, 6, 500, 500);
    else { g.fillStyle = css('--text-2'); g.font = '600 46px sans-serif'; g.textAlign = 'center'; g.fillText('no picture yet', 256, 250); g.font = '32px sans-serif'; g.fillText('press "Choose a picture"', 256, 306); }
    g.strokeStyle = css('--block-edge'); g.lineWidth = 6; g.strokeRect(3, 3, 506, 506);
    p.tex.needsUpdate = true; requestRender();
  }
  const picIn = picture(), picOut = picture();

  const gCols = Math.ceil(Math.sqrt(nC)), gRows = Math.ceil(nC / gCols), GAP = 10, TILE = Math.floor((1024 - GAP * (gCols + 1)) / gCols);
  const lat = board(GAP + gCols * (TILE + GAP), GAP + gRows * (TILE + GAP), true); lat.spr.userData = {latent: true}; pick.push(lat.spr);
  const tileXY = c => [GAP + (c % gCols) * (TILE + GAP), GAP + Math.floor(c / gCols) * (TILE + GAP)];
  let hoverC = null, tiles = [];
  function drawLatent() {
    const g = lat.c.getContext('2d'), sel = /^latent:(\d+)/.exec(st.selection || '');
    g.fillStyle = '#1c1b19'; g.fillRect(0, 0, lat.c.width, lat.c.height);
    g.imageSmoothingEnabled = false;
    const red = css('--modified'), font = Math.max(20, Math.round(TILE * .19));
    for (let c = 0; c < nC; c++) {
      const [x, y] = tileXY(c);
      if (tiles[c]) g.drawImage(tiles[c], x, y, TILE, TILE);
      else { g.fillStyle = '#26241f'; g.fillRect(x, y, TILE, TILE); }
      for (const r of iview.marks?.regions || []) {
        if (!r.chans.has(c)) continue;
        const kx = TILE / iview.w, ky = TILE / iview.h;
        g.strokeStyle = red; g.lineWidth = 5; g.strokeRect(x + r.cols[0] * kx + 2, y + r.rows[0] * ky + 2, (r.cols.at(-1) - r.cols[0] + 1) * kx - 4, (r.rows.at(-1) - r.rows[0] + 1) * ky - 4);
      }
      const ed = isEdited(c), chosen = sel && +sel[1] === c;
      g.font = `700 ${font}px monospace`; g.textAlign = 'left'; g.textBaseline = 'top';
      const tw = g.measureText(String(c)).width;
      g.fillStyle = ed ? red : 'rgba(12,12,11,.78)'; g.fillRect(x, y, tw + 14, font + 8);
      g.fillStyle = ed ? '#1b0d08' : '#f1ece2'; g.fillText(String(c), x + 7, y + 5);
      if (iview.marks?.whole.has(c)) { g.strokeStyle = red; g.lineWidth = 9; g.strokeRect(x + 3, y + 3, TILE - 6, TILE - 6); }      // a blanked region keeps only its own outline
      if (chosen || hoverC === c) { g.strokeStyle = chosen ? css('--accent') : '#f1ece2'; g.lineWidth = 6; g.strokeRect(x - 4, y - 4, TILE + 8, TILE + 8); }
    }
    g.strokeStyle = '#e8e2d0'; g.lineWidth = 4; g.strokeRect(2, 2, lat.c.width - 4, lat.c.height - 4);
    lat.tex.needsUpdate = true; requestRender();
  }
  const tileAt = uv => {
    const x = uv.x * lat.c.width - GAP / 2, y = (1 - uv.y) * lat.c.height - GAP / 2, i = Math.floor(x / (TILE + GAP)), j = Math.floor(y / (TILE + GAP)), c = j * gCols + i;
    return i >= 0 && i < gCols && j >= 0 && c < nC ? c : null;
  };

  // ---------- layout: landscape = one row; tall stage = pictures above the row, latent below it
  let tall = false, LW = 92, LH = 92, PIC = 40;
  function place() {
    const W = stage.clientWidth || 900, H = stage.clientHeight || 700;
    tall = H > W * 1.1;
    const big = tall ? 100 : 92;
    LW = big; LH = big * lat.c.height / lat.c.width; PIC = tall ? 52 : 40;
    lat.spr.scale.set(LW, LH, 1); picIn.spr.scale.set(PIC, PIC, 1); picOut.spr.scale.set(PIC, PIC, 1);
    let x = 0, prev = null;
    for (const o of nodes) {
      if (prev) x += (prev.t + o.t) / 2 + 1.2 + Math.max(prev.s, o.s) * .13;
      if (o.i === split + 1) { if (tall) x += 9; else { o.latx = x - (prev.t + o.t) / 2 + LW / 2 + 1; x += LW + 5; } }
      o.bx = x; prev = o;
    }
    const a = nodes[split], b = nodes[split + 1];
    lat.bx = tall ? (a.bx + b.bx) / 2 : (a.bx + a.t / 2 + b.bx - b.t / 2) / 2;
    lat.y = tall ? -(Math.max(...nodes.map(o => o.s)) / 2 + 13 + LH / 2) : 0;
    const mid = (nodes[0].bx + nodes.at(-1).bx) / 2;
    for (const o of nodes) o.bx -= mid;
    lat.bx -= mid;
    const up = tall ? 8.5 + 22 + PIC / 2 : 0;
    picIn.bx = tall ? Math.min(nodes[0].bx + PIC / 2 - 5, -PIC / 2 - 3) : nodes[0].bx - nodes[0].t / 2 - 7 - PIC / 2;
    picOut.bx = tall ? Math.max(nodes.at(-1).bx - PIC / 2 + 5, PIC / 2 + 3) : nodes.at(-1).bx + nodes.at(-1).t / 2 + 7 + PIC / 2;
    picIn.y = picOut.y = up;
  }
  function apply() {                                                // node positions, with the opened block's neighbours slid aside
    const k = open?.k ?? 0, extra = open ? Math.max(0, open.w - nodes[open.i].t) / 2 * k : 0;
    const slid = (bx, order) => bx + (open ? Math.sign(order - open.i) * extra : 0);
    for (const o of nodes) { o.x = slid(o.bx, o.i); o.g.position.set(o.x, 0, 0); o.g.visible = !(open && o.i === open.i && k > .25); }
    lat.spr.position.set(slid(lat.bx, split + .5), lat.y, 0);
    picIn.spr.position.set(slid(picIn.bx, -1), picIn.y, 0); picOut.spr.position.set(slid(picOut.bx, n), picOut.y, 0);
    if (open) { open.group.position.set(nodes[open.i].x, 0, 0); open.group.scale.set(Math.max(.01, k), 1, 1); }
    for (const p of [lat, picIn, picOut]) p.spr.visible = !(open && k > .25);
    relink(); requestRender();
  }

  // ---------- the stream
  const links = new THREE.Group(); scene.add(links);
  const port = (o, side) => new THREE.Vector3(o.x + side * (open?.i === o.i ? open.w : o.t) / 2, 0, 0);
  function relink() {
    links.traverse(c => { c.geometry?.dispose(); c.material?.dispose(); }); links.clear();
    const line = (pts, color = '#cfc9bd', opacity = .55) => links.add(lineOf(pts, color, opacity));
    const first = nodes[0], last = nodes.at(-1), a = nodes[split], b = nodes[split + 1], L = lat.spr.position, pi = picIn.spr.position, po = picOut.spr.position;
    for (let k = 0; k + 1 < n; k++) if (k !== split) line([port(nodes[k], 1), port(nodes[k + 1], -1)]);
    if (open) return;
    if (tall) {
      line([new THREE.Vector3(first.x, pi.y - PIC / 2, 0), port(first, -1)]); line([port(last, 1), new THREE.Vector3(last.x, po.y - PIC / 2, 0)]);
    } else {
      line([pi.clone().add(new THREE.Vector3(PIC / 2, 0, 0)), port(first, -1)]); line([port(last, 1), po.clone().add(new THREE.Vector3(-PIC / 2, 0, 0))]);
    }
    // into the latent and out of it; two faint lines from the tiny plate to the corners say "this grid is what sits here"
    const corner = (sx, sy) => new THREE.Vector3(L.x + sx * LW / 2, L.y + sy * LH / 2, 0);
    if (tall) {
      line([port(a, 1), corner(-.5, 1)], '#e8e2d0', .8); line([corner(.5, 1), port(b, -1)], '#e8e2d0', .8);
      line([new THREE.Vector3(a.x, -a.s / 2, 0), corner(-1, 1)], '#e8e2d0', .22); line([new THREE.Vector3(b.x, -b.s / 2, 0), corner(1, 1)], '#e8e2d0', .22);
    } else {
      line([port(a, 1), corner(-1, 0)], '#e8e2d0', .8); line([corner(1, 0), port(b, -1)], '#e8e2d0', .8);
      for (const s of [-1, 1]) { line([new THREE.Vector3(a.x + a.t / 2, s * a.sOut / 2, 0), corner(-1, s)], '#e8e2d0', .22); line([new THREE.Vector3(b.x - b.t / 2, s * b.sIn / 2, 0), corner(1, s)], '#e8e2d0', .22); }
    }
  }

  // ---------- opening a block: its real parts (unet.js buildParts)
  let open = null, openedAt = 0, openRaf = 0, dead = false;
  function dropOpen() {
    if (!open) return;
    for (const p of open.parts) { const j = pick.indexOf(p.mesh); if (j >= 0) pick.splice(j, 1); }
    scene.remove(open.group); kit.disposeTree(open.group); open = null;
  }
  function setOpen(i, frameIt = true) {
    cancelAnimationFrame(openRaf);
    if (i != null && open?.i === i) { if (frameIt) frameOpen(); return; }
    if (i == null && !open) return;
    if (i != null) { dropOpen(); open = buildParts({i, u: units[i], layer: S0.layers[i], plate, scene, pick}); openedAt = performance.now(); }
    const target = i != null ? 1 : 0, t0 = performance.now(), k0 = open.k, ms = reduced.matches ? 0 : MS;
    const step = now => {
      const p = ms ? Math.max(0, Math.min(1, (now - t0) / ms)) : 1;
      open.k = k0 + (target - k0) * (1 - (1 - p) ** 3); apply();
      if (p < 1) openRaf = requestAnimationFrame(step);
      else if (!target) { dropOpen(); apply(); labelsDirty(); paintSee(); }
    };
    openRaf = requestAnimationFrame(step);
    backBtn.hidden = i == null;
    if (i != null) { paintSee(); if (frameIt) setTimeout(() => { if (!dead && open?.i === i) frameOpen(); }, 60); }   // after the inspector window is there
    else frameHome();
    labelsDirty();
    read.textContent = i == null ? homeText() : `${units[i].label} · ${typeText(units[i])}`;
  }

  // ---------- framing
  const frame = (pts, dir, beside = !!open) => kit.framePoints(pts, dir, beside);
  const box = (x0, y0, x1, y1, z = 2) => corners(new THREE.Box3(new THREE.Vector3(x0, y0, -z), new THREE.Vector3(x1, y1, z)));
  const homePoints = () => {
    const pts = nodes.flatMap(o => box(o.x - o.t / 2, -o.s / 2 - 5, o.x + o.t / 2, o.s / 2 + 7, o.s / 2));
    for (const [p, w, h] of [[lat.spr.position, LW, LH], [picIn.spr.position, PIC, PIC], [picOut.spr.position, PIC, PIC]]) pts.push(...box(p.x - w / 2, p.y - h / 2 - (tall ? 12 : 9), p.x + w / 2, p.y + h / 2, 0));
    return pts;
  };
  const frameHome = () => { kit.userMoved = false; frame(homePoints(), HOME); };
  const frameOpen = () => { const o = nodes[open.i], h = open.w / 2 + 2.5; frame(box(o.x - h, -8, o.x + h, 10, 2.5), OPEN_DIR); };
  // a channel window is opening: keep the latent, the decoder and the output picture beside it, so an edit can be seen
  const frameBesideLatent = () => {
    const L = lat.spr.position, P = picOut.spr.position;
    kit.userMoved = true;
    if (tall) frame(box(L.x - LW / 2, L.y - LH / 2 - 10, L.x + LW / 2, L.y + LH / 2 + 2, 0), HOME, true);
    else frame([...box(L.x - LW / 2, L.y - LH / 2 - 9, L.x + LW / 2, L.y + LH / 2, 0), ...box(P.x - PIC / 2, P.y - PIC / 2 - 6, P.x + PIC / 2, P.y + PIC / 2, 0)], HOME, true);
  };
  let lastKind = null;
  const frameNode = o => frame(box(o.x - 24, -14, o.x + 24, 14, 4), HOME, true);
  const frameLatent = () => { const p = lat.spr.position; kit.userMoved = true; frame(box(p.x - LW / 2, p.y - LH / 2 - 7, p.x + LW / 2, p.y + LH / 2 + 3, 0), HOME, true); };
  function reset() { if (open) setOpen(null); else frameHome(); }

  // ---------- labels
  const typeText = u => ({res: 'resnet block', 'res+attn': 'resnet + attention', down: 'downsampler', up: 'upsampler', in: 'first convolution', out: 'last norm and convolution'})[u.type] || u.type;
  const homeText = () => `${n} blocks · click a block or a latent tile`;
  const scale = () => (iview.state?.size?.[0] ?? meta.sample_size) / meta.sample_size;
  const size = () => iview.state?.size?.[0] ?? meta.sample_size;
  const latSize = () => [iview.state?.latent?.h ?? meta.latent.h, iview.state?.latent?.w ?? meta.latent.w];
  const squeeze = () => { const [h, w] = latSize(); return num(3 * size() * size() / (nC * h * w)); };
  function buildLabels() {
    const sel = parseId(st.selection), eds = edits(), [lh, lw] = latSize(), L = lat.spr.position;
    for (const o of nodes) {
      const hidden = () => open && open.i === o.i, chosen = sel?.kind === 'mod' && sel.layer === o.i;
      label(o.u.label, () => hidden() ? null : new THREE.Vector3(o.x, -o.s / 2 - .4, 0), {oid: o.id, cls: `un-u${chosen ? ' sel' : ''}`,
        prio: chosen ? 9 : eds[o.i] ? 6 : o.i === split || o.i === split + 1 || o.i === 0 || o.i === n - 1 ? 4 : o.u.stage && o.u.label.includes('mid') ? 3 : o.u.type.startsWith('res') ? 2 : 1,
        title: `${o.u.label} · ${typeText(o.u)} · ${o.u.res}×${o.u.res} · ${o.u.ch_out} ch`});
      const es = eds[o.i];
      if (es) {
        const e = es[0];
        label(es.length > 1 ? `${es.length} edits` : `${e.iv.kind}${e.off ? ' · off' : ''}`, () => hidden() ? null : new THREE.Vector3(o.x, o.s / 2 + 2.6, 0), {cls: `badge cl-${es.every(x => x.cls === e.cls) ? e.cls : 'mixed'}${es.every(x => x.off) ? ' off' : ''}`,
          prio: 8, oid: `iv:${e.iv.id}`, keep: true, title: es.map(x => `#${x.iv.id} ${x.iv.kind} ${x.iv.site || ''}`).join('\n')});
      }
    }
    const top = Math.max(...nodes.map(o => o.s)) / 2 + 9;
    for (const [stageName, list, text] of [['encoder', nodes.slice(0, split + 1), `encoder · ${size()} → ${lh} px`], ['decoder', nodes.slice(split + 1), `decoder · ${lh} → ${size()} px`]])
      label(text, () => open ? null : new THREE.Vector3((list[0].x + list.at(-1).x) / 2, top, 0), {cls: 'iv-stage', prio: 7, title: `the ${stageName}`});
    const under = (p, h) => () => p.clone().add(new THREE.Vector3(0, -h / 2 - .8, 0));
    if (!open) {                                                     // an opened block stands alone
      label(`latent · ${nC} × ${lh} × ${lw}\n${squeeze()}× fewer numbers than the picture`, under(L, LH), {cls: `iv-lat${sel?.kind === 'latent' ? ' sel' : ''}`, prio: 10, oid: 'latent:0', title: 'The latent: all the decoder gets. Click a tile to edit that channel'});
      label(`input picture · ${size()} px`, under(picIn.spr.position, PIC), {cls: 'un-pic', prio: 8});
      label({plain: 'reconstruction', edited: 'edited reconstruction', diff: 'difference'}[which], under(picOut.spr.position, PIC), {cls: 'un-pic', prio: 8});
    }
    if (open) {
      const o = nodes[open.i], at = (x, y) => () => new THREE.Vector3(o.x + x * open.k, y, 0);
      label(units[open.i].label, at(0, 9.6), {cls: 'lay', prio: 11, oid: o.id});
      for (const p of open.parts) label(partLabel(p.m.name), at(p.x, p.y - .5), {cls: `child${st.selection === p.mesh.userData.oid ? ' sel' : ''}`, prio: 8, oid: p.mesh.userData.oid, title: p.m.name});
      for (const m of open.marks) label(m.text, at(m.x, m.y), {cls: 'wire', prio: 2});
    }
  }

  // ---------- Stack edits, selection, block scan, running jobs: how a plate looks
  function edits() {
    const out = {};
    for (const iv of st.stack || []) {
      const m = /^model\.layers\.(\d+)\./.exec(iv.params?.module || iv.params?.param || '');
      for (const L of m ? [+m[1]] : [].concat(iv.layer ?? [])) if (units[L]) (out[L] ??= []).push({iv, cls: editClass(iv), off: !iv.enabled});
    }
    return out;
  }
  let scan = null, running = null, hover = null;                     // scan: {values: {unit: change}, max}
  const hot = t => { const x = Math.max(0, Math.min(1, t)) * (HOT.length - 1), i = Math.min(HOT.length - 2, x | 0); return new THREE.Color(HOT[i]).lerp(new THREE.Color(HOT[i + 1]), x - i); };
  function paintEdges() {
    const eds = edits(), sel = parseId(st.selection);
    for (const o of nodes) {
      const es = eds[o.i], cls = es && (es.every(x => x.cls === es[0].cls) ? es[0].cls : 'mixed');
      const chosen = (sel?.kind === 'mod' && sel.layer === o.i) || st.selection === o.id, hov = hover?.userData.node === o;
      for (const m of o.meshes) {
        const u = m.userData, e = u.edge.material, col = chosen ? css('--accent') : cls ? css('--modified') : u.base;      // an edited block is red
        e.color.set(col); if (chosen || hov || cls || running === o.i) e.color.multiplyScalar(running === o.i ? 2.6 : hov ? 1.8 : 1.4);
        const v = scan?.values[o.i];
        m.material.color.set(u.fill);
        if (v != null) m.material.color.copy(hot(v / scan.max));
        if (cls && v == null) m.material.color.set(css('--modified')).multiplyScalar(es.every(x => x.off) ? .25 : .6);
        m.material.emissive.set(running === o.i ? u.base : cls ? css('--modified') : v != null ? m.material.color : '#000000');
        m.material.emissiveIntensity = running === o.i ? .9 : cls ? (es.every(x => x.off) ? .04 : .22) : v != null ? .35 : 0;
      }
    }
    if (open) for (const p of open.parts) {
      const u = p.mesh.userData, chosen = st.selection === u.oid;
      u.edge.material.color.set(chosen ? css('--accent') : u.base); if (chosen || hover === p.mesh) u.edge.material.color.multiplyScalar(1.7);
    }
    requestRender();
  }
  function renderTint() {
    tintEl.hidden = !scan; if (!scan) return;
    tintEl.innerHTML = `<div class="un-th"><b>Image VAE scan</b><button type="button" class="icon" data-t="x" aria-label="Clear the scan from the plates" title="Clear">×</button></div>
      <div class="faint">how much the reconstruction changes when a block is off</div>
      <div class="un-ramp" style="background:linear-gradient(90deg,${HOT.join(',')})"></div><div class="un-rr num"><span>0</span><span>${num(scan.max)}</span></div>`;
    tintEl.querySelector('[data-t=x]').onclick = () => { scan = null; renderTint(); paintEdges(); updateLegend(); };
  }
  function setScan(d) {
    if (!d?.values?.length || !d.units) return;
    scan = {values: Object.fromEntries(d.units.map((u, k) => [u, d.values[k]])), max: Math.max(1e-9, ...d.values)}; renderTint(); paintEdges(); updateLegend();
  }

  let actTimer = 0, legendNote = '';
  const note = t => { if (t !== legendNote) { legendNote = t; updateLegend(); } };
  function jobsChanged() {
    const busy = (st.jobs || []).some(j => j.status === 'running');
    if (busy && !actTimer) actTimer = setInterval(async () => {
      let a = null; try { a = await api('/api/activity'); } catch { /* next tick */ }
      if (!actTimer || !a) return;
      const L = Number.isInteger(a.layer) ? a.layer : null;
      note(L != null && units[L] ? `running ${units[L].label}` : '');
      if (L !== running) { running = L; paintEdges(); }
    }, 200);
    if (!busy && actTimer) { clearInterval(actTimer); actTimer = 0; running = null; note(''); paintEdges(); }
  }

  // ---------- see through: blocks -> feature maps -> weights
  let seeMode = 0, seeTok = 0, maps = null;
  const weights = new Map(), seeBtn = document.getElementById('btn-see'), residBtn = document.getElementById('btn-resid');
  if (residBtn) { residBtn.disabled = true; residBtn.textContent = 'Residuals: off'; residBtn.setAttribute('aria-pressed', 'false'); residBtn.title = 'Residuals are the text stream between layers; an image VAE has none (use "See through: feature maps")'; }
  const seeLabel = () => { if (seeBtn) { seeBtn.textContent = `See through: ${SEE[seeMode]}`; seeBtn.setAttribute('aria-pressed', String(seeMode > 0)); seeBtn.title = 'See through: blocks → feature maps (RMS over channels, current picture) → weights (first convolution)'; } };
  seeBtn?.addEventListener('click', () => { seeMode = (seeMode + 1) % 3; seeLabel(); paintSee(); updateLegend(); if (seeMode === 1 && !iview.state?.has_run) toast('Feature maps need a picture: press "Choose a picture"'); }, sig);
  seeLabel();
  function weightImg(name) {
    if (!weights.has(name)) weights.set(name, api(`/api/model/tensor_img?name=${encodeURIComponent(name)}&maxpx=96&mode=mean`).then(d => {
      const v = decode(d.b64, d.h * d.w), mx = d.vscale ?? d.scale ?? d.absmax; return paint(d.w, d.h, i => diverging(v[i], mx));
    }).catch(() => { weights.delete(name); return null; }));
    return weights.get(name);
  }
  function paintFace(m, t, sz, img) {                              // on both broad sides: the row is long, you see the right side of some plates and the left of others
    face(m, t, sz, img);
    const f = m.userData.face;
    if (!m.userData.back) { const b = m.userData.back = new THREE.Mesh(f.geometry, f.material); b.rotation.y = Math.PI / 2; b.position.x = -f.position.x; b.raycast = () => {}; m.add(b); }
    m.userData.back.visible = true;
  }
  const faceSize = o => o.sOut === o.sIn ? o.sOut : Math.min(o.sIn, o.sOut);
  async function paintSee() {
    const my = ++seeTok;
    const hide = () => { for (const m of [...nodes.flatMap(o => o.meshes), ...(open?.parts.map(p => p.mesh) || [])]) for (const f of [m.userData.face, m.userData.back]) if (f) f.visible = false; requestRender(); };
    if (!seeMode) return hide();
    if (seeMode === 1) {
      if (!iview.state?.has_run) return hide();
      maps ??= api('/api/imgvae/maps').catch(e => { maps = null; toast(e.message, 'error'); return null; });
      const d = await maps;
      if (my !== seeTok || dead || !d) return;
      hide();
      d.units.forEach((u, k) => {
        const o = nodes[u.index ?? k]; if (!o) return;
        const v = bytes(u.data);                                    // one scale per block: 0 = its lo, 255 = its hi
        paintFace(o.meshes[0], o.meshes[0].geometry.parameters.width, faceSize(o), paint(u.w, u.h, i => ramp(v[i] / 255, MAP_RAMP)));
      });
    } else {
      hide();
      for (const o of nodes) {
        const first = leafs(S0.layers[o.i].modules || []).find(m => m.params?.weight?.length === 4);
        if (!first) continue;
        const c = await weightImg(`model.layers.${o.i}.${first.name}.weight`);
        if (my !== seeTok || dead) return;
        if (c) { paintFace(o.meshes[0], o.meshes[0].geometry.parameters.width, Math.min(o.sIn, o.sOut), c); requestRender(); }
      }
      for (const p of open?.parts || []) {
        if (!p.m.params?.weight) continue;
        const c = await weightImg(`model.layers.${open.i}.${p.m.name}.weight`);
        if (my !== seeTok || dead || !open) return;
        if (c) paintFace(p.mesh, p.mesh.userData.t, p.mesh.userData.s, c);
      }
    }
    requestRender();
  }

  // ---------- the current picture: the bottom bar, the two pictures, the latent
  let which = 'plain', stateTok = 0, picTok = 0, busy = '';
  const differs = () => { const s = iview.state; return !!s?.has_run && (iview.marks?.n > 0 || s.psnr_edited !== s.psnr || (st.stack || []).some(i => i.enabled)); };
  function barHtml() {
    const s = iview.state, choose = text => `<button type="button" class="primary" data-b="choose" title="Opens the Encode picture tool: upload a picture or pick one, then press Run">${text}</button>`;
    if (!s?.has_run) { bar.innerHTML = `${choose('Choose a picture')}<span class="faint">then press Run: picture → latent → picture</span>`; return; }
    const d = differs(), psnr = which === 'plain' ? s.psnr : s.psnr_edited, k = iview.marks?.n || 0;
    bar.innerHTML = `${choose('Choose picture…')}
      <span class="faint iv-name" title="${esc(s.picture)}">${esc(s.picture)}${s.sampled ? ' · sampled' : ''}</span>
      <span class="ov-seg" role="group" aria-label="What the output picture shows">${[['plain', 'reconstruction', 'The picture decoded from the untouched latent, without the Stack'], ['edited', 'edited', 'With the latent edits and the Stack'], ['diff', 'difference', '|edited − reconstruction|, brightest = largest']]
      .map(([v, t, tt]) => `<button type="button" data-b="${v}" class="${which === v ? 'on' : ''}" aria-pressed="${which === v}" title="${v !== 'plain' && !d ? 'Nothing is edited yet: click a latent tile, or add a Stack edit' : tt}"${v !== 'plain' && !d ? ' disabled' : ''}>${t}</button>`).join('')}</span>
      <span class="num iv-psnr" title="Peak signal-to-noise ratio against the input picture: higher = closer">${which === 'diff' || psnr == null ? '' : `PSNR ${psnr.toFixed(1)} dB`}</span>
      ${k ? `<span class="iv-edits">${k} latent edit${k > 1 ? 's' : ''} <button type="button" data-b="undo" title="Remove all latent edits">undo</button></span>` : ''}
      ${s.stale || busy ? `<span class="un-stale">${esc(busy || 'the Stack changed')}${busy ? '' : ' <button type="button" data-b="rerun">Run again</button>'}</span>` : ''}`;
  }
  const image = url => { const im = new Image(); im.src = url; return im.decode().then(() => im, () => null); };
  async function showPictures() {
    const my = ++picTok, s = iview.state;
    if (!s?.has_run) { drawPicture(picIn, null); drawPicture(picOut, null); return; }
    const url = w => `/api/imgvae/picture?which=${w}&v=${s.version}`;
    const [a, b] = await Promise.all([image(url('input')), image(url(which))]);
    if (my !== picTok || dead) return;
    drawPicture(picIn, a); drawPicture(picOut, b);
  }
  async function loadLatent() {
    const s = iview.state;
    if (!s?.has_run) { Object.assign(iview, {c: nC, h: latSize()[0], w: latSize()[1], z: null, mean: null, std: null, marks: null}); tiles = []; drawLatent(); changed(); return; }
    const [z, mean, std] = await Promise.all(['edited', 'mean', 'std'].map(w => api(`/api/imgvae/latent?which=${w}&v=${s.version}`)));
    if (dead || s.version !== iview.state?.version) return;      // a newer picture or edit took over
    const arr = d => decodeF32(d.data, d.c * d.h * d.w);
    Object.assign(iview, {c: z.c, h: z.h, w: z.w, z: arr(z), mean: arr(mean), std: arr(std), mx: Math.max(1e-9, Math.abs(mean.lo), Math.abs(mean.hi)), marks: editMarks(s.edits, z.c, z.h, z.w)});
    tiles = Array.from({length: Math.min(z.c, nC)}, (_, c) => mapCanvas(c));
    drawLatent(); changed(); updateLegend();
  }
  async function refreshState() {
    const my = ++stateTok;
    let s; try { s = await api('/api/imgvae/state'); } catch { return; }
    if (my !== stateTok || dead) return;
    const old = iview.state, fresh = !old || old.version !== s.version || old.has_run !== s.has_run, other = JSON.stringify(s) !== JSON.stringify(old);
    iview.state = s;
    if (fresh) {
      maps = null;
      const before = iview.marks?.n || 0, marks = s.has_run ? editMarks(s.edits, s.latent.c, s.latent.h, s.latent.w) : null;
      iview.marks = marks;
      const stacked = s.has_run && s.psnr_edited !== s.psnr && s.psnr_edited !== old?.psnr_edited;
      if (((marks?.n || 0) > before || stacked) && which === 'plain') which = 'edited';        // a new edit: show what it did
      if (!differs()) which = 'plain';
      await loadLatent();
      if (dead || s.version !== iview.state.version) return;
      showPictures(); if (seeMode === 1) paintSee();
      if (s.has_run && s.size[0] !== st.structure.image_vae.sample_size) loadStructure();       // the blocks' resolutions follow the picture size
    }
    if (fresh || other) { barHtml(); labelsDirty(); }
  }
  bar.addEventListener('click', async e => {
    const a = e.target.closest('[data-b]')?.dataset.b; if (!a) return;
    if (a === 'choose') store.emit('openTool', {name: 'encode_picture', inputs: {}});
    else if (a === 'plain' || a === 'edited' || a === 'diff') { which = a; barHtml(); labelsDirty(); showPictures(); bar.querySelector(`[data-b=${a}]`)?.focus(); }
    else if (a === 'undo' || a === 'rerun') {
      if (busy) return;
      busy = a === 'undo' ? 'undoing…' : 'running…'; barHtml();
      await (a === 'undo' ? undoEdits() : editLatent({mode: 'again'}));
      busy = ''; if (!dead) { barHtml(); refreshState(); }
    }
  });
  window.addEventListener('wb:toolresult', ev => {
    const {tool, res} = ev.detail || {};
    if (tool === 'image_vae_scan') setScan(res.data);
    if (['encode_picture', 'latent_edit'].includes(tool)) refreshState();
  }, sig);

  // ---------- picking, mouse, keys
  const hit = e => { cast(e); return ray.intersectObjects(pick.filter(visibleChain), false)[0] ?? null; };
  let down = null, tipT = 0, pickedHere = false;
  function choose(oid) {                                              // a click on a plate, a tile or a label
    const p = parseId(oid);
    if (p?.kind === 'iv') return store.select(oid);
    pickedHere = true; store.select(oid); pickedHere = false;
    if (p?.kind === 'mod' && !p.path) setOpen(p.layer);
    else if (p?.kind === 'latent' && open) setOpen(null);
    labelsDirty();
  }
  canvas.addEventListener('pointerdown', e => { down = {x: e.clientX, y: e.clientY}; kit.stopFly(); }, {capture: true});
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) { if (down) kit.userMoved = true; return; }
    if (e.button || performance.now() - openedAt < 450) return;
    const h = hit(e), o = h?.object; if (!o) return;
    tip.hidden = true;
    if (o.userData.latent) { const c = tileAt(h.uv); if (c != null) choose(`latent:${c}`); }
    else if (o === picIn.spr) store.emit('openTool', {name: 'encode_picture', inputs: {}});
    else { const id = o.userData.oid ?? o.userData.node?.id; if (id) choose(id); }
  });
  canvas.addEventListener('pointermove', e => {
    if (e.buttons) { tip.hidden = true; return; }
    const h = hit(e), o = h?.object ?? null, c = o?.userData.latent ? tileAt(h.uv) : null;
    canvas.style.cursor = o && (o !== picOut.spr) && !(o.userData.latent && c == null) ? 'pointer' : '';
    if (c !== hoverC) { hoverC = c; drawLatent(); }
    const node = o?.userData.latent || o?.userData.pic ? null : o;
    if (node !== hover) { hover = node; paintEdges(); }
    const u = o?.userData.node?.u, s = c != null && iview.z ? stats(plane(iview.z, c)) : null;
    const text = u ? `${u.label} · ${typeText(u)}\n${u.res_in && u.res_in !== u.res ? `${u.res_in}×${u.res_in} → ` : ''}${u.res}×${u.res} · ${u.ch_in} → ${u.ch_out} channels${scan?.values[o.userData.node.i] != null ? `\nscan: ${num(scan.values[o.userData.node.i])}` : ''}`
      : c != null ? `channel ${c}${isEdited(c) ? ' · edited' : ''}\n${s ? `${num(s.lo)} to ${num(s.hi)} · mean ${num(s.mean)}` : 'no picture yet'}`
      : o?.userData.latent ? 'the latent: one tile per channel' : o?.userData.part ? o.userData.part.name : o === picIn.spr ? `what the encoder gets${iview.state?.has_run ? `: ${iview.state.picture}` : ''}\nclick to choose another picture` : o === picOut.spr ? 'what the decoder makes' : '';
    tip.hidden = !text; clearTimeout(tipT);
    if (text) { const r = stage.getBoundingClientRect(); tip.style.whiteSpace = 'pre-line'; tip.textContent = text; tip.style.transform = `translate(${Math.min(e.clientX - r.left + 14, r.width - 220)}px, ${e.clientY - r.top + 12}px)`; tipT = setTimeout(() => { tip.hidden = true; }, 6000); }
  });
  canvas.addEventListener('pointerleave', () => { tip.hidden = true; clearTimeout(tipT); if (hover || hoverC != null) { hover = null; hoverC = null; drawLatent(); paintEdges(); } });
  canvas.addEventListener('dblclick', e => {
    if (performance.now() - openedAt < 700) return;
    const h = hit(e), o = h?.object, p = hitPoint(e);
    kit.userMoved = true;
    if (o?.userData.part) frame(corners(new THREE.Box3().setFromObject(o).expandByScalar(2.5)));
    else if (o?.userData.latent) frameLatent();
    else if (p) flyTo(p, camera.position.distanceTo(controls.target) * (o ? .6 : 1));
  });
  labelsEl.addEventListener('click', e => { const t = e.target.closest('[data-oid]'); if (t) choose(t.dataset.oid); });
  labelsEl.addEventListener('focusin', e => { const t = e.target.closest('[data-oid]'); if (t) labelsEl.querySelectorAll('[tabindex="0"]').forEach(x => { x.tabIndex = -1; }), t.tabIndex = 0; });

  root.querySelector('[data-act=reset]').addEventListener('click', reset);
  backBtn.addEventListener('click', () => setOpen(null));
  function escape(e) {
    if (legend.open) { e.preventDefault(); legend.toggle(false); }
    else if (open) { e.preventDefault(); setOpen(null); }
  }
  function globalKeys(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'home') { e.preventDefault(); reset(); }
    else if (/^[wasdqe]$/.test(k)) { e.preventDefault(); kit.pan(k); }
  }
  root.addEventListener('keydown', e => {
    e.stopPropagation();                                              // the hidden text scene listens on the same parent
    if (e.target.closest('input,select,textarea')) return;
    if (arrowFocus(e, labelsEl)) return;
    else if (e.key === 'Home') { e.preventDefault(); reset(); }
    else if (e.key === 'Escape') escape(e);
    else globalKeys(e);
  });
  window.addEventListener('keydown', e => {
    if (e.defaultPrevented || document.querySelector('.dialog-back') || e.target.closest?.('input,select,textarea,[contenteditable],.insp') || root.contains(e.target)) return;
    if (e.key === 'Escape') { if (document.activeElement === document.body) escape(e); }
    else globalKeys(e);
  }, sig);
  window.addEventListener('keydown', e => {                          // '?' first: the hidden text scene listens for it too
    if (e.key === '?' && !e.target.closest?.('input,select,textarea,[contenteditable]') && !document.querySelector('.dialog-back')) { e.preventDefault(); legend.toggle(); }
  }, {capture: true, signal: abort.signal});

  // ---------- legend
  function updateLegend() {
    const rows = [
      [EDGE.res, 'green plate', '= a resnet block; face size = resolution, thickness = channels'],
      [EDGE.attn, 'pink slab', '= the attention that follows it'],
      [EDGE.samp, 'sand wedge', '= down / upsampler: the resolution changes'],
      [EDGE.io, 'grey plate', '= the first and last block: pixels to channels and back'],
      ['linear-gradient(90deg,#ff9646,#101114,#5abeff)', 'tile grid', `= the latent, one tile per channel; orange negative, blue positive, one scale for all${iview.z ? ` (±${num(iview.mx)})` : ''}. This is where the picture is squeezed`],
      ['var(--modified)', 'red', '= edited: a latent tile or region you changed, or a block with a Stack edit'],
      ['#cfc9bd', 'pale line', '= the data flow, left to right: encoder, latent, decoder'],
      ['linear-gradient(90deg,#222,#999)', 'pictures', '= left: the input; right: what the decoder makes (pick below: reconstruction, edited, difference)'],
    ];
    if (seeMode === 1) rows.push([`linear-gradient(90deg,${MAP_RAMP.map(c => `rgb(${c})`).join(',')})`, 'face picture', '= size (RMS over channels) of the block\'s output for this picture; each block has its own scale']);
    if (seeMode === 2) rows.push(['linear-gradient(90deg,#ff9646,#101114,#5abeff)', 'face picture', '= weights of the first convolution, out channel × (in × kh × kw); orange negative, blue positive']);
    if (scan) rows.push([`linear-gradient(90deg,${HOT.join(',')})`, 'tinted plate', '= image VAE scan: brighter = the picture depends more on it']);
    legend.set([{title: 'The image VAE', rows}], legendNote ? [legendNote] : []);
  }

  // ---------- hooks to the rest of the UI
  const prevAnchor = store.anchorOf;
  store.anchorOf = id => {
    const p = parseId(id), part = open?.parts.find(x => x.mesh.userData.oid === id)?.mesh;
    const objs = part ? [part] : p?.kind === 'latent' ? [lat.spr] : p?.kind === 'mod' && units[p.layer] ? (open?.i === p.layer ? [open.group] : nodes[p.layer].meshes) : [];
    if (!objs.length) return null;
    const b = new THREE.Box3(); objs.forEach(m => b.expandByObject(m));
    const r = canvas.getBoundingClientRect(), xs = [], ys = [];
    for (const v of corners(b)) { v.project(camera); xs.push(r.left + (v.x + 1) / 2 * r.width); ys.push(r.top + (1 - v.y) / 2 * r.height); }
    return new DOMRect(Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
  };
  on('selection', async id => {
    const p = parseId(id);
    if (p?.kind === 'run') { try { const r = await api(`/api/runs/${p.id}`); if (!dead && r.tool === 'image_vae_scan') setScan(r.result?.data); } catch { /* the run window says why */ } }
    else if (p?.kind === 'mod' && units[p.layer] && !pickedHere && open?.i !== p.layer) setOpen(p.layer);
    else if (p?.kind === 'iv' && !pickedHere) { const e = Object.entries(edits()).find(([, list]) => list.some(x => x.iv.id === p.id)); if (e) { if (open) setOpen(null); setTimeout(() => { if (!dead) { kit.userMoved = true; frameNode(nodes[+e[0]]); } }, 60); } }
    if (p?.kind === 'latent' && lastKind !== 'latent') setTimeout(() => { if (!dead) frameBesideLatent(); }, open ? MS + 80 : 60);      // after the window is there
    lastKind = p?.kind ?? null;
    drawLatent(); labelsDirty(); paintEdges();
  });
  on('structure', s => { if (s?.kind === 'image_vae' && s.layers.length === n) { units.splice(0, n, ...s.layers.map(l => l.unit)); nodes.forEach(o => { o.u = units[o.i]; }); labelsDirty(); } });
  on('stack', () => { labelsDirty(); paintEdges(); weights.clear(); if (seeMode === 2) paintSee(); barHtml(); refreshState(); });
  on('jobs', () => { jobsChanged(); refreshState(); });
  on('runs', () => refreshState());
  on('layout', () => requestRender());

  kit.watch((w, h, sizeChanged) => { if (sizeChanged && !open) { place(); apply(); labelsDirty(); if (!kit.userMoved) { frameHome(); kit.snap(); } } });

  place(); apply(); paintEdges(); updateLegend(); barHtml(); drawPicture(picIn, null); drawPicture(picOut, null); drawLatent(); read.textContent = homeText();
  iview.state = null; jobsChanged(); refreshState();
  root.sceneDebug = () => ({open: open?.i ?? null, see: seeMode, which, textures: renderer.info.memory.textures, geometries: renderer.info.memory.geometries});

  return {destroy() {
    dead = true; abort.abort(); offs.forEach(f => f());
    clearInterval(actTimer); actTimer = 0; clearTimeout(tipT); cancelAnimationFrame(openRaf);
    for (const p of [picIn, picOut, lat]) { p.tex.dispose(); p.spr.material.dispose(); }
    kit.dispose(); weights.clear();
    store.anchorOf = prevAnchor;
    for (const r of restore) { r.b.textContent = r.text; r.b.title = r.title; r.b.setAttribute('aria-pressed', r.pressed); r.b.disabled = r.disabled; }
    root.remove(); el.classList.remove('unet-on');
    Object.assign(iview, {state: null, c: 0, h: 0, w: 0, z: null, mean: null, std: null, mx: 1, marks: null});
  }};
}

// ---------------------------------------------------------------- inspector: a block (mod:<unit>:<path>)

const IMG_UNIT = {
  stages: {enc: 'encoder', dec: 'decoder'},
  maps: {event: 'wb:imgvae', wait: 'running the picture…', info: () => 'of the current picture', url: (layer, site) => `/api/imgvae/site_out?${new URLSearchParams({layer, site, k: 24})}`},
  actions(L, u, add) {
    const attn = u.sites.includes('attn_out');
    return [
      ...(u.sites.includes('res_out') ? [add('Stack: zero what the resnet adds', {kind: 'zero', site: 'res_out'}), {tool: 'stack_bypass', label: 'Stack: skip this block', inputs: {layers: String(L), part: 'block'}}] : []),
      ...(attn ? [add('Stack: zero attention heads', {kind: 'ablate_heads', site: 'attn_heads'}), {tool: 'stack_bypass', label: 'Stack: skip attention', inputs: {layers: String(L), part: 'attn'}}] : []),
      add('Stack: scale channels', {kind: 'scale', site: 'block_out'}),
      {tool: 'image_vae_scan'},
    ];
  },
};
export const buildImgUnit = (w, p, ui) => buildUnit(w, p, ui, IMG_UNIT);

// ---------------------------------------------------------------- inspector: one latent channel (latent:<c>)

/** ui = {section, setTitle, kv, actions} of the inspector */
export function buildLatent(w, c, ui) {
  ui.setTitle(w, `Latent channel ${c}`, '<span class="tag">image VAE</span>');
  const sec = ui.section(w, 'Map', 'iv-ch');
  sec.insertAdjacentHTML('beforeend', `
    <div class="iv-nav"><button type="button" data-a="prev" aria-label="Previous channel">‹ previous</button><span class="num iv-of"></span><button type="button" data-a="next" aria-label="Next channel">next ›</button></div>
    <div class="iv-map"><canvas width="1" height="1" aria-label="The map of this channel; drag to mark a region"></canvas><div class="iv-box" hidden></div></div>
    <div class="iv-read num faint">point at the map to read a value · drag to mark a region</div>
    <div class="iv-key"></div>
    <div class="iv-region" hidden><button type="button" class="primary" data-a="region"></button><button type="button" data-a="unbox">clear the box</button></div>`);
  const facts = ui.section(w, 'Statistics');
  const factsBox = document.createElement('div'); facts.append(factsBox);
  const edit = ui.section(w, 'Edit', 'iv-ch');
  edit.insertAdjacentHTML('beforeend', `
    <label class="iv-scale">scale <input type="range" min="0" max="3" step="0.05" value="1"><output class="num">× 1.00</output></label>
    <div class="iv-btns"><button type="button" class="primary" data-a="apply">Apply</button><button type="button" data-a="blank">Blank this channel</button><button type="button" data-a="undo">Undo all latent edits</button></div>
    <p class="faint">Each edit multiplies the latent as it is now, then decodes the picture again.</p>
    <div class="iv-status muted" role="status"></div>`);
  const cv = sec.querySelector('canvas'), boxEl = sec.querySelector('.iv-box'), readEl = sec.querySelector('.iv-read'), region = sec.querySelector('.iv-region');
  const slider = edit.querySelector('input'), out = edit.querySelector('output'), status = edit.querySelector('.iv-status');
  let box = null, from = null;                                       // box: {r0, r1, c0, c1}, both ends included
  const drawBox = () => {
    boxEl.hidden = !box; region.hidden = !box; if (!box) return;
    Object.assign(boxEl.style, {left: `${box.c0 / iview.w * 100}%`, top: `${box.r0 / iview.h * 100}%`, width: `${(box.c1 - box.c0 + 1) / iview.w * 100}%`, height: `${(box.r1 - box.r0 + 1) / iview.h * 100}%`});
    region.querySelector('[data-a=region]').textContent = `Blank rows ${box.r0}-${box.r1}, cols ${box.c0}-${box.c1} in all channels`;
  };
  function draw() {
    const ready = !!iview.z && c < iview.c;
    sec.querySelector('.iv-of').textContent = `channel ${c} of 0-${(iview.c || store.state.structure.image_vae.latent.c) - 1}`;
    edit.querySelectorAll('button,input').forEach(b => { b.disabled = !ready; });
    if (!ready) { readEl.textContent = 'No picture yet: press "Choose a picture" under the 3D view.'; factsBox.innerHTML = '<p class="muted">Run a picture first.</p>'; return; }
    const m = mapCanvas(c); cv.width = m.width; cv.height = m.height; cv.getContext('2d').drawImage(m, 0, 0);
    sec.querySelector('.iv-key').innerHTML = colorKey(`−${num(iview.mx)}`, `+${num(iview.mx)}`, 'one scale for all channels');
    const s = stats(plane(iview.z, c)), mean = stats(plane(iview.mean, c)), spread = stats(plane(iview.std, c)), s0 = iview.state;
    factsBox.innerHTML = ui.kv([['state', isEdited(c) ? '<span class="tag modified">edited</span>' : 'not edited'],
      ['size', `${iview.h} × ${iview.w}, one value per ${s0.size[0] / iview.h} × ${s0.size[1] / iview.w} pixels`],
      ['min · max', `${num(s.lo)} · ${num(s.hi)}`], ['mean · std', `${num(s.mean)} · ${num(s.std)}`], ['RMS', num(s.rms)],
      ['encoder mean', `RMS ${num(mean.rms)}`], ['encoder spread', `average std ${num(spread.mean)}`]]);
    drawBox();
  }
  const cellAt = e => { const r = cv.getBoundingClientRect(), clamp = (v, n) => Math.max(0, Math.min(n - 1, Math.floor(v * n))); return {c: clamp((e.clientX - r.left) / r.width, iview.w), r: clamp((e.clientY - r.top) / r.height, iview.h)}; };
  cv.addEventListener('pointerdown', e => { if (!iview.z) return; e.preventDefault(); cv.setPointerCapture(e.pointerId); from = {...cellAt(e), x: e.clientX, y: e.clientY}; box = null; drawBox(); });
  cv.addEventListener('pointermove', e => {
    if (!iview.z) return;
    const p = cellAt(e);
    readEl.textContent = `row ${p.r}, col ${p.c}: ${(+plane(iview.z, c)[p.r * iview.w + p.c]).toFixed(4)}`;
    if (from && Math.hypot(e.clientX - from.x, e.clientY - from.y) > 4) { box = {r0: Math.min(from.r, p.r), r1: Math.max(from.r, p.r), c0: Math.min(from.c, p.c), c1: Math.max(from.c, p.c)}; drawBox(); }
  });
  cv.addEventListener('pointerup', () => { from = null; });
  cv.addEventListener('pointercancel', () => { from = null; });
  slider.addEventListener('input', () => { out.textContent = `× ${(+slider.value).toFixed(2)}`; });
  const send = async inputs => {
    edit.querySelectorAll('button').forEach(b => { b.disabled = true; }); status.textContent = 'decoding…';
    const ok = await (inputs ? editLatent(inputs, t => { status.textContent = t; }) : undoEdits(t => { status.textContent = t; }));
    status.textContent = ok ? 'done: see the output picture' : 'failed';
    draw();
  };
  w.body.addEventListener('click', ev => {
    const a = ev.target.closest('[data-a]')?.dataset.a; if (!a || !sec.isConnected) return;
    if (a === 'prev' || a === 'next') { const k = iview.c || store.state.structure.image_vae.latent.c; store.select(`latent:${(c + (a === 'next' ? 1 : k - 1)) % k}`); }
    else if (a === 'unbox') { box = null; drawBox(); }
    else if (a === 'apply') send({mode: 'scale', channels: String(c), factor: +slider.value});
    else if (a === 'blank') send({mode: 'scale', channels: String(c), factor: 0});
    else if (a === 'undo') send(null);
    else if (a === 'region' && box) { send({mode: 'blank', channels: '', rows: `${box.r0}-${box.r1}`, cols: `${box.c0}-${box.c1}`}); box = null; drawBox(); }
  }, {signal: (w.ivAbort?.abort(), w.ivAbort = new AbortController()).signal});
  const onData = () => { if (!sec.isConnected) return window.removeEventListener('wb:imgvae', onData); draw(); };
  window.addEventListener('wb:imgvae', onData);
  draw();
  ui.actions(w, [{tool: 'latent_channels'}, {tool: 'latent_edit', label: 'More edits (set, noise)', inputs: {channels: String(c), add_to_last: true}}, {tool: 'latent_blend'}]);
}
